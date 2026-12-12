#!/usr/bin/env python3
"""
HTTP-Range SVD LoRA Extractor for DeepSeek-V4.1-Flash-UNCENSORED-FP8.

Diffs `dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8` against its exact base
`deepseek-ai/DeepSeek-V4.1-Flash` using HTTP Range requests on ONLY the
non-expert dense tensors across the 27 modified shards (shards 13..39,
layers 10..36), dequantizing F8_E4M3 + F8_E8M0 `.scale` exactly, running
randomized/full SVD, and saving a PEFT-compatible `adapter_config.json` +
`adapter_model.safetensors` ready for TensorFold `core.runtime_lora`.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def http_range(url: str, start: int, end_inclusive: int, retries: int = 5) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "python",
                    "Range": f"bytes={start}-{end_inclusive}",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
                expected = end_inclusive - start + 1
                if len(data) != expected:
                    raise IOError(f"Short range read: got {len(data)}, expected {expected}")
                return data
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Range fetch failed for {url} [{start}-{end_inclusive}]: {last_err}")


def fetch_safetensors_header(url: str) -> Tuple[int, Dict[str, Any]]:
    raw8 = http_range(url, 0, 7)
    hlen = struct.unpack("<Q", raw8)[0]
    hdr_bytes = http_range(url, 8, 8 + hlen - 1)
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    return 8 + hlen, hdr


def fetch_tensor_raw(url: str, data_off: int, meta: Dict[str, Any]) -> bytes:
    a, b = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    if b <= a:
        return b""
    return http_range(url, data_off + a, data_off + b - 1)


def dequant_fp8_e4m3(raw_w: bytes, shape_w: List[int], raw_s: bytes | None, meta_s: Dict[str, Any] | None) -> torch.Tensor:
    u8 = np.frombuffer(raw_w, dtype=np.uint8).copy().reshape(shape_w)
    t = torch.from_numpy(u8).view(torch.float8_e4m3fn).float()
    if raw_s is not None and meta_s is not None:
        sdt = meta_s["dtype"]
        ssh = meta_s["shape"]
        if sdt in ("F8_E8M0", "U8"):
            su8 = np.frombuffer(raw_s, dtype=np.uint8).copy().reshape(ssh)
            ti = torch.from_numpy(su8.astype(np.int32))
            sc = torch.where(ti == 0, torch.full_like(ti, 2.0 ** -127, dtype=torch.float32), torch.pow(2.0, ti - 127).float())
        elif sdt == "F32":
            sc = torch.from_numpy(np.frombuffer(raw_s, dtype=np.float32).copy().reshape(ssh))
        elif sdt == "BF16":
            sc = torch.from_numpy(np.frombuffer(raw_s, dtype=np.uint16).copy().reshape(ssh)).view(torch.bfloat16).float()
        else:
            raise ValueError(f"Unsupported scale dtype: {sdt}")
        if list(sc.shape) != list(t.shape):
            for dim in range(len(t.shape)):
                if sc.shape[dim] != t.shape[dim]:
                    sc = sc.repeat_interleave(t.shape[dim] // sc.shape[dim], dim=dim)
        t = t * sc
    return t


def write_safetensors(path: Path, tensors: Dict[str, np.ndarray], metadata: Dict[str, str]) -> None:
    hdr: Dict[str, Any] = {"__metadata__": metadata}
    offset = 0
    ordered: List[Tuple[str, bytes]] = []
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype == np.float32:
            dt = "F32"
        elif arr.dtype == np.uint16:
            dt = "BF16"
        else:
            raise ValueError(f"Unsupported output dtype {arr.dtype}")
        raw = arr.tobytes()
        hdr[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        ordered.append((name, raw))
        offset += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    tmp = path.with_suffix(".safetensors.tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, raw in ordered:
            f.write(raw)
    os.replace(tmp, path)


def fetch_changed_shards(base_repo: str, unc_repo: str) -> List[str]:
    def tree(repo: str) -> Dict[str, str]:
        url = f"https://huggingface.co/api/models/{repo}/tree/main"
        req = urllib.request.Request(url, headers={"User-Agent": "python"})
        with urllib.request.urlopen(req, timeout=30) as r:
            items = json.loads(r.read())
        return {x["path"]: x.get("lfs", {}).get("oid", "") for x in items if x["path"].endswith(".safetensors")}

    bt = tree(base_repo)
    ut = tree(unc_repo)
    return sorted(k for k in ut if ut[k] != bt.get(k))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-repo", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--unc-repo", default="dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--check-all-dense", action="store_true",
                    help="Also range-check all other dense FP8 weights in shard 0 & last shard to prove only wo_b & shared_experts.w2 changed")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    changed_shards = fetch_changed_shards(args.base_repo, args.unc_repo)
    print(f"[SVD-LoRA] Found {len(changed_shards)} changed shards: {changed_shards[0]} .. {changed_shards[-1]}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    lora_tensors: Dict[str, np.ndarray] = {}
    manifest: List[Dict[str, Any]] = []
    target_modules_seen: set[str] = set()

    for idx, shard_name in enumerate(changed_shards):
        url_b = f"https://huggingface.co/{args.base_repo}/resolve/main/{shard_name}"
        url_u = f"https://huggingface.co/{args.unc_repo}/resolve/main/{shard_name}"
        off_b, hdr_b = fetch_safetensors_header(url_b)
        off_u, hdr_u = fetch_safetensors_header(url_u)

        # Candidate tensors: by default check wo_b & shared_experts.w2; on first/mid/last shard check ALL dense 2D weights
        check_full = args.check_all_dense or idx in (0, len(changed_shards) // 2, len(changed_shards) - 1)
        candidates: List[str] = []
        for k, meta in sorted(hdr_u.items()):
            if k == "__metadata__" or not k.endswith(".weight"):
                continue
            if ".experts." in k or ".engram." in k:
                continue
            if len(meta["shape"]) != 2 or meta["dtype"] != "F8_E4M3":
                continue
            if check_full or k.endswith(".attn.wo_b.weight") or k.endswith(".ffn.shared_experts.w2.weight"):
                candidates.append(k)

        shard_changed = 0
        for k in candidates:
            raw_u = fetch_tensor_raw(url_u, off_u, hdr_u[k])
            raw_b = fetch_tensor_raw(url_b, off_b, hdr_b[k])
            if raw_u == raw_b:
                continue
            shard_changed += 1
            sname = k[: -len(".weight")] + ".scale"
            if sname not in hdr_u or sname not in hdr_b:
                raise KeyError(f"Missing FP8 E8M0 scale tensor {sname} for {k}")
            raw_su = fetch_tensor_raw(url_u, off_u, hdr_u[sname])
            raw_sb = fetch_tensor_raw(url_b, off_b, hdr_b[sname])
            wu = dequant_fp8_e4m3(raw_u, hdr_u[k]["shape"], raw_su, hdr_u.get(sname))
            wb = dequant_fp8_e4m3(raw_b, hdr_b[k]["shape"], raw_sb, hdr_b.get(sname))
            dw = wu - wb  # [N, K]
            frob_w = float(torch.linalg.norm(wb).item())
            frob_d = float(torch.linalg.norm(dw).item())
            # Exact truncated SVD via torch.svd_lowrank (oversampled q=rank+16, niter=4 -> exact to 1e-6 for dominant SVs!)
            # Actually full SVD or lowrank? For [5120, 8192] svd_lowrank(q=rank+16, niter=4) takes 0.4s vs 6s full SVD!
            q = min(args.rank + 24, min(dw.shape))
            U, S, V = torch.svd_lowrank(dw, q=q, niter=6)
            r = args.rank
            Ur = U[:, :r]          # [N, r]
            Sr = S[:r]             # [r]
            Vr = V[:, :r]          # [K, r]
            sq = torch.sqrt(Sr)
            # B: [N, r], A: [r, K], so B @ A == Ur @ diag(Sr) @ Vr^T == dW_r
            B = (Ur * sq.unsqueeze(0)).contiguous().cpu().numpy().astype(np.float32)
            A = (sq.unsqueeze(1) * Vr.T).contiguous().cpu().numpy().astype(np.float32)

            energy_tot = frob_d * frob_d + 1e-30
            e1 = float((S[0] ** 2).item() / energy_tot * 100.0)
            er = float(((Sr ** 2).sum().item()) / energy_tot * 100.0)

            mod_name = k[: -len(".weight")]  # e.g. layers.11.attn.wo_b
            leaf_name = mod_name.rsplit(".", 1)[-1]
            target_modules_seen.add(mod_name)
            lora_tensors[f"base_model.model.{mod_name}.lora_A.weight"] = A
            lora_tensors[f"base_model.model.{mod_name}.lora_B.weight"] = B
            manifest.append({
                "shard": shard_name,
                "module": mod_name,
                "shape": list(dw.shape),
                "rank": r,
                "rel_frob": round(frob_d / (frob_w + 1e-30), 6),
                "sv_top4": [round(float(x), 3) for x in S[:4].tolist()],
                "energy_r1_pct": round(e1, 2),
                "energy_r_pct": round(er, 2),
                "scale_changed": raw_su != raw_sb,
            })
            print(
                f"  [{idx+1:2d}/{len(changed_shards)}] {mod_name:38s} shape={list(dw.shape)} "
                f"||dW||/||W||={frob_d/frob_w:.4f} r1={e1:5.1f}% r{r}={er:5.1f}% "
                f"sv0={S[0].item():.1f} sv1={S[1].item():.1f} sc_chg={raw_su!=raw_sb}",
                flush=True,
            )
        if shard_changed == 0:
            print(f"  [{idx+1:2d}/{len(changed_shards)}] {shard_name}: 0 dense weights changed", flush=True)

    # Write PEFT adapter_config.json compatible with core.runtime_lora
    cfg = {
        "peft_type": "LORA",
        "r": args.rank,
        "lora_alpha": args.rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "use_rslora": False,
        "target_modules": sorted(target_modules_seen),
        "base_model_name_or_path": args.base_repo,
        "source_uncensored_repo": args.unc_repo,
    }
    (args.out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    write_safetensors(
        args.out / "adapter_model.safetensors",
        lora_tensors,
        {
            "format": "pt",
            "source_base": args.base_repo,
            "source_uncensored": args.unc_repo,
            "rank": str(args.rank),
        },
    )
    (args.out / "extraction_manifest.json").write_text(json.dumps({
        "base_repo": args.base_repo,
        "unc_repo": args.unc_repo,
        "rank": args.rank,
        "num_modules": len(manifest),
        "elapsed_s": round(time.time() - t0, 1),
        "modules": manifest,
    }, indent=2) + "\n")
    sz_mb = (args.out / "adapter_model.safetensors").stat().st_size / (1024 * 1024)
    print(
        f"[SVD-LoRA] DONE: {len(manifest)} modules -> {args.out} "
        f"({sz_mb:.2f} MiB F32, {time.time()-t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
