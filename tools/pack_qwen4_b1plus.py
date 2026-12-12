#!/usr/bin/env python3
"""
Pack Qwen4-35B-A3B Track B1+ (~4.66 bpw Calibrated NVFP4-Equivalent SiOQ for Volta sm_70):
  - Keeps ALL 40x256 routed NVFP4 experts verbatim (0 re-quant loss!)
  - Keeps HC, lm_head, Layers 0 & 39 dense, and all 10 QSA layers in E2M3 verbatim!
  - Converts Layers 1..38 GDN dense (in_proj_{qkv,z,a,b} with SHARED weight_scale_2, out_proj)
    and mlp.shared_expert.{gate,up,down}_proj from E2M3 -> MSE-optimal calibrated NVFP4!
  - Writes canonical SIOQ0001 v0.8.0 sm70 (layout_abi=6, align=4096) shards + verifies CRC32C.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sioq_pack_safetensors as sp  # noqa: E402

# Monkey-patch hardware SSE4.2 CRC32C if compiled alongside script (~10 GB/s vs ~1 MB/s pure Python!)
_fast_so = Path(__file__).resolve().parent / "libfast_crc32c.so"
if _fast_so.exists():
    import ctypes as _ct
    _lib = _ct.CDLL(str(_fast_so))
    _lib.fast_crc32c.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_uint32]
    _lib.fast_crc32c.restype = _ct.c_uint32

    def _fast_crc32c(data, init_crc: int = 0) -> int:
        if not data:
            return init_crc & 0xFFFFFFFF
        if isinstance(data, bytes):
            return int(_lib.fast_crc32c(_ct.c_char_p(data), len(data), init_crc & 0xFFFFFFFF))
        mv = memoryview(data)
        if not mv.c_contiguous:
            b = mv.tobytes()
            return int(_lib.fast_crc32c(_ct.c_char_p(b), len(b), init_crc & 0xFFFFFFFF))
        arr = (_ct.c_char * mv.nbytes).from_buffer(mv)
        return int(_lib.fast_crc32c(arr, mv.nbytes, init_crc & 0xFFFFFFFF))

    sp.crc32c = _fast_crc32c


E2M3_LUT = torch.tensor([
    # c in 0..63: sign=(c>>5), exp=(c>>3)&3, man=c&7
    ((-1.0 if (c >> 5) else 1.0) * (
        ((c & 7) * 0.125) if ((c >> 3) & 3) == 0
        else ((1.0 + (c & 7) * 0.125) * (2.0 ** (((c >> 3) & 3) - 1)))
    ))
    for c in range(64)
], dtype=torch.float32)

E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

# Build exact 127 positive E4M3FN values (bytes 0..126; 127 is NaN)
def _build_e4m3_pos() -> torch.Tensor:
    vals = []
    for b in range(127):
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            v = man / 512.0
        else:
            v = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32)


E4M3_POS = _build_e4m3_pos()


def read_sioq_dir(src_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    idx_doc = json.loads((src_dir / "model.sioq.index.json").read_text(encoding="utf-8"))
    wm = idx_doc["weight_map"]
    shard_names = sorted(set(wm.values()))
    tensors: List[Dict[str, Any]] = []
    for sname in shard_names:
        spath = src_dir / sname
        with open(spath, "rb") as f:
            hdr = sp._HDR_STRUCT.unpack(f.read(sp.SIOQ_HEADER_BYTES))
            tensor_cnt = hdr[7]
            table_off = hdr[9]
            f.seek(table_off)
            raw_table = f.read(tensor_cnt * sp.SIOQ_DESC_BYTES)
            descs = []
            meta_json = None
            for i in range(tensor_cnt):
                d = sp._DESC_STRUCT.unpack(raw_table[i * sp.SIOQ_DESC_BYTES : (i + 1) * sp.SIOQ_DESC_BYTES])
                name = d[0].split(b"\x00", 1)[0].decode("utf-8")
                tier = d[2]
                d_off, d_bytes = d[13], d[14]
                if name == sp.SIOQ_META_NAME and tier == sp.SIOQ_TIER_AUX_BLOB:
                    f.seek(d_off)
                    meta_json = json.loads(f.read(d_bytes).decode("utf-8"))
                else:
                    descs.append((name, tier, d[3], d[5], d_off, d_bytes))
            for name, tier, scale_mode, rate_q4, d_off, d_bytes in descs:
                m = meta_json.get(name) if meta_json else None
                if m is None:
                    raise RuntimeError(f"Missing meta for {name} in {sname}")
                tensors.append({
                    "name": name,
                    "dtype": m["dtype"],
                    "shape": list(m["shape"]),
                    "tier": tier,
                    "scale_mode": scale_mode,
                    "rate_q4": rate_q4,
                    "src_path": spath,
                    "src_offset": d_off,
                    "src_nbytes": d_bytes,
                })
    return tensors, idx_doc


def read_bytes(t: Dict[str, Any]) -> bytes:
    with open(t["src_path"], "rb") as f:
        f.seek(t["src_offset"])
        return f.read(t["src_nbytes"])


def dequant_e2m3_gpu(w_bytes: bytes, s_bytes: bytes, n: int, k: int, device: torch.device) -> torch.Tensor:
    # w_bytes: [n, k*3/4] U8 (4x 6-bit codes per 3 bytes), s_bytes: [n, k/32] U8 UE8M0
    raw = torch.frombuffer(bytearray(w_bytes), dtype=torch.uint8).to(device).view(n, k // 4, 3).to(torch.int32)
    bits24 = raw[:, :, 0] | (raw[:, :, 1] << 8) | (raw[:, :, 2] << 16)
    c0 = bits24 & 0x3F
    c1 = (bits24 >> 6) & 0x3F
    c2 = (bits24 >> 12) & 0x3F
    c3 = (bits24 >> 18) & 0x3F
    codes = torch.stack([c0, c1, c2, c3], dim=-1).view(n, k)
    lut = E2M3_LUT.to(device)
    vals = lut[codes]

    sc_u8 = torch.frombuffer(bytearray(s_bytes), dtype=torch.uint8).to(device).view(n, k // 32).to(torch.int32)
    # UE8M0 -> float32: b=0 -> 2^-127, else 2^(b-127)
    sc_u32 = torch.where(sc_u8 == 0, torch.full_like(sc_u8, 0x00400000), sc_u8 << 23)
    sc = sc_u32.view(torch.float32)
    return (vals.view(n, k // 32, 32) * sc.unsqueeze(-1)).view(n, k)


@torch.no_grad()
def quantize_nvfp4_mse_gpu(w_f32: torch.Tensor, gs: float, device: torch.device) -> Tuple[bytes, bytes, float]:
    """MSE-optimal block-16 E4M3FN + E2M1 NVFP4 quantization on GPU."""
    n, k = w_f32.shape
    assert k % 16 == 0
    g = w_f32.view(n, k // 16, 16)
    g_abs = g.abs()
    bmax = g_abs.amax(dim=-1)  # [n, k//16]

    e4m3_vals = E4M3_POS.to(device)  # [127]
    # Search candidate shrinkage factors around absmax / (6 * gs) to minimize block-16 MSE!
    best_err = torch.full_like(bmax, float("inf"))
    best_sc_idx = torch.zeros_like(bmax, dtype=torch.int64)
    inv_gs6 = 1.0 / (6.0 * gs) if gs > 0.0 else 0.0

    for alpha in (0.82, 0.87, 0.91, 0.94, 0.97, 1.00, 1.03):
        req = (bmax * (inv_gs6 * alpha)).clamp(0.0, 448.0)
        # Nearest E4M3FN index via searchsorted
        idx = torch.searchsorted(e4m3_vals, req).clamp(0, 126)
        idx_prev = (idx - 1).clamp(0, 126)
        use_prev = (req - e4m3_vals[idx_prev]).abs() < (e4m3_vals[idx] - req).abs()
        idx = torch.where(use_prev, idx_prev, idx)

        sc_dec = (e4m3_vals[idx] * gs).unsqueeze(-1)  # [n, k//16, 1]
        inv = torch.where(sc_dec > 0.0, 1.0 / sc_dec, torch.zeros_like(sc_dec))
        qa = g_abs * inv
        # Exact E2M1 magnitude quantization thresholds: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
        mag = (
            (qa >= 0.25).to(torch.int64)
            + (qa >= 0.75).to(torch.int64)
            + (qa >= 1.25).to(torch.int64)
            + (qa >= 1.75).to(torch.int64)
            + (qa >= 2.50).to(torch.int64)
            + (qa >= 3.50).to(torch.int64)
            + (qa >= 5.00).to(torch.int64)
        )
        recon = E2M1_POS.to(device)[mag] * sc_dec
        err = ((g_abs - recon) ** 2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc_idx = torch.where(better, idx, best_sc_idx)

    # Final encode with best_sc_idx
    sc_dec = (e4m3_vals[best_sc_idx] * gs).unsqueeze(-1)
    inv = torch.where(sc_dec > 0.0, 1.0 / sc_dec, torch.zeros_like(sc_dec))
    qa = g_abs * inv
    mag = (
        (qa >= 0.25).to(torch.uint8)
        + (qa >= 0.75).to(torch.uint8)
        + (qa >= 1.25).to(torch.uint8)
        + (qa >= 1.75).to(torch.uint8)
        + (qa >= 2.50).to(torch.uint8)
        + (qa >= 3.50).to(torch.uint8)
        + (qa >= 5.00).to(torch.uint8)
    )
    sign = (g < 0.0).to(torch.uint8) << 3
    nib = (sign | mag).view(n, k // 2, 2)
    packed = (nib[:, :, 0] | (nib[:, :, 1] << 4)).contiguous()
    scales_u8 = best_sc_idx.to(torch.uint8).contiguous()

    # Measure RMS relative error
    recon = torch.where(g < 0.0, -E2M1_POS.to(device)[mag.to(torch.int64)], E2M1_POS.to(device)[mag.to(torch.int64)]) * sc_dec
    rel_mse = float(((g - recon) ** 2).sum() / (g ** 2).sum().clamp_min(1e-12))
    return packed.cpu().numpy().tobytes(), scales_u8.cpu().numpy().tobytes(), rel_mse


def write_sioq_shards(
    entries: List[Dict[str, Any]],
    out_dir: Path,
    abi: str = "sm70",
    max_shard_bytes: int = 16 * 1024 * 1024 * 1024,
) -> Dict[str, Any]:
    abi_enum, align = sp.ABI_SPECS[abi]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Partition into shards <= max_shard_bytes
    shards: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_bytes = 0
    for e in entries:
        nb = e["nbytes"]
        aligned_nb = ((nb + align - 1) // align) * align
        if cur and cur_bytes + aligned_nb > max_shard_bytes:
            shards.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(e)
        cur_bytes += aligned_nb
    if cur:
        shards.append(cur)

    shard_cnt = len(shards)
    weight_map: Dict[str, str] = {}
    total_size = 0
    all_wt_hasher = hashlib.sha256()

    for sidx, s_entries in enumerate(shards):
        sname = f"model-{sidx:05d}.sioq"
        spath = out_dir / sname
        tmp_path = out_dir / f".{sname}.tmp"

        tensor_cnt = len(s_entries) + 1  # +1 for __sioq_tensor_meta__
        table_offset = sp.SIOQ_HEADER_BYTES
        payload_offset = ((table_offset + tensor_cnt * sp.SIOQ_DESC_BYTES + align - 1) // align) * align

        descs: List[bytes] = []
        meta_doc: Dict[str, Any] = {
            "__metadata__": {
                "format": "sioq",
                "version": sp.SIOQ_VERSION_STR,
                "abi_name": abi,
                "recipe": "track-b1-plus-nvfp4-gdn-shared-e2m3-hc-qsa-lmhead",
            }
        }
        wt_hasher = hashlib.sha256()
        open_srcs: Dict[Path, Any] = {}

        try:
            with open(tmp_path, "wb") as out_f:
                out_f.write(b"\x00" * payload_offset)
                cur_off = payload_offset

                for e in s_entries:
                    weight_map[e["name"]] = sname
                    if "raw_bytes" in e:
                        data = e["raw_bytes"]
                    else:
                        p = e["src_path"]
                        if p not in open_srcs:
                            open_srcs[p] = open(p, "rb")
                        sf = open_srcs[p]
                        sf.seek(e["src_offset"])
                        data = sf.read(e["src_nbytes"])
                    assert len(data) == e["nbytes"]
                    out_f.write(data)
                    crc = sp.crc32c(data, 0)
                    wt_hasher.update(data)
                    all_wt_hasher.update(data)
                    rows, cols = sp._tensor_dims(e["shape"])
                    meta_doc[e["name"]] = {
                        "dtype": e["dtype"],
                        "shape": e["shape"],
                        "data_offsets": [cur_off, cur_off + len(data)],
                    }
                    descs.append(sp.pack_desc(
                        name=e["name"],
                        shard_index=sidx,
                        tier=e["tier"],
                        scale_mode=e["scale_mode"],
                        rate_q4=e["rate_q4"],
                        rows=rows,
                        cols=cols,
                        data_offset=cur_off,
                        data_bytes=len(data),
                        payload_crc32=crc,
                    ))
                    cur_off += len(data)
                    pad = ((cur_off + align - 1) // align) * align - cur_off
                    if pad:
                        out_f.write(b"\x00" * pad)
                        cur_off += pad

                # Append __sioq_tensor_meta__ AUX_BLOB (safetensors-compatible dict with absolute data_offsets!)
                meta_payload = json.dumps(meta_doc, separators=(",", ":")).encode("utf-8")
                out_f.write(meta_payload)
                meta_crc = sp.crc32c(meta_payload, 0)
                descs.append(sp.pack_desc(
                    name=sp.SIOQ_META_NAME,
                    shard_index=sidx,
                    tier=sp.SIOQ_TIER_AUX_BLOB,
                    scale_mode=sp.SIOQ_SCALE_NONE,
                    rate_q4=0,
                    rows=1,
                    cols=len(meta_payload),
                    data_offset=cur_off,
                    data_bytes=len(meta_payload),
                    payload_crc32=meta_crc,
                    reserved=b"\x00" * 8 + struct.pack("<BBB", sp.SIOQ_META_AUX_KIND, sp.SIOQ_META_AUX_VERSION, 0) + b"\x00" * 5,
                ))
                cur_off += len(meta_payload)
                pad = ((cur_off + align - 1) // align) * align - cur_off
                if pad:
                    out_f.write(b"\x00" * pad)
                    cur_off += pad

                wt_sha = wt_hasher.digest()
                hdr = sp.pack_header(
                    shard_index=sidx,
                    shard_count=shard_cnt,
                    tensor_count=tensor_cnt,
                    max_shard_bytes=max_shard_bytes,
                    tensor_table_offset=table_offset,
                    payload_offset=payload_offset,
                    payload_bytes=cur_off - payload_offset,
                    flags=sp.SIOQ_HDR_FLAG_WEIGHTS_SHA256 | sp.SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL,
                    source_sha256=b"\x00" * 32,
                    weights_sha256=wt_sha,
                    layout_abi=abi_enum,
                    payload_align_bytes=align,
                )
                out_f.seek(0)
                out_f.write(hdr)
                for d in descs:
                    out_f.write(d)
                out_f.flush()
                os.fsync(out_f.fileno())
            os.replace(tmp_path, spath)
            total_size += cur_off
            print(f"  Wrote {sname}: {cur_off / (1024**3):.2f} GiB ({tensor_cnt - 1} tensors), verifying CRC32C...", flush=True)
            sp.verify_sioq_shard(spath, expected_align=align)
            print(f"  Verified {sname} OK!", flush=True)
        finally:
            for f in open_srcs.values():
                f.close()

    index_doc = {
        "metadata": {
            "format": "sioq",
            "version": sp.SIOQ_VERSION_STR,
            "layout_abi": abi_enum,
            "abi_name": abi,
            "payload_align_bytes": align,
            "weights_sha256": all_wt_hasher.hexdigest(),
            "total_size": total_size,
            "recipe": "track-b1-plus-nvfp4-gdn-shared-e2m3-hc-qsa-lmhead",
        },
        "weight_map": weight_map,
    }
    (out_dir / "model.sioq.index.json").write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")
    return index_doc


def main() -> None:
    t0 = time.perf_counter()
    src_dir = Path("/models/volta-sioq/models/Qwen4-35B-A3B-SiOQ-7.6bpw-sm70")
    out_dir = Path("/models/volta-sioq/models/Qwen4-35B-A3B-SiOQ-4.5bpw-sm70")
    device = torch.device("cuda:0")

    print(f"Reading Track A source: {src_dir}", flush=True)
    src_tensors, _ = read_sioq_dir(src_dir)
    by_name = {t["name"]: t for t in src_tensors}
    print(f"Loaded {len(src_tensors)} tensors from Track A.", flush=True)

    # Identify Layers 1..38 GDN dense + shared_expert prefixes to convert from E2M3 -> MSE-calibrated NVFP4
    # Layers 0 and 39 stay E2M3; all 10 QSA layers (3,7,11,15,19,23,27,31,35,39) stay E2M3; HC & lm_head stay E2M3!
    in_proj_groups: Dict[int, List[str]] = {}
    single_targets: List[str] = []
    consumed_names = set()

    for L in range(1, 39):
        p_gdn = f"model.language_model.layers.{L}.linear_attn"
        if f"{p_gdn}.in_proj_qkv.weight" in by_name:
            parts = [f"{p_gdn}.in_proj_qkv", f"{p_gdn}.in_proj_z", f"{p_gdn}.in_proj_a", f"{p_gdn}.in_proj_b"]
            in_proj_groups[L] = parts
            for p in parts:
                consumed_names.add(f"{p}.weight")
                consumed_names.add(f"{p}.weight_scale")
            single_targets.append(f"{p_gdn}.out_proj")
            consumed_names.add(f"{p_gdn}.out_proj.weight")
            consumed_names.add(f"{p_gdn}.out_proj.weight_scale")
        p_sh = f"model.language_model.layers.{L}.mlp.shared_expert"
        for sub in ("gate_proj", "up_proj", "down_proj"):
            pref = f"{p_sh}.{sub}"
            if f"{pref}.weight" in by_name:
                single_targets.append(pref)
                consumed_names.add(f"{pref}.weight")
                consumed_names.add(f"{pref}.weight_scale")

    print(f"Converting {len(in_proj_groups)} GDN in_proj groups (shared scale_2) + {len(single_targets)} single projections -> MSE-optimal NVFP4...", flush=True)

    out_entries: List[Dict[str, Any]] = []
    # 1. Verbatim copy of all non-consumed tensors
    for t in src_tensors:
        if t["name"] in consumed_names:
            continue
        out_entries.append({
            "name": t["name"],
            "dtype": t["dtype"],
            "shape": t["shape"],
            "tier": t["tier"],
            "scale_mode": t["scale_mode"],
            "rate_q4": t["rate_q4"],
            "src_path": t["src_path"],
            "src_offset": t["src_offset"],
            "src_nbytes": t["src_nbytes"],
            "nbytes": t["src_nbytes"],
        })

    def add_nvfp4(prefix: str, n: int, k: int, codes: bytes, scales: bytes, gs: float) -> None:
        out_entries.append({
            "name": f"{prefix}.weight",
            "dtype": "U8",
            "shape": [n, k // 2],
            "tier": sp.SIOQ_TIER_NATIVE_NVFP4,
            "scale_mode": sp.SIOQ_SCALE_NONE,
            "rate_q4": 64,
            "raw_bytes": codes,
            "nbytes": len(codes),
        })
        out_entries.append({
            "name": f"{prefix}.weight_scale",
            "dtype": "F8_E4M3",
            "shape": [n, k // 16],
            "tier": sp.SIOQ_TIER_NATIVE_FP8_E4M3,
            "scale_mode": sp.SIOQ_SCALE_NONE,
            "rate_q4": 0,
            "raw_bytes": scales,
            "nbytes": len(scales),
        })
        gs_bytes = struct.pack("<f", float(gs))
        out_entries.append({
            "name": f"{prefix}.weight_scale_2",
            "dtype": "F32",
            "shape": [],
            "tier": sp.SIOQ_TIER_NATIVE_FP32,
            "scale_mode": sp.SIOQ_SCALE_NONE,
            "rate_q4": 0,
            "raw_bytes": gs_bytes,
            "nbytes": 4,
        })

    mses: List[float] = []
    saved_bytes = 0

    # 2. Joint GDN in_proj groups (shared weight_scale_2 so TensorFold fuses into 1 contiguous QPN2 projection!)
    for L, parts in sorted(in_proj_groups.items()):
        mats = []
        joint_amax = 0.0
        for pref in parts:
            tw = by_name[f"{pref}.weight"]
            ts = by_name[f"{pref}.weight_scale"]
            n = tw["shape"][0]
            k = ts["shape"][1] * 32
            w_f32 = dequant_e2m3_gpu(read_bytes(tw), read_bytes(ts), n, k, device)
            joint_amax = max(joint_amax, float(w_f32.abs().max()))
            mats.append((pref, n, k, w_f32, tw["src_nbytes"] + ts["src_nbytes"]))
        gs = joint_amax / (6.0 * 448.0) if joint_amax > 0.0 else 1.0
        for pref, n, k, w_f32, old_b in mats:
            codes, scales, rel_mse = quantize_nvfp4_mse_gpu(w_f32, gs, device)
            mses.append(rel_mse)
            add_nvfp4(pref, n, k, codes, scales, gs)
            saved_bytes += old_b - (len(codes) + len(scales) + 4)

    # 3. Single GDN out_proj & shared_expert projections
    for pref in single_targets:
        tw = by_name[f"{pref}.weight"]
        ts = by_name[f"{pref}.weight_scale"]
        n = tw["shape"][0]
        k = ts["shape"][1] * 32
        w_f32 = dequant_e2m3_gpu(read_bytes(tw), read_bytes(ts), n, k, device)
        amax = float(w_f32.abs().max())
        gs = amax / (6.0 * 448.0) if amax > 0.0 else 1.0
        codes, scales, rel_mse = quantize_nvfp4_mse_gpu(w_f32, gs, device)
        mses.append(rel_mse)
        add_nvfp4(pref, n, k, codes, scales, gs)
        saved_bytes += (tw["src_nbytes"] + ts["src_nbytes"]) - (len(codes) + len(scales) + 4)

    print(f"Quantized {len(mses)} tensors on GPU 0 in {time.perf_counter() - t0:.1f}s | mean rel_MSE={np.mean(mses):.5f} max={np.max(mses):.5f} | dense savings={saved_bytes / (1024**2):.1f} MiB", flush=True)

    # Write shards & verify CRC32C
    idx = write_sioq_shards(out_entries, out_dir, abi="sm70")

    # Copy metadata / tokenizer files from src_dir
    converted_prefs = set(single_targets)
    for parts in in_proj_groups.values():
        converted_prefs.update(parts)

    for item in src_dir.iterdir():
        if item.name.endswith(".sioq") or item.name in ("model.sioq.index.json", "SHA256SUMS", "README.md"):
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    # Update config.json quantization_config.quantized_layers for every NVFP4-converted projection!
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ql = cfg.get("quantization_config", {}).get("quantized_layers", {})
    updated_ql = 0
    for pref in sorted(converted_prefs):
        ql[pref] = {"quant_algo": "NVFP4", "group_size": 16}
        updated_ql += 1
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Updated config.json quantized_layers: {updated_ql} projections -> NVFP4/16", flush=True)

    print(f"DONE! Track B1+ packed at {out_dir} in {time.perf_counter() - t0:.1f}s (total={idx['metadata']['total_size'] / (1024**3):.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
