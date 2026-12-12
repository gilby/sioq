#!/usr/bin/env python3
"""
Pack Qwen4-35B-A3B AWQ/Saliency-Calibrated 4.6 bpw SiOQ for Volta sm_70:
  - Source BF16 dense weights: RadixArk-Qwen4-35B-A3B-NVFP4 (lossless 16-bit BF16, zero double-quant!)
  - Base SiOQ container: Qwen4-35B-A3B-SiOQ-7.6bpw-sm70 (verbatim 40x256 routed NVFP4 experts,
    PLE n-gram table, HC, lm_head, Layers 0 & 39, all 10 QSA layers, AND all GDN in_proj_{a,b} in E2M3!)
  - Quantizes ONLY Layers 1..38:
      * linear_attn.in_proj_qkv, linear_attn.in_proj_z (each with its OWN optimal weight_scale_2!)
      * linear_attn.out_proj
      * mlp.shared_expert.{gate_proj, up_proj, down_proj}
    using activation/norm-saliency weighted Joint Global-Scale + Fine Block-16 E4M3FN MSE-optimal NVFP4!
  - Writes canonical SIOQ0001 v0.8.0 (layout_abi=6, align=4096) with hardware SSE4.2 CRC32C verification.
"""
from __future__ import annotations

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
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sioq_pack_safetensors as sp
from pack_qwen4_b1plus import E2M1_POS, E4M3_POS, read_sioq_dir, write_sioq_shards


class SafetensorsReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.wm: Dict[str, str] = idx["weight_map"]
        self.handles: Dict[str, Any] = {}

    def get_f32(self, name: str, device: torch.device) -> torch.Tensor:
        fname = self.wm[name]
        if fname not in self.handles:
            self.handles[fname] = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")
        return self.handles[fname].get_tensor(name).to(device=device, dtype=torch.float32)


@torch.no_grad()
def quantize_nvfp4_saliency_gpu(
    w_f32: torch.Tensor,
    saliency: torch.Tensor,
    device: torch.device,
) -> Tuple[bytes, bytes, float, float]:
    """
    Joint global-scale + fine block-16 E4M3FN NVFP4 quantizer minimizing
    saliency-weighted output reconstruction error sum_k s_k^2 * (W_ik - What_ik)^2.
    """
    n, k = w_f32.shape
    assert k % 16 == 0
    g = w_f32.view(n, k // 16, 16)
    g_abs = g.abs()
    bmax = g_abs.amax(dim=-1)  # [n, k//16]
    sw2 = (saliency.to(device=device, dtype=torch.float32) ** 2).view(1, k // 16, 16)

    e4m3_vals = E4M3_POS.to(device)
    e2m1_vals = E2M1_POS.to(device)
    amax = float(g_abs.max())
    base_gs = amax / (6.0 * 448.0) if amax > 0.0 else 1.0

    best_total_err = float("inf")
    best_gs = base_gs
    best_sc_idx_final = None

    # Coarse-to-fine search over global scale (allows tiny outlier blocks to clip slightly so 99.9% of blocks get finer E4M3FN resolution!)
    for gs_mult in (0.72, 0.82, 0.90, 0.96, 1.00):
        gs = base_gs * gs_mult
        inv_gs6 = 1.0 / (6.0 * gs) if gs > 0.0 else 0.0
        best_blk_err = torch.full_like(bmax, float("inf"))
        best_blk_idx = torch.zeros_like(bmax, dtype=torch.int64)

        for alpha in (0.80, 0.85, 0.89, 0.93, 0.96, 0.985, 1.00, 1.02, 1.05):
            req = (bmax * (inv_gs6 * alpha)).clamp(0.0, 448.0)
            idx = torch.searchsorted(e4m3_vals, req).clamp(0, 126)
            idx_prev = (idx - 1).clamp(0, 126)
            use_prev = (req - e4m3_vals[idx_prev]).abs() < (e4m3_vals[idx] - req).abs()
            idx = torch.where(use_prev, idx_prev, idx)

            sc_dec = (e4m3_vals[idx] * gs).unsqueeze(-1)
            inv = torch.where(sc_dec > 0.0, 1.0 / sc_dec, torch.zeros_like(sc_dec))
            qa = g_abs * inv
            mag = (
                (qa >= 0.25).to(torch.int64)
                + (qa >= 0.75).to(torch.int64)
                + (qa >= 1.25).to(torch.int64)
                + (qa >= 1.75).to(torch.int64)
                + (qa >= 2.50).to(torch.int64)
                + (qa >= 3.50).to(torch.int64)
                + (qa >= 5.00).to(torch.int64)
            )
            recon = e2m1_vals[mag] * sc_dec
            err = (((g_abs - recon) ** 2) * sw2).sum(dim=-1)
            better = err < best_blk_err
            best_blk_err = torch.where(better, err, best_blk_err)
            best_blk_idx = torch.where(better, idx, best_blk_idx)

        tot_err = float(best_blk_err.sum())
        if tot_err < best_total_err:
            best_total_err = tot_err
            best_gs = gs
            best_sc_idx_final = best_blk_idx

    # Final encode using best_gs and best_sc_idx_final
    sc_dec = (e4m3_vals[best_sc_idx_final] * best_gs).unsqueeze(-1)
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
    scales_u8 = best_sc_idx_final.to(torch.uint8).contiguous()

    denom = float(((g ** 2) * sw2).sum().clamp_min(1e-12))
    rel_w_mse = best_total_err / denom
    return packed.cpu().numpy().tobytes(), scales_u8.cpu().numpy().tobytes(), best_gs, rel_w_mse


def main() -> None:
    t0 = time.perf_counter()
    base_sioq_dir = Path("/models/volta-sioq/models/Qwen4-35B-A3B-SiOQ-7.6bpw-sm70")
    bf16_dir = Path("/models/volta-sioq/ref-bench/models/RadixArk-Qwen4-35B-A3B-NVFP4")
    out_dir = Path("/models/volta-sioq/models/Qwen4-35B-A3B-SiOQ-4.6bpw-sm70")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    device = torch.device("cuda:0")
    print(f"Packing AWQ/Saliency-Calibrated 4.6 bpw SiOQ -> {out_dir} on {torch.cuda.get_device_name(device)}", flush=True)

    src_tensors, _ = read_sioq_dir(base_sioq_dir)
    by_name = {t["name"]: t for t in src_tensors}
    bf16 = SafetensorsReader(bf16_dir)

    # Targets: Layers 1..38 ONLY:
    #   - GDN in_proj_qkv, in_proj_z, out_proj (KEEP in_proj_a & in_proj_b in E2M3!)
    #   - Shared expert gate_proj, up_proj, down_proj
    target_prefixes: List[Tuple[int, str, str]] = []
    for L in range(1, 39):
        if (L + 1) % 4 != 0:  # GDN linear layer (30 total; 29 in 1..38)
            for sub in ("in_proj_qkv", "in_proj_z", "out_proj"):
                pref = f"model.language_model.layers.{L}.linear_attn.{sub}"
                if f"{pref}.weight" in by_name:
                    target_prefixes.append((L, sub, pref))
        for sub in ("gate_proj", "up_proj", "down_proj"):
            pref = f"model.language_model.layers.{L}.mlp.shared_expert.{sub}"
            if f"{pref}.weight" in by_name:
                target_prefixes.append((L, sub, pref))

    replace_tensor_names = set()
    for _, _, pref in target_prefixes:
        replace_tensor_names.add(f"{pref}.weight")
        replace_tensor_names.add(f"{pref}.weight_scale")

    out_entries: List[Dict[str, Any]] = []
    for t in src_tensors:
        if t["name"] in replace_tensor_names:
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
        out_entries.append({
            "name": f"{prefix}.weight_scale_2",
            "dtype": "F32",
            "shape": [],
            "tier": sp.SIOQ_TIER_NATIVE_FP32,
            "scale_mode": sp.SIOQ_SCALE_NONE,
            "rate_q4": 0,
            "raw_bytes": struct.pack("<f", float(gs)),
            "nbytes": 4,
        })

    mses: List[float] = []
    saved_bytes = 0

    for L, sub, pref in target_prefixes:
        w_f32 = bf16.get_f32(f"{pref}.weight", device)
        n, k = w_f32.shape

        # Compute input-channel saliency s_k (Hessian-diagonal / AWQ proxy)
        if sub in ("in_proj_qkv", "in_proj_z"):
            hc_n = bf16.get_f32(f"model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight", device)
            s_k = hc_n.view(4, 2048).pow(2).mean(dim=0).sqrt().clamp_min(0.1)
        elif sub == "out_proj":
            gn = bf16.get_f32(f"model.language_model.layers.{L}.linear_attn.norm.weight", device)
            s_k = gn.abs().repeat(k // gn.numel()).clamp_min(0.1)
        elif sub in ("gate_proj", "up_proj"):
            hc_n = bf16.get_f32(f"model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight", device)
            s_k = hc_n.view(4, 2048).pow(2).mean(dim=0).sqrt().clamp_min(0.1)
        elif sub == "down_proj":
            wg = bf16.get_f32(f"model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight", device)
            wu = bf16.get_f32(f"model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight", device)
            s_k = (wg.pow(2).mean(dim=1).sqrt() * wu.pow(2).mean(dim=1).sqrt()).clamp_min(1e-3)
            s_k = s_k / s_k.mean()
        else:
            s_k = torch.ones(k, device=device, dtype=torch.float32)

        codes, scales, gs, rel_w_mse = quantize_nvfp4_saliency_gpu(w_f32, s_k, device)
        mses.append(rel_w_mse)
        old_b = by_name[f"{pref}.weight"]["src_nbytes"] + by_name[f"{pref}.weight_scale"]["src_nbytes"]
        saved_bytes += old_b - (len(codes) + len(scales) + 4)
        add_nvfp4(pref, n, k, codes, scales, gs)

    print(
        f"Quantized {len(mses)} BF16 dense tensors on GPU in {time.perf_counter() - t0:.1f}s | "
        f"mean weighted rel_MSE={np.mean(mses):.5f} max={np.max(mses):.5f} | "
        f"dense savings={saved_bytes / (1024**2):.1f} MiB",
        flush=True,
    )

    idx = write_sioq_shards(out_entries, out_dir, abi="sm70")

    for item in base_sioq_dir.iterdir():
        if item.name.endswith(".sioq") or item.name in ("model.sioq.index.json", "SHA256SUMS", "README.md"):
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ql = cfg.get("quantization_config", {}).get("quantized_layers", {})
    for _, _, pref in target_prefixes:
        ql[pref] = {"quant_algo": "NVFP4", "group_size": 16}
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Updated config.json: {len(target_prefixes)} projections -> NVFP4/16 (in_proj_a/b kept E2M3!)", flush=True)
    print(f"DONE! {out_dir} total={idx['metadata']['total_size'] / (1024**3):.2f} GiB in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
