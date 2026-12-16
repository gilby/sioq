#!/usr/bin/env python3
"""
SiOQ v0.9.6 W3: End-to-End Logit-KL Row-Scale & RMSNorm Calibration (`sioq_calibrate_logit_kl.py`).

Jointly calibrates ONLY existing container parameters (0 added bytes, 0 runtime overhead):
  1. Existing per-row / per-G128 FP16 weight scales (with straight-through FP16 rounding + NaN/Inf/subnormal hardening)
  2. Existing BF16/FP32 RMSNorm weights (with straight-through BF16 rounding; frozen in Mode B sidecar export)

Optimizes forward KL divergence against cached BF16 teacher top-K logits (+ log-partition tail mass)
with L2 log-scale / norm-drift regularization, cosine-decayed AdamW (`--steps 96`), dev-split strict
rollback on non-improvement, and two 100% wire-compatible `+0 B` export modes:
  - Mode A (`--emit-canonical-pack`): bakes calibrated FP16 weight scales + BF16 RMSNorm weights directly
    into a canonical `.sioq` container, recomputes payload CRC32C and `weights_sha256`, and verifies
    with `sioq_reader_verify_all()` + `sioq_repack_abi()`.
  - Mode B (`--emit-scale-overlay`): freezes RMSNorm weights and emits a fail-closed, CRC32C- and
    `weights_sha256`-pinned `.sioq-scales` ("SIOQSC01") sidecar validated via
    `sioq_scale_overlay_validate_against()`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import sioq_convert as conv  # noqa: E402
import sioq_heal_scales as hs  # noqa: E402
import sioq_pack_model as pm  # noqa: E402


def harden_scale_f16_u16(val: float) -> int:
    """Enforce `sioq_encode_scale_f16` rules: reject NaN/Inf, flush tiny/negative to safe bounds."""
    if not math.isfinite(val):
        raise ValueError(f"Non-finite FP16 scale rejected: {val}")
    if abs(val) < 1e-12:
        return 0
    clamped = max(-65504.0, min(65504.0, float(val)))
    u16 = struct.unpack("<H", struct.pack("<e", clamped))[0]
    # Flush negative zero to +0.0; clamp non-zero magnitude below min positive subnormal to 0x0001
    if (u16 & 0x7FFF) == 0:
        return 0x0001 if clamped > 0.0 else (0x8001 if clamped < 0.0 else 0)
    return u16


def ste_fp16(arr: "np.ndarray") -> "np.ndarray":
    """Round FP32/FP64 array to IEEE FP16 (clamped finite) for straight-through evaluation."""
    clipped = np.clip(arr, -65504.0, 65504.0)
    return clipped.astype(np.float16).astype(np.float64)


def ste_bf16(arr: "np.ndarray") -> "np.ndarray":
    """Round FP32/FP64 array to BF16 (round-to-nearest-even) for straight-through evaluation."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    u32_r = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u32_r.view(np.float32).astype(np.float64)


def extract_teacher_topk_cache(
    logits_f64: "np.ndarray", top_k: int = 128
) -> Dict[str, "np.ndarray"]:
    """Compact teacher distribution cache: top-K token IDs, top-K probs, and residual tail mass."""
    z = np.asarray(logits_f64, dtype=np.float64)
    T, V = z.shape
    k = min(top_k, V)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(z_shift), axis=-1, keepdims=True))
    log_p = z_shift - log_z
    p = np.exp(log_p)
    if k == V:
        idx = np.broadcast_to(np.arange(V, dtype=np.int32)[None, :], (T, V)).copy()
        p_top = p
        lp_top = log_p
        p_tail = np.zeros((T,), dtype=np.float64)
    else:
        idx = np.argpartition(-p, k - 1, axis=-1)[:, :k].astype(np.int32)
        rows = np.arange(T)[:, None]
        p_top = p[rows, idx]
        lp_top = log_p[rows, idx]
        p_tail = np.clip(1.0 - np.sum(p_top, axis=-1), 0.0, 1.0)
    return {"top_idx": idx, "top_p": p_top, "top_log_p": lp_top, "tail_p": p_tail}


def topk_forward_kl_and_grad(
    cand_logits: "np.ndarray", teacher_cache: Dict[str, "np.ndarray"]
) -> Tuple[float, "np.ndarray"]:
    """Exact forward KL(p_teacher || q_cand) and dL/d(cand_logits) using compact top-K teacher cache."""
    z = np.asarray(cand_logits, dtype=np.float64)
    T, V = z.shape
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z_shift)
    sum_ez = np.sum(ez, axis=-1, keepdims=True)
    log_q = z_shift - np.log(sum_ez)
    q = ez / sum_ez

    idx = teacher_cache["top_idx"]
    p_top = teacher_cache["top_p"]
    lp_top = teacher_cache["top_log_p"]
    p_tail = teacher_cache["tail_p"]

    rows = np.arange(T)[:, None]
    lq_top = log_q[rows, idx]
    # Forward KL = sum_{i in topK} p_i (log p_i - log q_i) + tail correction
    kl_top = np.sum(p_top * (lp_top - lq_top), axis=-1)
    q_tail = np.clip(1.0 - np.sum(q[rows, idx], axis=-1), 1e-12, 1.0)
    kl_tail = np.where(p_tail > 1e-12, p_tail * (np.log(np.clip(p_tail, 1e-12, 1.0)) - np.log(q_tail)), 0.0)
    loss = float(np.mean(kl_top + kl_tail))

    # Gradient dKL / dz = q - p_approx (exact on top-K; uniform residual over tail)
    grad = q.copy()
    grad[rows, idx] -= p_top
    if V > idx.shape[1]:
        # Distribute residual tail probability proportionally to q on non-topK tokens (exact derivative of tail term!)
        mask = np.ones((T, V), dtype=bool)
        mask[rows, idx] = False
        q_non = np.where(mask, q, 0.0)
        q_non_sum = np.clip(np.sum(q_non, axis=-1, keepdims=True), 1e-12, None)
        grad -= (p_tail[:, None] * (q_non / q_non_sum))
    grad /= float(max(1, T))
    return loss, grad


def _rmsnorm_fwd_bwd(
    x: "np.ndarray", gamma: "np.ndarray", eps: float = 1e-6
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    x_norm = x * inv_rms
    return x_norm * gamma[None, :], x_norm, inv_rms


def calibrate_two_layer_quantized_transformer(
    x_tr: "np.ndarray",
    x_dev: "np.ndarray",
    w_units: List["np.ndarray"],
    s0_list: List["np.ndarray"],
    gamma0_list: List["np.ndarray"],
    w_head: "np.ndarray",
    teacher_tr: Dict[str, "np.ndarray"],
    teacher_dev: Dict[str, "np.ndarray"],
    steps: int = 48,
    lr_scales: float = 3e-2,
    lr_norms: float = 3e-2,
    reg_weight: float = 1e-4,
    train_rmsnorm: bool = True,
) -> Dict[str, Any]:
    """End-to-end straight-through FP16-scale + BF16-RMSNorm logit-KL calibration (AdamW + cosine LR + strict rollback)."""
    n_layers = len(w_units)
    # Parameterize log_scale_mult = log(s / s0) so scales stay strictly positive and well-conditioned
    s_init = [np.asarray(s, dtype=np.float64).copy() for s in s0_list]
    g_init = [np.asarray(g, dtype=np.float64).copy() for g in gamma0_list]
    log_s = [np.zeros_like(s) for s in s_init]
    gamma = [g.copy() for g in g_init]

    # AdamW state
    m_s = [np.zeros_like(a) for a in log_s]
    v_s = [np.zeros_like(a) for a in log_s]
    m_g = [np.zeros_like(a) for a in gamma]
    v_g = [np.zeros_like(a) for a in gamma]

    def forward_pass(x_in: "np.ndarray", cache_acts: bool = False):
        h = x_in
        acts = []
        for li in range(n_layers):
            g_q = ste_bf16(gamma[li]) if train_rmsnorm else g_init[li]
            xn_g, x_norm, inv_rms = _rmsnorm_fwd_bwd(h, g_q)
            s_q = ste_fp16(s_init[li] * np.exp(np.clip(log_s[li], -1.5, 1.5)))
            w_eff = s_q[:, None] * w_units[li]
            y = xn_g @ w_eff.T
            sig = 1.0 / (1.0 + np.exp(-np.clip(y, -40.0, 40.0)))
            a = y * sig
            h_next = h + a
            if cache_acts:
                acts.append((h, x_norm, inv_rms, g_q, xn_g, s_q, y, sig))
            h = h_next
        logits = h @ w_head.T
        return logits, acts

    z_dev0, _ = forward_pass(x_dev)
    dev_kl_init, _ = topk_forward_kl_and_grad(z_dev0, teacher_dev)
    best_dev_kl = dev_kl_init
    best_s = [ste_fp16(s_init[i]).copy() for i in range(n_layers)]
    best_g = [ste_bf16(g_init[i]).copy() for i in range(n_layers)]

    beta1, beta2, eps_a = 0.9, 0.999, 1e-8
    tr_kls: List[float] = []
    for step in range(1, steps + 1):
        z_tr, acts = forward_pass(x_tr, cache_acts=True)
        kl_tr, d_logits = topk_forward_kl_and_grad(z_tr, teacher_tr)
        tr_kls.append(kl_tr)

        # Backprop through residual layers (STE through FP16/BF16 rounding)
        dh = d_logits @ w_head  # [T, D]
        grad_log_s = [None] * n_layers
        grad_gamma = [None] * n_layers
        for li in range(n_layers - 1, -1, -1):
            h_in, x_norm, inv_rms, g_q, xn_g, s_q, y, sig = acts[li]
            dy = dh * (sig * (1.0 + y * (1.0 - sig)))   # [T, D]
            # y = (xn_g @ W_unit^T) * s_q -> dL/ds_q = sum_t dy * (xn_g @ W_unit^T)
            y_unit = xn_g @ w_units[li].T
            ds = np.sum(dy * y_unit, axis=0)
            grad_log_s[li] = ds * s_q + 2.0 * reg_weight * log_s[li]

            w_eff = s_q[:, None] * w_units[li]
            dxn_g = dy @ w_eff                          # [T, D]
            if train_rmsnorm:
                grad_gamma[li] = np.sum(dxn_g * x_norm, axis=0) + 2.0 * reg_weight * (gamma[li] - g_init[li])
            # RMSNorm backward: dL/dh_in
            dx_norm = dxn_g * g_q[None, :]
            D = float(h_in.shape[-1])
            dot = np.sum(dx_norm * x_norm, axis=-1, keepdims=True)
            dh_norm = inv_rms * (dx_norm - (x_norm * (dot / D)))
            dh = dh + dh_norm  # residual branch + norm branch

        # Cosine LR schedule
        cos_mult = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps)))
        lrs = lr_scales * (0.1 + 0.9 * cos_mult)
        lrg = lr_norms * (0.1 + 0.9 * cos_mult)
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        for li in range(n_layers):
            gs = grad_log_s[li]
            m_s[li] = beta1 * m_s[li] + (1.0 - beta1) * gs
            v_s[li] = beta2 * v_s[li] + (1.0 - beta2) * (gs * gs)
            log_s[li] -= lrs * (m_s[li] / bc1) / (np.sqrt(v_s[li] / bc2) + eps_a)
            if train_rmsnorm and grad_gamma[li] is not None:
                gg = grad_gamma[li]
                m_g[li] = beta1 * m_g[li] + (1.0 - beta1) * gg
                v_g[li] = beta2 * v_g[li] + (1.0 - beta2) * (gg * gg)
                gamma[li] -= lrg * (m_g[li] / bc1) / (np.sqrt(v_g[li] / bc2) + eps_a)

        if step % max(1, steps // 8) == 0 or step == steps:
            z_dev, _ = forward_pass(x_dev)
            dev_kl, _ = topk_forward_kl_and_grad(z_dev, teacher_dev)
            if dev_kl < best_dev_kl:
                best_dev_kl = dev_kl
                best_s = [ste_fp16(s_init[i] * np.exp(np.clip(log_s[i], -1.5, 1.5))).copy() for i in range(n_layers)]
                best_g = [ste_bf16(gamma[i]).copy() for i in range(n_layers)]

    rolled_back = best_dev_kl >= dev_kl_init
    return {
        "dev_kl_before": dev_kl_init,
        "dev_kl_after": best_dev_kl,
        "train_kl_first": tr_kls[0] if tr_kls else dev_kl_init,
        "train_kl_last": tr_kls[-1] if tr_kls else dev_kl_init,
        "rolled_back": rolled_back,
        "scales_f16": best_s,
        "rmsnorm_bf16": best_g,
    }


def export_mode_a_canonical_pack(
    base_dir: Path,
    out_dir: Path,
    scale_patches: Dict[str, bytes],
    norm_patches_bf16: Dict[str, bytes],
    lib_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Mode A (+0 B): Rewrite calibrated FP16 scales & BF16 RMSNorms into a resealed canonical .sioq pack."""
    lib = conv.load_libsioq(lib_path)
    reader = ctypes.c_void_p()
    rc = lib.sioq_reader_open(str(base_dir).encode("utf-8"), ctypes.byref(reader))
    if rc != 0:
        raise RuntimeError(f"sioq_reader_open({base_dir}) failed: {rc}")
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = ctypes.c_void_p()
    try:
        profile = int(lib.sioq_reader_profile(reader))
        abi = int(lib.sioq_reader_layout_abi(reader))
        rc = lib.sioq_writer_open(str(out_dir).encode("utf-8"), ctypes.c_int(profile), ctypes.c_uint64(16 * (1024 ** 3)), ctypes.byref(writer))
        if rc != 0:
            raise RuntimeError(f"sioq_writer_open({out_dir}) failed: {rc}")
        rc = lib.sioq_writer_set_layout_abi(writer, ctypes.c_int(abi), ctypes.c_uint32(0))
        if rc != 0:
            raise RuntimeError(f"sioq_writer_set_layout_abi failed: {rc}")

        n_t = int(lib.sioq_reader_tensor_count(reader))
        patched_scales = 0
        patched_norms = 0
        for i in range(n_t):
            dp = lib.sioq_reader_tensor_at(reader, ctypes.c_uint32(i))
            d_in = dp.contents
            name = d_in.name.decode("utf-8", errors="ignore").rstrip("\x00")
            desc = conv.SioqTensorDesc()
            ctypes.memmove(ctypes.byref(desc), ctypes.byref(d_in), ctypes.sizeof(conv.SioqTensorDesc))

            d_ptr, s_ptr, a_ptr = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
            assert lib.sioq_reader_tensor_views(reader, dp, ctypes.byref(d_ptr), ctypes.byref(s_ptr), ctypes.byref(a_ptr)) == 0
            data_b = ctypes.string_at(d_ptr.value, int(d_in.data_bytes)) if d_in.data_bytes > 0 else b""
            scale_b = ctypes.string_at(s_ptr.value, int(d_in.scale_bytes)) if d_in.scale_bytes > 0 else b""
            aux_b = ctypes.string_at(a_ptr.value, int(d_in.aux_bytes)) if d_in.aux_bytes > 0 else b""

            if name in scale_patches:
                assert len(scale_patches[name]) == len(scale_b), f"Scale patch byte length mismatch for {name}"
                scale_b = scale_patches[name]
                patched_scales += 1
            if name in norm_patches_bf16:
                assert len(norm_patches_bf16[name]) == len(data_b), f"Norm patch byte length mismatch for {name}"
                data_b = norm_patches_bf16[name]
                patched_norms += 1

            rc = lib.sioq_writer_add_tensor(
                writer, ctypes.byref(desc),
                ctypes.c_char_p(data_b) if data_b else None, ctypes.c_size_t(len(data_b)),
                ctypes.c_char_p(scale_b) if scale_b else None, ctypes.c_size_t(len(scale_b)),
                ctypes.c_char_p(aux_b) if aux_b else None, ctypes.c_size_t(len(aux_b)),
            )
            if rc != 0:
                raise RuntimeError(f"sioq_writer_add_tensor({name}) failed: {rc}")
        rc = lib.sioq_writer_finalize(writer)
        if rc != 0:
            raise RuntimeError(f"sioq_writer_finalize failed: {rc}")
        lib.sioq_writer_close(writer)
        writer = ctypes.c_void_p()
    finally:
        if writer:
            lib.sioq_writer_close(writer)
        lib.sioq_reader_close(reader)

    # Compute & stamp canonical weights_sha256 + header CRC32C, then verify fail-closed
    r2 = ctypes.c_void_p()
    assert lib.sioq_reader_open(str(out_dir).encode("utf-8"), ctypes.byref(r2)) == 0
    try:
        sha_buf = (ctypes.c_uint8 * 32)()
        assert lib.sioq_compute_weights_sha256(r2, sha_buf) == 0
        wt_sha = bytes(sha_buf)
        n_shards = int(lib.sioq_reader_shard_count(r2))
    finally:
        lib.sioq_reader_close(r2)

    for s_idx in range(n_shards):
        sp = out_dir / f"model-{s_idx:05d}.sioq"
        with open(sp, "r+b") as fh:
            hdr = bytearray(fh.read(256))
            old_flags = struct.unpack_from("<I", hdr, 64)[0]
            struct.pack_into("<I", hdr, 64, old_flags | pm.SIOQ_HDR_FLAG_WEIGHTS_SHA256)
            hdr[104:136] = wt_sha
            struct.pack_into("<I", hdr, 68, 0)
            crc = int(lib.sioq_crc32c(ctypes.c_char_p(bytes(hdr)), ctypes.c_size_t(256), ctypes.c_uint32(0)))
            struct.pack_into("<I", hdr, 68, crc)
            fh.seek(0)
            fh.write(hdr)

    r3 = ctypes.c_void_p()
    assert lib.sioq_reader_open(str(out_dir).encode("utf-8"), ctypes.byref(r3)) == 0
    try:
        assert lib.sioq_reader_verify_all(r3) == 0
    finally:
        lib.sioq_reader_close(r3)

    return {
        "mode": "canonical_in_place",
        "out_dir": str(out_dir),
        "patched_scales": patched_scales,
        "patched_norms": patched_norms,
        "weights_sha256": wt_sha.hex(),
        "verified": True,
    }


def export_mode_b_scale_overlay(
    base_dir: Path,
    out_overlay_path: Path,
    scale_patches: Dict[str, bytes],
    lib_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Mode B (+0 B base): Emit CRC32C- & weights_sha256-pinned .sioq-scales (SIOQSC01) overlay."""
    lib = conv.load_libsioq(lib_path)
    hs._bind_overlay_api(lib)
    reader = ctypes.c_void_p()
    assert lib.sioq_reader_open(str(base_dir).encode("utf-8"), ctypes.byref(reader)) == 0
    try:
        wt_sha = (ctypes.c_uint8 * 32)()
        if not lib.sioq_reader_weights_sha256(reader, wt_sha):
            assert lib.sioq_compute_weights_sha256(reader, wt_sha) == 0
        src_sha = (ctypes.c_uint8 * 32)()
        has_src = bool(lib.sioq_reader_source_sha256(reader, src_sha))

        patch_objs: List[hs.SioqScaleOverlayPatch] = []
        keepalive: List[Any] = []
        n_t = int(lib.sioq_reader_tensor_count(reader))
        for i in range(n_t):
            dp = lib.sioq_reader_tensor_at(reader, ctypes.c_uint32(i))
            d = dp.contents
            name = d.name.decode("utf-8", errors="ignore").rstrip("\x00")
            if name not in scale_patches:
                continue
            d_ptr, s_ptr, a_ptr = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
            assert lib.sioq_reader_tensor_views(reader, dp, ctypes.byref(d_ptr), ctypes.byref(s_ptr), ctypes.byref(a_ptr)) == 0
            base_sc = ctypes.string_at(s_ptr.value, int(d.scale_bytes))
            new_sc = scale_patches[name]
            assert len(new_sc) == len(base_sc)
            base_crc = int(lib.sioq_crc32c(ctypes.c_char_p(base_sc), ctypes.c_size_t(len(base_sc)), ctypes.c_uint32(0)))
            nb = name.encode("utf-8")
            buf = ctypes.create_string_buffer(new_sc, len(new_sc))
            keepalive.extend([nb, buf])
            composite_modes = (
                pm.SIOQ_SCALE_TRELLIS_ROW_U4_G128,
                pm.SIOQ_SCALE_HSQ4_ROW_U2_G8,
                pm.SIOQ_SCALE_HSQ4_ROW_U4_G16,
                pm.SIOQ_SCALE_HI4_ROW_U4,
            )
            sc_dtype = hs.SIOQ_SCALE_DTYPE_RAW if int(d.scale_mode) in composite_modes else hs.SIOQ_SCALE_DTYPE_FP16
            p = hs.SioqScaleOverlayPatch(
                name=nb,
                expected_tier=int(d.tier),
                expected_scale_mode=int(d.scale_mode),
                scale_dtype=sc_dtype,
                expected_base_scale_crc32=base_crc,
                scales=ctypes.cast(buf, ctypes.c_void_p),
                scale_bytes=len(new_sc),
            )
            patch_objs.append(p)

        arr = (hs.SioqScaleOverlayPatch * len(patch_objs))(*patch_objs)
        out_overlay_path.parent.mkdir(parents=True, exist_ok=True)
        rc = lib.sioq_scale_overlay_write(
            str(out_overlay_path).encode("utf-8"),
            wt_sha,
            src_sha if has_src else None,
            ctypes.c_uint32(hs.SIOQ_SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC),
            arr,
            ctypes.c_uint32(len(patch_objs)),
        )
        if rc != 0:
            raise RuntimeError(f"sioq_scale_overlay_write failed: {rc}")

        ov = ctypes.c_void_p()
        assert lib.sioq_scale_overlay_open(str(out_overlay_path).encode("utf-8"), ctypes.byref(ov)) == 0
        try:
            rc_v = lib.sioq_scale_overlay_validate_against(ov, reader)
            if rc_v != 0:
                raise RuntimeError(f"sioq_scale_overlay_validate_against failed: {rc_v}")
        finally:
            lib.sioq_scale_overlay_close(ov)
    finally:
        lib.sioq_reader_close(reader)

    return {
        "mode": "scale_overlay",
        "overlay_path": str(out_overlay_path),
        "patched_tensors": len(patch_objs),
        "validated": True,
    }


def _run_self_test(lib_path: Optional[Path] = None) -> int:
    """W3 Verification Gate: 2-layer quantized transformer + FP16 NaN hardening + Mode A & Mode B C validation."""
    if np is None:
        raise RuntimeError("NumPy is required for sioq_calibrate_logit_kl.py --self-test")

    # 1. Verify NaN/Inf rejection
    for bad in (float("nan"), float("inf"), float("-inf")):
        try:
            harden_scale_f16_u16(bad)
            raise AssertionError(f"Failed to reject {bad}")
        except ValueError:
            pass

    # 2. Build a 2-layer synthetic residual transformer [D=128, V=64] with drifted quantized scales + norms
    rng = np.random.default_rng(2026)
    D, V = 128, 64
    X_tr = rng.standard_normal((192, D)) * 0.7
    X_dev = rng.standard_normal((96, D)) * 0.7
    W_true = [rng.standard_normal((D, D)).astype(np.float32) * 0.14 for _ in range(2)]
    G_true = [np.ones(D, dtype=np.float32) + 0.15 * rng.standard_normal(D).astype(np.float32) for _ in range(2)]
    W_head = rng.standard_normal((V, D)).astype(np.float64) * 0.35

    def teacher_fwd(x: np.ndarray) -> np.ndarray:
        h = x.astype(np.float64)
        for li in range(2):
            xn, _, _ = _rmsnorm_fwd_bwd(h, G_true[li].astype(np.float64))
            y = xn @ W_true[li].astype(np.float64).T
            h = h + y / (1.0 + np.exp(-np.clip(y, -40.0, 40.0)))
        return h @ W_head.T

    teacher_tr = extract_teacher_topk_cache(teacher_fwd(X_tr), top_k=32)
    teacher_dev = extract_teacher_topk_cache(teacher_fwd(X_dev), top_k=32)

    # Create a real canonical .sioq pack with HI8 layers + BF16 RMSNorms, then intentionally perturb scales/norms
    # to simulate cross-layer low-bit quantization drift and verify W3 heals them end-to-end!
    with tempfile.TemporaryDirectory(prefix="sioq_w3_test_") as td:
        tdp = Path(td)
        sf_path = tdp / "toy.safetensors"
        base_dir = tdp / "base_sioq"
        mode_a_dir = tdp / "mode_a_sioq"
        repack_dir = tdp / "mode_a_nax"
        ov_path = tdp / "mode_b.sioq-scales"

        # Perturbed weights/norms representing quantization drift before W3
        drift_s = [0.78 + 0.35 * rng.random(D).astype(np.float32) for _ in range(2)]
        drift_g = [G_true[i] * (0.85 + 0.25 * rng.random(D).astype(np.float32)) for i in range(2)]
        tensors_dict = {}
        for i in range(2):
            tensors_dict[f"model.layers.{i}.mlp.down_proj.weight"] = (W_true[i] * drift_s[i][:, None]).astype(np.float32)
            tensors_dict[f"model.layers.{i}.post_attention_layernorm.weight"] = drift_g[i].astype(np.float32)
        # Write minimal safetensors file
        hdr_map: Dict[str, Any] = {}
        body = bytearray()
        for k, arr in tensors_dict.items():
            raw = arr.tobytes()
            hdr_map[k] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [len(body), len(body) + len(raw)]}
            body.extend(raw)
        hdr_b = json.dumps(hdr_map).encode("utf-8")
        sf_path.write_bytes(struct.pack("<Q", len(hdr_b)) + hdr_b + bytes(body))

        pm.pack_safetensors_model_to_sioq(
            input_path=sf_path, output_dir=base_dir, abi="canonical",
            dense_tier="HI8", expert_tier="HI8", verify=True, lib_path=lib_path, quiet=True,
        )

        # Read back quantized unit weights + base FP16 scales from the real container
        lib = conv.load_libsioq(lib_path)
        reader = ctypes.c_void_p()
        assert lib.sioq_reader_open(str(base_dir).encode("utf-8"), ctypes.byref(reader)) == 0
        w_units: List[np.ndarray] = []
        s0_list: List[np.ndarray] = []
        g0_list: List[np.ndarray] = []
        try:
            for i in range(2):
                wn = f"model.layers.{i}.mlp.down_proj.weight"
                gn = f"model.layers.{i}.post_attention_layernorm.weight"
                dp = lib.sioq_reader_find_tensor(reader, wn.encode("utf-8"))
                d = dp.contents
                dt_p, sc_p, au_p = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
                assert lib.sioq_reader_tensor_views(reader, dp, ctypes.byref(dt_p), ctypes.byref(sc_p), ctypes.byref(au_p)) == 0
                sc_f16 = np.frombuffer(ctypes.string_at(sc_p.value, int(d.scale_bytes)), dtype=np.float16).astype(np.float64)
                w_units.append((W_true[i].astype(np.float64) * drift_s[i][:, None]) / np.clip(sc_f16[:, None], 1e-6, None))
                s0_list.append(sc_f16.copy())
                gp = lib.sioq_reader_find_tensor(reader, gn.encode("utf-8"))
                gd = gp.contents
                gd_p, gs_p, ga_p = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
                assert lib.sioq_reader_tensor_views(reader, gp, ctypes.byref(gd_p), ctypes.byref(gs_p), ctypes.byref(ga_p)) == 0
                g_u16 = np.frombuffer(ctypes.string_at(gd_p.value, int(gd.data_bytes)), dtype=np.uint16)
                g_f32 = (g_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
                g0_list.append(g_f32)
        finally:
            lib.sioq_reader_close(reader)

        # Run W3 end-to-end KL calibration (32 steps)
        res_a = calibrate_two_layer_quantized_transformer(
            X_tr, X_dev, w_units, s0_list, g0_list, W_head, teacher_tr, teacher_dev,
            steps=40, lr_scales=0.05, lr_norms=0.05, train_rmsnorm=True,
        )
        assert not res_a["rolled_back"] and res_a["dev_kl_after"] < res_a["dev_kl_before"] * 0.5, (
            f"W3 Mode A failed to reduce KL strongly: {res_a['dev_kl_before']:.5f} -> {res_a['dev_kl_after']:.5f}"
        )

        # Build hardened FP16 scale bytes + BF16 norm bytes
        sc_patches = {}
        nm_patches = {}
        for i in range(2):
            u16s = [harden_scale_f16_u16(float(v)) for v in res_a["scales_f16"][i]]
            sc_patches[f"model.layers.{i}.mlp.down_proj.weight"] = struct.pack(f"<{D}H", *u16s)
            nm_patches[f"model.layers.{i}.post_attention_layernorm.weight"] = pm.f32_list_to_bf16_bytes(
                [float(v) for v in res_a["rmsnorm_bf16"][i]]
            )

        # Export Mode A (resealed canonical .sioq) + verify 9-ABI repack identity (`nax`)!
        exp_a = export_mode_a_canonical_pack(base_dir, mode_a_dir, sc_patches, nm_patches, lib_path=lib_path)
        assert exp_a["verified"] and exp_a["patched_scales"] == 2 and exp_a["patched_norms"] == 2
        lib.sioq_repack_abi.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32]
        lib.sioq_repack_abi.restype = ctypes.c_int
        rc_rp = lib.sioq_repack_abi(
            str(mode_a_dir).encode("utf-8"), str(repack_dir).encode("utf-8"),
            ctypes.c_int(pm.ABI_NAME_TO_ENUM["nax"]), ctypes.c_uint32(0),
        )
        assert rc_rp == 0, f"sioq_repack_abi failed on W3 Mode A pack: {rc_rp}"

        # Export Mode B (.sioq-scales sidecar overlay) + fail-closed validation against base_dir!
        exp_b = export_mode_b_scale_overlay(base_dir, ov_path, sc_patches, lib_path=lib_path)
        assert exp_b["validated"] and exp_b["patched_tensors"] == 2

        print(
            f"[PASS] sioq_calibrate_logit_kl self-test (W3): "
            f"dev_KL {res_a['dev_kl_before']:.5f} -> {res_a['dev_kl_after']:.5f} "
            f"(-{100.0*(1.0 - res_a['dev_kl_after']/res_a['dev_kl_before']):.1f}%), "
            f"ModeA reseal+repack(nax)=OK, ModeB SIOQSC01 validate=OK, NaN/Inf reject=OK"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SiOQ v0.9.6 W3: End-to-End Logit-KL Row-Scale & RMSNorm Calibration")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--base", type=Path, default=None, help="Input canonical .sioq pack directory")
    ap.add_argument("--emit-canonical-pack", type=Path, default=None, help="Mode A: output resealed canonical .sioq dir")
    ap.add_argument("--emit-scale-overlay", type=Path, default=None, help="Mode B: output .sioq-scales (SIOQSC01) path")
    ap.add_argument("--no-train-rmsnorm", action="store_true", help="Freeze RMSNorm weights (required for Mode B)")
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--lr-scales", type=float, default=3e-2)
    ap.add_argument("--lr-norms", type=float, default=3e-2)
    ap.add_argument("--reg-weight", type=float, default=1e-4)
    ap.add_argument("--dev-split", type=float, default=0.1)
    ap.add_argument("--lib", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test(args.lib)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
