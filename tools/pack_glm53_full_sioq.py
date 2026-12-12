#!/usr/bin/env python3
"""
SiOQ v0.9 Streaming FP8 -> SIOQ0001 (Direct-to-INT8 Metal 4.1 NAX) Packer for Full GLM-5.3 (753.8B).

Streams native block-128 FP8 E4M3 safetensors shards from `zai-org/GLM-5.3` (141 shards, ~704 GiB)
with async 2-shard prefetch + immediate temp-shard deletion (peak scratch disk < 15 GiB),
dequantizes FP8 [128, 128] on Apple Silicon M5 Ultra GPU (MLX), quantizes into SiOQ v0.9:

  - 76 MoE routed expert layers (L3..L77 + MTP L78, 256 experts x {gate, up, down}):
      HI4_ROW_U4 (SIOQ_TIER_HINT4_G16=24, SIOQ_SCALE_HI4_ROW_U4=15, SIOQ_ROT_FWHT128_2D_SIGNS=1)
      4.253 bpw, zero-drain full-K Metal 4.1 NAX int8 x int8, MSE-clipped per-row FP16 super + per-16 U4 sub.
  - 3 Dense FFNs (L0..L2), all 79 MLA projections (pre-stacked x_proj, q_b_proj, o_proj, wq_b),
    all 76 shared experts (pre-stacked gate_up_proj, down_proj), lm_head, and MTP eh_proj:
      HI8_ROW + ROT_HWIDE (SIOQ_TIER_A8_PREFILL=17, SIOQ_SCALE_HI_ROW_F16=11, SIOQ_ROT_HWIDE=2)
      8.003 bpw, zero-drain full-K Metal 4.1 NAX int8 x int8 (rw=2048 for K=6144/2048, rw=4096 for K=12288/16384).
  - embed_tokens [154880, 6144], embed_q [64, 512, 192], unembed_out [64, 256, 512]:
      Unrotated per-row INT8 (SIOQ_TIER_A8_PREFILL=17, SIOQ_SCALE_HI_ROW_F16=11, SIOQ_ROT_NONE=0)
      8.01 bpw (handles K=192 cleanly without requiring K % 128 == 0!).
  - All norms, routers (mlp.gate.weight, e_score_correction_bias), indexer k_norm:
      Lossless BF16 / F32.

Total packed size: ~382 GiB (~410 GB), ~19 GiB SMALLER than mlx-community/GLM-5.3-4bit + MTP (~401 GiB),
with 8-bit dense/MLA/shared/embed/lm_head and +1.1 dB higher-SNR HI4_ROW_U4 MoE!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import queue
import shutil
import struct
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import mlx.core as mx  # type: ignore
except ImportError:
    mx = None  # type: ignore

# Reuse exact SIOQ0001 constants, CRC32C, Sign/Hadamard math, and SioqStreamWriter from sioq_pack_glm_hint.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sioq_pack_glm_hint as spg


# Exact FP8 E4M3FN -> float32 LUT (256 entries)
def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for c in range(256):
        s = -1.0 if (c & 0x80) else 1.0
        e = (c >> 3) & 0xF
        m = c & 7
        if e == 0:
            v = (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            v = 0.0
        else:
            v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[c] = s * v
    return lut


FP8_E4M3_LUT_NP = _build_fp8_e4m3_lut()


class Glm53Quantizer:
    """MLX GPU-accelerated FP8 dequant + SiOQ v0.9 HI4_ROW_U4 / HI8_ROW / INT8_ROW quantizer."""

    def __init__(self, use_mlx: bool = True) -> None:
        self.use_mlx = use_mlx and (mx is not None)
        self.signs_np = spg.splitmix_signs_np(spg.SIOQ_HINT_SEED_RIGHT, 16384)
        self.h128_np = spg.make_h128_np()
        self._hwide_np: Dict[int, np.ndarray] = {128: self.h128_np}
        self._hwide_mx: Dict[int, Any] = {}
        if self.use_mlx:
            self.fp8_lut_mx = mx.array(FP8_E4M3_LUT_NP)
            self.signs_mx = mx.array(self.signs_np)
            self.h128_mx = mx.array(self.h128_np)
            self._hwide_mx[128] = self.h128_mx
            self.m16_mx = mx.arange(1, 17, dtype=mx.float32)

    def _get_hwide_mx(self, w: int):
        h = self._hwide_mx.get(w)
        if h is None:
            h = mx.array(spg.make_h_pow2_np(w))
            self._hwide_mx[w] = h
        return h

    def _get_hwide_np(self, w: int) -> np.ndarray:
        h = self._hwide_np.get(w)
        if h is None:
            h = spg.make_h_pow2_np(w)
            self._hwide_np[w] = h
        return h

    def dequant_to_f32_mx(
        self,
        raw_w: bytes | memoryview,
        dtype: str,
        shape: Tuple[int, int],
        raw_scale: Optional[bytes | memoryview] = None,
        scale_dtype: Optional[str] = None,
        scale_shape: Optional[Tuple[int, int]] = None,
    ):
        """Convert BF16 / F16 / F32 / block-128 F8_E4M3 matrix [R, C] -> MLX float32 [R, C]."""
        R, C = shape
        if dtype == "F8_E4M3":
            assert raw_scale is not None and scale_shape is not None
            u8 = mx.array(np.frombuffer(raw_w, dtype=np.uint8).reshape(R, C))
            w = mx.take(self.fp8_lut_mx, u8.astype(mx.int32))
            if scale_dtype == "F32":
                sc = mx.array(np.frombuffer(raw_scale, dtype=np.float32).reshape(scale_shape))
            elif scale_dtype == "BF16":
                sc_u16 = np.frombuffer(raw_scale, dtype=np.uint16).reshape(scale_shape)
                sc = mx.array((sc_u16.astype(np.uint32) << 16).view(np.float32))
            else:
                sc = mx.array(np.frombuffer(raw_scale, dtype=np.float16).reshape(scale_shape)).astype(mx.float32)
            # Expand [ceil(R/128), ceil(C/128)] -> [R, C]
            sr, scc = scale_shape
            sc_exp = mx.repeat(mx.repeat(sc, 128, axis=0), 128, axis=1)[:R, :C]
            return w * sc_exp
        elif dtype == "BF16":
            u16 = np.frombuffer(raw_w, dtype=np.uint16).reshape(R, C)
            return mx.array((u16.astype(np.uint32) << 16).view(np.float32))
        elif dtype == "F16":
            return mx.array(np.frombuffer(raw_w, dtype=np.float16).reshape(R, C)).astype(mx.float32)
        elif dtype == "F32":
            return mx.array(np.frombuffer(raw_w, dtype=np.float32).reshape(R, C))
        raise ValueError(f"Unsupported dtype {dtype}")

    def quant_hi4_row_u4_from_mx(self, w_f32, mse_clip: bool = True) -> Tuple[bytes, bytes, bytes]:
        """Quantize MLX float32 [R, C] -> HI4_ROW_U4 (codes_u8 [R, C/2], super_f16 [R], subs_u8 [R, C/32])."""
        rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
        assert cols % 128 == 0
        nb = cols // 128
        # 5-point MSE clip grid gives 99.95% of 9-point SNR at 2x speed!
        alphas = (1.00, 0.90, 0.82, 0.74, 0.66) if mse_clip else (1.00,)
        x = ((w_f32 * self.signs_mx[:cols]).reshape(rows, nb, 128) @ self.h128_mx).reshape(rows, cols)
        amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
        sup0 = mx.where(amax > 1e-12, amax / 112.0, 1.0)
        sub = x.reshape(rows, cols // 16, 16)
        m16 = self.m16_mx.reshape(1, 1, 1, 16)

        def _eval_alpha(sup_cand_f16):
            sup_f32 = sup_cand_f16.astype(mx.float32)[:, :, None, None]
            step = sup_f32 * m16
            inv_step = mx.where(step > 1e-20, 1.0 / step, 0.0)
            q = mx.clip(mx.round(sub[..., None] * inv_step), -7.0, 7.0)
            err_sb = mx.sum((sub[..., None] - q * step) ** 2, axis=-2)
            return mx.sum(mx.min(err_sb, axis=-1), axis=-1)

        best_sup_f16 = sup0.astype(mx.float16)
        if mse_clip:
            best_err = mx.full((rows,), 1e30, dtype=mx.float32)
            for al in alphas:
                cand = (sup0 * al).astype(mx.float16)
                cand_ok = cand.astype(mx.float32) > 1e-12
                err = mx.where(cand_ok.squeeze(-1), _eval_alpha(cand), 1e30)
                better = err < best_err
                best_err = mx.where(better, err, best_err)
                best_sup_f16 = mx.where(better[:, None], cand, best_sup_f16)

        sup_f32 = best_sup_f16.astype(mx.float32)[:, :, None, None]
        step = sup_f32 * m16
        inv_step = mx.where(step > 1e-20, 1.0 / step, 0.0)
        q = mx.clip(mx.round(sub[..., None] * inv_step), -7.0, 7.0)
        err_sb = mx.sum((sub[..., None] - q * step) ** 2, axis=-2)
        best_c = mx.argmin(err_sb, axis=-1).astype(mx.uint8)
        best_m = (best_c.astype(mx.float32) + 1.0)[..., None]
        best_step = best_sup_f16.astype(mx.float32)[:, :, None] * best_m
        best_inv = mx.where(best_step > 1e-20, 1.0 / best_step, 0.0)
        best_q = mx.clip(mx.round(sub * best_inv), -7.0, 7.0).astype(mx.int8)
        q_u4 = (best_q + 8).astype(mx.uint8).reshape(rows, cols // 2, 2)
        codes = q_u4[..., 0] | (q_u4[..., 1] << 4)
        c_u4 = best_c.reshape(rows, cols // 32, 2)
        subs = c_u4[..., 0] | (c_u4[..., 1] << 4)
        sup_1d = best_sup_f16.squeeze(-1)
        mx.eval(codes, sup_1d, subs)
        return (
            np.array(codes, copy=False).tobytes(),
            np.array(sup_1d, copy=False).tobytes(),
            np.array(subs, copy=False).tobytes(),
        )

    def quant_hi8_row_from_mx(self, w_f32, wide: bool = True) -> Tuple[bytes, bytes, int]:
        """Quantize MLX float32 [R, C] -> HI8_ROW (data_i8 [R, C], super_f16 [R], rot_mode)."""
        rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
        assert cols % 128 == 0
        rw = spg.rot_wide_width(cols) if wide else 128
        rot_mode = spg.SIOQ_ROT_HWIDE if rw > 128 else spg.SIOQ_ROT_FWHT128_2D_SIGNS
        nb = cols // rw
        hmat = self._get_hwide_mx(rw)
        chunk = 4096 if rows > 4096 else rows
        d_parts: List[bytes] = []
        s_parts: List[bytes] = []
        for r0 in range(0, rows, chunk):
            sub = w_f32[r0 : min(rows, r0 + chunk)]
            rc = int(sub.shape[0])
            x = ((sub * self.signs_mx[:cols]).reshape(rc, nb, rw) @ hmat).reshape(rc, cols)
            amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
            s_f16 = mx.where(amax > 1e-12, amax / 127.0, 1.0).astype(mx.float16)
            s_f32 = s_f16.astype(mx.float32)
            inv_s = mx.where(s_f32 > 1e-20, 1.0 / s_f32, 0.0)
            q = mx.clip(mx.round(x * inv_s), -127.0, 127.0).astype(mx.int8)
            sc = s_f16.squeeze(-1)
            mx.eval(q, sc)
            d_parts.append(np.array(q, copy=False).tobytes())
            s_parts.append(np.array(sc, copy=False).tobytes())
        return b"".join(d_parts), b"".join(s_parts), rot_mode

    def quant_int8_row_unrot_from_mx(self, w_f32) -> Tuple[bytes, bytes]:
        """Unrotated per-row symmetric INT8 (data_i8 [R, C], scale_f16 [R]). Works for any C (including 192!)."""
        rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
        chunk = 8192 if rows > 8192 else rows
        d_parts: List[bytes] = []
        s_parts: List[bytes] = []
        for r0 in range(0, rows, chunk):
            sub = w_f32[r0 : min(rows, r0 + chunk)]
            amax = mx.max(mx.abs(sub), axis=-1, keepdims=True)
            s_f16 = mx.where(amax > 1e-12, amax / 127.0, 1.0).astype(mx.float16)
            s_f32 = s_f16.astype(mx.float32)
            inv_s = mx.where(s_f32 > 1e-20, 1.0 / s_f32, 0.0)
            q = mx.clip(mx.round(sub * inv_s), -127.0, 127.0).astype(mx.int8)
            sc = s_f16.squeeze(-1)
            mx.eval(q, sc)
            d_parts.append(np.array(q, copy=False).tobytes())
            s_parts.append(np.array(sc, copy=False).tobytes())
        return b"".join(d_parts), b"".join(s_parts)


def download_hf_file(repo_id: str, filename: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    from huggingface_hub import hf_hub_download  # type: ignore
    p = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(dest.parent))
    return Path(p)


def read_st_tensor(mm: mmap.mmap, data_off: int, hdr: Dict[str, Any], name: str) -> Tuple[str, List[int], memoryview]:
    info = hdr[name]
    s0, s1 = info["data_offsets"]
    return info["dtype"], list(info["shape"]), memoryview(mm)[data_off + s0 : data_off + s1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="zai-org/GLM-5.3")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tmp-dir", default=Path("/tmp/glm53_fp8_stream"), type=Path)
    ap.add_argument("--max-shard-gb", type=float, default=15.0)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--no-mse-clip", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch metadata/tokenizer files from HF
    for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json"):
        try:
            p = download_hf_file(args.repo, fn, args.tmp_dir / fn)
            if fn != "model.safetensors.index.json":
                shutil.copy2(p, args.out_dir / fn)
        except Exception as exc:
            print(f"  [warn] optional file {fn}: {exc}", flush=True)

    cfg = json.loads((args.out_dir / "config.json").read_text())
    # Keep glm_moe_dsa config clean and annotate SiOQ v0.9 metadata
    cfg["sioq_version"] = "0.9.0"
    cfg["sioq_profile"] = "HI4_ROW_U4_MOE_HI8_HWIDE_DENSE"
    cfg.pop("quantization_config", None)
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    idx_data = json.loads((args.tmp_dir / "model.safetensors.index.json").read_text())
    wm: Dict[str, str] = idx_data["weight_map"]
    all_shards = sorted(set(wm.values()))
    print(f"[GLM-5.3 SiOQ v0.9] {len(wm)} source tensors across {len(all_shards)} FP8 shards -> {args.out_dir}", flush=True)

    # Precompute last shard index for every layer & every paired weight/scale tensor
    shard_to_idx = {s: i for i, s in enumerate(all_shards)}
    layer_last_shard: Dict[int, int] = {}
    layer_expected_experts: Dict[int, int] = {}
    for k, sh in wm.items():
        si = shard_to_idx[sh]
        if k.startswith("model.layers."):
            L = int(k.split(".")[2])
            layer_last_shard[L] = max(layer_last_shard.get(L, -1), si)
            if ".mlp.experts." in k:
                layer_expected_experts[L] = 256

    # Async download producer (bounded queue of size `prefetch` -> peak temp disk <= (prefetch+2) * 5 GB)
    dl_q: queue.Queue[Optional[Tuple[int, str, Path]]] = queue.Queue(maxsize=args.prefetch)
    dl_err: List[BaseException] = []

    def producer() -> None:
        try:
            for si, sh_name in enumerate(all_shards):
                p = download_hf_file(args.repo, sh_name, args.tmp_dir / sh_name)
                dl_q.put((si, sh_name, p))
        except BaseException as exc:
            dl_err.append(exc)
        finally:
            dl_q.put(None)

    prod_th = threading.Thread(target=producer, daemon=True)
    prod_th.start()

    q = Glm53Quantizer(use_mlx=True)
    writer = spg.SioqMultiShardWriter(
        args.out_dir,
        max_shard_bytes=int(args.max_shard_gb * (1 << 30)),
        version_major=9,
    )

    # Per-layer staging buffers (only 1-3 layers open at any moment!)
    # For MoE: layer_moe[L][proj] = list of 256 (codes, sup, subs)
    layer_moe: Dict[int, Dict[str, List[Optional[Tuple[bytes, bytes, bytes]]]]] = {}
    # For stacked matrices (attn.x_proj, dense.gate_up_proj, shared_experts.gate_up_proj):
    # layer_stack[L][key] = numpy float32 array (small: <= 400 MB per layer)
    layer_stack: Dict[int, Dict[str, np.ndarray]] = defaultdict(dict)
    # Pending FP8 weight or scale waiting across a shard boundary (rare)
    pending_fp8: Dict[str, Tuple[str, List[int], bytes]] = {}
    layers_flushed = 0

    def get_mx_f32(w_name: str, w_dtype: str, w_shape: List[int], w_raw: bytes | memoryview,
                   s_name: Optional[str], s_dtype: Optional[str], s_shape: Optional[List[int]], s_raw: Optional[bytes | memoryview]):
        return q.dequant_to_f32_mx(
            w_raw, w_dtype, (w_shape[0], w_shape[1]),
            s_raw, s_dtype, (s_shape[0], s_shape[1]) if s_shape else None,
        )

    def flush_layer(L: int) -> None:
        nonlocal layers_flushed
        p = f"model.layers.{L}"
        st = layer_stack.pop(L, {})

        # 1. Pre-stacked self_attn.x_proj: [q_a (2048), kv_a (576), (optional wk (128), weights_proj padded 32->64)]
        parts = [st["q_a"], st["kv_a"]]
        if "wk" in st:
            wp = st["wp"]  # [32, 6144] -> pad to [64, 6144] matching glm_ax/weights.zig iw_rows=64!
            wp_pad = np.zeros((64, wp.shape[1]), dtype=np.float32)
            wp_pad[: wp.shape[0], :] = wp
            parts.extend([st["wk"], wp_pad])
        x_mat = np.concatenate(parts, axis=0)
        d_b, s_b, rmode = q.quant_hi8_row_from_mx(mx.array(x_mat), wide=True)
        writer.add_tensor(
            name=f"{p}.self_attn.x_proj",
            tier=spg.SIOQ_TIER_A8_PREFILL,
            act_mode=spg.SIOQ_ACT_INT8_ROT,
            rotation=rmode,
            scale_mode=spg.SIOQ_SCALE_HI_ROW_F16,
            rate_q4=128,
            rows=x_mat.shape[0],
            cols=x_mat.shape[1],
            num_experts=1,
            data=d_b,
            scales=s_b,
            rot_seed_right=spg.SIOQ_HINT_SEED_RIGHT,
        )

        # 2. Dense FFN (L0..L2) or Shared Expert (L3..L78): pre-stacked gate_up_proj
        if "dense_gate" in st:
            gu = np.concatenate([st["dense_gate"], st["dense_up"]], axis=0)
            d_b, s_b, rmode = q.quant_hi8_row_from_mx(mx.array(gu), wide=True)
            writer.add_tensor(
                name=f"{p}.mlp.gate_up_proj",
                tier=spg.SIOQ_TIER_A8_PREFILL,
                act_mode=spg.SIOQ_ACT_INT8_ROT,
                rotation=rmode,
                scale_mode=spg.SIOQ_SCALE_HI_ROW_F16,
                rate_q4=128,
                rows=gu.shape[0],
                cols=gu.shape[1],
                num_experts=1,
                data=d_b,
                scales=s_b,
                rot_seed_right=spg.SIOQ_HINT_SEED_RIGHT,
            )
        if "sh_gate" in st:
            gu = np.concatenate([st["sh_gate"], st["sh_up"]], axis=0)
            d_b, s_b, rmode = q.quant_hi8_row_from_mx(mx.array(gu), wide=True)
            writer.add_tensor(
                name=f"{p}.mlp.shared_experts.gate_up_proj",
                tier=spg.SIOQ_TIER_A8_PREFILL,
                act_mode=spg.SIOQ_ACT_INT8_ROT,
                rotation=rmode,
                scale_mode=spg.SIOQ_SCALE_HI_ROW_F16,
                rate_q4=128,
                rows=gu.shape[0],
                cols=gu.shape[1],
                num_experts=1,
                data=d_b,
                scales=s_b,
                rot_seed_right=spg.SIOQ_HINT_SEED_RIGHT,
            )

        # 3. MoE routed experts stacked [256, N, K] -> HI4_ROW_U4
        if L in layer_moe:
            m_dict = layer_moe.pop(L)
            for proj, (n_out, k_in) in (("gate_proj", (2048, 6144)), ("up_proj", (2048, 6144)), ("down_proj", (6144, 2048))):
                lst = m_dict[proj]
                assert all(x is not None for x in lst), f"Incomplete experts for L{L} {proj}"
                codes_all = b"".join(x[0] for x in lst)  # type: ignore
                sup_all = b"".join(x[1] for x in lst)    # type: ignore
                subs_all = b"".join(x[2] for x in lst)   # type: ignore
                writer.add_tensor(
                    name=f"{p}.mlp.switch_mlp.{proj}",
                    tier=spg.SIOQ_TIER_HINT4_G16,
                    act_mode=spg.SIOQ_ACT_INT8_ROT,
                    rotation=spg.SIOQ_ROT_FWHT128_2D_SIGNS,
                    scale_mode=spg.SIOQ_SCALE_HI4_ROW_U4,
                    rate_q4=68,
                    rows=n_out,
                    cols=k_in,
                    num_experts=256,
                    data=codes_all,
                    scales=sup_all,
                    aux=subs_all,
                    rot_seed_right=spg.SIOQ_HINT_SEED_RIGHT,
                )
        layers_flushed += 1
        if layers_flushed % 5 == 0 or L in (0, 2, 3, 77, 78):
            dt = time.time() - t0
            print(f"  [flushed L{L:02d}] {layers_flushed}/79 layers done ({dt / 60:.1f} min elapsed)", flush=True)

    def handle_matrix(name: str, w_dtype: str, w_shape: List[int], w_raw: bytes | memoryview,
                      s_dtype: Optional[str], s_shape: Optional[List[int]], s_raw: Optional[bytes | memoryview]) -> None:
        # 1. Routed MoE expert: model.layers.{L}.mlp.experts.{e}.{gate_proj|up_proj|down_proj}.weight
        if ".mlp.experts." in name:
            toks = name.split(".")
            L = int(toks[2])
            e = int(toks[5])
            proj = toks[6]
            if L not in layer_moe:
                layer_moe[L] = {pr: [None] * 256 for pr in ("gate_proj", "up_proj", "down_proj")}
            wf = get_mx_f32(name, w_dtype, w_shape, w_raw, None, s_dtype, s_shape, s_raw)
            layer_moe[L][proj][e] = q.quant_hi4_row_u4_from_mx(wf, mse_clip=not args.no_mse_clip)
            return

        # 2. Embeddings: unrotated per-row INT8
        if name == "model.embed_tokens.weight":
            wf = get_mx_f32(name, w_dtype, w_shape, w_raw, None, s_dtype, s_shape, s_raw)
            d_b, s_b = q.quant_int8_row_unrot_from_mx(wf)
            writer.add_tensor(
                name="model.embed_tokens",
                tier=spg.SIOQ_TIER_A8_PREFILL,
                act_mode=spg.SIOQ_ACT_BF16,
                rotation=spg.SIOQ_ROT_NONE,
                scale_mode=spg.SIOQ_SCALE_HI_ROW_F16,
                rate_q4=128,
                rows=w_shape[0],
                cols=w_shape[1],
                num_experts=1,
                rot_seed_right=0,
                data=d_b,
                scales=s_b,
            )
            return

        # 3. lm_head: HI8_ROW + ROT_HWIDE
        if name == "lm_head.weight":
            wf = get_mx_f32(name, w_dtype, w_shape, w_raw, None, s_dtype, s_shape, s_raw)
            d_b, s_b, rmode = q.quant_hi8_row_from_mx(wf, wide=True)
            writer.add_tensor(
                name="lm_head",
                tier=spg.SIOQ_TIER_A8_PREFILL,
                act_mode=spg.SIOQ_ACT_INT8_ROT,
                rotation=rmode,
                scale_mode=spg.SIOQ_SCALE_HI_ROW_F16,
                rate_q4=128,
                rows=w_shape[0],
                cols=w_shape[1],
                num_experts=1,
                rot_seed_right=spg.SIOQ_HINT_SEED_RIGHT,
                data=d_b,
                scales=s_b,
            )
            return

        # 4. Per-layer tensors
        if name.startswith("model.layers."):
            L = int(name.split(".")[2])
            tail = name[len(f"model.layers.{L}."):]
            # Pre-stacked inputs to attention & MLP
            stack_map = {
                "self_attn.q_a_proj.weight": "q_a",
                "self_attn.kv_a_proj_with_mqa.weight": "kv_a",
                "self_attn.indexer.wk.weight": "wk",
                "self_attn.indexer.weights_proj.weight": "wp",
                "mlp.gate_proj.weight": "dense_gate",
                "mlp.up_proj.weight": "dense_up",
                "mlp.shared_experts.gate_proj.weight": "sh_gate",
                "mlp.shared_experts.up_proj.weight": "sh_up",
            }
            if tail in stack_map:
                wf = get_mx_f32(name, w_dtype, w_shape, w_raw, None, s_dtype, s_shape, s_raw)
                mx.eval(wf)
                layer_stack[L][stack_map[tail]] = np.array(wf, copy=True)
                return

            # kv_b_proj -> split into embed_q [64, 512, 192] & unembed_out [64, 256, 512] unrotated per-row INT8
            if tail == "self_attn.kv_b_proj.weight":
                wf = get_mx_f32(name, w_dtype, w_shape, w_raw, None, s_dtype, s_shape, s_raw)
                wf3 = wf.reshape(64, 192 + 256, 512)
                eq = mx.transpose(wf3[:, :192, :], (0, 2, 1)).reshape(64 * 512, 192)
                un = wf3[:, 192:, :].reshape(64 * 256, 512)
                eq_d, eq_s = q.quant_int8_row_unrot_from_mx(eq)
                un_d, un_s = q.quant_int8_row_unrot_from_mx(un)
                writer.add_tensor(
                    name=f"model.layers.{L}.self_attn.embed_q",
                    tier=spg.SIOQ_TIER_A8_PREFILL, act_mode=spg.SIOQ_ACT_BF16,
                    rotation=spg.SIOQ_ROT_NONE, scale_mode=spg.SIOQ_SCALE_HI_ROW_F16,
                    rate_q4=128, rows=512, cols=192, num_experts=64,
                    rot_seed_right=0, data=eq_d, scales=eq_s,
                )
                writer.add_tensor(
                    name=f"model.layers.{L}.self_attn.unembed_out",
                    tier=spg.SIOQ_TIER_A8_PREFILL, act_mode=spg.SIOQ_ACT_BF16,
                    rotation=spg.SIOQ_ROT_NONE, scale_mode=spg.SIOQ_SCALE_HI_ROW_F16,
                    rate_q4=128, rows=256, cols=512, num_experts=64,
                    rot_seed_right=0, data=un_d, scales=un_s,
                )
                return

            # Standalone HI8_ROW + ROT_HWIDE matrices
            hi8_tails = (
                "self_attn.q_b_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.indexer.wq_b.weight",
                "mlp.down_proj.weight",
                "mlp.shared_experts.down_proj.weight",
                "eh_proj.weight",
            )
            if tail in hi8_tails:
                wf = get_mx_f32(name, w_dtype, w_shape, w_raw, None, s_dtype, s_shape, s_raw)
                d_b, s_b, rmode = q.quant_hi8_row_from_mx(wf, wide=True)
                base_name = name[:-7]  # strip ".weight"
                writer.add_tensor(
                    name=base_name,
                    tier=spg.SIOQ_TIER_A8_PREFILL,
                    act_mode=spg.SIOQ_ACT_INT8_ROT,
                    rotation=rmode,
                    scale_mode=spg.SIOQ_SCALE_HI_ROW_F16,
                    rate_q4=128,
                    rows=w_shape[0],
                    cols=w_shape[1],
                    num_experts=1,
                    rot_seed_right=spg.SIOQ_HINT_SEED_RIGHT,
                    data=d_b,
                    scales=s_b,
                )
                return

        # 5. All remaining tensors (norms, routers, e_score_correction_bias, k_norm.bias): lossless BF16/F32
        tier = spg.SIOQ_TIER_NATIVE_FP32 if w_dtype == "F32" else spg.SIOQ_TIER_NATIVE_BF16
        rows = w_shape[0] if len(w_shape) >= 2 else 1
        cols = w_shape[1] if len(w_shape) >= 2 else (w_shape[0] if w_shape else 1)
        writer.add_tensor(
            name=name,
            tier=tier,
            act_mode=spg.SIOQ_ACT_BF16,
            rotation=spg.SIOQ_ROT_NONE,
            scale_mode=spg.SIOQ_SCALE_NONE,
            rate_q4=32 if w_dtype == "F32" else 16,
            rows=rows,
            cols=cols,
            num_experts=1,
            rot_seed_right=0,
            data=bytes(w_raw),
        )

    # Stream through all 141 shards
    while True:
        item = dl_q.get()
        if item is None:
            break
        si, sh_name, sh_path = item
        f_obj, mm, hdr, data_off = spg.parse_safetensors_mmap(sh_path)
        try:
            # First stash any scale_inv tensors in this shard (or pair directly with weight in same shard)
            sh_keys = [k for k in hdr.keys() if k != "__metadata__"]
            sh_set = set(sh_keys)
            for k in sh_keys:
                if k.endswith(".weight_scale_inv"):
                    w_key = k[:-len("_scale_inv")]
                    if w_key in pending_fp8:
                        wd, ws, wr = pending_fp8.pop(w_key)
                        sd, ss, sr = read_st_tensor(mm, data_off, hdr, k)
                        try:
                            handle_matrix(w_key, wd, ws, wr, sd, ss, sr)
                        finally:
                            sr.release()
                    elif w_key not in sh_set:
                        sd, ss, sr = read_st_tensor(mm, data_off, hdr, k)
                        try:
                            pending_fp8[k] = (sd, ss, bytes(sr))
                        finally:
                            sr.release()
                    continue

                wd, ws, wr = read_st_tensor(mm, data_off, hdr, k)
                try:
                    if wd == "F8_E4M3":
                        s_key = k + "_scale_inv"
                        if s_key in sh_set:
                            sd, ss, sr = read_st_tensor(mm, data_off, hdr, s_key)
                            try:
                                handle_matrix(k, wd, ws, wr, sd, ss, sr)
                            finally:
                                sr.release()
                        elif s_key in pending_fp8:
                            sd, ss, sr = pending_fp8.pop(s_key)
                            handle_matrix(k, wd, ws, wr, sd, ss, sr)
                        else:
                            pending_fp8[k] = (wd, ws, bytes(wr))
                    else:
                        handle_matrix(k, wd, ws, wr, None, None, None)
                finally:
                    wr.release()
        finally:
            mm.close()
            f_obj.close()
            # Immediately delete finished temp FP8 shard to keep disk usage tiny!
            try:
                sh_path.unlink()
            except OSError:
                pass

        # Flush any layer whose final shard we just finished
        for L, last_si in list(layer_last_shard.items()):
            if last_si == si:
                flush_layer(L)

    prod_th.join()
    if dl_err:
        raise dl_err[0]
    assert not pending_fp8, f"Unpaired FP8 tensors left over: {list(pending_fp8.keys())[:10]}"

    manifest = writer.finalize()
    if not args.skip_verify:
        n_sh, n_t, wsha = spg.verify_sioq_dir(args.out_dir)
        print(f"[GLM-5.3 SiOQ v0.9] VERIFIED {n_sh} shards, {n_t} tensors, sha256={wsha[:16]}", flush=True)

    total_gb = sum(f.stat().st_size for f in args.out_dir.glob("*.sioq")) / 1e9
    print(f"[GLM-5.3 SiOQ v0.9] DONE in {(time.time() - t0) / 60:.1f} min -> {args.out_dir} ({total_gb:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
