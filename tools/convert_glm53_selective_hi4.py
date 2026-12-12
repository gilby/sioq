#!/usr/bin/env python3
"""
Fast local shard-by-shard SiOQ v0.9 selective HI8_HWIDE -> HI4_HWIDE_U4 converter for Full GLM-5.3.

Reads an existing `GLM-5.3-SiOQ-4.3bpw-nax` pack on local NVMe, verbatim-copies all 76 MoE expert
stacks (~390 GB) and critical 8-bit tensors (lm_head, embed_tokens, embed_q, unembed_out,
indexer.wq_b, eh_proj) plus lossless BF16/F32 norms/routers, and re-quantizes ONLY the selected
already-FWHT-Wide-rotated dense/MLA/shared projections (o_proj, q_b_proj, shared_experts, x_proj,
dense MLP) from HI8_HWIDE -> 9-point MSE-clipped HI4_HWIDE_U4 on Apple Silicon MLX GPU.

Completes in ~2.5 minutes on M5 Ultra with <= 32 GiB peak temporary disk when --unlink-src-shards
is passed (unlinks source shard s>0 immediately after converting it, unlinks shard 0 only after
full CRC32C verification passes).
"""
from __future__ import annotations

import argparse
import json
import mmap
import shutil
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import mlx.core as mx  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sioq_pack_glm_hint as spg


def _install_hw_crc32c() -> None:
    import ctypes
    lib_path = Path("/tmp/libsioq_crc.dylib")
    if not lib_path.is_file():
        return
    lib = ctypes.CDLL(str(lib_path))
    lib.sioq_crc32c.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
    lib.sioq_crc32c.restype = ctypes.c_uint32

    def _hw_crc(data: bytes | bytearray | memoryview, init: int = 0) -> int:
        mv = memoryview(data)
        try:
            if not mv.nbytes:
                return init & 0xFFFFFFFF
            if not mv.c_contiguous:
                b = bytes(mv)
                np_v = np.frombuffer(b, dtype=np.uint8)
                res = int(lib.sioq_crc32c(init & 0xFFFFFFFF, np_v.ctypes.data, np_v.nbytes))
                del np_v, b
                return res
            np_v = np.frombuffer(mv, dtype=np.uint8)
            res = int(lib.sioq_crc32c(init & 0xFFFFFFFF, np_v.ctypes.data, np_v.nbytes))
            del np_v
            return res
        finally:
            mv.release()

    spg.crc32c = _hw_crc
    print("[HW CRC32C] Loaded ARMv8 __crc32cd from /tmp/libsioq_crc.dylib", flush=True)


CONVERT_SUFFIXES = (
    ".self_attn.o_proj",
    ".self_attn.q_b_proj",
    ".self_attn.x_proj",
    ".mlp.shared_experts.gate_up_proj",
    ".mlp.shared_experts.down_proj",
    ".mlp.gate_up_proj",
    ".mlp.down_proj",
)


def should_convert_to_hi4(name: str, tier: int, rotation: int, num_experts: int, cols: int) -> bool:
    if tier != spg.SIOQ_TIER_A8_PREFILL or num_experts != 1 or (cols % 128) != 0:
        return False
    if rotation not in (spg.SIOQ_ROT_FWHT128_2D_SIGNS, spg.SIOQ_ROT_HWIDE):
        return False
    # Keep MTP layer 78 eh_proj, lm_head, embed_tokens, embed_q, unembed_out, indexer.wq_b at 8-bit!
    return any(name.endswith(sfx) for sfx in CONVERT_SUFFIXES)


def quant_rotated_f32_to_hi4_u4_mx(x_f32: mx.array) -> Tuple[bytes, bytes, bytes]:
    """9-point MSE-clipped HI4_ROW_U4 quantizer on already-rotated MLX float32 [R, C]."""
    rows, cols = int(x_f32.shape[0]), int(x_f32.shape[1])
    assert cols % 128 == 0
    m16 = mx.arange(1, 17, dtype=mx.float32).reshape(1, 1, 1, 16)
    alphas = (1.00, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64, 0.58, 0.52)

    # Chunk rows so even [24576, 6144] stays well within GPU scratch
    chunk_rows = 2048
    codes_parts: List[bytes] = []
    sup_parts: List[bytes] = []
    subs_parts: List[bytes] = []

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        x = x_f32[r0:r1]
        nr = r1 - r0
        amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
        sup0 = mx.where(amax > 1e-12, amax / 112.0, 1.0)
        sub = x.reshape(nr, cols // 16, 16)

        best_sup_f16 = sup0.astype(mx.float16)
        best_err = mx.full((nr,), 1e30, dtype=mx.float32)
        for al in alphas:
            cand = (sup0 * al).astype(mx.float16)
            sup_f32 = cand.astype(mx.float32)[:, :, None, None]
            step = sup_f32 * m16
            inv_step = mx.where(step > 1e-20, 1.0 / step, 0.0)
            q = mx.clip(mx.round(sub[..., None] * inv_step), -7.0, 7.0)
            err_sb = mx.sum((sub[..., None] - q * step) ** 2, axis=-2)
            err = mx.where(cand.astype(mx.float32).squeeze(-1) > 1e-12, mx.sum(mx.min(err_sb, axis=-1), axis=-1), 1e30)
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
        q_u4 = (best_q + 8).astype(mx.uint8).reshape(nr, cols // 2, 2)
        codes = q_u4[..., 0] | (q_u4[..., 1] << 4)
        c_u4 = best_c.reshape(nr, cols // 32, 2)
        subs = c_u4[..., 0] | (c_u4[..., 1] << 4)
        sup_1d = best_sup_f16.squeeze(-1)
        mx.eval(codes, sup_1d, subs)
        codes_parts.append(np.array(codes, copy=False).tobytes())
        sup_parts.append(np.array(sup_1d, copy=False).tobytes())
        subs_parts.append(np.array(subs, copy=False).tobytes())

    return b"".join(codes_parts), b"".join(sup_parts), b"".join(subs_parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--unlink-src-shards", action="store_true",
                    help="Unlink source shards s>0 right after reading to keep peak extra disk <= 32 GiB")
    args = ap.parse_args()

    t0 = time.time()
    _install_hw_crc32c()
    args.dst.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer/config metadata
    for fname in spg._COPY_FILES:
        sp = args.src / fname
        if sp.is_file():
            shutil.copy2(sp, args.dst / fname)
    cfg_p = args.dst / "config.json"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["sioq_version"] = "0.9.0"
        cfg["sioq_profile"] = "HI4_ROW_U4_MOE_MLA_SHARED_DENSE_HI8_BOTTLENECK_HEAD"
        cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Parse all tensor descriptors from shard 0
    sh0_path = args.src / "model-00000.sioq"
    with open(sh0_path, "rb") as f0:
        mm0 = mmap.mmap(f0.fileno(), 0, access=mmap.ACCESS_READ)
        hdr0 = spg._HDR_STRUCT.unpack_from(mm0, 0)
        magic, vmaj, vmin, hbytes, prof, si0, scnt, tcnt, msh, toff = hdr0[:10]
        assert magic == spg.SIOQ_MAGIC_V8 and hbytes == 256
        by_shard: Dict[int, List[tuple]] = defaultdict(list)
        for ti in range(tcnt):
            d = spg._DESC_STRUCT.unpack_from(mm0, toff + ti * spg.SIOQ_DESC_BYTES)
            by_shard[d[1]].append(d)
        mm0.close()

    writer = spg.SioqMultiShardWriter(args.dst, max_shard_bytes=msh, version_major=9)
    converted = 0
    saved_bytes = 0

    for s in range(scnt):
        sh_path = args.src / f"model-{s:05d}.sioq"
        t_sh = time.time()
        with open(sh_path, "rb") as fh:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                for d in by_shard[s]:
                    name = d[0].split(b"\x00", 1)[0].decode("utf-8")
                    tier, act_mode, rotation, scale_mode = d[2], d[3], d[4], d[5]
                    rate_q4, rows, cols, num_experts = d[7], d[9], d[10], d[11]
                    d_off, d_len, s_off, s_len, a_off, a_len = d[13], d[14], d[15], d[16], d[17], d[18]
                    rot_seed_right = d[20]

                    if should_convert_to_hi4(name, tier, rotation, num_experts, cols):
                        w_i8 = np.frombuffer(mm, dtype=np.int8, count=rows * cols, offset=d_off).reshape(rows, cols)
                        s_f16 = np.frombuffer(mm, dtype=np.float16, count=rows, offset=s_off)
                        x_f32 = mx.array(w_i8).astype(mx.float32) * mx.array(s_f16).astype(mx.float32)[:, None]
                        del w_i8, s_f16
                        codes_b, sup_b, subs_b = quant_rotated_f32_to_hi4_u4_mx(x_f32)
                        del x_f32
                        saved_bytes += (d_len + s_len + a_len) - (len(codes_b) + len(sup_b) + len(subs_b))
                        converted += 1
                        writer.add_tensor(
                            name=name,
                            tier=spg.SIOQ_TIER_HINT4_G16,
                            act_mode=spg.SIOQ_ACT_INT8_ROT,
                            rotation=rotation,
                            scale_mode=spg.SIOQ_SCALE_HI4_ROW_U4,
                            rate_q4=68,
                            rows=rows,
                            cols=cols,
                            num_experts=1,
                            rot_seed_right=rot_seed_right,
                            data=codes_b,
                            scales=sup_b,
                            aux=subs_b,
                        )
                    else:
                        data_b = memoryview(mm)[d_off : d_off + d_len] if d_len else b""
                        scales_b = memoryview(mm)[s_off : s_off + s_len] if s_len else b""
                        aux_b = memoryview(mm)[a_off : a_off + a_len] if a_len else b""
                        try:
                            writer.add_tensor(
                                name=name,
                                tier=tier,
                                act_mode=act_mode,
                                rotation=rotation,
                                scale_mode=scale_mode,
                                rate_q4=rate_q4,
                                rows=rows,
                                cols=cols,
                                num_experts=num_experts,
                                rot_seed_right=rot_seed_right,
                                data=data_b,
                                scales=scales_b,
                                aux=aux_b,
                            )
                        finally:
                            if isinstance(data_b, memoryview): data_b.release()
                            if isinstance(scales_b, memoryview): scales_b.release()
                            if isinstance(aux_b, memoryview): aux_b.release()
            finally:
                mm.close()

        if args.unlink_src_shards and s > 0:
            sh_path.unlink()
        print(f"  shard {s+1:2d}/{scnt} done in {time.time()-t_sh:.1f}s (converted={converted}, saved={saved_bytes/1e9:.2f} GB)", flush=True)

    writer.finalize()
    n_sh, n_t, wsha = spg.verify_sioq_dir(args.dst)
    total_gb = sum(f.stat().st_size for f in args.dst.glob("*.sioq")) / 1e9
    print(f"[GLM-5.3 Selective HI4] VERIFIED {n_sh} shards, {n_t} tensors, sha256={wsha[:16]}, total={total_gb:.2f} GB, converted={converted} tensors (-{saved_bytes/1e9:.2f} GB) in {(time.time()-t0):.1f}s", flush=True)
    if args.unlink_src_shards:
        sh0_path.unlink(missing_ok=True)
        shutil.rmtree(args.src, ignore_errors=True)
        print(f"  Cleaned up {args.src}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
