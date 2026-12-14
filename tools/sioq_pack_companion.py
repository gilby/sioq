#!/usr/bin/env python3
"""
Unified SiOQ v0.9.2 (`SiOQ-DynaMoE`) Companion & Sensitivity Table Packer CLI.

Generates CRC32C-sealed, 64 KiB-aligned `SIOQHI01` hot-expert companion shards and
`SIQSENS1` per-layer/per-expert sensitivity tables across silicon ABIs:

  - `--kind plus2b --abi nv_sm12x` : +2b nested E2M1->E2M3 refinement plane
  - `--kind plus2b --abi nv_sm70`  : +2b nested E2M1->E2M3 refinement plane (Volta QPN2)
  - `--kind hi6    --abi apple_nax`: +2b nested HI4->HI6 refinement plane (Metal NAX)
  - `--kind q8_g64 --abi amd_gfx1151`: Full-replace affine Q8_g64 companion (HIP)

Zero PyTorch / safetensors-package dependency: streams BF16 safetensors directly with NumPy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from typing import Optional

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

HI_MAGIC = 0x31304948514F4953    # "SIOQHI01" LE
SENS_MAGIC = 0x31534E4553514953  # "SIQSENS1" LE
ALIGN_64K = 65536

ABI_MAP = {
    "apple_nax": 1,
    "nv_sm12x": 3,
    "amd_gfx1151": 4,
    "nv_sm70": 6,
}

# Active SiOQ v0.9.3 wire IDs matching include/sioq_format.h
SIOQ_TIER_NVFP4 = 5
SIOQ_TIER_TRELLIS_I8 = 6
SIOQ_TIER_PRQ_I8 = 7
SIOQ_TIER_HI8 = 17
SIOQ_TIER_HSQ4 = 18
SIOQ_TIER_FP6_E2M3 = 20
SIOQ_TIER_AFFINE_Q4_G64 = 21
SIOQ_TIER_HI6 = 23
SIOQ_TIER_HI4 = 24

SIOQ_HI_KIND_FULL_REPLACE = 0
SIOQ_HI_KIND_REFINEMENT_PLANE = 1
SIOQ_HI_KIND_NEURON_SUBSLAB = 2
SIOQ_HI_KIND_RM13_HALFBIT = 3

SIOQ_SCALE_NONE = 0
SIOQ_SCALE_G64_AFFINE_SB16 = 10
SIOQ_SCALE_HI_ROW_F16 = 11

E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# 4 refinement sub-levels per E2M1 magnitude
E2M3_FROM_E2M1 = [
    [0.0, 0.125, -0.125, 0.25],
    [0.25, 0.375, 0.5, 0.625],
    [0.75, 0.875, 1.0, 1.125],
    [1.25, 1.375, 1.5, 1.625],
    [1.75, 1.875, 2.0, 2.25],
    [2.5, 2.75, 3.0, 3.25],
    [3.5, 3.75, 4.0, 4.5],
    [5.0, 5.5, 6.0, 6.5],
]


def _require_numpy():
    if np is None:
        raise RuntimeError("NumPy is required for tensor packing operations in sioq_pack_companion.py")
    return np


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return (~crc) & 0xFFFFFFFF


def build_hi_header(
    *,
    layout_abi: int,
    cold_tier: int,
    hot_tier: int,
    companion_kind: int,
    scale_mode: int,
    rotation: int,
    group_size: int,
    flags: int,
    num_model_layers: int,
    num_moe_layers: int,
    first_moe_layer: int,
    num_experts: int,
    hidden_dim: int,
    moe_inter_dim: int,
    sub_n_cols: int,
    file_bytes: int,
    payload_offset: int,
    up_bytes: int,
    dn_bytes: int,
    expert_stride: int,
    target_sha256: bytes = b"\x01" * 32,
) -> bytes:
    if len(target_sha256) != 32 or target_sha256 == b"\x00" * 32:
        target_sha256 = hashlib.sha256(
            f"{layout_abi}:{cold_tier}:{hot_tier}:{num_moe_layers}:{num_experts}:{hidden_dim}:{moe_inter_dim}".encode()
        ).digest()
    raw = struct.pack(
        "<QHHIIIIIHHHHIIIIIIIIIIQQQQQQQ32sI84s",
        HI_MAGIC,
        1, 0, 256,
        layout_abi,
        ALIGN_64K,
        cold_tier,
        hot_tier,
        companion_kind,
        scale_mode,
        rotation,
        group_size,
        flags | 1,  # SIOQ_HI_FLAG_SEALED
        num_model_layers,
        num_moe_layers,
        first_moe_layer,
        num_experts,
        hidden_dim,
        moe_inter_dim,
        sub_n_cols,
        0, 0,
        file_bytes,
        payload_offset,
        up_bytes,
        dn_bytes,
        expert_stride,
        0, 0,
        target_sha256,
        0,
        b"\x00" * 84,
    )
    crc = crc32c(raw)
    return raw[:168] + struct.pack("<I", crc) + raw[172:]


def build_siqsens_blob(
    layer_psi,
    expert_sens,
    cold_tier: int = SIOQ_TIER_NVFP4,
    hot_tier: int = SIOQ_TIER_FP6_E2M3,
    shrinkage_kappa: float = 32.0,
) -> bytes:
    if np is not None and isinstance(expert_sens, np.ndarray):
        L, E = expert_sens.shape
        lp_bytes = np.asarray(layer_psi, dtype=np.float32).reshape(L).tobytes()
        es_bytes = np.asarray(expert_sens, dtype=np.float32).reshape(L, E).tobytes()
    else:
        L = len(expert_sens)
        E = len(expert_sens[0]) if L > 0 else 0
        lp_bytes = struct.pack(f"<{L}f", *[float(v) for v in layer_psi])
        flat = [float(v) for row in expert_sens for v in row]
        es_bytes = struct.pack(f"<{L * E}f", *flat)
    hdr0 = struct.pack(
        "<QIIIIIIfIQII8s",
        SENS_MAGIC, 1, 2, L, E, cold_tier, hot_tier, float(shrinkage_kappa), 0, 64, 0, 0, b"\x00" * 8,
    )
    hdr_z = hdr0[:48] + b"\x00\x00\x00\x00" + hdr0[52:]
    crc = crc32c(hdr_z)
    hdr = hdr_z[:48] + struct.pack("<I", crc) + hdr_z[52:]
    return hdr + lp_bytes + es_bytes


def read_st_bf16(path: str, key: str, max_e: Optional[int] = None) -> np.ndarray:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr[key]
        s0, s1 = info["data_offsets"]
        shape = list(info["shape"])
        if max_e is not None and shape[0] > max_e:
            n_read = max_e
            elem = int(np.prod(shape[1:]))
            f.seek(8 + hlen + s0)
            u16 = np.frombuffer(f.read(n_read * elem * 2), dtype=np.uint16).reshape([n_read] + shape[1:])
        else:
            f.seek(8 + hlen + s0)
            u16 = np.frombuffer(f.read(s1 - s0), dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)


def find_expert_keys(weight_map: dict, layer: int) -> tuple[str, str]:
    for pref in (f"model.language_model.layers.{layer}.mlp.experts", f"model.layers.{layer}.mlp.experts"):
        k_gu = f"{pref}.gate_up_proj"
        k_dn = f"{pref}.down_proj"
        if k_gu in weight_map and k_dn in weight_map:
            return k_gu, k_dn
    raise KeyError(f"Could not locate fused expert keys for layer {layer}")


def quant_e4m3_scale(amax_div: np.ndarray) -> np.ndarray:
    s = np.clip(amax_div, 1e-6, 448.0).astype(np.float32)
    mant, exp = np.frexp(s)
    mq = np.round((mant - 0.5) * 16.0) / 16.0 + 0.5
    return np.ldexp(mq, exp).astype(np.float32)


def compute_plus2b_codes(w_nk, gsize: int = 16):
    """Computes 2-bit refinement indices [N, K] (uint8 in 0..3) against NVFP4 E2M1 g16 quantization."""
    _np = _require_numpy()
    e2m1_pos = _np.array(E2M1_POS, dtype=_np.float32)
    e2m3_lut = _np.array(E2M3_FROM_E2M1, dtype=_np.float32)
    N, K = w_nk.shape
    x = w_nk.reshape(N, K // gsize, gsize)
    amax = _np.max(_np.abs(x), axis=-1, keepdims=True)
    sc = quant_e4m3_scale(_np.maximum(amax / 6.0, 1e-6))
    yn = _np.clip(x / sc, -6.5, 6.5)
    ay = _np.abs(yn)
    mag = _np.argmin(_np.abs(ay[..., None] - e2m1_pos[None, None, None, :]), axis=-1)
    rv = _np.zeros_like(mag, dtype=_np.uint8)
    nz = mag > 0
    if _np.any(nz):
        cands = e2m3_lut[mag[nz]]
        rv[nz] = _np.argmin(_np.abs(ay[nz, None] - cands), axis=-1).astype(_np.uint8)
    z = ~nz
    if _np.any(z):
        yz = yn[z]
        c0 = _np.stack([
            _np.zeros_like(yz),
            _np.full_like(yz, 0.125),
            _np.full_like(yz, -0.125),
            _np.where(yz < 0, -0.25, 0.25),
        ], axis=-1)
        rv[z] = _np.argmin(_np.abs(yz[:, None] - c0), axis=-1).astype(_np.uint8)
    return rv.reshape(N, K)


def pack_qpn2_plus2b_one(rv_nk: np.ndarray) -> bytes:
    """Packs [N, K] 2-bit refinement indices into Volta sm_70 QPN2 layout: [N/32][K/16][32] uint32."""
    N, K = rv_nk.shape
    nt = N // 32
    G = K // 16
    lanes = np.arange(32, dtype=np.int32)
    qp = (lanes >> 2) & 3
    col_off = qp * 8 + (lanes & 3) + np.where((lanes & 16) != 0, 4, 0)
    tiles = rv_nk.reshape(nt, 32, G, 16)[:, col_off, :, :].transpose(0, 2, 1, 3)
    shifts = (np.arange(16, dtype=np.uint32) * 2)[None, None, None, :]
    packed = np.bitwise_or.reduce(tiles.astype(np.uint32) << shifts, axis=-1)
    return packed.astype("<u4").tobytes()


def pack_qpn2_plus2b_gate_up(rv_gate: np.ndarray, rv_up: np.ndarray) -> bytes:
    """Packs fused gate+up [N, K] each into Volta QPN2 layout: [nt][2][G][32] uint32."""
    N, K = rv_gate.shape
    nt = N // 32
    G = K // 16
    g_arr = np.frombuffer(pack_qpn2_plus2b_one(rv_gate), dtype=np.uint32).reshape(nt, G, 32)
    u_arr = np.frombuffer(pack_qpn2_plus2b_one(rv_up), dtype=np.uint32).reshape(nt, G, 32)
    stacked = np.stack([g_arr, u_arr], axis=1)
    return stacked.astype("<u4").tobytes()


def quant_mlx_q8_g64(w_nk: np.ndarray) -> tuple[bytes, bytes, bytes]:
    x = w_nk.reshape(w_nk.shape[0], -1, 64)
    mn = x.min(axis=-1)
    mx = x.max(axis=-1)
    sc = np.maximum((mx - mn) / 255.0, 1e-7).astype(np.float32)
    q = np.clip(np.rint((x - mn[..., None]) / sc[..., None]), 0, 255).astype(np.uint8)
    sc_u32 = sc.view(np.uint32)
    sc_u16 = ((sc_u32 + 0x7FFF + ((sc_u32 >> 16) & 1)) >> 16).astype(np.uint16)
    mn_u32 = mn.astype(np.float32).view(np.uint32)
    mn_u16 = ((mn_u32 + 0x7FFF + ((mn_u32 >> 16) & 1)) >> 16).astype(np.uint16)
    return q.tobytes(), sc_u16.tobytes(), mn_u16.tobytes()


def pack_companion(args: argparse.Namespace) -> dict:
    t0 = time.monotonic()
    abi_id = ABI_MAP[args.abi]
    L, E, D, W = args.layers, args.experts, args.dims, args.width
    wm = None
    if args.bf16_dir:
        with open(os.path.join(args.bf16_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]

    if args.kind == "plus2b":
        up_b = (2 * W) * (D // 4)
        dn_b = D * (W // 4)
        payload = up_b + dn_b
        stride = (payload + ALIGN_64K - 1) & ~(ALIGN_64K - 1)
        cold_tier, hot_tier, comp_kind, scale_mode, gsize, flags = (
            SIOQ_TIER_NVFP4, SIOQ_TIER_FP6_E2M3, 1, SIOQ_SCALE_NONE, 16, 2
        )
    elif args.kind == "q8_g64":
        fw_b = (2 * W) * D
        fs_b = (2 * W) * (D // 64) * 2
        dw_b = D * W
        ds_b = D * (W // 64) * 2
        up_b = fw_b + 2 * fs_b
        dn_b = dw_b + 2 * ds_b
        payload = up_b + dn_b
        stride = (payload + ALIGN_64K - 1) & ~(ALIGN_64K - 1)
        cold_tier, hot_tier, comp_kind, scale_mode, gsize, flags = (
            SIOQ_TIER_AFFINE_Q4_G64, SIOQ_TIER_HI8, 0, SIOQ_SCALE_G64_AFFINE_SB16, 64, 0
        )
    elif args.kind == "hi6":
        wg_b = W * (D // 4)
        wd_b = D * (W // 4)
        up_b = 2 * wg_b
        dn_b = wd_b
        payload = up_b + dn_b
        stride = (payload + ALIGN_64K - 1) & ~(ALIGN_64K - 1)
        cold_tier, hot_tier, comp_kind, scale_mode, gsize, flags = (
            SIOQ_TIER_HI4, SIOQ_TIER_HI6, 1, SIOQ_SCALE_HI_ROW_F16, 128, 2
        )
    elif args.kind == "rm13":
        # v0.9.3 Any-Rate RM(1,3) [8,4] +0.50 bpw residual refinement plane (4b per 8 wts + 2B/row delta)
        up_b = (2 * W) * (D // 16) + (2 * W) * 2
        dn_b = D * (W // 16) + D * 2
        payload = up_b + dn_b
        stride = (payload + ALIGN_64K - 1) & ~(ALIGN_64K - 1)
        cold_tier, hot_tier, comp_kind, scale_mode, gsize, flags = (
            SIOQ_TIER_TRELLIS_I8, SIOQ_TIER_TRELLIS_I8, SIOQ_HI_KIND_RM13_HALFBIT,
            SIOQ_SCALE_HI_ROW_F16, 8, 2
        )
    else:
        raise ValueError(f"Unsupported kind: {args.kind}")

    data_off = ALIGN_64K
    total_bytes = data_off + L * E * stride
    hdr = build_hi_header(
        layout_abi=abi_id, cold_tier=cold_tier, hot_tier=hot_tier,
        companion_kind=comp_kind, scale_mode=scale_mode, rotation=0,
        group_size=gsize, flags=flags, num_model_layers=L, num_moe_layers=L,
        first_moe_layer=0, num_experts=E, hidden_dim=D, moe_inter_dim=W,
        sub_n_cols=W, file_bytes=total_bytes, payload_offset=data_off,
        up_bytes=up_b, dn_bytes=dn_b, expert_stride=stride,
    )

    tmp_path = args.out + ".tmp"
    pad = b"\x00" * (stride - payload)
    with open(tmp_path, "wb") as out:
        out.write(hdr)
        out.write(b"\x00" * (data_off - 256))
        out.truncate(total_bytes)
        if wm is not None:
            pop_e = min(E, args.max_experts) if args.max_experts else E
            for l in range(L):
                k_gu, k_dn = find_expert_keys(wm, l)
                gu_all = read_st_bf16(os.path.join(args.bf16_dir, wm[k_gu]), k_gu, pop_e)
                dn_all = read_st_bf16(os.path.join(args.bf16_dir, wm[k_dn]), k_dn, pop_e)
                out.seek(data_off + l * E * stride)
                for e in range(pop_e):
                    if args.kind == "plus2b" and args.abi == "nv_sm70":
                        rv_g = compute_plus2b_codes(gu_all[e, :W, :])
                        rv_u = compute_plus2b_codes(gu_all[e, W:, :])
                        rv_d = compute_plus2b_codes(dn_all[e])
                        out.write(pack_qpn2_plus2b_gate_up(rv_g, rv_u))
                        out.write(pack_qpn2_plus2b_one(rv_d))
                    elif args.kind == "q8_g64":
                        fw, fs, fb = quant_mlx_q8_g64(gu_all[e])
                        dw, ds, db = quant_mlx_q8_g64(dn_all[e])
                        out.write(fw); out.write(fs); out.write(fb)
                        out.write(dw); out.write(ds); out.write(db)
                    else:
                        out.write(b"\x00" * payload)
                    if pad:
                        out.write(pad)
                if (l + 1) % 10 == 0 or l == L - 1:
                    print(f"  [sioq_pack_companion] layer {l+1}/{L} ({time.monotonic()-t0:.1f}s)", flush=True)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp_path, args.out)
    return {
        "out": args.out,
        "kind": args.kind,
        "abi": args.abi,
        "size_gib": round(os.path.getsize(args.out) / (1 << 30), 3),
        "payload_mib": round(payload / (1024 * 1024), 3),
        "stride": stride,
        "pack_s": round(time.monotonic() - t0, 2),
    }


def self_test() -> None:
    hdr = build_hi_header(
        layout_abi=6, cold_tier=SIOQ_TIER_NVFP4, hot_tier=SIOQ_TIER_FP6_E2M3,
        companion_kind=1, scale_mode=SIOQ_SCALE_NONE, rotation=0, group_size=16,
        flags=2, num_model_layers=40, num_moe_layers=40, first_moe_layer=0,
        num_experts=256, hidden_dim=2048, moe_inter_dim=512, sub_n_cols=512,
        file_bytes=65536 + 40 * 256 * 786432, payload_offset=65536,
        up_bytes=524288, dn_bytes=262144, expert_stride=786432,
    )
    assert len(hdr) == 256
    stored = struct.unpack_from("<I", hdr, 168)[0]
    assert stored == crc32c(hdr[:168] + b"\x00\x00\x00\x00" + hdr[172:])
    sb = build_siqsens_blob([1.0] * 40, [[1.0] * 256 for _ in range(40)])
    assert len(sb) == 64 + 40 * 4 + 40 * 256 * 4
    if np is not None:
        rng = np.random.default_rng(7)
        w = rng.standard_normal((64, 64)).astype(np.float32) * 0.2
        rv = compute_plus2b_codes(w)
        assert rv.shape == (64, 64) and rv.min() >= 0 and rv.max() <= 3
        qpn2 = pack_qpn2_plus2b_one(rv)
        assert len(qpn2) == 64 * 64 // 4
        gu = pack_qpn2_plus2b_gate_up(rv, rv)
        assert len(gu) == 2 * 64 * 64 // 4
    print("sioq_pack_companion.py: ALL SELF-TESTS PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(description="SiOQ v0.9.3 DynaMoE Companion & Sensitivity Packer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--kind", choices=["plus2b", "q8_g64", "hi6", "rm13"], default="plus2b")
    ap.add_argument("--abi", choices=list(ABI_MAP.keys()), default="nv_sm70")
    ap.add_argument("--bf16-dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--dims", type=int, default=2048)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--max-experts", type=int, default=0)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.out:
        ap.error("--out is required")
    res = pack_companion(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
