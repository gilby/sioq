#!/usr/bin/env python3
"""
Fast SiOQ v0.9 Spark Qwen4-35B-A3B MoE Repacker (GPU-accelerated via libqwen4_moe_quant.so).

Creates pure SIOQ0001 4 KiB-aligned checkpoints on NVIDIA DGX Spark GB10 (sm12x):
  - mode=rot-nvfp4: Reuses all non-MoE tensors verbatim from incumbent SiOQ-7.6bpw-sm12x,
                    quantizes all 40 target + 1 MTP routed MoE layers from BF16 with
                    FWHT-128 + per-block MSE-clipped NVFP4, and writes per-layer
                    `sioq_rot_seeds` tensors.
  - mode=e2m3:      Reuses all non-MoE tensors verbatim from incumbent SiOQ-7.6bpw-sm12x,
                    quantizes all 40 target + 1 MTP routed MoE layers from BF16 into
                    OCP FP6 E2M3 (6.25 bpw, per-32 UE8M0 with 2-level MSE search),
                    and updates config.json routed_experts entries to FP6_E2M3 / group_size 32.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Reuse exact SIOQ0001 constants, CRC32C, header/desc packers, and verifier
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sioq_pack_safetensors as sps


class MemTensor:
    """In-memory or file-slice tensor entry for streaming SIOQ0001 shard writes."""
    __slots__ = ("name", "dtype", "shape", "nbytes", "tier", "scale_mode", "rate_q4",
                 "src_path", "src_offset", "data")

    def __init__(
        self,
        name: str,
        dtype: str,
        shape: List[int],
        nbytes: int,
        tier: int,
        scale_mode: int = 0,
        rate_q4: int = 0,
        src_path: Optional[Path] = None,
        src_offset: int = 0,
        data: Optional[bytes] = None,
    ) -> None:
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.nbytes = nbytes
        self.tier = tier
        self.scale_mode = scale_mode
        self.rate_q4 = rate_q4
        self.src_path = src_path
        self.src_offset = src_offset
        self.data = data


def scan_incumbent_sioq(sioq_dir: Path) -> List[MemTensor]:
    """Scan all non-MoE routed-expert tensors from incumbent SIOQ0001 shards."""
    idx = json.loads((sioq_dir / "model.sioq.index.json").read_text())
    wm: Dict[str, str] = idx["weight_map"]
    shards = sorted(set(wm.values()))
    kept: List[MemTensor] = []

    for shard_name in shards:
        shard_path = sioq_dir / shard_name
        with open(shard_path, "rb") as f:
            hdr = sps._HDR_STRUCT.unpack(f.read(sps.SIOQ_HEADER_BYTES))
            n_desc = hdr[7]
            d0 = sps._DESC_STRUCT.unpack(f.read(sps.SIOQ_DESC_BYTES))
            meta_off, meta_len = d0[13], d0[14]
            raw_descs = [sps._DESC_STRUCT.unpack(f.read(sps.SIOQ_DESC_BYTES)) for _ in range(n_desc - 1)]
            f.seek(meta_off)
            meta = json.loads(f.read(meta_len))
            # meta is safetensors-compatible JSON: {"__metadata__": ..., name: {"dtype", "shape", "data_offsets"}}
            desc_by_off = {int(d[13]): d for d in raw_descs}
            for name, info in meta.items():
                if name == "__metadata__":
                    continue
                if ".mlp.experts." in name:
                    continue
                off0, off1 = info["data_offsets"]
                d = desc_by_off.get(int(off0))
                kept.append(
                    MemTensor(
                        name=name,
                        dtype=info["dtype"],
                        shape=list(info["shape"]),
                        nbytes=int(off1 - off0),
                        tier=int(d[2]) if d is not None else sps.DTYPE_TO_TIER.get(info["dtype"], 0),
                        scale_mode=int(d[5]) if d is not None else 0,
                        rate_q4=int(d[7]) if d is not None else 0,
                        src_path=shard_path,
                        src_offset=int(off0),
                    )
                )
    return kept


def read_bf16_safetensor(bf16_dir: Path, bf16_wm: Dict[str, str], name: str) -> np.ndarray:
    shard_path = bf16_dir / bf16_wm[name]
    with open(shard_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr[name]
        s0, s1 = info["data_offsets"]
        shape = info["shape"]
        f.seek(8 + hlen + s0)
        buf = f.read(s1 - s0)
    return np.frombuffer(buf, dtype=np.uint16).reshape(shape)


def write_sioq_shard(
    out_path: Path,
    tensors: List[MemTensor],
    shard_index: int,
    shard_count: int,
    abi_enum: int,
    align: int,
    max_shard_bytes: int,
    source_sha256: bytes,
    shard_meta: Dict[str, str],
) -> Tuple[bytes, int]:
    desc_count = 1 + len(tensors)
    payload_offset = sps.align_up(sps.SIOQ_HEADER_BYTES + desc_count * sps.SIOQ_DESC_BYTES, align)

    # Exact safetensors-compatible __sioq_tensor_meta__ layout matching sps._build_shard_layout & sioq_loader.zig
    meta_alloc = align
    while True:
        cursor = sps.align_up(payload_offset + meta_alloc, align)
        offsets: List[int] = []
        meta_obj: Dict[str, Any] = {"__metadata__": shard_meta}
        for t in tensors:
            off = cursor
            end = off + t.nbytes
            offsets.append(off)
            meta_obj[t.name] = {
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [off, end],
            }
            cursor = sps.align_up(end, align)
        meta_json = json.dumps(meta_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(meta_json) <= meta_alloc:
            total_size = cursor
            break
        meta_alloc = sps.align_up(len(meta_json), align)

    tmp_path = out_path.with_suffix(".sioq.tmp")
    weights_hasher = hashlib.sha256()
    descs: List[bytes] = []

    meta_crc = sps.crc32c(meta_json, 0)
    meta_reserved = bytearray(16)
    meta_reserved[8] = sps.SIOQ_META_AUX_KIND
    meta_reserved[9] = sps.SIOQ_META_AUX_VERSION
    meta_reserved[10] = 0
    descs.append(
        sps.pack_desc(
            name=sps.SIOQ_META_NAME,
            shard_index=shard_index,
            tier=sps.SIOQ_TIER_AUX_BLOB,
            scale_mode=sps.SIOQ_SCALE_NONE,
            rate_q4=0,
            rows=1,
            cols=len(meta_json),
            data_offset=payload_offset,
            data_bytes=len(meta_json),
            payload_crc32=meta_crc,
            reserved=bytes(meta_reserved),
        )
    )

    open_srcs: Dict[Path, Any] = {}
    try:
        with open(tmp_path, "wb") as out_f:
            out_f.write(b"\x00" * payload_offset)
            out_f.write(meta_json)
            cur = payload_offset + len(meta_json)

            for t, off in zip(tensors, offsets):
                if off > cur:
                    out_f.write(b"\x00" * (off - cur))
                    cur = off
                weights_hasher.update(t.name.encode("utf-8"))
                t_crc = 0
                if t.data is not None:
                    out_f.write(t.data)
                    cur += len(t.data)
                    t_crc = sps.crc32c(t.data, 0)
                    weights_hasher.update(t.data)
                else:
                    assert t.src_path is not None
                    sf = open_srcs.get(t.src_path)
                    if sf is None:
                        sf = open(t.src_path, "rb")
                        open_srcs[t.src_path] = sf
                    sf.seek(t.src_offset)
                    rem = t.nbytes
                    while rem > 0:
                        chunk = sf.read(min(8 * 1024 * 1024, rem))
                        if not chunk:
                            raise IOError(f"Short read for {t.name}")
                        out_f.write(chunk)
                        cur += len(chunk)
                        rem -= len(chunk)
                        t_crc = sps.crc32c(chunk, t_crc)
                        weights_hasher.update(chunk)

                rows, cols = sps._tensor_dims(t.shape)
                descs.append(
                    sps.pack_desc(
                        name=t.name,
                        shard_index=shard_index,
                        tier=t.tier,
                        scale_mode=t.scale_mode,
                        rate_q4=t.rate_q4,
                        rows=rows,
                        cols=cols,
                        data_offset=off,
                        data_bytes=t.nbytes,
                        payload_crc32=t_crc,
                    )
                )

            if total_size > cur:
                out_f.write(b"\x00" * (total_size - cur))

            weights_sha = weights_hasher.digest()
            hdr = sps.pack_header(
                shard_index=shard_index,
                shard_count=shard_count,
                tensor_count=desc_count,
                max_shard_bytes=max_shard_bytes,
                tensor_table_offset=sps.SIOQ_HEADER_BYTES,
                payload_offset=payload_offset,
                payload_bytes=total_size - payload_offset,
                flags=sps.SIOQ_HDR_FLAG_WEIGHTS_SHA256 | sps.SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL,
                source_sha256=source_sha256,
                weights_sha256=weights_sha,
                layout_abi=abi_enum,
                payload_align_bytes=align,
            )
            out_f.seek(0)
            out_f.write(hdr)
            for d in descs:
                out_f.write(d)
    finally:
        for sf in open_srcs.values():
            sf.close()

    os.replace(tmp_path, out_path)
    return weights_sha, total_size


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--incumbent-sioq", required=True, type=Path)
    ap.add_argument("--bf16-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--mode", required=True, choices=["rot-nvfp4", "e2m3"])
    ap.add_argument("--lib", required=True, type=Path)
    ap.add_argument("--max-shard-gb", type=float, default=15.5)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    lib = ctypes.CDLL(str(args.lib))
    lib.qwen4_quant_nvfp4.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.qwen4_quant_nvfp4.restype = ctypes.c_int
    lib.qwen4_quant_e2m3.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.qwen4_quant_e2m3.restype = ctypes.c_int

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Copy metadata/tokenizer files from incumbent
    for item in args.incumbent_sioq.iterdir():
        if item.is_file() and not item.name.endswith(".sioq") and item.name not in ("model.sioq.index.json", "README.md"):
            shutil.copy2(item, args.out_dir / item.name)

    # Update config.json for e2m3 mode
    cfg_path = args.out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if args.mode == "e2m3":
        ql = cfg["quantization_config"]["quantized_layers"]
        for L in range(40):
            ql[f"model.language_model.layers.{L}.mlp.experts"] = {"quant_algo": "FP6_E2M3", "group_size": 32}
        cfg["sioq_moe_format"] = "FP6_E2M3"
    else:
        cfg["sioq_moe_format"] = "ROT_FWHT128_NVFP4_MSE"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    print(f"[{args.mode}] Scanning non-MoE tensors from {args.incumbent_sioq}...")
    non_moe = scan_incumbent_sioq(args.incumbent_sioq)
    print(f"  Kept {len(non_moe)} non-MoE tensors ({sum(t.nbytes for t in non_moe) / 1e9:.2f} GB)")

    bf16_wm = json.loads((args.bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
    abi_enum, align = sps.ABI_SPECS["sm12x"]
    max_shard_bytes = int(args.max_shard_gb * (1024 ** 3))
    source_sha = hashlib.sha256(f"Qwen4-35B-A3B:{args.mode}".encode()).digest()

    # Build layers list: 40 target layers + 1 MTP layer
    layer_specs = [
        (f"model.language_model.layers.{L}.mlp", 0x51000001 + 2 * L, 0x51000002 + 2 * L)
        for L in range(40)
    ] + [
        ("mtp.layers.0.mlp", 0x510000A1, 0x510000A2),
    ]

    # Shard streaming: pack non-MoE + quantized layers into shards <= max_shard_bytes
    # To keep RAM small (~1.5 GB), flush a shard whenever pending bytes exceed max_shard_bytes.
    # First estimate shard count (will patch shard_count cleanly or flush dynamically then write index).
    # Actually we know exact total size up front!
    # non_moe ~ 17 GB; rot-nvfp4 MoE ~ 16.5 GB -> total ~ 33.5 GB (3 shards); e2m3 MoE ~ 23.6 GB -> total ~ 40.6 GB (3 shards).
    shards_written: List[Tuple[str, List[str], int, bytes]] = []
    cur_tensors: List[MemTensor] = []
    cur_bytes = 0
    shard_idx = 0

    def flush_shard(is_last: bool = False) -> None:
        nonlocal cur_tensors, cur_bytes, shard_idx
        if not cur_tensors:
            return
        fname = f"model-{shard_idx:05d}.sioq"
        out_p = args.out_dir / fname
        t_w0 = time.time()
        # Placeholder shard_count=3 (will patch header shard_count after all shards written if needed)
        wsha, fsz = write_sioq_shard(
            out_p, cur_tensors, shard_idx, 1, abi_enum, align,
            max_shard_bytes, source_sha,
            {"sioq_version": "0.9.0", "mode": args.mode, "abi": "sm12x"},
        )
        shards_written.append((fname, [t.name for t in cur_tensors], fsz, wsha))
        print(f"  Wrote {fname}: {len(cur_tensors)} tensors, {fsz / 1e9:.2f} GB ({time.time() - t_w0:.1f}s)")
        shard_idx += 1
        cur_tensors = []
        cur_bytes = 0

    # Add non-MoE tensors first
    for t in non_moe:
        if cur_tensors and cur_bytes + t.nbytes + align > max_shard_bytes:
            flush_shard()
        cur_tensors.append(t)
        cur_bytes += sps.align_up(t.nbytes, align) + sps.SIOQ_DESC_BYTES

    # Quantize each MoE layer on GPU and append its per-expert tensors
    E, W, D = 256, 512, 2048
    for li, (prefix, seed_up, seed_dn) in enumerate(layer_specs):
        t_l0 = time.time()
        gu_bf16 = read_bf16_safetensor(args.bf16_dir, bf16_wm, f"{prefix}.experts.gate_up_proj")  # [256, 1024, 2048]
        dn_bf16 = read_bf16_safetensor(args.bf16_dir, bf16_wm, f"{prefix}.experts.down_proj")     # [256, 2048, 512]
        gate_bf16 = np.ascontiguousarray(gu_bf16[:, :W, :])
        up_bf16 = np.ascontiguousarray(gu_bf16[:, W:, :])
        dn_bf16 = np.ascontiguousarray(dn_bf16)

        layer_tensors: List[MemTensor] = []
        if args.mode == "rot-nvfp4":
            for proj_name, arr, R, K, sd in [
                ("gate_proj", gate_bf16, W, D, seed_up),
                ("up_proj", up_bf16, W, D, seed_up),
                ("down_proj", dn_bf16, D, W, seed_dn),
            ]:
                codes = np.empty((E, R, K // 2), dtype=np.uint8)
                scales = np.empty((E, R, K // 16), dtype=np.uint8)
                globs = np.empty((E,), dtype=np.float32)
                rc = lib.qwen4_quant_nvfp4(
                    arr.ctypes.data, E, R, K, ctypes.c_uint64(sd),
                    codes.ctypes.data, scales.ctypes.data, globs.ctypes.data,
                )
                assert rc == 0, f"qwen4_quant_nvfp4 failed rc={rc}"
                for e in range(E):
                    base = f"{prefix}.experts.{e}.{proj_name}"
                    layer_tensors.append(MemTensor(f"{base}.weight", "U8", [R, K // 2], R * (K // 2), sps.SIOQ_TIER_NATIVE_NVFP4, data=codes[e].tobytes()))
                    layer_tensors.append(MemTensor(f"{base}.weight_scale", "F8_E4M3", [R, K // 16], R * (K // 16), sps.SIOQ_TIER_NATIVE_FP8_E4M3, data=scales[e].tobytes()))
                    layer_tensors.append(MemTensor(f"{base}.weight_scale_2", "F32", [], 4, sps.SIOQ_TIER_NATIVE_FP32, data=struct.pack("<f", float(globs[e]))))
            # Store per-layer rotation seeds (16 bytes: [seed_up, seed_dn])
            layer_tensors.append(
                MemTensor(
                    f"{prefix}.experts.sioq_rot_seeds", "I64", [2], 16, sps.SIOQ_TIER_NATIVE_BF16,
                    data=struct.pack("<QQ", seed_up, seed_dn),
                )
            )
        else:  # e2m3 (unrotated 6.25 bpw OCP FP6 E2M3)
            for proj_name, arr, R, K in [
                ("gate_proj", gate_bf16, W, D),
                ("up_proj", up_bf16, W, D),
                ("down_proj", dn_bf16, D, W),
            ]:
                row_b = (K // 4) * 3
                codes = np.empty((E, R, row_b), dtype=np.uint8)
                scales = np.empty((E, R, K // 32), dtype=np.uint8)
                rc = lib.qwen4_quant_e2m3(
                    arr.ctypes.data, E, R, K, ctypes.c_uint64(0),
                    codes.ctypes.data, scales.ctypes.data,
                )
                assert rc == 0, f"qwen4_quant_e2m3 failed rc={rc}"
                for e in range(E):
                    base = f"{prefix}.experts.{e}.{proj_name}"
                    layer_tensors.append(MemTensor(f"{base}.weight", "U8", [R, row_b], R * row_b, sps.SIOQ_TIER_NATIVE_FP6_E2M3, scale_mode=sps.SIOQ_SCALE_UE8M0_RAW, rate_q4=100, data=codes[e].tobytes()))
                    layer_tensors.append(MemTensor(f"{base}.weight_scale", "U8", [R, K // 32], R * (K // 32), sps.SIOQ_TIER_NATIVE_FP6_E2M3, scale_mode=sps.SIOQ_SCALE_UE8M0_RAW, data=scales[e].tobytes()))

        layer_bytes = sum(sps.align_up(t.nbytes, align) + sps.SIOQ_DESC_BYTES for t in layer_tensors)
        if cur_tensors and cur_bytes + layer_bytes > max_shard_bytes:
            flush_shard()
        cur_tensors.extend(layer_tensors)
        cur_bytes += layer_bytes
        if (li + 1) % 10 == 0 or li == len(layer_specs) - 1:
            print(f"  Quantized {li + 1}/{len(layer_specs)} layers ({prefix}, {time.time() - t_l0:.2f}s/layer)")

    flush_shard(is_last=True)

    # Patch exact shard_count into every shard header + recompute header CRC32C
    total_shards = len(shards_written)
    weight_map: Dict[str, str] = {}
    total_bytes = 0
    for s_idx, (fname, names, fsz, _wsha) in enumerate(shards_written):
        p = args.out_dir / fname
        with open(p, "r+b") as f:
            hdr_raw = bytearray(f.read(sps.SIOQ_HEADER_BYTES))
            struct.pack_into("<I", hdr_raw, 24, total_shards)  # shard_count offset = 8+2+2+4+4+4 = 24
            hdr_raw[68:72] = b"\x00\x00\x00\x00"
            crc = sps.crc32c(bytes(hdr_raw), 0)
            struct.pack_into("<I", hdr_raw, 68, crc)
            f.seek(0)
            f.write(hdr_raw)
        for nm in names:
            weight_map[nm] = fname
        total_bytes += fsz

    idx_out = {
        "metadata": {
            "total_size": total_bytes,
            "sioq_version": "0.9.0",
            "sioq_abi": "sm12x",
            "mode": args.mode,
            "shard_count": total_shards,
        },
        "weight_map": weight_map,
    }
    (args.out_dir / "model.sioq.index.json").write_text(json.dumps(idx_out, indent=2) + "\n")

    if not args.skip_verify:
        print(f"[{args.mode}] Verifying {total_shards} SIOQ0001 shards...")
        for fname, _names, _fsz, _wsha in shards_written:
            info = sps.verify_sioq_shard(args.out_dir / fname, expected_align=align)
            print(f"  OK {fname}: {info['tensor_count']} tensors, CRC32C verified")

    print(f"[{args.mode}] DONE in {time.time() - t0:.1f}s -> {args.out_dir} ({total_bytes / 1e9:.2f} GB, {total_shards} shards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
