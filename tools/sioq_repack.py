#!/usr/bin/env python3
"""
SiOQ v0.9.0 Single-Pass Lossless Silicon ABI Repacker (`sioq_repack.py`).

Repacks a canonical (`SIOQ_ABI_CANONICAL = 16`) or device-specific `.sioq`
container into any target runtime silicon ABI in one sequential I/O pass with
zero re-quantization, preserving:
  - Library-computed logical `weights_sha256` (`sioq_compute_weights_sha256`)
  - `source_sha256`, `drafter_target_sha256`, and embedded `kv_profile`
  - 0-ULP dequant parity across all ABIs (including AMD CDNA 3 `gfx942`
    `FP8 E4M3FN -> E4M3FNUZ` 0x80 NaN scrub + exact scale re-bias).
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

TOOLS_DIR = str(Path(__file__).resolve().parent)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import sioq_convert as conv  # noqa: E402

ABI_MAP: Dict[str, int] = {
    "default": conv.SIOQ_ABI_DEFAULT,
    "nax": conv.SIOQ_ABI_APPLE_NAX,
    "apple_nax": conv.SIOQ_ABI_APPLE_NAX,
    "msimd": conv.SIOQ_ABI_APPLE_MSIMD,
    "apple_msimd": conv.SIOQ_ABI_APPLE_MSIMD,
    "sm12x": conv.SIOQ_ABI_NV_SM12X,
    "nv_sm12x": conv.SIOQ_ABI_NV_SM12X,
    "gfx115x": conv.SIOQ_ABI_AMD_GFX115X,
    "amd_gfx115x": conv.SIOQ_ABI_AMD_GFX115X,
    "sm8x": conv.SIOQ_ABI_NV_SM8X,
    "nv_sm8x": conv.SIOQ_ABI_NV_SM8X,
    "sm89": conv.SIOQ_ABI_NV_SM89,
    "nv_sm89": conv.SIOQ_ABI_NV_SM89,
    "sm70": conv.SIOQ_ABI_NV_SM70,
    "nv_sm70": conv.SIOQ_ABI_NV_SM70,
    "sm100": conv.SIOQ_ABI_NV_SM100,
    "nv_sm100": conv.SIOQ_ABI_NV_SM100,
    "sm90": conv.SIOQ_ABI_NV_SM90,
    "nv_sm90": conv.SIOQ_ABI_NV_SM90,
    "cdna3": conv.SIOQ_ABI_AMD_CDNA3,
    "amd_cdna3": conv.SIOQ_ABI_AMD_CDNA3,
    "cdna4": conv.SIOQ_ABI_AMD_CDNA4,
    "amd_cdna4": conv.SIOQ_ABI_AMD_CDNA4,
    "rdna4": conv.SIOQ_ABI_AMD_RDNA4,
    "amd_rdna4": conv.SIOQ_ABI_AMD_RDNA4,
    "xe2": conv.SIOQ_ABI_INTEL_XE2,
    "intel_xe2": conv.SIOQ_ABI_INTEL_XE2,
    "canonical": conv.SIOQ_ABI_CANONICAL,
}


def repack_sioq_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    abi: str,
    align_bytes: int = 0,
    shard_gib: float = 16.0,
    verify: bool = True,
    lib_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    key = abi.lower()
    if key not in ABI_MAP:
        raise ValueError(f"Unknown target ABI '{abi}'. Valid choices: {sorted(ABI_MAP)}")
    dst_abi = ABI_MAP[key]
    lib = conv.load_libsioq(lib_path)

    max_shard_bytes = int(shard_gib * (1024 ** 3))
    rc = lib.sioq_repack_abi(
        str(src_dir).encode("utf-8"),
        str(dst_dir).encode("utf-8"),
        ctypes.c_int(dst_abi),
        ctypes.c_uint32(align_bytes),
        ctypes.c_uint64(max_shard_bytes),
    )
    if rc != 0:
        raise RuntimeError(f"sioq_repack_abi({src_dir} -> {dst_dir}, abi={abi}) failed: rc={rc}")

    info: Dict[str, object] = {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "abi": key,
        "layout_abi": dst_abi,
        "verified": False,
    }

    if verify:
        r_src = ctypes.c_void_p()
        r_dst = ctypes.c_void_p()
        rc = lib.sioq_reader_open(str(src_dir).encode("utf-8"), ctypes.byref(r_src))
        if rc != 0:
            raise RuntimeError(f"sioq_reader_open(src) failed: {rc}")
        rc = lib.sioq_reader_open(str(dst_dir).encode("utf-8"), ctypes.byref(r_dst))
        if rc != 0:
            lib.sioq_reader_close(r_src)
            raise RuntimeError(f"sioq_reader_open(dst) failed: {rc}")
        try:
            if lib.sioq_reader_verify_all(r_dst) != 0:
                raise RuntimeError("Post-repack CRC32C verification failed")
            sha_src = (ctypes.c_uint8 * 32)()
            sha_dst = (ctypes.c_uint8 * 32)()
            sha_hdr = (ctypes.c_uint8 * 32)()
            if lib.sioq_compute_weights_sha256(r_src, sha_src) != 0:
                raise RuntimeError("sioq_compute_weights_sha256(src) failed")
            if lib.sioq_compute_weights_sha256(r_dst, sha_dst) != 0:
                raise RuntimeError("sioq_compute_weights_sha256(dst) failed")
            has_hdr = bool(lib.sioq_reader_weights_sha256(r_dst, sha_hdr))
            b_src = bytes(sha_src)
            b_dst = bytes(sha_dst)
            b_hdr = bytes(sha_hdr)
            if b_src != b_dst or (not has_hdr) or b_hdr != b_src:
                raise RuntimeError(
                    f"weights_sha256 mismatch after repack: src={b_src.hex()} dst={b_dst.hex()} hdr={b_hdr.hex()}"
                )
            info["verified"] = True
            info["weights_sha256"] = b_dst.hex()
            info["payload_align_bytes"] = int(lib.sioq_reader_payload_align(r_dst))
            info["tensor_count"] = int(lib.sioq_reader_tensor_count(r_dst))
            info["shard_count"] = int(lib.sioq_reader_shard_count(r_dst))
        finally:
            lib.sioq_reader_close(r_dst)
            lib.sioq_reader_close(r_src)

    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SiOQ v0.9.0 Single-Pass Lossless Silicon ABI Repacker")
    parser.add_argument("--src", required=True, help="Source .sioq container directory")
    parser.add_argument("--dst", required=True, help="Destination .sioq container directory")
    parser.add_argument("--abi", required=True, choices=sorted(ABI_MAP.keys()), help="Target layout_abi")
    parser.add_argument("--align", type=int, default=0, help="Override alignment bytes (0 = ABI default)")
    parser.add_argument("--shard-gib", type=float, default=16.0, help="Max shard size in GiB")
    parser.add_argument("--no-verify", dest="verify", action="store_false", help="Skip verification")
    parser.add_argument("--lib", default=None, help="Optional path to libsioq shared library")
    args = parser.parse_args(argv)

    res = repack_sioq_dir(
        src_dir=args.src,
        dst_dir=args.dst,
        abi=args.abi,
        align_bytes=args.align,
        shard_gib=args.shard_gib,
        verify=args.verify,
        lib_path=args.lib,
    )
    print(
        f"[SiOQ v0.9.0] Repacked {res['src_dir']} -> {res['dst_dir']} "
        f"(abi={res['abi']} [{res['layout_abi']}], align={res.get('payload_align_bytes', 0)} B, "
        f"weights_sha256={str(res.get('weights_sha256', ''))[:16]}..., verified={res['verified']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
