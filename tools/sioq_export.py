#!/usr/bin/env python3
"""
SiOQ v0.9.0 Offline Static-Graph Exporter (`sioq_export.py` / `sioq_export_graph`).

Exports canonical Family H tensors (`HI8`, `HI6`, `HI4`, `MXFP4`, `FP6_E2M3`,
`FP8_E4M3`, `BF16`, `FP16`) from a `.sioq` container into static-graph bundles
for edge NPUs and Cloud Systolic ASICs:
  - `ane-coreml`       : Apple ANE (CoreML / MIL static dense graph)
  - `xdna2-aie`        : AMD XDNA 2 NPU (AIE / MLIR)
  - `intel-npu-ov`     : Intel NPU 4/5 (OpenVINO)
  - `hexagon-qnn`      : Qualcomm Hexagon HTP (QNN)
  - `tpu-pallas`       : Google Cloud TPU v5e/v6e/v7 (XLA / Pallas)
  - `trainium2-neuron` : AWS Trainium2 / Inferentia2 (Neuron)

Hard safety rule (Section 2.2 of SiOQ v0.9.0 Spec):
  Static-graph NPUs and systolic ASICs CANNOT execute procedural Family T
  trellis loops (`POP25`, `POP7`, `SYAV`, `EXL3`) without severe VPU stalls.
  `sioq_export_graph()` STRICTLY FAILS CLOSED (`ValueError`) if any tensor uses
  Family T procedural trellis tiers or codebooks!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import struct
import sys
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence

TOOLS_DIR = str(Path(__file__).resolve().parent)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import sioq_convert as conv  # noqa: E402

# Procedural Family T tiers that MUST fail closed for static-graph targets
FAMILY_T_TIERS: FrozenSet[int] = frozenset({
    conv.SIOQ_TIER_TRELLIS_I8,          # 6 (TRELLIS_RING128 / POP25 / POP7)
    7,                                  # SIOQ_TIER_TRELLIS_R2
    8,                                  # SIOQ_TIER_TRELLIS_R3
    9,                                  # SIOQ_TIER_TRELLIS_R4
    10,                                 # SIOQ_TIER_TRELLIS_MIXED
    conv.SIOQ_TIER_MIXED_EXPERT_BANK,   # 14 (may contain procedural experts)
    conv.SIOQ_TIER_MIXED_ROWBLK_BANK,   # 15
    conv.SIOQ_TIER_TRELLIS_SYAV_INT8,   # 18
    conv.SIOQ_TIER_TRELLIS_ROW_TABLE,   # 19
})

FAMILY_T_CODEBOOKS: FrozenSet[int] = frozenset({
    conv.SIOQ_CB_SYAV_U8,
    conv.SIOQ_CB_SPLIT_Q2_U8,
    conv.SIOQ_CB_SPLIT_Q3_U8,
    conv.SIOQ_CB_POP7,
    conv.SIOQ_CB_POP25,
    conv.SIOQ_CB_RESERVED_9,
})

BASE_FAMILY_H_NPU: FrozenSet[int] = frozenset({
    conv.SIOQ_TIER_NATIVE_FP16,
    conv.SIOQ_TIER_NATIVE_BF16,
    conv.SIOQ_TIER_HI8,
    conv.SIOQ_TIER_HI4,
    conv.SIOQ_TIER_AUX_BLOB,
})

BASE_FAMILY_H_ASIC: FrozenSet[int] = frozenset({
    conv.SIOQ_TIER_NATIVE_FP16,
    conv.SIOQ_TIER_NATIVE_BF16,
    conv.SIOQ_TIER_FP8_E4M3,
    conv.SIOQ_TIER_HI8,
    conv.SIOQ_TIER_HI6,
    conv.SIOQ_TIER_HI4,
    conv.SIOQ_TIER_AUX_BLOB,
})

EXPORT_TARGETS: Dict[str, Dict[str, object]] = {
    "ane-coreml": {
        "class": "EXPORT-NPU",
        "backend": "Apple ANE (CoreML / MIL)",
        "tile_m": 64,
        "tile_n": 64,
        "tile_k": 128,
        "allowed_tiers": BASE_FAMILY_H_NPU,
        "supports_mxfp4": False,
        "notes": "Static dense MIL graph; keep prefill sequence bucket S < 256 to avoid ANE cliff.",
    },
    "xdna2-aie": {
        "class": "EXPORT-NPU",
        "backend": "AMD XDNA 2 (AIE / MLIR)",
        "tile_m": 32,
        "tile_n": 64,
        "tile_k": 64,
        "allowed_tiers": BASE_FAMILY_H_NPU | {conv.SIOQ_TIER_HI6},
        "supports_mxfp4": False,
        "notes": "Static AIE2P int8/int4 tile graph; HI4_ROW_U4 zero-drain recommended.",
    },
    "intel-npu-ov": {
        "class": "EXPORT-NPU",
        "backend": "Intel NPU 4/5 (OpenVINO)",
        "tile_m": 32,
        "tile_n": 64,
        "tile_k": 64,
        "allowed_tiers": BASE_FAMILY_H_NPU,
        "supports_mxfp4": False,
        "notes": "Static OpenVINO INT8/INT4 compressed weights.",
    },
    "hexagon-qnn": {
        "class": "EXPORT-NPU",
        "backend": "Qualcomm Hexagon HTP (QNN)",
        "tile_m": 32,
        "tile_n": 64,
        "tile_k": 128,
        "allowed_tiers": BASE_FAMILY_H_NPU,
        "supports_mxfp4": False,
        "notes": "Static QNN HTP HVX/HMX INT8/INT4 weight layout.",
    },
    "tpu-pallas": {
        "class": "EXPORT-ASIC",
        "backend": "Google Cloud TPU v5e/v6e/v7 (XLA / Pallas)",
        "tile_m": 128,
        "tile_n": 128,
        "tile_k": 128,
        "allowed_tiers": BASE_FAMILY_H_ASIC,
        "supports_mxfp4": False,
        "notes": "128x128 systolic MXU HBM-tiled layout; procedural Family T strictly blocked.",
    },
    "trainium2-neuron": {
        "class": "EXPORT-ASIC",
        "backend": "AWS Trainium2 / Inferentia2 (Neuron)",
        "tile_m": 128,
        "tile_n": 128,
        "tile_k": 128,
        "allowed_tiers": BASE_FAMILY_H_ASIC | {conv.SIOQ_TIER_MXFP4, conv.SIOQ_TIER_FP6_E2M3},
        "supports_mxfp4": True,
        "notes": "Static Neuron systolic layout supporting HI8/HI4/FP8/MXFP4/FP6_E2M3.",
    },
}

TIER_NAMES: Dict[int, str] = {
    0: "RAW_FP16",
    1: "RAW_BF16",
    3: "FP8_E4M3",
    4: "MXFP4",
    5: "NVFP4",
    6: "TRELLIS_I8",
    17: "HI8",
    20: "FP6_E2M3",
    23: "HI6",
    24: "HI4",
    25: "AUX_BLOB",
}


def _safe_filename(tensor_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", tensor_name).strip("_") or "tensor"


def _splitmix64_signs_i8(seed: int, n: int) -> bytes:
    """Deterministic +-1 int8 rotation signs matching libsioq's splitmix64 sign generator."""
    x = seed & 0xFFFFFFFFFFFFFFFF
    out = bytearray(n)
    for i in range(n):
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        out[i] = 1 if (z & 1) == 0 else 255  # int8 +1 or -1
    return bytes(out)


def _rot_wide_width(k: int) -> int:
    w = 1
    while (w << 1) <= k and (w << 1) <= 4096:
        w <<= 1
    return w


def sioq_export_graph(
    src_dir: str | Path,
    out_dir: str | Path,
    target: str,
    lib_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Export a `.sioq` container to a static-graph NPU/ASIC bundle.

    Raises:
        ValueError: if target is unknown or any tensor uses procedural Family T
                    or a tier unsupported by the target static-graph compiler.
    """
    tkey = target.lower()
    if tkey not in EXPORT_TARGETS:
        raise ValueError(f"Unknown export target '{target}'. Valid: {sorted(EXPORT_TARGETS)}")
    tcfg = EXPORT_TARGETS[tkey]
    allowed_tiers: FrozenSet[int] = tcfg["allowed_tiers"]  # type: ignore[assignment]

    lib = conv.load_libsioq(lib_path)
    reader = ctypes.c_void_p()
    rc = lib.sioq_reader_open(str(src_dir).encode("utf-8"), ctypes.byref(reader))
    if rc != 0:
        raise RuntimeError(f"sioq_reader_open({src_dir}) failed: rc={rc}")

    try:
        if lib.sioq_reader_verify_all(reader) != 0:
            raise RuntimeError(f"CRC32C verification failed on {src_dir}")

        sha_buf = (ctypes.c_uint8 * 32)()
        if lib.sioq_compute_weights_sha256(reader, sha_buf) != 0:
            raise RuntimeError("sioq_compute_weights_sha256 failed")
        weights_sha256 = bytes(sha_buf).hex()

        n_tensors = int(lib.sioq_reader_tensor_count(reader))
        descs = [lib.sioq_reader_tensor_at(reader, i).contents for i in range(n_tensors)]

        # First pass: strict fail-closed validation BEFORE writing any output files
        for d in descs:
            name = d.name.decode("utf-8", errors="replace").rstrip("\x00")
            tier = int(d.tier)
            cb = int(d.codebook)
            if tier in FAMILY_T_TIERS:
                raise ValueError(
                    f"Cannot export tensor '{name}' (tier={tier}, codebook={cb}) to static-graph "
                    f"target '{tkey}': procedural Family T trellis tiers are forbidden on "
                    f"{tcfg['class']} ({tcfg['backend']}). Repack or re-quantize as Family H (HI8/HI4/MXFP4)."
                )
            if tier != conv.SIOQ_TIER_AUX_BLOB and cb in FAMILY_T_CODEBOOKS:
                raise ValueError(
                    f"Cannot export tensor '{name}' (codebook={cb}) to static-graph target '{tkey}': "
                    f"procedural trellis codebooks are forbidden on {tcfg['class']}."
                )
            if tier not in allowed_tiers:
                raise ValueError(
                    f"Tensor '{name}' uses tier={TIER_NAMES.get(tier, str(tier))} ({tier}) which is "
                    f"not supported by static-graph target '{tkey}' ({tcfg['backend']})."
                )

        # Second pass: emit de-interleaved blobs + manifest
        out_path = Path(out_dir)
        blobs_dir = out_path / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)

        exported_tensors: List[Dict[str, object]] = []
        total_blob_bytes = 0

        for idx, d in enumerate(descs):
            name = d.name.decode("utf-8", errors="replace").rstrip("\x00")
            safe = f"{idx:04d}_{_safe_filename(name)}"
            data_ptr = ctypes.c_void_p()
            scale_ptr = ctypes.c_void_p()
            aux_ptr = ctypes.c_void_p()
            rc_v = lib.sioq_reader_tensor_views(
                reader,
                lib.sioq_reader_tensor_at(reader, idx),
                ctypes.byref(data_ptr),
                ctypes.byref(scale_ptr),
                ctypes.byref(aux_ptr),
            )
            if rc_v != 0:
                raise RuntimeError(f"sioq_reader_tensor_views('{name}') failed: rc={rc_v}")

            entry: Dict[str, object] = {
                "name": name,
                "tier": int(d.tier),
                "tier_name": TIER_NAMES.get(int(d.tier), f"TIER_{int(d.tier)}"),
                "act_mode": int(d.act_mode),
                "class_b_a16_decode": bool(int(d.reserved[0]) & 0x01),
                "mse_clipped": bool(int(d.reserved[0]) & 0x02),
                "shared_moe_seed": bool(int(d.reserved[0]) & 0x04),
                "scale_mode": int(d.scale_mode),
                "rotation": int(d.rotation),
                "rot_width": (
                    128 if int(d.rotation) == conv.SIOQ_ROT_H128
                    else (_rot_wide_width(int(d.cols)) if int(d.rotation) == conv.SIOQ_ROT_HWIDE else 0)
                ),
                "rows": int(d.rows),
                "cols": int(d.cols),
                "files": {},
            }
            files_map: Dict[str, str] = {}

            if int(d.data_bytes) > 0 and data_ptr.value:
                raw_data = ctypes.string_at(data_ptr.value, int(d.data_bytes))
                p_codes = blobs_dir / f"{safe}.codes.bin"
                p_codes.write_bytes(raw_data)
                files_map["codes"] = f"blobs/{p_codes.name}"
                total_blob_bytes += len(raw_data)

            if int(d.scale_bytes) > 0 and scale_ptr.value:
                raw_scales = ctypes.string_at(scale_ptr.value, int(d.scale_bytes))
                p_scales = blobs_dir / f"{safe}.scales.bin"
                p_scales.write_bytes(raw_scales)
                files_map["scales"] = f"blobs/{p_scales.name}"
                total_blob_bytes += len(raw_scales)

            if int(d.aux_bytes) > 0 and aux_ptr.value:
                raw_aux = ctypes.string_at(aux_ptr.value, int(d.aux_bytes))
                p_aux = blobs_dir / f"{safe}.aux.bin"
                p_aux.write_bytes(raw_aux)
                files_map["aux"] = f"blobs/{p_aux.name}"
                total_blob_bytes += len(raw_aux)

            if int(d.rotation) in (conv.SIOQ_ROT_H128, conv.SIOQ_ROT_HWIDE) and int(d.cols) > 0:
                signs_in = _splitmix64_signs_i8(int(d.rot_seed_right), int(d.cols))
                p_signs = blobs_dir / f"{safe}.rot_signs.bin"
                p_signs.write_bytes(signs_in)
                files_map["rot_signs_in"] = f"blobs/{p_signs.name}"
                total_blob_bytes += len(signs_in)

            entry["files"] = files_map
            exported_tensors.append(entry)

        manifest: Dict[str, object] = {
            "format": "sioq-static-graph-export-v0.9.0",
            "target": tkey,
            "target_class": tcfg["class"],
            "backend": tcfg["backend"],
            "tile_geometry": {
                "m": tcfg["tile_m"],
                "n": tcfg["tile_n"],
                "k": tcfg["tile_k"],
            },
            "source_layout_abi": int(lib.sioq_reader_layout_abi(reader)),
            "source_weights_sha256": weights_sha256,
            "tensor_count": len(exported_tensors),
            "total_blob_bytes": total_blob_bytes,
            "notes": tcfg["notes"],
            "tensors": exported_tensors,
        }
        (out_path / "export_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest
    finally:
        lib.sioq_reader_close(reader)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="SiOQ v0.9.0 offline static-graph exporter (Family H only; fails closed on Family T)."
    )
    ap.add_argument("src_dir", help="Input .sioq container directory")
    ap.add_argument("out_dir", help="Output static-graph bundle directory")
    ap.add_argument("--target", required=True, choices=sorted(EXPORT_TARGETS), help="Static-graph export target")
    ap.add_argument("--lib", default=None, help="Optional path to libsioq shared library")
    args = ap.parse_args(argv)

    manifest = sioq_export_graph(args.src_dir, args.out_dir, args.target, lib_path=args.lib)
    print(
        f"Exported {manifest['tensor_count']} Family H tensors -> {args.out_dir} "
        f"(target={manifest['target']}, {manifest['total_blob_bytes']} B, "
        f"weights_sha256={str(manifest['source_weights_sha256'])[:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
