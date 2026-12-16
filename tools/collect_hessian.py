#!/usr/bin/env python3
"""
SIOQ v5 Router-Weighted Hessian Collector (`tools/collect_hessian.py`).

Accumulates router-weighted activation Gram matrices:
    H_e = sum_t r_{t,e} * x_t^T x_t    [cols x cols] (or diagonal [cols])
plus per-expert router token counts from calibration activation dump files
(`.npz` batches), calling `build/libsioq.dylib:sioq_hessian_accumulate`
(Apple Accelerate BLAS `dsyrk`) with a clean NumPy fallback.

Output `.npz` files are directly consumable by:
    tools/sioq_convert.py --calib-hessian <out.npz>

Expected input `.npz` batch schema (one file or directory of batch `.npz` files):
  - Required keys per layer/projection (either flat or prefixed with tensor name):
      * `<key>.x` (or `x`)               : float32/float16 [T, K] input activations
      * `<key>.router_w` (optional)      : float32 [T] or [T, topk] routing weights
      * `<key>.expert_ids` (optional)    : int32 [T, topk] expert indices (for MoE)
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import sioq_convert as nc  # noqa: E402


def accumulate_hessian_batch(
    lib: Optional[ctypes.CDLL],
    x_f32: Any,
    router_w_f32: Optional[Any],
    h_inout: Any,
    diag_only: bool = False,
) -> None:
    """Accumulates `H += sum_t r_t x_t^T x_t` (or diagonal) in float64."""
    assert np is not None
    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    batch, cols = x_c.shape
    if batch == 0:
        return

    if diag_only:
        x64 = x_c.astype(np.float64)
        if router_w_f32 is not None:
            rw = np.asarray(router_w_f32, dtype=np.float64).reshape(batch, 1)
            h_inout += np.sum(rw * (x64 * x64), axis=0)
        else:
            h_inout += np.sum(x64 * x64, axis=0)
        return

    if lib is not None:
        rw_ptr = None
        rw_c = None
        if router_w_f32 is not None:
            rw_c = np.ascontiguousarray(router_w_f32, dtype=np.float32)
            rw_ptr = rw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = lib.sioq_hessian_accumulate(
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rw_ptr,
            ctypes.c_uint32(batch),
            ctypes.c_uint32(cols),
            h_inout.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != nc.SIOQ_OK:
            raise RuntimeError(f"sioq_hessian_accumulate failed with status {rc}")
    else:
        x64 = x_c.astype(np.float64)
        if router_w_f32 is not None:
            rw = np.asarray(router_w_f32, dtype=np.float64).reshape(batch, 1)
            h_inout += (x64 * rw).T @ x64
        else:
            h_inout += x64.T @ x64


def collect_hessians(
    input_path: Path,
    output_path: Path,
    diag_only: bool = False,
    per_expert: bool = False,
    num_experts: int = 0,
    lib_path: Optional[Path] = None,
    output_curvature_kind: str = "fisher_grad",
) -> Dict[str, Any]:
    if np is None:
        raise RuntimeError("NumPy is required for tools/collect_hessian.py")
    if output_curvature_kind not in ("fisher_grad", "activation_gram"):
        raise ValueError(f"Unsupported output_curvature_kind '{output_curvature_kind}'")

    lib: Optional[ctypes.CDLL] = None
    try:
        lib = nc.load_libsioq(lib_path)
    except FileNotFoundError:
        lib = None

    if input_path.is_dir():
        files = sorted(input_path.glob("*.npz"))
    elif input_path.is_file():
        files = [input_path]
    else:
        raise FileNotFoundError(f"Activation dump path not found: {input_path}")
    if not files:
        raise FileNotFoundError(f"No .npz activation files found in {input_path}")

    accum_h: Dict[str, Any] = {}
    accum_counts: Dict[str, Any] = {}
    accum_energy_sq: Dict[str, Any] = {}

    for fpath in files:
        z = np.load(str(fpath), allow_pickle=False)
        keys = list(z.files)
        x_keys = [k for k in keys if k == "x" or k.endswith(".x")]
        grad_keys = [k for k in keys if k == "grad_y" or k.endswith(".grad_y")]
        y_keys = [k for k in keys if k == "y" or k.endswith(".y") or k.endswith(".h_out_y")]
        # W1: Output-space Fisher curvature from sampled-logit gradients g_y = d log p(y*|x) / dy
        for gk in grad_keys:
            gprefix = gk[:-7] if gk.endswith(".grad_y") else "default"
            gy = np.asarray(z[gk], dtype=np.float32)
            if gy.ndim != 2:
                gy = gy.reshape(-1, gy.shape[-1])
            _, d_out = gy.shape
            hok = f"{gprefix}.H_out_fisher_diag" if diag_only else f"{gprefix}.H_out_fisher"
            if hok not in accum_h:
                accum_h[hok] = (
                    np.zeros(d_out, dtype=np.float64)
                    if diag_only
                    else np.zeros((d_out, d_out), dtype=np.float64)
                )
            accumulate_hessian_batch(lib, gy, None, accum_h[hok], diag_only=diag_only)
            # Also store diagonal Fisher alongside dense for fast fallback / MCKP diagnostics
            if not diag_only:
                hdok = f"{gprefix}.H_out_fisher_diag"
                if hdok not in accum_h:
                    accum_h[hdok] = np.zeros(d_out, dtype=np.float64)
                accumulate_hessian_batch(lib, gy, None, accum_h[hdok], diag_only=True)
        # Legacy forward activation Gram E[y y^T] (kept backward-compatible)
        if output_curvature_kind == "activation_gram" or not grad_keys:
            for yk in y_keys:
                yprefix = yk[:-8] if yk.endswith(".h_out_y") else (yk[:-2] if yk.endswith(".y") else "default")
                y = np.asarray(z[yk], dtype=np.float32)
                if y.ndim != 2:
                    y = y.reshape(-1, y.shape[-1])
                _, d_out = y.shape
                hok = f"{yprefix}.H_out"
                if hok not in accum_h:
                    accum_h[hok] = (
                        np.zeros(d_out, dtype=np.float64)
                        if diag_only
                        else np.zeros((d_out, d_out), dtype=np.float64)
                    )
                accumulate_hessian_batch(lib, y, None, accum_h[hok], diag_only=diag_only)
        for xk in x_keys:
            prefix = xk[:-2] if xk.endswith(".x") else "default"
            x = np.asarray(z[xk], dtype=np.float32)
            if x.ndim != 2:
                x = x.reshape(-1, x.shape[-1])
            batch, cols = x.shape

            rw_key = f"{prefix}.router_w" if prefix != "default" else "router_w"
            eid_key = f"{prefix}.expert_ids" if prefix != "default" else "expert_ids"
            rw = np.asarray(z[rw_key], dtype=np.float32) if rw_key in z.files else None
            eids = np.asarray(z[eid_key], dtype=np.int32) if eid_key in z.files else None

            if per_expert and eids is not None:
                n_exp = num_experts if num_experts > 0 else (int(eids.max()) + 1)
                cnt_k = f"{prefix}.router_counts"
                eng_k = f"{prefix}.router_energy_sq"
                if cnt_k not in accum_counts:
                    accum_counts[cnt_k] = np.zeros(n_exp, dtype=np.int64)
                if eng_k not in accum_energy_sq:
                    accum_energy_sq[eng_k] = np.zeros(n_exp, dtype=np.float64)
                for e in range(n_exp):
                    mask = (eids == e)
                    if not np.any(mask):
                        continue
                    tok_idx, slot_idx = np.where(mask)
                    accum_counts[cnt_k][e] += len(tok_idx)
                    xe = x[tok_idx]
                    rwe = rw[tok_idx, slot_idx] if (rw is not None and rw.ndim == 2) else (
                        rw[tok_idx] if rw is not None else None
                    )
                    if rwe is not None:
                        accum_energy_sq[eng_k][e] += float(np.sum(rwe.astype(np.float64) ** 2))
                    else:
                        accum_energy_sq[eng_k][e] += float(len(tok_idx))
                    hk = f"{prefix}.expert_{e}.H"
                    if hk not in accum_h:
                        accum_h[hk] = (
                            np.zeros(cols, dtype=np.float64)
                            if diag_only
                            else np.zeros((cols, cols), dtype=np.float64)
                        )
                    accumulate_hessian_batch(lib, xe, rwe, accum_h[hk], diag_only=diag_only)
            else:
                hk = f"{prefix}.H"
                if hk not in accum_h:
                    accum_h[hk] = (
                        np.zeros(cols, dtype=np.float64)
                        if diag_only
                        else np.zeros((cols, cols), dtype=np.float64)
                    )
                rw_1d = None
                if rw is not None:
                    rw_1d = np.sum(rw, axis=-1) if rw.ndim > 1 else rw
                if eids is not None:
                    n_exp = num_experts if num_experts > 0 else (int(eids.max()) + 1)
                    cnt_k = f"{prefix}.router_counts"
                    if cnt_k not in accum_counts:
                        accum_counts[cnt_k] = np.zeros(n_exp, dtype=np.int64)
                    vals, cnts = np.unique(eids, return_counts=True)
                    for v, c in zip(vals, cnts):
                        if 0 <= v < n_exp:
                            accum_counts[cnt_k][v] += int(c)
                accumulate_hessian_batch(lib, x, rw_1d, accum_h[hk], diag_only=diag_only)
                cnt_tot_k = f"{prefix}.token_count"
                accum_counts[cnt_tot_k] = accum_counts.get(cnt_tot_k, np.zeros(1, dtype=np.int64)) + batch

    # Normalize each H by total token/routing weight count if > 0
    out_arrays: Dict[str, Any] = {}
    for k, h in accum_h.items():
        if k.endswith("_diag"):
            out_arrays[k] = h.astype(np.float64)
        else:
            out_arrays[k] = h.astype(np.float32 if diag_only else np.float64)
    for k, c in accum_counts.items():
        out_arrays[k] = c
    for k, sq in accum_energy_sq.items():
        out_arrays[k] = sq

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(output_path), **out_arrays)
    return {
        "input_files": len(files),
        "hessian_keys": sorted(accum_h.keys()),
        "output": str(output_path),
        "diag_only": diag_only,
        "output_curvature_kind": output_curvature_kind,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Accumulate router-weighted calibration Hessians H_in & output-space Fisher H_out for SiOQ v0.9.6 LDLQ"
    )
    parser.add_argument("--input", required=True, help="Activation dump .npz file or directory")
    parser.add_argument("--output", required=True, help="Output Hessian .npz path")
    parser.add_argument("--diag-only", action="store_true", help="Collect diagonal Hessian [K] instead of full [K, K]")
    parser.add_argument("--per-expert", action="store_true", help="Accumulate separate H_e per MoE expert")
    parser.add_argument("--num-experts", type=int, default=0, help="Optional explicit expert count")
    parser.add_argument(
        "--output-curvature-kind",
        choices=("fisher_grad", "activation_gram"),
        default="fisher_grad",
        help="Output curvature source: fisher_grad (*.grad_y -> *.H_out_fisher) or activation_gram (legacy *.y -> *.H_out)",
    )
    parser.add_argument("--lib", default=None, help="Optional path to libsioq.dylib")
    args = parser.parse_args(argv)

    res = collect_hessians(
        input_path=Path(args.input),
        output_path=Path(args.output),
        diag_only=args.diag_only,
        per_expert=args.per_expert,
        num_experts=args.num_experts,
        lib_path=Path(args.lib) if args.lib else None,
        output_curvature_kind=args.output_curvature_kind,
    )
    print(
        f"Collected {len(res['hessian_keys'])} Hessian tensor(s) from {res['input_files']} file(s) "
        f"-> {res['output']} (diag_only={res['diag_only']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
