#!/usr/bin/env python3
"""
SiOQ v0.9.6 W4: On-Policy Target-Matched Speculative Drafter Distillation (`sioq_distill_drafter.py`).

Implements:
  1. Automatic Identity-Dominance Detector (`detect_identity_projections`):
     measures ||diag(W)||_F^2 / ||W||_F^2 on square/block-square projections (e.g., Qwen4 MTP
     `fc_hidden` ~94% diagonal energy) and automatically pins them (plus explicit `fc_hidden`,
     `fc_embedding`, `eh_proj`, `norm`, `router` patterns) to BF16 / L0_BF16_TOP3.
  2. On-policy target-matched KL distillation against the quantized SiOQ target's own logits
     (cosine LR, gradient clipping, tracking validation acceptance rate alpha(T=0) & alpha(T=0.6)).
  3. Packs the distilled drafter via `sioq_pack_model.py --role drafter --target-sioq <target>`,
     stamping `drafter_target_sha256 = target.weights_sha256` and verifying fail-closed
     `sioq_drafter_matches_target() == true` (and rejecting mismatched targets!).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import re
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
import sioq_pack_model as pm  # noqa: E402

_ALWAYS_PROTECT_RE = re.compile(r"(?:fc_hidden|fc_embedding|eh_proj|norm|router|embed_tokens)", re.IGNORECASE)


def detect_identity_projections(
    weights_by_name: Dict[str, Any],
    diag_frac_threshold: float = 0.50,
) -> Dict[str, Dict[str, Any]]:
    """Inspect all 2D projections and flag identity-dominant or adapter tensors for BF16/L0 protection."""
    report: Dict[str, Dict[str, Any]] = {}
    for name, w in weights_by_name.items():
        if np is not None:
            arr = np.asarray(w, dtype=np.float64)
            if arr.ndim != 2:
                continue
            rows, cols = arr.shape
            is_id, frac = pm.is_identity_dominant_matrix(arr.reshape(-1), rows, cols, threshold=diag_frac_threshold)
        else:
            continue
        by_name = bool(_ALWAYS_PROTECT_RE.search(name))
        protect = is_id or by_name
        report[name] = {
            "shape": [rows, cols],
            "diag_energy_frac": round(frac, 6),
            "identity_dominant": is_id,
            "name_protected": by_name,
            "recommended_tier": "BF16" if protect else "QUANT",
        }
    return report


def _softmax(z: "np.ndarray", temp: float = 1.0) -> "np.ndarray":
    s = z / max(temp, 1e-6)
    s = s - np.max(s, axis=-1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=-1, keepdims=True)


def expected_acceptance_rate(
    logits_target: "np.ndarray", logits_draft: "np.ndarray", temperature: float = 0.0
) -> float:
    """Exact expected speculative acceptance rate alpha(T):
      - T == 0.0 : Top-1 greedy match rate P(argmax q == argmax p)
      - T >  0.0 : Exact speculative sampling acceptance E[sum_v min(p_T(v), q_T(v))]
    """
    if temperature <= 1e-9:
        return float(np.mean(np.argmax(logits_target, axis=-1) == np.argmax(logits_draft, axis=-1)))
    p = _softmax(logits_target, temp=temperature)
    q = _softmax(logits_draft, temp=temperature)
    return float(np.mean(np.sum(np.minimum(p, q), axis=-1)))


def distill_drafter_on_policy(
    h_tr: "np.ndarray",
    h_val: "np.ndarray",
    target_logits_tr: "np.ndarray",
    target_logits_val: "np.ndarray",
    fc_hidden: "np.ndarray",
    w_mlp: "np.ndarray",
    lm_head: "np.ndarray",
    steps: int = 80,
    lr: float = 2e-2,
    grad_clip: float = 1.0,
) -> Dict[str, Any]:
    """On-policy KL distillation of a drafter (fc_hidden + residual MLP -> lm_head) against quantized target logits."""
    p_tr = _softmax(target_logits_tr, temp=1.0)
    lp_tr = np.log(np.clip(p_tr, 1e-12, 1.0))
    p_val = _softmax(target_logits_val, temp=1.0)
    lp_val = np.log(np.clip(p_val, 1e-12, 1.0))

    fc = np.asarray(fc_hidden, dtype=np.float64).copy()
    wm = np.asarray(w_mlp, dtype=np.float64).copy()
    head = np.asarray(lm_head, dtype=np.float64)

    def fwd(x: "np.ndarray", f_m: "np.ndarray", w_m: "np.ndarray"):
        u = x @ f_m.T
        y = u @ w_m.T
        sig = 1.0 / (1.0 + np.exp(-np.clip(y, -40.0, 40.0)))
        h_out = u + y * sig
        z = h_out @ head.T
        return z, u, y, sig

    z0_val, _, _, _ = fwd(h_val, fc, wm)
    q0_val = _softmax(z0_val, temp=1.0)
    kl_before = float(np.mean(np.sum(p_val * (lp_val - np.log(np.clip(q0_val, 1e-12, 1.0))), axis=-1)))
    a0_before = expected_acceptance_rate(target_logits_val, z0_val, temperature=0.0)
    a6_before = expected_acceptance_rate(target_logits_val, z0_val, temperature=0.6)

    m_fc, v_fc = np.zeros_like(fc), np.zeros_like(fc)
    m_wm, v_wm = np.zeros_like(wm), np.zeros_like(wm)
    b1, b2, eps = 0.9, 0.999, 1e-8
    T = float(h_tr.shape[0])

    for step in range(1, steps + 1):
        z, u, y, sig = fwd(h_tr, fc, wm)
        q = _softmax(z, temp=1.0)
        dz = (q - p_tr) / T
        dh = dz @ head
        dy = dh * (sig * (1.0 + y * (1.0 - sig)))
        g_wm = dy.T @ u
        du = dh + dy @ wm
        g_fc = du.T @ h_tr

        # Global L2 gradient clipping
        gnorm = math.sqrt(float(np.sum(g_wm * g_wm) + np.sum(g_fc * g_fc)))
        if gnorm > grad_clip:
            sc = grad_clip / gnorm
            g_wm *= sc
            g_fc *= sc

        lr_t = lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps)))
        bc1, bc2 = 1.0 - b1 ** step, 1.0 - b2 ** step
        m_wm = b1 * m_wm + (1.0 - b1) * g_wm
        v_wm = b2 * v_wm + (1.0 - b2) * (g_wm * g_wm)
        wm -= lr_t * (m_wm / bc1) / (np.sqrt(v_wm / bc2) + eps)

        m_fc = b1 * m_fc + (1.0 - b1) * g_fc
        v_fc = b2 * v_fc + (1.0 - b2) * (g_fc * g_fc)
        fc -= (0.25 * lr_t) * (m_fc / bc1) / (np.sqrt(v_fc / bc2) + eps)

    z1_val, _, _, _ = fwd(h_val, fc, wm)
    q1_val = _softmax(z1_val, temp=1.0)
    kl_after = float(np.mean(np.sum(p_val * (lp_val - np.log(np.clip(q1_val, 1e-12, 1.0))), axis=-1)))
    a0_after = expected_acceptance_rate(target_logits_val, z1_val, temperature=0.0)
    a6_after = expected_acceptance_rate(target_logits_val, z1_val, temperature=0.6)

    return {
        "kl_before": kl_before,
        "kl_after": kl_after,
        "alpha_t0_before": a0_before,
        "alpha_t0_after": a0_after,
        "alpha_t06_before": a6_before,
        "alpha_t06_after": a6_after,
        "fc_hidden": fc.astype(np.float32),
        "w_mlp": wm.astype(np.float32),
    }


def verify_drafter_target_binding(
    drafter_dir: Path, target_dir: Path, lib_path: Optional[Path] = None
) -> bool:
    """Call `libsioq:sioq_drafter_matches_target()` fail-closed."""
    lib = conv.load_libsioq(lib_path)
    lib.sioq_drafter_matches_target.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_drafter_matches_target.restype = ctypes.c_bool
    dr, tr = ctypes.c_void_p(), ctypes.c_void_p()
    assert lib.sioq_reader_open(str(drafter_dir).encode("utf-8"), ctypes.byref(dr)) == 0
    try:
        assert lib.sioq_reader_open(str(target_dir).encode("utf-8"), ctypes.byref(tr)) == 0
        try:
            return bool(lib.sioq_drafter_matches_target(dr, tr))
        finally:
            lib.sioq_reader_close(tr)
    finally:
        lib.sioq_reader_close(dr)


def _write_sf(path: Path, arrays: Dict[str, "np.ndarray"]) -> None:
    hdr: Dict[str, Any] = {}
    body = bytearray()
    for k, arr in arrays.items():
        a32 = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a32.tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(a32.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    hb = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


def _run_self_test(lib_path: Optional[Path] = None) -> int:
    """W4 Verification Gate: identity detection + on-policy distillation + cryptographic target pairing."""
    if np is None:
        raise RuntimeError("NumPy is required for sioq_distill_drafter.py --self-test")

    rng = np.random.default_rng(4242)
    D, V = 128, 64
    # Identity-dominant fc_hidden (~95% diagonal energy, like Qwen4 MTP!)
    fc_init = np.eye(D, dtype=np.float32) + 0.02 * rng.standard_normal((D, D)).astype(np.float32)
    w_mlp_init = rng.standard_normal((D, D)).astype(np.float32) * 0.12
    # Quantized target exhibits systematic residual shift relative to upstream drafter
    w_target_shift = w_mlp_init + 0.09 * rng.standard_normal((D, D)).astype(np.float32)
    lm_head = rng.standard_normal((V, D)).astype(np.float64) * 0.45

    det = detect_identity_projections({
        "mtp.fc_hidden.weight": fc_init,
        "mtp.layers.0.mlp.down_proj.weight": w_mlp_init,
        "mtp.custom_adapter.weight": np.eye(D, dtype=np.float32) + 0.01 * rng.standard_normal((D, D)).astype(np.float32),
    })
    assert det["mtp.fc_hidden.weight"]["identity_dominant"] and det["mtp.fc_hidden.weight"]["diag_energy_frac"] > 0.90
    assert det["mtp.custom_adapter.weight"]["identity_dominant"], "Unnamed identity matrix must be auto-detected!"
    assert not det["mtp.layers.0.mlp.down_proj.weight"]["identity_dominant"]

    # On-policy distillation against quantized target logits (sufficient samples so 128x128 MLP generalizes cleanly)
    H_tr = rng.standard_normal((1536, D)) * 0.8
    H_val = rng.standard_normal((256, D)) * 0.8

    def target_logits(h: np.ndarray) -> np.ndarray:
        u = h @ fc_init.astype(np.float64).T
        y = u @ w_target_shift.astype(np.float64).T
        return (u + y / (1.0 + np.exp(-np.clip(y, -40.0, 40.0)))) @ lm_head.T

    res = distill_drafter_on_policy(
        H_tr, H_val, target_logits(H_tr), target_logits(H_val), fc_init, w_mlp_init, lm_head, steps=120, lr=0.015
    )
    assert res["kl_after"] < res["kl_before"] * 0.3, f"KL did not drop enough: {res['kl_before']} -> {res['kl_after']}"
    assert res["alpha_t0_after"] > res["alpha_t0_before"] and res["alpha_t06_after"] > res["alpha_t06_before"]

    # Pack target_A, mismatched target_B, and distilled drafter bound to target_A -> verify cryptographic pairing!
    with tempfile.TemporaryDirectory(prefix="sioq_w4_test_") as td:
        tdp = Path(td)
        sf_ta = tdp / "ta.safetensors"
        sf_tb = tdp / "tb.safetensors"
        sf_dr = tdp / "dr.safetensors"
        _write_sf(sf_ta, {"model.layers.0.mlp.down_proj.weight": w_target_shift})
        _write_sf(sf_tb, {"model.layers.0.mlp.down_proj.weight": w_target_shift * 1.15})
        _write_sf(sf_dr, {
            "mtp.fc_hidden.weight": res["fc_hidden"],
            "mtp.custom_adapter.weight": np.eye(D, dtype=np.float32) + 0.01 * rng.standard_normal((D, D)).astype(np.float32),
            "mtp.layers.0.mlp.down_proj.weight": res["w_mlp"],
        })
        dir_ta, dir_tb, dir_dr = tdp / "target_a", tdp / "target_b", tdp / "drafter"
        pm.pack_safetensors_model_to_sioq(sf_ta, dir_ta, abi="canonical", dense_tier="HI8", expert_tier="HI8", lib_path=lib_path, quiet=True)
        pm.pack_safetensors_model_to_sioq(sf_tb, dir_tb, abi="canonical", dense_tier="HI8", expert_tier="HI8", lib_path=lib_path, quiet=True)
        dr_res = pm.pack_safetensors_model_to_sioq(
            sf_dr, dir_dr, abi="canonical", dense_tier="CPT_I8_300", expert_tier="CPT_I8_300",
            role="drafter", target_sioq_path=dir_ta, lib_path=lib_path, quiet=True,
        )
        # Verify fc_hidden & unnamed custom_adapter were pinned to BF16 while mlp got CPT_I8_300!
        tiers = {t["name"]: t["tier"] for t in dr_res["tensors"]}
        assert tiers["mtp.fc_hidden.weight"] == "BF16", f"fc_hidden not protected: {tiers}"
        assert tiers["mtp.custom_adapter.weight"] == "BF16", f"identity adapter not auto-protected: {tiers}"
        assert tiers["mtp.layers.0.mlp.down_proj.weight"] == "CPT_I8_300", f"mlp not compressed: {tiers}"

        # Cryptographic pairing must PASS for target_a and REJECT mismatched target_b!
        assert verify_drafter_target_binding(dir_dr, dir_ta, lib_path=lib_path) is True
        assert verify_drafter_target_binding(dir_dr, dir_tb, lib_path=lib_path) is False

        print(
            f"[PASS] sioq_distill_drafter self-test (W4): "
            f"KL {res['kl_before']:.4f}->{res['kl_after']:.4f}, "
            f"alpha(T=0) {100*res['alpha_t0_before']:.1f}%->{100*res['alpha_t0_after']:.1f}%, "
            f"alpha(T=0.6) {100*res['alpha_t06_before']:.1f}%->{100*res['alpha_t06_after']:.1f}%, "
            f"identity_protect=OK (diag={det['mtp.fc_hidden.weight']['diag_energy_frac']:.2f}), "
            f"drafter_matches_target(A=True, B=False)=OK"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SiOQ v0.9.6 W4: On-Policy Target-Matched Drafter Distillation")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--lib", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        return _run_self_test(args.lib)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
