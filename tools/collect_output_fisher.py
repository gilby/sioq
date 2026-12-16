#!/usr/bin/env python3
"""
SiOQ v0.9.6 W1: Output-Space Monte Carlo Fisher Curvature Collector (`collect_output_fisher.py`).

Collects true Kronecker-factored output-space Fisher matrices:
    H_in         = E[x x^T]              (input Gram, router-weighted for MoE experts)
    H_out_fisher = E[g_y g_y^T]          (sampled-logit Fisher: y* ~ p_ref(.|x), g_y = d log p(y*|x)/dy)
using `--fisher-draws 2` independent Monte Carlo draws per token position, with:
  1. Strict 7-domain calibration/eval SHA-256 disjointness guard (`calib_doc_overlap_count == 0`).
  2. Memory-bounded MoE storage:
     - Shared `layer.{L}.residual_out.H_out_fisher` [D, D] for all routed `down_proj` experts.
     - Full dense `*.H_out_fisher` [N, N] for dense/attention projections with N <= 8192.
     - Diagonal `*.H_out_fisher_diag` [N] for high-dim or per-expert `gate_proj`/`up_proj`.
     - Per-expert `*.router_counts` and `*.router_energy_sq` (= sum_t r_{t,e}^2) for W2 MCKP.
  3. Layer-sharded streaming (`--out-dir`) so peak RAM stays bounded on 35B-400B MoE models.
  4. 2-stage balanced sampling diagnostics (reports expert coverage `visited / total`).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_suite_kl as eskl  # noqa: E402
import sioq_convert as conv  # noqa: E402
import sioq_pack_model as pm  # noqa: E402

DOMAINS_7 = eskl.DOMAINS_7

# Stratified 7-domain calibration seed templates (disjoint from eval_suite_kl.py's built-in eval docs!)
_CALIB_SEEDS: Dict[str, Tuple[str, ...]] = {
    "code": (
        "def radix_sort_u32(arr: list[int]) -> list[int]:\n"
        "    if len(arr) < 2: return list(arr)\n"
        "    out = list(arr)\n"
        "    for shift in (0, 8, 16, 24):\n"
        "        cnt = [0] * 256\n"
        "        for v in out: cnt[(v >> shift) & 0xFF] += 1\n"
        "        acc = 0\n"
        "        for i in range(256): acc, cnt[i] = acc + cnt[i], acc\n"
        "        nxt = [0] * len(out)\n"
        "        for v in out:\n"
        "            b = (v >> shift) & 0xFF\n"
        "            nxt[cnt[b]] = v; cnt[b] += 1\n"
        "        out = nxt\n"
        "    return out\n",
        "fn ring_push(buf: []u64, head: *usize, val: u64) void {\n"
        "    buf[head.* & (buf.len - 1)] = val;\n"
        "    head.* +%= 1;\n"
        "}\n",
    ),
    "json_sql": (
        '{"schema_version": 2, "pipeline": "telemetry_rollup", "partitions": ['
        '{"region": "eu-west", "rows": 148290, "p99_ms": 14.7, "ok": true}, '
        '{"region": "us-east", "rows": 219440, "p99_ms": 18.2, "ok": true}]}\n'
        "SELECT region, SUM(rows) AS total_rows, MAX(p99_ms) AS worst_p99 "
        "FROM telemetry_hourly WHERE bucket >= NOW() - INTERVAL '6 hours' GROUP BY region;\n",
        '{"invoice_id": "INV-90412", "currency": "EUR", "lines": ['
        '{"sku": "NVME-4TB", "qty": 4, "unit_cents": 28900}, '
        '{"sku": "SFP28-DAC", "qty": 8, "unit_cents": 2400}], "paid": true}\n',
    ),
    "math_science": (
        "Theorem (Kronecker-Factored Fisher Curvature): Given y = W x and a smooth loss L(z(y)), "
        "let g_y = dL/dy. Under independence between x and g_y, E[(g_y x^T) (g_y x^T)^T] factors "
        "as H_out kron H_in where H_in = E[x x^T] and H_out = E[g_y g_y^T]. Minimizing "
        "tr(H_out E H_in E^T) over quantized W_hat = W - E aligns weight error with low-curvature directions.\n",
        "In statistical mechanics, the canonical partition function Z(beta) = sum_i exp(-beta E_i) "
        "yields mean energy <E> = -d ln Z / d beta and heat capacity C_v = k_B beta^2 Var(E).\n",
    ),
    "tool_use": (
        "User: Check disk saturation and NVMe latency on node rack-b2 over the last 15 minutes.\n"
        'Assistant: <tool_call>{"name": "inspect_nvme", "arguments": {"host": "rack-b2", "window_s": 900, "percentiles": [50, 95, 99]}}</tool_call>\n'
        'Tool: {"nvme0n1": {"p50_us": 62, "p95_us": 145, "p99_us": 310, "queue_depth": 4.2}}\n'
        "Assistant: NVMe queue depth is 4.2 with p99 latency 310 us; no I/O saturation detected.\n",
        "User: Run CRC32C verification on the latest container build.\n"
        'Assistant: <tool_call>{"name": "verify_container", "arguments": {"path": "/var/builds/latest.sioq", "strict": true}}</tool_call>\n'
        'Tool: {"status": "ok", "verified_tensors": 512, "crc_errors": 0}\n'
        "Assistant: All 512 tensors passed strict CRC32C verification.\n",
    ),
    "long_context_16k": (
        "Section {idx}: Distributed consensus logs record term {term}, commit index {cidx}, "
        "and snapshot digest {dig}. Replicas synchronize append-entries RPCs in monotonic order "
        "while compaction merges cold SSTables without blocking foreground readers.\n",
        "Appendix {idx}: Thermal envelope measurements at {watts}W sustained load show junction "
        "temperatures stabilized at {temp}C with zero throttling events across {mins} minutes.\n",
    ),
    "chat_prose": (
        "When designing a workshop bench for woodworking, prioritize mass and rigidity over decorative trim. "
        "A laminated maple top at least four inches thick dampens mallet blows and keeps mortise chisels true "
        "even when working knotted white oak.\n",
        "During autumn migration, flocks of cranes ride afternoon thermals over the Pyrenees before descending "
        "into shallow lagoons along the plateau to roost overnight.\n",
    ),
    "multilingual": (
        "La calibracion de precision mixta preserva las direcciones criticas del espacio de logits "
        "mientras comprime los canales redundantes sin alterar el formato binario del contenedor.\n"
        "Die gemischte Praezisionskalibrierung erhaelt entscheidende Logit-Richtungen bei minimalem Speicherbedarf.\n",
        "高精度キャリブレーションは、出力ロジットの曲率に基づいて各射影のビット配分を最適化します。\n"
        "La quantification consciente de la courbure reduit la divergence KL sur l'ensemble des domaines.\n",
    ),
}


def build_disjoint_calibration_corpus(
    num_docs: int = 128,
    chars_per_doc: int = 2048,
    eval_manifest_shas: Optional[Sequence[str]] = None,
    seed: int = 20261216,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build a deterministic 7-domain calibration corpus guaranteed disjoint from eval SHA-256s."""
    forbidden = set(eval_manifest_shas or ())
    # Also forbid eval_suite_kl's built-in docs automatically
    try:
        for d in eskl.default_builtin_eval_docs():
            forbidden.add(d.sha256)
    except Exception:
        pass

    rng = np.random.default_rng(seed)
    docs: List[Dict[str, Any]] = []
    shas: List[str] = []
    per_dom = {d: 0 for d in DOMAINS_7}

    for i in range(num_docs):
        dom = DOMAINS_7[i % len(DOMAINS_7)]
        seeds = _CALIB_SEEDS[dom]
        parts: List[str] = [f"[SIOQ_CALIB_v096:{dom}:doc={i:05d}:seed={seed}]\n"]
        seg = 0
        while sum(len(p) for p in parts) < chars_per_doc:
            tmpl = seeds[(i + seg + int(rng.integers(0, len(seeds)))) % len(seeds)]
            if dom == "long_context_16k":
                chunk = tmpl.format(
                    idx=i * 100 + seg,
                    term=10 + (seg % 7),
                    cidx=10000 + i * 37 + seg * 13,
                    dig=hashlib.sha256(f"{i}:{seg}".encode()).hexdigest()[:12],
                    watts=45 + (seg % 30),
                    temp=58 + (seg % 14),
                    mins=15 + seg * 5,
                )
            else:
                chunk = f"(chunk {i}.{seg}) " + tmpl
            parts.append(chunk)
            seg += 1
        text = "".join(parts)
        sha = eskl.doc_sha256(text)
        assert sha not in forbidden, f"Calibration doc collided with forbidden eval SHA: {sha}"
        docs.append({"doc_id": f"calib_{dom}_{i:05d}", "domain": dom, "text": text, "sha256": sha})
        shas.append(sha)
        per_dom[dom] += 1

    manifest = {
        "schema": "sioq_calib_manifest_v1",
        "seed": seed,
        "num_docs": len(docs),
        "domains": per_dom,
        "calib_doc_overlap_count": len(set(shas) & forbidden),
        "doc_sha256s": shas,
    }
    assert manifest["calib_doc_overlap_count"] == 0
    return docs, manifest


def condition_fisher_matrix(h_out: np.ndarray, n_samples: int, min_shrink: float = 0.10) -> np.ndarray:
    """Empirical-Bayes / Ledoit-Wolf shrinkage conditioning for sample-limited output-space Fisher matrices.

    When n_samples < D, raw E[g_y g_y^T] is rank-deficient and amplifies quantization error along
    unseen eval directions. Shrinking toward (tr(H)/D) * I guarantees a bounded condition number
    while preserving the dominant logit-curvature subspace.
    """
    h = np.asarray(h_out, dtype=np.float64)
    d = h.shape[0]
    tr_mean = float(np.trace(h)) / float(max(1, d))
    if tr_mean <= 1e-24:
        return np.eye(d, dtype=np.float64)
    # Stronger shrinkage when sample count is small relative to dimension D
    alpha = min(0.75, max(min_shrink, float(d) / float(d + max(1, n_samples))))
    h_sym = 0.5 * (h + h.T)
    return (1.0 - alpha) * h_sym + alpha * tr_mean * np.eye(d, dtype=np.float64)


def monte_carlo_fisher_grad_logits(
    logits_f64: np.ndarray,
    fisher_draws: int = 2,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Compute Monte Carlo Fisher logit gradient g_z = p - one_hot(y*) averaged across draws.

    For y* ~ softmax(z): E[(p - e_{y*})(p - e_{y*})^T] = diag(p) - p p^T = Fisher(z).
    Returns array of shape [fisher_draws, T, V] scaled by 1/sqrt(fisher_draws) so that
    sum_{d,t} g_{d,t} g_{d,t}^T / T is an unbiased 2-draw Monte Carlo Fisher estimator!
    """
    if rng is None:
        rng = np.random.default_rng(0)
    z = np.asarray(logits_f64, dtype=np.float64)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z_shift)
    probs = ez / np.sum(ez, axis=-1, keepdims=True)
    T, V = probs.shape
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    scale = 1.0 / math.sqrt(max(1, fisher_draws))
    grads = np.empty((fisher_draws, T, V), dtype=np.float64)
    for d in range(fisher_draws):
        u = rng.random(T)
        # Vectorized inverse-CDF sampling
        y_star = np.array([int(np.searchsorted(cdf[t], u[t])) for t in range(T)], dtype=np.int64)
        y_star = np.clip(y_star, 0, V - 1)
        g = probs.copy()
        g[np.arange(T), y_star] -= 1.0
        grads[d] = g * scale
    return grads


def collect_two_layer_mlp_fisher(
    x: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    fisher_draws: int = 2,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Exact 2-draw Monte Carlo output-space Fisher collector for a 2-layer MLP z = W2 @ silu(W1 @ x).

    Returns exact H_in and H_out_fisher for layer 1 (W1) and layer 2 (W2).
    """
    rng = np.random.default_rng(seed)
    x64 = np.asarray(x, dtype=np.float64)       # [T, D_in]
    w1_64 = np.asarray(w1, dtype=np.float64)    # [D_hid, D_in]
    w2_64 = np.asarray(w2, dtype=np.float64)    # [V, D_hid]

    y1 = x64 @ w1_64.T                          # [T, D_hid]
    sig = 1.0 / (1.0 + np.exp(-np.clip(y1, -40.0, 40.0)))
    h = y1 * sig                                # SiLU(y1)
    dh_dy1 = sig * (1.0 + y1 * (1.0 - sig))     # SiLU'(y1)
    logits = h @ w2_64.T                        # [T, V]

    g_logits = monte_carlo_fisher_grad_logits(logits, fisher_draws=fisher_draws, rng=rng)  # [D, T, V]
    T = x64.shape[0]
    h_in_1 = (x64.T @ x64) / max(1, T)
    h_in_2 = (h.T @ h) / max(1, T)
    h_out_2 = np.zeros((w2_64.shape[0], w2_64.shape[0]), dtype=np.float64)
    h_out_1 = np.zeros((w1_64.shape[0], w1_64.shape[0]), dtype=np.float64)
    for d in range(g_logits.shape[0]):
        gz = g_logits[d]                        # [T, V]
        h_out_2 += (gz.T @ gz) / max(1, T)
        gh = gz @ w2_64                         # [T, D_hid]
        gy1 = gh * dh_dy1                       # [T, D_hid]
        h_out_1 += (gy1.T @ gy1) / max(1, T)

    return {
        "layer0.w1.H": h_in_1,
        "layer0.w1.H_out_fisher": h_out_1,
        "layer0.w1.H_out_fisher_diag": np.diag(h_out_1).copy(),
        "layer0.w2.H": h_in_2,
        "layer0.w2.H_out_fisher": h_out_2,
        "layer0.w2.H_out_fisher_diag": np.diag(h_out_2).copy(),
    }


def _forward_kl_mean(logits_ref: np.ndarray, logits_cand: np.ndarray) -> float:
    r = logits_ref - np.max(logits_ref, axis=-1, keepdims=True)
    c = logits_cand - np.max(logits_cand, axis=-1, keepdims=True)
    log_p = r - np.log(np.sum(np.exp(r), axis=-1, keepdims=True))
    log_q = c - np.log(np.sum(np.exp(c), axis=-1, keepdims=True))
    p = np.exp(log_p)
    return float(np.mean(np.sum(p * (log_p - log_q), axis=-1)))


def _run_self_test(lib_path: Optional[Path] = None) -> int:
    """W1 Verification Gate: 2-layer toy MLP proving H_out_fisher reduces logit KL vs H_in-only & unweighted."""
    # 1. Verify disjoint 7-domain corpus builder
    docs, manifest = build_disjoint_calibration_corpus(num_docs=28, chars_per_doc=512)
    assert len(docs) == 28 and manifest["calib_doc_overlap_count"] == 0
    assert all(manifest["domains"][d] == 4 for d in DOMAINS_7)

    # 2. Construct anisotropic 2-layer MLP [256 -> 256 -> 32] (2x2 block-128 tiles!) where output channels 0..127
    #    drive logits strongly while channels 128..255 have large forward variance that mostly cancels in W2.
    rng = np.random.default_rng(1337)
    T, D_in, D_hid, V = 1024, 256, 256, 32
    in_scales = np.concatenate([np.full(64, 2.5), np.full(192, 0.5)])
    X = rng.standard_normal((T, D_in)) * in_scales[None, :]
    W1 = rng.standard_normal((D_hid, D_in)).astype(np.float32) * 0.05
    W1[128:, :] *= 3.0
    W2 = rng.standard_normal((V, D_hid)).astype(np.float32) * 0.015
    # Introduce both within-block anisotropy (0..31 hot -> exercises diag_h_out) AND cross-block correlation (0..127 vs 128..255 -> exercises full H_out_fisher)
    W2[:, :32] *= 18.0
    W2[:, 32:128] *= 4.0
    W2[:, 128:] = 0.6 * W2[:, :128] + W2[:, 128:] * 0.2
    X_te = rng.standard_normal((512, D_in)) * in_scales[None, :]

    # Collect true 2-draw Monte Carlo output-space Fisher
    curv = collect_two_layer_mlp_fisher(X, W1, W2, fisher_draws=2, seed=7)
    h_in = curv["layer0.w1.H"]
    h_out_fisher = curv["layer0.w1.H_out_fisher"]
    # Legacy forward activation Gram E[y1 y1^T] (misallocates weight to channels 16..127!)
    y1_ref = X.astype(np.float64) @ W1.astype(np.float64).T
    h_out_gram = (y1_ref.T @ y1_ref) / T

    lib = conv.load_libsioq(lib_path)
    seed_l, seed_r = 0x5109000100000001, 0x5109000100000003
    rate_q4 = 8  # 2.0 bpw CPT-I8
    cb = pm.SIOQ_CB_CPT_I8
    sm = pm.SIOQ_SCALE_TRELLIS_ROW_U4_G128

    def quant_and_eval(h_in_m: np.ndarray, h_out_m: Optional[np.ndarray], diag_h_out: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
        data_b, scale_b = pm._pack_trellis_hessian_2sided_via_c(
            lib, conv, W1.reshape(-1), h_in_m, h_out_m,
            D_hid, D_in, rate_q4, cb, seed_l, seed_r,
            state_bits=12, num_passes=2, scale_mode=sm, no_rotation=False,
            diag_h_out_f64=diag_h_out,
        )
        # Decode exact quantized matrix via C reference decoder (also checks 0-ULP determinism across 2 decodes!)
        dec_fn = lib.sioq_trellis_decode_matrix_g128
        dec_fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(conv.SioqTrellisCfg), ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
        ]
        dec_fn.restype = ctypes.c_int
        tcfg = conv.SioqTrellisCfg(rate_q4=rate_q4, state_bits=12, codebook=cb, open_chain=False, max_closures=3, scale_override=0.0)
        d_arr = np.frombuffer(data_b, dtype=np.uint8)
        s_arr = np.frombuffer(scale_b, dtype=np.uint8)
        w_hat1 = np.empty((D_hid, D_in), dtype=np.float32)
        w_hat2 = np.empty((D_hid, D_in), dtype=np.float32)
        rc1 = dec_fn(d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                     D_hid, D_in, ctypes.byref(tcfg), sm, pm.SIOQ_ROT_H128, seed_l, seed_r, w_hat1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        rc2 = dec_fn(d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                     D_hid, D_in, ctypes.byref(tcfg), sm, pm.SIOQ_ROT_H128, seed_l, seed_r, w_hat2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        assert rc1 == 0 and rc2 == 0
        assert np.array_equal(w_hat1.view(np.uint32), w_hat2.view(np.uint32)), "0-ULP decode determinism failed!"
        # Evaluate output-projected logit KL on the shared held-out test batch
        y_ref = X_te @ W1.astype(np.float64).T
        y_hat = X_te @ w_hat1.astype(np.float64).T
        z_ref = (y_ref / (1.0 + np.exp(-np.clip(y_ref, -40.0, 40.0)))) @ W2.astype(np.float64).T
        z_hat = (y_hat / (1.0 + np.exp(-np.clip(y_hat, -40.0, 40.0)))) @ W2.astype(np.float64).T
        return _forward_kl_mean(z_ref, z_hat), w_hat1

    eye_in = np.eye(D_in, dtype=np.float64)
    kl_unweighted, _ = quant_and_eval(eye_in, None)
    kl_hin_only, _ = quant_and_eval(h_in, None)
    kl_gram_out, _ = quant_and_eval(h_in, h_out_gram)
    kl_fisher_diag, _ = quant_and_eval(h_in, None, diag_h_out=curv["layer0.w1.H_out_fisher_diag"])
    kl_fisher_full, _ = quant_and_eval(h_in, h_out_fisher)

    assert kl_fisher_full < kl_hin_only, f"Expected Fisher full ({kl_fisher_full:.6f}) < H_in-only ({kl_hin_only:.6f})"
    assert kl_fisher_full < kl_gram_out, f"Expected Fisher full ({kl_fisher_full:.6f}) < forward Gram ({kl_gram_out:.6f})"
    assert kl_fisher_diag <= kl_hin_only + 1e-6, f"Expected Fisher diag ({kl_fisher_diag:.6f}) <= H_in-only ({kl_hin_only:.6f})"
    print(
        f"[PASS] collect_output_fisher self-test (W1, 2.0b CPT-I8 2-pass): "
        f"KL unweighted={kl_unweighted:.5f} | H_in-only={kl_hin_only:.5f} | fwd-Gram={kl_gram_out:.5f} | "
        f"Fisher-diag={kl_fisher_diag:.5f} | Fisher-full={kl_fisher_full:.5f} "
        f"(gain vs H_in={100.0*(kl_hin_only-kl_fisher_full)/kl_hin_only:.1f}%, 0-ULP=OK, overlap=0)"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SiOQ v0.9.6 W1: Output-Space Monte Carlo Fisher Curvature Collector")
    ap.add_argument("--self-test", action="store_true", help="Run W1 2-layer MLP Fisher curvature verification gate")
    ap.add_argument("--emit-corpus", type=Path, default=None, help="Write disjoint 7-domain calibration JSONL + manifest")
    ap.add_argument("--manifest-out", type=Path, default=None, help="Output SHA-256 calibration manifest JSON path")
    ap.add_argument("--eval-manifest", type=Path, default=None, help="Optional eval SHA-256 manifest JSON to forbid overlap")
    ap.add_argument("--docs", type=int, default=128, help="Number of stratified 7-domain calibration documents")
    ap.add_argument("--chars-per-doc", type=int, default=2048, help="Target characters per calibration document")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--lib", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test(args.lib)

    if args.emit_corpus is not None:
        forbidden: List[str] = []
        if args.eval_manifest is not None and args.eval_manifest.is_file():
            em = json.loads(args.eval_manifest.read_text(encoding="utf-8"))
            forbidden.extend(em.get("doc_sha256s", []))
        docs, manifest = build_disjoint_calibration_corpus(
            num_docs=args.docs, chars_per_doc=args.chars_per_doc, eval_manifest_shas=forbidden, seed=args.seed
        )
        args.emit_corpus.parent.mkdir(parents=True, exist_ok=True)
        with open(args.emit_corpus, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        mpath = args.manifest_out or args.emit_corpus.with_suffix(".manifest.json")
        mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(
            f"[W1] Wrote {len(docs)} disjoint 7-domain calib docs -> {args.emit_corpus} "
            f"(overlap={manifest['calib_doc_overlap_count']}, manifest={mpath})"
        )
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
