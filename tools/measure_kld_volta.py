#!/usr/bin/env python3
"""
Measure exact teacher-forced KLD and Top-1 agreement between two served checkpoints
(e.g. Track A 7.6 bpw reference vs Track B1+ 4.5 bpw candidate) using TensorFold's
/v1/completions logprobs=20 endpoint across 100 teacher-forced prefix points
spanning CUDA, Python, technical prose, math proofs, and JSON tool calls.

Usage:
  1. Capture reference logprobs:
       python3 measure_kld_volta.py --url http://127.0.0.1:8091 --save ref_track_a.json
  2. Compare candidate against reference:
       python3 measure_kld_volta.py --url http://127.0.0.1:8091 --compare ref_track_a.json --out kld_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

PASSAGES: List[Dict[str, str]] = [
    {
        "id": "code_cuda",
        "text": (
            "template <int BN, int BK>\n"
            "__global__ void fused_dequant_gemm(const uint8_t* __restrict__ codes,\n"
            "                                   const uint8_t* __restrict__ scales,\n"
            "                                   const half* __restrict__ x,\n"
            "                                   half* __restrict__ y,\n"
            "                                   int M, int N, int K, float global_scale) {\n"
            "    __shared__ half smem_x[BK][BN + 8];\n"
            "    int tid = threadIdx.x;\n"
            "    int row = blockIdx.y * BN + (tid >> 2);\n"
            "    float acc = 0.0f;\n"
            "    for (int k0 = 0; k0 < K; k0 += BK) {\n"
            "        int k = k0 + (tid & 3) * 8;\n"
            "        if (row < N && k < K) {\n"
            "            uint32_t packed = reinterpret_cast<const uint32_t*>(codes + (size_t)row * (K / 2) + k / 2)[0];\n"
            "            uint8_t sc = scales[(size_t)row * (K / 16) + k / 16];\n"
            "            acc += __half2float(x[k]) * float(packed & 0xF) * float(sc);\n"
            "        }\n"
            "    }\n"
            "    if (row < N) y[row] = __float2half(acc * global_scale);\n"
            "}\n"
        ),
    },
    {
        "id": "code_python",
        "text": (
            "def dijkstra_shortest_paths(graph: dict[int, list[tuple[int, float]]], source: int) -> dict[int, float]:\n"
            "    import heapq\n"
            "    dist: dict[int, float] = {source: 0.0}\n"
            "    heap: list[tuple[float, int]] = [(0.0, source)]\n"
            "    visited: set[int] = set()\n"
            "    while heap:\n"
            "        d, u = heapq.heappop(heap)\n"
            "        if u in visited:\n"
            "            continue\n"
            "        visited.add(u)\n"
            "        for v, w in graph.get(u, ()):\n"
            "            nd = d + w\n"
            "            if nd < dist.get(v, float('inf')):\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(heap, (nd, v))\n"
            "    return dist\n"
        ),
    },
    {
        "id": "prose_tech",
        "text": (
            "Modern memory-bound transformer inference is governed by the arithmetic intensity of each layer. "
            "During single-stream autoregressive decoding, weight matrices are read once per generated token, "
            "making effective HBM2 bandwidth the dominant bottleneck. Speculative decoding amortizes weight "
            "reads across K verification tokens in parallel, raising arithmetic intensity from M=1 toward the "
            "hardware ridge point where tensor core throughput overtakes memory traffic. However, on legacy "
            "architectures without native 4-bit tensor instructions, software dequantization into FP16 must "
            "execute entirely in registers to avoid spilling through shared memory or starving warp schedulers."
        ),
    },
    {
        "id": "math_reasoning",
        "text": (
            "Theorem: Let A be a real symmetric n x n matrix with eigenvalues lambda_1 >= lambda_2 >= ... >= lambda_n. "
            "By the Courant-Fischer min-max principle, the k-th eigenvalue satisfies "
            "lambda_k = max_{dim(S)=k} min_{x in S, ||x||_2=1} x^T A x. "
            "Proof sketch: Write A = Q Lambda Q^T where Q is orthogonal with columns q_1, ..., q_n. "
            "For any k-dimensional subspace S, S intersects span(q_k, ..., q_n) nontrivially because "
            "k + (n - k + 1) = n + 1 > n. Choosing a unit vector x in that intersection yields x^T A x <= lambda_k, "
            "and equality holds for S = span(q_1, ..., q_k)."
        ),
    },
    {
        "id": "json_tool",
        "text": (
            '{"tool_calls": [{"id": "call_01", "type": "function", "function": {"name": "schedule_maintenance", '
            '"arguments": {"cluster": "volta-pool", "devices": [0, 3], "power_limit_w": 200, '
            '"verify_crc32c": true, "gates": {"kld_max": 0.036, "decode_tps_min": 154.0, "prefill_tps_min": 5657.0}}}}]}'
        ),
    },
]


def make_prefixes(text: str, n_points: int = 20) -> List[str]:
    """Generate n_points increasing teacher-forced prefixes spanning 15%..95% of text."""
    L = len(text)
    out = []
    for i in range(n_points):
        frac = 0.15 + 0.80 * (i / max(n_points - 1, 1))
        cut = max(12, int(L * frac))
        out.append(text[:cut])
    return out


def fetch_next_logprobs(url: str, prompt: str, top_k: int = 20) -> Dict[str, float]:
    body = json.dumps({
        "model": "model",
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
        "logprobs": top_k,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    lp = choice.get("logprobs") or {}
    tops = lp.get("top_logprobs")
    if not tops or not tops[0]:
        raise RuntimeError(f"Server did not return top_logprobs; lp={lp}")
    return {str(k): float(v) for k, v in tops[0].items()}


def compute_kld(ref_rows: List[Dict[str, float]], cand_rows: List[Dict[str, float]]) -> Dict[str, float]:
    n = min(len(ref_rows), len(cand_rows))
    kld_sum = 0.0
    top1_match = 0
    valid = 0
    for i in range(n):
        pr = ref_rows[i]
        pc = cand_rows[i]
        if not pr or not pc:
            continue
        ref_top1 = max(pr.items(), key=lambda kv: kv[1])[0]
        cand_top1 = max(pc.items(), key=lambda kv: kv[1])[0]
        if ref_top1 == cand_top1:
            top1_match += 1

        cand_floor = min(pc.values()) - 1.0
        kl = 0.0
        p_ref_top = 0.0
        p_cand_top = 0.0
        for tok, lp_r in pr.items():
            p_r = math.exp(lp_r)
            lp_c = pc.get(tok, cand_floor)
            p_c = math.exp(lp_c)
            p_ref_top += p_r
            p_cand_top += p_c
            kl += p_r * (lp_r - lp_c)
        p_ref_tail = max(1e-12, 1.0 - p_ref_top)
        p_cand_tail = max(1e-12, 1.0 - p_cand_top)
        kl += p_ref_tail * math.log(p_ref_tail / p_cand_tail)
        kld_sum += max(0.0, kl)
        valid += 1
    return {
        "tokens": valid,
        "kld": kld_sum / max(valid, 1),
        "top1_agree": top1_match / max(valid, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--points", type=int, default=20)
    ap.add_argument("--save", help="Save captured reference logprobs JSON")
    ap.add_argument("--compare", help="Compare against saved reference logprobs JSON")
    ap.add_argument("--out", help="Write summary JSON")
    args = ap.parse_args()

    captured: Dict[str, List[Dict[str, float]]] = {}
    for p in PASSAGES:
        prefixes = make_prefixes(p["text"], n_points=args.points)
        rows = [fetch_next_logprobs(args.url, pref, top_k=args.top_k) for pref in prefixes]
        captured[p["id"]] = rows
        print(f"  captured {p['id']}: {len(rows)} teacher-forced positions", flush=True)

    if args.save:
        Path(args.save).write_text(json.dumps(captured), encoding="utf-8")
        print(f"Saved reference logprobs to {args.save}", flush=True)

    if args.compare:
        ref = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        per_passage = {}
        tot_tok = 0
        tot_kl = 0.0
        tot_t1 = 0.0
        for pid, c_rows in captured.items():
            m = compute_kld(ref[pid], c_rows)
            per_passage[pid] = m
            tot_tok += m["tokens"]
            tot_kl += m["kld"] * m["tokens"]
            tot_t1 += m["top1_agree"] * m["tokens"]
            print(f"  {pid:15s}: tokens={m['tokens']:3d} KLD={m['kld']:.5f} top1={m['top1_agree']*100:.2f}%", flush=True)
        summary = {
            "total_tokens": tot_tok,
            "mean_kld": tot_kl / max(tot_tok, 1),
            "mean_top1_agree": tot_t1 / max(tot_tok, 1),
            "per_passage": per_passage,
        }
        print(f"OVERALL ({tot_tok} positions): KLD={summary['mean_kld']:.5f}  Top-1={summary['mean_top1_agree']*100:.2f}%", flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
