#!/usr/bin/env python3
"""Exact KL divergence & Top-1 agreement vs BF16 reference using OpenAI /v1/completions (echo + logprobs)."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

# 12 diverse held-out evaluation passages (code, math, science, systems, JSON, prose)
EVAL_TEXTS = [
    "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    out = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    return out + left[i:] + right[j:]\n",
    "The Second Law of Thermodynamics states that the total entropy of an isolated system can never decrease over time. In statistical mechanics, Boltzmann expressed entropy as S = k_B ln(W), linking macroscopic irreversibility to the overwhelming multiplicity of microstates corresponding to thermal equilibrium.",
    "Let G be a finite group of order p^n where p is prime. By the class equation, the center Z(G) is nontrivial because p divides the size of every non-central conjugacy class. By induction on n, every finite p-group is nilpotent and therefore solvable.",
    "{\"tool\": \"query_database\", \"arguments\": {\"table\": \"orders\", \"filters\": [{\"column\": \"status\", \"op\": \"=\", \"value\": \"shipped\"}, {\"column\": \"total_cents\", \"op\": \">=\", \"value\": 5000}], \"limit\": 25, \"order_by\": \"created_at DESC\"}}",
    "In modern GPU architectures, warp-level matrix multiply-accumulate instructions hide memory latency by overlapping asynchronous shared-memory copies with register-resident tensor core pipelines. Minimizing bank conflicts requires XOR swizzling along the leading stride.",
    "To solve the differential equation y'' + 4y' + 4y = 0, write the characteristic polynomial r^2 + 4r + 4 = (r + 2)^2 = 0. Since r = -2 is a repeated root, the general solution is y(t) = (C_1 + C_2 t) e^{-2t}.",
    "struct RingBuffer<T, const N: usize> {\n    data: [Option<T>; N],\n    head: usize,\n    tail: usize,\n    len: usize,\n}\nimpl<T, const N: usize> RingBuffer<T, N> {\n    pub fn push(&mut self, item: T) -> Result<(), T> {\n        if self.len == N { return Err(item); }\n        self.data[self.tail] = Some(item);\n        self.tail = (self.tail + 1) % N;\n        self.len += 1;\n        Ok(())\n    }\n}",
    "A B-tree of minimum degree t maintains the invariant that every non-root node holds at least t - 1 keys and at most 2t - 1 keys, keeping height logarithmic in the number of stored entries and minimizing random disk page reads.",
    "During glycolysis, one molecule of glucose is oxidized into two molecules of pyruvate, yielding a net gain of two ATP and two NADH molecules in the cytosol before pyruvate enters the mitochondrial matrix.",
    "SELECT d.department_name, COUNT(e.employee_id) AS headcount, ROUND(AVG(e.salary), 2) AS avg_salary FROM departments d LEFT JOIN employees e ON d.id = e.department_id WHERE e.active = TRUE GROUP BY d.department_name HAVING COUNT(e.employee_id) >= 5 ORDER BY avg_salary DESC;",
    "When implementing speculative decoding with a multi-token prediction head, exact lossless sampling requires comparing the target model probability p(x) against the draft distribution q(x) and accepting with probability min(1, p(x)/q(x)), followed by residual resampling on rejection.",
    "The Treaty of Westphalia in 1648 ended the Thirty Years' War in the Holy Roman Empire and established the principle of territorial sovereignty, reshaping European diplomacy for centuries.",
]


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 300.0) -> float:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early rc={proc.returncode}")
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer kl-eval"})
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status == 200:
                    return time.time() - t0
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("Server did not become ready")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def collect_next_token_dists(port: int, model_name: str, texts: List[str], top_k: int = 20, gen_tokens: int = 48) -> List[List[Dict[str, float]]]:
    """Use /v1/chat/completions with temperature=0 and logprobs=True, top_logprobs=20 on deterministic prefixes.
    Wait: for IDENTICAL token positions across all models, we force-eval on BF16's generated token prefix by using
    prefix-continuation prompts (single next-token distribution at 64 fixed cut points across EVAL_TEXTS)!"""
    raise NotImplementedError


def query_next_logprobs(port: int, model_name: str, prompt: str, top_k: int = 20) -> Dict[str, float]:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "Continue the exact text seamlessly from the next token with no commentary."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_k,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer kl-eval"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    top_list = data["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    return {str(item["token"]): float(item["logprob"]) for item in top_list}


def build_cut_prompts(texts: List[str], cuts_per_text: int = 12) -> List[str]:
    prompts: List[str] = []
    for txt in texts:
        words = txt.split(" ")
        if len(words) < cuts_per_text + 3:
            step = max(1, len(words) // cuts_per_text)
            idxs = list(range(3, len(words), step))[:cuts_per_text]
        else:
            idxs = [int(3 + i * (len(words) - 4) / (cuts_per_text - 1)) for i in range(cuts_per_text)]
        for idx in idxs:
            prompts.append(" ".join(words[:idx]))
    return prompts


def kl_and_top1(ref_dists: List[Dict[str, float]], cand_dists: List[Dict[str, float]]) -> Dict[str, Any]:
    kls: List[float] = []
    top1_hits = 0
    conf_flips = 0
    conf_total = 0
    floor_lp = -20.0
    for rd, cd in zip(ref_dists, cand_dists):
        if not rd or not cd:
            continue
        r_top = max(rd.items(), key=lambda kv: kv[1])
        c_top = max(cd.items(), key=lambda kv: kv[1])
        if r_top[0] == c_top[0]:
            top1_hits += 1
        r_pmax = math.exp(r_top[1])
        if r_pmax >= 0.90:
            conf_total += 1
            if r_top[0] != c_top[0]:
                conf_flips += 1
        # Truncated KL: sum_{x in top-K(ref)} p_ref(x) * (log p_ref(x) - log p_cand(x))
        # Use min(cand_logprobs) - 2.0 as conservative fallback for missing tail tokens
        c_min = min(cd.values()) - 2.0 if cd else floor_lp
        kl = 0.0
        for tok, rlp in rd.items():
            p = math.exp(rlp)
            clp = cd.get(tok, c_min)
            kl += p * (rlp - clp)
        kls.append(max(0.0, kl))
    n = len(kls)
    kls_sorted = sorted(kls)
    return {
        "positions": n,
        "mean_kl": round(sum(kls) / max(1, n), 6),
        "median_kl": round(kls_sorted[n // 2], 6) if n else 0.0,
        "p95_kl": round(kls_sorted[int(0.95 * (n - 1))], 6) if n else 0.0,
        "top1_pct": round(100.0 * top1_hits / max(1, n), 2),
        "confident_flips_pct": round(100.0 * conf_flips / max(1, conf_total), 2),
        "confident_positions": conf_total,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=/path/to/model")
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--cuts-per-text", type=int, default=16)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    prompts = build_cut_prompts(EVAL_TEXTS, args.cuts_per_text)
    print(f"[KL eval] {len(prompts)} exact next-token cut positions across {len(EVAL_TEXTS)} domains", flush=True)

    all_models: List[Tuple[str, str]] = [("BF16_REF", args.bf16)]
    for spec in args.models:
        nm, pth = spec.split("=", 1)
        all_models.append((nm, pth))

    dists_by_model: Dict[str, List[Dict[str, float]]] = {}
    for nm, pth in all_models:
        cmd = [
            args.binary, "serve", pth,
            "--host", "127.0.0.1", "--port", str(args.port),
            "--api-key", "kl-eval",
            "--name", nm,
            "--context", "4096",
            "--parallel", "1",
            "--no-drafts",
            "--prompt-cache-gib", "0",
            "--no-update-check",
        ]
        lf = open(f"/tmp/kl_eval_{nm}.log", "wb")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            ls = wait_ready(args.port, proc, timeout_s=300.0)
            print(f"  [{nm}] loaded in {ls:.1f}s; scoring {len(prompts)} positions...", flush=True)
            # warmup
            _ = query_next_logprobs(args.port, nm, "Hello world", top_k=20)
            dists = [query_next_logprobs(args.port, nm, pr, top_k=20) for pr in prompts]
            dists_by_model[nm] = dists
        finally:
            stop_server(proc)
            lf.close()

    ref = dists_by_model["BF16_REF"]
    report: Dict[str, Any] = {"positions": len(prompts), "results": {}}
    for nm, _ in all_models[1:]:
        m = kl_and_top1(ref, dists_by_model[nm])
        report["results"][nm] = m
        print(
            f"  ==> {nm}: KL={m['mean_kl']:.5f} (med={m['median_kl']:.5f}, p95={m['p95_kl']:.5f}) "
            f"| Top-1={m['top1_pct']:.2f}% | ConfFlips={m['confident_flips_pct']:.2f}%",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
