"""
Performance benchmark harness for sioq-bench:
  - Streaming single-stream decode (c=1) across Code, Chat, and Math (TTFT, decode tok/s, ITL p50/p95)
  - Concurrency scaling (lite: c=4; full: c=1, 2, 4, 8) for distinct & shared-prefix requests
  - Prefill ladder (lite: pp2K, pp8K; full: pp2K, pp8K, pp32K, pp64K, auto-clamped to --max-context)
  - Prefix-cache hit speedup check (cold vs warm 8K prefix)
  - Multi-turn DynaMoE / session warmup curve (Turn 1 -> Turn 6)
  - T=0 determinism check (repeat hash match)
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import random
import statistics
import time
from typing import Any, Dict, List, Optional

from .client import ChatResult, OpenAIClient, extract_telemetry_delta

_DECODE_PROMPTS: Dict[str, str] = {
    "code": (
        "Write a clean, well-documented Python implementation of a Red-Black Tree supporting "
        "`insert`, `delete`, `search`, and `in_order` traversal. Include brief inline comments explaining each rotation."
    ),
    "chat": (
        "Explain the architecture and trade-offs of modern distributed consensus algorithms (Paxos, Raft, and Viewstamped Replication) "
        "in clear prose suitable for senior systems engineers, covering leader election, log replication, and network partitions."
    ),
    "math": (
        "Provide a detailed step-by-step derivation of the Fast Walsh-Hadamard Transform (FWHT) and prove why applying "
        "random diagonal sign flips before FWHT reduces the infinity norm of arbitrary vectors with high probability."
    ),
}

_PREFILL_SENTENCES = [
    "Engine telemetry confirmed nominal thermal margins across every compute cluster rack during load ramping.",
    "Distributed storage nodes replicated erasure-coded stripes cleanly across ten-gigabit fabrics without packet loss.",
    "Matrix tiling schedulers overlapped threadgroup weight unpacking with asynchronous memory prefetch pipelines.",
    "Routing histograms across mixture-of-experts layers exhibited strong locality during multi-turn code refactoring.",
    "Deterministic checksums verified byte-for-byte parity between reference floating-point weights and zero-copy shards.",
]


def _make_prompt_of_tokens(target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    # ~4.0 chars per token for English prose; add unique salt so prefix cache doesn't distort cold prefill
    salt = f"[BENCH_SALT_{seed}_{rng.randint(100000, 999999)}] "
    target_chars = max(256, (target_tokens - 32) * 4)
    parts = [salt]
    total = len(salt)
    while total < target_chars:
        s = _PREFILL_SENTENCES[rng.randrange(len(_PREFILL_SENTENCES))]
        parts.append(s)
        total += len(s) + 1
    body = " ".join(parts)
    return f"{body}\n\nRespond with only the single word `OK`."


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_decode_c1(client: OpenAIClient, max_tokens: int = 256, repeats: int = 1) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    all_tps: List[float] = []
    all_itl: List[float] = []

    for dom, prompt in _DECODE_PROMPTS.items():
        tps_runs: List[float] = []
        ttft_runs: List[float] = []
        tok_runs: List[int] = []
        for rep in range(repeats):
            salt = f"[run={rep}] " if rep > 0 else ""
            res = client.chat_stream(
                messages=[{"role": "user", "content": salt + prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            if not res.error and res.decode_tps > 0:
                tps_runs.append(res.decode_tps)
                ttft_runs.append(res.ttft_s)
                tok_runs.append(res.completion_tokens)
                all_tps.append(res.decode_tps)
                all_itl.extend(res.inter_token_latencies_ms)
        out[dom] = {
            "decode_tps": round(statistics.mean(tps_runs), 2) if tps_runs else 0.0,
            "ttft_ms": round(statistics.mean(ttft_runs) * 1000.0, 1) if ttft_runs else 0.0,
            "tokens": int(statistics.mean(tok_runs)) if tok_runs else 0,
        }

    out["mean_decode_tps"] = round(statistics.mean(all_tps), 2) if all_tps else 0.0
    out["itl_p50_ms"] = round(_pct(all_itl, 50), 2)
    out["itl_p95_ms"] = round(_pct(all_itl, 95), 2)
    return out


def run_concurrency_level(
    client: OpenAIClient,
    concurrency: int,
    max_tokens: int = 256,
    shared_prefix: bool = False,
) -> Dict[str, Any]:
    prefix = _make_prompt_of_tokens(2048, seed=99001).rsplit("\n\n", 1)[0] if shared_prefix else ""
    prompts = []
    dom_keys = list(_DECODE_PROMPTS.keys())
    for i in range(concurrency):
        base_p = _DECODE_PROMPTS[dom_keys[i % len(dom_keys)]]
        if shared_prefix:
            prompts.append(f"{prefix}\n\n[User #{i}] {base_p}")
        else:
            prompts.append(f"[Stream #{i} distinct request] {base_p}")

    t0 = time.perf_counter()
    results: List[ChatResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(client.chat_stream, [{"role": "user", "content": p}], max_tokens, 0.0)
            for p in prompts
        ]
        for f in futs:
            results.append(f.result())
    wall_s = max(time.perf_counter() - t0, 1e-6)

    ok_res = [r for r in results if not r.error]
    tot_out_toks = sum(r.completion_tokens for r in ok_res)
    ttfts = [r.ttft_s * 1000.0 for r in ok_res]
    per_stream_tps = [r.decode_tps for r in ok_res if r.decode_tps > 0]
    return {
        "concurrency": concurrency,
        "shared_prefix": shared_prefix,
        "ok": len(ok_res),
        "errors": len(results) - len(ok_res),
        "wall_s": round(wall_s, 2),
        "aggregate_tps": round(tot_out_toks / wall_s, 2),
        "per_stream_mean_tps": round(statistics.mean(per_stream_tps), 2) if per_stream_tps else 0.0,
        "ttft_p50_ms": round(_pct(ttfts, 50), 1),
        "ttft_p95_ms": round(_pct(ttfts, 95), 1),
    }


def run_prefill_ladder(
    client: OpenAIClient,
    lengths: List[int],
    max_context: int,
    test_prefix_cache: bool = True,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for n_tok in lengths:
        if n_tok + 128 > max_context:
            results[f"pp{n_tok // 1024}K"] = {"skipped": f"> max_context ({max_context})"}
            continue
        prompt = _make_prompt_of_tokens(n_tok, seed=50000 + n_tok)
        res = client.chat_stream(messages=[{"role": "user", "content": prompt}], max_tokens=8, temperature=0.0)
        key = f"pp{n_tok // 1024}K"
        if res.error:
            results[key] = {"error": res.error}
        else:
            results[key] = {
                "prompt_tokens": res.prompt_tokens,
                "ttft_s": round(res.ttft_s, 3),
                "prefill_tps": round(res.prefill_tps, 1),
            }
            if test_prefix_cache and n_tok == 8192:
                # Re-run with identical 8K prefix + new 10-token suffix to measure prefix-cache hit speedup!
                warm_prompt = prompt.rsplit("\n\n", 1)[0] + "\n\nRespond with only the single word `READY`."
                r_warm = client.chat_stream(messages=[{"role": "user", "content": warm_prompt}], max_tokens=8, temperature=0.0)
                if not r_warm.error and r_warm.ttft_s > 0:
                    results["prefix_cache_8K"] = {
                        "cold_ttft_s": round(res.ttft_s, 3),
                        "warm_ttft_s": round(r_warm.ttft_s, 3),
                        "speedup": round(res.ttft_s / r_warm.ttft_s, 2),
                    }
    return results


def run_dynamoe_warmup_curve(client: OpenAIClient, turns: int = 5) -> Dict[str, Any]:
    """Multi-turn coding session measuring turn-by-turn decode tok/s and DynaMoE cache warmup."""
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are a concise Python systems engineer."}
    ]
    user_turns = [
        "Implement a minimal ring buffer class in Python with push and pop methods.",
        "Now add thread safety using a Lock and a non-blocking try_pop method.",
        "Add a bulk push_many(items) method that minimizes lock acquisitions.",
        "Write 4 short pytest tests covering wrap-around and full-buffer behavior.",
        "Finally, explain the memory overhead of this implementation in 3 bullet points.",
    ]
    curve: List[Dict[str, Any]] = []
    for t_i in range(min(turns, len(user_turns))):
        m0 = client.scrape_metrics()
        msgs.append({"role": "user", "content": user_turns[t_i]})
        r = client.chat_stream(messages=msgs, max_tokens=200, temperature=0.0)
        m1 = client.scrape_metrics()
        tel = extract_telemetry_delta(m0, m1)
        msgs.append({"role": "assistant", "content": r.final_answer or r.content})
        curve.append({
            "turn": t_i + 1,
            "decode_tps": round(r.decode_tps, 2),
            "ttft_ms": round(r.ttft_s * 1000.0, 1),
            "tokens": r.completion_tokens,
            **tel,
        })
    return {"turns": curve}


def run_determinism_check(client: OpenAIClient) -> Dict[str, Any]:
    prompt = "List the first 12 prime numbers separated by commas, then explain why 2 is the only even prime in one sentence."
    r1 = client.chat_stream([{"role": "user", "content": prompt}], max_tokens=128, temperature=0.0, seed=42)
    r2 = client.chat_stream([{"role": "user", "content": prompt}], max_tokens=128, temperature=0.0, seed=42)
    h1 = hashlib.sha256((r1.content + r1.reasoning).encode("utf-8")).hexdigest()[:12]
    h2 = hashlib.sha256((r2.content + r2.reasoning).encode("utf-8")).hexdigest()[:12]
    return {"exact_match": (not r1.error and not r2.error and h1 == h2), "hash_1": h1, "hash_2": h2}


def run_perf_suite(
    client: OpenAIClient,
    profile: str = "lite",
    max_context: int = 131072,
    verbose: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    m_start = client.scrape_metrics()
    perf: Dict[str, Any] = {"profile": profile}

    if verbose:
        print(f"[perf] Running c=1 decode ({profile})...", flush=True)
    perf["decode_c1"] = run_decode_c1(client, max_tokens=256 if profile == "lite" else 512, repeats=1 if profile == "lite" else 2)

    if verbose:
        print(f"[perf] Running concurrency scaling...", flush=True)
    if profile == "lite":
        perf["concurrency"] = [
            run_concurrency_level(client, 4, max_tokens=200, shared_prefix=False),
            run_concurrency_level(client, 4, max_tokens=200, shared_prefix=True),
        ]
    else:
        perf["concurrency"] = [
            run_concurrency_level(client, 2, max_tokens=256, shared_prefix=False),
            run_concurrency_level(client, 4, max_tokens=256, shared_prefix=False),
            run_concurrency_level(client, 4, max_tokens=256, shared_prefix=True),
            run_concurrency_level(client, 8, max_tokens=256, shared_prefix=False),
        ]

    if verbose:
        print(f"[perf] Running prefill ladder...", flush=True)
    pp_lens = [2048, 8192] if profile == "lite" else [2048, 8192, 32768, 65536]
    perf["prefill"] = run_prefill_ladder(client, pp_lens, max_context=max_context, test_prefix_cache=True)

    if profile == "full":
        if verbose:
            print(f"[perf] Running multi-turn session warmup curve...", flush=True)
        perf["session_warmup"] = run_dynamoe_warmup_curve(client, turns=5)

    perf["determinism_t0"] = run_determinism_check(client)
    m_end = client.scrape_metrics()
    perf["telemetry"] = extract_telemetry_delta(m_start, m_end)
    perf["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return perf
