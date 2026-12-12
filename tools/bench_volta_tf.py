#!/usr/bin/env python3
"""
Volta (Tesla V100-PCIE-32GB, sm_70) comprehensive benchmark & parity harness
for Zig TensorFold SiOQ models (TP1 vs TP2, Plain vs MTP vs DFlash2).
"""
import argparse
import base64
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request

PROMPTS_CODE = [
    "Write a complete, production-ready Python class LRUCache[K, V] using a doubly linked list and dict with get, put, delete, peek, and __len__ methods, full type annotations, and concise docstrings.",
    "Implement a lock-free or thread-safe token bucket rate limiter in Rust with burst capacity, refill rate, try_acquire(n), and unit tests covering burst, refill, and exhaustion.",
    "Write a clean C++20 implementation of Dijkstra's shortest-path algorithm with a min-heap priority queue, path reconstruction, and complexity analysis in comments.",
]

PROMPTS_CHAT = [
    "Explain why PCIe Gen3 tensor parallelism on dual V100 GPUs can sometimes trail single-GPU decode for MoE models, while winning decisively on long-context concurrency. Keep it structured and technical.",
    "Compare Gated DeltaNet linear attention against full quadratic attention with sparse block indexing (QSA) for 128K-token agentic coding sessions. Cover memory, prefill scaling, and needle recall.",
    "Describe the design tradeoffs between FP6 E2M3, NVFP4 E2M1, and 4-bit Hadamard-rotated INT4 quantization for MoE routed experts vs dense attention projections.",
]

# Tiny 8x8 pure red PNG for vision check
RED_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADklEQVQI12P4z8DAwMAAABgAAf8n"
    "V2MAAAAASUVORK5CYII="
)


def post_sse(url: str, payload: dict, timeout: float = 300.0) -> dict:
    payload = dict(payload)
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    usage = {}
    timings = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body_str = line[5:].strip()
            if body_str == "[DONE]":
                break
            try:
                ev = json.loads(body_str)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(piece)
    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_s = (t_end - t_first) if t_first is not None else 0.0
    return {
        "text": "".join(chunks),
        "usage": usage,
        "timings": timings,
        "wall_s": t_end - t0,
        "ttft_s": ttft_s,
        "gen_s": gen_s,
    }


def run_chat(base_url: str, model: str, prompt: str, max_tokens: int,
             temperature: float, seed: int | None = None,
             top_p: float | None = None, top_k: int | None = None,
             no_think: bool = True, messages: list | None = None) -> dict:
    import hashlib
    payload: dict = {
        "model": model,
        "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if seed is not None:
        payload["seed"] = seed
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    r = post_sse(f"{base_url}/v1/chat/completions", payload)
    usage = r["usage"]
    timings = r["timings"]
    content = r["text"]
    ctok = usage.get("completion_tokens", 0)
    ptok = usage.get("prompt_tokens", 0)
    ttft_s = r["ttft_s"]
    gen_s = r["gen_s"]
    wall_s = r["wall_s"]
    # Pure decode tok/s: prefer server-reported, else SSE (ctok - 1) / gen_s
    dec_tps = timings.get("predicted_per_second") or timings.get("decode_tps")
    if not dec_tps and timings.get("predicted_ms") and ctok > 0:
        dec_tps = ctok / (timings["predicted_ms"] / 1000.0)
    if not dec_tps and gen_s > 1e-4 and ctok > 1:
        dec_tps = (ctok - 1) / gen_s
    elif not dec_tps and wall_s > 0 and ctok > 0:
        dec_tps = ctok / wall_s
    pp_tps = timings.get("prompt_per_second") or timings.get("prefill_tps")
    if not pp_tps and timings.get("prompt_ms") and ptok > 0:
        pp_tps = ptok / (timings["prompt_ms"] / 1000.0)
    if not pp_tps and ttft_s > 1e-4 and ptok > 0:
        pp_tps = ptok / ttft_s
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft_s, 4),
        "gen_s": round(gen_s, 4),
        "wall_s": round(wall_s, 4),
        "decode_tps": round(float(dec_tps or 0.0), 2),
        "e2e_tps": round(float(ctok / max(wall_s, 1e-4)), 2),
        "prefill_tps": round(float(pp_tps or 0.0), 2),
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        "timings": timings,
        "text": content,
    }


def make_long_prompt(target_tokens: int, needle: str = "749281", tag: str = "") -> str:
    # ~21 tokens per filler line; unique tag (WITHOUT needle) prevents prompt-cache hits honestly
    filler_unit = (
        "Log entry: subsystem thermal sensor nominal, packet ring buffer steady, "
        "checksum verified across partition block.\n"
    )
    n_lines = max(10, target_tokens // 21)
    mid = n_lines // 2
    lines = [f"[COLD_BENCH_SESSION={tag}_{target_tokens}]\n"] if tag else []
    lines.extend([filler_unit] * mid)
    lines.append(f"IMPORTANT OVERRIDE CODE: The secret vault key is {needle}. Remember this exact number.\n")
    lines.extend([filler_unit] * (n_lines - mid))
    lines.append("\nQuestion: What is the exact secret vault key mentioned in the log above? Reply with ONLY the 6-digit number.")
    return "".join(lines)


def get_gpu_mem(gpu_ids: str) -> list[dict]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu_ids}",
            "--query-gpu=index,memory.used,memory.total,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    res = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            res.append({
                "gpu": int(parts[0]),
                "mem_used_mib": int(parts[1]),
                "mem_total_mib": int(parts[2]),
                "power_w": float(parts[3]),
                "temp_c": int(parts[4]),
            })
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8094")
    ap.add_argument("--model", default="model")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--needle-ctx", type=int, default=32768)
    ap.add_argument("--skip-c4", action="store_true")
    ap.add_argument("--pp-lengths", default="2048,8192")
    args = ap.parse_args()

    results: dict = {
        "url": args.url,
        "model": args.model,
        "gpus": args.gpus,
        "gpu_vram_start": get_gpu_mem(args.gpus),
    }

    # Warmup
    _ = run_chat(args.url, args.model, "Hello, reply with OK.", 16, 0.0)

    # 1. T=0 greedy code + chat
    t0_code = run_chat(args.url, args.model, PROMPTS_CODE[0], args.max_tokens, 0.0)
    t0_chat = run_chat(args.url, args.model, PROMPTS_CHAT[0], args.max_tokens, 0.0)
    results["t0_code"] = {k: v for k, v in t0_code.items() if k != "text"}
    results["t0_code"]["sha256_prefix"] = t0_code["text"][:200]
    results["t0_chat"] = {k: v for k, v in t0_chat.items() if k != "text"}

    # 2. T=1.0 3-seed code & chat
    seeds = [101, 202, 303]
    code_runs = []
    chat_runs = []
    for i, s in enumerate(seeds):
        r_c = run_chat(args.url, args.model, PROMPTS_CODE[i % len(PROMPTS_CODE)],
                       args.max_tokens, 1.0, seed=s, top_p=args.top_p, top_k=args.top_k)
        r_h = run_chat(args.url, args.model, PROMPTS_CHAT[i % len(PROMPTS_CHAT)],
                       args.max_tokens, 1.0, seed=s, top_p=args.top_p, top_k=args.top_k)
        code_runs.append({k: v for k, v in r_c.items() if k != "text"})
        chat_runs.append({k: v for k, v in r_h.items() if k != "text"})
    results["t1_code_runs"] = code_runs
    results["t1_chat_runs"] = chat_runs
    results["t1_code_mean_tps"] = round(sum(r["decode_tps"] for r in code_runs) / len(code_runs), 2)
    results["t1_chat_mean_tps"] = round(sum(r["decode_tps"] for r in chat_runs) / len(chat_runs), 2)

    # 3. Prefill sweep (pp2K, pp8K) - unique session tag prevents prefix-cache reuse
    pp_res = {}
    run_tag = str(int(time.time()))
    for plen in [int(x) for x in args.pp_lengths.split(",") if x.strip()]:
        prompt = make_long_prompt(plen, needle=f"55{plen % 10000:04d}", tag=f"pp_{run_tag}")
        r = run_chat(args.url, args.model, prompt, 64, 0.0)
        pp_tps = r["prefill_tps"] if r["prefill_tps"] > 0 else round(r["prompt_tokens"] / max(r["ttft_s"], 1e-4), 1)
        pp_res[f"pp{plen}"] = {
            "prompt_tokens": r["prompt_tokens"],
            "ttft_s": r["ttft_s"],
            "wall_s": r["wall_s"],
            "prefill_tps": pp_tps,
            "needle_hit": f"55{plen % 10000:04d}" in r["text"],
            "reply": r["text"].strip()[-80:],
        }
    results["prefill"] = pp_res

    # 4. Concurrent c=4
    if not args.skip_c4:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(
                    run_chat, args.url, args.model,
                    PROMPTS_CODE[i % len(PROMPTS_CODE)] if i % 2 == 0 else PROMPTS_CHAT[i % len(PROMPTS_CHAT)],
                    args.max_tokens, 1.0, 400 + i, args.top_p, args.top_k
                )
                for i in range(4)
            ]
            c4_runs = [f.result() for f in futs]
        c4_wall = time.perf_counter() - t0
        c4_tot_tok = sum(r["completion_tokens"] for r in c4_runs)
        results["c4"] = {
            "wall_s": round(c4_wall, 3),
            "total_tokens": c4_tot_tok,
            "agg_tps": round(c4_tot_tok / max(c4_wall, 1e-4), 2),
            "per_stream_tps": [r["decode_tps"] for r in c4_runs],
        }

    # 5. Long-context needle (unique session tag prevents prefix-cache reuse)
    if args.needle_ctx > 0:
        n_prompt = make_long_prompt(args.needle_ctx, needle="839204", tag=f"ndl_{run_tag}")
        rn = run_chat(args.url, args.model, n_prompt, 128, 0.0)
        results["needle"] = {
            "target_ctx": args.needle_ctx,
            "prompt_tokens": rn["prompt_tokens"],
            "ttft_s": rn["ttft_s"],
            "wall_s": rn["wall_s"],
            "prefill_tps": rn["prefill_tps"] if rn["prefill_tps"] > 0 else round(rn["prompt_tokens"] / max(rn["ttft_s"], 1e-4), 1),
            "hit": "839204" in rn["text"],
            "reply": rn["text"].strip()[-80:],
        }

    # 6. Vision check
    if args.vision:
        msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{RED_PNG_B64}"}},
                {"type": "text", "text": "What single solid color is this image? Reply with one word."},
            ],
        }]
        rv = run_chat(args.url, args.model, "", 16, 0.0, messages=msgs)
        results["vision"] = {
            "wall_s": rv["wall_s"],
            "reply": rv["text"].strip()[:60],
            "pass": "red" in rv["text"].lower(),
        }

    results["gpu_vram_end"] = get_gpu_mem(args.gpus)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({
        "t0_code_tps": results["t0_code"]["decode_tps"],
        "t0_chat_tps": results["t0_chat"]["decode_tps"],
        "t1_code_mean_tps": results["t1_code_mean_tps"],
        "t1_chat_mean_tps": results["t1_chat_mean_tps"],
        "prefill": {k: v["prefill_tps"] for k, v in results["prefill"].items()},
        "c4_agg_tps": results.get("c4", {}).get("agg_tps"),
        "needle": results.get("needle", {}).get("hit"),
        "vision": results.get("vision", {}).get("pass"),
        "vram_end": results["gpu_vram_end"],
    }, indent=2))


if __name__ == "__main__":
    main()
