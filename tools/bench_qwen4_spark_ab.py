#!/usr/bin/env python3
"""
Controlled 3-way Spark GB10 A/B benchmark for Qwen4-35B-A3B SiOQ v0.9 variants:
  1. Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x      (incumbent ModelOpt NVFP4 MoE + E2M3 dense)
  2. Qwen4-35B-A3B-SiOQ-7.6bpw-rot-sm12x  (FWHT-128 + MSE-clipped NVFP4 MoE + E2M3 dense)
  3. Qwen4-35B-A3B-SiOQ-9.1bpw-sm12x      (Full OCP FP6 E2M3 6.25 bpw MoE + E2M3 dense)

Measures cold load time, 0-byte greedy plain==MTP parity, T=0 plain & MTP decode,
T=1.0 3-seed code & chat decode, c=4 aggregate decode, cold pp2K & pp8K prefill,
and full 228-item quality_suite.py accuracy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

CODE_PROMPT = (
    "Write a complete, self-contained Python 3 module implementing a persistent "
    "red-black tree with path-copying insert, range query, and unit tests. "
    "Output clean code only."
)
CHAT_PROMPT = (
    "Explain in clear, structured prose how FlashAttention reduces HBM memory traffic "
    "compared to standard attention, why tiling interacts with online softmax rescaling, "
    "and what changes when moving from prefill to single-token decode."
)
PARITY_PROMPTS = [
    ("code", "Write a fast C function to compute CRC32C using a 256-entry lookup table. Return only the code."),
    ("math", "Prove that the sum of the first n odd positive integers equals n^2, then compute the sum of the first 37 odd integers."),
    ("json", "Return a JSON object with keys 'name', 'prime_factors_of_360', and 'is_palindrome' for the string 'racecar'. JSON only."),
]


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 300.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Server on port {port} did not become ready within {timeout_s}s")


def stream_chat(
    port: int,
    model_name: str,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 101,
    top_p: float = 0.95,
    top_k: int = 20,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0.0:
        body["top_p"] = top_p
        body["top_k"] = top_k

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first: float | None = None
    chunks: List[str] = []
    usage: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=600.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks.append(txt)
    t1 = time.monotonic()
    text = "".join(chunks)
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    ttft = (t_first - t0) if t_first is not None else (t1 - t0)
    gen_s = max(t1 - (t_first if t_first is not None else t0), 1e-6)
    dec_tps = max(ct - 1, 1) / gen_s if ct > 1 else ct / gen_s
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(t1 - t0, 4),
        "decode_tps": round(dec_tps, 2),
        "pp_tps": round(pt / max(ttft, 1e-6), 1),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "text": text,
    }


def make_long_prompt(target_tokens: int, salt: int) -> str:
    unit = (
        f"Record {salt}: The distributed telemetry node recorded pressure=101.325kPa, "
        "flux=4.812e-3, checksum=0x9a4f, latency_ms=12.4, status=NOMINAL across partition alpha-7.\n"
    )
    # ~32 tokens per unit
    reps = max(1, target_tokens // 30)
    body = "".join(f"[{i}] {unit}" for i in range(reps))
    return body + "\nSummarize the status field in one short sentence."


def start_server(
    binary: Path,
    model_dir: Path,
    model_name: str,
    port: int,
    extra_args: List[str],
    log_path: Path,
) -> Tuple[subprocess.Popen, float]:
    cmd = [
        str(binary), "serve", str(model_dir),
        "--name", model_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--context", "131072",
        "--parallel", "4",
        "--vision",
        "--prompt-cache-gib", "0",
        "--no-update-check",
    ] + extra_args
    lf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    load_s = wait_ready(port, proc, timeout_s=360.0)
    return proc, load_s


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    time.sleep(1.5)


def get_rss_gib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def bench_one(
    binary: Path,
    quality_script: Path,
    model_dir: Path,
    model_name: str,
    port: int,
    out_dir: Path,
    run_quality: bool,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {"model": model_name, "dir": str(model_dir)}
    disk_gb = sum(f.stat().st_size for f in model_dir.glob("*.sioq")) / 1e9
    res["disk_gb"] = round(disk_gb, 2)

    # 1. Plain (--no-drafts / --drafts 0? Check CLI flag: --speculative off or --no-mtp)
    # Wait: test default MTP-ON first, then check plain flag!
    print(f"\n=== [{model_name}] Starting MTP-ON server ===", flush=True)
    proc, load_s = start_server(binary, model_dir, model_name, port, [], out_dir / f"{model_name}_mtp.log")
    try:
        res["load_s"] = round(load_s, 2)
        res["rss_gib"] = get_rss_gib(proc.pid)
        # Warmup
        _ = stream_chat(port, model_name, "Say hello.", max_tokens=16, temperature=0.0)

        # Greedy T=0 MTP-ON
        mtp_parity: Dict[str, str] = {}
        t0_code = stream_chat(port, model_name, CODE_PROMPT, max_tokens=256, temperature=0.0, seed=101)
        t0_chat = stream_chat(port, model_name, CHAT_PROMPT, max_tokens=256, temperature=0.0, seed=101)
        for tag, pr in PARITY_PROMPTS:
            r = stream_chat(port, model_name, pr, max_tokens=128, temperature=0.0, seed=101)
            mtp_parity[tag] = r["sha256"]
        res["t0_mtp"] = {
            "code_tps": t0_code["decode_tps"],
            "chat_tps": t0_chat["decode_tps"],
            "code_sha": t0_code["sha256"],
            "chat_sha": t0_chat["sha256"],
            "parity_shas": mtp_parity,
        }
        print(f"  T=0 MTP: code={t0_code['decode_tps']} tok/s, chat={t0_chat['decode_tps']} tok/s", flush=True)

        # T=1.0 3-seed code & chat
        t1_code = [stream_chat(port, model_name, CODE_PROMPT, 256, 1.0, sd) for sd in (101, 202, 303)]
        t1_chat = [stream_chat(port, model_name, CHAT_PROMPT, 256, 1.0, sd) for sd in (101, 202, 303)]
        res["t1_code_tps"] = round(sum(x["decode_tps"] for x in t1_code) / 3.0, 2)
        res["t1_chat_tps"] = round(sum(x["decode_tps"] for x in t1_chat) / 3.0, 2)
        res["t1_code_runs"] = [{k: v for k, v in x.items() if k != "text"} for x in t1_code]
        res["t1_chat_runs"] = [{k: v for k, v in x.items() if k != "text"} for x in t1_chat]
        print(f"  T=1.0 (3-seed): code={res['t1_code_tps']} tok/s, chat={res['t1_chat_tps']} tok/s", flush=True)

        # c=4 concurrent aggregate decode
        def one_c(i: int) -> Dict[str, Any]:
            pr = CODE_PROMPT if (i % 2 == 0) else CHAT_PROMPT
            return stream_chat(port, model_name, pr, 256, 1.0, 100 + i)
        tc0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            c4_runs = list(ex.map(one_c, range(4)))
        tc1 = time.monotonic()
        c4_toks = sum(r["completion_tokens"] for r in c4_runs)
        res["c4_agg_tps"] = round(c4_toks / max(tc1 - tc0, 1e-6), 2)
        print(f"  c=4 agg: {res['c4_agg_tps']} tok/s ({c4_toks} toks in {tc1 - tc0:.2f}s)", flush=True)

        # Cold pp2K and pp8K
        pp2k = stream_chat(port, model_name, make_long_prompt(2048, 11), max_tokens=16, temperature=0.0)
        pp8k = stream_chat(port, model_name, make_long_prompt(8192, 22), max_tokens=16, temperature=0.0)
        res["pp2k"] = {"prompt_tokens": pp2k["prompt_tokens"], "ttft_s": pp2k["ttft_s"], "pp_tps": pp2k["pp_tps"]}
        res["pp8k"] = {"prompt_tokens": pp8k["prompt_tokens"], "ttft_s": pp8k["ttft_s"], "pp_tps": pp8k["pp_tps"]}
        print(f"  Prefill: pp2K={pp2k['pp_tps']} tok/s ({pp2k['prompt_tokens']} tok), pp8K={pp8k['pp_tps']} tok/s ({pp8k['prompt_tokens']} tok)", flush=True)

        # Full 228-item quality_suite.py
        if run_quality:
            q_json = out_dir / f"quality_{model_name}.json"
            q_cmd = [
                sys.executable, str(quality_script),
                f"http://127.0.0.1:{port}",
                str(q_json),
                "--checkpoint", model_name,
                "--machine", "NVIDIA GB10 (CUDA sm_121a)",
            ]
            print(f"  Running 228-item quality_suite.py -> {q_json} ...", flush=True)
            qp = subprocess.run(q_cmd, capture_output=True, text=True)
            res["quality_rc"] = qp.returncode
            res["quality_stdout"] = qp.stdout.strip()
            if q_json.is_file():
                qdata = json.loads(q_json.read_text())
                res["quality"] = qdata.get("quality")
            print(f"  quality_suite rc={qp.returncode}: {qp.stdout.strip()}", flush=True)
    finally:
        stop_server(proc)

    # 2. Plain (--no-drafts) greedy parity & plain speed check
    print(f"=== [{model_name}] Starting PLAIN (--no-drafts) server for 0-byte parity ===", flush=True)
    proc_p, _ = start_server(binary, model_dir, model_name, port, ["--no-drafts"], out_dir / f"{model_name}_plain.log")
    try:
        _ = stream_chat(port, model_name, "Say hello.", max_tokens=16, temperature=0.0)
        p_code = stream_chat(port, model_name, CODE_PROMPT, max_tokens=256, temperature=0.0, seed=101)
        p_chat = stream_chat(port, model_name, CHAT_PROMPT, max_tokens=256, temperature=0.0, seed=101)
        plain_parity: Dict[str, str] = {}
        for tag, pr in PARITY_PROMPTS:
            r = stream_chat(port, model_name, pr, max_tokens=128, temperature=0.0, seed=101)
            plain_parity[tag] = r["sha256"]
        matches = (
            p_code["sha256"] == res["t0_mtp"]["code_sha"]
            and p_chat["sha256"] == res["t0_mtp"]["chat_sha"]
            and plain_parity == res["t0_mtp"]["parity_shas"]
        )
        res["t0_plain"] = {
            "code_tps": p_code["decode_tps"],
            "chat_tps": p_chat["decode_tps"],
            "code_sha": p_code["sha256"],
            "chat_sha": p_chat["sha256"],
            "parity_shas": plain_parity,
            "zero_byte_mtp_parity": matches,
        }
        print(f"  T=0 PLAIN: code={p_code['decode_tps']} tok/s, chat={p_chat['decode_tps']} tok/s | 0-byte parity={matches}", flush=True)
    finally:
        stop_server(proc_p)

    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True, type=Path)
    ap.add_argument("--quality-script", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--models", nargs="+", required=True, help="name=path pairs")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_res: List[Dict[str, Any]] = []
    for spec in args.models:
        name, path_s = spec.split("=", 1)
        r = bench_one(args.binary, args.quality_script, Path(path_s), name, args.port, args.out_dir, not args.skip_quality)
        all_res.append(r)
        (args.out_dir / "summary.json").write_text(json.dumps(all_res, indent=2) + "\n")
    print("\n=== ALL DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
