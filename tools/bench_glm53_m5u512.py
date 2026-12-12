#!/usr/bin/env python3
"""
Head-to-head M5 Ultra 512 GiB benchmark for Full GLM-5.3 (753.8B):
  - Baseline: mlx-community/GLM-5.3-4bit + inferencerlabs/GLM-5.3-MTP-MLX (opt-v8b)
  - SiOQ v0.9: GLM-5.3-SiOQ-4.2bpw-nax (HI4_ROW_U4 MoE + HI8_ROW dense/MLA/shared/head)

Runs under identical forced-max-fan thermal control (m5_fanctl) and iogpu.wired_limit_mb=495000.
Measures cold load time, wired RAM, 4K / 32K / 128K cold prefill & decode, T=1.0 3-seed
code/chat decode, 0-byte greedy MTP parity, and full 228-item quality_suite.py.
"""
from __future__ import annotations

import argparse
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
    "Explain in clear, structured prose how Multi-Head Latent Attention (MLA) with "
    "DeepSeek Sparse Attention (DSA) reduces KV cache size and attention compute at "
    "long contexts, and what changes between prefill and single-token decode."
)
PARITY_PROMPTS = [
    ("code", "Write a fast C function to compute CRC32C using a 256-entry lookup table. Return only the code."),
    ("math", "Prove that the sum of the first n odd positive integers equals n^2, then compute the sum of the first 37 odd integers."),
]


def wait_ready(port: int, api_key: str, proc: subprocess.Popen, timeout_s: float = 900.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/v1/models"
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited rc={proc.returncode}")
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=3.0) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server on port {port} not ready after {timeout_s}s")


def stream_chat(
    port: int,
    api_key: str,
    model_name: str,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 101,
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
        body["top_p"] = 0.95
        body["top_k"] = 20
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    t0 = time.monotonic()
    t_first: float | None = None
    chunks: List[str] = []
    usage: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=1200.0) as resp:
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
    }


def make_long_prompt(target_tokens: int, salt: int) -> str:
    # Deterministic low-repetition log lines (~32 tokens each)
    lines = []
    n = max(1, target_tokens // 30)
    for i in range(n):
        h = hashlib.md5(f"{salt}:{i}".encode()).hexdigest()[:10]
        lines.append(
            f"Log #{i:05d} id={h} region=eu-west-{(i % 7) + 1} temp={21.5 + (i % 19) * 0.1:.1f}C "
            f"pressure={100.1 + (i % 13) * 0.05:.2f}kPa queue={i % 64} state=OK"
        )
    lines.append("\nBased on the telemetry above, what is the recurring state field value? Answer in one short sentence.")
    return "\n".join(lines)


def get_rss_gib(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return round(int(out) / (1024 * 1024), 2)
    except Exception:
        return 0.0


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    time.sleep(2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--env-json", required=True, type=Path)
    ap.add_argument("--draft-ids", type=Path)
    ap.add_argument("--quality-script", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--port", type=int, default=18453)
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--contexts", nargs="+", type=int, default=[4096, 32768, 131072])
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--plain-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    api_key = ""  # Local 127.0.0.1 bench without auth so quality_suite.py connects directly
    profile = json.loads(args.env_json.read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("GLM_AX_") and k != "TENSORFOLD_API_KEY"}
    env.update({k: str(v) for k, v in profile.get("env", {}).items()})
    if args.draft_ids:
        env["GLM_AX_DRAFT_ID_FILE"] = str(args.draft_ids.resolve())
    # Do NOT force GLM_AX_RESIDENCY=1: opt-v8b leaves residency off because holding 392 GiB over mmap
    # causes 10s+ MTLResidencySet thrashing on mtpPromptKeys during multi-chunk prefill!
    env.pop("GLM_AX_RESIDENCY", None)

    cmd = [
        str(args.binary), "serve", str(args.model),
        "--name", args.name,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--context", str(args.context),
        "--parallel", "1",
        "--reasoning-effort", "low",
        "--temperature", "0.0",
        "--prompt-cache-gib", "0",
        "--no-update-check",
    ]

    disk_gb = sum(f.stat().st_size for f in args.model.iterdir() if f.is_file() and (f.suffix in (".safetensors", ".sioq"))) / 1e9
    res_path = args.out_dir / f"{args.name}_receipt.json"
    if args.plain_only and res_path.is_file():
        res: Dict[str, Any] = json.loads(res_path.read_text())
    else:
        res = {
            "name": args.name,
            "model": str(args.model),
            "binary": str(args.binary),
            "context": args.context,
            "disk_gb": round(disk_gb, 2),
        }

    if not args.plain_only:
        print(f"\n=== [{args.name}] Starting server (MTP ON, ctx={args.context}) ===", flush=True)
        lf = open(args.out_dir / f"{args.name}_server.log", "wb")
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            load_s = wait_ready(args.port, api_key, proc, timeout_s=900.0)
            res["load_s"] = round(load_s, 2)
            res["rss_gib"] = get_rss_gib(proc.pid)
            print(f"  Loaded in {res['load_s']}s, RSS={res['rss_gib']} GiB", flush=True)

            # Warmup
            _ = stream_chat(args.port, api_key, args.name, "Say hello.", max_tokens=16, temperature=0.0)

            # Context sweep (4K, 32K, 128K) greedy cold prefill + decode
            sweep: Dict[str, Any] = {}
            for ctx in args.contexts:
                r = stream_chat(args.port, api_key, args.name, make_long_prompt(ctx, ctx), max_tokens=128, temperature=0.0)
                sweep[str(ctx)] = r
                print(f"  ctx={ctx}: pt={r['prompt_tokens']}, pp={r['pp_tps']} tok/s, dec={r['decode_tps']} tok/s (ttft={r['ttft_s']}s)", flush=True)
            res["context_sweep"] = sweep

            # Greedy T=0 short code/chat + parity hashes
            t0_code = stream_chat(args.port, api_key, args.name, CODE_PROMPT, max_tokens=256, temperature=0.0, seed=101)
            t0_chat = stream_chat(args.port, api_key, args.name, CHAT_PROMPT, max_tokens=256, temperature=0.0, seed=101)
            p_shas = {tag: stream_chat(args.port, api_key, args.name, pr, 128, 0.0, 101)["sha256"] for tag, pr in PARITY_PROMPTS}
            res["t0_mtp"] = {
                "code_tps": t0_code["decode_tps"],
                "chat_tps": t0_chat["decode_tps"],
                "code_sha": t0_code["sha256"],
                "chat_sha": t0_chat["sha256"],
                "parity_shas": p_shas,
            }
            print(f"  T=0 MTP: code={t0_code['decode_tps']} tok/s, chat={t0_chat['decode_tps']} tok/s", flush=True)

            # T=1.0 3-seed code & chat
            t1_code = [stream_chat(args.port, api_key, args.name, CODE_PROMPT, 256, 1.0, sd) for sd in (101, 202, 303)]
            t1_chat = [stream_chat(args.port, api_key, args.name, CHAT_PROMPT, 256, 1.0, sd) for sd in (101, 202, 303)]
            res["t1_code_tps"] = round(sum(x["decode_tps"] for x in t1_code) / 3.0, 2)
            res["t1_chat_tps"] = round(sum(x["decode_tps"] for x in t1_chat) / 3.0, 2)
            res["t1_code_runs"] = t1_code
            res["t1_chat_runs"] = t1_chat
            print(f"  T=1.0 (3-seed): code={res['t1_code_tps']} tok/s, chat={res['t1_chat_tps']} tok/s", flush=True)

            # Save speed results immediately before running quality suite
            res_path.write_text(json.dumps(res, indent=2) + "\n")

            # Full 228-item quality_suite.py
            if not args.skip_quality:
                q_json = args.out_dir / f"quality_{args.name}.json"
                q_cmd = [
                    sys.executable, str(args.quality_script),
                    f"http://127.0.0.1:{args.port}",
                    str(q_json),
                    "--checkpoint", args.name,
                    "--machine", "Apple M5 Ultra 512 GiB (Metal 4.1 NAX)",
                ]
                print(f"  Running 228-item quality_suite.py -> {q_json} ...", flush=True)
                qp = subprocess.run(q_cmd, capture_output=True, text=True)
                res["quality_rc"] = qp.returncode
                res["quality_stdout"] = qp.stdout.strip()
                if q_json.is_file():
                    res["quality"] = json.loads(q_json.read_text()).get("quality")
                print(f"  quality_suite rc={qp.returncode}: {qp.stdout.strip()}", flush=True)
                res_path.write_text(json.dumps(res, indent=2) + "\n")
        finally:
            stop_server(proc)
            lf.close()

    # Optional 0-byte greedy parity check with MTP disabled (--no-drafts)
    if not args.skip_parity:
        print(f"=== [{args.name}] Starting PLAIN (--no-drafts) for 0-byte MTP parity ===", flush=True)
        env_p = dict(env)
        env_p.pop("GLM_AX_DRAFT_DEPTH", None)
        cmd_p = list(cmd) + ["--no-drafts"]
        lf_p = open(args.out_dir / f"{args.name}_plain.log", "wb")
        proc_p = subprocess.Popen(cmd_p, env=env_p, stdout=lf_p, stderr=subprocess.STDOUT)
        try:
            _ = wait_ready(args.port, api_key, proc_p, timeout_s=900.0)
            _ = stream_chat(args.port, api_key, args.name, "Say hello.", max_tokens=16, temperature=0.0)
            p_code = stream_chat(args.port, api_key, args.name, CODE_PROMPT, max_tokens=256, temperature=0.0, seed=101)
            p_chat = stream_chat(args.port, api_key, args.name, CHAT_PROMPT, max_tokens=256, temperature=0.0, seed=101)
            plain_shas = {tag: stream_chat(args.port, api_key, args.name, pr, 128, 0.0, 101)["sha256"] for tag, pr in PARITY_PROMPTS}
            parity_ok = (
                p_code["sha256"] == res["t0_mtp"]["code_sha"]
                and p_chat["sha256"] == res["t0_mtp"]["chat_sha"]
                and plain_shas == res["t0_mtp"]["parity_shas"]
            )
            res["t0_plain"] = {
                "code_tps": p_code["decode_tps"],
                "chat_tps": p_chat["decode_tps"],
                "code_sha": p_code["sha256"],
                "chat_sha": p_chat["sha256"],
                "parity_shas": plain_shas,
                "zero_byte_mtp_parity": parity_ok,
            }
            print(f"  T=0 PLAIN: code={p_code['decode_tps']} tok/s, chat={p_chat['decode_tps']} tok/s | 0-byte parity={parity_ok}", flush=True)
            (args.out_dir / f"{args.name}_receipt.json").write_text(json.dumps(res, indent=2) + "\n")
        finally:
            stop_server(proc_p)
            lf_p.close()

    print(f"=== [{args.name}] COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
