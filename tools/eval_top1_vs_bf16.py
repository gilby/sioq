#!/usr/bin/env python3
"""Exact greedy Top-1 agreement vs BF16 reference + optional BF16 quality_suite run."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

from eval_kl_vs_bf16 import EVAL_TEXTS, build_cut_prompts, stop_server, wait_ready


def query_next_token(port: int, model_name: str, prompt: str) -> str:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "Continue the exact text seamlessly from the next token with no commentary."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 1,
        "temperature": 0.0,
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
    msg = data["choices"][0]["message"]
    return str(msg.get("content") or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=/path/to/model")
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--cuts-per-text", type=int, default=16)
    ap.add_argument("--quality-suite", default="", help="Optional path to quality_suite.py to score BF16_REF")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    prompts = build_cut_prompts(EVAL_TEXTS, args.cuts_per_text)
    print(f"[Top-1 eval] {len(prompts)} exact next-token cut positions across {len(EVAL_TEXTS)} domains", flush=True)

    all_models: List[Tuple[str, str]] = [("BF16_REF", args.bf16)]
    for spec in args.models:
        nm, pth = spec.split("=", 1)
        all_models.append((nm, pth))

    preds_by_model: Dict[str, List[str]] = {}
    bf16_quality: Dict[str, Any] = {}
    for nm, pth in all_models:
        par = "4" if (nm == "BF16_REF" and args.quality_suite) else "1"
        cmd = [
            args.binary, "serve", pth,
            "--host", "127.0.0.1", "--port", str(args.port),
            "--api-key", "kl-eval",
            "--name", nm,
            "--context", "8192",
            "--parallel", par,
            "--no-drafts",
            "--prompt-cache-gib", "0",
            "--no-update-check",
        ]
        lf = open(f"/tmp/top1_eval_{nm}.log", "wb")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            ls = wait_ready(args.port, proc, timeout_s=360.0)
            print(f"  [{nm}] loaded in {ls:.1f}s; scoring {len(prompts)} positions...", flush=True)
            _ = query_next_token(args.port, nm, "Hello world")
            preds = [query_next_token(args.port, nm, pr) for pr in prompts]
            preds_by_model[nm] = preds
            if nm == "BF16_REF" and args.quality_suite:
                q_out = Path("/tmp/bf16_quality_suite.json")
                print(f"  [{nm}] running quality_suite.py (228 items)...", flush=True)
                q_cmd = [
                    "python3", args.quality_suite,
                    "--base-url", f"http://127.0.0.1:{args.port}/v1",
                    "--api-key", "kl-eval",
                    "--model", nm,
                    "--workers", "4",
                    "--out", str(q_out),
                ]
                r = subprocess.run(q_cmd, capture_output=True, text=True, timeout=1200)
                print(r.stdout[-1500:], flush=True)
                if r.returncode != 0:
                    print("quality_suite stderr:", r.stderr[-800:], flush=True)
                if q_out.exists():
                    bf16_quality = json.loads(q_out.read_text())
        finally:
            stop_server(proc)
            lf.close()

    ref = preds_by_model["BF16_REF"]
    report: Dict[str, Any] = {
        "positions": len(prompts),
        "bf16_quality_summary": bf16_quality.get("summary") if isinstance(bf16_quality, dict) else None,
        "results": {},
    }
    for nm, _ in all_models[1:]:
        cand = preds_by_model[nm]
        hits = sum(1 for a, b in zip(ref, cand) if a == b)
        pct = round(100.0 * hits / max(1, len(ref)), 2)
        report["results"][nm] = {"hits": hits, "positions": len(ref), "top1_pct": pct}
        print(f"  ==> {nm}: Top-1 vs BF16 = {hits}/{len(ref)} ({pct:.2f}%)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
