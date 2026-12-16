"""Command-line interface for sioq-bench (prepare | run | compare | self-test)."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from .client import OpenAIClient
from .datasets import DEFAULT_CACHE_DIR, DEFAULT_SEED, BenchTask, load_tasks, prepare_datasets
from .evaluators import (
    EvalOutcome,
    detect_repetition_loop,
    grade_coding,
    grade_ifeval,
    grade_json_schema,
    grade_math,
    grade_mcq,
    grade_tool_calls,
    run_and_grade_task,
)
from .perf import run_perf_suite
from .report import compare_receipts, format_markdown_report, summarize_quality


def _run_quality_pool(
    client: OpenAIClient,
    tasks: List[BenchTask],
    concurrency: int = 4,
    verbose: bool = True,
) -> List[EvalOutcome]:
    # Run short/medium tasks concurrently at `concurrency`, and 32K+ long-context tasks sequentially
    # to avoid KV-cache thrashing / OOM on tight-VRAM GPUs.
    short_tasks = [t for t in tasks if t.approx_prompt_tokens < 16384]
    long_tasks = [t for t in tasks if t.approx_prompt_tokens >= 16384]
    outcomes: List[EvalOutcome] = []
    done = 0
    total = len(tasks)

    def _log(o: EvalOutcome) -> None:
        nonlocal done
        done += 1
        if verbose:
            mark = "PASS" if o.passed else "FAIL"
            flags = []
            if o.truncated:
                flags.append("TRUNC")
            if o.unclosed_think:
                flags.append("UNCLOSED_THINK")
            if o.degeneracy_loop:
                flags.append("LOOP")
            fstr = f" [{','.join(flags)}]" if flags else ""
            print(
                f"  [{done:3d}/{total:3d}] {mark:4s} {o.category:12s} {o.task_id:24s} "
                f"({o.total_s:5.1f}s, {o.completion_tokens:4d} tok, {o.decode_tps:5.1f} t/s){fstr} {o.reason[:50]}",
                flush=True,
            )

    if short_tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = [ex.submit(run_and_grade_task, client, t) for t in short_tasks]
            for f in concurrent.futures.as_completed(futs):
                o = f.result()
                outcomes.append(o)
                _log(o)

    for t in long_tasks:
        o = run_and_grade_task(client, t)
        outcomes.append(o)
        _log(o)

    # Restore deterministic task ordering
    order = {t.id: i for i, t in enumerate(tasks)}
    outcomes.sort(key=lambda o: order.get(o.task_id, 999999))
    return outcomes


def cmd_prepare(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir)
    manifest = prepare_datasets(cache_dir=cache_dir, hf_token=args.hf_token, verbose=True)
    ok_cnt = sum(1 for v in manifest["datasets"].values() if v.get("count", 0) > 0)
    print(f"[prepare] Manifest written to {cache_dir / 'manifest.json'} ({ok_cnt}/{len(manifest['datasets'])} HF splits cached)")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    client = OpenAIClient(
        base_url=args.url,
        model=args.model,
        api_key=args.api_key,
        timeout_s=args.timeout,
        extra_body=extra_body,
    )
    h = client.health()
    if not h.get("ok"):
        print(f"[error] Endpoint {args.url} failed health check!", file=sys.stderr)
        return 2
    print(f"[sioq-bench v{__version__}] Connected to {args.url} | model={client.model} | profile={args.profile}", flush=True)

    receipt: Dict[str, Any] = {
        "schema_version": "sioq-bench/1.0",
        "meta": {
            "label": args.label or client.model,
            "model": client.model,
            "base_url": args.url,
            "profile": args.profile,
            "max_context": args.max_context,
            "concurrency": args.concurrency,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
    }

    if not args.perf_only:
        cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
        tasks, ds_meta = load_tasks(
            profile=args.profile,
            cache_dir=Path(args.cache_dir),
            max_context=args.max_context,
            seed=args.seed,
            categories=cats,
        )
        if args.limit and args.limit > 0:
            tasks = tasks[: args.limit]
            ds_meta["limited_to"] = len(tasks)
        receipt["dataset_meta"] = ds_meta
        print(f"[quality] Running {len(tasks)} tasks (c={args.concurrency}, seed={args.seed}, manifest={ds_meta['task_list_sha256']})...", flush=True)
        outcomes = _run_quality_pool(client, tasks, concurrency=args.concurrency, verbose=not args.quiet)
        receipt["quality"] = summarize_quality(outcomes)

    if not args.quality_only:
        receipt["performance"] = run_perf_suite(
            client,
            profile=args.profile,
            max_context=args.max_context,
            verbose=not args.quiet,
        )

    receipt["meta"]["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    md = format_markdown_report(receipt)
    print("\n" + md)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        md_p = out_p.with_suffix(".md")
        md_p.write_text(md + "\n", encoding="utf-8")
        print(f"[saved] {out_p} and {md_p}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    md = compare_receipts([Path(p) for p in args.files])
    print(md)
    if args.out:
        Path(args.out).write_text(md + "\n", encoding="utf-8")
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    """Offline unit self-test verifying all evaluators, task builders, and report formatting."""
    # 1. Task builder checks (lite & full)
    lite_tasks, lite_meta = load_tasks("lite", cache_dir=Path("/nonexistent_cache_dir"), max_context=131072)
    full_tasks, full_meta = load_tasks("full", cache_dir=Path("/nonexistent_cache_dir"), max_context=131072)
    assert len(lite_tasks) == 62, f"Expected 62 lite tasks, got {len(lite_tasks)}"
    assert len(full_tasks) >= 270, f"Expected >=270 full offline tasks, got {len(full_tasks)}"
    assert lite_meta["task_list_sha256"] == load_tasks("lite", cache_dir=Path("/nonexistent_cache_dir"))[1]["task_list_sha256"]

    # 2. Coding sandbox check (python_assert + repo_patch)
    ok, _, _ = grade_coding("```python\ndef solve(nums, k):\n    from collections import defaultdict\n    c = defaultdict(int); c[0] = 1; s = ans = 0\n    for x in nums:\n        s += x; ans += c[s - k]; c[s] += 1\n    return ans\n```",
                            {"type": "python_assert", "tests": "assert solve([1,1,1], 2) == 2\nassert solve([1,-1,0], 0) == 3\n"})
    assert ok, "python_assert grader failed"

    repo_t = [t for t in lite_tasks if t.sub_category == "repo_diff"][0]
    fixed_cache = (
        "```python\nfrom collections import OrderedDict\nclass TTLCache:\n"
        "    def __init__(self, capacity, ttl_s, clock):\n"
        "        self.capacity = capacity; self.ttl_s = ttl_s; self.clock = clock; self._data = OrderedDict()\n"
        "    def _purge(self):\n"
        "        now = self.clock.now()\n"
        "        for k in [k for k, (_, e) in self._data.items() if now >= e]: del self._data[k]\n"
        "    def get(self, key, default=None):\n"
        "        if key not in self._data: return default\n"
        "        v, e = self._data[key]\n"
        "        if self.clock.now() >= e: del self._data[key]; return default\n"
        "        self._data.move_to_end(key); return v\n"
        "    def put(self, key, val):\n"
        "        self._purge(); self._data[key] = (val, self.clock.now() + self.ttl_s); self._data.move_to_end(key)\n"
        "        while len(self._data) > self.capacity: self._data.popitem(last=False)\n```"
    )
    ok, _, rsn = grade_coding(fixed_cache, repo_t.expected)
    assert ok, f"repo_patch grader failed: {rsn}"

    # 3. Math & MCQ graders
    assert grade_math("Reasoning...\nTherefore the answer is \\boxed{\\frac{6}{3}}.", "2")[0]
    assert grade_math("\\boxed{41}", "41")[0]
    assert not grade_math("\\boxed{42}", "41")[0]
    assert grade_math("\\boxed{42\\ }", "42")[0]
    assert grade_math("\\boxed{\\left(3,\\ \\frac{\\pi}{2}\\right)}", "\\left( 3, \\frac{\\pi}{2} \\right)")[0]
    assert grade_math("\\boxed{120^\\circ}", "120")[0]
    assert grade_math("\\boxed{120^{\\circ}}", "120")[0]
    assert grade_math("\\boxed{120\\degree}", "120")[0]
    assert grade_math("\\boxed{120°}", "120")[0]
    assert not grade_math("\\boxed{x^\\circ}", "x")[0]
    assert grade_mcq("After eliminating A and C, the answer is (B).", "B")[0]

    # 4. Tool call & JSON schema graders
    tc = [{"function": {"name": "get_weather", "arguments": '{"city":"Zurich","unit":"celsius"}'}}]
    assert grade_tool_calls(tc, {"type": "tool_calls", "expected_calls": [{"name": "get_weather", "args": {"city": "zurich", "unit": "celsius"}}]})[0]
    assert grade_tool_calls([], {"type": "no_tool_call"})[0]
    assert grade_json_schema('{"service":"billing-api","replicas":4,"ports":[443,8443],"tls":true,"region":"eu-west"}',
                             {"required": {"service": "str", "replicas": "int", "ports": "list[int]", "tls": "bool", "region": "str"},
                              "exact": {"service": "billing-api", "replicas": 4, "ports": [443, 8443], "tls": True, "region": "eu-west"}})[0]

    # 5. IFEval & Degeneracy checks
    assert grade_ifeval("* tides rise\n* tides fall\n* ocean shifts",
                        {"type": "ifeval_builtin", "checks": [{"id": "bullet_count", "n": 3}, {"id": "forbidden_words", "words": ["moon"]}]})[0]
    assert not grade_ifeval("* the moon pulls tides\n* tides fall\n* ocean shifts",
                            {"type": "ifeval_builtin", "checks": [{"id": "bullet_count", "n": 3}, {"id": "forbidden_words", "words": ["moon"]}]})[0]
    assert detect_repetition_loop(("the quick brown fox jumps over the lazy dog " * 6))
    assert not detect_repetition_loop("This is a completely normal response without loops.")

    # 6. Markdown report + receipt forensic diagnostics smoke check
    sample_o = EvalOutcome(
        "t1", "coding", "livecodebench", True, 1.0, "pass", True, False, False, False,
        100, 50, 0.1, 0.6, 100.0, finish_reason="stop", response_snippet="def solve(): return 1",
    )
    q_sum = summarize_quality([sample_o])
    assert q_sum["outcomes"][0]["finish_reason"] == "stop"
    assert q_sum["outcomes"][0]["response_snippet"] == "def solve(): return 1"
    assert q_sum["outcomes"][0]["error"] is None
    rep = {"meta": {"label": "self-test", "model": "mock", "base_url": "http://local", "profile": "lite", "total_elapsed_s": 1.2},
           "dataset_meta": lite_meta, "quality": q_sum}
    md = format_markdown_report(rep)
    assert "Equal-Category Macro" in md

    print(f"[SELF-TEST PASS] lite={len(lite_tasks)} tasks | full_offline={len(full_tasks)} tasks | all 7 evaluator families + report verified!")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sioq-bench", description="SiOQ Real-World Quality & Performance Benchmark Suite")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_prep = sub.add_parser("prepare", help="Download & pin standardized HF benchmark splits (LiveCodeBench, MATH-500, AIME, GPQA, IFEval, LongBench v2)")
    sp_prep.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    sp_prep.add_argument("--hf-token", default=None)
    sp_prep.set_defaults(func=cmd_prepare)

    sp_run = sub.add_parser("run", help="Run quality + performance benchmark against any OpenAI-compatible server")
    sp_run.add_argument("--url", required=True, help="Server base URL (e.g. http://127.0.0.1:8080)")
    sp_run.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted)")
    sp_run.add_argument("--label", default=None, help="Human-readable run label for reports/compare")
    sp_run.add_argument("--api-key", default=None)
    sp_run.add_argument("--profile", choices=["lite", "full"], default="lite", help="lite (<10 min) or full (~60 min)")
    sp_run.add_argument("--max-context", type=int, default=131072, help="Server context window (clamps RULER/prefill lengths)")
    sp_run.add_argument("--concurrency", type=int, default=4, help="Parallel workers for short/medium quality tasks")
    sp_run.add_argument("--categories", default=None, help="Comma-separated subset: coding,tool_json,reasoning,long_context,ifeval")
    sp_run.add_argument("--limit", type=int, default=0, help="Optional cap on number of quality tasks (for smoke tests)")
    sp_run.add_argument("--quality-only", action="store_true")
    sp_run.add_argument("--perf-only", action="store_true")
    sp_run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sp_run.add_argument("--timeout", type=float, default=300.0)
    sp_run.add_argument("--extra-body", default=None, help="Optional JSON dict merged into request body")
    sp_run.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    sp_run.add_argument("--out", default=None, help="Output JSON receipt path (also writes sibling .md)")
    sp_run.add_argument("--quiet", action="store_true")
    sp_run.set_defaults(func=cmd_run)

    sp_cmp = sub.add_parser("compare", help="Print side-by-side Markdown comparison across multiple JSON receipts")
    sp_cmp.add_argument("files", nargs="+", help="JSON receipt files produced by `sioq-bench run --out ...`")
    sp_cmp.add_argument("--out", default=None)
    sp_cmp.set_defaults(func=cmd_compare)

    sp_st = sub.add_parser("self-test", help="Run offline unit self-test covering all graders and task builders")
    sp_st.set_defaults(func=cmd_self_test)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
