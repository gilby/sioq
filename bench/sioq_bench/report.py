"""Aggregation, JSON receipt emission, Markdown reporting, and multi-run comparison for sioq-bench."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from .evaluators import EvalOutcome

CATEGORY_ORDER = ("coding", "tool_json", "reasoning", "long_context", "ifeval")
CATEGORY_LABELS = {
    "coding": "Coding (LiveCodeBench + Repo-Diff)",
    "tool_json": "Agentic Tools & Strict JSON",
    "reasoning": "Reasoning (MATH-500 / AIME / GPQA)",
    "long_context": "Long Context (RULER + LongBench)",
    "ifeval": "Instruction Following (IFEval)",
}


def summarize_quality(outcomes: List[EvalOutcome]) -> Dict[str, Any]:
    if not outcomes:
        return {"total": 0}

    by_cat: Dict[str, List[EvalOutcome]] = defaultdict(list)
    by_sub: Dict[str, List[EvalOutcome]] = defaultdict(list)
    for o in outcomes:
        by_cat[o.category].append(o)
        by_sub[o.sub_category].append(o)

    def _agg(items: List[EvalOutcome]) -> Dict[str, Any]:
        n = len(items)
        passed = sum(1 for x in items if x.passed)
        comp = [x for x in items if x.completed]
        comp_pass = sum(1 for x in comp if x.passed)
        trunc = sum(1 for x in items if x.truncated)
        uncl = sum(1 for x in items if x.unclosed_think)
        loops = sum(1 for x in items if x.degeneracy_loop)
        errs = sum(1 for x in items if x.error)
        return {
            "total": n,
            "passed": passed,
            "pass_rate": round(passed / n, 4),
            "mean_score": round(statistics.mean(x.score for x in items), 4),
            "completed": len(comp),
            "completed_pass_rate": round(comp_pass / len(comp), 4) if comp else 0.0,
            "truncation_rate": round(trunc / n, 4),
            "unclosed_think_rate": round(uncl / n, 4),
            "loop_rate": round(loops / n, 4),
            "error_count": errs,
        }

    cat_summary = {c: _agg(by_cat[c]) for c in CATEGORY_ORDER if c in by_cat}
    sub_summary = {s: _agg(items) for s, items in sorted(by_sub.items())}
    overall = _agg(outcomes)
    # Equal-category macro average (prevents any single verbose/large category from dominating)
    overall["equal_category_macro"] = round(
        statistics.mean(v["pass_rate"] for v in cat_summary.values()), 4
    ) if cat_summary else 0.0

    return {
        "overall": overall,
        "by_category": cat_summary,
        "by_sub_category": sub_summary,
        "outcomes": [asdict(o) for o in outcomes],
    }


def format_markdown_report(receipt: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = receipt.get("meta", {})
    lines.append(f"# sioq-bench Report — `{meta.get('label') or meta.get('model')}`")
    lines.append("")
    lines.append(
        f"- **Profile:** `{meta.get('profile')}` · **Model:** `{meta.get('model')}` · "
        f"**Endpoint:** `{meta.get('base_url')}` · **Wall Time:** `{meta.get('total_elapsed_s', 0):.1f}s`"
    )
    ds = receipt.get("dataset_meta", {})
    if ds:
        lines.append(f"- **Tasks:** `{ds.get('total_tasks', 0)}` (manifest `{ds.get('task_list_sha256', '')}`, seed `{ds.get('seed', '')}`)")
    lines.append("")

    # Quality Summary
    q = receipt.get("quality")
    if q and q.get("overall"):
        ov = q["overall"]
        lines.append("## 1. Quality Summary")
        lines.append("")
        lines.append(
            f"- **Equal-Category Macro:** **`{ov['equal_category_macro']*100:.1f}%`** · "
            f"**Overall Pass:** `{ov['passed']}/{ov['total']} ({ov['pass_rate']*100:.1f}%)` · "
            f"**Completed-Only:** `{ov['completed_pass_rate']*100:.1f}%`"
        )
        lines.append(
            f"- **Health:** Truncations `{ov['truncation_rate']*100:.1f}%` · "
            f"Unclosed `<think>` `{ov['unclosed_think_rate']*100:.1f}%` · "
            f"Repetition Loops `{ov['loop_rate']*100:.1f}%` · API Errors `{ov['error_count']}`"
        )
        lines.append("")
        lines.append("| Category | Pass | Pass Rate | Completed Acc | Trunc % | Loops % |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for c in CATEGORY_ORDER:
            if c not in q["by_category"]:
                continue
            v = q["by_category"][c]
            lines.append(
                f"| {CATEGORY_LABELS.get(c, c)} | `{v['passed']}/{v['total']}` | **{v['pass_rate']*100:.1f}%** | "
                f"{v['completed_pass_rate']*100:.1f}% | {v['truncation_rate']*100:.1f}% | {v['loop_rate']*100:.1f}% |"
            )
        lines.append("")
        lines.append("<details><summary>Sub-category breakdown</summary>")
        lines.append("")
        lines.append("| Sub-Category | Pass | Rate | Trunc % |")
        lines.append("|---|---:|---:|---:|")
        for sc, v in q["by_sub_category"].items():
            lines.append(f"| `{sc}` | `{v['passed']}/{v['total']}` | {v['pass_rate']*100:.1f}% | {v['truncation_rate']*100:.1f}% |")
        lines.append("")
        lines.append("</details>")
        lines.append("")

    # Performance Summary
    p = receipt.get("performance")
    if p:
        lines.append("## 2. Performance Summary")
        lines.append("")
        d1 = p.get("decode_c1", {})
        if d1:
            lines.append(
                f"- **Decode `c=1`:** Code **`{d1.get('code',{}).get('decode_tps',0):.1f}`** · "
                f"Chat **`{d1.get('chat',{}).get('decode_tps',0):.1f}`** · "
                f"Math **`{d1.get('math',{}).get('decode_tps',0):.1f}` tok/s** "
                f"(mean **`{d1.get('mean_decode_tps',0):.1f}`**, ITL p50/p95 `{d1.get('itl_p50_ms',0):.1f}/{d1.get('itl_p95_ms',0):.1f} ms`)"
            )
        conc = p.get("concurrency", [])
        if conc:
            lines.append("")
            lines.append("| Concurrency | Mode | Aggregate tok/s | Per-Stream tok/s | TTFT p50 / p95 (ms) | Errors |")
            lines.append("|---:|---|---:|---:|---:|---:|")
            for row in conc:
                mode = "shared-prefix" if row.get("shared_prefix") else "distinct"
                lines.append(
                    f"| `c={row['concurrency']}` | {mode} | **{row['aggregate_tps']:.1f}** | "
                    f"{row['per_stream_mean_tps']:.1f} | {row['ttft_p50_ms']:.0f} / {row['ttft_p95_ms']:.0f} | {row['errors']} |"
                )
        pp = p.get("prefill", {})
        if pp:
            lines.append("")
            lines.append("| Prefill Prompt | Tokens | TTFT (s) | Prefill tok/s |")
            lines.append("|---|---:|---:|---:|")
            for k, v in pp.items():
                if k == "prefix_cache_8K":
                    lines.append(f"| `prefix_cache_8K` | — | `{v['cold_ttft_s']}s → {v['warm_ttft_s']}s` | **`{v['speedup']}×` speedup** |")
                elif "skipped" in v:
                    lines.append(f"| `{k}` | — | — | *{v['skipped']}* |")
                elif "error" in v:
                    lines.append(f"| `{k}` | — | — | ERR: `{v['error'][:40]}` |")
                else:
                    lines.append(f"| `{k}` | `{v['prompt_tokens']}` | `{v['ttft_s']:.3f}s` | **`{v['prefill_tps']:.1f}`** |")

        det = p.get("determinism_t0", {})
        tel = p.get("telemetry", {})
        extras = []
        if det:
            extras.append(f"`T=0` Determinism: **{'PASS' if det.get('exact_match') else 'DRIFT'}** (`{det.get('hash_1')}`)")
        if "memory_gib" in tel:
            extras.append(f"Memory: `{tel['memory_gib']:.2f} GiB`")
        if "spec_accept_rate" in tel:
            extras.append(f"Spec Accept: `{tel['spec_accept_rate']*100:.1f}%`")
        if "dynamoe_hit_rate" in tel:
            extras.append(f"DynaMoE Hit: `{tel['dynamoe_hit_rate']*100:.1f}%` (errs `{tel.get('dynamoe_errors', 0)}`)")
        if extras:
            lines.append("")
            lines.append("- " + " · ".join(extras))
        lines.append("")

    return "\n".join(lines)


def compare_receipts(paths: List[Path]) -> str:
    """Produce a side-by-side Markdown comparison table across multiple JSON receipts."""
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    lines = [
        "# sioq-bench Side-by-Side Comparison",
        "",
        "| Run | Profile | Macro Quality | Coding | Tool/JSON | Reasoning | LongCtx | IFEval | Loops% | c=1 Mean | c=4 Agg | pp2K | pp8K |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in recs:
        m = r.get("meta", {})
        label = m.get("label") or m.get("model") or "?"
        prof = m.get("profile", "?")
        q = r.get("quality", {})
        ov = q.get("overall", {})
        bc = q.get("by_category", {})
        p = r.get("performance", {})

        def qpct(cat: str) -> str:
            return f"{bc[cat]['pass_rate']*100:.1f}%" if cat in bc else "—"

        macro = f"**{ov['equal_category_macro']*100:.1f}%**" if "equal_category_macro" in ov else "—"
        loops = f"{ov['loop_rate']*100:.1f}%" if "loop_rate" in ov else "—"
        c1 = f"{p.get('decode_c1', {}).get('mean_decode_tps', 0):.1f}" if p else "—"
        c4_rows = [x for x in p.get("concurrency", []) if x.get("concurrency") == 4 and not x.get("shared_prefix")]
        c4 = f"{c4_rows[0]['aggregate_tps']:.1f}" if c4_rows else "—"
        pp = p.get("prefill", {})
        pp2 = f"{pp['pp2K']['prefill_tps']:.0f}" if "pp2K" in pp and "prefill_tps" in pp["pp2K"] else "—"
        pp8 = f"{pp['pp8K']['prefill_tps']:.0f}" if "pp8K" in pp and "prefill_tps" in pp["pp8K"] else "—"
        lines.append(f"| **{label}** | `{prof}` | {macro} | {qpct('coding')} | {qpct('tool_json')} | {qpct('reasoning')} | {qpct('long_context')} | {qpct('ifeval')} | {loops} | {c1} | {c4} | {pp2} | {pp8} |")

    lines.append("")
    return "\n".join(lines)
