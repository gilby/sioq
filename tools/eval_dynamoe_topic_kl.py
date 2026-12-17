#!/usr/bin/env python3
"""
DynaMoE v2.2 4-Domain Frozen-Pool KLD + Top-1 + Top-10 + Hot-Route % Harness.

Implements the Ciru-style 4-domain evaluation protocol defined in
DYNAMOE-V2-QUALITY-IMPROVEMENT-PLAN.md §0.4:
  - 4 balanced domains: `code`, `math`, `chat_tools`, `prose`
  - Default 16 sequences × ~1,024 tokens per domain = 64 sequences (~65,472 next-token
    predictions); `--quick` runs 4 sequences/domain = 16 sequences for fast A/B loops.
  - Queries OpenAI-compatible `/v1/completions` with `echo=True`, `logprobs=K`
    (matching TensorFold's `completion_echo.zig` / `logprobs.zig`), or vLLM-style
    `prompt_logprobs=K` (`--use-prompt-logprobs`).
  - Supports teacher logprobs JSONL caching (`--teacher-cache` / `--save-teacher-cache`)
    so reference `L0-nax` / BF16 teacher logprobs are computed ONCE and reused in seconds.
  - Supports 3 DynaMoE states (`--states fresh,switched,same_topic`) using disjoint
    per-domain warmup requests (default 12 requests; 3 under `--quick`) and scrapes
    `/metrics` for `hot_routed / total_routed` when exposed.
  - Outputs structured JSON (`sioq.eval_dynamoe_topic_kl.v1`) and a Markdown table
    explicitly reporting Mean KLD, Per-Domain KLD (highlighting Math KLD), Top-1 %,
    Top-10 %, and Hot-Route %.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

DOMAINS_4: Tuple[str, ...] = ("code", "math", "chat_tools", "prose")
VALID_STATES: Tuple[str, ...] = ("fresh", "switched", "same_topic")

DOMAIN_LABELS: Dict[str, str] = {
    "code": "Code",
    "math": "Math/LaTeX",
    "chat_tools": "Chat & Tools",
    "prose": "Prose",
}

DOMAIN_ALIASES: Dict[str, str] = {
    "code": "code",
    "coding": "code",
    "programming": "code",
    "math": "math",
    "latex": "math",
    "math_latex": "math",
    "math/latex": "math",
    "math_science": "math",
    "stem": "math",
    "chat_tools": "chat_tools",
    "chat": "chat_tools",
    "tools": "chat_tools",
    "tool_use": "chat_tools",
    "chat & tools": "chat_tools",
    "function_calling": "chat_tools",
    "agentic": "chat_tools",
    "prose": "prose",
    "text": "prose",
    "general": "prose",
    "wikitext": "prose",
    "wikitext2": "prose",
    "chat_prose": "prose",
}

# Cyclic previous-domain map for `--states switched` topic-switch stress tests:
# Warm up the server on a *different* domain right before scoring each target domain.
SWITCH_SOURCE_DOMAIN: Dict[str, str] = {
    "code": "prose",
    "math": "code",
    "chat_tools": "math",
    "prose": "chat_tools",
}


def canonical_domain(raw: str) -> str:
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if key in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[key]
    key_sp = raw.strip().lower()
    if key_sp in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[key_sp]
    raise ValueError(f"Unknown domain '{raw}'. Expected one of {DOMAINS_4}")


def text_sha256(text: str) -> str:
    """Canonical whitespace-normalized SHA-256 fingerprint for overlap and cache checks."""
    norm = " ".join(text.strip().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EvalSequence:
    seq_id: str
    domain: str
    text: str

    @property
    def sha256(self) -> str:
        return text_sha256(self.text)


@dataclass
class SequenceLogprobs:
    seq_id: str
    domain: str
    prompt_sha256: str
    tokens: List[str]
    # Position 0 is None (no preceding context); positions 1..T-1 map token_key -> logprob
    top_logprobs: List[Optional[Dict[str, float]]]

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "domain": self.domain,
            "prompt_sha256": self.prompt_sha256,
            "tokens": self.tokens,
            "top_logprobs": self.top_logprobs,
        }

    @classmethod
    def from_json_dict(cls, obj: Dict[str, Any]) -> "SequenceLogprobs":
        raw_tops = obj.get("top_logprobs", [])
        parsed_tops: List[Optional[Dict[str, float]]] = []
        for entry in raw_tops:
            if entry is None:
                parsed_tops.append(None)
            else:
                parsed_tops.append({str(k): float(v) for k, v in entry.items()})
        return cls(
            seq_id=str(obj["seq_id"]),
            domain=canonical_domain(str(obj["domain"])),
            prompt_sha256=str(obj.get("prompt_sha256", "")),
            tokens=[str(t) for t in obj.get("tokens", [])],
            top_logprobs=parsed_tops,
        )


# =============================================================================
# 1. Deterministic Built-in 4-Domain Corpus & Local Corpus Loader
# =============================================================================


def _expand_to_target_tokens(seed_blocks: Sequence[str], target_tokens: int, salt: int) -> str:
    """Deterministically compose distinct domain blocks to ~target_tokens (~4 chars/token)."""
    target_chars = max(256, int(target_tokens * 4.15))
    parts: List[str] = []
    total = 0
    n = len(seed_blocks)
    idx = 0
    while total < target_chars:
        blk = seed_blocks[(salt + idx) % n]
        if idx >= n:
            # Add deterministic non-repeating section header & variation index so chunks differ
            blk = f"\n# Variation {idx - n + 1} (seed={(salt * 131 + idx * 17) & 0xFFFF:04x})\n" + blk
        parts.append(blk)
        total += len(blk) + 2
        idx += 1
    joined = "\n\n".join(parts)
    if len(joined) > target_chars:
        cut = joined.rfind(" ", 0, target_chars)
        if cut < target_chars // 2:
            cut = target_chars
        joined = joined[:cut].rstrip()
    return joined


def _code_blocks(i: int) -> List[str]:
    mod_name = f"mod_{i:02d}"
    cap = 64 * ((i % 7) + 2)
    stride = 16 * ((i % 5) + 1)
    return [
        (
            f"// {mod_name}: Lock-free bounded SPSC ring buffer with cache-line padding.\n"
            f"pub fn RingBuffer(comptime T: type, comptime cap: usize) type {{\n"
            f"    comptime if (cap == 0 or (cap & (cap - 1)) != 0) @compileError(\"power of two required\");\n"
            f"    return struct {{\n"
            f"        const Self = @This();\n"
            f"        const mask: usize = cap - 1;\n"
            f"        head: std.atomic.Value(usize) align(64) = std.atomic.Value(usize).init(0),\n"
            f"        tail: std.atomic.Value(usize) align(64) = std.atomic.Value(usize).init(0),\n"
            f"        buf: [cap]T = undefined,\n"
            f"        pub fn tryPush(self: *Self, item: T) bool {{\n"
            f"            const t = self.tail.load(.monotonic);\n"
            f"            const h = self.head.load(.acquire);\n"
            f"            if (t -% h >= cap) return false;\n"
            f"            self.buf[t & mask] = item;\n"
            f"            self.tail.store(t +% 1, .release);\n"
            f"            return true;\n"
            f"        }}\n"
            f"        pub fn tryPop(self: *Self) ?T {{\n"
            f"            const h = self.head.load(.monotonic);\n"
            f"            const t = self.tail.load(.acquire);\n"
            f"            if (h == t) return null;\n"
            f"            const v = self.buf[h & mask];\n"
            f"            self.head.store(h +% 1, .release);\n"
            f"            return v;\n"
            f"        }}\n"
            f"    }};\n"
            f"}}"
        ),
        (
            f"# {mod_name}: Sparse compressed-row matrix-vector kernel and verifier.\n"
            f"def csr_spmv_{i}(indptr, indices, data, x):\n"
            f"    out = [0.0] * (len(indptr) - 1)\n"
            f"    for row in range(len(out)):\n"
            f"        acc = 0.0\n"
            f"        for k in range(indptr[row], indptr[row + 1]):\n"
            f"            acc += data[k] * x[indices[k]]\n"
            f"        out[row] = acc\n"
            f"    return out\n\n"
            f"def verify_partition_{i}(weights, buckets={cap // 16}):\n"
            f"    loads = [0.0] * buckets\n"
            f"    assign = []\n"
            f"    for idx, w in sorted(enumerate(weights), key=lambda kv: -kv[1]):\n"
            f"        b = min(range(buckets), key=lambda j: loads[j])\n"
            f"        loads[b] += w\n"
            f"        assign.append((idx, b))\n"
            f"    return loads, sorted(assign)"
        ),
        (
            f"// CUDA warp-level FP8 E4M3 group quantization (group={stride}, block={cap})\n"
            f"__device__ __forceinline__ void quant_group_{i}(const float* __restrict__ src,\n"
            f"                                                uint8_t* __restrict__ dst,\n"
            f"                                                uint8_t* __restrict__ scale_exp,\n"
            f"                                                int n_elems) {{\n"
            f"    const int lane = threadIdx.x & 31;\n"
            f"    float v = (lane < n_elems) ? src[lane] : 0.0f;\n"
            f"    float amax = fabsf(v);\n"
            f"    for (int off = 16; off > 0; off >>= 1)\n"
            f"        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));\n"
            f"    float inv = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;\n"
            f"    int q = __float2int_rn(fminf(fmaxf(v * inv, -448.0f), 448.0f));\n"
            f"    if (lane == 0) scale_exp[0] = (uint8_t)max(0, min(254, 127 + (int)ceilf(log2f(fmaxf(amax / 448.0f, 1e-30f)))));\n"
            f"    if (lane < n_elems) dst[lane] = (uint8_t)(q & 0xff);\n"
            f"}}"
        ),
        (
            f"-- {mod_name}: Windowed telemetry aggregation and anomaly filter (bucket={stride}s)\n"
            f"WITH bucketed AS (\n"
            f"  SELECT service_id, node_id,\n"
            f"         FLOOR(epoch_sec / {stride}) * {stride} AS window_start,\n"
            f"         PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms,\n"
            f"         SUM(CASE WHEN http_status >= 500 THEN 1 ELSE 0 END) AS err_5xx,\n"
            f"         COUNT(*) AS req_count\n"
            f"  FROM rpc_telemetry_{i % 4}\n"
            f"  WHERE epoch_sec >= 1735689600 + {i * 3600}\n"
            f"  GROUP BY service_id, node_id, FLOOR(epoch_sec / {stride}) * {stride}\n"
            f")\n"
            f"SELECT service_id, node_id, window_start, p95_ms, err_5xx, req_count\n"
            f"FROM bucketed\n"
            f"WHERE req_count >= {cap // 4} AND (err_5xx * 100.0 / req_count) > 0.5\n"
            f"ORDER BY window_start DESC, p95_ms DESC;"
        ),
    ]


def _math_blocks(i: int) -> List[str]:
    p = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59][i % 16]
    a = (i % 9) + 2
    b = ((i * 3) % 7) + 1
    n = 2 * ((i % 6) + 2)
    return [
        (
            f"Theorem {i + 1}.1 (Spectral Concentration and Parseval Bounds).\n"
            f"Let $A \\in \\mathbb{{R}}^{{{n} \\times {n}}}$ be a real symmetric positive definite matrix "
            f"with eigenvalues $\\lambda_1 \\ge \\lambda_2 \\ge \\dots \\ge \\lambda_{{{n}}} > 0$ and "
            f"orthonormal eigenvectors $v_1, \\dots, v_{{{n}}}$. For any unit vector $x \\in S^{{{n}-1}}$, "
            f"the Rayleigh quotient satisfies\n"
            f"$$R_A(x) = x^\\top A x = \\sum_{{k=1}}^{{{n}}} \\lambda_k \\langle x, v_k \\rangle^2 \\in [\\lambda_{{{n}}}, \\lambda_1].$$\n"
            f"Moreover, applying the Sylvester Hadamard transform $H_m$ ($m = 2^{{{a}}}$) yields "
            f"$\\|H_m x\\|_2^2 = \\|x\\|_2^2$, while for an isotropic random sign vector $\\sigma \\in \\{{-1,+1\\}}^m$, "
            f"Hoeffding's inequality gives $\\Pr[|(H_m \\operatorname{{diag}}(\\sigma) x)_j| > t] \\le 2\\exp(-m t^2 / (2\\|x\\|_2^2))$."
        ),
        (
            f"Problem {i + 1}.2 (Ordinary Differential Equation and Laplace Transform).\n"
            f"Consider the second-order linear inhomogeneous differential equation on $t \\ge 0$:\n"
            f"$$y''(t) + {2 * a} y'(t) + ({a * a + b * b}) y(t) = {p} e^{{-{a} t}} \\cos({b} t), \\qquad y(0) = 1, \\quad y'(0) = 0.$$\n"
            f"Taking the unilateral Laplace transform $Y(s) = \\mathcal{{L}}\\{{y\\}}(s)$ gives\n"
            f"$$(s^2 + {2 * a} s + {a * a + b * b}) Y(s) - (s + {2 * a}) = \\frac{{{p}(s + {a})}}{{(s + {a})^2 + {b * b}}}.$$\n"
            f"Completing the square yields $(s + {a})^2 + {b * b}$, exhibiting a double conjugate pole at "
            f"$s = -{a} \\pm i {b}$. Inverting term by term produces the secular resonance component "
            f"$\\frac{{{p}}}{{2 {b}}} t e^{{-{a} t}} \\sin({b} t)$ added to the homogeneous response "
            f"$e^{{-{a} t}} \\bigl(\\cos({b} t) + \\frac{{{a}}}{{{b}}} \\sin({b} t)\\bigr)$."
        ),
        (
            f"Proposition {i + 1}.3 (Prime-Order Group Structure and Quadratic Residues modulo $p = {p}$).\n"
            f"In the multiplicative group $(\\mathbb{{Z}}/{p}\\mathbb{{Z}})^\\times$, which is cyclic of order "
            f"$p - 1 = {p - 1}$, Euler's criterion states that for every $u$ with $\\gcd(u, {p}) = 1$,\n"
            f"$$\\left(\\frac{{u}}{{{p}}}\\right) \\equiv u^{{({p}-1)/2}} \\pmod{{{p}}}.$$\n"
            f"Summing the Legendre symbols over a complete reduced residue system cancels identically: "
            f"$\\sum_{{u=1}}^{{{p}-1}} \\left(\\frac{{u}}{{{p}}}\\right) = 0$, so exactly ${(p - 1) // 2}$ "
            f"nonzero residues are quadratic squares. By Gauss's lemma, the quadratic reciprocity law relates "
            f"$\\left(\\frac{{q}}{{{p}}}\\right)\\left(\\frac{{{p}}}{{q}}\\right) = (-1)^{{\\frac{{{p}-1}}{{2}}\\cdot\\frac{{q-1}}{{2}}}}$ "
            f"for every distinct odd prime $q$."
        ),
        (
            f"Lemma {i + 1}.4 (Kullback-Leibler Divergence and Pinsker Inequality).\n"
            f"Let $P$ and $Q$ be discrete probability distributions on a finite alphabet $\\mathcal{{V}}$ with "
            f"$\\operatorname{{supp}}(P) \\subseteq \\operatorname{{supp}}(Q)$. The forward KL divergence\n"
            f"$$D_{{\\mathrm{{KL}}}}(P \\| Q) = \\sum_{{v \\in \\mathcal{{V}}}} P(v) \\log \\frac{{P(v)}}{{Q(v)}} \\ge 0$$\n"
            f"vanishes if and only if $P = Q$ almost everywhere, and bounds the total variation distance via "
            f"$\\|P - Q\\|_{{\\mathrm{{TV}}}} \\le \\sqrt{{\\frac{{1}}{{2}} D_{{\\mathrm{{KL}}}}(P \\| Q)}}$. "
            f"Under a small logit perturbation $\\delta \\in \\mathbb{{R}}^{{|\\mathcal{{V}}|}}$ around teacher logits $z$, "
            f"a second-order Taylor expansion gives $D_{{\\mathrm{{KL}}}}(P_z \\| P_{{z+\\delta}}) = "
            f"\\frac{{1}}{{2}} \\delta^\\top (\\operatorname{{diag}}(P_z) - P_z P_z^\\top) \\delta + O(\\|\\delta\\|_2^3)$."
        ),
    ]


def _chat_tools_blocks(i: int) -> List[str]:
    region = ["eu-central-1", "us-west-2", "ap-northeast-1", "us-east-1"][i % 4]
    svc = ["billing-ledger", "inventory-sync", "search-ranker", "auth-gateway"][(i // 2) % 4]
    port = 8400 + i
    limit = 20 + (i % 5) * 10
    return [
        (
            f"<|system|>\nYou are an incident-response automation agent with read-only observability tools.\n"
            f"Always emit valid JSON tool arguments and verify timestamps before escalating.\n"
            f"<|user|>\nCheck whether `{svc}` in `{region}` had elevated tail latency on port {port} during the last 30 minutes.\n"
            f"<|assistant|>\n"
            f"<tool_call>{{\"name\": \"query_metrics\", \"arguments\": {{\"service\": \"{svc}\", \"region\": \"{region}\", "
            f"\"port\": {port}, \"metric\": \"http_request_duration_p99_ms\", \"window_minutes\": 30, \"limit\": {limit}}}}}</tool_call>\n"
            f"<|tool|>\n"
            f"{{\"status\": \"ok\", \"samples\": [{{\"ts\": \"2026-12-16T21:00:00Z\", \"p99_ms\": {42 + i * 3}, \"err_rate\": 0.0012}}, "
            f"{{\"ts\": \"2026-12-16T21:15:00Z\", \"p99_ms\": {118 + i * 5}, \"err_rate\": 0.0148}}]}}\n"
            f"<|assistant|>\nTail latency for `{svc}` in `{region}` jumped from {42 + i * 3} ms to {118 + i * 5} ms "
            f"at 21:15Z alongside a 1.48% error rate. I will inspect recent deployments next."
        ),
        (
            f"<|user|>\nList the last 3 container rollouts for `{svc}` and diff the environment configuration.\n"
            f"<|assistant|>\n"
            f"<tool_call>{{\"name\": \"list_deployments\", \"arguments\": {{\"service\": \"{svc}\", \"region\": \"{region}\", \"limit\": 3}}}}</tool_call>\n"
            f"<|tool|>\n"
            f"{{\"deployments\": [{{\"rev\": {1040 + i}, \"image\": \"registry.internal/{svc}:v2.{i}.3\", \"env_diff\": {{\"POOL_MAX\": \"16->64\", \"TIMEOUT_MS\": \"1500->800\"}}}}]}}\n"
            f"<|assistant|>\nRevision {1040 + i} reduced `TIMEOUT_MS` from 1500 to 800 while quadrupling `POOL_MAX` to 64, "
            f"which explains the synchronized downstream timeout spikes. Recommend reverting `TIMEOUT_MS` to 1500 ms first."
        ),
        (
            f"<|user|>\nDraft a JSON Schema for a `schedule_maintenance_window` tool accepting cluster, start_iso, duration_minutes, and dry_run.\n"
            f"<|assistant|>\n"
            f"{{\"name\": \"schedule_maintenance_window\", \"description\": \"Reserve a maintenance window for a compute cluster.\", "
            f"\"parameters\": {{\"type\": \"object\", \"required\": [\"cluster\", \"start_iso\", \"duration_minutes\"], "
            f"\"properties\": {{\"cluster\": {{\"type\": \"string\", \"enum\": [\"spark-eu\", \"metal-lab\", \"volta-ci\"]}}, "
            f"\"start_iso\": {{\"type\": \"string\", \"format\": \"date-time\"}}, "
            f"\"duration_minutes\": {{\"type\": \"integer\", \"minimum\": 15, \"maximum\": 480}}, "
            f"\"dry_run\": {{\"type\": \"boolean\", \"default\": true}}}}}}}}"
        ),
        (
            f"<|user|>\nSummarize the root cause and rollback steps for ticket INC-{4000 + i} in 3 concise bullet points.\n"
            f"<|assistant|>\n"
            f"- Root cause: Revision {1040 + i} tightened `TIMEOUT_MS` to 800 ms while raising connection pool concurrency to 64, causing queuing retries.\n"
            f"- Mitigation: Roll back `{svc}` in `{region}` to revision {1039 + i} and verify p99 drops below 50 ms for 10 consecutive minutes.\n"
            f"- Follow-up: Add a canary SLO gate that automatically halts rollout when 5xx rate exceeds 0.5% or p99 doubles."
        ),
    ]


def _prose_blocks(i: int) -> List[str]:
    year = 1780 + i * 11
    city = ["Antwerp", "Genoa", "Lisbon", "Gdansk", "Basel", "Leiden", "Trieste", "Bergen"][i % 8]
    field_name = ["marine chronometry", "alpine glaciology", "hydraulic engineering", "botanical taxonomy"][(i // 2) % 4]
    return [
        (
            f"In the late winter of {year}, harbour officials in {city} commissioned a comprehensive survey of tidal "
            f"gauges and warehouse masonry along the outer quay. For decades, shipping ledgers had recorded gradual "
            f"seasonal shifts in mean low water, yet few observers had separated local siltation from broader North "
            f"Atlantic barometric anomalies. By calibrating brass staff gauges against fixed granite benchmarks carved "
            f"into the old customs house, surveyors established a continuous forty-year baseline that later became an "
            f"indispensable reference for coastal hydrographers."
        ),
        (
            f"Parallel advances in {field_name} transformed how nineteenth-century field stations exchanged quantitative "
            f"observations. Rather than relying on narrative diaries sent months after an expedition returned, observers "
            f"adopted standardized printed tables with explicit columns for instrument drift, ambient temperature, and "
            f"barometric correction. Whenever two independent stations reported conflicting readings, curators audited "
            f"the calibration certificates before reconciling the archive, establishing an early empirical norm of "
            f"reproducible measurement."
        ),
        (
            f"Modern memory hierarchies exhibit a remarkably similar tension between local speed and archival capacity. "
            f"A fast on-chip cache can satisfy repetitive working sets at terabytes per second, whereas high-capacity "
            f"main memory and solid-state storage trade latency for density. Effective systems therefore avoid treating "
            f"all data uniformly: they combine a stable resident core for persistently hot state with an adaptive ring "
            f"that absorbs sudden workload shifts without thrashing under concurrent demand."
        ),
        (
            f"When evaluating natural language models across heterogeneous domains, single-task accuracy benchmarks "
            f"frequently mask subtle distributional drift. A small perturbation to rare technical vocabulary or symbolic "
            f"notation may barely alter casual conversational fluency while sharply degrading mathematical derivations "
            f"or structured tool invocation. Measuring token-level divergence against a high-precision reference across "
            f"balanced domain strata exposes these asymmetries early and guides targeted allocation of bit-rate budget."
        ),
    ]


def build_builtin_corpus(
    seqs_per_domain: int = 16,
    target_tokens: int = 1024,
) -> List[EvalSequence]:
    """Build deterministic 4-domain held-out eval sequences (default 16/domain = 64 total)."""
    generators: Dict[str, Callable[[int], List[str]]] = {
        "code": _code_blocks,
        "math": _math_blocks,
        "chat_tools": _chat_tools_blocks,
        "prose": _prose_blocks,
    }
    seqs: List[EvalSequence] = []
    for dom in DOMAINS_4:
        gen = generators[dom]
        for idx in range(seqs_per_domain):
            blocks = gen(idx)
            txt = _expand_to_target_tokens(blocks, target_tokens=target_tokens, salt=idx)
            seqs.append(EvalSequence(seq_id=f"{dom}_{idx:02d}", domain=dom, text=txt))
    return seqs


def build_warmup_prompts(domain: str, count: int) -> List[str]:
    """Generate disjoint domain-specific warmup prompts (never overlapping eval sequences)."""
    dom = canonical_domain(domain)
    prompts: List[str] = []
    for k in range(count):
        tag = 900 + k
        if dom == "code":
            prompts.append(
                f"Write a concise Rust implementation of a priority queue helper #{tag} "
                f"supporting decrease_key and pop_min with O(log n) complexity:\nfn heap_sift_{tag}"
            )
        elif dom == "math":
            prompts.append(
                f"Prove step by step in LaTeX that for integer $k = {tag}$ and $x > 0$, "
                f"$\\sum_{{j=1}}^{{k}} \\frac{{1}}{{j(j+1)}} = 1 - \\frac{{1}}{{k+1}}$, then compute the asymptotic error:"
            )
        elif dom == "chat_tools":
            prompts.append(
                f"<|user|>\nCall `get_cluster_health` with cluster=\"prod-{tag}\" and summarize node memory headroom in JSON.\n"
                f"<|assistant|>\n"
            )
        else:
            prompts.append(
                f"In essay #{tag}, discuss how archival cartography and printing technology "
                f"shaped maritime navigation standards across seventeenth-century trade routes:"
            )
    return prompts


def load_local_corpus(
    path: Path,
    seqs_per_domain: Optional[int] = None,
) -> List[EvalSequence]:
    """Load held-out 4-domain corpus from JSONL, JSON, or domain-named subdirectories."""
    if not path.exists():
        raise FileNotFoundError(f"Corpus path not found: {path}")

    raw_seqs: List[EvalSequence] = []
    if path.is_file() and path.suffix == ".jsonl":
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            dom = canonical_domain(str(obj.get("domain", obj.get("category", "prose"))))
            sid = str(obj.get("seq_id", obj.get("id", obj.get("doc_id", f"{dom}_{i:04d}"))))
            txt = str(obj.get("text", obj.get("prompt", obj.get("content", ""))))
            if txt.strip():
                raw_seqs.append(EvalSequence(seq_id=sid, domain=dom, text=txt))
    elif path.is_file() and path.suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        items = obj if isinstance(obj, list) else obj.get("sequences", obj.get("documents", []))
        for i, item in enumerate(items):
            dom = canonical_domain(str(item.get("domain", item.get("category", "prose"))))
            sid = str(item.get("seq_id", item.get("id", f"{dom}_{i:04d}")))
            txt = str(item.get("text", item.get("prompt", item.get("content", ""))))
            if txt.strip():
                raw_seqs.append(EvalSequence(seq_id=sid, domain=dom, text=txt))
    elif path.is_dir():
        for cand in sorted(path.glob("*.jsonl")):
            raw_seqs.extend(load_local_corpus(cand))
        if not raw_seqs:
            for sub in sorted(path.iterdir()):
                if not sub.is_dir():
                    continue
                try:
                    dom = canonical_domain(sub.name)
                except ValueError:
                    continue
                for fp in sorted(sub.iterdir()):
                    if fp.is_file() and fp.suffix in (".txt", ".md"):
                        raw_seqs.append(
                            EvalSequence(
                                seq_id=f"{dom}/{fp.stem}",
                                domain=dom,
                                text=fp.read_text(encoding="utf-8"),
                            )
                        )
    else:
        raise ValueError(f"Unsupported corpus path format: {path}")

    if seqs_per_domain is not None:
        by_dom: Dict[str, List[EvalSequence]] = {d: [] for d in DOMAINS_4}
        for s in raw_seqs:
            if len(by_dom[s.domain]) < seqs_per_domain:
                by_dom[s.domain].append(s)
        filtered: List[EvalSequence] = []
        for d in DOMAINS_4:
            filtered.extend(by_dom[d])
        return filtered
    return raw_seqs


def check_calib_overlap(
    eval_seqs: Sequence[EvalSequence],
    calib_texts: Sequence[str],
    fail_on_overlap: bool = True,
) -> Dict[str, Any]:
    """Enforce zero document overlap between calibration text and eval sequences via SHA-256."""
    calib_hashes = {text_sha256(t) for t in calib_texts if t and t.strip()}
    overlaps = [s.seq_id for s in eval_seqs if s.sha256 in calib_hashes]
    res = {
        "calib_doc_count": len(calib_hashes),
        "eval_seq_count": len(eval_seqs),
        "calib_doc_overlap_count": len(overlaps),
        "overlapping_seq_ids": overlaps,
    }
    if fail_on_overlap and overlaps:
        raise ValueError(
            f"Calibration/eval leakage detected: {len(overlaps)} overlapping sequence(s): {overlaps[:5]}"
        )
    return res


def corpus_digest(seqs: Sequence[EvalSequence]) -> str:
    h = hashlib.sha256()
    for s in seqs:
        h.update(f"{s.seq_id}|{s.domain}|{s.sha256}\n".encode("utf-8"))
    return h.hexdigest()


# =============================================================================
# 2. Exact FP64 Top-K KL Divergence, Top-1, Top-10 & Confident-Flips Math
# =============================================================================


@dataclass
class MetricAccumulator:
    positions: int = 0
    kl_sum: float = 0.0
    top1_hits: int = 0
    top10_hits: int = 0
    confident_positions: int = 0
    confident_flips: int = 0
    seq_mean_kls: List[float] = field(default_factory=list)
    pos_kls: List[float] = field(default_factory=list)

    def merge(self, other: "MetricAccumulator") -> None:
        self.positions += other.positions
        self.kl_sum += other.kl_sum
        self.top1_hits += other.top1_hits
        self.top10_hits += other.top10_hits
        self.confident_positions += other.confident_positions
        self.confident_flips += other.confident_flips
        self.seq_mean_kls.extend(other.seq_mean_kls)
        self.pos_kls.extend(other.pos_kls)

    def summarize(self) -> Dict[str, Any]:
        n = self.positions
        mean_kl = self.kl_sum / n if n > 0 else 0.0
        seq_med = statistics.median(self.seq_mean_kls) if self.seq_mean_kls else 0.0
        if self.pos_kls:
            s_kls = sorted(self.pos_kls)
            p95 = s_kls[int(0.95 * (len(s_kls) - 1))]
        else:
            p95 = 0.0
        top1_pct = (100.0 * self.top1_hits / n) if n > 0 else 0.0
        top10_pct = (100.0 * self.top10_hits / n) if n > 0 else 0.0
        conf_pct = (100.0 * self.confident_flips / self.confident_positions) if self.confident_positions > 0 else 0.0
        return {
            "sequences": len(self.seq_mean_kls),
            "positions": n,
            "mean_kl": round(mean_kl, 6),
            "seq_median_kl": round(seq_med, 6),
            "p95_kl": round(p95, 6),
            "top1_pct": round(top1_pct, 3),
            "top10_pct": round(top10_pct, 3),
            "confident_flips_pct": round(conf_pct, 4),
            "confident_positions": self.confident_positions,
            "confident_flips": self.confident_flips,
        }


def _sorted_entries(dist: Dict[str, float]) -> List[Tuple[str, float]]:
    # Deterministic sort: highest logprob first, tie-break lexicographically by token key
    return sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))


def compute_position_kl_and_hits(
    ref_dist: Dict[str, float],
    cand_dist: Dict[str, float],
    confident_thr: float = 0.90,
    floor_logprob: float = -20.0,
) -> Tuple[float, bool, bool, bool, bool]:
    """Compute FP64 Forward KL (with lumped tail bucket), Top-1, Top-10, and Confident Flip.

    Definitions:
      - `top1_hit`: teacher argmax token == candidate argmax token.
      - `top10_hit`: teacher argmax token appears within candidate's top-10 tokens.
      - `kl`: sum_{x in topK(ref)} p_ref(x) * (log p_ref(x) - log q_cand(x))
              + p_tail_ref * (log p_tail_ref - log q_tail_cand), clamped >= 0.0.
        Exact 0.0 when ref_dist == cand_dist.
    """
    ref_sorted = _sorted_entries(ref_dist)
    cand_sorted = _sorted_entries(cand_dist)
    ref_top_tok, ref_top_lp = ref_sorted[0]
    cand_top_tok, _ = cand_sorted[0]

    top1_hit = ref_top_tok == cand_top_tok
    cand_top10_keys = {tok for tok, _ in cand_sorted[:10]}
    top10_hit = ref_top_tok in cand_top10_keys

    ref_pmax = math.exp(min(0.0, ref_top_lp))
    is_conf = ref_pmax >= confident_thr
    is_conf_flip = is_conf and (not top1_hit)

    # Compute candidate fallback logprob for teacher tokens absent from candidate top-K
    cand_min_lp = min(cand_dist.values())
    cand_mass_all = sum(math.exp(min(0.0, lp)) for lp in cand_dist.values())
    cand_rem = max(1e-12, 1.0 - min(1.0 - 1e-12, cand_mass_all))

    missing_keys = [tok for tok, _ in ref_sorted if tok not in cand_dist]
    n_missing = len(missing_keys)
    # Allocate missing mass evenly across missing teacher top-K keys, bounded by cand_min_lp - 1.0
    if n_missing > 0:
        per_miss_p = cand_rem / (n_missing + 1.0)
        c_miss_lp = max(floor_logprob, min(cand_min_lp - 1.0, math.log(max(1e-12, per_miss_p))))
    else:
        c_miss_lp = floor_logprob

    kl = 0.0
    ref_mass = 0.0
    cand_mass_on_ref = 0.0
    for tok, rlp in ref_sorted:
        p = math.exp(min(0.0, rlp))
        clp = cand_dist.get(tok, c_miss_lp)
        q = math.exp(min(0.0, clp))
        ref_mass += p
        cand_mass_on_ref += q
        kl += p * (rlp - clp)

    # Lumped tail bucket for remaining probability mass outside ref top-K
    p_tail = max(0.0, 1.0 - ref_mass)
    if p_tail > 1e-9:
        q_tail = max(1e-12, 1.0 - min(1.0 - 1e-12, cand_mass_on_ref))
        kl += p_tail * (math.log(p_tail) - math.log(q_tail))

    return max(0.0, kl), top1_hit, top10_hit, is_conf, is_conf_flip


def score_sequence_pair(
    ref_seq: SequenceLogprobs,
    cand_seq: SequenceLogprobs,
    max_positions: Optional[int] = None,
    confident_thr: float = 0.90,
) -> MetricAccumulator:
    """Score a single aligned sequence pair (teacher vs candidate)."""
    acc = MetricAccumulator()
    n = min(len(ref_seq.top_logprobs), len(cand_seq.top_logprobs))
    scored_here = 0
    for idx in range(n):
        if max_positions is not None and scored_here >= max_positions:
            break
        rd = ref_seq.top_logprobs[idx]
        cd = cand_seq.top_logprobs[idx]
        if not rd or not cd:
            continue
        kl, t1, t10, is_conf, is_flip = compute_position_kl_and_hits(rd, cd, confident_thr=confident_thr)
        acc.positions += 1
        acc.kl_sum += kl
        acc.pos_kls.append(kl)
        if t1:
            acc.top1_hits += 1
        if t10:
            acc.top10_hits += 1
        if is_conf:
            acc.confident_positions += 1
            if is_flip:
                acc.confident_flips += 1
        scored_here += 1
    if acc.positions > 0:
        acc.seq_mean_kls.append(acc.kl_sum / acc.positions)
    return acc


# =============================================================================
# 3. Teacher Logprobs JSONL Cache (Save / Load with SHA-256 Validation)
# =============================================================================


def save_teacher_cache(
    path: Path,
    seq_logprobs: Sequence[SequenceLogprobs],
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    header = {"_meta": True, "schema": "sioq.teacher_logprobs.v1"}
    if meta:
        header.update(meta)
    lines.append(json.dumps(header, ensure_ascii=False))
    for slp in seq_logprobs:
        lines.append(json.dumps(slp.to_json_dict(), ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_teacher_cache(
    path: Path,
    expected_seqs: Optional[Sequence[EvalSequence]] = None,
) -> Tuple[Dict[str, SequenceLogprobs], Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Teacher cache not found: {path}")
    meta: Dict[str, Any] = {}
    by_id: Dict[str, SequenceLogprobs] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("_meta"):
            meta = obj
            continue
        slp = SequenceLogprobs.from_json_dict(obj)
        by_id[slp.seq_id] = slp

    if expected_seqs is not None:
        for seq in expected_seqs:
            if seq.seq_id not in by_id:
                raise KeyError(f"Teacher cache {path} missing seq_id='{seq.seq_id}'")
            cached_sha = by_id[seq.seq_id].prompt_sha256
            if cached_sha and cached_sha != seq.sha256:
                raise ValueError(
                    f"Teacher cache prompt_sha256 mismatch for seq_id='{seq.seq_id}': "
                    f"cache={cached_sha[:12]} vs eval={seq.sha256[:12]}"
                )
    return by_id, meta


# =============================================================================
# 4. OpenAI-Compatible `/v1/completions` Client & `/metrics` Hot-Route Scraper
# =============================================================================


def _normalize_base_url(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.endswith("/v1/completions"):
        u = u[: -len("/v1/completions")]
    elif u.endswith("/v1"):
        u = u[: -len("/v1")]
    return u


def _http_json(
    url: str,
    payload: Dict[str, Any],
    api_key: Optional[str] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_completions_logprobs_response(
    resp: Dict[str, Any],
    seq: EvalSequence,
    use_prompt_logprobs: bool = False,
    expected_prompt_only: bool = True,
) -> SequenceLogprobs:
    """Parse TensorFold / OpenAI `/v1/completions` (`echo=True, logprobs=K`) or `prompt_logprobs`."""
    choices = resp.get("choices") or []
    if not choices:
        raise ValueError(f"Empty choices in completion response for {seq.seq_id}")
    ch = choices[0]

    # Mode A: vLLM / TensorFold `choices[0].prompt_logprobs`
    if use_prompt_logprobs and ch.get("prompt_logprobs") is not None:
        raw_plp = ch["prompt_logprobs"]
        tokens: List[str] = []
        tops: List[Optional[Dict[str, float]]] = []
        for entry in raw_plp:
            if entry is None:
                tokens.append("")
                tops.append(None)
                continue
            dist: Dict[str, float] = {}
            chosen_tok = ""
            for tid_str, info in entry.items():
                lp = float(info["logprob"])
                dist[str(tid_str)] = lp
                if int(info.get("rank", 999)) == 1 and not chosen_tok:
                    chosen_tok = str(info.get("decoded_token", tid_str))
            tokens.append(chosen_tok)
            tops.append(dist)
        return SequenceLogprobs(
            seq_id=seq.seq_id,
            domain=seq.domain,
            prompt_sha256=seq.sha256,
            tokens=tokens,
            top_logprobs=tops,
        )

    # Mode B: Standard OpenAI / TensorFold legacy `choices[0].logprobs` (`echo=True, logprobs=K`)
    lp_obj = ch.get("logprobs")
    if not isinstance(lp_obj, dict):
        raise ValueError(f"Missing choices[0].logprobs in response for {seq.seq_id}")
    tokens = [str(t) for t in lp_obj.get("tokens", [])]
    raw_tops = lp_obj.get("top_logprobs", [])
    tops = []
    for item in raw_tops:
        if item is None:
            tops.append(None)
        elif isinstance(item, dict):
            tops.append({str(k): float(v) for k, v in item.items()})
        elif isinstance(item, list):
            tops.append({str(x["token"]): float(x["logprob"]) for x in item if "token" in x and "logprob" in x})
        else:
            tops.append(None)

    # If the server generated trailing completion token(s) because max_tokens > 0, drop them using usage.prompt_tokens
    if expected_prompt_only:
        usage = resp.get("usage") or {}
        ptok = usage.get("prompt_tokens")
        if isinstance(ptok, int) and 0 < ptok < len(tops):
            tokens = tokens[:ptok]
            tops = tops[:ptok]

    return SequenceLogprobs(
        seq_id=seq.seq_id,
        domain=seq.domain,
        prompt_sha256=seq.sha256,
        tokens=tokens,
        top_logprobs=tops,
    )


def fetch_sequence_logprobs(
    base_url: str,
    model: str,
    seq: EvalSequence,
    top_k: int = 20,
    api_key: Optional[str] = None,
    use_prompt_logprobs: bool = False,
    max_tokens: int = 0,
    send_domain_header: bool = False,
    timeout_s: float = 300.0,
) -> SequenceLogprobs:
    root = _normalize_base_url(base_url)
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": seq.text,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if use_prompt_logprobs:
        payload["prompt_logprobs"] = top_k
    else:
        payload["echo"] = True
        payload["logprobs"] = top_k

    extra_headers = {"X-SiOQ-Domain": seq.domain} if send_domain_header else None
    resp = _http_json(
        f"{root}/v1/completions",
        payload,
        api_key=api_key,
        extra_headers=extra_headers,
        timeout_s=timeout_s,
    )
    return parse_completions_logprobs_response(
        resp,
        seq,
        use_prompt_logprobs=use_prompt_logprobs,
        expected_prompt_only=True,
    )


def send_warmup_request(
    base_url: str,
    model: str,
    prompt: str,
    domain: str,
    max_tokens: int = 32,
    api_key: Optional[str] = None,
    send_domain_header: bool = False,
    timeout_s: float = 180.0,
) -> None:
    root = _normalize_base_url(base_url)
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    extra_headers = {"X-SiOQ-Domain": domain} if send_domain_header else None
    _ = _http_json(
        f"{root}/v1/completions",
        payload,
        api_key=api_key,
        extra_headers=extra_headers,
        timeout_s=timeout_s,
    )


_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")


@dataclass(frozen=True)
class HotRouteSnapshot:
    hot_routed: Optional[float] = None
    total_routed: Optional[float] = None
    direct_pct: Optional[float] = None


def parse_prometheus_hot_route(metrics_text: str) -> HotRouteSnapshot:
    """Extract DynaMoE `hot_routed` / `total_routed` (or ratio gauge) from Prometheus `/metrics`."""
    hot_val: Optional[float] = None
    tot_val: Optional[float] = None
    direct_pct: Optional[float] = None

    for raw in metrics_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1).lower()
        val = float(m.group(3))
        if "hot_routed" in name or ("dynamoe" in name and "hot_hit" in name and "ratio" not in name and "pct" not in name):
            hot_val = (hot_val or 0.0) + val
        elif "total_routed" in name or ("dynamoe" in name and "routed" in name and "hot" not in name):
            tot_val = (tot_val or 0.0) + val
        elif ("hot_route_pct" in name) or ("hot_hit_pct" in name):
            direct_pct = val
        elif ("hot_route_ratio" in name) or ("hot_hit_ratio" in name):
            direct_pct = val * 100.0 if val <= 1.0 else val

    return HotRouteSnapshot(hot_routed=hot_val, total_routed=tot_val, direct_pct=direct_pct)


def compute_hot_route_pct(before: HotRouteSnapshot, after: HotRouteSnapshot) -> Optional[float]:
    if (
        before.hot_routed is not None
        and before.total_routed is not None
        and after.hot_routed is not None
        and after.total_routed is not None
    ):
        d_tot = after.total_routed - before.total_routed
        d_hot = after.hot_routed - before.hot_routed
        if d_tot > 0 and d_hot >= 0:
            return round(100.0 * d_hot / d_tot, 2)
        if after.total_routed > 0:
            return round(100.0 * after.hot_routed / after.total_routed, 2)
    if after.direct_pct is not None:
        return round(after.direct_pct, 2)
    return None


def scrape_hot_route_metrics(
    base_url: str,
    api_key: Optional[str] = None,
    timeout_s: float = 5.0,
) -> HotRouteSnapshot:
    root = _normalize_base_url(base_url)
    headers: Dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{root}/metrics", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        return parse_prometheus_hot_route(body)
    except Exception:
        return HotRouteSnapshot()


# =============================================================================
# 5. State Orchestration, Scoring & Markdown Report Formatting
# =============================================================================


def evaluate_state_from_maps(
    seqs: Sequence[EvalSequence],
    teacher_by_id: Dict[str, SequenceLogprobs],
    cand_by_id: Dict[str, SequenceLogprobs],
    hot_route_pct: Optional[float] = None,
    per_domain_hot_pct: Optional[Dict[str, Optional[float]]] = None,
    max_positions: Optional[int] = None,
    confident_thr: float = 0.90,
) -> Dict[str, Any]:
    per_dom_acc: Dict[str, MetricAccumulator] = {d: MetricAccumulator() for d in DOMAINS_4}
    overall = MetricAccumulator()
    for seq in seqs:
        if seq.seq_id not in teacher_by_id:
            raise KeyError(f"Missing teacher logprobs for {seq.seq_id}")
        if seq.seq_id not in cand_by_id:
            raise KeyError(f"Missing candidate logprobs for {seq.seq_id}")
        acc = score_sequence_pair(
            teacher_by_id[seq.seq_id],
            cand_by_id[seq.seq_id],
            max_positions=max_positions,
            confident_thr=confident_thr,
        )
        per_dom_acc[seq.domain].merge(acc)
        overall.merge(acc)

    per_domain_out: Dict[str, Dict[str, Any]] = {}
    for d in DOMAINS_4:
        if per_dom_acc[d].positions > 0:
            summary = per_dom_acc[d].summarize()
            if per_domain_hot_pct and d in per_domain_hot_pct:
                summary["hot_route_pct"] = per_domain_hot_pct[d]
            per_domain_out[d] = summary

    ov = overall.summarize()
    math_kl = per_domain_out["math"]["mean_kl"] if "math" in per_domain_out else None
    return {
        "mean_kl": ov["mean_kl"],
        "math_kl": math_kl,
        "seq_median_kl": ov["seq_median_kl"],
        "p95_kl": ov["p95_kl"],
        "top1_pct": ov["top1_pct"],
        "top10_pct": ov["top10_pct"],
        "confident_flips_pct": ov["confident_flips_pct"],
        "confident_positions": ov["confident_positions"],
        "confident_flips": ov["confident_flips"],
        "positions": ov["positions"],
        "sequences": ov["sequences"],
        "hot_route_pct": hot_route_pct,
        "per_domain": per_domain_out,
    }


def run_state_online(
    state_name: str,
    seqs: Sequence[EvalSequence],
    teacher_by_id: Dict[str, SequenceLogprobs],
    candidate_url: str,
    candidate_model: str,
    top_k: int = 20,
    warmup_requests: int = 12,
    warmup_max_tokens: int = 32,
    api_key: Optional[str] = None,
    use_prompt_logprobs: bool = False,
    max_tokens: int = 0,
    max_positions: Optional[int] = 1023,
    send_domain_header: bool = False,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    """Execute one DynaMoE evaluation state (`fresh`, `switched`, `same_topic`) against a live endpoint."""
    by_dom: Dict[str, List[EvalSequence]] = {d: [] for d in DOMAINS_4}
    for s in seqs:
        by_dom[s.domain].append(s)

    cand_by_id: Dict[str, SequenceLogprobs] = {}
    per_domain_hot: Dict[str, Optional[float]] = {}
    snap_state_start = scrape_hot_route_metrics(candidate_url, api_key=api_key)

    for dom in DOMAINS_4:
        dom_seqs = by_dom[dom]
        if not dom_seqs:
            continue

        if state_name == "switched" and warmup_requests > 0:
            src_dom = SWITCH_SOURCE_DOMAIN[dom]
            for wp in build_warmup_prompts(src_dom, warmup_requests):
                send_warmup_request(
                    candidate_url,
                    candidate_model,
                    wp,
                    domain=src_dom,
                    max_tokens=warmup_max_tokens,
                    api_key=api_key,
                    send_domain_header=send_domain_header,
                    timeout_s=timeout_s,
                )
        elif state_name == "same_topic" and warmup_requests > 0:
            for wp in build_warmup_prompts(dom, warmup_requests):
                send_warmup_request(
                    candidate_url,
                    candidate_model,
                    wp,
                    domain=dom,
                    max_tokens=warmup_max_tokens,
                    api_key=api_key,
                    send_domain_header=send_domain_header,
                    timeout_s=timeout_s,
                )

        snap_dom_start = scrape_hot_route_metrics(candidate_url, api_key=api_key)
        for seq in dom_seqs:
            cand_by_id[seq.seq_id] = fetch_sequence_logprobs(
                candidate_url,
                candidate_model,
                seq,
                top_k=top_k,
                api_key=api_key,
                use_prompt_logprobs=use_prompt_logprobs,
                max_tokens=max_tokens,
                send_domain_header=send_domain_header,
                timeout_s=timeout_s,
            )
        snap_dom_end = scrape_hot_route_metrics(candidate_url, api_key=api_key)
        per_domain_hot[dom] = compute_hot_route_pct(snap_dom_start, snap_dom_end)

    snap_state_end = scrape_hot_route_metrics(candidate_url, api_key=api_key)
    overall_hot = compute_hot_route_pct(snap_state_start, snap_state_end)

    return evaluate_state_from_maps(
        seqs,
        teacher_by_id,
        cand_by_id,
        hot_route_pct=overall_hot,
        per_domain_hot_pct=per_domain_hot,
        max_positions=max_positions,
    )


def format_markdown_report(report: Dict[str, Any]) -> str:
    """Render structured JSON report as a compact Markdown summary table."""
    lines: List[str] = []
    cand = report.get("candidate_model", "candidate")
    ref = report.get("teacher_model", "teacher")
    lines.append(f"## DynaMoE 4-Domain Topic-Switch KLD Report — `{cand}` vs `{ref}`")
    lines.append("")
    lines.append(
        f"- **Sequences:** `{report.get('total_sequences', 0)}` "
        f"(`{report.get('seqs_per_domain', 0)}` / domain) | "
        f"**Top-K:** `{report.get('top_k', 20)}` | "
        f"**Calib Overlap:** `{report.get('calib_doc_overlap_count', 0)}`"
    )
    lines.append("")
    lines.append(
        "| State | Mean KLD | **Math KLD** | Code KLD | Chat/Tools KLD | Prose KLD | Top-1 | Top-10 | Hot-Route % | Positions |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    states = report.get("states", {})
    for st_name, st in states.items():
        pd = st.get("per_domain", {})
        def _fmt_kl(d: str) -> str:
            return f"{pd[d]['mean_kl']:.4f}" if d in pd else "—"
        hot = f"{st['hot_route_pct']:.1f}%" if st.get("hot_route_pct") is not None else "n/a"
        math_str = f"**{pd['math']['mean_kl']:.4f}**" if "math" in pd else "—"
        lines.append(
            f"| `{st_name}` | `{st['mean_kl']:.4f}` | {math_str} | {_fmt_kl('code')} | "
            f"{_fmt_kl('chat_tools')} | {_fmt_kl('prose')} | {st['top1_pct']:.2f}% | "
            f"{st['top10_pct']:.2f}% | {hot} | {st['positions']:,} |"
        )
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="DynaMoE v2.2 4-Domain Frozen-Pool KLD + Top-1 + Top-10 + Hot-Route % Eval Harness"
    )
    ap.add_argument("--teacher-url", default=None, help="Reference teacher OpenAI base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--teacher-model", default="L0-nax", help="Teacher model name for /v1/completions")
    ap.add_argument("--teacher-api-key", default=None, help="Optional Bearer API key for teacher server")
    ap.add_argument("--teacher-cache", type=Path, default=None, help="Path to teacher logprobs JSONL cache (auto-loads if exists, saves if missing)")
    ap.add_argument("--save-teacher-cache", type=Path, default=None, help="Explicit output path to save freshly fetched teacher logprobs JSONL")
    ap.add_argument("--teacher-only", action="store_true", help="Only fetch and save teacher logprobs cache, then exit")

    ap.add_argument("--candidate-url", default=None, help="Candidate OpenAI base URL (e.g. http://127.0.0.1:8081)")
    ap.add_argument("--candidate-model", default="candidate", help="Candidate model name for /v1/completions")
    ap.add_argument("--candidate-api-key", default=None, help="Optional Bearer API key for candidate server")

    ap.add_argument("--corpus", type=Path, default=None, help="Optional local 4-domain corpus (JSONL, JSON, or domain subdirs)")
    ap.add_argument("--calib-corpus", type=Path, default=None, help="Optional calibration corpus (JSONL/txt) to assert 0-doc overlap")
    ap.add_argument("--quick", action="store_true", help="Fast A/B mode: 4 seqs/domain (16 total) and 3 warmup requests")
    ap.add_argument("--seqs-per-domain", type=int, default=None, help="Sequences per domain (default 16, or 4 with --quick)")
    ap.add_argument("--target-tokens", type=int, default=1024, help="Approximate tokens per built-in sequence (default 1024)")
    ap.add_argument("--max-positions", type=int, default=1023, help="Max scored positions per sequence (default 1023 for 1024-tok seqs)")
    ap.add_argument("--top-k", type=int, default=20, help="Top-K logprobs requested per position (10..20, default 20)")
    ap.add_argument("--use-prompt-logprobs", action="store_true", help="Use vLLM/TensorFold prompt_logprobs instead of echo=True + logprobs")
    ap.add_argument("--max-tokens", type=int, default=0, help="max_tokens sent to /v1/completions (0 for TensorFold echo prompt-only)")
    ap.add_argument("--states", default="fresh", help="Comma-separated states: fresh,switched,same_topic (default: fresh)")
    ap.add_argument("--warmup-requests", type=int, default=None, help="Warmup requests before switched/same_topic domains (default 12, or 3 with --quick)")
    ap.add_argument("--warmup-max-tokens", type=int, default=32, help="Tokens generated per warmup request (default 32)")
    ap.add_argument("--send-domain-header", action="store_true", help="Send X-SiOQ-Domain header on requests")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds (default 300)")

    ap.add_argument("--out", type=Path, default=None, help="Write structured JSON report to this path")
    ap.add_argument("--md-out", type=Path, default=None, help="Write Markdown table report to this path")
    ap.add_argument("--dry-run", action="store_true", help="Validate corpus, overlap, states, and cache without network calls")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.top_k < 10 or args.top_k > 20:
        raise SystemExit("--top-k must be between 10 and 20 (Top-10 metric requires >= 10)")

    seqs_per_domain = args.seqs_per_domain if args.seqs_per_domain is not None else (4 if args.quick else 16)
    warmup_requests = args.warmup_requests if args.warmup_requests is not None else (3 if args.quick else 12)
    states = [s.strip().lower() for s in args.states.split(",") if s.strip()]
    for st in states:
        if st not in VALID_STATES:
            raise SystemExit(f"Invalid state '{st}'. Must be in {VALID_STATES}")

    if args.corpus is not None:
        seqs = load_local_corpus(args.corpus, seqs_per_domain=seqs_per_domain)
    else:
        seqs = build_builtin_corpus(seqs_per_domain=seqs_per_domain, target_tokens=args.target_tokens)

    calib_texts: List[str] = []
    if args.calib_corpus is not None:
        if args.calib_corpus.suffix == ".jsonl":
            calib_texts = [s.text for s in load_local_corpus(args.calib_corpus)]
        else:
            calib_texts = [ln for ln in args.calib_corpus.read_text(encoding="utf-8").splitlines() if ln.strip()]

    overlap = check_calib_overlap(seqs, calib_texts, fail_on_overlap=True)
    digest = corpus_digest(seqs)

    if args.dry_run:
        counts = {d: sum(1 for s in seqs if s.domain == d) for d in DOMAINS_4}
        dry_summary = {
            "schema": "sioq.eval_dynamoe_topic_kl.v1",
            "dry_run": True,
            "total_sequences": len(seqs),
            "seqs_per_domain": seqs_per_domain,
            "domain_counts": counts,
            "corpus_sha256": digest,
            "states": states,
            "warmup_requests": warmup_requests,
            "top_k": args.top_k,
            "calib_doc_overlap_count": overlap["calib_doc_overlap_count"],
            "teacher_cache_exists": bool(args.teacher_cache and args.teacher_cache.is_file()),
        }
        if args.teacher_cache and args.teacher_cache.is_file():
            loaded, _ = load_teacher_cache(args.teacher_cache, expected_seqs=seqs)
            dry_summary["teacher_cache_verified_seqs"] = len(loaded)
        out_txt = json.dumps(dry_summary, indent=2) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(out_txt, encoding="utf-8")
        print(out_txt, end="")
        return 0

    # 1. Load or fetch teacher logprobs
    teacher_by_id: Dict[str, SequenceLogprobs]
    teacher_meta: Dict[str, Any] = {}
    if args.teacher_cache is not None and args.teacher_cache.is_file():
        teacher_by_id, teacher_meta = load_teacher_cache(args.teacher_cache, expected_seqs=seqs)
        teacher_model = str(teacher_meta.get("teacher_model", args.teacher_model))
        print(f"[teacher] loaded {len(teacher_by_id)} cached sequences from {args.teacher_cache}", file=sys.stderr, flush=True)
    else:
        if not args.teacher_url:
            raise SystemExit("Provide --teacher-cache (existing JSONL) or --teacher-url to compute reference logprobs")
        teacher_model = args.teacher_model
        t0 = time.time()
        fetched: List[SequenceLogprobs] = []
        for idx, seq in enumerate(seqs, 1):
            slp = fetch_sequence_logprobs(
                args.teacher_url,
                teacher_model,
                seq,
                top_k=args.top_k,
                api_key=args.teacher_api_key,
                use_prompt_logprobs=args.use_prompt_logprobs,
                max_tokens=args.max_tokens,
                send_domain_header=args.send_domain_header,
                timeout_s=args.timeout,
            )
            fetched.append(slp)
            if idx % 8 == 0 or idx == len(seqs):
                print(f"[teacher] {idx}/{len(seqs)} sequences ({time.time() - t0:.1f}s)", file=sys.stderr, flush=True)
        teacher_by_id = {s.seq_id: s for s in fetched}
        save_path = args.save_teacher_cache or args.teacher_cache
        if save_path is not None:
            save_teacher_cache(
                save_path,
                fetched,
                meta={
                    "teacher_model": teacher_model,
                    "corpus_sha256": digest,
                    "top_k": args.top_k,
                    "seqs_per_domain": seqs_per_domain,
                    "target_tokens": args.target_tokens,
                    "use_prompt_logprobs": args.use_prompt_logprobs,
                },
            )
            print(f"[teacher] saved cache to {save_path}", file=sys.stderr, flush=True)

    if args.teacher_only:
        return 0

    if not args.candidate_url:
        raise SystemExit("Provide --candidate-url (or --teacher-only / --dry-run)")

    # 2. Evaluate candidate across requested DynaMoE states
    state_results: Dict[str, Any] = {}
    for st_name in states:
        t0 = time.time()
        print(f"[eval:{st_name}] scoring {len(seqs)} sequences against {args.candidate_url}...", file=sys.stderr, flush=True)
        st_res = run_state_online(
            state_name=st_name,
            seqs=seqs,
            teacher_by_id=teacher_by_id,
            candidate_url=args.candidate_url,
            candidate_model=args.candidate_model,
            top_k=args.top_k,
            warmup_requests=warmup_requests,
            warmup_max_tokens=args.warmup_max_tokens,
            api_key=args.candidate_api_key,
            use_prompt_logprobs=args.use_prompt_logprobs,
            max_tokens=args.max_tokens,
            max_positions=args.max_positions,
            send_domain_header=args.send_domain_header,
            timeout_s=args.timeout,
        )
        st_res["elapsed_s"] = round(time.time() - t0, 2)
        state_results[st_name] = st_res

    report: Dict[str, Any] = {
        "schema": "sioq.eval_dynamoe_topic_kl.v1",
        "teacher_model": teacher_model,
        "candidate_model": args.candidate_model,
        "candidate_url": _normalize_base_url(args.candidate_url),
        "corpus_sha256": digest,
        "total_sequences": len(seqs),
        "seqs_per_domain": seqs_per_domain,
        "target_tokens": args.target_tokens,
        "max_positions": args.max_positions,
        "top_k": args.top_k,
        "warmup_requests": warmup_requests,
        "calib_doc_overlap_count": overlap["calib_doc_overlap_count"],
        "states": state_results,
    }

    md = format_markdown_report(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n", encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
