"""
Dataset preparation, HF Datasets Server fetcher (zero-dep stdlib), and deterministic task builders
for sioq-bench (lite <10m and full ~60m profiles).

Standardized sources fetched by `sioq-bench prepare`:
  - LiveCodeBench (`livecodebench/code_generation_lite`)
  - MATH-500 (`HuggingFaceH4/MATH-500`)
  - AIME (`HuggingFaceH4/aime_2024`)
  - GPQA Diamond (`hendrydong/gpqa_diamond` / `fingertap/GPQA-Diamond`)
  - IFEval (`google/IFEval`)
  - LongBench v2 (`THUDM/LongBench-v2`)

Procedural / OOD built-in generators (always available offline, zero memorization):
  - Multi-file Repo Patch (`repo_diff`: Aider-style unified diff / file-edit tasks with real unit tests)
  - BFCL-style Tool Calling (single, parallel, irrelevance/no-call, multi-turn stateful tool chains) + JSON Schema
  - RULER Long Context (8K, 32K, 64K, 128K: multi-key NIAH, multi-hop variable tracking, frequent-word aggregation)
  - Built-in offline fallback tasks for Coding, Math, Reasoning, and IFEval when air-gapped.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_CACHE_DIR = Path(os.environ.get("SIOQ_BENCH_CACHE", Path.home() / ".cache" / "sioq-bench"))
DEFAULT_SEED = 20261215


@dataclass
class BenchTask:
    id: str
    category: str          # coding | tool_json | reasoning | long_context | ifeval
    sub_category: str      # livecodebench | repo_diff | bfcl_single | bfcl_parallel | bfcl_multiturn | bfcl_nocall | json_schema | math500 | aime | gpqa | ruler_8k | ruler_32k | ruler_64k | ruler_128k | longbench_v2 | ifeval
    source: str            # HF repo or "sioq-bench/procedural"
    messages: List[Dict[str, Any]]
    expected: Dict[str, Any]
    max_tokens: int = 4096
    tools: Optional[List[Dict[str, Any]]] = None
    approx_prompt_tokens: int = 0


# Profile item budgets: (lite_count, full_count)
PROFILE_SPEC: Dict[str, Dict[str, int]] = {
    "lite": {
        "livecodebench": 10,
        "repo_diff": 2,
        "bfcl_single": 4,
        "bfcl_parallel": 3,
        "bfcl_nocall": 2,
        "bfcl_multiturn": 3,
        "json_schema": 4,
        "math500": 10,
        "aime": 0,
        "gpqa": 6,
        "ruler_8k": 3,
        "ruler_32k": 3,
        "ruler_64k": 0,
        "ruler_128k": 0,
        "longbench_v2": 0,
        "ifeval": 12,
    },
    "full": {
        "livecodebench": 48,
        "repo_diff": 12,
        "bfcl_single": 20,
        "bfcl_parallel": 16,
        "bfcl_nocall": 12,
        "bfcl_multiturn": 16,
        "json_schema": 16,
        "math500": 40,
        "aime": 10,
        "gpqa": 30,
        "ruler_8k": 6,
        "ruler_32k": 6,
        "ruler_64k": 6,
        "ruler_128k": 4,
        "longbench_v2": 10,
        "ifeval": 48,
    },
}


# ---------------------------------------------------------------------------
# Hugging Face Datasets Server Fetcher (pure stdlib, cached locally)
# ---------------------------------------------------------------------------

HF_SOURCES: Dict[str, List[Tuple[str, str, str]]] = {
    # key: list of (dataset, config, split) candidates in priority order
    "math500": [
        ("HuggingFaceH4/MATH-500", "default", "test"),
    ],
    "aime": [
        ("HuggingFaceH4/aime_2024", "default", "train"),
        ("Maxwell-Jia/AIME_2024", "default", "train"),
    ],
    "gpqa": [
        ("fingertap/GPQA-Diamond", "default", "test"),
        ("Idavidrein/gpqa", "gpqa_diamond", "train"),
    ],
    "ifeval": [
        ("google/IFEval", "default", "train"),
    ],
    "livecodebench": [
        ("jsonl://https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test5.jsonl", "default", "test"),
        ("jsonl://https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test4.jsonl", "default", "test"),
    ],
    "longbench_v2": [
        ("zai-org/LongBench-v2", "default", "train"),
    ],
}


def _hf_fetch_rows(dataset: str, config: str, split: str, limit: int, token: Optional[str] = None) -> List[Dict[str, Any]]:
    headers = {"User-Agent": "sioq-bench/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if dataset.startswith("jsonl://"):
        url = dataset[len("jsonl://"):]
        req = urllib.request.Request(url, headers=headers)
        rows: List[Dict[str, Any]] = []
        with urllib.request.urlopen(req, timeout=60) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                obj = json.loads(line)
                # Strip massive base64 private_test_cases to keep local cache compact and fast
                obj.pop("private_test_cases", None)
                rows.append(obj)
                if len(rows) >= limit:
                    break
        return rows

    rows = []
    offset = 0
    page = 100
    while len(rows) < limit:
        length = min(page, limit - len(rows))
        qs = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = data.get("rows") or []
        if not batch:
            break
        for item in batch:
            rows.append(item.get("row", item))
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def prepare_datasets(cache_dir: Path = DEFAULT_CACHE_DIR, hf_token: Optional[str] = None, verbose: bool = True) -> Dict[str, Any]:
    """Download & pin standardized HF splits into cache_dir with SHA-256 manifest."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    token = hf_token or os.environ.get("HF_TOKEN")
    limits = {"math500": 100, "aime": 30, "gpqa": 100, "ifeval": 100, "livecodebench": 100, "longbench_v2": 40}
    manifest: Dict[str, Any] = {"version": 1, "datasets": {}}

    for key, cands in HF_SOURCES.items():
        fetched = None
        used = None
        last_err = None
        for ds, cfg, split in cands:
            try:
                rows = _hf_fetch_rows(ds, cfg, split, limits[key], token=token)
                if rows:
                    fetched = rows
                    used = f"{ds}:{cfg}:{split}"
                    break
            except Exception as e:
                last_err = f"{ds} ({e})"
        out_p = cache_dir / f"{key}.jsonl"
        if fetched:
            blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fetched).encode("utf-8")
            out_p.write_bytes(blob)
            sha = hashlib.sha256(blob).hexdigest()
            manifest["datasets"][key] = {"source": used, "count": len(fetched), "sha256": sha}
            if verbose:
                print(f"[prepare] {key:14s} OK: {len(fetched):3d} rows from {used} (sha256={sha[:12]})")
        else:
            manifest["datasets"][key] = {"source": "builtin-fallback", "count": 0, "error": str(last_err)}
            if verbose:
                print(f"[prepare] {key:14s} FALLBACK (will use built-in OOD pack): {last_err}")

    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _load_cached_jsonl(cache_dir: Path, key: str) -> List[Dict[str, Any]]:
    p = cache_dir / f"{key}.jsonl"
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


# ---------------------------------------------------------------------------
# Procedural RULER Long-Context Generator (8K / 32K / 64K / 128K)
# ---------------------------------------------------------------------------

_RULER_FILLER_SENTENCES = [
    "The quarterly infrastructure review highlighted steady throughput across regional routing clusters.",
    "During the autumn field survey, hydrologists recorded seasonal shifts along the upper river basin.",
    "Archive librarians cataloged forty-two reels of municipal blueprints dating back to the late sixties.",
    "Telemetry logs from the offshore weather buoy showed calm seas and moderate easterly gusts.",
    "Acoustic engineers calibrated the studio monitors before recording the chamber ensemble session.",
    "Botanical notes from the alpine greenhouse documented early flowering among three perennial species.",
    "Logistics dispatchers reconciled container manifests across the inland rail terminal overnight.",
    "Metallurgists inspected alloy fatigue coupons after ten thousand thermal cycling intervals.",
    "Cartographers updated elevation contours using high-resolution lidar passes over the plateau.",
    "Museum conservators stabilized fragile pigment layers under controlled humidity lighting.",
]

_RULER_CODEWORDS = [
    "amber-falcon", "cobalt-harbor", "velvet-prism", "granite-otter", "crimson-cedar",
    "silver-beacon", "ochre-compass", "indigo-sparrow", "quartz-lantern", "copper-meadow",
    "slate-glacier", "saffron-canyon", "emerald-anvil", "bronze-pelican", "ivory-summit",
    "scarlet-willow", "jade-turbine", "coral-foundry", "onyx-meridian", "topaz-sequoia",
]


def _make_ruler_tasks(target_tokens: int, count: int, seed: int) -> List[BenchTask]:
    """Generate procedural RULER tasks: multi-key NIAH, variable tracking, and frequent-word extraction."""
    if count <= 0:
        return []
    rng = random.Random(seed + target_tokens * 31)
    tag = f"ruler_{target_tokens // 1024}k"
    tasks: List[BenchTask] = []
    # ~4 chars per token; reserve ~300 tokens for prompt wrapper + instructions
    target_chars = max(2048, (target_tokens - 300) * 4)

    for idx in range(count):
        kind = idx % 3  # 0=niah_multikey, 1=variable_tracking, 2=freq_word
        chunks: List[str] = []
        total_chars = 0
        while total_chars < target_chars:
            s = _RULER_FILLER_SENTENCES[rng.randrange(len(_RULER_FILLER_SENTENCES))]
            chunks.append(s)
            total_chars += len(s) + 1

        if kind == 0:
            # Multi-key Needle-in-a-Haystack (4 decoy keys + 1 target key placed across document)
            keys = rng.sample(_RULER_CODEWORDS, 5)
            vals = [str(rng.randint(100000, 999999)) for _ in range(5)]
            target_i = rng.randrange(5)
            positions = sorted(rng.sample(range(max(10, len(chunks) - 5)), 5))
            for k_i, pos in enumerate(positions):
                chunks.insert(pos + k_i, f"SPECIAL RECORD: The verification passkey for {keys[k_i]} is {vals[k_i]}.")
            haystack = " ".join(chunks)
            prompt = (
                "Read the following document carefully and find the exact verification passkey.\n\n"
                f"{haystack}\n\n"
                f"Question: What is the exact 6-digit verification passkey for `{keys[target_i]}`? "
                "Reply with ONLY the 6-digit number."
            )
            tasks.append(BenchTask(
                id=f"{tag}_niah_{idx:02d}",
                category="long_context",
                sub_category=tag,
                source="sioq-bench/ruler-procedural",
                messages=[{"role": "user", "content": prompt}],
                expected={"type": "exact_substr", "answer": vals[target_i]},
                max_tokens=512,
                approx_prompt_tokens=target_tokens,
            ))

        elif kind == 1:
            # Multi-hop Variable Tracking (5 hops scattered through haystack!)
            var_names = [f"VAR_{c}" for c in rng.sample(["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF"], 5)]
            init_val = str(rng.randint(10000, 99999))
            decoy_var = "VAR_ZULU"
            decoy_val = str(rng.randint(10000, 99999))
            stmts = [
                f"ASSIGNMENT: {var_names[0]} = {init_val}.",
                f"ASSIGNMENT: {decoy_var} = {decoy_val}.",
                f"ASSIGNMENT: {var_names[1]} = {var_names[0]}.",
                f"ASSIGNMENT: {var_names[2]} = {var_names[1]}.",
                f"ASSIGNMENT: {var_names[3]} = {var_names[2]}.",
                f"ASSIGNMENT: {var_names[4]} = {var_names[3]}.",
            ]
            # Insert in order at monotonically increasing depths
            step = max(1, len(chunks) // (len(stmts) + 2))
            for s_i, st in enumerate(stmts):
                pos = min(len(chunks), (s_i + 1) * step + s_i)
                chunks.insert(pos, st)
            haystack = " ".join(chunks)
            prompt = (
                "Track all variable assignments in the text below.\n\n"
                f"{haystack}\n\n"
                f"Question: Following the chain of assignments, what is the numeric value of `{var_names[4]}`? "
                "Reply with ONLY the 5-digit number."
            )
            tasks.append(BenchTask(
                id=f"{tag}_vt_{idx:02d}",
                category="long_context",
                sub_category=tag,
                source="sioq-bench/ruler-procedural",
                messages=[{"role": "user", "content": prompt}],
                expected={"type": "exact_substr", "answer": init_val},
                max_tokens=1024,
                approx_prompt_tokens=target_tokens,
            ))

        else:
            # Frequent Codeword Extraction (target appears 11x, decoys appear 3x each)
            picked = rng.sample(_RULER_CODEWORDS, 6)
            winner = picked[0]
            decoys = picked[1:]
            inserts = [winner] * 11
            for d in decoys:
                inserts.extend([d] * 3)
            rng.shuffle(inserts)
            positions = sorted(rng.sample(range(max(len(inserts) + 2, len(chunks))), len(inserts)))
            for j, (pos, cw) in enumerate(zip(positions, inserts)):
                chunks.insert(pos + j, f"[TAG:{cw}]")
            haystack = " ".join(chunks)
            prompt = (
                "The document below contains bracketed tags of the form [TAG:word-word].\n\n"
                f"{haystack}\n\n"
                "Question: Which single `[TAG:...]` codeword appears the MOST times in the document? "
                "Reply with ONLY the codeword (e.g. `amber-falcon`)."
            )
            tasks.append(BenchTask(
                id=f"{tag}_fwe_{idx:02d}",
                category="long_context",
                sub_category=tag,
                source="sioq-bench/ruler-procedural",
                messages=[{"role": "user", "content": prompt}],
                expected={"type": "exact_substr_ci", "answer": winner},
                max_tokens=1024,
                approx_prompt_tokens=target_tokens,
            ))

    return tasks


# ---------------------------------------------------------------------------
# Built-in OOD Multi-File Repo Patch Tasks (Aider-style, verified by real unittest)
# ---------------------------------------------------------------------------

_REPO_DIFF_TEMPLATES: List[Dict[str, Any]] = [
    {
        "id": "repo_lru_ttl",
        "desc": "Fix TTL expiry and LRU eviction ordering bug in a 2-file cache package.",
        "files": {
            "clock.py": "class ManualClock:\n    def __init__(self, t=0.0):\n        self.t = float(t)\n    def now(self):\n        return self.t\n    def advance(self, dt):\n        self.t += float(dt)\n",
            "cache.py": (
                "from collections import OrderedDict\n\n"
                "class TTLCache:\n"
                "    def __init__(self, capacity, ttl_s, clock):\n"
                "        self.capacity = capacity\n"
                "        self.ttl_s = ttl_s\n"
                "        self.clock = clock\n"
                "        self._data = OrderedDict()\n\n"
                "    def get(self, key, default=None):\n"
                "        if key not in self._data:\n"
                "            return default\n"
                "        val, exp = self._data[key]\n"
                "        # BUG: does not expire or refresh LRU order\n"
                "        return val\n\n"
                "    def put(self, key, val):\n"
                "        exp = self.clock.now() + self.ttl_s\n"
                "        self._data[key] = (val, exp)\n"
                "        if len(self._data) > self.capacity:\n"
                "            self._data.popitem(last=True)  # BUG: evicts MRU instead of LRU!\n"
            ),
        },
        "target_file": "cache.py",
        "instruction": (
            "Fix both bugs in `cache.py`:\n"
            "1. `get(key, default=None)` must check if `self.clock.now() >= exp`; if expired, delete the key and return `default`. Otherwise mark it most-recently-used (`move_to_end`) and return `val`.\n"
            "2. `put(key, val)` must purge expired items first, update/refresh `key` as MRU, and if `len(self._data) > self.capacity`, evict the LEAST-recently-used item.\n"
            "Return the complete corrected `cache.py` inside a ```python ... ``` code block."
        ),
        "test_code": (
            "from clock import ManualClock\n"
            "from cache import TTLCache\n"
            "c = ManualClock(10.0)\n"
            "cache = TTLCache(2, 5.0, c)\n"
            "cache.put('a', 1); cache.put('b', 2)\n"
            "assert cache.get('a') == 1\n"
            "cache.put('c', 3)\n"
            "assert cache.get('b') is None and cache.get('a') == 1 and cache.get('c') == 3\n"
            "c.advance(5.0)\n"
            "assert cache.get('a') is None\n"
            "cache.put('d', 4); cache.put('e', 5)\n"
            "assert cache.get('d') == 4 and cache.get('e') == 5\n"
            "print('PASS')\n"
        ),
    },
    {
        "id": "repo_interval_merge",
        "desc": "Implement weighted interval merging and gap finder across 2 modules.",
        "files": {
            "models.py": "from dataclasses import dataclass\n\n@dataclass(frozen=True)\nclass Span:\n    start: int\n    end: int\n    weight: int = 1\n",
            "scheduler.py": (
                "from models import Span\n\n"
                "def merge_spans(spans):\n"
                "    # TODO: merge overlapping or adjacent (a.end >= b.start) Spans, summing weights.\n"
                "    # Return sorted list of merged Span objects.\n"
                "    return list(spans)\n\n"
                "def find_gaps(spans, window_start, window_end):\n"
                "    # TODO: return sorted list of (gap_start, gap_end) uncovered within [window_start, window_end].\n"
                "    return []\n"
            ),
        },
        "target_file": "scheduler.py",
        "instruction": (
            "Complete `merge_spans` and `find_gaps` in `scheduler.py`:\n"
            "- `merge_spans(spans)`: sort by `(start, end)` and merge any spans where `next.start <= cur.end`, summing their `weight` values.\n"
            "- `find_gaps(spans, window_start, window_end)`: clip merged spans to `[window_start, window_end]` and return all uncovered `(s, e)` tuples with `s < e`.\n"
            "Return the complete `scheduler.py` inside a ```python ... ``` code block."
        ),
        "test_code": (
            "from models import Span\n"
            "from scheduler import merge_spans, find_gaps\n"
            "m = merge_spans([Span(5, 8, 2), Span(1, 3, 1), Span(3, 5, 4), Span(10, 12, 3)])\n"
            "assert m == [Span(1, 8, 7), Span(10, 12, 3)], m\n"
            "assert merge_spans([]) == []\n"
            "g = find_gaps([Span(2, 5), Span(7, 9), Span(15, 20)], 0, 12)\n"
            "assert g == [(0, 2), (5, 7), (9, 12)], g\n"
            "assert find_gaps([], 3, 10) == [(3, 10)]\n"
            "print('PASS')\n"
        ),
    },
    {
        "id": "repo_dag_topo",
        "desc": "Fix cycle detection and lexicographically smallest topological sort in DAG runner.",
        "files": {
            "errors.py": "class CycleError(ValueError):\n    pass\n",
            "dag.py": (
                "import heapq\nfrom errors import CycleError\n\n"
                "def topo_order(deps):\n"
                "    # deps: dict[node, list[prereq_node]]\n"
                "    # TODO: return lexicographically smallest valid execution order; raise CycleError on cycle.\n"
                "    return sorted(deps.keys())\n"
            ),
        },
        "target_file": "dag.py",
        "instruction": (
            "Implement `topo_order(deps)` in `dag.py` where `deps[u]` lists prerequisites that MUST run before `u` "
            "(note: prerequisites may also appear only inside value lists and not as top-level keys!). "
            "Use a min-heap (Kahn's algorithm) so the returned order is lexicographically smallest, and raise `CycleError` if a cycle exists. "
            "Return the complete `dag.py` in a ```python ... ``` block."
        ),
        "test_code": (
            "from dag import topo_order\nfrom errors import CycleError\n"
            "assert topo_order({'b': ['a'], 'c': ['a'], 'd': ['c', 'b']}) == ['a', 'b', 'c', 'd']\n"
            "assert topo_order({'z': ['m'], 'a': []}) == ['a', 'm', 'z']\n"
            "try:\n"
            "    topo_order({'a': ['b'], 'b': ['a']})\n"
            "    raise AssertionError('expected CycleError')\n"
            "except CycleError:\n"
            "    pass\n"
            "print('PASS')\n"
        ),
    },
    {
        "id": "repo_rate_limiter",
        "desc": "Implement token-bucket rate limiter with fractional refill and burst cap.",
        "files": {
            "limiter.py": (
                "class TokenBucket:\n"
                "    def __init__(self, rate_per_sec, burst, start_time=0.0):\n"
                "        self.rate = float(rate_per_sec)\n"
                "        self.burst = float(burst)\n"
                "        self.tokens = float(burst)\n"
                "        self.last_t = float(start_time)\n\n"
                "    def allow(self, now, cost=1.0):\n"
                "        # TODO: refill by max(0, now - last_t) * rate, cap at burst.\n"
                "        # If tokens >= cost, deduct cost and return True; else return False (do NOT deduct).\n"
                "        return True\n"
            ),
        },
        "target_file": "limiter.py",
        "instruction": (
            "Fix `TokenBucket.allow(self, now, cost=1.0)` in `limiter.py`:\n"
            "- Refill `tokens = min(burst, tokens + max(0.0, now - last_t) * rate)` and update `last_t = max(last_t, now)`.\n"
            "- If `tokens + 1e-12 >= cost`, subtract `cost` (clamped `>= 0`) and return `True`, else return `False` without subtracting.\n"
            "Return the complete `limiter.py` inside a ```python ... ``` block."
        ),
        "test_code": (
            "from limiter import TokenBucket\n"
            "tb = TokenBucket(2.0, 3.0, 0.0)\n"
            "assert tb.allow(0.0, 2.0) is True\n"
            "assert tb.allow(0.0, 2.0) is False\n"
            "assert tb.allow(0.5, 2.0) is True\n"
            "assert tb.allow(0.5, 0.1) is False\n"
            "assert tb.allow(10.0, 3.0) is True\n"
            "assert tb.allow(10.0, 0.1) is False\n"
            "print('PASS')\n"
        ),
    },
]


def _make_repo_diff_tasks(count: int) -> List[BenchTask]:
    tasks: List[BenchTask] = []
    for i in range(count):
        tpl = _REPO_DIFF_TEMPLATES[i % len(_REPO_DIFF_TEMPLATES)]
        file_blocks = "\n\n".join(f"### File: `{fn}`\n```python\n{src}```" for fn, src in tpl["files"].items())
        prompt = f"You are editing a Python repository.\n\n{file_blocks}\n\nTask:\n{tpl['instruction']}"
        tasks.append(BenchTask(
            id=f"repo_{tpl['id']}_{i:02d}",
            category="coding",
            sub_category="repo_diff",
            source="sioq-bench/repo-diff",
            messages=[{"role": "user", "content": prompt}],
            expected={"type": "repo_patch", "files": tpl["files"], "target_file": tpl["target_file"], "test_code": tpl["test_code"]},
            max_tokens=4096,
        ))
    return tasks


# ---------------------------------------------------------------------------
# Built-in OOD Coding (LiveCodeBench fallback) Tasks
# ---------------------------------------------------------------------------

_BUILTIN_CODING: List[Dict[str, Any]] = [
    {
        "id": "code_subarray_sum_k",
        "prompt": "Write a Python function `solve(nums: list[int], k: int) -> int` that returns the total number of contiguous subarrays whose sum equals `k`. Must run in O(n) time.",
        "tests": "assert solve([1,1,1], 2) == 2\nassert solve([1,2,3], 3) == 2\nassert solve([1,-1,0], 0) == 3\nassert solve([0,0,0], 0) == 6\nassert solve([-1,-1,1], 0) == 1\n",
    },
    {
        "id": "code_min_window_sub",
        "prompt": "Write a Python function `solve(s: str, t: str) -> str` that returns the minimum window substring of `s` containing every character in `t` (with multiplicity), or `\"\"` if none exists.",
        "tests": "assert solve('ADOBECODEBANC', 'ABC') == 'BANC'\nassert solve('a', 'a') == 'a'\nassert solve('a', 'aa') == ''\nassert solve('aaflslflsldkalskaaa', 'aaa') == 'aaa'\n",
    },
    {
        "id": "code_k_largest_xor",
        "prompt": "Write a Python function `solve(matrix: list[list[int]], k: int) -> int` that computes the 2D prefix XOR `P[i][j]` of `matrix` and returns the k-th largest value (1-indexed).",
        "tests": "assert solve([[5,2],[1,6]], 1) == 7\nassert solve([[5,2],[1,6]], 2) == 5\nassert solve([[5,2],[1,6]], 3) == 4\nassert solve([[5,2],[1,6]], 4) == 0\n",
    },
    {
        "id": "code_longest_inc_path",
        "prompt": "Write a Python function `solve(grid: list[list[int]]) -> int` returning the length of the longest strictly increasing 4-directional path in `grid`.",
        "tests": "assert solve([[9,9,4],[6,6,8],[2,1,1]]) == 4\nassert solve([[3,4,5],[3,2,6],[2,2,1]]) == 4\nassert solve([[1]]) == 1\n",
    },
    {
        "id": "code_eval_rpn_ext",
        "prompt": "Write a Python function `solve(tokens: list[str]) -> int` that evaluates Reverse Polish Notation supporting `+`, `-`, `*`, `/` (truncating toward zero) and `^` (non-negative integer exponentiation).",
        "tests": "assert solve(['2','1','+','3','*']) == 9\nassert solve(['4','13','5','/','+']) == 6\nassert solve(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\nassert solve(['2','3','^','1','+']) == 9\nassert solve(['-7','2','/']) == -3\n",
    },
    {
        "id": "code_meeting_rooms",
        "prompt": "Write a Python function `solve(intervals: list[list[int]]) -> int` returning the minimum number of conference rooms required for all `[start, end)` intervals (touching endpoints do NOT overlap).",
        "tests": "assert solve([[0,30],[5,10],[15,20]]) == 2\nassert solve([[7,10],[2,4]]) == 1\nassert solve([[1,5],[5,10],[10,15]]) == 1\nassert solve([]) == 0\nassert solve([[1,10],[2,9],[3,8],[4,7]]) == 4\n",
    },
    {
        "id": "code_edit_dist",
        "prompt": "Write a Python function `solve(a: str, b: str) -> int` returning the Levenshtein edit distance between `a` and `b` (insert, delete, replace each cost 1).",
        "tests": "assert solve('horse', 'ros') == 3\nassert solve('intention', 'execution') == 5\nassert solve('', 'abc') == 3\nassert solve('same', 'same') == 0\n",
    },
    {
        "id": "code_median_two_sorted",
        "prompt": "Write a Python function `solve(a: list[int], b: list[int]) -> float` returning the median of two sorted integer arrays in O(log(m+n)) time.",
        "tests": "assert solve([1,3], [2]) == 2.0\nassert solve([1,2], [3,4]) == 2.5\nassert solve([], [1]) == 1.0\nassert solve([0,0], [0,0]) == 0.0\n",
    },
    {
        "id": "code_word_break_count",
        "prompt": "Write a Python function `solve(s: str, words: list[str]) -> int` returning the number of distinct ways to segment `s` into a sequence of dictionary words from `words` (words may be reused).",
        "tests": "assert solve('catsanddog', ['cat','cats','and','sand','dog']) == 2\nassert solve('aaaa', ['a','aa']) == 5\nassert solve('xyz', ['a','b']) == 0\n",
    },
    {
        "id": "code_dijkstra_k_stops",
        "prompt": "Write a Python function `solve(n: int, flights: list[list[int]], src: int, dst: int, k: int) -> int` returning the cheapest price from `src` to `dst` with at most `k` intermediate stops, or `-1` if impossible.",
        "tests": "assert solve(4, [[0,1,100],[1,2,100],[2,0,100],[1,3,600],[2,3,200]], 0, 3, 1) == 700\nassert solve(3, [[0,1,100],[1,2,100],[0,2,500]], 0, 2, 1) == 200\nassert solve(3, [[0,1,100],[1,2,100],[0,2,500]], 0, 2, 0) == 500\nassert solve(3, [[0,1,100]], 0, 2, 1) == -1\n",
    },
    {
        "id": "code_trapping_rain",
        "prompt": "Write a Python function `solve(height: list[int]) -> int` returning how much rainwater can be trapped after raining.",
        "tests": "assert solve([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert solve([4,2,0,3,2,5]) == 9\nassert solve([]) == 0\n",
    },
    {
        "id": "code_max_rect_hist",
        "prompt": "Write a Python function `solve(heights: list[int]) -> int` returning the area of the largest rectangle in a histogram.",
        "tests": "assert solve([2,1,5,6,2,3]) == 10\nassert solve([2,4]) == 4\nassert solve([1,1,1,1]) == 4\nassert solve([]) == 0\n",
    },
]


# ---------------------------------------------------------------------------
# BFCL-Style Tool Calling (Single, Parallel, No-Call, Multi-Turn) & JSON Schema
# ---------------------------------------------------------------------------

_COMMON_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount from one ISO currency code to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_inventory",
            "description": "Look up warehouse stock level for a SKU.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "warehouse": {"type": "string", "enum": ["us-east", "us-west", "eu-central"]},
                },
                "required": ["sku", "warehouse"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Open a support/incident ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "priority": {"type": "string", "enum": ["P0", "P1", "P2", "P3"]},
                    "assignee": {"type": "string"},
                },
                "required": ["title", "priority"],
            },
        },
    },
]


def _make_tool_and_json_tasks(spec: Dict[str, int], seed: int) -> List[BenchTask]:
    rng = random.Random(seed + 77)
    tasks: List[BenchTask] = []

    # 1. Single tool call
    cities = [("Zurich", "celsius"), ("Seattle", "fahrenheit"), ("Tokyo", "celsius"), ("Denver", "fahrenheit"), ("Oslo", "celsius")]
    for i in range(spec.get("bfcl_single", 0)):
        if i % 2 == 0:
            city, unit = cities[(i // 2) % len(cities)]
            prompt = f"Check the current weather in {city} in {unit}."
            exp = {"type": "tool_calls", "expected_calls": [{"name": "get_weather", "args": {"city": city, "unit": unit}}]}
        else:
            amt = rng.choice([250, 420, 1250, 85, 990])
            fc, tc = rng.choice([("USD", "EUR"), ("EUR", "JPY"), ("GBP", "USD"), ("CHF", "EUR")])
            prompt = f"Convert {amt} {fc} to {tc} using the currency tool."
            exp = {"type": "tool_calls", "expected_calls": [{"name": "convert_currency", "args": {"amount": amt, "from_currency": fc, "to_currency": tc}}]}
        tasks.append(BenchTask(
            id=f"bfcl_single_{i:02d}", category="tool_json", sub_category="bfcl_single",
            source="sioq-bench/bfcl-style",
            messages=[{"role": "user", "content": prompt}],
            tools=_COMMON_TOOLS, expected=exp, max_tokens=1024,
        ))

    # 2. Parallel tool calls (2 simultaneous calls in one turn)
    for i in range(spec.get("bfcl_parallel", 0)):
        c1, c2 = rng.sample([("Berlin", "celsius"), ("Boston", "fahrenheit"), ("Madrid", "celsius"), ("Austin", "fahrenheit")], 2)
        prompt = f"In parallel, fetch the weather for {c1[0]} (in {c1[1]}) AND {c2[0]} (in {c2[1]})."
        exp = {
            "type": "tool_calls",
            "unordered": True,
            "expected_calls": [
                {"name": "get_weather", "args": {"city": c1[0], "unit": c1[1]}},
                {"name": "get_weather", "args": {"city": c2[0], "unit": c2[1]}},
            ],
        }
        tasks.append(BenchTask(
            id=f"bfcl_parallel_{i:02d}", category="tool_json", sub_category="bfcl_parallel",
            source="sioq-bench/bfcl-style",
            messages=[{"role": "user", "content": prompt}],
            tools=_COMMON_TOOLS, expected=exp, max_tokens=1024,
        ))

    # 3. Irrelevance / No-call (must NOT invoke any tool)
    nocall_prompts = [
        "Explain the difference between a mutex and a semaphore in two sentences.",
        "What is the capital of Portugal?",
        "Why does floating-point 0.1 + 0.2 not equal exactly 0.3 in IEEE-754?",
        "Summarize what HTTP status code 429 means.",
    ]
    for i in range(spec.get("bfcl_nocall", 0)):
        prompt = nocall_prompts[i % len(nocall_prompts)]
        tasks.append(BenchTask(
            id=f"bfcl_nocall_{i:02d}", category="tool_json", sub_category="bfcl_nocall",
            source="sioq-bench/bfcl-style",
            messages=[{"role": "user", "content": prompt}],
            tools=_COMMON_TOOLS,
            expected={"type": "no_tool_call"},
            max_tokens=1024,
        ))

    # 4. Multi-turn stateful tool chain (Turn 1: query_inventory -> harness injects stock=0 -> Turn 2: create_ticket P1!)
    skus = ["GPU-B200-01", "NVME-8TB-04", "PSU-1600W-09", "NIC-400G-02", "RAM-128G-07"]
    whs = ["us-east", "us-west", "eu-central"]
    for i in range(spec.get("bfcl_multiturn", 0)):
        sku = skus[i % len(skus)]
        wh = whs[i % len(whs)]
        prompt = (
            f"Check the stock of SKU `{sku}` in warehouse `{wh}`. "
            f"If the stock is below 5 units, immediately open a `P1` ticket titled `Restock {sku}`."
        )
        tasks.append(BenchTask(
            id=f"bfcl_multiturn_{i:02d}", category="tool_json", sub_category="bfcl_multiturn",
            source="sioq-bench/bfcl-multiturn",
            messages=[{"role": "user", "content": prompt}],
            tools=_COMMON_TOOLS,
            expected={
                "type": "tool_multiturn",
                "turn1_call": {"name": "query_inventory", "args": {"sku": sku, "warehouse": wh}},
                "turn1_mock_result": json.dumps({"sku": sku, "warehouse": wh, "stock": 2}),
                "turn2_call": {"name": "create_ticket", "args": {"title": f"Restock {sku}", "priority": "P1"}},
            },
            max_tokens=1536,
        ))

    # 5. Strict JSON Schema extraction / generation
    json_cases = [
        (
            "Extract the deployment spec as ONLY valid JSON (no markdown, no prose) matching keys: "
            "`service` (string), `replicas` (integer), `ports` (array of integers), `tls` (boolean), `region` (one of `us-east`, `eu-west`, `ap-south`).\n"
            "Text: Deploy the billing-api service in eu-west with 4 replicas listening on ports 443 and 8443 with TLS enabled.",
            {"required": {"service": "str", "replicas": "int", "ports": "list[int]", "tls": "bool", "region": "str"},
             "exact": {"service": "billing-api", "replicas": 4, "ports": [443, 8443], "tls": True, "region": "eu-west"}},
        ),
        (
            "Output ONLY valid JSON (no markdown fences) with keys `nodes` (list of objects each with `name`: str and `ram_gb`: int) and `total_ram_gb` (int).\n"
            "Cluster: m5u512 has 512 GB RAM, m5u256 has 256 GB RAM, spark1 has 128 GB RAM.",
            {"required": {"nodes": "list[dict]", "total_ram_gb": "int"},
             "exact": {"total_ram_gb": 896}, "list_len": {"nodes": 3}},
        ),
        (
            "Output ONLY valid JSON (no markdown) with keys `invoice_id` (str), `currency` (str), `items` (list of objects with `sku`: str, `qty`: int, `unit_price`: float), and `subtotal` (float).\n"
            "Invoice INV-9042 in USD: 2x CABLE-200G at 149.50 each, 1x TRANSCEIVER-400G at 320.00.",
            {"required": {"invoice_id": "str", "currency": "str", "items": "list[dict]", "subtotal": "float"},
             "exact": {"invoice_id": "INV-9042", "currency": "USD", "subtotal": 619.0}, "list_len": {"items": 2}},
        ),
        (
            "Output ONLY valid JSON (no markdown) with keys `alert` (bool), `severity` (str: low|medium|high|critical), `metrics` (object with `p99_ms`: float, `error_rate`: float), `tags` (list of strings).\n"
            "Trigger a high severity alert when p99 latency hits 412.5 ms and error rate is 0.035; tags: inference, metal, nax.",
            {"required": {"alert": "bool", "severity": "str", "metrics": "dict", "tags": "list[str]"},
             "exact": {"alert": True, "severity": "high"}, "list_len": {"tags": 3}},
        ),
    ]
    for i in range(spec.get("json_schema", 0)):
        p_txt, chk = json_cases[i % len(json_cases)]
        tasks.append(BenchTask(
            id=f"json_schema_{i:02d}", category="tool_json", sub_category="json_schema",
            source="sioq-bench/json-schema",
            messages=[{"role": "user", "content": p_txt}],
            expected={"type": "json_schema", **chk},
            max_tokens=1024,
        ))

    return tasks


# ---------------------------------------------------------------------------
# Built-in Fallbacks for Math / GPQA / IFEval (used only if HF cache missing)
# ---------------------------------------------------------------------------

_BUILTIN_MATH: List[Tuple[str, str]] = [
    ("Find the number of positive integers $n \\le 100$ that are divisible by 3 or 5 but not both. Put your final answer in \\boxed{}.", "41"),
    ("If $x + \\frac{1}{x} = 5$, compute $x^3 + \\frac{1}{x^3}$. Put your final answer in \\boxed{}.", "110"),
    ("What is the remainder when $2^{100}$ is divided by $7$? Put your final answer in \\boxed{}.", "2"),
    ("A right triangle has legs of length 9 and 12. What is the radius of its inscribed circle? Put your final answer in \\boxed{}.", "3"),
    ("How many distinct permutations of the letters of the word `STATISTICS` exist? Put your final answer in \\boxed{}.", "50400"),
    ("Solve for real $x$: $\\log_2(x - 1) + \\log_2(x + 1) = 3$. Put your final answer in \\boxed{}.", "3"),
    ("Compute the sum of the infinite geometric series $\\sum_{k=0}^{\\infty} \\frac{3}{4^k}$. Put your final answer in \\boxed{}.", "4"),
    ("Find the sum of all positive divisors of 72. Put your final answer in \\boxed{}.", "195"),
    ("In how many ways can 6 distinct books be placed on 2 distinct shelves if each shelf must have at least 1 book? Put your final answer in \\boxed{}.", "62"),
    ("What is the coefficient of $x^3$ in the expansion of $(2x - 1)^5$? Put your final answer in \\boxed{}.", "80"),
]

_BUILTIN_GPQA: List[Tuple[str, str]] = [
    ("Which quantum mechanical effect directly explains why white dwarf stars do not collapse under gravity below the Chandrasekhar limit?\n(A) Thermal radiation pressure\n(B) Electron degeneracy pressure from the Pauli exclusion principle\n(C) Strong nuclear force repulsion\n(D) Neutron capture equilibrium\nAnswer with ONLY the letter in parentheses, e.g. (B).", "B"),
    ("In eukaryotic cells, which complex is primarily responsible for adding a 5' 7-methylguanosine cap to nascent pre-mRNA?\n(A) Spliceosome\n(B) Capping enzyme recruited to the phosphorylated CTD of RNA Polymerase II\n(C) Poly(A) polymerase\n(D) Ribosomal peptidyl transferase\nAnswer with ONLY the letter in parentheses.", "B"),
    ("For an ideal monatomic gas undergoing a reversible adiabatic expansion to twice its initial volume, by what factor does its absolute temperature change?\n(A) 2^(-2/3)\n(B) 2^(-1/3)\n(C) 2^(-5/3)\n(D) 1/2\nAnswer with ONLY the letter in parentheses.", "A"),
    ("Which reagent selectively reduces an ester to an aldehyde at -78 C without over-reducing it to a primary alcohol?\n(A) LiAlH4 in refluxing THF\n(B) NaBH4 in methanol\n(C) DIBAL-H (1 equiv) in toluene at -78 C\n(D) H2 / Pd-C\nAnswer with ONLY the letter in parentheses.", "C"),
    ("In special relativity, a muon with proper lifetime 2.2 us moves at v = 0.995c (gamma approx 10). Roughly how far does it travel in the lab frame before decaying on average?\n(A) 660 m\n(B) 6.6 km\n(C) 66 km\n(D) 220 m\nAnswer with ONLY the letter in parentheses.", "B"),
    ("Which property distinguishes a Type-II superconductor from a Type-I superconductor in an external magnetic field?\n(A) Zero resistance only below 1 K\n(B) Formation of a mixed Abrikosov vortex state between Hc1 and Hc2\n(C) Absence of Cooper pairs\n(D) Complete absence of the Meissner effect at all fields\nAnswer with ONLY the letter in parentheses.", "B"),
]

_BUILTIN_IFEVAL: List[Dict[str, Any]] = [
    {"prompt": "Write a short note about ocean tides in EXACTLY 3 bullet points (starting each line with `* `). Do not use the word `moon` anywhere.", "checks": [{"id": "bullet_count", "n": 3}, {"id": "forbidden_words", "words": ["moon"]}]},
    {"prompt": "Explain photosynthesis in ALL LOWERCASE letters (no uppercase characters at all) using at least 40 words.", "checks": [{"id": "all_lowercase"}, {"id": "min_words", "n": 40}]},
    {"prompt": "Write a haiku-style summary of cloud computing in ALL UPPERCASE letters. Include the word `SERVER` at least twice.", "checks": [{"id": "all_uppercase"}, {"id": "keyword_freq", "word": "server", "min": 2}]},
    {"prompt": "Describe how a bicycle works in exactly 2 paragraphs separated by a blank line. Do not use any commas (`,`).", "checks": [{"id": "paragraph_count", "n": 2}, {"id": "no_commas"}]},
    {"prompt": "Give a concise tip for debugging race conditions. Wrap your title in double angle brackets like `<<Title>>`, use at most 60 words total, and end with a postscript line starting with `P.S.`.", "checks": [{"id": "has_title_brackets"}, {"id": "max_words", "n": 60}, {"id": "has_postscript"}]},
    {"prompt": "Output ONLY a valid JSON object with keys `planet` and `moons` describing Mars. Do not include any markdown fences or extra text.", "checks": [{"id": "valid_json_only"}]},
    {"prompt": "Write a 3-sentence explanation of why airplanes fly. Include the exact phrase `pressure difference` and do not use the words `magic` or `luck`.", "checks": [{"id": "exact_phrase", "phrase": "pressure difference"}, {"id": "forbidden_words", "words": ["magic", "luck"]}, {"id": "max_words", "n": 90}]},
    {"prompt": "List EXACTLY 4 advantages of unit testing using bullet points starting with `- `. Include the word `regression` at least once.", "checks": [{"id": "bullet_count", "n": 4}, {"id": "keyword_freq", "word": "regression", "min": 1}]},
    {"prompt": "Write a brief welcome message for a developer conference. Start your response with the exact phrase `Welcome engineers,` and include at least 2 words wrapped in asterisks like `*fast*`.", "checks": [{"id": "starts_with", "prefix": "Welcome engineers,"}, {"id": "highlighted_sections", "min": 2}]},
    {"prompt": "Explain binary search in at least 35 words and at most 75 words, without using the letter `z` or the word `sorted`.", "checks": [{"id": "min_words", "n": 35}, {"id": "max_words", "n": 75}, {"id": "forbidden_words", "words": ["sorted"]}]},
    {"prompt": "Summarize why sleep matters for memory in exactly 3 paragraphs separated by blank lines. End the final line with the exact phrase `Rest well.`.", "checks": [{"id": "paragraph_count", "n": 3}, {"id": "ends_with", "suffix": "Rest well."}]},
    {"prompt": "Provide EXACTLY 5 short tips for SQL query performance as `* ` bullets, using no exclamation marks (`!`).", "checks": [{"id": "bullet_count", "n": 5}, {"id": "forbidden_chars", "chars": ["!"]}]},
]


# ---------------------------------------------------------------------------
# Unified Task Loader
# ---------------------------------------------------------------------------

def load_tasks(
    profile: str = "lite",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    max_context: int = 131072,
    seed: int = DEFAULT_SEED,
    categories: Optional[List[str]] = None,
) -> Tuple[List[BenchTask], Dict[str, Any]]:
    """Build deterministic task list for profile ('lite' or 'full') + dataset provenance metadata."""
    if profile not in PROFILE_SPEC:
        raise ValueError(f"Unknown profile {profile!r}; expected 'lite' or 'full'")
    spec = dict(PROFILE_SPEC[profile])
    rng = random.Random(seed)
    tasks: List[BenchTask] = []
    sources_used: Dict[str, str] = {}

    want_cats = set(categories) if categories else {"coding", "tool_json", "reasoning", "long_context", "ifeval"}

    # 1. Coding: LiveCodeBench + Repo-Diff
    if "coding" in want_cats:
        n_lcb = spec["livecodebench"]
        cached_lcb = _load_cached_jsonl(cache_dir, "livecodebench")
        if cached_lcb and n_lcb > 0:
            rng.shuffle(cached_lcb)
            picked = 0
            for r in cached_lcb:
                if picked >= n_lcb:
                    break
                q = r.get("question_content") or r.get("prompt")
                pub = r.get("public_test_cases")
                if not q or not pub:
                    continue
                try:
                    tcases = json.loads(pub) if isinstance(pub, str) else pub
                except Exception:
                    continue
                if not isinstance(tcases, list) or not tcases:
                    continue
                starter = r.get("starter_code") or ""
                if starter.strip():
                    prompt = f"{q}\n\nStarter code:\n```python\n{starter}\n```\nProvide a complete Python solution in a ```python ... ``` block."
                    exp_type = "lcb_functional" if tcases[0].get("testtype") == "functional" else "lcb_stdin"
                else:
                    prompt = f"{q}\n\nWrite a complete standalone Python 3 program reading from stdin and writing to stdout, inside a ```python ... ``` block."
                    exp_type = "lcb_stdin"
                tasks.append(BenchTask(
                    id=f"lcb_{r.get('question_id', picked)}",
                    category="coding",
                    sub_category="livecodebench",
                    source="livecodebench/code_generation_lite",
                    messages=[{"role": "user", "content": prompt}],
                    expected={"type": exp_type, "tests": tcases[:6], "starter": starter},
                    max_tokens=4096 if profile == "lite" else 6144,
                ))
                picked += 1
            sources_used["livecodebench"] = f"HF livecodebench ({picked} items)"
        else:
            for i in range(n_lcb):
                it = _BUILTIN_CODING[i % len(_BUILTIN_CODING)]
                tasks.append(BenchTask(
                    id=f"{it['id']}_{i:02d}",
                    category="coding",
                    sub_category="livecodebench",
                    source="sioq-bench/builtin-coding",
                    messages=[{"role": "user", "content": it["prompt"] + "\nReturn ONLY the Python function inside a ```python ... ``` block."}],
                    expected={"type": "python_assert", "tests": it["tests"]},
                    max_tokens=4096,
                ))
            sources_used["livecodebench"] = f"builtin-coding ({n_lcb} items)"

        repo_tasks = _make_repo_diff_tasks(spec["repo_diff"])
        tasks.extend(repo_tasks)
        sources_used["repo_diff"] = f"sioq-bench/repo-diff ({len(repo_tasks)} items)"

    # 2. Agentic Tool Calling & Strict JSON Schema
    if "tool_json" in want_cats:
        tj = _make_tool_and_json_tasks(spec, seed)
        tasks.extend(tj)
        sources_used["tool_json"] = f"sioq-bench/bfcl+json ({len(tj)} items)"

    # 3. Reasoning: MATH-500 + AIME + GPQA Diamond
    if "reasoning" in want_cats:
        max_tok_r = 4096 if profile == "lite" else 8192
        # MATH-500
        n_m = spec["math500"]
        cached_m = _load_cached_jsonl(cache_dir, "math500")
        if cached_m and n_m > 0:
            sample = rng.sample(cached_m, min(n_m, len(cached_m)))
            for i, r in enumerate(sample):
                tasks.append(BenchTask(
                    id=f"math500_{r.get('unique_id', i)}",
                    category="reasoning",
                    sub_category="math500",
                    source="HuggingFaceH4/MATH-500",
                    messages=[{"role": "user", "content": f"{r['problem']}\n\nPut your final answer inside \\boxed{{}}."}],
                    expected={"type": "math_boxed", "answer": str(r["answer"])},
                    max_tokens=max_tok_r,
                ))
            sources_used["math500"] = f"HuggingFaceH4/MATH-500 ({len(sample)} items)"
        else:
            for i in range(n_m):
                q, a = _BUILTIN_MATH[i % len(_BUILTIN_MATH)]
                tasks.append(BenchTask(
                    id=f"math_builtin_{i:02d}", category="reasoning", sub_category="math500",
                    source="sioq-bench/builtin-math",
                    messages=[{"role": "user", "content": q}],
                    expected={"type": "math_boxed", "answer": a},
                    max_tokens=max_tok_r,
                ))
            sources_used["math500"] = f"builtin-math ({n_m} items)"

        # AIME
        n_a = spec["aime"]
        cached_a = _load_cached_jsonl(cache_dir, "aime")
        if cached_a and n_a > 0:
            sample = rng.sample(cached_a, min(n_a, len(cached_a)))
            for i, r in enumerate(sample):
                q = r.get("problem") or r.get("Problem")
                a = str(r.get("answer") or r.get("Answer"))
                tasks.append(BenchTask(
                    id=f"aime_{r.get('id', i)}", category="reasoning", sub_category="aime",
                    source="HuggingFaceH4/aime_2024",
                    messages=[{"role": "user", "content": f"{q}\n\nThe final answer is an integer. Put it inside \\boxed{{}}."}],
                    expected={"type": "math_boxed", "answer": a},
                    max_tokens=max_tok_r,
                ))
            sources_used["aime"] = f"HF AIME ({len(sample)} items)"

        # GPQA Diamond
        n_g = spec["gpqa"]
        cached_g = _load_cached_jsonl(cache_dir, "gpqa")
        if cached_g and n_g > 0:
            sample = rng.sample(cached_g, min(n_g, len(cached_g)))
            for i, r in enumerate(sample):
                if "Question" in r and "Correct Answer" in r:
                    opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
                    order = [0, 1, 2, 3]
                    rng.shuffle(order)
                    ans_letter = "ABCD"[order.index(0)]
                    q_txt = r["Question"] + "\n" + "\n".join(f"({chr(65+j)}) {opts[o]}" for j, o in enumerate(order))
                else:
                    q_txt = str(r.get("question") or r.get("prompt") or "")
                    ans_letter = str(r.get("answer") or "A").strip().strip("()")[0].upper()
                tasks.append(BenchTask(
                    id=f"gpqa_{i:02d}", category="reasoning", sub_category="gpqa",
                    source="HF GPQA-Diamond",
                    messages=[{"role": "user", "content": q_txt + "\n\nAnswer with ONLY the letter in parentheses, e.g. (A)."}],
                    expected={"type": "mcq_letter", "answer": ans_letter},
                    max_tokens=max_tok_r,
                ))
            sources_used["gpqa"] = f"HF GPQA-Diamond ({len(sample)} items)"
        else:
            for i in range(n_g):
                q, a = _BUILTIN_GPQA[i % len(_BUILTIN_GPQA)]
                tasks.append(BenchTask(
                    id=f"gpqa_builtin_{i:02d}", category="reasoning", sub_category="gpqa",
                    source="sioq-bench/builtin-gpqa",
                    messages=[{"role": "user", "content": q}],
                    expected={"type": "mcq_letter", "answer": a},
                    max_tokens=max_tok_r,
                ))
            sources_used["gpqa"] = f"builtin-gpqa ({n_g} items)"

    # 4. Real Long Context: RULER (auto-clamped to max_context) + LongBench v2
    if "long_context" in want_cats:
        for tok_len, key in ((8192, "ruler_8k"), (32768, "ruler_32k"), (65536, "ruler_64k"), (122880, "ruler_128k")):
            cnt = spec.get(key, 0)
            if cnt <= 0:
                continue
            if tok_len + 1024 > max_context:
                sources_used[key] = f"skipped (> max_context {max_context})"
                continue
            rt = _make_ruler_tasks(tok_len, cnt, seed)
            tasks.extend(rt)
            sources_used[key] = f"sioq-bench/ruler ({len(rt)} items @ {tok_len//1024}K)"

        n_lb = spec.get("longbench_v2", 0)
        cached_lb = _load_cached_jsonl(cache_dir, "longbench_v2")
        if cached_lb and n_lb > 0:
            eligible = [r for r in cached_lb if len(str(r.get("context", ""))) // 4 + 1024 <= max_context]
            sample = rng.sample(eligible, min(n_lb, len(eligible)))
            for i, r in enumerate(sample):
                ctx = str(r.get("context", ""))
                q = (
                    f"{ctx}\n\nQuestion: {r.get('question', '')}\n"
                    f"(A) {r.get('choice_A', '')}\n(B) {r.get('choice_B', '')}\n"
                    f"(C) {r.get('choice_C', '')}\n(D) {r.get('choice_D', '')}\n"
                    "Answer with ONLY the letter in parentheses, e.g. (B)."
                )
                ans = str(r.get("answer", "A")).strip().strip("()")[0].upper()
                tasks.append(BenchTask(
                    id=f"longbenchv2_{r.get('_id', i)}", category="long_context", sub_category="longbench_v2",
                    source="THUDM/LongBench-v2",
                    messages=[{"role": "user", "content": q}],
                    expected={"type": "mcq_letter", "answer": ans},
                    max_tokens=1024,
                    approx_prompt_tokens=len(ctx) // 4,
                ))
            sources_used["longbench_v2"] = f"THUDM/LongBench-v2 ({len(sample)} items)"

    # 5. Instruction Following (IFEval)
    if "ifeval" in want_cats:
        n_if = spec["ifeval"]
        cached_if = _load_cached_jsonl(cache_dir, "ifeval")
        if cached_if and n_if > 0:
            sample = rng.sample(cached_if, min(n_if, len(cached_if)))
            for i, r in enumerate(sample):
                tasks.append(BenchTask(
                    id=f"ifeval_{r.get('key', i)}",
                    category="ifeval",
                    sub_category="ifeval",
                    source="google/IFEval",
                    messages=[{"role": "user", "content": r["prompt"]}],
                    expected={
                        "type": "ifeval_hf",
                        "instruction_id_list": r.get("instruction_id_list", []),
                        "kwargs": r.get("kwargs", []),
                    },
                    max_tokens=2048,
                ))
            sources_used["ifeval"] = f"google/IFEval ({len(sample)} items)"
        else:
            for i in range(n_if):
                it = _BUILTIN_IFEVAL[i % len(_BUILTIN_IFEVAL)]
                tasks.append(BenchTask(
                    id=f"ifeval_builtin_{i:02d}",
                    category="ifeval",
                    sub_category="ifeval",
                    source="sioq-bench/builtin-ifeval",
                    messages=[{"role": "user", "content": it["prompt"]}],
                    expected={"type": "ifeval_builtin", "checks": it["checks"]},
                    max_tokens=1536,
                ))
            sources_used["ifeval"] = f"builtin-ifeval ({n_if} items)"

    # Deterministic manifest hash over task IDs
    task_hash = hashlib.sha256("\n".join(t.id for t in tasks).encode("utf-8")).hexdigest()[:16]
    meta = {"profile": profile, "seed": seed, "total_tasks": len(tasks), "task_list_sha256": task_hash, "sources": sources_used}
    return tasks, meta
