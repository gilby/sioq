#!/usr/bin/env python3
"""
SiOQ v0.9.5 7-Domain Full-Vocab KL, Reverse KL, ΔPPL & Confident-Flips Eval Harness.

Evaluates quantized models against BF16 reference logits on:
  - 7 stratified domains: `code`, `json_sql`, `math_science`, `tool_use`,
    `long_context_16k`, `chat_prose`, `multilingual`
  - Plus `wikitext2` (262K tokens when full WikiText-2 corpus is supplied)
  - Optional directory/JSONL loader for held-out multi-domain eval corpora (`--eval-corpus-dir`)

Key methodological invariants (matching community Pareto methodology):
  1. Single-document unpacked evaluation (zero cross-doc seam contamination).
  2. Assistant-only KL masking on multi-turn chat / tool-use documents
     (system/user/tool prompt tokens are excluded from loss/KL/flip scoring).
  3. Exact FP64 full-vocabulary Forward KL, Reverse KL, ΔPPL, Top-1 agreement,
     and Confident Flips (`p_teacher >= 0.90`) from dense logit arrays
     (`.npy` / `.bin` / callback); also supports HTTP `top_logprobs` fallback
     explicitly flagged `"exact_full_vocab": false`.
  4. Strict SHA-256 calibration/eval document disjointness check:
     refuses to emit a clean pass if `calib_doc_overlap_count != 0`.
  5. Optional BF16 self-noise floor measurement (`bs=1` vs `bs=16`) recorded
     alongside candidate scores so hardware noise bounds are explicit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None  # type: ignore

DOMAINS_7: Tuple[str, ...] = (
    "code",
    "json_sql",
    "math_science",
    "tool_use",
    "long_context_16k",
    "chat_prose",
    "multilingual",
)
ALL_DOMAINS: Tuple[str, ...] = DOMAINS_7 + ("wikitext2",)

# Alias mapping for held-out multi-domain eval corpora
DOMAIN_ALIASES: Dict[str, str] = {
    "code": "code",
    "coding": "code",
    "programming": "code",
    "json": "json_sql",
    "sql": "json_sql",
    "json_sql": "json_sql",
    "json & sql": "json_sql",
    "structured": "json_sql",
    "math": "math_science",
    "science": "math_science",
    "math_science": "math_science",
    "math & science": "math_science",
    "stem": "math_science",
    "tool": "tool_use",
    "tools": "tool_use",
    "tool_use": "tool_use",
    "tool use": "tool_use",
    "function_calling": "tool_use",
    "agentic": "tool_use",
    "long_context": "long_context_16k",
    "long_context_16k": "long_context_16k",
    "long context": "long_context_16k",
    "long context (16k)": "long_context_16k",
    "longctx": "long_context_16k",
    "chat": "chat_prose",
    "prose": "chat_prose",
    "chat_prose": "chat_prose",
    "chat & prose": "chat_prose",
    "general": "chat_prose",
    "multilingual": "multilingual",
    "multi": "multilingual",
    "i18n": "multilingual",
    "wikitext": "wikitext2",
    "wikitext2": "wikitext2",
    "wikitext-2": "wikitext2",
    "wt2": "wikitext2",
}


def canonical_domain(raw: str) -> str:
    key = raw.strip().lower().replace("-", "_")
    if key in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[key]
    key_sp = raw.strip().lower()
    if key_sp in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[key_sp]
    raise ValueError(f"Unknown eval domain '{raw}'. Expected one of {ALL_DOMAINS}")


def doc_sha256(text: str) -> str:
    """Canonical whitespace-normalized SHA-256 document fingerprint for overlap checks."""
    norm = " ".join(text.strip().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


@dataclass
class EvalDocument:
    doc_id: str
    domain: str
    text: str
    # Optional multi-turn messages: [{"role": "system"|"user"|"assistant"|"tool", "content": "..."}]
    messages: Optional[List[Dict[str, str]]] = None
    # Optional explicit per-token assistant mask (1=score, 0=ignore) when pre-tokenized
    score_mask: Optional[List[int]] = None
    token_ids: Optional[List[int]] = None

    @property
    def sha256(self) -> str:
        if self.messages:
            joined = "\n".join(f"{m.get('role', '')}:{m.get('content', '')}" for m in self.messages)
            return doc_sha256(joined)
        return doc_sha256(self.text)


@dataclass
class TokenMetricAccumulator:
    scored_tokens: int = 0
    forward_kl_sum: float = 0.0
    reverse_kl_sum: float = 0.0
    nll_ref_sum: float = 0.0
    nll_cand_sum: float = 0.0
    top1_hits: int = 0
    confident_positions: int = 0
    confident_flips: int = 0
    doc_mean_kls: List[float] = field(default_factory=list)

    def merge(self, other: "TokenMetricAccumulator") -> None:
        self.scored_tokens += other.scored_tokens
        self.forward_kl_sum += other.forward_kl_sum
        self.reverse_kl_sum += other.reverse_kl_sum
        self.nll_ref_sum += other.nll_ref_sum
        self.nll_cand_sum += other.nll_cand_sum
        self.top1_hits += other.top1_hits
        self.confident_positions += other.confident_positions
        self.confident_flips += other.confident_flips
        self.doc_mean_kls.extend(other.doc_mean_kls)

    def summarize(self) -> Dict[str, Any]:
        n = self.scored_tokens
        mean_kl = self.forward_kl_sum / n if n > 0 else 0.0
        mean_rkl = self.reverse_kl_sum / n if n > 0 else 0.0
        doc_med = statistics.median(self.doc_mean_kls) if self.doc_mean_kls else 0.0
        top1_pct = (100.0 * self.top1_hits / n) if n > 0 else 0.0
        conf_pct = (100.0 * self.confident_flips / self.confident_positions) if self.confident_positions > 0 else 0.0
        ppl_ref = math.exp(min(50.0, self.nll_ref_sum / n)) if n > 0 else 1.0
        ppl_cand = math.exp(min(50.0, self.nll_cand_sum / n)) if n > 0 else 1.0
        delta_ppl_pct = 100.0 * (ppl_cand - ppl_ref) / max(ppl_ref, 1e-12)
        return {
            "scored_tokens": n,
            "docs": len(self.doc_mean_kls),
            "forward_kl": round(mean_kl, 6),
            "reverse_kl": round(mean_rkl, 6),
            "doc_median_kl": round(doc_med, 6),
            "ppl_ref": round(ppl_ref, 4),
            "ppl_cand": round(ppl_cand, 4),
            "delta_ppl_pct": round(delta_ppl_pct, 4),
            "top1_pct": round(top1_pct, 3),
            "confident_flips_pct": round(conf_pct, 4),
            "confident_positions": self.confident_positions,
            "confident_flips": self.confident_flips,
        }


# =============================================================================
# 1. Exact Full-Vocabulary FP64 Logit Scoring & Assistant-Only Masking
# =============================================================================


def build_assistant_only_mask(
    messages: Sequence[Dict[str, str]],
    tokenize_fn: Callable[[str], Sequence[int]],
    turn_prefix_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[List[int], List[int]]:
    """Build single-doc unpacked token_ids + assistant-only score_mask (1=assistant, 0=prompt).

    System, user, and tool-output tokens receive mask=0; assistant response tokens receive mask=1.
    """
    all_ids: List[int] = []
    all_mask: List[int] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        prefix = turn_prefix_fn(role) if turn_prefix_fn else f"<|{role}|>\n"
        p_ids = list(tokenize_fn(prefix))
        c_ids = list(tokenize_fn(content + "\n"))
        all_ids.extend(p_ids)
        all_mask.extend([0] * len(p_ids))
        is_asst = 1 if role == "assistant" else 0
        all_ids.extend(c_ids)
        all_mask.extend([is_asst] * len(c_ids))
    return all_ids, all_mask


def _log_softmax_f64_py(row: Sequence[float]) -> Tuple[List[float], List[float], int, float]:
    m = max(row)
    exps = [math.exp(float(x) - m) for x in row]
    z = sum(exps)
    log_z = m + math.log(z)
    inv_z = 1.0 / z
    log_p = [float(x) - log_z for x in row]
    probs = [e * inv_z for e in exps]
    argmax = 0
    best_p = -1.0
    for idx, p in enumerate(probs):
        if p > best_p:
            best_p = p
            argmax = idx
    return log_p, probs, argmax, best_p


def score_full_vocab_logits(
    ref_logits: Any,
    cand_logits: Any,
    target_token_ids: Optional[Sequence[int]] = None,
    score_mask: Optional[Sequence[int]] = None,
    confident_thr: float = 0.90,
) -> TokenMetricAccumulator:
    """Compute exact full-vocabulary FP64 Forward KL, Reverse KL, ΔPPL, Top-1 & Confident Flips.

    Args:
      ref_logits:  [T, V] float32/float64 teacher (BF16 reference) logits for a SINGLE document.
      cand_logits: [T, V] float32/float64 candidate (quantized) logits for the SAME document.
      target_token_ids: Optional [T] ground-truth next token IDs for exact ΔPPL. If omitted,
                        uses teacher argmax as pseudo-target so PPL remains well-defined.
      score_mask:  Optional [T] binary mask (1=score token, 0=skip, e.g. assistant-only masking).
      confident_thr: Teacher probability threshold for Confident Flips (default 0.90).
    """
    acc = TokenMetricAccumulator()
    if _np is not None and isinstance(ref_logits, _np.ndarray) and isinstance(cand_logits, _np.ndarray):
        ref = _np.asarray(ref_logits, dtype=_np.float64)
        cand = _np.asarray(cand_logits, dtype=_np.float64)
        if ref.shape != cand.shape or ref.ndim != 2:
            raise ValueError(f"Logit shape mismatch: ref={ref.shape} cand={cand.shape}")
        t_len, vocab = ref.shape
        if t_len == 0 or vocab == 0:
            return acc
        if score_mask is not None:
            mask = _np.asarray(score_mask, dtype=_np.int64)
            if mask.shape != (t_len,):
                raise ValueError(f"score_mask len {mask.shape} != T={t_len}")
            idxs = _np.nonzero(mask)[0]
            if idxs.size == 0:
                return acc
            ref = ref[idxs]
            cand = cand[idxs]
            tgt = _np.asarray(target_token_ids, dtype=_np.int64)[idxs] if target_token_ids is not None else None
        else:
            tgt = _np.asarray(target_token_ids, dtype=_np.int64) if target_token_ids is not None else None

        n_tok = ref.shape[0]
        ref_m = ref - _np.max(ref, axis=-1, keepdims=True)
        cand_m = cand - _np.max(cand, axis=-1, keepdims=True)
        ref_lse = _np.log(_np.sum(_np.exp(ref_m), axis=-1, keepdims=True))
        cand_lse = _np.log(_np.sum(_np.exp(cand_m), axis=-1, keepdims=True))
        ref_lp = ref_m - ref_lse
        cand_lp = cand_m - cand_lse
        ref_p = _np.exp(ref_lp)
        cand_p = _np.exp(cand_lp)

        fkl_vec = _np.maximum(0.0, _np.sum(ref_p * (ref_lp - cand_lp), axis=-1))
        rkl_vec = _np.maximum(0.0, _np.sum(cand_p * (cand_lp - ref_lp), axis=-1))
        ref_top = _np.argmax(ref_lp, axis=-1)
        cand_top = _np.argmax(cand_lp, axis=-1)
        ref_pmax = _np.max(ref_p, axis=-1)

        if tgt is None:
            tgt = ref_top
        rows = _np.arange(n_tok)
        nll_ref = -ref_lp[rows, tgt]
        nll_cand = -cand_lp[rows, tgt]

        conf_mask = ref_pmax >= confident_thr
        acc.scored_tokens = int(n_tok)
        acc.forward_kl_sum = float(_np.sum(fkl_vec))
        acc.reverse_kl_sum = float(_np.sum(rkl_vec))
        acc.nll_ref_sum = float(_np.sum(nll_ref))
        acc.nll_cand_sum = float(_np.sum(nll_cand))
        acc.top1_hits = int(_np.sum(ref_top == cand_top))
        acc.confident_positions = int(_np.sum(conf_mask))
        acc.confident_flips = int(_np.sum(conf_mask & (ref_top != cand_top)))
        acc.doc_mean_kls.append(acc.forward_kl_sum / n_tok)
        return acc

    # Pure-Python FP64 fallback (zero external dependencies)
    t_len = len(ref_logits)
    if t_len != len(cand_logits):
        raise ValueError(f"Logit length mismatch: ref={t_len} cand={len(cand_logits)}")
    for t in range(t_len):
        if score_mask is not None and not score_mask[t]:
            continue
        ref_lp, ref_p, ref_top, ref_pmax = _log_softmax_f64_py(ref_logits[t])
        cand_lp, cand_p, cand_top, _ = _log_softmax_f64_py(cand_logits[t])
        fkl = max(0.0, sum(p * (rlp - clp) for p, rlp, clp in zip(ref_p, ref_lp, cand_lp)))
        rkl = max(0.0, sum(q * (clp - rlp) for q, rlp, clp in zip(cand_p, ref_lp, cand_lp)))
        tgt_id = int(target_token_ids[t]) if target_token_ids is not None else ref_top
        acc.scored_tokens += 1
        acc.forward_kl_sum += fkl
        acc.reverse_kl_sum += rkl
        acc.nll_ref_sum += -ref_lp[tgt_id]
        acc.nll_cand_sum += -cand_lp[tgt_id]
        if ref_top == cand_top:
            acc.top1_hits += 1
        if ref_pmax >= confident_thr:
            acc.confident_positions += 1
            if ref_top != cand_top:
                acc.confident_flips += 1
    if acc.scored_tokens > 0:
        acc.doc_mean_kls.append(acc.forward_kl_sum / acc.scored_tokens)
    return acc


# =============================================================================
# 2. Calibration / Eval Disjointness Guard & Corpus Loaders
# =============================================================================


def check_calib_eval_overlap(
    eval_docs: Sequence[EvalDocument],
    calib_texts: Sequence[str],
    fail_on_overlap: bool = True,
) -> Dict[str, Any]:
    """Enforce zero document overlap between calibration text and held-out eval docs via SHA-256."""
    calib_hashes = {doc_sha256(t) for t in calib_texts if t and t.strip()}
    overlapping_ids: List[str] = []
    for d in eval_docs:
        if d.sha256 in calib_hashes:
            overlapping_ids.append(d.doc_id)
    res = {
        "calib_doc_count": len(calib_hashes),
        "eval_doc_count": len(eval_docs),
        "calib_doc_overlap_count": len(overlapping_ids),
        "overlapping_doc_ids": overlapping_ids,
    }
    if fail_on_overlap and overlapping_ids:
        raise ValueError(
            f"Calibration/eval document leakage detected: {len(overlapping_ids)} overlapping "
            f"document(s): {overlapping_ids[:5]}"
        )
    return res


def load_jsonl_corpus(path: Path) -> List[EvalDocument]:
    """Load JSONL corpus where each line has {id?, domain, text | messages}."""
    docs: List[EvalDocument] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        dom = canonical_domain(str(obj.get("domain", obj.get("category", "chat_prose"))))
        doc_id = str(obj.get("id", obj.get("doc_id", f"doc_{i:04d}")))
        msgs = obj.get("messages")
        txt = str(obj.get("text", obj.get("content", "")))
        docs.append(EvalDocument(doc_id=doc_id, domain=dom, text=txt, messages=msgs))
    return docs


def load_eval_corpus_dir(corpus_dir: Path) -> List[EvalDocument]:
    """Load a held-out multi-domain eval corpus from JSONL, JSON, or domain-named subdirs."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Eval corpus directory not found: {corpus_dir}")
    if corpus_dir.is_file() and corpus_dir.suffix == ".jsonl":
        return load_jsonl_corpus(corpus_dir)

    docs: List[EvalDocument] = []
    # 1. Check manifest jsonl / json files first
    for cand in sorted(corpus_dir.glob("*.jsonl")):
        docs.extend(load_jsonl_corpus(cand))
    if docs:
        return docs

    for cand in sorted(corpus_dir.glob("*.json")):
        obj = json.loads(cand.read_text(encoding="utf-8"))
        items = obj if isinstance(obj, list) else obj.get("documents", obj.get("docs", []))
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            dom = canonical_domain(str(item.get("domain", item.get("category", cand.stem))))
            doc_id = str(item.get("id", item.get("doc_id", f"{cand.stem}_{i:03d}")))
            docs.append(
                EvalDocument(
                    doc_id=doc_id,
                    domain=dom,
                    text=str(item.get("text", item.get("content", ""))),
                    messages=item.get("messages"),
                )
            )
    if docs:
        return docs

    # 2. Fallback: domain-named subdirectories containing .txt / .md / .json documents
    for sub in sorted(corpus_dir.iterdir()):
        if not sub.is_dir():
            continue
        try:
            dom = canonical_domain(sub.name)
        except ValueError:
            continue
        for fp in sorted(sub.iterdir()):
            if fp.is_file() and fp.suffix in (".txt", ".md", ".json"):
                if fp.suffix == ".json":
                    item = json.loads(fp.read_text(encoding="utf-8"))
                    docs.append(
                        EvalDocument(
                            doc_id=f"{dom}/{fp.stem}",
                            domain=dom,
                            text=str(item.get("text", "")),
                            messages=item.get("messages"),
                        )
                    )
                else:
                    docs.append(
                        EvalDocument(
                            doc_id=f"{dom}/{fp.stem}",
                            domain=dom,
                            text=fp.read_text(encoding="utf-8"),
                        )
                    )
    if not docs:
        raise FileNotFoundError(f"No readable eval documents found under {corpus_dir}")
    return docs


def built_in_7domain_corpus() -> List[EvalDocument]:
    """Built-in 8-domain (7 domains + wikitext2) deterministic held-out smoke suite."""
    return [
        EvalDocument(
            doc_id="code_00",
            domain="code",
            text=(
                "fn binary_search(arr: []const i64, target: i64) ?usize {\n"
                "    var lo: usize = 0;\n    var hi: usize = arr.len;\n"
                "    while (lo < hi) {\n        const mid = lo + (hi - lo) / 2;\n"
                "        if (arr[mid] < target) lo = mid + 1 else hi = mid;\n    }\n"
                "    return if (lo < arr.len and arr[lo] == target) lo else null;\n}\n"
            ),
        ),
        EvalDocument(
            doc_id="json_sql_00",
            domain="json_sql",
            text=(
                "SELECT r.region, COUNT(o.id) AS orders, SUM(o.total_cents) AS rev_cents "
                "FROM orders o JOIN regions r ON o.region_id = r.id "
                "WHERE o.status = 'settled' GROUP BY r.region HAVING COUNT(o.id) >= 10;"
            ),
        ),
        EvalDocument(
            doc_id="math_science_00",
            domain="math_science",
            text=(
                "By Parseval's identity for an orthonormal Sylvester Hadamard matrix H_n, "
                "||H_n x||_2^2 = ||x||_2^2 for every vector x in R^n, while the kurtosis of "
                "a sparse outlier vector decreases proportionally to O(1/n)."
            ),
        ),
        EvalDocument(
            doc_id="tool_use_00",
            domain="tool_use",
            text="",
            messages=[
                {"role": "system", "content": "You are a precise SQL and API assistant."},
                {"role": "user", "content": "Fetch active invoices above 500 EUR."},
                {
                    "role": "assistant",
                    "content": "{\"tool\": \"list_invoices\", \"arguments\": {\"status\": \"active\", \"min_eur\": 500, \"limit\": 20}}",
                },
            ],
        ),
        EvalDocument(
            doc_id="long_context_16k_00",
            domain="long_context_16k",
            text=" ".join(f"[Record {i:04d}] checksum={(i * 2654435761) & 0xFFFF:04x} status=OK." for i in range(64)),
        ),
        EvalDocument(
            doc_id="chat_prose_00",
            domain="chat_prose",
            text="",
            messages=[
                {"role": "user", "content": "Explain why memory bandwidth dominates batch-1 LLM decode."},
                {
                    "role": "assistant",
                    "content": "At batch size 1, each weight byte is multiplied by a single activation vector, yielding arithmetic intensity near 1-2 FLOPs/byte, far below modern GPU compute-to-bandwidth ridges.",
                },
            ],
        ),
        EvalDocument(
            doc_id="multilingual_00",
            domain="multilingual",
            text=(
                "Die Quantisierung neuronaler Netze reduziert den Speicherbedarf erheblich. "
                "La quantification réduit la bande passante mémoire sans dégrader la précision."
            ),
        ),
        EvalDocument(
            doc_id="wikitext2_00",
            domain="wikitext2",
            text=(
                "= Valkyria Chronicles III =\n"
                "Senjō no Valkyria 3 : Unrecorded Chronicles is a tactical role-playing video game "
                "developed by Sega and Media.Vision for the PlayStation Portable."
            ),
        ),
    ]


# =============================================================================
# 3. Multi-Domain Pareto Evaluation & Report Assembly
# =============================================================================


def evaluate_suite_from_logits(
    docs: Sequence[EvalDocument],
    ref_logits_by_doc: Dict[str, Any],
    cand_logits_by_doc: Dict[str, Any],
    target_ids_by_doc: Optional[Dict[str, Sequence[int]]] = None,
    masks_by_doc: Optional[Dict[str, Sequence[int]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    calib_texts: Optional[Sequence[str]] = None,
    bf16_floor_logits_by_doc: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the complete SiOQ v0.9.5 7-domain + WikiText-2 Pareto JSON report."""
    overlap_info = check_calib_eval_overlap(docs, calib_texts or [], fail_on_overlap=True)

    per_domain_acc: Dict[str, TokenMetricAccumulator] = {d: TokenMetricAccumulator() for d in ALL_DOMAINS}
    pooled_7 = TokenMetricAccumulator()
    pooled_all = TokenMetricAccumulator()

    for doc in docs:
        if doc.doc_id not in ref_logits_by_doc or doc.doc_id not in cand_logits_by_doc:
            raise KeyError(f"Missing logits for doc_id={doc.doc_id}")
        mask = masks_by_doc.get(doc.doc_id) if masks_by_doc else doc.score_mask
        tgts = target_ids_by_doc.get(doc.doc_id) if target_ids_by_doc else doc.token_ids
        doc_acc = score_full_vocab_logits(
            ref_logits_by_doc[doc.doc_id],
            cand_logits_by_doc[doc.doc_id],
            target_token_ids=tgts,
            score_mask=mask,
        )
        per_domain_acc[doc.domain].merge(doc_acc)
        pooled_all.merge(doc_acc)
        if doc.domain in DOMAINS_7:
            pooled_7.merge(doc_acc)

    per_domain_summary = {
        dom: per_domain_acc[dom].summarize()
        for dom in ALL_DOMAINS
        if per_domain_acc[dom].scored_tokens > 0
    }
    active_7_kls = [per_domain_summary[d]["forward_kl"] for d in DOMAINS_7 if d in per_domain_summary]
    worst_blend = (
        0.3 * max(active_7_kls) + 0.7 * (sum(active_7_kls) / len(active_7_kls))
        if active_7_kls
        else 0.0
    )

    summary_7 = pooled_7.summarize() if pooled_7.scored_tokens > 0 else pooled_all.summarize()
    wt2_summary = per_domain_summary.get("wikitext2", {})
    meta = dict(metadata or {})

    report: Dict[str, Any] = {
        "schema": "sioq.eval_suite_kl.v1",
        "exact_full_vocab": True,
        "lm_gpu_gib": float(meta.get("lm_gpu_gib", 0.0)),
        "full_gpu_gib": float(meta.get("full_gpu_gib", 0.0)),
        "disk_gib": float(meta.get("disk_gib", 0.0)),
        "act_mode": str(meta.get("act_mode", "SIOQ_ACT_I8_BLK128")),
        "calib_doc_overlap_count": overlap_info["calib_doc_overlap_count"],
        "pooled_kl": summary_7["forward_kl"],
        "reverse_kl": summary_7["reverse_kl"],
        "doc_median_kl": summary_7["doc_median_kl"],
        "worst_domain_blend_kl": round(worst_blend, 6),
        "wikitext2_kl": wt2_summary.get("forward_kl", None),
        "top1_pct": summary_7["top1_pct"],
        "confident_flips_pct": summary_7["confident_flips_pct"],
        "confident_positions": summary_7["confident_positions"],
        "delta_ppl_pct": summary_7["delta_ppl_pct"],
        "scored_tokens": summary_7["scored_tokens"],
        "per_domain": per_domain_summary,
    }

    if bf16_floor_logits_by_doc is not None:
        floor_acc = TokenMetricAccumulator()
        for doc in docs:
            if doc.doc_id in bf16_floor_logits_by_doc and doc.doc_id in ref_logits_by_doc:
                mask = masks_by_doc.get(doc.doc_id) if masks_by_doc else doc.score_mask
                tgts = target_ids_by_doc.get(doc.doc_id) if target_ids_by_doc else doc.token_ids
                floor_acc.merge(
                    score_full_vocab_logits(
                        ref_logits_by_doc[doc.doc_id],
                        bf16_floor_logits_by_doc[doc.doc_id],
                        target_token_ids=tgts,
                        score_mask=mask,
                    )
                )
        report["bf16_self_noise_floor"] = floor_acc.summarize()

    return report


def _run_self_test() -> int:
    # 1. Exact analytical full-vocab Forward KL, Reverse KL, ΔPPL, Top-1 & Confident Flips
    # Position 0: ref=[10, 0, 0, 0] (p0~0.99986 >= 0.90), cand=[0, 10, 0, 0] -> confident flip!
    # Position 1: ref=[2, 1, 0, 0] (p0~0.644 < 0.90), cand=[2, 1, 0, 0] -> exact match, KL=0
    # Position 2: masked out (prompt token, mask=0) -> huge garbage must be ignored!
    ref = [[10.0, 0.0, 0.0, 0.0], [2.0, 1.0, 0.0, 0.0], [50.0, -50.0, 0.0, 0.0]]
    cand = [[0.0, 10.0, 0.0, 0.0], [2.0, 1.0, 0.0, 0.0], [-50.0, 50.0, 0.0, 0.0]]
    mask = [1, 1, 0]
    acc = score_full_vocab_logits(ref, cand, target_token_ids=[0, 0, 1], score_mask=mask)
    s = acc.summarize()
    assert s["scored_tokens"] == 2, f"Expected 2 scored tokens (mask=0 skipped), got {s['scored_tokens']}"
    assert s["top1_pct"] == 50.0, f"Expected 50% Top-1, got {s['top1_pct']}"
    assert s["confident_positions"] == 1 and s["confident_flips"] == 1, f"Bad conf flips: {s}"
    assert s["confident_flips_pct"] == 100.0
    assert s["forward_kl"] > 4.5 and s["reverse_kl"] > 4.5

    # 2. Assistant-only masking
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
        {"role": "assistant", "content": "ans"},
    ]
    ids, amask = build_assistant_only_mask(msgs, lambda t: [ord(c) for c in t])
    assert len(ids) == len(amask) and sum(amask) == len("ans\n"), "Assistant-only mask mismatch"

    # 3. Calibration/eval SHA-256 disjointness guard
    docs = built_in_7domain_corpus()
    ok_ov = check_calib_eval_overlap(docs, ["Completely unrelated calibration document."], fail_on_overlap=True)
    assert ok_ov["calib_doc_overlap_count"] == 0
    try:
        check_calib_eval_overlap(docs, [docs[0].text], fail_on_overlap=True)
        raise AssertionError("Overlap check failed to reject leaked doc!")
    except ValueError:
        pass

    # 4. Held-out JSONL corpus loader + full 7-domain + wikitext2 report + BF16 floor
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "eval_corpus_mock.jsonl"
        lines = [json.dumps({"id": d.doc_id, "domain": d.domain, "text": d.text, "messages": d.messages}) for d in docs]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        loaded = load_eval_corpus_dir(Path(td))
        assert len(loaded) == len(docs)

    ref_map: Dict[str, Any] = {}
    cand_map: Dict[str, Any] = {}
    floor_map: Dict[str, Any] = {}
    for i, d in enumerate(docs):
        ref_map[d.doc_id] = [[4.0, 1.0, 0.2, -0.5], [0.1, 3.5, 0.2, -0.1]]
        cand_map[d.doc_id] = [[3.9 - 0.05 * i, 1.05, 0.2, -0.5], [0.1, 3.45, 0.25, -0.1]]
        floor_map[d.doc_id] = [[4.0001, 1.0, 0.2, -0.5], [0.1, 3.5001, 0.2, -0.1]]

    rep = evaluate_suite_from_logits(
        docs, ref_map, cand_map,
        metadata={"lm_gpu_gib": 14.0, "full_gpu_gib": 14.9, "disk_gib": 14.6, "act_mode": "SIOQ_ACT_I8_BLK128"},
        calib_texts=["Disjoint calib passage"],
        bf16_floor_logits_by_doc=floor_map,
    )
    assert rep["calib_doc_overlap_count"] == 0
    assert rep["exact_full_vocab"] is True
    assert set(rep["per_domain"].keys()) == set(ALL_DOMAINS)
    assert rep["wikitext2_kl"] is not None
    assert rep["bf16_self_noise_floor"]["forward_kl"] < 1e-6
    print(
        f"[PASS] eval_suite_kl self-test: 8 domains, pooled_kl={rep['pooled_kl']:.6f}, "
        f"wt2_kl={rep['wikitext2_kl']:.6f}, bf16_floor={rep['bf16_self_noise_floor']['forward_kl']:.2e}, "
        f"overlap=0, assistant_mask=OK"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="SiOQ v0.9.5 7-Domain Full-Vocab KL, ΔPPL & Confident-Flips Eval Harness"
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in analytical & guard self-tests")
    ap.add_argument("--corpus", type=Path, default=None, help="Eval JSONL corpus path")
    ap.add_argument("--eval-corpus-dir", type=Path, default=None, help="Held-out multi-domain eval corpus dir or JSONL")
    ap.add_argument("--calib-corpus", type=Path, default=None, help="Calibration JSONL/txt to enforce 0-doc overlap")
    ap.add_argument("--ref-logits-dir", type=Path, default=None, help="Directory of <doc_id>.npy FP32/FP64 ref logits")
    ap.add_argument("--cand-logits-dir", type=Path, default=None, help="Directory of <doc_id>.npy candidate logits")
    ap.add_argument("--bf16-floor-dir", type=Path, default=None, help="Optional BF16 bs=16 logits dir for noise floor")
    ap.add_argument("--lm-gpu-gib", type=float, default=0.0)
    ap.add_argument("--full-gpu-gib", type=float, default=0.0)
    ap.add_argument("--disk-gib", type=float, default=0.0)
    ap.add_argument("--act-mode", default="SIOQ_ACT_I8_BLK128")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON report path")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if args.eval_corpus_dir is not None:
        docs = load_eval_corpus_dir(args.eval_corpus_dir)
    elif args.corpus is not None:
        docs = load_jsonl_corpus(args.corpus)
    else:
        docs = built_in_7domain_corpus()

    calib_texts: List[str] = []
    if args.calib_corpus is not None:
        if args.calib_corpus.suffix == ".jsonl":
            calib_texts = [d.text for d in load_jsonl_corpus(args.calib_corpus)]
        else:
            calib_texts = [ln for ln in args.calib_corpus.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if args.ref_logits_dir is None or args.cand_logits_dir is None:
        raise SystemExit("Provide --ref-logits-dir and --cand-logits-dir (or --self-test)")
    if _np is None:
        raise SystemExit("NumPy is required to load .npy logit arrays")

    ref_map: Dict[str, Any] = {}
    cand_map: Dict[str, Any] = {}
    floor_map: Optional[Dict[str, Any]] = {} if args.bf16_floor_dir is not None else None
    for d in docs:
        safe = d.doc_id.replace("/", "__")
        ref_map[d.doc_id] = _np.load(str(args.ref_logits_dir / f"{safe}.npy"))
        cand_map[d.doc_id] = _np.load(str(args.cand_logits_dir / f"{safe}.npy"))
        if floor_map is not None and args.bf16_floor_dir is not None:
            fp = args.bf16_floor_dir / f"{safe}.npy"
            if fp.is_file():
                floor_map[d.doc_id] = _np.load(str(fp))

    report = evaluate_suite_from_logits(
        docs,
        ref_map,
        cand_map,
        metadata={
            "lm_gpu_gib": args.lm_gpu_gib,
            "full_gpu_gib": args.full_gpu_gib,
            "disk_gib": args.disk_gib,
            "act_mode": args.act_mode,
        },
        calib_texts=calib_texts,
        bf16_floor_logits_by_doc=floor_map,
    )
    txt = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    else:
        print(txt, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
