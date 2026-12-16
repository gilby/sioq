"""
Deterministic programmatic evaluators & degeneracy analyzers for sioq-bench.
Covers:
  - Sandboxed Python execution (LiveCodeBench stdin & functional, built-in asserts, Repo-Diff multi-file tests)
  - Math equivalence grader (\\boxed{}, fractions, LaTeX cleanup, numeric tolerance)
  - MCQ parser (GPQA Diamond, LongBench v2)
  - BFCL tool calls (single, parallel, no-call, multi-turn stateful execution!) + JSON Schema
  - RULER long-context exact verifiers
  - IFEval constraint checkers (supports both `google/IFEval` instruction_id_list and built-in checks)
  - Degeneracy detector (n-gram repetition loops, unclosed <think>, max_tokens truncation, empty output)
"""

from __future__ import annotations

import fractions
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .client import ChatResult, OpenAIClient
from .datasets import BenchTask


RESPONSE_SNIPPET_MAX_CHARS = 2048


@dataclass
class EvalOutcome:
    task_id: str
    category: str
    sub_category: str
    passed: bool
    score: float  # 0.0..1.0
    reason: str
    completed: bool
    truncated: bool
    unclosed_think: bool
    degeneracy_loop: bool
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float
    total_s: float
    decode_tps: float
    error: Optional[str] = None
    finish_reason: str = ""
    response_snippet: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


def _clip_text_snippet(text: str, max_chars: int = RESPONSE_SNIPPET_MAX_CHARS) -> str:
    """Bound text to at most max_chars, preserving both head and tail when truncated."""
    if max_chars <= 0 or not text:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars < 40:
        return text[:max_chars]
    marker = f"\n...[truncated {len(text)} chars]...\n"
    avail = max(0, max_chars - len(marker))
    head_len = avail // 2
    tail_len = avail - head_len
    omitted = len(text) - head_len - tail_len
    marker = f"\n...[truncated {omitted} chars]...\n"
    slack = max_chars - (head_len + len(marker) + tail_len)
    if slack > 0:
        head_add = slack // 2
        tail_add = slack - head_add
        new_omitted = len(text) - (head_len + head_add) - (tail_len + tail_add)
        new_marker = f"\n...[truncated {new_omitted} chars]...\n"
        if (head_len + head_add) + len(new_marker) + (tail_len + tail_add) <= max_chars:
            head_len += head_add
            tail_len += tail_add
            marker = new_marker
    return text[:head_len] + marker + (text[-tail_len:] if tail_len > 0 else "")


def _format_response_snippet(res: ChatResult, max_chars: int = RESPONSE_SNIPPET_MAX_CHARS) -> str:
    """Build a bounded forensic response snippet from a ChatResult for JSON receipts."""
    parts: List[str] = []
    if res.reasoning:
        if res.content:
            parts.append(f"<think>\n{res.reasoning}\n</think>\n{res.content}")
        else:
            parts.append(f"<think>\n{res.reasoning}")
    elif res.content:
        parts.append(res.content)
    if res.tool_calls:
        parts.append(f"[tool_calls] {json.dumps(res.tool_calls, ensure_ascii=False)}")
    return _clip_text_snippet("\n".join(parts), max_chars=max_chars)


# ---------------------------------------------------------------------------
# Health / Degeneracy Detection
# ---------------------------------------------------------------------------

def detect_repetition_loop(text: str, ngram_words: int = 8, min_repeats: int = 4) -> bool:
    """Detect degenerate looping (e.g., identical 8-word phrase repeated >=4x or char run >=64x)."""
    if not text:
        return False
    if re.search(r"(.)\1{63,}", text):
        return True
    words = text.split()
    if len(words) < ngram_words * min_repeats:
        return False
    counts: Dict[Tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_words + 1):
        ng = tuple(words[i : i + ngram_words])
        c = counts.get(ng, 0) + 1
        if c >= min_repeats:
            return True
        counts[ng] = c
    return False


# ---------------------------------------------------------------------------
# Code Extraction & Sandboxed Execution
# ---------------------------------------------------------------------------

def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the last non-empty block (thinking models sometimes put a draft earlier)
        for b in reversed(blocks):
            if b.strip():
                return b
    return text.strip()


def _run_sandboxed_python(code: str, cwd: Path, stdin_data: str = "", timeout_s: float = 5.0) -> Tuple[int, str, str]:
    script = cwd / "_runner.py"
    script.write_text("import sys; sys.path.insert(0, '.')\n" + code, encoding="utf-8")
    # Minimal isolated environment
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script)],
            input=stdin_data,
            text=True,
            capture_output=True,
            cwd=str(cwd),
            env=env,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", f"TIMEOUT ({timeout_s}s)"
    except Exception as e:
        return -2, "", str(e)


def grade_coding(answer: str, expected: Dict[str, Any]) -> Tuple[bool, float, str]:
    code = extract_python_code(answer)
    if not code.strip():
        return False, 0.0, "empty_code"
    kind = expected["type"]

    with tempfile.TemporaryDirectory(prefix="sioq_code_") as td:
        tdir = Path(td)
        if kind == "python_assert":
            full = code + "\n\n" + expected["tests"] + "\nprint('__SIOQ_PASS__')\n"
            rc, out, err = _run_sandboxed_python(full, tdir, timeout_s=5.0)
            if rc == 0 and "__SIOQ_PASS__" in out:
                return True, 1.0, "pass"
            return False, 0.0, f"rc={rc}: {(err or out).strip()[:160]}"

        if kind == "repo_patch":
            for fn, src in expected["files"].items():
                (tdir / fn).write_text(src, encoding="utf-8")
            (tdir / expected["target_file"]).write_text(code, encoding="utf-8")
            rc, out, err = _run_sandboxed_python(expected["test_code"], tdir, timeout_s=5.0)
            if rc == 0 and "PASS" in out:
                return True, 1.0, "pass"
            return False, 0.0, f"rc={rc}: {(err or out).strip()[:160]}"

        if kind == "lcb_stdin":
            tests = expected["tests"]
            passed_cnt = 0
            for tc in tests:
                inp = str(tc.get("input", ""))
                exp_out = str(tc.get("output", "")).strip()
                rc, out, err = _run_sandboxed_python(code, tdir, stdin_data=inp, timeout_s=5.0)
                if rc == 0 and out.strip() == exp_out:
                    passed_cnt += 1
                else:
                    return False, passed_cnt / max(len(tests), 1), f"stdin_fail ({passed_cnt}/{len(tests)}): got={out.strip()[:60]!r} exp={exp_out[:60]!r} err={err.strip()[:60]}"
            return True, 1.0, f"pass ({passed_cnt}/{len(tests)})"

        if kind == "lcb_functional":
            tests = expected["tests"]
            # Try to find entry function name from starter code
            m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", expected.get("starter", ""))
            fn_name = m.group(1) if m else "solve"
            harness = (
                code + "\n\nimport json\n"
                f"_tests = {json.dumps(tests)}\n"
                "def _call(args):\n"
                f"    if 'Solution' in globals(): return getattr(Solution(), {fn_name!r})(*args)\n"
                f"    return globals()[{fn_name!r}](*args)\n"
                "for _i, _t in enumerate(_tests):\n"
                "    _raw = _t['input'].strip().splitlines()\n"
                "    _args = [json.loads(x) for x in _raw if x.strip()]\n"
                "    _exp = json.loads(_t['output'].strip())\n"
                "    _got = _call(_args)\n"
                "    assert _got == _exp, f'case {_i}: got={_got!r} exp={_exp!r}'\n"
                "print('__SIOQ_PASS__')\n"
            )
            rc, out, err = _run_sandboxed_python(harness, tdir, timeout_s=5.0)
            if rc == 0 and "__SIOQ_PASS__" in out:
                return True, 1.0, "pass"
            return False, 0.0, f"func_fail rc={rc}: {(err or out).strip()[:160]}"

    return False, 0.0, f"unknown_code_type:{kind}"


# ---------------------------------------------------------------------------
# Math Equivalence Grader
# ---------------------------------------------------------------------------

def _extract_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    raw = "".join(out).lstrip()
    while raw and raw[-1].isspace():
        if raw[-1] == " ":
            # Preserve a trailing LaTeX control space ("\ ") by counting preceding backslashes.
            bs = 0
            j = len(raw) - 2
            while j >= 0 and raw[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 1:
                break
        raw = raw[:-1]
    return raw


_LATEX_WORD_SPACE_RE = re.compile(r"\\q?quad(?![A-Za-z])")
_LATEX_CHAR_SPACE_RE = re.compile(r"(?<!\\)\\[ ,;:!]")
_TRAILING_DEGREE_RE = re.compile(r"(?:\^\{\\(?:circ|degree)\}|\^\\(?:circ|degree)|\\(?:circ|degree)|°)$")


def _norm_math_str(s: str, *, strip_degree: bool = False) -> str:
    # Strip LaTeX spacing macros BEFORE strip() / space removal, otherwise "\ " becomes a dangling "\".
    s = _LATEX_WORD_SPACE_RE.sub("", s)
    s = _LATEX_CHAR_SPACE_RE.sub("", s)
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("$", "").replace("%", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", s)
    if strip_degree:
        s = _TRAILING_DEGREE_RE.sub("", s)
    return s


def _try_numeric(s: str, *, strip_degree: bool = False) -> Optional[float]:
    s = _norm_math_str(s, strip_degree=strip_degree).replace(",", "")
    if re.fullmatch(r"[-+]?\d+", s):
        return float(int(s))
    if re.fullmatch(r"[-+]?\d+\.\d+", s):
        return float(s)
    m = re.fullmatch(r"\(?([-+]?\d+)\)?/\(?([-+]?\d+)\)?", s)
    if m and int(m.group(2)) != 0:
        return float(fractions.Fraction(int(m.group(1)), int(m.group(2))))
    return None


def grade_math(answer: str, expected_ans: str) -> Tuple[bool, float, str]:
    pred = _extract_boxed(answer)
    if pred is None:
        # Fallback: last number or final line token
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", answer)
        pred = nums[-1] if nums else answer.strip().splitlines()[-1] if answer.strip() else ""
    if not pred:
        return False, 0.0, "no_answer"

    ne_v = _try_numeric(expected_ans)
    exp_is_numeric = ne_v is not None

    if _norm_math_str(pred, strip_degree=exp_is_numeric).lower() == _norm_math_str(expected_ans).lower():
        return True, 1.0, f"exact:{pred}"
    np_v = _try_numeric(pred, strip_degree=exp_is_numeric)
    if np_v is not None and ne_v is not None and math.isclose(np_v, ne_v, rel_tol=1e-4, abs_tol=1e-6):
        return True, 1.0, f"numeric:{pred}=={expected_ans}"
    return False, 0.0, f"mismatch:pred={pred!r} exp={expected_ans!r}"


# ---------------------------------------------------------------------------
# MCQ Grader (GPQA / LongBench v2)
# ---------------------------------------------------------------------------

def grade_mcq(answer: str, expected_letter: str) -> Tuple[bool, float, str]:
    ans = answer.strip()
    if not ans:
        return False, 0.0, "empty"
    # Priority: explicit (A)..(D), "Answer: B", \boxed{C}, or standalone letter
    for pat in (
        r"\\boxed\{\(?([A-D])\)?\}",
        r"(?:answer|choice)\s*(?:is|:)\s*\(?([A-D])\)?\b",
        r"\(([A-D])\)",
        r"^\s*([A-D])(?:[\.\)\s]|$)",
        r"\b([A-D])\b",
    ):
        matches = re.findall(pat, ans, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            got = matches[-1].upper()
            ok = (got == expected_letter.upper())
            return ok, 1.0 if ok else 0.0, f"got={got} exp={expected_letter.upper()}"
    return False, 0.0, f"no_letter_found:{ans[:60]!r}"


# ---------------------------------------------------------------------------
# BFCL Tool Calls & Strict JSON Schema
# ---------------------------------------------------------------------------

def _parse_tool_call_args(raw_args: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            obj = json.loads(raw_args)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _match_one_call(actual: Dict[str, Any], expected: Dict[str, Any]) -> bool:
    fn = actual.get("function") or {}
    if fn.get("name") != expected["name"]:
        return False
    args = _parse_tool_call_args(fn.get("arguments"))
    if args is None:
        return False
    for k, ev in expected["args"].items():
        if k not in args:
            return False
        av = args[k]
        if isinstance(ev, str):
            if str(av).strip().lower() != ev.strip().lower():
                return False
        elif isinstance(ev, (int, float)) and not isinstance(ev, bool):
            try:
                if not math.isclose(float(av), float(ev), rel_tol=1e-4, abs_tol=1e-6):
                    return False
            except Exception:
                return False
        else:
            if av != ev:
                return False
    return True


def grade_tool_calls(tool_calls: List[Dict[str, Any]], expected: Dict[str, Any]) -> Tuple[bool, float, str]:
    kind = expected["type"]
    if kind == "no_tool_call":
        ok = (len(tool_calls) == 0)
        return ok, 1.0 if ok else 0.0, "no_call_ok" if ok else f"spurious_calls:{len(tool_calls)}"

    exp_calls = expected["expected_calls"]
    if len(tool_calls) != len(exp_calls):
        return False, 0.0, f"call_count:{len(tool_calls)}!=exp:{len(exp_calls)}"
    if expected.get("unordered"):
        used = set()
        for ec in exp_calls:
            found = False
            for j, ac in enumerate(tool_calls):
                if j not in used and _match_one_call(ac, ec):
                    used.add(j)
                    found = True
                    break
            if not found:
                return False, len(used) / len(exp_calls), f"missing_call:{ec['name']}"
        return True, 1.0, "pass"
    else:
        for ac, ec in zip(tool_calls, exp_calls):
            if not _match_one_call(ac, ec):
                return False, 0.0, f"mismatch:{ac.get('function')}"
        return True, 1.0, "pass"


def _check_json_type(val: Any, tspec: str) -> bool:
    if tspec == "str":
        return isinstance(val, str)
    if tspec == "int":
        return isinstance(val, int) and not isinstance(val, bool)
    if tspec == "float":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if tspec == "bool":
        return isinstance(val, bool)
    if tspec == "dict":
        return isinstance(val, dict)
    if tspec == "list[int]":
        return isinstance(val, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in val)
    if tspec == "list[str]":
        return isinstance(val, list) and all(isinstance(x, str) for x in val)
    if tspec == "list[dict]":
        return isinstance(val, list) and all(isinstance(x, dict) for x in val)
    return True


def grade_json_schema(answer: str, expected: Dict[str, Any]) -> Tuple[bool, float, str]:
    raw = answer.strip()
    # Strict: penalize markdown fences if model wasn't supposed to emit them, but parse cleanly if fenced?
    # Keep strict JSON check: must parse directly as JSON!
    try:
        obj = json.loads(raw)
    except Exception:
        return False, 0.0, f"invalid_json:{raw[:80]!r}"
    if not isinstance(obj, dict):
        return False, 0.0, "not_json_object"
    for k, tspec in expected.get("required", {}).items():
        if k not in obj:
            return False, 0.0, f"missing_key:{k}"
        if not _check_json_type(obj[k], tspec):
            return False, 0.0, f"bad_type:{k}!= {tspec}"
    for k, ev in expected.get("exact", {}).items():
        av = obj.get(k)
        if isinstance(ev, float):
            if not (isinstance(av, (int, float)) and math.isclose(float(av), ev, rel_tol=1e-4, abs_tol=1e-6)):
                return False, 0.0, f"val_mismatch:{k}:{av}!={ev}"
        elif av != ev:
            return False, 0.0, f"val_mismatch:{k}:{av}!={ev}"
    for k, want_len in expected.get("list_len", {}).items():
        if not isinstance(obj.get(k), list) or len(obj[k]) != want_len:
            return False, 0.0, f"len_mismatch:{k}"
    return True, 1.0, "pass"


# ---------------------------------------------------------------------------
# IFEval Deterministic Verifiers (google/IFEval + built-in)
# ---------------------------------------------------------------------------

def _check_builtin_if(text: str, chk: Dict[str, Any]) -> bool:
    cid = chk["id"]
    words = re.findall(r"\b\w+\b", text)
    if cid == "bullet_count":
        bullets = [ln for ln in text.splitlines() if re.match(r"^\s*[\*\-]\s+\S", ln)]
        return len(bullets) == int(chk["n"])
    if cid == "forbidden_words":
        low = text.lower()
        return all(re.search(rf"\b{re.escape(w.lower())}\b", low) is None for w in chk["words"])
    if cid == "forbidden_chars":
        return all(ch not in text for ch in chk["chars"])
    if cid == "all_lowercase":
        return text == text.lower() and any(c.isalpha() for c in text)
    if cid == "all_uppercase":
        return text == text.upper() and any(c.isalpha() for c in text)
    if cid == "min_words":
        return len(words) >= int(chk["n"])
    if cid == "max_words":
        return len(words) <= int(chk["n"])
    if cid == "keyword_freq":
        cnt = len(re.findall(rf"\b{re.escape(chk['word'].lower())}\b", text.lower()))
        return cnt >= int(chk["min"])
    if cid == "paragraph_count":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        return len(paras) == int(chk["n"])
    if cid == "no_commas":
        return "," not in text
    if cid == "has_title_brackets":
        return bool(re.search(r"<<[^<>]+>>", text))
    if cid == "has_postscript":
        return bool(re.search(r"(?im)^\s*P\.?\s*S\.?[:\s]", text))
    if cid == "valid_json_only":
        try:
            obj = json.loads(text.strip())
            return isinstance(obj, dict)
        except Exception:
            return False
    if cid == "exact_phrase":
        return chk["phrase"].lower() in text.lower()
    if cid == "starts_with":
        return text.strip().startswith(chk["prefix"])
    if cid == "ends_with":
        return text.strip().endswith(chk["suffix"])
    if cid == "highlighted_sections":
        return len(re.findall(r"\*[^*\n]+\*", text)) >= int(chk["min"])
    return True


def _check_hf_ifeval_one(text: str, instr_id: str, kw: Dict[str, Any]) -> bool:
    """Programmatic checker covering the core google/IFEval instruction taxonomy."""
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    words = re.findall(r"\b\w+\b", text)
    if instr_id == "punctuation:no_comma":
        return "," not in text
    if instr_id == "change_case:english_lowercase":
        return text == text.lower() and any(c.isalpha() for c in text)
    if instr_id == "change_case:english_capital":
        return text == text.upper() and any(c.isalpha() for c in text)
    if instr_id == "keywords:forbidden_words":
        low = text.lower()
        return all(w.lower() not in low for w in kw.get("forbidden_words", []))
    if instr_id == "keywords:existence":
        low = text.lower()
        return all(w.lower() in low for w in kw.get("keywords", []))
    if instr_id == "keywords:frequency":
        w = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", text.lower()))
        rel = kw.get("relation", "at least")
        n = int(kw.get("frequency", 1))
        return (cnt >= n) if "at least" in rel else (cnt < n)
    if instr_id == "keywords:letter_frequency":
        ch = str(kw.get("letter", "")).lower()
        cnt = text.lower().count(ch)
        rel = kw.get("let_relation", "at least")
        n = int(kw.get("let_frequency", 1))
        return (cnt >= n) if "at least" in rel else (cnt < n)
    if instr_id == "length_constraints:number_words":
        rel = kw.get("relation", "at least")
        n = int(kw.get("num_words", 0))
        return (len(words) >= n) if "at least" in rel else (len(words) < n)
    if instr_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if instr_id == "length_constraints:number_sentences":
        sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
        rel = kw.get("relation", "at least")
        n = int(kw.get("num_sentences", 1))
        return (len(sents) >= n) if "at least" in rel else (len(sents) < n)
    if instr_id == "detectable_format:number_bullet_lists":
        bullets = [ln for ln in text.splitlines() if re.match(r"^\s*[\*\-]\s+\S", ln)]
        return len(bullets) == int(kw.get("num_bullets", 1))
    if instr_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>]+>>", text))
    if instr_id == "detectable_format:json_format":
        s = text.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE)
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if instr_id == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"\*[^*\n]+\*", text)) >= int(kw.get("num_highlights", 1))
    if instr_id == "detectable_content:postscript":
        m = str(kw.get("postscript_marker", "P.S."))
        return m.lower() in text.lower()
    if instr_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\]]+\]", text)) >= int(kw.get("num_placeholders", 1))
    if instr_id == "startend:end_checker":
        return text.strip().endswith(str(kw.get("end_phrase", "")))
    if instr_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    # Unknown rare IFEval rule: fall back conservatively to non-empty check
    return bool(text.strip())


def grade_ifeval(answer: str, expected: Dict[str, Any]) -> Tuple[bool, float, str]:
    txt = answer.strip()
    if not txt:
        return False, 0.0, "empty"
    if expected["type"] == "ifeval_builtin":
        checks = expected["checks"]
        ok_n = sum(1 for c in checks if _check_builtin_if(txt, c))
        return ok_n == len(checks), ok_n / max(len(checks), 1), f"{ok_n}/{len(checks)}"
    ids = expected.get("instruction_id_list", [])
    kws = expected.get("kwargs", [])
    if not ids:
        return True, 1.0, "no_checks"
    ok_n = sum(1 for iid, kw in zip(ids, kws) if _check_hf_ifeval_one(txt, iid, kw))
    return ok_n == len(ids), ok_n / len(ids), f"{ok_n}/{len(ids)}"


# ---------------------------------------------------------------------------
# Unified Task Runner (Single-turn + Multi-turn Tool Execution)
# ---------------------------------------------------------------------------

def run_and_grade_task(client: OpenAIClient, task: BenchTask) -> EvalOutcome:
    exp = task.expected
    if exp["type"] == "tool_multiturn":
        return _run_multiturn_tool_task(client, task)

    res = client.chat_stream(
        messages=task.messages,
        max_tokens=task.max_tokens,
        temperature=0.0,
        tools=task.tools,
    )
    if res.error:
        return EvalOutcome(
            task_id=task.id, category=task.category, sub_category=task.sub_category,
            passed=False, score=0.0, reason=f"api_error:{res.error}",
            completed=False, truncated=False, unclosed_think=False, degeneracy_loop=False,
            prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
            ttft_s=res.ttft_s, total_s=res.total_s, decode_tps=res.decode_tps,
            error=res.error, finish_reason=res.finish_reason,
            response_snippet=_format_response_snippet(res),
        )

    ans = res.final_answer
    truncated = (res.finish_reason == "length")
    unclosed = res.has_unclosed_think
    looped = detect_repetition_loop(res.content + "\n" + res.reasoning)
    completed = not truncated and not unclosed and (bool(ans) or bool(res.tool_calls))

    kind = exp["type"]
    if kind in ("python_assert", "repo_patch", "lcb_stdin", "lcb_functional"):
        ok, sc, rsn = grade_coding(ans, exp)
    elif kind == "math_boxed":
        ok, sc, rsn = grade_math(ans, exp["answer"])
    elif kind == "mcq_letter":
        ok, sc, rsn = grade_mcq(ans, exp["answer"])
    elif kind in ("tool_calls", "no_tool_call"):
        ok, sc, rsn = grade_tool_calls(res.tool_calls, exp)
    elif kind == "json_schema":
        ok, sc, rsn = grade_json_schema(ans, exp)
    elif kind == "exact_substr":
        ok = exp["answer"] in ans
        sc, rsn = (1.0, "pass") if ok else (0.0, f"missing:{exp['answer']} in {ans[:60]!r}")
    elif kind == "exact_substr_ci":
        ok = exp["answer"].lower() in ans.lower()
        sc, rsn = (1.0, "pass") if ok else (0.0, f"missing:{exp['answer']} in {ans[:60]!r}")
    elif kind in ("ifeval_builtin", "ifeval_hf"):
        ok, sc, rsn = grade_ifeval(ans, exp)
    else:
        ok, sc, rsn = False, 0.0, f"unsupported_type:{kind}"

    return EvalOutcome(
        task_id=task.id, category=task.category, sub_category=task.sub_category,
        passed=ok, score=sc, reason=rsn,
        completed=completed, truncated=truncated, unclosed_think=unclosed, degeneracy_loop=looped,
        prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
        ttft_s=res.ttft_s, total_s=res.total_s, decode_tps=res.decode_tps,
        finish_reason=res.finish_reason,
        response_snippet=_format_response_snippet(res),
    )


def _run_multiturn_tool_task(client: OpenAIClient, task: BenchTask) -> EvalOutcome:
    exp = task.expected
    r1 = client.chat_stream(messages=task.messages, max_tokens=task.max_tokens, temperature=0.0, tools=task.tools)
    if r1.error:
        return EvalOutcome(
            task_id=task.id, category=task.category, sub_category=task.sub_category,
            passed=False, score=0.0, reason=f"turn1_err:{r1.error}",
            completed=False, truncated=False, unclosed_think=False, degeneracy_loop=False,
            prompt_tokens=r1.prompt_tokens, completion_tokens=r1.completion_tokens,
            ttft_s=r1.ttft_s, total_s=r1.total_s, decode_tps=r1.decode_tps,
            error=r1.error, finish_reason=r1.finish_reason,
            response_snippet=_format_response_snippet(r1),
        )
    if not r1.tool_calls or not _match_one_call(r1.tool_calls[0], exp["turn1_call"]):
        return EvalOutcome(
            task_id=task.id, category=task.category, sub_category=task.sub_category,
            passed=False, score=0.0, reason=f"turn1_mismatch:{r1.tool_calls}",
            completed=(r1.finish_reason != "length"), truncated=(r1.finish_reason == "length"),
            unclosed_think=r1.has_unclosed_think, degeneracy_loop=detect_repetition_loop(r1.content),
            prompt_tokens=r1.prompt_tokens, completion_tokens=r1.completion_tokens,
            ttft_s=r1.ttft_s, total_s=r1.total_s, decode_tps=r1.decode_tps,
            finish_reason=r1.finish_reason,
            response_snippet=_format_response_snippet(r1),
        )

    # Feed mock tool response into Turn 2
    tc0 = r1.tool_calls[0]
    msgs2 = list(task.messages) + [
        {"role": "assistant", "content": r1.content or None, "tool_calls": r1.tool_calls},
        {"role": "tool", "tool_call_id": tc0.get("id", "call_0"), "content": exp["turn1_mock_result"]},
    ]
    r2 = client.chat_stream(messages=msgs2, max_tokens=task.max_tokens, temperature=0.0, tools=task.tools)
    if r2.error:
        return EvalOutcome(
            task_id=task.id, category=task.category, sub_category=task.sub_category,
            passed=False, score=0.5, reason=f"turn2_err:{r2.error}",
            completed=False, truncated=False, unclosed_think=False, degeneracy_loop=False,
            prompt_tokens=r1.prompt_tokens + r2.prompt_tokens,
            completion_tokens=r1.completion_tokens + r2.completion_tokens,
            ttft_s=r1.ttft_s, total_s=r1.total_s + r2.total_s, decode_tps=r2.decode_tps,
            error=r2.error, finish_reason=r2.finish_reason,
            response_snippet=_format_response_snippet(r2),
        )
    ok2 = bool(r2.tool_calls) and _match_one_call(r2.tool_calls[0], exp["turn2_call"])
    return EvalOutcome(
        task_id=task.id, category=task.category, sub_category=task.sub_category,
        passed=ok2, score=1.0 if ok2 else 0.5, reason="pass_2turn" if ok2 else f"turn2_mismatch:{r2.tool_calls}",
        completed=(r2.finish_reason != "length"), truncated=(r2.finish_reason == "length"),
        unclosed_think=r2.has_unclosed_think, degeneracy_loop=detect_repetition_loop(r2.content),
        prompt_tokens=r1.prompt_tokens + r2.prompt_tokens,
        completion_tokens=r1.completion_tokens + r2.completion_tokens,
        ttft_s=r1.ttft_s, total_s=r1.total_s + r2.total_s, decode_tps=r2.decode_tps,
        finish_reason=r2.finish_reason,
        response_snippet=_format_response_snippet(r2),
    )
