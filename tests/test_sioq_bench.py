#!/usr/bin/env python3
"""Unit tests for sioq-bench SSE EOF detection, math grading, and receipt diagnostics."""

from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

BENCH_DIR = Path(__file__).resolve().parent.parent / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from sioq_bench.client import ChatResult, OpenAIClient
from sioq_bench.datasets import BenchTask
from sioq_bench.evaluators import (
    RESPONSE_SNIPPET_MAX_CHARS,
    _clip_text_snippet,
    _format_response_snippet,
    _norm_math_str,
    grade_coding,
    grade_math,
    grade_mcq,
    run_and_grade_task,
)
from sioq_bench.report import summarize_quality


class _FakeSSEResponse:
    """Minimal context-manager mock for urllib.request.urlopen SSE byte streams."""

    def __init__(self, lines: list[bytes], raise_after: Exception | None = None) -> None:
        self._lines = lines
        self._raise_after = raise_after

    def __enter__(self) -> "_FakeSSEResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def __iter__(self):
        for ln in self._lines:
            yield ln
        if self._raise_after is not None:
            raise self._raise_after


def _sse_chunk(content: str = "", finish_reason: str | None = None, reasoning: str = "") -> bytes:
    delta: dict[str, str] = {}
    if content:
        delta["content"] = content
    if reasoning:
        delta["reasoning_content"] = reasoning
    evt = {"choices": [{"delta": delta, "finish_reason": finish_reason}]}
    return f"data: {json.dumps(evt)}\n\n".encode("utf-8")


class TestClientSSECompletion(unittest.TestCase):
    def _client(self) -> OpenAIClient:
        return OpenAIClient(base_url="http://127.0.0.1:8080", model="test-model")

    def test_incomplete_sse_stream_without_done_or_finish_reason(self) -> None:
        fake_resp = _FakeSSEResponse([
            _sse_chunk(content="Partial "),
            _sse_chunk(content="output"),
        ])
        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            res = self._client().chat_stream([{"role": "user", "content": "hi"}])

        self.assertEqual(res.error, "incomplete_sse_stream")
        self.assertEqual(res.finish_reason, "")
        self.assertEqual(res.content, "Partial output")
        self.assertEqual(res.raw_chunks, 2)

    def test_empty_sse_stream_sets_incomplete_error(self) -> None:
        fake_resp = _FakeSSEResponse([])
        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            res = self._client().chat_stream([{"role": "user", "content": "hi"}])

        self.assertEqual(res.error, "incomplete_sse_stream")
        self.assertEqual(res.finish_reason, "")
        self.assertEqual(res.content, "")

    def test_complete_sse_stream_with_done_marker_only(self) -> None:
        fake_resp = _FakeSSEResponse([
            _sse_chunk(content="Hello"),
            _sse_chunk(content=" world"),
            b"data: [DONE]\n\n",
        ])
        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            res = self._client().chat_stream([{"role": "user", "content": "hi"}])

        self.assertIsNone(res.error)
        self.assertEqual(res.finish_reason, "")
        self.assertEqual(res.content, "Hello world")

    def test_complete_sse_stream_with_finish_reason_only(self) -> None:
        fake_resp = _FakeSSEResponse([
            _sse_chunk(content="Done"),
            _sse_chunk(finish_reason="stop"),
        ])
        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            res = self._client().chat_stream([{"role": "user", "content": "hi"}])

        self.assertIsNone(res.error)
        self.assertEqual(res.finish_reason, "stop")
        self.assertEqual(res.content, "Done")

    def test_complete_sse_stream_with_finish_reason_and_done(self) -> None:
        fake_resp = _FakeSSEResponse([
            _sse_chunk(content="Answer"),
            _sse_chunk(finish_reason="length"),
            b"data: [DONE]\n\n",
        ])
        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            res = self._client().chat_stream([{"role": "user", "content": "hi"}])

        self.assertIsNone(res.error)
        self.assertEqual(res.finish_reason, "length")
        self.assertEqual(res.content, "Answer")

    def test_http_error_preserved_not_overwritten(self) -> None:
        http_err = urllib.error.HTTPError(
            url="http://127.0.0.1:8080/v1/chat/completions",
            code=500,
            msg="Internal Server Error",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"SegmentRows"}'),
        )
        with mock.patch("urllib.request.urlopen", side_effect=http_err):
            res = self._client().chat_stream([{"role": "user", "content": "hi"}])

        self.assertIsNotNone(res.error)
        assert res.error is not None
        self.assertTrue(res.error.startswith("HTTP 500:"))
        self.assertIn("SegmentRows", res.error)

    def test_midstream_network_exception_preserves_error_and_partial_content(self) -> None:
        fake_resp = _FakeSSEResponse(
            [_sse_chunk(content="Before reset")],
            raise_after=ConnectionResetError("peer reset"),
        )
        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            res = self._client().chat_stream([{"role": "user", "content": "hi"}])

        self.assertIsNotNone(res.error)
        assert res.error is not None
        self.assertIn("ConnectionResetError", res.error)
        self.assertNotEqual(res.error, "incomplete_sse_stream")
        self.assertEqual(res.content, "Before reset")


class TestMathEvaluator(unittest.TestCase):
    def test_norm_math_str_strips_latex_spacing_before_ascii_spaces(self) -> None:
        self.assertEqual(_norm_math_str(r"42\ "), "42")
        self.assertEqual(_norm_math_str(r"12\ \text{cm}"), "12cm")
        self.assertEqual(_norm_math_str(r"1\;+\;2"), "1+2")
        self.assertEqual(_norm_math_str(r"1\:2"), "12")
        self.assertEqual(_norm_math_str(r"3\quad 4"), "34")
        self.assertEqual(_norm_math_str(r"3\qquad 4"), "34")
        self.assertEqual(_norm_math_str(r"1\,000"), "1000")
        self.assertEqual(_norm_math_str(r"5\!"), "5")
        self.assertEqual(
            _norm_math_str(r"\left(3,\ \frac{\pi}{2}\right)"),
            _norm_math_str(r"\left( 3, \frac{\pi}{2} \right)"),
        )

    def test_grade_math_latex_spacing_macros(self) -> None:
        cases = [
            (r"\boxed{42\ }", "42"),
            (r"\boxed{ 42\  }", "42"),
            (r"\boxed{12\ \text{cm}}", "12 cm"),
            (r"\boxed{12\;\text{cm}}", "12 cm"),
            (r"\boxed{12\:\text{cm}}", "12 cm"),
            (r"\boxed{12\quad\text{cm}}", "12 cm"),
            (r"\boxed{12\qquad\text{cm}}", "12 cm"),
            (r"\boxed{\left(3,\ \frac{\pi}{2}\right)}", r"\left( 3, \frac{\pi}{2} \right)"),
        ]
        for ans, exp in cases:
            with self.subTest(ans=ans, exp=exp):
                ok, score, _ = grade_math(ans, exp)
                self.assertTrue(ok)
                self.assertEqual(score, 1.0)

    def test_grade_math_trailing_degree_symbols_when_expected_numeric(self) -> None:
        for pred in (
            r"\boxed{120^\circ}",
            r"\boxed{120^{\circ}}",
            r"\boxed{120\circ}",
            r"\boxed{120\degree}",
            r"\boxed{120°}",
            r"\boxed{120 ^ { \circ }}",
            r"\boxed{120\ ^\circ}",
            r"\boxed{120^\circ\ }",
            r"\boxed{120.0^\circ}",
            r"\boxed{\frac{360}{3}^\circ}",
        ):
            with self.subTest(pred=pred):
                ok, score, _ = grade_math(pred, "120")
                self.assertTrue(ok)
                self.assertEqual(score, 1.0)

        self.assertTrue(grade_math(r"\boxed{46^\circ}", "46")[0])
        self.assertFalse(grade_math(r"\boxed{121^\circ}", "120")[0])

    def test_grade_math_non_numeric_expected_preserves_degree_and_circ(self) -> None:
        self.assertTrue(grade_math(r"\boxed{f \circ g}", r"f \circ g")[0])
        self.assertFalse(grade_math(r"\boxed{x^\circ}", "x")[0])
        self.assertFalse(grade_math(r"\boxed{x^{\circ}}", "x")[0])
        self.assertFalse(grade_math(r"\boxed{x\circ}", "x")[0])
        self.assertFalse(grade_math(r"\boxed{x\degree}", "x")[0])
        self.assertFalse(grade_math(r"\boxed{x°}", "x")[0])
        self.assertFalse(grade_math(r"\boxed{120}", r"120^\circ")[0])
        self.assertTrue(grade_math(r"\boxed{120^\circ}", r"120^\circ")[0])

    def test_existing_coding_and_mcq_graders_unchanged(self) -> None:
        ok, _, _ = grade_coding(
            "```python\ndef add(a, b):\n    return a + b\n```",
            {"type": "python_assert", "tests": "assert add(2, 3) == 5"},
        )
        self.assertTrue(ok)
        self.assertTrue(grade_mcq("Final answer: (C)", "C")[0])
        self.assertFalse(grade_mcq("Final answer: (A)", "C")[0])


class TestReceiptForensicDiagnostics(unittest.TestCase):
    def test_clip_text_snippet_bounds_length_and_keeps_head_and_tail(self) -> None:
        short = "short response"
        self.assertEqual(_clip_text_snippet(short), short)

        long_text = "HEAD_" + ("x" * 5000) + "_TAIL_LOOP"
        clipped = _clip_text_snippet(long_text, max_chars=RESPONSE_SNIPPET_MAX_CHARS)
        self.assertLessEqual(len(clipped), RESPONSE_SNIPPET_MAX_CHARS)
        self.assertTrue(clipped.startswith("HEAD_"))
        self.assertTrue(clipped.endswith("_TAIL_LOOP"))
        self.assertIn("...[truncated ", clipped)

    def test_receipt_preserves_snippet_finish_reason_and_error(self) -> None:
        task = BenchTask(
            id="math_test_01",
            category="reasoning",
            sub_category="math500",
            source="unit-test",
            messages=[{"role": "user", "content": "What is 60 + 60?"}],
            expected={"type": "math_boxed", "answer": "120"},
            max_tokens=256,
        )

        class _StubClient:
            def __init__(self, result: ChatResult) -> None:
                self._result = result

            def chat_stream(self, **_kwargs) -> ChatResult:
                return self._result

        # Normal failure case (bounded snippet + finish_reason serialized in JSON receipt)
        long_reasoning = "step " * 1000
        res_fail = ChatResult(
            content=r"Therefore \boxed{99}.",
            reasoning=long_reasoning,
            finish_reason="stop",
            prompt_tokens=20,
            completion_tokens=400,
            ttft_s=0.1,
            total_s=1.0,
            decode_tps=400.0,
        )
        outcome_fail = run_and_grade_task(_StubClient(res_fail), task)  # type: ignore[arg-type]
        self.assertFalse(outcome_fail.passed)
        self.assertEqual(outcome_fail.finish_reason, "stop")
        self.assertIsNone(outcome_fail.error)
        self.assertLessEqual(len(outcome_fail.response_snippet), RESPONSE_SNIPPET_MAX_CHARS)
        self.assertIn(r"\boxed{99}", outcome_fail.response_snippet)

        # Incomplete SSE stream error case
        res_err = ChatResult(
            content="Partial truncated answer before drop",
            finish_reason="",
            error="incomplete_sse_stream",
            prompt_tokens=20,
            completion_tokens=12,
            ttft_s=0.1,
            total_s=0.4,
            decode_tps=30.0,
        )
        outcome_err = run_and_grade_task(_StubClient(res_err), task)  # type: ignore[arg-type]
        self.assertFalse(outcome_err.passed)
        self.assertFalse(outcome_err.completed)
        self.assertEqual(outcome_err.error, "incomplete_sse_stream")
        self.assertEqual(outcome_err.finish_reason, "")
        self.assertEqual(outcome_err.response_snippet, "Partial truncated answer before drop")

        # Verify JSON serialization via summarize_quality
        summary = summarize_quality([outcome_fail, outcome_err])
        serialized = json.loads(json.dumps(summary))
        self.assertEqual(serialized["overall"]["error_count"], 1)
        self.assertEqual(len(serialized["outcomes"]), 2)
        o0, o1 = serialized["outcomes"]
        self.assertEqual(o0["finish_reason"], "stop")
        self.assertIsNone(o0["error"])
        self.assertIn(r"\boxed{99}", o0["response_snippet"])
        self.assertEqual(o1["finish_reason"], "")
        self.assertEqual(o1["error"], "incomplete_sse_stream")
        self.assertEqual(o1["response_snippet"], "Partial truncated answer before drop")

    def test_format_response_snippet_includes_tool_calls(self) -> None:
        res = ChatResult(
            tool_calls=[{"id": "call_0", "type": "function", "function": {"name": "ping", "arguments": "{}"}}],
            finish_reason="tool_calls",
        )
        snip = _format_response_snippet(res)
        self.assertIn("[tool_calls]", snip)
        self.assertIn("ping", snip)


if __name__ == "__main__":
    unittest.main()
