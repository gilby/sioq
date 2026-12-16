"""Zero-dependency streaming OpenAI-compatible HTTP client + /metrics telemetry scraper."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ChatResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float = 0.0
    total_s: float = 0.0
    decode_s: float = 0.0
    decode_tps: float = 0.0
    prefill_tps: float = 0.0
    inter_token_latencies_ms: List[float] = field(default_factory=list)
    error: Optional[str] = None
    raw_chunks: int = 0

    @property
    def final_answer(self) -> str:
        """Return visible answer text with any inline <think>...</think> block stripped."""
        txt = self.content or ""
        if "</think>" in txt:
            txt = txt.split("</think>", 1)[1]
        elif "<think>" in txt:
            # Unclosed thinking trace
            txt = ""
        return txt.strip()

    @property
    def has_unclosed_think(self) -> bool:
        txt = self.content or ""
        if "<think>" in txt and "</think>" not in txt:
            return True
        if self.reasoning and not (self.content or "").strip() and not self.tool_calls:
            return True
        return False


class OpenAIClient:
    """Minimal, thread-safe streaming OpenAI API client using Python stdlib only."""

    def __init__(
        self,
        base_url: str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 300.0,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.api_root = self.base_url
            self.server_root = self.base_url[:-3]
        else:
            self.api_root = self.base_url + "/v1"
            self.server_root = self.base_url
        self.api_key = api_key or ""
        self.timeout_s = timeout_s
        self.extra_body = dict(extra_body or {})
        self.model = model or self.discover_model()

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def discover_model(self) -> str:
        req = urllib.request.Request(f"{self.api_root}/models", headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("data", [])
                if models:
                    return str(models[0].get("id", "default"))
        except Exception:
            pass
        return "default"

    def health(self) -> Dict[str, Any]:
        for path in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(f"{self.server_root}{path}", headers=self._headers())
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    try:
                        return {"ok": True, "endpoint": path, "data": json.loads(body)}
                    except Exception:
                        return {"ok": True, "endpoint": path, "raw": body[:256]}
            except Exception:
                continue
        return {"ok": False}

    def scrape_metrics(self) -> Dict[str, float]:
        """Parse Prometheus /metrics if exposed (TensorFold / vLLM / llama.cpp)."""
        out: Dict[str, float] = {}
        try:
            req = urllib.request.Request(f"{self.server_root}/metrics")
            with urllib.request.urlopen(req, timeout=5) as resp:
                text = resp.read().decode("utf-8", errors="replace")
        except Exception:
            return out
        pat = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$")
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            m = pat.match(line.strip())
            if m:
                try:
                    out[m.group(1)] = float(m.group(2))
                except ValueError:
                    pass
        return out

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = 42,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        stop: Optional[List[str]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> ChatResult:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if seed is not None:
            payload["seed"] = seed
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if stop:
            payload["stop"] = stop
        if response_format:
            payload["response_format"] = response_format
        payload.update(self.extra_body)

        res = ChatResult()
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_root}/chat/completions",
            data=body,
            headers=self._headers(),
            method="POST",
        )

        t0 = time.perf_counter()
        t_first: Optional[float] = None
        t_prev: Optional[float] = None
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tc_accum: Dict[int, Dict[str, Any]] = {}
        saw_done = False

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        evt = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = evt.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens"):
                            res.prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens"):
                            res.completion_tokens = int(usage["completion_tokens"])

                    choices = evt.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    fr = c0.get("finish_reason")
                    if fr is not None and str(fr).strip():
                        res.finish_reason = str(fr).strip()
                    delta = c0.get("delta") or {}

                    tok_emitted = False
                    dc = delta.get("content")
                    if dc:
                        content_parts.append(dc)
                        tok_emitted = True
                    dr = delta.get("reasoning_content") or delta.get("reasoning")
                    if dr:
                        reasoning_parts.append(dr)
                        tok_emitted = True
                    dtcs = delta.get("tool_calls")
                    if dtcs:
                        tok_emitted = True
                        for tc in dtcs:
                            idx = int(tc.get("index", 0))
                            slot = tc_accum.setdefault(
                                idx,
                                {"id": tc.get("id", f"call_{idx}"), "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += fn["arguments"]

                    if tok_emitted:
                        now = time.perf_counter()
                        res.raw_chunks += 1
                        if t_first is None:
                            t_first = now
                        elif t_prev is not None:
                            res.inter_token_latencies_ms.append((now - t_prev) * 1000.0)
                        t_prev = now
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            res.error = f"HTTP {e.code}: {err_body or e.reason}"
            res.total_s = time.perf_counter() - t0
            return res
        except Exception as e:
            res.content = "".join(content_parts)
            res.reasoning = "".join(reasoning_parts)
            res.tool_calls = [tc_accum[k] for k in sorted(tc_accum.keys())]
            res.error = f"{type(e).__name__}: {e}"
            res.total_s = time.perf_counter() - t0
            return res

        t_end = time.perf_counter()
        res.content = "".join(content_parts)
        res.reasoning = "".join(reasoning_parts)
        res.tool_calls = [tc_accum[k] for k in sorted(tc_accum.keys())]
        res.total_s = t_end - t0
        if not res.error and not saw_done and not res.finish_reason:
            res.error = "incomplete_sse_stream"
        if t_first is not None:
            res.ttft_s = t_first - t0
            res.decode_s = max(t_end - t_first, 1e-6)
        else:
            res.ttft_s = res.total_s
            res.decode_s = 0.0

        # Estimate tokens if server omitted usage
        if res.completion_tokens <= 0:
            res.completion_tokens = max(res.raw_chunks, 1 if (res.content or res.reasoning or res.tool_calls) else 0)
        if res.prompt_tokens <= 0:
            char_est = sum(len(str(m.get("content", ""))) for m in messages)
            res.prompt_tokens = max(1, char_est // 4)

        if res.completion_tokens > 1 and res.decode_s > 0:
            res.decode_tps = (res.completion_tokens - 1) / res.decode_s
        elif res.completion_tokens == 1 and res.total_s > 0:
            res.decode_tps = 1.0 / res.total_s
        if res.prompt_tokens > 0 and res.ttft_s > 0:
            res.prefill_tps = res.prompt_tokens / res.ttft_s
        return res


def extract_telemetry_delta(before: Dict[str, float], after: Dict[str, float]) -> Dict[str, Any]:
    """Extract TensorFold / vLLM / DynaMoE / speculative telemetry deltas from Prometheus scrapes."""
    summary: Dict[str, Any] = {}
    if not after:
        return summary

    def find_first(substrs: Tuple[str, ...], d: Dict[str, float]) -> Optional[float]:
        for s in substrs:
            for k, v in d.items():
                if s in k.lower():
                    return v
        return None

    # Peak/current memory
    mem = find_first(("gpu_memory_used", "wired_bytes", "resident_bytes", "vram_used", "memory_used_bytes"), after)
    if mem is not None:
        summary["memory_gib"] = round(mem / (1024**3) if mem > 1e6 else mem, 3)

    # Speculative acceptance
    acc = find_first(("spec_accepted", "draft_accepted", "mtp_accepted"), after)
    att = find_first(("spec_drafted", "draft_tokens", "mtp_drafted", "spec_proposed"), after)
    acc0 = find_first(("spec_accepted", "draft_accepted", "mtp_accepted"), before) or 0.0
    att0 = find_first(("spec_drafted", "draft_tokens", "mtp_drafted", "spec_proposed"), before) or 0.0
    if acc is not None and att is not None and (att - att0) > 0:
        summary["spec_accept_rate"] = round((acc - acc0) / (att - att0), 4)

    # DynaMoE hit rate / promotions / errors
    dh = find_first(("dynamoe_hits", "hot_hits"), after)
    dt = find_first(("dynamoe_total", "hot_total", "dynamoe_lookups"), after)
    dh0 = find_first(("dynamoe_hits", "hot_hits"), before) or 0.0
    dt0 = find_first(("dynamoe_total", "hot_total", "dynamoe_lookups"), before) or 0.0
    if dh is not None and dt is not None and (dt - dt0) > 0:
        summary["dynamoe_hit_rate"] = round((dh - dh0) / (dt - dt0), 4)
    derr = find_first(("dynamoe_errors", "pread_errors"), after)
    if derr is not None:
        summary["dynamoe_errors"] = int(derr)

    return summary
