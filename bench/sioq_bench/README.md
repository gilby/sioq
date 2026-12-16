# `sioq-bench` — Real-World Quality & Performance Benchmark Suite

A zero-dependency, reproducible, OpenAI-API-compatible benchmark suite built to measure **how people actually use local LLMs** — across coding, multi-turn agentic tool use, untruncated reasoning, real long-context retrieval, strict instruction following, health/degeneracy, and full serving performance.

Works identically against any OpenAI-compatible inference engine (**TensorFold**, **vLLM**, **SGLang**, **llama.cpp**, **MLX**, **ExLlamaV3**, etc.) serving **SiOQ**, any other quantization format, or **BF16** baselines.

## Profiles

| Profile | Target Wall Time | Quality Tasks (`Equal-Category Macro`) | Performance & Health |
|---|---|---|---|
| **`lite`** | **`< 10 min`** *(at `c=4`)* | **`62` generative tasks:** `12` Coding (`10` LiveCodeBench + `2` Repo-Diff) · `16` Agentic Tools & Strict JSON (`4` single, `3` parallel, `2` no-call, `3` 2-turn stateful, `4` JSON Schema) · `16` Reasoning (`10` MATH-500 + `6` GPQA Diamond, `4K` max tok) · `6` RULER (`3×8K`, `3×32K`) · `12` IFEval | `c=1` decode (`code`/`chat`/`math`, ITL p50/p95) · `c=4` distinct & shared-prefix · `pp2K` + `pp8K` + `8K` prefix-cache hit · `T=0` determinism · `/metrics` VRAM / spec-accept / DynaMoE hit telemetry · Truncation, unclosed `<think>`, and repetition-loop rates |
| **`full`** | **`~ 60 min`** *(at `c=4`)* | **`300` generative tasks:** `60` Coding (`48` LiveCodeBench + `12` Repo-Diff) · `80` Agentic Tools & JSON (`20` single, `16` parallel, `12` no-call, `16` multi-turn, `16` JSON Schema) · `80` Reasoning (`40` MATH-500 + `10` AIME + `30` GPQA Diamond, `8K` max tok) · `32` Long Context (`6×8K`, `6×32K`, `6×64K`, `4×128K` RULER + `10` LongBench v2) · `48` IFEval | `c=1` (`512` tok × 2 repeats) · `c=2/4/8` scaling · `pp2K/8K/32K/64K` ladder + prefix cache · 5-turn DynaMoE session warmup curve · Full health & `/metrics` telemetry |

## Quick Start

```bash
# 1. Verify all evaluators offline
./sioq/bench/sioq-bench self-test

# 2. Download & pin standardized HF splits (~15 seconds, cached in ~/.cache/sioq-bench)
./sioq/bench/sioq-bench prepare

# 3. Quick <10-minute iteration run
./sioq/bench/sioq-bench run \
  --url http://127.0.0.1:8080 \
  --label "Qwen4-35B-SiOQ-v095" \
  --profile lite \
  --max-context 131072 \
  --out results/qwen4_sioq_lite.json

# 4. Full ~60-minute release-grade run
./sioq/bench/sioq-bench run \
  --url http://127.0.0.1:8080 \
  --label "Qwen4-35B-SiOQ-v095-full" \
  --profile full \
  --max-context 131072 \
  --out results/qwen4_sioq_full.json

# 5. Side-by-side comparison table across models / quantizations / hardware
./sioq/bench/sioq-bench compare results/bf16.json results/sioq_static.json results/sioq_dynamoe.json
```

## Pairing with Exact Full-Vocab KL Fidelity

For R&D regressions against BF16 reference logits (assistant-only Equal-Domain Macro KL + Doc Median KL + HC Flips `p ≥ 0.90`), pair `sioq-bench` with `sioq/tools/eval_suite_kl.py`.
