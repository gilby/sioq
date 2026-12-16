"""
sioq-bench: Real-World Quality & Performance Benchmark Suite for SiOQ and OpenAI-compatible LLM servers.

Profiles:
  - lite (<10 min): 62 real generative tasks (Coding, Tool/JSON, Math/GPQA, RULER 8K/32K, IFEval)
                    + decode (c=1), concurrent (c=4), prefill (pp2K/pp8K), health & /metrics telemetry.
  - full (~60 min): 300 real generative tasks (LiveCodeBench + Repo-Diff, BFCL multi-turn + JSON Schema,
                    MATH-500 + AIME + GPQA, RULER 8K..128K + LongBench v2, IFEval)
                    + full perf ladder (c=1/2/4/8, pp2K..pp64K, prefix-cache, DynaMoE multi-turn warmup).
"""

__version__ = "1.0.0"
