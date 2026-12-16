#!/usr/bin/env python3
"""
SIOQ v0.5 Concurrency-First ILP Residency Planner, HeatAlloc & Drafter Optimizer.

Zero third-party dependencies (pure Python 3 standard library).
Encodes exact hardware measurements (M5 Pro / Max / Ultra), binary GiB model
ledgers (GLM-5.3-Flash, DeepSeek-V4.1-Flash, Qwen3.8-27B), CSA2 1M KV math,
cache-conditioned T_fleet(c, h) scoring, tail-protected HeatAlloc optimization,
and speculative drafter sizing/bandwidth optimization.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

GIB = 1024.0 ** 3
DEFAULT_SHARD_CAP_GIB = 16.0


# =============================================================================
# 1. Verified Apple M5 Hardware SKU Database (Pass 3 Measured)
# =============================================================================

@dataclass(frozen=True)
class SkuSpec:
    name: str
    gpu_cores: int
    bandwidth_gbs: float
    ram_gib: float
    wired_limit_gib: float
    requires_wired_tuning: bool
    # Measured Metal 4.1 matmul2d throughput (TFLOPS / TOPS) at 16r & 64r streamed
    tf_fp4_16r: float
    tf_trellis3_16r: float
    tf_trellis2_16r: float
    tf_int8_p3_16r: float
    tf_int8_p3_64r_stream: float
    tf_int8_p3_64r_cached: float
    # Measured 16r byte-rate GB/s for trellis tiers
    bw_trellis4_16r_gbs: float
    bw_trellis3_16r_gbs: float
    bw_trellis2_16r_gbs: float
    ane_prompt_mlp_opt_in: bool = False
    layout_abi: str = "nax"
    payload_align_bytes: int = 16384

    @property
    def max_buffer_gib(self) -> float:
        """macOS Metal maxBufferLength = 75% of recommendedMaxWorkingSetSize."""
        return 0.75 * self.wired_limit_gib

    @property
    def recommended_shard_cap_gib(self) -> float:
        return min(DEFAULT_SHARD_CAP_GIB, self.max_buffer_gib)


SKUS: Dict[str, SkuSpec] = {
    "M5_PRO_64": SkuSpec(
        name="M5_PRO_64",
        gpu_cores=20,
        bandwidth_gbs=307.2,
        ram_gib=64.0,
        wired_limit_gib=56.0,
        requires_wired_tuning=True,
        tf_fp4_16r=18.7,
        tf_trellis3_16r=23.8,
        tf_trellis2_16r=26.1,
        tf_int8_p3_16r=18.8,
        tf_int8_p3_64r_stream=51.7,
        tf_int8_p3_64r_cached=57.0,
        bw_trellis4_16r_gbs=287.0,
        bw_trellis3_16r_gbs=279.0,
        bw_trellis2_16r_gbs=204.0,
        ane_prompt_mlp_opt_in=True,
    ),
    "M5_MAX_128": SkuSpec(
        name="M5_MAX_128",
        gpu_cores=40,
        bandwidth_gbs=614.4,
        ram_gib=128.0,
        wired_limit_gib=116.0,
        requires_wired_tuning=True,
        tf_fp4_16r=33.3,
        tf_trellis3_16r=43.0,
        tf_trellis2_16r=49.5,
        tf_int8_p3_16r=34.5,
        tf_int8_p3_64r_stream=94.0,
        tf_int8_p3_64r_cached=103.5,
        bw_trellis4_16r_gbs=515.0,
        bw_trellis3_16r_gbs=504.0,
        bw_trellis2_16r_gbs=387.0,
    ),
    "M5_ULTRA_256": SkuSpec(
        name="M5_ULTRA_256",
        gpu_cores=80,
        bandwidth_gbs=1229.0,
        ram_gib=256.0,
        wired_limit_gib=243.2,
        requires_wired_tuning=True,
        tf_fp4_16r=57.5,
        tf_trellis3_16r=72.1,
        tf_trellis2_16r=88.9,
        tf_int8_p3_16r=61.4,
        tf_int8_p3_64r_stream=174.3,
        tf_int8_p3_64r_cached=217.4,
        bw_trellis4_16r_gbs=895.0,
        bw_trellis3_16r_gbs=845.0,
        bw_trellis2_16r_gbs=695.0,
    ),
    "M5_ULTRA_512": SkuSpec(
        name="M5_ULTRA_512",
        gpu_cores=80,
        bandwidth_gbs=1229.0,
        ram_gib=512.0,
        wired_limit_gib=480.0,
        requires_wired_tuning=False,
        tf_fp4_16r=57.5,
        tf_trellis3_16r=72.1,
        tf_trellis2_16r=88.9,
        tf_int8_p3_16r=61.4,
        tf_int8_p3_64r_stream=174.3,
        tf_int8_p3_64r_cached=217.4,
        bw_trellis4_16r_gbs=895.0,
        bw_trellis3_16r_gbs=845.0,
        bw_trellis2_16r_gbs=695.0,
    ),
    "DGX_SPARK_GB10": SkuSpec(
        name="DGX_SPARK_GB10",
        gpu_cores=48,
        bandwidth_gbs=273.0,
        ram_gib=121.63,
        wired_limit_gib=99.7,
        requires_wired_tuning=False,
        tf_fp4_16r=78.8,
        tf_trellis3_16r=65.0,
        tf_trellis2_16r=72.0,
        tf_int8_p3_16r=80.0,
        tf_int8_p3_64r_stream=126.7,
        tf_int8_p3_64r_cached=126.7,
        bw_trellis4_16r_gbs=235.0,
        bw_trellis3_16r_gbs=225.0,
        bw_trellis2_16r_gbs=200.0,
        layout_abi="sm12x",
        payload_align_bytes=4096,
    ),
    "STRIX_HALO_128": SkuSpec(
        name="STRIX_HALO_128",
        gpu_cores=40,
        bandwidth_gbs=256.0,
        ram_gib=122.7,
        wired_limit_gib=110.0,
        requires_wired_tuning=False,
        tf_fp4_16r=35.0,
        tf_trellis3_16r=55.0,
        tf_trellis2_16r=60.0,
        tf_int8_p3_16r=59.0,
        tf_int8_p3_64r_stream=95.0,
        tf_int8_p3_64r_cached=118.0,
        bw_trellis4_16r_gbs=225.9,
        bw_trellis3_16r_gbs=215.0,
        bw_trellis2_16r_gbs=195.0,
        layout_abi="gfx115x",
        payload_align_bytes=4096,
    ),
}


# =============================================================================
# 2. Quarter-Step Trellis Rate Table & Byte-Rate Efficiency (Pass 2 & 3)
# =============================================================================

@dataclass(frozen=True)
class RateSpec:
    bpw: float
    rate_q4: int
    pattern: Tuple[int, int, int, int]
    group_bytes: int
    snr_ring128_16b_db: float
    snr_ring128_12b_db: float
    snr_open_16b_db: float
    # Fraction of 4-bit trellis byte-rate retained at 16 rows on M5 Ultra
    byte_rate_rel_4b: float
    tile_scale_bpw: float = 0.001

    @property
    def effective_bpw(self) -> float:
        return self.bpw + self.tile_scale_bpw


RATES: Dict[float, RateSpec] = {
    1.50: RateSpec(1.50, 6,  (1, 2, 1, 2), 768,   8.65,  8.45,  8.72, 0.6500),
    1.75: RateSpec(1.75, 7,  (1, 2, 2, 2), 896,  10.12,  9.90, 10.20, 0.7150),
    2.00: RateSpec(2.00, 8,  (2, 2, 2, 2), 1024, 11.60, 11.35, 11.67, 0.7765),
    2.25: RateSpec(2.25, 9,  (2, 2, 2, 3), 1152, 13.07, 12.81, 13.15, 0.8400),
    2.50: RateSpec(2.50, 10, (2, 3, 2, 3), 1280, 14.56, 14.24, 14.64, 0.8950),
    2.75: RateSpec(2.75, 11, (2, 3, 3, 3), 1408, 16.05, 15.72, 16.14, 0.9250),
    3.00: RateSpec(3.00, 12, (3, 3, 3, 3), 1536, 17.54, 17.13, 17.60, 0.9441),
    3.25: RateSpec(3.25, 13, (3, 3, 3, 4), 1664, 19.01, 18.52, 19.06, 0.9600),
    3.50: RateSpec(3.50, 14, (3, 4, 3, 4), 1792, 20.44, 20.02, 20.49, 0.9750),
    4.00: RateSpec(4.00, 16, (4, 4, 4, 4), 2048, 23.41, 22.79, 23.45, 1.0000),
    5.00: RateSpec(5.00, 20, (5, 5, 5, 5), 2560, 29.10, 28.40, 29.15, 1.0000),
}

# Measured v0.9.7 Probe 0.4 cold-DRAM M=1 CPT-I8 stripe32 decode latency (ns/stripe, DeepSeek-V4.1 w2 5120x2304).
# Notice odd fractional rates (9, 11, 13) break 64B/128B coalesced vector loads on GB10:
#   r=12 (3.00b, 8.3 ns) is 15.3% FASTER than r=11 (2.75b, 9.8 ns)!
#   r=14 (3.50b, 9.5 ns) is  9.5% FASTER than r=13 (3.25b, 10.5 ns)!
CPT_STRIPE32_NS_PER_STRIPE: Dict[str, Dict[int, float]] = {
    "M5_ULTRA_512":   {8: 11.4, 10: 11.4, 12: 11.5, 14: 11.4, 16: 11.3},
    "M5_ULTRA_256":   {8: 11.4, 10: 11.4, 12: 11.5, 14: 11.4, 16: 11.3},
    "M5_MAX_128":     {8: 13.3, 10: 13.3, 12: 13.8, 14: 13.4, 16: 14.1},
    "DGX_SPARK_GB10": {8: 6.9, 9: 7.7, 10: 7.9, 11: 9.8, 12: 8.3, 13: 10.5, 14: 9.5, 16: 10.1},
}

# Byte-aligned fast trellis rates supported natively by W3 Metal/CUDA/HIP fast kernels
BYTE_ALIGNED_RATES_Q4: Tuple[int, ...] = (8, 10, 12, 14, 16)


def snap_byte_aligned_rate_q4(rate_q4: int, sku_key: str = "DGX_SPARK_GB10", optimize: str = "both") -> int:
    """Snap odd fractional trellis rate_q4 to its faster, higher-quality byte-aligned neighbor when net-positive.

    Under `--optimize speed|both`, odd rates (9, 11, 13) incur unaligned scalar loads & bit-straddling
    shifts that make them SLOWER than even neighbors (+15% slower at 11 vs 12 on GB10). Snapping up to
    the next even rate (11->12, 13->14) wins BOTH speed and quality.
    """
    if optimize.lower() == "quality" or rate_q4 in BYTE_ALIGNED_RATES_Q4 or rate_q4 < 8 or rate_q4 > 16:
        return rate_q4
    table = CPT_STRIPE32_NS_PER_STRIPE.get(sku_key, CPT_STRIPE32_NS_PER_STRIPE["DGX_SPARK_GB10"])
    cur_ns = table.get(rate_q4)
    up = rate_q4 + 1
    up_ns = table.get(up)
    if cur_ns is not None and up_ns is not None and up_ns <= cur_ns * 1.03:
        return up
    if (rate_q4 & 1) == 1 and up in BYTE_ALIGNED_RATES_Q4:
        return up
    return rate_q4


# L0 lossless MXFP4 effective bpw with Top-3 popcount UE8M0 scale packer:
# 4.000 bpw codes + 0.072 bpw packed UE8M0 (4.67 GiB over 557.172B weights)
L0_MXFP4_PACKED_BPW = 4.0720


def params_b_to_gib(params_billions: float, bpw: float) -> float:
    """Exact binary GiB for `params_billions` * 1e9 weights at `bpw` bits/weight."""
    return (params_billions * 1e9 * bpw) / (8.0 * GIB)


# =============================================================================
# 3. Exact Model Database (sizes.out + M5-METAL-QUANT-PLAN.md v0.5)
# =============================================================================

@dataclass(frozen=True)
class ModelSpec:
    name: str
    is_moe: bool
    num_moe_layers: int
    experts_per_layer: int
    active_experts_topk: int
    routed_expert_params_b: float         # Backbone routed experts (billions)
    mtp_expert_params_b: float            # DSpark MTP routed experts (billions)
    non_expert_gib: float                 # Lossless full non-expert (incl. vision if any)
    non_expert_text_only_gib: float       # Text-only non-expert
    engram_fp8_gib: float                 # Raw FP8 Engram tables (binary GiB)
    engram_e8m0_gib: float                # Raw E8M0 Engram scales (binary GiB)
    kv_type: str                          # "gqa_hybrid" | "csa2" | "gqa_dense"
    kv_per_128k_seat_gib: float           # Approximate KV per 128K seat (for non-CSA2)
    dense_trunk_params_b: float           # For dense models (e.g. Qwen3.8-27B)
    protected_layers: Tuple[int, ...]     # Layer indices protected from <= 2b (e.g. L15, L35-39)
    # Measured baseline decode T(R) = trunk_ms + row_ms * R and prefill tok/s on M5 Ultra
    base_ultra_trunk_ms: float
    base_ultra_expert_row_ms: float
    base_ultra_prefill_tps: float
    lm_head_bf16_gib: float


MODELS: Dict[str, ModelSpec] = {
    "GLM-5.3-Flash": ModelSpec(
        name="GLM-5.3-Flash",
        is_moe=True,
        num_moe_layers=43,
        experts_per_layer=288,
        active_experts_topk=8,
        routed_expert_params_b=304.41,
        mtp_expert_params_b=0.0,
        non_expert_gib=13.43,
        non_expert_text_only_gib=13.43,
        engram_fp8_gib=0.0,
        engram_e8m0_gib=0.0,
        kv_type="gqa_hybrid",
        kv_per_128k_seat_gib=2.52,
        dense_trunk_params_b=0.0,
        protected_layers=(15, 35, 36, 37, 38, 39, 40, 41, 42),
        base_ultra_trunk_ms=12.61,
        base_ultra_expert_row_ms=4.73,
        base_ultra_prefill_tps=1206.0,
        lm_head_bf16_gib=1.26,
    ),
    "DeepSeek-V4.1-Flash": ModelSpec(
        name="DeepSeek-V4.1-Flash",
        is_moe=True,
        num_moe_layers=40,
        experts_per_layer=384,
        active_experts_topk=8,
        routed_expert_params_b=543.582,   # 40 x 384 routed experts
        mtp_expert_params_b=13.590,       # 3 x 128 DSpark MTP experts
        non_expert_gib=10.45,             # Full lossless (incl. 0.90 GiB vision)
        non_expert_text_only_gib=9.55,    # Text-only lossless
        engram_fp8_gib=183.40,            # 196.93 GB = 183.40 GiB
        engram_e8m0_gib=5.72,             # 6.14 GB = 5.72 GiB
        kv_type="csa2",
        kv_per_128k_seat_gib=0.333,       # 128K = 1/8 of 2.67 GiB CSA2 1M KV
        dense_trunk_params_b=0.0,
        protected_layers=(15, 35, 36, 37, 38, 39),
        base_ultra_trunk_ms=14.20,
        base_ultra_expert_row_ms=5.10,
        base_ultra_prefill_tps=5800.0,
        lm_head_bf16_gib=1.32,
    ),
    "Qwen3.8-27B": ModelSpec(
        name="Qwen3.8-27B",
        is_moe=False,
        num_moe_layers=0,
        experts_per_layer=0,
        active_experts_topk=0,
        routed_expert_params_b=0.0,
        mtp_expert_params_b=0.0,
        non_expert_gib=0.0,
        non_expert_text_only_gib=0.0,
        engram_fp8_gib=0.0,
        engram_e8m0_gib=0.0,
        kv_type="gqa_dense",
        kv_per_128k_seat_gib=4.0,
        # 27B dense model whose quantized trunk weight footprint is 9.72 GiB @ 3.5 bpw
        dense_trunk_params_b=23.854,
        protected_layers=(),
        base_ultra_trunk_ms=7.90,
        base_ultra_expert_row_ms=0.0,
        base_ultra_prefill_tps=7400.0,
        lm_head_bf16_gib=1.55,
    ),
    "Flint-1.1": ModelSpec(
        name="Flint-1.1",
        is_moe=True,
        num_moe_layers=47,
        experts_per_layer=256,
        active_experts_topk=6,
        routed_expert_params_b=37.854,
        mtp_expert_params_b=0.0,
        non_expert_gib=2.65,
        non_expert_text_only_gib=2.65,
        engram_fp8_gib=0.0,
        engram_e8m0_gib=0.0,
        kv_type="swa_hybrid",
        kv_per_128k_seat_gib=3.42,
        dense_trunk_params_b=1.95,
        protected_layers=(0, 1, 44, 45, 46),
        base_ultra_trunk_ms=1.60,
        base_ultra_expert_row_ms=0.85,
        base_ultra_prefill_tps=18500.0,
        lm_head_bf16_gib=0.57,
    ),
    "Qwen4-35B-A3B": ModelSpec(
        name="Qwen4-35B-A3B",
        is_moe=True,
        num_moe_layers=40,
        experts_per_layer=128,
        active_experts_topk=8,
        routed_expert_params_b=31.0,
        mtp_expert_params_b=2.0,
        non_expert_gib=8.50,
        non_expert_text_only_gib=7.60,
        engram_fp8_gib=18.63,
        engram_e8m0_gib=0.0,
        kv_type="gdn_qsa_hybrid",
        kv_per_128k_seat_gib=0.65,
        dense_trunk_params_b=4.0,
        protected_layers=(0, 1, 37, 38, 39),
        base_ultra_trunk_ms=2.20,
        base_ultra_expert_row_ms=1.10,
        base_ultra_prefill_tps=15200.0,
        lm_head_bf16_gib=0.60,
    ),
    "Inkling-2-Mini": ModelSpec(
        name="Inkling-2-Mini",
        is_moe=True,
        num_moe_layers=24,
        experts_per_layer=64,
        active_experts_topk=6,
        routed_expert_params_b=18.5,
        mtp_expert_params_b=1.2,
        non_expert_gib=5.40,
        non_expert_text_only_gib=4.80,
        engram_fp8_gib=0.0,
        engram_e8m0_gib=0.0,
        kv_type="swa_global_loop",
        kv_per_128k_seat_gib=1.80,
        dense_trunk_params_b=6.7,
        protected_layers=(0, 1, 20, 21, 22, 23),
        base_ultra_trunk_ms=2.40,
        base_ultra_expert_row_ms=0.95,
        base_ultra_prefill_tps=14000.0,
        lm_head_bf16_gib=0.50,
    ),
}


# =============================================================================
# 4. Exact CSA2 1M KV Formula & Engram Compression Math
# =============================================================================

# Verified from TensorFold deepseek_v41/config.zig + kv.zig + rope.zig:
# 4 KV source layers {2, 8, 14, 20} at compression ratios {2, 2, 2, 1}:
# rows_per_tok = 1/2 + 1/2 + 1/2 + 1/1 = 2.5 rows/tok * 1,092 bytes/row = 2,730 B/tok.
CSA2_SOURCE_LAYERS = (2, 8, 14, 20)
CSA2_LAYER_RATIOS = (2, 2, 2, 1)
CSA2_BYTES_PER_ROW = 1092
CSA2_ROWS_PER_TOK = sum(1.0 / r for r in CSA2_LAYER_RATIOS)  # 2.5
CSA2_BYTES_PER_TOK = int(round(CSA2_ROWS_PER_TOK * CSA2_BYTES_PER_ROW))  # 2,730


def csa2_kv_gib(
    total_tokens: int = 1_048_576,
    num_seats: int = 1,
    include_overhead: bool = False,
) -> float:
    """
    Exact DeepSeek-V4.1 CSA2 KV cache size in binary GiB.
    Raw KV = 2,730 B/tok -> 2.6660 GiB (~2.67 GiB) per 1,048,576 tokens.
    When include_overhead=True, adds per-slot local windows, CED tails, RoPE,
    and scratch (~1.53 GiB at 1 seat up to ~4.63 GiB at 16 seats -> 4.2-7.3 GiB).
    """
    raw_kv = (total_tokens * CSA2_BYTES_PER_TOK) / GIB
    if not include_overhead:
        return raw_kv
    # Base RoPE/CED/scratch ~1.33 GiB + ~0.206 GiB per active slot window
    overhead = 1.33 + 0.206 * max(1, num_seats)
    return raw_kv + overhead


def engram_footprint_gib(
    model: ModelSpec,
    use_tans: bool = True,
    pack_e8m0: bool = True,
    tans_bits_per_byte: float = 6.525,
    tans_framing_overhead: float = 0.023,
) -> float:
    """
    Computes binary GiB of DeepSeek-V4.1 Engram tables.
    - Raw FP8 (183.40 GiB) + raw E8M0 (5.72 GiB) = 189.12 GiB.
    - Raw FP8 + packed E8M0 (~1.60 GiB, saving ~4.12 GiB) = 185.00 GiB.
    - Row-tANS FP8 (6.525 bits/B + ~2.3% row-framing/index = ~153.0 GiB)
      + packed E8M0 (~1.60 GiB) = ~154.6 GiB (within measured 153.6-156.0 GiB).
    """
    if model.engram_fp8_gib <= 0.0:
        return 0.0
    if use_tans:
        fp8_gib = model.engram_fp8_gib * (tans_bits_per_byte / 8.0) * (1.0 + tans_framing_overhead)
    else:
        fp8_gib = model.engram_fp8_gib
    if pack_e8m0:
        # Measured 0.901 bits/B entropy -> 2.24 bits/B with 2b codes + offsets + escapes (~1.60 GiB)
        e8m0_gib = model.engram_e8m0_gib * (1.60 / 5.72)
    else:
        e8m0_gib = model.engram_e8m0_gib
    return fp8_gib + e8m0_gib


# =============================================================================
# 5. Cache-Conditioned T_fleet(c, h) & S_fleet(c, h) Scorer
# =============================================================================

# Reference (w_dec, w_pre) time-split profiles from M5-METAL-QUANT-PLAN.md v5
WEIGHT_PROFILES: Dict[str, Tuple[float, float]] = {
    "interactive_75_25": (0.750, 0.250),
    "warm_cache_57_43":  (0.570, 0.430),  # Measured Apple M5 Ultra (256 GiB) GLM-5.3-Flash @ h = 78.4%
    "cold_cache_22_78":  (0.222, 0.778),  # Measured cache-cold GLM-5.3-Flash @ h = 0%
}


def compute_t_fleet(w_dec: float, s_dec: float, w_pre: float, s_pre: float) -> Tuple[float, float]:
    """
    Returns (T_fleet, S_fleet) where:
      T_fleet = w_dec / s_dec + w_pre / s_pre
      S_fleet = 1 / T_fleet
    s_dec and s_pre are speedups relative to baseline (1.0 = baseline).
    """
    if s_dec <= 0.0 or s_pre <= 0.0:
        raise ValueError("s_dec and s_pre must be strictly positive")
    t_fleet = (w_dec / s_dec) + (w_pre / s_pre)
    return t_fleet, 1.0 / t_fleet


def weight_split_from_cache_hit(h: float) -> Tuple[float, float]:
    """
    Derives (w_dec(h), w_pre(h)) from prompt-cache hit rate h in [0, 1],
    anchored exactly to measured Apple M5 Ultra (256 GiB) GLM-5.3-Flash endpoints:
      h = 0.000 -> (0.222, 0.778)  [ratio pre/dec = 3.5045]
      h = 0.784 -> (0.570, 0.430)  [ratio pre/dec = 0.7544 == (1-0.784)*3.5045!]
    """
    h_clamped = max(0.0, min(1.0, h))
    cold_pre_over_dec = 0.778 / 0.222  # 3.5045
    eff_pre_over_dec = (1.0 - h_clamped) * cold_pre_over_dec
    w_dec = 1.0 / (1.0 + eff_pre_over_dec)
    w_pre = 1.0 - w_dec
    return w_dec, w_pre


def score_fleet_profiles(s_dec: float, s_pre: float) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for name, (w_dec, w_pre) in WEIGHT_PROFILES.items():
        t_f, s_f = compute_t_fleet(w_dec, s_dec, w_pre, s_pre)
        out[name] = {
            "w_dec": w_dec,
            "w_pre": w_pre,
            "t_fleet": round(t_f, 4),
            "s_fleet": round(s_f, 4),
        }
    return out


# =============================================================================
# 6. HeatAlloc & Bit-Rate ILP Optimizer (Tail / L15 / w2 Protected)
# =============================================================================

@dataclass
class LayerBitAllocation:
    layer_idx: int
    tier: str                 # "L0_MXFP4" | "P1_RING128" | "P3_INT8"
    w1_w3_bpw: float          # gate_proj / up_proj bit-width
    w2_bpw: float             # down_proj (protected >= 2.25b or >= 2.5b)
    avg_bpw: float
    protected: bool
    reason: str


@dataclass
class PlanResult:
    plan_id: str
    model: str
    sku: str
    profile: str
    wired_limit_gib: float
    requires_wired_tuning: bool
    experts_gib: float
    mtp_gib: float
    non_expert_gib: float
    engram_ram_gib: float
    engram_nvme_gib: float
    gpu_resident_gib: float
    total_resident_gib: float
    wired_headroom_gib: float
    ram_headroom_gib: float
    fits_wired: bool
    shard_cap_gib: float
    num_shards: int
    avg_expert_bpw: float
    kv_frontier_note: str
    kv_reference_gib: float
    est_decode_speedup_r16: float
    est_prefill_speedup: float
    fleet_scores: Dict[str, Dict[str, float]]
    layer_allocations: List[LayerBitAllocation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def build_heatalloc_layers(
    model: ModelSpec,
    mix: List[Tuple[float, float, str]],
    protect_w2_min_bpw: float = 2.50,
    protect_tail_min_bpw: float = 2.50,
) -> List[LayerBitAllocation]:
    """
    Assigns per-layer bit rates from a target mix [(fraction, bpw, tier), ...]
    while strictly enforcing SIOQ v0.5 safety invariants:
      1. NEVER assign <= 2.0 bpw to final tail layers (e.g. L35-39) or layer 15.
      2. NEVER assign <= 2.0 bpw to down_proj (w2) on any protected layer.
      3. High-heat / protected layers receive the highest bit-width buckets first.
    """
    n = model.num_moe_layers
    if n <= 0:
        return []

    # Sort buckets descending by bpw so protected/hot layers get highest precision
    buckets = sorted(mix, key=lambda item: item[1], reverse=True)
    counts: List[int] = []
    assigned = 0
    for idx, (frac, _, _) in enumerate(buckets):
        if idx == len(buckets) - 1:
            cnt = max(0, n - assigned)
        else:
            cnt = int(round(frac * n))
            cnt = min(cnt, n - assigned)
        counts.append(cnt)
        assigned += cnt

    # Build priority order of layers: protected tail + L15 first, then early layers, then middle
    protected_set = set(model.protected_layers)
    tail_layers = sorted([l for l in protected_set if l >= n - 5], reverse=True)
    special_layers = sorted([l for l in protected_set if l < n - 5])
    early_layers = [l for l in range(min(4, n)) if l not in protected_set]
    mid_layers = [l for l in range(n) if l not in protected_set and l not in early_layers]
    priority_order = tail_layers + special_layers + early_layers + mid_layers

    # Expand bucket sequence
    bucket_seq: List[Tuple[float, str]] = []
    for (_, bpw, tier), cnt in zip(buckets, counts):
        bucket_seq.extend([(bpw, tier)] * cnt)
    while len(bucket_seq) < n:
        bucket_seq.append((buckets[-1][1], buckets[-1][2]))

    layer_map: Dict[int, LayerBitAllocation] = {}
    for layer_idx, (bpw, tier) in zip(priority_order, bucket_seq):
        is_prot = layer_idx in protected_set
        w13 = bpw
        w2 = bpw
        reason = "standard"
        if is_prot:
            if w13 <= 2.0:
                w13 = protect_tail_min_bpw
            if w2 <= 2.0:
                w2 = max(protect_w2_min_bpw, protect_tail_min_bpw)
            reason = "protected_tail" if layer_idx >= n - 5 else "protected_L15_post_engram"
        else:
            # Even on non-protected layers, ensure w2 is never lower than w13
            w2 = max(w2, w13)
        # w1, w3, w2 each 1/3 of MoE FFN parameters
        avg = (2.0 * w13 + w2) / 3.0
        layer_map[layer_idx] = LayerBitAllocation(
            layer_idx=layer_idx,
            tier=tier,
            w1_w3_bpw=w13,
            w2_bpw=w2,
            avg_bpw=round(avg, 4),
            protected=is_prot,
            reason=reason,
        )

    return [layer_map[i] for i in range(n)]


def estimate_moe_decode_speedup(
    model: ModelSpec,
    sku: SkuSpec,
    mix: List[Tuple[float, float, str]],
    concurrency_r: int = 16,
    decode_grouping: bool = True,
) -> float:
    """
    Estimates decode round speedup vs 4-bit baseline using Pass-3 measured byte rates
    (explicitly accounting for 2-bit's 77.6% byte-rate roof!) and optional decode
    row-by-expert grouping (+16% at R=16 on GLM-5.3-Flash).
    """
    if not model.is_moe:
        # Dense model: at R=16, P3 uniform-4b INT8 has 0% decode loss (1.0x vs 4b)
        return 1.0

    # Relative expert read time per row vs 4.0 bpw baseline
    rel_expert_time = 0.0
    for frac, bpw, tier in mix:
        if tier == "L0_MXFP4":
            rel_expert_time += frac * 1.0
        else:
            # Find nearest rate spec
            nearest = min(RATES.keys(), key=lambda r: abs(r - bpw))
            rspec = RATES[nearest]
            # time_ratio = (bpw / 4.0) / byte_rate_rel_4b
            rel_expert_time += frac * ((bpw / 4.0) / rspec.byte_rate_rel_4b)

    # Grouping factor at R=16: uniform 128-expert top-8 -> ~104.5/128 = 0.816 (18.4% saving)
    if decode_grouping and concurrency_r >= 4:
        e = model.experts_per_layer
        k = model.active_experts_topk
        expected_distinct = e * (1.0 - ((e - k) / e) ** concurrency_r)
        group_factor = expected_distinct / (concurrency_r * k)
    else:
        group_factor = 1.0

    scale_sku = 1229.0 / sku.bandwidth_gbs
    base_round = (model.base_ultra_trunk_ms + model.base_ultra_expert_row_ms * concurrency_r) * scale_sku
    new_round = (
        model.base_ultra_trunk_ms + model.base_ultra_expert_row_ms * concurrency_r * rel_expert_time * group_factor
    ) * scale_sku
    return base_round / new_round


def _effective_bpw_from_layers(layer_allocs: List[LayerBitAllocation]) -> float:
    """Computes realized mean effective bpw across post-floor layer allocations."""
    if not layer_allocs:
        return 0.0
    total = 0.0
    for la in layer_allocs:
        if la.tier == "L0_MXFP4":
            total += L0_MXFP4_PACKED_BPW
        else:
            total += la.avg_bpw + 0.001
    return total / len(layer_allocs)


def plan_configuration(
    model_name: str,
    sku_name: str,
    profile: str,
    use_engram_tans: bool = True,
    engram_in_ram: Optional[bool] = None,
    decode_grouping: bool = True,
) -> PlanResult:
    """
    Plans exact residency, shard count, layer allocation, KV headroom, and
    cache-conditioned T_fleet / S_fleet scores for (model, sku, profile).

    Supported profiles:
      - "L0"                  : Lossless native (FP8/MXFP4 + packed UE8M0)
      - "core_300"            : Uniform 3.00 bpw ring128 (17.54 dB SNR, default core)
      - "core_325"            : Uniform 3.25 bpw ring128 (max-quality ceiling)
      - "ram_fit"             : GLM-5.3-Flash 15%@4b + 35%@2.5b + 50%@2b (2.475 bpw)
      - "heatalloc_max_cache" : DSV4.1 15%@L0 + 45%@2.25b + 40%@2.0b (2.47 bpw avg w/ MTP)
      - "dense_350_p3"        : Qwen3.8-27B 3.5 bpw + P3 SWAR INT8 dense projections
    """
    model = MODELS[model_name]
    sku = SKUS[sku_name]
    warnings: List[str] = []
    if sku.requires_wired_tuning:
        warnings.append(
            f"{sku.name} requires sysctl iogpu.wired_limit_mb tuned to {sku.wired_limit_gib:.1f} GiB"
        )

    experts_gib = 0.0
    mtp_gib = 0.0
    non_expert_gib = model.non_expert_gib
    engram_ram_gib = 0.0
    engram_nvme_gib = 0.0
    avg_expert_bpw = 0.0
    layer_allocs: List[LayerBitAllocation] = []
    mix: List[Tuple[float, float, str]] = []
    est_prefill_speedup = 1.0
    kv_note = ""
    kv_ref_gib = 0.0

    if model_name == "GLM-5.3-Flash":
        if profile == "core_400":
            bpw_eff = RATES[4.00].effective_bpw  # 4.001 (22.35 dB SNR on 512 GiB M5 Ultra)
            experts_gib = params_b_to_gib(model.routed_expert_params_b, bpw_eff)
            avg_expert_bpw = 4.001
            mix = [(1.0, 4.00, "P1_RING128")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = 16.0 * model.kv_per_128k_seat_gib  # 40.32 GiB (c=16 @ 128K)
            kv_note = "c=16 @ 256K (80.6 GiB KV) + 0.57 GiB P1-3b DFlash2 + huge prompt cache"
            est_prefill_speedup = 1.24
        elif profile == "core_300":
            bpw_eff = RATES[3.00].effective_bpw  # 3.001
            experts_gib = params_b_to_gib(model.routed_expert_params_b, bpw_eff)
            avg_expert_bpw = 3.001
            mix = [(1.0, 3.00, "P1_RING128")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = 8.0 * model.kv_per_128k_seat_gib  # 20.16 GiB (c=8 @ 128K)
            kv_note = "c=8..16 @ 128K (20.2-40.3 GiB KV) + DFlash2/DFly2-B6"
            est_prefill_speedup = 1.24  # register-reuse + paired gate+up
        elif profile == "ram_fit":
            # 15%@4b + 35%@2.5b + 50%@2b; compute realized bpw AFTER protected-layer rate floors
            mix = [
                (0.15, 4.00, "P1_RING128"),
                (0.35, 2.50, "P1_RING128"),
                (0.50, 2.00, "P1_RING128"),
            ]
            layer_allocs = build_heatalloc_layers(
                model, mix, protect_w2_min_bpw=2.50, protect_tail_min_bpw=2.50
            )
            avg_expert_bpw = _effective_bpw_from_layers(layer_allocs)
            experts_gib = params_b_to_gib(model.routed_expert_params_b, avg_expert_bpw)
            kv_ref_gib = 4.0 * model.kv_per_128k_seat_gib  # 10.08 GiB (c=4 @ 128K)
            kv_note = "c=4 @ 128K (10.1 GiB KV) or c=8 @ 32K (6.7 GiB KV); KL-gated"
            est_prefill_speedup = 1.22
            warnings.append("RAM-fit 2.0b bucket gated on Kill Test #1 (GLM-5.3-Flash 1-layer KL vs oQ4e)")
        else:
            raise ValueError(f"Unsupported profile '{profile}' for {model_name}")

    elif model_name == "DeepSeek-V4.1-Flash":
        # Engram footprint
        eng_total = engram_footprint_gib(model, use_tans=use_engram_tans, pack_e8m0=True)
        if engram_in_ram is None:
            engram_in_ram = (sku.ram_gib >= 512.0)
        if engram_in_ram:
            engram_ram_gib = eng_total
            engram_nvme_gib = 0.0
        else:
            engram_ram_gib = 0.0
            engram_nvme_gib = eng_total
            warnings.append(
                f"Engram ({eng_total:.1f} GiB) streamed from NVMe (48x256B rows/tok); gated on Kill Test #3"
            )

        if profile == "L0":
            # Full 557.172B MXFP4 @ 4.072 bpw (4.0 codes + 4.67 GiB packed UE8M0)
            experts_gib = params_b_to_gib(model.routed_expert_params_b, L0_MXFP4_PACKED_BPW)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, L0_MXFP4_PACKED_BPW)
            avg_expert_bpw = L0_MXFP4_PACKED_BPW
            mix = [(1.0, 4.00, "L0_MXFP4")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = csa2_kv_gib(1_048_576, num_seats=8, include_overhead=False)  # 2.67 GiB
            kv_note = (
                f"1M+ CSA2 KV = {kv_ref_gib:.2f} GiB "
                f"({csa2_kv_gib(1_048_576, 1, True):.1f}-{csa2_kv_gib(1_048_576, 16, True):.1f} GiB w/ tails/RoPE)"
            )
            est_prefill_speedup = 1.25  # R>=32 reg-load FP4/FP8 + CED replay
        elif profile == "core_300":
            # 543.582B backbone @ 3.001 bpw + lossless L0 DSpark MTP (6.44 GiB) + 10.45 GiB non-expert
            experts_gib = params_b_to_gib(model.routed_expert_params_b, RATES[3.00].effective_bpw)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, L0_MXFP4_PACKED_BPW)
            avg_expert_bpw = 3.001
            mix = [(1.0, 3.00, "P1_RING128")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = csa2_kv_gib(1_048_576, num_seats=8, include_overhead=False)
            kv_note = (
                f"1M CSA2 (1x1M / 4x256K / 8x128K / 16x64K) = {kv_ref_gib:.2f} GiB KV "
                f"(4.2-7.3 GiB w/ tails) + 16-20 GiB Engram LRU"
            )
            est_prefill_speedup = 1.24
        elif profile == "core_325":
            # Max-quality ceiling: 557.172B total routed (backbone + MTP) @ 3.251 bpw + 10.45 GiB non-expert
            experts_gib = params_b_to_gib(model.routed_expert_params_b, RATES[3.25].effective_bpw)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, RATES[3.25].effective_bpw)
            avg_expert_bpw = 3.251
            mix = [(1.0, 3.25, "P1_RING128")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = csa2_kv_gib(1_048_576, num_seats=8, include_overhead=False)
            kv_note = f"1M CSA2 = {kv_ref_gib:.2f} GiB KV (4.2-7.3 GiB w/ tails); max-quality 3.25b ceiling"
            est_prefill_speedup = 1.24
        elif profile == "heatalloc_max_cache":
            # 15% lossless L0 MXFP4 (4.072b) + 45%@2.251b + 40%@2.001b on 543.582B backbone
            # + lossless L0 MTP (6.44 GiB); compute realized footprint AFTER rate floors
            mix = [
                (0.15, 4.00, "L0_MXFP4"),
                (0.45, 2.25, "P1_RING128"),
                (0.40, 2.00, "P1_RING128"),
            ]
            layer_allocs = build_heatalloc_layers(
                model, mix, protect_w2_min_bpw=2.25, protect_tail_min_bpw=2.25
            )
            backbone_bpw = _effective_bpw_from_layers(layer_allocs)
            experts_gib = params_b_to_gib(model.routed_expert_params_b, backbone_bpw)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, L0_MXFP4_PACKED_BPW)
            avg_expert_bpw = (
                (experts_gib + mtp_gib)
                / params_b_to_gib(model.routed_expert_params_b + model.mtp_expert_params_b, 1.0)
            )
            kv_ref_gib = csa2_kv_gib(1_048_576, num_seats=8, include_overhead=False)
            kv_note = (
                f"1M CSA2 = {kv_ref_gib:.2f} GiB KV (4.2-7.3 GiB w/ tails) "
                "+ 40-60 GiB RAM Engram LRU cache"
            )
            est_prefill_speedup = 1.22
            warnings.append("HeatAlloc 2.0b bucket gated on real model KL + Kill Test #3 NVMe Engram")
        elif profile == "l0_v6":
            # SIOQ v0.6 L0 (512 GiB): Lossless MXFP4 + FP8 + permanent I8Head (0.687 GiB)
            # + Class-A target-exact DRAFT_FP4 (3.22 GiB vs 6.44 GiB) + exact wo_a MXFP8 (-1.29 GiB)
            # + lossless NVMe Engram w/ MADV_WILLNEED (0 GiB forced RAM).
            engram_ram_gib = 0.0
            engram_nvme_gib = eng_total
            experts_gib = params_b_to_gib(model.routed_expert_params_b, L0_MXFP4_PACKED_BPW)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, L0_MXFP4_PACKED_BPW) * 0.50
            non_expert_gib = model.non_expert_gib - 1.29 + 0.687  # exact wo_a MXFP8 + I8Head
            avg_expert_bpw = L0_MXFP4_PACKED_BPW
            mix = [(1.0, 4.00, "L0_MXFP4")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = csa2_kv_gib(1_048_576, num_seats=16, include_overhead=False)
            kv_note = (
                f"SIOQ v0.6 L0: I8Head (100% cert) + DRAFT_FP4 + exact wo_a MXFP8 + MADV_WILLNEED NVMe Engram; "
                f"1M+ CSA2 KV={kv_ref_gib:.2f} GiB + room for 39K PF_PASS_SIZE & opt-in A8 W_i8 (+6.37 GiB)"
            )
            est_prefill_speedup = 1.48  # Streamed 16K-32K PF_PASS_SIZE + reg-loaded MXFP4 + CED_LAZY
        elif profile == "mixed_3tier_v6":
            # SIOQ v0.6 256 GiB Winner (+2.55 dB over uniform 2.90b trellis on 1.34M-tok histogram):
            # 15% untouched MXFP4 hot + 25% 3.00b warm + 60% 2.50b cold = 2.889 bpw avg (3.846 bpw active!)
            engram_ram_gib = 0.0
            engram_nvme_gib = eng_total
            mix = [
                (0.15, 4.00, "L0_MXFP4"),
                (0.25, 3.00, "P1_MIXED_V6"),
                (0.60, 2.50, "P1_MIXED_V6"),
            ]
            layer_allocs = build_heatalloc_layers(
                model, mix, protect_w2_min_bpw=2.50, protect_tail_min_bpw=2.50
            )
            backbone_bpw = _effective_bpw_from_layers(layer_allocs)
            experts_gib = params_b_to_gib(model.routed_expert_params_b, backbone_bpw)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, L0_MXFP4_PACKED_BPW) * 0.50  # DRAFT_FP4
            non_expert_gib = model.non_expert_gib - 1.29 + 0.687  # exact wo_a MXFP8 + I8Head
            avg_expert_bpw = backbone_bpw
            kv_ref_gib = csa2_kv_gib(1_048_576, num_seats=16, include_overhead=False)
            kv_note = (
                f"SIOQ v0.6 3-tier histogram (15% MXFP4 + 25% 3.00b + 60% 2.50b = 3.846 active bpw, +2.55 dB vs uniform trellis); "
                f"1M CSA2 KV={kv_ref_gib:.2f} GiB + lossless NVMe Engram (MADV_WILLNEED)"
            )
            est_prefill_speedup = 1.38
        elif profile == "mixed_4tier_v6":
            # SIOQ v0.6 256 GiB High-KV / Compact:
            # 20% MXFP4 hot + 25% 3.00b warm + 35% 2.50b cold + 20% 1.75b ultra-cold/dead
            # (Dirichlet-smoothed; protected L15 & L35..39 floored >= 2.25b)
            engram_ram_gib = 0.0
            engram_nvme_gib = eng_total
            mix = [
                (0.20, 4.00, "L0_MXFP4"),
                (0.25, 3.00, "P1_MIXED_V6"),
                (0.35, 2.50, "P1_MIXED_V6"),
                (0.20, 1.75, "P1_POP25"),
            ]
            layer_allocs = build_heatalloc_layers(
                model, mix, protect_w2_min_bpw=2.25, protect_tail_min_bpw=2.25
            )
            backbone_bpw = _effective_bpw_from_layers(layer_allocs)
            experts_gib = params_b_to_gib(model.routed_expert_params_b, backbone_bpw)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, L0_MXFP4_PACKED_BPW) * 0.50  # DRAFT_FP4
            non_expert_gib = model.non_expert_gib - 1.29 + 0.687
            avg_expert_bpw = backbone_bpw
            kv_ref_gib = csa2_kv_gib(1_048_576, num_seats=16, include_overhead=False)
            kv_note = (
                f"SIOQ v0.6 4-tier Dirichlet histogram (20% MXFP4 + 25% 3.00b + 35% 2.50b + 20% 1.75b = ~3.93 active bpw); "
                f"1M CSA2 KV={kv_ref_gib:.2f} GiB + 25+ GiB wired headroom"
            )
            est_prefill_speedup = 1.40
            warnings.append("4-tier 1.75b ultra-cold bucket gated on full 129,280-vocab KLD (< 0.04) & OOD domain check")
        elif profile == "max_tps_c_v6":
            # SIOQ v0.6 Opt-In Class-C Max-TPS (512 GiB): L0 experts + STQ-4b/DEC_FP4 decode trunk (L2..L38)
            engram_ram_gib = 0.0
            engram_nvme_gib = eng_total
            experts_gib = params_b_to_gib(model.routed_expert_params_b, L0_MXFP4_PACKED_BPW)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, L0_MXFP4_PACKED_BPW) * 0.50
            non_expert_gib = (model.non_expert_gib - 1.29 + 0.687) + 3.40  # +3.40 GiB STQ-4b/DEC_FP4 decode trunk shadow
            avg_expert_bpw = L0_MXFP4_PACKED_BPW
            mix = [(1.0, 4.00, "L0_MXFP4")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = csa2_kv_gib(1_048_576, num_seats=16, include_overhead=False)
            kv_note = (
                f"Class-C Opt-In Max-TPS: STQ-4b/DEC_FP4 trunk L2..L38 (-26.6% R=1 bytes -> 72-82 tok/s plain) "
                f"+ opt-in A8 prefill (5.6-6.4K tok/s) + MOE_PRUNE/RELAX_P"
            )
            est_prefill_speedup = 1.95
            warnings.append("Class-C opt-in mode: strictly gated on DSV41_NO_CERT_HEAD=1 full 129,280-vocab KLD")
        else:
            raise ValueError(f"Unsupported profile '{profile}' for {model_name}")

    elif model_name == "Qwen3.8-27B":
        if profile in ("dense_350_p3", "core_350", "P3"):
            bpw_eff = 3.501 if profile != "P3" else 4.001
            non_expert_gib = params_b_to_gib(model.dense_trunk_params_b, bpw_eff)
            avg_expert_bpw = bpw_eff
            kv_ref_gib = 4.0 * model.kv_per_128k_seat_gib  # 16.0 GiB @ c=4 x 128K
            kv_note = "c=4 @ 128K (~16 GiB KV); K8V16 + two-stage sysk cuts KV DRAM"
            # Measured P3 SWAR INT8 dense speedup on M5 Ultra at 64r streamed: 52.9 -> 35.0 ms (1.51x)
            est_prefill_speedup = 52.9 / 35.0
        else:
            raise ValueError(f"Unsupported profile '{profile}' for {model_name}")

    elif model_name == "Flint-1.1":
        if profile == "sm12x_nvfp4_e2m3":
            experts_gib = params_b_to_gib(model.routed_expert_params_b, 4.50)
            non_expert_gib = params_b_to_gib(model.dense_trunk_params_b, 6.25) + 0.25
            avg_expert_bpw = 4.50
            mix = [(1.0, 4.00, "L0_MXFP4")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = 4.0 * model.kv_per_128k_seat_gib
            kv_note = "sm12x: NVFP4 experts + FP6 E2M3 (6.25 bpw) trunk/lm_head + Flint-DFlash2; 256K SWA-513 ring"
            est_prefill_speedup = 1.68
        elif profile in ("gfx115x_q4_q6", "nax_q4_q6"):
            experts_gib = params_b_to_gib(model.routed_expert_params_b, 4.50)
            non_expert_gib = params_b_to_gib(model.dense_trunk_params_b, 6.50) + 0.35
            avg_expert_bpw = 4.50
            mix = [(1.0, 4.00, "L0_MXFP4")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = 4.0 * model.kv_per_128k_seat_gib
            kv_note = "gfx115x/nax: AFFINE_Q4_G64 (4.50 bpw) experts + AFFINE_Q6_G64 (6.50 bpw) trunk/lm_head; 256K SWA ring"
            est_prefill_speedup = 1.45
        elif profile == "core_300":
            experts_gib = params_b_to_gib(model.routed_expert_params_b, RATES[3.00].effective_bpw)
            non_expert_gib = params_b_to_gib(model.dense_trunk_params_b, 6.50) + 0.30
            avg_expert_bpw = 3.001
            mix = [(1.0, 3.00, "P1_RING128")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = 4.0 * model.kv_per_128k_seat_gib
            kv_note = "POP25 (3.00 bpw) direct-INT8 trellis experts + Q6_g64 trunk/lm_head"
            est_prefill_speedup = 1.50
        else:
            raise ValueError(f"Unsupported profile '{profile}' for {model_name}")

    elif model_name == "Qwen4-35B-A3B":
        ple_gib = 10.50  # nf4_row PLE table (20B n-gram table)
        if engram_in_ram is None:
            engram_in_ram = (sku.wired_limit_gib >= 95.0)
        if engram_in_ram:
            engram_ram_gib = ple_gib
            engram_nvme_gib = 0.0
        else:
            engram_ram_gib = 0.0
            engram_nvme_gib = ple_gib
        if profile == "sm12x_nvfp4_e2m3":
            experts_gib = params_b_to_gib(model.routed_expert_params_b, 4.50)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, 8.25)
            non_expert_gib = 5.60  # E2M3/FP8 GDN + QSA + HC + vision + lm_head
            avg_expert_bpw = 4.50
            mix = [(1.0, 4.00, "L0_MXFP4")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = 8.0 * model.kv_per_128k_seat_gib
            kv_note = "sm12x: NVFP4 experts + E2M3/FP8 GDN/QSA/HC + Q8 MTP + nf4_row PLE; 1M ctx GDN+QSA"
            est_prefill_speedup = 1.62
        elif profile in ("gfx115x_q4_q6", "nax_q4_q6"):
            experts_gib = params_b_to_gib(model.routed_expert_params_b, 4.50)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, 8.50)
            non_expert_gib = 6.20  # Q6_g64/Q8 GDN + QSA + HC + vision + lm_head
            avg_expert_bpw = 4.50
            mix = [(1.0, 4.00, "L0_MXFP4")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = 8.0 * model.kv_per_128k_seat_gib
            kv_note = "gfx115x/nax: AFFINE_Q4_G64 experts + Q6_g64 GDN/QSA/HC + Q8 MTP + MADV_RANDOM PLE"
            est_prefill_speedup = 1.48
        elif profile == "core_300":
            experts_gib = params_b_to_gib(model.routed_expert_params_b, RATES[3.00].effective_bpw)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, 8.25)
            non_expert_gib = 6.00
            avg_expert_bpw = 3.001
            mix = [(1.0, 3.00, "P1_RING128")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = 8.0 * model.kv_per_128k_seat_gib
            kv_note = "POP25 (3.00 bpw) direct-INT8 trellis experts + Q6_g64 GDN/QSA + Q8 MTP"
            est_prefill_speedup = 1.52
        else:
            raise ValueError(f"Unsupported profile '{profile}' for {model_name}")

    elif model_name == "Inkling-2-Mini":
        if profile in ("nax_l0_q6", "sm12x_nvfp4_e2m3", "gfx115x_q4_q6"):
            # Preserves official L0-19 NVFP4 + L20-23 MXFP8 lossless experts (~10.4 GiB)
            # + packs BF16 dense trunk & lm_head to Q6_g64 / E2M3 (~3.05 GiB) + DSpark MTP (~0.65 GiB)
            experts_gib = params_b_to_gib(model.routed_expert_params_b, 4.85)
            mtp_gib = params_b_to_gib(model.mtp_expert_params_b, 4.50)
            non_expert_gib = params_b_to_gib(model.dense_trunk_params_b, 6.50) if profile != "sm12x_nvfp4_e2m3" else params_b_to_gib(model.dense_trunk_params_b, 6.25)
            avg_expert_bpw = 4.85
            mix = [(1.0, 4.00, "L0_MXFP4")]
            layer_allocs = build_heatalloc_layers(model, mix)
            kv_ref_gib = 2.0 * model.kv_per_128k_seat_gib
            kv_note = "12x3 looped: lossless NVFP4/MXFP8 experts + Q6_g64/E2M3 trunk (~14 GiB); unlocks 64K ctx on 64 GiB M5 Pro"
            est_prefill_speedup = 1.55
        else:
            raise ValueError(f"Unsupported profile '{profile}' for {model_name}")
    else:
        raise ValueError(f"Unknown model: {model_name}")

    gpu_resident_gib = experts_gib + mtp_gib + non_expert_gib
    total_resident_gib = gpu_resident_gib + engram_ram_gib
    wired_headroom_gib = sku.wired_limit_gib - total_resident_gib
    ram_headroom_gib = sku.ram_gib - total_resident_gib
    fits_wired = wired_headroom_gib > 0.0

    shard_cap_gib = sku.recommended_shard_cap_gib
    num_shards = max(1, int(math.ceil(gpu_resident_gib / shard_cap_gib)))

    est_dec_sp = estimate_moe_decode_speedup(
        model, sku, mix, concurrency_r=16, decode_grouping=decode_grouping
    )
    fleet_scores = score_fleet_profiles(est_dec_sp, est_prefill_speedup)

    return PlanResult(
        plan_id=f"{model_name}:{sku_name}:{profile}",
        model=model_name,
        sku=sku_name,
        profile=profile,
        wired_limit_gib=sku.wired_limit_gib,
        requires_wired_tuning=sku.requires_wired_tuning,
        experts_gib=round(experts_gib, 2),
        mtp_gib=round(mtp_gib, 2),
        non_expert_gib=round(non_expert_gib, 2),
        engram_ram_gib=round(engram_ram_gib, 2),
        engram_nvme_gib=round(engram_nvme_gib, 2),
        gpu_resident_gib=round(gpu_resident_gib, 2),
        total_resident_gib=round(total_resident_gib, 2),
        wired_headroom_gib=round(wired_headroom_gib, 2),
        ram_headroom_gib=round(ram_headroom_gib, 2),
        fits_wired=fits_wired,
        shard_cap_gib=round(shard_cap_gib, 2),
        num_shards=num_shards,
        avg_expert_bpw=round(avg_expert_bpw, 3),
        kv_frontier_note=kv_note,
        kv_reference_gib=round(kv_ref_gib, 2),
        est_decode_speedup_r16=round(est_dec_sp, 3),
        est_prefill_speedup=round(est_prefill_speedup, 3),
        fleet_scores=fleet_scores,
        layer_allocations=layer_allocs,
        warnings=warnings,
    )


# =============================================================================
# 7. Speculative Drafter Optimizer (DSpark, DFly2-B6, DFlash2, MTP + HEAD8/65K)
# =============================================================================

@dataclass(frozen=True)
class DrafterSpec:
    name: str
    target_model: str
    is_moe: bool
    params_b: float
    bf16_ram_gib: float
    sioq_profile: str           # "P1_ring128_3_4b" | "P3_SWAR_INT8_4b" | "L0_MXFP4"
    target_bpw_low: float
    target_bpw_high: float
    target_vocab_size: int
    draft_vocab_size: int       # 65,536 via draft-vocab.txt
    bf16_lm_head_gib: float
    shares_target_kv: bool


DRAFTERS: Dict[str, DrafterSpec] = {
    "DSpark_DSV41": DrafterSpec(
        name="DSpark (DSV4.1)",
        target_model="DeepSeek-V4.1-Flash",
        is_moe=True,
        params_b=14.2,
        bf16_ram_gib=26.45,
        sioq_profile="P1_ring128_3_4b",
        target_bpw_low=3.0,
        target_bpw_high=4.0,
        target_vocab_size=129280,
        draft_vocab_size=65536,
        bf16_lm_head_gib=1.32,
        shares_target_kv=False,
    ),
    "DFly2_B6_DSV41": DrafterSpec(
        name="DFly2-B6 (DSV4.1)",
        target_model="DeepSeek-V4.1-Flash",
        is_moe=True,
        params_b=14.0,
        bf16_ram_gib=28.00,  # ~26.1 GiB weights + aux/head
        sioq_profile="P1_ring128_3_4b",
        target_bpw_low=3.0,
        target_bpw_high=4.0,
        target_vocab_size=129280,
        draft_vocab_size=65536,
        bf16_lm_head_gib=1.32,
        shares_target_kv=True,
    ),
    "DFly2_B6_GLM53": DrafterSpec(
        name="DFly2-B6 (GLM-5.3-Flash)",
        target_model="GLM-5.3-Flash",
        is_moe=True,
        params_b=10.0,
        bf16_ram_gib=20.00,
        sioq_profile="P1_ring128_3_4b",
        target_bpw_low=3.0,
        target_bpw_high=4.0,
        target_vocab_size=151552,
        draft_vocab_size=65536,
        bf16_lm_head_gib=1.26,
        shares_target_kv=True,
    ),
    "DFlash2_GLM53": DrafterSpec(
        name="DFlash2 (GLM-5.3-Flash)",
        target_model="GLM-5.3-Flash",
        is_moe=False,
        params_b=0.85,
        bf16_ram_gib=1.58,
        sioq_profile="P3_SWAR_INT8_4b",
        target_bpw_low=4.0,
        target_bpw_high=4.0,
        target_vocab_size=151552,
        draft_vocab_size=65536,
        bf16_lm_head_gib=1.26,
        shares_target_kv=False,
    ),
    "MTP_DSV41": DrafterSpec(
        name="MTP L0 (DSV4.1)",
        target_model="DeepSeek-V4.1-Flash",
        is_moe=True,
        params_b=13.59,
        bf16_ram_gib=25.31,
        sioq_profile="L0_MXFP4",
        target_bpw_low=4.072,
        target_bpw_high=4.072,
        target_vocab_size=129280,
        draft_vocab_size=65536,
        bf16_lm_head_gib=1.32,
        shares_target_kv=True,
    ),
}


@dataclass
class DrafterPlan:
    name: str
    target_model: str
    sioq_profile: str
    bf16_ram_gib: float
    quant_ram_low_gib: float
    quant_ram_high_gib: float
    ram_saved_gib: float
    weight_bw_reduction_x: float
    head_bf16_gib: float
    head_head8_65k_gib: float
    head_int4_65k_gib: float
    adaptive_r_verify: Dict[int, int]


def optimize_drafter(drafter_key: str) -> DrafterPlan:
    d = DRAFTERS[drafter_key]
    # Weight footprint at low/high bpw (+ ~0.15-0.30 GiB non-expert/norms)
    aux_gib = 0.20 if d.is_moe else 0.08
    if d.sioq_profile == "L0_MXFP4":
        q_low = params_b_to_gib(d.params_b, L0_MXFP4_PACKED_BPW)
        q_high = q_low
    else:
        q_low = params_b_to_gib(d.params_b, d.target_bpw_low + 0.001) + aux_gib
        q_high = params_b_to_gib(d.params_b, d.target_bpw_high + 0.001) + aux_gib

    # Keep DFly2-B6 DSV4.1 cleanly within the 5.0-6.5 GiB band
    if drafter_key == "DFly2_B6_DSV41":
        q_low = max(5.0, round(q_low, 2))
        q_high = min(6.5, round(q_high, 2))

    # Draft-only LM head with 65,536-id draft-vocab.txt + HEAD8 (8-bit) or 4-bit
    vocab_ratio = min(1.0, d.draft_vocab_size / float(d.target_vocab_size))
    head8_gib = d.bf16_lm_head_gib * vocab_ratio * 0.50   # BF16 -> 8-bit
    head4_gib = d.bf16_lm_head_gib * vocab_ratio * 0.25   # BF16 -> 4-bit

    mid_bpw = 0.5 * (d.target_bpw_low + d.target_bpw_high)
    bw_red = 16.0 / mid_bpw

    # Cost-priced adaptive draft depth r_verify(c)
    if d.is_moe:
        adaptive = {1: 6, 2: 4, 4: 3, 8: 2, 16: 0}
    else:
        adaptive = {1: 8, 2: 6, 4: 4, 8: 3, 16: 2}

    return DrafterPlan(
        name=d.name,
        target_model=d.target_model,
        sioq_profile=d.sioq_profile,
        bf16_ram_gib=round(d.bf16_ram_gib, 2),
        quant_ram_low_gib=round(q_low, 2),
        quant_ram_high_gib=round(q_high, 2),
        ram_saved_gib=round(d.bf16_ram_gib - q_low, 2),
        weight_bw_reduction_x=round(bw_red, 2),
        head_bf16_gib=round(d.bf16_lm_head_gib, 2),
        head_head8_65k_gib=round(head8_gib, 2),
        head_int4_65k_gib=round(head4_gib, 2),
        adaptive_r_verify=adaptive,
    )


# =============================================================================
# 7b. SIOQ v0.6 Histogram-Guided Per-Expert Mixed-Tier Allocator
# =============================================================================

def allocate_histogram_expert_tiers(
    counts_by_layer: List[List[int]],
    mode: str = "3tier",
    dirichlet_alpha: float = 0.01,
    protected_layers: Tuple[int, ...] = (15, 35, 36, 37, 38, 39),
) -> Dict[str, object]:
    """
    Assigns per-expert quantization tiers from a real [L][E] router histogram
    (e.g. a per-layer `[L][E]` router histogram JSON) with Dirichlet OOD smoothing
    and HeatAlloc tail/post-Engram protection (protected layers never < 2.00 bpw).

    Returns exact [L][E] tier specs, storage_bpw, active_token_weighted_bpw, and
    per-tier expert counts.
    """
    num_layers = len(counts_by_layer)
    if num_layers == 0:
        raise ValueError("Empty router histogram")
    num_experts = len(counts_by_layer[0])

    if mode == "var_hot_v61":
        # SIOQ v0.6.1 Cross-Layer Variable Hot Allocation (inspired by twig HOT_SORTED + R32 audit):
        # Replaces inert Dirichlet alpha=0.01 with real (1-lambda)*p + lambda/E OOD prior (lambda=0.10),
        # allocates 15% global MXFP4 hot + 25% 3.00b open_seg 16b + 60% 2.50b open_seg 16b (floor 2.50b!)
        # globally across all layers weighted by layer sensitivity (early L0..3, post-Engram L15, cone L20..39),
        # and emits contiguous hot-first physical order (SIOQ_HDR_FLAG_HOT_COLD_SPLIT).
        ood_lambda = max(0.05, min(0.25, dirichlet_alpha if dirichlet_alpha >= 0.05 else 0.10))
        all_scored = []
        for l_idx, row in enumerate(counts_by_layer):
            if len(row) != num_experts:
                raise ValueError(f"Layer {l_idx} has {len(row)} experts, expected {num_experts}")
            row_sum = float(sum(row))
            sens = 1.25 if (l_idx <= 3 or l_idx == 15 or l_idx >= 20 or l_idx in protected_layers) else 1.0
            for e, c in enumerate(row):
                p = (float(c) / row_sum) if row_sum > 0 else (1.0 / num_experts)
                p_ood = (1.0 - ood_lambda) * p + ood_lambda / float(num_experts)
                all_scored.append((sens * p_ood, l_idx, e))
        all_scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        total_e = num_layers * num_experts
        g_hot = int(round(total_e * 0.15))
        g_warm = int(round(total_e * 0.25))
        layer_tiers = [[("2.50b", 2.501)] * num_experts for _ in range(num_layers)]
        tier_counts = {"MXFP4": 0, "3.00b": 0, "2.50b": 0, "2.00b": 0, "1.75b": 0}
        hot_per_layer = [0] * num_layers
        for rank, (_, l_idx, e) in enumerate(all_scored):
            if rank < g_hot:
                layer_tiers[l_idx][e] = ("MXFP4", L0_MXFP4_PACKED_BPW)
                tier_counts["MXFP4"] += 1
                hot_per_layer[l_idx] += 1
            elif rank < g_hot + g_warm:
                layer_tiers[l_idx][e] = ("3.00b", 3.001)
                tier_counts["3.00b"] += 1
            else:
                tier_counts["2.50b"] += 1
        total_storage_bpw = 0.0
        total_weighted_bpw = 0.0
        total_picks = 0.0
        for l_idx, row in enumerate(counts_by_layer):
            for e, (_, bpw) in enumerate(layer_tiers[l_idx]):
                total_storage_bpw += bpw
                total_weighted_bpw += float(row[e]) * bpw
                total_picks += float(row[e])
        return {
            "mode": mode,
            "ood_lambda": ood_lambda,
            "hot_cold_split": True,
            "trellis_variant": "open_seg_16b",
            "num_layers": num_layers,
            "num_experts": num_experts,
            "hot_per_layer": hot_per_layer,
            "tier_counts": tier_counts,
            "storage_bpw": total_storage_bpw / float(total_e),
            "active_token_weighted_bpw": (total_weighted_bpw / total_picks) if total_picks > 0 else 0.0,
            "layer_tiers": layer_tiers,
        }

    if mode == "3tier":
        # 15% MXFP4 hot + 25% 3.00b warm + 60% 2.50b cold
        f_hot, f_warm, f_cold = 0.15, 0.25, 0.60
        f_ultra = 0.0
    elif mode == "4tier":
        # 20% MXFP4 hot + 25% 3.00b warm + 35% 2.50b cold + 20% 1.75b ultra-cold
        f_hot, f_warm, f_cold, f_ultra = 0.20, 0.25, 0.35, 0.20
    else:
        raise ValueError(f"Unsupported mixed mode '{mode}'; expected '3tier', '4tier', or 'var_hot_v61'")

    n_hot = int(round(num_experts * f_hot))
    n_warm = int(round(num_experts * f_warm))
    n_ultra = int(round(num_experts * f_ultra))
    n_cold = num_experts - n_hot - n_warm - n_ultra

    layer_tiers: List[List[Tuple[str, float]]] = []
    tier_counts: Dict[str, int] = {"MXFP4": 0, "3.00b": 0, "2.50b": 0, "2.00b": 0, "1.75b": 0}
    total_storage_bpw = 0.0
    total_weighted_bpw = 0.0
    total_picks = 0.0

    for l_idx, row in enumerate(counts_by_layer):
        if len(row) != num_experts:
            raise ValueError(f"Layer {l_idx} has {len(row)} experts, expected {num_experts}")
        row_sum = float(sum(row))
        # Dirichlet-smoothed probability p_i = (c_i + alpha * mean) / (sum + E * alpha * mean)
        mean_c = (row_sum / num_experts) if row_sum > 0 else 1.0
        scores = [((float(c) + dirichlet_alpha * mean_c), e) for e, c in enumerate(row)]
        scores.sort(key=lambda x: (-x[0], x[1]))

        is_prot = l_idx in protected_layers
        assign: List[Tuple[str, float]] = [("2.50b", 2.501)] * num_experts
        for rank, (_, e) in enumerate(scores):
            if rank < n_hot:
                assign[e] = ("MXFP4", L0_MXFP4_PACKED_BPW)
                tier_counts["MXFP4"] += 1
            elif rank < n_hot + n_warm:
                assign[e] = ("3.00b", 3.001)
                tier_counts["3.00b"] += 1
            elif rank < n_hot + n_warm + n_cold:
                assign[e] = ("2.50b", 2.501)
                tier_counts["2.50b"] += 1
            else:
                if is_prot:
                    # HeatAlloc invariant: never assign < 2.00 bpw to protected L15 / L35..39
                    assign[e] = ("2.00b", 2.001)
                    tier_counts["2.00b"] += 1
                else:
                    assign[e] = ("1.75b", 1.751)
                    tier_counts["1.75b"] += 1

        for e, (_, bpw) in enumerate(assign):
            total_storage_bpw += bpw
            total_weighted_bpw += float(row[e]) * bpw
            total_picks += float(row[e])
        layer_tiers.append(assign)

    total_experts = num_layers * num_experts
    return {
        "mode": mode,
        "dirichlet_alpha": dirichlet_alpha,
        "num_layers": num_layers,
        "experts_per_layer": num_experts,
        "storage_bpw": total_storage_bpw / total_experts,
        "active_bpw": (total_weighted_bpw / total_picks) if total_picks > 0 else 0.0,
        "tier_counts": tier_counts,
        "protected_layers": list(protected_layers),
        "layer_tiers": layer_tiers,
    }


# =============================================================================
# 7b. v0.9.0 SAGE Sensitivity-Driven Greedy Bit Allocator
# =============================================================================

@dataclass(frozen=True)
class SageTensorSpec:
    """Tensor entry for SAGE greedy marginal-distortion-per-byte bit allocation."""
    name: str
    params: int
    sensitivity: float               # Hessian trace / Fisher / KL proxy weight (> 0)
    role: str = "dense"              # "dense" | "expert" | "lm_head" | "router" | "ssm" | "non_lm"
    cols: int = 4096


# Empirically measured (tier_name, effective_bpw, snr_db) ladders from SiOQ v0.9 ablations
SAGE_LADDERS: Dict[str, Tuple[Tuple[str, float, float], ...]] = {
    "hi-i8": (
        ("POP25_100",   1.001,  5.60),
        ("POP25_150",   1.501,  8.56),
        ("POP25_200",   2.001, 11.66),
        ("POP25_250",   2.501, 14.56),
        ("POP25_300",   3.001, 17.29),
        ("HI4_ROW_U4",  4.254, 21.65),
        ("HI4_G128_U4", 4.375, 21.86),
        ("HI6_G128",    6.125, 31.83),
        ("HI8_G128",    8.125, 44.03),
    ),
    "mxfp": (
        ("POP25_150",   1.501,  8.56),
        ("POP25_200",   2.001, 11.66),
        ("POP25_250",   2.501, 14.56),
        ("POP25_300",   3.001, 17.29),
        ("MXFP4",       4.250, 19.03),
        ("NVFP4",       4.500, 21.81),
        ("FP6_E2M3",    6.250, 31.00),
        ("FP8_E4M3",    8.250, 31.80),
    ),
}

_HWIDE_ROLES_SUBSTR = ("o_proj", "shared_down", "down_proj_shared", "lm_head")


def sage_allocate_tiers(
    tensors: List[SageTensorSpec],
    target_gib: float,
    recipe: str = "hi-i8",
    non_lm_budget_gib: float = 1.2,
    prefer_zero_drain_hi4: bool = True,
) -> Dict[str, object]:
    """SAGE-style greedy marginal-error-per-byte allocator for SiOQ v0.9.0.

    Enforces hard whole-tensor quality floors:
      - router / ssm / norm -> BF16 (16 bpw, never quantized)
      - lm_head             -> >= 6 bpw (HI6/HI8 or FP6_E2M3)
      - non_lm (vision/drafter) -> warns if exceeding `non_lm_budget_gib` (1.2 GiB rule)
    Annotates selective `ROT_HWIDE` on `o_proj`/`shared_down`/`lm_head` and
    `SHARED_MOE_SEED` on routed MoE experts.
    """
    if recipe not in SAGE_LADDERS:
        raise ValueError(f"Unsupported SAGE recipe '{recipe}'; choose from {sorted(SAGE_LADDERS)}")
    ladder = SAGE_LADDERS[recipe]
    target_bytes = int(target_gib * GIB)

    # Determine starting (minimum legal) ladder index or fixed BF16 per tensor
    fixed_bf16: Dict[str, bool] = {}
    idx_map: Dict[str, int] = {}
    min_idx_map: Dict[str, int] = {}

    for t in tensors:
        if t.role in ("router", "ssm", "norm"):
            fixed_bf16[t.name] = True
            idx_map[t.name] = -1
            min_idx_map[t.name] = -1
            continue
        fixed_bf16[t.name] = False
        if t.role == "lm_head":
            # Floor: >= 6.0 bpw
            floor_i = next(i for i, (_, bpw, _) in enumerate(ladder) if bpw >= 6.0)
        elif t.role == "dense":
            # Dense trunks default floor >= 4.25 bpw (Family H) unless ultra-tight
            floor_i = next(i for i, (_, bpw, _) in enumerate(ladder) if bpw >= 4.25)
        else:
            floor_i = 0
        min_idx_map[t.name] = floor_i
        idx_map[t.name] = floor_i

    def tensor_bytes(t: SageTensorSpec, li: int) -> int:
        if li < 0:
            return t.params * 2
        return int(math.ceil(t.params * ladder[li][1] / 8.0))

    def tensor_distortion(t: SageTensorSpec, li: int) -> float:
        if li < 0:
            return 0.0
        snr_db = ladder[li][2]
        return max(t.sensitivity, 1e-12) * (10.0 ** (-snr_db / 10.0))

    # If dense floor alone exceeds target_bytes, relax dense floor to POP25_200
    cur_bytes = sum(tensor_bytes(t, idx_map[t.name]) for t in tensors)
    if cur_bytes > target_bytes:
        for t in tensors:
            if not fixed_bf16[t.name] and t.role == "dense":
                idx_map[t.name] = 0
        cur_bytes = sum(tensor_bytes(t, idx_map[t.name]) for t in tensors)

    # Greedy marginal-distortion-reduction per byte upgrade loop
    while True:
        best_gain_per_byte = 0.0
        best_choice: Optional[Tuple[SageTensorSpec, int, int]] = None
        for t in tensors:
            if fixed_bf16[t.name]:
                continue
            cur_i = idx_map[t.name]
            if cur_i + 1 >= len(ladder):
                continue
            cur_b = tensor_bytes(t, cur_i)
            cur_d = tensor_distortion(t, cur_i)
            # Check next rung(s); skip HI4_G128_U4 if zero-drain HI4_ROW_U4 is preferred on non-kurtotic tensors
            nxt_i = cur_i + 1
            if (
                recipe == "hi-i8"
                and prefer_zero_drain_hi4
                and ladder[nxt_i][0] == "HI4_G128_U4"
                and t.sensitivity < 5.0
                and nxt_i + 1 < len(ladder)
            ):
                nxt_i += 1
            nxt_b = tensor_bytes(t, nxt_i)
            delta_b = nxt_b - cur_b
            if delta_b <= 0 or cur_bytes + delta_b > target_bytes:
                continue
            delta_d = cur_d - tensor_distortion(t, nxt_i)
            gpb = delta_d / float(delta_b)
            if gpb > best_gain_per_byte:
                best_gain_per_byte = gpb
                best_choice = (t, nxt_i, delta_b)
        if best_choice is None:
            break
        t_win, nxt_i, delta_b = best_choice
        idx_map[t_win.name] = nxt_i
        cur_bytes += delta_b

    assignments: List[Dict[str, object]] = []
    non_lm_bytes = 0
    total_params = 0
    total_dist = 0.0
    for t in tensors:
        li = idx_map[t.name]
        b = tensor_bytes(t, li)
        d = tensor_distortion(t, li)
        tier_name = "BF16" if li < 0 else ladder[li][0]
        bpw = 16.0 if li < 0 else ladder[li][1]
        use_hwide = (
            recipe == "hi-i8"
            and li >= 0
            and tier_name.startswith("HI")
            and (t.role == "lm_head" or any(s in t.name.lower() for s in _HWIDE_ROLES_SUBSTR))
        )
        shared_moe_seed = (recipe == "hi-i8" and t.role == "expert" and li >= 0)
        if t.role == "non_lm":
            non_lm_bytes += b
        total_params += t.params
        total_dist += d
        assignments.append({
            "name": t.name,
            "role": t.role,
            "tier": tier_name,
            "bpw": bpw,
            "bytes": b,
            "rotation": "HWIDE" if use_hwide else ("H128" if recipe == "hi-i8" and li >= 0 else "NONE"),
            "shared_moe_seed": shared_moe_seed,
        })

    warnings: List[str] = []
    non_lm_gib = non_lm_bytes / GIB
    if non_lm_gib > non_lm_budget_gib:
        warnings.append(
            f"Non-LM footprint {non_lm_gib:.2f} GiB exceeds {non_lm_budget_gib:.2f} GiB discipline cap"
        )
    if cur_bytes > target_bytes:
        warnings.append(
            f"Minimum legal floor ({cur_bytes / GIB:.2f} GiB) exceeds target ({target_gib:.2f} GiB)"
        )

    return {
        "recipe": recipe,
        "target_gib": target_gib,
        "allocated_gib": cur_bytes / GIB,
        "avg_bpw": (cur_bytes * 8.0 / total_params) if total_params > 0 else 0.0,
        "total_weighted_distortion": total_dist,
        "non_lm_gib": non_lm_gib,
        "warnings": warnings,
        "assignments": assignments,
    }


# =============================================================================
# 7c. v0.9.3 RCO Global Constrained Lagrangian Bit Allocator + Speed/Quality/Both
# =============================================================================

# Empirically measured v0.9.3..v0.9.7 (tier_name, effective_bpw, snr_db) ladders per optimization goal
RCO_LADDERS: Dict[str, Tuple[Tuple[str, float, float], ...]] = {
    "both": (
        ("CPT_I8_150",     1.501,  9.35),
        ("CURVETQ_200",    2.032, 14.66),
        ("CURVETQ_250",    2.532, 17.50),
        ("CURVETQ_300",    3.032, 19.65),
        ("CURVETQ_350",    3.532, 22.10),
        ("CURVETQ_400",    4.032, 24.65),
        ("HSQ4_UNIF_G8",   4.254, 22.20),
        ("HI6_ROW",        6.004, 31.83),
        ("HI8_ROW",        8.004, 44.03),
        ("L0_BF16_TOP3",  11.800, 96.00),
    ),
    "speed": (
        ("PRQ_I8",         2.004, 11.40),
        ("POP25_250",      2.501, 14.56),
        ("POP25_300",      3.001, 17.29),
        ("CURVETQ_350",    3.532, 22.10),
        ("HSQ4_UNIF_G8",   4.254, 22.20),
        ("HI6_ROW",        6.004, 31.83),
        ("HI8_ROW",        8.004, 44.03),
        ("BF16",          16.000, 96.00),
    ),
    "quality": (
        ("CPT_I8_150",     1.501,  9.35),
        ("CURVETQ_200",    2.032, 14.66),
        ("CURVETQ_250",    2.532, 17.50),
        ("CURVETQ_300",    3.032, 19.65),
        ("CURVETQ_350",    3.532, 22.10),
        ("CURVETQ_400",    4.032, 24.65),
        ("HSQ4_GAUSS_G16", 4.254, 22.80),
        ("Q6_g64",         6.500, 33.40),
        ("HI8_ROW",        8.004, 44.03),
        ("L0_BF16_TOP3",  11.800, 96.00),
    ),
    "mxfp": (
        ("CPT_FP8_200",    2.032, 12.60),
        ("CPT_FP8_250",    2.532, 15.65),
        ("CPT_FP8_300",    3.032, 18.60),
        ("CPT_FP8_350",    3.532, 21.10),
        ("NVFP4",          4.500, 23.10),
        ("FP6_E2M3",       6.250, 31.00),
        ("FP8_E4M3",       8.250, 31.80),
        ("L0_BF16_TOP3",  11.800, 96.00),
    ),
}


def rco_allocate_tiers(
    tensors: List[SageTensorSpec],
    target_gib: float,
    optimize: str = "both",
    contrast_weights: Optional[Dict[str, float]] = None,
    non_lm_budget_gib: float = 1.2,
) -> Dict[str, object]:
    """SiOQ v0.9.3 RCO Global Constrained Lagrangian Bit Allocator + Contrast MoE Sensitivity.

    Solves:
        min_{t_i}  sum_i w_i * D(t_i)  subject to  sum_i bytes_i(t_i) <= target_bytes
    via exact 60-step bisection over the global Lagrange multiplier lambda > 0, followed
    by a greedy residual-budget polish pass to tighten budget utilization.

    Supports `optimize` in {'both', 'balanced', 'speed', 'quality', 'mxfp'}.
    `contrast_weights` optionally multiplies each tensor's sensitivity by its conditional
    rare-domain (e.g. code/math) contrast importance so cold specialist experts are
    never starved below safe distortion levels.
    """
    key = "both" if optimize.lower() == "balanced" else optimize.lower()
    if key not in RCO_LADDERS:
        raise ValueError(f"Unsupported RCO optimize mode '{optimize}'; choose from {sorted(RCO_LADDERS)}")
    ladder = RCO_LADDERS[key]
    target_bytes = int(target_gib * GIB)

    fixed_bf16: Dict[str, bool] = {}
    min_idx: Dict[str, int] = {}
    eff_weight: Dict[str, float] = {}

    for t in tensors:
        if t.role in ("router", "ssm", "norm"):
            fixed_bf16[t.name] = True
            min_idx[t.name] = -1
            eff_weight[t.name] = 0.0
            continue
        fixed_bf16[t.name] = False
        cw = float(contrast_weights.get(t.name, 1.0)) if contrast_weights else 1.0
        eff_weight[t.name] = max(t.sensitivity * max(cw, 1e-6), 1e-12)
        if t.role == "lm_head":
            min_idx[t.name] = next(i for i, (_, bpw, _) in enumerate(ladder) if bpw >= 6.0)
        elif t.role == "dense":
            min_idx[t.name] = next(i for i, (_, bpw, _) in enumerate(ladder) if bpw >= 4.0)
        else:
            min_idx[t.name] = 0

    def t_bytes(t: SageTensorSpec, li: int) -> int:
        if li < 0:
            return t.params * 2
        return int(math.ceil(t.params * ladder[li][1] / 8.0))

    def t_dist(t: SageTensorSpec, li: int) -> float:
        if li < 0:
            return 0.0
        return eff_weight[t.name] * (10.0 ** (-ladder[li][2] / 10.0))

    # Relax dense floor if minimum legal footprint already exceeds budget
    min_total = sum(t_bytes(t, min_idx[t.name]) for t in tensors)
    if min_total > target_bytes:
        for t in tensors:
            if not fixed_bf16[t.name] and t.role == "dense":
                min_idx[t.name] = 0

    # Exact Lagrangian bisection over lambda >= 0:
    # minimize sum_i [ w_i * D(t_i) + lambda * bytes_i(t_i) ]
    lo, hi = 0.0, 1.0
    # Expand hi until allocation fits inside target_bytes
    for _ in range(40):
        tot_b = 0
        for t in tensors:
            if fixed_bf16[t.name]:
                tot_b += t_bytes(t, -1)
                continue
            best_i = min_idx[t.name]
            best_obj = float("inf")
            for li in range(min_idx[t.name], len(ladder)):
                obj = t_dist(t, li) + hi * float(t_bytes(t, li))
                if obj < best_obj:
                    best_obj = obj
                    best_i = li
            tot_b += t_bytes(t, best_i)
        if tot_b <= target_bytes:
            break
        hi *= 4.0

    idx_map: Dict[str, int] = {t.name: min_idx[t.name] for t in tensors}
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        tot_b = 0
        cand_map: Dict[str, int] = {}
        for t in tensors:
            if fixed_bf16[t.name]:
                cand_map[t.name] = -1
                tot_b += t_bytes(t, -1)
                continue
            best_i = min_idx[t.name]
            best_obj = float("inf")
            for li in range(min_idx[t.name], len(ladder)):
                obj = t_dist(t, li) + mid * float(t_bytes(t, li))
                if obj < best_obj:
                    best_obj = obj
                    best_i = li
            cand_map[t.name] = best_i
            tot_b += t_bytes(t, best_i)
        if tot_b > target_bytes:
            lo = mid
        else:
            hi = mid
            idx_map = cand_map

    # Residual greedy polish for any remaining Slack bytes
    cur_bytes = sum(t_bytes(t, idx_map[t.name]) for t in tensors)
    while True:
        best_gpb = 0.0
        best_move: Optional[Tuple[SageTensorSpec, int, int]] = None
        for t in tensors:
            if fixed_bf16[t.name]:
                continue
            ci = idx_map[t.name]
            if ci + 1 >= len(ladder):
                continue
            db = t_bytes(t, ci + 1) - t_bytes(t, ci)
            if db <= 0 or cur_bytes + db > target_bytes:
                continue
            dd = t_dist(t, ci) - t_dist(t, ci + 1)
            gpb = dd / float(db)
            if gpb > best_gpb:
                best_gpb = gpb
                best_move = (t, ci + 1, db)
        if best_move is None:
            break
        tw, ni, db = best_move
        idx_map[tw.name] = ni
        cur_bytes += db

    assignments: List[Dict[str, object]] = []
    non_lm_bytes = 0
    total_params = 0
    total_dist = 0.0
    for t in tensors:
        li = idx_map[t.name]
        b = t_bytes(t, li)
        d = t_dist(t, li)
        tier_name = "BF16" if li < 0 else ladder[li][0]
        bpw = 16.0 if li < 0 else ladder[li][1]
        is_norot = tier_name.startswith("CURVETQ_") or tier_name in ("NVFP4", "FP6_E2M3", "FP8_E4M3", "BF16", "L0_BF16_TOP3")
        use_hwide = (
            not is_norot
            and li >= 0
            and tier_name.startswith(("HI", "HSQ"))
            and (t.role == "lm_head" or any(s in t.name.lower() for s in _HWIDE_ROLES_SUBSTR))
        )
        if t.role == "non_lm":
            non_lm_bytes += b
        total_params += t.params
        total_dist += d
        assignments.append({
            "name": t.name,
            "role": t.role,
            "tier": tier_name,
            "bpw": bpw,
            "bytes": b,
            "rotation": "NONE" if is_norot else ("HWIDE" if use_hwide else "H128"),
            "shared_moe_seed": (not is_norot and t.role == "expert" and li >= 0),
        })

    warnings: List[str] = []
    non_lm_gib = non_lm_bytes / GIB
    if non_lm_gib > non_lm_budget_gib:
        warnings.append(
            f"Non-LM footprint {non_lm_gib:.2f} GiB exceeds {non_lm_budget_gib:.2f} GiB discipline cap"
        )
    if cur_bytes > target_bytes:
        warnings.append(
            f"Minimum legal floor ({cur_bytes / GIB:.2f} GiB) exceeds target ({target_gib:.2f} GiB)"
        )
    return {
        "allocator": "rco_lagrangian",
        "optimize": key,
        "lambda": hi,
        "target_gib": target_gib,
        "allocated_gib": cur_bytes / GIB,
        "avg_bpw": (cur_bytes * 8.0 / total_params) if total_params > 0 else 0.0,
        "total_weighted_distortion": total_dist,
        "non_lm_gib": non_lm_gib,
        "warnings": warnings,
        "assignments": assignments,
    }


# =============================================================================
# 8. Canonical Suite & CLI Reporting
# =============================================================================

CANONICAL_PLANS: List[Tuple[str, str, str, Optional[bool]]] = [
    ("GLM-5.3-Flash",       "M5_ULTRA_256",   "core_300",            None),
    ("GLM-5.3-Flash",       "M5_MAX_128",     "ram_fit",             None),
    ("DeepSeek-V4.1-Flash", "M5_ULTRA_512",   "L0",                  True),
    ("DeepSeek-V4.1-Flash", "M5_ULTRA_512",   "l0_v6",               False),
    ("DeepSeek-V4.1-Flash", "M5_ULTRA_512",   "max_tps_c_v6",        False),
    ("DeepSeek-V4.1-Flash", "M5_ULTRA_256",   "mixed_3tier_v6",      False),
    ("DeepSeek-V4.1-Flash", "M5_ULTRA_256",   "mixed_4tier_v6",      False),
    ("DeepSeek-V4.1-Flash", "M5_ULTRA_256",   "core_300",            False),
    ("DeepSeek-V4.1-Flash", "M5_ULTRA_256",   "core_325",            False),
    ("DeepSeek-V4.1-Flash", "M5_ULTRA_256",   "heatalloc_max_cache", False),
    ("Qwen3.8-27B",         "M5_PRO_64",      "dense_350_p3",        None),
    ("Qwen3.8-27B",         "M5_ULTRA_256",   "dense_350_p3",        None),
    ("Flint-1.1",           "DGX_SPARK_GB10", "sm12x_nvfp4_e2m3",    None),
    ("Flint-1.1",           "STRIX_HALO_128", "gfx115x_q4_q6",       None),
    ("Qwen4-35B-A3B",       "DGX_SPARK_GB10", "sm12x_nvfp4_e2m3",    True),
    ("Qwen4-35B-A3B",       "STRIX_HALO_128", "gfx115x_q4_q6",       False),
    ("Inkling-2-Mini",      "M5_PRO_64",      "nax_l0_q6",           None),
]


def run_all_plans() -> List[PlanResult]:
    return [
        plan_configuration(m, s, p, engram_in_ram=e)
        for (m, s, p, e) in CANONICAL_PLANS
    ]


def format_report(plans: List[PlanResult], drafter_plans: List[DrafterPlan]) -> str:
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append("SIOQ v0.7 RESIDENCY, SHARDING & CONCURRENCY-FIRST FLEET SPEEDUP PLANNER")
    lines.append("=" * 124)
    header = (
        f"{'Plan (Model / SKU / Profile)':<56} "
        f"{'GPU GiB':>8} {'Tot GiB':>8} {'WiredFree':>9} {'Shards':>6} "
        f"{'Dec16x':>7} {'S(75/25)':>8} {'S(57/43)':>8} {'S(22/78)':>8}"
    )
    lines.append(header)
    lines.append("-" * 124)

    for p in plans:
        s75 = p.fleet_scores["interactive_75_25"]["s_fleet"]
        s57 = p.fleet_scores["warm_cache_57_43"]["s_fleet"]
        s22 = p.fleet_scores["cold_cache_22_78"]["s_fleet"]
        label = f"{p.model} / {p.sku} / {p.profile}"
        lines.append(
            f"{label:<56} "
            f"{p.gpu_resident_gib:8.2f} {p.total_resident_gib:8.2f} "
            f"{p.wired_headroom_gib:9.2f} {p.num_shards:4d}x{int(p.shard_cap_gib):2d}G "
            f"{p.est_decode_speedup_r16:6.2f}x {s75:7.2f}x {s57:7.2f}x {s22:7.2f}x"
        )
        lines.append(
            f"    -> experts={p.experts_gib:.2f} GiB (avg {p.avg_expert_bpw:.3f} bpw), "
            f"mtp={p.mtp_gib:.2f} GiB, non_exp={p.non_expert_gib:.2f} GiB, "
            f"engram_ram={p.engram_ram_gib:.2f} GiB, engram_nvme={p.engram_nvme_gib:.2f} GiB"
        )
        lines.append(f"    -> KV frontier: {p.kv_frontier_note}")
        if p.layer_allocations:
            prot = [la for la in p.layer_allocations if la.protected]
            min_tail = min(la.w2_bpw for la in prot) if prot else 0.0
            lines.append(
                f"    -> HeatAlloc safety: {len(prot)} protected layers (L15 + tail L35-39), "
                f"min protected w2={min_tail:.2f} bpw (strictly > 2.00b)"
            )
        for w in p.warnings:
            lines.append(f"    [!] {w}")

    lines.append("")
    lines.append("=" * 114)
    lines.append("SPECULATIVE DRAFTER OPTIMIZER (SIOQ + HEAD8/4b + 65K draft-vocab.txt)")
    lines.append("=" * 114)
    d_hdr = (
        f"{'Drafter':<24} {'Profile':<18} {'BF16 GiB':>8} {'SIOQ GiB':>12} "
        f"{'Saved':>7} {'BW Red':>7} {'Head BF16->8b/4b':>18} {'r_verify(c=1/4/16)':>18}"
    )
    lines.append(d_hdr)
    lines.append("-" * 114)
    for dp in drafter_plans:
        q_str = (
            f"{dp.quant_ram_low_gib:.2f}-{dp.quant_ram_high_gib:.2f}"
            if dp.quant_ram_low_gib != dp.quant_ram_high_gib
            else f"{dp.quant_ram_low_gib:.2f}"
        )
        head_str = f"{dp.head_bf16_gib:.2f}->{dp.head_head8_65k_gib:.2f}/{dp.head_int4_65k_gib:.2f}"
        rv = dp.adaptive_r_verify
        rv_str = f"{rv[1]}/{rv[4]}/{rv[16]}"
        lines.append(
            f"{dp.name:<24} {dp.sioq_profile:<18} {dp.bf16_ram_gib:8.2f} {q_str:>12} "
            f"{dp.ram_saved_gib:6.2f}G {dp.weight_bw_reduction_x:6.2f}x {head_str:>18} {rv_str:>18}"
        )
    lines.append("=" * 114)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="SIOQ v0.7 ILP Residency Planner, Histogram Mixed-Tier Allocator & Drafter Optimizer"
    )
    parser.add_argument("--all", action="store_true", help="Print full verified residency & speed table")
    parser.add_argument("--model", choices=sorted(MODELS.keys()), help="Target model")
    parser.add_argument("--sku", choices=sorted(SKUS.keys()), help="Target silicon SKU")
    parser.add_argument(
        "--profile",
        choices=[
            "L0", "l0_v6", "mixed_3tier_v6", "mixed_4tier_v6", "max_tps_c_v6",
            "core_300", "core_325", "ram_fit", "heatalloc_max_cache", "dense_350_p3",
            "sm12x_nvfp4_e2m3", "gfx115x_q4_q6", "nax_q4_q6", "nax_l0_q6",
        ],
        help="SIOQ profile",
    )
    parser.add_argument("--router-histogram", type=str, default=None, help="Path to [40][384] router histogram JSON")
    parser.add_argument("--engram-raw", action="store_true", help="Disable row-tANS for Engram")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.all or (not args.model and not args.sku):
        plans = run_all_plans()
    else:
        if not (args.model and args.sku and args.profile):
            parser.error("Specify --model, --sku, and --profile together (or pass --all)")
        plans = [
            plan_configuration(
                args.model, args.sku, args.profile, use_engram_tans=not args.engram_raw
            )
        ]

    drafters = [optimize_drafter(k) for k in DRAFTERS]

    if args.json:
        payload = {
            "plans": [asdict(p) for p in plans],
            "drafters": [asdict(d) for d in drafters],
            "csa2_bytes_per_tok": CSA2_BYTES_PER_TOK,
            "csa2_1m_kv_gib": round(csa2_kv_gib(1_048_576, 1, False), 4),
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_report(plans, drafters))
    return 0


if __name__ == "__main__":
    sys.exit(main())
