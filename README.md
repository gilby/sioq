# SiOQ — Silicon-Optimized Quantization (`v0.9.6-beta`)

> [!NOTE]
> **Beta (Pre-1.0):** SiOQ `v0.9.6-beta` (wire container ABI `0.9.6`, magic `"SIOQ0001"`, backward-compatible reader for `v0.5..v0.9.5`) is currently in beta. The binary container specification, header fields, tier definitions, and reference tooling are subject to change prior to `1.0`.

**SiOQ** *(pronounced "sigh-ock" — **Si**licon-**O**ptimized **Q**uantization)* is **a zero-copy mmap weight format and mixed-precision packaging/kernel stack** designed to stay hardware- and model-agnostic at the container layer while cleanly separating canonical quantization math (`Family H` & `Family T`) from silicon ISA tile ABIs (`layout_abi`) and offline static-graph export targets (`sioq_export.py`).

One shared 256-byte container format produces lean, page-aligned weight packs for **each silicon generation**—hardware-verified across **Apple M5 Pro / Max / Ultra Metal 4.1 NAX (`nax`)**, **Apple M1–M4 Metal 3.2 SIMD (`msimd`)**, **NVIDIA Blackwell Workstation/Edge (`sm12x`: DGX Spark GB10 `sm_121a`, RTX Pro 6000, RTX 5090)**, **NVIDIA Volta (`sm70`: Tesla V100)**, and **AMD RDNA 3.5 (`gfx115x`: Strix Halo `gfx1151`, ROCm/HIP & Vulkan 1.3)**, with portable canonical distribution (`SIOQ_ABI_CANONICAL = 16`), single-pass lossless ABI repacking (`sioq_repack.py`), dedicated tile ABIs for **NVIDIA Ampere (`sm8x`)**, **NVIDIA Ada Lovelace (`sm89`, native FP8 TC)**, **Hopper (`sm90`)**, **Datacenter Blackwell (`sm100`)**, **AMD CDNA 3 (`cdna3` with lossless `E4M3FN → E4M3FNUZ` NaN scrub)**, **AMD CDNA 4 (`cdna4`, native OCP `MXFP4`)**, **AMD RDNA 4 (`rdna4`)**, and **Intel Arc Battlemage (`xe2`, Vulkan `VK_KHR_cooperative_matrix` + 64 MiB discrete staging)**, plus offline static-graph exporters (`sioq_export.py`) for NPUs and Cloud Systolic ASICs.

- **Full Wire Format & Arithmetic Specification:** [SPEC.md](SPEC.md) *(v0.9.6, wire magic `"SIOQ0001"`, normative header [`include/sioq_format.h`](include/sioq_format.h))*
- **Cross-Silicon Hardware, Shootout & Live Serving Receipts:** [BENCHMARKS.md](BENCHMARKS.md)
- **Shared Reference Zig Runtime Modules:** [`zig/sioq_loader.zig`](zig/sioq_loader.zig), [`zig/siokv_cache.zig`](zig/siokv_cache.zig), [`zig/sam_lookup.zig`](zig/sam_lookup.zig)
- **Serving Engine ([`gilby/TensorFold` fork](https://github.com/gilby/TensorFold/tree/sioq), `sioq` branch):** forked from `ashhart/TensorFold` with native SiOQ & DynaMoE support
- **Pre-Converted Pure-SiOQ Models:** See [Pre-Converted Models & Serving Quick Start](#pre-converted-models--serving-quick-start) below (covering Apple Silicon `nax`/`msimd`, NVIDIA Blackwell `sm12x`, NVIDIA Volta `sm70`, and AMD RDNA 3.5 `gfx115x`).

---

## What's New in SiOQ v0.9.6 (Blackwell Native `QMMA.SF`/`OMMA.SF`, 3-Silicon Kernel Upgrades, Canonical Integrity & Warp-Indexed `L0_BF16_TOP3`)

- **Blackwell `sm_121a` Native Block-Scaled Tensor Core MMA (`cuda/sioq_sm12x.cu`, `-gencode=arch=compute_121a,code=sm_121a`):** Hardware-verified `max_abs_err = 0.000e+00` on NVIDIA DGX Spark GB10 (`1,891 MHz` serving cap, native SASS verified via `cuobjdump -sass`):
  - **`QMMA.SF` `MXFP4 W4A8` (`Class A`):** **`47.03 TOPS`** (`2.0×` vs v0.9.5 `23.62 TOPS`) using ephemeral GPU load-time `32×4×4` scale-factor atom swizzling (`sioq_sm12x_swizzle_scales_32x4x4`, keeping `.sioq` and `.sioq-scales` 100% canonical on disk).
  - **`QMMA.SF` `FP6_E2M3 W6A8` (`Class A`):** **`46.37 TOPS`** (**`4.36×`** vs v0.9.5 `10.64 TOPS`) using bijective `SIOQ_ABI_FLAG_FP6_SPLIT_4_2` (`1u << 2`) + carry-free SWAR unpack.
  - **`OMMA.SF` `NVFP4 W4A4` (opt-in `Class B`, `--optimize speed`):** **`100.43 TOPS`** (`0.171 ms`, **`8.98×`** vs v0.9.5 `11.18 TOPS`).
  - **Dual-`QMMA.SF` `ROT_H128 + MXFP4 + RM(1,3)` (`4.78 bpw`):** `+2.03 dB` SQNR over plain `MXFP4` (`18.95 → 20.98 dB`), verified `max_abs_err = 0.000e+00` at **`35.33 TOPS` (`0.486 ms`)** on GB10 while reusing loaded `A_e4m3` registers.
- **Zero-Wire-Break `0-ULP` Kernel Upgrades Across All 3 GPU Architectures:**
  - **NVIDIA GB10 (`sm_121a`):** Shared `BM=128, BN=64, BK=64` bank-free `+16 B` smem + 2-stage `cp.async` + `GROUP_M=8` L2 swizzle + 5-shuffle warp `FWHT-128` lifts `HI8_ROW` to **`64.20 TOPS` (`2.28×`)**, `HI4`/`HSQ4-Unif-G8`/`HSQ4-G16` to **`63.36–63.75 TOPS` (`6.3×`)**, `HI6` (`ROW`/`G128`) to **`61.80/48.94 TOPS`**, `POP25` to **`52.53 TOPS` (`7.35×`)**, and cold-DRAM `stripe32` `POP25`/`CPT-I8`/`PRQ-I8` decode to **`23.2–26.2 µs` (`159.9–181.2 GB/s`, `2.05–2.31×`)** (`0/8192` & `0/128` `0-ULP`, `0 B` spills).
  - **Apple M5 Max (`Metal 4.1 NAX`):** 256B constant-LUT `HSQ4-G16` **`74.08 TOPS`** (`1.32×`), `cap=16` `BLK128` **`66.37 / 70.84 TOPS`** (`1.37–1.39×`), new `HI6` (`ROW`/`G128`) **`61.50 / 56.31 TOPS`** (`45.0 µs` decode), warp-shuffle `FWHT-128`, and 32-row stripe-major coalesced `POP25`/`CPT-I8` decode (`50.7 / 56.2 µs`, `1.4×` faster).
  - **AMD Strix Halo (`ROCm/HIP gfx1151`):** 2-stage double-buffered `40 KiB` LDS + zero-spill `__launch_bounds__(256, 1)` lifts `HI8_BLK128` to **`24.60 TOPS` (`2.22×`)**, `HSQ4-G16` to **`32.91 TOPS`**, `HI6_G128` to **`29.23 TOPS`**, `POP25` to **`32.85 TOPS` (`8.76×`)**, Wave32 `HI8`/`HSQ4`/`HI6` decode (`90.7–161.6 µs` cold GTT), and `stripe32` `POP25`/`CPT-I8`/`PRQ-I8` decode (**`37.4–64.5 µs`**, **`2.40–4.14×`** vs row-major `154.9 µs`).
- **Warp-Indexed GPU Lossless `L0_BF16_TOP3` `lm_head` GEMV (`0-ULP`):** Wire-compatible (`0` extra `aux` bytes) 8-lane/tile warp-prefix-sum decoder verified live across all 3 GPUs on `150,144 × 2,048` `lm_head` (`10.84 bpw`, `-32.2%` VRAM): **Apple M5 Max `0.790 ms` (`527.3 GB/s`, `1.38×` faster than uncompressed BF16 `1.092 ms`, `0/128` `0-ULP`)**, **NVIDIA GB10 `1.851 ms` (`225.2 GB/s`, `94.6%` DRAM roof)**, and **AMD Strix Halo `2.176 ms` (`191.5 GB/s`, `84.7%` GTT roof)**.
- **Container Integrity, Packer Policy & `FP8 E4M3` Pre-Shift:**
  - Fail-closed unknown `abi_flags` (`SIOQ_ERR_UNSUPPORTED` in C & Zig), canonical inverse-unswizzle `weights_sha256` across `FP6_SPLIT_4_2`, and self-verifying `sioq_repack_abi()`.
  - `HI6` defaults to `SIOQ_SCALE_HI_G128_F16` (`+4.3–6.2 dB` on real tensors), `--act-mode auto` assigns Col-TP (`I8_ROT`) vs Row-TP (`I8_BLK128`), shared input-site rotation seeds (`q/k/v`, `gate/up`), pack-time `-0.0 → +0.0` canonicalization, `NVFP4` `aux_bytes = 0`, and 4-op SWAR `FP8 E4M3` exponent-folded `MXFP4` pre-shift (`0-ULP` for `spread 0..11`).

---

## What's New in SiOQ v0.9.5 (Block-128 TP-Invariant A8, Two-Sided LDLQ, Per-K=128 Trellis Scales & 7-Domain KL Harness)

- **Block-128 `A8` Activations (`SIOQ_ACT_I8_BLK128 = 3`, `--act-mode i8-blk128`):** Replaces token-global absmax with one FP32 scale per 128-element K-block (`[M, K/128]`), eliminating cross-block outlier bleed (**`+5.53–6.32 dB` GEMM SNR**, `4.3×` lower MSE on outlier-heavy activations), guaranteeing **exact `0-ULP` Row-TP invariance (`TP=1 == TP=2 == TP=4 == TP=8`)** across 128-aligned splits, and running single-pass rotation+quantization across all three silicon backends:
  - **Apple M5 Max (`Metal 4.1 NAX`):** `0/8192` `0-ULP` parity — `48.42 TOPS` (`HI8`), `50.68 TOPS` (`HSQ4-Unif-G8`), `39.99 TOPS` (`CPT-I8 ROW_U4_G128`), `39.77 TOPS` (`CPT-I8 G128_F16`) at `M=512, 4096²`.
  - **NVIDIA DGX Spark GB10 (`CUDA sm_121a`):** `0/8192` `0-ULP` parity (`M=1,4,16,64`) — `27.23 TOPS` (`M=512`) / `28.27 TOPS` (`M=2048`), only **`-3.4%`** vs zero-drain `HI8` (`29.25 TOPS`).
  - **AMD Strix Halo (`ROCm 7.1 HIP gfx1151`):** `0/8192` `0-ULP` parity (`M=1,4,16,64`, `20.5 KiB` LDS 2-WG/CU + `#pragma clang fp contract(off)`) — `24.86 TOPS` (`M=512`) / `27.30 TOPS` (`M=2048`) on `HSQ4-Unif-G8` (**faster than zero-drain `23.47 TOPS` at `M=512`**) and `23.88 TOPS` (`M=512`) on `HI8`.
- **`+0 B` Offline Quantizer & Calibration Pipeline (`src/encoder/sioq_hessian.c`, `tools/collect_hessian.py`, `tools/sioq_sensitivity.py`, `tools/sioq_heal_scales.py`):**
  - **Live-Diagonal Damping & Dead-Column Zeroing:** Cholesky damping computed strictly over live columns (`diag(H) > 0`), with dead columns zeroed prior to LDLQ error feedback.
  - **Two-Sided `H_in` + Shared Residual-Stream `H_out` LDLQ (`sioq_hessian_quantize_matrix_2sided`, `--hessian-full`):** Jointly propagates quantization error across `H_in [K, K]` and shared per-layer `[D, D]` `H_out` into standard wire-compatible trellis containers (`+0 B` overhead).
  - **Full-`H_in` LDLQ into `HSQ4` (`sioq_hsq4_hessian_encode_packed`, `--hessian-full`):** Cuts `H_in`-weighted proxy MSE by **`33.2%` (`66.8%` of RTN MSE)** at **`+0 B`** wire cost while remaining 100% compatible with existing `HSQ4` kernels.
  - **2-Point Floor-Cancelling Domain KL Sensitivity & `SIQSENS1` Allocator (`tools/sioq_sensitivity.py`):** Computes `max(0, KL_low - KL_high)` with `0.3*max + 0.7*weighted_mean` worst-domain blending, `20×` nonzero-median winsorization, CRC32C-verified `SIQSENS1` output, and Lagrangian quarter-step `MIXED_EXPERT_BANK` allocation.
  - **KL-Guided `.sioq-scales` Sidecar Calibration (`tools/sioq_heal_scales.py --mode kl`):** Diagonal Fisher-Newton FP16 scale refinement across `HSQ4`, `HI8`/`HI6`/`HI4`, and `TRELLIS_I8` (`TILE128`, `ROW_U4_G128`, `G128_F16`) with strict rollback if KL does not improve.
- **Per-`K=128` Block-Scaled Trellis Modes (`SIOQ_SCALE_TRELLIS_G128_F16 = 16`, `SIOQ_SCALE_TRELLIS_ROW_U4_G128 = 17`, `--trellis-scale row-u4-g128 | g128-f16`):** Eliminates cross-column variance blowup on hetero-RMS MoE weights (**`+3.98–8.81 dB`** over `TILE128_FP16` in `2.0–3.0 bpw` `CPT-I8`), with `ROW_U4_G128` delivering **`99.9%`** of `G128_F16`'s quality at **`4×` lower scale overhead (`+0.03125 bpw`)** and sharing the exact `K=128` drain with `SIOQ_ACT_I8_BLK128` (`0` extra drains, `39.99 TOPS` `0-ULP` on Apple M5 Max).
- **7-Domain Full-Vocab KL + Confident-Flips Evaluation Harness (`tools/eval_suite_kl.py`):** Exact FP64 full-vocab Forward KL, Reverse KL, ΔPPL, Top-1 agreement, and Confident Flips (`p >= 0.90`) over single-doc unpacked samples with assistant-only masking across 7 domains (`code`, `json_sql`, `math_science`, `tool_use`, `long_context_16k`, `chat_prose`, `multilingual`) + `wikitext2`, automatic SHA-256 `calib_doc_overlap_count == 0` guard, `Morrowmake/fitq` held-out `v4` 84-doc adapter, and BF16 self-noise floor (`bs=1` vs `bs=16`).

### Retained `v0.9.4` (Hardware-Exact Presets, Kurtosis Gate & Native Formats)

- **Hardware-Exact FP & INT Presets (`sioq_select_packing_name` in C + `select_packing_tiers` in `tools/sioq_pack_model.py`):** Every ABI automatically maps `--optimize speed | quality | both` to its true native hardware matrix format:
  - **Blackwell (`sm12x`, `sm100`):** `NVFP4` (4b), `FP6_E2M3` (6b), `MXFP8` (8b), `CPT_FP8` (1.5–3b), `PRQ_FP4` (2b speed).
  - **AMD CDNA 4 (`cdna4`, MI350X/355X `gfx950`):** Native OCP **`MXFP4`** (never proprietary `NVFP4`), `FP6_E2M3`, `MXFP8`, `CPT_FP8`, `PRQ_FP4`.
  - **Native-FP8, No-FP4 GPUs (`sm90` Hopper, `sm89` Ada, `cdna3` MI300X, `rdna4` `gfx120x`):** **`MXFP8`** (8b, with automatic `E4M3FNUZ` scrub on `cdna3`), **`CPT_FP8`** (1.5–3b), `HSQ4-Unif-G8` / `HSQ4-Gauss-G16` (4b).
  - **Volta (`sm70`, FP16 `HMMA.884`):** `Q8_g64` (8b), `FP6_E2M3` (6b), `NVFP4` (4b).
  - **Apple M1–M4 (`msimd`, FP16 SIMD):** `Q8_g64` / `HI8` (8b), `Q6_g64` (6b), `Q4_g64` (4b speed) / `HSQ4` (both/quality).
  - **Native INT8 Matrix Units (`nax`, `gfx115x`, `sm8x`, `xe2`, `canonical`):** `HI8` (8b), `HI6`/`Q6_g64` (6b), `HSQ4-Unif-G8`/`HSQ4-Gauss-G16` (4b), `CPT_I8` (1.5–3b), `PRQ_I8` (2b speed).
- **Automatic `CurveTQ` (`ROT_NONE`) vs `CPT` (`ROT_H128`) Kurtosis Gate (`sioq_cpt_auto_rotation`, `--cpt-rotation auto|none|h128`):** Default `--cpt-rotation auto` evaluates each weight matrix's excess kurtosis (`> 8.0`) and `max_row_rms / median_row_rms` (`> 64.0`) at pack time—engaging 2-sided `ROT_H128` automatically on heavy-tailed / ReLU² projections while retaining zero-FWHT `CurveTQ` (`ROT_NONE`) on near-Gaussian projections.
- **4 New Native Formats & Kernel Paths:**
  - **`SIOQ_TIER_FP6_E3M2 = 11` (`6.25 bpw`):** OCP MX v1.0 `FP6 E3M2` (`±28.0` wide dynamic range) + L2-optimal per-32 `UE8M0` scales (`25.60 dB` Gaussian / `47.01 dB` on `±24` outlier stress).
  - **`SIOQ_TIER_AFFINE_Q8_G64 = 15` (`8.50 bpw`):** 8-bit unsigned affine `w = s*q + b` (`1 B/wt` + packed per-64 FP16 `(scale, bias)`, `45.62 dB` SQNR) for `msimd`, `sm70`, and `gfx115x`.
  - **`SIOQ_ABI_NV_SM89 = 13` (`4 KiB` align):** Dedicated NVIDIA Ada Lovelace (`sm_89`) ABI with native FP8 Tensor Cores, cleanly separated from Ampere (`sm8x = 5`) and Gate A5 9-ABI repack-verified.
  - **AMD RDNA 3.5 (`gfx1151`) Native `W4A4` `iu4` WMMA & `HSQ4-Unif-G8` Prefill Kernels (`hip/sioq_gfx115x.hip`):** Hardware-verified `0-ULP` (`0/8192` mismatches) on live Radeon 8060S (`aimax1`): **`67.54 TOPS`** (`v_wmma_i32_16x16x16_iu4_w32`, `1.97×` vs `HI4_ROW_U4` `34.29 TOPS` and `2.14×` vs `HI8` `31.51 TOPS`) and **`33.85 TOPS`** zero-LUT `HSQ4-Unif-G8` (`iu8` WMMA).

### Retained `v0.9.3` (`Speed` / `Quality` / `Both` Packing Stack)

- **Unified `--optimize speed | quality | both` Packing & Planning (`tools/sioq_pack_model.py`, `tools/sioq_planner.py`, `sioq_select_packing_name`):** First-class optimization presets across every bit level (`L0`, `8b`, `6b`, `4b`, `3b`, `2.5b`, `2b`, `1.5b`) and silicon ABI:
  - **4-Bit (`HSQ4`, `SIOQ_TIER_HSQ4 = 18`):**
    - **Zero-LUT `HSQ4-Unif-G8`** (`SIOQ_SCALE_HSQ4_ROW_U2_G8 = 14`, `w_i8 = (2*q-15)*(2*(4-cg))`, **`81.20 TOPS`** Metal 4.1 NAX prefill — faster than `HI4_ROW_U4` `79.54 TOPS` at `+0.30–0.50 dB` higher SQNR — default for **Speed** & **Both**, verified live on `Flint-1.1-SiOQ-4.5bpw-gfx115x`).
    - **16B Gaussian LUT `HSQ4-Gauss-G16-U4`** (`SIOQ_SCALE_HSQ4_ROW_U4_G16 = 8`, `+0.87–1.10 dB` over `HI4_ROW_U4` — default for **Quality**, verified live from BF16 on `GLM-5.3-Flash-SiOQ-4.4bpw-nax` at **`205/228 [89.9%]`** and `GLM-5.3-SiOQ-4.2bpw-nax` at **`200/228 [87.7%]`**).
  - **1.5–3.0-Bit (`CPT-I8` / `CPT-FP8` + `CurveTQ` + `PRQ` + Direct-NAX `POP25`):**
    - **`SiOQ-CPT` (`SIOQ_CB_CPT_I8 = 1`, `SIOQ_CB_CPT_FP8 = 2`):** 2-mul top-5-bit sum symmetric zero-mean 64B Gaussian LUT (`67.85 TOPS` NAX, `0-ULP`; GPU Viterbi enabled in `metal/sioq_viterbi_enc.metal` & `cuda/sioq_gpu_enc.cu`). Supports both rotation-free **`CurveTQ`** (`SIOQ_TFLAG_CURVETQ_NOROT`, `SIOQ_ROT_NONE` — zero runtime FWHT, powering `DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-{nax,sm12x}` at `209–212/228`) and **2D FWHT-128 `CPT-I8`** (`SIOQ_ROT_H128` — `+4.32 dB` on high-kurtosis ReLU² MoE experts, powering `Ergo-SiOQ-3.4bpw-nax` at `205/228` in `307.6 GiB` [`-134 GiB` vs v0.8] and `Inkling-2-Mini-SiOQ-CPT-I8-nax` at `185/228` [`+4` pts over `5.5bpw`] in `10.38 GiB` [`-38.9%`]).
    - **Direct-NAX `POP25` Upgrade:** Upgraded `k_sioq_pop25_prefill` to `32×32×128` direct `a_dev` + double-buffered `tg_w[2]` + branchless `uint64_t` window (**`74.43 TOPS`**, `3.19×` faster, `0-ULP`).
    - **`SiOQ-PRQ` (`SIOQ_TIER_PRQ_I8 = 7`, `SIOQ_TIER_PRQ_FP4 = 8`):** Stateless 16-bit seed -> 8 weights (`77.77 TOPS` prefill, **`2.6×` faster M=1 decode than `CPT-I8`**, static-NPU exportable — **Speed** winner at `1.5–2.0 bpw`).
    - **Any-Rate `RM(1,3)` Half-Bit Refinement Plane (`SIOQ_HI_KIND_RM13_HALFBIT = 3` in `.sioq-hi`):** `+0.50 bpw` extended-Hamming `[8,4]` residual plane (`+2.1–2.25 dB` per half-bit, `50.55 TOPS` fused into `CPT-I8` NAX, `0-ULP`).
  - **Lossless `L0` BF16 (`SIOQ_TIER_L0_BF16_TOP3 = 10`, `SIOQ_SCALE_L0_TOP3_EXP = 4`):** Bit-exact `0`-diff BF16 Top-3 exponent packing (`~10.9–12.6 bpw`, `-21%` to `-32%` RAM with zero weight loss — verified live on `Flint-1.1-SiOQ-L0-{sm12x,sm70}` [`48` tensors] and `Flint-1.1-SiOQ-4.5bpw-gfx115x` [`0`-diff across `307.5M` `embed_tokens` elements, `1.309×` lossless compression]).
  - **Tier 0 Zero-Wire-Change Encoders (`src/encoder/sioq_hessian.c`):** `sioq_qronos_quantize` (cross-Gram past-layer drift correction), `sioq_nvfp4_osfp4_encode` (`OSFP4` smoothing + damped `SoScale` + `Four-Over-Six` on wire-compatible `NVFP4` — **`+1.24 dB` SNR / 25% lower MSE** verified live on pure-BF16 `Qwen4-35B-A3B-SiOQ-7.6bpw-{sm12x,sm70}` and `Flint-DFlash2-SiOQ-5.2bpw-{sm12x,sm70}`), L2-optimal UE8M0 scale selection (`+0.23–0.35 dB` on single-stage BF16 -> `FP6_E2M3`), `sioq_sinq_normalize` (calibration-free Sinkhorn-Knopp), and `sioq_gha_optimize` (greedy block-balancing signed permutation).
  - **RCO Global Constrained Lagrangian Bit Allocator & `DAMP` Recurrent-State KV (`tools/sioq_planner.py`, `SIOQ_KV_PROFILE_FLAG_DAMP_STATE`):** Exact Lagrange-multiplier bisection with contrast-calibrated MoE sensitivity + decay-aware `Q8/Q6/Q4` recurrent-state quantization for GDN/KDA heads.

### Core Foundation (`v0.9.0 – v0.9.2` Retained Architecture)

- **SiOQ-DynaMoE Adaptive Hot/Cold MoE (`"SIOQHI01"`, `.sioq-hi`, `"SIQSENS1"`):** Universal `65,536 B`-aligned companion shard (`SIOQ_HDR_FLAG_HOT_COMPANION = 1u << 25`) + adaptive runtime hot-expert promotion/eviction (verified live on `DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-{nax,sm12x}`: cold `CPT-I8` + adaptive `MXFP4` hot pool achieving **`212/228 [93.0%]`**, `99.1%` lossless agreement, and `846.4 tok/s` `pp8661` on 2× DGX Spark GB10 TP2, plus concurrent `DERISKED` LoRA serving at `85.43 tok/s` `c=4` on 256 GiB Apple M5 Ultra).
- **Strict Two-Layer Separation + Lossless Single-Pass Repack (`SIOQ_ABI_CANONICAL = 16`, `tools/sioq_repack.py`):** Quantize once into canonical unswizzled distribution packs and losslessly repack in one sequential pass to any runtime GPU ABI with bit-identical `weights_sha256`, `0-ULP` dequant parity, and automatic AMD CDNA 3 `E4M3FN → E4M3FNUZ` scrub.
- **Unified Zero-Copy `mmap` Container & Integrity (`SPEC.md` §1):** Page-aligned multi-shard container (`16 KiB` Apple Silicon; `4 KiB` CUDA/ROCm/Vulkan/canonical), hardware `CRC32C`, provenance-independent `weights_sha256`, cryptographic `drafter_target_sha256` pairing, embedded `sioq_kv_profile_t`, `.sioq-scales` (`SIOQSC01`) scale-only calibration overlay, compact `nf4_row` Host PLE (`-74.2%` RAM/disk), and `.sioq-kv` (`"SIOQKV01"`) async NVMe prefix cache (`3.42–14.84 ms` cold `4K` reload, `0`-byte exact parity).
- **Cross-Silicon Verified Kernels (`0-ULP`):** Apple Metal 4.1 NAX (`metal/`), Apple Metal 3.2 SIMD, NVIDIA CUDA `sm_121a` & `sm_70` (`cuda/`), AMD ROCm/HIP `gfx1151` (`hip/`), and Vulkan 1.3 `VK_KHR_cooperative_matrix` (`vulkan/`).

---

## Why SiOQ Exists (Core Design Choices)

### 1. Silicon-Aligned Tile Layouts — One ABI per Generation, Zero Runtime Repacking
- **Problem:** Generic formats (`GGUF`, `EXL3`, `NVFP4`) either compromise for CPU/legacy layouts or collapse off their home silicon—for example, `NVFP4` runs `9.9×` slower at `c=4` on AMD Strix Halo (`13.3` vs `132.6 tok/s` for `SiOQ Speed`) without Blackwell FP4 tensor cores.
- **SiOQ's choice:** Keeps one shared 256-byte container header (`16 KiB` or `4 KiB` page-aligned zero-copy `mmap`, `CRC32C`, `weights_sha256` & `drafter_target_sha256`) and tags payloads by **silicon ISA generation** (`layout_abi`):
  - **`nax` (`1`)** — Apple M5 Pro / Max / Ultra (Metal 4.1 NAX `matmul2d`, `HSQ4`, `HI8`, `CPT-I8`, `POP25`, `Q6_g64`, `16 KiB` align)
  - **`msimd` (`2`)** — Apple M1–M4 (Metal 3.2 SIMD wide matvec + FP16 trellis; also reads `nax` packs directly, `16 KiB` align)
  - **`sm12x` (`3`)** — NVIDIA Blackwell Workstation/Edge (`sm_121a` DGX Spark GB10, `sm_120` RTX Pro 6000 / RTX 5090; `4/6 SoScale NVFP4`, Tensor Core `FP6 E2M3`, `MXFP8`, `CPT-I8` DynaMoE, `L0_BF16_TOP3`, `4 KiB` align)
  - **`gfx115x` (`4`)** — AMD Strix Halo (`gfx1151`, RDNA 3.5 Wave32 `iu8`/BF16 WMMA + zero-copy `hipHostRegisterMapped` `HSQ4-Unif-G8`, `HI8`, `Q4_g64`/`Q6_g64`/`Q8_g64`, `L0_BF16_TOP3`, `4 KiB` align)
  - **`sm70` (`6`)** — NVIDIA Volta (`Tesla V100-PCIE-32GB`, `HMMA.884` FP16 Tensor Core `QPN2` NVFP4 + `QPN6` `FP6 E2M3` + on-the-fly BF16→FP16 cast, `4 KiB` align)
  - **`sm8x` (`5`, Ampere) / `sm89` (`13`, Ada) / `sm90` (`8`, Hopper) / `sm100` (`7`, Blackwell DC) / `cdna3` (`9`) / `cdna4` (`10`) / `rdna4` (`11`) / `xe2` (`12`)** *(Gate A5 9-ABI repack-verified)*

### 2. Silicon-Specific Optimal Codecs (v0.9.3 Proof Across 3 Platforms)
- **NVIDIA Blackwell `sm_121a` (`Qwen4-35B-A3B` 6-way shootout on DGX Spark GB10):** `SiOQ v0.9.3 Speed` (`31.8 GiB`) ranked **#1 overall (`202/228 [88.6%]`)** and **fastest `c=1`/`c=4` (`123.5 tok/s` code / `215.5` wall `c=4`, `3/3` & `4/4` 0-byte parity)**, beating `FITQ-5.00` (`188/228`), `TFQ-4.60` (`188/228`), `EXL3-5.13` (`187/228`), and `NVFP4 vLLM` (`186/228`). Pure-BF16 `4/6 SoScale` NVFP4 + L2-opt `FP6_E2M3` (`Qwen4-7.6bpw-sm12x`, `31.8 GiB`) delivers `+1.24 dB` SNR over legacy ModelOpt and **`194/228 (85.1%)`** at `121.9 / 86.0 / 134.1 tok/s` MTP (`3,704 tok/s` `pp2K`).
- **AMD Strix Halo `gfx1151` (`Qwen4-35B-A3B` 5-way shootout on `aimax1`):** `SiOQ v0.9.3 Speed` (`30.70 GiB`) delivers **`83.8 / 70.1 / 81.8 tok/s`** MTP (`+35–45%` faster than `GGUF UD-Q5_K_XL` Vulkan), **`132.6 tok/s` `c=4`** (`1.72×` faster than `GGUF`, `9.9×` faster than `NVFP4` HIP), **`1,817 tok/s` `pp2K`** (`1.78×` faster than `GGUF`), and **`18.3 GiB` less RAM** while serving `4 × 131K` streams (`190/228 [83.3%]`).
- **Apple Silicon M5 Pro / Ultra (`nax`):**
  - `DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax` (`CPT-I8` CurveTQ + adaptive `MXFP4` hot pool) fits the 600B-class model in `256 GiB` at **`209/228 (91.7%)`** (`91.98 tok/s` coding + `85.43 tok/s` mixed `c=4` with concurrent `5.28 MiB` `DERISKED` LoRA).
  - `Ergo-SiOQ-3.4bpw-nax` (`CPT-I8 + ROT_H128`) shrinks **`-134.1 GiB` (`441.7 → 307.6 GiB`)** vs v0.8 with **zero quality loss (`205/228 [89.9%]`, `100%` 0-byte `spec==plain` & `c=4` parity)**.
  - `Inkling-2-Mini-SiOQ-CPT-I8-nax` (`10.38 GiB`, `-38.9%` vs `5.5bpw`) beats the `5.5bpw` NVFP4/MXFP8 baseline by **`+4` items (`185/228` vs `181/228`, `0` wrong-answer regressions)**.
  - `GLM-5.3-Flash-SiOQ-4.4bpw-nax` (`HSQ4-Gauss-G16` from BF16, `164.07 GiB`) reaches **`205/228 (89.9%)`** (`20/20` IF, `8/8` LC, `3 × 1M` live BF16 KV on 256 GiB).

---

## Naming Convention (Static & SiOQ-DynaMoE Split Cold + Shared Hot)

| Pack Role | Repository Slug Pattern | Examples |
|---|---|---|
| **Static SiOQ Pack** | `<Model>-SiOQ-<L0 \| X.Ybpw>-<ISA>` | `DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax`<br>`GLM-5.3-Flash-SiOQ-4.4bpw-nax`<br>`Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x` |
| **DynaMoE Cold Pack** *(standalone runnable)* | `<Model>-SiOQ-DynaMoE-<X.Ybpw>-<ISA>` | `DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax`<br>`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-sm12x` |
| **Shared Hot Companion** *(ABI-neutral, shared across cold packs)* | `<Model>-SiOQ-Hot-<Tier>` | `Kimi-K3.1-Pro-SiOQ-Hot-MXFP4`<br>`GLM-5.3-SiOQ-Hot-HI4` |
| **Companion Drafter** *(optional speculative drafter)* | `<Model>-<Drafter>-SiOQ-<Tier \| X.Ybpw>[-<ISA>]` | `Flint-DFlash2-SiOQ-5.2bpw-sm12x`<br>`Inkling-2-Mini-DFlash2-SiOQ-L0-sm70` |

- **Static Precision `<L0 | X.Ybpw>`:** Either `L0` (lossless release weights with zero quantization loss relative to upstream, including bit-exact `L0_BF16_TOP3` compression) or `<X.Y>bpw` (measured effective bits-per-weight rounded to 1 decimal place).
- **Hardware `<ISA>`:** `nax` (Apple M5+), `msimd` (Apple M1–M4), `sm12x` (NVIDIA DGX Spark GB10 / RTX Pro 6000 / RTX 50), `gfx115x` (AMD Strix Halo `gfx1151`), `sm70` (NVIDIA Volta V100), `sm8x` (Ampere), `sm89` (Ada), `sm90` (Hopper), `sm100`, `cdna3`/`cdna4`/`rdna4`, `xe2`, or `canonical`.
- **No RAM-SKU suffixes** on DynaMoE packs: a single DynaMoE cold + hot pair scales elastically across RAM budgets via `TF_SIOQ_DYNAMOE_HOT_GIB`.

---

## Pre-Converted Models & Serving Quick Start

All pure-`SIOQ0001 v0.9.3` packs (`0` `.safetensors` files) are served directly by [`gilby/TensorFold` (`sioq` branch)](https://github.com/gilby/TensorFold/tree/sioq) (and `mlx_tf` for `Ergo`). Full per-model receipts live in [BENCHMARKS.md](BENCHMARKS.md).

| Model Pack (SiOQ v0.9.3) | Target Hardware | v0.9.3 Quantization Recipe (Container Internal) | On-Disk Size | Quality (`/228`) | Hugging Face / Status |
|---|---|---|---:|---:|---|
| **`DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax`** | Apple M5 Ultra (512 GiB, `nax`) | Lossless `L0` release `MXFP4` + `FP8` (`0` bits lost) | `287.1 GiB` | **`212 (93.0%)`** | [unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-L0-msimd`** | Apple M3 Ultra (512 GiB, `msimd`) | Lossless `L0` release `MXFP4` + `FP8` (Metal 3.2 SIMD) | `287.1 GiB` | `212 (93.0%)` | [unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-L0-msimd](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-L0-msimd) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-nax`** | Apple M5 Ultra (256 GiB, `nax`) | Mixed `CPT-I8` CurveTQ + `MXFP4` (`2.9 bpw`) | `~185 GiB` | **`209 (91.7%)`** | [unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-nax](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-nax) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax`** | Apple M5 Ultra (256 GiB, `nax`) | Cold `CPT-I8` CurveTQ (`ROT_NONE`, 12b) + adaptive `MXFP4` hot pool | `148.2 GiB` | **`209 (91.7%)`** | [unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-sm12x`** | 2× DGX Spark GB10 TP2 (`sm12x`) | Mixed `CPT-I8` + `MXFP4` (`sm_121a`, RoCE TP2) | `~185 GiB` | **`212 (93.0%)`** | [unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-sm12x](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-sm12x) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-sm12x`** | 2× DGX Spark GB10 TP2 (`sm12x`) | Cold `CPT-I8` CurveTQ + adaptive `MXFP4` hot pool (`sm_121a`) | `148.2 GiB` | **`212 (93.0%)`** | [unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-sm12x](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-sm12x) |
| **`DeepSeek-V4.1-Flash-1214-DERISKED-lora`** | Apple Silicon (`L0`, `2.9bpw`, `DynaMoE`) | Rank-8 SVD LoRA (`26× attn.wo_b`, `5.28 MiB` GPU, 0-B base diff) | `10.57 MiB` | *5/5 sep* | [unigilby/DeepSeek-V4.1-Flash-1214-DERISKED-lora](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-DERISKED-lora) |
| **`GLM-5.3-SiOQ-4.2bpw-nax`** | Apple M5 Ultra (512 GiB, `nax`) | `623× HSQ4-Gauss-G16` + `24× HI8_ROW+ROT_HWIDE` + `INT8`/`BF16` | `374.73 GiB` | **`200 (87.7%)`** | [unigilby/GLM-5.3-SiOQ-4.2bpw-nax](https://huggingface.co/unigilby/GLM-5.3-SiOQ-4.2bpw-nax) *(v0.9.3 staged)* |
| **`GLM-5.3-Flash-SiOQ-4.4bpw-nax`** | Apple M5 Ultra (256 GiB, `nax`) | BF16-streamed `HSQ4-Gauss-G16` MoE + `HI8_ROW+ROT_HWIDE` dense | `164.07 GiB` | **`205 (89.9%)`** | [unigilby/GLM-5.3-Flash-SiOQ-4.4bpw-nax](https://huggingface.co/unigilby/GLM-5.3-Flash-SiOQ-4.4bpw-nax) *(v0.9.3 staged)* |
| **`Ergo-SiOQ-3.4bpw-nax`** | Apple M5 Ultra (512 GiB, `nax`) | Pure `SIOQ0001`: `126× CPT-I8 + ROT_H128` MoE + `non_moe.sioq` (`-134 GiB`) | `307.63 GiB` | **`205 (89.9%)`** | [unigilby/Ergo-SiOQ-3.4bpw-nax](https://huggingface.co/unigilby/Ergo-SiOQ-3.4bpw-nax) *(v0.9.3 staged)* |
| **`Inkling-2-Mini-SiOQ-CPT-I8-nax`** | Apple M5 Pro/Ultra (`nax`) | `CPT-I8` MoE (`8.01 GiB`) + `Q6_g64` NAX trunk (`-38.9%` vs `5.5bpw`) | `10.38 GiB` | **`185 (81.1%)`** | Staged v0.9.3 *(+4 pts vs `5.5bpw`)* |
| **`Inkling-2-Mini-SiOQ-5.5bpw-nax`** | Apple M5 Pro (64 GiB, `nax`) | `Q6_g64` NAX trunk + lossless `NVFP4`/`MXFP8` MoE/Vision | `16.97 GiB` | `181 (79.4%)` | [unigilby/Inkling-2-Mini-SiOQ-5.5bpw-nax](https://huggingface.co/unigilby/Inkling-2-Mini-SiOQ-5.5bpw-nax) |
| **`Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x`** | NVIDIA DGX Spark GB10 (`sm12x`) | Pure-BF16 `4/6 SoScale NVFP4` MoE/PLE/MTP + L2-opt `FP6_E2M3` dense | `31.77 GiB` | **`194 (85.1%)`** | [unigilby/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x](https://huggingface.co/unigilby/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x) *(v0.9.3 staged)* |
| **`Qwen4-35B-A3B-SiOQ-9.1bpw-sm12x`** | NVIDIA DGX Spark GB10 (`sm12x`) | Pure-BF16 L2-opt `FP6_E2M3` MoE + `MXFP8` dense + lossless `BF16 lm_head` | `39.21 GiB` | **`193 (84.6%)`** | [unigilby/Qwen4-35B-A3B-SiOQ-9.1bpw-sm12x](https://huggingface.co/unigilby/Qwen4-35B-A3B-SiOQ-9.1bpw-sm12x) *(v0.9.3 staged)* |
| **`Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x`** | AMD Strix Halo `gfx1151` (128 GiB) | `Q4_g64` MoE/PLE + `Q6_g64` GDN + `Q8_g64` dense/`lm_head`/MTP | `30.70 GiB` | **`190 (83.3%)`** | [unigilby/Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x](https://huggingface.co/unigilby/Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x) *(v0.9.3 staged)* |
| **`Flint-1.1-SiOQ-L0-sm12x`** + **`DFlash2-5.2bpw`** | NVIDIA DGX Spark GB10 (`sm12x`) | Lossless `48× L0_BF16_TOP3` + `NVFP4`/`BF16` + paired `4/6 SoScale` DFlash2 | `21.14 + 0.24 GiB` | **`146 (94.2%†)`** | [unigilby/Flint-1.1-SiOQ-L0-sm12x](https://huggingface.co/unigilby/Flint-1.1-SiOQ-L0-sm12x) *(v0.9.3 staged)* |
| **`Flint-1.1-SiOQ-4.5bpw-gfx115x`** | AMD Strix Halo `gfx1151` (128 GiB) | `141× HSQ4-Unif-G8` MoE + `197× HI8` dense + `L0_BF16_TOP3` `embed` | `20.78 GiB` | **`142 (62.3%†)`** | [unigilby/Flint-1.1-SiOQ-4.5bpw-gfx115x](https://huggingface.co/unigilby/Flint-1.1-SiOQ-4.5bpw-gfx115x) *(v0.9.3 staged)* |
| **Volta `sm70` Suite (6 packs)** | NVIDIA Tesla V100-32GB (`sm70`) | `Flint-1.1 L0` (`48× L0_BF16_TOP3`), `Qwen4-7.6bpw` (`4/6 SoScale NVFP4` + `FP6_E2M3`), `Inkling-2-Mini L0` + 3 paired `DFlash2` | `0.24–31.71 GiB` | *see §5.4* | Staged v0.9.3 (`layout_abi=6`) |

*† Always-on `<think>` model; `Flint-1.1-SiOQ-L0-sm12x` achieved `146/155 (94.2%)` on all items completing inside the 512-token suite cap.*

```bash
# 1. Download a SiOQ v0.9.3 pack from Hugging Face (e.g., DeepSeek-V4.1-Flash-1214 DynaMoE for 256 GiB Apple Silicon)
hf download unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax \
    --local-dir ./DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax
hf download unigilby/DeepSeek-V4.1-Flash-1214-engram \
    --local-dir ./DeepSeek-V4.1-Flash-1214-engram

# 2. Clone and build the gilby/TensorFold fork (sioq branch -> v0.9.3)
git clone -b sioq https://github.com/gilby/TensorFold.git TensorFold-sioq
cd TensorFold-sioq && zig build dsv41-metal-serve -Doptimize=ReleaseFast

# 3. Serve (optionally add TF_DSV41_LORA_DIR + TF_DSV41_LORA_ALIAS for concurrent DERISKED LoRA serving)
TF_EXPERIMENTAL=deepseek \
TF_DSV41_ENGRAM_DIR=../DeepSeek-V4.1-Flash-1214-engram \
TF_DSV41_ASSETS=../DeepSeek-V4.1-Flash-1214-engram \
    ./zig-out/bin/tensorfold-dsv41 serve \
    ../DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax \
    --host 127.0.0.1 --port 8080 --context 65536 --parallel 4
```

---

## Building, Testing & Packaging Tools

```bash
# Build reference C11 library, tests, benchmarks & run full C (ASan+UBSan) + Spec-Sync + Python + Zig + Privacy suite
make all && make test

# Run individual verification checks
python3 tests/test_spec_sync.py
python3 tests/test_planner_and_convert.py
zig test -lc zig/sioq_loader.zig && zig test -lc zig/siokv_cache.zig && zig test zig/sam_lookup.zig
python3 tools/privacy_check.py

# Inspect residency, concurrency & RCO/SAGE bit-allocation planner across Apple M5, DGX Spark GB10, and Strix Halo SKUs
python3 tools/sioq_planner.py --all

# Evaluate HSQ4 / HI8 / HI6 / HI4 vs Q6_g64 / Q4_g64 / NVFP4 offline codec quality gate
python3 tools/sioq_hi_eval.py --self-test

# Pack a canonical v0.9.4 container (--optimize speed | quality | both; --cpt-rotation auto|none|h128; supports --work-dir/--resume & --gpu)
python3 tools/sioq_pack_model.py \
    --input /path/to/model_dir \
    --output /path/to/model_canonical_sioq \
    --abi canonical --optimize both --cpt-rotation auto --work-dir /tmp/sioq_work --resume

# Distributed / multi-worker layer-sharded packing (bit-identical weights_sha256 to single-process pack)
python3 tools/sioq_pack_dist.py \
    --input /path/to/model_dir \
    --output /path/to/model_canonical_sioq \
    --work-dir /tmp/sioq_dist_work --local-workers 4 \
    --abi canonical --optimize quality --expert-tier CPT_I8_250 --gpu

# Generate & fail-closed validate a .sioq-scales (SIOQSC01) Hessian-weighted FP16 scale-only calibration sidecar
python3 tools/sioq_heal_scales.py \
    --base /path/to/model_canonical_sioq \
    --ref /path/to/model_dir \
    --out /path/to/model_canonical_sioq/model.sioq-scales

# Losslessly repack canonical container to any silicon ABI (0-ULP, identical weights_sha256)
python3 tools/sioq_repack.py /path/to/model_canonical_sioq /path/to/model_nax_sioq --abi nax

# Export Family H canonical container to an offline static-graph NPU/ASIC bundle (fails closed on Family T)
python3 tools/sioq_export.py /path/to/model_canonical_sioq /path/to/export_tpu --target tpu-pallas
```

---

## Credits & Acknowledgements

SiOQ is an independent, clean-room binary container specification and kernel/tooling stack that builds upon open research, industry numeric standards, and foundational systems algorithms:

### Serving Engine
- **[TensorFold](https://github.com/ashhart/TensorFold)** (`ashhart/TensorFold`): Upstream Zig/Metal/CUDA/ROCm inference engine forked at [`gilby/TensorFold` (`sioq` branch)](https://github.com/gilby/TensorFold/tree/sioq) for native SiOQ v0.9.3 serving and cross-silicon verification.

### Quantization, Rotation & Trellis Research
- **QTIP & QuIP#** (Tseng et al., *QTIP: Quantization with Trellises and Incoherence Processing*; *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*): Theoretical foundation for 2-sided randomized Fast Walsh-Hadamard incoherence processing (`ROT_H128` / `ROT_HWIDE`), circular trellis coding, and Viterbi quantization.
- **Popcount-Binomial Direct-INT8 Trellis** (`@mmastrac` / `q7x`): Inspiration for SiOQ's zero-LUT `1 IMAD + 1 popcount` binomial direct-`INT8` trellis design (`SIOQ_CB_POP25`, `[-12..+12]`).
- **GPTQ / OBQ & Qronos** (Frantar et al.; Zhang et al.): Block Cholesky / `LDL^T` Hessian error feedback and cross-Gram past-layer drift correction (`src/encoder/sioq_hessian.c`).
- **QuaRot & SpinQuant** (Ashkboos et al.; Liu et al.): End-to-end Hadamard activation/weight rotation and online post-RoPE FWHT KV-cache rotation (`SIOQ_ACT_I8_ROT`, `SIOQ_KV_FMT_FWHT128_FP4`).
- **QLoRA `NF4`** (Dettmers et al.): 16-level NormalFloat4 quantile LUT (`SIOQ_NF4_LUT[16]`) used in `SIOQ_PLE_ENC_NF4_ROW` compact Host PLE tables.
- **MLX** (`ml-explore/mlx`): Affine group-64 `w = s * q + b` quantization convention reflected in `SIOQ_TIER_AFFINE_Q4_G64`, `SIOQ_TIER_AFFINE_Q6_G64`, and `SIOQ_TIER_AFFINE_Q8_G64`.

### Numeric & Hardware Standards
- **OCP Microscaling Formats (MX) Specification v1.0**: `FP8 E4M3FN`, `FP6 E2M3`, `FP6 E3M2`, `MXFP4` (`E2M1`), and `UE8M0` shared block exponent formats.
- **NVIDIA `NVFP4`** (Blackwell `K=16` `E2M1` + `E4M3FN` block scale + `FP32` tensor scale) & **CUDA** (`sm_70`–`sm_121a`).
- **Apple Metal 4.1 NAX & Metal 3.2 SIMD** (cooperative tensors and `16 KiB` VM-aligned zero-copy `newBufferWithBytesNoCopy`).
- **AMD ROCm/HIP** (`gfx1151` RDNA 3.5 WMMA, `hipHostRegisterMapped`, and CDNA 3 `E4M3FNUZ` guard) & **Khronos Vulkan** (`VK_KHR_cooperative_matrix`).
- **Hugging Face `safetensors`**: Source checkpoint container ingested by SiOQ's conversion and packing tools.

### Compression, Caching & Core Primitives
- **tANS / Asymmetric Numeral Systems** (Jarek Duda): Row-framed 12-bit entropy coding used in `SIOQ_TIER_ENGRAM_TANS_FP8` (`src/core/sioq_tans.c`).
- **ARC (Adaptive Replacement Cache)** (Nimrod Megiddo & Dharmendra S. Modha): Disk quota eviction policy for `.sioq-kv` prefix caches (`src/core/sioq_kv_cache.c`, `zig/siokv_cache.zig`).
- **Suffix Automaton (SAM-Decoding)** (Blumer et al.): Linear-time `O(1)` amortized exact draft-token matching in `zig/sam_lookup.zig`.
- **Hashing & PRNG Primitives**: **SplitMix64** (Steele, Lea, & Flood), **CRC32C** (Castagnoli), **XXH3** (Yann Collet), and **FIPS 180-4 SHA-256**.

## License

The SiOQ format specification, reference C library, Zig modules, encoder, and GPU kernels are released under the [MIT License](LICENSE). Published model weight packs retain the upstream license of their base checkpoints (e.g., MIT for DeepSeek-V4.1-Flash-1214 and GLM-5.3, Apache-2.0 for Inkling-2, Flint-1.1, Ergo, and Qwen4).
