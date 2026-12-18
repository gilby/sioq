# SiOQ — Silicon-Optimized Quantization (`v0.9.7-beta`)

> [!NOTE]
> **Beta (Pre-1.0):** SiOQ `v0.9.7-beta` (wire container ABI `0.9.7`, magic `"SIOQ0001"`, backward-compatible reader for `v0.5..v0.9.6`) is currently in beta. The binary container specification, header fields, tier definitions, and reference tooling are subject to change prior to `1.0`.

**SiOQ** *(pronounced "sigh-ock" — **Si**licon-**O**ptimized **Q**uantization)* is **a zero-copy mmap weight format and mixed-precision packaging/kernel stack** designed to stay hardware- and model-agnostic at the container layer while cleanly separating canonical quantization math (`Family H` & `Family T`) from silicon ISA tile ABIs (`layout_abi`) and offline static-graph export targets (`sioq_export.py`).

One shared 256-byte container format produces lean, page-aligned weight packs for **each silicon generation**—hardware-verified across **Apple M5 Pro / Max / Ultra Metal 4.1 NAX (`nax`)**, **Apple M1–M4 Metal 3.2 SIMD (`msimd`)**, **NVIDIA Blackwell Workstation/Edge (`sm12x`: DGX Spark GB10 `sm_121a`, RTX Pro 6000, RTX 5090)**, **NVIDIA Volta (`sm70`: Tesla V100)**, and **AMD RDNA 3.5 (`gfx115x`: Strix Halo `gfx1151`, ROCm/HIP & Vulkan 1.3)**, with portable canonical distribution (`SIOQ_ABI_CANONICAL = 16`), single-pass lossless ABI repacking (`sioq_repack.py`), dedicated tile ABIs for **NVIDIA Ampere (`sm8x`)**, **NVIDIA Ada Lovelace (`sm89`, native FP8 TC)**, **Hopper (`sm90`)**, **Datacenter Blackwell (`sm100`)**, **AMD CDNA 3 (`cdna3` with lossless `E4M3FN → E4M3FNUZ` NaN scrub)**, **AMD CDNA 4 (`cdna4`, native OCP `MXFP4`)**, **AMD RDNA 4 (`rdna4`)**, and **Intel Arc Battlemage (`xe2`, Vulkan `VK_KHR_cooperative_matrix` + 64 MiB discrete staging)**, plus offline static-graph exporters (`sioq_export.py`) for NPUs and Cloud Systolic ASICs.

- **Full Wire Format & Arithmetic Specification:** [SPEC.md](SPEC.md) *(v0.9.7, wire magic `"SIOQ0001"`, normative header [`include/sioq_format.h`](include/sioq_format.h))*
- **Cross-Silicon Hardware, Shootout & Live Serving Receipts:** [BENCHMARKS.md](BENCHMARKS.md)
- **Shared Reference Zig Runtime Modules:** [`zig/sioq_loader.zig`](zig/sioq_loader.zig), [`zig/siokv_cache.zig`](zig/siokv_cache.zig), [`zig/sam_lookup.zig`](zig/sam_lookup.zig)
- **Serving Engine ([`gilby/TensorFold` fork](https://github.com/gilby/TensorFold/tree/sioq), `sioq` branch):** forked from `ashhart/TensorFold` with native SiOQ & DynaMoE support
- **Pre-Converted Pure-SiOQ Models:** See [Pre-Converted Models & Serving Quick Start](#pre-converted-models--serving-quick-start) below (covering Apple Silicon `nax`/`msimd`, NVIDIA Blackwell `sm12x`, NVIDIA Volta `sm70`, and AMD RDNA 3.5 `gfx115x`).

---

## What's New in SiOQ v0.9.7 (MixedK `imatrix-ALS`/`FK3Q-v3` Packer, GB10 `CPT-FP8` TC, Cross-Vendor `SIQKV002`, Strix Halo DSV4.1 E2E & `sioq-bench`)

- **Single-Node Quality & Footprint Packer Upgrades (`tools/sioq_pack_model.py`, `tools/sioq_sensitivity.py`, `src/core/sioq_v093_codecs.c`, `tests/test_p5_packer.c`):**
  - **`INT8-g32` Dense Trunk (`--dense-trunk-int8-g32`):** Symmetric per-32-group INT8 (`8.50 bpw`, `45.42 dB` SQNR, `gain_ratio = 0.99995`) reclaims **`-6.32 GiB`** across non-expert dense projections on DeepSeek-V4.1 while locking `moe.gate` routers, `dspark.eh_proj`, norms, mHC scalars, and `--ignore-layers` patterns to exact `BF16` with fail-closed post-pack verification.
  - **Lossless `C12` BF16 Packing (`"SC12"`, `0-ULP`):** `12.25 bpw` (`-23.43%` size) exponent-window dictionary verified bit-exact across all `65,536 / 65,536` `uint16_t` BF16 bit patterns (including subnormals/Inf/NaN).
  - **8-Candidate Scale Search (`1.0–1.5×`) + FP64 `imatrix-ALS` + `FK3Q-v3` MixedK MCKP (`--imatrix-als --strict-even-rates`):** Cuts `CPT-FP8 ROW_U4_G128` weighted NMSE **`-77.7%` (`1.50 bpw`, `+6.52 dB`)** and **`-79.3%` (`2.00 bpw`, `+6.83 dB`)**, `NVFP4` **`-45.1%` (`+2.61 dB`)**, and enforces strictly even `rate_q4` ladders.
  - **Live Single-Spark (`128 GiB` GB10, `TP=1`) Pack (`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-1.4bpw-sm12x`, `85.53 GiB` MoE / `1.35 bpw` on-disk MoE / `1.62 bpw` router-weighted):** Crosses **`206/228 (90.4%)`** `quality_suite` (`MMLU 83/100`), **`57/62 (91.9%)` / `98.3%` completed-only** on `sioq-bench lite` with **`0.0% (0/62)` repetition loops**, **`16/16`** Reasoning & Tools/JSON, **`0.20%`** 512-tok 4-gram rep, **`4.48–7.01 GiB`** free RAM (`0` swap, `0` attic), and **`173–185 ms`** mixed-8K max ITL.
- **GB10 `sm_121a` Zero-Spill `CPT-FP8` Tensor-Core Prefill & Decode Kernels (`TensorFold` `sioq` branch, `0 B` spills, `36/36` parity, `0/0` Xids):**
  - Persistent `BM=64×BN=64/128` `rel::mma_e4m3` CTA prefill + dedicated `cb=2/12b` decode kernels lift 2× DGX Spark TP=2 (`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.3bpw-sm12x`, **`213/228 [93.4%]`** FP8 / **`212/228 [93.0%]`** `Gate-Q`-verified `DENSE_MXFP4=all`, **`58/62 [93.5%]`** `sioq-bench lite`, **`31/31`** Tier-2 lossless tie) to **`2,473.8–2,561.0 tok/s` (`+22–26%`)** `pp16K/pp32K` and **`69.34–72.64 tok/s`** `c=4` — and lift **100% Pure-Cold `CPT-FP8` (`HOT_GIB=0`, `+14 GiB/rank` free)** to **`2,610.0 tok/s` (`+33.8%`) `pp16K`**, **`64.8–65.2 tok/s` (`+17.1%`) `c=1` code**, and **`87.49 tok/s` (`+10.2%`) `c=4`**! On single-Spark `DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-1.4bpw-sm12x`, prefill jumps **`+30.7%..+32.1%`** (`pp8K 752–760`, `pp32K 671–697 tok/s`) and `c=4` jumps **`+5.8%..+10.8%`** (`32.8–34.4 tok/s`).
- **Cross-Vendor Disaggregated Prefill-to-Decode (`SIQKV002`, `TF_SIOQ_KV_XFER=1`, Opt-In):**
  - Compact CRC32C-verified MLA KV transfer (`28.19 MiB` @ 16K, `53.42 MiB` @ 32K over 10GbE LAN) from **Apple M5 Ultra Metal 4.1 NAX** (`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.5bpw-nax`) to **2× NVIDIA DGX Spark GB10 CUDA TP=2** (`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.3bpw-sm12x`): **bit-exact 64-tok continuations** (`4K/16K`), **`6/6` verbatim 16K/32K needle recall**, **`1.82×–2.75×` faster E2E TTFT**, **`0.00%` decode loss** under concurrent 32K prefill (`66.2` vs `10.0 tok/s`), and **`14.9×` lower max decode stall** (`87.3 ms` vs `1,304 ms`).
- **CVQ W4–W8, `SIQKVMN1` KV Channel-Mean & Opt-In `Q5` Hadamard KV (`SPEC.md`, `tools/eval_dynamoe_topic_kl.py`):**
  - Added 128-neuron sparse ReLU² slabs (`SLAB_TRELLIS_I8`, `ROW_CONTIG_RING`), `PLE_ENC_I8_ROW`, `SIQKVMN1` KV channel-mean sidecar (`+19.40 dB` SQNR: `29.78 → 49.19 dB`), and strictly opt-in Metal Rademacher-`H_32` `Q5` KV + Sink-4/Win-128 (`TF_DSV41_KV_Q5_HADAMARD=1`: **`-61.5%`** KV pool, `213/228 [93.4%]`, 37K 5-needle `5/5`, DSpark accept delta `-0.44%`).
- **Apple Silicon M5 & M3 Ultra Upgrades (`xbf_sgskip`, Metal 3.2 BF16 TG Staging, Grammar & `<think>`-Alias Cache):**
  - **M5 Ultra:** Inactive-SG skip (`xbf_sgskip`) lifts prefill **`+1.16%..+5.90%`** (`0-byte` exact); `DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.5bpw-nax` reaches **`214/228 (93.9%)`**, **`58/62 (93.5%)`**, `2,799 tok/s` `pp16K`; `<think>`-stripped Turn-2 prefix caching hits **`100.0%` (`12.0×` Base / `6.6×` LoRA TTFT)**; full `tool_choice="required"` / JSON schema grammar masking wired on Metal.
  - **M3 Ultra (`DeepSeek-V4.1-Flash-1214-SiOQ-L0-msimd`):** `csa2_sgmm` (`+8.1%..+17.4%`) + Metal 3.2 BF16 threadgroup staging (`+3.15%..+7.39%` symmetric A/B/B/A, `897.2` `pp16K`, `68.62` `c=1` code, `0-byte` `c1 == c4`) verified at **`213/228 (93.4%)` (`MMLU 90`)** and **`58/62 (93.5%)`** (`0` loops).
- **AMD Strix Halo `gfx1151` Full 40-Layer `DeepSeek-V4.1-Flash-1214` E2E HIP Engine + Live DSpark:**
  - `60/60` Wave32 HIP kernels with **`0 B` scratch across `2,246/2,246` live `rocprofv3` dispatches** (validated end-to-end on `TFQ-Micro-1.15bpw` + certified `I8_HEAD` shortlist): **`336.1 tok/s` `pp512` (`4.39×`)**, **`312.8` `pp1024` (`3.95×`)**, **`16.29` raw `c=1`** (`Attn FP8` `206+ GB/s` = 96% peak, `I8_HEAD` `0/372` fallbacks), and **`27.12` code / `24.68` math / `21.75` prose** with live DSpark (`100%` bit-exact `T=0` parity) + OpenAI `--serve` mode.
- **`sioq-bench` Quality & Perf Suite (`bench/sioq-bench`):** Self-contained CLI (`lite` 62 tasks, `full_offline` 280 tasks, 7 evaluator families: LiveCodeBench, Repo-Diff, BFCL/JSON-Schema, MATH-500, GPQA, RULER, IFEval, plus loop/truncation/spec-accept/TTFT/T=0 telemetry).

### Prior Highlights (`v0.9.6` Retained Architecture)

- **Curvature-Aware Quantization, Global Per-Projection MCKP & Logit-KL Calibration (`v0.9.6` Part I W0–W4, Zero Wire Break):**
  - **W1 Output-Space 2-Draw Monte Carlo Fisher Collector (`tools/collect_output_fisher.py`, `tools/collect_hessian.py`, `tools/sioq_pack_model.py`):** Streams disjoint 7-domain calibration/eval corpora (`calib_doc_overlap_count == 0`, SHA-256 manifests) to estimate true output-space Fisher curvature (`H_out_fisher`) with Ledoit-Wolf shrinkage conditioning (`condition_fisher_matrix`) and 4-level hierarchical lookup (`tensor` → `layer.{L}.residual_out.H_out_fisher` → `diag_h_out`).
  - **W2 Global Per-Projection & Per-(Layer, Kind) Multiple-Choice Knapsack (`tools/sioq_sensitivity.py`):** Exact lower-convex-hull MCKP (`solve_projection_knapsack` + `v0.9.6`-runtime-native `solve_layer_kind_knapsack`, `--rate-plan-json`) decoupling `gate`/`up`/`down` with empirical-Bayes shrinkage on rare experts and strict trunk/head floors (`lm_head >= 8b`, routers/norms/mixers/vision `BF16`, `shared_expert`/`o_proj >= 6b`).
  - **W3 End-to-End Logit-KL Row-Scale & RMSNorm Calibration (`+0 B`, `tools/sioq_calibrate_logit_kl.py`, `tools/sioq_heal_scales.py --mode e2e-logit-kl`):** Straight-through FP16-scale + BF16-RMSNorm optimization against top-K teacher caches with rollback; exports Mode A canonical resealed packs (verified lossless repack across `nax`/`sm12x`/`gfx115x`) and Mode B `.sioq-scales` (`SIOQSC01`) overlays.
  - **W4 On-Policy Target-Matched Speculative Drafter Distillation (`tools/sioq_distill_drafter.py`, `--role drafter --target-sioq`):** Automatically detects and pins identity-dominant adapter projections to `BF16` (e.g., `89.93%` diagonal energy on real `Qwen4-35B-A3B` `mtp.fc_hidden.weight`), distills drafters against quantized target logits, and binds them cryptographically via `sioq_drafter_matches_target()`.
  - **Verified Cumulative W0 → W3 Real-Weight Layer-39 Exact FP64 Logit-KL Receipts (Matched Byte Footprints):**
    - **`Qwen4-35B-A3B` (Apple M5 Pro, `4.79 MB` matched):** Mean FKL **`0.004143 → 0.003470 (-16.2%, W1) → 0.003078 (-25.7%, W2) → 0.001852 (-55.3%, W3)`**, Top-1 **`90.23% → 96.48%` (`+6.25 pp`)**; 30,720-projection MCKP (`down 3.45b > gate 3.25b > up 3.09b`) cuts curvature distortion **`-68.3%`**; full MTP compresses `1.61 GiB → ~342 MiB` (`4.7×`).
    - **`DeepSeek-V4.1-Flash-1214` (Apple M5 Ultra, `26.86 MB` matched, `5120×2304`):** Mean FKL **`0.062736 → 0.049737 (-20.7%, W1) → 0.018165 (-71.0%, W2) → 0.002062 (-96.7%, W3)`**, Median FKL **`0.001528 → 0.000025 (-98.4%)`**, Top-1 **`97.92% → 100.00%`**; full 40-layer × 384-expert (`46,080`-projection) **`DeepSeek-V4.1-Flash-1214-SiOQ-2.8bpw-nax`** pack fits **`194.82 GiB ≤ 195 GiB`** (`177.33 GiB` `CPT-I8 + ROW_U4_G128 + ROT_H128 + SHARED_MOE_SEED` experts `down 3.35b [19.05 dB] > gate 2.64b [15.26 dB] > up 2.31b [13.34 dB]` + `17.48 GiB` lossless trunk), loads zero-copy in **`18.4 s`** (`192.9 GiB` wired), scores **`211/228 (92.5%)`** (`96/87/20/8`, `0` unscored — beating `2.9bpw-nax`'s `210/228` at lower bpw and tying `DynaMoE-2.1bpw-nax` with `0` hot pool), and serves live at **`65.85 tok/s`** (`c=1` DSpark code), **`73.04 tok/s`** (`c=4`), and **`921.6 tok/s`** (`pp4K` NIAH PASS).
- **CVQ-Inspired Codec Hardening & Amortized MoE Inverse-FWHT (`src/core/sioq_hardening.h`, `SIOQ_TFLAG_SHARED_MOE_SEED`):**
  - Numeric hardening across `HSQ4`, `DAMP`, `PRQ`, `AFFINE_Q8_G64`, `HI8`/`HI6`/`HI4`, and `sioq_reader_open` (`all-zero`, subnormal, RNE tie-to-even, NaN/Inf/overflow & truncated-scale fail-closed checks).
  - Amortized post-sum MoE inverse-FWHT (`SIOQ_TFLAG_SHARED_MOE_SEED = 1 << 2`) runs **1× inverse-FWHT per token** after router-weighted summation instead of `top_k×` (`6×` on DeepSeek-V4.1, `8×` on Qwen4-35B) in Metal `TensorFold` kernels.
- **DeepSeek-V4.1-Flash-1214 Metal 4.1 NAX High-Concurrency & Dual-Mode Prefill (Apple M5 Ultra, `TF_DSV41_PREFILL_MODE=exact|bf16|int8_experts|int8`):**
  - On `DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax` (80-core Apple M5 Ultra 512 GiB, `--context 139264`): prompt-only NAX FlashAttention (`5.5×`) + on-the-fly swizzled BF16 NAX dense (`bf16` default on M5+: **`3,427.0 tok/s` at 32K / `3,373.4 tok/s` at 128K**, `+40%` vs `exact`) and opt-in 512B TG-SRAM INT8 NAX dense + double-buffered MXFP4 routed experts (`int8`: **`3,761.5 tok/s` at 32K / `3,705.5 tok/s` at 128K**, `+53%` vs `exact`, `2.52×` vs pre-landmark/NAX baseline) with **`100.0%` Tok-0 Top-1 & Top-10 agreement** and **`0%` decode regression** (`52.4 tok/s`).
- **SiOQ-DynaMoE `SIQPROF2` Domain Prototype Bank, Soft-LRU Staleness Eviction & 2× DGX Spark `#8021` Draft Trees (`zig/src/core/sioq_dynamoe_proto.zig`):** Dual-clock `(step, wall-clock)` Soft-LRU staleness attenuation + CRC32C-verified `SIQPROF2` domain prototype matching wired across Metal (`GLM`, `DeepSeek-V4.1`), CUDA (`FlashNext`, `DeepSeek-V4.1` 2× GB10 TP=2), and ROCm/HIP (`gfx1151`). On 2× DGX Spark GB10 TP=2 (`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-sm12x`, `2M` KV pool, `io_uring` Engram), parallel shadow-slot draft trees (`#8021`, `TF_DSV41_TREE=2`) lift `c=1` code **`44.49 → 53.25 tok/s` (`+19.7%`, `algo +32.1%`)**, `c=4` **`90.72 tok/s`**, and `pp8K` **`1,905.5 tok/s`** with **0-byte identical** greedy SHA parity.
- **Full-Model `Qwen4-35B-A3B` Metal 4.1 NAX High-Concurrency (`4.6bpw-nax`) & Curvature MCKP (`3.3bpw-nax`):**
  - `Qwen4-35B-A3B-SiOQ-4.6bpw-nax` (`HSQ4-Unif-G8` MoE + `HI8` dense, `q4opt12` compact BF16 NAX + 8-lane `uint2` coalesced `nax_unpack_hsq4_coop`): **`191/228 (83.8%)`**, **`744.7 tok/s` (`c=64`, `2.02×`)**, **`583.4` (`c=32`)**, **`408.1` (`c=16`)**, **`164.5` (`c=1` MTP)**, and **`7,223 tok/s` (`pp8K`)** on Apple M5 Ultra 256 GiB; **`69.3` (`c=1` MTP)**, **`183.5` (`c=16`)**, and **`2,005 tok/s` (`pp8K`)** on Apple M5 Pro 64 GiB (`0`-byte cross-node parity).
  - `Qwen4-35B-A3B-SiOQ-3.3bpw-nax` (Apple M5 Pro 64 GiB): full 40-layer × 256-expert (`30,720` projections) layer-kind MCKP pack (`12.55 GiB` `moe_sioq.sioq`, `down 3.51b > gate 3.30b > up 3.09b`, `SHARED_MOE_SEED` active) + `474 MiB` cryptographically bound W4 MTP drafter; loads zero-copy in **`5.0 s`** (`Metal4-NAX16=ON`), scores **`188/228 (82.5%)`** (`96/64/20/8`, `0` unscored — matching `TFQ-4.60` and beating `FITQ-5.00`, `EXL3-5.13`, and `NVFP4 vLLM`), and delivers **`28.70 tok/s` (`c=1` plain)**, **`54.77` (`c=4`)**, **`87.23` (`c=16`)**, and **`908.2 tok/s` (`pp4K`)**.
- **Blackwell `sm_121a` Native Block-Scaled Tensor Core MMA (`cuda/sioq_sm12x.cu`, `-gencode=arch=compute_121a,code=sm_121a`):** Hardware-verified `max_abs_err = 0.000e+00` on NVIDIA DGX Spark GB10 (`1,891 MHz` serving cap, native SASS verified via `cuobjdump -sass`):
  - **`QMMA.SF` `MXFP4 W4A8` (`Class A`):** **`47.03 TOPS`** (`2.0×` vs prior baseline `23.62 TOPS`) using ephemeral GPU load-time `32×4×4` scale-factor atom swizzling (`sioq_sm12x_swizzle_scales_32x4x4`, keeping `.sioq` and `.sioq-scales` 100% canonical on disk).
  - **`QMMA.SF` `FP6_E2M3 W6A8` (`Class A`):** **`46.37 TOPS`** (**`4.36×`** vs prior baseline `10.64 TOPS`) using bijective `SIOQ_ABI_FLAG_FP6_SPLIT_4_2` (`1u << 2`) + carry-free SWAR unpack.
  - **`OMMA.SF` `NVFP4 W4A4` (opt-in `Class B`, `--optimize speed`):** **`100.43 TOPS`** (`0.171 ms`, **`8.98×`** vs prior baseline `11.18 TOPS`).
  - **Dual-`QMMA.SF` `ROT_H128 + MXFP4 + RM(1,3)` (`4.78 bpw`):** `+2.03 dB` SQNR over plain `MXFP4` (`18.95 → 20.98 dB`), verified `max_abs_err = 0.000e+00` at **`35.33 TOPS` (`0.486 ms`)** on GB10 while reusing loaded `A_e4m3` registers.
- **Zero-Wire-Break `0-ULP` Kernel Upgrades Across All 3 GPU Architectures:**
  - **NVIDIA GB10 (`sm_121a`):** Shared `BM=128, BN=64, BK=64` bank-free `+16 B` smem + 2-stage `cp.async` + `GROUP_M=8` L2 swizzle + 5-shuffle warp `FWHT-128` lifts `HI8_ROW` to **`64.20 TOPS` (`2.28×`)**, `HI4`/`HSQ4-Unif-G8`/`HSQ4-G16` to **`63.36–63.75 TOPS` (`6.3×`)**, `HI6` (`ROW`/`G128`) to **`61.80/48.94 TOPS`**, `POP25` to **`52.53 TOPS` (`7.35×`)**, and cold-DRAM `stripe32` `POP25`/`CPT-I8`/`PRQ-I8` decode to **`23.2–26.2 µs` (`159.9–181.2 GB/s`, `2.05–2.31×`)** (`0/8192` & `0/128` `0-ULP`, `0 B` spills).
  - **Apple M5 Max (`Metal 4.1 NAX`):** 256B constant-LUT `HSQ4-G16` **`74.08 TOPS`** (`1.32×`), `cap=16` `BLK128` **`66.37 / 70.84 TOPS`** (`1.37–1.39×`), new `HI6` (`ROW`/`G128`) **`61.50 / 56.31 TOPS`** (`45.0 µs` decode), warp-shuffle `FWHT-128`, and 32-row stripe-major coalesced `POP25`/`CPT-I8` decode (`50.7 / 56.2 µs`, `1.4×` faster).
  - **AMD Strix Halo (`ROCm/HIP gfx1151`):** 2-stage double-buffered `40 KiB` LDS + zero-spill `__launch_bounds__(256, 1)` lifts `HI8_BLK128` to **`24.60 TOPS` (`2.22×`)**, `HSQ4-G16` to **`32.91 TOPS`**, `HI6_G128` to **`29.23 TOPS`**, `POP25` to **`32.85 TOPS` (`8.76×`)**, Wave32 `HI8`/`HSQ4`/`HI6` decode (`90.7–161.6 µs` cold GTT), and `stripe32` `POP25`/`CPT-I8`/`PRQ-I8` decode (**`37.4–64.5 µs`**, **`2.40–4.14×`** vs row-major `154.9 µs`).
- **Warp-Indexed GPU Lossless `L0_BF16_TOP3` `lm_head` GEMV (`0-ULP`):** Wire-compatible (`0` extra `aux` bytes) 8-lane/tile warp-prefix-sum decoder verified live across all 3 GPUs on `150,144 × 2,048` `lm_head` (`10.84 bpw`, `-32.2%` VRAM): **Apple M5 Max `0.790 ms` (`527.3 GB/s`, `1.38×` faster than uncompressed BF16 `1.092 ms`, `0/128` `0-ULP`)**, **NVIDIA GB10 `1.851 ms` (`225.2 GB/s`, `94.6%` DRAM roof)**, and **AMD Strix Halo `2.176 ms` (`191.5 GB/s`, `84.7%` GTT roof)**.
- **Container Integrity, Packer Policy & `FP8 E4M3` Pre-Shift:**
  - Fail-closed unknown `abi_flags` (`SIOQ_ERR_UNSUPPORTED` in C & Zig), canonical inverse-unswizzle `weights_sha256` across `FP6_SPLIT_4_2`, and self-verifying `sioq_repack_abi()`.
  - `HI6` defaults to `SIOQ_SCALE_HI_G128_F16` (`+4.3–6.2 dB` on real tensors), `--act-mode auto` assigns Col-TP (`I8_ROT`) vs Row-TP (`I8_BLK128`), shared input-site rotation seeds (`q/k/v`, `gate/up`), pack-time `-0.0 → +0.0` canonicalization, `NVFP4` `aux_bytes = 0`, and 4-op SWAR `FP8 E4M3` exponent-folded `MXFP4` pre-shift (`0-ULP` for `spread 0..11`).
- **Block-128 TP-Invariant `A8` Activations & Per-`K=128` Block-Scaled Trellis (`SIOQ_ACT_I8_BLK128 = 3`, `ROW_U4_G128 = 17`, `G128_F16 = 16`):**
  - Replaces token-global absmax with one FP32 scale per 128-element K-block (`+5.53–6.32 dB` GEMM SNR, `4.3×` lower MSE on outlier activations), guaranteeing **exact `0-ULP` Row-TP invariance (`TP=1 == TP=2 == TP=4 == TP=8`)** across Apple M5 Max (`48.42–50.68 TOPS`), NVIDIA GB10 (`28.27 TOPS`, `-3.4%` vs zero-drain), and AMD Strix Halo (`24.86–27.30 TOPS`).
  - Per-`K=128` trellis scaling eliminates cross-column variance blowup on hetero-RMS MoE weights (**`+3.98–8.81 dB`** over `TILE128_FP16` in `2.0–3.0 bpw` `CPT-I8`), with `ROW_U4_G128` delivering `99.9%` of `G128_F16` quality at `4×` lower overhead (`+0.03125 bpw`) and sharing the exact `K=128` drain (`39.99 TOPS` `0-ULP` on M5 Max).
- **`+0 B` Offline Quantizer, Two-Sided LDLQ & 7-Domain KL Evaluation Harness (`src/encoder/sioq_hessian.c`, `tools/eval_suite_kl.py`):**
  - Live-diagonal Cholesky damping & dead-column zeroing, 2-pass two-sided `H_in` + `H_out` trellis LDLQ (`sioq_hessian_quantize_matrix_2sided`), full-`H_in` LDLQ into `HSQ4` (`-33.2%` proxy MSE at `+0 B`), 2-point floor-cancelling domain KL sensitivity (`SIQSENS1`), KL-guided `.sioq-scales` healing, and exact FP64 7-domain full-vocab KL + Confident-Flips (`p >= 0.90`) evaluation with SHA-256 `calib_doc_overlap_count == 0` guard.
- **Hardware-Exact Native Formats, Kurtosis Gate & Extended Silicon ABIs (`tools/sioq_pack_model.py`, `sioq_select_packing_name`):**
  - Automatic per-ABI `--optimize speed | quality | both` mapping to native formats (`NVFP4`/`FP6_E2M3`/`MXFP8`/`CPT_FP8` on Blackwell, OCP `MXFP4` on CDNA 4, `MXFP8` with `E4M3FNUZ` scrub on CDNA 3, `Q8_g64`/`FP6_E2M3`/`NVFP4` on Volta, `HI8`/`HI6`/`HSQ4`/`CPT_I8` on `nax`/`gfx115x`/`sm8x`/`xe2`/`canonical`).
  - Automatic `CurveTQ` (`ROT_NONE`) vs `CPT` (`ROT_H128`) Kurtosis Gate (`--cpt-rotation auto`, excess kurtosis `> 8.0` or row-RMS ratio `> 64.0`), plus `SIOQ_TIER_FP6_E3M2 = 11` (`6.25 bpw`, `47.01 dB` outlier stress), `SIOQ_TIER_AFFINE_Q8_G64 = 15` (`8.50 bpw`, `45.62 dB`), `SIOQ_ABI_NV_SM89 = 13` (Ada Lovelace), and AMD RDNA 3.5 `gfx1151` native `W4A4` `iu4` WMMA (`67.54 TOPS` `0-ULP`) & zero-LUT `HSQ4-Unif-G8` (`33.85 TOPS`).

### Core Foundation (`v0.9.0 – v0.9.3` Retained Architecture)

- **Unified `--optimize speed | quality | both` Codec Suite:** 4-bit `HSQ4` (zero-LUT `HSQ4-Unif-G8` `81.20 TOPS` NAX & 16B Gaussian `HSQ4-Gauss-G16` `+0.87–1.10 dB`), 1.5–3.0-bit `CPT-I8`/`CPT-FP8` (rotation-free `CurveTQ` and `ROT_H128`), direct-NAX `POP25` (`74.43 TOPS`), stateless `PRQ-I8`/`PRQ-FP4` (`77.77 TOPS`, `2.6×` faster decode), any-rate `RM(1,3)` `+0.50 bpw` refinement (`+2.1–2.25 dB`), lossless `L0_BF16_TOP3` (`-21%` to `-32%` RAM, `0`-diff), Tier-0 encoders (`Qronos`, `OSFP4` `4/6 SoScale NVFP4` `+1.24 dB`, L2-opt `UE8M0`, `SINQ`, `GHA`), RCO Lagrangian bit allocation, and `DAMP` recurrent-state KV quantization.
- **SiOQ-DynaMoE Adaptive Hot/Cold MoE (`"SIOQHI01"`, `.sioq-hi`, `"SIQSENS1"`):** Universal `65,536 B`-aligned companion shard (`SIOQ_HDR_FLAG_HOT_COMPANION = 1u << 25`) + adaptive runtime hot-expert promotion/eviction (verified live on `DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-{nax,sm12x}`: cold `CPT-I8` + adaptive `MXFP4` hot pool achieving **`212/228 [93.0%]`**, `99.1%` lossless agreement, and concurrent `5.28 MiB` `DERISKED` LoRA serving).
- **Strict Two-Layer Separation + Lossless Single-Pass Repack (`SIOQ_ABI_CANONICAL = 16`, `tools/sioq_repack.py`):** Quantize once into canonical unswizzled distribution packs and losslessly repack in one sequential pass to any runtime GPU ABI with bit-identical `weights_sha256`, `0-ULP` dequant parity, and automatic AMD CDNA 3 `E4M3FN → E4M3FNUZ` scrub.
- **Unified Zero-Copy `mmap` Container, Integrity & Cross-Silicon `0-ULP` Kernels (`SPEC.md` §1):** Page-aligned multi-shard container (`16 KiB` Apple Silicon; `4 KiB` CUDA/ROCm/Vulkan/canonical), hardware `CRC32C`, provenance-independent `weights_sha256`, cryptographic `drafter_target_sha256` pairing, embedded `sioq_kv_profile_t`, `.sioq-scales` (`SIOQSC01`) scale-only calibration overlay, compact `nf4_row` Host PLE (`-74.2%` RAM/disk), and `.sioq-kv` (`"SIOQKV01"`) async NVMe prefix cache (`3.42–14.84 ms` cold `4K` reload, `0`-byte exact parity), verified across Metal 4.1 NAX, Metal 3.2 SIMD, CUDA `sm_121a`/`sm_70`, ROCm/HIP `gfx1151`, and Vulkan 1.3 `VK_KHR_cooperative_matrix`.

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
- **AMD Strix Halo `gfx1151` (`Qwen4-35B-A3B` 5-way shootout):** `SiOQ v0.9.3 Speed` (`30.70 GiB`) delivers **`83.8 / 70.1 / 81.8 tok/s`** MTP (`+35–45%` faster than `GGUF UD-Q5_K_XL` Vulkan), **`132.6 tok/s` `c=4`** (`1.72×` faster than `GGUF`, `9.9×` faster than `NVFP4` HIP), **`1,817 tok/s` `pp2K`** (`1.78×` faster than `GGUF`), and **`18.3 GiB` less RAM** while serving `4 × 131K` streams (`190/228 [83.3%]`).
- **Apple Silicon M5 Pro / Ultra (`nax`):**
  - `DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax` (`CPT-I8` CurveTQ + adaptive `MXFP4` hot pool) fits the 600B-class model in `256 GiB` at **`209/228 (91.7%)`** (`91.98 tok/s` coding + `85.43 tok/s` mixed `c=4` with concurrent `5.28 MiB` `DERISKED` LoRA).
  - `Ergo-SiOQ-3.4bpw-nax` (`CPT-I8 + ROT_H128`) shrinks **`-134.1 GiB` (`441.7 → 307.6 GiB`)** vs v0.8 with **zero quality loss (`205/228 [89.9%]`, `100%` 0-byte `spec==plain` & `c=4` parity)**.
  - `Inkling-2-Mini-SiOQ-2.8bpw-nax` (`CPT-I8`, `10.38 GiB`, `-38.9%` vs `5.5bpw`) beats the `5.5bpw` NVFP4/MXFP8 baseline by **`+4` items (`185/228` vs `181/228`, `0` wrong-answer regressions)**.
  - `GLM-5.3-Flash-SiOQ-4.4bpw-nax` (`HSQ4-Gauss-G16` from BF16, `164.07 GiB`) reaches **`205/228 (89.9%)`** (`20/20` IF, `8/8` LC, `3 × 1M` live BF16 KV on 256 GiB).

---

## Naming Convention (Static & SiOQ-DynaMoE Split Cold + Shared Hot)

| Pack Role | Repository Slug Pattern | Examples |
|---|---|---|
| **Static SiOQ Pack** | `<Model>-SiOQ-<L0 \| X.Ybpw>-<ISA>` | `DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax`<br>`GLM-5.3-Flash-SiOQ-4.4bpw-nax`<br>`Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x` |
| **DynaMoE Cold Pack** *(standalone runnable)* | `<Model>-SiOQ-DynaMoE-<X.Ybpw>-<ISA>` | `DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.5bpw-nax`<br>`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.3bpw-sm12x`<br>`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-1.4bpw-sm12x` |
| **Shared Hot Companion** *(ABI-neutral, shared across cold packs)* | `<Model>-SiOQ-Hot-<Tier>` | `Kimi-K3.1-Pro-SiOQ-Hot-MXFP4`<br>`GLM-5.3-SiOQ-Hot-HI4` |
| **Companion Drafter** *(optional speculative drafter)* | `<Model>-<Drafter>-SiOQ-<Tier \| X.Ybpw>[-<ISA>]` | `Flint-1.1-DFlash2-SiOQ-5.2bpw-sm12x`<br>`Inkling-2-Mini-DFlash2-SiOQ-L0-sm70` |

- **Static Precision `<L0 | X.Ybpw>`:** Either `L0` (lossless release weights with zero quantization loss relative to upstream, including bit-exact `L0_BF16_TOP3` compression) or `<X.Y>bpw` (measured effective bits-per-weight rounded to 1 decimal place).
- **Hardware `<ISA>`:** `nax` (Apple M5+), `msimd` (Apple M1–M4), `sm12x` (NVIDIA DGX Spark GB10 / RTX Pro 6000 / RTX 50), `gfx115x` (AMD Strix Halo `gfx1151`), `sm70` (NVIDIA Volta V100), `sm8x` (Ampere), `sm89` (Ada), `sm90` (Hopper), `sm100`, `cdna3`/`cdna4`/`rdna4`, `xe2`, or `canonical`.
- **No RAM-SKU suffixes** on DynaMoE packs: a single DynaMoE cold + hot pair scales elastically across RAM budgets via `TF_SIOQ_DYNAMOE_HOT_GIB`.

---

## Pre-Converted Models & Serving Quick Start

Pre-converted `SIOQ0001` model packs are published under the **[OpenSiOQ Hugging Face organization](https://huggingface.co/OpenSiOQ)** (with legacy/staging packs linked where not yet migrated) and are served directly by [`gilby/TensorFold` (`sioq` branch)](https://github.com/gilby/TensorFold/tree/sioq) (and `mlx_tf` for `Ergo`). Full per-model receipts live in [BENCHMARKS.md](BENCHMARKS.md).

| Model Pack | Target Hardware | Quantization Recipe (Container Internal) | On-Disk Size | Quality (`/228`) | Hugging Face / Status |
|---|---|---|---:|---:|---|
| **`DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax`** | Apple M5 Ultra (512 GiB, `nax`) | Lossless `L0` release `MXFP4` + `FP8` (`0` bits lost) | `287.1 GiB` | **`212 (93.0%)`** *(`210` bf16)* | [unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-L0-msimd`** | Apple M3 Ultra (512 GiB, `msimd`) | Lossless `L0` release `MXFP4` + `FP8` (Metal 3.2 `csa2_sgmm` + BF16 TG) | `287.1 GiB` | **`213 (93.4%)`** | [unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-L0-msimd](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-L0-msimd) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.5bpw-nax`** | Apple M5 Ultra (256 GiB, `nax`) | `v0.9.7` `CPT-I8` (`2.47 bpw` MoE, `156.24 GiB`) + `2:1` pinned `MXFP4` hot (`48 GiB`) | `173.73 GiB` cold | **`214 (93.9%)`** | [OpenSiOQ/DeepSeek-V4.1-Flash-1214 (`DynaMoE-2.5bpw-nax`)](https://huggingface.co/OpenSiOQ/DeepSeek-V4.1-Flash-1214) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.3bpw-sm12x`** | 2× DGX Spark GB10 TP2 (`sm12x`) | `v0.9.7` `CPT-FP8` (`2.27 bpw` MoE, `143.58 GiB`, TC prefill/decode, `HOT=0` or `14G/r`) | `161.07 GiB` cold | **`213 (93.4%)`** | [OpenSiOQ/DeepSeek-V4.1-Flash-1214 (`DynaMoE-2.3bpw-sm12x`)](https://huggingface.co/OpenSiOQ/DeepSeek-V4.1-Flash-1214) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-1.4bpw-sm12x`** | 1× DGX Spark GB10 TP1 (`sm12x`) | `v0.9.7` MixedK `FK3Q-v3` + FP64 `imatrix-ALS` (`1.35 bpw` MoE / `1.62 bpw` routed, `0` attic) | `103.02 GiB` cold | **`206 (90.4%)`** | [OpenSiOQ/DeepSeek-V4.1-Flash-1214 (`DynaMoE-1.4bpw-sm12x`)](https://huggingface.co/OpenSiOQ/DeepSeek-V4.1-Flash-1214) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-2.8bpw-nax`** | Apple M5 Ultra (256/512 GiB, `nax`) | `v0.9.6` MCKP `CPT-I8 + ROW_U4_G128 + ROT_H128` (`down>gate>up`, `SHARED_MOE_SEED`) | `194.82 GiB` | **`211 (92.5%)`** | [OpenSiOQ/DeepSeek-V4.1-Flash-1214 (`2.8bpw-nax`)](https://huggingface.co/OpenSiOQ/DeepSeek-V4.1-Flash-1214/tree/main/2.8bpw-nax) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-nax`** | Apple M5 Ultra (256 GiB, `nax`) | Mixed `CPT-I8` CurveTQ + `MXFP4` (`2.9 bpw`) | `~195 GiB` | **`210 (92.1%)`** | [OpenSiOQ/DeepSeek-V4.1-Flash-1214 (`2.9bpw-nax`)](https://huggingface.co/OpenSiOQ/DeepSeek-V4.1-Flash-1214/tree/main/2.9bpw-nax) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax`** | Apple M5 Ultra (256 GiB, `nax`) | Cold `CPT-I8` CurveTQ (`ROT_NONE`, 12b) + adaptive `MXFP4` hot pool | `148.2 GiB` | **`211 (92.5%)`** | [OpenSiOQ/DeepSeek-V4.1-Flash-1214 (`DynaMoE-2.1bpw-nax`)](https://huggingface.co/OpenSiOQ/DeepSeek-V4.1-Flash-1214/tree/main/DynaMoE-2.1bpw-nax) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-sm12x`** | 2× DGX Spark GB10 TP2 (`sm12x`) | Cold `CPT-I8` CurveTQ + adaptive `MXFP4` hot pool (`sm_121a`) | `148.2 GiB` | **`212 (93.0%)`** | [OpenSiOQ/DeepSeek-V4.1-Flash-1214 (`DynaMoE-2.1bpw-sm12x`)](https://huggingface.co/OpenSiOQ/DeepSeek-V4.1-Flash-1214/tree/main/DynaMoE-2.1bpw-sm12x) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-sm12x`** | 2× DGX Spark GB10 TP2 (`sm12x`) | Mixed `CPT-I8` + `MXFP4` (`sm_121a`, RoCE TP2) | `~185 GiB` | **`212 (93.0%)`** | [unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-sm12x](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-sm12x) |
| **`DeepSeek-V4.1-Flash-1214-DERISKED-lora`** | Apple Silicon & GB10 (`L0`, `2.9bpw`, `DynaMoE`) | Rank-8 SVD LoRA (`26× attn.wo_b`, `5.28 MiB` GPU, 0-B base diff) | `10.57 MiB` | *5/5 sep* | [OpenSiOQ/DeepSeek-V4.1-Flash-1214 (`DERISKED-lora`)](https://huggingface.co/OpenSiOQ/DeepSeek-V4.1-Flash-1214/tree/main/DERISKED-lora) |
| **`Qwen4-35B-A3B-SiOQ-3.3bpw-nax`** + **MTP** | Apple M5 Pro/Max/Ultra (`nax`) | `v0.9.6` MCKP `CPT-I8` (`down>gate>up`, `SHARED_MOE_SEED`) + bound W4 MTP | `12.55 GiB` MoE | **`188 (82.5%)`** | [OpenSiOQ/Qwen4-35B-A3B (`3.3bpw-nax`)](https://huggingface.co/OpenSiOQ/Qwen4-35B-A3B/tree/main/3.3bpw-nax) |
| **`Qwen4-35B-A3B-SiOQ-4.6bpw-nax`** | Apple M5 Pro/Max/Ultra (`nax`) | `HSQ4-Unif-G8` MoE + `HI8` dense (`Metal 4.1 NAX`) | `16.0 GiB` MoE | **`191 (83.8%)`** | [OpenSiOQ/Qwen4-35B-A3B (`4.6bpw-nax`)](https://huggingface.co/OpenSiOQ/Qwen4-35B-A3B/tree/main/4.6bpw-nax) |
| **`Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x`** | NVIDIA DGX Spark GB10 (`sm12x`) | Pure-BF16 `4/6 SoScale NVFP4` MoE/PLE/MTP + L2-opt `FP6_E2M3` dense | `31.77 GiB` | **`194 (85.1%)`** | [OpenSiOQ/Qwen4-35B-A3B (`7.6bpw-NVFP4`)](https://huggingface.co/OpenSiOQ/Qwen4-35B-A3B/tree/main/7.6bpw-NVFP4) |
| **`Qwen4-35B-A3B-SiOQ-9.1bpw-sm12x`** | NVIDIA DGX Spark GB10 (`sm12x`) | Pure-BF16 L2-opt `FP6_E2M3` MoE + `MXFP8` dense + lossless `BF16 lm_head` | `39.21 GiB` | **`193 (84.6%)`** | [OpenSiOQ/Qwen4-35B-A3B (`9.1bpw-FP6`)](https://huggingface.co/OpenSiOQ/Qwen4-35B-A3B/tree/main/9.1bpw-FP6) |
| **`Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x`** / **`9.0bpw`** | AMD Strix Halo `gfx1151` (128 GiB) | `Q4_g64`/`Q6_g64` MoE/PLE + `Q6_g64` GDN + `Q8_g64` dense/`lm_head`/MTP + `DFlash2-L0` | `30.70 GiB` | **`190 (83.3%)`** | [OpenSiOQ/Qwen4-35B-A3B (`7.3bpw-gfx115x`)](https://huggingface.co/OpenSiOQ/Qwen4-35B-A3B/tree/main/7.3bpw-gfx115x) · [`9.0bpw-gfx115x`](https://huggingface.co/OpenSiOQ/Qwen4-35B-A3B/tree/main/9.0bpw-gfx115x) |
| **`Flint-1.1-SiOQ-L0-sm12x`** + **`Flint-1.1-DFlash2-SiOQ-5.2bpw-sm12x`** | NVIDIA DGX Spark GB10 (`sm12x`) | Lossless `48× L0_BF16_TOP3` + `NVFP4`/`BF16` + paired `4/6 SoScale` DFlash2 | `21.14 + 0.24 GiB` | **`146 (94.2%†)`** | [OpenSiOQ/Flint-1.1 (`L0` + `DFlash2-5.2bpw`)](https://huggingface.co/OpenSiOQ/Flint-1.1) |
| **`Flint-1.1-SiOQ-4.5bpw-gfx115x`** | AMD Strix Halo `gfx1151` (128 GiB) | `141× HSQ4-Unif-G8` MoE + `197× HI8` dense + `L0_BF16_TOP3` `embed` | `20.78 GiB` | **`142 (62.3%†)`** | [unigilby/Flint-1.1-SiOQ-4.5bpw-gfx115x](https://huggingface.co/unigilby/Flint-1.1-SiOQ-4.5bpw-gfx115x) |
| **`Inkling-2-Mini-SiOQ-L0-{sm12x,sm70,nax}`** + **`Inkling-2-Mini-DFlash2-SiOQ-L0`** | NVIDIA GB10 / Volta / Apple Silicon | Lossless `L0` + paired `DFlash2-L0` drafter | `16.97 GiB` | **`185 (81.1%)`** | [OpenSiOQ/Inkling-2-Mini (`L0` + `DFlash2-L0`)](https://huggingface.co/OpenSiOQ/Inkling-2-Mini) |

*† Always-on `<think>` model; `Flint-1.1-SiOQ-L0-sm12x` achieved `146/155 (94.2%)` on all items completing inside the 512-token suite cap.*

```bash
# 1. Download a SiOQ v0.9.7 pack from OpenSiOQ on Hugging Face (e.g., DeepSeek-V4.1-Flash-1214 DynaMoE for 256 GiB Apple Silicon)
hf download OpenSiOQ/DeepSeek-V4.1-Flash-1214 \
    --include "DynaMoE-2.5bpw-nax/*" --include "config.json" --include "tokenizer*" --include "encoding/*" \
    --local-dir ./DeepSeek-V4.1-Flash-1214
hf download unigilby/DeepSeek-V4.1-Flash-1214-engram \
    --local-dir ./DeepSeek-V4.1-Flash-1214-engram

# 2. Clone and build the gilby/TensorFold fork (sioq branch -> v0.9.7)
git clone -b sioq https://github.com/gilby/TensorFold.git TensorFold-sioq
cd TensorFold-sioq && zig build dsv41-metal-serve -Doptimize=ReleaseFast

# 3. Serve (TF_DSV41_PREFILL_MODE=bf16 default on M5+, int8 opt-in; optional DERISKED LoRA)
TF_EXPERIMENTAL=deepseek \
TF_DSV41_ENGRAM_DIR=../DeepSeek-V4.1-Flash-1214-engram \
TF_DSV41_ASSETS=../DeepSeek-V4.1-Flash-1214-engram \
    ./zig-out/bin/tensorfold-dsv41 serve \
    ../DeepSeek-V4.1-Flash-1214/DynaMoE-2.5bpw-nax \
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

# Pack a canonical v0.9.7 container (--optimize speed | quality | both; --cpt-rotation auto|none|h128; supports --work-dir/--resume & --gpu)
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

# Generate & fail-closed validate a .sioq-scales (SIOQSC01) Hessian- or Logit-KL-calibrated scale-only sidecar
python3 tools/sioq_heal_scales.py \
    --base /path/to/model_canonical_sioq \
    --ref /path/to/model_dir \
    --out /path/to/model_canonical_sioq/model.sioq-scales

# W1-W4 Curvature Calibration: output-space MC Fisher -> per-projection MCKP -> logit-KL scales -> on-policy drafter
python3 tools/collect_output_fisher.py --self-test
python3 tools/sioq_sensitivity.py --self-test
python3 tools/sioq_calibrate_logit_kl.py --self-test
python3 tools/sioq_distill_drafter.py --self-test

# Losslessly repack canonical container to any silicon ABI (0-ULP, identical weights_sha256)
python3 tools/sioq_repack.py /path/to/model_canonical_sioq /path/to/model_nax_sioq --abi nax

# Export Family H canonical container to an offline static-graph NPU/ASIC bundle (fails closed on Family T)
python3 tools/sioq_export.py /path/to/model_canonical_sioq /path/to/export_tpu --target tpu-pallas
```

---

## Credits & Acknowledgements

SiOQ is an independent, clean-room binary container specification and kernel/tooling stack that builds upon open research, industry numeric standards, and foundational systems algorithms:

### Serving Engine & Ecosystem Benchmarks
- **[TensorFold](https://github.com/ashhart/TensorFold)** (`ashhart/TensorFold`): Upstream Zig/Metal/CUDA/ROCm inference engine forked at [`gilby/TensorFold` (`sioq` branch)](https://github.com/gilby/TensorFold/tree/sioq) for native SiOQ v0.9.6 serving, parallel shadow-slot draft trees (`#8021`, `@micachi`), and cross-silicon verification.
- **ExLlamaV3 / EXL3** (`turboderp/exllamav3`): Inspiration for high-throughput trellis MoE kernel scheduling, Metal/CUDA grouped-MoE patterns, and low-bit inference engineering.
- **Ciru / `mlx-serve`, MiaAI & `jayleaton`:** Public Apple Silicon and DGX Spark GB10 (`TP=1`/`TP=2`) DeepSeek-V4.1 benchmarking and evaluation references (`compare_quality.py`, dual-mode Metal prefill, single-Spark & dual-Spark targets).
- **Cross-Engine Open-Source Community Inspirations (`v0.9.7`):** `inkling-2-small-tp2` (`INT8-g32` dense trunk), `gufo` (lossless `C12` BF16), `warpgrid` (FP64 `imatrix-ALS`), `kimi-k31-spark` (`FK3Q-v3` phase-transition allocation), `ling-32-flash-spark` (8-cand scale search), `AngelSlim` (`ignore_layers` guardrails), `mlx` (inactive-SG skip), `splash` (M3 BF16 threadgroup staging), and `ds4-entrpi` (`<think>` visible-transcript radix aliasing & integrated `MemAvailable` hygiene).

### Quantization, Curvature, Rotation & Trellis Research
- **QTIP & QuIP#** (Tseng et al., *QTIP: Quantization with Trellises and Incoherence Processing*; *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*): Theoretical foundation for 2-sided randomized Fast Walsh-Hadamard incoherence processing (`ROT_H128` / `ROT_HWIDE`), circular trellis coding, and Viterbi quantization.
- **CVQ 2.3**: Inspiration for 2-pass two-sided `H_in`/`H_out` trellis LDLQ error feedback, amortized post-sum MoE inverse-FWHT (`SIOQ_TFLAG_SHARED_MOE_SEED`), and byte-aligned multi-rate trellis kernel templates.
- **Popcount-Binomial Direct-INT8 Trellis** (`@mmastrac` / `q7x`): Inspiration for SiOQ's zero-LUT `1 IMAD + 1 popcount` binomial direct-`INT8` trellis design (`SIOQ_CB_POP25`, `[-12..+12]`).
- **GPTQ / OBQ & Qronos** (Frantar et al.; Zhang et al.): Block Cholesky / `LDL^T` Hessian error feedback and cross-Gram past-layer drift correction (`src/encoder/sioq_hessian.c`).
- **Output-Space Empirical Fisher, Ledoit-Wolf Shrinkage & Logit-KL Calibration** (Ledoit & Wolf, *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*; OmniQuant / EfficientQAT straight-through scale tuning): Foundation for SiOQ's 2-draw Monte Carlo output Fisher (`tools/collect_output_fisher.py`), global per-projection MCKP bit allocation (`tools/sioq_sensitivity.py`), and `+0 B` end-to-end logit-KL row-scale/RMSNorm calibration (`tools/sioq_calibrate_logit_kl.py`).
- **SINQ & Four-Over-Six / OSFP4** (Sinkhorn-Knopp dual-axis scaling; Cook et al. *Four-Over-Six* adaptive NVFP4 block scaling): Calibration-free scaling normalization (`sioq_sinq_normalize`) and damped `SoScale` `NVFP4` encoding (`sioq_nvfp4_osfp4_encode`).
- **Reed-Muller Codes `RM(1,3)`** (Muller 1954; Reed 1954): Extended `[8,4]` Hamming half-bit refinement plane (`SIOQ_HI_KIND_RM13_HALFBIT`, dual-`QMMA.SF` `MXFP4 + RM(1,3)`).
- **QuaRot & SpinQuant** (Ashkboos et al.; Liu et al.): End-to-end Hadamard activation/weight rotation and online post-RoPE FWHT KV-cache rotation (`SIOQ_ACT_I8_ROT`, `SIOQ_KV_FMT_FWHT128_FP4`).
- **EAGLE, DFlash & DeepSeek MTP** (Li et al.; DeepSeek-AI): Inspiration for on-policy target-matched speculative drafter distillation and cryptographic target-hash binding (`tools/sioq_distill_drafter.py`, `sioq_drafter_matches_target()`).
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
