# SiOQ — Silicon-Optimized Quantization (`v0.9.3-beta`)

> [!NOTE]
> **Beta (Pre-1.0):** SiOQ `v0.9.3-beta` (wire container ABI `0.9.3`, magic `"SIOQ0001"`, backward-compatible reader for `v0.5..v0.9.2`) is currently in beta. The binary container specification, header fields, tier definitions, and reference tooling are subject to change prior to `1.0`.

**SiOQ** *(pronounced "sigh-ock" — **Si**licon-**O**ptimized **Q**uantization)* is **a zero-copy mmap weight format and mixed-precision packaging/kernel** specification designed to stay hardware- and model-agnostic at the container layer while cleanly separating canonical quantization math (`Family H` & `Family T`) from silicon ISA tile ABIs (`layout_abi`) and offline static-graph export targets (`sioq_export.py`).

One shared 256-byte container format produces lean, page-aligned weight packs for **each silicon generation**—hardware-verified across **Apple M5 Pro / Max / Ultra Metal 4.1 NAX (`nax`)**, **Apple M1–M4 Metal 3.2 SIMD (`msimd`)**, **NVIDIA Blackwell Workstation/Edge (`sm12x`: DGX Spark GB10 `sm_121a`, RTX Pro 6000, RTX 5090)**, **NVIDIA Volta (`sm70`)**, and **AMD RDNA 3.5 (`gfx115x`: Strix Halo `gfx1151`, ROCm/HIP & Vulkan 1.3)**, with portable canonical distribution (`SIOQ_ABI_CANONICAL = 16`), single-pass lossless ABI repacking (`sioq_repack.py`), reserved tile ABIs for **NVIDIA Ampere/Ada (`sm8x`)**, **Hopper (`sm90`)**, **Datacenter Blackwell (`sm100`)**, **AMD CDNA 3 (`cdna3` with lossless `E4M3FN → E4M3FNUZ` NaN scrub)**, **AMD CDNA 4 (`cdna4`)**, **AMD RDNA 4 (`rdna4`)**, and **Intel Arc Battlemage (`xe2`, Vulkan `VK_KHR_cooperative_matrix` + 64 MiB discrete staging)**, plus offline static-graph exporters (`sioq_export.py`) for NPUs and Cloud Systolic ASICs.

- **Full Wire Format & Arithmetic Specification:** [SPEC.md](SPEC.md) *(v0.9.3, wire magic `"SIOQ0001"`, normative header [`include/sioq_format.h`](include/sioq_format.h))*
- **Cross-Silicon Hardware & Live Serving Receipts:** [BENCHMARKS.md](BENCHMARKS.md)
- **Shared Reference Zig Runtime Modules:** [`zig/sioq_loader.zig`](zig/sioq_loader.zig), [`zig/siokv_cache.zig`](zig/siokv_cache.zig), [`zig/sam_lookup.zig`](zig/sam_lookup.zig)
- **Serving Engine ([`gilby/TensorFold` fork](https://github.com/gilby/TensorFold/tree/sioq), `sioq` branch):** forked from `ashhart/TensorFold` with native SiOQ support
- **Pre-Converted Pure-SiOQ Models on Hugging Face (`<Model>-SiOQ-<L0 | X.Ybpw>-<ISA>`):** See the full cross-silicon table in [Pre-Converted Models & Serving Quick Start](#pre-converted-models--serving-quick-start) below (covering Apple Silicon `nax`, NVIDIA Blackwell `sm12x`, and AMD RDNA 3.5 `gfx115x`).

---

## What's New in SiOQ v0.9.3 (`Speed` / `Quality` / `Both` Packing Stack)

- **Unified `--optimize speed | quality | both` Packing & Planning (`tools/sioq_pack_model.py`, `tools/sioq_planner.py`, `sioq_select_packing_name`):** First-class optimization presets across every bit level (`L0`, `8b`, `6b`, `4b`, `3b`, `2.5b`, `2b`, `1.5b`) and silicon ABI:
  - **4-Bit (`HSQ4`, `SIOQ_TIER_HSQ4 = 18`):** Zero-LUT `HSQ4-Unif-G8` (`SIOQ_SCALE_HSQ4_ROW_U2_G8 = 14`, `w_i8 = (2*q-15)*(2*(4-cg))`, **`81.20 TOPS`** Metal 4.1 NAX prefill — faster than `HI4_ROW_U4` `79.54 TOPS` at `+0.5 dB` higher SQNR — default for **Speed** & **Both**) and 16B Gaussian LUT `HSQ4-Gauss-G16-U4` (`SIOQ_SCALE_HSQ4_ROW_U4_G16 = 8`, `+1.0–1.1 dB` over `HI4` — default for **Quality**).
  - **1.5–3.0-Bit (`CPT-I8` / `CPT-FP8` + `CurveTQ` + `PRQ` + TurboNAX `POP25`):**
    - **`SiOQ-CPT` (`SIOQ_CB_CPT_I8 = 1`, `SIOQ_CB_CPT_FP8 = 2`):** 2-mul top-5-bit sum symmetric zero-mean 64B Gaussian LUT (`67.85 TOPS` NAX, `0-ULP`) paired with rotation-free **`CurveTQ`** (`SIOQ_TFLAG_CURVETQ_NOROT`, `SIOQ_ROT_NONE`, diagonal-Hessian weighted tail-biting Viterbi + `CoS-VQ` multi-probe LS refit — zero runtime FWHT, beats rotated `POP25 3.0b` at `2.0 bpw`!).
    - **TurboNAX `POP25` Upgrade:** Upgraded `k_sioq_pop25_prefill` to `32×32×128` direct `a_dev` + double-buffered `tg_w[2]` + branchless `uint64_t` window (**`74.43 TOPS`**, `3.19×` faster, `0-ULP`).
    - **`SiOQ-PRQ` (`SIOQ_TIER_PRQ_I8 = 7`, `SIOQ_TIER_PRQ_FP4 = 8`):** Stateless 16-bit seed -> 8 weights (`68.11 TOPS` prefill, **`2.5×` faster M=1 decode than `CPT-I8`**, static-NPU exportable — **Speed** winner at `1.5–2.0 bpw`).
    - **Any-Rate `RM(1,3)` Half-Bit Refinement Plane (`SIOQ_HI_KIND_RM13_HALFBIT = 3` in `.sioq-hi`):** `+0.50 bpw` extended-Hamming `[8,4]` residual plane (`+2.1 dB` per half-bit, `50.55 TOPS` fused into `CPT-I8` NAX, `0-ULP`).
  - **Lossless `L0` BF16 (`SIOQ_TIER_L0_BF16_TOP3 = 10`, `SIOQ_SCALE_L0_TOP3_EXP = 4`):** Bit-exact `0`-diff BF16 Top-3 exponent packing (`~10.9–12.6 bpw`, `-21%` to `-32%` RAM with zero weight loss).
  - **Tier 0 Zero-Wire-Change Encoders (`src/encoder/sioq_hessian.c`):** `sioq_qronos_quantize` (cross-Gram past-layer drift correction), `sioq_nvfp4_osfp4_encode` (`OSFP4` smoothing + damped `SoScale` + `Four-Over-Six` on wire-compatible `NVFP4`), `sioq_sinq_normalize` (calibration-free Sinkhorn-Knopp for cold MoE experts), and `sioq_gha_optimize` (greedy block-balancing signed permutation).
  - **RCO Global Constrained Lagrangian Bit Allocator & `DAMP` Recurrent-State KV (`tools/sioq_planner.py`, `SIOQ_KV_PROFILE_FLAG_DAMP_STATE`):** Exact Lagrange-multiplier bisection with contrast-calibrated MoE sensitivity + decay-aware `Q8/Q6/Q4` recurrent-state quantization for GDN/KDA heads.

## What's New in SiOQ v0.9.2

- **SiOQ-DynaMoE Hot-Expert Companion (`"SIOQHI01"`, `.sioq-hi`) & Sensitivity Aux (`"SIQSENS1"`, `SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY = 3`):** Universal `65,536 B`-aligned (`4 KiB`/`16 KiB`/`64 KiB` VM compatible) `256 B`-header companion shard (`SIOQ_HDR_FLAG_HOT_COMPANION = 1u << 25`) supporting full-replace, additive `+2b` nested refinement planes (`E2M1+2b->E2M3`, `HI4+2b->HI6`), and neuron subslabs, with fail-closed C/Zig validators (`sioq_hi_companion_validate`, `sioq_expert_sens_validate`, `validateHiCompanion`) and unified CLI [`tools/sioq_pack_companion.py`](tools/sioq_pack_companion.py).
- **16-Bit GPU `POP25` Viterbi + Exact Closed-Form LS Scale Refit (`metal/sioq_viterbi_enc.metal`, `cuda/sioq_gpu_enc.cu`):** Adds procedural 65,536-state (`state_bits=16`) GPU Viterbi (`+0.35` to `+1.34 dB` free SNR with `0` extra bits and `100%` ring closure) plus closed-form per-`128×128`-tile least-squares scale refit (`sioq_tile_ls_refit_gpu`) on both Apple Silicon Metal and a new model-agnostic NVIDIA CUDA encoder (`cuda/sioq_gpu_enc.cu` -> `build/libsioq_gpu.so`) sharing the exact `include/sioq_gpu_enc.h` C ABI.
- **Unified Packer Calibration Wiring (`tools/sioq_pack_model.py`, `tools/sioq_pack_dist.py`):** Exposes `--gpu --state-bits 12|16`, `--hessian-diag` (diagonal-Hessian proximal GPU Viterbi + `SIOQ_HDR_FLAG_LAYER_MAJOR_HESSIAN`), and post-pack `--heal-scales` (`.sioq-scales` `SIOQSC01` calibration sidecar) in both single-node and distributed packers.

## What's New in SiOQ v0.9.1

- **Compact `nf4_row` Host PLE Encoding (`SIOQ_PLE_ENC_NF4_ROW`, `66 B/row` for `d=128`):** Self-describing `"SIOQPLE1"` 64-byte header + per-row `2 B` BF16 absmax + `(dim/2) B` packed 4-bit NormalFloat4 nibbles under `SIOQ_AUX_SUBTYPE_PLE_TABLE` (`reserved[11]`), cutting host RAM/disk footprint by **`-74.2%`** with **`0 B` GPU VRAM impact** (C + Zig reference codecs & zero-copy `mmap` lookup).
- **Decoupled Scale-Only Calibration Sidecar Overlay (`"SIOQSC01"`, `.sioq-scales`):** Zero-copy `mmap` sidecar (`128 B` header + `192 B` entries) cryptographically pinned to `target_weights_sha256` that verifies base tensor `CRC32C`, rejects `NaN`/`Inf` across `FP16`/`BF16`/`FP32`/`E4M3`/`UE8M0` and composite `HI4` super-scales, and substitutes **only** `scales` pointers via `sioq_reader_tensor_views_healed()`—enabling `< 50 MB` post-quantization KL calibration patches without re-uploading multi-hundred-GB weight shards.

## What's New in SiOQ v0.9.0 (Unified Quantization Architecture)

- **Strict Two-Layer Separation + Lossless Single-Pass Repack (`SIOQ_ABI_CANONICAL = 16`, `tools/sioq_repack.py`):** Quantize once into a canonical unswizzled distribution pack (`-canonical-i8` or `-canonical-mxfp`, `SIOQ_HDR_FLAG_CANONICAL = 1u << 24`) and losslessly repack in one sequential I/O pass (`sioq_repack_abi()`) to any runtime GPU ABI (`nax`, `sm12x`, `gfx115x`, `xe2`, `sm90`, `cdna3`, `cdna4`, `rdna4`) with **bit-identical library-computed `weights_sha256` (`sioq_compute_weights_sha256()`)**, `0-ULP` dequant parity, and automatic `AMD CDNA 3` `FP8 E4M3FN → E4M3FNUZ` (`0x80 → 0x00` NaN scrub + exact `×2` scale re-bias).
- **Standardized Family H (`HI8` / `HI6` / `HI4` + Native `MXFP4` / `NVFP4` / `FP6_E2M3` / `FP8_E4M3`):**
  - Clean-room canonical Hadamard direct-`INT8` tiers (`SIOQ_TIER_HI8 = 17`, `SIOQ_TIER_HI6 = 23`, `SIOQ_TIER_HI4 = 24`) with mandatory MSE-clipping (`SIOQ_TFLAG_MSE_CLIPPED`), `scales`-packed `HI4` super-scales (`aux_bytes = 0`), selective Wide-FWHT (`SIOQ_ROT_HWIDE = 2` on `o_proj`/`shared_down`/`lm_head`), shared per-layer MoE rotation seeds (`SIOQ_TFLAG_SHARED_MOE_SEED`), and zero-drain **`SIOQ_SCALE_HI4_ROW_U4 = 15`** (`q_i8 = q_s4 * m_g ∈ [-112, +112]`).
- **Standardized Family T (`POP25`, `SIOQ_CB_POP25 = 8`, `0.75–3.00 bpw`):** Universal direct-`INT8` closed `ring128` trellis codebook (`w=24`, `[-12..+12]`, `1 IMAD + 1 popc`) with zero LUTs.
- **Cross-Silicon Zero-Drain v0.9 Kernels (Hardware-Verified `0-ULP`):** Verified `0/8192` bit-exact parity for `k_sioq_act_rot_hwide_i8_tok`, `k_sioq_hi8_prefill_row`, `k_sioq_hi4_prefill_row`, `k_sioq_pop25_prefill`, and `k_sioq_pop25_decode` across **Apple Metal 4.1 NAX** (`metal/sioq_hi_kernels.metal`), **NVIDIA CUDA `sm_121a`** (`cuda/sioq_sm12x.cu`), **AMD ROCm/HIP `gfx1151`** (`hip/sioq_gfx115x.hip`), plus **Vulkan 1.3 `VK_KHR_cooperative_matrix`** (`vulkan/*.comp` + `vulkan/sioq_vulkan.c`, all 6 SPIR-V variants `spirv-val` verified, with Intel `Xe2` `SIMD16` `8×16×32` and `64 MiB` discrete PCIe VRAM staging).
- **SAGE Sensitivity Bit Allocator & Offline Static-Graph Exporter (`tools/sioq_planner.py`, `tools/sioq_export.py`):** Greedy marginal-distortion-per-byte tier allocator enforcing whole-tensor floors (`router/ssm/norm = BF16`, `lm_head >= 6 bpw`, `non_lm <= 1.2 GiB`) and fail-closed `sioq_export_graph` targeting `ane-coreml`, `xdna2-aie`, `intel-npu-ov`, `hexagon-qnn`, `tpu-pallas`, and `trainium2-neuron` (strictly rejecting procedural Family T `POP25`).

### Retained from SiOQ v0.8.1

- **Unified Zero-Copy `mmap` Container & Integrity (`SPEC.md` §1, `include/sioq_format.h`):** Multi-shard page-aligned container (`16 KiB` for Apple Silicon `nax`/`msimd`; `4 KiB` for CUDA `sm12x` and ROCm/HIP `gfx115x`), per-header and per-tensor streaming **`CRC32C`**, provenance-independent **`weights_sha256`**, companion drafter binding via **`drafter_target_sha256`**, embedded 16-byte `sioq_kv_profile_t`, and fail-closed validation on unknown tiers and required auxiliary blobs.
- **Decoupled `.sioq-kv` (`"SIOQKV01"`) Async NVMe Prefix Cache (`include/sioq_kv_cache.h`, `zig/siokv_cache.zig`):** Strictly separate ephemeral prefix cache format (`4 KiB` header, 5-part ABI/weights/KV/tokenizer/prefix binding key, `256 KiB` per-stripe hardware `CRC32C`, owner-only `0600` atomic writes, ARC+LRU disk quota). Verified at **`3.42–14.84 ms`** cold `4K` NVMe reload (`13×–69.5×` faster cold TTFT with `0`-byte greedy parity) across Apple M5 Ultra, M5 Pro, M3 Ultra, DGX Spark GB10 (`io_uring` + `O_DIRECT`), and AMD Strix Halo.
- **Structured Auxiliary Blobs (`SIOQ_TIER_AUX_BLOB = 25`):** Page-aligned non-weight payloads with independent `CRC32C` and fail-closed `required` semantics:
  - **`SIOQ_AUX_DRAFT_VOCAB_MAP`** (`SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP = 1`): frequency-/script-ordered draft vocabulary tables for fast speculative heads with full-vocab fallback.
  - **`SIOQ_AUX_PLE_TABLE`** (`SIOQ_AUX_SUBTYPE_PLE_TABLE = 2`): 2-tier hot/cold Per-Layer Embedding (PLE) / Engram lookup tables.
- **Direct-to-`INT8` Hadamard Codecs (`HI4` / `HI6` / `HI8`):** Explicit `SIOQ_TIER_HI6` (`23`, `6.000–6.125 bpw`) and `SIOQ_TIER_HI4` (`24`, `4.250–4.375 bpw`) alongside 8-bit rotated INT8 (`SIOQ_TIER_HI8 = 17`) with a strict fixed `SIOQ_ACT_I8_ROT` contract across all batch sizes `M` and offline gate evaluator [`tools/sioq_hi_eval.py`](tools/sioq_hi_eval.py).
- **Blackwell `sm_121a` Native `NVFP4` + Tensor Core `FP6 E2M3` + v0.8.1 Fused Shared-in-MoE (`cuda/`):** `64 MiB`-chunked `mmap -> cudaMalloc + MADV_DONTNEED` (`99%` DRAM peak vs `70%` `cudaHostRegisterMapped`), `0-ULP` Tensor Core `E2M3` (`6.25 bpw`, `38.52 dB` SQNR, `ΔKL = 0.0000192`, `100%` Top-1 on `Qwen4-35B-A3B` `lm_head`), and **v0.8.1 fused shared-expert-in-MoE** executing `E2M3`/`MXFP8`/`BF16` shared experts as extra CTAs inside the `NVFP4` MoE decode/verify launch (`202/228` `88.6%` on TensorFold `quality_suite.py`, `115.77 tok/s` `T=0` / `104.40 tok/s` `T=1.0` code, `250.88 tok/s` `c=4` sum).
- **AMD RDNA 3.5 `gfx1151` Wave32 WMMA & Zero-Copy GTT (`hip/`):** `< 1 s` zero-copy `hipHostRegisterMapped` loads, coalesced 4-lanes/group `Q4_g64`/`Q6_g64`, `BM=64` grouped MoE `iu8` WMMA (`+30.9%` `pp2K` on `Flint-1.1`), and 4-head Wave32 BF16 WMMA FlashAttention.
- **Apple Silicon Metal 4.1 NAX & Metal 3.2 SIMD (`metal/`):** Direct cooperative-tensor `matmul2d` MoE/router/SWA prefill (`+126%` `pp2K` & `4×` context via `Q8_g32` global KV on `Inkling-2-Mini` M5 Pro), per-layer ANE prefill overlap (`+32.7%` `pp2K` on `Ergo` M5 Ultra), and Metal 3.2 wide 4-column SIMD matvec + speculative NVMe Engram prefetch (`p99 = 0.406 ms`) on M3 Ultra (zero NAX).
- **Shared Reference Zig Modules (`zig/`):** [`sioq_loader.zig`](zig/sioq_loader.zig) (cross-backend container reader), [`siokv_cache.zig`](zig/siokv_cache.zig) (`.sioq-kv` ARC+LRU prefix cache), and [`sam_lookup.zig`](zig/sam_lookup.zig) (`O(1)` amortized Suffix Automaton draft matcher).

---

## Why SiOQ Exists (Core Design Choices)

### 1. Silicon-Aligned Tile Layouts — One ABI per Generation, Zero Runtime Repacking
- **Problem:** Generic containers pack weights for CPU or legacy CUDA access patterns. Serving them on Apple M5 NAX, Apple M3 SIMD, Blackwell `sm_12x`, or RDNA 3.5 WMMA wastes memory bandwidth or forces expensive load-time swizzling.
- **SiOQ's choice:** Keeps one shared 256-byte container header (`16 KiB` or `4 KiB` page-aligned zero-copy `mmap`, per-shard/tensor `CRC32C`, immutable `weights_sha256` & `drafter_target_sha256`) and tags the payload layout by **silicon ISA generation** (`layout_abi`):
  - **`nax` (`1`)** — Apple M5 Pro / Max / Ultra (Metal 4.1 NAX `matmul2d` & `Q6_g64`/`Q8_g64`/trellis/Direct-INT8 tiles, `16 KiB` align)
  - **`msimd` (`2`)** — Apple M1–M4 (Metal 3.2 SIMD wide matvec + FP16 trellis; also reads `nax` packs directly with zero repacking, `16 KiB` align)
  - **`sm12x` (`3`)** — NVIDIA Blackwell Workstation/Edge (`sm_121a` DGX Spark GB10, `sm_120` RTX Pro 6000 / RTX 5090; native `NVFP4`, Tensor Core `FP6 E2M3`, fused shared-in-MoE, `4 KiB` align)
  - **`gfx115x` (`4`)** — AMD Strix Halo (`gfx1151`, RDNA 3.5 Wave32 WMMA `16×16` + zero-copy `hipHostRegisterMapped` `Q4_g64`/`Q6_g64`, `4 KiB` align)
  - **`sm8x` (`5`) / `sm70` (`6`) / `sm100` (`7`)** *(reserved)* — NVIDIA Ampere (`A40`/`A100`), Volta (`V100`), and Datacenter Blackwell (`B200`/`GB200`)

### 2. Lossless Preservation (`L0`) + Mixed-Precision / Histogram-Guided MoE Banks
- **`SiOQ-L0` (Zero Weight Loss):** Preserves exact upstream `MXFP4`/`NVFP4` routed experts and `FP8`/`BF16` dense weights with **0 bits of weight loss**. On DeepSeek-V4.1-Flash (Apple M5 Ultra 512 GiB), `SiOQ-L0-nax` delivers **+24.1% higher concurrent decode (`148.44` vs `119.61 tok/s`)** and **2.74× faster 16K prefill (`4,147` vs `1,514 tok/s`)** at 8.9 GiB less wired RAM (`282.1` vs `291.0 GiB`).
- **Sensitivity-Aware Mixed Precision (`E2M3`/`Q6_g64`/`Q8_g64` Dense + `NVFP4`/`Q4_g64` Experts):** Keeps dense attention trunks, hyper-connections, and `lm_head` at `6.25–8.5 bpw` while storing sparse routed MoE experts at `4.5 bpw`—delivering `17×–282×` lower `lm_head` KL than uniform 4-bit and beating `TFQ5 + MLX4` by `+6.6%` overall (`+11.0%` MMLU parsed accuracy) on `Qwen4-35B-A3B` at `1.41×–1.63×` faster serving throughput.
- **Histogram-Guided Mixed-Tier MoE Banks (`SIOQ_TIER_MIXED_EXPERT_BANK`, `2.9bpw`):** Packs heterogeneous per-expert tiers (e.g., 15% lossless `MXFP4` + 25% `3.00 bpw` + 60% `2.50 bpw` trellis) inside one MoE bank via 32-byte per-expert descriptors, fitting 600B-class MoE models into 256 GiB machines (`210.1 GiB` wired) with **`+4.87 dB` higher router-weighted SNR** and **3× lower KL** than uniform 3.0 bpw packs.

### 3. Direct-INT8 Hadamard, `POP25` Trellis, Wide FWHT & Decoupled NVMe Memory Hierarchy
- Unified Family H (`HI8`/`HI6`/`HI4`) and Family T (`POP25`, `0.75–3.00 bpw`), wide 2-sided Sylvester FWHT (`rot_in <= 4096`, `rot_out <= 128`), and compact `nf4_row` Host PLE tables (`-74.2%` RAM/disk).
- Keeps large Engram / PLE tables out of wired GPU RAM (`MADV_WILLNEED` + speculative Layer-0 prefetch: `p99 = 0.406 ms` stall on M3 Ultra) and persists KV/recurrent prefix snapshots in `.sioq-kv` (`3.42–14.84 ms` cold `4K` reload across all platforms).

---

## Cross-Silicon Highlights (Pure `SIOQ0001` Verified — See [BENCHMARKS.md](BENCHMARKS.md) for Full Tables)

- **Qwen4-35B-A3B (`7.6bpw-sm12x`, pre-packed `E2M3` + `NVFP4` + `FP4-KV`) on NVIDIA DGX Spark GB10 (`sm_121a`, 128 GiB):** `28.6 s` cold load (`-23.9%`), **`127.08 / 98.09 tok/s`** `T=0` code/chat, **`104.05 / 104.34 tok/s`** `T=1.0` code/chat, **`3,516 / 3,588 tok/s`** `pp2K/8K`, **`202/228 (88.6%)`** `quality_suite.py` (`97/77/20/8`, `228/228` exact match), `E2M3` `lm_head` `KL = 0.0000192` / `100%` Top-1, Vision & `10K` needle PASS, `.sioq-kv` `4K` reload `10.60 ms`.
- **Qwen4-35B-A3B (`7.3bpw-gfx115x`, `Q8_g64` + `Q6_g64` GDN + MSE-clipped `Q4_g64` MoE) on AMD Strix Halo (`gfx1151`, 128 GiB):** `8.2 s` cold load (`23.23 GiB` GPU), **`81.00` (pk `82.93`) / `65.47 tok/s`** `T=0` code/chat, **`69.64 / 64.58 tok/s`** `T=1.0`, **`1,729 / 1,530 tok/s`** `pp2K/8K`, **`192/228 (84.2%)`** `quality_suite.py` (`96/68/20/8`, `+6` pts!), `Q8_g64` `lm_head` exact FP64 `KL = 0.0000145` / `97.66%` (`250/256`, `45.16 dB`), `0`-B parity, `8.9K` needle PASS.
- **Flint-1.1 (`L0-sm12x` + paired `Flint-DFlash2-SiOQ-5.2bpw-sm12x`) on NVIDIA DGX Spark GB10 (`sm_121a`, 128 GiB):** `7.26 s` cold load, cryptographic `drafter_target_sha256` pairing, **`140.86 tok/s`** `T=0` (`4/4` `0`-B parity; up to `171.0` `VM=8`), **`110.40 / 110.87 tok/s`** `T=1.0`, `3,847 / 3,493 / 2,557 tok/s` `pp2K/8K/32K`, `250K` 3/3 needles PASS (`36.32 tok/s`), `147/228` (`93.6%` completed), `49L` ref `PP KL = 0.00473` / `100%` Top-1, `.sioq-kv` `4K` reload `14.84 ms`.
- **Flint-1.1 (`4.6bpw-gfx115x`, Hadamard `HINT4` MoE + `HINT8` dense/`lm_head`) on AMD Strix Halo (`gfx1151`, 128 GiB):** **`1.304 s`** cold zero-copy load, `49L` BF16 `KL = 0.0729` M1 / `0.0489` PP (**`-48%` KL**, `100%` Top-1, `0-ULP` M1==M5), **`93.2 tok/s`** `T=0` DFlash2, **`152.5 tok/s`** `c=4` (`+37.6%`), **`75.66 / 65.31 tok/s`** `T=1.0`, **`1,583 / 1,250 tok/s`** `pp2K/8K`, `140/228` (`94.0%` completed), `65K/131K` needles PASS, `0`-B parity (`1024/1024`).
- **Inkling-2-Mini (`5.5bpw-nax`, `Q6_g64` trunk + lossless `NVFP4/MXFP8` MoE) on Apple M5 Pro (64 GiB, Metal 4.1 NAX):** `10.4 s` cold load, **`60.65 / 47.58 tok/s`** `T=1.0` (`+38.1%` code), **`60.94 / 49.66 tok/s`** `T=0`, **`1,038.4 tok/s`** `pp2K` (`+8.5%`), `181/228 (79.4%)` (`228/228` exact match, `93.3%` completed), `KL = 0.002431` / `97.89%` (`98.95%` BF16-KV), `262,144 × 4` context (`256K` 3/3 needles) + Vision PASS, `.sioq-kv` `4K` reload `12.90 ms`.
- **Ergo (`3.4bpw-nax`) & Inkling-2-Small (`5.2bpw-nax`) on Apple M5 Ultra (512 GiB, Metal 4.1 NAX):** `Ergo` (`127` SiOQ shards, direct-to-NAX-register prefill + hybrid ANE/GPU + `<ctrl100>` EOS fix) hits **`532.6 / 594.1 tok/s`** `pp2K/4K` (`+11.6% / +22.0%`), **`46.67 tok/s`** `T=0` drafted, **`72.46 tok/s`** `c=4` (`+21.7%`, `4/4 PASS_0B`), **`31.41 / 28.28 tok/s`** `T=1.0`, RAW **`205/228 (89.9%)`** (`0` leaks), and `65,472`-tok BF16 Gold `KL = 0.034176` (`0.000000` ΔKL). `Inkling-2-Small` (`30` `.sioq` shards, `-13.55 GiB` smaller, co-packaged `dspark-q6.sioq` + `mtp.sioq`) hits **`47.09 tok/s`** `T=0` (`51.3` code, `4/4 PASS_0B`), **`43.32 / 28.92 tok/s`** `T=1.0`, `520.5 tok/s` `pp2K`, **`205/228 (89.9%)`** (`+2` pts), `KL = 0.004473` / `98.12%` Top-1, Vision PASS.
- **GLM-5.3-Flash (`4.5bpw-nax`, stream-quantized BF16 `HINT4` MoE + `HINT8` dense/`lm_head` + intact `INT8` `embed`/`kv_b_proj`) on Apple M5 Ultra (256 GiB, Metal 4.1 NAX):** `12` `.sioq` shards (`168.52 GiB`), `31.5 s` cold load (`28.0 s` mmap), `191.8 GiB` wired (`-3.6 GiB`), **`2,180.0 tok/s`** `pp4.5K` (`+7.0%`), **`126.5 tok/s`** `ARITH` (`+11.5%`), **`108.71 tok/s`** `c=3`, **`90.48 / 79.25 tok/s`** `T=1.0`, **`97.65 / 80.39 tok/s`** `T=0`, **`206/228 (90.4%)`** (exact tie), `0`-B parity (`plain == MTP == DFlash2 == c=3`), `.sioq-kv` `4K` reload `49.29 ms`.
- **DeepSeek-V4.1-Flash on Apple M5 Ultra (512 GiB NAX) & Apple M3 Ultra (512 GiB SIMD, zero NAX):** M5 Ultra `SiOQ-L0-nax` reaches `148.44 tok/s` `sparkDash` 20-cell GM (`4,147 tok/s` `pp16K`) and `SiOQ-2.9bpw-nax` hits `103.05 tok/s` in `210.1 GiB`; M3 Ultra v0.8 reaches `43.32 / 38.94 tok/s` warm `T=1.0` code/chat, `71.76 tok/s` `c=4`, `9.75 ms` `.sioq-kv` `4K` reload, `213/228 (93.4%)` `quality_suite.py`, and `p99 = 0.406 ms` NVMe Engram stall.

---

## Naming Convention (Static & SiOQ-DynaMoE Split Cold + Shared Hot)

| Pack Role | Repository Slug Pattern | Examples |
|---|---|---|
| **Static SiOQ Pack** | `<Model>-SiOQ-<L0 \| X.Ybpw>-<ISA>` | `DeepSeek-V4.1-Flash-SiOQ-L0-nax`<br>`GLM-5.3-Flash-SiOQ-4.5bpw-nax`<br>`Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x` |
| **DynaMoE Cold Pack** *(standalone runnable)* | `<Model>-SiOQ-DynaMoE-<X.Ybpw>-<ISA>` | `Kimi-K3.1-Pro-SiOQ-DynaMoE-1.0bpw-nax`<br>`Kimi-K3.1-Pro-SiOQ-DynaMoE-1.5bpw-nax` |
| **Shared Hot Companion** *(ABI-neutral, shared across cold packs)* | `<Model>-SiOQ-Hot-<Tier>` | `Kimi-K3.1-Pro-SiOQ-Hot-MXFP4`<br>`Kimi-K3.1-Pro-SiOQ-Hot-Hybrid-2.25b`<br>`GLM-5.3-SiOQ-Hot-HI4` |
| **Companion Drafter** *(optional speculative drafter)* | `<Model>-<Drafter>-SiOQ-<Tier \| X.Ybpw>[-<ISA>]` | `Kimi-K3.1-Pro-DSpark-SiOQ-Q8`<br>`Flint-DFlash2-SiOQ-5.2bpw-sm12x` |

- **Static Precision `<L0 | X.Ybpw>`:** Either `L0` (lossless release weights with zero quantization loss relative to the upstream checkpoint) or `<X.Y>bpw` (exact measured effective bits-per-weight rounded to 1 decimal place, e.g. `2.9bpw`, `4.6bpw`, `5.2bpw`, `6.1bpw`). Codec acronyms are intentionally omitted from static/cold slugs—internal per-silicon tensor codecs (`NVFP4`, `E2M3`, `Q6_g64`, `Q4_g64`, `HI4`, `HI6`, `HI8`, `HSQ4`, `CPT`, `PRQ`, `POP25`, etc.) are self-described inside the `.sioq` container's tensor descriptors.
- **Hardware `<ISA>`:** `nax` (Apple M5+), `msimd` (Apple M1–M4), `sm12x` (NVIDIA DGX Spark GB10 / RTX Pro 6000 / RTX 50), `gfx115x` (AMD Strix Halo `gfx1151`), `sm8x` (A40 / A100), `sm70` (V100), `sm100` (B200 / GB200), or `canonical` for unswizzled portable containers.
- **Split Cold + Shared Hot Rules (DynaMoE):**
  - **No RAM-SKU suffixes** (never `-512G` or `-256G`): a single DynaMoE cold + shared hot pair scales elastically across host RAM budgets via `TF_SIOQ_DYNAMOE_HOT_GIB` (e.g. cold-only on `384 GiB`, `74 GiB` hot on `512 GiB`, `550 GiB` hot on `1 TiB`). Document the RAM scaling table in the model card.
  - **Cold repo layout:** Contains standalone `.sioq` shards (`head.sioq`, `layer_XXX.sioq`), `config.json`, tokenizer files, and an optional pre-seeded read-only `warm.siqprof` (`SIQPROF1`, auto-loaded when `TF_SIOQ_DYNAMOE_PROFILE[_PATH]` is unset).
  - **Shared Hot repo layout:** Contains ABI-neutral `SIOQHI01` shards (`layer_XXX.sioq-hi` / `layer_XXX.sioqhi`) shared across multiple cold bitwidths and target ISAs without duplicating multi-hundred-GB/TB hot payloads. Point runtimes at it with `TF_SIOQ_DYNAMOE_HOT_DIR=/path/to/<Model>-SiOQ-Hot-<Tier>` (partial edge-layer downloads are supported; missing layers stay cold).

---

## Pre-Converted Models & Serving Quick Start

All published pure-`SIOQ0001` packs follow the strict **`<Model>-SiOQ-<L0 | X.Ybpw>-<ISA>`** naming convention (`0` `.safetensors` files) and are served directly by the [`gilby/TensorFold` fork (`sioq` branch)](https://github.com/gilby/TensorFold/tree/sioq):

| Model Pack | Target Hardware | Precision Scheme (Container Internal) | On-Disk Size | Download |
|---|---|---|---:|---|
| **`Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x`** | NVIDIA DGX Spark GB10 / Blackwell `sm12x` (128 GiB) | Pre-packed `E2M3` dense/HC/`lm_head` + `NVFP4` MoE/MTP + `FP4-KV` (`7.6 bpw`) | `31.71 GiB` | [unigilby/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x](https://huggingface.co/unigilby/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x) |
| **`Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x`** | AMD Strix Halo `gfx1151` (128 GiB) | `Q8_g64` `lm_head`/HC/attn/MTP + `Q6_g64` GDN + MSE `Q4_g64` MoE (`7.3 bpw`) | `30.66 GiB` | [unigilby/Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x](https://huggingface.co/unigilby/Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x) |
| **`Flint-1.1-SiOQ-L0-sm12x`** | NVIDIA DGX Spark GB10 / Blackwell `sm12x` (128 GiB) | Lossless `L0` native `NVFP4` + `BF16` (`0` bits lost) | `21.30 GiB` | [unigilby/Flint-1.1-SiOQ-L0-sm12x](https://huggingface.co/unigilby/Flint-1.1-SiOQ-L0-sm12x) |
| **`Flint-DFlash2-SiOQ-5.2bpw-sm12x`** | NVIDIA DGX Spark GB10 / Blackwell `sm12x` (128 GiB) | Companion `NVFP4` + `INT8` drafter (`5.21 bpw`, paired via `drafter_target_sha256`) | `250.22 MiB` | [unigilby/Flint-DFlash2-SiOQ-5.2bpw-sm12x](https://huggingface.co/unigilby/Flint-DFlash2-SiOQ-5.2bpw-sm12x) |
| **`Flint-1.1-SiOQ-4.6bpw-gfx115x`** | AMD Strix Halo `gfx1151` (128 GiB) | Hadamard direct-to-INT8 `HINT4` MoE + `HINT8` dense/`lm_head` (`4.62 bpw`) | `21.41 GiB` | [unigilby/Flint-1.1-SiOQ-4.6bpw-gfx115x](https://huggingface.co/unigilby/Flint-1.1-SiOQ-4.6bpw-gfx115x) |
| **`Ergo-SiOQ-3.4bpw-nax`** | Apple M5 Ultra (512 GiB, Metal 4.1 NAX) | `non_moe.sioq` (`Q6`) + `63× SIOQ7DN1` + `63× TFP6` trellis (`3.43 bpw`) | `441.69 GiB` | [unigilby/Ergo-SiOQ-3.4bpw-nax](https://huggingface.co/unigilby/Ergo-SiOQ-3.4bpw-nax) |
| **`Inkling-2-Mini-SiOQ-5.5bpw-nax`** | Apple M5 Pro (64 GiB, Metal 4.1 NAX) | `Q6_g64` NAX trunk + lossless `NVFP4`/`MXFP8` MoE/Vision (`5.52 bpw`) | `16.97 GiB` | [unigilby/Inkling-2-Mini-SiOQ-5.5bpw-nax](https://huggingface.co/unigilby/Inkling-2-Mini-SiOQ-5.5bpw-nax) |
| **`Inkling-2-Small-SiOQ-5.2bpw-nax`** | Apple M5 Ultra (512 GiB, Metal 4.1 NAX) | `Q6_g64` trunk + lossless `NVFP4`/`MXFP8` MoE + co-packaged `dspark-q6.sioq`/`mtp.sioq` (`5.18 bpw`) | `358.42 GiB` | [unigilby/Inkling-2-Small-SiOQ-5.2bpw-nax](https://huggingface.co/unigilby/Inkling-2-Small-SiOQ-5.2bpw-nax) |
| **`GLM-5.3-Flash-SiOQ-4.5bpw-nax`** | Apple M5 Ultra (256 GiB, Metal 4.1 NAX) | BF16-streamed `HINT4` MoE + `HINT8` dense/`lm_head` + intact `INT8` `embed`/`kv_b_proj` (`4.51 bpw`) | `168.52 GiB` | [unigilby/GLM-5.3-Flash-SiOQ-4.5bpw-nax](https://huggingface.co/unigilby/GLM-5.3-Flash-SiOQ-4.5bpw-nax) |
| **`DeepSeek-V4.1-Flash-SiOQ-L0-nax`** | Apple M5/M3 Ultra (512 GiB) | Lossless release `MXFP4` + `FP8` (`0` bits lost, `282.1 GiB` wired) | `282.1 GiB` | [unigilby/DeepSeek-V4.1-Flash-SiOQ-L0-nax](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-SiOQ-L0-nax) |
| **`DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax`** | Apple M5/M3 Ultra (256 GiB) | Mixed 15% `MXFP4` / 25% 3b / 60% 2.5b (`2.86 bpw`, `210.1 GiB` wired) | `210.1 GiB` | [unigilby/DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax) |

```bash
# 1. Download a SiOQ pack from Hugging Face (choose L0-nax for 512 GiB or 2.9bpw-nax for 256 GiB)
hf download unigilby/DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax \
    --local-dir ./DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax

# 2. Clone and build the gilby/TensorFold fork (sioq branch)
git clone -b sioq https://github.com/gilby/TensorFold.git TensorFold-sioq
cd TensorFold-sioq && zig build dsv41-metal-serve -Doptimize=ReleaseFast

# 3. Serve (point TF_DSV41_ENGRAM_DIR at the upstream DeepSeek-V4.1-Flash Engram files)
TF_DSV41_ENGRAM_DIR=/path/to/DeepSeek-V4.1-Flash-engram \
    ./zig-out/bin/tensorfold-dsv41 serve \
    ../DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax \
    --host 127.0.0.1 --port 8080 --context 65536 --parallel 8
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

# Inspect residency, concurrency & SAGE bit-allocation planner across Apple M5, DGX Spark GB10, and Strix Halo SKUs
python3 tools/sioq_planner.py --all

# Evaluate HI8 / HI6 / HI4_ROW_U4 / HI4_G128_U4 vs Q6_g64 / Q4_g64 / NVFP4 offline codec quality gate
python3 tools/sioq_hi_eval.py --self-test

# Pack a canonical v0.9.1 container (quantize once: --recipe hi-i8 or mxfp; supports resumable --work-dir/--resume & --expert-tier POP25_*)
python3 tools/sioq_pack_model.py \
    --input /path/to/model_dir \
    --output /path/to/model_canonical_sioq \
    --abi canonical --recipe hi-i8 --work-dir /tmp/sioq_work --resume

# Distributed / multi-worker layer-sharded packing (bit-identical weights_sha256 to single-process pack)
python3 tools/sioq_pack_dist.py \
    --input /path/to/model_dir \
    --output /path/to/model_canonical_sioq \
    --work-dir /tmp/sioq_dist_work --local-workers 4 \
    --abi canonical --recipe hi-i8 --expert-tier POP25_250 --gpu

# Generate & fail-closed validate a .sioq-scales (SIOQSC01) Hessian-weighted FP16 scale-only calibration sidecar
python3 tools/sioq_heal_scales.py \
    --base /path/to/model_canonical_sioq \
    --ref /path/to/model_dir \
    --out /path/to/model_canonical_sioq/model.sioq-scales

# Losslessly repack canonical container to any silicon ABI (0-ULP, identical weights_sha256)
python3 tools/sioq_repack.py /path/to/model_canonical_sioq /path/to/model_nax_sioq --abi nax

# Export Family H canonical container to an offline static-graph NPU/ASIC bundle (fails closed on Family T)
python3 tools/sioq_export.py /path/to/model_canonical_sioq /path/to/export_tpu --target tpu-pallas

# Pack a histogram-guided mixed-tier MoE checkpoint
python3 tools/sioq_convert.py \
    --input /path/to/model_dir \
    --output /path/to/model_sioq \
    --mode dsv41-v6-mixed --profile P1_MIXED \
    --router-histogram /path/to/router_histogram.json --verify
```

## Credits & Acknowledgements

SiOQ is an independent, clean-room binary container specification and kernel/tooling stack that builds upon open research, industry numeric standards, and foundational systems algorithms:

### Serving Engine
- **[TensorFold](https://github.com/ashhart/TensorFold)** (`ashhart/TensorFold`): Upstream Zig/Metal/CUDA/ROCm inference engine forked at [`gilby/TensorFold` (`sioq` branch)](https://github.com/gilby/TensorFold/tree/sioq) for native SiOQ serving and cross-silicon verification.

### Quantization, Rotation & Trellis Research
- **QTIP & QuIP#** (Tseng et al., *QTIP: Quantization with Trellises and Incoherence Processing*; *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*): Theoretical foundation for 2-sided randomized Fast Walsh-Hadamard incoherence processing (`ROT_H128` / `ROT_HWIDE`), circular trellis coding, and Viterbi quantization.
- **Popcount-Binomial Direct-INT8 Trellis** (`@mmastrac` / `q7x`): Inspiration for SiOQ's zero-LUT `1 IMAD + 1 popcount` binomial direct-`INT8` trellis design (`SIOQ_CB_POP25`, `[-12..+12]`).
- **GPTQ / OBQ** (Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*): Block Cholesky / `LDL^T` Hessian error feedback used in SiOQ's router-weighted Hessian quantizer (`src/encoder/sioq_hessian.c`).
- **QuaRot & SpinQuant** (Ashkboos et al.; Liu et al.): End-to-end Hadamard activation/weight rotation and online post-RoPE FWHT KV-cache rotation (`SIOQ_ACT_I8_ROT`, `SIOQ_KV_FMT_FWHT128_FP4`).
- **QLoRA `NF4`** (Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*): 16-level NormalFloat4 quantile LUT (`SIOQ_NF4_LUT[16]`) used in `SIOQ_PLE_ENC_NF4_ROW` compact Host PLE tables.
- **MLX** (`ml-explore/mlx`): Affine group-64 `w = s * q + b` quantization convention reflected in `SIOQ_TIER_AFFINE_Q4_G64` and `SIOQ_TIER_AFFINE_Q6_G64`.

### Numeric & Hardware Standards
- **OCP Microscaling Formats (MX) Specification v1.0**: `FP8 E4M3FN`, `FP6 E2M3`, `MXFP4` (`E2M1`), and `UE8M0` shared block exponent formats.
- **NVIDIA `NVFP4`** (Blackwell `K=16` `E2M1` + `E4M3FN` block scale + `FP32` tensor scale) & **CUDA** (`sm_70`–`sm_121a`).
- **Apple Metal 4.1 NAX & Metal 3.2 SIMD** (cooperative tensors and `16 KiB` VM-aligned zero-copy `newBufferWithBytesNoCopy`).
- **AMD ROCm/HIP** (`gfx1151` RDNA 3.5 WMMA, `hipHostRegisterMapped`, and CDNA 3 `E4M3FNUZ` guard) & **Khronos Vulkan** (`VK_KHR_cooperative_matrix`).
- **Hugging Face `safetensors`**: Source checkpoint container ingested by SiOQ's conversion and packing tools.

### Compression, Caching & Core Primitives
- **tANS / Asymmetric Numeral Systems** (Jarek Duda): Row-framed 12-bit entropy coding used in `SIOQ_TIER_ENGRAM_TANS_FP8` (`src/core/sioq_tans.c`).
- **ARC (Adaptive Replacement Cache)** (Nimrod Megiddo & Dharmendra S. Modha): Disk quota eviction policy for `.sioq-kv` prefix caches (`src/core/sioq_kv_cache.c`, `zig/siokv_cache.zig`).
- **Suffix Automaton (SAM-Decoding)** (Blumer et al.): Linear-time `O(1)` amortized exact draft-token matching in `zig/sam_lookup.zig`.
- **Hashing & PRNG Primitives**: **SplitMix64** (Steele, Lea, & Flood) for deterministic Hadamard sign generation, **CRC32C** (Castagnoli) for container and cache integrity, **XXH3** (Yann Collet) for `.sioq-kv` token-prefix hashing, and **FIPS 180-4 SHA-256** for provenance-independent `weights_sha256` identity.

## License

The SiOQ format specification, reference C library, Zig modules, encoder, and GPU kernels are released under the [MIT License](LICENSE). Published model weight packs retain the upstream license of their base checkpoints (e.g., MIT for DeepSeek-V4.1-Flash and GLM-5.3-Flash, Apache-2.0 for Inkling-2 and Qwen4).
