# SiOQ — Silicon-Optimized Quantization Format for Large MoE & Dense Models

> [!NOTE]
> **Beta (Pre-1.0):** SiOQ is currently in beta. The binary container specification, header fields, tier definitions, and reference tooling are subject to change as we gather community and cross-hardware feedback prior to `1.0`.

**SiOQ** *(pronounced "sigh-ock" — **Si**licon-**O**ptimized **Q**uantization)* is an open, engine-independent binary weight container, mixed-tier quantization specification, and hardware-aligned tile architecture.

One shared container format produces lean, hardware-aligned weight packs for **each silicon generation**—starting with **Apple M5+ Metal 4.1 NAX (`nax`)** and **Apple M1–M4 Metal 3.2 SIMD (`msimd`)** today, with native generation-level tile ABIs designed for **NVIDIA Blackwell Workstation/Edge (`sm12x`: DGX Spark GB10, RTX Pro 6000, RTX 5090)**, **AMD RDNA 3.5 (`gfx115x`: Strix Halo)**, **NVIDIA Ampere (`sm8x`: A40, A100)**, and **NVIDIA Volta (`sm70`: V100)**.

- **Full Wire Format & Arithmetic Specification:** [SPEC.md](SPEC.md) *(wire magic `"SIOQ0001"`, `.sioq` shards)*
- **Hardware & Live Serving Receipts:** [BENCHMARKS.md](BENCHMARKS.md)
- **Serving Engine ([`gilby/TensorFold` fork](https://github.com/gilby/TensorFold/tree/sioq), `sioq` branch):** forked from `ashhart/TensorFold` with native SiOQ support
- **Pre-Converted Models on Hugging Face:**
  - `DeepSeek-V4.1-Flash` **Lossless (`L0`, 512 GiB class):** https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-SiOQ-L0-nax
  - `DeepSeek-V4.1-Flash` **Mixed-Tier (`2.9bpw`, 256 GiB class):** https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax

---

## Why SiOQ Exists (and Why We Made Each Design Choice)

Frontier Mixture-of-Experts (MoE) models (DeepSeek-V4.1-Flash, GLM-5.3-Flash) and large dense models (Qwen3.8) hit three structural walls when stored in generic formats:

### 1. Silicon-Aligned Tile Layouts — One ABI per Generation, Zero Runtime Repacking
- **Problem:** Generic containers pack weights for CPU or legacy CUDA access patterns. Serving them on Apple M5 NAX, Apple M3 SIMD, Blackwell `sm_12x`, or RDNA 3.5 WMMA wastes memory bandwidth or forces expensive load-time swizzling.
- **SiOQ's choice:** Keeps one shared 256-byte container header (`64 B` / page-aligned zero-copy `mmap`, per-shard `CRC32C`, immutable `weights_sha256` & `drafter_target_sha256`) and tags the payload layout by **silicon ISA generation** (`layout_abi`):
  - **`nax`** — Apple M5 Pro / Max / Ultra (Metal 4.1 NAX `8×8` / `16×128` tiles)
  - **`msimd`** — Apple M1–M4 (Metal 3.2 SIMD `vec16` / Wave-3 + FP16 trellis; also reads `nax` packs directly with zero repacking)
  - **`sm12x`** *(planned)* — NVIDIA DGX Spark (`GB10`, `sm_121`) & RTX Pro 6000 / 5090 (`sm_120`) warp-level `NVFP4`/`MXFP4`/`FP8` MMA
  - **`gfx115x`** *(planned)* — AMD Strix Halo (`gfx1151`, RDNA 3.5 Wave32 WMMA `16×16`)
  - **`sm8x`** *(planned)* — NVIDIA A40 (`sm_86`) & A100 (`sm_80`) Ampere `mma.sync` + Marlin tiles
  - **`sm70`** *(planned)* — NVIDIA V100 (`sm_70`) Volta FP16-only `hmma.884` tiles
- Within any generation, SKUs share **one tile layout**—only the chosen precision tier (`L0`, `2.9bpw`, `2.5bpw`, `4.0bpw`, `3.0bpw`) varies with available RAM capacity and memory bandwidth.

### 2. Lossless Preservation (`L0`) + Histogram-Guided Mixed-Tier MoE Banks (`2.9bpw`)
- **Problem:** Uniform sub-4-bit quantization degrades the hottest MoE experts just to save bytes on cold tail experts that rarely fire.
- **SiOQ's choice:** Two first-class operating modes inside one container:
  - **`SiOQ-L0` (Zero Weight Loss — 512 GiB class):** Preserves the release's exact `MXFP4` routed experts and `FP8`/`BF16` dense weights with **0 bits of weight loss**, evaluated in **BF16 (`A16`) activations**. On DeepSeek-V4.1-Flash (Apple M5 Ultra), `SiOQ-L0-nax` delivers **+24.1% higher concurrent decode (`148.44` vs `119.61 tok/s`)** and **2.74× faster 16K prefill (`4,147` vs `1,514 tok/s`)** than the unaccelerated release engine at 8.9 GiB less wired RAM (`282.1` vs `291.0 GiB`).
  - **`SiOQ-2.9bpw` (`SIOQ_TIER_MIXED_EXPERT_BANK` — 256 GiB class):** Uses a measured `[layers][experts]` router histogram (`Gini = 0.7518` on DeepSeek-V4.1-Flash) to pack **heterogeneous tiers inside a single MoE bank** via 32-byte per-expert descriptors:
    - **Top 15% hottest experts:** Untouched **lossless MXFP4** (`4.25 bpw`)
    - **Next 25% warm experts:** **`3.00 bpw`** FWHT-128 trellis
    - **Cold 60% tail experts:** **`2.50 bpw`** FWHT-128 trellis
    - **Result:** **`2.86 bpw` (~`2.9bpw`) storage** (`189 GiB` `.sioq` + `10 GiB` non-expert, `210.1 GiB` wired — fits comfortably on a 256 GiB Mac Studio with KV headroom), while the router sees **`3.54–3.83 bpw` effective active precision** — **`+4.87 dB` higher router-weighted SNR** than uniform 2.90 bpw EXL3 at the same byte budget, and **3× lower KL divergence** than uniform 3.0 bpw FITQ and TFQ5.

### 3. Direct-INT8 Trellis & Wide Sylvester FWHT
- Inspired by FITQ's INT8 tensor-core prefill insight, SiOQ includes direct-INT8 `SyAv` (`t2..t3`) and split-trellis (`t3p5..t6` up to `6.0 bpw`), `packedrow` lookup tables, and wide 2-sided Sylvester FWHT (`rot_in <= 4096`, `rot_out <= 128`). On Apple M5 Ultra, `3.0 bpw` `SyAv t3` reaches **`159.8 TOPS`** (`1.48×` faster than `108.3 TF` FP16 `ring128` trellis) with `0/6144` bit mismatches against reference.

### 4. Portable Across Apple Silicon Generations (Zero NAX Required on M1–M4)
- On Apple M3 Ultra (`applegpu_g15`, zero NAX), the exact same `SiOQ-L0-nax` pack runs through Metal 3.2 SIMD kernels (fused Wave-3 decode + FP16 trellis/FWHT-128) at **`83.83 tok/s` `sparkDash` 20-cell GM (`152.0 tok/s` structured `c=16`)** with full NVMe Engram active.

### 5. Lossless NVMe Engram & Exact Speculative Decoding Compatibility
- Keeps DeepSeek-V4.1's `~155 GiB` Engram embedding tables out of wired GPU RAM (loaded on-demand via NVMe `MADV_WILLNEED` + 16-thread reader pool).
- Works natively with built-in **DSpark** speculative decoding (`0`-diff exact verification against `"draft": false`) and external drafters (`AngelSlim/DS-V4.1-Flash-DFly2-B6` Apache-2.0, `DFlash2`).

---

## Head-to-Head Comparison: SiOQ vs. TFQ5, FITQ v1.0, EXL3, GGUF & MLX

### Live 5-Way Shootout — DeepSeek-V4.1-Flash on Apple M5 Ultra (512 GiB)
*Same serving engine, same 44 evaluation prompts, full 129,280-vocabulary KL divergence, DSpark drafting enabled, `--parallel 8 --context 65536`:*

| Checkpoint / Format | Weight Scheme | Wired GPU RAM | KL vs Release (mean / med) | KL vs `SiOQ-L0` (mean / med) | Top-1 vs Release (HC70 flips) | `sparkDash` 20-Cell GM (`c=1 / c=4 / c=16`) | Prefill `4K / 8K / 16K` (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Official Release (`orig`)** | Release FP8 + MXFP4 (`A8` act) | 291.0 GiB | `0.0000` / `0.0000` | — | `100.0%` (`0/42`) | `119.61` (`88.7 / 120.2 / 179.8`) | `1,228 / 1,410 / 1,514` |
| **`SiOQ-L0-nax`** | Lossless MXFP4 + FP8 (`A16` BF16 act)* | **282.1 GiB** | `0.0119` / `0.0007` | `0.0000` / `0.0000` | `97.7%` (`0/42`) | **`148.44`** (`97.1 / 157.5 / 213.5`) | **`3,052 / 3,732 / 4,147`** |
| **`SiOQ-2.9bpw-nax`** | Mixed 15% FP4 / 25% 3b / 60% 2.5b (`2.86 bpw`) | 210.1 GiB | **`0.0124`** / **`0.0010`** | **`0.0217`** / **`0.0012`** | `97.7%` (`0/42`) | **`103.05`** (`62.5 / 106.9 / 146.3`) | `1,584 / 1,798 / 1,919` |
| **`FITQ-t3` (`.fitq` v1.0)** | Uniform `3.00 bpw` trellis (`B=8`, INT8 prefill) | **206.8 GiB** | `0.0387` / `0.0038` | `0.0257` / `0.0044` | **`100.0%`** (`0/42`) | `76.57` (`47.0 / 75.0 / 126.2`) | **`1,900 / 2,260 / 2,480`** |
| **`TFQ5-3b` (`.tffp5` v5)** | Uniform `3.00 bpw` Weyl16 trellis (`B=32`) | 212.1 GiB | `0.0372` / `0.0048` | `0.0360` / `0.0061` | `97.7%` (`1/42`) | `68.65` (`55.1 / 82.8 / 54.2`) | `788 / 944 / 1,042` |

*\*Why `SiOQ-L0` has `0.0119` mean (`0.0007` median) KL against `orig` despite 0 bits of weight loss: the official `orig` baseline quantizes activations dynamically to FP8 (`A8`), whereas `SiOQ-L0` preserves full BF16 (`A16`) activations against the exact same dequantized weights — yielding `0/42` high-confidence flips and `0.0007` median KL.*

### Architectural Format Matrix

| Format | Target Hardware | Sub-4b Method | Per-Expert Mixed Tiers in One MoE Bank | Cross-Generation Silicon ABIs | Strengths & Tradeoffs |
|---|---|---|---|---|---|
| **SiOQ** | Apple Silicon (`nax`, `msimd`) + roadmap for `sm12x`, `gfx115x`, `sm8x`, `sm70` | FWHT-128 / wide FWHT + FP16 `ring128` + direct-INT8 `SyAv`/`Split` (`1.5–6.0 bpw`) | **Yes** (`SIOQ_TIER_MIXED_EXPERT_BANK`, router-histogram guided) | **Yes** (one 256 B header + `layout_abi`) | Lowest KL (`3×` lower than uniform 3b) and fastest decode (`+35%` vs FITQ, `+50%` vs TFQ5) at ~210 GiB; `L0` mode is zero-weight-loss and 2.74× faster prefill than release. |
| **TFQ5 (`.tffp5` v5)** | Apple Silicon (TensorFold native) | Weyl16 Gaussian trellis (`1.5–5.0 bpw`, `B=32`) | Per-rowblk rate; uniform per-expert on DSV4.1 | Apple Metal | Clean upstream TensorFold integration and strong M5 dense/Qwen performance; uniform 3.0 bpw on DSV4.1 trails `SiOQ-2.9bpw` by 3× KL and 50% decode speed. |
| **FITQ v1.0 (`.fitq`)** | Apple M5 NAX | Direct-INT8 `SyAv` / `Split` trellis (`B=8`) | Uniform per tensor | M5 NAX-centric | Fast INT8 NAX prefill (`2,480 tok/s` at 3.0 bpw — 29% faster than `SiOQ-2.9bpw`'s FP16 trellis, motivating SiOQ's direct-INT8 `SyAv` tier); slower decode (`76.57 tok/s`) and 3× higher KL vs release. |
| **EXL3** | NVIDIA CUDA / TensorFold CUDA | QTIP / Trellis (`2.0–8.0 bpw`, Hadamard) | Uniform per tensor | CUDA-first | Strong CUDA quality/speed, but uniform 2.90 bpw allocates equal bits to hot and cold MoE experts (`16.43 dB` router-weighted SNR vs SiOQ 3-tier's `21.31 dB` — **`-4.87 dB`** at equal bytes). |
| **GGUF (`llama.cpp`)** | Cross-platform CPU / GPU | K-quants / I-quants (`Q4_K_M`, `IQ3_XXS`) | Static per-tensor type | Generic SIMD / Metal / CUDA | Ubiquitous portability, but block layouts aren't aligned to native M5 NAX / Blackwell / WMMA tiles and lack histogram-guided per-expert mixed banks. |
| **MLX Affine (`Q4`/`Q8`)** | Apple Silicon (MLX) | Group-affine uniform (`g=64`/`128`) | Uniform per tensor | Apple Metal (MLX) | Simple and fast at 4-bit/8-bit, but degrades sharply below 3.5 bpw compared to FWHT trellis + mixed-tier MoE banks. |

---

## Additional Verified Models & Hardware

- **DeepSeek-V4.1-Flash (`SiOQ-L0-nax`) on Apple M3 Ultra (512 GiB, Metal 3.2 SIMD, zero NAX):** `281.7 GiB` wired, **`83.83 tok/s`** `sparkDash` 20-cell GM (`c=1: 60.24`, `c=4: 86.10`, `c=8: 93.38`, `c=16: 111.51`, structured `c=16: 152.0 tok/s`), `379.5 / 462.2 / 515.1 tok/s` streaming prefill with full NVMe Engram active.
- **DeepSeek-V4.1-Flash (`SiOQ-L0-nax`) on Apple M5 Ultra (512 GiB, merged engine):** Cold 8,192-token prefill **`2.250 s`** (`~3,640 tok/s`), `conc c=8` steady **`173.1 tok/s`**, `c=64` structured **`814.7 tok/s`**.
- **GLM-5.3-Flash (`SiOQ-4b8b-nax`, `180 GiB` on disk):** Perplexity **`2.9025` vs `2.9019` BF16 reference (`ΔPPL = +0.0006`, `ΔNLL = +0.00022` over 16,778 tokens)** across code, math, prose, and tool-JSON.

---

## Naming Convention (`<Model>-SiOQ-<Tier>-<ISA>`)

- **Precision `<Tier>`:** `L0` (lossless release weights), `2.9bpw` / `2.5bpw` (histogram-guided mixed-tier MoE), `4.0bpw` / `3.0bpw` (uniform trellis), `4b8b` (mixed 4b/8b).
- **Hardware `<ISA>`:** `nax` (Apple M5+), `msimd` (Apple M1–M4), `sm12x` (DGX Spark / RTX Pro 6000 / RTX 50), `gfx115x` (AMD Strix Halo), `sm8x` (A40 / A100), `sm70` (V100), `sm100` (B200).

---

## Pre-Converted Models & Serving Quick Start

Ready-to-run Apple Silicon packs (`nax` for M5+, also natively supported on M1–M4 via Metal 3.2 SIMD) are published on Hugging Face and served directly by the [`gilby/TensorFold` fork (`sioq` branch)](https://github.com/gilby/TensorFold/tree/sioq):

| Model Pack | Target Memory | Precision Scheme | Wired GPU RAM | Download |
|---|---:|---|---:|---|
| **`DeepSeek-V4.1-Flash-SiOQ-L0-nax`** | 512 GiB | Lossless release MXFP4 + FP8 (`0` bits lost) | `282.1 GiB` | [unigilby/DeepSeek-V4.1-Flash-SiOQ-L0-nax](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-SiOQ-L0-nax) |
| **`DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax`** | 256 GiB | Mixed 15% MXFP4 / 25% 3b / 60% 2.5b (`2.86 bpw`) | `210.1 GiB` | [unigilby/DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax) |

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

## Building & Running the Reference Library & Planner

```bash
# Build reference library, C tests & run full C + Python test suite
make all && make test

# Inspect residency & concurrency planner across target SKUs
python3 tools/sioq_planner.py --all

# Generate DeepSeek-V4.1-Flash 256 GiB 2.9bpw 3-tier mixed plan
python3 tools/sioq_planner.py \
    --model DeepSeek-V4.1-Flash --sku M5_ULTRA_256 --profile mixed_3tier --json

# Pack a checkpoint
python3 tools/sioq_convert.py \
    --input /path/to/model_dir \
    --output /path/to/model_sioq \
    --mode dsv41-mixed --profile P1_MIXED \
    --router-histogram results/dsv41/router_histogram_1m.json \
    --trellis-backend tfq5 --pair-major --subnormal-4096-fold --verify
```

## License

The SiOQ format specification, reference C library, encoder, and GPU kernels are released under the [MIT License](LICENSE). Published model weight packs retain the upstream license of their base checkpoints (e.g., MIT for DeepSeek-V4.1-Flash and GLM-5.3-Flash).
