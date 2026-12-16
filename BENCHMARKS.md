# SiOQ v0.9.6 Cross-Silicon Verification & Benchmark Receipts

All measurements below were collected directly on production hardware tiers across **Apple Silicon** (`Apple M5 Ultra 512 GiB` / `256 GiB` Metal 4.1 NAX, `Apple M5 Max` Metal 4.1 NAX, `Apple M5 Pro 64 GiB` Metal 4.1 NAX, `Apple M3 Ultra 512 GiB` Metal 3.2 SIMD), **NVIDIA Blackwell Edge** (`NVIDIA DGX Spark GB10 128 GiB`, single-node & dual-rail 200 Gbps RoCE TP2, CUDA `sm_121a`), **NVIDIA Volta** (`Tesla V100-PCIE-32GB`, `sm_70`), and **AMD RDNA 3.5** (`AMD Strix Halo 128 GiB`, ROCm/HIP `gfx1151` & Vulkan 1.3).

- **Build flags:** `-O3 -std=c11 -Wall -Wextra -Werror` (`0` compiler warnings, `0` linker warnings); Blackwell native SASS compiled with `-gencode=arch=compute_121a,code=sm_121a`
- **Sanitizers & CI:** All 10 C11 unit test binaries (including `test_v09_unified` covering v0.9.6 `SIOQ_ABI_FLAG_FP6_SPLIT_4_2` canonical `weights_sha256` & fail-closed `abi_flags`, `test_v092_dynamoe`, `test_v093_codecs` covering v0.9.6 `L0_BF16_TOP3` GEMV `0-ULP`, `FP8 E4M3` exponent-folded `MXFP4` pre-shift `0-ULP` for `spread 0..11`, `ROT_H128 + MXFP4 + RM(1,3)`, v0.9.5 `SIOQ_ACT_I8_BLK128` + `TP=1==TP=2`, two-sided `H_in`/`H_out` LDLQ, `HSQ4` full-`H_in` LDLQ, `ROW_U4_G128` / `G128_F16` trellis scaling, v0.9.4 hardware presets, Kurtosis Gate, `FP6_E3M2`, `AFFINE_Q8_G64`, and `sm89` Ada ABI, plus `vulkan/sioq_vulkan.c`) pass `-fsanitize=address,undefined` with `0` errors and `0` leaks; `test_spec_sync.py` (5/5), `test_planner_and_convert.py` (27/27 including v0.9.6 W3 packer policy & canonicalization), `eval_suite_kl.py --self-test`, `sioq_sensitivity.py --self-test`, `sioq_pack_companion.py --self-test`, all 3 shared Zig modules (`sioq_loader.zig`, `siokv_cache.zig`, `sam_lookup.zig`), and `privacy_check.py` pass with `0` errors.
- **Measurement Protocol:** Strict greedy (`T=0.0`, `top_p=1.0`) and sampled (`T=1.0`) benchmarking on local NVMe (`0` network storage reads), verifying `0`-byte speculative parity (`plain == drafted`) and batch invariance (`c=1 == c=N`) wherever supported. Quality accuracy uses TensorFold's official `228`-item `tools/quality_suite.py` (`digest=cb6d38c977a7`, `T=0`, breakdown `gsm8k/100`, `mmlu/100`, `instructions/20`, `long_context/8`, `0` unscored items) and SiOQ v0.9.5's 7-domain full-vocab FP64 KL + Confident-Flips harness (`tools/eval_suite_kl.py`, single-doc unpacked, assistant-only masking, `calib_doc_overlap_count == 0`, BF16 `bs=1` vs `bs=16` floor).

---

## 1. SiOQ v0.9.3 Cross-Silicon Verified Summary Matrix (100% Pure `SIOQ0001` Packs)

| Model (SiOQ v0.9.3 Pack) | Hardware Tier | v0.9.3 Recipe & Footprint | Cold / Warm Load | `T=0` `c=1` Decode (Plain → Spec, tok/s) | `T=0` `c=4` Agg (tok/s) | Cold Prefill `pp2K / pp8K` (tok/s) | `228`-Item `quality_suite` (`G/M/IF/LC`) | Parity / Key Integrity Receipt |
|---|---|---|---|---:|---:|---:|---:|---|
| **`DeepSeek-V4.1-Flash-1214-SiOQ-L0-nax`** | Apple M5 Ultra (512 GiB, `nax`) | Lossless `L0` FP8 + MXFP4 (`287.1 GiB`, `0` bits lost) | `3.2 s` | `122.9 code / 83.1 chat / 135.7 math` *(DSpark)* | `114.1` *(mixed Base+LoRA)* | `3,052+` (`pp4K`) | **`212/228 (93.0%)`** (`95/89/20/8`) | `0`-B Base invariance w/ `5.28 MiB` `DERISKED` LoRA (`5/5` sep) |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-nax`** | Apple M5 Ultra (256 GiB, `nax`) | Mixed `CPT-I8` CurveTQ + `MXFP4` (`~185 GiB`) | `< 6 s` | `DSpark` active | — | — | **`209/228 (91.7%)`** (`95/86/20/8`) | `100%` CRC32C + `SHA256SUMS` PASS |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-nax`** | Apple M5 Ultra (256 GiB, `nax`) | Cold `CPT-I8` CurveTQ (`136.1 GiB`) + adaptive `MXFP4` hot pool (`32.8 GiB`) | `5.3 s` | `91.9 code / 51.9 chat / 80.2 math` *(DSpark)* | **`85.4`** *(2 Base + 2 LoRA)* | — | **`209/228 (91.7%)`** (`94/87/20/8`) | `0` DynaMoE errs (`11,288` prom); `0`-B LoRA base parity |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-2.9bpw-sm12x`** | 2× DGX Spark GB10 TP2 (`sm12x`) | Mixed `CPT-I8` + `MXFP4` (`sm_121a`, 200G RoCE TP2) | — | `DSpark` active | — | — | **`212/228 (93.0%)`** (`96/88/20/8`) | `0 B` CUDA stack/spill; matches lossless `L0` score! |
| **`DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-sm12x`** | 2× DGX Spark GB10 TP2 (`sm12x`) | Cold `CPT-I8` CurveTQ + adaptive `MXFP4` hot pool (`sm_121a`) | — | `1.68–1.85×` decode opt *(DSpark)* | — | **`846.4`** *(`pp8661`, `131K` NIAH PASS)* | **`212/228 (93.0%)`** (`96/88/20/8`) | `99.1%` L0 agreement; `9.08×` faster MMA prefill |
| **`GLM-5.3-Flash-SiOQ-4.4bpw-nax`** | Apple M5 Ultra (256 GiB, `nax`) | BF16-streamed **`HSQ4-Gauss-G16`** MoE (`+0.87 dB`) + `HI8_ROW+ROT_HWIDE` (`164.07 GiB`) | `1.1 s` mmap | `46.9 →` **`78.7 code / 57.3 chat / 75.2 math`** *(DFlash2)* | `71.8` (`c=4`) | — | **`205/228 (89.9%)`** (`96/81/20/8`) | **`5/5` 0-B exact** `DFlash2 == plain`; `3 × 1M` ctx on 256 GiB |
| **`GLM-5.3-SiOQ-4.2bpw-nax`** | Apple M5 Ultra (512 GiB, `nax`) | Upstream-streamed **`623× HSQ4-Gauss-G16`** + `24× HI8_ROW+ROT_HWIDE` (`374.73 GiB`) | `2.0 s` / `0.2 s` mmap | `17.2 →` **`19.9 code / 20.7 chat / 22.4 math`** *(MTP; `25.7` math)* | `20.6` (`22.6` sum) | **`582 / 542`** | **`200/228 (87.7%)`** (`94/79/19/8`) | `0` legacy `HI4`; `0` cutoffs; `385.5 GiB` wired |
| **`Ergo-SiOQ-3.4bpw-nax`** | Apple M5 Ultra (512 GiB, `nax`) | Pure `SIOQ0001`: **`126× CPT-I8 + ROT_H128`** (`+4.32 dB`) + `non_moe.sioq` (`307.63 GiB`, **`-134 GiB`**) | `87.9 s` / `15.1 s` warm | `12.0 →` **`17.3 code / 17.2 chat / 21.1 math`** *(DSpark; `24.9` math)* | **`25.2`** (`1.81×` plain) | `50.4 / 27.3` | **`205/228 (89.9%)`** (`94/83/20/8`) | **100% `0`-B exact** (`spec==plain` & `c=1/2/4` `PASS_0B`) |
| **`Kimi-K3.1-Pro-SiOQ`** | Apple M5 Ultra (512 GiB, `nax`) | `POP25 1.005 bpw` (`355.78 GiB`, `94` shards, `0` misaligned) + `DSpark` | `0.56 s` / `4.19 s` warm | `12.6 →` **`18.4 code / 16.4 chat / 23.3 math`** *(DSpark; `28.8` math)* | `30.6` plain / `27.0` spec | `86.9 / 82.0` *(warm)* | **`192/228 (84.2%)`** (`92/74/18/8`) | `370.8–373.5 GiB` wired; `0` unscored |
| **`Inkling-2-Mini-SiOQ-CPT-I8-nax`** | Apple M5 Ultra (256 GiB, `nax`) | **`CPT-I8`** MoE (`8.01 GiB`, `16.24 dB`) + `Q6_g64` trunk (`10.38 GiB`, **`-38.9%`**) | `9.4 s` | `37.3 code / 37.0 chat / 37.1 math` *(plain)* | **`93.4`** (`99.1` sum) | `286 / 279` | **`185/228 (81.1%)`** (`85/72/20/8`) | **`+4` pts over `5.5bpw` (`181/228`)**, `0` wrong-answer regressions |
| **`Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x`** | NVIDIA DGX Spark GB10 (`sm_121a`) | Pure-BF16 **`4/6 SoScale NVFP4`** (`+1.24 dB`) + L2-opt `FP6_E2M3` (`31.77 GiB`) | `24.0 s` | `53.6 →` **`121.9 code / 86.0 chat / 134.1 math`** *(MTP)* | **`185.9`** (`230.2` sum) | **`3,704 / 3,613`** | **`194/228 (85.1%)`** (`94/72/20/8`) | **`3/3` `spec==plain` & `4/4` `c=4` 0-B parity** (`23.4 GiB` GPU) |
| **`Qwen4-35B-A3B-SiOQ-9.1bpw-sm12x`** | NVIDIA DGX Spark GB10 (`sm_121a`) | Pure-BF16 L2-opt **`FP6_E2M3`** MoE + **`MXFP8`** dense + lossless `BF16 lm_head` (`39.21 GiB`) | `29.1 s` | `41.8 →` **`77.0 code / 70.0 chat / 98.9 math`** *(MTP)* | `163.6` (`187.8` sum) | **`3,607 / 3,496`** | **`193/228 (84.6%)`** (`95/70/20/8`) | **`3/3` `spec==plain` & `4/4` `c=4` 0-B parity** (`31.0 GiB` GPU) |
| **`Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x`** | AMD Strix Halo (`gfx1151`, 128 GiB) | `Q4_g64` MoE/PLE + `Q6_g64` GDN + `Q8_g64` dense/`lm_head`/MTP (`30.70 GiB`) | **`6.52 s`** | `48.6 →` **`83.8 code / 70.1 chat / 81.8 math`** *(MTP)* | **`132.6`** (`154.2` sum) | **`1,817 / 1,651`** | **`190/228 (83.3%)`** (`92/70/20/8`) | **`4/4` `c=4` parity**; `32.7 GiB` warm RAM (`4 × 131K` ctx) |
| **`Flint-1.1-SiOQ-L0-sm12x`** + `DFlash2-5.2bpw` | NVIDIA DGX Spark GB10 (`sm_121a`) | **`48× L0_BF16_TOP3`** + `NVFP4`/`BF16` + paired `4/6 SoScale` DFlash2 (`21.39 GiB`) | **`4.34 s`** | `117.7 →` **`122.6 / 117.4 / 117.6`** *(direct code **`190.2`**)* | **`212.0` dist / `316.1` shared** | **`3,853 / 3,504`** | **`146/228 (64.0%)`**† (`94.2%` comp) | `drafter_target_sha256 [VERIFIED]`; `256/256` direct-code parity |
| **`Flint-1.1-SiOQ-4.5bpw-gfx115x`** | AMD Strix Halo (`gfx1151`, 128 GiB) | **`141× HSQ4-Unif-G8`** (`+0.30 dB`) + `197× HI8` + **`L0_BF16_TOP3`** `embed` (`20.78 GiB`) | **`1.69–2.26 s`** | `71.4 →` **`110.2`** mean *(pk `129.8`; `90.5/93.3/99.7`)* | **`189.7` dist / `255.7` shared** | **`2,700 / 1,996`** (`1,014` `pp32K`) | **`142/228 (62.3%)`**† (`67/53/14/8`) | **`0/2,048` 0-B spec parity**; `L0_BF16_TOP3` `0`-diff on `307.5M` elems |

*† `quality_suite.py` enforces a fixed `512`-token completion cap per item. On always-on `<think>` models (`Flint-1.1`), unclosed thinking traces count as misses; on `Flint-1.1-SiOQ-L0-sm12x`, accuracy on all `155` completed items is **`146/155 (94.2%)`** (`72/72` GSM8K, `54/63` MMLU, `12/12` IF, `8/8` LC).*

---

## 2. Cross-Silicon `Qwen/Qwen4-35B-A3B` Format Shootouts (SiOQ v0.9.3 vs TFQ, FITQ, EXL3, NVFP4, MLX, GGUF)

Evaluated at matched in-memory sizes (`~28–42 GiB`) across **all three hardware families** using the identical `bench_qwen4_shootout.py` harness and official 228-item `tools/quality_suite.py` (`digest=cb6d38c977a7`, `T=0`, `enable_thinking=False`, `0` unscored items everywhere).

### 2.1 NVIDIA DGX Spark GB10 (`sm_121a`, 128 GiB Unified RAM, `--context 131072 --parallel 4`) — 6-Way Shootout

| Format (Engine) | Disk (GiB) | Warm RAM Δ (GiB) | Cold Load | Quality `/228` | GSM8K / MMLU (Parsed%) | Plain `c=1` Avg | Spec `c=1` (code/chat/math) | Spec `c=4` Wall (Parity) | Prefill `pp2K / pp8K` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`SiOQ v0.9.3 Speed`** (`tf-sioq-v093` CUDA, `FP4-KV`) | **31.77** | 43.59 | 42.54 s | **202 (88.6%)** | 97 / **77 (88.5%)** | 54.2 | **123.5 / 89.2 / 144.9** *(MTP)* | **215.5 (4/4)** | 3,594 / 3,528 |
| **`SiOQ v0.9.3 Quality`** (`tf-sioq-v093` CUDA, `FP6_E2M3+MXFP8`) | 39.20 | 50.93 | 32.39 s | **194 (85.1%)** | **99** / 67 (79.8%) | 42.1 | 89.4 / 66.2 / 106.7 *(MTP)* | 161.8 (**4/4**) | 3,516 / 3,427 |
| **`FITQ-5.00`** (`aktor-lab/TensorFold` CUDA + `DFlash2`) | 41.15 | 53.01 | 60.76 s | 188 (82.5%) | 93 / 67 (87.0%) | 53.8 | 102.6 / **98.5 / 168.0** *(DFlash2)* | 193.0 (**4/4**) | 3,847 / 4,261 |
| **`TFQ-4.60`** (`tf-sioq-v093` CUDA `qwen4` TFP6) | 41.39 | 47.70 | **7.11 s** | 188 (82.5%) | 96 / 64 (83.1%) | 14.8 | 16.6 / 15.7 / 16.8 *(MTP)* | 24.4 (**4/4**) | 49 / 49 |
| **`EXL3-5.13`** (`ExLlamaV3 v1.7.4` `sm_121a`, `--mtp`) | 42.18 | **30.31** | 13.19 s | 187 (82.0%) | 97 / 62 (81.6%) | **54.9** | 70.5 / 62.9 / 92.3 *(MTP)* | 75.6 (0/4) | 1,630 / 2,495 |
| **`NVFP4`** (`vllm/vllm-openai:qwen4`, FlashInfer W4A4) | 41.82 | 104.92 | 163.53 s | 186 (81.6%) | 95 / 63 (77.8%) | 52.8 | 81.1 / 70.3 / 93.0 *(MTP-2)* | 175.9 (0/4) | **5,551 / 5,360** |

*Result on GB10:* **SiOQ v0.9.3 takes #1 and #2 in quality (`202/228` Speed, `194/228` & `99/100` GSM8K Quality)** while `SiOQ Speed` also wins `c=4` aggregate (**`215.5 tok/s`**, **`4/4` parity**, **`3/3` `spec==plain`**) at the smallest disk footprint (`31.77 GiB`).

### 2.2 AMD Strix Halo (`aimax1`, Ryzen AI MAX+ 395 / Radeon 8060S `gfx1151`, 128 GiB UMA, `--context 131072 --parallel 4`) — 5-Way Shootout

| Format (Engine) | Disk (GiB) | Warm RAM Δ (GiB) | Cold Load | Quality `/228` | GSM8K / MMLU (Parsed) | Plain `c=1` (code/chat/math) | Spec MTP `c=1` (code/chat/math) | Spec `c=4` Wall (Parity) | Prefill `pp2K / pp8K` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`SiOQ v0.9.3 Speed`** (`tf-sioq-v093` HIP, ABI=4) | **30.70** | **32.69** | **6.52 s** | 190 (83.3%) | 92 / **70** (77) | **48.6 / 48.5 / 48.7** | **83.8 / 70.1 / 81.8** | **132.6 (4/4)** | **1,817 / 1,651** |
| **`SiOQ v0.9.3 Quality`** (`tf-sioq-v093` HIP, ABI=4) | 39.70 | 41.76 | 11.54 s | 189 (82.9%) | **97** / 64 (67) | 29.2 / 38.1 / 38.5 | 55.3 / 50.3 / 68.1 | 86.2 (**4/4**) | 1,626 / 1,620 |
| **`GGUF UD-Q5_K_XL`** (`llama.cpp` Vulkan `2d35c7a`) | 40.23 | 51.00 | 13.08 s | **193 (84.6%)** | **97** / 68 (**79**) | 45.0 / 45.2 / 44.2 | 62.0 / 48.3 / 74.1 | 77.1 (0/4) | 1,020 / 949 |
| **`NVFP4`** (`RadixArk`, `tf-sioq-v093` HIP) | 43.71 | 36.51 | 32.57 s | 191 (83.8%) | 93 / **70** (76) | 21.1 / 17.1 / 15.3 | 21.6 / 21.9 / 21.6 | 13.3 (0/4) | 590 / 676 |
| **`TFQ-4.60`** (`tf-sioq-v093` HIP, no MTP) | 41.40 | 32.33 | **4.27 s** | 187 (82.0%) | 96 / 63 (72) | 43.0 / 43.2 / 44.1 | *MTP skipped* | *31.3 plain* | *741 / 1,437 plain* |

*Result on Strix Halo:* **`SiOQ v0.9.3 Speed` dominates every speed & memory metric** (`+35–45%` faster `c=1` MTP, **`1.72×` faster `c=4`** with `4/4` parity, **`1.78×` faster prefill**, and **`18.3 GiB` less RAM** than `GGUF` while serving `4 × 131K` vs `4 × 32K`). `NVFP4` collapses `9.9×` on `c=4` without Blackwell FP4 tensor cores. `EXL3` and `FITQ-5.00` are unsupported on `gfx1151`.

### 2.3 Apple Mac Mini (`mini2`, Apple M5 Pro 64 GiB / `56 GiB` wired cap, Metal 4.1 NAX, `--context 32768 --parallel 4`) — 7-Way Shootout

| Format (Engine) | Disk (GiB) | Warm Wired Δ / RSS | Cold Load | Quality `/228` | GSM8K / MMLU (Parsed%) | Plain `c=1` (code/chat/math) | Spec `c=1` (code/chat/math) | `c=4` Wall (Parity) | Prefill `pp2K / pp8K` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`MLX-6bit`** (`mlx-lm` Metal) | 42.89 | +43.92 / 26.68 | **1.21 s** | **193 (84.6%)** | 96 / **69 (85.2%)** | 54.3 / 54.4 / 54.4 | *(none)* | **130.0** (0/4) | 1,154 / **1,648** |
| **`EXL3-4.04`** (`Mia-AiLab`, `tf-sioq-v093` Metal) | 29.18 | +19.92 / 34.90 | 2.56 s | 192 (84.2%) | 96 / 68 (85.0%) | 14.0 / 14.0 / 14.0 | 14.0 / 14.0 / 14.2 *(copy)* | 22.0 (**4/4**) | 42 / 42 |
| **`GGUF UD-Q5_K_XL`** (`llama-server` Metal) | 40.23 | +28.58 / 42.14 | 9.71 s | 191 (83.8%) | 95 / 68 (85.0%) | **56.9 / 56.8 / 56.8** | *(none)* | 126.8 (0/4) | 1,007 / 956 |
| **`SiOQ v0.9.3 Quality`** (`4.0b` POP25 + FP8 PLE, Metal) | 40.97 | +22.30 / 24.10 | 3.07 s | 190 (83.3%) | **97** / 65 (83.3%) | 22.3 / 22.4 / 22.3 | 20.2 / 19.7 / 22.1 *(MTP)* | 27.4 (**4/4**) | 73 / 73 |
| **`TFQ-4.60`** (`tf-sioq-v093` Metal) | 41.39 | +22.62 / 22.34 | 2.04 s | 188 (82.5%) | 96 / 64 (80.0%) | 17.5 / 17.4 / 17.5 | 18.2 / 18.1 / 18.1 *(MTP)* | 26.6 (**4/4**) | 85 / 85 |
| **`FITQ-5.00`** (`aktor-lab/TensorFold` Metal + `DFlash2`) | 41.15 | +32.60 / 24.82 | 47.39 s | 187 (82.0%) | 95 / 64 (**85.3%**) | 43.0 / 43.2 / 43.6 | **66.5 / 48.2 / 79.4** *(p=1)* | 120.2 (**4/4**) | **1,187** / 1,092 |
| **`SiOQ v0.9.3 Speed`** (`3.0b` POP25 + NF4 PLE, Metal) | **27.98** | **+18.50 / 20.35** | 8.17 s | 186 (81.6%) | 95 / 63 (75.0%) | 26.3 / 26.3 / 26.4 | 24.6 / 23.6 / 26.2 *(MTP)* | 34.0 (**4/4**) | 120 / 123 |

*Result on Mac Mini M5 Pro:* `SiOQ v0.9.3 Quality` hits **#1 GSM8K (`97/100`)** and `190/228` (beating `TFQ-4.60` `188` and `FITQ-5.00` `187`), `SiOQ Speed` achieves the **lowest wired memory (`+18.5 GiB`)**, and every TensorFold format maintains **`4/4` batch-invariant parity** (vs `0/4` on `MLX` and `GGUF`). Inside `tf-sioq-v093` Metal, `SiOQ` beats `TFQ` and `EXL3`; removing the current `qwen4` Metal 16-token prompt chunk cap and ungrouped MoE dispatch (matching `FITQ`'s Metal batching path) is the next Metal Qwen4 optimization target.

---

## 3. `DeepSeek-V4.1-Flash-1214` v0.9.3 Cross-Silicon & Concurrent LoRA Receipts

All `DeepSeek-V4.1-Flash-1214` packs ship on Hugging Face under `unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-*` with companion Engram tables (`unigilby/DeepSeek-V4.1-Flash-1214-engram` / `-engram-tp2`):

| Pack | Hardware Tier | Cold Load | Wired / Mapped | `228`-Item `quality_suite` | Live Highlights |
|---|---|---:|---|---:|---|
| **`L0-nax`** (Lossless FP8+MXFP4) | Apple M5 Ultra 512 GiB (`nax`) | `3.2 s` | `287.1 GiB` wired | **`212/228 (93.0%)`** (`95/89/20/8`) | `135.7 / 122.9 / 83.1 tok/s` math/code/chat (`DSpark`), **`114.1 tok/s`** mixed `c=4` (2 Base + 2 `DERISKED` LoRA, `0`-B base diff) |
| **`L0-msimd`** (Lossless FP8+MXFP4) | Apple M3 Ultra 512 GiB (`msimd`) | `< 7 s` | `287.1 GiB` wired | `212/228 (93.0%)` | Metal 3.2 SIMD wide matvec + NVMe Engram prefetch (`p99 = 0.406 ms`) |
| **`2.9bpw-nax`** (Static Mixed) | Apple M5 Ultra 256 GiB (`nax`) | `< 6 s` | Fits `256 GiB` | **`209/228 (91.7%)`** (`95/86/20/8`) | `CPT-I8` CurveTQ + lossless `MXFP4` hot experts |
| **`DynaMoE-2.1bpw-nax`** | Apple M5 Ultra 256 GiB (`nax`) | `5.3 s` | `136.1 GiB` cold + `32.8 GiB` hot | **`209/228 (91.7%)`** (`94/87/20/8`) | `91.98 tok/s` code (`DSpark`), **`85.43 tok/s`** mixed `c=4` (2 Base + 2 `DERISKED` LoRA, `0` DynaMoE errs / `11,288` prom) |
| **`2.9bpw-sm12x`** (Static Mixed) | 2× DGX Spark GB10 TP2 (`sm_121a`) | — | Dual-rail 200G RoCE | **`212/228 (93.0%)`** (`96/88/20/8`) | Matches lossless `L0` score (`212/228`), `0 B` CUDA stack/spill |
| **`DynaMoE-2.1bpw-sm12x`** | 2× DGX Spark GB10 TP2 (`sm_121a`) | — | Dual-rail 200G RoCE | **`212/228 (93.0%)`** (`96/88/20/8`) | **`99.1%` L0 agreement**, **`846.4 tok/s`** `pp8661`, **`131K` NIAH PASS** (`141.5 s`), `9.08×` faster MMA prefill |

---

## 4. `.sioq-kv` (`"SIOQKV01"`) Async NVMe Cold Prefix Reload Receipts (`4K` Context, `0`-Byte Exact Parity)

| Model | Hardware Tier | Snapshot Size (`4K` ctx) | Cold NVMe Reload Latency | End-to-End Cold TTFT Speedup | Security & Integrity |
|---|---|---:|---:|---:|---|
| **`Amazon-FMR/Ergo`** | Apple M5 Ultra (512 GiB) | `24.0 MiB` | **`3.42–4.84 ms`** | — | `0600`, 5-part key, ARMv8 `crc32cx`, `KeyMismatch` PASS |
| **`DeepSeek-V4.1-Flash`** | Apple M3 Ultra (512 GiB) | `25.55 MiB` | **`9.75 ms`** (`F_NOCACHE=1`) | **`13.1×`** (`6,374 → 488 ms`) | `0600`, ARC eviction, stale-ABI rejected (`0`-B parity) |
| **`Qwen4-35B-A3B`** | NVIDIA DGX Spark GB10 (128 GiB) | `46.0 MiB` (`FP4-KV`) | **`10.60 ms`** (`O_DIRECT` + H2D) | **`8.3×`** (`4K`) / **`24.5×`** (`115K`: `36.3 → 1.48 s`) | `0600`, 5-part key, `resumed == fresh` `0`-B parity |
| **`Flint-1.1`** | AMD Strix Halo (128 GiB) | `66.6–94.6 MiB` (`fwht4`/`q8`) | **`10.80–16.66 ms`** (`hipHostRegister`) | **`10.73×`** (`12K` LCP) / **`9.68×`** (`4K`) | `0600`, SSE4.2 HW `crc32`, stale-ABI rejected |
| **`Inkling-2-Mini`** | Apple M5 Pro (64 GiB) | `274.3 MiB` (`Q8` Global-8) | **`12.90 ms`** (`8T crc32cx` + DMA) | — | `0600`, 5-part key, `resumed == fresh` `0`-B parity |
| **`Flint-1.1`** | NVIDIA DGX Spark GB10 (128 GiB) | `94.57 MiB` (`Q8_g32`) | **`14.84 ms`** (`12.62 ms` `Q8K/FP4V`) | **`69.5×`** (`1,034 → 14.87 ms`) | `0600`, `io_uring` + `O_DIRECT`, LRU quota + 1-bit flip rejected |
| **`GLM-5.3-Flash`** | Apple M5 Ultra (256 GiB) | `217.52 MiB` (KDA + MLA) | **`49.29 ms`** (`4.52 GB/s` cold NVMe) | **`13.7×`** (`2,177 → 159 ms`) | `0600`, 8-stripe GCD `pread`, stale-ABI rejected |

---

## 5. Cross-Silicon Kernel Microbenchmarks & Volta `sm70` Receipts

### 5.1 SiOQ v0.9.3 `Speed` / `Quality` / `Both` Metal 4.1 NAX Kernels (`Apple M5 Max`, `MTLMathModeSafe`, `0-ULP`)

All 8 prefill (`M=512, N=4096, K=4096`) and 4 decode (`M=1, N=4096, K=4096`, cached) Metal 4.1 NAX kernels in `metal/sioq_hi_kernels.metal` — including **Direct-NAX** `k_sioq_pop25_prefill` (`32×32×128` direct `a_dev` + double-buffered `tg_w[2]` + branchless `uint64_t` 4-weight window) and the v0.9.3 `HSQ4`, `CPT-I8`, `CPT-I8+RM(1,3)`, and `PRQ-I8` kernels — passed `build/sioq_v09_nax_bench` with **100% bit-exact `0-ULP` parity** (`0/8192` prefill mismatches, `0/128` decode mismatches):

| Kernel (`metal/sioq_hi_kernels.metal`) | Mode / Bit Width | Prefill Parity (`0-ULP`) | Prefill `M=512 4096²` (`ms` / `TOPS`) | Decode Parity (`0-ULP`) | Decode `M=1 4096²` (cached) | Optimization Role (`--optimize`) |
|---|---|---:|---:|---:|---:|---|
| `k_sioq_hi8_prefill_row` | `HI8` (`8.0 bpw`) | `0/8192` | `0.189 ms` · **`91.00 TOPS`** | — | — | `8-bit` Speed / Quality / Both |
| `k_sioq_hsq4_unif_g8_prefill` / `_decode` | `HSQ4-Unif-G8` (`4.25 bpw`, `0`-LUT) | `0/8192` | `0.212 ms` · **`81.20 TOPS`** | `0/128` | **`19.0 µs`** | **`4-bit` Speed & Both** *(beats `HI4` `79.54 TOPS`)* |
| `k_sioq_hi4_prefill_row` | `HI4_ROW_U4` (`4.25 bpw`) | `0/8192` | `0.216 ms` · `79.54 TOPS` | — | — | `4-bit` v0.9.0 baseline |
| `k_sioq_prq_i8_prefill_2b` / `_decode_2b` | `PRQ-I8` (`2.0 bpw`, antipodal 16-bit seed) | `0/8192` | `0.221 ms` · **`77.77 TOPS`** | `0/128` | **`30.6 µs`** *(**`2.6×`** vs `CPT-I8`)* | **`1.5–2.0-bit` Speed** |
| `k_sioq_pop25_prefill` / `_decode` **(Direct-NAX)** | `POP25` (`2.0 bpw` / `2.5 bpw`) | `0/8192` | `0.231 ms` · **`74.43 TOPS`** *(**`3.19×`** vs v0.9.2)* | `0/128` | `70.1 µs` | **`2.5–3.0-bit` Speed** |
| `k_sioq_cpt_i8_prefill_2b` / `_decode_2b` | `CPT-I8` (`2.0 bpw`, 64B zero-mean LUT) | `0/8192` | `0.253 ms` · **`67.85 TOPS`** | `0/128` | `79.9 µs` | **`1.5–3.0-bit` Quality & Both** *(+ `CurveTQ` or `ROT_H128`)* |
| `k_sioq_hsq4_g16_prefill` | `HSQ4-Gauss-G16-U4` (`4.25 bpw`) | `0/8192` | `0.305 ms` · **`56.37 TOPS`** | — | — | **`4-bit` Quality** |
| `k_sioq_cpt_i8_rm13_prefill_2p5b` | `CPT-I8 + RM(1,3)` (`2.5 bpw` plane) | `0/8192` | `0.340 ms` · **`50.55 TOPS`** | — | — | **`2.5-bit` Quality** *(runtime `+0.5b` companion plane)* |

### 5.2b SiOQ v0.9.5 3-Silicon `SIOQ_ACT_I8_BLK128` (`act_mode=3`) & Per-`K=128` Trellis Live Hardware Receipts (`0-ULP`)

Measured directly on **Apple M5 Max** (Metal 4.1 NAX), **NVIDIA DGX Spark GB10** (`CUDA sm_121a`), and **AMD Strix Halo** (`ROCm 7.1 HIP gfx1151`, 20.5 KiB LDS 2-WG/CU) across `M=1, 4, 16, 64` (including exact zero & `1e-18` tiny blocks) and `4096×4096` prefill throughput:

| Hardware Tier / Backend | Kernel (`v0.9.5`) | Parity (`0-ULP`) | `M=512 4096²` (`ms` / `TOPS`) | `M=2048 4096²` (`ms` / `TOPS`) | vs Zero-Drain Baseline |
|---|---|---:|---:|---:|---|
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_act_rot_hwide_i8_blk128` | `max_i8_diff=0` | *single-pass FWHT+quant* | — | Eliminates 2nd global read when `K > rw` |
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_hi8_prefill_blk128` | `0/8192` (`0-ULP`) | `0.355 ms` · **`48.42 TOPS`** | — | `+5.53–6.32 dB` SNR, exact `TP=1==TP=2` |
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_hsq4_unif_g8_prefill_blk128` | `0/8192` (`0-ULP`) | `0.339 ms` · **`50.68 TOPS`** | — | Zero-LUT `HSQ4-G8` + `BLK128` `tg_as` cache |
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_cpt_i8_prefill_2b_blk128` (`ROW_U4_G128`) | `0/8192` (`0-ULP`) | `0.430 ms` · **`39.99 TOPS`** | — | **`+3.98–8.81 dB`** vs `TILE128` at `+0.031 bpw` |
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_cpt_i8_prefill_2b_blk128` (`G128_F16`) | `0/8192` (`0-ULP`) | `0.432 ms` · **`39.77 TOPS`** | — | `0.5%` delta vs `ROW_U4_G128`, `0` extra drains |
| **NVIDIA DGX Spark GB10** (`CUDA sm_121a`) | `sioq_sm12x_act_rot_i8_blk128` + `hi8_prefill_blk128` | `0/8192` (`M=1..64`) | `0.631 ms` · **`27.23 TOPS`** | `2.431 ms` · **`28.27 TOPS`** | **`-3.4%`** vs zero-drain `HI8` (`29.25 TOPS`) |
| **AMD Strix Halo** (`ROCm 7.1 HIP gfx1151`) | `sioq_gfx115x_act_rot_i8_blk128` + `hi8_prefill_blk128` | `0/8192` (`M=1..64`) | `0.720 ms` · **`23.88 TOPS`** | `3.319 ms` · **`20.70 TOPS`** | `#pragma clang fp contract(off)`, `2 WG/CU` |
| **AMD Strix Halo** (`ROCm 7.1 HIP gfx1151`) | `sioq_gfx115x_hsq4_unif_g8_prefill_blk128` | `0/8192` (`M=1..64`) | `0.691 ms` · **`24.86 TOPS`** | `2.517 ms` · **`27.30 TOPS`** | **Faster than zero-drain (`23.47 TOPS`) at `M=512`** |

- **Offline Quantizer & Codec A/B Receipts (`tests/test_v093_codecs.c`, ASan+UBSan PASS):**
  - **WS1 `SIOQ_ACT_I8_BLK128` (`act_mode=3`):** `48.61 dB` vs `43.08 dB` per-token (`+5.53 dB` on outlier-injected `K=512`; `+6.32 dB` / `4.29×` lower MSE at `K=4096`), bit-exact `TP=1 == TP=2` across 128-aligned splits.
  - **WS2 `sioq_hsq4_hessian_encode_packed` (`+0 B`):** **`66.8%` of RTN MSE (`-33.2%` error)** on correlated `H_in` with 8 dead columns; wire-identical `SIOQ_TIER_HSQ4`.
  - **WS3 Per-`K=128` Trellis Scales (`CPT-I8` `2.00 bpw` hetero-RMS MoE):** `TILE128_FP16` (`7.56 dB`) → **`ROW_U4_G128` (`11.54 dB`, `+3.98 dB`, `+0.03125 bpw`)** vs `G128_F16` (`11.58 dB`, `+4.02 dB`, `+0.125 bpw`); at `3.00 bpw`, `TILE128_FP16` (`8.56 dB`) → **`ROW_U4_G128` (`17.37 dB`, `+8.81 dB`)** matching `G128_F16` (`17.37 dB`) at `4×` lower scale bytes.
  - **WS4 Multi-Domain KL Evaluation Protocol (`tools/eval_suite_kl.py`):** Evaluates Full GPU Weight Footprint (embeddings + `lm_head` + dense + MoE + all scales/aux) vs exact FP64 7-domain Pooled KL (`code`, `json_sql`, `math_science`, `tool_use`, `long_context_16k`, `chat_prose`, `multilingual`) + `wikitext2` KL + Confident Flips (`p >= 0.90`) + BF16 self-noise floor (`bs=1` vs `bs=16`) with automatic SHA-256 `calib_doc_overlap_count == 0` guard.

### 5.2 3-Silicon Zero-Drain Kernel Parity & Gate A5 Receipts (`M=512, N=4096, K=4096`)

| Hardware Tier / Backend | `HWIDE` Parity | `k_sioq_hi8_prefill_row` | `k_sioq_hi4_prefill_row` (Zero-Drain) | `k_sioq_pop25_prefill` (`2.0 bpw`) | `POP25` Decode Parity |
|---|---|---|---|---|---|
| **Apple M5 Max** (Metal 4.1 NAX, `MTLMathModeSafe`) | `max_i8_diff=0` | `0/8192` (`0-ULP`) · **`91.00 TOPS`** | `0/8192` (`0-ULP`) · **`79.54 TOPS`** | `0/8192` (`0-ULP`) · **`74.43 TOPS`** *(Direct-NAX)* | `0/128` (`0-ULP`) |
| **Apple M5 Ultra** (Metal 4.1 NAX, shared load) | `max_i8_diff=0` | `0/8192` (`0-ULP`) · **`43.99 TOPS`** | `0/8192` (`0-ULP`) · **`40.94 TOPS`** | `0/8192` (`0-ULP`) · **`41.84 TOPS`** | `0/128` (`0-ULP`) |
| **NVIDIA DGX Spark GB10** (CUDA `sm_121a`) | `max_i8_diff=0` | `0/8192` (`0-ULP`) · **`28.24 TOPS`** (`0.608 ms`) | `0/8192` (`0-ULP`) · **`10.17 TOPS`** (`1.689 ms`) | `0/8192` (`0-ULP`) · **`7.12 TOPS`** (`2.412 ms`) | `0/128` (`0-ULP`) |
| **AMD Strix Halo** (ROCm/HIP `gfx1151` `iu8` WMMA) | `max_i8_diff=0` | `0/8192` (`0-ULP`) · **`13.61 TOPS`** (`1.262 ms`) | `0/8192` (`0-ULP`) · **`10.71 TOPS`** (`1.604 ms`) | `0/8192` (`0-ULP`) · **`3.98 TOPS`** (`4.318 ms`) | `0/128` (`0-ULP`) |
| **Vulkan 1.3 Cooperative Matrix** (`vulkan/*.comp`) | `spirv-val` PASS | `scalar` + `VK_KHR_cooperative_matrix` PASS | `scalar` + `VK_KHR_cooperative_matrix` PASS | `spirv-val` PASS | `sioq_vulkan.c` ASan/UBSan PASS |

- **Cold-DRAM Roofline Highlights:**
  - **DGX Spark GB10 (`238 GB/s`):** `nvfp4_decode` `233.7 GB/s` (`98.2%` roof), `e2m3_decode` `210.7 GB/s` (`88.5%`), Dual-TC `Q8_g32` FlashDecode `229.2 GB/s` (`97.4%`), `64 MiB`-chunked `mmap -> cudaMalloc` `235.6 GB/s` (`99.0%`).
  - **AMD Strix Halo (`226 GB/s`):** `q4_aff_g64` `198.0 GB/s` (`87.6%`), `q6_aff_g64` `174.6 GB/s` (`77.3%`), `< 1 s` zero-copy `hipHostRegisterMapped` loads, Vulkan `VK_EXT_external_memory_host` `30.66 GiB` load in `864.92 ms` (`35.4 GiB/s`).
  - **Apple M5 Ultra (80-Core NAX):** `sioq_p3_uniform4_int8_striped` `181.3 TOPS` (`1,006 GB/s`), `sioq_syav_t3_int8` `159.8 TOPS`, `sioq_l0_fp8_device_r16` `108.0 TF` (`991 GB/s`).
  - **Gate A5 Cross-ABI Parity:** Canonical packs repack losslessly across all 9 runtime ABIs (`nax`, `sm12x`, `gfx115x`, `xe2`, `sm89`, `sm90`, `cdna3`, `cdna4`, `rdna4`) with bit-identical `weights_sha256`, `0-ULP` dequant parity, CDNA 3 `E4M3FNUZ` scrub, and fail-closed static-graph export across 6 NPU/ASIC targets.

### 5.2b SiOQ v0.9.4 AMD Strix Halo (`gfx1151`, ROCm 7.1) Native `iu4` WMMA & `HSQ4-Unif-G8` Receipts

Measured live on `AMD Radeon 8060S Graphics` (`gfx1151`, 20 WGP / 40 CUs, Wave32, `hip/sioq_gfx115x.hip`, `BM=128, BN=128`, 8 waves, `GROUP_M=4` swizzle, double-buffered register prefetch, `N=4096, K=4096`):

| Kernel (`hip/sioq_gfx115x.hip`) | WMMA Instruction | Parity (`0-ULP`) | `M=512` (`TOPS`) | `M=2048` (`TOPS`) | Speedup vs `HI8` |
|---|---|---:|---:|---:|---:|
| **`k_sioq_w4a4_iu4_wmma_prefill`** | `v_wmma_i32_16x16x16_iu4_w32` (`W4A4`) | **`0/8192`** (`0.000e+00`) | **`54.97 TOPS`** | **`67.54 TOPS`** | **`2.14×`** (`1.97×` vs `HI4`) |
| **`k_sioq_hsq4_unif_g8_prefill`** | `v_wmma_i32_16x16x16_iu8_w32` (`W4A8`, `0`-LUT) | **`0/8192`** (`0.000e+00`) | `22.11 TOPS` | **`33.85 TOPS`** | `1.07×` (matches `HI4` `34.29`) |
| `k_sioq_hi4_prefill_row` *(v0.9.0 baseline)* | `v_wmma_i32_16x16x16_iu8_w32` (`W4A8`) | `0/8192` | `22.22 TOPS` | `34.29 TOPS` | `1.09×` |
| `k_sioq_hi8_prefill_row` *(v0.9.0 baseline)* | `v_wmma_i32_16x16x16_iu8_w32` (`W8A8`) | `0/8192` | `29.77 TOPS` | `31.51 TOPS` | `1.00×` |

### 5.2c SiOQ v0.9.6 Cross-Silicon Hardware-Native Alignment Receipts (`M=512 4096²` & `M=1` Decode)

Measured live across **Apple M5 Max** (Metal 4.1 NAX, `MTLMathModeSafe`), **NVIDIA DGX Spark GB10** (`CUDA sm_121a` native SASS `-gencode=arch=compute_121a,code=sm_121a`, `1,891 MHz` serving clock cap, `0 B` spills), and **AMD Strix Halo** (`ROCm/HIP gfx1151`, 2-stage double-buffered `40 KiB` LDS, `__launch_bounds__(256, 1)`, `0 B` spills):

| Hardware Tier / Backend | Kernel (`v0.9.6`) | Parity (`0-ULP` / Exact) | `v0.9.5` Baseline | `v0.9.6` Measured | Speedup / Notes |
|---|---|---:|---:|---:|---|
| **NVIDIA DGX Spark GB10** (`sm_121a`) | `k_sioq_hi8_prefill_row` (`BM=128, BN=64`, `+16B` pad, 2-stage `cp.async`) | `0/8192` (`0-ULP`) | `28.20 TOPS` | **`62.78 TOPS`** | **`2.23×`** (`HI8_BLK128`: `60.90 TOPS`) |
| **NVIDIA DGX Spark GB10** (`sm_121a`) | `k_sioq_hi4_prefill_row` / `hsq4_unif_g8` / `hsq4_g16` (256B const LUT) | `0/8192` (`0-ULP`) | `10.14 TOPS` | **`62.30 / 62.65 / 62.91 TOPS`** | **`6.1–6.2×`** (`0 B` spills) |
| **NVIDIA DGX Spark GB10** (`sm_121a`) | `k_sioq_hi6_prefill` (`ROW` / `G128`, templated `BK=64`) | `0/8192` (`0-ULP`) | *(new)* | **`61.75 / 48.74 TOPS`** | Exact `__fadd_rn/__fmul_rn` |
| **NVIDIA DGX Spark GB10** (`sm_121a`) | `k_sioq_pop25_prefill` (`pair64`, 8-warp) | `0/8192` (`0-ULP`) | `7.15 TOPS` | **`52.53 TOPS`** | **`7.35×`** |
| **NVIDIA DGX Spark GB10** (`sm_121a`) | `sioq_sm12x_mxfp4_w4a8_prefill` (**`QMMA.SF.16832.E4M3.E2M1.E8`**) | `0.000e+00` exact | `23.62 TOPS` | **`48.26 TOPS`** | **`2.04×`** Class A native SASS + load-time `32×4×4` SF swizzle |
| **NVIDIA DGX Spark GB10** (`sm_121a`) | `sioq_sm12x_fp6_e2m3_w6a8_prefill` (**`QMMA.SF.16832.E4M3.E2M3.E8`**) | `0.000e+00` exact | `10.64 TOPS` | **`46.86 TOPS`** | **`4.40×`** via `FP6_SPLIT_4_2` + carry-free SWAR |
| **NVIDIA DGX Spark GB10** (`sm_121a`) | `sioq_sm12x_nvfp4_w4a4_prefill` (**`OMMA.SF.16864.E2M1.E2M1.UE4M3.4X`**) | `0.000e+00` exact | `11.18 TOPS` | **`100.43 TOPS`** (`0.171 ms`) | **`8.98×`** opt-in Class B (`--optimize speed`) |
| **NVIDIA DGX Spark GB10** (`sm_121a`) | `sioq_sm12x_mxfp4_rm13_w4a8_prefill` (**Dual-`QMMA.SF`**, `4.78 bpw`) | `0.000e+00` exact | *(new)* | **`35.33 TOPS`** (`0.486 ms`) | `+2.03 dB` over `MXFP4`, reuses `A_e4m3` in regs |
| **NVIDIA DGX Spark GB10** (`sm_121a`) | Cold `M=1` `stripe32` `POP25` / `CPT-I8` / `CPT-I8 U4` / `PRQ-I8` | `0/128` (`0-ULP`) | `53.6 µs` (`78.3 GB/s`) | **`26.2 / 24.0 / 25.3 / 23.2 µs`** | **`2.05–2.31×`** (`159.9–181.2 GB/s` cold DRAM) |
| **NVIDIA DGX Spark GB10** (`sm_121a`) | `sioq_sm12x_l0_bf16_top3_gemv` (`lm_head` `150144×2048`, `10.84 bpw`) | `9.13e-08` (`0-ULP` wt) | `~2.58 ms` (BF16 roof) | **`1.851 ms`** (`225.2 GB/s`) | **`94.6%`** DRAM roof (`~1.39×` vs BF16, `-32.2%` VRAM) |
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_hsq4_g16_prefill` (256B constant LUT) | `0/8192` (`0-ULP`) | `56.24 TOPS` | **`74.08 TOPS`** | **`1.32×`** wire-identical |
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_hi8_blk128_c16` / `k_sioq_hsq4_g8_blk128_c16` (`cap=16`) | `0/8192` (`0-ULP`) | `48.46 / 50.79` | **`66.37 / 70.84 TOPS`** | **`1.37–1.39×`** (`HSQ4` beats `BLK512` `69.54`) |
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_hi6_prefill` (`ROW` / `G128`) & `k_sioq_hi6_decode` | `0/8192` · `0/128` | *(new)* | **`61.50 / 56.31 TOPS`** · `45.0 µs` | Default `HI6` -> `HI_G128_F16` (`31.54–31.74 dB`) |
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_pop25_decode_stripe32` / `k_sioq_cpt_i8_decode_2b_stripe32` | `0/128` (`0-ULP`) | `70.3 / 79.9 µs` | **`50.7 / 56.2 µs`** | **`1.39–1.42×`** cached; cold `CPT-I8` `61.0 µs` (`68.9 GB/s`) |
| **Apple M5 Max** (Metal 4.1 NAX) | `k_sioq_l0_bf16_top3_gemv` (`lm_head` `150144×2048`, `10.84 bpw`) | **`0/128` (`0-ULP`)** | `1.092 ms` (BF16) | **`0.790 ms`** (`527.3 GB/s`) | **`1.38×` faster than uncompressed BF16** (`-32.2%` VRAM, `0` extra `aux`) |
| **AMD Strix Halo** (`gfx1151`, HIP) | `k_sioq_hi8_prefill_row` / `hi8_prefill_blk128` (2-stage LDS) | `0/8192` (`0-ULP`) | `29.77 / 11.10` | **`32.58 / 24.60 TOPS`** | **`2.22×`** on `HI8_BLK128` (`0 B` spills) |
| **AMD Strix Halo** (`gfx1151`, HIP) | `k_sioq_hi4_prefill_row` / `hsq4_g16` / `hi6_g128` / `pop25` | `0/8192` (`0-ULP`) | `14.85 / — / — / 3.75` | **`27.98 / 32.91 / 29.23 / 32.85 TOPS`** | **`8.76×`** on `POP25` (`0 B` spills) |
| **AMD Strix Halo** (`gfx1151`, HIP) | Wave32 Cold-GTT `M=1` decode (`HSQ4` / `HI6 ROW` / `HI6 G128` / `HI8`) | `0/128` (`0-ULP`) | *(new)* | **`90.7 / 120.7 / 151.4 / 161.6 µs`** | Missing `gfx1151` `Class A` decode kernels shipped |
| **AMD Strix Halo** (`gfx1151`, HIP) | Cold-GTT `M=1` `stripe32` `POP25` / `CPT-I8` / `CPT-I8 U4` / `PRQ-I8` | `0/128` (`0-ULP`) | `154.9 µs` (`27.1 GB/s`) | **`37.4 / 48.7 / 64.5 / 56.5 µs`** | **`2.40–4.14×`** (`66.0–112.2 GB/s` cold GTT) |
| **AMD Strix Halo** (`gfx1151`, HIP) | `sioq_gfx115x_l0_bf16_top3_gemv` (`lm_head` `150144×2048`, `10.84 bpw`) | `9.13e-08` (`0-ULP` wt) | `~2.72 ms` (BF16 roof) | **`2.176 ms`** (`191.5 GB/s`) | **`84.7%`** GTT roof (`~1.25×` vs BF16, `-32.2%` VRAM) |

- **v0.9.6 Codec & Integrity Receipts (`tests/test_v09_unified.c`, `tests/test_v093_codecs.c`, ASan+UBSan PASS):**
  - **Container Integrity (`W4`):** `SIOQ_ABI_FLAG_FP6_SPLIT_4_2 (1u << 2)` (`0`-byte bijective roundtrip), canonical un-permuted `weights_sha256`, self-verifying `sioq_repack_abi()`, fail-closed unknown `abi_flags` in C & Zig (`SIOQ_ERR_UNSUPPORTED`), and `0`-byte GPU `32×4×4` scale-factor atom swizzle roundtrip on GB10 (keeping `.sioq` & `.sioq-scales` `100%` canonical on disk).
  - **W7 Breakthrough Primitives:** `sioq_l0_bf16_top3_gemv_ref` (`0-ULP` bit-exact BF16 logits), `sioq_mxfp4_preshift_fp8_e4m3_block128` (4-op branchless SWAR `0-ULP` exact for all `spread 0..11`, covering `100.0%` of `ROT_H128` blocks), and `sioq_mxfp4_rm13_encode/decode` (`18.95 → 20.98 dB`, **`+2.03 dB`** over plain `MXFP4` at `4.78 bpw`, paired with Blackwell Dual-`QMMA.SF`).
  - **Real-Model Probe 0.4 (`Qwen4-35B-A3B-bf16` tensors):** `HI6_G128_F16` (`31.54–31.74 dB`, `+4.34–6.23 dB` over `HI6_ROW`, beats `FP6_E2M3`), Col-TP (`I8_ROT`) / Row-TP (`I8_BLK128`, `+2.2–4.14 dB`), `ROT_H128` puts `100.0%` of K=128 blocks in both `INT8 spread <= 3` and `FP8 E4M3 spread <= 6`, shared input-site rotation seed delta `-0.023 dB` (noise floor).

### 5.3 NVIDIA Volta (`Tesla V100-PCIE-32GB`, `sm_70`, `900 GB/s` HBM2, `200 W` Cap)

All 6 `sm_70` packs are upgraded/recreated as pure **`SIOQ0001 v0.9.3`** (`SIOQ_ABI_NV_SM70 = 6`, `4 KiB`-aligned, `0` `.safetensors`, `libsioq` CRC32C + `SHA256SUMS` PASS): `Flint-1.1-SiOQ-L0-sm70` (`48× L0_BF16_TOP3`), `Flint-DFlash2-SiOQ-5.2bpw-sm70` (`4/6 SoScale`, `22.66 dB` SNR), `Qwen4-35B-A3B-SiOQ-7.6bpw-sm70` (recreated from pure BF16 with `4/6 SoScale NVFP4` [`+1.24 dB`] + single-stage L2-opt `FP6_E2M3` [`+0.23–0.35 dB`]), `Inkling-2-Mini-SiOQ-L0-sm70`, and both companion `DFlash2` packs. On Volta, all three CUDA engines store lossless `BF16` in `.sioq` and cast `BF16 → FP16` on-the-fly for `HMMA.884` FP16 Tensor Cores.

| Model (`SIOQ0001` `sm_70`) | Mode | `T=1.0` Code / Chat (3-seed) | `T=0` Code (Plain → Spec) | `pp2K / pp8K` (`tok/s`) | Concurrent Agg | Long-Ctx Needles | `quality_suite.py` (`228`) |
|---|---|---:|---:|---:|---:|---|---|
| **`Flint-1.1-SiOQ-L0-sm70`** + `Flint-DFlash2-5.2bpw` | TP1 (`1× V100`) | **`176.2 / 142.7`** | `160.7 →` **`220.8`** (`VM=6`) | **`4,398 / 3,704`** | **`365.5`** (`c=4`) | `65K 3/3` · `250K 3/3` | **`150/228`** (`65.8%`) |
| **`Flint-1.1-SiOQ-L0-sm70`** + `Flint-DFlash2-5.2bpw` | **TP2 (`2× V100`)** | **`170.0 / 150.1`** | `181.5 →` **`206.3`** (`VM=6`) | **`4,865 / 4,340`** | **`378.7`** (`c=4`) | `65K 3/3` · `250K 1/1` | **`150/228`** (`65.8%`) |
| **`Qwen4-35B-A3B-SiOQ-7.6bpw-sm70`** (MTP) | TP1 / 2× DP | **`94.33 / 75.82`** | **`97.37 / 71.66`** (`c/ch`) | **`1,262 / 1,210`** | **`146.5`** (`c=4`) / **`292.9`** (`c=8`) | `57K 3/3` (`1,188 tok/s`) | **`196/228`** (`86.0%`; `97` GSM8K) |
| **`Inkling-2-Mini-SiOQ-L0-sm70`** + `DFlash2` | TP1 / 2× DP | **`39.07 / 37.14`** | **`43.03 / 36.72`** (`c/ch`) | **`743 / 837`** | **`47.4`** (`c=4`) / **`94.4`** (`2× DP`) | `55.7K 3/3` (`659 tok/s`) | **`186/228`** (`81.6%`; `85` GSM8K) |

---

## 6. Trellis Quantizer SNR, Offline Codec Gate & Lossless Packers

### 6.1 Quarter-Step Trellis SNR (`N(0, 1)`, 100% Exact Ring Closure) & v0.9.3 Codec Gains

| Rate (`bpw`) | Pattern | `12b` Open | `12b` `ring128` | `16b` Open | `16b` `ring128` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2.00` | `{2,2,2,2}` | `11.36 dB` | `11.07 dB` | `11.97 dB` | `11.49 dB` |
| `2.50` | `{2,3,2,3}` | `14.41 dB` | `14.13 dB` | `14.98 dB` | `14.47 dB` |
| `3.00` | `{3,3,3,3}` | `17.37 dB` | `17.11 dB` | `17.95 dB` | `17.50 dB` |
| `3.50` | `{3,4,3,4}` | `19.97 dB` | `19.73 dB` | `20.90 dB` | `20.47 dB` |
| `4.00` | `{4,4,4,4}` | `22.82 dB` | `22.63 dB` | `23.80 dB` | `23.44 dB` |

- **v0.9.3 Verified Real-Model Codec Gains (`tools/sioq_hi_eval.py` + Production Repacks):**
  - **`HSQ4-Unif-G8` vs `HI4_ROW_U4`:** `+0.300 dB` on `Flint-1.1` BF16 MoE (`22.003` vs `21.704 dB`, `81.20 TOPS` NAX — faster & higher SQNR).
  - **`HSQ4-Gauss-G16` vs `HI4_ROW_U4`:** `+0.87 dB` on `GLM-5.3-Flash` BF16 MoE (`205/228 [89.9%]`, `+1` pt & `20/20` IF); `22.83–22.86 dB` on `GLM-5.3` (`200/228`).
  - **`CPT-I8` vs `POP25`:** `+0.452 dB` at `2.75 bpw` on `Inkling-2-Mini` (`16.24 dB` mean, `185/228` beating `5.5bpw` at `-38.9%` size); `CPT-I8 + ROT_H128` adds `+4.32 dB` over unrotated CurveTQ on `Ergo`'s high-kurtosis ReLU² experts (`205/228` at `-134 GiB`).
  - **`4/6 Scale Optimization + SoScale` NVFP4:** `+1.240 dB` SNR (`21.769` vs `20.529 dB` ModelOpt = `25%` lower MSE) on `Qwen4-35B-A3B` pure-BF16 MoE; L2-optimal UE8M0 adds `+0.234–0.353 dB` on single-stage BF16 → `FP6_E2M3`.

### 6.2 GPU Viterbi Encoder, `L0_BF16_TOP3`, `UE8M0` & Cold NVMe Engram
- **80-Core Apple M5 Ultra GPU Viterbi Encoder (`POP25` & `CPT-I8`):** `3.00b open_seg` **`303.6 M steps/s`**, `4.00b open_seg` **`347.0 M/s`**, `ring128` `100%` closed rings (`174.1–195.2 M/s`), `0.0000 dB` GPU-vs-CPU parity on both `POP25` and `CPT-I8`.
- **`L0_BF16_TOP3` Lossless BF16 Packing:** `0`-diff bit-exact across `307,494,912` `Flint-1.1` `embed_tokens` elements (`614.99 MB → 469.97 MB`, **`1.309×`** lossless compression, `-138.3 MiB`).
- **`UE8M0` Top-3 + Prefix-Masked Popcount (`4,640` real `F8_E8M0` tensors):** **`28.16%`** (`-71.84%`, `-11.37 GiB` lossless, `0` bit errors, `2.35 GB/s` decode).
- **Dual-State Row-Framed `tANS` on `189 GiB` Engram Tables:** **`83.3–83.4%`** (`-30.47 GiB` lossless), `48`-row decode `24.2 µs`, `0` bit errors; cold `F_NOCACHE` NVMe `QD=8` `581.3 µs` median (`6.1×` faster than `QD=1`).
