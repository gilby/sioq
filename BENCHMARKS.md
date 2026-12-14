# SiOQ v0.9.3 Cross-Silicon Verification & Benchmark Receipts

All measurements below were collected directly on production hardware tiers across **Apple Silicon** (`Apple M5 Ultra 512 GiB` / `256 GiB` Metal 4.1 NAX, `Apple M5 Max` Metal 4.1 NAX, `Apple M5 Pro 64 GiB` Metal 4.1 NAX, `Apple M3 Ultra 512 GiB` Metal 3.2 SIMD), **NVIDIA Blackwell Edge** (`NVIDIA DGX Spark GB10 128 GiB`, CUDA `sm_121a`), **NVIDIA Volta** (`Tesla V100-PCIE-32GB`, `sm_70`), and **AMD RDNA 3.5** (`AMD Strix Halo 128 GiB`, ROCm/HIP `gfx1151` & Vulkan 1.3).

- **Build flags:** `-O3 -std=c11 -Wall -Wextra -Werror` (`0` compiler warnings, `0` linker warnings)
- **Sanitizers & CI:** All 10 C11 unit test binaries (including `test_v09_unified`, `test_v092_dynamoe`, `test_v093_codecs`, and `vulkan/sioq_vulkan.c`) pass `-fsanitize=address,undefined` with `0` errors and `0` leaks; `test_spec_sync.py`, `test_planner_and_convert.py` (including Gate A5 8-ABI repack parity, 6-target static-graph export, and v0.9.3 `speed`/`quality`/`both` RCO planner + codecs), `sioq_pack_companion.py --self-test`, all 3 shared Zig modules (`sioq_loader.zig`, `siokv_cache.zig`, `sam_lookup.zig`), and `privacy_check.py` pass with `0` errors.
- **Measurement Protocol:** Strict alternating `A-B-B-A` benchmarking with `0`-byte greedy speculative parity (`plain == drafted`, `c=1 == c=N`, `resumed == fresh`), thermal-throttle verification (`0%` capping), and local NVMe serving (`0` network storage reads). Fleet-wide `T=1.0` sweeps use 3 seeds (`101, 202, 303`) with each model card's recommended sampling parameters (`max_tokens=256`); quality accuracy uses TensorFold's `228`-item `quality_suite.py` (`digest=cb6d38c977a7`, `T=0`, breakdown `gsm8k/100`, `mmlu/100`, `instructions/20`, `long_context/8`).

---

## 1. SiOQ v0.8.1 Cross-Silicon Summary Matrix (100% Pure `SIOQ0001` Packs)

| Model (Canonical SiOQ Pack) | Hardware Tier | SiOQ Recipe / Runtime | `T=1.0` Decode `c=1` (`code / chat`, tok/s) | `T=0` Decode (`c=1` / `c=N`, tok/s) | Prefill `pp2K / pp8K / pp32K` (tok/s) | `228`-Item `quality_suite` (`gsm8k/mmlu/if/lc`) | KL (Exact FP64 & Baseline Scope) | Top-1 |
|---|---|---|---:|---:|---:|---:|---|---:|
| **`Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x`** | NVIDIA DGX Spark GB10 (128 GiB, `sm_121a`) | Pre-packed `E2M3` 6.25b dense/HC/`lm_head` + `NVFP4` MoE/MTP + `FP4-KV` (`28.6 s` load) | **`104.05 / 104.34`** | **`127.08 / 98.09`** (`222.25` wall / `250.88` sum `c=4`) | **`3,516 / 3,588`** (`3,416` `pp32K`) | **`202 / 228 (88.6%)`** (`97/77/20/8`; `228/228` exact match) | `0.0000192` *(exact `E2M3` `lm_head` vs BF16, `V=248K`)* | **`100.0%`** *(`lm_head`)* |
| **`Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x`** | AMD Strix Halo (128 GiB, `gfx1151`) | `Q8_g64` `lm_head`/HC/attn/MTP + `Q6_g64` GDN + MSE `Q4_g64` MoE (`8.2 s` load, `23.23 GiB` GPU) | **`69.64 / 64.58`** | **`81.00`** (pk `82.93`) / **`65.47`** (`0`-B parity) | **`1,729 / 1,530`** (`8.9K` needle PASS) | **`192 / 228 (84.2%)`** (`96/68/20/8`; **`+6` pts**) | **`0.0000145`** *(exact `Q8_g64` `lm_head` vs BF16, `256` samples; `45.16 dB`)* | **`97.66%`** *(`250/256` `lm_head`)* |
| **`Flint-1.1-SiOQ-L0-sm12x`** + `Flint-DFlash2-SiOQ-5.2bpw-sm12x` | NVIDIA DGX Spark GB10 (128 GiB, `sm_121a`) | Lossless `L0` `NVFP4` `.sioq` + paired `5.2bpw` `.sioq` DFlash2 + Dual-TC `Q8_g32` KV (`7.26 s` load) | **`110.40 / 110.87`** | **`140.86`** (`4/4` `0`-B; `171.0` `VM=8`) / **`209.0` (`306.0` shared)** | **`3,847 / 3,493 / 2,557`** (`250K` 3/3 needles: `36.32`) | **`147 / 228 (64.5%)`**† (`73/52/14/8`; **`93.6%`** completed) | `PP 0.004730` / `M1 0.014883` *(full 49L vs official NVFP4 FP32-act, 18 tok)* | **`100.0%`** *(5/5 top-5 PP)* |
| **`Flint-1.1-SiOQ-4.6bpw-gfx115x`** | AMD Strix Halo (128 GiB, `gfx1151`) | Hadamard `HINT4` 256-MoE + `HINT8` dense/`lm_head` + `iu8` WMMA (`1.304 s` load) | **`75.66 / 65.31`** | **`93.2`** (`1024/1024` `0`-B) / **`152.5`** (`c=4`, **`+37.6%`**) | **`1,583 / 1,250`** (`65K`/`131K` needles PASS) | **`140 / 228 (61.4%)`**† (`68/50/14/8`; **`94.0%`** completed) | **`M1 0.0729` / `PP 0.0489`** *(full 49L vs full BF16; **`-48%` KL**, `0-ULP` M1==M5)* | **`100.0%`** |
| **`Inkling-2-Mini-SiOQ-5.5bpw-nax`** | Apple M5 Pro (64 GiB, Metal 4.1 NAX) | `Q6_g64` NAX trunk + lossless `NVFP4`/`MXFP8` MoE `.sioq` + `Q8_g32` Global-8 KV (`10.4 s` load) | **`60.65 / 47.58`** *(**`+38.1%`** code)* | **`60.94 / 49.66`** (`0`-B parity) / `211.2` (`c=4`) | **`1,038.4`** (`+8.5%`) / `923.9 / 397.8` | **`181 / 228 (79.4%)`**† (`85/70/18/8`; `228/228` exact; `93.3%` completed) | `0.002431` *(full model vs official `ed40e7da`, 95 pos; `Q8` KV `Δ=+0.000138`)* | **`97.89%`** *(`98.95%` BF16-KV)* |
| **`Ergo-SiOQ-3.4bpw-nax`** | Apple M5 Ultra (512 GiB, Metal 4.1 NAX) | `127` SiOQ shards (`non_moe.sioq` + `SIOQ7DN1` + `TFP6`) + direct-to-NAX prefill + hybrid ANE/GPU + `<ctrl100>` EOS fix | **`31.41 / 28.28`** | **`46.67`** (`4/4 PASS_0B`) / **`72.46`** (`c=4`, **`+21.7%`**) | **`532.6` / `594.1` (`pp4K`)** *(**`+11.6% / +22.0%`**)* | **`205 / 228 (89.9%)`** RAW (`93/84/20/8`; **`0` leaks**) | **`0.034176`** *(full model vs unquantized BF16 Gold, `65,472` tok; **`0.000000` ΔKL**)* | **`95.26%`** *(`99.86%` top-5)* |
| **`Inkling-2-Small-SiOQ-5.2bpw-nax`** | Apple M5 Ultra (512 GiB, Metal 4.1 NAX) | `30` `.sioq` shards (`-13.55 GiB`) + co-packaged `dspark-q6.sioq`/`mtp.sioq` (`76.6 s` load, `365.33 GiB` wired) | **`43.32 / 28.92`** | **`47.09`** (`51.3` code, `4/4 PASS_0B`) / `52.45` (`c=4`) | **`520.5`** (`pp2K`, `2,709` tok; `64K` + Vision PASS) | **`205 / 228 (89.9%)`** (`97/81/19/8`; **`+2` pts**) | `0.004473` mean / `0.000022` med *(full model vs ModelOpt Stock, `2,711` tok)* | **`98.12%`** *(`2,660/2,711`)* |
| **`GLM-5.3-Flash-SiOQ-4.5bpw-nax`** | Apple M5 Ultra (256 GiB, Metal 4.1 NAX) | Stream-quantized BF16 `HINT4` MoE + `HINT8` dense/`lm_head` + intact `INT8` `embed`/`kv_b_proj` (`168.52 GiB`, `191.8 GiB` wired) | **`90.48 / 79.25`** *(cold)* | **`97.65 / 80.39`** (`126.5` ARITH **`+11.5%`**) / **`108.71`** (`c=3`) | **`2,180.0`** *(`pp4.5K`, **`+7.0%`**)* | **`206 / 228 (90.4%)`** (`96/82/20/8`; **exact tie**) | `0`-B parity (`plain == MTP == DFlash2 == c=3`); BF16-streamed (avoids FP8 double-quant) | — |
| **`deepseek-ai/DeepSeek-V4.1-Flash`** | Apple M3 Ultra (512 GiB, Metal 3.2 SIMD) | Official FP8+MXFP4 + NVMe `tANS` Engram prefetch + `DSpark` (`β=0.8`) + wide SIMD | **`43.32 / 38.94`** *(warm)* / `41.08 / 35.98` *(cold)* | **`56.33` code (`46.56` chat) / `71.76` (`c=4`)** | **`379.5 / 462.2 / 515.1`** *(`4K/8K/16K`)* | **`213 / 228 (93.4%)`** (`96/89/20/8`; Vision + 0-B parity PASS) | `0.0000` *(untouched release)* · `0.0119` (`L0-nax`) · `0.0124` (`2.9bpw-nax`) *(44 prompts, `129K` vocab vs release)* | **`100.0%`** / **`97.7%`** |

*† `quality_suite.py` enforces a fixed `512`-token completion cap per item. On always-on reasoning checkpoints (`Flint-1.1` GB10: `71` unclosed `<think>` cutoffs; `Flint-1.1` Strix Halo: `79` cutoffs) and `Inkling-2-Mini` (`34` cut-at-512 items even with `enable_thinking=false`), truncated items are scored as misses. Accuracy on completed/parsed items is **`147/157 (93.6%)`** (`Flint-1.1` GB10: `73/73` GSM8K, `52/62` MMLU, `14/14` IF, `8/8` LC), **`140/149 (94.0%)`** (`Flint-1.1` Strix Halo: `14/14` IF, `8/8` LC), and **`181/194 (93.3%)`** (`Inkling-2-Mini`: `85/86` GSM8K, `70/80` MMLU, `18/20` IF, `8/8` LC).*

### `.sioq-kv` (`"SIOQKV01"`) Async NVMe Cold Prefix Reload Receipts (`4K` Context, `0`-Byte Exact Parity)

| Model | Hardware Tier | Snapshot Size (`4K` ctx) | Cold NVMe Reload Latency | End-to-End Cold TTFT Speedup | Security & Integrity |
|---|---|---:|---:|---:|---|
| **`Amazon-FMR/Ergo`** | Apple M5 Ultra (512 GiB) | `24.0 MiB` | **`3.42–4.84 ms`** | — | `0600`, 5-part key, ARMv8 `crc32cx`, `KeyMismatch` PASS |
| **`DeepSeek-V4.1-Flash`** | Apple M3 Ultra (512 GiB) | `25.55 MiB` | **`9.75 ms`** (`F_NOCACHE=1`) | **`13.1×`** (`6,374 → 488 ms`) | `0600`, ARC eviction, stale-ABI rejected (`0`-B parity) |
| **`Qwen4-35B-A3B`** | NVIDIA DGX Spark GB10 (128 GiB) | `46.0 MiB` (`FP4-KV`) | **`10.60 ms`** (`O_DIRECT` + H2D) | **`8.3×`** (`4K`) / **`24.5×`** (`115K`: `36.3 → 1.48 s`) | `0600`, 5-part key, `resumed == fresh` `0`-B parity |
| **`Flint-1.1`** | AMD Strix Halo (128 GiB) | `66.6–94.6 MiB` (`fwht4`/`q8`) | **`10.80–16.66 ms`** (`hipHostRegister`) | — | `0600`, SSE4.2 HW `crc32`, stale-ABI rejected |
| **`Inkling-2-Mini`** | Apple M5 Pro (64 GiB) | `274.3 MiB` (`Q8` Global-8) | **`12.90 ms`** (`8T crc32cx` + DMA) | — | `0600`, 5-part key, `resumed == fresh` `0`-B parity |
| **`Flint-1.1`** | NVIDIA DGX Spark GB10 (128 GiB) | `94.57 MiB` (`Q8_g32`) | **`14.84 ms`** (`12.62 ms` `Q8K/FP4V`) | **`69.5×`** (`1,034 → 14.87 ms`) | `0600`, `io_uring` + `O_DIRECT`, LRU quota + 1-bit flip rejected |
| **`GLM-5.3-Flash`** | Apple M5 Ultra (256 GiB) | `217.52 MiB` (36 KDA + 9 MLA) | **`49.29 ms`** (`4.52 GB/s` cold NVMe) | **`13.7×`** (`2,177 → 159 ms`) | `0600`, 8-stripe GCD `pread`, stale-ABI rejected |

---

## 2. `Qwen/Qwen4-35B-A3B`: SiOQ v0.8.1 vs TensorFold `v1.4.2` TFQ5 (`NVIDIA DGX Spark GB10`, `sm_121a`)

Identical `--context 131072 --parallel 4 --vision` production config on `128 GiB` DGX Spark GB10 (`238 GB/s` DRAM peak, `1,885–1,898 MHz` SM clock). SiOQ v0.8.1 combines Tensor Core `E2M3` (`6.25 bpw`) dense/HC/`lm_head`, native `NVFP4` routed + MTP experts, zero-spill `bf16x2` `fp4_e4m3_block16` QSA KV (`1.52 GiB`/128K stream), and **v0.8.1 fused shared-expert-in-MoE**:

| Metric | **`SiOQ v0.8.1` (`E2M3 + NVFP4 + FP4-KV + Shared-in-MoE`)** | `TFQ5 + MLX4` (`v1.4.2`, `Q4_g32` dense) | `TFQ5 + MLX8` (`v1.4.2`, `Q8_g32` dense, `TFQ5_MMA=1`) | SiOQ v0.8.1 vs Best TFQ5 |
|---|---:|---:|---:|---:|
| **Plain `c=1` Code / Chat (`--no-drafts`)** | `49.58 / 50.08 tok/s` | **`51.66 / 51.66 tok/s`** | `41.44 / 41.44 tok/s` | `-3.1%` vs `MLX4`, **`+20.8%`** vs `MLX8` |
| **MTP `c=1` Code / Chat `T=0`** | **`115.77 / 91.27 tok/s`** *(pk `116.91`)* | `93.88 / 87.28 tok/s` | `70.84 / 72.44 tok/s` | **`+23.3% / +4.6%`** (`+63.4%` vs `MLX8`) |
| **MTP `c=1` Code / Chat `T=1.0` (3-seed)** | **`104.40 / 91.43 tok/s`** | `87.06 / 82.83 tok/s` | `76.72 / 72.50 tok/s` | **`+19.9% / +10.4%`** (`+36.1%` vs `MLX8`) |
| **MTP `c=4` Wall / Sum Aggregate** | **`222.25 / 250.88 tok/s`** | `175.67 / 190.19 tok/s` | `165.45 / 175.61 tok/s` | **`+26.5% / +31.9%`** |
| **Cold Prefill `pp2K / pp8K / pp32K`** | **`3,543 / 3,569 / 3,416 tok/s`** | `1,455 / 1,440 / 1,413 tok/s` | `2,517 / 2,465 / 2,416 tok/s` | **`+40.8%–44.8%`** (`2.4×` vs default) |
| **`113K–115K` Context Prefill / Decode** | **`3,177.4 / 120.4 tok/s`** | — | `2,289.4 / 55.65 tok/s` | **`+38.8%` prefill / `2.16×` decode** |
| **GPU Weights / Per-Stream KV @ `128K`** | **`21.97 GiB / 1.52 GiB`** | `25.90 GiB / 3.51 GiB` | `27.01 GiB / 3.51 GiB` | **`-3.9–5.0 GiB`, `2.31×` smaller KV** |
| **TensorFold `quality_suite.py` (228 items)** | **`202 / 228 (88.6%)`** (`151.0 s`) | `187 / 228 (82.0%)` (`218.4 s`) | `193 / 228 (84.6%)` (`249.2 s`) | **`+6.6%` vs `MLX4`, `+4.0%` vs `MLX8`** |
| — `gsm8k` / `mmlu` (parsed) / `IF` / `long_ctx` | **`97%` / `77%` (`88.5%`) / `100%` / `100%`** | `97%` / `62%` (`77.5%`) / `100%` / `100%` | `96%` / `69%` (`88.5%`) / `100%` / `100%` | **`+11.0%` MMLU parsed vs `MLX4`** |
| **Executable Python / Tool JSON / Vision** | **`10/10` / `9/10` / `4/4`** | `9/10` / `9/10` / `3/4` | `9/10` / `9/10` / `4/4` | **100% coding & vision** |

---

## 3. Live 5-Way Shootout — DeepSeek-V4.1-Flash (`Apple M5 Ultra`, 512 GiB)

*Same serving engine, same 44 evaluation prompts, full `129,280`-vocabulary KL divergence, built-in `DSpark` speculative decoding enabled, `--parallel 8 --context 65536`:*

| Checkpoint / Format | Weight Scheme | Wired GPU RAM | KL vs Release (mean / med) | KL vs `SiOQ-L0` (mean / med) | Top-1 vs Release (HC70 flips) | `sparkDash` 20-Cell GM (`c=1 / c=4 / c=16`) | Prefill `4K / 8K / 16K` (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Official Release (`orig`)** | Release FP8 + MXFP4 (`A8` act) | `291.0 GiB` | `0.0000` / `0.0000` | — | `100.0%` (`0/42`) | `119.61` (`88.7 / 120.2 / 179.8`) | `1,228 / 1,410 / 1,514` |
| **`SiOQ-L0-nax`** | Lossless MXFP4 + FP8 (`A16` BF16 act)* | **`282.1 GiB`** | `0.0119` / `0.0007` | `0.0000` / `0.0000` | `97.7%` (`0/42`) | **`148.44`** (`97.1 / 157.5 / 213.5`) | **`3,052 / 3,732 / 4,147`** |
| **`SiOQ-2.9bpw-nax`** | Mixed 15% FP4 / 25% 3b / 60% 2.5b (`2.86 bpw`) | `210.1 GiB` | **`0.0124`** / **`0.0010`** | **`0.0217`** / **`0.0012`** | `97.7%` (`0/42`) | **`103.05`** (`62.5 / 106.9 / 146.3`) | `1,584 / 1,798 / 1,919` |
| **`FITQ-t3` (`.fitq` v1.0)** | Uniform `3.00 bpw` trellis (`B=8`, INT8 prefill) | **`206.8 GiB`** | `0.0387` / `0.0038` | `0.0257` / `0.0044` | **`100.0%`** (`0/42`) | `76.57` (`47.0 / 75.0 / 126.2`) | **`1,900 / 2,260 / 2,480`** |
| **`TFQ5-3b` (`.tffp5` v5)** | Uniform `3.00 bpw` Weyl16 trellis (`B=32`) | `212.1 GiB` | `0.0372` / `0.0048` | `0.0360` / `0.0061` | `97.7%` (`1/42`) | `68.65` (`55.1 / 82.8 / 54.2`) | `788 / 944 / 1,042` |

*\*Note: `SiOQ-L0-nax` preserves 100% of release weights (`0` bits lost) and evaluates with full BF16 (`A16`) activations instead of dynamic FP8 (`A8`), producing `0.0007` median KL and `0/42` high-confidence flips against `orig`.*

### Additional Apple M5 Ultra (`SiOQ-L0-nax`) & Apple M3 Ultra (Metal 3.2 SIMD, Zero NAX) Receipts
- **Apple M5 Ultra (512 GiB, merged engine):** Cold 8,192-token TTFT **`2.250 s`** (`~3,640 tok/s`), `conc c=8` steady **`173.1 tok/s`**, `c=64` structured **`814.7 tok/s`**, cold 63K prefill **`3,698.5 tok/s`** exact (`4,319.7 tok/s` opt-in `A8`), `20/20` bit-exact `community-v2` speculative decoding (`DSpark` `100.88 / 71.96 / 113.72 / 82.05 tok/s` across `code/chat T=1/T=0`).
- **Apple M3 Ultra (512 GiB, Metal 3.2 SIMD, zero NAX):** Same `SiOQ-L0-nax` pack runs directly with zero repacking at `281.7 GiB` wired, **`83.83 tok/s`** `sparkDash` 20-cell GM (`c=1/4/8/16`: `60.24 / 86.10 / 93.38 / 111.51 tok/s`, structured `c=16`: `152.0 tok/s`, streaming prefill `4K/8K/16K`: `379.5 / 462.2 / 515.1 tok/s`). In SiOQ v0.8.1 (with wide 4-column SIMD matvec + speculative L1/L14 NVMe Engram prefetch + `DSpark` `β=0.8` + `.sioq-kv`), warm `T=1.0` reaches **`43.32 / 38.94 tok/s`** (`+13.8% / +17.3%`), `c=4` **`71.76 tok/s`** (`+8.3%`), `p99` Engram stall **`0.406 ms`**, and `4K` `.sioq-kv` reload **`9.75 ms`**.

---

## 4. `GLM-5.3-Flash` (`256 GiB` Class, `Apple M5 Ultra`) vs True Unquantized BF16 Reference

Evaluated against unquantized `598.54 GiB` `zai-org/GLM-5.3-Flash-BF16` (`16,778` held-out tokens across 4 domains + `154,880`-vocab KL across 32 prompts):

- **16,778-Token 4-Domain Teacher-Forced Perplexity vs True BF16 (`1.065356` NLL / `2.9019` PPL):**
  - **`SiOQ-4b8b-nax` (`179.5 GiB` disk / `186.3 GiB` wired):** **`1.065575` NLL (`ΔNLL = +0.000219`, `2.9025` PPL, `ΔPPL = +0.0006`)**, `median_kl = 0.0527`, `top1_agree = 84.4%` (`27/32`), `16/16` tasks — **`7.8×`** smaller `ΔNLL` than `oQ4e-hq` (`+0.001704`), **`19.0×`** smaller than `oQ4e-oq071` (`+0.004153`), and **`125.0×`** smaller than `MLX-4bit-MTP` (`+0.027373`).
- **Pure `SIOQ0001` Live Serving (`GLM-5.3-Flash-SiOQ-4.5bpw-nax`, `Apple M5 Ultra 256 GiB`, stream-quantized directly from BF16: `HINT4` 288-MoE + `HINT8` 529 dense/`lm_head` + intact unrotated `INT8` `embed`/`kv_b_proj`):** `12` `.sioq` shards (`168.52 GiB`, `31.5 s` cold load / `28.0 s` mmap, `191.8 GiB` wired = `-3.6 GiB`), `pp4.5K` **`2,180.0 tok/s`** (`+7.0%`), `ARITH` **`126.5 tok/s`** (`+11.5%`), `c=3` **`108.71 tok/s`**, `CODE_T1` / `CHAT_T1` **`90.48 / 79.25 tok/s`**, `CODE_T0` / `CHAT_T0` **`97.65 / 80.39 tok/s`**, `228`-item `quality_suite.py` **`206/228 (90.4%)`** (`96/82/20/8`, exact tie), **`0`-byte exact parity** across `--no-drafts == MTP == DFlash2 == c=3`.

---

## 5. Cross-Silicon Kernel Microbenchmarks (Metal 4.1 NAX, CUDA `sm_121a`, HIP `gfx1151`)

### 5.1 NVIDIA Blackwell Edge (`DGX Spark GB10`, `sm_121a`, `238 GB/s` DRAM peak)
- **Zero-copy `mmap` (`4 KiB`) + `64 MiB`-chunked `cudaMalloc`:** `235.6 GB/s` (`99.0%` DRAM peak) vs `161.2 GB/s` `cudaHostRegisterMapped` (`+46.1%`); `0-ULP` parity across `mxfp4_preshift_int8`, `nvfp4_decode`, `e2m3_decode`, `syav_int8`, `FWHT-128+INT8`.
- **Cold-DRAM Rotating-Bank (`>= 256 MiB`):** `nvfp4_decode` (`lm_head`, `M=1`) **`233.7 GB/s`** (`98.2%` roof), `e2m3_decode` (`lm_head`, `M=1`) **`210.7 GB/s`** (`88.5%` roof), Dual-TC `Q8_g32` FlashDecode **`229.2 GB/s`** (`97.4%` roof), `syav_int8_t3` (`M=2048`) **`48.72 TOPS`**.

### 5.2 AMD RDNA 3.5 (`Strix Halo`, `gfx1151`, `226 GB/s` peak)
- **Zero-copy `mmap` (`4 KiB`) + `hipHostRegisterMapped`:** `< 0.7–0.9 s` load at identical bandwidth to `hipMalloc`; `0-ULP` parity across `q4_aff_g64`, `q6_aff_g64`, `syav_iu8_wmma`, `nvfp4_swar`.
- **Cold-DRAM Rotating-Bank (`>= 256 MiB`):** `q4_aff_g64` (`lm_head`, `M=1`) **`198.0 GB/s`** (`87.6%` roof), `q6_aff_g64` (`lm_head`, `M=1`) **`174.6 GB/s`** (`77.3%` roof), `syav_iu8_wmma` (`M=2048`) **`19.03 TOPS`**; measured WMMA hardware roofline: `bf16` **`51.8–55.8 TFLOPS`**, `iu8` **`54.3–55.8 TOPS`** (`1.00×` BF16), `iu4` **`106.7 TOPS`** (`2.0×`).
- **End-to-End Multi-Round Strix Halo HIP Optimization (`gfx1151`, ROCm 7.1, strict alternating A/B):**
  - **`Flint-1.1-SiOQ-4.6bpw-gfx115x` (`HINT4`/`HINT8` + `Flint-DFlash2`):** `c=1` DFlash2 `T=0` **`134.65 tok/s`** (`+55.1%`, `0/1024` exact parity), `T=1.0` 3-seed code/chat **`107.72 / 92.77 tok/s`** (`+42.4% / +42.0%`), `c=4` **`195.62 tok/s`** (`+28.6%`), `pp2K / pp8K` **`2,499.4 / 1,907.3 tok/s`** (`+69.6% / +56.6%`), `65K/131K` needles PASS, `228`-item `quality_suite.py` **`142/228` (`62.3%`)**. Arbitrary LCP slicing in `.sioq-kv` delivers **`10.73×`** TTFT speedup on `12K` compaction (`7,824.6 → 729.2 ms`, `0/64` exact parity) and **`9.68×`** on `4K` exact prefix (`memcmp == 0`).
  - **`Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x` (built-in MTP `5 @ 0.55`):** `T=0` code/chat **`93.38 / 70.30 tok/s`** (`+15.3% / +7.4%`, `0`-byte parity), `T=1.0` 3-seed code/chat **`80.36 / 70.36 tok/s`** (`+15.4% / +8.9%`), `pp2K / pp8K` **`1,785.1 / 1,730.3 tok/s`** (`+13.1%` on `pp8K`), `32K` needle PASS (`1,531.5 tok/s`), `228`-item `quality_suite.py` **`195/228` (`85.5%`, `+3 pts`)**.
- **`engines/vulkan_tf` SiOQ v0.8 (`gfx1151`, Mesa RADV 26.0.8, Vulkan 1.4.335):**
  - Zero-copy `VK_EXT_external_memory_host` loads full 2-shard **`30.66 GiB`** `Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x` in **`864.92 ms`** (`35.4 GiB/s`, `0`-byte GPU BDA readback diff across 21 blocks).
  - All 11 SPIR-V modules pass `spirv-val --target-env vulkan1.3` (`0` errors); all 8 GEMVs (`Q4/Q6/Q8/HINT4/HINT8`) pass `max_err <= 1.67e-6` and `0-ULP` `M1 == M16` parity (`208.7 GB/s` cold-DRAM `Q6_g64`, `81.5%` LPDDR5X peak; `18.45 TFLOPS` FP16 WMMA).

### 5.3 Apple M5 Ultra Metal 4.1 NAX (80-Core)
- **GPU Parity Suite (`6/6 PASS`, `MTLMathModeSafe`):** `0-ULP` (`0/6,144` mismatches) on `P3` SWAR INT8, `c8w` row-slot invariance, L0 FP8 device vs register, and Direct-INT8 `SyAv t3`; E2E CPU encode <-> GPU `ring128_300` `max_abs_err = 7.15e-07`.
- **Trellis & Direct-INT8 Kernels:** `sioq_lane_ring128_300` `106.8 TF` cached (`833 GB/s` at `16r`), `sioq_syav_t3_int8` **`159.8 TOPS`** (`1.48×` vs FP16 trellis), `sioq_split_t4_int8` **`145.1 TOPS`**, `sioq_p3_uniform4_int8_striped` **`181.3 TOPS`** (`1,006 GB/s` at `16r`).
- **Tier-L0 Lossless Native Kernels:** `sioq_l0_fp8_device_r16` **`108.0 TF`** (`991 GB/s`), `sioq_l0_mxfp4_reg_r64` **`74.0 TF`**, `sioq_l0_nvfp4_reg` **`79.5 TF`** (`765 GB/s`).

### 5.5 SiOQ v0.9.0 Standardized Zero-Drain Kernels & Gate A5 Receipts (3-Silicon Hardware Verified)

All 5 standardized `v0.9.0` direct-`INT8` kernels (`k_sioq_act_rot_hwide_i8_tok`, `k_sioq_hi8_prefill_row`, zero-drain `k_sioq_hi4_prefill_row`, `k_sioq_pop25_prefill`, `k_sioq_pop25_decode`) were verified live on real silicon at `M=512, N=4096, K=4096` with exact bit-identical `0-ULP` parity (`0/8192` prefill mismatches, `0/128` decode mismatches, `max_i8_diff=0` Wide-FWHT):

| Hardware Tier / Backend | `HWIDE` Parity | `k_sioq_hi8_prefill_row` (`M=512 4096²`) | `k_sioq_hi4_prefill_row` (Zero-Drain) | `k_sioq_pop25_prefill` (`2.0 bpw`) | `POP25` Decode Parity |
|---|---|---|---|---|---|
| **Apple M5 Max** (Metal 4.1 NAX, `MTLMathModeSafe`) | `max_i8_diff=0` | `0/8192` (`0-ULP`) · **`62.16 TOPS`** | `0/8192` (`0-ULP`) · **`62.10 TOPS`** (`99.9%` of HI8!) | `0/8192` (`0-ULP`) · **`23.33 TOPS`** | `0/128` (`0-ULP`) |
| **Apple M5 Ultra** (Metal 4.1 NAX, `MTLMathModeSafe`, shared load) | `max_i8_diff=0` | `0/8192` (`0-ULP`) · **`43.99 TOPS`** | `0/8192` (`0-ULP`) · **`40.94 TOPS`** | `0/8192` (`0-ULP`) · **`41.84 TOPS`** | `0/128` (`0-ULP`) |
| **NVIDIA DGX Spark GB10** (CUDA `sm_121a` Tensor Core) | `max_i8_diff=0` | `0/8192` (`0-ULP`) · **`28.24 TOPS`** (`0.608 ms`) | `0/8192` (`0-ULP`) · **`10.17 TOPS`** (`1.689 ms`) | `0/8192` (`0-ULP`) · **`7.12 TOPS`** (`2.412 ms`) | `0/128` (`0-ULP`) |
| **AMD Strix Halo** (ROCm/HIP `gfx1151` `iu8` WMMA) | `max_i8_diff=0` | `0/8192` (`0-ULP`) · **`13.61 TOPS`** (`1.262 ms`) | `0/8192` (`0-ULP`) · **`10.71 TOPS`** (`1.604 ms`, `78.7%` of HI8!) | `0/8192` (`0-ULP`) · **`3.98 TOPS`** (`4.318 ms`) | `0/128` (`0-ULP`) |
| **Vulkan 1.3 Cooperative Matrix** (`vulkan/*.comp`) | `spirv-val` PASS | `scalar` + `VK_KHR_cooperative_matrix` PASS | `scalar` + `VK_KHR_cooperative_matrix` PASS | `spirv-val` PASS | `sioq_vulkan.c` ASan/UBSan PASS |

- **Gate A5 Cross-ABI Parity Audit (PASSED):** Canonical `-canonical-i8` (`HI8` + `HI4_ROW_U4` + `ROT_HWIDE` + `BF16`) and `-canonical-mxfp` (`FP6_E2M3` + `MXFP4` + `FP8_E4M3` with `0x80` bytes) repacked cleanly via `sioq_repack.py` across all 8 runtime ABIs (`nax`, `sm12x`, `gfx115x`, `xe2`, `sm90`, `cdna3`, `cdna4`, `rdna4`) with **bit-identical `weights_sha256`**, **`0-ULP` float32 dequant parity**, `Class A` static `act_mode` invariance, lossless `CDNA 3` `0x80 → 0x00` `E4M3FNUZ` scrub + exact `×2` scale re-bias, and fail-closed `sioq_export.py` static-graph export across all 6 NPU/ASIC targets (`ane-coreml`, `xdna2-aie`, `intel-npu-ov`, `hexagon-qnn`, `tpu-pallas`, `trainium2-neuron`; strictly rejecting `POP25`, `CPT_I8`, and `CPT_FP8`).

### 5.6 SiOQ v0.9.3 `Speed` / `Quality` / `Both` Metal 4.1 NAX Receipts (`Apple M5 Max`, `MTLMathModeSafe`, `0-ULP`)

All 8 prefill (`M=512, N=4096, K=4096`) and 4 decode (`M=1, N=4096, K=4096`, cached) Metal 4.1 NAX kernels in `metal/sioq_hi_kernels.metal` — including **TurboNAX** `k_sioq_pop25_prefill` (`32×32×128` direct `a_dev` + double-buffered `tg_w[2]` + branchless `uint64_t` 4-weight window) and the new `v0.9.3` `HSQ4`, `CPT-I8`, `CPT-I8+RM(1,3)`, and `PRQ-I8` kernels — were verified live via `build/sioq_v09_nax_bench` on Apple M5 Max with **100% bit-exact `0-ULP` parity** (`0/8192` prefill mismatches, `0/128` decode mismatches):

| Kernel (`metal/sioq_hi_kernels.metal`) | Mode / Bit Width | Prefill Parity (`0-ULP`) | Prefill `M=512 4096²` (`ms` / `TOPS`) | Decode Parity (`0-ULP`) | Decode `M=1 4096²` (cached) | Optimization Role (`--optimize`) |
|---|---|---:|---:|---:|---:|---|
| `k_sioq_hi8_prefill_row` | `HI8` (`8.0 bpw`) | `0/8192` | `0.189 ms` · **`91.00 TOPS`** | — | — | `8-bit` Speed / Quality / Both |
| `k_sioq_hsq4_unif_g8_prefill` / `_decode` | `HSQ4-Unif-G8` (`4.25 bpw`, `0`-LUT) | `0/8192` | `0.212 ms` · **`81.20 TOPS`** | `0/128` | **`19.0 µs`** | **`4-bit` Speed & Both** *(beats `HI4` `79.54 TOPS`)* |
| `k_sioq_hi4_prefill_row` | `HI4_ROW_U4` (`4.25 bpw`) | `0/8192` | `0.216 ms` · `79.54 TOPS` | — | — | `4-bit` v0.9.0 baseline |
| `k_sioq_pop25_prefill` / `_decode` **(TurboNAX)** | `POP25` (`2.0 bpw` / `2.5 bpw`) | `0/8192` | `0.231 ms` · **`74.43 TOPS`** *(**`3.19×`** vs v0.9.2)* | `0/128` | `70.1 µs` | **`2.5–3.0-bit` Speed** |
| `k_sioq_prq_i8_prefill_2b` / `_decode_2b` | `PRQ-I8` (`2.0 bpw`, antipodal 16-bit seed) | `0/8192` | `0.221 ms` · **`77.77 TOPS`** | `0/128` | **`30.6 µs`** *(**`2.6×`** vs `CPT-I8`)* | **`1.5–2.0-bit` Speed** |
| `k_sioq_cpt_i8_prefill_2b` / `_decode_2b` | `CPT-I8` (`2.0 bpw`, 64B zero-mean LUT) | `0/8192` | `0.253 ms` · **`67.85 TOPS`** | `0/128` | `79.9 µs` | **`1.5–3.0-bit` Quality & Both** *(+ `CurveTQ` `ROT_NONE`)* |
| `k_sioq_hsq4_g16_prefill` | `HSQ4-Gauss-G16-U4` (`4.25 bpw`) | `0/8192` | `0.305 ms` · **`56.37 TOPS`** | — | — | **`4-bit` Quality** |
| `k_sioq_cpt_i8_rm13_prefill_2p5b` | `CPT-I8 + RM(1,3)` (`2.5 bpw` plane) | `0/8192` | `0.340 ms` · **`50.55 TOPS`** | — | — | **`2.5-bit` Quality** *(runtime `+0.5b` companion plane)* |

### 5.4 NVIDIA Volta (`Tesla V100-PCIE-32GB`, `sm_70`, `900 GB/s` HBM2, `200 W` Cap, Non-P2P PCIe)
All 6 `sm_70` packs are pure **`SIOQ0001` v0.8.0** (`SIOQ_ABI_NV_SM70 = 6`, `4 KiB`-aligned, `0` `.safetensors` files), after 3 optimization rounds (`V1–V3`):

| Model (`SIOQ0001` `sm_70`) | Mode | `T=1.0` Code / Chat (3-seed) | `T=0` Code (Plain → Spec) | `pp2K / pp8K` (`tok/s`) | Concurrent Agg | Long-Ctx Needles | `quality_suite.py` (`228`) |
|---|---|---:|---:|---:|---:|---|---|
| **`Flint-1.1-SiOQ-L0-sm70`** + `Flint-DFlash2-SiOQ-5.2bpw-sm70` | TP1 (`1× V100`) | **`176.2 / 142.7`** | `160.7 →` **`220.8`** (`VM=6`) | **`4,398 / 3,704`** | **`365.5`** (`c=4`) | `65K 3/3` (`1,444`) · `250K 3/3` (`447`) | **`150/228`** (`65.8%`) |
| **`Flint-1.1-SiOQ-L0-sm70`** + `Flint-DFlash2-SiOQ-5.2bpw-sm70` | **TP2 (`2× V100`)** | **`170.0 / 150.1`** | `181.5 →` **`206.3`** (`VM=6`) | **`4,865 / 4,340`** | **`378.7`** (`c=4`) | `65K 3/3` (`2,115`) · `250K 1/1` (`702`) | **`150/228`** (`65.8%`) |
| **`Qwen4-35B-A3B-SiOQ-7.6bpw-sm70`** (built-in MTP) | TP1 (`1× V100`, up to `512K` ctx) | **`94.33 / 75.82`** | **`97.37 / 71.66`** (`c/ch`) | **`1,262 / 1,210`** | **`146.5`** (`c=4`) | `57K 3/3` (`1,188 tok/s`) | **`196/228`** (`86.0%`; `97/100` GSM8K, `20/20` IF, `8/8` LC) |
| **`Qwen4-35B-A3B-SiOQ-7.6bpw-sm70`** (built-in MTP) | **2× DP (`2× V100`)** | `94.33 / 75.82` / GPU | `97.37 / 71.66` / GPU | `1,262 / 1,210` / GPU | **`292.9`** (`c=8`, `2.00×`) | `57K 3/3` | **`196/228`** (`86.0%`) |
| **`Inkling-2-Mini-SiOQ-L0-sm70`** + `Inkling-2-Mini-DFlash2-SiOQ-L0-sm70` | TP1 (`1× V100`, up to `128K` ctx) | **`39.07 / 37.14`** | **`43.03 / 36.72`** (`c/ch`) | **`743 / 837`** | **`47.4`** (`c=4`) | `55.7K 3/3` (`659 tok/s`) | **`186/228`** (`81.6%`; `85/100` GSM8K, `74/100` MMLU, `8/8` LC) |
| **`Inkling-2-Mini-SiOQ-L0-sm70`** + `Inkling-2-Mini-DFlash2-SiOQ-L0-sm70` | **2× DP (`2× V100`)** | `39.07 / 37.14` / GPU | `43.03 / 36.72` / GPU | `743 / 837` / GPU | **`94.4`** (`c=4`, `1.99×`) | `55.7K 3/3` | **`186/228`** (`81.6%`) |

---

## 6. Trellis Quantizer SNR, Offline `HINT` Codec Gate & Lossless Packers

### 6.1 Quarter-Step Trellis SNR (`N(0, 1)`, 4-Op `half2` Codebook, `100%` Exact Ring Closure)

| Rate (`bpw`) | Pattern | `12b` Open | `12b` `ring128` | `16b` Open | `16b` `ring128` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2.00` | `{2,2,2,2}` | `11.36 dB` | `11.07 dB` | `11.97 dB` | `11.49 dB` |
| `2.50` | `{2,3,2,3}` | `14.41 dB` | `14.13 dB` | `14.98 dB` | `14.47 dB` |
| `3.00` | `{3,3,3,3}` | `17.37 dB` | `17.11 dB` | `17.95 dB` | `17.50 dB` |
| `3.50` | `{3,4,3,4}` | `19.97 dB` | `19.73 dB` | `20.90 dB` | `20.47 dB` |
| `4.00` | `{4,4,4,4}` | `22.82 dB` | `22.63 dB` | `23.80 dB` | `23.44 dB` |

- **Offline `sioq_hint_eval.py` Codec Gate (Real Model Weights):**
  - On `Qwen4-35B-A3B` BF16 dense projections: `HINT6_G128` (`6.125 bpw`) reaches `31.54–31.68 dB` (`lm_head` `ΔKL = +0.000139` vs `Q6_g64`), and `HINT4_U4_LINEAR` (`4.375 bpw`) reaches `21.25–21.30 dB` (`+0.56–0.61 dB` over `Q4_g64` at `-2.8%` bytes).
  - On `GLM-5.3-Flash` real weights: `HINT6_G128` reaches `31.53–31.57 dB` (`ΔKL = 0.000000`), beating `HINT6_ROW` by `+2.5–5.1 dB`.
  - On `Flint-1.1` BF16 `lm_head`: `Q6_g64` (`KL = 0.0224`) decisively beats `HINT6_ROW` (`0.0525`) and `HINT6_G128` (`0.0720`), validating the mandatory per-model offline KL gate before repacking.

### 6.2 GPU `12`-Bit Viterbi Encoder, `UE8M0` Compression & Cold NVMe Engram
- **80-Core Apple M5 Ultra GPU Viterbi Encoder:** `3.00b open_seg` **`303.6 M steps/s`** (`27.4 min` E2E for `304.4B` MoE), `4.00b open_seg` **`347.0 M/s`**, `ring128` `100%` closed rings (`174.1–195.2 M/s`).
- **`UE8M0` Top-3 + Prefix-Masked Popcount (`4,640` real `F8_E8M0` tensors):** **`28.16%`** (`-71.84%`, `-11.37 GiB` lossless, `0` bit errors, `2.35 GB/s` decode).
- **Dual-State Row-Framed `tANS` on `189 GiB` Engram Tables:** **`83.3–83.4%`** (`-30.47 GiB` lossless), `48`-row decode `24.2 µs`, `0` bit errors; cold `F_NOCACHE` NVMe `QD=8` `581.3 µs` median (`6.1×` faster than `QD=1`).
