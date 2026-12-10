# SiOQ v0.8.1 Cross-Silicon Verification & Benchmark Receipts

All measurements below were collected directly on production hardware tiers across **Apple Silicon** (`Apple M5 Ultra 512 GiB` / `256 GiB` Metal 4.1 NAX, `Apple M5 Pro 64 GiB` Metal 4.1 NAX, `Apple M3 Ultra 512 GiB` Metal 3.2 SIMD), **NVIDIA Blackwell Edge** (`NVIDIA DGX Spark GB10 128 GiB`, CUDA `sm_121a`), and **AMD RDNA 3.5** (`AMD Strix Halo 128 GiB`, ROCm/HIP `gfx1151`).

- **Build flags:** `-O3 -std=c11 -Wall -Wextra -Werror` (`0` compiler warnings, `0` linker warnings)
- **Sanitizers & CI:** All 6 C99 unit test binaries pass `-fsanitize=address,undefined` with `0` errors and `0` leaks; `test_spec_sync.py`, `test_planner_and_convert.py`, all 3 shared Zig modules (`sioq_loader.zig`, `siokv_cache.zig`, `sam_lookup.zig`), and `privacy_check.py` pass with `0` errors.
- **Measurement Protocol:** Strict alternating `A-B-B-A` benchmarking with `0`-byte greedy speculative parity (`plain == drafted`, `c=1 == c=N`, `resumed == fresh`), thermal-throttle verification (`0%` capping), and local NVMe serving (`0` network storage reads). Fleet-wide `T=1.0` sweeps use 3 seeds (`101, 202, 303`) with each model card's recommended sampling parameters (`max_tokens=256`); quality accuracy uses TensorFold's `228`-item `quality_suite.py` (`digest=cb6d38c977a7`, `T=0`, breakdown `gsm8k/100`, `mmlu/100`, `instructions/20`, `long_context/8`).

---

## 1. SiOQ v0.8.1 Cross-Silicon Summary Matrix

| Model | Hardware Tier | SiOQ Recipe / Runtime | `T=1.0` Decode `c=1` (`code / chat`, tok/s) | `T=0` Decode (`c=1` / `c=N`, tok/s) | Prefill `pp2K / pp8K / pp32K` (tok/s) | `228`-Item `quality_suite` (`gsm8k/mmlu/if/lc`) | KL (Exact FP64 & Baseline Scope) | Top-1 |
|---|---|---|---:|---:|---:|---:|---|---:|
| **`Qwen/Qwen4-35B-A3B`** | NVIDIA DGX Spark GB10 (128 GiB, `sm_121a`) | `E2M3` 6.25b dense + `NVFP4` MoE/MTP + `FP4-KV` + v0.8.1 Fused Shared-in-MoE | **`104.40 / 91.43`** | **`115.77` / `222.25` wall (`250.88` sum)** | **`3,543 / 3,569 / 3,416`** | **`202 / 228 (88.6%)`** (`97/77/20/8`) | `0.0000192` *(proxy: `E2M3` `lm_head` vs BF16, `V=248K`)* | **`100.0%`** *(`lm_head`)* |
| **`Qwen/Qwen4-35B-A3B`** | AMD Strix Halo (128 GiB, `gfx1151`) | `Q6_g64` dense + `Q4_g64` MoE/MTP + 4-head WMMA FlashAttn + auto `Q8` KV | **`86.11 / 73.55`** *(v0.8, 3-seed)* | **`84.08–89.53` / `142.25` wall (`166.11` sum)** | **`1,779 / 1,973 / 1,789`** | **`186 / 228 (81.6%)`** (`95/63/20/8`) | `0.0001602` *(proxy: `Q6_g64` `lm_head` vs BF16, `256` samples; `33.1 dB` SQNR)* | **`95.31%`** *(`244/256` `lm_head`)* |
| **`RecursiveSI/flint-v1.1`** | NVIDIA DGX Spark GB10 (128 GiB, `sm_121a`) | Lossless `NVFP4` `.sioq` + `NVFP4` DFlash2 + Dual-TC `Q8_g32` KV (`250K`: `36.32 tok/s`) | **`110.40 / 110.87`** *(3-seed)* | **`145.9` json (`171.0` `VM=8`) / `209.0` (`306.0` shared)** | **`3,847 / 3,493 / 2,557`** | **`147 / 228 (64.5%)`**† (`73/52/14/8`; `93.6%` completed; 20-tool: `0/20` err) | `PP 0.004730` / `M1 0.014883` *(full 49L vs official NVFP4 FP32-act, 18 tok)* | **`100.0%`** *(5/5 top-5 PP)* |
| **`RecursiveSI/flint-v1.1`** | AMD Strix Halo (128 GiB, `gfx1151`) | `Q6_g64` dense + `Q4_g64` MoE `.sioq` + `BM=64` MoE `iu8` WMMA + `Q8_g32` KV | **`78.94 / 66.25`** *(3-seed)* | **`75.2` mean (`110.1` edit) / `144.1` (`c=4`)** | **`1,493 / 1,212 / 724`** | **`144 / 228 (63.2%)`**† (`70/52/14/8`; `94.1%` completed; 20-tool: `19/20` `0` err) | `M1 0.140301` / `PP 0.114551` *(full 49L vs full BF16, 18 tok)* | **`100.0%`** *(4/4 top-4)* |
| **`thinkingmachines/Inkling-2-Mini`** | Apple M5 Pro (64 GiB, Metal 4.1 NAX) | `Q6_g64` NAX trunk `.sioq` + `NVFP4/MXFP8` MoE + `Q8_g32` Global-8 KV (`256K×4`) | **`43.91 / 44.55`** *(3-seed; `52.3` chat `β=0.85`)* | **`72.1` code (`57.5` chat) / `211.2` (`229.1` steady)** | **`956.7 / 923.9 / 397.8`** *(R2 32K)* | **`181 / 228 (79.4%)`**† (`85/70/18/8`; `93.3%` completed; 110/110 contracts, 256K 3/3) | `0.002431` *(full model vs official `ed40e7da`, 95 pos; `Q8` KV `Δ=+0.000138`)* | **`97.89%`** |
| **`Amazon-FMR/Ergo`** | Apple M5 Ultra (512 GiB, Metal 4.1 NAX) | `SiOQ-v0.7` (`TFP6`/`SIOQ7DN1` + `Q6_g64` NAX + `Q8` KV) + v0.8 `ANE=1` + `SamLookup` | **`33.48 / 30.90`** *(3-seed)* | **`46.69` 4-wkld (`38.00` edit) / `59.54` (`c=4`)** | **`473.1` / `487.2` (`pp4K`) / `305.5`** | **`102 / 228 (44.7%)`**‡ raw (`1/89/12/0`; `94/100` GSM8K & `8/8` LC after `<ctrl100>` EOS strip) | **`0.034176`** *(full model vs unquantized BF16 Gold, `65,472` tok)* | **`95.26%`** *(`99.86%` top-5)* |
| **`thinkingmachines/Inkling-2-Small`** | Apple M5 Ultra (512 GiB, Metal 4.1 NAX) | `Q6_g64` NAX trunk `.sioq` + `NVFP4/MXFP8` MoE + `Q6_g64` `dspark-q6.sioq` | **`43.98 / 31.03`** *(v0.8, 3-seed)* | **`39.19` 4-wkld (`49.74` edit) / `52.45` (`c=4`)** | **`559.6` / `554.2` (`pp4K`) / `507.6` (`41K`)** | **`203 / 228 (89.0%)`** (`95/80/20/8`; 82/82 contracts, 64K + Vision) | `0.004473` mean / `0.000022` med *(full model vs ModelOpt Stock, `2,711` tok)* | **`98.12%`** *(`2,660/2,711`)* |
| **`zai-org/GLM-5.3-Flash`** | Apple M5 Ultra (256 GiB, Metal 4.1 NAX) | `4b/8b` mixed + intact `8b` `kv_b_proj` + `DFlash2 Q4` + Correlated Gumbel (`β=1.0`) | **`101.14 / 88.90`** *(warm)* / `89.50 / 83.70` *(cold)* | **`99.32` code (`95.12` chat) / `108.44` (`c=3`)** | **`2,037.4`** *(`pp4.5K`)* | **`206 / 228 (90.4%)`** (`96/82/20/8`; 16,778-tok PPL vs BF16) | `0.0387` med / `0.1981` mean (`oQ4e-hq`) · `0.0527` med (`SiOQ-4b8b`) *(full model vs BF16, 32 prompts)* | **`75.0%`** / **`84.4%`** |
| **`deepseek-ai/DeepSeek-V4.1-Flash`** | Apple M3 Ultra (512 GiB, Metal 3.2 SIMD) | Official FP8+MXFP4 + NVMe `tANS` Engram prefetch + `DSpark` (`β=0.8`) + wide SIMD | **`43.32 / 38.94`** *(warm)* / `41.08 / 35.98` *(cold)* | **`56.33` code (`46.56` chat) / `71.76` (`c=4`)** | **`379.5 / 462.2 / 515.1`** *(`4K/8K/16K`)* | **`213 / 228 (93.4%)`** (`96/89/20/8`; Vision + 0-B parity PASS) | `0.0000` *(untouched release)* · `0.0119` (`L0-nax`) · `0.0124` (`2.9bpw-nax`) *(44 prompts, `129K` vocab vs release)* | **`100.0%`** / **`97.7%`** |

*† `quality_suite.py` enforces a fixed `512`-token completion cap per item. On always-on reasoning checkpoints (`Flint-1.1` GB10: `71` unclosed `<think>` cutoffs; `Flint-1.1` Strix Halo: `76` cutoffs) and `Inkling-2-Mini` (`34` cut-at-512 items even with `enable_thinking=false`), truncated items are scored as misses. Accuracy on completed/parsed items is **`147/157 (93.6%)`** (`Flint-1.1` GB10: `73/73` GSM8K, `52/62` MMLU, `14/14` IF, `8/8` LC), **`144/153 (94.1%)`** (`Flint-1.1` Strix Halo: `70/72` GSM8K, `52/59` MMLU, `14/14` IF, `8/8` LC), and **`181/194 (93.3%)`** (`Inkling-2-Mini`: `85/86` GSM8K, `70/80` MMLU, `18/20` IF, `8/8` LC).*  
*‡ On `Ergo`, the OpenAI server response included the literal `<ctrl100>` EOS control token at the end of outputs, causing `quality_suite.py`'s last-number extractor to read `100` on `98/100` GSM8K and `8/8` long-context items (and tripping trailing-format checks on `8/20` instruction items). Stripping `<ctrl100>` from the exact saved completions yields **`94/100` GSM8K**, **`89/100` MMLU**, and **`8/8` (100%) long-context** (`>= 203/228` once `<ctrl100>` is stripped on the server).*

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
- **v0.8.1 Live Serving (`Apple M5 Ultra 256 GiB`, `4b/8b` mixed + intact `8b` `kv_b_proj` + `DFlash2 Q4` + Correlated Keyed Gumbel `β=1.0` + script-range Q4 draft vocab):** `CODE_T0` **`99.32 tok/s`** (`+14.0%`), `CHAT_T0` **`95.12 tok/s`** (`+13.0%`), `CODE_T1` **`89.50` cold / `101.14` warm** (`+10.4% / +24.8%`), `CHAT_T1` **`83.70` cold / `88.90` warm** (`+9.8% / +16.6%`), `c=3` **`108.44 tok/s`** (`+10.1%`), `pp4.5K` **`2,037.4 tok/s`**, `0`-byte parity across all arms.

---

## 5. Cross-Silicon Kernel Microbenchmarks (Metal 4.1 NAX, CUDA `sm_121a`, HIP `gfx1151`)

### 5.1 NVIDIA Blackwell Edge (`DGX Spark GB10`, `sm_121a`, `238 GB/s` DRAM peak)
- **Zero-copy `mmap` (`4 KiB`) + `64 MiB`-chunked `cudaMalloc`:** `235.6 GB/s` (`99.0%` DRAM peak) vs `161.2 GB/s` `cudaHostRegisterMapped` (`+46.1%`); `0-ULP` parity across `mxfp4_preshift_int8`, `nvfp4_decode`, `e2m3_decode`, `syav_int8`, `FWHT-128+INT8`.
- **Cold-DRAM Rotating-Bank (`>= 256 MiB`):** `nvfp4_decode` (`lm_head`, `M=1`) **`233.7 GB/s`** (`98.2%` roof), `e2m3_decode` (`lm_head`, `M=1`) **`210.7 GB/s`** (`88.5%` roof), Dual-TC `Q8_g32` FlashDecode **`229.2 GB/s`** (`97.4%` roof), `syav_int8_t3` (`M=2048`) **`48.72 TOPS`**.

### 5.2 AMD RDNA 3.5 (`Strix Halo`, `gfx1151`, `226 GB/s` peak)
- **Zero-copy `mmap` (`4 KiB`) + `hipHostRegisterMapped`:** `< 0.7–0.9 s` load at identical bandwidth to `hipMalloc`; `0-ULP` parity across `q4_aff_g64`, `q6_aff_g64`, `syav_iu8_wmma`, `nvfp4_swar`.
- **Cold-DRAM Rotating-Bank (`>= 256 MiB`):** `q4_aff_g64` (`lm_head`, `M=1`) **`198.0 GB/s`** (`87.6%` roof), `q6_aff_g64` (`lm_head`, `M=1`) **`174.6 GB/s`** (`77.3%` roof), `syav_iu8_wmma` (`M=2048`) **`19.03 TOPS`**; measured WMMA hardware roofline: `bf16` **`51.8–55.8 TFLOPS`**, `iu8` **`54.3–55.8 TOPS`** (`1.00×` BF16), `iu4` **`106.7 TOPS`** (`2.0×`).

### 5.3 Apple M5 Ultra Metal 4.1 NAX (80-Core)
- **GPU Parity Suite (`6/6 PASS`, `MTLMathModeSafe`):** `0-ULP` (`0/6,144` mismatches) on `P3` SWAR INT8, `c8w` row-slot invariance, L0 FP8 device vs register, and Direct-INT8 `SyAv t3`; E2E CPU encode <-> GPU `ring128_300` `max_abs_err = 7.15e-07`.
- **Trellis & Direct-INT8 Kernels:** `sioq_lane_ring128_300` `106.8 TF` cached (`833 GB/s` at `16r`), `sioq_syav_t3_int8` **`159.8 TOPS`** (`1.48×` vs FP16 trellis), `sioq_split_t4_int8` **`145.1 TOPS`**, `sioq_p3_uniform4_int8_striped` **`181.3 TOPS`** (`1,006 GB/s` at `16r`).
- **Tier-L0 Lossless Native Kernels:** `sioq_l0_fp8_device_r16` **`108.0 TF`** (`991 GB/s`), `sioq_l0_mxfp4_reg_r64` **`74.0 TF`**, `sioq_l0_nvfp4_reg` **`79.5 TF`** (`765 GB/s`).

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
