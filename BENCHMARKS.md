# SiOQ First-Hand Verification & Benchmark Receipts

All measurements below were collected directly on **Apple M5 Ultra (80-core NAX, 512 GiB unified memory, Metal 4.1)** and **Apple M3 Ultra (80-core SIMD, 512 GiB unified memory, Metal 3.2)** across production **DeepSeek-V4.1-Flash** and **GLM-5.3-Flash** checkpoints.

- **Build flags:** `-O3 -std=c11 -Wall -Wextra -Werror` (`0` compiler warnings, `0` linker warnings)
- **Sanitizers:** All C unit test binaries pass `-fsanitize=address,undefined` with `0` errors and `0` leaks.

---

## 1. Live 5-Way Shootout — DeepSeek-V4.1-Flash (Apple M5 Ultra, 512 GiB)

*Same serving engine, same 44 evaluation prompts, full `129,280`-vocabulary KL divergence, built-in `DSpark` speculative decoding enabled, `--parallel 8 --context 65536`:*

| Checkpoint / Format | Weight Scheme | Wired GPU RAM | KL vs Release (mean / med) | KL vs `SiOQ-L0` (mean / med) | Top-1 vs Release (HC70 flips) | `sparkDash` 20-Cell GM (`c=1 / c=4 / c=16`) | Prefill `4K / 8K / 16K` (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Official Release (`orig`)** | Release FP8 + MXFP4 (`A8` act) | 291.0 GiB | `0.0000` / `0.0000` | — | `100.0%` (`0/42`) | `119.61` (`88.7 / 120.2 / 179.8`) | `1,228 / 1,410 / 1,514` |
| **`SiOQ-L0-nax`** | Lossless MXFP4 + FP8 (`A16` BF16 act)* | **282.1 GiB** | `0.0119` / `0.0007` | `0.0000` / `0.0000` | `97.7%` (`0/42`) | **`148.44`** (`97.1 / 157.5 / 213.5`) | **`3,052 / 3,732 / 4,147`** |
| **`SiOQ-2.9bpw-nax`** | Mixed 15% FP4 / 25% 3b / 60% 2.5b (`2.86 bpw`) | 210.1 GiB | **`0.0124`** / **`0.0010`** | **`0.0217`** / **`0.0012`** | `97.7%` (`0/42`) | **`103.05`** (`62.5 / 106.9 / 146.3`) | `1,584 / 1,798 / 1,919` |
| **`FITQ-t3` (`.fitq` v1.0)** | Uniform `3.00 bpw` trellis (`B=8`, INT8 prefill) | **206.8 GiB** | `0.0387` / `0.0038` | `0.0257` / `0.0044` | **`100.0%`** (`0/42`) | `76.57` (`47.0 / 75.0 / 126.2`) | **`1,900 / 2,260 / 2,480`** |
| **`TFQ5-3b` (`.tffp5` v5)** | Uniform `3.00 bpw` Weyl16 trellis (`B=32`) | 212.1 GiB | `0.0372` / `0.0048` | `0.0360` / `0.0061` | `97.7%` (`1/42`) | `68.65` (`55.1 / 82.8 / 54.2`) | `788 / 944 / 1,042` |

*\*Note: `SiOQ-L0-nax` preserves 100% of release weights (`0` bits lost) and evaluates with full BF16 (`A16`) activations instead of dynamic FP8 (`A8`), producing `0.0007` median KL and `0/42` high-confidence flips against `orig`.*

### Merged Engine Receipts on Apple M5 Ultra (`SiOQ-L0-nax`)
- **Cold 8,192-token TTFT:** **`2.250 s`** (`~3,640 tok/s`, **-28.54%** vs `3.149 s` pre-merge, bit-identical output hash).
- **Concurrent decode (`c=8` steady):** **`173.1 tok/s`**.
- **High-concurrency structured decode (`c=64`):** **`814.7 tok/s`**.
- **Cold 63K prefill (`Exact` / opt-in `A8`):** **`3,698.5 tok/s`** (`17.01 s`) / **`4,319.7 tok/s`** (`14.56 s`), **`13.35 ms`** cached 17K TTFT (`1.28M tok/s`).
- **Official `community-v2` exact speculative decoding (`20/20` bit-exact `token_sha` vs `--serial`):**
  - `--serial`: `47.30` (`code T=1`), `47.18` (`chat T=1`), `50.09` (`code T=0`), `48.14` (`chat T=0`) tok/s
  - Built-in `DSpark`: **`100.88`** (`2.13×`), **`71.96`** (`1.53×`), **`113.72`** (`2.27×`), **`82.05`** (`1.70×`) tok/s
  - Standalone `DSpark-GGUF` (MIT): **`101.37`** (`2.14×`), **`72.92`** (`1.55×`), **`111.14`** (`2.22×`), **`82.32`** (`1.71×`) tok/s
  - `AngelSlim/DFly2-B6` (Apache-2.0): `88.67` (`1.87×`), `63.47` (`1.35×`), `99.94` (`2.00×`), `68.28` (`1.42×`) tok/s

---

## 2. Cross-Generation Apple Silicon Portability — Apple M3 Ultra (Metal 3.2 SIMD, Zero NAX)

Running the **exact same `SiOQ-L0-nax` weight pack** on **Apple M3 Ultra (512 GiB, `applegpu_g15`, Metal 3.2 SIMD, zero NAX)** with full NVMe Engram active:

| Metric | Measured Result (`SiOQ-L0-nax` on Apple M3 Ultra) |
| :--- | :--- |
| **Wired GPU RAM** | **`281.7 GiB`** |
| **`sparkDash` 20-Cell GM** | **`83.83 tok/s`** |
| **Concurrency Scaling (`c=1 / c=4 / c=8 / c=16`)** | `60.24 / 86.10 / 93.38 / 111.51 tok/s` |
| **Structured `c=16` Throughput** | **`152.0 tok/s`** |
| **Streaming Prefill (`4K / 8K / 16K`)** | `379.5 / 462.2 / 515.1 tok/s` |

---

## 3. Router-Histogram-Guided `2.9bpw` Mixed-Tier MoE Banks

Measured across `1,342,152` tokens (`166,343,760` expert picks across `[40][384]` experts on `DeepSeek-V4.1-Flash`):

- **Router Skew:** Mean Gini **`0.7518`** — top `10%` of experts handle **`59.79%`** of picks, top `25%` handle **`83.14%`**, top `50%` handle **`96.69%`**, and `2,267` experts have zero picks.
- **Equal-Byte 3-Tier Allocation (`15%` lossless `MXFP4` + `25%` `3.00 bpw` trellis + `60%` `2.50 bpw` trellis):**
  - **Storage rate:** **`2.86–2.89 bpw`** (`189 GiB` `.sioq` + `10 GiB` non-expert, **`210.1 GiB`** wired on a 256 GiB machine).
  - **Active token-weighted precision:** **`3.54–3.83 bpw`**.
  - **Router-weighted SNR vs uniform 2.90 bpw:** **`21.31 dB`** vs **`16.43 dB`** uniform EXL3 (**`+4.87 dB`** at equal bytes).
  - **Real 4-layer mixed-bank pack verification:** `4,608` verified 32-byte `sioq_expert_tier_entry_t` descriptors, `CRC32C PASS`, `16 KiB` page-aligned.

---

## 4. `GLM-5.3-Flash` (`SiOQ-4b8b-nax`, 256 GiB Class) vs True Unquantized BF16 Reference

Quantized directly from the unquantized `598.54 GiB` `zai-org/GLM-5.3-Flash-BF16` checkpoint in **`38.61 min`** on 80-core Apple M5 Ultra (`179.54 GiB` on disk, **`186.3 GiB`** wired at `ctx=131072, parallel=3`, `CRC32C PASS` on `113/113` `.sioq` tensors):

- **Allocation:** `8-bit/64` WLS across all `531` non-expert linear weights (`45.31 dB` `wSNR`) + top-16 sensitivity MoE `down_proj` layers (`45.52–45.70 dB` `wSNR`), paired with `4.00 bpw` `open_seg` + `2D FWHT-128` + GPU Hessian Proximal Viterbi (`22.64–22.68 dB` raw SNR / up to **`25.34 dB` `H_wSNR`**) across the remaining `113` MoE expert tensors.
- **16,778-Token 4-Domain Teacher-Forced Perplexity vs True BF16 (`1.065356` NLL / `2.9019` PPL):**
  - **`SiOQ-4b8b-nax`:** **`1.065575` NLL (`ΔNLL = +0.000219`, `2.9025` PPL, `ΔPPL = +0.0006`)**
  - **`7.8×`** smaller `ΔNLL` than `oQ4e-m5u256-hq` (`+0.001704`)
  - **`19.0×`** smaller `ΔNLL` than `oQ4e-mtp-oq071` (`+0.004153`)
  - **`125.0×`** smaller `ΔNLL` than `MLX-4bit-MTP` (`+0.027373`)
- **Full `154,880`-Vocab KL vs BF16 (32 prompts):** `median_kl = 0.0527`, `top1_agree = 84.38%` (`27/32`), `logit_mae = 0.453`, **`16/16` (`100%`)** deterministic task accuracy.
- **Live Serving (`ctx=131072, parallel=3`, `48/48` `alone` & `16/16` `serial` exact):**

| Mode / Drafter | Wired GPU RAM | Cold `2,570`t TTFT / Decode | `code T=1` (`c=1` / `c=3` steady) | `chat T=1` (`c=1` / `c=3` steady) | `code T=0` (`c=1` / `c=3` steady) | `chat T=0` (`c=1` / `c=3` steady) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--no-drafts`** | **`186.3 GiB`** | `1.827 s` (`1,406 tok/s`) / `41.8` | `41.4` / `79.5` | `41.4` / `80.2` | `42.5` / `107.0` | `42.6` / `107.8` |
| **Built-in `MTP`** | **`186.3 GiB`** | `1.830 s` (`1,404 tok/s`) / **`127.4`** | `71.0` / `90.8` | `53.8` / **`88.4`** | `66.5` / **`138.4`** | `56.7` / **`125.6`** |
| **`DFlash2` (`4-bit`)** | **`186.3 GiB`** | `1.830 s` (`1,404 tok/s`) / **`119.6`** | **`85.8`** / **`92.9`** | **`57.9`** / `88.5` | **`82.7`** / `120.7` | **`59.9`** / `109.4` |

---

## 5. Metal 4.1 NAX Kernel Microbenchmarks (Apple M5 Ultra, 80-Core)

### 5.1 GPU Parity Suite (`6/6 PASS`, `MTLMathModeSafe`, Metal 4.1)

| Test | Shape / Scope | Result | Error / Mismatches |
| :--- | :--- | :---: | :---: |
| **P3 Uniform-4b SWAR INT8 vs CPU** | `48 × 128 × 512` (`int8 × u4 -> int32 -> fp32`) | **PASS (0-ULP)** | `0 / 6,144` bit mismatches |
| **`c8w` Row-Slot Invariance (`ring128 3.00b`)** | `M ∈ {16..128}`, arbitrary `row_offset`, 4-SG Split-K | **PASS (0-ULP)** | `0 / 96` slot mismatches |
| **L0 FP8 Device vs Register Parity** | `32 × 64 × 256` (`metal_fp8_e4m3_format` vs `half` reg) | **PASS (0-ULP)** | `0 / 2,048` bit mismatches |
| **Direct-INT8 `SyAv t3` vs Reference** | `48 × 128 × 512` (`int8 × int8 -> int32`) | **PASS (0-ULP)** | `0 / 6,144` bit mismatches |
| **Fused `RotAddNorm` (FWHT-128 + RMSNorm + INT8)** | `8 × 512` vs CPU `sioq_fwht128_1d_signed` | **PASS** | `max_abs_err = 0.000973` |
| **CPU Trellis Encode <-> GPU `ring128_300` E2E** | `16 × 32 × 512`, encode + stripe pack | **PASS** | `max_abs_err = 7.15e-07` |

### 5.2 Trellis & Direct-INT8 Kernels (`16r / 32r / 64r`, 7 runs)

| Kernel | `bpw` | Mode | `16r` Med / Best (`GB/s`) | `32r` Med / Best (`GB/s`) | `64r` Med / Best (`GB/s`) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`sioq_lane_ring128_200`** (FP16 trellis) | `2.00` | Cached / Streamed | `76.5 TF` / `74.7 TF` (`584 GB/s`) | `99.7 TF` / **`96.3 TF`** (`376 GB/s`) | **`108.2 TF`** / `91.4 TF` |
| **`sioq_lane_ring128_300`** (FP16 trellis) | `3.00` | Cached / Streamed | `76.5 TF` / `71.1 TF` (**`833 GB/s`**) | `97.3 TF` / **`90.9 TF`** (`533 GB/s`) | **`106.8 TF`** / `88.2 TF` |
| **`sioq_lane_ring128_400`** (FP16 trellis) | `4.00` | Cached / Streamed | `78.9 TF` / `60.0 TF` (**`938 GB/s`**) | **`98.4 TF`** / `88.1 TF` (`688 GB/s`) | `92.6 TF` / `87.4 TF` |
| **`sioq_syav_t3_int8`** (Direct-INT8 trellis) | `3.00` | Cached compute | — | — | **`159.8 TOPS`** (`1.48×` vs FP16 trellis) |
| **`sioq_p3_uniform4_int8_striped`** | `4.03` | Cached / Streamed | `170.2 TOPS` / `64.4 TOPS` (**`1,006 GB/s`**) | **`181.3 TOPS`** / **`124.9 TOPS`** (`976 GB/s`) | `173.5 TOPS` / `111.9 TOPS` |

### 5.3 Tier-L0 Lossless Native Kernels (`16r / 32r / 64r`, 7 runs)

| Kernel | Mode | `16r` Med (`GB/s`) | `32r` Med (`GB/s`) | `64r` Med (`GB/s`) |
| :--- | :--- | :---: | :---: | :---: |
| **`sioq_l0_fp8_device_r16`** | Cached / Streamed | `100.8 TF` / `31.7 TF` (**`991 GB/s`**) | `99.2 TF` / `56.3 TF` (`880 GB/s`) | **`108.0 TF`** / **`72.4 TF`** |
| **`sioq_l0_mxfp4_reg_r64`** | Cached / Streamed | `48.5 TF` / `36.9 TF` (`576 GB/s`) | **`74.0 TF`** / **`57.8 TF`** (`+46%` vs device) | `65.5 TF` / **`58.9 TF`** (`+35%`) |
| **`sioq_l0_nvfp4_reg`** | Cached / Streamed | `53.4 TF` / `48.9 TF` (**`765 GB/s`**) | **`79.5 TF`** / **`72.1 TF`** (`563 GB/s`) | `70.5 TF` / `66.8 TF` |

---

## 6. Trellis Quantizer SNR, GPU Viterbi Encoder & Lossless Packers

### 6.1 Quarter-Step Trellis SNR (`N(0, 1)`, 4-Op `half2` Codebook, `100%` Exact Ring Closure)

| Rate (`bpw`) | Pattern | `12b` Open | `12b` `ring128` | `16b` Open | `16b` `ring128` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2.00` | `{2,2,2,2}` | `11.36 dB` | `11.07 dB` | `11.97 dB` | `11.49 dB` |
| `2.50` | `{2,3,2,3}` | `14.41 dB` | `14.13 dB` | `14.98 dB` | `14.47 dB` |
| `3.00` | `{3,3,3,3}` | `17.37 dB` | `17.11 dB` | `17.95 dB` | `17.50 dB` |
| `3.50` | `{3,4,3,4}` | `19.97 dB` | `19.73 dB` | `20.90 dB` | `20.47 dB` |
| `4.00` | `{4,4,4,4}` | `22.82 dB` | `22.63 dB` | `23.80 dB` | `23.44 dB` |

- **Router-Weighted Hessian `LDL^T` / Block-GPTQ (`256 × 512`, correlated MoE activations):**
  - `12b open_seg @ 2.00 bpw`: `16.73 dB wSNR` (**`+5.29 dB`**, `proxy_mse_ratio = 0.2956`)
  - `12b ring128 @ 2.50 bpw`: `19.72 dB wSNR` (**`+5.55 dB`**, `proxy_mse_ratio = 0.2788`)
  - `16b ring128 @ 3.00 bpw`: `23.18 dB wSNR` (**`+5.73 dB`**, `proxy_mse_ratio = 0.2675`)

### 6.2 GPU `12`-Bit TG-Resident Viterbi Trellis Encoder (80-Core Apple M5 Ultra)

| Config | Throughput (`M steps/s`) | Verified SNR | Closed Rings | Full `304.4B` MoE Encode |
| :--- | :---: | :---: | :---: | :---: |
| **`3.00b open_seg` (1-pass)** | **`303.6 M/s`** (`211 M/s` E2E w/ disk I/O) | **`17.31 dB`** | N/A (open) | **`27.4 min` E2E** |
| **`3.00b ring128` (2-pass)** | **`174.1 M/s`** | **`17.06 dB`** | **`100%`** | `~29 min` compute |
| **`4.00b open_seg` (1-pass)** | **`347.0 M/s`** | **`22.68 dB`** | N/A (open) | `~15 min` compute |
| **`4.00b ring128` (2-pass)** | **`195.2 M/s`** | **`22.47 dB`** | **`100%`** | `~26 min` compute |

### 6.3 Lossless `UE8M0` Scale Compression, Dual-State `tANS` & Cold NVMe Engram

- **`UE8M0` Top-3 + Prefix-Masked Popcount (`4,640` real `DeepSeek-V4.1-Flash` `F8_E8M0` tensors):** Compressed to **`28.16%`** (**`-71.84%` saved**, **`-11.37 GiB`** lossless across 40 layers, `0` bit errors, `2.35 GB/s` decode). High-entropy tables cleanly fall back to `is_raw = 1` (`100.00%`, zero expansion).
- **Dual-State Row-Framed `tANS` on Real `189 GiB` Engram Tables:** **`83.3–83.4%`** (**`-30.47 GiB`** saved losslessly across `L1` and `L14`), 48-row decode **`24.2 µs`**, `0` bit errors.
- **Cold `94 GiB` NVMe `F_NOCACHE` (`48 × 264 B` random `pread`, 4,800 uncached seeks):** `QD=8` threaded prefetch hits **`581.3 µs`** median (`6.1×` faster than `QD=1` `3,565.8 µs`), keeping total NVMe + `tANS` latency at **`0.61 ms`** per Engram layer.
