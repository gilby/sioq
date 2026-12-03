# SiOQ Binary Format & Arithmetic Specification

**Version:** `0.6.3-beta` (wire magic `"SIOQ0001"`)  
**Status:** Beta (pre-1.0, subject to change based on community feedback) — Hardware-Verified on Apple M5 Pro (`20c`), M5 Max (`40c`), M5 Ultra (`80c`, `256 GiB` & `512 GiB`), and Apple M3 Ultra (`512 GiB`, Metal 3.2 SIMD)  
**Design Principle:** Engine-independent, clean-room, concurrency-first (`c = 2..16`) weight format with page-aligned zero-copy multi-buffer shards, generation-level silicon tile ABIs (`layout_abi`), histogram-guided heterogeneous per-expert tiers, formal `Class A` (`0-ULP`) / `Class B` / `Class C` precision contracts, and native `EP-in-TP` (`TP=2/4/8`) sharding.

---

## 1. Multi-Shard Binary Container Layout

macOS Metal enforces `MTLDevice.maxBufferLength ≈ 0.75 × recommendedMaxWorkingSetSize` (e.g. `28 GiB` on `48 GiB` M5 Max, `167 GiB` on `256 GiB` M5 Ultra). A single monolithic weight file therefore cannot be mapped into one `MTLBuffer`.

`SiOQ` splits models into a directory of page-aligned shard files:

```text
<model_dir>/
  model-00000.sioq    # Header (256 B) + Tensor Descriptor Table + Shard 0 Payload (page-aligned)
  model-00001.sioq    # Header (256 B) + Shard 1 Payload (page-aligned)
  ...
  model-000NN.sioq    # Up to SIOQ_MAX_SHARDS = 64 shards; default cap = 16 GiB/shard
```

Every payload buffer (`data`, `scales`, `aux`) begins at an offset aligned to `payload_align_bytes` (default `SIOQ_PAGE_ALIGN = 16,384` bytes on Apple Silicon, or `4,096` / `64` bytes on Linux/CUDA/ROCm), enabling direct zero-copy `mmap()` + GPU residency binding.

### 1.1 File Header (`sioq_file_header_t`, 256 Bytes Packed, Little-Endian)

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `8` | `magic` | `0x31303030514F4953` (`"SIOQ0001"` LE) |
| `8` | `2` | `version_major` | `0` (pre-1.0) or `1` (v1.0) |
| `10` | `2` | `version_minor` | `6` / `3` |
| `12` | `4` | `header_bytes` | `256` |
| `16` | `4` | `profile` | `0=L0`, `1=P1`, `2=P2-Fast(A8)`, `3=P3-INT8`, `4=P1-Mixed`, `5=C-MaxTPS` |
| `20` | `4` | `shard_index` | `0 .. shard_count - 1` |
| `24` | `4` | `shard_count` | Total shards in directory (`1..64`) |
| `28` | `4` | `tensor_count` | Total tensors across all shards (authoritative in shard `0`) |
| `32` | `8` | `max_shard_bytes` | Configured shard ceiling (`<= MTLDevice.maxBufferLength`) |
| `40` | `8` | `tensor_table_offset` | Byte offset of `sioq_tensor_desc_t[tensor_count]` in shard `0` (`0` in shards `> 0`) |
| `48` | `8` | `payload_offset` | Page-aligned start of tensor payloads in this shard |
| `56` | `8` | `payload_bytes` | Total payload bytes in this shard |
| `64` | `4` | `flags` | Bitmask (`SIOQ_HDR_FLAG_*`, see §1.2) |
| `68` | `4` | `header_crc32` | CRC32C (Castagnoli `0x82F63B78`) over the 256-byte header with this field zeroed |
| `72` | `32` | `source_sha256` | SHA-256 of upstream base checkpoint identity |
| `104` | `32` | `weights_sha256` | Provenance-independent SHA-256 of quantized payload tensors |
| `136` | `32` | `drafter_target_sha256` | Pinned target `weights_sha256` for drafter pairing (`0` if target checkpoint) |
| `168` | `4` | `layout_abi` | Silicon ISA tile ABI: `1=nax` (Apple M5+), `2=msimd` (Apple M1–M4), `3=sm12x` (Blackwell workstation/edge), `4=gfx115x` (AMD RDNA 3.5), `5=sm8x` (Ampere), `6=sm70` (Volta), `7=sm100` (Datacenter Blackwell) |
| `172` | `4` | `payload_align_bytes` | Payload alignment in bytes (`16384`, `4096`, or `64`) |
| `176` | `8` | `tile_m, tile_n, tile_k, abi_flags` | Four `uint16_t` native tile geometry & ABI flags |
| `184` | `72` | `reserved` | Zero-filled |

### 1.2 Container Header Flags (`flags`)

| Bit | Constant | Meaning |
| :---: | :--- | :--- |
| `0` | `SIOQ_HDR_FLAG_ZERO_ULP` | `Class A` `0-ULP` determinism contract enforced |
| `1` | `SIOQ_HDR_FLAG_K64_ASC` | `K = 64` ascending-`K` `fp32` joins enforced |
| `2` | `SIOQ_HDR_FLAG_PER_EXPERT_TIER` | Histogram-guided heterogeneous per-expert MoE banks (`SIOQ_TIER_MIXED_EXPERT_BANK`) |
| `3` | `SIOQ_HDR_FLAG_PAIR_MAJOR` | `[OT/2][IT][2][n]` pair-major trellis tile ordering |
| `4` | `SIOQ_HDR_FLAG_SUBNORMAL_4096_FOLD` | Subnormal MMA `* 4096.0f` epilogue fold (`0`-ULP exact) |
| `5` | `SIOQ_HDR_FLAG_I8_HEAD` | Permanent `I8Head` `CERT_HEAD` (`703 MiB`, `100.00%` cert, `0.687 ms`) |
| `6` | `SIOQ_HDR_FLAG_DRAFT_FP4` | `Class A` target-exact `MXFP4` DSpark drafter (`6.44 → 3.22 GiB`) |
| `7` | `SIOQ_HDR_FLAG_WOA_MXFP8_EXACT` | Conditional exact round-trip `wo_a` `MXFP8` (`-1.29 GiB`) |
| `8` | `SIOQ_HDR_FLAG_EP_IN_TP` | `128`-aligned `Col-TP` / `Row-TP` / `EP-in-TP` sharding (`TP = 2/4/8`) |
| `9` | `SIOQ_HDR_FLAG_LAYER_MAJOR_HESSIAN` | Calibrated via `--layer-major` Hessian/imatrix capture (`7.9×` faster) |
| `10` | `SIOQ_HDR_FLAG_SYAV_INT8` | Direct-`INT8` `SyAv` / split-trellis matrices (`2.0..6.0 bpw`) |
| `11` | `SIOQ_HDR_FLAG_PACKED_ROW_TABLE` | Row-wise trellis lookup tables (`SIOQ_TIER_TRELLIS_ROW_TABLE`) |
| `12` | `SIOQ_HDR_FLAG_WIDE_FWHT` | Wide 2-sided Sylvester FWHT (`rot_in <= 4096`, `rot_out <= 128`) |
| `13` | `SIOQ_HDR_FLAG_WEIGHTS_SHA256` | Header carries `weights_sha256` & `drafter_target_sha256` |

### 1.3 Tensor Descriptor (`sioq_tensor_desc_t`, 256 Bytes Packed, Little-Endian)

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `128` | `name` | NUL-terminated UTF-8 tensor key |
| `128` | `4` | `shard_index` | Shard file index containing this tensor's `data`, `scales`, and `aux` |
| `132` | `4` | `tier` | `sioq_tier_t` (`0..19`: Native, `MXFP4`, `NVFP4`, `RING128`, `OPEN_SEG`, `P3`, `ENGRAM_TANS`, `TFQ5_WEYL`, `STQ_PAIR`, `I8_HEAD`, `DRAFT_MXFP4`, `MIXED_EXPERT_BANK`, `TRELLIS_SYAV_INT8`, `TRELLIS_ROW_TABLE`) |
| `136` | `4` | `act_mode` | `0=ACT_HALF`, `1=ACT_BF16`, `2=ACT_INT8_ROT` |
| `140` | `4` | `rotation` | `0=NONE`, `1=FWHT128_2D_SIGNS` (`H_128 D_L W D_R H_128`), `2=FWHT_2D_WIDE` |
| `144` | `4` | `scale_mode` | `0=NONE`, `1=TILE128_FP16`, `2=UE8M0_RAW`, `3=UE8M0_TOP3_PACK`, `4=ROW_FP32`, `5=G32_FP16_I8HEAD` |
| `148` | `4` | `codebook` | `0=EXL3_HASH16`, `1=EXLR8_E4M3_HASH16`, `2=TFQ5_WEYL16`, `3=STQ_SUBNORMAL4096`, `4=SYAV_U8`, `5=SPLIT_Q2_U8`, `6=SPLIT_Q3_U8` |
| `152` | `2` | `rate_q4` | Quarter-step rate (`bpw × 4` ∈ `{6..24}` for `1.50..6.00 bpw`) |
| `154` | `2` | `state_bits` | `12` (4,096-state fast) or `16` (65,536-state full SNR) for trellis; `0` otherwise |
| `156` | `4` | `rows` | Output channels `N` (or `num_experts × N` for stacked MoE banks) |
| `160` | `4` | `cols` | Input channels `K` |
| `164` | `4` | `num_experts` | `1` for dense projections; `E` for stacked MoE banks |
| `168` | `4` | `split_k_groups` | `TF_SK` split-K group count (default `4`) |
| `172` | `8` | `data_offset` | Page-aligned byte offset of primary codes in `shard_index` |
| `180` | `8` | `data_bytes` | Byte length of primary codes |
| `188` | `8` | `scale_offset` | Page-aligned byte offset of scales (`0` if `scale_bytes == 0`) |
| `196` | `8` | `scale_bytes` | Byte length of scales |
| `204` | `8` | `aux_offset` | Page-aligned byte offset of auxiliary data (`open_seg` seeds, `tANS` header/tables, or `sioq_expert_tier_entry_t[num_experts]`) |
| `212` | `8` | `aux_bytes` | Byte length of auxiliary data |
| `220` | `8` | `rot_seed_left` | SplitMix64 seed for left diagonal signs `D_L` |
| `228` | `8` | `rot_seed_right` | SplitMix64 seed for right diagonal signs `D_R` |
| `236` | `4` | `payload_crc32` | Streaming CRC32C over `data` followed by `scales` followed by `aux` |
| `240` | `16` | `reserved` | Metadata slots (`[1..2]` `rot_in_log2`/`rot_out_log2`, `[3]` `u8_code_id`, `[4..7]` `fp32 unit`, remainder zero-filled) |

### 1.4 Per-Expert Heterogeneous Tier Descriptor (`sioq_expert_tier_entry_t`, 32 Bytes Packed)

When `desc.tier == SIOQ_TIER_MIXED_EXPERT_BANK`, `aux` begins with `num_experts` tightly packed 32-byte entries (`aux_bytes >= num_experts * 32`), allowing a single MoE bank to combine untouched lossless `MXFP4` hot experts with `3.00b` / `2.50b` / `1.75b` trellis warm/cold experts:

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `4` | `expert_id` | `0 .. num_experts - 1` (must match array index) |
| `4` | `2` | `sub_tier` | `SIOQ_TIER_NATIVE_MXFP4`, `RING128`, `OPEN_SEG`, `TFQ5_WEYL`, or `STQ_PAIR` |
| `6` | `2` | `rate_q4` | `0` for `MXFP4`; `6..24` (`1.50..6.00 bpw`) for trellis |
| `8` | `2` | `codebook` | `sioq_codebook_t` |
| `10` | `2` | `flags` | Bit `0`: `PAIR_MAJOR`; Bit `1`: `SUBNORMAL_4096_FOLD`; Bit `2`: `DIRICHLET_FLOORED` |
| `12` | `4` | `data_bytes` | Byte length of this expert's code slice |
| `16` | `8` | `data_rel_off` | `128 B`-aligned offset relative to `desc.data_offset` |
| `24` | `4` | `scale_rel_off` | Offset relative to `desc.scale_offset` |
| `28` | `4` | `scale_bytes` | Byte length of this expert's scale slice |

---

## 2. Exact Arithmetic & Precision Taxonomy (`Class A / B / C`)

1. **`Class A` (`0-ULP` Exact):** Identical tokens and logits (`bench_concurrent --alone --serial` `0` unequal).
   - Float NAX matmuls use `K = 64` per `op.run` with `mode::multiply` + ascending-`K` `fp32` joins (`flags & 3`).
   - `P3` `int8 × int8 -> int32` is order-free & shape-free for `K <= SIOQ_INT8_K_MAX = 131,008`.
   - `I8Head` `CERT_HEAD` (`703 MiB`, `100.00%` cert, `0` fallbacks), `DRAFT_FP4` (verified by exact target), and exact round-trip `wo_a MXFP8` all preserve `Class A`.
2. **`Class B` (Bounded Reordered FP32/NAX):** Exact weights with reordered reductions (`alone == batch` row-invariant, full-vocab `KLD < 0.001–0.008`).
3. **`Class C` (Opt-In Approximate / Compressed):** Strictly opt-in and gated on `16K+` NLL + **full `129,280`-vocab KLD** + `128K` recall:
   - Extended `A8` prefill (`W_i8` dense shadow `KL_mean = 0.00574` + `PF_PASS_SIZE >= 16K` `A8` MoE + `int8 Q·K^T` Prompt MLA).
   - `256 GiB` Histogram-Guided `2.9bpw` 3/4-Tier Mixed `SiOQ` (`+4.87 dB` over uniform `EXL3 2.90b` at equal bytes on measured `1.34M`-tok histogram).
   - Opt-In `Max-TPS` decode trunk (`STQ-4b` / `DEC_FP4` `L2..L38`, `-26.6%` `R=1` bytes).

---

## 3. Tier T (`P1` & `P1-Mixed`): Trellis Core, Codebooks & `pair_major`

### 3.1 Two-Sided `2D FWHT-128`, Codebooks & Subnormal `* 4096` Fold
Each `128 × 128` tile is rotated (`W_rot = H_128 D_L W D_R H_128`, kurtosis `42.7 → 0.31`, 1 `fp16` scale per `128 × 128` tile). `SiOQ` supports procedural 16-bit codebooks:
- **`SIOQ_CB_EXL3_HASH16` (`0`):** 4-op `0xCBAC1FED` half2-sum Gaussian (`RMS = 1.24411`).
- **`SIOQ_CB_EXLR8_E4M3_HASH16` (`1`):** Above rounded to E4M3FN.
- **`SIOQ_CB_TFQ5_WEYL16` (`2`):** Weyl Golden-Angle (`(state16 ^ 0x5A5A) * 0x61C88647 + 0x9E3779B9`) Gaussian mix matching `TensorFold` `TFQ5`.
- **`SIOQ_CB_STQ_SUBNORMAL4096` (`3`):** Stores weights scaled by `2^-12` so MMA accumulates without inner-loop `* 4096.0h`, restoring `* 4096.0f` once in the `fp32` epilogue (`0`-ULP exact across all `2,047` subnormal codewords and all `|w| >= 0.25f`).

### 3.2 Expanded Quarter-Step Rates (`1.50..6.00 bpw`) & `pair_major` Layout
`SiOQ` supports coalesced `32 × 128` stripes (`uint4`/`uint2`/`uint`) across `1.50..6.00 bpw` and optional **`pair_major`** tile ordering (`[IT][OT][n] <-> [OT/2][IT][2][n]`) so an output tile pair's full `K` run is contiguous in DRAM:

| `rate_q4` | `bpw` | Bit Pattern | Group Bytes | Notes |
| :---: | :---: | :---: | ---: | :--- |
| `6` | `1.50` | `{1,2,1,2}` | `768 B` | Ultra-compact cold/dead tier |
| `7` | `1.75` | `{1,2,2,2}` | `896 B` | 4-tier ultra-cold tier |
| `8..14` | `2.00..3.50` | `{2,2,2,2}..{3,4,3,4}` | `1,024..1,792 B` | Core warm/cold tiers (`2.50b` / `3.00b` primary) |
| `16` | `4.00` | `{4,4,4,4}` | `2,048 B` | High-precision trunk/expert tier |
| `20..24` | `5.00..6.00` | `{5,5,5,5}..{6,6,6,6}` | `2,560..3,072 B` | High-precision dense / drafter tiers |

### 3.3 Histogram-Guided Multi-Tier Mixed MoE Allocation (`2.9bpw` — `256 GiB` Class)
Measured across `1,342,152` multi-domain tokens (`166,343,760` real picks on `DeepSeek-V4.1-Flash`, **Mean Gini `0.7518`**, top `10% = 59.79%`, top `25% = 83.14%`, `14.8%` zero-pick experts):
- **`2.9bpw` 3-Tier Mixed (`15%` `MXFP4` hot + `25%` `3.00b` warm + `60%` `2.50b` cold):** `2.86–2.89 bpw` avg, **`3.54–3.83 bpw` active**, **`+4.87 dB` router-weighted SNR over uniform `EXL3 2.90b`**, `210.1 GiB` wired GPU RAM (fits 256 GiB machines cleanly).
- **`2.5bpw` / 4-Tier Dirichlet (`20%` `MXFP4` + `25%` `3.00b` + `35%` `2.50b` + `20%` `1.75b` w/ `α = 0.01`):** Enforces the **HeatAlloc Invariant** (protected `L15` and tail `L35..39` never `< 2.00 bpw`).
- Calibration uses **`--layer-major` Hessian/imatrix capture (`7.9×` faster)** for `C_50` Proximal Viterbi on warm/cold tiers.

---

## 4. Tier L0 (`512 GiB` Lossless) & Lossless Packers
- **Core Weights:** Untouched `MXFP4` (`E2M1 + UE8M0` raw or Top-3 popcount `-11.55 GiB`) + `FP8_BLK32` dense + native `NVFP4` (`E2M1 + E4M3-g16`) reader + conditional exact **`wo_a MXFP8`** (`-1.29 GiB`, `Class A`).
- **Optional `I8Head` (`SIOQ_TIER_I8_HEAD`, `703 MiB`):** Symmetric per-32 `int8` + `f16` scale + strict Cauchy-Schwarz `err_l2` (`0.687 ms` / `1,024 GB/s`, **`100.00%` certified `2,545/2,545`, `0` fallbacks**).
- **`DRAFT_FP4` (`SIOQ_TIER_DRAFT_MXFP4`, `3.22 GiB`):** `MXFP4` `DSpark` (`mtp.0..2`) experts/head + `FP8` Markov (`2×` smaller & faster drafter, `Class A` target-exact).
- **Lossless NVMe Engram (`MADV_WILLNEED`):** `154.6 GiB` row-framed `12`-bit `tANS` kept on NVMe (`MADV_WILLNEED` cuts decode `L1` wait `1.37 → 0.14 ms`), preserving `209+ GiB` RAM on `512 GiB` for multi-seat KV + long prefill.

---

## 5. Tier I (`P3` SWAR INT8), Extended `A8` Prefill & `EP-in-TP` (`TP=2/4/8`)
- **`P3` SWAR INT8 (`K <= 131,008`):** 2-op `(n + 0x78) ^ 0x80` unpack (`174.3 TOPS` streamed, `217.4 TOPS` cached, portable `0-ULP`).
- **Extended `A8` Prefill (`P2-Fast`, opt-in `Class C`):** Wired `W_i8` dense shadow (`+6.37 GiB`, `291.8 TF`, full-vocab `KL_mean = 0.00574`) + `PF_PASS_SIZE >= 16K` `A8` MoE (`205.9 TF`) + `int8 Q·K^T` Prompt MLA.
- **`EP-in-TP` (`TP = 2/4/8`):** `128`-aligned `Col-TP` (`wq_b`, `w1/w3`), `Row-TP` (`wo_a/wo_b`, `w2`), and even expert sharding with replicated `< 1.8 GiB` latent/router/mHC (`2 × 10 KB` TB5 RDMA `AllSum`/layer on `2× 256 GiB`).

---

## 6. Direct-`INT8` Trellis, `packedrow`, Wide FWHT & Weight/Drafter Identity

1. **Direct-`INT8` Trellis Matrices (`SIOQ_TIER_TRELLIS_SYAV_INT8 = 18`, `SIOQ_HDR_FLAG_SYAV_INT8`):**
   - Adds all seven `V = 4` direct-`uint8` code types (`SIOQ_U8_CODE_T2`..`T6`, `2.0–6.0 bpw`, `16×16` canonical tiles, zero LUTs, zero `dp4a`):
     - **Monolithic `SyAv` (`SIOQ_CB_SYAV_U8`, `t2`/`t2p5`/`t3`, `L=32`, `c256=32347`):** `r1 = x * K[p]; m = r1 & 0x87878787u; r = (m + (m << 4)) + r1` (eliminates the 2nd 32-bit `imul` on Apple GPU while remaining bit-exact to `m * 0x11 + r1`).
     - **Split-Trellis Coarse + Uncoded Planar Fine (`SIOQ_CB_SPLIT_Q2_U8` `t3p5`, `SIOQ_CB_SPLIT_Q3_U8` `t4`/`t5`/`t6`, `SIOQ_RATE_600 = 24`):** Keeps Viterbi search cheap on `1.5–2.0 bpw` coarse bits (`Q2`/`Q3`) and appends planar `2/3/4`-bit fine slices (`r = sc*c + delta*f`), scaling cleanly to `5–6 bpw` drafters and sensitive layers.
   - **Native M5 `int8 × int8 → int32` NAX Identity:** XORing packed `uint8` weights with `0x80808080u` maps `[0..255] → [-128..+127]` (`qs = q - 128`) in 1 instruction (`0.25` ops/wt), feeding M5's `int8_t × int8_t → int32_t` NAX unit directly with exact `0-ULP` epilogue:
     $$\tilde{y}_r = \left(\text{acc}_s + \frac{32768 - c_{256}}{256}\,\Sigma a\right)\cdot a_{\text{sc}}\cdot \text{unit}\cdot s_{\text{row}}[r]$$
   - **Hardware-Verified on Apple M5 Ultra (`512 GiB`, `sioq_gpu_bench --parity`):** `0/6144` bit mismatches (`0-ULP`) across all 7 codes (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`), **`159.8 TOPS`** on `sioq_syav_t3_int8_striped` (`3.0 bpw`, **`1.48×`** over `108.3 TF` FP16 `ring128` at `25%` less bandwidth than `P3`!), and **`145.1 TOPS`** on `sioq_split_t4_int8_striped` (`4.0 bpw`).
2. **Row-Wise Trellis Lookup Tables (`SIOQ_TIER_TRELLIS_ROW_TABLE = 19`, `SIOQ_HDR_FLAG_PACKED_ROW_TABLE`):**
   - Stores embeddings / Engram / PLE n-gram rows (`d % 32 == 0`) as `floor(d/256)` full 256-value rings + one zero-padded tail ring (`sioq_u8_trellis_decode_packed_rows`, `sioq_u8_trellis_check_pad_bits`) with `fp16` per-row scales.
3. **Wide 2-Sided Sylvester FWHT (`SIOQ_ROT_FWHT_2D_WIDE = 2`, `SIOQ_HDR_FLAG_WIDE_FWHT`):**
   - Extends rotation block sizes from fixed `128` to arbitrary powers of two `rot_in ∈ [1..4096]` and `rot_out ∈ [1..128]` (`sioq_fwht_1d`, `sioq_fwht_2d_wide_{forward,inverse}`), stored in `sioq_tensor_desc_t.reserved[1..2]` (`rot_in_log2`, `rot_out_log2`, alongside `u8_code_id` in `[3]` and `fp32 unit` in `[4..7]`).
4. **Provenance-Independent `weights_sha256` & Generic Drafter Binding (`SIOQ_HDR_FLAG_WEIGHTS_SHA256`):**
   - Carries `weights_sha256[32]` and `drafter_target_sha256[32]` in `sioq_file_header_t` plus `sioq_drafter_matches_target()` supporting both generic base-model pairing (`source_sha256`) and pinned quantized-target pairing (`weights_sha256`).
