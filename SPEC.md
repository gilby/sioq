# SiOQ Binary Format & Arithmetic Specification

**Version:** `0.9.0` *(wire container ABI `0.9.0`: magic `"SIOQ0001"`, `version_major = 9, version_minor = 0`, backward-compatible reader for v0.5 `"SIOQ0000"` and v0.6..v0.9 `"SIOQ0001"` 256-byte headers/descriptors)*  
**Positioning:** SiOQ is a **zero-copy mmap weight format and mixed-precision packaging/kernel** specification designed to be strictly hardware- and model-agnostic at the container layer while cleanly separating canonical quantization math (`Family H` & `Family T`), silicon ISA tile ABIs (`layout_abi`), offline graph export targets (`sioq_export_graph`), and per-model recipes.  
**Normative Source of Truth:** `include/sioq_format.h` is normative for all binary constants, struct layouts, bitmasks, and enum IDs; `tests/test_spec_sync.py` enforces 1:1 parity between `SPEC.md`, `include/sioq_format.h`, `tools/sioq_convert.py`, and `zig/sioq_loader.zig` in CI.  
**Status:** Frozen `v0.9.0` Specification — Hardware-Verified across Apple Silicon (`nax` M5 Pro/Max/Ultra Metal 4.1 NAX & `msimd` M1–M4 Metal 3.2 SIMD), NVIDIA Blackwell Workstation/Edge (`sm12x` DGX Spark GB10 `sm_121a` CUDA), AMD RDNA 3.5 (`gfx115x` Strix Halo `gfx1151` ROCm/HIP), and Vulkan Cooperative Matrix (`VK_KHR_cooperative_matrix`).  
**Design Principle:** Engine-independent, clean-room, concurrency-first (`c = 2..16`) weight format with page-aligned zero-copy multi-buffer shards, per-shard/per-tensor `CRC32C`, library-computed `weights_sha256` invariant across single-pass lossless `sioq_repack_abi`, portable `SIOQ_ABI_CANONICAL (16)` distribution, unified `HI8`/`HI6`/`HI4` (`HI4_ROW_U4` zero-drain & `HI4_G128_U4` MSE-clipped) + `POP25` direct-`INT8` codecs, formal `Class A` (`0-ULP`) / `Class B` / `Class C` precision contracts, decoupled `.sioq-kv` async NVMe prefix caching, shared reference Zig runtime modules (`zig/`), and native `EP-in-TP` (`TP=2/4/8`) sharding.

---

## 1. Multi-Shard Binary Container Layout

GPU drivers and operating systems enforce per-buffer mapping limits (e.g., Metal `MTLDevice.maxBufferLength ≈ 0.75 × recommendedMaxWorkingSetSize`, CUDA/ROCm pinned host-mapped allocation ceilings, and distinct VM page sizes: `16,384 B` on Apple Silicon vs. `4,096 B` on Linux CUDA/ROCm). A single monolithic weight file therefore cannot be portably mapped into one zero-copy GPU buffer across heterogeneous hardware.

`SiOQ` splits models into a directory of page-aligned shard files:

```text
<model_dir>/
  model-00000.sioq    # Header (256 B) + Tensor Descriptor Table + Shard 0 Payload (page-aligned)
  model-00001.sioq    # Header (256 B) + Shard 1 Payload (page-aligned)
  ...
  model-000NN.sioq    # Up to SIOQ_MAX_SHARDS = 64 shards; default cap = 16 GiB/shard
```

Every payload buffer (`data`, `scales`, `aux`) begins at an offset aligned to `payload_align_bytes`, whose default is determined by `sioq_abi_default_align(layout_abi)`:
- **`16,384 B`** (`16 KiB`) for `SIOQ_ABI_DEFAULT (0)`, `SIOQ_ABI_APPLE_NAX (1)`, and `SIOQ_ABI_APPLE_MSIMD (2)` (direct `MTLDevice.newBufferWithBytesNoCopy`).
- **`4,096 B`** (`4 KiB`) for `SIOQ_ABI_NV_SM12X (3)`, `SIOQ_ABI_AMD_GFX115X (4)`, `SIOQ_ABI_NV_SM8X (5)`, `SIOQ_ABI_NV_SM70 (6)`, and `SIOQ_ABI_NV_SM100 (7)` (direct `mmap()` + `cudaHostRegister(..., cudaHostRegisterMapped)` or `hipHostRegister(..., hipHostRegisterMapped)`).

### 1.1 File Header (`sioq_file_header_t`, 256 Bytes Packed, Little-Endian)

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `8` | `magic` | `0x31303030514F4953` (`"SIOQ0001"` LE, shared by v0.6..v0.9; v0.5 `"SIOQ0000"` accepted on read) |
| `8` | `2` | `version_major` | `5`, `6`, `7`, `8`, or `9` (pre-1.0: `0.{major}.{minor}`) |
| `10` | `2` | `version_minor` | `0` for `0.9.0` (`0` for `0.8.0`/`0.7.0`, `3` for `0.6.3`) |
| `12` | `4` | `header_bytes` | `256` |
| `16` | `4` | `profile` | `0=L0`, `1=P1`, `2=P2-Fast(A8)`, `3=P3-INT8`, `4=P1-Mixed`, `5=C-MaxTPS` |
| `20` | `4` | `shard_index` | `0 .. shard_count - 1` |
| `24` | `4` | `shard_count` | Total shards in directory (`1..64`) |
| `28` | `4` | `tensor_count` | Total tensors across all shards (authoritative in shard `0`) |
| `32` | `8` | `max_shard_bytes` | Configured per-shard byte ceiling (<= target runtime max buffer mapping size) |
| `40` | `8` | `tensor_table_offset` | Byte offset of `sioq_tensor_desc_t[tensor_count]` in shard `0` (`0` in shards `> 0`) |
| `48` | `8` | `payload_offset` | Page-aligned start of tensor payloads in this shard |
| `56` | `8` | `payload_bytes` | Total payload bytes in this shard |
| `64` | `4` | `flags` | Bitmask (`SIOQ_HDR_FLAG_*`, see §1.2) |
| `68` | `4` | `header_crc32` | CRC32C (Castagnoli `0x82F63B78`) over the 256-byte header with this field zeroed |
| `72` | `32` | `source_sha256` | SHA-256 of upstream base checkpoint identity |
| `104` | `32` | `weights_sha256` | Library-computed logical identity SHA-256 (`sioq_compute_weights_sha256`, invariant across `sioq_repack_abi`) |
| `136` | `32` | `drafter_target_sha256` | Companion drafter binding (target `source_sha256` or pinned `weights_sha256`; `0` if target checkpoint) |
| `168` | `4` | `layout_abi` | Silicon ISA tile ABI (`0..12`, `16=CANONICAL`, see §1.5) |
| `172` | `4` | `payload_align_bytes` | Payload alignment in bytes (`0` -> `sioq_abi_default_align(layout_abi)`; or explicit `16384`, `4096`, `64`) |
| `176` | `8` | `tile_m, tile_n, tile_k, abi_flags` | Four `uint16_t` native tile geometry & ABI flags |
| `184` | `16` | `reserved[0..15]` | Embedded `sioq_kv_profile_t` (see §1.6) when `SIOQ_HDR_FLAG_HAS_KV_PROFILE` is set; zero-filled otherwise |
| `200` | `56` | `reserved[16..71]` | Zero-filled and reserved for future versions |

### 1.2 Container Header Flags (`flags`)

Normative bit assignments matching `include/sioq_format.h` (`bits 0..24`):

| Bit | Constant | Meaning |
| :---: | :--- | :--- |
| `0` | `SIOQ_HDR_FLAG_ZERO_ULP` | `Class A` `0-ULP` determinism contract enforced |
| `1` | `SIOQ_HDR_FLAG_K64_ASC` | `K = 64` ascending-`K` `fp32` joins enforced |
| `2` | `SIOQ_HDR_FLAG_PER_EXPERT_TIER` | Histogram-guided heterogeneous per-expert MoE banks (`SIOQ_TIER_MIXED_EXPERT_BANK`) |
| `3` | `SIOQ_HDR_FLAG_PAIR_MAJOR` | `[OT/2][IT][2][n]` pair-major trellis tile ordering |
| `4` | `SIOQ_HDR_FLAG_SUBNORMAL_4096_FOLD` | Subnormal MMA `* 4096.0f` epilogue fold (`0`-ULP exact) |
| `5` | `SIOQ_HDR_FLAG_I8_HEAD` | Symmetric `INT8` certified LM head (`SIOQ_TIER_I8_HEAD`) |
| `6` | `SIOQ_HDR_FLAG_DRAFT_FP4` | `Class A` target-exact `MXFP4` speculative drafter weights |
| `7` | `SIOQ_HDR_FLAG_WOA_MXFP8_EXACT` | Exact round-trip `FP8` projection weights |
| `8` | `SIOQ_HDR_FLAG_EP_IN_TP` | `128`-aligned `Col-TP` / `Row-TP` / `EP-in-TP` sharding (`TP = 2/4/8`) |
| `9` | `SIOQ_HDR_FLAG_LAYER_MAJOR_HESSIAN` | Calibrated via layer-major Hessian/imatrix capture |
| `10` | `SIOQ_HDR_FLAG_PER_ROWBLK_RATE` | Per-128-row-block mixed trellis rates (`SIOQ_TIER_MIXED_ROWBLK_BANK`) |
| `11` | `SIOQ_HDR_FLAG_FUSED_SV_FWHT` | Fused `sv * FWHT-128` prefill/decode epilogue |
| `12` | `SIOQ_HDR_FLAG_HOT_COLD_SPLIT` | Contiguous hot fast-tier experts before cold experts |
| `13` | `SIOQ_HDR_FLAG_FP4_HEAD` | Zero-copy `E2M1 + f16-g32 + err_l2` LM head (`SIOQ_TIER_FP4_HEAD`) |
| `14` | `SIOQ_HDR_FLAG_A8_PREFILL` | Optional zero-copy `W_i8` dense prefill companion (`SIOQ_TIER_HI8`) |
| `15` | `SIOQ_HDR_FLAG_INLINE_NON_EXPERT` | Static non-expert weights stored page-aligned in `.sioq` |
| `16` | `SIOQ_HDR_FLAG_L0_HOT_CLUSTERED` | Lossless L0 fast-tier experts clustered hot-first (`0-ULP`) |
| `17` | `SIOQ_HDR_FLAG_SYAV_INT8` | Direct-`INT8` `SyAv` / split-trellis matrices (`2.0..6.0 bpw`) |
| `18` | `SIOQ_HDR_FLAG_PACKED_ROW_TABLE` | Row-wise trellis lookup tables (`SIOQ_TIER_TRELLIS_ROW_TABLE`) |
| `19` | `SIOQ_HDR_FLAG_WIDE_FWHT` | Wide 2-sided Sylvester FWHT (`rot_in <= 4096`, `rot_out <= 128`) |
| `20` | `SIOQ_HDR_FLAG_WEIGHTS_SHA256` | Header carries `weights_sha256` & `drafter_target_sha256` |
| `21` | `SIOQ_HDR_FLAG_HAS_KV_PROFILE` | Header embeds 16-byte `sioq_kv_profile_t` at `reserved[0..15]` (bytes `184..199`) |
| `22` | `SIOQ_HDR_FLAG_HAS_AUX_REQUIRED` | Container includes at least one required `SIOQ_TIER_AUX_BLOB` (`reserved[10] bit0 = 1`) |
| `23` | `SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL` | Container includes at least one optional `SIOQ_TIER_AUX_BLOB` (`reserved[10] bit0 = 0`) |
| `24` | `SIOQ_HDR_FLAG_CANONICAL` | Portable unswizzled canonical distribution container (`SIOQ_ABI_CANONICAL = 16`) |

### 1.3 Tensor Descriptor (`sioq_tensor_desc_t`, 256 Bytes Packed, Little-Endian)

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `128` | `name` | NUL-terminated UTF-8 tensor key |
| `128` | `4` | `shard_index` | Shard file index containing this tensor's `data`, `scales`, and `aux` |
| `132` | `4` | `tier` | `sioq_tier_t` (`0..25`, see table below; readers fail closed on unknown tiers) |
| `136` | `4` | `act_mode` | `0=ACT_FP16`, `1=ACT_BF16`, `2=ACT_I8_ROT` (static across all `M` for `Class A` `HI*` tensors) |
| `140` | `4` | `rotation` | `0=NONE`, `1=H128` (`H_128 D_L W D_R H_128`), `2=HWIDE` (`H_{rot_out} D_L W D_R H_{rot_in}`, `rot_in <= 4096`) |
| `144` | `4` | `scale_mode` | `0=NONE`, `1=TILE128_FP16`, `2=UE8M0_RAW`, `3=UE8M0_TOP3_PACK`, `4=ROW_FP32`, `5=G32_FP16_I8HEAD`, `6=G32_FP16_FP4HEAD`, `7=G32_FP16_A8`, `8=ROW_FP16_UNIT`, `9=G16_E4M3_TENSOR`, `10=G64_AFFINE_SB16`, `11=HI_ROW_F16`, `12=HI_G128_F16`, `13=HI4_G128_U4`, `14=G128_LOG4_SUB16`, `15=HI4_ROW_U4` |
| `148` | `4` | `codebook` | `0=EXL3_HASH16`, `1=EXLR8_E4M3_HASH16`, `2=TFQ5_WEYL16`, `3=STQ_SUBNORMAL4096`, `4=SYAV_U8`, `5=SPLIT_Q2_U8`, `6=SPLIT_Q3_U8`, `7=POP7`, `8=POP25` (`9=RESERVED_9` rejected) |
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
| `204` | `8` | `aux_offset` | Page-aligned byte offset of auxiliary data (`open_seg` seeds, `HINT4` super-scales, or `sioq_expert_tier_entry_t[num_experts]`) |
| `212` | `8` | `aux_bytes` | Byte length of auxiliary data |
| `220` | `8` | `rot_seed_left` | SplitMix64 seed for left diagonal signs `D_L` |
| `228` | `8` | `rot_seed_right` | SplitMix64 seed for right diagonal signs `D_R` |
| `236` | `4` | `payload_crc32` | Streaming CRC32C over `data` followed by `scales` followed by `aux` |
| `240` | `16` | `reserved` | `[0]=tensor_flags`, `[1..2]=rot_in_log2/rot_out_log2`, `[3]=u8_code_id`, `[4..7]=fp32 unit`; for `AUX_BLOB` ONLY: `[8]=aux_subtype`, `[9]=aux_version`, `[10]=aux_flags (bit0=required)`; `[11..15]=0` |

### 1.4 Per-Expert Heterogeneous Tier Descriptor (`sioq_expert_tier_entry_t`, 32 Bytes Packed)

When `desc.tier == SIOQ_TIER_MIXED_EXPERT_BANK`, `aux` begins with `num_experts` tightly packed 32-byte entries (`aux_bytes >= num_experts * 32`), allowing a single MoE bank to combine hot fast-tier experts (`sioq_tier_is_hot_fast(sub_tier)`: `NATIVE_MXFP4`, `NATIVE_NVFP4`, `AFFINE_Q4_G64`, or `HINT4_G16`) with lower-bit trellis warm/cold experts:

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `4` | `expert_id` | `0 .. num_experts - 1` (must match array index) |
| `4` | `2` | `sub_tier` | `NATIVE_MXFP4`, `NATIVE_NVFP4`, `AFFINE_Q4_G64`, `HINT4_G16`, `RING128`, `OPEN_SEG`, `TFQ5_WEYL`, or `STQ_PAIR` |
| `6` | `2` | `rate_q4` | `0` for native FP4; `6..24` (`1.50..6.00 bpw`) for trellis |
| `8` | `2` | `codebook` | `sioq_codebook_t` |
| `10` | `2` | `flags` | Bit `0`: `PAIR_MAJOR`; Bit `1`: `SUBNORMAL_4096_FOLD`; Bit `2`: `DIRICHLET_FLOORED`; Bit `3`: `HOT_CONTIG` |
| `12` | `4` | `data_bytes` | Byte length of this expert's code slice |
| `16` | `8` | `data_rel_off` | `128 B`-aligned offset relative to `desc.data_offset` |
| `24` | `4` | `scale_rel_off` | Offset relative to `desc.scale_offset` |
| `28` | `4` | `scale_bytes` | Byte length of this expert's scale slice |

### 1.5 Silicon ISA Tile Layout ABIs (`sioq_layout_abi_t`)

| ABI ID | Constant | Default Align | Target Silicon Generation | Kernel Status |
| ---: | :--- | ---: | :--- | :--- |
| `0` | `SIOQ_ABI_DEFAULT` | `16384` | Default / implicit Apple M5 NAX | Live (`metal/`) |
| `1` | `SIOQ_ABI_APPLE_NAX` | `16384` | Apple M5 Pro/Max/Ultra Metal 4.1 NAX (`g17+`) | Live (`metal/`) |
| `2` | `SIOQ_ABI_APPLE_MSIMD` | `16384` | Apple M1–M4 Metal 3.2 SIMD (`g13–g15`) | Live (`metal/`) |
| `3` | `SIOQ_ABI_NV_SM12X` | `4096` | NVIDIA Blackwell Workstation/Edge (`sm_120`, `sm_121a`) | Live (`cuda/sioq_sm12x.cu`) |
| `4` | `SIOQ_ABI_AMD_GFX115X` | `4096` | AMD RDNA 3.5 WMMA (`gfx1151`) | Live (`hip/sioq_gfx115x.hip`, `vulkan/`) |
| `5` | `SIOQ_ABI_NV_SM8X` | `4096` | NVIDIA Ampere / Ada (`sm_80`, `sm_86`, `sm_89`) | Live (`cuda/sioq_sm12x.cu`) |
| `6` | `SIOQ_ABI_NV_SM70` | `4096` | NVIDIA Volta FP16 (`sm_70`) | Reserved |
| `7` | `SIOQ_ABI_NV_SM100` | `4096` | NVIDIA Datacenter Blackwell (`sm_100`) | Reserved |
| `8` | `SIOQ_ABI_NV_SM90` | `4096` | NVIDIA Hopper WGMMA (`sm_90a`) | Reserved (repack supported) |
| `9` | `SIOQ_ABI_AMD_CDNA3` | `4096` | AMD Instinct CDNA 3 MFMA (`gfx942`, `E4M3FNUZ` guard) | Reserved (repack supported) |
| `10` | `SIOQ_ABI_AMD_CDNA4` | `4096` | AMD Instinct CDNA 4 MXFP MFMA (`gfx950`) | Reserved (repack supported) |
| `11` | `SIOQ_ABI_AMD_RDNA4` | `4096` | AMD RDNA 4 Wave32 WMMA (`gfx120x`) | Reserved (repack supported) |
| `12` | `SIOQ_ABI_INTEL_XE2` | `4096` | Intel Arc Battlemage / Workstation Xe2 (`SIMD16` DPAS, `64 MiB` discrete staging) | Vulkan CoopMat (`vulkan/`) |
| `16` | `SIOQ_ABI_CANONICAL` | `4096` | Portable unswizzled canonical row-major distribution ABI | Live (`sioq_repack_abi`, `sioq_export_graph`) |

### 1.6 Embedded KV Cache Profile (`sioq_kv_profile_t`, 16 Bytes Packed)

Stored at `sioq_file_header_t.reserved[0..15]` (bytes `184..199`) when `SIOQ_HDR_FLAG_HAS_KV_PROFILE` (bit `21`) is set:

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `1` | `global_k_fmt` | `sioq_kv_fmt_t` (`0=NONE`, `1=BF16`, `2=FP16`, `3=FP8_E4M3`, `4=Q8_G32`, `5=FP4_E4M3_BLK16`, `6=FWHT128_FP4`, `7=Q4_G32`) |
| `1` | `1` | `global_v_fmt` | `sioq_kv_fmt_t` for global attention `V` |
| `2` | `1` | `swa_kv_fmt` | `sioq_kv_fmt_t` for sliding-window / local attention KV |
| `3` | `1` | `flags` | Bit `0`: `FWHT_ROTATED`; Bit `1`: `SIDE_CONTIG_FP4`; Bit `2`: `ASYM_KV`; Bit `3`: `SPARSE_INDEXED` |
| `4` | `4` | `auto_q8_ctx_thr` | Context threshold (tokens) to enable Q8 KV (`0` = unset) |
| `8` | `4` | `swa_window` | Sliding-window length in tokens (`0` = full attention) |
| `12` | `4` | `profile_crc32c` | CRC32C over bytes `0..11` of `sioq_kv_profile_t` |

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
- **`SIOQ_CB_POP7_I8` (`7`, `POP7`):** Zero-LUT septenary binomial codebook (`m = (state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 26u; q = popcount(m) - 3 ∈ {-3, -2, -1, 0, +1, +2, +3}`, exact `Binomial(6, 0.5) - 3`, `RMS = sqrt(1.5) ≈ 1.2247`, scalar Gaussian ceiling `13.39 dB`). Decodes in 1 `IMAD` + 1 `popcount` across Metal, CUDA, HIP, and Vulkan, directly into `int8` (zero FP16 detour for NAX / `iu8` WMMA / `dp4a`) and exact `fp16`/`fp32`. Built for sub-1-bit to `2.00 bpw` ultra-compact cold experts and oversized models (inspired by `@mmastrac`'s septenary `q7x` popcount trellis).

### 3.2 Expanded Quarter-Step Rates (`0.75..6.00 bpw`) & `pair_major` Layout
`SiOQ` supports coalesced `32 × 128` stripes (`uint4`/`uint2`/`uint`) across `0.75..6.00 bpw` and optional **`pair_major`** tile ordering (`[IT][OT][n] <-> [OT/2][IT][2][n]`) so an output tile pair's full `K` run is contiguous in DRAM:

| `rate_q4` | `bpw` | Bit Pattern | Group Bytes | Notes |
| :---: | :---: | :---: | ---: | :--- |
| `3` | `0.75` | `{0,1,1,1}` | `384 B` | Sub-1-bit `POP7` tier (`k=0` step uses `s ^ (0xA5A5 & s_mask)`) |
| `4` | `1.00` | `{1,1,1,1}` | `512 B` | 1-bit `POP7` ultra-compact cold/mega-model tier |
| `5` | `1.25` | `{1,1,1,2}` | `640 B` | 1.25-bit `POP7` cold expert tier |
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

---

## 7. Cross-Silicon Dense/Expert Tiers & Zero-Copy ABI Contracts (`v0.7.0`)

Version `0.7.0` adds three cross-silicon block-quantized tiers and standardizes zero-copy `mmap` GPU host-mapping for non-Apple unified-memory and discrete GPUs (`sioq_reader_shard_mapping()`), keeping model- and hardware-specific recipes decoupled from the container binary spec:

| Tier ID | Constant | Format & Layout | Effective bpw | Primary Target ABIs |
| ---: | :--- | :--- | ---: | :--- |
| `20` | `SIOQ_TIER_FP6_E2M3` | OCP 6-bit FP6 `E2M3` (`3 B` per 4 weights, LSB-packed) + per-32 `UE8M0` scales (`scale_mode = 2`) | `6.25` | `sm12x`, `sm100`, `cdna4` |
| `21` | `SIOQ_TIER_AFFINE_Q4_G64` | 4-bit unsigned affine `w = s * q + b` (`0.5 B/wt` nibbles) + per-64 `(scale, bias)` FP16/BF16 pairs (`4 B/group`, `scale_mode = 10`) | `4.50` | `gfx115x`, `nax`, `msimd` |
| `22` | `SIOQ_TIER_AFFINE_Q6_G64` | 6-bit unsigned affine `w = s * q + b` (`3 B` per 4 weights) + per-64 `(scale, bias)` FP16/BF16 pairs (`4 B/group`, `scale_mode = 10`) | `6.50` | `gfx115x`, `nax`, `msimd`, `sm12x` |

### 7.1 Zero-Copy `mmap` GPU Binding & Kernel Execution per `layout_abi`
- **`layout_abi = 1 (nax)` (`16,384 B` align, Apple M5+ Metal 4.1 NAX):** `mmap(PROT_READ, MAP_PRIVATE)` -> `MTLDevice.newBufferWithBytesNoCopy`. Native NAX `matmul2d` MoE, router, SWA prefill, `Q6_g64`/`Q8_g64` affine trunks, `TFP6`/trellis MoE, direct-INT8 `SyAv`, `Q8_g32` global KV, and optional async ANE prefill overlap.
- **`layout_abi = 2 (msimd)` (`16,384 B` align, Apple M1–M4 Metal 3.2 SIMD, zero NAX):** `mmap(PROT_READ, MAP_PRIVATE)` -> `MTLDevice.newBufferWithBytesNoCopy`. Reads `nax` and `msimd` packs directly with zero repacking using fused Wave-3 / 4-column wide SIMD matvec (`r1c4/r2c4/r4c4`), FP16 trellis/FWHT-128, and speculative NVMe Engram prefetch (no `HINT` `int8` NAX kernels).
- **`layout_abi = 3 (sm12x)` (`4,096 B` align, NVIDIA Blackwell `sm_120`/`sm_121a`):** Default `64 MiB`-chunked `mmap(PROT_READ, MAP_PRIVATE)` -> `cudaMalloc` + `cudaMemcpy` + `madvise(MADV_DONTNEED)` for full DRAM bandwidth (`99%` of peak vs ~`70%` under `cudaHostRegisterMapped`; `SIOQ_MMAP_ZERO_COPY=1` enables opt-in `cudaHostRegisterMapped`, `cuda/sioq_sm12x.cu`). Native kernels include exact Weight-Byte Pre-Shift INT8 (`0-ULP` MXFP4), hardware `cvt` OCP `NVFP4`, Tensor Core `FP6 E2M3` (`6.25 bpw`, `4`-op `fma.rn.bf16x2` unpack, `0-ULP`), **v0.8.1 fused shared-expert-in-MoE** (executing `E2M3`/`MXFP8`/`BF16` shared-expert `gate+up+SwiGLU` and `down` as extra CTAs inside the `NVFP4` MoE decode/verify launch, eliminating side-stream fork/join syncs), zero-spill `bf16x2` `fp4_e4m3_block16` & Dual-TC `Q8_g32` KV attention, and Direct-INT8 `SyAv t3` + `FWHT-128`.
- **`layout_abi = 4 (gfx115x)` (`4,096 B` align, AMD RDNA 3.5 `gfx1151`):** `mmap(PROT_READ, MAP_PRIVATE)` -> `hipHostRegister(base, size, hipHostRegisterMapped)` -> `hipHostGetDevicePointer` (`hip/sioq_gfx115x.hip`, full GTT bandwidth with `< 1 s` warm load). Native Wave32 kernels include coalesced 4-lanes/group `Q4_g64` & `uint3` `Q6_g64`, `BM=64` grouped MoE `iu8` WMMA (`v_wmma_i32_16x16x16_iu8_w32`), 4-head Wave32 BF16 WMMA FlashAttention, Direct-INT8 `SyAv t3`, and lossless `NVFP4` SWAR decode.

---

## 8. v0.8 / v0.8.1 Direct-to-`INT8` Hadamard Codecs, `AUX_BLOB`, `.sioq-kv` & Shared Zig Modules

### 8.1 v0.8 `sioq_tier_t` Additions (Arithmetic-Only Definitions)

| Tier ID | Constant | Effective bpw | Arithmetic Definition |
| ---: | :--- | ---: | :--- |
| `17` | `SIOQ_TIER_HI8` | `8.000–8.125` | Hadamard (`ROT_H128` or `ROT_HWIDE`) + symmetric `int8 ∈ [-127..+127]` + `FP16` per-row (`SIOQ_SCALE_HI_ROW_F16`) or per-128-block (`SIOQ_SCALE_HI_G128_F16`) scale. |
| `23` | `SIOQ_TIER_HI6` | `6.000–6.125` | Hadamard (`ROT_H128` or `ROT_HWIDE`) + `4+2` split-plane `u6 ∈ [1..63]` (`(u6 << 2) ^ 0x80` -> signed `int8 ∈ [-124..+124]`, step `4`, exact zero at `u6 = 32`) + `FP16` per-row (`SIOQ_SCALE_HI_ROW_F16`) or per-128-block (`SIOQ_SCALE_HI_G128_F16`) scale. |
| `24` | `SIOQ_TIER_HI4` | `4.250–4.375` | Hadamard (`ROT_H128` or `ROT_HWIDE`) + symmetric `int4 ∈ [-7..+7]` (`4.000 bpw`) + per-16 linear `U4` sub-scale `m ∈ {1..16}` (`0.250 bpw`, `w_i8 = q4 * m ∈ [-112..+112]`) + MSE-clipped `FP16` super-scale: per-128 (`SIOQ_SCALE_HI4_G128_U4 = 13`, `4.375 bpw`) or zero-drain per-row (`SIOQ_SCALE_HI4_ROW_U4 = 15`, `4.25 + 16/K bpw`). In `v0.9.0`, `scales = [hi_super_f16 | hi4_sub_u4]` (`aux_bytes = 0`). |
| `25` | `SIOQ_TIER_AUX_BLOB` | — | Non-weight page-aligned auxiliary payload (`reserved[8] = subtype`: `1 = SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP`, `2 = SIOQ_AUX_SUBTYPE_PLE_TABLE`; `reserved[9] = version`; `reserved[10] bit0 = required`; own `payload_crc32`). |

*Note on `HI8` / `HI6` / `HI4` evaluation:* Offline gate tool `tools/sioq_hi_eval.py` evaluates `HI8`/`HI6`/`HI4` (`HI4_G128_U4` & `HI4_ROW_U4` MSE-clipped) SQNR, MSE, and FP64 logit KL against `Q6_g64`/`Q4_g64`/`NVFP4` before any checkpoint repack.

### 8.2 Fixed Activation Mode & Fail-Closed Compatibility Rules
1. **Fixed `act_mode` Contract:** Every `HINT6` / `HINT4` tensor MUST declare `act_mode = SIOQ_ACT_INT8_ROT` and execute with that fixed activation quantization uniformly across all batch sizes `M` (preserving `c=1 == c=4`, `resumed == fresh`, and `plain == drafted` exactness).
2. **Fail-Closed Validation:** Readers MUST reject unknown `tier > SIOQ_TIER_MAX` (and v0.7 readers MUST reject `tier >= 23`). For `SIOQ_TIER_AUX_BLOB`, readers MUST fail closed (`SIOQ_ERR_UNSUPPORTED`) on any unknown subtype with `required = 1`, and safely skip unknown subtypes with `required = 0`. Weight tensor walkers MUST skip `tier == 25`.

### 8.3 Decoupled Ephemeral `.sioq-kv` (`"SIOQKV01"`) Async NVMe Prefix Cache Format
Strictly separate from immutable `.sioq` weight files (`include/sioq_kv_cache.h`, `src/core/sioq_kv_cache.c`, `zig/siokv_cache.zig`):
- **Header:** `4,096 B` (`4 KiB`) aligned fixed header starting with magic `"SIOQKV01"` (`0x3130564B514F4953` LE) and header `CRC32C`.
- **Integrity Binding Key:** Refuses load (`SIOQ_ERR_KEY_MISMATCH`) unless all five fields match: `(target_weights_sha256[32], kv_profile_crc32c, engine_kv_abi_hash[32], tokenizer_template_hash[32], prefix_xxh3_128[16])`.
- **Per-Stripe Integrity & Async I/O:** Payload is divided into `256 KiB` stripes, each covered by an independent `CRC32C` stored in the stripe CRC table — verified with hardware CRC32C (`ARMv8.2 crc32cx` / `x86 SSE4.2`) overlapped with async NVMe `io_uring` + `O_DIRECT` (Linux) or multi-threaded GCD `pread` + GPU DMA blit (macOS).
- **FP4 Side-Contiguous Layout:** Supports token-major side-contiguous FP4 KV + per-16 E4M3 scale layout (`SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4`).
- **Security & Disk Quota:** Written atomically (`*.part -> rename`) with `0600` owner-only permissions and bounded by a scan-resistant ARC (`T1`/`T2` + `B1`/`B2`) / LRU quota manager.

### 8.4 Shared Reference Zig Runtime Modules (`zig/`)
To eliminate duplicated binary parsers and caching logic across serving backends, SiOQ v0.8.1 ships three standalone, zero-dependency Zig reference modules verified by `zig test`:
- **`zig/sioq_loader.zig`:** Cross-backend binary reader matching `include/sioq_format.h` byte-for-byte, enforcing fail-closed tier/`AUX_BLOB` validation, header/payload `CRC32C`, `drafter_target_sha256` pairing, and per-ABI memory policy (`16 KiB` Metal `newBufferWithBytesNoCopy`, `4 KiB` HIP `hipHostRegisterMapped`, `64 MiB`-chunked CUDA `mmap -> cudaMalloc + MADV_DONTNEED`).
- **`zig/siokv_cache.zig`:** Wire-compatible `"SIOQKV01"` reader/writer implementing the 5-part binding key, `256 KiB` stripe `CRC32C`, `0600` atomic writes, and ARC (`T1`/`T2` + `B1`/`B2`) eviction tracker.
- **`zig/sam_lookup.zig`:** Fixed-arena `O(1)` amortized Suffix Automaton (`SamLookup`) speculative draft matcher (`< 5 µs` lookup up to `131K+` context, zero hot-path allocations, zero GPU DRAM traffic).

---

## 9. `v0.9.0` Unified Two-Family Quantization Architecture, `POP25`, `ABI_CANONICAL`, & `sioq_repack_abi`

Version `0.9.0` consolidates all new packs onto two canonical mathematical families (`Family H` and `Family T`) cleanly decoupled from silicon tile ABIs:

1. **Family H (`4.0–8.25 bpw`):**
   - Direct-`INT8` Hadamard stack: **`HI8`** (`SIOQ_TIER_HI8 = 17`), **`HI6`** (`SIOQ_TIER_HI6 = 23`), and **`HI4`** (`SIOQ_TIER_HI4 = 24`) with mandatory MSE-clipped super-scales (`SIOQ_TFLAG_MSE_CLIPPED`), supporting both max-quality `SIOQ_SCALE_HI4_G128_U4 = 13` and zero-drain `SIOQ_SCALE_HI4_ROW_U4 = 15` (`scales = [hi_super_f16 | hi4_sub_u4]`, `aux_bytes = 0`).
   - Selective **`SIOQ_ROT_HWIDE = 2`** (`rot_width <= 4096`) on multi-head / high-crest projections (`o_proj`, `shared_down`, `lm_head`) with `SIOQ_ROT_H128 = 1` on routed experts and shared per-layer `±1` MoE seeds (`SIOQ_TFLAG_SHARED_MOE_SEED`).
   - Native OCP microscaling stack: **`MXFP4`** (`4`), **`NVFP4`** (`5`, unrotated `SIOQ_ROT_NONE`), **`FP6_E2M3`** (`20`), and **`FP8_E4M3`** (`3`).
2. **Family T (`0.75–3.00 bpw` Capacity/Fit Tier):**
   - **`SIOQ_CB_POP25 = 8`** (`m = (state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u; q_i8 = popcount(m) - 12 ∈ [-12..+12]`, `RMS = sqrt(6)`): universal direct-`INT8` closed `ring128` trellis codebook across `0.75–3.00 bpw` (`SIOQ_TIER_TRELLIS_I8 = 6`), with `SIOQ_CB_POP7 = 7` retained for backward compatibility and `SIOQ_CB_RESERVED_9 = 9` strictly rejected.
3. **Portable Canonical Distribution & Lossless Repack (`SIOQ_ABI_CANONICAL = 16`, `SIOQ_HDR_FLAG_CANONICAL`):**
   - `sioq_compute_weights_sha256()` computes a deterministic FIPS 180-4 SHA-256 over `"SIOQ-WEIGHTS-V9\0"` + lexicographically sorted weight descriptors/payloads + sorted `REQUIRED` `AUX_BLOB`s (excluding `layout_abi`, offsets, alignment padding, and optional `AUX_BLOB`s).
   - `sioq_repack_abi()` performs single-pass lossless ABI repack preserving `weights_sha256` and `0-ULP` dequant parity across all runtime ABIs (`APPLE_NAX`, `NV_SM12X`, `AMD_GFX115X`, `INTEL_XE2`, `NV_SM90`, `AMD_CDNA3`, etc.), automatically applying the `AMD_CDNA3` (`gfx942`) `FP8 E4M3FN -> E4M3FNUZ` (`0x80 -> 0x00` scrub + exact `×2` scale re-bias, `SIOQ_ABI_FLAG_CDNA3_FNUZ`) safety guard.
   - Offline static-graph targets (client NPUs & cloud systolic ASICs) are exported from `SIOQ_ABI_CANONICAL` via `tools/sioq_export.py` (`Family H` only; procedural `Family T` trellises fail closed).

---

## 10. `v0.9.1` Compact `nf4_row` Host PLE Tables & `.sioq-scales` Calibration Overlays

Version `0.9.1` (`version_major = 9`, `version_minor = 1`, wire magic `"SIOQ0001"`) adds two backward-compatible container extensions without allocating new container header flags or breaking existing `v0.9.0` readers:

### 10.1 Compact `nf4_row` Host PLE Encoding (`SIOQ_PLE_ENC_NF4_ROW`)
- **AUX_BLOB Metadata:** Stored inside `SIOQ_TIER_AUX_BLOB (25)` with `reserved[8] = SIOQ_AUX_SUBTYPE_PLE_TABLE (2)`, `reserved[9] = 1`, `reserved[10]` = flags (`required` bit0), and `reserved[11] = sioq_ple_enc_t` (`0 = SIOQ_PLE_ENC_BF16`, `1 = SIOQ_PLE_ENC_FP16`, `2 = SIOQ_PLE_ENC_NF4_ROW`).
- **Self-Describing 64-Byte Table Header (`sioq_ple_table_header_t`):** Magic `"SIOQPLE1"` (`0x31454C50514F4953` LE), `version = 1`, `encoding`, `num_rows`, `row_dim`, `row_stride_bytes`, 64-byte-aligned `data_offset`, and `header_crc32`.
- **Per-Row Wire Layout (`2 + dim / 2` bytes; `66 B/row` for `dim = 128`, `-74.2%` vs BF16):**
  - Bytes `0..1`: little-endian `uint16_t` BF16 per-row absmax scale (`0x0000` for all-zero rows; NaN/Inf rejected).
  - Bytes `2 .. 1 + dim/2`: packed 4-bit NormalFloat4 indices (`low nibble` = even element `2j`, `high nibble` = odd element `2j + 1`) indexed into the 16-level `SIOQ_NF4_LUT[16]` codebook (`sioq_ple_nf4_encode_row` / `sioq_ple_nf4_decode_row` / `sioq_ple_table_lookup_f32`, mirrored in `zig/sioq_loader.zig`).
  - Reduces host RAM / disk footprint by `74.2%` with `0 B` GPU VRAM impact.

### 10.2 Decoupled Scale-Only Calibration Sidecar Overlay (`"SIOQSC01"`, `.sioq-scales`)
Strictly decoupled from immutable `.sioq` weight shards (`include/sioq_format.h`, `src/core/sioq_format.c`, `zig/sioq_loader.zig`), enabling lightweight post-quantization KL calibration patches (`< 50 MB`) on multi-hundred-GB models without re-uploading weight shards:
- **128-Byte Header (`sioq_scale_overlay_header_t`):** Magic `"SIOQSC01"` (`0x31304353514F4953` LE), `version = 0.9.1`, `entry_count`, `flags` (`SIOQ_SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC`), `entry_table_offset`, 4 KiB-aligned `payload_offset`, mandatory non-zero `target_weights_sha256[32]`, optional `target_source_sha256[32]`, and `header_crc32`.
- **192-Byte Per-Tensor Patch Entry (`sioq_scale_overlay_entry_t`):** `name[128]`, `expected_tier` (never `AUX_BLOB`), `expected_scale_mode`, `scale_dtype` (`RAW`, `FP16`, `BF16`, `FP32`, `E4M3`, `UE8M0`), optional `expected_base_scale_crc32`, 64 B-aligned `data_offset`, `data_bytes` (must equal base `scale_bytes > 0`), and `payload_crc32`.
- **Fail-Closed Safety Contract (`sioq_scale_overlay_validate_against` & `sioq_reader_tensor_views_healed`):**
  1. Verifies cryptographic binding against base container `weights_sha256` (and optional `source_sha256`) -> `SIOQ_ERR_KEY_MISMATCH` on drift.
  2. Verifies base tensor payload `CRC32C` (and optional full container `CRC32C`) *before* substituting any scale buffer.
  3. Rejects any `NaN` or `±Inf` across `FP16`, `BF16`, `FP32`, `E4M3` (`0x7F`/`0xFF`), `UE8M0` (`0xFF`), and composite `HI4` leading `FP16` super-scales.
  4. Substitutes **only** the zero-copy `mmap` `scales` view; quantized `data` and `aux` pointers remain untouched.
