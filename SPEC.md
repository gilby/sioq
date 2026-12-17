# SiOQ Binary Format & Arithmetic Specification

**Version:** `0.9.7` *(wire container ABI `0.9.7`: magic `"SIOQ0001"`, `version_major = 9`, `version_minor = 7`; reader backward-compatible with `v0.5` `"SIOQ0000"` and `v0.6..v0.9` `"SIOQ0001"` 256-byte headers/descriptors)*  
**Positioning:** SiOQ is a **zero-copy mmap weight format and mixed-precision packaging/kernel** specification designed to stay strictly hardware- and model-agnostic at the container layer while cleanly separating canonical quantization math (`Family H` & `Family T`), silicon ISA tile ABIs (`layout_abi`), offline static-graph export targets (`sioq_export_graph`), and companion sidecars (`.sioq-kv`, `.sioq-scales`, `.sioq-hi`).  
**Normative Source of Truth:** [`include/sioq_format.h`](include/sioq_format.h) and [`include/sioq_kv_cache.h`](include/sioq_kv_cache.h) are normative for all binary constants, struct layouts, bitmasks, and enum IDs. [`tests/test_spec_sync.py`](tests/test_spec_sync.py) enforces 1:1 parity across `SPEC.md`, `include/sioq_format.h`, `tools/sioq_convert.py`, and `zig/sioq_loader.zig` in CI. Hardware and model serving receipts live separately in [`BENCHMARKS.md`](BENCHMARKS.md).

---

## 1. Multi-Shard Binary Container Layout (`.sioq`)

GPU drivers and operating systems enforce per-buffer mapping limits and distinct virtual-memory page sizes (`16,384 B` on Apple Silicon; `4,096 B` on Linux CUDA, ROCm/HIP, Vulkan, and portable canonical containers). A single monolithic file therefore cannot be portably mapped into one zero-copy GPU buffer across heterogeneous hardware.

`SiOQ` splits models into a directory of page-aligned shard files:

```text
<model_dir>/
  model-00000.sioq    # Header (256 B) + Tensor Descriptor Table + Shard 0 Payload (page-aligned)
  model-00001.sioq    # Header (256 B) + Shard 1 Payload (page-aligned)
  ...
  model-000NN.sioq    # Up to SIOQ_MAX_SHARDS = 64 shards; default cap = 16 GiB/shard
```

Every non-empty payload slice (`data`, `scales`, `aux`) begins at an offset aligned to `payload_align_bytes`, whose default is determined by `sioq_abi_default_align(layout_abi)`:
- **`16,384 B`** (`16 KiB`) for `SIOQ_ABI_DEFAULT (0)`, `SIOQ_ABI_APPLE_NAX (1)`, and `SIOQ_ABI_APPLE_MSIMD (2)` (direct `MTLDevice.newBufferWithBytesNoCopy`).
- **`4,096 B`** (`4 KiB`) for `SIOQ_ABI_NV_SM12X (3)` through `SIOQ_ABI_NV_SM89 (13)` and `SIOQ_ABI_CANONICAL (16)` (`mmap()` + `hipHostRegisterMapped`, chunked VRAM staging, or opt-in `cudaHostRegisterMapped`).

### 1.1 File Header (`sioq_file_header_t`, 256 Bytes Packed, Little-Endian)

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `8` | `magic` | `0x31303030514F4953` (`"SIOQ0001"` LE, `v0.6..v0.9`; `v0.5` `"SIOQ0000"` accepted on read) |
| `8` | `2` | `version_major` | `5`, `6`, `7`, `8`, or `9` (pre-1.0 semantic version `0.{major}.{minor}`) |
| `10` | `2` | `version_minor` | `7` for `0.9.7` (`6` for `0.9.6`; `5` for `0.9.5`; `4` for `0.9.4`; `3` for `0.9.3`; `2` for `0.9.2`; `1` for `0.9.1`; `0` for `0.9.0`/`0.8.0`/`0.7.0`) |
| `12` | `4` | `header_bytes` | `256` |
| `16` | `4` | `profile` | `0=L0_LOSSLESS`, `1=P1_TRELLIS`, `2=P2_FAST_PROMPT`, `3=P3_INT8_EXACT`, `4=P1_MIXED_V6` |
| `20` | `4` | `shard_index` | `0 .. shard_count - 1` |
| `24` | `4` | `shard_count` | Total shards in directory (`1..64`) |
| `28` | `4` | `tensor_count` | Total tensors across all shards (authoritative in shard `0`) |
| `32` | `8` | `max_shard_bytes` | Configured per-shard byte ceiling (`<=` target runtime max buffer mapping size) |
| `40` | `8` | `tensor_table_offset` | Byte offset of `sioq_tensor_desc_t[tensor_count]` in shard `0` (`0` in shards `> 0`) |
| `48` | `8` | `payload_offset` | Page-aligned start of tensor payloads in this shard |
| `56` | `8` | `payload_bytes` | Total payload bytes in this shard |
| `64` | `4` | `flags` | Bitmask (`SIOQ_HDR_FLAG_*`, see §1.2) |
| `68` | `4` | `header_crc32` | CRC32C (Castagnoli `0x82F63B78`) over the 256-byte header with this field zeroed |
| `72` | `32` | `source_sha256` | SHA-256 of upstream base checkpoint identity |
| `104` | `32` | `weights_sha256` | Library-computed logical identity SHA-256 (`sioq_compute_weights_sha256`, invariant across `sioq_repack_abi`) |
| `136` | `32` | `drafter_target_sha256` | Companion drafter binding (target `source_sha256` or pinned `weights_sha256`; zero if target checkpoint) |
| `168` | `4` | `layout_abi` | Silicon ISA tile ABI (`0..13`, `16=CANONICAL`, see §1.5) |
| `172` | `4` | `payload_align_bytes` | Payload alignment in bytes (`0` -> `sioq_abi_default_align(layout_abi)`; or explicit `16384`, `4096`, `64`) |
| `176` | `8` | `tile_m, tile_n, tile_k, abi_flags` | Four `uint16_t` native tile geometry hints & fail-closed ABI flags (`bit 0=CDNA3_FNUZ`, `bit 1=DISCRETE_STAGING`, `bit 2=FP6_SPLIT_4_2`; unknown bits rejected with `SIOQ_ERR_UNSUPPORTED`) |
| `184` | `16` | `reserved[0..15]` | Embedded `sioq_kv_profile_t` (see §1.6) when `SIOQ_HDR_FLAG_HAS_KV_PROFILE` is set; zero-filled otherwise |
| `200` | `56` | `reserved[16..71]` | Zero-filled and reserved for future versions |

### 1.2 Container Header Flags (`flags`)

Normative active bit assignments matching [`include/sioq_format.h`](include/sioq_format.h) (`bits 0..25`; bits `4`, `10`, `17`, `18` are unassigned and available for reuse):

| Bit | Constant | Meaning |
| :---: | :--- | :--- |
| `0` | `SIOQ_HDR_FLAG_ZERO_ULP` | `Class A` `0-ULP` determinism contract enforced |
| `1` | `SIOQ_HDR_FLAG_K64_ASC` | `K = 64` ascending-`K` `fp32` joins enforced |
| `2` | `SIOQ_HDR_FLAG_PER_EXPERT_TIER` | Histogram-guided heterogeneous per-expert MoE banks (`SIOQ_TIER_MIXED_EXPERT_BANK`) |
| `3` | `SIOQ_HDR_FLAG_PAIR_MAJOR` | `[OT/2][IT][2][n]` pair-major trellis tile ordering |
| `5` | `SIOQ_HDR_FLAG_I8_HEAD` | Symmetric `INT8` certified LM head (`SIOQ_TIER_I8_HEAD`) |
| `6` | `SIOQ_HDR_FLAG_DRAFT_FP4` | `Class A` target-exact `MXFP4` speculative drafter weights |
| `7` | `SIOQ_HDR_FLAG_WOA_MXFP8_EXACT` | Exact round-trip `FP8` projection weights |
| `8` | `SIOQ_HDR_FLAG_EP_IN_TP` | `128`-aligned `Col-TP` / `Row-TP` / `EP-in-TP` sharding (`TP = 2/4/8`) |
| `9` | `SIOQ_HDR_FLAG_LAYER_MAJOR_HESSIAN` | Calibrated via layer-major Hessian/imatrix capture |
| `11` | `SIOQ_HDR_FLAG_FUSED_SV_FWHT` | Fused `sv * FWHT-128` prefill/decode epilogue |
| `12` | `SIOQ_HDR_FLAG_HOT_COLD_SPLIT` | Contiguous hot fast-tier experts before cold experts |
| `13` | `SIOQ_HDR_FLAG_FP4_HEAD` | Zero-copy `E2M1 + f16-g32 + err_l2` LM head (`SIOQ_TIER_FP4_HEAD`) |
| `14` | `SIOQ_HDR_FLAG_A8_PREFILL` | Optional zero-copy `W_i8` dense prefill companion (`SIOQ_TIER_HI8`) |
| `15` | `SIOQ_HDR_FLAG_INLINE_NON_EXPERT` | Static non-expert weights stored page-aligned in `.sioq` |
| `16` | `SIOQ_HDR_FLAG_L0_HOT_CLUSTERED` | Lossless L0 fast-tier experts clustered hot-first (`0-ULP`) |
| `19` | `SIOQ_HDR_FLAG_WIDE_FWHT` | Wide 2-sided Sylvester FWHT (`rot_in <= 4096`, `rot_out <= 128`) |
| `20` | `SIOQ_HDR_FLAG_WEIGHTS_SHA256` | Header carries `weights_sha256` & `drafter_target_sha256` |
| `21` | `SIOQ_HDR_FLAG_HAS_KV_PROFILE` | Header embeds 16-byte `sioq_kv_profile_t` at `reserved[0..15]` (bytes `184..199`) |
| `22` | `SIOQ_HDR_FLAG_HAS_AUX_REQUIRED` | Container includes at least one required `SIOQ_TIER_AUX_BLOB` (`reserved[10] bit0 = 1`) |
| `23` | `SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL` | Container includes at least one optional `SIOQ_TIER_AUX_BLOB` (`reserved[10] bit0 = 0`) |
| `24` | `SIOQ_HDR_FLAG_CANONICAL` | Portable unswizzled canonical distribution container (`SIOQ_ABI_CANONICAL = 16`) |
| `25` | `SIOQ_HDR_FLAG_HOT_COMPANION` | Page-aligned hot-expert companion shard (`SIOQHI01`) |

### 1.3 Tensor Descriptor (`sioq_tensor_desc_t`, 256 Bytes Packed, Little-Endian)

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `128` | `name` | NUL-terminated UTF-8 tensor key |
| `128` | `4` | `shard_index` | Shard file index containing this tensor's `data`, `scales`, and `aux` |
| `132` | `4` | `tier` | `sioq_tier_t` (see §2.1; unassigned/unknown IDs fail closed) |
| `136` | `4` | `act_mode` | `0=SIOQ_ACT_FP16`, `1=SIOQ_ACT_BF16`, `2=SIOQ_ACT_I8_ROT` (per-token), `3=SIOQ_ACT_I8_BLK128` (per-`K=128` block, TP-invariant; unknown `> 3` fail closed) |
| `140` | `4` | `rotation` | `0=SIOQ_ROT_NONE`, `1=SIOQ_ROT_H128` (`H_128 D_L W D_R H_128`), `2=SIOQ_ROT_HWIDE` (`H_{rot_out} D_L W D_R H_{rot_in}`, `rot_in <= 4096`) |
| `144` | `4` | `scale_mode` | `sioq_scale_mode_t` (see §2.2; unassigned/unknown IDs fail closed) |
| `148` | `4` | `codebook` | `sioq_codebook_t` (see §2.3; unassigned/unknown IDs fail closed) |
| `152` | `2` | `rate_q4` | Quarter-step trellis rate (`bpw × 4` ∈ `{3..20}` for `0.75..5.00 bpw`); `0` or nominal `bpw × 4` for block tiers |
| `154` | `2` | `state_bits` | `12` (4,096-state fast) or `16` (65,536-state full SNR) for trellis; `0` otherwise |
| `156` | `4` | `rows` | Output channels `N` (or `num_experts × N` for stacked MoE banks) |
| `160` | `4` | `cols` | Input channels `K` |
| `164` | `4` | `num_experts` | `1` for dense projections; `E` for stacked MoE banks |
| `168` | `4` | `split_k_groups` | Split-K group count (default `4`) |
| `172` | `8` | `data_offset` | Page-aligned byte offset of primary codes in `shard_index` |
| `180` | `8` | `data_bytes` | Byte length of primary codes |
| `188` | `8` | `scale_offset` | Page-aligned byte offset of scales (`0` if `scale_bytes == 0`) |
| `196` | `8` | `scale_bytes` | Byte length of scales |
| `204` | `8` | `aux_offset` | Page-aligned byte offset of auxiliary data (`sioq_expert_tier_entry_t[num_experts]`, `FP4_HEAD`/`I8_HEAD` `err_l2`, or legacy `v0.8` split-`aux` `HI4` super-scales) |
| `212` | `8` | `aux_bytes` | Byte length of auxiliary data (`0` for `v0.9` contiguous `HI4` scales) |
| `220` | `8` | `rot_seed_left` | SplitMix64 seed for left diagonal signs `D_L` |
| `228` | `8` | `rot_seed_right` | SplitMix64 seed for right diagonal signs `D_R` |
| `236` | `4` | `payload_crc32` | Streaming CRC32C over `data` followed by `scales` followed by `aux` |
| `240` | `16` | `reserved` | `[0]=tensor_flags` (`bit0=CLASS_B_A16_DECODE`, `bit1=MSE_CLIPPED`, `bit2=SHARED_MOE_SEED`, `bit3=CURVETQ_NOROT`, `bit4=SINQ_NORM`, `bit5=ROW_CONTIG_RING`), `[1]=rot_in_log2`, `[2]=rot_out_log2`, `[3..7]=0`; for `AUX_BLOB` ONLY: `[8]=aux_subtype`, `[9]=aux_version`, `[10]=aux_flags (bit0=required)`, `[11]=ple_encoding`; `[12..15]=0` |

### 1.4 Per-Expert Heterogeneous Tier Descriptor (`sioq_expert_tier_entry_t`, 32 Bytes Packed)

When `desc.tier == SIOQ_TIER_MIXED_EXPERT_BANK (14)`, `aux` begins with `num_experts` tightly packed 32-byte entries (`aux_bytes >= num_experts * 32`), allowing a single MoE bank to combine hot fast-tier experts (`sioq_tier_is_hot_fast(sub_tier)`: `MXFP4`, `NVFP4`, `AFFINE_Q4_G64`, `HI4`, or `HSQ4`) with lower-bit trellis or PRQ cold experts (`TRELLIS_I8`, `PRQ_I8`):

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `4` | `expert_id` | `0 .. num_experts - 1` (bijective logical index) |
| `4` | `2` | `sub_tier` | Active `sioq_tier_t` (`MXFP4`, `NVFP4`, `AFFINE_Q4_G64`, `HI4`, `HSQ4`, `PRQ_I8`, or `TRELLIS_I8`) |
| `6` | `2` | `rate_q4` | `0` for native FP4; `3..20` (`0.75..5.00 bpw`) for trellis |
| `8` | `2` | `codebook` | Active `sioq_codebook_t` (`0=NONE` for non-trellis; `1=CPT_I8`, `2=CPT_FP8`, or `8=POP25` for `TRELLIS_I8`) |
| `10` | `2` | `flags` | Bit `0`: `PAIR_MAJOR`; Bit `2`: `DIRICHLET_FLOORED`; Bit `3`: `HOT_CONTIG` |
| `12` | `4` | `data_bytes` | Byte length of this expert's code slice |
| `16` | `8` | `data_rel_off` | `128 B`-aligned offset relative to `desc.data_offset` |
| `24` | `4` | `scale_rel_off` | Offset relative to `desc.scale_offset` |
| `28` | `4` | `scale_bytes` | Byte length of this expert's scale slice |

#### 1.4.1 Per-128-Neuron Variable-Rate Slab Descriptor (`sioq_slab_desc_t`, 16 Bytes Packed)

When `desc.tier == SIOQ_TIER_SLAB_TRELLIS_I8 (19)` (`v0.9.7`), `rows` and `cols` MUST be positive multiples of `128`, and `aux` holds exactly `num_slabs = rows / 128` tightly packed 16-byte descriptors (`aux_bytes == num_slabs * 16`). Every 128-neuron slab uses a uniform trellis `rate_q4 ∈ [8..16]` (`2.00..4.00 bpw`, excluding unassigned `15`) and canonical `ring128` bitstream + shared `TILE128_FP16`, `TRELLIS_G128_F16`, or `TRELLIS_ROW_U4_G128` scales:

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `2` | `rate_q4` | Quarter-step trellis rate ∈ `{8,9,10,11,12,13,14,16}` (`2.00..4.00 bpw`; uniform within this 128-neuron slab) |
| `2` | `2` | `codebook` | Active trellis `sioq_codebook_t` (`1=CPT_I8`, `2=CPT_FP8`, or `8=POP25`; rejects `0=NONE` and unknown IDs) |
| `4` | `4` | `data_bytes` | Exact byte length of this 128-row slab (`4 * (cols / 128) * sioq_ring128_group_bytes(rate_q4)`) |
| `8` | `8` | `data_rel_off` | `128 B`-aligned byte offset relative to `desc.data_offset` (strictly in-bounds, overflow-safe, pairwise non-overlapping) |

### 1.5 Silicon ISA Tile Layout ABIs (`sioq_layout_abi_t`)

| ABI ID | Constant | Default Align | Target Silicon Generation | Memory / Loading Policy |
| ---: | :--- | ---: | :--- | :--- |
| `0` | `SIOQ_ABI_DEFAULT` | `16384` | Default / implicit Apple NAX | `mmap` -> `MTLDevice.newBufferWithBytesNoCopy` |
| `1` | `SIOQ_ABI_APPLE_NAX` | `16384` | Apple Metal 4.1 NAX (`g17+`) | `mmap` -> `MTLDevice.newBufferWithBytesNoCopy` |
| `2` | `SIOQ_ABI_APPLE_MSIMD` | `16384` | Apple Metal 3.2 SIMD (`g13–g15`) | `mmap` -> `MTLDevice.newBufferWithBytesNoCopy` |
| `3` | `SIOQ_ABI_NV_SM12X` | `4096` | NVIDIA Blackwell Workstation/Edge (`sm_120`, `sm_121a`) | Chunked `64 MiB` `cudaMalloc` + `MADV_DONTNEED` (or opt-in `cudaHostRegisterMapped`) |
| `4` | `SIOQ_ABI_AMD_GFX115X` | `4096` | AMD RDNA 3.5 WMMA (`gfx1151`) | `mmap` -> `hipHostRegisterMapped` (zero-copy GTT) |
| `5` | `SIOQ_ABI_NV_SM8X` | `4096` | NVIDIA Ampere (`sm_80`, `sm_86`; INT8/BF16 Tensor Cores) | Chunked `64 MiB` `cudaMalloc` + `MADV_DONTNEED` |
| `6` | `SIOQ_ABI_NV_SM70` | `4096` | NVIDIA Volta FP16 (`sm_70`) | Chunked `64 MiB` `cudaMalloc` + `MADV_DONTNEED` |
| `7` | `SIOQ_ABI_NV_SM100` | `4096` | NVIDIA Datacenter Blackwell (`sm_100`) | Chunked `64 MiB` `cudaMalloc` + `MADV_DONTNEED` |
| `8` | `SIOQ_ABI_NV_SM90` | `4096` | NVIDIA Hopper WGMMA (`sm_90a`) | Chunked `64 MiB` `cudaMalloc` + `MADV_DONTNEED` |
| `9` | `SIOQ_ABI_AMD_CDNA3` | `4096` | AMD Instinct CDNA 3 MFMA (`gfx942`, `E4M3FNUZ` guard) | Chunked `64 MiB` discrete VRAM staging |
| `10` | `SIOQ_ABI_AMD_CDNA4` | `4096` | AMD Instinct CDNA 4 MXFP MFMA (`gfx950`) | Chunked `64 MiB` discrete VRAM staging |
| `11` | `SIOQ_ABI_AMD_RDNA4` | `4096` | AMD RDNA 4 Wave32 WMMA (`gfx120x`) | `mmap` -> `hipHostRegisterMapped` / discrete staging |
| `12` | `SIOQ_ABI_INTEL_XE2` | `4096` | Intel Arc Battlemage / Xe2 (`SIMD16` DPAS) | Vulkan `VK_KHR_cooperative_matrix`, `64 MiB` discrete staging |
| `13` | `SIOQ_ABI_NV_SM89` | `4096` | NVIDIA Ada Lovelace (`sm_89`, native FP8 Tensor Cores) | Chunked `64 MiB` `cudaMalloc` + `MADV_DONTNEED` |
| `16` | `SIOQ_ABI_CANONICAL` | `4096` | Portable unswizzled canonical row-major ABI | Host `mmap` for `sioq_repack_abi` & `sioq_export_graph` |

### 1.6 Embedded KV Cache Profile (`sioq_kv_profile_t`, 16 Bytes Packed)

Stored at `sioq_file_header_t.reserved[0..15]` (bytes `184..199`) when `SIOQ_HDR_FLAG_HAS_KV_PROFILE` (bit `21`) is set:

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `1` | `global_k_fmt` | `sioq_kv_fmt_t` (`0=NONE`, `1=BF16`, `2=FP16`, `3=FP8_E4M3`, `4=Q8_G32`, `5=FP4_E4M3_BLK16`, `6=FWHT128_FP4`, `7=Q4_G32`) |
| `1` | `1` | `global_v_fmt` | `sioq_kv_fmt_t` for global attention `V` |
| `2` | `1` | `swa_kv_fmt` | `sioq_kv_fmt_t` for sliding-window / local attention KV |
| `3` | `1` | `flags` | Bit `0`: `FWHT_ROTATED`; Bit `1`: `SIDE_CONTIG_FP4`; Bit `2`: `ASYM_KV`; Bit `3`: `SPARSE_INDEXED`; Bit `4`: `DAMP_STATE` (decay-aware `Q8`/`Q6`/`Q4` recurrent state quantization) |
| `4` | `4` | `auto_q8_ctx_thr` | Context threshold (tokens) to enable Q8 KV (`0` = unset) |
| `8` | `4` | `swa_window` | Sliding-window length in tokens (`0` = full attention) |
| `12` | `4` | `profile_crc32c` | CRC32C over bytes `0..11` of `sioq_kv_profile_t` |

---

## 2. Normative Registries (Tiers, Scale Modes, Codebooks)

Active numeric wire IDs are frozen across `v0.6..v0.9`. Unassigned numeric slots MUST be rejected fail-closed (`SIOQ_ERR_UNSUPPORTED`) on both write and read so they remain cleanly reusable in future versions.

### 2.1 Tensor Tier Registry (`sioq_tier_t`)

Slots `0..25` are active; slots `>= 26` fail closed.

| Tier ID | Constant | Family | Nominal bpw | Format & Arithmetic Definition |
| ---: | :--- | :--- | ---: | :--- |
| `0` | `SIOQ_TIER_NATIVE_BF16` | Native | `16.000` | Uncompressed IEEE bfloat16 |
| `1` | `SIOQ_TIER_NATIVE_FP16` | Native | `16.000` | Uncompressed IEEE binary16 |
| `2` | `SIOQ_TIER_NATIVE_FP32` | Native | `32.000` | Uncompressed IEEE binary32 |
| `3` | `SIOQ_TIER_FP8_E4M3` | Family H | `8.250` | Native OCP FP8 `E4M3FN` + per-32 `UE8M0` (or block FP32) scales |
| `4` | `SIOQ_TIER_MXFP4` | Family H | `4.250` | Native OCP `MXFP4` (`K=32`, `E2M1` nibbles + `UE8M0` raw or Top-3 packed scales) |
| `5` | `SIOQ_TIER_NVFP4` | Family H | `4.500` | Native `NVFP4` (`K=16`, `E2M1` nibbles + per-16 `E4M3FN` scale + global `FP32` scale; `ROT_NONE`) |
| `6` | `SIOQ_TIER_TRELLIS_I8` | Family T | `0.75–5.00` | Coalesced `32 × 128` closed circular `ring128` trellis (`POP25`, `CPT_I8`, or `CPT_FP8`; rotated or rotation-free `CurveTQ`; optional `SIOQ_TFLAG_ROW_CONTIG_RING`) |
| `7` | `SIOQ_TIER_PRQ_I8` | Family H | `2.000` | Stateless 16-bit seed -> 8 `int8` pseudo-random vector quantization + per-row `FP16` scale (static-NPU exportable) |
| `8` | `SIOQ_TIER_PRQ_FP4` | Family H | `2.000` | Stateless 16-bit seed -> 8 `E2M1` FP4 pseudo-random vector quantization + per-row `FP16` scale |
| `9` | `SIOQ_TIER_ENGRAM_TANS_FP8` | Lossless | `~5–8` | `256 B` row-framed 12-bit `tANS` compressed FP8 lookup table + packed `UE8M0` scales |
| `10` | `SIOQ_TIER_L0_BF16_TOP3` | Lossless | `~11–13` | Bit-exact 0-diff lossless BF16 packing: raw sign+mantissa byte + global Top-3 exponent 2-bit codes + escape stream |
| `11` | `SIOQ_TIER_FP6_E3M2` | Family H | `6.250` | Native OCP MX v1.0 6-bit FP6 `E3M2` (`3 B` / 4 weights, `±28.0` wide dynamic range) + per-32 `UE8M0` L2-optimal scales |
| `12` | `SIOQ_TIER_I8_HEAD` | Lossless/Head | `8.500` | Symmetric per-32 `int8` + `FP16` scale + Cauchy-Schwarz `err_l2` certified LM head |
| `13` | `SIOQ_TIER_DRAFT_MXFP4` | Draft | `4.250` | `Class A` target-exact `MXFP4` speculative drafter weights |
| `14` | `SIOQ_TIER_MIXED_EXPERT_BANK` | MoE Bank | Mixed | Heterogeneous per-expert MoE bank (`aux` = `sioq_expert_tier_entry_t[num_experts]`) |
| `15` | `SIOQ_TIER_AFFINE_Q8_G64` | Family H | `8.500` | 8-bit unsigned affine `w = s * q + b` (`1 B/wt`) + per-64 `(scale, bias)` FP16/BF16 pairs |
| `16` | `SIOQ_TIER_FP4_HEAD` | Head | `4.500` | Zero-copy `E2M1` + per-32 `FP16` scale + `err_l2` draft/certified LM head |
| `17` | `SIOQ_TIER_HI8` | Family H | `8.00–8.125` | Hadamard (`ROT_H128` or `ROT_HWIDE`) + symmetric `int8 ∈ [-127..+127]` + `FP16` row or g128 scale |
| `18` | `SIOQ_TIER_HSQ4` | Family H | `4.250` | Hierarchical sub-scale 4-bit direct-`INT8`: zero-LUT `HSQ4-Unif-G8` (`SIOQ_SCALE_HSQ4_ROW_U2_G8`) or 16B Gaussian LUT `HSQ4-Gauss-G16-U4` (`SIOQ_SCALE_HSQ4_ROW_U4_G16`) |
| `19` | `SIOQ_TIER_SLAB_TRELLIS_I8` | Family T | `2.00–4.00` | `v0.9.7` 128-neuron variable-rate `ring128` trellis slabs (`aux` = `sioq_slab_desc_t[rows/128]`, uniform `rate_q4 ∈ [8..16]` per slab) |
| `20` | `SIOQ_TIER_FP6_E2M3` | Family H | `6.250` | Native OCP 6-bit FP6 `E2M3` (`3 B` / 4 weights, LSB-packed) + per-32 `UE8M0` scales |
| `21` | `SIOQ_TIER_AFFINE_Q4_G64` | Family H | `4.500` | 4-bit unsigned affine `w = s * q + b` (`0.5 B/wt`) + per-64 `(scale, bias)` FP16/BF16 pairs |
| `22` | `SIOQ_TIER_AFFINE_Q6_G64` | Family H | `6.500` | 6-bit unsigned affine `w = s * q + b` (`3 B` / 4 wts) + per-64 `(scale, bias)` FP16/BF16 pairs |
| `23` | `SIOQ_TIER_HI6` | Family H | `6.00–6.125` | Hadamard + `4+2` split-plane `u6 ∈ [1..63]` (`(u6 << 2) ^ 0x80` -> `int8 ∈ [-124..+124]`, step `4`) + `FP16` row/g128 scale |
| `24` | `SIOQ_TIER_HI4` | Family H | `4.25–4.375` | Hadamard + symmetric `int4 ∈ [-7..+7]` + per-16 linear `U4` sub-scale `m ∈ [1..16]` (`w_i8 = q4 * m ∈ [-112..+112]`) + MSE-clipped `FP16` super-scale |
| `25` | `SIOQ_TIER_AUX_BLOB` | Aux | — | Non-weight page-aligned auxiliary payload (`reserved[8]=subtype`, `[9]=version`, `[10] bit0=required`, `[11]=ple_encoding`) |

### 2.2 Scale Mode Registry (`sioq_scale_mode_t`)

Slots `0..17` are active; slots `>= 18` fail closed.

| Scale ID | Constant | Layout |
| ---: | :--- | :--- |
| `0` | `SIOQ_SCALE_NONE` | Unscaled (`BF16`/`FP16`/`FP32`/`AUX_BLOB`) |
| `1` | `SIOQ_SCALE_TILE128_FP16` | One `FP16` scale per `128 × 128` trellis tile |
| `2` | `SIOQ_SCALE_UE8M0_RAW` | One `UE8M0` exponent byte per 32 weights (`MXFP4`, `FP6_E2M3`, `FP6_E3M2`, `FP8_E4M3`) |
| `3` | `SIOQ_SCALE_UE8M0_TOP3_PACK` | Top-3 `UE8M0` + `0b11` escape + popcount packed scales |
| `4` | `SIOQ_SCALE_L0_TOP3_EXP` | Global Top-3 BF16 exponents + per-tile 2-bit exponent codes + escape stream (`L0_BF16_TOP3`) |
| `5` | `SIOQ_SCALE_G32_FP16_I8HEAD` | Per-32 `FP16` scale + per-row `err_l2` (`I8_HEAD`) |
| `6` | `SIOQ_SCALE_G32_FP16_FP4HEAD` | Per-32 `FP16` scale + per-row `err_l2` (`FP4_HEAD`) |
| `7` | `SIOQ_SCALE_G32_FP16_A8` | Per-32 `FP16` or per-row `FP32` scale (`HI8` prefill companion) |
| `8` | `SIOQ_SCALE_HSQ4_ROW_U4_G16` | Per-row `FP16` super-scale + per-16 linear `U4` sub-scale (`m ∈ [1..16]`) + 16B Gaussian `INT8` LUT (`HSQ4` Quality mode) |
| `9` | `SIOQ_SCALE_G16_E4M3_TENSOR` | Per-16 `E4M3FN` scale + global `FP32` tensor scale (`NVFP4`) |
| `10` | `SIOQ_SCALE_G64_AFFINE_SB16` | Per-64 `(scale, bias)` `FP16`/`BF16` pairs (`AFFINE_Q4_G64`, `AFFINE_Q6_G64`, `AFFINE_Q8_G64`) |
| `11` | `SIOQ_SCALE_HI_ROW_F16` | Per-row `FP16` scale for uninterrupted one-GEMM `HI8`/`HI6` |
| `12` | `SIOQ_SCALE_HI_G128_F16` | Per-128-element `FP16` block scale for `HI8`/`HI6` |
| `13` | `SIOQ_SCALE_HI4_G128_U4` | Per-128 `FP16` super-scale + per-16 linear `U4` sub-scale (`scales = [super_f16 \| sub_u4]`, `aux_bytes = 0` in `v0.9`; legacy `v0.8` split `aux` accepted on read) |
| `14` | `SIOQ_SCALE_HSQ4_ROW_U2_G8` | Zero-LUT per-row `FP16` super-scale + per-8 `U2` sub-scale (`m4 = 4 - cg ∈ {4,3,2,1}`, `w_i8 = (2*q - 15) * (2*m4)`, `HSQ4-Unif-G8` Speed/Both mode) |
| `15` | `SIOQ_SCALE_HI4_ROW_U4` | Zero-drain per-row `FP16` super-scale + per-16 linear `U4` sub-scale (`scales = [super_f16 \| sub_u4]`, `aux_bytes = 0`) |
| `16` | `SIOQ_SCALE_TRELLIS_G128_F16` | One `FP16` scale per `1 × 128` trellis K-block (`+0.125 bpw`, pairs with `SIOQ_ACT_I8_BLK128` at zero extra drains) |
| `17` | `SIOQ_SCALE_TRELLIS_ROW_U4_G128` | Per-row `FP16` super-scale + per-128 `U4` micro-scale `m ∈ [1..16]` (`scales = [super_f16 \| sub_u4]`, `aux_bytes = 0`, `+0.03125 bpw`) |

### 2.3 Codebook Registry (`sioq_codebook_t`)

Unassigned slots: `3..7` and `>= 9` (all fail closed).

| Codebook ID | Constant | Formula & Properties |
| ---: | :--- | :--- |
| `0` | `SIOQ_CB_NONE` | Non-trellis tensors (no trellis codebook; rejected fail-closed on `SIOQ_TIER_TRELLIS_I8`) |
| `1` | `SIOQ_CB_CPT_I8` | 2-mul top-5-bit sum Gaussian-optimal 64-byte `INT8` LUT: `idx = ((s*0x9E3779B1u+0x243F6A88u)>>27) + ((s*0x85EBCA77u+0xB7E15162u)>>27)`, `q_i8 = CPT_LUT_I8[idx] ∈ [-120..+120]` |
| `2` | `SIOQ_CB_CPT_FP8` | 2-mul top-5-bit sum Gaussian-optimal 64-byte `FP8 E4M3FN` LUT (`CPT_LUT_FP8[idx]`) |
| `8` | `SIOQ_CB_POP25` | Universal zero-LUT 25-level direct-`INT8` binomial codebook: `m = (state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u; q_i8 = popcount(m) - 12 ∈ [-12..+12]` (`Binomial(24, 0.5) - 12`, `RMS = sqrt(6) ≈ 2.4495`; 1 `IMAD` + 1 `popc`) |

---

## 3. Exact Arithmetic, Precision Classes & Compatibility Rules

### 3.1 Precision Contracts (`Class A / B / C`)
1. **`Class A` (`0-ULP` Exact):** Identical greedy tokens and logits across solo, batched, resumed, and drafted runs (`c=1 == c=N`, `resumed == fresh`, `plain == drafted`).
   - Float matrix-unit accumulations use `K = 64` chunks with ascending-`K` `fp32` joins (`SIOQ_HDR_FLAG_ZERO_ULP | SIOQ_HDR_FLAG_K64_ASC`).
   - Direct-`INT8` (`int8 × int8 -> int32`) accumulation is order-free and shape-free for `K <= SIOQ_INT8_K_MAX = 131,008`.
   - Every `Class A` `HI8`/`HI6`/`HI4`/`HSQ4`/trellis tensor MUST declare its static `act_mode` (`SIOQ_ACT_I8_ROT = 2` or `SIOQ_ACT_I8_BLK128 = 3`) and execute with that fixed activation quantization uniformly across all batch sizes `M`. For `SIOQ_ACT_I8_BLK128`, each token row is rotated (`ROT_H128` or `ROT_HWIDE` with `rot_in | K`) and split into `K / 128` contiguous 128-element blocks with `act_scale[m, kb] = (amax > 1e-12f) ? amax / 127.0f : 0.0f` and fixed ascending-`kb` `fp32` block accumulation (`TP=1 == TP=2 == TP=4 == TP=8` on 128-aligned Row-TP cuts).
2. **`Class B` (Bounded Reordered / Dual-Mode):** Exact weights with reordered reductions or opt-in `W4A16` decode / `W4A8` prefill switching (`SIOQ_TFLAG_CLASS_B_A16_DECODE`).
3. **`Class C` (Opt-In Approximate / Compressed):** Strictly opt-in compressed or shadow-quantized modes gated on full-vocabulary FP64 KL divergence and long-context retrieval checks.

### 3.2 Fail-Closed Reader & Writer Rules
1. Readers and writers MUST reject unassigned or unknown `tier`, `codebook`, `scale_mode`, or `layout_abi` values with `SIOQ_ERR_UNSUPPORTED`. `SIOQ_TIER_TRELLIS_I8` (and trellis sub-tiers in `SIOQ_TIER_MIXED_EXPERT_BANK`) MUST use an active trellis codebook (`SIOQ_CB_POP25 (8)`, `SIOQ_CB_CPT_I8 (1)`, or `SIOQ_CB_CPT_FP8 (2)`) and fail closed on `SIOQ_CB_NONE (0)`.
2. Readers MUST reject `HI8`/`HI6`/`HI4`/`HSQ4`/`PRQ_I8` tensors with `cols > SIOQ_INT8_K_MAX (131,008)` with `SIOQ_ERR_OVERFLOW`.
3. For `SIOQ_TIER_AUX_BLOB (25)`: readers MUST fail closed (`SIOQ_ERR_UNSUPPORTED`) on any unknown `aux_subtype` when `reserved[10] & SIOQ_AUX_FLAG_REQUIRED` is set, and safely skip unknown subtypes when `required == 0`. Weight tensor walkers MUST skip `tier == 25`.
4. Offline static-graph exporters (`tools/sioq_export.py`) target `Family H` only (including `HSQ4`, `L0_BF16_TOP3`, and stateless `PRQ_I8`) and MUST fail closed on procedural `Family T` tensors (`SIOQ_TIER_TRELLIS_I8`, `SIOQ_TIER_MIXED_EXPERT_BANK`, `SIOQ_TIER_SLAB_TRELLIS_I8`, `SIOQ_CB_POP25`, `SIOQ_CB_CPT_I8`, `SIOQ_CB_CPT_FP8`).

---

## 4. Two-Family Quantization Architecture

### 4.1 Family H (`4.0–8.25 bpw`): Block-Hadamard `HI*` & Native Microscaling
- **Hadamard Direct-`INT8` (`HI8`, `HI6`, `HI4`):**
  - **2-Sided Sylvester FWHT:** Applies `W_rot = H_{rot_out} D_L W D_R H_{rot_in}` using either fixed `128 × 128` blocks (`SIOQ_ROT_H128 = 1`) or wide power-of-two blocks (`SIOQ_ROT_HWIDE = 2`, `rot_in ∈ [1..4096]`, `rot_out ∈ [1..128]`, stored in `reserved[1..2]` via `sioq_desc_set_rot_blocks()`). MoE banks may share one per-layer `±1` rotation seed (`SIOQ_TFLAG_SHARED_MOE_SEED`).
  - **MSE-Clipped Super-Scales (`SIOQ_TFLAG_MSE_CLIPPED`):** Minimizes quantization distortion on heavy-tailed projections.
  - **`HI4` Zero-Drain (`SIOQ_SCALE_HI4_ROW_U4 = 15`) & Block-128 (`SIOQ_SCALE_HI4_G128_U4 = 13`):** Packs `[hi_super_f16 | hi4_sub_u4]` contiguously in `scales` (`aux_bytes = 0`). Each 16-weight sub-group expands purely in integer arithmetic (`w_i8 = q_s4 * m_g ∈ [-112..+112]`, `m_g ∈ {1..16}`), enabling uninterrupted `int8 × int8 -> int32` tensor-core / NAX / WMMA / DPAS accumulation across `K`.
- **Native OCP Microscaling & Affine Tiers:** `FP8_E4M3 (3)`, `MXFP4 (4)`, `NVFP4 (5)` (unrotated `SIOQ_ROT_NONE`), `FP6_E3M2 (11)` (`±28.0` outlier-tolerant range), `FP6_E2M3 (20)`, `AFFINE_Q4_G64 (21)`, `AFFINE_Q6_G64 (22)`, and `AFFINE_Q8_G64 (15)`.
- **Automatic `CurveTQ` vs `CPT` Kurtosis Gate (`sioq_cpt_auto_rotation`):** For `CPT_I8` and `CPT_FP8` trellis tiers, packers measure weight excess kurtosis and `max_row_rms / median_row_rms` per tensor: tensors with `excess_kurtosis > 8.0` or `row_rms_ratio > 64.0` engage 2-sided `SIOQ_ROT_H128`, while near-Gaussian tensors use rotation-free `CurveTQ` (`SIOQ_ROT_NONE` + `SIOQ_TFLAG_CURVETQ_NOROT`).

### 4.2 Family T (`0.75–5.00 bpw`): Closed `ring128` Trellis, Row-Contiguous Sparse ReLU² & `SLAB_TRELLIS_I8`
`SIOQ_TIER_TRELLIS_I8 (6)` stores coalesced `32 × 128` stripes (`128 B`-aligned) of closed circular 128-weight trellis rings (`0`-byte seed overhead), with optional **`pair_major`** tile ordering (`[IT][OT][n] <-> [OT/2][IT][2][n]`, `SIOQ_HDR_FLAG_PAIR_MAJOR`), optional neuron-major **`SIOQ_TFLAG_ROW_CONTIG_RING` (`reserved[0]` bit `5`)** contiguous per-row ring layout (eliminating 32-row stripe interleave for sparse ReLU² `down_proj` active-row bursts), and optional **1-sided output-only rotation** (`SIOQ_ROT_HWIDE` with `rot_in_log2 = 0`, `rot_out_log2 = 7` in `reserved[1..2]`) preserving exact input-neuron zeros while rotating the output hidden axis. `SIOQ_TIER_SLAB_TRELLIS_I8 (19)` (`v0.9.7`) partitions `rows` into 128-neuron slabs with per-slab `sioq_slab_desc_t` rate and codebook descriptors in `aux`:

| `rate_q4` | `bpw` | Bit Pattern `{k0,k1,k2,k3}` | Group Bytes (`32 × 128`) | Notes |
| :---: | :---: | :---: | ---: | :--- |
| `3` | `0.75` | `{0,1,1,1}` | `384 B` | Sub-1-bit `POP25` (`k=0` step uses `s ^ (0xA5A5 & s_mask)`) |
| `4` | `1.00` | `{1,1,1,1}` | `512 B` | 1.00 bpw `POP25` |
| `5` | `1.25` | `{1,1,1,2}` | `640 B` | 1.25 bpw `POP25` |
| `6` | `1.50` | `{1,2,1,2}` | `768 B` | 1.50 bpw `POP25` |
| `7` | `1.75` | `{1,2,2,2}` | `896 B` | 1.75 bpw ultra-cold tier |
| `8..14` | `2.00..3.50` | `{2,2,2,2}..{3,4,3,4}` | `1,024..1,792 B` | Primary capacity/fit trellis rates |
| `16` | `4.00` | `{4,4,4,4}` | `2,048 B` | High-precision trellis tier |
| `20` | `5.00` | `{5,5,5,5}` | `2,560 B` | High-precision dense / drafter trellis tier |

### 4.3 `EP-in-TP` (`TP = 2/4/8`) Sharding
`sioq_tp.{h,c}` defines deterministic `128`-aligned sharding over `Col-TP` (contiguous 128-row output slices with sliced `D_L`), `Row-TP` (contiguous 128-column input slices with sliced `D_R` and `AllSum`), and `EP-in-TP` (expert-bank partitioning over `SIOQ_TIER_MIXED_EXPERT_BANK` with rebased `data_rel_off`/`scale_rel_off`).

---

## 5. Canonical Distribution, Logical Identity & Lossless ABI Repack

1. **Logical Identity (`weights_sha256`):** `sioq_compute_weights_sha256()` computes a deterministic FIPS 180-4 SHA-256 over `"SIOQ-WEIGHTS-V9\0"` followed by lexicographically sorted weight descriptors/payloads and sorted `REQUIRED` `AUX_BLOB`s—excluding `layout_abi`, byte offsets, alignment padding, and `OPTIONAL` `AUX_BLOB`s.
2. **Drafter Binding (`drafter_target_sha256`):** `sioq_drafter_matches_target()` validates companion speculative drafters against either the target's `weights_sha256` (pinned quantized pack) or `source_sha256` (generic base checkpoint).
3. **Single-Pass Lossless Repack (`sioq_repack_abi`):** Converts a canonical container (`SIOQ_ABI_CANONICAL = 16`, `SIOQ_HDR_FLAG_CANONICAL`) to any runtime GPU `layout_abi` in one sequential I/O pass while preserving bit-identical `weights_sha256` and `0-ULP` dequant parity. Targeting `SIOQ_ABI_AMD_CDNA3 (9)` automatically applies the `FP8 E4M3FN -> E4M3FNUZ` (`0x80 -> 0x00` scrub + exact `×2` scale re-bias, `SIOQ_ABI_FLAG_CDNA3_FNUZ`) guard.

---

## 6. Auxiliary Blobs & Host PLE Tables (`SIOQ_TIER_AUX_BLOB = 25`)

Known `aux_subtype` values (`reserved[8]`):
- `1 = SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP`: frequency-/script-ordered draft vocabulary lookup table.
- `2 = SIOQ_AUX_SUBTYPE_PLE_TABLE`: self-describing host-mmap Per-Layer Embedding / n-gram table with `reserved[11] = sioq_ple_enc_t` (`0=BF16`, `1=FP16`, `2=NF4_ROW`, `3=I8_ROW`).
- `3 = SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY`: optional `"SIQSENS1"` layer and per-expert conditional sensitivity table (see §7.3).
- `4 = SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN`: optional (`SIOQ_AUX_FLAG_REQUIRED = 0`) `"SIQKVMN1"` per-layer, per-KV-head channel mean vectors (`mu_k`, `mu_v`, see §6.2).

### 6.1 Host PLE Table Header (`sioq_ple_table_header_t`, 64 Bytes Packed, Little-Endian)

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `8` | `magic` | `0x31454C50514F4953` (`"SIOQPLE1"` LE) |
| `8` | `4` | `version` | `1` (`SIOQ_PLE_HEADER_VERSION`) |
| `12` | `4` | `encoding` | `0=SIOQ_PLE_ENC_BF16`, `1=SIOQ_PLE_ENC_FP16`, `2=SIOQ_PLE_ENC_NF4_ROW`, `3=SIOQ_PLE_ENC_I8_ROW` |
| `16` | `8` | `num_rows` | Total lookup rows |
| `24` | `4` | `row_dim` | Embedding dimension per row (must be even for `NF4_ROW`; any `>= 1` for `I8_ROW`) |
| `28` | `4` | `row_stride_bytes` | Bytes per row (`>= sioq_ple_row_bytes(encoding, row_dim)`) |
| `32` | `8` | `data_offset` | `64 B`-aligned byte offset from start of blob to row `0` (`>= 64`) |
| `40` | `4` | `flags` | Reserved (`0`) |
| `44` | `4` | `header_crc32` | CRC32C over 64-byte header with this field zeroed |
| `48` | `16` | `reserved[16]` | Zero-filled |

**`SIOQ_PLE_ENC_NF4_ROW` per-row wire layout (`2 + row_dim / 2` bytes):**
- Bytes `0..1`: little-endian `uint16_t` `BF16` per-row absmax scale (`0x0000` for all-zero rows; `NaN`/`±Inf` rejected).
- Bytes `2 .. 1 + row_dim/2`: packed 4-bit NormalFloat4 indices (`low nibble` = even element `2j`, `high nibble` = odd element `2j + 1`) mapped via the 16-level `SIOQ_NF4_LUT[16]` table.

**`SIOQ_PLE_ENC_I8_ROW` per-row wire layout (`2 + row_dim` bytes, `v0.9.7`):**
- Bytes `0..1`: little-endian `uint16_t` `BF16` per-row absmax scale `s_row` (`0x0000` for all-zero rows; `NaN`/`±Inf` rejected fail-closed).
- Bytes `2 .. 1 + row_dim`: signed `int8_t` codes `q_j = clamp(round(x_j / (s_row / 127.0)), -127, 127)`, dequantized as `x_hat_j = (s_row / 127.0) * q_j`.

### 6.2 Optional KV Channel Mean Aux Blob (`sioq_kv_channel_mean_header_t`, `"SIQKVMN1"`, 64 Bytes Packed)

Optional (`reserved[10] = 0`, safely skipped by older readers and excluded from `weights_sha256`) `SIOQ_TIER_AUX_BLOB` with `reserved[8] = SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN (4)` storing offline-calibrated `FP16` or `FP32` per-layer, per-KV-head channel mean vectors (`mu_k[L][H_kv][D]` and/or `mu_v[L][H_kv][D]`):

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `8` | `magic` | `0x314E4D564B514953` (`"SIQKVMN1"` LE) |
| `8` | `4` | `version` | `1` (`SIOQ_KV_MEAN_HEADER_VERSION`) |
| `12` | `4` | `dtype` | `1=SIOQ_KV_MEAN_DTYPE_FP16` (`2 B`/elem), `2=SIOQ_KV_MEAN_DTYPE_FP32` (`4 B`/elem) |
| `16` | `4` | `num_layers` | Total transformer layers `L` (`> 0`) |
| `20` | `4` | `num_kv_heads` | KV heads per layer `H_kv` (`> 0`) |
| `24` | `4` | `head_dim` | Head channel dimension `D` (`> 0`) |
| `28` | `4` | `flags` | Bit `0`: `SIOQ_KV_MEAN_FLAG_HAS_MU_K`; Bit `1`: `SIOQ_KV_MEAN_FLAG_HAS_MU_V` (at least one set; unknown bits fail closed) |
| `32` | `8` | `data_offset` | `64 B`-aligned byte offset from start of blob to payload (`>= 64`) |
| `40` | `4` | `payload_crc32` | CRC32C over payload `[data_offset .. data_offset + payload_bytes)` |
| `44` | `4` | `header_crc32` | CRC32C over 64-byte header with this field zeroed |
| `48` | `16` | `reserved[16]` | Zero-filled |

Payload layout at `data_offset`: contiguous `mu_k[L][H_kv][D]` (if `HAS_MU_K`) followed immediately by contiguous `mu_v[L][H_kv][D]` (if `HAS_MU_V`). Validators MUST reject bad magic/version, bad `header_crc32` or `payload_crc32`, overflow or truncation, unknown flags, or any `NaN`/`±Inf` mean value.

---

## 7. Companion Sidecar Formats

### 7.1 Ephemeral Async NVMe Prefix Cache (`.sioq-kv`, `"SIOQKV01"`)

Strictly decoupled from immutable `.sioq` weight shards ([`include/sioq_kv_cache.h`](include/sioq_kv_cache.h), [`zig/siokv_cache.zig`](zig/siokv_cache.zig)). Files are written atomically (`*.part -> rename`) with `0600` owner-only permissions and bounded by a scan-resistant ARC (`T1`/`T2` + `B1`/`B2`) / LRU disk quota manager.

**Header (`sioq_kv_file_header_t`, 4,096 Bytes Packed, Little-Endian):**

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `8` | `magic` | `0x3130564B514F4953` (`"SIOQKV01"` LE) |
| `8` | `4` | `version` | `1` (`SIOQ_KV_VERSION`) |
| `12` | `4` | `header_bytes` | `4096` |
| `16` | `4` | `flags` | Bit `0`: `SIOQ_KV_FLAG_HAS_TOKEN_IDS` (stores prompt `token_ids[]` for LCP slicing) |
| `20` | `4` | `header_crc32c` | CRC32C over 4,096-byte header with this field zeroed |
| `24` | `32` | `target_weights_sha256` | Binding key 1/5: target `.sioq` `weights_sha256` |
| `56` | `4` | `kv_profile_crc32c` | Binding key 2/5: expected `kv_profile.profile_crc32c` |
| `60` | `4` | `layout_kind` | `0=SIOQ_KV_LAYOUT_STANDARD`, `1=SIOQ_KV_LAYOUT_SIDE_CONTIG_FP4` |
| `64` | `32` | `engine_kv_abi_hash` | Binding key 3/5: engine/kernel KV ABI hash |
| `96` | `32` | `tokenizer_template_hash` | Binding key 4/5: tokenizer & chat-template hash |
| `128` | `16` | `prefix_xxh3_128` | Binding key 5/5: 128-bit prefix token hash (ignored by `open_for_lcp`) |
| `144` | `16` | `kv_profile` | Embedded `sioq_kv_profile_t` |
| `160` | `24` | `act_mode, parity_class, num_layers, num_kv_heads, head_dim, seq_len` | Six `uint32_t` shape/precision fields |
| `184` | `8` | `stripe_bytes, stripe_count` | Two `uint32_t` per-stripe CRC32C geometry fields (default `262,144 B` / stripe) |
| `192` | `24` | `payload_offset, payload_bytes, stripe_crc_offset` | Three `uint64_t` offsets/lengths (`payload_offset = 4096`) |
| `216` | `8` | `token_ids_offset` | `4 B`-aligned byte offset of `uint32_t[token_ids_count]` (`0` if absent) |
| `224` | `12` | `token_ids_count, token_ids_crc32c, swa_window` | Three `uint32_t` LCP slicing & sliding-window replay fields |
| `236` | `3860` | `reserved[3860]` | Zero-filled padding to exact `4,096 B` |

Readers MUST refuse load (`SIOQ_ERR_KEY_MISMATCH`) if any required binding key field differs, and verify every `256 KiB` stripe CRC32C before exposing cached KV state.

### 7.2 Scale-Only Calibration Sidecar Overlay (`.sioq-scales`, `"SIOQSC01"`)

Enables lightweight post-quantization scale calibration patches without rewriting or re-uploading immutable `.sioq` weight shards ([`include/sioq_format.h`](include/sioq_format.h), [`zig/sioq_loader.zig`](zig/sioq_loader.zig)).

**Header (`sioq_scale_overlay_header_t`, 128 Bytes Packed, Little-Endian):**

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `8` | `magic` | `0x31304353514F4953` (`"SIOQSC01"` LE) |
| `8` | `4` | `version_major, version_minor` | Two `uint16_t` (`9`, `1`) |
| `12` | `4` | `header_bytes` | `128` |
| `16` | `4` | `entry_count` | Number of patched tensors (`> 0`) |
| `20` | `4` | `flags` | Bit `0`: `SIOQ_SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC` |
| `24` | `24` | `entry_table_offset, payload_offset, payload_bytes` | Three `uint64_t` (`payload_offset` `4,096 B`-aligned) |
| `48` | `32` | `target_weights_sha256` | Required non-zero logical identity pin against base `.sioq` |
| `80` | `32` | `target_source_sha256` | Optional source checkpoint pin (`0` if unset) |
| `112` | `4` | `header_crc32` | CRC32C over 128-byte header with this field zeroed |
| `116` | `12` | `reserved[12]` | Zero-filled |

**Per-Tensor Entry (`sioq_scale_overlay_entry_t`, 192 Bytes Packed, Little-Endian):**

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `128` | `name` | Exact NUL-terminated base tensor name (unique within overlay) |
| `128` | `4` | `expected_tier` | Must match base `desc->tier` (active tier; never `AUX_BLOB`) |
| `132` | `4` | `expected_scale_mode` | Must match base `desc->scale_mode` (active scale mode) |
| `136` | `4` | `scale_dtype` | `0=RAW`, `1=FP16`, `2=BF16`, `3=FP32`, `4=E4M3`, `5=UE8M0` |
| `140` | `4` | `expected_base_scale_crc32` | Optional (`0` = skip; non-zero = must match base scale CRC32C) |
| `144` | `16` | `data_offset, data_bytes` | Two `uint64_t` (`data_offset` `64 B`-aligned; `data_bytes == base scale_bytes > 0`) |
| `160` | `4` | `payload_crc32` | CRC32C of replacement scale payload |
| `164` | `4` | `flags` | Reserved (`0`) |
| `168` | `24` | `reserved[24]` | Zero-filled |

**Fail-Closed Safety Contract (`sioq_scale_overlay_validate_against` & `sioq_reader_tensor_views_healed`):**
1. Verifies cryptographic binding against base container `weights_sha256` (and optional `source_sha256`) -> `SIOQ_ERR_KEY_MISMATCH` on drift.
2. Verifies base tensor payload `CRC32C` (and optional full container `CRC32C`) *before* substituting any scale buffer.
3. Rejects any `NaN` or `±Inf` across `FP16`, `BF16`, `FP32`, `E4M3` (`0x7F`/`0xFF`), `UE8M0` (`0xFF`), and composite `HI4` leading `FP16` super-scales.
4. Substitutes **only** the zero-copy `mmap` `scales` view; quantized `data` and `aux` pointers remain untouched.

### 7.3 Hot-Expert Companion (`.sioq-hi`, `"SIOQHI01"`) & Expert Sensitivity Aux (`"SIQSENS1"`)

Enables adaptive runtime MoE precision (`SiOQ-DynaMoE`) via a `65,536 B`-aligned companion shard (`SIOQHI01`, satisfying `4 KiB`, `16 KiB`, and `64 KiB` VM boundaries simultaneously) paired with an optional `AUX_BLOB` subtype `3` (`SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY`, `"SIQSENS1"`):

- **`sioq_hi_companion_header_t` (`256 B` packed LE):** Carries magic `"SIOQHI01"`, `layout_abi`, `payload_align_bytes >= 65536`, `cold_tier`, `hot_tier`, `companion_kind` (`0=FULL_REPLACE`, `1=REFINEMENT_PLANE`, `2=NEURON_SUBSLAB`, `3=RM13_HALFBIT`), geometry (`num_model_layers`, `num_moe_layers`, `num_experts`, `hidden_dim`, `moe_inter_dim`, `sub_n_cols`), `file_bytes`, `payload_offset`, `up_bytes`, `dn_bytes`, `expert_stride`, mandatory non-zero `target_weights_sha256` pin, `SIOQ_HI_FLAG_SEALED` (written last after `fsync` + atomic rename), and `header_crc32`.
- **`sioq_expert_sens_header_t` (`64 B` packed LE):** Carries magic `"SIQSENS1"`, `metric_id` (`1=EB_HESSIAN`, `2=LAYER_ONLY`), `num_model_layers`, `num_experts`, `cold_tier`, `hot_tier`, non-negative finite `shrinkage_kappa`, `64 B`-aligned `data_offset`, and `header_crc32`, followed by `[L]` `FP32` `layer_psi` and `[L][E]` `FP32` per-expert conditional sensitivities (all finite `>= 0`).
- **Fail-Closed Contract:** `sioq_hi_companion_validate()` and `sioq_expert_sens_validate()` (and Zig `validateHiCompanion()`) reject unsealed files, bad CRC32C, sub-64 KiB alignment, unknown/unassigned tier IDs, truncated files, SHA-256 drift, or `NaN`/negative sensitivities.

### 7.4 Distribution Naming & Split Cold + Shared Hot Discovery

Published distribution repositories follow four normative slug patterns (omitting host RAM-SKU suffixes such as `-256G` or `-512G`, since runtime hot-pool residency scales elastically with host memory):

| Role | Normative Slug Pattern | Contents |
|---|---|---|
| **Static Container Pack** | `<Model>-SiOQ-<L0 \| X.Ybpw>-<ISA>` | Standalone `.sioq` shards (`SIOQ0001`), config, tokenizer |
| **DynaMoE Cold Pack** | `<Model>-SiOQ-DynaMoE-<X.Ybpw>-<ISA>` | Standalone cold `.sioq` shards + optional read-only `warm.siqprof` (`SIQPROF1` warm-bank) |
| **Shared Hot Companion** | `<Model>-SiOQ-Hot-<Tier>` | ABI-neutral `SIOQHI01` shards (`layer_XXX.sioq-hi` / `.sioqhi`) shared across multiple cold bitwidths and ISAs |
| **Companion Drafter** | `<Model>-<Drafter>-SiOQ-<Tier \| X.Ybpw>[-<ISA>]` | Quantized speculative drafter container pinned via `drafter_target_sha256` |

- **Hot Companion Discovery Precedence:** Runtimes resolve per-layer `SIOQHI01` companion shards in order: (1) explicit `TF_SIOQ_DYNAMOE_HOT_DIR` (`layer_XXX.sioqhi`, `layer_XXX.sioq-hi`, `hot_mxfp4/layer_XXX.sioqhi`), then (2) cold pack directory (`hot_mxfp4/layer_XXX.sioqhi`, `layer_XXX.sioq-hi`). Missing per-layer companion files are skipped cleanly so partial edge-layer downloads remain valid.
- **Warm-Bank Profile Discovery (`SIQPROF1`):** Explicit `TF_SIOQ_DYNAMOE_PROFILE_PATH` (or alias `TF_SIOQ_DYNAMOE_PROFILE`) enables read/write persistence in `adaptive` mode. When unset, runtimes auto-load `{model_dir}/warm.siqprof` read-only if present (never mutating the shipped file).

---

## 8. Shared Reference Zig Runtime Modules (`zig/`)

Standalone, zero-dependency Zig reference modules matching the normative C headers byte-for-byte:
- [`zig/sioq_loader.zig`](zig/sioq_loader.zig): Cross-backend `.sioq` container reader, `nf4_row` PLE codec, `.sioq-scales` overlay validator, `POP25` reference evaluator, fail-closed tier/codebook/scale/`AUX_BLOB` validation, and per-ABI memory policy selector.
- [`zig/siokv_cache.zig`](zig/siokv_cache.zig): Wire-compatible `"SIOQKV01"` reader/writer implementing the 5-part binding key, `256 KiB` stripe `CRC32C`, `0600` atomic writes, and ARC (`T1`/`T2` + `B1`/`B2`) eviction tracker.
- [`zig/sam_lookup.zig`](zig/sam_lookup.zig): Fixed-arena `O(1)` amortized Suffix Automaton (`SamLookup`) speculative draft matcher (zero hot-path allocations, zero GPU DRAM traffic).
