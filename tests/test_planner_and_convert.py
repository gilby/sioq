#!/usr/bin/env python3
"""
Unit & Integration Tests for SIOQ v5 Planner (`tools/sioq_planner.py`)
and Streaming Converter (`tools/sioq_convert.py`).

Pure Python 3 standard library (`unittest`).
- Planner & safetensors streaming tests always execute.
- End-to-end `ctypes` conversion/decode tests execute automatically when
  `build/libsioq.dylib` is present.
"""

from __future__ import annotations

import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import sioq_convert as conv
import sioq_pack_model as pack_mod
import sioq_planner as planner


class TestSioqPlanner(unittest.TestCase):
    def test_sku_database_and_metal_limits(self) -> None:
        self.assertEqual(planner.SKUS["M5_PRO_64"].gpu_cores, 20)
        self.assertAlmostEqual(planner.SKUS["M5_PRO_64"].bandwidth_gbs, 307.2, places=1)
        self.assertAlmostEqual(planner.SKUS["M5_PRO_64"].wired_limit_gib, 56.0, places=1)

        self.assertEqual(planner.SKUS["M5_MAX_128"].gpu_cores, 40)
        self.assertAlmostEqual(planner.SKUS["M5_MAX_128"].bandwidth_gbs, 614.4, places=1)
        self.assertAlmostEqual(planner.SKUS["M5_MAX_128"].wired_limit_gib, 116.0, places=1)

        self.assertEqual(planner.SKUS["M5_ULTRA_256"].gpu_cores, 80)
        self.assertAlmostEqual(planner.SKUS["M5_ULTRA_256"].bandwidth_gbs, 1229.0, places=1)
        self.assertAlmostEqual(planner.SKUS["M5_ULTRA_256"].wired_limit_gib, 243.2, places=1)

        self.assertEqual(planner.SKUS["M5_ULTRA_512"].wired_limit_gib, 480.0)

        for sku in planner.SKUS.values():
            self.assertAlmostEqual(sku.max_buffer_gib, 0.75 * sku.wired_limit_gib, places=3)
            self.assertLessEqual(sku.recommended_shard_cap_gib, 16.0)
            self.assertLessEqual(sku.recommended_shard_cap_gib, sku.max_buffer_gib)

    def test_glm53_residency_exact(self) -> None:
        glm = planner.MODELS["GLM-5.3-Flash"]
        self.assertEqual(glm.num_moe_layers, 43)
        self.assertEqual(glm.experts_per_layer, 288)

        # GLM-5.3-Flash Core 3.0 bpw on 256 GiB Ultra -> 119.78 GiB
        p_core = planner.plan_configuration("GLM-5.3-Flash", "M5_ULTRA_256", "core_300")
        self.assertAlmostEqual(p_core.experts_gib, 106.35, delta=0.5)
        self.assertAlmostEqual(p_core.non_expert_gib, 13.43, delta=0.1)
        self.assertAlmostEqual(p_core.total_resident_gib, 119.78, delta=0.5)
        self.assertTrue(p_core.fits_wired)
        self.assertGreater(p_core.wired_headroom_gib, 120.0)

        # GLM-5.3-Flash RAM-Fit on 128 GiB Max (realized post-floor bpw across 43 layers)
        p_ram = planner.plan_configuration("GLM-5.3-Flash", "M5_MAX_128", "ram_fit")
        realized_bpw = sum(la.avg_bpw + 0.001 for la in p_ram.layer_allocations) / len(p_ram.layer_allocations)
        expected_ram_experts_gib = planner.params_b_to_gib(glm.routed_expert_params_b, realized_bpw)
        self.assertAlmostEqual(p_ram.avg_expert_bpw, realized_bpw, places=3)
        self.assertAlmostEqual(p_ram.experts_gib, expected_ram_experts_gib, delta=0.05)
        self.assertAlmostEqual(p_ram.experts_gib, 87.0, delta=1.5)
        self.assertAlmostEqual(p_ram.total_resident_gib, expected_ram_experts_gib + 13.43, delta=0.1)
        self.assertTrue(p_ram.fits_wired)
        self.assertTrue(p_ram.requires_wired_tuning)

        # HeatAlloc safety invariant: never assign <= 2.0b to layer 15 or tail layers 35-42
        self.assertEqual(len(p_ram.layer_allocations), 43)
        for la in p_ram.layer_allocations:
            if la.layer_idx in (15, 35, 36, 37, 38, 39, 40, 41, 42):
                self.assertTrue(la.protected)
                self.assertGreater(la.w1_w3_bpw, 2.0)
                self.assertGreater(la.w2_bpw, 2.0)

    def test_deepseek_v41_512g_l0_and_256g_plans(self) -> None:
        # Exact CSA2 1M KV formula: 2.5 * 1092 = 2,730 B/tok -> 2.67 GiB
        self.assertEqual(planner.CSA2_BYTES_PER_TOK, 2730)
        kv_1m = planner.csa2_kv_gib(1_048_576, num_seats=1, include_overhead=False)
        self.assertAlmostEqual(kv_1m, 2.67, delta=0.02)
        kv_1m_1seat_total = planner.csa2_kv_gib(1_048_576, num_seats=1, include_overhead=True)
        kv_1m_16seat_total = planner.csa2_kv_gib(1_048_576, num_seats=16, include_overhead=True)
        self.assertGreaterEqual(kv_1m_1seat_total, 4.0)
        self.assertLessEqual(kv_1m_16seat_total, 7.6)

        # 512 GiB M5 Ultra L0 Lossless (all-in-RAM with row-tANS Engram)
        p_512 = planner.plan_configuration(
            "DeepSeek-V4.1-Flash", "M5_ULTRA_512", "L0", use_engram_tans=True, engram_in_ram=True
        )
        self.assertAlmostEqual(p_512.gpu_resident_gib, 274.57, delta=0.5)
        self.assertGreaterEqual(p_512.total_resident_gib, 427.5)
        self.assertLessEqual(p_512.total_resident_gib, 431.5)
        self.assertEqual(p_512.engram_nvme_gib, 0.0)
        self.assertTrue(p_512.fits_wired)

        # 512 GiB M5 Ultra L0 zero-tANS (raw FP8 + packed E8M0) -> ~459.6 GiB
        p_512_raw = planner.plan_configuration(
            "DeepSeek-V4.1-Flash", "M5_ULTRA_512", "L0", use_engram_tans=False, engram_in_ram=True
        )
        self.assertAlmostEqual(p_512_raw.total_resident_gib, 459.57, delta=0.5)

        # 256 GiB M5 Ultra Core 3.00 bpw -> 206.80 GiB + 2.67 GiB CSA2 1M KV
        p_256_300 = planner.plan_configuration(
            "DeepSeek-V4.1-Flash", "M5_ULTRA_256", "core_300", engram_in_ram=False
        )
        self.assertAlmostEqual(p_256_300.experts_gib, 189.91, delta=0.5)
        self.assertAlmostEqual(p_256_300.mtp_gib, 6.44, delta=0.2)
        self.assertAlmostEqual(p_256_300.total_resident_gib, 206.80, delta=0.5)
        self.assertAlmostEqual(p_256_300.kv_reference_gib, 2.67, delta=0.05)
        self.assertTrue(p_256_300.fits_wired)

        # 256 GiB M5 Ultra Max-Quality 3.25 bpw -> 221.32 GiB
        p_256_325 = planner.plan_configuration(
            "DeepSeek-V4.1-Flash", "M5_ULTRA_256", "core_325", engram_in_ram=False
        )
        self.assertAlmostEqual(p_256_325.total_resident_gib, 221.32, delta=0.5)
        self.assertTrue(p_256_325.fits_wired)

        # 256 GiB M5 Ultra Max-Cache HeatAlloc 2.47 bpw -> 170.30 GiB
        p_256_ha = planner.plan_configuration(
            "DeepSeek-V4.1-Flash", "M5_ULTRA_256", "heatalloc_max_cache", engram_in_ram=False
        )
        self.assertAlmostEqual(p_256_ha.experts_gib, 153.41, delta=0.5)
        self.assertAlmostEqual(p_256_ha.total_resident_gib, 170.30, delta=0.5)
        self.assertAlmostEqual(p_256_ha.avg_expert_bpw, 2.47, delta=0.05)
        self.assertTrue(p_256_ha.fits_wired)
        # Verify HeatAlloc tail & L15 & w2 protection
        for la in p_256_ha.layer_allocations:
            if la.layer_idx in (15, 35, 36, 37, 38, 39):
                self.assertGreater(la.w1_w3_bpw, 2.0)
                self.assertGreater(la.w2_bpw, 2.0)

    def test_sioq_v6_profiles_and_histogram_allocator(self) -> None:
        # 1. SIOQ v6 L0 (512 GiB): I8Head + DRAFT_FP4 + exact wo_a MXFP8 + NVMe MADV_WILLNEED
        p_l0v6 = planner.plan_configuration(
            "DeepSeek-V4.1-Flash", "M5_ULTRA_512", "l0_v6", engram_in_ram=False
        )
        self.assertAlmostEqual(p_l0v6.mtp_gib, 3.22, delta=0.1)
        self.assertAlmostEqual(p_l0v6.total_resident_gib, 270.75, delta=0.5)
        self.assertTrue(p_l0v6.fits_wired)

        # 2. SIOQ v6 256 GiB Mixed 3-Tier (15% MXFP4 + 25% 3.00b + 60% 2.50b)
        p_m3 = planner.plan_configuration(
            "DeepSeek-V4.1-Flash", "M5_ULTRA_256", "mixed_3tier_v6", engram_in_ram=False
        )
        self.assertLess(p_m3.total_resident_gib, 200.0)
        self.assertGreater(p_m3.wired_headroom_gib, 45.0)
        self.assertTrue(p_m3.fits_wired)

        # 3. SIOQ v6 256 GiB Mixed 4-Tier (20% MXFP4 + 25% 3.00b + 35% 2.50b + 20% 1.75b)
        p_m4 = planner.plan_configuration(
            "DeepSeek-V4.1-Flash", "M5_ULTRA_256", "mixed_4tier_v6", engram_in_ram=False
        )
        self.assertLess(p_m4.total_resident_gib, p_m3.total_resident_gib)
        self.assertTrue(p_m4.fits_wired)

        # 4. SIOQ v6 Class-C Max-TPS (512 GiB): STQ-4b/DEC_FP4 trunk shadow
        p_c = planner.plan_configuration(
            "DeepSeek-V4.1-Flash", "M5_ULTRA_512", "max_tps_c_v6", engram_in_ram=False
        )
        self.assertGreater(p_c.total_resident_gib, p_l0v6.total_resident_gib)
        self.assertTrue(p_c.fits_wired)

        # 5. Histogram-guided [40][384] mixed-tier allocator with Zipfian skew (~0.75 Gini, 15% dead)
        counts = []
        for l_idx in range(40):
            row = []
            for e in range(384):
                r = (e + l_idx * 7) % 384
                if r >= 327:
                    row.append(0)
                else:
                    row.append(int(1_000_000 / ((r + 1) ** 1.65)))
            counts.append(row)

        alloc3 = planner.allocate_histogram_expert_tiers(counts, mode="3tier", dirichlet_alpha=0.01)
        self.assertAlmostEqual(alloc3["storage_bpw"], 2.86, delta=0.04)
        self.assertGreater(alloc3["active_bpw"], 3.80)

        alloc4 = planner.allocate_histogram_expert_tiers(counts, mode="4tier", dirichlet_alpha=0.01)
        self.assertLess(alloc4["storage_bpw"], alloc3["storage_bpw"])
        self.assertGreater(alloc4["active_bpw"], alloc3["active_bpw"])
        # Verify HeatAlloc protection: L15 & L35..39 never receive < 2.00 bpw
        for prot_l in (15, 35, 36, 37, 38, 39):
            for _, bpw in alloc4["layer_tiers"][prot_l]:
                self.assertGreaterEqual(bpw, 2.0)

    def test_qwen38_dense_and_drafter_optimizer(self) -> None:
        p_qwen = planner.plan_configuration("Qwen3.8-27B", "M5_PRO_64", "dense_350_p3")
        self.assertAlmostEqual(p_qwen.total_resident_gib, 9.72, delta=0.2)
        self.assertAlmostEqual(p_qwen.kv_reference_gib, 16.0, delta=0.2)
        self.assertTrue(p_qwen.fits_wired)

        # DFly2-B6 DSV4.1 quantized from 28 GiB -> 5.0-6.5 GiB
        dfly = planner.optimize_drafter("DFly2_B6_DSV41")
        self.assertAlmostEqual(dfly.bf16_ram_gib, 28.0, delta=0.5)
        self.assertGreaterEqual(dfly.quant_ram_low_gib, 5.0)
        self.assertLessEqual(dfly.quant_ram_high_gib, 6.5)
        self.assertGreater(dfly.ram_saved_gib, 20.0)
        # HEAD8 / 4-bit + 65K draft-vocab.txt cuts 1.32 GiB head -> 0.16-0.34 GiB
        self.assertAlmostEqual(dfly.head_head8_65k_gib, 0.33, delta=0.05)
        self.assertAlmostEqual(dfly.head_int4_65k_gib, 0.17, delta=0.05)

    def test_t_fleet_and_cache_conditioned_weights(self) -> None:
        w_dec, w_pre = planner.weight_split_from_cache_hit(0.784)
        self.assertAlmostEqual(w_dec, 0.570, delta=0.005)
        self.assertAlmostEqual(w_pre, 0.430, delta=0.005)

        w_dec0, w_pre0 = planner.weight_split_from_cache_hit(0.0)
        self.assertAlmostEqual(w_dec0, 0.222, delta=0.002)
        self.assertAlmostEqual(w_pre0, 0.778, delta=0.002)

        t_f, s_f = planner.compute_t_fleet(0.75, 1.5, 0.25, 1.25)
        self.assertAlmostEqual(t_f, 0.75 / 1.5 + 0.25 / 1.25, places=6)
        self.assertAlmostEqual(s_f, 1.0 / t_f, places=6)

    def test_v07_cross_silicon_skus_and_models(self) -> None:
        self.assertEqual(planner.SKUS["DGX_SPARK_GB10"].layout_abi, "sm12x")
        self.assertEqual(planner.SKUS["DGX_SPARK_GB10"].payload_align_bytes, 4096)
        self.assertEqual(planner.SKUS["STRIX_HALO_128"].layout_abi, "gfx115x")
        self.assertEqual(planner.SKUS["STRIX_HALO_128"].payload_align_bytes, 4096)
        self.assertEqual(planner.SKUS["M5_PRO_64"].layout_abi, "nax")
        self.assertEqual(planner.SKUS["M5_PRO_64"].payload_align_bytes, 16384)

        p_flint_nv = planner.plan_configuration("Flint-1.1", "DGX_SPARK_GB10", "sm12x_nvfp4_e2m3")
        self.assertTrue(p_flint_nv.fits_wired)
        self.assertAlmostEqual(p_flint_nv.total_resident_gib, 21.50, delta=0.5)

        p_flint_amd = planner.plan_configuration("Flint-1.1", "STRIX_HALO_128", "gfx115x_q4_q6")
        self.assertTrue(p_flint_amd.fits_wired)
        self.assertAlmostEqual(p_flint_amd.total_resident_gib, 21.66, delta=0.5)

        p_q4_nv = planner.plan_configuration("Qwen4-35B-A3B", "DGX_SPARK_GB10", "sm12x_nvfp4_e2m3", engram_in_ram=True)
        self.assertTrue(p_q4_nv.fits_wired)
        self.assertGreater(p_q4_nv.engram_ram_gib, 9.0)

        p_q4_amd = planner.plan_configuration("Qwen4-35B-A3B", "STRIX_HALO_128", "gfx115x_q4_q6", engram_in_ram=False)
        self.assertTrue(p_q4_amd.fits_wired)
        self.assertGreater(p_q4_amd.engram_nvme_gib, 9.0)

        p_ink = planner.plan_configuration("Inkling-2-Mini", "M5_PRO_64", "nax_l0_q6")
        self.assertTrue(p_ink.fits_wired)
        self.assertLess(p_ink.total_resident_gib, 18.0)

        all_plans = planner.run_all_plans()
        self.assertGreaterEqual(len(all_plans), 17)


class TestSafetensorsStreaming(unittest.TestCase):
    def test_mock_safetensors_roundtrip_all_dtypes(self) -> None:
        rng = random.Random(2026)
        f32_vals = [rng.gauss(0.0, 0.5) for _ in range(64)]
        f16_vals = [round(rng.uniform(-2.0, 2.0), 2) for _ in range(64)]
        bf16_vals = [float(i - 32) * 0.25 for i in range(64)]
        u8_vals = bytes((i * 7) & 0xFF for i in range(64))

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "mock.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "w_f32": ("F32", [8, 8], f32_vals),
                    "w_f16": {"dtype": "F16", "shape": [8, 8], "data": f16_vals},
                    "w_bf16": ("BF16", [8, 8], bf16_vals),
                    "s_u8": ("U8", [64], u8_vals),
                },
                metadata={"format": "sioq_test"},
            )
            seen = {}
            for name, dtype, shape, raw in conv.iter_safetensors(sf):
                seen[name] = (dtype, shape, raw)

            self.assertEqual(set(seen.keys()), {"w_f32", "w_f16", "w_bf16", "s_u8"})
            arr_f32 = list(conv.bytes_to_f32_array("F32", seen["w_f32"][2]))
            for a, b in zip(arr_f32, f32_vals):
                self.assertAlmostEqual(a, b, places=5)
            arr_f16 = list(conv.bytes_to_f32_array("F16", seen["w_f16"][2]))
            for a, b in zip(arr_f16, f16_vals):
                self.assertAlmostEqual(a, b, delta=1e-2)
            arr_bf16 = list(conv.bytes_to_f32_array("BF16", seen["w_bf16"][2]))
            for a, b in zip(arr_bf16, bf16_vals):
                self.assertAlmostEqual(a, b, delta=1e-3)
            self.assertEqual(seen["s_u8"][2], u8_vals)


@unittest.skipUnless(
    conv.default_dylib_path().exists(),
    f"build/libsioq.dylib not built yet ({conv.default_dylib_path()}); run `make lib` to enable ctypes converter tests",
)
class TestConverterEndToEndCtypes(unittest.TestCase):
    def _make_gaussian(self, rows: int, cols: int, seed: int) -> list[float]:
        rng = random.Random(seed)
        return [rng.gauss(0.0, 0.04) for _ in range(rows * cols)]

    def test_p1_ring128_300bpw_snr_and_multishard(self) -> None:
        rows, cols = 128, 256
        w_ref = self._make_gaussian(rows, cols, seed=101)
        w_ref2 = self._make_gaussian(rows, cols, seed=202)

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "model.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.mlp.gate_proj.weight": ("F32", [rows, cols], w_ref),
                    "layers.0.mlp.up_proj.weight": ("BF16", [rows, cols], w_ref2),
                },
            )
            # 1) Closed ring128 @ 3.00 bpw (12-bit fast state) with multi-shard rollover
            out_ring = Path(td) / "out_p1_ring"
            res = conv.convert_safetensors_to_sioq(
                sf,
                out_ring,
                profile="P1",
                rate=3.00,
                state_bits=12,
                open_chain=False,
                shard_gib=64.0 / (1024.0 ** 2),
                verify=True,
                quiet=True,
            )
            self.assertTrue(res["verified"])
            self.assertEqual(res["verified_tensor_count"], 2)
            self.assertGreaterEqual(res["shard_count"], 2, "Expected multi-shard rollover with 64 KiB cap")

            decoded, meta = conv.decode_sioq_tensor_f32(out_ring, "layers.0.mlp.gate_proj.weight")
            snr = conv.compute_snr_db(w_ref, decoded)
            self.assertEqual(meta["rows"], rows)
            self.assertEqual(meta["cols"], cols)
            self.assertEqual(meta["tier"], conv.SIOQ_TIER_TRELLIS_I8)
            self.assertGreaterEqual(snr, 16.5, f"Expected P1 3.00 bpw ring128 SNR >= 16.5 dB, got {snr:.2f} dB")

            # 2) Removed open_chain wire tier must fail closed
            out_open = Path(td) / "out_p1_open"
            with self.assertRaises(ValueError):
                conv.convert_safetensors_to_sioq(
                    sf, out_open, profile="P1", rate=3.00, state_bits=12, open_chain=True, verify=True, quiet=True
                )

    def test_l0_ue8m0_scale_packing_and_engram_tans(self) -> None:
        rng = random.Random(505)
        # Skewed UE8M0 scales mimicking real DSV4.1 (99.3% in {120, 121, 122})
        scales = bytearray()
        for _ in range(16384):
            u = rng.random()
            if u < 0.45:
                scales.append(120)
            elif u < 0.80:
                scales.append(121)
            elif u < 0.993:
                scales.append(122)
            else:
                scales.append(rng.randint(115, 128))

        # Skewed FP8-like Engram rows (32 rows x 256 B) with ~5-6 bits/B entropy
        engram = bytearray()
        for _ in range(32 * 256):
            # Concentrated around small quantized exponents
            val = int(max(0, min(255, round(rng.gauss(64, 14)))))
            engram.append(val)

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "l0.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.experts.w1_scale_e8m0": ("U8", [len(scales)], bytes(scales)),
                    "engram.table.0": ("U8", [32, 256], bytes(engram)),
                },
            )
            out_l0 = Path(td) / "out_l0"
            res = conv.convert_safetensors_to_sioq(
                sf, out_l0, profile="L0", verify=True, quiet=True
            )
            self.assertTrue(res["verified"])
            by_name = {t["name"]: t for t in res["tensors"]}

            sc_info = by_name["layers.0.experts.w1_scale_e8m0"]
            self.assertEqual(sc_info["tier"], "UE8M0_TOP3_PACK")
            self.assertFalse(sc_info["is_raw_fallback"])
            self.assertLess(sc_info["packed_bytes"], int(0.40 * len(scales)))
            self.assertEqual(set(sc_info["dict"]), {120, 121, 122})

            eng_info = by_name["engram.table.0"]
            self.assertEqual(eng_info["tier"], "ENGRAM_TANS_FP8")
            self.assertLess(eng_info["tans_total_bytes"], int(0.85 * len(engram)))

    def test_parse_layer_spec_and_gpu_converter(self) -> None:
        avail = list(range(3, 45))
        self.assertEqual(conv.parse_layer_spec("3", avail), [3])
        self.assertEqual(conv.parse_layer_spec("3-5,15,43-44", avail), [3, 4, 5, 15, 43, 44])
        self.assertEqual(conv.parse_layer_spec(None, avail), avail)

        if conv.default_gpu_dylib_path().exists():
            gpu_probe = conv.SioqGpuEncoder()
            gpu_avail = gpu_probe.available
            gpu_probe.close()
            rows, cols = 256, 256
            w_ref = self._make_gaussian(rows, cols, seed=707)
            with tempfile.TemporaryDirectory() as td:
                sf = Path(td) / "gpu_test.safetensors"
                conv.write_mock_safetensors(sf, {"layers.0.mlp.w1": ("F32", [rows, cols], w_ref)})
                out3 = Path(td) / "out_gpu_300"
                res3 = conv.convert_safetensors_to_sioq(
                    sf, out3, profile="P1", rate=3.00, state_bits=12, open_chain=False,
                    use_gpu=True, verify=True, quiet=True,
                )
                self.assertTrue(res3["verified"])
                if gpu_avail:
                    self.assertTrue(res3["gpu_used"])
                dec3, _ = conv.decode_sioq_tensor_f32(out3, "layers.0.mlp.w1")
                self.assertGreaterEqual(conv.compute_snr_db(w_ref, dec3), 16.4)

                out4 = Path(td) / "out_gpu_400"
                res4 = conv.convert_safetensors_to_sioq(
                    sf, out4, profile="P1", rate=4.00, state_bits=12, open_chain=False,
                    use_gpu=True, verify=True, quiet=True,
                )
                self.assertTrue(res4["verified"])
                dec4, _ = conv.decode_sioq_tensor_f32(out4, "layers.0.mlp.w1")
                self.assertGreaterEqual(conv.compute_snr_db(w_ref, dec4), 18.5)

    def test_ue8m0_raw_fallback_and_tans_blob_layout(self) -> None:
        import ctypes
        import struct

        rng = random.Random(2027)
        # Uniform random UE8M0 scales -> forces is_raw=1 fallback
        raw_scales = bytes(rng.randint(0, 255) for _ in range(4096))
        # Skewed Engram rows (32 x 256)
        engram = bytes(int(max(0, min(255, round(rng.gauss(64, 14))))) for _ in range(32 * 256))

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "raw_fb.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.experts.w1_scale_e8m0": ("U8", [len(raw_scales)], raw_scales),
                    "engram.table.0": ("U8", [32, 256], engram),
                },
            )
            out_dir = Path(td) / "out"
            res = conv.convert_safetensors_to_sioq(sf, out_dir, profile="L0", verify=True, quiet=True)
            self.assertTrue(res["verified"])
            by_name = {t["name"]: t for t in res["tensors"]}
            self.assertTrue(by_name["layers.0.experts.w1_scale_e8m0"]["is_raw_fallback"])

            lib = conv.load_libsioq()
            reader = ctypes.c_void_p()
            self.assertEqual(lib.sioq_reader_open(str(out_dir).encode(), ctypes.byref(reader)), conv.SIOQ_OK)
            try:
                # 1. Verify raw-fallback UE8M0 keeps scale_mode == SIOQ_SCALE_UE8M0_TOP3_PACK with 4B header
                dp_sc = lib.sioq_reader_find_tensor(reader, b"layers.0.experts.w1_scale_e8m0")
                self.assertTrue(bool(dp_sc))
                self.assertEqual(dp_sc.contents.scale_mode, conv.SIOQ_SCALE_UE8M0_TOP3_PACK)
                p_d, p_s, p_a = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
                self.assertEqual(
                    lib.sioq_reader_tensor_views(reader, dp_sc, ctypes.byref(p_d), ctypes.byref(p_s), ctypes.byref(p_a)),
                    conv.SIOQ_OK,
                )
                blob = ctypes.string_at(p_d.value, dp_sc.contents.data_bytes)
                self.assertEqual(len(blob), 4 + len(raw_scales))
                self.assertEqual(blob[3], 1)  # is_raw flag
                self.assertEqual(blob[4:], raw_scales)

                # 2. Verify tANS Engram tensor uses self-contained TansBlob layout in data & empty aux
                dp_eg = lib.sioq_reader_find_tensor(reader, b"engram.table.0")
                self.assertTrue(bool(dp_eg))
                self.assertEqual(dp_eg.contents.tier, conv.SIOQ_TIER_ENGRAM_TANS_FP8)
                self.assertEqual(dp_eg.contents.aux_bytes, 0)
                self.assertEqual(
                    lib.sioq_reader_tensor_views(reader, dp_eg, ctypes.byref(p_d), ctypes.byref(p_s), ctypes.byref(p_a)),
                    conv.SIOQ_OK,
                )
                eg_blob = ctypes.string_at(p_d.value, dp_eg.contents.data_bytes)
                # [512B freq (sum=4096)] [2*4B sb_offsets] [32*2B row_lens] [stream] [8B zero pad]
                freqs = struct.unpack_from("<256H", eg_blob, 0)
                self.assertEqual(sum(freqs), 4096)
                self.assertEqual(eg_blob[-8:], b"\x00" * 8)
            finally:
                lib.sioq_reader_close(reader)

    def test_v07_multi_abi_pack_model_and_tier_snr(self) -> None:
        rows, cols = 16, 128
        w_dense = self._make_gaussian(rows, cols, seed=901)
        w_exp = self._make_gaussian(rows, cols, seed=902)
        w_norm = [1.0 + 0.01 * i for i in range(cols)]

        # 1. Verify standalone quantizer/dequantizer SNR for all 5 quantized tiers
        c_nv, s_nv, a_nv = pack_mod.pack_nvfp4(w_exp, rows, cols)
        self.assertGreater(conv.compute_snr_db(w_exp, pack_mod.dequant_nvfp4(c_nv, s_nv, a_nv, rows, cols)), 15.0)

        c_e2, s_e2 = pack_mod.pack_fp6_e2m3(w_dense, rows, cols)
        self.assertGreater(conv.compute_snr_db(w_dense, pack_mod.dequant_fp6_e2m3(c_e2, s_e2, rows, cols)), 28.0)

        c_q4, s_q4 = pack_mod.pack_affine_q4_g64(w_exp, rows, cols)
        self.assertGreater(conv.compute_snr_db(w_exp, pack_mod.dequant_affine_q4_g64(c_q4, s_q4, rows, cols)), 18.0)

        c_q6, s_q6 = pack_mod.pack_affine_q6_g64(w_dense, rows, cols)
        self.assertGreater(conv.compute_snr_db(w_dense, pack_mod.dequant_affine_q6_g64(c_q6, s_q6, rows, cols)), 30.0)

        c_f8, s_f8 = pack_mod.pack_mxfp8(w_dense, rows, cols)
        self.assertGreater(conv.compute_snr_db(w_dense, pack_mod.dequant_mxfp8(c_f8, s_f8, rows, cols)), 25.0)

        # 2. End-to-end streaming safetensors -> .sioq across sm12x, gfx115x, and nax ABIs with CRC32C verify
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "model-00001-of-00001.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.self_attn.q_proj.weight": ("F32", [rows, cols], w_dense),
                    "layers.0.mlp.experts.0.w1.weight": ("BF16", [rows, cols], w_exp),
                    "layers.0.input_layernorm.weight": ("BF16", [cols], w_norm),
                    "lm_head.weight": ("F32", [rows, cols], w_dense),
                },
            )
            cases = [
                ("sm12x",   3, 4096,  "E2M3",   "NVFP4"),
                ("gfx115x", 4, 4096,  "Q6_g64", "Q4_g64"),
                ("nax",     1, 16384, "MXFP8",  "Q4_g64"),
            ]
            for abi_name, abi_id, want_align, d_tier, e_tier in cases:
                out_dir = Path(td) / f"out_{abi_name}"
                res = pack_mod.pack_safetensors_model_to_sioq(
                    sf, out_dir, abi=abi_name, dense_tier=d_tier, expert_tier=e_tier, verify=True, quiet=True
                )
                self.assertTrue(res["verified"])
                self.assertEqual(res["layout_abi"], abi_id)
                self.assertEqual(res["payload_align_bytes"], want_align)
                self.assertEqual(res["verified_tensor_count"], 4)
                by_name = {t["name"]: t["tier"] for t in res["tensors"]}
                self.assertEqual(by_name["layers.0.self_attn.q_proj.weight"], d_tier)
                self.assertEqual(by_name["lm_head.weight"], d_tier)
                self.assertEqual(by_name["layers.0.mlp.experts.0.w1.weight"], e_tier)
                self.assertEqual(by_name["layers.0.input_layernorm.weight"], "BF16")


@unittest.skipUnless(
    conv.np is not None and conv.default_dylib_path().exists(),
    "NumPy and build/libsioq.dylib required for production hybrid converter tests",
)
class TestProductionHybridModesNumpy(unittest.TestCase):
    def test_dequant_mlx_affine_all_bits(self) -> None:
        np = conv.np
        assert np is not None
        rng = np.random.default_rng(42)
        group_size = 64
        out_dim, in_dim = 4, 128
        n_groups = in_dim // group_size
        for bits in (4, 5, 6, 8):
            q_ref = rng.integers(0, 1 << bits, size=(2, out_dim, in_dim), dtype=np.uint32)
            # Pack LSB-first into uint32 words
            n_words = (in_dim * bits) // 32
            packed = np.zeros((2, out_dim, n_words), dtype=np.uint32)
            for i in range(in_dim):
                bp = i * bits
                wi = bp // 32
                bo = bp % 32
                packed[..., wi] |= (q_ref[..., i] << bo) & np.uint32(0xFFFFFFFF)
                if bo + bits > 32:
                    packed[..., wi + 1] |= q_ref[..., i] >> (32 - bo)
            sc_f32 = rng.uniform(0.01, 0.2, size=(2, out_dim, n_groups)).astype(np.float32)
            bi_f32 = rng.uniform(-0.1, 0.1, size=(2, out_dim, n_groups)).astype(np.float32)
            # Round to BF16
            sc_bf16 = (sc_f32.view(np.uint32) >> 16).astype(np.uint16)
            bi_bf16 = (bi_f32.view(np.uint32) >> 16).astype(np.uint16)
            sc_exact = (sc_bf16.astype(np.uint32) << 16).view(np.float32)
            bi_exact = (bi_bf16.astype(np.uint32) << 16).view(np.float32)
            expected = (q_ref.reshape(2, out_dim, n_groups, group_size).astype(np.float32)
                        * sc_exact[..., None] + bi_exact[..., None]).reshape(2, out_dim, in_dim)
            got = conv.dequant_mlx_affine(
                packed.tobytes(), list(packed.shape),
                sc_bf16.tobytes(), list(sc_bf16.shape),
                bi_bf16.tobytes(), bits=bits, group_size=group_size,
            )
            self.assertTrue(np.allclose(got, expected, atol=1e-6), f"MLX {bits}-bit mismatch")

    def test_mock_glm53_hybrid_and_dsv41_modes_and_hessian(self) -> None:
        import json
        import collect_hessian as ch

        np = conv.np
        assert np is not None
        rng = np.random.default_rng(99)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # --- 1) Mock GLM-5.3-Flash hybrid checkpoint ---
            glm_in = td_p / "glm_in"
            glm_in.mkdir()
            E, OD, ID = 2, 128, 128
            in_packed = ID // 8  # 4-bit
            moe_tensors = {}
            wm_glm = {"model.language_model.embed_tokens.weight": "non_expert.safetensors"}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                q = rng.integers(0, 16, size=(E, OD, ID), dtype=np.uint32)
                w = np.zeros((E, OD, in_packed), dtype=np.uint32)
                for i in range(8):
                    w |= (q[..., i::8] << (4 * i))
                sc = (rng.uniform(0.02, 0.05, size=(E, OD, ID // 64)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
                bi = (rng.uniform(-0.1, 0.1, size=(E, OD, ID // 64)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
                pfx = f"model.language_model.layers.3.mlp.switch_mlp.{proj}"
                moe_tensors[f"{pfx}.weight"] = ("U32", list(w.shape), w.tobytes())
                moe_tensors[f"{pfx}.scales"] = ("BF16", list(sc.shape), sc.tobytes())
                moe_tensors[f"{pfx}.biases"] = ("BF16", list(bi.shape), bi.tobytes())
                for sfx in ("weight", "scales", "biases"):
                    wm_glm[f"{pfx}.{sfx}"] = "moe_layer_03.safetensors"

            conv.write_mock_safetensors(glm_in / "moe_layer_03.safetensors", moe_tensors)
            conv.write_mock_safetensors(glm_in / "non_expert.safetensors", {"model.language_model.embed_tokens.weight": ("BF16", [4, 4], [0.1] * 16)})
            (glm_in / "tokenizer.json").write_text("{}")
            (glm_in / "config.json").write_text(json.dumps({
                "model_type": "glm5_next",
                "quantization": {"bits": 4, "group_size": 64, "mode": "affine", "lm_head": {"bits": 8, "group_size": 64}},
            }))
            (glm_in / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm_glm}))

            glm_out = td_p / "glm_out"
            res_glm = conv.convert_glm53_hybrid(glm_in, glm_out, rate=3.00, layers_spec="3", verify=True, quiet=True)
            self.assertTrue(res_glm["verified"])
            self.assertEqual(res_glm["verified_tensor_count"], 3)
            self.assertTrue((glm_out / "non_expert.safetensors").is_symlink())
            self.assertTrue((glm_out / "tokenizer.json").is_symlink())
            self.assertFalse((glm_out / "moe_layer_03.safetensors").exists())
            out_idx = json.loads((glm_out / "model.safetensors.index.json").read_text())
            self.assertEqual(list(out_idx["weight_map"].keys()), ["model.language_model.embed_tokens.weight"])
            out_cfg = json.loads((glm_out / "config.json").read_text())
            self.assertEqual(out_cfg["sioq"]["profile"], "P1")
            self.assertEqual(out_cfg["quantization"]["lm_head"]["bits"], 8)

            # --- 2) Mock DeepSeek-V4.1-Flash L0 + Engram + P1 ---
            dsv_in = td_p / "dsv_in"
            dsv_in.mkdir()
            eng_in = td_p / "dsv_eng"
            eng_in.mkdir()
            dsv_tensors = {"embed.weight": ("BF16", [4, 4], [0.1] * 16)}
            wm_dsv = {"embed.weight": "model-00001-of-00001.safetensors"}
            for prefix, ne in (("layers.0", 2), ("mtp.0", 2)):
                for e in range(ne):
                    for proj in ("w1", "w3", "w2"):
                        w_i8 = rng.integers(0, 256, size=(128, 64), dtype=np.uint8)
                        s_u8 = rng.choice([120, 121, 122], size=(128, 4)).astype(np.uint8)
                        kw = f"{prefix}.ffn.experts.{e}.{proj}.weight"
                        ks = f"{prefix}.ffn.experts.{e}.{proj}.scale"
                        dsv_tensors[kw] = ("I8", [128, 64], w_i8.tobytes())
                        dsv_tensors[ks] = ("F8_E8M0", [128, 4], s_u8.tobytes())
                        wm_dsv[kw] = "model-00001-of-00001.safetensors"
                        wm_dsv[ks] = "model-00001-of-00001.safetensors"
            conv.write_mock_safetensors(dsv_in / "model-00001-of-00001.safetensors", dsv_tensors)
            (dsv_in / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
            (dsv_in / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm_dsv}))
            # Mock engram-l1-r0of1.bin (64 rows x 264 B)
            eng_raw = np.zeros((64, 264), dtype=np.uint8)
            eng_raw[:, :256] = np.clip(rng.normal(64, 12, size=(64, 256)), 0, 255).astype(np.uint8)
            eng_raw[:, 256:] = rng.choice([120, 121, 122], size=(64, 8)).astype(np.uint8)
            (eng_in / "engram-l1-r0of1.bin").write_bytes(eng_raw.tobytes())

            dsv_l0_out = td_p / "dsv_l0_out"
            res_l0 = conv.convert_dsv41(
                dsv_in, dsv_l0_out, mode="dsv41-l0", engram_dir=eng_in, include_mtp=True, verify=True, quiet=True
            )
            self.assertTrue(res_l0["verified"])
            self.assertEqual(res_l0["verified_tensor_count"], 7)  # 3 layer0 + 3 mtp0 + 1 engram-l1

            dsv_p1_out = td_p / "dsv_p1_out"
            res_p1 = conv.convert_dsv41(
                dsv_in, dsv_p1_out, mode="dsv41-p1", rate=3.00, layers_spec="0", include_mtp=True, verify=True, quiet=True
            )
            self.assertTrue(res_p1["verified"])
            self.assertEqual(res_p1["verified_tensor_count"], 6)  # 3 P1 layer0 + 3 L0 mtp0

            # --- 3) Hessian collector -> --calib-hessian ---
            act_npz = td_p / "acts.npz"
            h_npz = td_p / "hessian.npz"
            np.savez(
                act_npz,
                **{
                    "layers.0.ffn.experts.w1.x": rng.standard_normal((32, 128)).astype(np.float32),
                    "layers.0.ffn.experts.w1.router_w": rng.uniform(0.1, 1.0, size=(32,)).astype(np.float32),
                },
            )
            ch.collect_hessians(act_npz, h_npz, diag_only=False)
            self.assertTrue(h_npz.exists())
            dsv_h_out = td_p / "dsv_h_out"
            res_h = conv.convert_dsv41(
                dsv_in, dsv_h_out, mode="dsv41-p1", rate=3.00, layers_spec="0",
                calib_hessian=h_npz, verify=True, quiet=True,
            )
            self.assertTrue(res_h["verified"])

    def test_v62_l0_hot_clustered_bank_0ulp(self):
        import numpy as np
        import struct
        rng = np.random.default_rng(707)
        e_cnt = 16
        codes = rng.integers(0, 256, size=(e_cnt, 16, 32), dtype=np.uint8)
        scales = rng.integers(118, 134, size=(e_cnt, 16, 2), dtype=np.uint8)
        scores = np.array([1, 50, 2, 90, 3, 4, 80, 5, 6, 70, 7, 8, 9, 10, 11, 12], dtype=np.float64)
        c_buf, s_buf, aux_buf, hot_n = conv.pack_l0_hot_clustered_bank(codes, scales, scores, hot_frac=0.25)
        self.assertEqual(hot_n, 4)
        self.assertEqual(len(aux_buf), e_cnt * 32)
        import struct
        max_hot_end = 0
        min_cold_off = 1 << 60
        for eid in range(e_cnt):
            e_id, sub_t, rq4, cb, flg, d_len, d_off, s_off, s_len = struct.unpack_from("<IHHHHIQII", aux_buf, eid * 32)
            self.assertEqual(e_id, eid)
            self.assertEqual(sub_t, conv.SIOQ_TIER_MXFP4)
            self.assertTrue(flg & (1 << 6), "Expected FLAG_ROW_MAJOR_FP4 bit 6")
            self.assertEqual(d_off & 127, 0)
            self.assertEqual(s_off & 15, 0)
            self.assertEqual(c_buf[d_off : d_off + d_len], codes[eid].tobytes())
            self.assertEqual(s_buf[s_off : s_off + s_len], scales[eid].tobytes())
            if flg & conv.SIOQ_EXPERT_FLAG_HOT_CONTIG:
                max_hot_end = max(max_hot_end, d_off + d_len)
            else:
                min_cold_off = min(min_cold_off, d_off)
        self.assertLessEqual(max_hot_end, min_cold_off)

    def test_3d_moe_hessian_per_expert_signs_parity(self) -> None:
        np = conv.np
        assert np is not None
        rng = np.random.default_rng(1234)
        E, N, K = 4, 256, 256
        W = rng.normal(0.0, 0.05, size=(E, N, K)).astype(np.float32)
        H = np.eye(K, dtype=np.float64) * 1.0 + 0.05 * rng.standard_normal((K, K))
        H = 0.5 * (H + H.T) + np.eye(K) * 2.0

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "moe3d.safetensors"
            h_npz = Path(td) / "h.npz"
            conv.write_mock_safetensors(sf, {"layers.0.ffn.experts.w1": ("F32", [E, N, K], W.tobytes())})
            np.savez(h_npz, **{"layers.0.ffn.experts.w1": H})
            out_dir = Path(td) / "out_moe3d"
            res = conv.convert_safetensors_to_sioq(
                sf, out_dir, profile="P1", rate=3.00, state_bits=12,
                calib_hessian=h_npz, use_gpu=False, verify=True, quiet=True,
            )
            self.assertTrue(res["verified"])
            dec, meta = conv.decode_sioq_tensor_f32(out_dir, "layers.0.ffn.experts.w1")
            self.assertEqual(meta["num_experts"], E)
            dec_arr = np.asarray(dec, dtype=np.float32).reshape(E, N, K)
            for eid in range(E):
                snr_e = conv.compute_snr_db(W[eid].ravel().tolist(), dec_arr[eid].ravel().tolist())
                self.assertGreaterEqual(snr_e, 16.0, f"Expert {eid} per-expert signs_left SNR too low: {snr_e:.2f} dB")


class TestV09UnifiedPackerSageAndRepack(unittest.TestCase):
    def test_sage_greedy_allocator_floors_and_budget(self) -> None:
        specs = [
            planner.SageTensorSpec("layers.0.attn.o_proj", 4096 * 4096, sensitivity=4.0, role="dense"),
            planner.SageTensorSpec("layers.0.mlp.shared_down", 4096 * 4096, sensitivity=3.5, role="dense"),
            planner.SageTensorSpec("layers.0.mlp.router", 128 * 4096, sensitivity=10.0, role="router"),
            planner.SageTensorSpec("layers.0.ssm.a_log", 1024 * 1024, sensitivity=10.0, role="ssm"),
            planner.SageTensorSpec("lm_head", 150000 * 4096, sensitivity=8.0, role="lm_head"),
            planner.SageTensorSpec("layers.0.mlp.experts.0", 2048 * 4096 * 64, sensitivity=2.0, role="expert"),
            planner.SageTensorSpec("layers.0.mlp.experts.1", 2048 * 4096 * 64, sensitivity=0.2, role="expert"),
            planner.SageTensorSpec("vision.encoder", 400_000_000, sensitivity=1.0, role="non_lm"),
        ]
        res = planner.sage_allocate_tiers(specs, target_gib=1.5, recipe="hi-i8")
        by_name = {a["name"]: a for a in res["assignments"]}
        self.assertEqual(by_name["layers.0.mlp.router"]["tier"], "BF16")
        self.assertEqual(by_name["layers.0.ssm.a_log"]["tier"], "BF16")
        self.assertGreaterEqual(by_name["lm_head"]["bpw"], 6.0)
        self.assertEqual(by_name["layers.0.attn.o_proj"]["rotation"], "HWIDE")
        self.assertEqual(by_name["layers.0.mlp.shared_down"]["rotation"], "HWIDE")
        self.assertEqual(by_name["lm_head"]["rotation"], "HWIDE")
        self.assertTrue(by_name["layers.0.mlp.experts.0"]["shared_moe_seed"])
        # High-sensitivity expert must receive >= bpw of low-sensitivity expert
        self.assertGreaterEqual(
            by_name["layers.0.mlp.experts.0"]["bpw"],
            by_name["layers.0.mlp.experts.1"]["bpw"],
        )
        self.assertLessEqual(res["allocated_gib"], 1.5001)

    def test_v09_canonical_pack_and_cross_abi_repack(self) -> None:
        if not conv.default_dylib_path().exists():
            self.skipTest("libsioq shared library not built")
        import json
        import random
        import struct
        import sioq_pack_model as pack_mod
        import sioq_repack as repack_mod

        rng = random.Random(202609)

        def mk_f32(rows: int, cols: int) -> bytes:
            vals = [rng.gauss(0.0, 0.08) for _ in range(rows * cols)]
            return struct.pack(f"<{len(vals)}f", *vals)

        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "tiny_v09.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.attn.o_proj.weight": ("F32", [32, 256], mk_f32(32, 256)),
                    "layers.0.mlp.experts.0.w1.weight": ("F32", [32, 256], mk_f32(32, 256)),
                    "layers.0.mlp.router.weight": ("F32", [8, 256], mk_f32(8, 256)),
                    "lm_head.weight": ("F32", [32, 256], mk_f32(32, 256)),
                },
            )
            # 1. Pack canonical-i8 (HI8 dense + HI4_ROW_U4 experts + HWIDE on o_proj/lm_head)
            d_i8 = Path(td) / "canon_i8"
            r_i8 = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_i8, abi="canonical", recipe="hi-i8", verify=True, quiet=True
            )
            self.assertTrue(r_i8["verified"])
            self.assertEqual(r_i8["layout_abi"], conv.SIOQ_ABI_CANONICAL)
            tmap = {t["name"]: t for t in r_i8["tensors"]}
            self.assertEqual(tmap["layers.0.attn.o_proj.weight"]["tier"], "HI8")
            self.assertEqual(tmap["layers.0.attn.o_proj.weight"]["rotation"], conv.SIOQ_ROT_HWIDE)
            self.assertEqual(tmap["layers.0.mlp.experts.0.w1.weight"]["tier"], "HSQ4_UNIF_G8")
            self.assertEqual(tmap["layers.0.mlp.experts.0.w1.weight"]["aux_bytes"], 0)
            self.assertEqual(tmap["layers.0.mlp.router.weight"]["tier"], "BF16")
            self.assertEqual(tmap["lm_head.weight"]["tier"], "HI8")
            self.assertEqual(tmap["lm_head.weight"]["rotation"], conv.SIOQ_ROT_HWIDE)

            # 2. Losslessly repack canonical-i8 -> apple_nax, sm12x, sm89, gfx115x, xe2, cdna3
            for target_abi in ("nax", "sm12x", "sm89", "gfx115x", "xe2", "cdna3"):
                out_d = Path(td) / f"repack_{target_abi}"
                rep = repack_mod.repack_sioq_dir(d_i8, out_d, abi=target_abi, verify=True)
                self.assertTrue(rep["verified"])
                self.assertEqual(rep["weights_sha256"], r_i8["weights_sha256"])

            # 3. Pack canonical-mxfp (E2M3 dense + MXFP4 experts) + repack
            d_mx = Path(td) / "canon_mxfp"
            r_mx = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_mx, abi="canonical", recipe="mxfp", verify=True, quiet=True
            )
            self.assertTrue(r_mx["verified"])
            rep_sm12x = repack_mod.repack_sioq_dir(d_mx, Path(td) / "mx_sm12x", abi="sm12x", verify=True)
            self.assertEqual(rep_sm12x["weights_sha256"], r_mx["weights_sha256"])

    def test_gate_a5_cross_abi_parity_and_static_graph_export(self) -> None:
        if not conv.default_dylib_path().exists():
            self.skipTest("libsioq shared library not built")
        import ctypes
        import json
        import random
        import struct
        import sioq_export as exp_mod
        import sioq_pack_model as pack_mod
        import sioq_repack as repack_mod

        rng = random.Random(20260905)

        def mk_f32(rows: int, cols: int) -> bytes:
            vals = [rng.gauss(0.0, 0.08) for _ in range(rows * cols)]
            return struct.pack(f"<{len(vals)}f", *vals)

        lib = conv.load_libsioq()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf = td_p / "gate_a5.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.attn.o_proj.weight": ("F32", [32, 256], mk_f32(32, 256)),
                    "layers.0.mlp.shared_down.weight": ("F32", [32, 256], mk_f32(32, 256)),
                    "layers.0.mlp.experts.0.w1.weight": ("F32", [32, 256], mk_f32(32, 256)),
                    "layers.0.mlp.router.weight": ("F32", [8, 256], mk_f32(8, 256)),
                    "lm_head.weight": ("F32", [32, 256], mk_f32(32, 256)),
                },
            )

            # 1. Pack canonical-i8 (Family H only: HI8 + HI4_ROW_U4 + BF16)
            d_canon = td_p / "a5_canon_i8"
            r_canon = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_canon, abi="canonical", recipe="hi-i8", verify=True, quiet=True
            )
            self.assertTrue(r_canon["verified"])
            canon_sha = r_canon["weights_sha256"]

            # Reference 0-ULP decode from canonical container for HI8 and HI4_ROW_U4
            def decode_hi4_raw_f32(sioq_dir: Path, tname: str) -> bytes:
                rdr = ctypes.c_void_p()
                self.assertEqual(lib.sioq_reader_open(str(sioq_dir).encode(), ctypes.byref(rdr)), 0)
                try:
                    dp = lib.sioq_reader_find_tensor(rdr, tname.encode())
                    self.assertTrue(bool(dp))
                    d = dp.contents
                    p_d, p_s, p_a = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
                    self.assertEqual(
                        lib.sioq_reader_tensor_views(rdr, dp, ctypes.byref(p_d), ctypes.byref(p_s), ctypes.byref(p_a)),
                        0,
                    )
                    # Class A static act_mode invariant across all ABIs
                    self.assertEqual(d.reserved[0] & 0x01, 0, "Class B flag must be 0 in default Class A pack")
                    out = (ctypes.c_float * (d.rows * d.cols))()
                    if d.tier == conv.SIOQ_TIER_HI4:
                        rc = lib.sioq_hi4_decode_packed(
                            ctypes.cast(p_d, ctypes.POINTER(ctypes.c_uint8)),
                            ctypes.cast(p_s, ctypes.POINTER(ctypes.c_uint8)),
                            d.rows, d.cols, d.scale_mode, d.rotation, d.rot_seed_right, out,
                        )
                    elif d.tier == conv.SIOQ_TIER_HSQ4:
                        fn_hsq = lib.sioq_hsq4_decode_packed
                        fn_hsq.argtypes = [
                            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
                            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                            ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
                        ]
                        fn_hsq.restype = ctypes.c_int
                        rc = fn_hsq(
                            ctypes.cast(p_d, ctypes.POINTER(ctypes.c_uint8)),
                            ctypes.cast(p_s, ctypes.POINTER(ctypes.c_uint8)),
                            d.rows, d.cols, d.scale_mode, d.rotation, d.rot_seed_right, out,
                        )
                    else:
                        rc = lib.sioq_hi8_decode(
                            ctypes.cast(p_d, ctypes.POINTER(ctypes.c_int8)),
                            ctypes.cast(p_s, ctypes.POINTER(ctypes.c_uint16)),
                            d.rows, d.cols, d.scale_mode, d.rotation, d.rot_seed_right, out,
                        )
                    self.assertEqual(rc, 0)
                    return bytes(out)
                finally:
                    lib.sioq_reader_close(rdr)

            ref_hi8 = decode_hi4_raw_f32(d_canon, "layers.0.attn.o_proj.weight")
            ref_hi4 = decode_hi4_raw_f32(d_canon, "layers.0.mlp.experts.0.w1.weight")

            # 2. Gate A5 repack across ALL 9 runtime ABIs (incl. sm89 Ada) + round-trip back to canonical
            for abi_slug in ("nax", "sm12x", "gfx115x", "xe2", "sm89", "sm90", "cdna3", "cdna4", "rdna4"):
                d_abi = td_p / f"a5_{abi_slug}"
                rep = repack_mod.repack_sioq_dir(d_canon, d_abi, abi=abi_slug, verify=True)
                self.assertTrue(rep["verified"])
                self.assertEqual(rep["weights_sha256"], canon_sha, f"weights_sha256 drift on {abi_slug}")
                # 0-ULP bit-identical float32 decode parity
                self.assertEqual(decode_hi4_raw_f32(d_abi, "layers.0.attn.o_proj.weight"), ref_hi8, f"HI8 0-ULP drift on {abi_slug}")
                self.assertEqual(decode_hi4_raw_f32(d_abi, "layers.0.mlp.experts.0.w1.weight"), ref_hi4, f"HI4 0-ULP drift on {abi_slug}")

            # 3. Export Family H canonical-i8 to ALL 6 static-graph NPU/ASIC targets
            for target in ("ane-coreml", "xdna2-aie", "intel-npu-ov", "hexagon-qnn", "tpu-pallas", "trainium2-neuron"):
                exp_dir = td_p / f"export_{target}"
                man = exp_mod.sioq_export_graph(d_canon, exp_dir, target=target)
                self.assertEqual(man["source_weights_sha256"], canon_sha)
                self.assertEqual(man["tensor_count"], 5)
                self.assertTrue((exp_dir / "export_manifest.json").exists())
                loaded = json.loads((exp_dir / "export_manifest.json").read_text(encoding="utf-8"))
                by_t = {t["name"]: t for t in loaded["tensors"]}
                self.assertIn("rot_signs_in", by_t["layers.0.attn.o_proj.weight"]["files"])
                self.assertTrue((exp_dir / by_t["layers.0.attn.o_proj.weight"]["files"]["rot_signs_in"]).exists())

            # 4. Pack canonical-mxfp: allowed on trainium2-neuron, MUST fail closed on ane-coreml
            d_mxfp = td_p / "a5_canon_mxfp"
            pack_mod.pack_safetensors_model_to_sioq(
                sf, d_mxfp, abi="canonical", recipe="mxfp", verify=True, quiet=True
            )
            man_tr2 = exp_mod.sioq_export_graph(d_mxfp, td_p / "export_tr2_mxfp", target="trainium2-neuron")
            self.assertEqual(man_tr2["tensor_count"], 5)
            with self.assertRaises(ValueError):
                exp_mod.sioq_export_graph(d_mxfp, td_p / "export_ane_mxfp_fail", target="ane-coreml")

            # 5. Pack Family T (POP25_200 on 128x128 tile-aligned expert): MUST STRICTLY FAIL CLOSED on ALL static-graph targets!
            sf_p25 = td_p / "gate_a5_pop25.safetensors"
            conv.write_mock_safetensors(
                sf_p25,
                {
                    "layers.0.attn.o_proj.weight": ("F32", [32, 256], mk_f32(32, 256)),
                    "layers.0.mlp.experts.0.w1.weight": ("F32", [128, 128], mk_f32(128, 128)),
                },
            )
            d_pop25 = td_p / "a5_canon_pop25"
            r_p25 = pack_mod.pack_safetensors_model_to_sioq(
                sf_p25, d_pop25, abi="canonical", recipe="hi-i8", expert_tier="POP25_200", verify=True, quiet=True
            )
            self.assertTrue(r_p25["verified"])
            p25_tiers = {t["name"]: t["tier"] for t in r_p25["tensors"]}
            self.assertEqual(p25_tiers["layers.0.mlp.experts.0.w1.weight"], "POP25_200")
            for target in ("ane-coreml", "xdna2-aie", "tpu-pallas", "trainium2-neuron"):
                with self.assertRaises(ValueError, msg=f"POP25 should fail closed on {target}"):
                    exp_mod.sioq_export_graph(d_pop25, td_p / f"fail_pop25_{target}", target=target)

    def test_resumable_part_cache_and_corrupt_recovery(self) -> None:
        if not conv.default_dylib_path().exists():
            self.skipTest("libsioq shared library not built")
        import json
        import random
        import struct
        import sioq_pack_model as pack_mod

        rng = random.Random(20261213)

        def mk_f32(rows: int, cols: int) -> bytes:
            vals = [rng.gauss(0.0, 0.08) for _ in range(rows * cols)]
            return struct.pack(f"<{len(vals)}f", *vals)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf = td_p / "resume_model.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.attn.o_proj.weight": ("F32", [32, 256], mk_f32(32, 256)),
                    "layers.0.mlp.experts.0.w1.weight": ("F32", [128, 128], mk_f32(128, 128)),
                    "layers.1.attn.o_proj.weight": ("F32", [32, 256], mk_f32(32, 256)),
                    "layers.1.mlp.experts.0.w1.weight": ("F32", [128, 128], mk_f32(128, 128)),
                    "lm_head.weight": ("F32", [32, 256], mk_f32(32, 256)),
                },
            )
            # 1. Uninterrupted reference pack
            d_ref = td_p / "ref_pack"
            r_ref = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_ref, abi="canonical", recipe="hi-i8", expert_tier="POP25_250",
                state_bits=12, verify=True, quiet=True,
            )
            self.assertTrue(r_ref["verified"])

            # 2. Stage only layer 0 into work_dir, then corrupt one staged .bin part
            work_dir = td_p / "work_resume"
            d_res = td_p / "resumed_pack"
            r_stage = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_res, abi="canonical", recipe="hi-i8", expert_tier="POP25_250",
                state_bits=12, work_dir=work_dir, resume=True, stage_only=True,
                only_layers=[0], quiet=True,
            )
            self.assertTrue(r_stage["stage_only"])
            self.assertEqual(r_stage["staged_count"], 2)
            parts_dir = work_dir / "parts"
            bins = sorted(parts_dir.glob("*.bin"))
            self.assertEqual(len(bins), 2)
            # Corrupt first .bin payload so SHA-256 mismatch forces automatic re-encode
            corrupt_target = bins[0]
            orig_bytes = corrupt_target.read_bytes()
            corrupt_target.write_bytes(bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:])

            # 3. Full resume assembly: 1 cache hit (uncorrupted) + 1 corrupt recovery + 3 remaining
            r_res = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_res, abi="canonical", recipe="hi-i8", expert_tier="POP25_250",
                state_bits=12, work_dir=work_dir, resume=True, verify=True, quiet=True,
            )
            self.assertTrue(r_res["verified"])
            self.assertEqual(r_res["resumed_count"], 1)
            self.assertEqual(r_res["weights_sha256"], r_ref["weights_sha256"])

    def test_distributed_local_pack_bit_identity_and_lock_guard(self) -> None:
        if not conv.default_dylib_path().exists():
            self.skipTest("libsioq shared library not built")
        import json
        import random
        import struct
        import time
        import sioq_pack_dist as dist_mod
        import sioq_pack_model as pack_mod

        rng = random.Random(20261214)

        def mk_f32(rows: int, cols: int) -> bytes:
            vals = [rng.gauss(0.0, 0.08) for _ in range(rows * cols)]
            return struct.pack(f"<{len(vals)}f", *vals)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Fail-closed lock guard checks
            lock_dir = td_p / "locks"
            lock_dir.mkdir()
            with self.assertRaises(PermissionError):
                dist_mod.verify_node_lock("worker-0", "owner-a", lock_dir=lock_dir)
            (lock_dir / "worker-0.lock").write_text(
                json.dumps({"owner": "other-agent", "expires_at": int(time.time()) + 600}),
                encoding="utf-8",
            )
            with self.assertRaises(PermissionError):
                dist_mod.verify_node_lock("worker-0", "owner-a", lock_dir=lock_dir)
            (lock_dir / "worker-0.lock").write_text(
                json.dumps({"owner": "owner-a", "expires_at": int(time.time()) - 10}),
                encoding="utf-8",
            )
            with self.assertRaises(PermissionError):
                dist_mod.verify_node_lock("worker-0", "owner-a", lock_dir=lock_dir)
            (lock_dir / "worker-0.lock").write_text(
                json.dumps({"owner": "owner-a", "expires_at": int(time.time()) + 600}),
                encoding="utf-8",
            )
            ok = dist_mod.verify_node_lock("worker-0", "owner-a", lock_dir=lock_dir)
            self.assertEqual(ok["owner"], "owner-a")

            # 2. Multi-worker distributed local pack bit-identical to single-process pack
            sf = td_p / "dist_model.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.mlp.experts.0.w1.weight": ("F32", [128, 128], mk_f32(128, 128)),
                    "layers.1.mlp.experts.0.w1.weight": ("F32", [128, 128], mk_f32(128, 128)),
                    "layers.2.attn.o_proj.weight": ("F32", [32, 256], mk_f32(32, 256)),
                    "lm_head.weight": ("F32", [32, 256], mk_f32(32, 256)),
                },
            )
            d_single = td_p / "single_out"
            r_single = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_single, abi="canonical", recipe="hi-i8", expert_tier="POP25_200",
                state_bits=12, verify=True, quiet=True,
            )
            d_dist = td_p / "dist_out"
            r_dist = dist_mod.pack_distributed_local(
                sf, d_dist, work_dir=td_p / "dist_work", num_workers=2,
                abi="canonical", recipe="hi-i8", expert_tier="POP25_200",
                state_bits=12, verify=True, quiet=True,
            )
            self.assertTrue(r_dist["verified"])
            self.assertEqual(r_dist["weights_sha256"], r_single["weights_sha256"])

    def test_scale_only_overlay_healing_pop25(self) -> None:
        if not conv.default_dylib_path().exists():
            self.skipTest("libsioq shared library not built")
        import random
        import struct
        import sioq_heal_scales as heal_mod
        import sioq_pack_model as pack_mod

        rng = random.Random(20261215)
        rows, cols = 128, 128
        # Non-uniform channel energy so Hessian-weighted scale refit has clear positive SNR gain
        vals = []
        for _r in range(rows):
            for c in range(cols):
                scale = 0.25 if c < 32 else 0.04
                vals.append(rng.gauss(0.0, scale))
        raw_w = struct.pack(f"<{len(vals)}f", *vals)
        h_diag = [10.0 if c < 32 else 0.5 for c in range(cols)]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf = td_p / "heal_pop25.safetensors"
            tname = "layers.0.mlp.experts.0.w1.weight"
            conv.write_mock_safetensors(sf, {tname: ("F32", [rows, cols], raw_w)})
            d_base = td_p / "base_pop25"
            r_base = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_base, abi="canonical", recipe="hi-i8", expert_tier="POP25_250",
                state_bits=12, verify=True, quiet=True,
            )
            self.assertTrue(r_base["verified"])

            ov_path = td_p / "healed.sioq-scales"
            h_res = heal_mod.heal_sioq_scales(
                d_base, sf, ov_path, h_diag_by_tensor={tname: h_diag}, quiet=True
            )
            self.assertTrue(h_res["verified"])
            self.assertEqual(h_res["patched_tensors"], 1)
            self.assertEqual(h_res["target_weights_sha256"], r_base["weights_sha256"])
            self.assertGreaterEqual(h_res["tensors"][0]["snr_after_db"], h_res["tensors"][0]["snr_before_db"])
            self.assertLess(h_res["overlay_bytes"], 8192)

    def test_v092_gpu_16b_hessian_and_heal_scales(self) -> None:
        if not conv.default_dylib_path().exists() or not conv.default_gpu_dylib_path().exists():
            self.skipTest("libsioq and libsioq_gpu shared libraries required")
        import json
        import random
        import struct
        import sioq_pack_model as pack_mod

        rng = random.Random(20261214)
        rows, cols = 128, 256
        raw_o = struct.pack(f"<{rows * cols}f", *[rng.gauss(0.0, 0.04) for _ in range(rows * cols)])
        raw_e = struct.pack(f"<{rows * cols}f", *[rng.gauss(0.0, 0.04) for _ in range(rows * cols)])
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf = td_p / "v092_gpu.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "model.layers.0.self_attn.o_proj.weight": ("F32", [rows, cols], raw_o),
                    "model.layers.0.mlp.experts.0.down_proj.weight": ("F32", [rows, cols], raw_e),
                },
            )
            ov = td_p / "v092.sioq-scales"
            r1 = pack_mod.pack_safetensors_model_to_sioq(
                sf, td_p / "out16", abi="nax", dense_tier="HI4_ROW_U4", expert_tier="POP25_300",
                state_bits=16, use_gpu=True, heal_scales_out=ov, verify=True, quiet=True,
            )
            self.assertTrue(r1["verified"])
            self.assertTrue(ov.is_file())
            by_name = {t["name"]: t for t in r1["tensors"]}
            self.assertEqual(by_name["model.layers.0.self_attn.o_proj.weight"]["rotation"], 2)

            hd = td_p / "hdiag.json"
            hd.write_text(
                json.dumps({
                    "model.layers.0.mlp.experts.0.down_proj.weight": [
                        10.0 if c < 32 else 1.0 for c in range(cols)
                    ]
                }),
                encoding="utf-8",
            )
            r2 = pack_mod.pack_safetensors_model_to_sioq(
                sf, td_p / "out_hess", abi="nax", dense_tier="HI4_ROW_U4", expert_tier="POP25_250",
                state_bits=12, use_gpu=True, hessian_diag_path=hd, verify=True, quiet=True,
            )
            self.assertTrue(r2["verified"])
            hdr = (td_p / "out_hess" / "model-00000.sioq").read_bytes()[:256]
            flags = struct.unpack_from("<I", hdr, 64)[0]
            self.assertNotEqual(flags & (1 << 9), 0)

    def test_v093_speed_quality_both_rco_and_codecs(self) -> None:
        if not conv.default_dylib_path().exists():
            self.skipTest("libsioq shared library not built")
        import random
        import struct
        import sioq_export as exp_mod
        import sioq_pack_model as pack_mod
        import sioq_planner as pl

        # 1. Verify v0.9.4 hardware-exact Speed / Quality / Both tier selector across bit budgets & ABIs
        self.assertEqual(pack_mod.select_packing_tiers("speed", "nax", 4.0)[1], "HSQ4_UNIF_G8")
        self.assertEqual(pack_mod.select_packing_tiers("quality", "nax", 4.0)[1], "HSQ4_GAUSS_G16")
        self.assertEqual(pack_mod.select_packing_tiers("both", "nax", 4.0)[1], "HSQ4_UNIF_G8")
        self.assertEqual(pack_mod.select_packing_tiers("speed", "nax", 2.0)[1], "PRQ_I8")
        self.assertEqual(pack_mod.select_packing_tiers("both", "nax", 2.0)[1], "CPT_I8_200")
        self.assertEqual(pack_mod.select_packing_tiers("both", "sm12x", 4.0)[1], "NVFP4")
        self.assertEqual(pack_mod.select_packing_tiers("both", "cdna4", 4.0)[1], "MXFP4")
        self.assertEqual(pack_mod.select_packing_tiers("both", "sm89", 8.0), ("MXFP8", "MXFP8"))
        self.assertEqual(pack_mod.select_packing_tiers("both", "sm89", 2.0)[1], "CPT_FP8_200")
        self.assertEqual(pack_mod.select_packing_tiers("both", "sm90", 2.0)[1], "CPT_FP8_200")
        self.assertEqual(pack_mod.select_packing_tiers("both", "cdna3", 8.0), ("MXFP8", "MXFP8"))
        self.assertEqual(pack_mod.select_packing_tiers("both", "rdna4", 2.0)[1], "CPT_FP8_200")
        self.assertEqual(pack_mod.select_packing_tiers("both", "sm70", 8.0), ("Q8_g64", "Q8_g64"))
        self.assertEqual(pack_mod.select_packing_tiers("both", "sm70", 6.0), ("Q6_g64", "Q6_g64"))
        self.assertEqual(pack_mod.select_packing_tiers("both", "sm70", 4.0), ("Q6_g64", "Q4_g64"))
        self.assertEqual(pack_mod.select_packing_tiers("speed", "msimd", 8.0), ("Q8_g64", "Q8_g64"))
        self.assertEqual(pack_mod.select_packing_tiers("quality", "msimd", 8.0), ("Q8_g64", "Q8_g64"))
        self.assertEqual(pack_mod.select_packing_tiers("speed", "msimd", 4.0)[1], "Q4_g64")
        self.assertEqual(pack_mod.select_packing_tiers("quality", "msimd", 4.0)[1], "Q4_g64")
        self.assertEqual(pack_mod.select_packing_tiers("both", "nax", 16.0), ("L0_BF16_TOP3", "L0_BF16_TOP3"))
        self.assertEqual(pack_mod.select_packing_tiers("speed", "nax", 16.0), ("BF16", "BF16"))

        # 2. Verify RCO Lagrangian allocator + contrast-calibrated MoE sensitivity
        specs = [
            pl.SageTensorSpec("router", 1024, 1.0, role="router"),
            pl.SageTensorSpec("lm_head", 1_000_000, 10.0, role="lm_head"),
            pl.SageTensorSpec("layers.0.attn.o_proj", 4_000_000, 5.0, role="dense"),
            pl.SageTensorSpec("layers.0.experts.hot", 8_000_000, 4.0, role="expert"),
            pl.SageTensorSpec("layers.0.experts.cold_common", 8_000_000, 0.2, role="expert"),
            pl.SageTensorSpec("layers.0.experts.cold_rare_code", 8_000_000, 0.2, role="expert"),
        ]
        contrast = {"layers.0.experts.cold_rare_code": 25.0}
        for mode in ("both", "speed", "quality", "mxfp"):
            res = pl.rco_allocate_tiers(specs, target_gib=0.015, optimize=mode, contrast_weights=contrast)
            self.assertEqual(res["allocator"], "rco_lagrangian")
            self.assertLessEqual(res["allocated_gib"], 0.015 + 1e-6)
            by_nm = {a["name"]: a for a in res["assignments"]}
            self.assertEqual(by_nm["router"]["tier"], "BF16")
            self.assertGreaterEqual(by_nm["lm_head"]["bpw"], 6.0)
            self.assertGreaterEqual(
                by_nm["layers.0.experts.cold_rare_code"]["bpw"],
                by_nm["layers.0.experts.cold_common"]["bpw"],
            )

        # 3. End-to-end packing, CRC32C verification, scale healing, and export gating for v0.9.3 tiers
        rng = random.Random(20260903)
        rows, cols = 128, 128
        raw_d = struct.pack(f"<{rows * cols}f", *[rng.gauss(0.0, 0.04) for _ in range(rows * cols)])
        raw_e = struct.pack(f"<{rows * cols}f", *[rng.gauss(0.0, 0.04) for _ in range(rows * cols)])
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf = td_p / "v093.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.attn.o_proj.weight": ("F32", [rows, cols], raw_d),
                    "layers.0.mlp.experts.0.w1.weight": ("F32", [rows, cols], raw_e),
                },
            )
            # 3a. --optimize both @ 4.0 bpw -> HSQ4_UNIF_G8 + heal scales + static-graph exportable!
            ov_hsq = td_p / "hsq4.sioq-scales"
            r_both = pack_mod.pack_safetensors_model_to_sioq(
                sf, td_p / "pack_both_4b", abi="canonical", optimize="both", target_bpw=4.0,
                heal_scales_out=ov_hsq, verify=True, quiet=True,
            )
            self.assertTrue(r_both["verified"])
            self.assertEqual(r_both["expert_tier"], "HSQ4_UNIF_G8")
            self.assertTrue(ov_hsq.is_file())
            man = exp_mod.sioq_export_graph(td_p / "pack_both_4b", td_p / "exp_hsq4", target="tpu-pallas")
            self.assertEqual(man["tensor_count"], 2)

            # 3b. --optimize speed @ 2.0 bpw -> PRQ_I8 (static-NPU exportable!)
            r_spd = pack_mod.pack_safetensors_model_to_sioq(
                sf, td_p / "pack_spd_2b", abi="canonical", optimize="speed", target_bpw=2.0,
                verify=True, quiet=True,
            )
            self.assertTrue(r_spd["verified"])
            self.assertEqual(r_spd["expert_tier"], "PRQ_I8")
            man_prq = exp_mod.sioq_export_graph(td_p / "pack_spd_2b", td_p / "exp_prq", target="tpu-pallas")
            self.assertEqual(man_prq["tensor_count"], 2)

            # 3c. --optimize both @ 2.0 bpw -> CPT_I8_200 + automatic Kurtosis Gate (ROT_NONE on Gaussian, ROT_H128 on outlier!)
            raw_e_outlier = list(struct.unpack(f"<{rows * cols}f", raw_e))
            for r in range(rows):
                raw_e_outlier[r * cols] = 15.0 if (r & 1) else -15.0
            sf_kurt = td_p / "v094_kurt.safetensors"
            conv.write_mock_safetensors(
                sf_kurt,
                {
                    "layers.0.attn.o_proj.weight": ("F32", [rows, cols], raw_d),
                    "layers.0.mlp.experts.0.w1.weight": ("F32", [rows, cols], raw_e),
                    "layers.0.mlp.experts.1.w1.weight": ("F32", [rows, cols], struct.pack(f"<{rows * cols}f", *raw_e_outlier)),
                },
            )
            ov_ctq = td_p / "ctq.sioq-scales"
            r_ctq = pack_mod.pack_safetensors_model_to_sioq(
                sf_kurt, td_p / "pack_ctq_2b", abi="canonical", optimize="both", target_bpw=2.0,
                cpt_rotation="auto", heal_scales_out=ov_ctq, verify=True, quiet=True,
            )
            self.assertTrue(r_ctq["verified"])
            self.assertEqual(r_ctq["expert_tier"], "CPT_I8_200")
            self.assertTrue(ov_ctq.is_file())
            by_nm = {t["name"]: t for t in r_ctq["tensors"]}
            self.assertEqual(by_nm["layers.0.mlp.experts.0.w1.weight"]["rotation"], 0)
            self.assertEqual(by_nm["layers.0.mlp.experts.1.w1.weight"]["rotation"], 1)
            with self.assertRaises(ValueError):
                exp_mod.sioq_export_graph(td_p / "pack_ctq_2b", td_p / "exp_ctq_fail", target="ane-coreml")

            # 3f. v0.9.4 FP6_E3M2 + AFFINE_Q8_G64 + sm89 Ada ABI end-to-end pack & verify
            r_v094 = pack_mod.pack_safetensors_model_to_sioq(
                sf, td_p / "pack_sm89_e3m2_q8", abi="sm89", dense_tier="Q8_g64", expert_tier="E3M2",
                verify=True, quiet=True,
            )
            self.assertTrue(r_v094["verified"])
            self.assertEqual(r_v094["layout_abi"], conv.SIOQ_ABI_NV_SM89)
            self.assertEqual(r_v094["payload_align_bytes"], 4096)
            by_nm94 = {t["name"]: t for t in r_v094["tensors"]}
            self.assertEqual(by_nm94["layers.0.attn.o_proj.weight"]["tier"], "Q8_g64")
            self.assertEqual(by_nm94["layers.0.mlp.experts.0.w1.weight"]["tier"], "E3M2")

            # 3d. --optimize both @ 16.0 bpw -> L0_BF16_TOP3 (lossless, verified!)
            r_l0 = pack_mod.pack_safetensors_model_to_sioq(
                sf, td_p / "pack_l0", abi="canonical", optimize="both", target_bpw=16.0,
                verify=True, quiet=True,
            )
            self.assertTrue(r_l0["verified"])
            self.assertEqual(r_l0["dense_tier"], "L0_BF16_TOP3")

            # 3e. --optimize quality on sm12x @ 4.0 bpw -> NVFP4 + Four-Over-Six + heal scales!
            ov_nv = td_p / "nvfp4.sioq-scales"
            r_nv = pack_mod.pack_safetensors_model_to_sioq(
                sf, td_p / "pack_nv", abi="sm12x", optimize="quality", target_bpw=4.0,
                heal_scales_out=ov_nv, verify=True, quiet=True,
            )
            self.assertTrue(r_nv["verified"])
            self.assertEqual(r_nv["expert_tier"], "NVFP4")
            self.assertTrue(ov_nv.is_file())

    def test_v095_ws1_ws2_ws3_ws4_pipeline(self) -> None:
        if not conv.default_dylib_path().exists():
            self.skipTest("libsioq shared library not built")
        import ctypes
        import random
        import struct
        import sioq_pack_model as pack_mod
        import sioq_heal_scales as heal_mod
        import sioq_sensitivity as sens_mod
        import eval_suite_kl as kl_mod

        # WS4: Multi-domain KL harness self-test
        self.assertEqual(kl_mod.main(["--self-test"]), 0)

        # WS2: Sensitivity SIQSENS1 C validation + quarter-step allocator self-test
        self.assertEqual(sens_mod.main(["--self-test"]), 0)

        # WS1 + WS2 + WS3: End-to-end pack with act_mode=i8-blk128, trellis_scale=row-u4-g128 & g128-f16,
        # plus KL-guided .sioq-scales healing
        rng = random.Random(2026095)
        rows, cols = 128, 256
        w_d = [rng.gauss(0.0, 0.05) for _ in range(rows * cols)]
        w_e = [rng.gauss(0.0, 0.04) * (3.5 if r < 16 else 0.4) * (2.5 if c < 128 else 0.5)
               for r in range(rows) for c in range(cols)]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf = td_p / "v095.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "layers.0.attn.o_proj.weight": ("F32", [rows, cols], struct.pack(f"<{rows * cols}f", *w_d)),
                    "layers.0.mlp.experts.0.w1.weight": ("F32", [rows, cols], struct.pack(f"<{rows * cols}f", *w_e)),
                },
            )
            # Pack with ROW_U4_G128 (auto-selects SIOQ_ACT_I8_BLK128!)
            d_u4 = td_p / "pack_u4_g128"
            r_u4 = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_u4, abi="canonical", optimize="both", target_bpw=2.0,
                act_mode="auto", trellis_scale="row-u4-g128", cpt_rotation="none",
                verify=True, quiet=True,
            )
            self.assertTrue(r_u4["verified"])

            lib = conv.load_libsioq()
            rdr = ctypes.c_void_p()
            self.assertEqual(lib.sioq_reader_open(str(d_u4).encode(), ctypes.byref(rdr)), 0)
            try:
                dp = lib.sioq_reader_find_tensor(rdr, b"layers.0.mlp.experts.0.w1.weight")
                self.assertTrue(bool(dp))
                self.assertEqual(int(dp.contents.act_mode), pack_mod.SIOQ_ACT_I8_BLK128)
                self.assertEqual(int(dp.contents.scale_mode), pack_mod.SIOQ_SCALE_TRELLIS_ROW_U4_G128)
            finally:
                lib.sioq_reader_close(rdr)

            # Heal ROW_U4_G128 + HI6 with --mode kl
            calib_x = [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(6)]
            ov_kl = td_p / "v095_kl.sioq-scales"
            hres = heal_mod.heal_sioq_scales(
                d_u4, sf, ov_kl, quiet=True, mode="kl",
                calib_x_by_tensor={
                    "layers.0.attn.o_proj.weight": calib_x,
                    "layers.0.mlp.experts.0.w1.weight": calib_x,
                },
            )
            self.assertTrue(hres["verified"])
            self.assertEqual(hres["patched_tensors"], 2)
            for rep in hres["tensors"]:
                self.assertIn("kl_before", rep)
                self.assertIn("kl_after", rep)
                self.assertLessEqual(rep["kl_after"], rep["kl_before"] + 1e-9)

            # Pack with G128_F16 + explicit --act-mode i8-blk128
            d_f16 = td_p / "pack_f16_g128"
            r_f16 = pack_mod.pack_safetensors_model_to_sioq(
                sf, d_f16, abi="canonical", optimize="both", target_bpw=2.0,
                act_mode="i8-blk128", trellis_scale="g128-f16", cpt_rotation="h128",
                heal_scales_out=td_p / "f16.sioq-scales", verify=True, quiet=True,
            )
            self.assertTrue(r_f16["verified"])
            self.assertTrue((td_p / "f16.sioq-scales").is_file())

    def test_v096_w3_packer_policy_and_canon(self) -> None:
        import ctypes
        import struct
        import sioq_convert as conv
        import sioq_pack_model as pack_mod

        # 1. Pack-time -0.0 -> +0.0 canonicalization (zero 0x8 in E2M1, zero 0x20 in E2M3)
        neg_zero_vals = [-0.0, -1e-9, -1e-12, 0.0, 0.5, -0.5] + [-0.0] * 26
        c_nv, s_nv, a_nv = pack_mod.pack_nvfp4(neg_zero_vals, 1, 32)
        self.assertEqual(len(a_nv), 0)  # v0.9.6: aux_bytes == 0, 4B f32 tensor_scale in scales header
        self.assertEqual(len(s_nv), 4 + 2)
        for by in c_nv:
            self.assertNotEqual(by & 0x0F, 0x08)
            self.assertNotEqual(by >> 4, 0x08)
        dec_nv = pack_mod.dequant_nvfp4(c_nv, s_nv, a_nv, 1, 32)
        self.assertAlmostEqual(dec_nv[4], 0.5, places=1)
        self.assertAlmostEqual(dec_nv[5], -0.5, places=1)

        c_fp6, _ = pack_mod.pack_fp6_e2m3(neg_zero_vals, 1, 32)
        for g in range(8):
            bits24 = c_fp6[3 * g] | (c_fp6[3 * g + 1] << 8) | (c_fp6[3 * g + 2] << 16)
            for j in range(4):
                self.assertNotEqual((bits24 >> (6 * j)) & 0x3F, 0x20)

        # 2. HI6 default HI_G128_F16 + Col-TP/Row-TP --act-mode auto + shared rot_seed_right per input site
        rng = random.Random(20260906)
        rows, cols = 128, 256
        raw = lambda: struct.pack(f"<{rows * cols}f", *[rng.gauss(0.0, 0.05) for _ in range(rows * cols)])
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf = td_p / "w3.safetensors"
            conv.write_mock_safetensors(
                sf,
                {
                    "model.layers.0.self_attn.q_proj.weight": ("F32", [rows, cols], raw()),
                    "model.layers.0.self_attn.k_proj.weight": ("F32", [rows, cols], raw()),
                    "model.layers.0.self_attn.v_proj.weight": ("F32", [rows, cols], raw()),
                    "model.layers.0.self_attn.o_proj.weight": ("F32", [rows, cols], raw()),
                    "model.layers.0.mlp.gate_proj.weight": ("F32", [rows, cols], raw()),
                    "model.layers.0.mlp.up_proj.weight": ("F32", [rows, cols], raw()),
                    "model.layers.0.mlp.down_proj.weight": ("F32", [rows, cols], raw()),
                },
            )
            out_dir = td_p / "w3_hi6"
            res = pack_mod.pack_safetensors_model_to_sioq(
                sf, out_dir, abi="canonical", dense_tier="HI6", expert_tier="HSQ4_UNIF_G8",
                act_mode="auto", verify=True, quiet=True,
            )
            self.assertTrue(res["verified"])
            lib = conv.load_libsioq()
            rdr = ctypes.c_void_p()
            self.assertEqual(lib.sioq_reader_open(str(out_dir).encode(), ctypes.byref(rdr)), 0)
            try:
                def _get(nm: str):
                    p = lib.sioq_reader_find_tensor(rdr, nm.encode())
                    self.assertTrue(bool(p), f"missing {nm}")
                    return p.contents

                dq = _get("model.layers.0.self_attn.q_proj.weight")
                dk = _get("model.layers.0.self_attn.k_proj.weight")
                dv = _get("model.layers.0.self_attn.v_proj.weight")
                do = _get("model.layers.0.self_attn.o_proj.weight")
                dg = _get("model.layers.0.mlp.gate_proj.weight")
                du = _get("model.layers.0.mlp.up_proj.weight")
                dd = _get("model.layers.0.mlp.down_proj.weight")

                # HI6 default scale is HI_G128_F16 (6.125 bpw)
                self.assertEqual(int(dq.scale_mode), pack_mod.SIOQ_SCALE_HI_G128_F16)
                self.assertEqual(int(do.scale_mode), pack_mod.SIOQ_SCALE_HI_G128_F16)
                # Shared rot_seed_right across q/k/v and across gate/up (distinct from each other)
                self.assertEqual(int(dq.rot_seed_right), int(dk.rot_seed_right))
                self.assertEqual(int(dq.rot_seed_right), int(dv.rot_seed_right))
                self.assertEqual(int(dg.rot_seed_right), int(du.rot_seed_right))
                self.assertNotEqual(int(dq.rot_seed_right), int(dg.rot_seed_right))
                # Col-TP (q/k/v/gate/up) -> I8_ROT; Row-TP (o_proj/down_proj) -> I8_BLK128
                self.assertEqual(int(dq.act_mode), pack_mod.SIOQ_ACT_I8_ROT)
                self.assertEqual(int(dg.act_mode), pack_mod.SIOQ_ACT_I8_ROT)
                self.assertEqual(int(do.act_mode), pack_mod.SIOQ_ACT_I8_BLK128)
                self.assertEqual(int(dd.act_mode), pack_mod.SIOQ_ACT_I8_BLK128)
            finally:
                lib.sioq_reader_close(rdr)

    def test_v097_slab_ple_i8_and_kv_channel_mean_python_c_parity(self) -> None:
        import ctypes
        import struct
        import sioq_convert as conv
        import sioq_export as exp_mod

        # 1. Verify SioqSlabDesc 16B packed layout & static-graph exporter fail-closed on tier 19
        self.assertEqual(ctypes.sizeof(conv.SioqSlabDesc), 16)
        self.assertEqual(conv.SIOQ_TIER_SLAB_TRELLIS_I8, 19)
        self.assertIn(conv.SIOQ_TIER_SLAB_TRELLIS_I8, exp_mod.FAMILY_T_TIERS)
        self.assertEqual(conv.SIOQ_TFLAG_ROW_CONTIG_RING, 1 << 5)

        # 2. Cross-check Python vs C libsioq.dylib for SIOQ_PLE_ENC_I8_ROW = 3
        self.assertEqual(conv.sioq_ple_row_bytes(conv.SIOQ_PLE_ENC_I8_ROW, 128), 130)
        self.assertEqual(conv.sioq_ple_row_bytes(conv.SIOQ_PLE_ENC_I8_ROW, 127), 129)
        rng = random.Random(20260907)
        row = [rng.gauss(0.0, 0.4) for _ in range(128)]
        py_enc = conv.ple_i8_encode_row(row)
        py_dec = conv.ple_i8_decode_row(py_enc, 128)
        self.assertEqual(len(py_enc), 130)

        lib = conv.load_libsioq()
        lib.sioq_ple_i8_encode_row.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_char_p]
        lib.sioq_ple_i8_encode_row.restype = ctypes.c_int
        lib.sioq_ple_i8_decode_row.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
        lib.sioq_ple_i8_decode_row.restype = ctypes.c_int
        c_in = (ctypes.c_float * 128)(*row)
        c_enc = ctypes.create_string_buffer(130)
        self.assertEqual(lib.sioq_ple_i8_encode_row(c_in, 128, c_enc), 0)
        self.assertEqual(c_enc.raw, py_enc)
        c_dec = (ctypes.c_float * 128)()
        self.assertEqual(lib.sioq_ple_i8_decode_row(py_enc, 128, c_dec), 0)
        for a, b in zip(py_dec, c_dec):
            self.assertAlmostEqual(a, b, places=6)

        with self.assertRaises(ValueError):
            conv.ple_i8_decode_row(b"\xc1\x7f" + b"\x00" * 128, 128)

        # 3. Cross-check Python vs C libsioq.dylib for SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4 ("SIQKVMN1")
        L, H, D = 2, 2, 8
        mu_k = struct.pack(f"<{L * H * D}f", *[rng.gauss(0.0, 0.3) for _ in range(L * H * D)])
        mu_v = struct.pack(f"<{L * H * D}f", *[rng.gauss(0.0, 0.2) for _ in range(L * H * D)])
        blob = conv.pack_kv_channel_mean_blob(conv.SIOQ_KV_MEAN_DTYPE_FP32, L, H, D, mu_k, mu_v)
        meta = conv.validate_kv_channel_mean_blob(blob)
        self.assertEqual(meta["num_layers"], L)
        self.assertEqual(meta["num_kv_heads"], H)
        self.assertEqual(meta["head_dim"], D)

        lib.sioq_kv_channel_mean_validate.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.sioq_kv_channel_mean_validate.restype = ctypes.c_bool
        self.assertTrue(lib.sioq_kv_channel_mean_validate(blob, len(blob), None))

        bad_blob = bytearray(blob)
        bad_blob[64] ^= 0x01
        self.assertFalse(lib.sioq_kv_channel_mean_validate(bytes(bad_blob), len(bad_blob), None))
        with self.assertRaises(ValueError):
            conv.validate_kv_channel_mean_blob(bytes(bad_blob))

    def test_p5_int8_g32_c12_ignore_layers_als_and_fk3q_mckp(self) -> None:
        import ctypes
        import json
        import struct
        import sioq_pack_model as pack_mod
        import sioq_sensitivity as sens_mod

        rng = random.Random(20261217)

        # 1. INT8-g32 Python vs C parity + AngelSlim #414 zero-bias check
        rows, cols = 16, 128
        w = [rng.gauss(0.0, 0.12) for _ in range(rows * cols)]
        q_bytes, sc_bytes = pack_mod.pack_int8_g32(w, rows, cols)
        self.assertEqual(len(q_bytes), rows * cols)
        self.assertEqual(len(sc_bytes), rows * (cols // 32) * 2)
        w_dec = pack_mod.dequant_int8_g32(q_bytes, sc_bytes, rows, cols)
        snr = conv.compute_snr_db(w, w_dec)
        self.assertGreater(snr, 42.0)
        # Verify gain ratio ~ 1.0 (not 7/8 = 0.875)
        dot_num = sum(a * b for a, b in zip(w, w_dec))
        dot_den = sum(a * a for a in w)
        self.assertLess(abs(dot_num / dot_den - 1.0), 0.005)

        # 2. Lossless C12 BF16 (gufo #2002): bit-exact 0-ULP + -23.4% compression
        # Build realistic LLM BF16 weights + edge cases (0, -0, subnormal, Inf, NaN)
        edge_u16 = [0x0000, 0x8000, 0x0001, 0x007F, 0x7F80, 0xFF80, 0x7FC0, 0xFFFF]
        llm_u16 = []
        for _ in range(4096):
            v = rng.gauss(0.0, 0.03)
            b = struct.unpack("<I", struct.pack("<f", v))[0] >> 16
            llm_u16.append(b)
        test_u16 = edge_u16 + llm_u16
        bf16_raw = struct.pack(f"<{len(test_u16)}H", *test_u16)
        c12_blob = pack_mod.pack_bf16_c12(bf16_raw)
        roundtrip = pack_mod.unpack_bf16_c12(c12_blob, len(test_u16))
        self.assertEqual(roundtrip, bf16_raw)  # bit-exact 0-ULP
        bpw_c12 = (len(c12_blob) * 8.0) / len(test_u16)
        self.assertLess(bpw_c12, 12.50)
        self.assertGreater(1.0 - (len(c12_blob) / len(bf16_raw)), 0.22)

        # 3. End-to-end --dense-trunk-int8-g32 + AngelSlim #418 ignore_layers + imatrix-ALS + strict even rates
        def mk_bf16_bytes(r: int, c: int) -> bytes:
            out = bytearray(2 * r * c)
            for idx in range(r * c):
                u32 = struct.unpack("<I", struct.pack("<f", rng.gauss(0.0, 0.05)))[0]
                struct.pack_into("<H", out, 2 * idx, (u32 >> 16) & 0xFFFF)
            return bytes(out)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf = td_p / "dsv41_p5_mock.safetensors"
            r_sm, c_sm = 16, 128
            conv.write_mock_safetensors(
                sf,
                {
                    "model.embed_tokens.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "lm_head.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "model.layers.0.input_layernorm.weight": ("BF16", [c_sm], mk_bf16_bytes(1, c_sm)),
                    "model.layers.0.self_attn.wq_a.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "model.layers.0.self_attn.wkv_a.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "model.layers.0.self_attn.wq_b.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "model.layers.0.self_attn.wo_b.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "model.layers.0.mlp.shared_experts.w1.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "model.layers.0.moe.gate.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "model.layers.0.dspark.eh_proj.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "model.layers.0.custom_keep.weight": ("BF16", [r_sm, c_sm], mk_bf16_bytes(r_sm, c_sm)),
                    "model.layers.0.mlp.experts.0.w1.weight": ("BF16", [128, 128], mk_bf16_bytes(128, 128)),
                    "model.layers.0.mlp.experts.1.w1.weight": ("BF16", [128, 128], mk_bf16_bytes(128, 128)),
                },
            )
            # Hostile rate_plan trying to quantize protected router and dspark.eh_proj,
            # plus an explicit CPT_FP8_150 (even rate_q4=6) expert to verify 8-cand+ALS end-to-end.
            hostile_plan = td_p / "hostile_plan.json"
            hostile_plan.write_text(json.dumps({
                "tensors": {
                    "model.layers.0.moe.gate.weight": "NVFP4",
                    "model.layers.0.dspark.eh_proj.weight": "INT8_G32",
                    "model.layers.0.custom_keep.weight": "NVFP4",
                    "model.layers.0.mlp.experts.1.w1.weight": "CPT_FP8_150",
                }
            }))

            out_dir = td_p / "out_p5"
            res = pack_mod.pack_safetensors_model_to_sioq(
                sf, out_dir,
                abi="sm12x",
                dense_tier="E2M3",
                expert_tier="NVFP4",
                trellis_scale="row-u4-g128",
                dense_trunk_int8_g32=True,
                ignore_layers=["custom_keep"],
                rate_plan_path=hostile_plan,
                imatrix_als=True,
                scale_search_cands=8,
                als_iters=3,
                strict_even_rates=True,
                verify=True,
                quiet=True,
            )
            self.assertTrue(res["verified"])
            self.assertTrue(res["dense_trunk_int8_g32"])
            self.assertTrue(res["imatrix_als"])
            by_name = {t["name"]: t["tier"] for t in res["tensors"]}
            # Dense trunk projections -> INT8_G32
            for dt in (
                "model.layers.0.self_attn.wq_a.weight",
                "model.layers.0.self_attn.wkv_a.weight",
                "model.layers.0.self_attn.wq_b.weight",
                "model.layers.0.self_attn.wo_b.weight",
                "model.layers.0.mlp.shared_experts.w1.weight",
            ):
                self.assertEqual(by_name[dt], "INT8_G32", f"{dt} should be INT8_G32")
            # AngelSlim #418 protected tensors MUST stay exact BF16
            for prot in (
                "model.embed_tokens.weight",
                "lm_head.weight",
                "model.layers.0.input_layernorm.weight",
                "model.layers.0.moe.gate.weight",
                "model.layers.0.dspark.eh_proj.weight",
                "model.layers.0.custom_keep.weight",
            ):
                self.assertEqual(by_name[prot], "BF16", f"{prot} must stay BF16")
            self.assertEqual(by_name["model.layers.0.mlp.experts.0.w1.weight"], "NVFP4")
            self.assertEqual(by_name["model.layers.0.mlp.experts.1.w1.weight"], "CPT_FP8_150")

            # Verify wire descriptors via C reader
            lib = conv.load_libsioq()
            rdr = ctypes.c_void_p()
            self.assertEqual(lib.sioq_reader_open(str(out_dir).encode(), ctypes.byref(rdr)), 0)
            try:
                p_wqa = lib.sioq_reader_find_tensor(rdr, b"model.layers.0.self_attn.wq_a.weight")
                self.assertTrue(bool(p_wqa))
                self.assertEqual(int(p_wqa.contents.tier), pack_mod.SIOQ_TIER_HI8)
                self.assertEqual(int(p_wqa.contents.scale_mode), pack_mod.SIOQ_SCALE_G32_FP16_A8)
                self.assertEqual(int(p_wqa.contents.rotation), pack_mod.SIOQ_ROT_NONE)
            finally:
                lib.sioq_reader_close(rdr)

            # Strict even-rate guardrail must reject odd rate_q4 (e.g. POP25_225 -> rate_q4=9)
            odd_plan = td_p / "odd_plan.json"
            odd_plan.write_text(json.dumps({
                "tensors": {
                    "model.layers.0.mlp.experts.0.w1.weight": "POP25_225",
                }
            }))
            with self.assertRaises(ValueError):
                pack_mod.pack_safetensors_model_to_sioq(
                    sf, td_p / "out_odd",
                    abi="sm12x",
                    dense_tier="E2M3",
                    expert_tier="NVFP4",
                    rate_plan_path=odd_plan,
                    strict_even_rates=True,
                    verify=False,
                    quiet=True,
                )

        # 4. DeepSeek-V4.1 dense trunk savings & FK3Q-v3 MixedK MCKP allocator
        sav = sens_mod.compute_dsv41_dense_trunk_savings(include_c12_bf16=True)
        sav_full = sens_mod.compute_dsv41_dense_trunk_savings(
            include_c12_bf16=True, include_i8_head=True, include_wo_b_zerocopy=True,
        )
        self.assertGreater(sav["trunk_int8_g32_saved_gib"], 6.0)
        self.assertGreater(sav["total_saved_gib"], 6.8)
        self.assertGreater(sav_full["total_saved_gib"], 8.5)
        self.assertIn("moe_gate_routers", sav["exempt_exact_bf16_tensors"])
        self.assertIn("dspark_eh_proj", sav["exempt_exact_bf16_tensors"])

        # Synthetic 40L x 16E sensitivity table for fast MCKP verification
        nL, nE = 40, 16
        layer_psi = [1.0 + 0.01 * l for l in range(nL)]
        expert_sens = [
            [1.0 + 4.0 * (e == 0) + 1.5 * (e == 1) + 0.5 * (e < 4) for e in range(nE)]
            for _ in range(nL)
        ]
        plan_even = sens_mod.solve_mixedk_p5_plan(
            layer_psi, expert_sens,
            budget_gib=105.0 * (nE / 384.0),
            allowed_rates_q4=(6, 8, 12),
            fk3q_v3=True,
            imatrix_als_sqnr=True,
            dense_trunk_savings=sav,
        )
        self.assertEqual(plan_even["schema"], "sioq_mixedk_rate_plan_v2")
        self.assertEqual(plan_even["allowed_rates_q4"], [6, 8, 12])
        summ = plan_even["summary"]
        self.assertLess(summ["weighted_dist_mixed"], summ["weighted_dist_uniform_cont"])
        self.assertGreater(summ["weighted_dist_drop_vs_uniform_pct"], 5.0)
        # Verify FK3Q-v3 concentrates more bits in L18..L36 phase transition than L4..L14
        l_early = sum(summ["layer_mean_bpw"][4:14]) / 10.0
        l_phase = summ["phase_transition_mean_bpw_L18_36"]
        self.assertGreater(l_phase, l_early)
        # Reject odd rates and unweighted 1.00 bpw
        with self.assertRaises(ValueError):
            sens_mod.solve_mixedk_p5_plan(layer_psi, expert_sens, budget_gib=5.0, allowed_rates_q4=(6, 9, 12))
        with self.assertRaises(ValueError):
            sens_mod.solve_mixedk_p5_plan(
                layer_psi, expert_sens, budget_gib=5.0, allowed_rates_q4=(4, 6, 8), allow_weighted_1bpw=False
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
