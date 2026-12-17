#!/usr/bin/env python3
"""Unit tests for sioq/tools/eval_dynamoe_topic_kl.py (DynaMoE v2.2 Phase 0.4)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_dynamoe_topic_kl as harness  # noqa: E402


class TestEvalDynamoeTopicKL(unittest.TestCase):
    def test_builtin_corpus_balanced_and_disjoint(self) -> None:
        full = harness.build_builtin_corpus(seqs_per_domain=16, target_tokens=1024)
        self.assertEqual(len(full), 64)
        for dom in harness.DOMAINS_4:
            dom_seqs = [s for s in full if s.domain == dom]
            self.assertEqual(len(dom_seqs), 16)
            # Every sequence in a domain must be unique and roughly 1K tokens (~4K chars)
            self.assertEqual(len({s.sha256 for s in dom_seqs}), 16)
            for s in dom_seqs:
                self.assertGreater(len(s.text), 2500)

        # Warmup prompts must be completely disjoint from eval sequences
        warmups = []
        for dom in harness.DOMAINS_4:
            warmups.extend(harness.build_warmup_prompts(dom, 12))
        ov = harness.check_calib_overlap(full, warmups, fail_on_overlap=True)
        self.assertEqual(ov["calib_doc_overlap_count"], 0)

        # Overlap guard must reject leaked sequences
        with self.assertRaises(ValueError):
            harness.check_calib_overlap(full, [full[0].text], fail_on_overlap=True)

    def test_kl_top1_top10_and_confident_flips_math(self) -> None:
        # Exact identity -> KL == 0.0, Top-1 == True, Top-10 == True
        p_ref = {f"t{i}": math.log(p) for i, p in enumerate([0.70, 0.15, 0.05, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01])}
        kl0, t1, t10, conf, flip = harness.compute_position_kl_and_hits(p_ref, dict(p_ref))
        self.assertAlmostEqual(kl0, 0.0, places=12)
        self.assertTrue(t1)
        self.assertTrue(t10)
        self.assertFalse(conf)
        self.assertFalse(flip)

        # Analytical 2-token distribution: P=(0.95, 0.05), Q=(0.20, 0.80)
        # Teacher argmax is t0 (p=0.95 >= 0.90 -> confident), candidate argmax is t1 -> confident flip!
        # Still inside candidate Top-10!
        ref2 = {"t0": math.log(0.95), "t1": math.log(0.05)}
        cand2 = {"t1": math.log(0.80), "t0": math.log(0.20)}
        expected_kl = 0.95 * math.log(0.95 / 0.20) + 0.05 * math.log(0.05 / 0.80)
        kl2, t1, t10, conf, flip = harness.compute_position_kl_and_hits(ref2, cand2)
        self.assertAlmostEqual(kl2, expected_kl, places=6)
        self.assertFalse(t1)
        self.assertTrue(t10)
        self.assertTrue(conf)
        self.assertTrue(flip)

        # Teacher argmax NOT in candidate's top-10 -> Top-1 == False, Top-10 == False
        cand12 = {f"x{k}": math.log(0.08 - 0.002 * k) for k in range(12)}
        cand12["t0"] = -12.0  # rank 13 -> outside top-10
        kl3, t1, t10, conf, flip = harness.compute_position_kl_and_hits(ref2, cand12)
        self.assertGreater(kl3, 2.0)
        self.assertFalse(t1)
        self.assertFalse(t10)
        self.assertTrue(conf)
        self.assertTrue(flip)

    def test_teacher_cache_save_load_and_sha_guard(self) -> None:
        seqs = harness.build_builtin_corpus(seqs_per_domain=2, target_tokens=128)
        sample_dist = {"the": math.log(0.6), "a": math.log(0.4)}
        records = [
            harness.SequenceLogprobs(
                seq_id=s.seq_id,
                domain=s.domain,
                prompt_sha256=s.sha256,
                tokens=["<s>", "the", "a"],
                top_logprobs=[None, sample_dist, sample_dist],
            )
            for s in seqs
        ]

        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "teacher_cache.jsonl"
            harness.save_teacher_cache(
                cache_path,
                records,
                meta={"teacher_model": "L0-nax", "top_k": 20},
            )
            loaded, meta = harness.load_teacher_cache(cache_path, expected_seqs=seqs)
            self.assertEqual(meta["teacher_model"], "L0-nax")
            self.assertEqual(len(loaded), len(seqs))
            self.assertIsNone(loaded[seqs[0].seq_id].top_logprobs[0])
            self.assertAlmostEqual(loaded[seqs[0].seq_id].top_logprobs[1]["the"], math.log(0.6), places=10)

            # Mutating sequence text must trigger prompt_sha256 mismatch error
            mutated = list(seqs)
            mutated[0] = harness.EvalSequence(seq_id=seqs[0].seq_id, domain=seqs[0].domain, text="tampered prompt text")
            with self.assertRaises(ValueError):
                harness.load_teacher_cache(cache_path, expected_seqs=mutated)

    def test_parse_openai_echo_and_prompt_logprobs_and_metrics(self) -> None:
        seq = harness.EvalSequence(seq_id="math_00", domain="math", text="x + y = z")
        echo_resp = {
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            "choices": [
                {
                    "text": "x + y = z!",
                    "logprobs": {
                        "tokens": ["x", " +", " y", "!"],
                        "token_logprobs": [None, -0.2, -0.5, -0.1],
                        "top_logprobs": [
                            None,
                            {" +": -0.2, " -": -1.7},
                            {" y": -0.5, " z": -0.9},
                            {"!": -0.1, ".": -2.3},
                        ],
                    },
                }
            ],
        }
        parsed = harness.parse_completions_logprobs_response(echo_resp, seq, use_prompt_logprobs=False)
        # Trailing generated token ("!") must be trimmed using usage.prompt_tokens=3
        self.assertEqual(len(parsed.top_logprobs), 3)
        self.assertIsNone(parsed.top_logprobs[0])
        self.assertAlmostEqual(parsed.top_logprobs[1][" +"], -0.2)

        vllm_resp = {
            "choices": [
                {
                    "prompt_logprobs": [
                        None,
                        {"42": {"logprob": -0.15, "rank": 1, "decoded_token": " +"}},
                    ]
                }
            ]
        }
        parsed_v = harness.parse_completions_logprobs_response(vllm_resp, seq, use_prompt_logprobs=True)
        self.assertEqual(len(parsed_v.top_logprobs), 2)
        self.assertAlmostEqual(parsed_v.top_logprobs[1]["42"], -0.15)

        # Prometheus /metrics hot-route % delta scraper
        m_before = (
            "# TYPE tensorfold:dynamoe_hot_routed_total counter\n"
            "tensorfold:dynamoe_hot_routed_total 1000\n"
            "tensorfold:dynamoe_total_routed_total 2000\n"
        )
        m_after = (
            "tensorfold:dynamoe_hot_routed_total 1750\n"
            "tensorfold:dynamoe_total_routed_total 3000\n"
        )
        s0 = harness.parse_prometheus_hot_route(m_before)
        s1 = harness.parse_prometheus_hot_route(m_after)
        self.assertEqual(harness.compute_hot_route_pct(s0, s1), 75.0)

    def test_evaluate_state_and_markdown_table(self) -> None:
        seqs = harness.build_builtin_corpus(seqs_per_domain=2, target_tokens=128)
        ref_map = {}
        cand_map = {}
        for s in seqs:
            r_d = {"a": math.log(0.92), "b": math.log(0.08)}
            # Introduce extra error on math domain so Math KLD stands out clearly
            c_d = {"b": math.log(0.60), "a": math.log(0.40)} if s.domain == "math" else dict(r_d)
            ref_map[s.seq_id] = harness.SequenceLogprobs(s.seq_id, s.domain, s.sha256, ["<s>", "a"], [None, r_d])
            cand_map[s.seq_id] = harness.SequenceLogprobs(s.seq_id, s.domain, s.sha256, ["<s>", "a"], [None, c_d])

        st = harness.evaluate_state_from_maps(seqs, ref_map, cand_map, hot_route_pct=64.5)
        self.assertEqual(st["positions"], len(seqs))
        self.assertGreater(st["math_kl"], 0.5)
        self.assertAlmostEqual(st["per_domain"]["code"]["mean_kl"], 0.0, places=10)
        self.assertAlmostEqual(st["top1_pct"], 75.0, places=3)
        self.assertAlmostEqual(st["top10_pct"], 100.0, places=3)
        self.assertEqual(st["hot_route_pct"], 64.5)

        md = harness.format_markdown_report(
            {
                "teacher_model": "L0-nax",
                "candidate_model": "DynaMoE-2.1bpw",
                "total_sequences": len(seqs),
                "seqs_per_domain": 2,
                "top_k": 20,
                "calib_doc_overlap_count": 0,
                "states": {"fresh": st},
            }
        )
        self.assertIn("**Math KLD**", md)
        self.assertIn("64.5%", md)
        self.assertIn("100.00%", md)

    def test_cli_dry_run_quick_and_full(self) -> None:
        script = TOOLS_DIR / "eval_dynamoe_topic_kl.py"
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "dry.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--quick",
                    "--states",
                    "fresh,switched,same_topic",
                    "--dry-run",
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
            self.assertTrue(data["dry_run"])
            self.assertEqual(data["total_sequences"], 16)
            self.assertEqual(data["seqs_per_domain"], 4)
            self.assertEqual(data["warmup_requests"], 3)
            self.assertEqual(data["states"], ["fresh", "switched", "same_topic"])
            self.assertEqual(data["calib_doc_overlap_count"], 0)
            self.assertTrue(out_json.is_file())


if __name__ == "__main__":
    unittest.main()
