#!/usr/bin/env python3
"""
CI Spec-Sync Test: enforces 1:1 parity between `SPEC.md` and normative
`include/sioq_format.h` (as well as `tools/sioq_convert.py` and `zig/sioq_loader.zig`).

Checks:
  1. `SPEC.md` version string matches `SIOQ_VERSION_STR` in `include/sioq_format.h`.
  2. `SPEC.md` §1.2 container header flag bits == `include/sioq_format.h` == `sioq_convert.py` == `sioq_loader.zig`.
  3. `SPEC.md` §1.5 `layout_abi` table + default alignments == `include/sioq_format.h` == `sioq_loader.zig`.
  4. `SPEC.md` §2.1 `sioq_tier_t`, §2.2 `sioq_scale_mode_t`, and §2.3 `sioq_codebook_t` tables ==
     `include/sioq_format.h` == `sioq_convert.py` == `sioq_loader.zig`.
  5. Zero model-specific names or benchmark figures anywhere in `SPEC.md` or `SIOQ_HDR_FLAG_*` comments.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER_PATH = REPO_ROOT / "include" / "sioq_format.h"
SPEC_PATH = REPO_ROOT / "SPEC.md"
CONVERT_PATH = REPO_ROOT / "tools" / "sioq_convert.py"
ZIG_LOADER_PATH = REPO_ROOT / "zig" / "sioq_loader.zig"


def parse_header_flags(text: str) -> dict[int, tuple[str, str]]:
    flags: dict[int, tuple[str, str]] = {}
    pat = re.compile(
        r"^#define\s+(SIOQ_HDR_FLAG_[A-Z0-9_]+)\s+\(1u?\s*<<\s*(\d+)\)\s*(?:/\*(.*?)\*/)?",
        re.M,
    )
    for m in pat.finditer(text):
        name, bit_s, comment = m.group(1), m.group(2), (m.group(3) or "").strip()
        bit = int(bit_s)
        if bit in flags:
            raise AssertionError(f"Duplicate flag bit {bit} in sioq_format.h: {flags[bit][0]} vs {name}")
        flags[bit] = (name, comment)
    return flags


def parse_c_enum(text: str, typedef_name: str) -> dict[int, str]:
    clean = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    m = re.search(rf"typedef\s+enum\s*\{{([^{{}}]*)\}}\s*{re.escape(typedef_name)}\s*;", clean)
    if not m:
        raise AssertionError(f"Could not locate enum {typedef_name} in sioq_format.h")
    out: dict[int, str] = {}
    for em in re.finditer(r"\b(SIOQ_[A-Z0-9_]+)\s*=\s*(\d+)", m.group(1)):
        out[int(em.group(2))] = em.group(1)
    return out


def parse_zig_enum(text: str, enum_name: str) -> dict[int, str]:
    m = re.search(rf"pub\s+const\s+{re.escape(enum_name)}\s*=\s*enum\([^)]+\)\s*\{{([^{{}}]*)\}};", text)
    if not m:
        raise AssertionError(f"Could not locate Zig enum {enum_name} in sioq_loader.zig")
    out: dict[int, str] = {}
    for em in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*(\d+)\s*,", m.group(1), re.M):
        out[int(em.group(2))] = em.group(1)
    return out


def extract_markdown_section(text: str, heading_prefix: str) -> str:
    idx = text.find(heading_prefix)
    if idx < 0:
        raise AssertionError(f"Missing section {heading_prefix!r} in SPEC.md")
    rest = text[idx + len(heading_prefix) :]
    nxt = re.search(r"\n#{2,3}\s+", rest)
    return rest[: nxt.start()] if nxt else rest


def parse_spec_table_id_const(spec_text: str, heading_prefix: str, const_prefix: str) -> dict[int, str]:
    sec = extract_markdown_section(spec_text, heading_prefix)
    out: dict[int, str] = {}
    pat = re.compile(rf"^\|\s*`(\d+)`\s*\|\s*`({re.escape(const_prefix)}[A-Z0-9_]+)`\s*\|", re.M)
    for m in pat.finditer(sec):
        val = int(m.group(1))
        if val in out:
            raise AssertionError(f"Duplicate ID {val} in SPEC.md {heading_prefix}")
        out[val] = m.group(2)
    return out


def parse_spec_abis(spec_text: str) -> dict[int, tuple[str, int]]:
    sec = extract_markdown_section(spec_text, "### 1.5 Silicon ISA Tile Layout ABIs")
    abis: dict[int, tuple[str, int]] = {}
    pat = re.compile(r"^\|\s*`(\d+)`\s*\|\s*`(SIOQ_ABI_[A-Z0-9_]+)`\s*\|\s*`(\d+)`\s*\|", re.M)
    for m in pat.finditer(sec):
        abis[int(m.group(1))] = (m.group(2), int(m.group(3)))
    return abis


class TestSpecSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hdr_text = HEADER_PATH.read_text(encoding="utf-8")
        cls.spec_text = SPEC_PATH.read_text(encoding="utf-8")
        cls.conv_text = CONVERT_PATH.read_text(encoding="utf-8")
        cls.zig_text = ZIG_LOADER_PATH.read_text(encoding="utf-8")

    def test_version_matches_header(self) -> None:
        m_hdr = re.search(r'^#define\s+SIOQ_VERSION_STR\s+"([^"]+)"', self.hdr_text, re.M)
        self.assertIsNotNone(m_hdr, "Missing SIOQ_VERSION_STR in sioq_format.h")
        m_spec = re.search(r"^\*\*Version:\*\*\s*`([^`]+)`", self.spec_text, re.M)
        self.assertIsNotNone(m_spec, "Missing **Version:** header in SPEC.md")
        self.assertEqual(m_spec.group(1), m_hdr.group(1), "SPEC.md Version != SIOQ_VERSION_STR")

    def test_header_and_spec_flags_exact_match(self) -> None:
        hdr_flags = parse_header_flags(self.hdr_text)
        spec_flags = parse_spec_table_id_const(
            self.spec_text, "### 1.2 Container Header Flags", "SIOQ_HDR_FLAG_"
        )

        expected_flag_bits = set(range(26)) - {4, 10, 17, 18}
        self.assertEqual(
            set(hdr_flags.keys()),
            expected_flag_bits,
            "Header flags must match active v0.9 bits (0..25 excluding unassigned 4, 10, 17, 18)",
        )
        self.assertEqual(
            {b: v[0] for b, v in hdr_flags.items()},
            spec_flags,
            "SPEC.md §1.2 flags do not match normative include/sioq_format.h!",
        )

    def test_spec_is_strictly_model_agnostic(self) -> None:
        # Ensure zero model-specific names or benchmark receipts leak into SPEC.md or header flag comments
        forbidden_spec_re = re.compile(
            r"\b(?:DeepSeek|Qwen\d|Flint|GLM-\d|Inkling|Ergo|DSpark|DFlash|TOPS|tok/s|"
            r"703|355|1\.29|6\.44|3\.22|0\.687|7\.9×|129,280|1,342,152|154\.6|210\.1|291\.8)\b"
        )
        m = forbidden_spec_re.search(self.spec_text)
        self.assertIsNone(
            m,
            f"Model-specific name or benchmark figure leaked into SPEC.md: {m.group(0) if m else ''!r}",
        )

        hdr_flags = parse_header_flags(self.hdr_text)
        forbidden_flag_re = re.compile(r"\b(?:MiB|GiB|703|355|1\.29|6\.44|3\.22|0\.687|7\.9×|DSpark)\b")
        for bit, (name, comment) in hdr_flags.items():
            self.assertIsNone(
                forbidden_flag_re.search(comment),
                f"Model-specific figure leaked into sioq_format.h flag bit {bit} ({name}): {comment!r}",
            )

    def test_layout_abi_table_matches_header_and_zig(self) -> None:
        hdr_abis = parse_c_enum(self.hdr_text, "sioq_layout_abi_t")
        spec_abis = parse_spec_abis(self.spec_text)
        zig_abis = parse_zig_enum(self.zig_text, "LayoutAbi")

        expected_ids = set(range(14)) | {16}
        self.assertEqual(set(hdr_abis.keys()), expected_ids, "Expected layout_abi 0..13 and 16 in header")
        self.assertEqual(
            hdr_abis,
            {k: v[0] for k, v in spec_abis.items()},
            "SPEC.md §1.5 layout_abi table does not match include/sioq_format.h",
        )
        self.assertEqual(
            {k: v.removeprefix("SIOQ_ABI_").lower() for k, v in hdr_abis.items()},
            zig_abis,
            "zig/sioq_loader.zig LayoutAbi enum does not match include/sioq_format.h",
        )
        for abi_id, (_, align) in spec_abis.items():
            want = 16384 if abi_id in (0, 1, 2) else 4096
            self.assertEqual(align, want, f"ABI {abi_id} default alignment mismatch")

    def test_registries_exact_match_across_header_spec_python_and_zig(self) -> None:
        hdr_tiers = parse_c_enum(self.hdr_text, "sioq_tier_t")
        hdr_scales = parse_c_enum(self.hdr_text, "sioq_scale_mode_t")
        hdr_cbs = parse_c_enum(self.hdr_text, "sioq_codebook_t")

        self.assertEqual(set(hdr_tiers.keys()), set(range(26)))
        self.assertEqual(set(hdr_scales.keys()), set(range(18)))
        self.assertEqual(set(hdr_cbs.keys()), {0, 1, 2, 8})
        hdr_acts = parse_c_enum(self.hdr_text, "sioq_act_mode_t")
        self.assertEqual(set(hdr_acts.keys()), set(range(4)))
        hdr_aux_sub = parse_c_enum(self.hdr_text, "sioq_aux_subtype_t")
        self.assertEqual(set(hdr_aux_sub.keys()), set(range(5)))
        hdr_ple_enc = parse_c_enum(self.hdr_text, "sioq_ple_enc_t")
        self.assertEqual(set(hdr_ple_enc.keys()), set(range(4)))

        zig_acts = parse_zig_enum(self.zig_text, "ActMode")
        self.assertEqual(
            {k: v.removeprefix("SIOQ_ACT_").lower() for k, v in hdr_acts.items()},
            zig_acts,
            "zig/sioq_loader.zig ActMode enum != sioq_format.h",
        )
        zig_aux_sub = parse_zig_enum(self.zig_text, "AuxSubtype")
        self.assertEqual(
            {k: v.removeprefix("SIOQ_AUX_SUBTYPE_").lower() for k, v in hdr_aux_sub.items()},
            zig_aux_sub,
            "zig/sioq_loader.zig AuxSubtype enum != sioq_format.h",
        )
        zig_ple_enc = parse_zig_enum(self.zig_text, "PleEncoding")
        self.assertEqual(
            {k: v.removeprefix("SIOQ_PLE_ENC_").lower() for k, v in hdr_ple_enc.items()},
            zig_ple_enc,
            "zig/sioq_loader.zig PleEncoding enum != sioq_format.h",
        )
        for aid, aname in hdr_acts.items():
            self.assertRegex(
                self.conv_text,
                re.compile(rf"^{re.escape(aname)}\s*=\s*{aid}\b", re.M),
                f"tools/sioq_convert.py missing or mismatched act_mode {aname} = {aid}",
            )
        for sid, sname in hdr_aux_sub.items():
            self.assertRegex(
                self.conv_text,
                re.compile(rf"^{re.escape(sname)}\s*=\s*{sid}\b", re.M),
                f"tools/sioq_convert.py missing or mismatched aux_subtype {sname} = {sid}",
            )
        for pid, pname in hdr_ple_enc.items():
            self.assertRegex(
                self.conv_text,
                re.compile(rf"^{re.escape(pname)}\s*=\s*{pid}\b", re.M),
                f"tools/sioq_convert.py missing or mismatched ple_enc {pname} = {pid}",
            )
        # Tensor flags parity across header, Python, and Zig
        for m in re.finditer(r"^#define\s+(SIOQ_TFLAG_[A-Z0-9_]+)\s+\(1u?\s*<<\s*(\d+)\)", self.hdr_text, re.M):
            tname, tbit = m.group(1), int(m.group(2))
            self.assertRegex(
                self.conv_text,
                re.compile(rf"^{re.escape(tname)}\s*=\s*1\s*<<\s*{tbit}\b", re.M),
                f"tools/sioq_convert.py missing or mismatched {tname} = 1 << {tbit}",
            )
            zig_tname = tname.removeprefix("SIOQ_TFLAG_")
            self.assertRegex(
                self.zig_text,
                re.compile(rf"pub const {re.escape(zig_tname)}: u8 = 1 << {tbit};", re.M),
                f"zig/sioq_loader.zig missing or mismatched TensorFlags.{zig_tname} = 1 << {tbit}",
            )
        # Verify v0.9.7 structs/constants documented in SPEC.md
        self.assertIn("sioq_slab_desc_t", self.spec_text)
        self.assertIn("SIOQ_PLE_ENC_I8_ROW", self.spec_text)
        self.assertIn("SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN", self.spec_text)
        self.assertIn("sioq_kv_channel_mean_header_t", self.spec_text)

        # 1. SPEC.md §2.1 / §2.2 / §2.3 exact 1:1 registry parity
        spec_tiers = parse_spec_table_id_const(self.spec_text, "### 2.1 Tensor Tier Registry", "SIOQ_TIER_")
        spec_scales = parse_spec_table_id_const(self.spec_text, "### 2.2 Scale Mode Registry", "SIOQ_SCALE_")
        spec_cbs = parse_spec_table_id_const(self.spec_text, "### 2.3 Codebook Registry", "SIOQ_CB_")

        self.assertEqual(hdr_tiers, spec_tiers, "SPEC.md §2.1 Tier Registry != sioq_format.h")
        self.assertEqual(hdr_scales, spec_scales, "SPEC.md §2.2 Scale Mode Registry != sioq_format.h")
        self.assertEqual(hdr_cbs, spec_cbs, "SPEC.md §2.3 Codebook Registry != sioq_format.h")

        # 2. Zig enum exact 1:1 parity
        zig_tiers = parse_zig_enum(self.zig_text, "Tier")
        zig_scales = parse_zig_enum(self.zig_text, "ScaleMode")
        zig_cbs = parse_zig_enum(self.zig_text, "Codebook")

        self.assertEqual(
            {k: v.removeprefix("SIOQ_TIER_").lower() for k, v in hdr_tiers.items()},
            zig_tiers,
            "zig/sioq_loader.zig Tier enum != sioq_format.h",
        )
        self.assertEqual(
            {k: v.removeprefix("SIOQ_SCALE_").lower() for k, v in hdr_scales.items()},
            zig_scales,
            "zig/sioq_loader.zig ScaleMode enum != sioq_format.h",
        )
        self.assertEqual(
            {k: v.removeprefix("SIOQ_CB_").lower() for k, v in hdr_cbs.items()},
            zig_cbs,
            "zig/sioq_loader.zig Codebook enum != sioq_format.h",
        )

        # 3. Python sioq_convert.py + Zig HdrFlags exact parity
        hdr_flags = parse_header_flags(self.hdr_text)
        for bit, (name, _) in hdr_flags.items():
            self.assertRegex(
                self.conv_text,
                re.compile(rf"^{re.escape(name)}\s*=\s*1\s*<<\s*{bit}\b", re.M),
                f"tools/sioq_convert.py missing or mismatched {name} = 1 << {bit}",
            )
            zig_name = name.removeprefix("SIOQ_HDR_FLAG_")
            self.assertRegex(
                self.zig_text,
                re.compile(rf"pub const {re.escape(zig_name)}: u32 = 1 << {bit};", re.M),
                f"zig/sioq_loader.zig missing or mismatched {zig_name} = 1 << {bit}",
            )

        for mapping, label in (
            (hdr_tiers, "tier"),
            (hdr_scales, "scale_mode"),
            (hdr_cbs, "codebook"),
        ):
            for cid, cname in mapping.items():
                self.assertRegex(
                    self.conv_text,
                    re.compile(rf"^{re.escape(cname)}\s*=\s*{cid}\b", re.M),
                    f"tools/sioq_convert.py missing or mismatched {label} {cname} = {cid}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
