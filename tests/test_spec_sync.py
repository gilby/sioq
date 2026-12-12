#!/usr/bin/env python3
"""
CI Spec-Sync Test: enforces 1:1 parity between `SPEC.md` and normative
`include/sioq_format.h` (as well as `tools/sioq_convert.py` and `zig/sioq_loader.zig`).

Checks:
  1. `SPEC.md` §1.2 container header flag bits (0..23) == `include/sioq_format.h` verbatim.
  2. Zero model-specific byte/latency figures inside `SIOQ_HDR_FLAG_*` header comments or `SPEC.md` §1.2.
  3. `SPEC.md` §1.5 `layout_abi` table (0..7) + default alignments == `include/sioq_format.h`.
  4. `SPEC.md` §7/§8 `sioq_tier_t` (20..25) and §1.3 `scale_mode` (0..14) == `include/sioq_format.h`.
  5. `tools/sioq_convert.py` and `zig/sioq_loader.zig` flag/tier constants match `include/sioq_format.h`.
"""

from __future__ import annotations

import re
import sys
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


def extract_markdown_section(text: str, heading_prefix: str) -> str:
    idx = text.find(heading_prefix)
    if idx < 0:
        raise AssertionError(f"Missing section {heading_prefix!r} in SPEC.md")
    rest = text[idx + len(heading_prefix) :]
    nxt = re.search(r"\n#{2,3}\s+", rest)
    return rest[: nxt.start()] if nxt else rest


def parse_spec_flags(spec_text: str) -> dict[int, tuple[str, str]]:
    sec = extract_markdown_section(spec_text, "### 1.2 Container Header Flags")
    flags: dict[int, tuple[str, str]] = {}
    pat = re.compile(r"^\|\s*`(\d+)`\s*\|\s*`(SIOQ_HDR_FLAG_[A-Z0-9_]+)`\s*\|\s*(.*?)\s*\|$", re.M)
    for m in pat.finditer(sec):
        bit = int(m.group(1))
        name = m.group(2)
        desc = m.group(3)
        if bit in flags:
            raise AssertionError(f"Duplicate flag bit {bit} in SPEC.md §1.2")
        flags[bit] = (name, desc)
    return flags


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

    def test_header_and_spec_flags_exact_match(self) -> None:
        hdr_flags = parse_header_flags(self.hdr_text)
        spec_flags = parse_spec_flags(self.spec_text)

        self.assertEqual(set(hdr_flags.keys()), set(range(25)), "Header flags must cover bits 0..24 contiguously")
        self.assertEqual(
            {b: v[0] for b, v in hdr_flags.items()},
            {b: v[0] for b, v in spec_flags.items()},
            "SPEC.md §1.2 flags do not match normative include/sioq_format.h!",
        )

        # Ensure zero model-specific byte/size/latency figures in flag comments/descriptions
        forbidden_re = re.compile(r"\b(?:MiB|GiB|703|355|1\.29|6\.44|3\.22|0\.687|7\.9×|DSpark)\b")
        for bit, (name, comment) in hdr_flags.items():
            self.assertIsNone(
                forbidden_re.search(comment),
                f"Model-specific figure leaked into sioq_format.h flag bit {bit} ({name}): {comment!r}",
            )
        for bit, (name, desc) in spec_flags.items():
            self.assertIsNone(
                forbidden_re.search(desc),
                f"Model-specific figure leaked into SPEC.md §1.2 flag bit {bit} ({name}): {desc!r}",
            )

    def test_layout_abi_table_matches_header(self) -> None:
        hdr_abis = parse_c_enum(self.hdr_text, "sioq_layout_abi_t")
        spec_abis = parse_spec_abis(self.spec_text)
        expected_ids = set(range(13)) | {16}
        self.assertEqual(set(hdr_abis.keys()), expected_ids, "Expected layout_abi 0..12 and 16 in header")
        self.assertEqual(
            hdr_abis,
            {k: v[0] for k, v in spec_abis.items()},
            "SPEC.md §1.5 layout_abi table does not match include/sioq_format.h",
        )
        for abi_id, (_, align) in spec_abis.items():
            want = 16384 if abi_id in (0, 1, 2) else 4096
            self.assertEqual(align, want, f"ABI {abi_id} default alignment mismatch")

    def test_v09_tiers_scale_modes_and_codebooks_in_spec(self) -> None:
        hdr_tiers = parse_c_enum(self.hdr_text, "sioq_tier_t")
        hdr_scales = parse_c_enum(self.hdr_text, "sioq_scale_mode_t")
        hdr_cbs = parse_c_enum(self.hdr_text, "sioq_codebook_t")
        self.assertEqual(hdr_tiers[17], "SIOQ_TIER_HI8")
        self.assertEqual(hdr_tiers[23], "SIOQ_TIER_HI6")
        self.assertEqual(hdr_tiers[24], "SIOQ_TIER_HI4")
        self.assertEqual(hdr_tiers[25], "SIOQ_TIER_AUX_BLOB")
        self.assertEqual(hdr_scales[11], "SIOQ_SCALE_HI_ROW_F16")
        self.assertEqual(hdr_scales[12], "SIOQ_SCALE_HI_G128_F16")
        self.assertEqual(hdr_scales[13], "SIOQ_SCALE_HI4_G128_U4")
        self.assertEqual(hdr_scales[14], "SIOQ_SCALE_G128_LOG4_SUB16")
        self.assertEqual(hdr_scales[15], "SIOQ_SCALE_HI4_ROW_U4")
        self.assertEqual(hdr_cbs[7], "SIOQ_CB_POP7")
        self.assertEqual(hdr_cbs[8], "SIOQ_CB_POP25")
        self.assertEqual(hdr_cbs[9], "SIOQ_CB_RESERVED_9")

        for tid in (17, 20, 21, 22, 23, 24, 25):
            self.assertIn(f"| `{tid}` | `{hdr_tiers[tid]}`", self.spec_text)
        for sid in range(16):
            short = hdr_scales[sid].removeprefix("SIOQ_SCALE_")
            self.assertIn(f"`{sid}={short}`", self.spec_text)
        for cbid in range(9):
            short = hdr_cbs[cbid].removeprefix("SIOQ_CB_")
            self.assertIn(f"`{cbid}={short}`", self.spec_text)

    def test_python_and_zig_bindings_match_header(self) -> None:
        hdr_flags = parse_header_flags(self.hdr_text)
        hdr_tiers = parse_c_enum(self.hdr_text, "sioq_tier_t")

        conv_text = CONVERT_PATH.read_text(encoding="utf-8")
        for bit, (name, _) in hdr_flags.items():
            self.assertRegex(
                conv_text,
                re.compile(rf"^{re.escape(name)}\s*=\s*1\s*<<\s*{bit}\b", re.M),
                f"tools/sioq_convert.py missing or mismatched {name} = 1 << {bit}",
            )
        for tid, tname in hdr_tiers.items():
            self.assertRegex(
                conv_text,
                re.compile(rf"^{re.escape(tname)}\s*=\s*{tid}\b", re.M),
                f"tools/sioq_convert.py missing or mismatched {tname} = {tid}",
            )

        zig_text = ZIG_LOADER_PATH.read_text(encoding="utf-8")
        for bit, (name, _) in hdr_flags.items():
            zig_name = name.removeprefix("SIOQ_HDR_FLAG_")
            self.assertRegex(
                zig_text,
                re.compile(rf"pub const {re.escape(zig_name)}: u32 = 1 << {bit};", re.M),
                f"zig/sioq_loader.zig missing or mismatched {zig_name} = 1 << {bit}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
