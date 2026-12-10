from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path


def exported_symbols(library: Path, tool: Path) -> set[str]:
    if sys.platform == "win32":
        command = [str(tool), "/nologo", "/exports", str(library)]
        pattern = re.compile(
            r"^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(lw_[A-Za-z0-9_]+)\s*$"
        )
    elif sys.platform == "darwin":
        command = [str(tool), "-gU", str(library)]
        pattern = re.compile(r"\b_?(lw_[A-Za-z0-9_]+)$")
    else:
        command = [str(tool), "-D", "--defined-only", str(library)]
        pattern = re.compile(r"\b(lw_[A-Za-z0-9_]+)(?:@@?[^ ]+)?$")
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stdout + completed.stderr)
    return {
        match.group(1)
        for line in completed.stdout.splitlines()
        if (match := pattern.search(line)) is not None
    }


class AbiV1CandidateTest(unittest.TestCase):
    def test_manifest_matches_candidate_scope(self) -> None:
        manifest = json.loads(ARGUMENTS.manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest["abi_name"], "lw.PPOCR.C")
        self.assertEqual(manifest["abi_version"], 1)
        self.assertEqual(manifest["status"], "frozen")
        self.assertEqual(manifest["stable_symbols"], "abi/exports-v1-candidate.txt")
        self.assertEqual(manifest["layout_manifest"], "abi/c-abi-v1-layout.json")
        self.assertIn("lw_model_*", manifest["experimental_scope"])
        self.assertIn("lw_session_*", manifest["experimental_scope"])
        self.assertIn("lw_tensor_desc_init", manifest["experimental_scope"])

    def test_candidate_symbols_are_declared_and_exported(self) -> None:
        symbols = {
            line.strip()
            for line in ARGUMENTS.allowlist.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        header = ARGUMENTS.header.read_text(encoding="utf-8")
        actual = exported_symbols(ARGUMENTS.library, ARGUMENTS.tool)
        for symbol in sorted(symbols):
            self.assertRegex(header, rf"\b{re.escape(symbol)}\s*\(", symbol)
        self.assertTrue(symbols <= actual, sorted(symbols - actual))

    def test_no_unscoped_public_symbols_are_exported(self) -> None:
        symbols = {
            line.strip()
            for line in ARGUMENTS.allowlist.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        actual = exported_symbols(ARGUMENTS.library, ARGUMENTS.tool)
        allowed_experimental = {
            symbol
            for symbol in actual
            if symbol.startswith("lw_model_")
            or symbol.startswith("lw_session_")
            or symbol == "lw_tensor_desc_init"
            or symbol in {
                "lw_document_unwarper_create",
                "lw_document_unwarper_free",
                "lw_document_layout_create",
                "lw_document_layout_free",
                "lw_document_layout_run_f32",
                "lw_document_layout_run_bgr_u8",
                "lw_document_layout_mask_polygon",
                "lw_document_layout_v4_create",
                "lw_document_layout_v4_run_f32",
                "lw_document_layout_v4_run_bgr_u8",
                "lw_document_layout_v4_regions",
                "lw_document_layout_v4_rectify_bgr_u8",
                "lw_ocr_create_with_character_filter",
                "lw_recognizer_create_with_character_filter",
                "lw_table_structure_create",
                "lw_table_structure_create_onnx",
                "lw_ocr_run_bgr_u8_with_options",
                "lw_recognizer_recognize_bgr_u8_with_options",
                "lw_document_layout_v4_plan_correction",
                "lw_document_layout_v4_analyze_bgr_u8",
                "lw_ctc_estimate_character_box",
                "lw_table_structure_free",
                "lw_table_structure_run_f32",
                "lw_table_structure_run_bgr_u8",
                "lw_table_structure_format_html",
                "lw_table_structure_format_html_with_text",
                "lw_table_structure_match_lines",
                "lw_document_unwarper_run_bgr_u8",
                "lw_document_orientation_create",
                "lw_document_orientation_free",
                "lw_document_orientation_classify_bgr_u8",
                "lw_table_classifier_create",
                "lw_seal_rectify_bgr_u8",
                "lw_seal_rectify_rectangle_bgr_u8",
                "lw_seal_detector_create",
                "lw_seal_detector_detect_bgr_u8",
                "lw_table_classifier_classify_bgr_u8",
            }
        }
        unexpected = sorted(actual - symbols - allowed_experimental)
        self.assertEqual(unexpected, [])

    def test_low_level_api_is_not_in_candidate_scope(self) -> None:
        symbols = {
            line.strip()
            for line in ARGUMENTS.allowlist.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        experimental = sorted(
            symbol
            for symbol in symbols
            if symbol.startswith("lw_model_") or symbol.startswith("lw_session_")
        )
        self.assertEqual(experimental, [])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--allowlist", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--tool", type=Path, required=True)
    return parser.parse_args()


ARGUMENTS = parse_args()

if __name__ == "__main__":
    unittest.main(argv=[__file__], verbosity=2)
