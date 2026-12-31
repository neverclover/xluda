"""CPU-only contract tests for the static CC audit."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "cc_bypass_audit.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_cc_bypass_audit", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

PROCESS = "process_name_cc_override"
LITERAL = "hardcoded_cc_literal"
PROFILE = "cc_profile_env"
OVERRIDE = "compute_cap_override_env"


class CcBypassAuditTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "EXT08_CC_BYPASS_AUDIT"
        scratch.mkdir(parents=True, exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))

    def source(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def sample(self):
        header = (
            '  if (is_blender_exe) return 87;  \n'
            'if (name.startswith("blender")) return (8, 7);\n'
            'std::string prof = env("CUDA_A770_CC_PROFILE");\n'
        )
        self.source("inc/cap.h", header)
        self.source("runtime/hook.py", (
            'if name.startswith("llama-"): return (6, 1)\n'
            'os.environ.get("CUDA_A770_COMPUTE_CAP")\n'
            'target = "sm_86"\n'
        ))
        self.source("notes.ps1", "  # CUDA_A770_CC_PROFILE = auto   \n  // (6, 1) llama\n")
        for skip in ("build", "__pycache__", ".git", ".venv", "tests"):
            self.source(f"sub/{skip}/inc/cap.h", header)

    def audit(self, **kwargs):
        return mod.audit_paths([self.root], root_dir=self.root, **kwargs)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", SCRIPT, *args],
            capture_output=True, text=True, timeout=30, cwd=self.root,
        )

    def test_code_counts_and_comment_details(self):
        self.sample()
        result = self.audit()
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["files_scanned"], 3)
        self.assertEqual(result["summary"], {PROCESS: 3, LITERAL: 3, PROFILE: 1, OVERRIDE: 1})
        self.assertEqual(result["by_file"], {"inc/cap.h": 5, "runtime/hook.py": 3})
        self.assertEqual(result["comment_hits_count"], 2)
        comments = [f for f in result["findings"] if f["in_comment"]]
        self.assertEqual(comments, [
            {"file": "notes.ps1", "line": 1, "category": PROFILE, "in_comment": True,
             "text": "# CUDA_A770_CC_PROFILE = auto"},
            {"file": "notes.ps1", "line": 2, "category": LITERAL, "in_comment": True,
             "text": "// (6, 1) llama"},
        ])
        self.assertEqual(result["findings"][0], {
            "file": "inc/cap.h", "line": 1, "category": LITERAL, "in_comment": False,
            "text": "if (is_blender_exe) return 87;",
        })
        self.assertEqual(len(result["findings"]), 10)

    def test_debt_summary_and_site_membership(self):
        self.sample()
        self.source("z.bat", "CUDA_A770_DISABLE_PROCESS_CC_PROFILE=1\n")
        self.source("a.txt", "CUDA_A770_CC_PROFILE=auto\nCUDA_A770_CC_PROFILE=unified\n")
        result = self.audit()
        debt = mod.summarize_debt(result)
        self.assertEqual(debt["by_category"], result["summary"])
        self.assertEqual(debt["total_code_findings"], 11)
        self.assertEqual(debt["hardcoded_sm_profiles"], ["6.1", "8.7"])
        self.assertNotIn("8.6", debt["hardcoded_sm_profiles"])
        self.assertEqual(debt["cc_profile_sites"], ["a.txt", "inc/cap.h", "notes.ps1"])
        self.assertEqual(debt["top_files"], [
            {"file": "inc/cap.h", "code_findings": 5},
            {"file": "runtime/hook.py", "code_findings": 3},
            {"file": "a.txt", "code_findings": 2},
            {"file": "z.bat", "code_findings": 1},
        ])

    def test_top_ten_breaks_ties_by_path(self):
        for i in reversed(range(12)):
            self.source(f"file{i:02}.txt", "sm_61")
        top = mod.summarize_debt(self.audit())["top_files"]
        self.assertEqual(len(top), 10)
        self.assertEqual([row["file"] for row in top], [f"file{i:02}.txt" for i in range(10)])

    def test_test_tree_and_exclusions_apply_to_explicit_files_too(self):
        self.sample()
        path = self.source("tests/unit/extra.py", "cc = 6.1")
        self.assertEqual(self.audit()["files_scanned"], 3)
        self.assertEqual(self.audit(include_tests=True)["files_scanned"], 5)
        self.assertEqual(mod.audit_paths([path])["files_scanned"], 0)
        self.assertEqual(mod.audit_paths([path], include_tests=True)["files_scanned"], 1)
        result = self.audit(extra_excludes=iter(["notes.ps1", r"runtime\hook"]))
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["by_file"], {"inc/cap.h": 5})
        result = self.audit(exclude_paths=["inc/cap.h"])
        self.assertNotIn("inc/cap.h", result["by_file"])
        self.assertEqual(result["files_scanned"], 2)

    def test_suffixes_and_overlapping_inputs(self):
        names = ["a.cpp", "a.h", "a.hpp", "a.py", "a.ps1", "a.bat", "a.cmake", "a.txt",
                 "CMakeLists.txt", "build_tools/b.CPP"]
        paths = [self.source(name, "sm_87") for name in names]
        unsupported = self.source("ignore.md", "sm_87")
        result = mod.audit_paths([*reversed(paths), self.root, unsupported], root_dir=str(self.root))
        self.assertEqual(result["files_scanned"], len(names))
        self.assertEqual(result["summary"][LITERAL], len(names))
        self.assertEqual([f["file"] for f in result["findings"]], sorted(names))
        self.assertEqual(result, self.audit())
        raw = mod.audit_paths([str(paths[-1])])
        self.assertEqual(raw["by_file"], {paths[-1].as_posix(): 1})

    def test_one_finding_per_category_per_line(self):
        path = self.source("inner/vars.py", (
            'a = "CUDA_A770_CC_PROFILE CUDA_A770_CC_PROFILE CUDA_A770_COMPUTE_CAP"\n'
            'b = "CUDA_A770_PTX_TARGET_SM CUDA_A770_COMPUTE_CAP"\n'
            'c = "CUDA_A770_DISABLE_PROCESS_CC_PROFILE"\n'
            'd = "6.1 8.7 sm_61 sm_87"\n'
        ))
        result = mod.audit_paths([path, self.root, path], root_dir=self.root)
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["by_file"], {"inner/vars.py": 5})
        self.assertEqual(result["summary"], {PROCESS: 0, LITERAL: 1, PROFILE: 2, OVERRIDE: 2})
        self.assertEqual([(f["line"], f["category"]) for f in result["findings"]], [
            (1, PROFILE), (1, OVERRIDE), (2, OVERRIDE), (3, PROFILE), (4, LITERAL),
        ])
        self.assertEqual(mod.summarize_debt(result)["hardcoded_sm_profiles"], ["6.1", "8.7"])

    def test_process_window_both_directions_and_assignment_evidence(self):
        check = 'if name.startswith(("LLAMA-", "ggml-")):'
        for evidence in ("return (6, 1)", "_default_compute_cap = chosen",
                         "compute_capability = target", "return 61;"):
            for distance in (-6, -5, 5, 6):
                with self.subTest(evidence=evidence, distance=distance):
                    lines = [check, evidence] if distance > 0 else [evidence, check]
                    self.source("check.py", ("\n" * abs(distance)).join(lines))
                    result = self.audit()
                    hits = [f["line"] for f in result["findings"] if f["category"] == PROCESS]
                    expected = [1 if distance > 0 else 6] if abs(distance) == 5 else []
                    self.assertEqual(hits, expected)

    def test_process_returns_and_pure_comment_guard(self):
        self.source("cap.hpp", (
            'if (lower.rfind("blender", 0) == 0) return 87;\n'
            'if (lower.rfind("ggml-", 0) == 0) return 61;\n'
            '// if (is_blender_exe) return (8, 7);\n'
        ))
        result = self.audit()
        self.assertEqual(result["summary"][PROCESS], 2)
        self.assertEqual(result["summary"][LITERAL], 2)
        self.assertEqual(result["comment_hits_count"], 2)
        self.assertEqual(result["by_file"], {"cap.hpp": 4})
        self.assertEqual(mod.summarize_debt(result)["hardcoded_sm_profiles"], ["6.1", "8.7"])

    def test_no_override_from_comments_unrelated_names_or_other_files(self):
        self.source("check.cpp", (
            'if (name == "blender.exe") use_gui();\n'
            '// CC = 87\n'
            '/* CUDA_A770_PTX_TARGET_SM = sm_61 */\n'
            'return 86;\n'
        ))
        self.source("other.py", (
            'print("llama logging")\n'
            'if name == "exllama_kernels": pass\n'
            'cap = (8, 7)\n'
        ))
        result = self.audit()
        self.assertEqual(result["summary"][PROCESS], 0)
        self.assertEqual(result["summary"][OVERRIDE], 0)
        self.assertEqual(result["by_file"], {"other.py": 1})
        self.assertEqual(result["comment_hits_count"], 3)

    def test_each_literal_spelling_normalizes_independently(self):
        for profile, forms in {
            "6.1": ["6.1", "(6, 1)", "return 6,1", "CC = 61", "sm_61"],
            "8.7": ["8.7", "8.7f", "(8,7)", "{ 8, 7 }", "cc=87", "SM_87"],
        }.items():
            for form in forms:
                with self.subTest(form=form):
                    self.source("target.cpp", form)
                    result = self.audit()
                    self.assertEqual(result["summary"][LITERAL], 1)
                    self.assertEqual(mod.summarize_debt(result)["hardcoded_sm_profiles"], [profile])

    def test_no_partial_numbers_names_or_unified_targets(self):
        self.source("negatives.txt", (
            "8.6 sm_86 (8, 6) CC = 86\n"
            "16.1 6.10 8.70 8.7.1 sm_610 sm_870 CC = 611 (16, 1) (8, 70)\n"
            "return 87;  // unrelated status\n"
            "order = (0, 2, 4, 6, 1, 3, 5, 7)\n"
            "CUDA_A770_CC_PROFILE_OLD XCUDA_A770_COMPUTE_CAP\n"
        ))
        result = self.audit()
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["by_file"], {})
        self.assertEqual(mod.summarize_debt(result)["hardcoded_sm_profiles"], [])

    def test_utf8_replacement_and_limit_after_matching(self):
        path = self.root / "raw.txt"
        path.write_bytes(b"\n  \xff" + b"x" * 220 + b" CUDA_A770_CC_PROFILE   \n")
        result = self.audit()
        self.assertEqual(result["summary"][PROFILE], 1)
        hit, = result["findings"]
        self.assertEqual(hit["line"], 2)
        self.assertEqual(hit["text"], "\ufffd" + "x" * 199)

    def test_empty_audit_and_missing_inputs(self):
        result = mod.audit_paths([])
        self.assertEqual(result, {
            "schema_version": 1, "files_scanned": 0, "findings": [], "by_file": {},
            "summary": {PROCESS: 0, LITERAL: 0, PROFILE: 0, OVERRIDE: 0}, "comment_hits_count": 0,
        })
        self.assertEqual(mod.summarize_debt(result)["total_code_findings"], 0)
        with self.assertRaises(FileNotFoundError):
            mod.audit_paths([self.root / "missing.py"])
        self.assertEqual(self.cli().returncode, 2)
        self.assertEqual(self.cli("missing.py").returncode, 2)

    def test_report_round_trip_and_stable_bytes(self):
        self.sample()
        self.source("local/配置.txt", "  # 说明 sm_87  ")
        target = self.root / "reports" / "result.json"
        result = self.audit()
        mod.write_report(result, target)
        first = target.read_bytes()
        self.assertEqual(json.loads(first), result)
        self.assertEqual(first, json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True).encode())
        self.assertTrue(all("\\" not in f["file"] for f in result["findings"]))
        mod.write_report(self.audit(), target)
        self.assertEqual(first, target.read_bytes())
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_failed_replace_keeps_previous_report_and_removes_temp(self):
        target = self.source("original.json", "{}")
        with patch.object(mod.os, "replace", side_effect=PermissionError) as replace:
            with self.assertRaises(PermissionError):
                mod.write_report({"revision": 2}, target)
        temp, destination = replace.call_args.args
        self.assertEqual(Path(temp).parent, target.parent)
        self.assertEqual(Path(temp).suffix, ".tmp")
        self.assertEqual(destination, target)
        self.assertEqual(target.read_text(encoding="utf-8"), "{}")
        self.assertFalse(Path(temp).exists())

    def test_encoding_failure_closes_temp_before_cleanup(self):
        target = self.source("original.json", "{}")
        with self.assertRaises(UnicodeEncodeError):
            mod.write_report({"invalid": "\ud800"}, target)
        self.assertEqual(target.read_bytes(), b"{}")
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_cli_stdout_and_gate_with_json(self):
        self.sample()
        normal = self.cli(self.root)
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertEqual(json.loads(normal.stdout), self.audit())
        target = self.root / "audit.json"
        gated = self.cli(self.root, "--fail-if-process-overrides", "--json", target)
        self.assertEqual(gated.returncode, 3, gated.stderr)
        self.assertEqual(gated.stdout, "")
        self.assertEqual(json.loads(target.read_bytes()), self.audit())

    def test_cli_root_and_gate_ignore_comments_and_default_test_tree(self):
        self.source("src/cap.h", "// if (is_blender_exe) return 87;\nCC = 61;")
        self.source("src/tests/check.py", 'if name.startswith("ggml-"): return (6, 1)')
        args = ["src", "--root", self.root, "--fail-if-process-overrides"]
        normal = self.cli(*args)
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertEqual(json.loads(normal.stdout)["by_file"], {"src/cap.h": 1})
        included = self.cli(*args, "--include-tests")
        self.assertEqual(included.returncode, 3, included.stderr)
        self.assertEqual(json.loads(included.stdout)["summary"][PROCESS], 1)

    def test_boundary_empty_directory_has_zero_debt(self):
        result = self.audit()
        zeros = {PROCESS: 0, LITERAL: 0, PROFILE: 0, OVERRIDE: 0}
        self.assertEqual(result["files_scanned"], 0)
        self.assertEqual(result["summary"], zeros)
        self.assertEqual(result["comment_hits_count"], 0)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["by_file"], {})
        self.assertEqual(mod.summarize_debt(result), {
            "total_code_findings": 0, "by_category": zeros, "top_files": [],
            "cc_profile_sites": [], "hardcoded_sm_profiles": [],
        })

    def test_boundary_missing_input_stops_mixed_scan(self):
        valid = self.source("cap.h", "CC = 61;")
        missing = self.root / "missing_directory"
        with self.assertRaises(FileNotFoundError) as error:
            mod.audit_paths([valid, missing], root_dir=self.root)
        self.assertIn(missing.name, str(error.exception))
        target = self.root / "partial.json"
        failed = self.cli(valid, missing, "--json", target)
        self.assertEqual(failed.returncode, 2)
        self.assertIn(missing.name, failed.stderr)
        self.assertEqual(failed.stdout, "")
        self.assertFalse(target.exists())

    def test_boundary_crlf_physical_line_numbers_and_window(self):
        # A form feed is C++ whitespace. The return is exactly five lines after the guard.
        path = self.root / "page.h"
        path.write_bytes(
            b"if (is_blender_exe) {\r\n"
            b"\r\n"
            b"\f   // CUDA_A770_CC_PROFILE\r\n"
            b"\r\n"
            b"\r\n"
            b"    return 87;\r\n"
            b"}\r\n"
            b'auto p = env("CUDA_A770_COMPUTE_CAP");'
        )
        result = self.audit()
        self.assertEqual(
            [(f["line"], f["category"], f["in_comment"]) for f in result["findings"]],
            [(1, PROCESS, False), (3, PROFILE, True), (6, LITERAL, False), (8, OVERRIDE, False)],
        )
        self.assertEqual(result["findings"][1]["text"], "// CUDA_A770_CC_PROFILE")
        self.assertEqual(result["findings"][2]["text"], "return 87;")
        self.assertEqual(result["comment_hits_count"], 1)
        self.assertEqual(result["by_file"], {"page.h": 3})

    def test_boundary_10kb_single_line_json_round_trip(self):
        suffix = " CUDA_A770_PTX_TARGET_SM"
        line = "x" * (10 * 1024 - len(suffix)) + suffix
        path = self.source("long.txt", line)
        self.assertEqual(path.stat().st_size, 10 * 1024)
        result = self.audit()
        self.assertEqual(result["summary"][OVERRIDE], 1)
        hit, = result["findings"]
        self.assertEqual(hit["line"], 1)
        self.assertEqual(hit["text"], line[:200])
        self.assertEqual(len(hit["text"]), 200)
        self.assertEqual(json.loads(json.dumps(result, ensure_ascii=False)), result)

    def test_boundary_cli_json_creates_missing_parents(self):
        self.source("src/cap.h", "CC = 87;")
        target = self.root / "reports" / "nested" / "audit.json"
        self.assertFalse(target.parent.parent.exists())
        completed = self.cli("src", "--root", self.root, "--json", target)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "")
        self.assertTrue(target.is_file())
        report = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(report, self.audit())
        self.assertEqual(report["by_file"], {"src/cap.h": 1})
        self.assertEqual(list(target.parent.iterdir()), [target])


if __name__ == "__main__":
    unittest.main()
