"""CPU-only checks for the ESIMD manifest auditor."""

from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "python" / "cuda_a770"
KERNEL_DIR = PACKAGE / "kernels_dg2"
SPEC_FILE = PACKAGE / "shims" / "esimd_l0.py"
SCRIPT = ROOT / "scripts" / "audit_esimd_manifest.py"
module_spec = importlib.util.spec_from_file_location("audit_esimd_manifest", SCRIPT)
audit = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(audit)

ISSUE_NAMES = (
    "missing_zebin",
    "orphan_zebin",
    "sha256_mismatches",
    "byte_size_mismatches",
    "non_elf_files",
    "arg_count_mismatches",
    "invalid_bx",
)


class RepositoryManifestTests(unittest.TestCase):
    def test_shipped_kernels(self):
        report = audit.audit_kernel_dir(KERNEL_DIR, SPEC_FILE)
        self.assertIs(report["ok"], True, report["issues"])
        self.assertEqual(report["issues"], {key: [] for key in ISSUE_NAMES})
        stems = {p.stem for p in KERNEL_DIR.glob("*.zebin") if p.is_file()}
        self.assertEqual(report["zebin_count"], len(stems))
        self.assertEqual(report["manifest_count"], len(stems))
        self.assertEqual(report["zebin_count"], 44)
        self.assertEqual(report["manifest_count"], 44)
        self.assertEqual(report["registered_count"], 44)
        self.assertEqual(report["unregistered_count"], 0)
        registered = report["registered_stems"]
        self.assertIn("kv_append_paged_f16", registered)
        self.assertIn("paged_decode_f16_d128", registered)
        self.assertIn("gemv_bf16_r1", registered)
        self.assertIn("layernorm_f16_wb", registered)
        self.assertIn("gemv_bf16_t2b_opt", registered)
        self.assertIn("layernorm_f16_t2b_opt_bx16", registered)
        self.assertIn("layernorm_f16_t2b_opt_bx48", registered)
        self.assertIn("swiglu_bf16_opt", registered)
        self.assertIn("row_absmax_f16_opt", registered)
        self.assertIn("gemm_skinny_f16_opt", registered)
        self.assertIn("int8_dot_gemv_i32_opt", registered)
        self.assertIn("softmax_bf16_sm", registered)
        self.assertEqual(registered, sorted(set(registered)))
        self.assertEqual(len(registered), 44)
        self.assertEqual(report["unregistered_stems"], [])
        self.assertEqual(report["registered_without_zebin"], [])


class TemporaryAuditTest(unittest.TestCase):
    def setUp(self):
        parent = None
        if sys.platform == "win32":
            parent = Path(r"G:\xluda-esimd\tmp\RB1_MANIFEST_AUDIT")
            parent.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(dir=parent))
        self.addCleanup(shutil.rmtree, self.directory)
        self.spec_file = self.directory / "esimd_l0.py"


class ManifestFixtureTests(TemporaryAuditTest):
    def setUp(self):
        super().setUp()
        self.target = self.directory / "seq_lens_from_csr.zebin"
        source = json.loads((KERNEL_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.kernels = {}
        for name in (self.target.name, "silu_and_mul_f16.zebin", "gemv_f16_r1.zebin"):
            shutil.copyfile(KERNEL_DIR / name, self.directory / name)
            self.kernels[name] = source["kernels"][name]
        self.write_manifest()
        self.write_specs()

    def write_manifest(self):
        (self.directory / "manifest.json").write_text(
            json.dumps({"kernels": self.kernels}), encoding="utf-8"
        )

    def write_specs(self, bx=64):
        self.spec_file.write_text(
            '_KERNEL_SPECS = {\n'
            f'    "seq_lens_from_csr": _KernelSpec("seq_lens_from_csr", {bx}, "pppii"),\n'
            '    "silu_and_mul_f16": _KernelSpec("silu_and_mul_f16", 128, "ppii"),\n'
            '}\n',
            encoding="utf-8",
        )

    def replace_and_rehash(self, data):
        # Keep the hash valid so size and ELF checks must detect damage on their own.
        self.target.write_bytes(data)
        self.kernels[self.target.name]["sha256"] = hashlib.sha256(data).hexdigest()
        self.write_manifest()

    def assert_only_issue(self, category, name):
        report = audit.audit_kernel_dir(self.directory, self.spec_file)
        self.assertIs(report["ok"], False)
        expected = {key: [] for key in ISSUE_NAMES}
        expected[category] = [name]
        self.assertEqual(report["issues"], expected)

    def test_changed_byte(self):
        data = bytearray(self.target.read_bytes())
        data[-1] ^= 1
        self.target.write_bytes(data)
        self.assert_only_issue("sha256_mismatches", self.target.name)

    def test_truncated_file(self):
        self.replace_and_rehash(self.target.read_bytes()[:-1])
        self.assert_only_issue("byte_size_mismatches", self.target.name)

    def test_missing_file(self):
        self.target.unlink()
        self.assert_only_issue("missing_zebin", self.target.name)

    def test_orphan_file(self):
        shutil.copyfile(self.target, self.directory / "extra.zebin")
        self.assert_only_issue("orphan_zebin", "extra.zebin")

    def test_bad_elf_header(self):
        self.replace_and_rehash(b"junk" + self.target.read_bytes()[4:])
        self.assert_only_issue("non_elf_files", self.target.name)

    def test_bad_argument_count(self):
        self.kernels[self.target.name]["num_args"] += 1
        self.write_manifest()
        self.assert_only_issue("arg_count_mismatches", self.target.name)

    def test_invalid_bx(self):
        for bx in (0, -1, 1025, 4096):
            with self.subTest(bx=bx):
                self.write_specs(bx)
                self.assert_only_issue("invalid_bx", self.target.stem)

    def test_valid_wide_bx_accepted(self):
        for bx in (64, 128, 256, 512, 1024):
            with self.subTest(bx=bx):
                self.write_specs(bx)
                report = audit.audit_kernel_dir(self.directory, self.spec_file)
                self.assertEqual(report["issues"]["invalid_bx"], [])
                self.assertIs(report["ok"], True)

    def test_optional_fields_and_coverage_gaps(self):
        self.write_specs(bx=1)
        del self.kernels[self.target.name]["bytes"]
        del self.kernels[self.target.name]["num_args"]
        self.kernels["gemv_f16_r1.zebin"]["num_args"] = 9
        del self.kernels["silu_and_mul_f16.zebin"]
        (self.directory / "silu_and_mul_f16.zebin").unlink()
        self.write_manifest()
        report = audit.audit_kernel_dir(self.directory, self.spec_file)
        self.assertIs(report["ok"], True, report["issues"])
        self.assertEqual(report["registered_without_zebin"], ["silu_and_mul_f16"])
        self.assertEqual(report["unregistered_stems"], ["gemv_f16_r1"])

    def test_cli_reports_overlapping_issues(self):
        output = self.directory / "report.json"
        args = [
            "--kernel-dir", str(self.directory), "--spec-file", str(self.spec_file),
            "--json", str(output), "--list-unregistered",
        ]
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(audit.main(args), 0)
        self.assertIn("gemv_f16_r1", stdout.getvalue().splitlines())
        self.target.write_bytes(b"")
        (self.directory / "extra.zebin").write_bytes(b"?")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(audit.main(args), 2)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertIs(report["ok"], False)
        issues = report["issues"]
        self.assertEqual(issues["non_elf_files"], ["extra.zebin", self.target.name])
        self.assertEqual(issues["orphan_zebin"], ["extra.zebin"])
        self.assertEqual(issues["sha256_mismatches"], [self.target.name])
        self.assertEqual(issues["byte_size_mismatches"], [self.target.name])


class SpecParserTests(TemporaryAuditTest):
    def test_literal_signatures_without_executing_source(self):
        self.spec_file.write_text(
            '# _KERNEL_SPECS = {"fake": _KernelSpec("fake", 1, "f")}\n'
            'raise AssertionError("the source must never run")\n'
            '_KERNEL_SPECS: dict = {\n'
            '    "a": _KernelSpec("a", 32, "ppp" + "iii"),\n'
            '    "b": _KernelSpec("b", 64, "i" * 4),\n'
            '    "c": _KernelSpec("c", 128, "p" + 2 * "i" + "f"),\n'
            '}\n',
            encoding="utf-8",
        )
        specs = audit.load_kernel_specs(self.spec_file)
        self.assertEqual(specs, {
            "a": {"bx": 32, "sig": "pppiii"},
            "b": {"bx": 64, "sig": "iiii"},
            "c": {"bx": 128, "sig": "piif"},
        })

    def test_rejects_missing_or_dynamic_specs(self):
        for source, message in (
            ("# _KERNEL_SPECS = {}", "_KERNEL_SPECS"),
            ("_KERNEL_SPECS = dict()", "dictionary literal"),
            ('_KERNEL_SPECS = {"a": unknown()}', "_KernelSpec"),
            ('_KERNEL_SPECS = {"a": _KernelSpec("a", True, "p")}', "integer literal"),
            ('_KERNEL_SPECS = {"a": _KernelSpec("a", 32, make_sig())}', "string literal"),
        ):
            with self.subTest(source=source):
                self.spec_file.write_text(source, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    audit.load_kernel_specs(self.spec_file)


class AuditBoundaryTests(TemporaryAuditTest):
    def setUp(self):
        super().setUp()
        self.spec_file.write_text("_KERNEL_SPECS = {}", encoding="utf-8")
        self.write_manifest({})

    def write_manifest(self, kernels):
        (self.directory / "manifest.json").write_text(
            json.dumps({"kernels": kernels}), encoding="utf-8"
        )

    def add_kernel(self, name):
        data = b"\x7fELF" + name.encode("utf-8")
        (self.directory / name).write_bytes(data)
        return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    def test_empty_directory_and_empty_manifest(self):
        report = audit.audit_kernel_dir(self.directory, self.spec_file)
        self.assertIs(report["ok"], True)
        for key in ("zebin_count", "manifest_count", "registered_count", "unregistered_count"):
            self.assertEqual(report[key], 0, key)
        for key in ("registered_stems", "unregistered_stems", "registered_without_zebin"):
            self.assertEqual(report[key], [], key)
        self.assertEqual(report["issues"], {key: [] for key in ISSUE_NAMES})

    def test_non_dict_entry_with_and_without_matching_file(self):
        self.write_manifest({"valid.zebin": self.add_kernel("valid.zebin"), "bad.zebin": None})
        for present in (False, True):
            with self.subTest(present=present):
                if present:
                    self.add_kernel("bad.zebin")
                with self.assertRaisesRegex(ValueError, r"manifest\.json.*bad\.zebin"):
                    audit.audit_kernel_dir(self.directory, self.spec_file)

    def test_uppercase_hash_and_non_kernel_metadata(self):
        entry = self.add_kernel("mixed.zebin")
        entry["sha256"] = entry["sha256"].upper()
        self.write_manifest({"mixed.zebin": entry, "comment": "ignored"})
        report = audit.audit_kernel_dir(self.directory, self.spec_file)
        self.assertIs(report["ok"], True, report["issues"])
        self.assertEqual(report["manifest_count"], 1)
        self.assertEqual(report["unregistered_stems"], ["mixed"])

    def test_non_integer_counts_cannot_pass_by_numeric_equality(self):
        self.spec_file.write_text(
            '_KERNEL_SPECS = {"one": _KernelSpec("one", 1, "p")}', encoding="utf-8"
        )
        entry = self.add_kernel("one.zebin")
        entry["bytes"] = float(entry["bytes"])
        entry["num_args"] = True
        self.write_manifest({"one.zebin": entry})
        report = audit.audit_kernel_dir(self.directory, self.spec_file)
        self.assertIs(report["ok"], False)
        self.assertEqual(report["issues"]["byte_size_mismatches"], ["one.zebin"])
        self.assertEqual(report["issues"]["arg_count_mismatches"], ["one.zebin"])

    def test_unknown_signature_character_despite_matching_length(self):
        self.spec_file.write_text(
            '_KERNEL_SPECS = {"sample": _KernelSpec("sample", 64, "p" + "x" * 2)}',
            encoding="utf-8",
        )
        self.write_manifest({"sample.zebin": {**self.add_kernel("sample.zebin"), "num_args": 3}})
        with self.assertRaisesRegex(ValueError, r"sample.*signature.*x"):
            audit.audit_kernel_dir(self.directory, self.spec_file)

    def test_spec_lookup_key_must_match_binary_stem(self):
        self.spec_file.write_text(
            '_KERNEL_SPECS = {"lookup": _KernelSpec("binary", 64, "p")}', encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, r"lookup.*binary"):
            audit.load_kernel_specs(self.spec_file)

    def test_relative_cli_paths_and_summary_match_json(self):
        self.write_manifest({name: self.add_kernel(name) for name in ("b.zebin", "a.zebin")})
        self.spec_file.write_text(
            '_KERNEL_SPECS = {"a": _KernelSpec("a", 64, "p"), '
            '"c": _KernelSpec("c", 32, "f")}', encoding="utf-8"
        )
        # Use native separators (including backslashes on Windows) from outside the repo.
        relative = Path(self.directory.name)
        output = relative / "audit report.json"
        args = [
            sys.executable, "-B", "-X", "utf8", str(SCRIPT),
            "--kernel-dir", str(relative), "--spec-file", str(relative / self.spec_file.name),
            "--json", str(output), "--list-unregistered",
        ]
        for missing in (False, True):
            with self.subTest(missing=missing):
                if missing:
                    (self.directory / "a.zebin").unlink()
                proc = subprocess.run(
                    args, cwd=self.directory.parent, capture_output=True, encoding="utf-8"
                )
                self.assertEqual(proc.returncode, 2 if missing else 0, proc.stderr)
                self.assertEqual(proc.stderr, "")
                report = json.loads((self.directory.parent / output).read_text(encoding="utf-8"))
                self.assertIs(report["ok"], not missing)
                status = "失败" if missing else "通过"
                lines = proc.stdout.splitlines()
                self.assertEqual(
                    lines[0],
                    f"审计{status} | .zebin {report['zebin_count']} | 清单 {report['manifest_count']} | "
                    f"已注册 {report['registered_count']} | 未注册 {report['unregistered_count']} | "
                    f"已注册但缺少文件 {len(report['registered_without_zebin'])}",
                )
                self.assertEqual(lines[-1:], report["unregistered_stems"])
                if missing:
                    self.assertIn("missing_zebin (1)  a.zebin", lines)

    def test_large_reversed_manifest_and_whitelist(self):
        stems = [f"kernel_{index:04d}" for index in range(1024)]
        entries = "".join(
            f'    "{name}": _KernelSpec("{name}", 128, "p" + "i" * 4),\n'
            for name in reversed(stems)
        )
        self.spec_file.write_text("_KERNEL_SPECS = {\n" + entries + "}", encoding="utf-8")
        filenames = [f"{name}.zebin" for name in stems]
        self.write_manifest({name: {} for name in reversed(filenames)})
        report = audit.audit_kernel_dir(self.directory, self.spec_file)
        self.assertIs(report["ok"], False)
        self.assertEqual(report["manifest_count"], len(stems))
        self.assertEqual(report["registered_count"], len(stems))
        self.assertEqual(report["registered_stems"], stems)
        self.assertEqual(report["registered_without_zebin"], stems)
        self.assertEqual(report["issues"]["missing_zebin"], filenames)

    def test_json_output_cannot_overwrite_audit_inputs(self):
        subdir = self.directory / "reports"
        subdir.mkdir()
        for name in ("manifest.json", "esimd_l0.py", "input.zebin"):
            with self.subTest(name=name):
                self.spec_file.write_text("_KERNEL_SPECS = {}", encoding="utf-8")
                self.write_manifest({"input.zebin": self.add_kernel("input.zebin")})
                original = (self.directory / name).read_bytes()
                proc = subprocess.run(
                    [
                        sys.executable, "-B", "-X", "utf8", str(SCRIPT),
                        "--kernel-dir", ".", "--spec-file", self.spec_file.name,
                        "--json", str(subdir / ".." / name),
                    ],
                    cwd=self.directory, capture_output=True, encoding="utf-8",
                )
                self.assertEqual((self.directory / name).read_bytes(), original)
                self.assertEqual(proc.returncode, 2)
                self.assertIn(name, proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    unittest.main()
