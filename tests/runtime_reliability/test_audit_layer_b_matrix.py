"""CPU-only unit tests for the Layer B AST compatibility matrix auditor."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "audit_layer_b_matrix.py"
MODULE_SPEC = importlib.util.spec_from_file_location("audit_layer_b_matrix", SCRIPT)
audit = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(audit)


class LayerBMatrixTests(unittest.TestCase):
    def setUp(self):
        parent = Path(r"G:\xluda-esimd\tmp\NX1C07_LAYERB_MATRIX")
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = Path(tempfile.mkdtemp(dir=parent))
        self.addCleanup(shutil.rmtree, self.temp)

    def extract(self, source, name="sample"):
        return audit.extract_shim_info(source, module_name=name)

    def test_signature_plain_parameters(self):
        info = self.extract("def plain(a, b, c):\n    pass\n")
        self.assertEqual(info["public_functions"][0]["signature"], "plain(a, b, c)")

    def test_signature_literal_defaults(self):
        source = "def defaults(a, b=3, c='hello', d=True, e=None):\n    pass\n"
        info = self.extract(source)
        self.assertEqual(
            info["public_functions"][0]["signature"],
            "defaults(a, b=3, c='hello', d=True, e=None)",
        )

    def test_signature_positional_only(self):
        info = self.extract("def only(a, b, /, c):\n    pass\n")
        self.assertEqual(info["public_functions"][0]["signature"], "only(a, b, /, c)")

    def test_signature_positional_only_and_star(self):
        info = self.extract("def mixed(a, /, b, *, c=2):\n    pass\n")
        self.assertEqual(info["public_functions"][0]["signature"], "mixed(a, /, b, *, c=2)")

    def test_signature_varargs_and_kwargs(self):
        info = self.extract("def spread(a, *args, b=1, **kwargs):\n    pass\n")
        self.assertEqual(info["public_functions"][0]["signature"], "spread(a, *args, b=1, **kwargs)")

    def test_signature_kwonly_without_vararg(self):
        info = self.extract("def keyword_only(*, flag, count=4):\n    pass\n")
        self.assertEqual(
            info["public_functions"][0]["signature"],
            "keyword_only(*, flag, count=4)",
        )

    def test_signature_expression_and_pipe_default(self):
        source = "def values(a=make_value(), b='left|right|long-value'): pass\n"
        info = self.extract(source)
        signature = info["public_functions"][0]["signature"]
        self.assertEqual(signature, "values(a=<expr>, b='left/right/long-val)")
        self.assertTrue("|" not in signature)

    def test_private_functions_and_class_methods_are_omitted(self):
        source = (
            "def _helper(): pass\n"
            "def public(): pass\n"
            "class Visible:\n"
            "    def method(self): pass\n"
            "class _Hidden: pass\n"
        )
        info = self.extract(source)
        self.assertEqual([item["name"] for item in info["public_functions"]], ["public"])
        self.assertEqual(info["public_classes"], ["Visible"])

    def test_duplicate_public_function_uses_last_definition(self):
        source = "def repeated(a): pass\ndef repeated(a, b=2): pass\n"
        info = self.extract(source)
        self.assertEqual(info["public_functions"], [{"name": "repeated", "signature": "repeated(a, b=2)"}])

    def test_duplicate_public_name_last_definition_contract(self):
        source = "def same(first): pass\ndef same(second, *, flag=False): pass\n"
        functions = self.extract(source)["public_functions"]
        self.assertEqual(functions, [{"name": "same", "signature": "same(second, *, flag=False)"}])

    def test_async_public_function_has_normalized_signature(self):
        source = "async def fetch(item, timeout=5, *, quiet=True): pass\n"
        info = self.extract(source)
        self.assertEqual(
            info["public_functions"],
            [{"name": "fetch", "signature": "fetch(item, timeout=5, *, quiet=True)"}],
        )

    def test_quoted_escaped_default_is_truncated_without_newline(self):
        source = 'def quoted(value="0123456789\\nABCDEFGHIJKLMNO"): pass\n'
        signature = self.extract(source)["public_functions"][0]["signature"]
        default_repr = signature.split("=", 1)[1][:-1]
        self.assertTrue(len(default_repr) <= 20)
        self.assertTrue("\n" not in signature)
        self.assertTrue(signature.startswith("quoted(value='0123456789\\n"))

    def test_expect_modules_cli_missing_and_extra_return_three(self):
        (self.temp / "alpha.py").write_text("def alpha(): pass\n", encoding="utf-8")
        (self.temp / "beta.py").write_text("def beta(): pass\n", encoding="utf-8")
        for expected in ("alpha,gamma", "alpha"):
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = audit.main(["--shims-dir", str(self.temp), "--expect-modules", expected])
            self.assertEqual(code, 3)
            self.assertTrue("layer_b_matrix_expected_modules_error count=" in stderr.getvalue())
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = audit.main(["--shims-dir", str(self.temp), "--expect-modules", "alpha,beta"])
        self.assertEqual(code, 0)
        self.assertTrue(stdout.getvalue().startswith("# Layer B Shim Compatibility Matrix (Generated)"))

    def test_scan_ignores_non_python_files_and_subdirectories(self):
        (self.temp / "kept.py").write_text("def kept(): pass\n", encoding="utf-8")
        (self.temp / "notes.txt").write_text("def ignored(): pass\n", encoding="utf-8")
        (self.temp / "cache.pyc").write_bytes(b"opaque")
        child = self.temp / "child.py"
        child.mkdir()
        (child / "nested.py").write_text("def nested(): pass\n", encoding="utf-8")
        self.assertEqual(list(audit.scan_shims_dir(self.temp)["modules"]), ["kept"])

    def test_docstring_summary_is_clean_and_limited(self):
        source = '"""\n  first | summary\nsecond\n"""\ndef f(): pass\n'
        info = self.extract(source)
        self.assertEqual(info["docstring_summary"], "first / summary")
        long_info = self.extract('"' + ("x" * 250) + '"\n')
        self.assertEqual(len(long_info["docstring_summary"]), 200)

    def test_environment_switches_only_match_ast_forms(self):
        source = (
            '"CUDA_A770_NOT_REAL"\n'
            "# CUDA_A770_COMMENT\n"
            "import os\n"
            "a = os.environ.get('CUDA_A770_ALPHA')\n"
            "b = os.getenv(\"CUDA_A770_BETA\")\n"
            "c = os.environ['CUDA_A770_GAMMA']\n"
            "d = os.environ.get('CUDA_A770_ALPHA')\n"
        )
        self.assertEqual(self.extract(source)["env_switches"], ["CUDA_A770_ALPHA", "CUDA_A770_BETA", "CUDA_A770_GAMMA"])

    def test_torch_free_top_level_contract(self):
        self.assertIs(self.extract("def f():\n    import torch\n")["torch_free_top_level"], True)
        self.assertIs(self.extract("import torch\n")["torch_free_top_level"], False)
        self.assertIs(self.extract("import torch.nn\n")["torch_free_top_level"], False)
        self.assertIs(self.extract("from torch import nn\n")["torch_free_top_level"], False)
        self.assertIs(self.extract("if True:\n    import torch\n")["torch_free_top_level"], True)

    def test_syntax_error_hides_source_line(self):
        with self.assertRaises(ValueError) as caught:
            self.extract("def broken(:\n    private_text_should_not_echo\n")
        message = str(caught.exception)
        self.assertTrue("line 1" in message)
        self.assertTrue("private_text_should_not_echo" not in message)

    def test_scan_directory_is_sorted_and_nonrecursive(self):
        (self.temp / "zeta.py").write_text("def z(): pass\n", encoding="utf-8")
        (self.temp / "alpha.py").write_text("def a(): pass\n", encoding="utf-8")
        nested = self.temp / "nested"
        nested.mkdir()
        (nested / "ignored.py").write_text("def ignored(): pass\n", encoding="utf-8")
        (self.temp / "ignored.pyc").write_bytes(b"not source")
        manifest = audit.scan_shims_dir(self.temp)
        self.assertEqual(list(manifest["modules"]), ["alpha", "zeta"])
        self.assertEqual(manifest["schema_version"], 1)

    def test_validate_expected_modules(self):
        manifest = {"modules": {"alpha": {}, "extra": {}}}
        errors = audit.validate_expected_modules(manifest, ["alpha", "alpha", "missing"])
        self.assertEqual(errors, ["missing_module:missing", "unexpected_module:extra"])

    def test_render_markdown_is_deterministic_and_has_six_bars_per_row(self):
        manifest = {
            "schema_version": 1,
            "modules": {
                "demo": {
                    "public_functions": [{"name": "f", "signature": "f(x='a|b')"}],
                    "env_switches": ["CUDA_A770_X"],
                    "public_classes": ["Thing"],
                    "torch_free_top_level": True,
                }
            },
        }
        first = audit.render_markdown(manifest)
        second = audit.render_markdown(manifest)
        self.assertEqual(first, second)
        self.assertTrue("2027" not in first)
        data_rows = [line for line in first.splitlines() if line.startswith("| `")]
        self.assertEqual(len(data_rows), 1)
        self.assertEqual(data_rows[0].count("|"), 6)
        self.assertTrue("a/b" in data_rows[0])

    def test_manifest_hash_and_check_report(self):
        manifest = {"modules": {"a": {"torch_free_top_level": True}}}
        expected = hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        ).hexdigest()
        self.assertEqual(audit.manifest_sha256(manifest), expected)
        report = audit.check_markdown_text("abc", "abd")
        self.assertIs(report["ok"], False)
        self.assertEqual(report["actual_bytes"], 3)
        self.assertEqual(len(report["actual_sha256"]), 64)

    def test_cli_write_then_check(self):
        output = self.temp / "matrix.md"
        self.assertEqual(audit.main(["--shims-dir", str(self.temp), "--write", str(output)]), 0)
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = audit.main(["--shims-dir", str(self.temp), "--check", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue().strip(), "layer_b_matrix_check_ok")
        self.assertEqual(stderr.getvalue(), "")

    def test_cli_stale_and_missing_are_compact(self):
        output = self.temp / "matrix.md"
        audit.main(["--shims-dir", str(self.temp), "--write", str(output)])
        output.write_text(output.read_text(encoding="utf-8") + "x", encoding="utf-8")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = audit.main(["--shims-dir", str(self.temp), "--check", str(output)])
        self.assertEqual(code, 2)
        self.assertTrue("layer_b_matrix_stale" in stderr.getvalue())
        self.assertTrue(len(stderr.getvalue()) < 300)
        missing = self.temp / "missing.md"
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = audit.main(["--shims-dir", str(self.temp), "--check", str(missing)])
        self.assertEqual(code, 2)
        self.assertTrue("layer_b_matrix_missing" in stderr.getvalue())

    def test_real_repository_scan_and_hash(self):
        shims = ROOT / "python" / "cuda_a770" / "shims"
        manifest = audit.scan_shims_dir(shims)
        self.assertTrue(manifest["modules"])
        self.assertTrue("flash_attn_shim" in manifest["modules"])
        self.assertTrue(any(item["env_switches"] for item in manifest["modules"].values()))
        digest = audit.manifest_sha256(manifest)
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest())


if __name__ == "__main__":
    unittest.main()
