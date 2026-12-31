"""CPU-only tests for the source audit, independent of the CUDA shim."""

import ast
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/dynamo_ast_audit.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_dynamo_ast_audit", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

IS_CUDA = "DYN001_TENSOR_IS_CUDA_PATCH"
CONFIG = "DYN002_GLOBAL_DYNAMO_CONFIG_MUTATION"
MONKEYPATCH = "DYN003_MONKEYPATCH_DYNAMO"
DECORATOR = "DYN004_BROAD_DYNAMO_DISABLE_DECORATOR"
IMPORT_HOOK = "DYN005_SYS_PATH_OR_IMPORT_HOOK_TAMPER"
DISABLE_CALL = "DYN006_UNSAFE_COMPILE_GLOBAL_DISABLE_CALL"


class DynamoAstAuditTests(unittest.TestCase):
    def assert_clean(self, source):
        result = mod.audit_source(source)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["findings"], [])
        self.assertIsNone(result["parse_error"])
        self.assertEqual(result["error_count"], 0)
        self.assertEqual(result["warning_count"], 0)

    def assert_single_error(self, source, rule):
        result = mod.audit_source(source)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["error_count"], 1)
        self.assertEqual(result["warning_count"], 0)
        self.assertEqual(len(result["findings"]), 1)
        finding = result["findings"][0]
        self.assertEqual(finding["rule_id"], rule)
        self.assertEqual(finding["severity"], "error")
        self.assertEqual(finding["message"], mod.RULES[rule])

    def test_rule_metadata(self):
        expected = {IS_CUDA, CONFIG, MONKEYPATCH, DECORATOR, IMPORT_HOOK, DISABLE_CALL}
        self.assertTrue(expected.issubset(mod.RULES))
        self.assertEqual(mod.WARN_RULES, {DECORATOR, DISABLE_CALL})
        for rule in expected:
            self.assertIsInstance(mod.RULES[rule], str)
            self.assertTrue(mod.RULES[rule].strip())

    def test_attribute_chain_requires_a_name_root(self):
        def chain(expr):
            return mod.attribute_chain(ast.parse(expr, mode="eval").body)

        self.assertEqual(chain("torch"), ["torch"])
        self.assertEqual(
            chain("torch._dynamo.config.cache_size_limit"),
            ["torch", "_dynamo", "config", "cache_size_limit"],
        )
        self.assertEqual(chain("get_torch()._dynamo.disable"), [])
        self.assertEqual(chain("objects[0].config"), [])
        self.assertEqual(chain("factory()"), [])

    def test_function_ancestors(self):
        module = ast.parse("if enabled: pass")
        parents = [module, module.body[0]]
        self.assertFalse(mod.is_inside_function([]))
        self.assertFalse(mod.is_inside_function(parents))
        for source in ("def f(): pass", "async def f(): pass", "lambda: None"):
            with self.subTest(source=source):
                node = ast.parse(source).body[0]
                function = node.value if isinstance(node, ast.Expr) else node
                self.assertTrue(mod.is_inside_function([module, function, parents[-1]]))

    def test_reads_names_comments_and_strings_are_clean(self):
        for source in (
            "def f(t):\n    return t.is_cuda",
            "if t.is_cuda: pass",
            "is_cuda = False",
            "def f(): is_cuda_flag = True",
            '"""torch._dynamo.config.foo = 1"""',
            "# torch._dynamo.config.foo = 1",
            "# torch._dynamo.disable",
            "# torch.Tensor.is_cuda = True",
            'text = "torch.Tensor.is_cuda = True"',
            "t.is_cuda.other = 0",
        ):
            with self.subTest(source=source):
                self.assert_clean(source)

    def test_source_is_never_executed_or_filtered_by_reachability(self):
        source = (
            "raise AssertionError('audited code was executed')\n"
            "if False:\n"
            "    torch.Tensor.is_cuda = True\n"
        )
        self.assert_single_error(source, IS_CUDA)

    def test_is_cuda_writes(self):
        for source in (
            "torch.Tensor.is_cuda = True",
            'setattr(torch.Tensor, "is_cuda", lambda self: True)',
            "t.is_cuda: bool = True",
            "t.is_cuda |= flag",
            "def f():\n    a, (b, t.is_cuda) = values",
            "a = get_tensor().is_cuda = False",
        ):
            with self.subTest(source=source):
                self.assert_single_error(source, IS_CUDA)
        self.assert_clean('setattr(t, "is_cuda_flag", True)')
        self.assert_clean("setattr(t, name, True)")
        self.assert_clean("getattr(t, 'is_cuda')")

    def test_config_writes_and_reads(self):
        for source in (
            "torch._dynamo.config.cache_size_limit = 64",
            'torch._dynamo.config.update({"cache_size_limit": 64})',
            "torch._dynamo.config = config",
            'setattr(torch._dynamo.config, "foo", 1)',
            "def f(): torch._dynamo.config.limit += 1",
        ):
            with self.subTest(source=source):
                self.assert_single_error(source, CONFIG)
        self.assert_clean("def f():\n    t = torch._dynamo.config")
        self.assert_clean("torch._dynamo.config.get('cache_size_limit')")
        self.assert_clean("other._dynamo.config.limit = 1")
        self.assert_clean("factory().torch._dynamo.config.update({})")

    def test_overwriting_a_function_and_calling_it_are_distinct(self):
        self.assert_single_error("torch._dynamo.reset = my_reset", MONKEYPATCH)
        self.assert_single_error('setattr(torch._dynamo, "optimize", replacement)', MONKEYPATCH)
        self.assert_clean("torch._dynamo.reset()")
        self.assert_clean("reset = torch._dynamo.reset")

    def test_disable_decorator_is_only_a_warning(self):
        result = mod.audit_source("@torch._dynamo.disable\ndef f(): pass")
        self.assertTrue(result["ok"])
        self.assertEqual(result["filename"], "<string>")
        self.assertEqual(result["warning_count"], 1)
        self.assertEqual(result["error_count"], 0)
        self.assertEqual(len(result["findings"]), 1)
        finding = result["findings"][0]
        self.assertEqual(finding["rule_id"], DECORATOR)
        self.assertEqual(finding["severity"], "warning")
        self.assertEqual((finding["line"], finding["col"]), (1, 1))

    def test_disable_decorators_on_async_and_nested_functions(self):
        result = mod.audit_source(
            "@torch._dynamo.disable()\n"
            "async def outer():\n"
            "    @_dynamo.disable\n"
            "    @_dynamo.disable()\n"
            "    def inner(): pass\n"
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["warning_count"], 3)
        self.assertEqual(
            [(f["rule_id"], f["line"]) for f in result["findings"]],
            [(DECORATOR, 1), (DECORATOR, 3), (DECORATOR, 4)],
        )
        self.assert_clean("@other.disable()\ndef f(): pass")

    def test_import_hook_mutations_at_module_scope(self):
        for source in (
            "sys.meta_path.append(x)",
            "sys.meta_path = [finder]",
            "sys.path_hooks = []",
            "if __name__ == '__main__':\n    sys.path_hooks.insert(0, hook)",
            "if enabled:\n    if ready: sys.meta_path.append(x)",
        ):
            with self.subTest(source=source):
                self.assert_single_error(source, IMPORT_HOOK)

    def test_import_hook_exclusions(self):
        for source in (
            "def g(): sys.meta_path.append(x)",
            "async def g():\n    if enabled: sys.path_hooks = []",
            "f = lambda: sys.path_hooks.insert(0, hook)",
            "class C:\n    sys.meta_path.append(x)",
            "pending = (sys.meta_path.append(x) for x in hooks)",
            "sys.path.append(folder)",
            "sys.path = []",
            "hooks = sys.path_hooks",
            "other.meta_path.append(x)",
        ):
            with self.subTest(source=source):
                self.assert_clean(source)

    def test_standalone_disable_calls(self):
        for source in ("torch._dynamo.disable()", "if debug: torch._dynamo.disable()"):
            with self.subTest(source=source):
                result = mod.audit_source(source)
                self.assertTrue(result["ok"])
                self.assertEqual(result["warning_count"], 1)
                self.assertEqual(result["error_count"], 0)
                self.assertEqual(result["findings"][0]["severity"], "warning")
                self.assertEqual(result["findings"][0]["rule_id"], DISABLE_CALL)
        self.assert_clean("def f(): torch._dynamo.disable()")
        self.assert_clean("wrapper = torch._dynamo.disable()")
        self.assert_clean("register(torch._dynamo.disable())")

    def test_findings_sorted_by_line_column_and_rule(self):
        result = mod.audit_source(
            "if enabled:\n"
            "    torch._dynamo.disable(); x.is_cuda = False\n"
            'setattr(torch._dynamo, "is_cuda", True)\n',
            filename="shim.py",
        )
        self.assertEqual(result["filename"], "shim.py")
        self.assertFalse(result["ok"])
        self.assertIsNone(result["parse_error"])
        self.assertEqual(result["error_count"], 3)
        self.assertEqual(result["warning_count"], 1)
        self.assertEqual(
            [(f["line"], f["col"], f["rule_id"]) for f in result["findings"]],
            [(2, 4, DISABLE_CALL), (2, 29, IS_CUDA), (3, 0, IS_CUDA), (3, 0, MONKEYPATCH)],
        )

    def test_parse_error_is_a_file_diagnostic(self):
        result = mod.audit_source("def broken(:", "bad.py")
        self.assertFalse(result["ok"])
        self.assertEqual(result["filename"], "bad.py")
        self.assertTrue(result["parse_error"])
        self.assertIn("bad.py", result["parse_error"])
        self.assertEqual(result["findings"], [])

    def make_directory(self):
        root = r"G:\xluda-esimd\tmp\RC17_DYNAMO_AST_AUDIT"
        os.makedirs(root, exist_ok=True)
        directory = tempfile.mkdtemp(dir=root)
        self.addCleanup(shutil.rmtree, directory, True)
        return Path(directory)

    def test_audit_files_counts_syntax_error_and_sorts_paths(self):
        directory = self.make_directory()
        good = directory / "z_good.py"
        patch = directory / "a_patch.py"
        broken = directory / "b_broken.py"
        good.write_text("def f(t): return t.is_cuda", encoding="utf-8")
        patch.write_text("torch.Tensor.is_cuda = True", encoding="utf-8")
        broken.write_text("def broken(:", encoding="utf-8")
        report = mod.audit_files(iter([good, broken, patch]))
        self.assertEqual(report["files_scanned"], 3)
        self.assertEqual(report["files_ok"], 1)
        self.assertEqual(report["files_with_errors"], 2)
        self.assertEqual(report["total_errors"], 2)
        self.assertEqual(report["total_warnings"], 0)
        results = report["results"]
        self.assertEqual([r["filename"] for r in results], [str(patch), str(broken), str(good)])
        self.assertEqual(results[0]["findings"][0]["rule_id"], IS_CUDA)
        self.assertTrue(results[1]["parse_error"])
        self.assertTrue(results[2]["ok"])

    def test_audit_files_counts_warnings_and_replaces_invalid_utf8(self):
        path = self.make_directory() / "warning.py"
        path.write_bytes(b"# \xff\n@torch._dynamo.disable\ndef f(): pass\n")
        report = mod.audit_files([path])
        self.assertEqual(report["files_ok"], 1)
        self.assertEqual(report["files_with_errors"], 0)
        self.assertEqual(report["total_errors"], 0)
        self.assertEqual(report["total_warnings"], 1)

    def test_empty_inputs(self):
        directory = self.make_directory()
        for paths in ([], directory.glob("*.py")):
            report = mod.audit_files(paths)
            self.assertEqual(report["files_scanned"], 0)
            self.assertEqual(report["files_ok"], 0)
            self.assertEqual(report["files_with_errors"], 0)
            self.assertEqual(report["total_errors"], 0)
            self.assertEqual(report["total_warnings"], 0)
            self.assertEqual(report["results"], [])

    def test_invalid_inputs_get_explicit_errors(self):
        with self.assertRaisesRegex(TypeError, "source"):
            mod.audit_source(b"pass")
        with self.assertRaisesRegex(TypeError, "filename"):
            mod.audit_source("pass", filename=None)
        with self.assertRaisesRegex(TypeError, "node"):
            mod.attribute_chain("torch")
        with self.assertRaisesRegex(TypeError, "ancestors"):
            mod.is_inside_function([None])
        with self.assertRaisesRegex(TypeError, "ancestors"):
            mod.is_inside_function("")
        with self.assertRaisesRegex(TypeError, "paths"):
            mod.audit_files("file.py")
        with self.assertRaisesRegex(TypeError, "Path"):
            mod.audit_files([None])
        with self.assertRaises(FileNotFoundError):
            mod.audit_files([self.make_directory() / "missing.py"])

    def test_deeply_nested_assignments_keep_exact_locations(self):
        source = (
            "if enabled:\n"
            "    with context():\n"
            "        try:\n"
            "            if ready:\n"
            "                with lock:\n"
            "                    torch._dynamo.config.cache_size_limit = 64\n"
            "                    sys.meta_path = [finder]\n"
            "        finally:\n"
            "            torch.Tensor.is_cuda = True\n"
        )
        result = mod.audit_source(source)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_count"], 3)
        self.assertEqual(
            [(f["line"], f["col"], f["rule_id"]) for f in result["findings"]],
            [(6, 20, CONFIG), (7, 20, IMPORT_HOOK), (9, 12, IS_CUDA)],
        )

    def test_class_methods_and_property_only_read_is_cuda(self):
        self.assert_clean(
            "class TensorView:\n"
            "    @property\n"
            "    def on_gpu(self):\n"
            "        return self.is_cuda\n"
            "    @classmethod\n"
            "    def accepts(cls, t):\n"
            "        return t.is_cuda\n"
            "    def same_device(self, t):\n"
            "        return self.is_cuda == t.is_cuda\n"
        )

    def test_setattr_requires_a_literal_is_cuda_name(self):
        self.assert_clean(
            'name = "is_cuda"\n'
            "setattr(torch.Tensor, name, True)\n"
            "def patch(t, attr):\n"
            "    setattr(t, attr, False)\n"
        )
        self.assert_single_error('setattr(torch.Tensor, "is_cuda", True)', IS_CUDA)

    def test_semicolon_separated_violations_keep_source_order(self):
        # The leading identifier takes two UTF-8 bytes in AST column offsets.
        source = (
            "\u03c0.is_cuda = True; torch._dynamo.reset = f; "
            "sys.path_hooks = []; t.is_cuda = False"
        )
        result = mod.audit_source(source)
        self.assertEqual(result["error_count"], 4)
        self.assertEqual(
            [(f["line"], f["col"], f["rule_id"]) for f in result["findings"]],
            [(1, 0, IS_CUDA), (1, 19, MONKEYPATCH), (1, 44, IMPORT_HOOK), (1, 65, IS_CUDA)],
        )
        self.assertEqual(mod.audit_source(source)["findings"], result["findings"])

    def test_crlf_file_preserves_physical_line_numbers(self):
        path = self.make_directory() / "windows.py"
        path.write_bytes(
            b"# header\r\n"
            b"\r\n"
            b"torch._dynamo.disable()\r\n"
            b"if enabled:\r\n"
            b"    torch.Tensor.is_cuda = True\r\n"
        )
        report = mod.audit_files([path])
        self.assertEqual(report["total_errors"], 1)
        self.assertEqual(report["total_warnings"], 1)
        result = report["results"][0]
        self.assertEqual(result["filename"], str(path))
        self.assertEqual(
            [(f["line"], f["col"], f["rule_id"]) for f in result["findings"]],
            [(3, 0, DISABLE_CALL), (5, 4, IS_CUDA)],
        )

    def test_import_hook_calls_in_expressions_evaluated_by_the_enclosing_scope(self):
        for source in (
            "def f(x=sys.meta_path.append(finder)): pass",
            "async def f(*, x=sys.path_hooks.insert(0, hook)): pass",
            "@wrap(sys.meta_path.append(finder))\ndef f(): pass",
            "class C(base(sys.meta_path.append(finder))): pass",
            "f = lambda x=sys.meta_path.append(finder): x",
            "items = (x for x in (sys.meta_path.append(finder) or hooks))",
        ):
            with self.subTest(source=source):
                self.assert_single_error(source, IMPORT_HOOK)
                nested = "def outer():\n    " + source.replace("\n", "\n    ")
                self.assert_clean(nested)
        self.assert_clean("items = (x for x in hooks if sys.meta_path.append(x))")
        self.assert_clean("items = [y for x in hooks for y in sys.meta_path.append(x)]")


if __name__ == "__main__":
    unittest.main()
