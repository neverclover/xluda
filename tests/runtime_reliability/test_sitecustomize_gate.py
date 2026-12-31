"""CPU-only tests for unified .pth / __init__ auto-enable env gates (ROADMAP P0.7)."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PY_DIR = ROOT / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from cuda_a770 import sitecustomize_installer as sci  # noqa: E402


def _run_pth_line(env: dict) -> int:
    """Execute the real generated single-line .pth import statement with a stub cuda_a770 in sys.modules."""
    content = sci._build_pth_content(None, False, True)
    lines = [ln for ln in content.splitlines() if ln.strip()]
    pth_line = [ln for ln in lines if ln.startswith("import ")][0]
    calls = []
    fake_mod = types.ModuleType("cuda_a770")
    fake_mod.enable = lambda *a, **kw: calls.append((a, kw)) or True
    with patch.dict(sys.modules, {"cuda_a770": fake_mod}), patch.dict(os.environ, env, clear=True):
        exec(pth_line, {"__builtins__": __builtins__})
    return len(calls)


class SiteCustomizeGateTests(unittest.TestCase):
    def test_pth_content_is_single_import_line_with_shebang_comment(self):
        content = sci._build_pth_content("A770", True, False)
        lines = content.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("#"))
        self.assertTrue(lines[1].startswith("import os; "))
        self.assertNotIn("\n", lines[1])

    def test_pth_gate_truth_table_12_combinations(self):
        # (env, expected_enable_calls)
        cases = [
            ({}, 1),
            ({"CUDA_A770_DISABLE": "1"}, 0),
            ({"CUDA_A770_DISABLE": "true"}, 0),
            ({"CUDA_A770_DISABLE": "YES"}, 0),
            ({"CUDA_A770_DISABLE": "on"}, 0),
            ({"CUDA_A770_DISABLE": "0"}, 1),
            ({"CUDA_A770_AUTO_ENABLE": "0"}, 0),
            ({"CUDA_A770_AUTO_ENABLE": "false"}, 0),
            ({"CUDA_A770_AUTO_ENABLE": "off"}, 0),
            ({"CUDA_A770_AUTO_ENABLE": "1"}, 1),
            ({"CUDA_A770_AUTO_ENABLE": "1", "CUDA_A770_DISABLE": "1"}, 0),
            ({"CUDA_A770_AUTO_ENABLE": "1", "CUDA_A770_DISABLE": "off"}, 1),
        ]
        for env, expected in cases:
            with self.subTest(env=env):
                self.assertEqual(_run_pth_line(env), expected)

    def test_init_py_auto_enable_gate_honors_disable_over_auto(self):
        init_src = (PY_DIR / "cuda_a770" / "__init__.py").read_text(encoding="utf-8")
        tree = ast.parse(init_src)
        # Find final If statement controlling enable()
        if_nodes = [n for n in tree.body if isinstance(n, ast.If)]
        self.assertTrue(if_nodes)
        cond = ast.unparse(if_nodes[-1].test)
        self.assertIn("_disable_raw", cond)
        self.assertIn("_auto_raw", cond)

        hook_stub = types.ModuleType("cuda_a770.hook")
        enabled_calls = []
        hook_stub.enable = lambda: enabled_calls.append(1) or None
        hook_stub.disable = lambda: None
        hook_stub.is_enabled = lambda: bool(enabled_calls)
        hook_stub.get_state = lambda: {}

        cases = [
            ({"CUDA_A770_AUTO_ENABLE": "1"}, 1),
            ({"CUDA_A770_AUTO_ENABLE": "1", "CUDA_A770_DISABLE": "1"}, 0),
            ({"CUDA_A770_AUTO_ENABLE": "1", "CUDA_A770_DISABLE": "true"}, 0),
            ({}, 0),
            ({"CUDA_A770_DISABLE": "1"}, 0),
        ]
        for env, exp in cases:
            enabled_calls.clear()
            fake_pkg_name = f"_test_cuda_a770_init_{abs(hash(str(env)))}"
            init_path = PY_DIR / "cuda_a770" / "__init__.py"
            code = compile(init_src, str(init_path), "exec")
            module_ns = {"__name__": fake_pkg_name, "__file__": str(init_path), "__package__": fake_pkg_name}
            with patch.dict(sys.modules, {"cuda_a770.hook": hook_stub, fake_pkg_name + ".hook": hook_stub}), \
                 patch.dict("os.environ", env, clear=True):
                # Patch relative import via pre-seeding fake package package path? Simpler: exec full module with custom __import__
                import builtins
                real_import = builtins.__import__

                def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
                    if level == 1 and name == "hook":
                        return hook_stub
                    return real_import(name, globals, locals, fromlist, level)

                with patch("builtins.__import__", side_effect=fake_import):
                    exec(code, module_ns)
            self.assertEqual(len(enabled_calls), exp, f"env={env}")


if __name__ == "__main__":
    unittest.main()
