"""CPU-only tests for the opt-in Dynamo helpers."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
TORCH_BEFORE = sys.modules.get("torch")

# Keep discovery independent of PYTHONPATH and any auto-enable setting in the
# parent process. The isolated subprocess below exercises the real package import.
spec = importlib.util.spec_from_file_location(
    "_dynamo_helpers", PYTHON_ROOT / "cuda_a770" / "_dynamo_helpers.py"
)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


class FakeDevice:
    def __init__(self, index):
        self.type = "xpu"
        self.index = index


class EvilObj:
    def __getattr__(self, name):
        raise RuntimeError(name)


class DynamoHelpersTests(unittest.TestCase):
    def tearDown(self):
        self.assertIs(sys.modules.get("torch"), TORCH_BEFORE)

    def test_normalize_device_index(self):
        cases = [
            (0, 0), (3, 3), (-1, 0), (None, 0),
            ("cuda", 0), ("cuda:0", 0), (" CUDA:2 ", 2),
            ("xpu", 0), ("xpu:4", 4), ("musa:1", 1),
            (FakeDevice(index=2), 2), (FakeDevice(index=None), 0),
        ]
        for device, expected in cases:
            with self.subTest(device=device):
                result = helpers.normalize_device_index(device)
                self.assertIs(type(result), int)
                self.assertEqual(result, expected)
        for device in (None, -1, " XPU ", FakeDevice(None)):
            with self.subTest(device=device, default_index=7):
                self.assertEqual(helpers.normalize_device_index(device, 7), 7)

    def test_invalid_devices(self):
        for device in ("cuda:abc", "cuda:-2", "cuda:1x", "cuda:0junk", "cuda:", "cuda:1:2"):
            with self.subTest(device=device), self.assertRaises(ValueError):
                helpers.normalize_device_index(device)
        for device in (object(), [], FakeDevice("2")):
            with self.subTest(device=device), self.assertRaises(TypeError):
                helpers.normalize_device_index(device)

    def test_wrapper_delegates_only_recognized_devices(self):
        underlying = Mock(return_value=99)
        wrapper = helpers.make_get_device_index_fn(underlying)
        self.assertEqual(wrapper.__name__, "_get_device_index")
        self.assertEqual(wrapper.__module__, helpers.__name__)
        for device in (None, 2, "cuda:1", FakeDevice(3)):
            with self.subTest(device=device):
                self.assertEqual(wrapper(device), 99)
                underlying.assert_called_with(device)
        underlying.reset_mock()
        with self.assertRaises(TypeError):
            wrapper(object())
        with self.assertRaises(ValueError):
            wrapper("cuda:0junk")
        underlying.assert_not_called()

    def test_wrapper_fallback(self):
        self.assertEqual(helpers.make_get_device_index_fn(default_index=5)(), 5)
        wrapper = helpers.make_get_device_index_fn(Mock(side_effect=RuntimeError), 6)
        self.assertEqual(wrapper("cuda:3"), 3)
        self.assertEqual(wrapper(FakeDevice(None)), 6)
        self.assertEqual(wrapper(), 6)
        self.assertEqual(helpers.make_get_device_index_fn(lambda d: None)("xpu:4"), 4)

    def test_wrapper_propagates_interrupts(self):
        for error in (KeyboardInterrupt(), SystemExit()):
            wrapper = helpers.make_get_device_index_fn(Mock(side_effect=error))
            with self.subTest(error=error), self.assertRaises(type(error)) as raised:
                wrapper("xpu")
            self.assertIs(raised.exception, error)

    def test_device_alias(self):
        cases = [
            (None, "xpu"), ("cuda", "xpu"), ("cuda:0", "xpu:0"),
            (" CUDA:2 ", "xpu:2"), ("xpu", "xpu"), (" XPU:03 ", "xpu:3"),
            ("cpu", "cpu"), ("musa:1", "musa:1"),
        ]
        alias = helpers.build_non_mutating_device_alias
        for device, expected in cases:
            with self.subTest(device=device):
                self.assertEqual(alias(device), expected)
        self.assertEqual(alias("cuda:3", target_type="musa"), "musa:3")
        self.assertEqual(alias("musa:1", map_all=True), "xpu:1")
        self.assertEqual(alias("xpu", target_type="musa", map_all=True), "musa")
        self.assertEqual(alias("cpu", map_all=True), "cpu")
        with self.assertRaises(ValueError):
            alias("cuda:0junk")
        with self.assertRaises(ValueError):
            alias("cuda", target_type="xpu:2")

    def test_report_is_read_only(self):
        probe = Mock(return_value=False)
        module = SimpleNamespace(
            __version__=123, xpu=None, cuda=SimpleNamespace(is_available=probe)
        )
        before = {name: id(value) for name, value in vars(module).items()}
        report = helpers.build_compatibility_report(module, eager_first=False)
        self.assertEqual(report, {
            "torch_version": "123",
            "has_xpu_attr": True,
            "cuda_available_attr": True,
            "compile_mode": "custom_ops",
            "dynamo_policy": "minimal_non_lying_no_is_cuda_spoof",
            "supports_tensor_is_cuda_override": False,
        })
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertEqual({name: id(value) for name, value in vars(module).items()}, before)
        self.assertIs(module.cuda.is_available, probe)
        probe.assert_not_called()

    def test_report_handles_failing_attributes(self):
        for module in (
            EvilObj(),
            SimpleNamespace(cuda=EvilObj()),
            SimpleNamespace(cuda=SimpleNamespace(is_available=True)),
            SimpleNamespace(),
        ):
            before = vars(module).copy()
            with self.subTest(module=module):
                report = helpers.build_compatibility_report(module)
                self.assertEqual(json.loads(json.dumps(report)), {
                    "torch_version": "unknown",
                    "has_xpu_attr": False,
                    "cuda_available_attr": False,
                    "compile_mode": "eager_first",
                    "dynamo_policy": "minimal_non_lying_no_is_cuda_spoof",
                    "supports_tensor_is_cuda_override": False,
                })
                self.assertEqual(vars(module), before)

    def test_patch_restores_on_error(self):
        original, replacement = object(), object()
        target = SimpleNamespace(attr=original)
        with self.assertRaisesRegex(RuntimeError, "inside block"):
            with helpers.temporary_patch_context(target, "attr", replacement) as value:
                self.assertIs(value, replacement)
                self.assertIs(target.attr, replacement)
                raise RuntimeError("inside block")
        self.assertIs(target.attr, original)

    def test_patch_removes_new_attribute(self):
        target = SimpleNamespace()
        with helpers.temporary_patch_context(target, "attr", 42):
            self.assertEqual(target.attr, 42)
        self.assertFalse(hasattr(target, "attr"))

    def test_patch_removes_new_attribute_on_interrupt(self):
        target = SimpleNamespace()
        with self.assertRaises(KeyboardInterrupt):
            with helpers.temporary_patch_context(target, "attr", None):
                raise KeyboardInterrupt
        self.assertFalse(hasattr(target, "attr"))

    def test_nested_patches(self):
        target = SimpleNamespace(attr=None)
        with helpers.temporary_patch_context(target, "attr", "outer"):
            with helpers.temporary_patch_context(target, "attr", "inner"):
                self.assertEqual(target.attr, "inner")
            self.assertEqual(target.attr, "outer")
        self.assertIsNone(target.attr)

    def test_package_import_does_not_load_torch(self):
        # cuda_a770.__init__ calls enable() only when CUDA_A770_AUTO_ENABLE=1.
        child_env = os.environ.copy()
        child_env.pop("CUDA_A770_AUTO_ENABLE", None)
        child_env.pop("PYTHONHOME", None)
        child_env.pop("PYTHONPATH", None)
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(PYTHON_ROOT)!r}); "
            "import cuda_a770._dynamo_helpers as m; "
            "assert not sys.modules['cuda_a770'].is_enabled(); "
            "print('torch' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            env=child_env, capture_output=True, text=True, check=True,
        )
        self.assertEqual(result.stdout.splitlines()[-1], "False")

    def test_alias_map_all_matrix(self):
        # Input, target, and expected results with map_all disabled and enabled.
        cases = [
            (None, " XPU ", "xpu", "xpu"),
            (" CUDA:007 ", "xpu", "xpu:7", "xpu:7"),
            ("\tXpU:03\n", " XpU ", "xpu:3", "xpu:3"),
            (" MuSa:02 ", "xpu", " MuSa:02 ", "xpu:2"),
            ("musa", "xpu", "musa", "xpu"),
            ("XPU:4", " MUSA ", "XPU:4", "musa:4"),
            ("cuda", "musa", "musa", "musa"),
            (" CPU:0 ", "xpu", " CPU:0 ", " CPU:0 "),
        ]
        for device, target, selective, all_gpu in cases:
            for map_all, expected in ((False, selective), (True, all_gpu)):
                with self.subTest(device=device, target=target, map_all=map_all):
                    result = helpers.build_non_mutating_device_alias(
                        device, target_type=target, map_all=map_all
                    )
                    self.assertEqual(result, expected)

    def test_alias_rejects_malformed_strings_in_both_modes(self):
        for device in ("cuda:1:2", " CUDA::2 ", "xpu: 3", "musa:1:2", "cuda :1"):
            for map_all in (False, True):
                with self.subTest(device=device, map_all=map_all):
                    with self.assertRaises(ValueError):
                        helpers.build_non_mutating_device_alias(device, map_all=map_all)

    def test_boolean_indices_return_plain_integers(self):
        for value, expected in ((False, 0), (True, 1)):
            for device in (value, FakeDevice(value)):
                with self.subTest(device=device):
                    index = helpers.normalize_device_index(device, default_index=7)
                    self.assertIs(type(index), int)
                    self.assertEqual(index, expected)

    def test_wrapper_converts_results_and_falls_back_on_conversion_error(self):
        cases = [
            (" 0042 ", 42), (3.75, 3), (False, 0),
            ("invalid", 8), (object(), 8), (float("inf"), 8),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                underlying = Mock(return_value=value)
                resolve = helpers.make_get_device_index_fn(underlying, default_index=6)
                result = resolve("cuda:8")
                self.assertIs(type(result), int)
                self.assertEqual(result, expected)
                underlying.assert_called_once_with("cuda:8")

    def test_patch_read_only_property_leaves_state_intact(self):
        class ReadOnly:
            @property
            def index(self):
                return self._index

        target = ReadOnly()
        target._index = object()
        before = vars(target).copy()
        with self.assertRaises(AttributeError):
            with helpers.temporary_patch_context(target, "index", 4):
                self.fail("a read-only property must reject the patch before entry")
        self.assertEqual(vars(target), before)
        self.assertIs(target.index, before["_index"])

    def test_patch_repeatedly_reveals_inherited_attribute(self):
        class Device:
            index = 0

        target = Device()
        for index in range(128):
            Device.index = index
            with helpers.temporary_patch_context(target, "index", -1):
                with helpers.temporary_patch_context(target, "index", -2):
                    self.assertEqual(target.index, -2)
                self.assertEqual(target.index, -1)
            self.assertNotIn("index", vars(target))
            self.assertEqual(target.index, index)

    def test_patch_preserves_staticmethod_binding(self):
        class Backend:
            @staticmethod
            def get_index():
                return 7

        original = vars(Backend)["get_index"]
        with helpers.temporary_patch_context(Backend, "get_index", None):
            self.assertIsNone(Backend.get_index)
        self.assertIs(vars(Backend)["get_index"], original)
        self.assertEqual(Backend().get_index(), 7)

    def test_patch_restores_slot_and_writable_property(self):
        class Device:
            __slots__ = ("_index",)

            @property
            def index(self):
                return self._index

            @index.setter
            def index(self, value):
                self._index = value

        target = Device()
        target.index = 3
        for name in ("index", "_index"):
            with self.subTest(name=name):
                with helpers.temporary_patch_context(target, name, 9):
                    self.assertEqual(target.index, 9)
                self.assertEqual(target.index, 3)


if __name__ == "__main__":
    unittest.main()
