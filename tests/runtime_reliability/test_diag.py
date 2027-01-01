"""CPU-only diagnostics tests using isolated inputs and subprocess environments."""

from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch


ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = ROOT / "python"
# Exercise the module alone here. Test package initialization in a fresh process.
spec = importlib.util.spec_from_file_location("diag", PYTHON_DIR / "cuda_a770" / "diag.py")
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)

REPORT_KEYS = {
    "schema_version", "python_version", "platform", "intel_driver_version",
    "cuda_compatibility", "pcie_link", "wddm_memory", "l0_driver_version",
    "oneapi_versions", "cc_profile", "target_sm", "non_default_cuda_a770_env",
    "provider_errors",
}


def _fake_token():
    return "-".join(("sk", "aB_1-x" * 3))


def _outputs(report):
    return diag.render_text(report) + "\n" + json.dumps(report, sort_keys=True)


class RedactionTests(unittest.TestCase):
    def test_sensitive_names_even_for_short_or_empty_values(self):
        fake_secret = "".join(("~", "!"))
        names = ["KEY", "tOkEn", "secret", "PaSSword", "PASSWD", "creDentialS"]
        env = {"CUDA_A770_" + name + "_ID": fake_secret for name in names}
        env["CUDA_A770_EMPTY_KEY"] = ""
        report = diag.collect_report(env=env, providers={})
        out = _outputs(report)
        self.assertTrue(fake_secret not in out)
        values = report["non_default_cuda_a770_env"]
        self.assertEqual(list(values), sorted(env))
        self.assertTrue(all(value == "<REDACTED>" for value in values.values()))
        self.assertTrue(all(value is fake_secret for value in list(env.values())[:-1]))

    def test_text_renderer_protects_caller_supplied_data(self):
        fake_secret = "bb" + "c" * 30
        token = _fake_token()
        report = {
            "non_default_cuda_a770_env": {"CUDA_A770_SECRET": fake_secret},
            "oneapi_versions": {"runtime": token},
        }
        out = diag.render_text(report)
        self.assertTrue(fake_secret not in out)
        self.assertTrue(token not in out)
        self.assertIn("  CUDA_A770_SECRET=<REDACTED>", out)

    def test_sensitive_values_do_not_need_string_conversion(self):
        value = Mock()
        value.__str__ = Mock(side_effect=ValueError)
        result = diag.redact_env({"key": value, 42: 7, "Z": None})
        self.assertEqual(list(result), ["42", "Z", "key"])
        self.assertEqual(result["42"], "7")
        self.assertEqual(result["Z"], "None")
        self.assertEqual(result["key"], "<REDACTED>")
        value.__str__.assert_not_called()

    def test_embedded_tokens_in_ordinary_variables(self):
        fake_secret = _fake_token()
        name = "CUDA_A770_COMMENT"
        env = {name: f"first {fake_secret}, second {fake_secret}."}
        report = diag.collect_report(env=env, providers={})
        out = _outputs(report)
        self.assertTrue(fake_secret not in out)
        self.assertIn(f"  {name}=first <REDACTED>, second <REDACTED>.", out)
        self.assertTrue(fake_secret in env[name])

    def test_token_length_boundary(self):
        prefix = "sk" + "-"
        fake_secret = prefix + "A_0" * 2
        out = diag.redact_text(fake_secret)
        self.assertTrue(fake_secret not in out)
        self.assertTrue(out == diag.REDACTED)
        short = prefix + "a" * 5
        self.assertTrue(diag.redact_text(short) == short)

    def test_separate_armored_blocks_preserve_intervening_text(self):
        begin = "-" * 5 + "BEGIN " + "SAMPLE DATA" + "-" * 5
        end = "-" * 5 + "END " + "SAMPLE DATA" + "-" * 5
        fake_secret = "aa" + "b" * 30
        block = "\r\n".join((begin, fake_secret, "more data", end))
        out = diag.redact_text(f"before {block} between {block} after")
        self.assertTrue(fake_secret not in out)
        self.assertTrue(out == "before <REDACTED> between <REDACTED> after")

    def test_unclosed_armor_masks_only_opening_line(self):
        begin = "-" * 5 + "BEGIN " + "SAMPLE" + "-" * 5
        out = diag.redact_text(begin + "\nkeep this line")
        self.assertTrue(out == "<REDACTED>\nkeep this line")

    def test_invalid_input_types(self):
        with self.assertRaises(TypeError):
            diag.redact_text(b"data")
        with self.assertRaises(TypeError):
            diag.render_text([])
        with self.assertRaises(TypeError):
            diag.collect_report(env={}, providers={}, now_iso=123)


class ReportTests(unittest.TestCase):
    def test_empty_inputs_are_isolated(self):
        ambient = {"CUDA_A770_CC_PROFILE": "ambient", "CUDA_A770_PTX_TARGET_SM": "75"}
        with patch.object(diag, "os", environ=ambient):
            report = diag.collect_report(env={}, providers={})
        self.assertEqual(report.keys(), REPORT_KEYS)
        self.assertEqual(report["schema_version"], 1)
        self.assertIsInstance(report["platform"], str)
        self.assertIsInstance(report["python_version"], str)
        self.assertEqual(report["non_default_cuda_a770_env"], {})
        self.assertEqual(report["cc_profile"], "auto")
        self.assertEqual(report["target_sm"], 86)
        self.assertEqual(report["provider_errors"], {})
        for field in ("intel_driver_version", "pcie_link", "wddm_memory",
                      "l0_driver_version", "oneapi_versions"):
            self.assertIsNone(report[field])
        self.assertIn("Intel driver: N/A", diag.render_text(report))

    def test_documented_defaults_and_sorted_overrides(self):
        env = {
            "CUDA_A770_ESIMD_L0": 1,
            "CUDA_A770_ESIMD_NATIVE_LAUNCH": "1",
            "CUDA_A770_OPS_FAST_DISPATCH": "1",
            "CUDA_A770_DECODE_FAST_PATH": "auto",
            "CUDA_A770_ESIMD_GEMV_OPT": "1",
            "CUDA_A770_ESIMD_LN_OPT": "1",
            "CUDA_A770_ESIMD_SWIGLU_OPT": "1",
            "CUDA_A770_ESIMD_ROW_ABSMAX": "1",
            "CUDA_A770_ESIMD_INT8_GEMV": "1",
            "CUDA_A770_UNSET": None,
            "CUDA_A770_CC_PROFILE": None,
            "CUDA_A770_PTX_TARGET_SM": None,
            "OTHER": "ignore",
        }
        initial = diag.collect_report(env=env, providers={})
        self.assertEqual(initial["non_default_cuda_a770_env"], {})
        self.assertEqual(initial["cc_profile"], "auto")
        self.assertEqual(initial["target_sm"], 86)
        env.update(
            CUDA_A770_ZZZ="", CUDA_A770_ESIMD_L0=0, CUDA_A770_DECODE_FAST_PATH="off",
            CUDA_A770_CC_PROFILE="auto", CUDA_A770_PTX_TARGET_SM=86,
        )
        report = diag.collect_report(env=env, providers={})
        expected = [
            ("CUDA_A770_DECODE_FAST_PATH", "off"),
            ("CUDA_A770_ESIMD_L0", "0"),
            ("CUDA_A770_ZZZ", ""),
        ]
        self.assertEqual(list(report["non_default_cuda_a770_env"].items()), expected)
        lines = [s for s in diag.render_text(report).splitlines() if s.startswith("  CUDA_")]
        self.assertEqual(lines, [f"  {k}={v}" for k, v in expected])

    def test_profile_and_target_types(self):
        env = {"CUDA_A770_CC_PROFILE": 89, "CUDA_A770_PTX_TARGET_SM": "080"}
        report = diag.collect_report(env=env, providers={})
        self.assertEqual(report["cc_profile"], "89")
        self.assertEqual(report["target_sm"], 80)
        env["CUDA_A770_PTX_TARGET_SM"] = "custom"
        report = diag.collect_report(env=env, providers={})
        self.assertEqual(report["target_sm"], "custom")
        self.assertIn("target_sm: custom", diag.render_text(report))

    def test_string_fields_are_redacted_in_both_formats(self):
        fake_secret = _fake_token()
        env = {"CUDA_A770_CC_PROFILE": fake_secret, "CUDA_A770_PTX_TARGET_SM": fake_secret}
        report = diag.collect_report(env=env, providers={}, now_iso=fake_secret)
        out = _outputs(report)
        self.assertTrue(fake_secret not in out)
        for field in ("cc_profile", "target_sm", "generated_at"):
            self.assertTrue(report[field] == "<REDACTED>")

    def test_cuda_compatibility_is_explicit(self):
        report = diag.collect_report(env={}, providers={"intel_driver": lambda: "32.0.101.9150"})
        compat = report["cuda_compatibility"]
        self.assertIs(compat["is_emulated_cuda_label"], True)
        self.assertEqual(compat["driver_version"], "551.61")
        self.assertEqual(compat["cuda_runtime_version"], "12.4")
        text = diag.render_text(report)
        self.assertIn("Intel driver: 32.0.101.9150", text)
        self.assertIn("compatibility labels, not NVIDIA GPU hardware", text)

    def test_default_probes_read_only_the_display_driver(self):
        registry = MagicMock()
        registry.QueryValueEx.return_value = ("32.0.101.9150", 1)
        providers = diag._default_providers()
        self.assertEqual(
            providers.keys(), {"intel_driver", "pcie_link", "wddm", "l0_driver", "oneapi"}
        )
        with patch.dict(sys.modules, winreg=registry):
            self.assertEqual(providers["intel_driver"](), "32.0.101.9150")
            registry.OpenKey.assert_called_once_with(
                registry.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Class"
                r"\{4d36e968-e325-11ce-bfc1-08002be10318}\0000",
            )
            key = registry.OpenKey.return_value.__enter__.return_value
            registry.QueryValueEx.assert_called_once_with(key, "DriverVersion")
            registry.OpenKey.side_effect = PermissionError
            self.assertIsNone(providers["intel_driver"]())
        for name in ("pcie_link", "wddm", "l0_driver", "oneapi"):
            self.assertIsNone(providers[name]())

    def test_available_measurements_and_unknown_provider(self):
        ignored = Mock()
        providers = {
            "pcie_link": lambda: {"speed_gt_s": 16, "width": 16},
            "wddm": lambda: {"budget_bytes": 4096, "usage_bytes": 128},
            "l0_driver": lambda: "1.2.3",
            "oneapi": lambda: {"compiler": "2026.1", "runtime": "2026.0"},
            "unknown": ignored,
        }
        report = diag.collect_report(env={}, providers=providers)
        ignored.assert_not_called()
        self.assertEqual(report.keys(), REPORT_KEYS)
        self.assertEqual(report["provider_errors"], {})
        self.assertEqual(report["pcie_link"], {"speed_gt_s": 16, "width": 16})
        self.assertEqual(report["wddm_memory"], {"budget_bytes": 4096, "usage_bytes": 128})
        self.assertEqual(report["l0_driver_version"], "1.2.3")
        self.assertEqual(report["oneapi_versions"]["compiler"], "2026.1")
        text = diag.render_text(report)
        for label in ("PCIe", "WDDM", "4096", "128", "L0", "1.2.3", "oneAPI", "2026.1"):
            self.assertIn(label, text)

    def test_probe_exception_keeps_class_only_and_other_probes_run(self):
        fake_secret = "cc" + "d" * 30

        def fail():
            raise PermissionError(fake_secret)

        providers = {"intel_driver": fail, "pcie_link": lambda: None, "l0_driver": lambda: "2"}
        report = diag.collect_report(env={}, providers=providers)
        out = _outputs(report)
        self.assertTrue(fake_secret not in out)
        self.assertIsNone(report["intel_driver_version"])
        self.assertIsNone(report["pcie_link"])
        self.assertEqual(report["l0_driver_version"], "2")
        self.assertEqual(report["provider_errors"], {"intel_driver": "PermissionError"})
        self.assertIn("intel_driver: PermissionError", diag.render_text(report))

    def test_nested_provider_strings_are_sanitized_without_mutation(self):
        fake_secret = _fake_token()
        data = {"details": [{"note": f"v={fake_secret}", "count": 5}], fake_secret: True}
        providers = {"oneapi": lambda: data, "intel_driver": lambda: fake_secret}
        report = diag.collect_report(env={}, providers=providers)
        out = _outputs(report)
        self.assertTrue(fake_secret not in out)
        self.assertTrue(fake_secret in data["details"][0]["note"])
        self.assertTrue(report["intel_driver_version"] == "<REDACTED>")
        details = report["oneapi_versions"]["details"]
        self.assertTrue(details == [{"note": "v=<REDACTED>", "count": 5}])

    def test_deterministic_json_and_opt_in_timestamp(self):
        env = {"CUDA_A770_CC_PROFILE": "custom"}
        providers = {"oneapi": lambda: {"runtime": "1.0"}}
        first = diag.collect_report(env=env, providers=providers)
        second = diag.collect_report(env=env, providers=providers)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertTrue("generated_at" not in first)
        stamp = "2027-01-01T00:00:00Z"
        dated = diag.collect_report(env=env, providers=providers, now_iso=stamp)
        self.assertEqual(dated["generated_at"], stamp)
        self.assertIn(stamp, diag.render_text(dated))


class CliTests(unittest.TestCase):
    def _child_env(self):
        names = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC")
        env = {name: os.environ[name] for name in names if name in os.environ}
        env.update(
            PYTHONPATH=str(PYTHON_DIR),
            CUDA_A770_DISABLE="1",
            PYTHONDONTWRITEBYTECODE="1",
            TEMP=r"G:\xluda-esimd\tmp",
            TMP=r"G:\xluda-esimd\tmp",
        )
        return env

    def _run(self, args, env):
        return subprocess.run(
            [sys.executable, "-B", *args], cwd=ROOT, env=env, capture_output=True,
            encoding="utf-8", timeout=30,
        )

    def test_json_cli(self):
        fake_secret = "aa" + "b" * 30
        env = self._child_env()
        env["CUDA_A770_EXTRA_TOKEN"] = fake_secret
        result = self._run(["-X", "utf8", "-m", "cuda_a770.diag", "--json"], env)
        self.assertEqual(result.returncode, 0)
        self.assertTrue(fake_secret not in result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertIsInstance(report, dict)
        self.assertEqual(report.keys(), REPORT_KEYS)
        overrides = report["non_default_cuda_a770_env"]
        self.assertTrue(overrides["CUDA_A770_EXTRA_TOKEN"] == "<REDACTED>")

    def test_default_text_cli(self):
        env = self._child_env()
        fake_secret = _fake_token()
        env["CUDA_A770_NOTE"] = fake_secret
        result = self._run(["-X", "utf8", "-m", "cuda_a770.diag"], env)
        self.assertEqual(result.returncode, 0)
        self.assertTrue(fake_secret not in result.stdout + result.stderr)
        self.assertIn("  CUDA_A770_NOTE=<REDACTED>", result.stdout)
        self.assertIn("compatibility labels", result.stdout)

    def test_import_does_not_load_torch(self):
        code = (
            f"import sys; sys.path.insert(0, {str(PYTHON_DIR)!r}); "
            "import cuda_a770.diag; assert 'torch' not in sys.modules; print('OK')"
        )
        result = self._run(["-c", code], self._child_env())
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "OK")


class BoundaryTests(unittest.TestCase):
    def test_many_tokens_on_one_line_keep_all_separators(self):
        first = _fake_token()
        second = "-".join(("sk", "Q_9" * 2))
        pairs = 2048
        line = " | ".join([f"{first},{second}"] * pairs)
        out = diag.redact_text(line)
        self.assertTrue(first not in out)
        self.assertTrue(second not in out)
        self.assertTrue(out == " | ".join(["<REDACTED>,<REDACTED>"] * pairs))

    def test_multiline_armor_with_large_body_and_mixed_line_endings(self):
        begin = "-" * 5 + "BEGIN " + "SAMPLE" + "-" * 5
        end = "-" * 5 + "END " + "SAMPLE" + "-" * 5
        fake_secret = "ab" + "c" * 30
        body = (fake_secret + "\r\n") * 2048
        out = diag.redact_text(f"before\n{begin}\r\n{body}{end}\nafter")
        self.assertTrue(fake_secret not in out)
        self.assertTrue(out == "before\n<REDACTED>\nafter")

    def test_unclosed_armor_only_removes_header_with_its_trailing_text(self):
        begin = "-" * 5 + "BEGIN " + "INCOMPLETE" + "-" * 5
        fake_secret = "xy" + "z" * 20
        source = f"first\r\n{begin} {fake_secret}\r\nsecond\nthird"
        out = diag.redact_text(source)
        self.assertTrue(fake_secret not in out)
        self.assertTrue(out == "first\r\n<REDACTED>\r\nsecond\nthird")

    def test_redact_env_preserves_nested_input(self):
        fake_secret = _fake_token()
        env = {"NOTE": [1, {"message": fake_secret}], "PaSSwd": {"data": [2, 3]}, 8: 9}
        before = deepcopy(env)
        result = diag.redact_env(env)
        self.assertIsNot(result, env)
        self.assertTrue(env == before)
        self.assertEqual(list(result), ["8", "NOTE", "PaSSwd"])
        out = json.dumps(result)
        self.assertTrue(fake_secret not in out)
        self.assertIn("<REDACTED>", result["NOTE"])
        self.assertTrue(result["PaSSwd"] == "<REDACTED>")

    def test_default_comparison_is_case_and_whitespace_sensitive(self):
        """Only the exact documented string is omitted, without stripping or folding."""
        name = "CUDA_A770_DECODE_FAST_PATH"
        default = diag.DOCUMENTED_DEFAULTS[name]
        for value in (default, default.upper(), " " + default, default + " ", default + "\t"):
            with self.subTest(value=value):
                report = diag.collect_report(env={name: value}, providers={})
                expected = {} if value == default else {name: value}
                self.assertEqual(report["non_default_cuda_a770_env"], expected)

    def test_empty_and_unparseable_target_preserve_the_input_string(self):
        name = "CUDA_A770_PTX_TARGET_SM"
        for value in ("", "  ", "sm_86", "8.6", "  unknown  "):
            with self.subTest(value=value):
                report = diag.collect_report(env={name: value}, providers={})
                self.assertIsInstance(report["target_sm"], str)
                self.assertEqual(report["target_sm"], value)
                self.assertEqual(report["non_default_cuda_a770_env"][name], value)

    def test_main_json_direct_call_with_isolated_defaults(self):
        fake_secret = "de" + "f" * 30
        env = {"CUDA_A770_API_KEY": fake_secret, "CUDA_A770_CC_PROFILE": "自定义"}
        providers = {"oneapi": lambda: {"compiler": "1.0"}}
        stdout = StringIO()
        with (
            patch.object(diag, "os", environ=env),
            patch.object(diag, "_default_providers", return_value=providers),
            redirect_stdout(stdout),
        ):
            status = diag.main(["--json"])
        self.assertEqual(status, 0)
        out = stdout.getvalue()
        self.assertTrue(fake_secret not in out)
        report = json.loads(out)
        self.assertIsInstance(report, dict)
        self.assertEqual(report.keys(), REPORT_KEYS)
        self.assertEqual(report["cc_profile"], "自定义")
        self.assertEqual(report["oneapi_versions"], {"compiler": "1.0"})
        overrides = report["non_default_cuda_a770_env"]
        self.assertTrue(overrides["CUDA_A770_API_KEY"] == "<REDACTED>")

    def test_render_text_accepts_null_sections(self):
        for section in ("cuda_compatibility", "non_default_cuda_a770_env", "provider_errors"):
            with self.subTest(section=section):
                report = diag.collect_report(env={}, providers={})
                report[section] = None
                text = diag.render_text(report)
                self.assertIn("Intel driver: N/A", text)
                self.assertIn("WDDM local memory (budget/usage): N/A", text)
                self.assertIn("  (none)", text)
                if section == "cuda_compatibility":
                    self.assertIn("CUDA driver: N/A", text)
                    self.assertIn("CUDA runtime: N/A", text)

    def test_render_text_treats_null_versions_like_missing_versions(self):
        report = diag.collect_report(env={}, providers={})
        report["cuda_compatibility"].update(driver_version=None, cuda_runtime_version=None)
        text = diag.render_text(report)
        self.assertIn("CUDA driver: N/A", text)
        self.assertIn("CUDA runtime: N/A", text)


if __name__ == "__main__":
    unittest.main()
