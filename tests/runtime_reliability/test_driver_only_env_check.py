"""Offline tests for the driver-only child environment and preflight audit."""

import importlib.util
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/driver_only_env_check.py"
spec = importlib.util.spec_from_file_location("_p06_driver_only_env_check", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


BIN = "C:/App/bin"
SYSTEM = "C:/Windows/System32"
COMPILER = "C:/Program Files (x86)/Intel/oneAPI/compiler/2025.0/windows/bin"
TOOLS = "C:/Tools/MyBin"
NVRTC = "CUDA_A770_NVRTC_CLANGXX"
MISSING = r"G:\xluda-esimd\tmp\__nonexistent_clangxx_for_fallback_test.exe"


class DriverOnlyEnvTests(unittest.TestCase):
    def test_compiler_directory_patterns(self):
        self.assertTrue(mod.looks_like_compiler_dir(COMPILER))
        self.assertTrue(mod.is_compiler_path_entry(COMPILER))
        self.assertFalse(mod.looks_like_compiler_dir(SYSTEM))
        self.assertFalse(mod.is_compiler_path_entry(SYSTEM))
        self.assertTrue(mod.looks_like_compiler_dir(r"D:\OneAPI\Compiler\latest\lib"))
        self.assertTrue(mod.looks_like_compiler_dir("D:/Intel/oneAPI/tbb/latest/bin"))
        self.assertTrue(mod.looks_like_compiler_dir("D:/oneAPI/mkl/2025/bin/intel64"))
        self.assertTrue(mod.looks_like_compiler_dir("D:/SDK/compiler/bin/"))
        self.assertTrue(mod.looks_like_compiler_dir("D:/SDK/compiler/v2/bin64"))
        self.assertTrue(mod.looks_like_compiler_dir("D:/SDK/compiler/v2/lib/clang"))
        self.assertFalse(mod.looks_like_compiler_dir("D:/SDK/precompiler/bin"))
        self.assertFalse(mod.looks_like_compiler_dir("D:/SDK/compiler/bin-tools"))

    def test_executable_basenames_are_case_insensitive(self):
        self.assertTrue(mod.is_compiler_path_entry(TOOLS, dir_entries=["icpx.exe"]))
        self.assertTrue(mod.is_compiler_path_entry(TOOLS, dir_entries=["CL.EXE"]))
        self.assertFalse(mod.is_compiler_path_entry(TOOLS, dir_entries=["mytool.exe"]))
        self.assertFalse(mod.is_compiler_path_entry(TOOLS, dir_entries=["clang.exe.old"]))
        self.assertEqual(mod.DEFAULT_COMPILER_NAMES, (
            "clang++.exe", "clang.exe", "icpx.exe", "icx.exe", "icpx-cl.exe",
            "dpcpp.exe", "cl.exe", "link.exe", "ocloc.exe", "nvcc.exe",
        ))

    def test_build_filters_compilers_and_preserves_base(self):
        cuda = r"D:\CUDA\Bin"
        base = {
            "PATH": ";".join([SYSTEM, COMPILER, cuda, TOOLS, "D:/oneapi/mkl/latest/bin"]),
            "TMP": "C:/old", "TEMP": "C:/other", NVRTC: "clang++.exe",
            "CUDA_A770_COMFY_DIR": "C:/Comfy", "CXXFLAGS": "-O2", "CFLAGS": "-g",
        }
        original = base.copy()
        snapshot = {"d:/cuda/bin": ["NVCC.EXE"], TOOLS: ["mytool.exe"]}
        override = r"G:\xluda-esimd\tmp\missing-test-compiler.exe"
        child = mod.build_isolated_env(
            base, bin_dir=BIN, dir_snapshot=snapshot, nonexistent_clangxx=override
        )
        self.assertIsNot(child, base)
        self.assertEqual(base, original)
        self.assertEqual(child["PATH"], f"{BIN};{SYSTEM};{TOOLS}")
        self.assertNotIn(COMPILER, child["PATH"])
        self.assertNotIn(cuda, child["PATH"])
        self.assertEqual(child["TEMP"], r"G:\xluda-esimd\tmp")
        self.assertEqual(child["TMP"], r"G:\xluda-esimd\tmp")
        self.assertEqual(child[NVRTC], override)
        self.assertEqual(child["CUDA_A770_COMFY_DIR"], "C:/Comfy")
        self.assertEqual(child["CXXFLAGS"], "-O2")
        self.assertEqual(child["CFLAGS"], "-g")

    def test_no_snapshot_uses_only_paths_and_preserves_requested_temp(self):
        base = {"Path": f'{TOOLS};"c:\\app\\BIN\\";;{COMPILER}', "TEMP": "D:/tmp"}
        child = mod.build_isolated_env(base, bin_dir=BIN, preserve_temp=True)
        self.assertEqual(child["PATH"], f"{BIN};{TOOLS}")
        self.assertEqual(child[NVRTC], MISSING)
        self.assertEqual(child["TEMP"], "D:/tmp")
        self.assertEqual(child["TMP"], r"G:\xluda-esimd\tmp")
        self.assertNotIn("LIB", child)
        self.assertNotIn("INCLUDE", child)

    def test_protected_directories_survive_but_remain_auditable(self):
        root_bin = "D:/Win/Compiler/bin"
        base = {
            "SystemRoot": r"D:\WIN",
            "PATH": f"{SYSTEM};{root_bin};D:/Windows/Compiler/bin",
        }
        snapshot = {r"c:\WINDOWS\system32": ["cl.exe"]}
        child = mod.build_isolated_env(base, bin_dir=BIN, dir_snapshot=snapshot)
        self.assertEqual(child["PATH"], f"{BIN};{SYSTEM};{root_bin}")
        audit = mod.audit_isolated_env(child, snapshot)
        self.assertFalse(audit["ok"])
        self.assertEqual(audit["reachable_compilers"], [{"dir": SYSTEM, "exe": "cl.exe"}])
        self.assertEqual(audit["compiler_dir_count_remaining"], 2)

    def test_system_path_protection_with_literal_and_normalized_paths(self):
        unusual = r"D:\System32\..\compiler\bin"
        variable = r"%SystemRoot%\compiler\bin"
        default_root = r"C:\Windows\Tools"
        entries = [unusual, variable, default_root]
        base = {"PATH": ";".join(entries + ["C:/WindowsOther/Tools"])}
        snapshot = {"c:/windows/tools": ["link.exe"], "c:/windowsother/tools": ["cl.exe"]}
        child = mod.build_isolated_env(base, bin_dir=BIN, dir_snapshot=snapshot)
        self.assertEqual(child["PATH"].split(";"), [BIN, *entries])
        report = mod.audit_isolated_env(child, snapshot)
        self.assertEqual(
            report["reachable_compilers"], [{"dir": default_root, "exe": "link.exe"}]
        )

    def test_lib_and_include_remove_only_toolchain_entries(self):
        mkl = "D:/oneapi/mkl/latest/lib"
        compiler = r"D:\oneAPI\compiler\2025\include"
        base = {
            "PATH": SYSTEM,
            "LIB": f"{mkl};D:/SDK/lib;D:/oneAPI/compiler/latest/lib",
            "INCLUDE": f"C:/Headers;{compiler};D:/oneapi/mkl/latest/include;D:/other",
        }
        child = mod.build_isolated_env(base, bin_dir=BIN)
        self.assertEqual(child["LIB"], "D:/SDK/lib")
        self.assertEqual(child["INCLUDE"], "C:/Headers;D:/other")
        self.assertTrue(mod.is_oneapi_lib_include_dir(mkl))
        self.assertTrue(mod.is_oneapi_lib_include_dir(compiler))
        self.assertTrue(mod.is_oneapi_lib_include_dir("D:/oneAPI/dpcpp/include"))
        self.assertTrue(mod.is_oneapi_lib_include_dir("D:/oneAPI/ocloc/lib"))
        self.assertFalse(mod.is_oneapi_lib_include_dir("D:/oneAPI/tbb/include"))
        self.assertFalse(mod.is_oneapi_lib_include_dir("D:/SDK/mkl/lib"))

    def test_custom_names_apply_to_every_entry_including_bin_dir(self):
        base = {"PATH": f"{TOOLS};D:/Other;{SYSTEM}", "LIB": "D:/Other;D:/SDK/lib"}
        snapshot = {d: iter(["CUSTOM.EXE"]) for d in (BIN, TOOLS, "D:/Other")}
        child = mod.build_isolated_env(
            base, bin_dir=BIN, compiler_names=iter(["custom.exe"]), dir_snapshot=snapshot
        )
        self.assertEqual(child["PATH"], SYSTEM)
        self.assertEqual(child["LIB"], "D:/SDK/lib")

    def test_clean_audit(self):
        env = {"PATH": f"{SYSTEM};{TOOLS}", NVRTC: MISSING}
        report = mod.audit_isolated_env(env, {SYSTEM: [], TOOLS: ["other.exe"]})
        self.assertTrue(report["ok"])
        self.assertTrue(report["fallback_forced"])
        self.assertEqual(report["nvrtc_clangxx"], MISSING)
        self.assertEqual(report["reachable_compilers"], [])
        self.assertEqual(report["compiler_dir_count_remaining"], 0)
        self.assertEqual(report["path_entries"], [SYSTEM, TOOLS])

    def test_audit_reports_only_reachable_compilers(self):
        env = {"PATH": f"{SYSTEM};{TOOLS}", NVRTC: MISSING}
        snapshot = {"c:/tools/mybin": ["Clang++.EXE"], "D:/Outside": ["icx.exe"]}
        report = mod.audit_isolated_env(env, snapshot)
        self.assertFalse(report["ok"])
        self.assertEqual(report["reachable_compilers"], [{"dir": TOOLS, "exe": "clang++.exe"}])
        self.assertEqual(report["compiler_dir_count_remaining"], 1)
        snapshot[r"C:\TOOLS\MyBin"] = ["LINK.EXE", "clang++.exe"]
        report = mod.audit_isolated_env(env, snapshot)
        self.assertEqual(report["compiler_dir_count_remaining"], 1)
        self.assertEqual(report["reachable_compilers"], [
            {"dir": TOOLS, "exe": "clang++.exe"},
            {"dir": TOOLS, "exe": "link.exe"},
        ])

    def test_override_presence_and_fallback_are_separate_checks(self):
        report = mod.audit_isolated_env({"PATH": SYSTEM}, {})
        self.assertFalse(report["ok"])
        self.assertFalse(report["fallback_forced"])
        self.assertEqual(report["nvrtc_clangxx"], "")
        self.assertFalse(mod.audit_isolated_env({"PATH": SYSTEM, NVRTC: ' " " '}, {})["ok"])
        for value in ("clang++.exe", r"C:\Tools\CLANG.EXE"):
            with self.subTest(value=value):
                report = mod.audit_isolated_env({"PATH": SYSTEM, NVRTC: value}, {})
                self.assertTrue(report["ok"])
                self.assertFalse(report["fallback_forced"])

    def test_injected_probes_are_limited_to_path_candidates(self):
        env = {"PATH": TOOLS, NVRTC: MISSING}
        probe = Mock(side_effect=lambda path: path == r"C:\Tools\MyBin\nvcc.exe")
        report = mod.build_env_isolation_audit(env, probe)
        self.assertEqual(report, mod.audit_isolated_env(env, {TOOLS: ["nvcc.exe"]}))
        self.assertFalse(report["ok"])
        self.assertEqual(
            [call.args[0] for call in probe.call_args_list],
            ["C:\\Tools\\MyBin\\" + name for name in mod.DEFAULT_COMPILER_NAMES],
        )

    def test_injected_listing_and_io_errors(self):
        env = {"PATH": TOOLS, NVRTC: MISSING}
        probe = Mock()
        listing = Mock(return_value=["ocloc.exe"])
        report = mod.build_env_isolation_audit(env, probe, listdir=listing)
        self.assertEqual(report, mod.audit_isolated_env(env, {TOOLS: ["ocloc.exe"]}))
        listing.assert_called_once_with(TOOLS)
        probe.assert_not_called()
        listing.side_effect = PermissionError("directory unreadable")
        with self.assertRaisesRegex(PermissionError, "directory unreadable"):
            mod.build_env_isolation_audit(env, probe, listdir=listing)

    def test_verification_commands_copy_argv_and_keep_step_metadata(self):
        base_cmd = ["python", "-B", "gate.py"]
        extra = [{"name": "nvrtc_fallback_probe", "argv": ["probe.exe"], "cwd": "D:/out"}]
        steps = mod.build_verification_commands(base_cmd, extra)
        self.assertEqual(steps[0]["name"], "quick_140_gate")
        self.assertEqual(steps[0]["argv"], base_cmd + ["--quick"])
        self.assertEqual(steps[1:], extra)
        self.assertIsNot(steps[1]["argv"], extra[0]["argv"])
        self.assertEqual(base_cmd, ["python", "-B", "gate.py"])
        self.assertEqual(mod.build_verification_commands(base_cmd), steps[:1])

    def test_invalid_commands_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "argv"):
            mod.build_verification_commands(["python"], [{"name": "broken"}])
        with self.assertRaisesRegex(ValueError, "name"):
            mod.build_verification_commands(["python"], [{"argv": ["probe"]}])
        with self.assertRaisesRegex(TypeError, "argv"):
            mod.build_verification_commands(["python"], [{"name": "probe", "argv": "run"}])
        with self.assertRaisesRegex(ValueError, "base_cmd"):
            mod.build_verification_commands([])

    def test_invalid_environment_and_snapshot_inputs(self):
        with self.assertRaisesRegex(KeyError, "PATH"):
            mod.audit_isolated_env({NVRTC: MISSING}, {})
        with self.assertRaisesRegex(TypeError, "dir_snapshot"):
            mod.audit_isolated_env({"PATH": TOOLS}, {TOOLS: "icx.exe"})
        with self.assertRaisesRegex(TypeError, "probe_fs"):
            mod.build_env_isolation_audit({"PATH": TOOLS}, lambda _: None)
        with self.assertRaisesRegex(ValueError, "nonexistent_clangxx"):
            mod.build_isolated_env({}, bin_dir=BIN, nonexistent_clangxx=" ")
        with self.assertRaisesRegex(ValueError, "bin_dir"):
            mod.build_isolated_env({}, bin_dir="a;b")

    def test_boundary_snapshot_mixed_slashes_and_trailing_separators(self):
        cuda = r"D:\CUDA/Tools\bin"
        base = {"PATH": f"{cuda};{TOOLS}", NVRTC: MISSING}
        snapshot = {
            "d:/cuda\\tools/BIN\\": ["NVCC.EXE"],
            "D:\\CUDA/tools\\bin/": ["ICX.exe"],
            "c:\\tools/MYBIN/": ["other.exe"],
        }
        report = mod.audit_isolated_env(base, snapshot)
        self.assertEqual(report["compiler_dir_count_remaining"], 1)
        self.assertEqual(report["reachable_compilers"], [
            {"dir": cuda, "exe": "icx.exe"},
            {"dir": cuda, "exe": "nvcc.exe"},
        ])
        child = mod.build_isolated_env(base, bin_dir=BIN, dir_snapshot=snapshot)
        self.assertEqual(child["PATH"], f"{BIN};{TOOLS}")
        self.assertTrue(mod.audit_isolated_env(child, snapshot)["ok"])

    def test_boundary_empty_and_missing_path(self):
        for base in ({}, {"PATH": ""}, {"Path": "; ;;;"}):
            with self.subTest(base=base):
                child = mod.build_isolated_env(base, bin_dir=BIN)
                self.assertEqual(child["PATH"], BIN)
                self.assertEqual(mod.audit_isolated_env(child, {})["path_entries"], [BIN])
        child = mod.build_isolated_env({}, bin_dir=BIN, dir_snapshot={BIN: ["cl.exe"]})
        self.assertEqual(child["PATH"], "")
        probe = Mock()
        report = mod.build_env_isolation_audit(child, probe)
        self.assertEqual(report["path_entries"], [])
        self.assertEqual(report["reachable_compilers"], [])
        probe.assert_not_called()

    def test_boundary_custom_path_separator(self):
        snapshot = {TOOLS: ["link.exe"]}
        for sep in ("|", ":"):
            with self.subTest(sep=sep):
                base = {
                    "PATH": sep.join([SYSTEM, "", COMPILER, TOOLS, "D:/Keep"]),
                    "LIB": "C:/SDK/lib;D:/oneapi/mkl/lib",
                    NVRTC: MISSING,
                }
                child = mod.build_isolated_env(
                    base, bin_dir=BIN, path_sep=sep, dir_snapshot=snapshot
                )
                self.assertEqual(child["PATH"], sep.join([BIN, SYSTEM, "D:/Keep"]))
                self.assertEqual(child["LIB"], "C:/SDK/lib")
                report = mod.audit_isolated_env(base, snapshot, path_sep=sep)
                self.assertEqual(report["path_entries"], [SYSTEM, COMPILER, TOOLS, "D:/Keep"])
                self.assertEqual(report["reachable_compilers"], [
                    {"dir": TOOLS, "exe": "link.exe"}
                ])
                injected = mod.build_env_isolation_audit(
                    base, Mock(), lambda d: snapshot.get(d, []), path_sep=sep
                )
                self.assertEqual(injected, report)
        mixed = {"PATH": r'"/opt/tools":"D:\SDK Tools":/usr/bin'}
        self.assertEqual(
            mod.audit_isolated_env(mixed, {}, path_sep=":")["path_entries"],
            ["/opt/tools", r"D:\SDK Tools", "/usr/bin"],
        )
        with self.assertRaisesRegex(ValueError, "path_sep"):
            mod.build_isolated_env({}, bin_dir=BIN, path_sep="")
        with self.assertRaisesRegex(ValueError, "bin_dir"):
            mod.build_isolated_env({}, bin_dir="C:/Bin|D:/Other", path_sep="|")

    def test_boundary_repeated_build_is_idempotent(self):
        dirs = [f"D:/SDK/tools/{i}" for i in range(512)]
        snapshot = {d: ["icpx.exe"] for d in dirs[::2]}
        base = {
            "PATH": ";".join([r"c:\APP\Bin", f'" {TOOLS} "', *dirs, BIN, COMPILER]),
            "INCLUDE": "C:/Headers;C:/oneapi/compiler/include",
        }
        first = mod.build_isolated_env(base, bin_dir=BIN, dir_snapshot=snapshot)
        second = mod.build_isolated_env(first, bin_dir=BIN, dir_snapshot=snapshot)
        self.assertEqual(second["PATH"].split(";")[:2], first["PATH"].split(";")[:2])
        self.assertEqual(first["PATH"].split(";"), [BIN, TOOLS, *dirs[1::2]])
        self.assertEqual(second, first)
        self.assertIsNot(second, first)

    def test_boundary_input_arguments_stay_unchanged(self):
        base = {"Path": f"{SYSTEM};{TOOLS}", "TEMP": "D:/Temp", NVRTC: MISSING}
        names = ["IcX.exe", "custom.exe"]
        snapshot = {TOOLS: ["CUSTOM.exe", "icx.exe"], SYSTEM: []}
        cmd = ["python", "gate.py"]
        extra = [{"name": "probe", "argv": ["probe.exe", "--check"]}]
        inputs = (base, names, snapshot, cmd, extra)
        original = deepcopy(inputs)
        child = mod.build_isolated_env(
            base, bin_dir=BIN, compiler_names=names, dir_snapshot=snapshot
        )
        report = mod.audit_isolated_env(base, snapshot)
        steps = mod.build_verification_commands(cmd, extra)
        self.assertEqual(inputs, original)
        child["PATH"] = ""
        report["reachable_compilers"][0]["exe"] = "changed.exe"
        steps[0]["argv"].append("--verbose")
        steps[1]["argv"].clear()
        self.assertEqual(inputs, original)


if __name__ == "__main__":
    unittest.main()
