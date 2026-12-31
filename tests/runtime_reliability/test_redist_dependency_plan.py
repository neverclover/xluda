"""Offline CPU tests for the Windows release dependency planner."""

import importlib.util
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/redist_dependency_plan.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_redist_dependency_plan", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class DumpbinTests(unittest.TestCase):
    def test_two_images_with_delay_and_summary_noise(self):
        report = r"""
Microsoft (R) COFF/PE Dumper Version 14.44.35222.0
Copyright (C) Microsoft Corporation. All rights reserved.

Dump of file G:\Release Build\cuda_a770_Core.dll

File Type: DLL

  Image has the following dependencies:

    KERNEL32.dll
    sycl8.DLL
LINK : warning LNK4044: ignored option bogus.dll
    SYCL8.dll

  Delay load dependencies:
    mkl_sycl_12.1.dll
    TBB12.dll

  Summary
        1000 .data
    Ignored.dll
Microsoft (R) COFF/PE Dumper Version 14.44.35222.0
Dump of file "bin\SYCL8.dll"
  Image has the following dependencies:
    UMF.dll
    libmmd.dll
  Summary
    AlsoIgnored.dll
"""
        parsed = mod.parse_dumpbin_dependents(report.replace("\n", "\r\n"))
        self.assertEqual(list(parsed), ["cuda_a770_Core.dll", "SYCL8.dll"])
        core = parsed["cuda_a770_Core.dll"]
        self.assertEqual(core["direct"], ["KERNEL32.dll", "sycl8.DLL"])
        self.assertEqual(core["delay"], ["mkl_sycl_12.1.dll", "TBB12.dll"])
        self.assertEqual(parsed["SYCL8.dll"], {"direct": ["UMF.dll", "libmmd.dll"], "delay": []})

        plan = mod.compute_redist_plan(
            parsed, ["sycl8.dll", "umf.dll", "LIBMMD.DLL"], self_dlls=["cuda_a770_core.dll"]
        )
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["bundled_intel_runtime"], ["libmmd.dll", "sycl8.dll", "umf.dll"])
        self.assertEqual(plan["delay_load_warnings"], [
            {"from": "cuda_a770_core.dll", "dll": "mkl_sycl_12.1.dll"},
            {"from": "cuda_a770_core.dll", "dll": "tbb12.dll"},
        ])

    def test_missing_direct_header_is_ignored(self):
        self.assertEqual(mod.parse_dumpbin_dependents(""), {})
        self.assertEqual(mod.parse_dumpbin_dependents(
            "Dump of file A.dll\n Delay load dependencies:\n    stray.dll\n Summary"
        ), {})
        self.assertEqual(mod.parse_dumpbin_dependents(
            "Dump of file A.dll\n Image has the following dependencies:\n"
            "Dump of file B.dll\n    stray.dll\n"
        ), {"A.dll": {"direct": [], "delay": []}})

    def test_repeated_image_and_full_delay_header(self):
        reports = mod.parse_dumpbin_dependents("""
Dump of file First.dll
  Image has the following dependencies:
    A.DLL
  Image has the following delay load dependencies:
    B.DLL
Dump of file FIRST.DLL
  IMAGE HAS THE FOLLOWING DEPENDENCIES:
    a.dll
    B.dll
  Delay-load dependencies:
    b.dll
    C.dll
""")
        self.assertEqual(reports, {
            "First.dll": {"direct": ["A.DLL", "B.dll"], "delay": ["B.DLL", "C.dll"]}
        })

    def test_microsoft_named_import_is_not_a_banner(self):
        reports = mod.parse_dumpbin_dependents("""
Dump of file Core.dll
  Image has the following dependencies:
    Microsoft.Data.Native.dll
    KERNEL32.dll
  Summary
""")
        self.assertEqual(reports["Core.dll"]["direct"], ["Microsoft.Data.Native.dll", "KERNEL32.dll"])
        plan = mod.compute_redist_plan(reports, [], self_dlls=["core.dll"])
        self.assertEqual(plan["unknown_external"], ["microsoft.data.native.dll"])
        self.assertFalse(plan["ok"])


class ClassificationTests(unittest.TestCase):
    def test_import_categories(self):
        classify = mod.classify_dll
        self.assertEqual(classify("api-ms-win-core-file-l1-2-0.dll"), "system_api_set")
        self.assertEqual(classify("EXT-MS-Win-test.dll"), "system_api_set")
        self.assertEqual(classify("VCRUNTIME140.dll"), "system_api_set")
        self.assertEqual(classify("sycl8.dll"), "intel_runtime")
        self.assertEqual(classify("mkl_sycl_12.1.dll"), "intel_runtime")
        self.assertEqual(classify("umf.dll"), "intel_runtime")
        self.assertEqual(classify("libmmd.dll"), "intel_runtime")
        self.assertEqual(classify("ze_loader.dll"), "level_zero_loader")
        self.assertEqual(classify("cuda_a770_core.dll"), "self_project")
        self.assertEqual(classify("zlib1.dll"), "unknown_third_party")

    def test_runtime_families_and_extensions(self):
        for name in (
            "SYCL8D.DLL", "sycl9.1.dll", "umf_v2.dll", "svml_dispmd.dll",
            "libmmd_debug.dll", "libircl.dll", "libifcoremd.dll", "libifport.dll",
            "libifextra.dll", "ifcore.dll", "libomp140.x86_64.dll", "TBBmalloc.dll",
            "onedal_core.dll", "dnnl.dll", "mklml.dll", "ZE_LOADER.dll", "ze_loader_v2.dll",
        ):
            with self.subTest(name=name):
                self.assertTrue(mod.is_known_intel_runtime(name))
        self.assertFalse(mod.is_known_intel_runtime("umf.pdb"))
        self.assertFalse(mod.is_known_intel_runtime("umf_debug.PDB"))
        self.assertFalse(mod.is_known_intel_runtime("sycl8.dll.lib"))
        self.assertFalse(mod.is_known_intel_runtime("other_sycl8.dll"))
        self.assertTrue(all(name.endswith(".dll") for name in mod.KNOWN_INTEL_RUNTIME_EXACT))

    def test_project_and_configurable_names(self):
        for name in (
            "cudart64_12.dll", "nvcuda.dll", "cublas64_12.dll", "cublasLt64_12.dll",
            "cusparse64_12.dll", "cusolver64_11.dll", "nvrtc64_120_0.dll", "curand64_10.dll",
        ):
            with self.subTest(name=name):
                self.assertEqual(mod.classify_dll(name), "self_project")
        self.assertEqual(mod.classify_dll("my_lib.dll", self_prefixes=("MY_",)), "self_project")
        self.assertEqual(mod.classify_dll("my_lib.dll"), "unknown_third_party")
        self.assertEqual(
            mod.classify_dll("Host.dll", extra_excluded=["host.DLL"]), "system_api_set"
        )
        self.assertEqual(mod.classify_dll("host.dll"), "unknown_third_party")


class RedistPlanTests(unittest.TestCase):
    CORE = "cuda_a770_core.dll"
    GRAPH = {
        CORE: ["sycl8.dll"],
        "SYCL8.DLL": {"direct": ["umf.dll", "libmmd.dll"], "delay": []},
        "libmmd.dll": ["KERNEL32.dll"],
        "kernel32.dll": ["ignored.dll"],
    }

    def test_transitive_runtime_and_system_boundary(self):
        plan = mod.compute_redist_plan(
            self.GRAPH, ["UMF.dll", "sycl8.dll", "LIBMMD.DLL"], self_dlls=[self.CORE]
        )
        self.assertEqual(plan["bundled_intel_runtime"], ["libmmd.dll", "sycl8.dll", "umf.dll"])
        self.assertEqual(plan["system_dlls_skipped"], ["kernel32.dll"])
        self.assertNotIn("kernel32.dll", plan["closure_dlls"])
        self.assertEqual(plan["closure_dlls"], [self.CORE, "libmmd.dll", "sycl8.dll", "umf.dll"])
        self.assertEqual(plan["self_dlls_resolved"], [self.CORE])
        self.assertEqual(plan["unknown_external"], [])
        self.assertEqual(plan["delay_load_warnings"], [])
        self.assertEqual(plan["missing_from_source"], [])
        self.assertTrue(plan["ok"])

    def test_missing_from_source_then_complete(self):
        available = {"sycl8.dll"}
        missing = mod.compute_redist_plan(self.GRAPH, available, self_dlls=[self.CORE])
        self.assertFalse(missing["ok"])
        self.assertEqual(missing["missing_from_source"], ["libmmd.dll", "umf.dll"])
        self.assertEqual(missing["system_dlls_skipped"], ["kernel32.dll"])
        available.update(["libmmd.dll", "umf.pdb"])
        partial = mod.compute_redist_plan(self.GRAPH, available, self_dlls=[self.CORE])
        self.assertEqual(partial["missing_from_source"], ["umf.dll"])
        available.add("UMF.DLL")
        complete = mod.compute_redist_plan(self.GRAPH, available, self_dlls=[self.CORE])
        self.assertTrue(complete["ok"])
        self.assertEqual(complete["missing_from_source"], [])

    def test_delay_load_warnings_and_opt_in_traversal(self):
        graph = {
            self.CORE: {"direct": ["sycl8.dll"], "delay": ["KERNEL32.dll"]},
            "sycl8.dll": {"delay": ["TBB12.dll", "DNNL.dll", "tbb12.DLL"]},
            "DNNL.dll": ["libomp.dll"],
        }
        available = ["sycl8.dll", "tbb12.dll"]
        plan = mod.compute_redist_plan(graph, available, self_dlls=[self.CORE])
        self.assertEqual(plan["closure_dlls"], [self.CORE, "sycl8.dll"])
        self.assertEqual(plan["bundled_intel_runtime"], ["sycl8.dll"])
        self.assertEqual(plan["delay_load_warnings"], [
            {"from": "sycl8.dll", "dll": "dnnl.dll"},
            {"from": "sycl8.dll", "dll": "tbb12.dll"},
        ])
        self.assertEqual(plan["delay_load_missing_warnings"], [
            {"from": "sycl8.dll", "dll": "dnnl.dll"}
        ])
        self.assertTrue(plan["ok"])
        strict = mod.compute_redist_plan(
            graph, available, self_dlls=[self.CORE], include_delay=True
        )
        self.assertEqual(strict["bundled_intel_runtime"], [
            "dnnl.dll", "libomp.dll", "sycl8.dll", "tbb12.dll"
        ])
        self.assertIn("dnnl.dll", strict["closure_dlls"])
        self.assertEqual(strict["missing_from_source"], ["dnnl.dll", "libomp.dll"])
        self.assertFalse(strict["ok"])

    def test_external_requires_review_and_stops_traversal(self):
        graph = {
            self.CORE: ["zlib1.dll", "OpenSSL.dll"],
            "ZLIB1.dll": ["sycl8.dll"],
            "openssl.dll": ["nvcuda.dll"],
        }
        plan = mod.compute_redist_plan(graph, ["ZLIB1.DLL"], self_dlls=[self.CORE])
        self.assertEqual(plan["closure_dlls"], [self.CORE, "openssl.dll", "zlib1.dll"])
        self.assertEqual(plan["unknown_external"], ["openssl.dll", "zlib1.dll"])
        self.assertEqual(plan["missing_from_source"], [])
        self.assertEqual(plan["bundled_intel_runtime"], [])
        self.assertFalse(plan["ok"])

    def test_unknown_delay_import_requires_review_only_when_followed(self):
        graph = {self.CORE: {"delay": ["NCCL.dll"]}}
        default = mod.compute_redist_plan(graph, [], self_dlls=[self.CORE])
        self.assertEqual(default["delay_load_warnings"], [{"from": self.CORE, "dll": "nccl.dll"}])
        self.assertEqual(default["unknown_external"], [])
        self.assertTrue(default["ok"])
        strict = mod.compute_redist_plan(graph, [], self_dlls=[self.CORE], include_delay=True)
        self.assertEqual(strict["unknown_external"], ["nccl.dll"])
        self.assertFalse(strict["ok"])

    def test_level_zero_loader_is_separate_and_traversed(self):
        graph = {
            self.CORE: ["ZE_LOADER.dll"],
            "ze_loader.dll": ["svml_dispmd.dll", "setupapi.dll"],
        }
        plan = mod.compute_redist_plan(graph, ["svml_dispmd.dll"], self_dlls=[self.CORE])
        self.assertEqual(plan["level_zero_loader_needed"], ["ze_loader.dll"])
        self.assertEqual(plan["bundled_intel_runtime"], ["svml_dispmd.dll"])
        self.assertEqual(plan["runtime_details"]["ze_loader.dll"], {
            "category": "intel_level_zero", "source": "level_zero_loader"
        })
        self.assertEqual(plan["runtime_details"]["svml_dispmd.dll"]["category"], "intel_runtime")
        self.assertEqual(plan["system_dlls_skipped"], ["setupapi.dll"])
        self.assertEqual(plan["missing_from_source"], ["ze_loader.dll"])
        self.assertFalse(plan["ok"])
        installed = mod.compute_redist_plan(
            graph, ["svml_dispmd.dll"], self_dlls=[self.CORE], self_provided={"ZE_LOADER.DLL"}
        )
        self.assertTrue(installed["ok"])
        self.assertEqual(installed["bundled_intel_runtime"], ["svml_dispmd.dll"])

    def test_multiple_roots_cycles_and_case_aliases(self):
        graph = {
            "Bin/first.dll": ["MY_bridge.dll", "Host.dll"],
            "SECOND.dll": ["tbb12.dll"],
            "my_bridge.dll": ["SYCL8.dll", "first.dll"],
            "sycl8.dll": ["sycl8.dll", "second.dll"],
            "SyCl8.DLL": ["libmmd.dll", "tbb12.dll"],
            "host.dll": ["ignored.dll"],
            "unrelated.dll": ["dnnl.dll"],
        }
        plan = mod.compute_redist_plan(
            graph, iter([r"redist\SYCL8.dll", "TBB12.DLL", "libmmd.dll"]),
            self_dlls=iter(["FIRST.dll", "second.dll"]),
            self_provided={"my_bridge.dll"}, self_prefixes=["My_"], extra_excluded=["HOST.DLL"],
        )
        self.assertEqual(plan["self_dlls_resolved"], ["first.dll", "my_bridge.dll", "second.dll"])
        self.assertEqual(plan["bundled_intel_runtime"], ["libmmd.dll", "sycl8.dll", "tbb12.dll"])
        self.assertEqual(plan["system_dlls_skipped"], ["host.dll"])
        self.assertEqual(plan["closure_dlls"], [
            "first.dll", "libmmd.dll", "my_bridge.dll", "second.dll", "sycl8.dll", "tbb12.dll"
        ])
        self.assertTrue(plan["ok"])

    def test_driver_shim_must_be_accounted_for(self):
        graph = {self.CORE: ["NVCUDA.dll"], "nvcuda.dll": ["umf.dll"]}
        missing = mod.compute_redist_plan(graph, ["umf.dll"], self_dlls=[self.CORE])
        self.assertEqual(missing["missing_from_source"], ["nvcuda.dll"])
        self.assertFalse(missing["ok"])
        supplied = mod.compute_redist_plan(
            graph, ["umf.dll"], self_dlls=[self.CORE], self_provided={"nvcuda.DLL"}
        )
        self.assertEqual(supplied["self_dlls_resolved"], [self.CORE, "nvcuda.dll"])
        self.assertEqual(supplied["bundled_intel_runtime"], ["umf.dll"])
        self.assertTrue(supplied["ok"])


class InvalidInputTests(unittest.TestCase):
    def test_no_matching_report_is_distinct_from_no_imports(self):
        for graph in ({}, {"other.dll": ["sycl8.dll"]}):
            with self.subTest(graph=graph), self.assertRaisesRegex(ValueError, "self_dlls"):
                mod.compute_redist_plan(graph, [], self_dlls=["app.dll"])
        plan = mod.compute_redist_plan({"app.dll": []}, [], self_dlls=["APP.dll"])
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["closure_dlls"], ["app.dll"])

    def test_malformed_reports_and_names(self):
        with self.assertRaisesRegex(TypeError, "text"):
            mod.parse_dumpbin_dependents(b"not text")
        with self.assertRaisesRegex(ValueError, "Dump of file"):
            mod.parse_dumpbin_dependents("Image has the following dependencies:\n  A.dll")
        with self.assertRaisesRegex(TypeError, "dll_name"):
            mod.is_known_intel_runtime(None)
        with self.assertRaisesRegex(ValueError, "dll_name"):
            mod.classify_dll("  ")
        with self.assertRaisesRegex(ValueError, "self_prefixes"):
            mod.classify_dll("other.dll", self_prefixes=("",))

    def test_invalid_graph_shapes_and_arguments(self):
        compute = mod.compute_redist_plan
        roots = ["app.dll"]
        with self.assertRaisesRegex(TypeError, "dependency_map"):
            compute([], [], self_dlls=roots)
        with self.assertRaisesRegex(ValueError, "direct"):
            compute({"app.dll": {"diretc": ["umf.dll"]}}, [], self_dlls=roots)
        with self.assertRaisesRegex(TypeError, "direct"):
            compute({"app.dll": "umf.dll"}, [], self_dlls=roots)
        with self.assertRaisesRegex(TypeError, "delay"):
            compute({"app.dll": {"delay": [None]}}, [], self_dlls=roots)
        with self.assertRaisesRegex(ValueError, "direct"):
            compute({"app.dll": ["umf.pdb"]}, [], self_dlls=roots)
        with self.assertRaisesRegex(TypeError, "available_files"):
            compute({"app.dll": []}, "sycl8.dll", self_dlls=roots)
        with self.assertRaisesRegex(ValueError, "self_dlls"):
            compute({}, [], self_dlls=[])
        with self.assertRaisesRegex(TypeError, "include_delay"):
            compute({"app.dll": []}, [], self_dlls=roots, include_delay="false")


class RedistBoundaryTests(unittest.TestCase):
    CORE = "cuda_a770_core.dll"

    def test_deep_cycle_and_self_loops_visit_each_dll_once(self):
        # A ring deeper than Python's default recursion limit, with an exit at the end.
        ring = [f"mkl_{i:04d}.dll" for i in range(2048)]
        graph = {self.CORE: [self.CORE, ring[0], ring[0]]}
        for i, dll in enumerate(ring):
            graph[dll] = [dll, ring[(i + 1) % len(ring)]]
        graph[ring[-1]].extend([self.CORE, "umf.dll"])

        runtimes = ring + ["umf.dll"]
        plan = mod.compute_redist_plan(graph, runtimes, self_dlls=[self.CORE])
        self.assertEqual(plan["closure_dlls"], [self.CORE, *runtimes])
        self.assertEqual(plan["bundled_intel_runtime"], runtimes)
        self.assertEqual(plan["missing_from_source"], [])
        self.assertTrue(plan["ok"])

    def test_mixed_list_and_dict_records_match_explicit_sections(self):
        mixed = {
            self.CORE: ["sycl8.dll"],
            "sycl8.dll": {"direct": ["umf.dll"], "delay": ["dnnl.dll"]},
            "umf.dll": ["libmmd.dll"],
            "libmmd.dll": {"direct": ["kernel32.dll"]},
        }
        explicit = {
            self.CORE: {"direct": ["sycl8.dll"], "delay": []},
            "sycl8.dll": {"direct": ["umf.dll"], "delay": ["dnnl.dll"]},
            "umf.dll": {"direct": ["libmmd.dll"], "delay": []},
            "libmmd.dll": {"direct": ["kernel32.dll"], "delay": []},
        }
        files = ["libmmd.dll", "sycl8.dll", "umf.dll"]
        plan = mod.compute_redist_plan(mixed, files, self_dlls=[self.CORE])
        self.assertEqual(plan, mod.compute_redist_plan(explicit, files, self_dlls=[self.CORE]))
        self.assertEqual(plan["bundled_intel_runtime"], files)
        self.assertEqual(plan["system_dlls_skipped"], ["kernel32.dll"])
        self.assertEqual(plan["delay_load_warnings"], [{"from": "sycl8.dll", "dll": "dnnl.dll"}])
        self.assertTrue(plan["ok"])

    def test_extra_excluded_stops_direct_and_delay_traversal(self):
        graph = {
            self.CORE: {"direct": ["host.dll", "tbb12.dll", "tbb12d.dll"], "delay": ["dnnl.dll"]},
            "tbb12.dll": ["umf.dll"],
            "dnnl.dll": ["libomp.dll"],
        }
        files = ["tbb12d.dll"]
        unfiltered = mod.compute_redist_plan(graph, files, self_dlls=[self.CORE], include_delay=True)
        self.assertEqual(unfiltered["unknown_external"], ["host.dll"])
        self.assertEqual(unfiltered["missing_from_source"], [
            "dnnl.dll", "libomp.dll", "tbb12.dll", "umf.dll"
        ])
        plan = mod.compute_redist_plan(
            graph, files, self_dlls=[self.CORE], include_delay=True,
            extra_excluded=["HOST.dll", "TBB12.DLL", "DNNL.dll"],
        )
        self.assertEqual(plan["system_dlls_skipped"], ["dnnl.dll", "host.dll", "tbb12.dll"])
        self.assertEqual(plan["closure_dlls"], [self.CORE, "tbb12d.dll"])
        self.assertEqual(plan["delay_load_warnings"], [])
        self.assertEqual(plan["unknown_external"], [])
        self.assertEqual(plan["missing_from_source"], [])
        self.assertTrue(plan["ok"])

    def test_mixed_case_reports_and_explicit_map_deduplicate_identically(self):
        reports = mod.parse_dumpbin_dependents("""
Microsoft (R) COFF/PE Dumper Version 14.44
Dump of file App.DLL
  Image has the following dependencies:
    SYCL8.dll
    Microsoft Helper.DLL
  Delay load dependencies:
    UMF.DLL
  Summary
Dump of file APP.dll
  Image has the following dependencies:
    sycl8.DLL
    MICROSOFT HELPER.dll
  Delay load dependencies:
    Umf.dll
  Summary
""")
        self.assertEqual(reports, {
            "App.DLL": {"direct": ["SYCL8.dll", "Microsoft Helper.DLL"], "delay": ["UMF.DLL"]}
        })
        canonical = {
            "app.dll": {"direct": ["sycl8.dll", "microsoft helper.dll"], "delay": ["umf.dll"]}
        }
        plan = mod.compute_redist_plan(
            reports, ["sycl8.dll", "SYCL8.DLL"], self_dlls=["app.dll", "APP.DLL"]
        )
        self.assertEqual(plan, mod.compute_redist_plan(canonical, ["sycl8.dll"], self_dlls=["app.dll"]))
        self.assertEqual(plan["closure_dlls"], ["app.dll", "microsoft helper.dll", "sycl8.dll"])
        self.assertEqual(plan["delay_load_warnings"], [{"from": "app.dll", "dll": "umf.dll"}])
        self.assertEqual(plan["unknown_external"], ["microsoft helper.dll"])
        self.assertFalse(plan["ok"])

    def test_include_delay_reports_shared_missing_dependency_once(self):
        graph = {
            self.CORE: {"direct": ["sycl8.dll"], "delay": ["dnnl.dll"]},
            "sycl8.dll": {"delay": ["libomp.dll"]},
            "dnnl.dll": {"delay": ["LIBOMP.DLL"]},
        }
        files = ["sycl8.dll", "dnnl.dll"]
        default = mod.compute_redist_plan(graph, files, self_dlls=[self.CORE])
        self.assertEqual(default["missing_from_source"], [])
        self.assertTrue(default["ok"])

        strict = mod.compute_redist_plan(graph, files, self_dlls=[self.CORE], include_delay=True)
        self.assertEqual(strict["missing_from_source"], ["libomp.dll"])
        self.assertEqual(strict["delay_load_missing_warnings"], [
            {"from": "dnnl.dll", "dll": "libomp.dll"},
            {"from": "sycl8.dll", "dll": "libomp.dll"},
        ])
        self.assertFalse(strict["ok"])
        complete = mod.compute_redist_plan(
            graph, [*files, "libomp.dll"], self_dlls=[self.CORE], include_delay=True
        )
        self.assertEqual(complete["missing_from_source"], [])
        self.assertEqual(complete["delay_load_missing_warnings"], [])
        self.assertTrue(complete["ok"])


if __name__ == "__main__":
    unittest.main()
