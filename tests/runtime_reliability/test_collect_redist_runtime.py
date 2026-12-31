"""CPU-only collector tests using disposable oneAPI directory trees."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
TEMP_ROOT = Path(r"G:\xluda-esimd\tmp\EXT04_REDIST_STAGING")
TARGET = ROOT / "scripts/collect_redist_runtime.py"
spec = importlib.util.spec_from_file_location("_test_collect_redist_runtime", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

from tools.redist_dependency_plan import compute_redist_plan


class RedistRuntimeTests(unittest.TestCase):
    def setUp(self):
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        work = tempfile.TemporaryDirectory(dir=TEMP_ROOT)
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.root = self.work / "oneAPI"
        self.out = self.work / "stage"
        self.dlls = {
            "sycl8.dll": self.fixture("compiler/latest/windows/redist/intel64_win/sycl8.dll"),
            "mkl_sycl_12.1.dll": self.fixture("mkl/latest/bin/mkl_sycl_12.1.dll"),
            "umf.dll": self.fixture("umf/latest/bin/umf.dll"),
        }

    def fixture(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode("utf-8"))
        return path

    def bundle(self, names=None, **options):
        return mod.collect_redist_bundle(
            dll_plan_result=list(self.dlls) if names is None else names,
            oneapi_root=self.root, out_dir=self.out, **options,
        )

    def cli(self, command, *args):
        dll_args = [arg for dll in self.dlls for arg in ("--dll", dll)]
        return subprocess.run(
            [sys.executable, "-B", str(TARGET), command, "--oneapi-root", str(self.root),
             "--out-dir", str(self.out), *dll_args, *args],
            cwd=self.work, capture_output=True, text=True, timeout=30,
        )

    def test_layout_case_duplicates_and_missing(self):
        self.assertEqual(mod.ONEAPI_REDIST_SUBDIRS, ("compiler", "mkl", "dpcpp-ct", "dnnl", "tbb", "umf"))
        self.assertEqual(mod.LICENSE_CANDIDATES, ("LICENSE.txt", "LICENSE", "licensing", "license"))
        self.dlls["tbb12.dll"] = self.fixture("tbb/latest/redist/intel64/vc14/TBB12.DLL")
        self.dlls["libmmd.dll"] = self.fixture("compiler/latest/lib/libmmd.dll")
        names = [*self.dlls, "SYCL8.DLL", "UMF.dll", "Z.dll", "a.dll", "A.DLL"]
        result = mod.discover_oneapi_runtime(str(self.root), iter(names))
        self.assertEqual(result["found"], {k: str(p) for k, p in self.dlls.items()})
        self.assertEqual(result["missing"], ["a.dll", "z.dll"])
        self.assertEqual(result["ambiguous"], {})
        self.assertTrue(all(Path(p).is_absolute() for p in result["found"].values()))

    def test_ambiguity_prefers_latest_redist_over_lib_and_versioned_fallback(self):
        older = self.fixture("compiler/2024.2/bin/sycl8.dll")
        alternate = self.fixture("compiler/latest/lib/SYCL8.dll")
        expected = [str(self.dlls["sycl8.dll"]), str(alternate), str(older)]
        result = mod.discover_oneapi_runtime(self.root, ["SyCl8.dll"])
        self.assertEqual(result["found"], {"sycl8.dll": expected[0]})
        self.assertEqual(result["ambiguous"], {"sycl8.dll": expected})
        self.assertEqual(result, mod.discover_oneapi_runtime(self.root, ["sycl8.dll"]))
        bundle = self.bundle(["sycl8.dll"])
        self.assertEqual(bundle["manifest"]["dlls"]["sycl8.dll"]["source"], expected[0])
        self.assertTrue(any("sycl8.dll" in line for line in bundle["warnings"]))

    def test_restricted_search_and_depth(self):
        other = self.fixture("extra/sdk/bin/sycl8.dll")
        self.fixture("extra/sdk/a/b/c/d/e/f/deep.dll")
        self.fixture("ignored/bin/other.dll")
        result = mod.discover_oneapi_runtime(
            self.root, ["sycl8.dll", "umf.dll", "other.dll", "deep.dll"],
            search_subdirs=("extra/sdk",),
        )
        self.assertEqual(result["found"], {"sycl8.dll": str(other)})
        self.assertEqual(result["missing"], ["deep.dll", "other.dll", "umf.dll"])
        self.assertFalse(result["ambiguous"])
        self.assertFalse(self.bundle(["umf.dll"], search_subdirs=())["ok"])
        for subdir in ("..", "compiler/../..", str(self.work), ""):
            with self.subTest(path=subdir), self.assertRaises(ValueError):
                mod.discover_oneapi_runtime(self.root, ["umf.dll"], search_subdirs=[subdir])

    def test_invalid_inputs(self):
        with self.assertRaises(FileNotFoundError):
            mod.discover_oneapi_runtime(self.work / "absent", [])
        with self.assertRaises(NotADirectoryError):
            mod.discover_oneapi_runtime(self.dlls["umf.dll"], [])
        for value in ("", ".dll", "file.txt", "../escape.dll", r"bin\test.dll", "x:y.dll", "CON.dll"):
            with self.subTest(name=value), self.assertRaises(ValueError):
                self.bundle([value], copy_files=True)
        for value in ("sycl8.dll", [1], {"bundled_intel_runtime": "sycl8.dll"}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.bundle(value)
        with self.assertRaises(ValueError):
            self.bundle({})
        with self.assertRaises(TypeError):
            self.bundle(copy_files="False")
        self.assertFalse(self.out.exists())

    def test_default_dry_run_hashes_and_predicts_licenses_without_writes(self):
        self.fixture("LICENSE.txt")
        self.fixture("mkl/latest/licensing/notice.html")
        before = sorted(self.work.rglob("*"))
        result = self.bundle()
        self.assertEqual(sorted(self.work.rglob("*")), before)
        self.assertFalse(self.out.exists())
        self.assertTrue(result["ok"])
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["out_dir"], str(self.out))
        self.assertEqual(result["copied_dlls"], [])
        self.assertEqual(result["missing_dlls"], [])
        self.assertEqual(result["warnings"], [])
        manifest = result["manifest"]
        self.assertEqual(manifest["format_version"], 1)
        self.assertTrue(manifest["dry_run"])
        self.assertFalse(manifest["license_files_missing"])
        self.assertEqual(manifest["license_files"], ["licenses/mkl/notice.html", "licenses/root/LICENSE.txt"])
        self.assertEqual(sorted(manifest["dlls"]), sorted(self.dlls))
        for name, path in self.dlls.items():
            data = path.read_bytes()
            self.assertEqual(manifest["dlls"][name], {
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "source": str(path),
            })

    def test_planner_integration_and_optional_loader(self):
        imports = ["UMF.dll", "ZE_LOADER.dll", "kernel32.dll", "external.dll"]
        plan = compute_redist_plan({"app.dll": imports}, [], self_dlls=["app.dll"])
        self.assertEqual(plan["level_zero_loader_needed"], ["ze_loader.dll"])
        self.assertEqual(list(self.bundle(plan)["manifest"]["dlls"]), ["umf.dll"])
        self.assertEqual(self.bundle(plan, include_ze_loader=True)["missing_dlls"], ["ze_loader.dll"])
        loader = self.fixture("compiler/latest/bin/ze_loader.dll")
        result = self.bundle(plan, include_ze_loader=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["manifest"]["dlls"]["ze_loader.dll"]["source"], str(loader))
        self.assertEqual(result["manifest"], self.bundle(["UMF.dll"], include_ze_loader=True)["manifest"])
        self.assertEqual(list(self.bundle(["ze_loader.dll"])["manifest"]["dlls"]), ["ze_loader.dll"])
        plan["level_zero_loader_needed"] = []
        self.assertEqual(list(self.bundle(plan, include_ze_loader=True)["manifest"]["dlls"]), ["umf.dll"])

    def test_missing_dll_stages_only_found_files(self):
        result = self.bundle(["UMF.dll", "absent.DLL", "ABSENT.dll"], copy_files=True)
        self.assertFalse(result["ok"])
        self.assertFalse(result["dry_run"])
        self.assertEqual(result["missing_dlls"], ["absent.dll"])
        self.assertEqual(result["copied_dlls"], ["umf.dll"])
        self.assertEqual(list((self.out / "redist").iterdir()), [self.out / "redist/umf.dll"])
        manifest = json.loads((self.out / "redist_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest, result["manifest"])
        self.assertEqual(manifest["missing_dlls"], ["absent.dll"])
        self.assertFalse(manifest["dry_run"])

    def test_missing_licenses_warn_without_fabricating_files(self):
        self.fixture("compiler/latest/licensing/image.png")
        self.fixture("compiler/latest/notice.txt")
        self.assertEqual(mod.collect_license_texts(self.root, self.out), [])
        self.assertFalse(self.out.exists())
        for writing in (False, True):
            result = self.bundle(copy_files=writing)
            self.assertTrue(result["ok"])
            self.assertTrue(result["warnings"])
            self.assertTrue(result["manifest"]["license_files_missing"])
            self.assertEqual(result["manifest"]["license_files"], [])
            self.assertFalse((self.out / "licenses").exists())

    def test_license_categories_and_collision_numbering(self):
        sources = {
            "root/LICENSE": self.fixture("LICENSE"),
            "compiler/LICENSE.txt": self.fixture("compiler/latest/LICENSE.txt"),
            "compiler/LICENSE-extra": self.fixture("compiler/latest/share/doc/LICENSE-extra"),
            "tbb/notice.md": self.fixture("tbb/latest/license/notice.md"),
            "umf/license-third-party.txt": self.fixture("umf/latest/license-third-party.txt"),
            "dnnl/one.HTML": self.fixture("dnnl/latest/licensing/one.HTML"),
            "mkl/notice_2.txt": self.fixture("mkl/latest/licensing/a/notice.txt"),
            "mkl/notice_3.txt": self.fixture("mkl/latest/licensing/b/notice.txt"),
        }
        existing = self.out / "mkl/notice.txt"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"original")
        paths = mod.collect_license_texts(str(self.root), self.out)
        self.assertEqual(paths, sorted(self.out / relative for relative in sources))
        self.assertEqual(existing.read_bytes(), b"original")
        for relative, source in sources.items():
            self.assertEqual((self.out / relative).read_bytes(), source.read_bytes())

    def test_license_file_count_size_and_parameter_limits(self):
        for i in range(42):
            self.fixture(f"licensing/notice_{i:02}.txt")
        big = self.fixture("licensing/00-huge.html")
        limit = 16 * 1024 * 1024
        with big.open("wb") as stream:
            stream.truncate(limit + 1)
        at_limit = self.fixture("licensing/01-allowed.html")
        with at_limit.open("wb") as stream:
            stream.truncate(limit)
        for number, error in [(-1, ValueError), (1.5, TypeError), (True, TypeError)]:
            with self.subTest(max_files=number), self.assertRaises(error):
                mod.collect_license_texts(self.root, self.out, max_files=number)
        self.assertEqual(mod.collect_license_texts(self.root, self.out, max_files=0), [])
        self.assertFalse(self.out.exists())
        files = mod.collect_license_texts(self.root, self.out)
        self.assertEqual(len(files), 40)
        self.assertEqual(files[0].stat().st_size, limit)
        self.assertEqual(files[-1].name, "notice_38.txt")
        self.assertFalse((self.out / "root" / big.name).exists())
        few = mod.collect_license_texts(self.root, self.work / "few", max_files=2)
        self.assertEqual([p.name for p in few], [at_limit.name, "notice_00.txt"])

    def test_unsafe_output_paths_even_with_force(self):
        for unsafe in (self.root, self.root / "child", self.work / "elsewhere/../oneAPI/sub",
                       ROOT / ".git/stage", Path("C:/wINDOWS/stage"),
                       Path(r"\\?\C:\Windows\stage"), Path("\\\\?\\" + str(self.root / "stage"))):
            with self.subTest(path=unsafe), self.assertRaises(ValueError):
                mod.collect_redist_bundle(
                    dll_plan_result=["umf.dll"], oneapi_root=self.root, out_dir=unsafe, force=True,
                )
        with self.assertRaises(ValueError):
            mod.collect_license_texts(self.root, self.root / "licenses")
        self.assertFalse((self.root / "licenses").exists())

    def test_nonempty_output_requires_force_and_preserves_unrelated_files(self):
        self.out.mkdir()
        self.assertTrue(self.bundle()["ok"])
        existing = self.out / "other.txt"
        existing.write_bytes(b"saved")
        for writing in (False, True):
            with self.assertRaises(FileExistsError):
                self.bundle(copy_files=writing)
        self.assertEqual(list(self.out.iterdir()), [existing])
        self.assertTrue(self.bundle(force=True)["dry_run"])
        self.assertEqual(list(self.out.iterdir()), [existing])
        self.assertTrue(self.bundle(copy_files=True, force=True)["ok"])
        self.assertEqual(existing.read_bytes(), b"saved")
        self.assertTrue((self.out / "redist_manifest.json").is_file())
        with self.assertRaises(FileExistsError):
            mod.collect_redist_bundle(
                dll_plan_result=[], oneapi_root=self.root, out_dir=existing, force=True,
            )

    def test_force_replaces_hard_links_without_changing_source(self):
        original = self.fixture("LICENSE.txt")
        content = original.read_bytes()
        (self.out / "redist").mkdir(parents=True)
        for name in ("redist/umf.dll", "redist_manifest.json"):
            os.link(original, self.out / name)
        self.assertTrue(self.bundle(force=True, copy_files=True)["ok"])
        self.assertEqual(original.read_bytes(), content)
        self.assertEqual((self.out / "redist/umf.dll").read_bytes(), self.dlls["umf.dll"].read_bytes())

    @unittest.skipUnless(sys.platform == "win32", "Windows directory junctions")
    def test_latest_junction_does_not_duplicate_versioned_files(self):
        import _winapi

        versioned = self.fixture("dnnl/2025.1/bin/dnnl.dll")
        latest = self.root / "dnnl/latest"
        _winapi.CreateJunction(str(versioned.parents[1]), str(latest))
        result = mod.discover_oneapi_runtime(self.root, ["dnnl.dll"])
        self.assertEqual(result["found"], {"dnnl.dll": str(latest / "bin/dnnl.dll")})
        self.assertEqual(result["ambiguous"], {})

    @unittest.skipUnless(sys.platform == "win32", "Windows directory junctions")
    def test_junctions_cannot_redirect_writes_or_source_search(self):
        import _winapi

        outside = self.work / "outside"
        outside.mkdir()
        (outside / "foreign.dll").write_bytes(b"foreign")
        _winapi.CreateJunction(str(outside), str(self.root / "compiler/latest/external"))
        self.assertEqual(self.bundle(["foreign.dll"])["missing_dlls"], ["foreign.dll"])
        self.out.mkdir()
        _winapi.CreateJunction(str(self.root), str(self.out / "redist"))
        with self.assertRaises(ValueError):
            self.bundle(force=True, copy_files=True)
        self.assertFalse((self.root / "sycl8.dll").exists())
        self.assertFalse((self.out / "redist_manifest.json").exists())

    def test_cli_plan_and_confirmation_guard(self):
        self.fixture("LICENSE.txt")
        plan = self.cli("plan", "--include-ze-loader")
        self.assertEqual(plan.returncode, 1, plan.stderr)
        result = json.loads(plan.stdout)
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["missing_dlls"], ["ze_loader.dll"])
        self.assertFalse(self.out.exists())
        for extra in ([], ["--force"], ["--y"]):
            rejected = self.cli("collect", *extra)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("--yes", rejected.stderr)
            self.assertFalse(self.out.exists())

    def test_cli_collect_round_trip_and_recompute_every_hash(self):
        compiler = self.fixture("compiler/latest/LICENSE.txt")
        top = self.fixture("LICENSE.txt")
        planned = self.cli("plan")
        self.assertEqual(planned.returncode, 0, planned.stderr)
        self.assertFalse(self.out.exists())
        collected = self.cli("collect", "--yes")
        self.assertEqual(collected.returncode, 0, collected.stderr)
        result = json.loads(collected.stdout)
        self.assertTrue(result["ok"])
        self.assertFalse(result["dry_run"])
        self.assertEqual(result["copied_dlls"], sorted(self.dlls))
        manifest = json.loads((self.out / "redist_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest, result["manifest"])
        self.assertEqual(manifest, {**json.loads(planned.stdout)["manifest"], "dry_run": False})
        self.assertEqual(manifest["license_files"], ["licenses/compiler/LICENSE.txt", "licenses/root/LICENSE.txt"])
        self.assertEqual((self.out / "licenses/root/LICENSE.txt").read_bytes(), top.read_bytes())
        self.assertEqual((self.out / "licenses/compiler/LICENSE.txt").read_bytes(), compiler.read_bytes())
        self.assertEqual(sorted(p.name for p in (self.out / "redist").iterdir()), sorted(self.dlls))
        for name, source in self.dlls.items():
            actual = (self.out / "redist" / name).read_bytes()
            self.assertEqual(actual, source.read_bytes())
            self.assertEqual(manifest["dlls"][name]["sha256"], hashlib.sha256(actual).hexdigest())
            self.assertEqual(manifest["dlls"][name]["bytes"], len(actual))
            self.assertEqual(manifest["dlls"][name]["source"], str(source))


if __name__ == "__main__":
    unittest.main()
