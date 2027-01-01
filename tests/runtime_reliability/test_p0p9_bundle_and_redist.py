"""Integration tests for P0.6 verified redist packaging and P0.9 doctor packaging/wrapper.

All binary fixtures are synthetic tiny PE byte strings built in memory; no external
files are downloaded and no DLLs are loaded. PowerShell scripts are tested via real
powershell.exe AST parsing and guard execution on temporary directories.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from scripts import package_release as release
from scripts import collect_redist_runtime as cr
from scripts import build_doctor_exports as bde
from tools import redist_release_audit as rra


INTEG_ROOT = Path(__file__).resolve().parents[2]
TMP_BASE = Path(r"G:\xluda-esimd\tmp") / "P0P9_BUNDLE_TESTS"
REAL_TOOL = INTEG_ROOT / "tools" / "xluda_doctor.py"
REAL_CMD = INTEG_ROOT / "scripts" / "xluda-doctor.cmd"
REAL_NOTICE = INTEG_ROOT / "scripts" / "release_boundary_notice.md"
REAL_DEPLOY = INTEG_ROOT / "scripts" / "deploy-terminal.ps1"
REAL_GUARD_PS1 = INTEG_ROOT / "scripts" / "release_manifest_guard.ps1"


def make_export_pe(names) -> bytes:
    """Minimal valid PE32+ image with only an export directory (no imports)."""
    ns = sorted(set(names))
    raw_off, sec_rva = 0x200, 0x1000
    names_arr_rva = sec_rva + 40
    body = bytearray(40 + 4 * len(ns))
    str_rvas = []
    for n in ns:
        b = n.encode("ascii") + b"\0"
        str_rvas.append(sec_rva + len(body))
        body.extend(b)
    struct.pack_into("<{0}I".format(len(str_rvas)), body, 40, *str_rvas)
    struct.pack_into("<IIHH7I", body, 0, 0, 0, 0, 0, sec_rva, 1,
                     len(ns) * 2, len(ns), names_arr_rva + 8, names_arr_rva, names_arr_rva + 16)
    body.extend(bytes((-len(body)) % 512))
    opt_size = 240
    image = bytearray(raw_off)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, 0x80)
    image[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", image, 0x84, 0x8664, 1, 0, 0, 0, opt_size, 0x2022)
    opt = 0x80 + 24
    struct.pack_into("<H", image, opt, 0x20B)
    struct.pack_into("<Q", image, opt + 24, 0x140000000)
    struct.pack_into("<II", image, opt + 32, 0x1000, 0x200)
    struct.pack_into("<II", image, opt + 56, 0x2000, 0x200)
    directories = opt + 112
    struct.pack_into("<I", image, directories - 4, 16)
    struct.pack_into("<II", image, directories, sec_rva, 40)
    struct.pack_into("<8sIIIIIIHHI", image, opt + opt_size,
                     b".rdata", len(body), sec_rva, len(body), raw_off, 0, 0, 0, 0, 0x40000040)
    image.extend(body)
    return bytes(image)


class P0P9BundleTests(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=str(TMP_BASE))
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def make_fake_oneapi(self, root: Path, *, omit_dll: str | None = None,
                         skip_license_comp: str | None = None) -> Path:
        for comp in ("compiler", "mkl", "dnnl", "tbb", "umf", "tcm", "ocloc"):
            (root / comp / "latest" / "bin").mkdir(parents=True, exist_ok=True)
            if comp != skip_license_comp:
                ld = root / comp / "latest" / "share" / "doc" / comp
                ld.mkdir(parents=True, exist_ok=True)
                (ld / "license.txt").write_text(f"Synthetic license for {comp}\n", encoding="utf-8")
        # Place every MEASURED DLL in a sensible component dir matching search_subdirs priority
        for idx, name in enumerate(cr.MEASURED_DRIVER_ONLY_REDIST_DLLS):
            if omit_dll and name.lower() == omit_dll.lower():
                continue
            comp = "compiler"
            if name in ("umf.dll",):
                comp = "umf"
            elif name in ("tcm.dll", "libhwloc-15.dll"):
                comp = "tcm"
            elif name == "tbb12.dll":
                comp = "tbb"
            elif name.startswith("mkl_"):
                comp = "mkl"
            elif name == "dnnl.dll":
                comp = "dnnl"
            elif name in ("ocloc64.dll", "opencl-clang264.dll", "igc-default64.dll", "igdfcl64.dll"):
                comp = "ocloc"
            d = root / comp / "latest" / "bin"
            (d / name).write_bytes(make_export_pe([f"exp_{idx}"]))
        return root

    def make_fixture_repo_and_bin(self) -> tuple[Path, Path]:
        repo = self.root / "repo"
        source = self.root / "source_bin"
        for rel in ("python/cuda_a770/__init__.py", "tests/test_x.py"):
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("# fixture\n", encoding="utf-8")
        (repo / "tools").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REAL_TOOL, repo / "tools" / "xluda_doctor.py")
        (repo / "scripts").mkdir(parents=True, exist_ok=True)
        for s in ("deploy-terminal.ps1", "uninstall-terminal.ps1", "build_esimd_kernels.py",
                  "release_manifest_guard.ps1", "build_doctor_exports.py"):
            sp = INTEG_ROOT / "scripts" / s
            if sp.is_file():
                shutil.copy2(sp, repo / "scripts" / s)
        shutil.copy2(REAL_CMD, repo / "scripts" / "xluda-doctor.cmd")
        shutil.copy2(REAL_NOTICE, repo / "scripts" / "release_boundary_notice.md")

        source.mkdir(parents=True, exist_ok=True)
        import re
        dep_txt = REAL_DEPLOY.read_text(encoding="utf-8")
        block = dep_txt.split("$runtimeFiles = @(", 1)[1].split(")", 1)[0]
        dep_runtime_names = re.findall(r'"([^"]+)"', block)
        self.assertGreaterEqual(len(dep_runtime_names), 30)
        for name in sorted(set(list(dep_runtime_names) + list(release.REQUIRED_DLLS) + ["cuda_a770_layerb_l0.dll"])):
            if name.lower().endswith(".dll"):
                (source / name).write_bytes(make_export_pe(["cudaMalloc", "cublasCreate_v2", "cuInit"]))
            else:
                (source / name).write_bytes(b"MZ fixture exe")
        (source / "test_should_be_excluded.exe").write_bytes(b"MZ test exe")
        return repo, source

    def run_guard_ps1(self, bundle: Path):
        p = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(REAL_GUARD_PS1), "-BundleDir", str(bundle)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        lines = [l for l in (p.stdout or "").splitlines() if l.strip().startswith("{")]
        data = json.loads(lines[-1]) if lines else None
        return p.returncode, data, (p.stdout or "") + (p.stderr or "")

    def test_measured_redist_constants_and_legacy_subdirs_preserved(self):
        self.assertEqual(len(cr.MEASURED_DRIVER_ONLY_REDIST_DLLS), 25)
        self.assertEqual(len(set(cr.MEASURED_DRIVER_ONLY_REDIST_DLLS)), 25)
        self.assertEqual(cr.ONEAPI_REDIST_SUBDIRS, ("compiler", "mkl", "dpcpp-ct", "dnnl", "tbb", "umf"))
        self.assertIn("ocloc", cr.DRIVER_ONLY_SEARCH_SUBDIRS)
        self.assertIn("tcm", cr.DRIVER_ONLY_SEARCH_SUBDIRS)
        for n in cr.MEASURED_DRIVER_ONLY_REDIST_DLLS:
            self.assertEqual(n, n.lower())

    def test_stage_driver_only_redist_happy_and_collision_guard(self):
        oa = self.make_fake_oneapi(self.root / "oa")
        bdir = self.root / "bundle"
        sbin = bdir / "bin"
        sbin.mkdir(parents=True)
        (sbin / "cuda_a770_core.dll").write_bytes(b"MZ xluda")
        info = cr.stage_driver_only_redist_into_bin(oneapi_root=oa, stage_bin_dir=sbin, bundle_root=bdir)
        self.assertTrue(info["ok"])
        self.assertEqual(info["redist_dll_count"], 25)
        self.assertEqual(info["redist_manifest_path"], str(bdir / "redist_manifest.json"))
        self.assertTrue((bdir / "redist_manifest.json").is_file())
        for comp in cr.DRIVER_ONLY_LICENSE_COMPONENTS:
            ld = bdir / "licenses" / comp
            self.assertTrue(ld.is_dir(), comp)
            self.assertTrue(any(p.stat().st_size > 0 for p in ld.iterdir()))
        self.assertEqual((sbin / "cuda_a770_core.dll").read_bytes(), b"MZ xluda")
        m = json.loads((bdir / "redist_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["profile"], cr.DRIVER_ONLY_REDIST_PROFILE)
        self.assertEqual(len(m["redist_files"]), 25)
        with self.assertRaises(ValueError):
            cr.stage_driver_only_redist_into_bin(oneapi_root=oa, stage_bin_dir=sbin, bundle_root=bdir)

    def test_stage_driver_only_redist_missing_dll_fails_closed(self):
        oa = self.make_fake_oneapi(self.root / "oa_miss", omit_dll="ocloc64.dll")
        bdir = self.root / "b_miss"
        sbin = bdir / "bin"
        sbin.mkdir(parents=True)
        with self.assertRaises(ValueError):
            cr.stage_driver_only_redist_into_bin(oneapi_root=oa, stage_bin_dir=sbin, bundle_root=bdir)
        self.assertFalse((bdir / "redist_manifest.json").exists())

    def test_stage_driver_only_redist_missing_component_license_fails_closed(self):
        oa = self.make_fake_oneapi(self.root / "oa_lic", skip_license_comp="tcm")
        bdir = self.root / "b_lic"
        sbin = bdir / "bin"
        sbin.mkdir(parents=True)
        with self.assertRaises(ValueError):
            cr.stage_driver_only_redist_into_bin(oneapi_root=oa, stage_bin_dir=sbin, bundle_root=bdir)
        self.assertFalse((bdir / "redist_manifest.json").exists())

    def test_build_doctor_exports_cli_and_rejects_non_dll_output(self):
        bdir = self.root / "pebin"
        bdir.mkdir()
        (bdir / "a.dll").write_bytes(make_export_pe(["foo", "bar"]))
        (bdir / "B.DLL").write_bytes(make_export_pe(["baz"]))
        out = self.root / "out_exports.json"
        self.assertEqual(bde.main(["--bin-dir", str(bdir), "--out", str(out)]), 0)
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(data["dll_count"], 2)
        self.assertEqual(data["dll_exports"]["a.dll"], ["bar", "foo"])
        self.assertEqual(data["dll_exports"]["b.dll"], ["baz"])
        self.assertEqual(bde.main(["--bin-dir", str(bdir), "--out", str(self.root / "bad.dll")]), 2)

    def test_package_release_full_bundle_cli_with_doctor_redist_and_cross_audit(self):
        repo, source = self.make_fixture_repo_and_bin()
        oa = self.make_fake_oneapi(self.root / "oa_full")
        bundle = self.root / "rel_bundle"
        zip_path = self.root / "rel_bundle.zip"
        rc = release.main([
            "build", "--repo-root", str(repo), "--source-bin", str(source),
            "--out-dir", str(bundle), "--commit", "abc123",
            "--include-doctor", "--include-redist", "--oneapi-root", str(oa),
            "--zip", str(zip_path),
        ])
        self.assertEqual(rc, 0)
        for rel in ("tools/xluda_doctor.py", "tools/doctor_exports.json", "tools/xluda-doctor.cmd",
                    "COMPATIBILITY_BOUNDARIES.md", "redist_manifest.json", "release_manifest.json"):
            self.assertTrue((bundle / rel).is_file(), rel)
        self.assertTrue(release.verify_manifest(bundle)["ok"])
        self.assertTrue(release.verify_zip(zip_path, self.root / "unpacked_check")["ok"])

        # Cross-audit the staged release using pool's independent redist_release_audit
        audit = rra.audit_staging_directory(
            bundle,
            required_files=[
                "tools/xluda_doctor.py", "tools/doctor_exports.json", "tools/xluda-doctor.cmd",
                "COMPATIBILITY_BOUNDARIES.md",
            ],
            redist_dll_names=tuple(cr.MEASURED_DRIVER_ONLY_REDIST_DLLS),
        )
        self.assertTrue(audit["ok"], json.dumps(audit, ensure_ascii=False)[:1500])
        self.assertEqual(audit["redist_dlls_missing"], [])
        self.assertTrue(len(audit["license_files_found"]) >= 7)

        # Run the bundled doctor via its .cmd wrapper (normal Python available)
        out_json = self.root / "doctor_report.json"
        cmd_run = subprocess.run(
            ["cmd.exe", "/d", "/c", str(bundle / "tools" / "xluda-doctor.cmd"),
             str(bundle), "--json", str(out_json)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        self.assertEqual(cmd_run.returncode, 0, cmd_run.stderr + cmd_run.stdout[-500:])
        self.assertIn("XLUDA doctor", cmd_run.stdout)
        self.assertTrue(out_json.is_file())
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(loaded["symbol_check"]["status"], "checked")
        self.assertGreaterEqual(len(loaded["files_scanned_pe"]), 25)
        de = json.loads((bundle / "tools" / "doctor_exports.json").read_text(encoding="utf-8"))
        self.assertIn("cudaMalloc", de["dll_exports"]["cudart64_12.dll"])

    def test_wrapper_cmd_no_python_on_path_returns_2_cleanly(self):
        tdir = self.root / "tools_only"
        tdir.mkdir()
        shutil.copy2(REAL_TOOL, tdir / "xluda_doctor.py")
        shutil.copy2(REAL_CMD, tdir / "xluda-doctor.cmd")
        fake_path = self.root / "empty_path_with_where"
        fake_path.mkdir()
        shutil.copy2(Path(os.environ["SystemRoot"]) / "System32" / "where.exe", fake_path / "where.exe")
        env = dict(os.environ)
        env["PATH"] = str(fake_path)
        r = subprocess.run(
            [str(Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe"), "/d", "/c", str(tdir / "xluda-doctor.cmd"), str(tdir)],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        self.assertEqual(r.returncode, 2, f"stdout={r.stdout} stderr={r.stderr}")
        self.assertIn("Python 3 was not found", r.stderr + r.stdout)

    def test_wrapper_cmd_missing_script_returns_2(self):
        tdir = self.root / "tools_missing"
        tdir.mkdir()
        shutil.copy2(REAL_CMD, tdir / "xluda-doctor.cmd")
        r = subprocess.run(["cmd.exe", "/d", "/c", str(tdir / "xluda-doctor.cmd"), str(tdir)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        self.assertEqual(r.returncode, 2)
        self.assertIn("xluda_doctor.py not found", r.stderr + r.stdout)

    def test_powershell_guard_valid_bundle_ok(self):
        repo, source = self.make_fixture_repo_and_bin()
        bundle = self.root / "b_ok"
        self.assertEqual(release.main(["build", "--repo-root", str(repo), "--source-bin", str(source),
                                      "--out-dir", str(bundle), "--commit", "c1"]), 0)
        rc, data, _ = self.run_guard_ps1(bundle)
        self.assertEqual(rc, 0)
        self.assertTrue(data["ok"])
        self.assertGreaterEqual(data["checked_files"], 4)
        self.assertEqual(data["extra"], [])
        self.assertEqual(data["mismatched"], [])

    def test_powershell_guard_detects_tamper_and_extra_file(self):
        repo, source = self.make_fixture_repo_and_bin()
        bundle = self.root / "b_tamper"
        self.assertEqual(release.main(["build", "--repo-root", str(repo), "--source-bin", str(source),
                                      "--out-dir", str(bundle), "--commit", "c1"]), 0)
        target = bundle / "python" / "cuda_a770" / "__init__.py"
        target.write_text("# tampered content\n", encoding="utf-8")
        rc, data, _ = self.run_guard_ps1(bundle)
        self.assertEqual(rc, 2)
        self.assertFalse(data["ok"])
        self.assertIn("python/cuda_a770/__init__.py", data["mismatched"])

        target.write_text("# fixture\n", encoding="utf-8")
        (bundle / "bin" / "injected_extra.dll").write_bytes(b"MZ extra")
        rc2, data2, _ = self.run_guard_ps1(bundle)
        self.assertEqual(rc2, 2)
        self.assertIn("bin/injected_extra.dll", data2["extra"])

    def test_powershell_guard_detects_missing_file(self):
        repo, source = self.make_fixture_repo_and_bin()
        bundle = self.root / "b_missing"
        self.assertEqual(release.main(["build", "--repo-root", str(repo), "--source-bin", str(source),
                                      "--out-dir", str(bundle), "--commit", "c1"]), 0)
        victim = bundle / "python" / "cuda_a770" / "__init__.py"
        victim.unlink()
        rc, data, _ = self.run_guard_ps1(bundle)
        self.assertEqual(rc, 2)
        self.assertIn("python/cuda_a770/__init__.py", data["missing"])

    def test_powershell_guard_rejects_traversal_manifest_without_reading_outside(self):
        bdir = self.root / "b_unsafe"
        bdir.mkdir()
        outside_marker = "OUTSIDE_CONTENT_MARKER_DO_NOT_READ_987"
        (self.root / "outside_payload.bin").write_text(outside_marker, encoding="utf-8")
        m = {
            "format_version": 1,
            "files": {"../outside_payload.bin": {"sha256": "0" * 64, "bytes": 10}},
        }
        (bdir / "release_manifest.json").write_text(json.dumps(m), encoding="utf-8")
        rc, data, raw_out = self.run_guard_ps1(bdir)
        self.assertEqual(rc, 2)
        self.assertIsNotNone(data)
        self.assertFalse(data["ok"])
        self.assertIn("../outside_payload.bin", data["unsafe_paths"])
        self.assertTrue(outside_marker not in raw_out)

    def test_powershell_guard_rejects_non_integer_format_version(self):
        bdir = self.root / "b_float_ver"
        bdir.mkdir()
        m = {"format_version": 1.5, "files": {"a.bin": {"sha256": "0" * 64, "bytes": 1}}}
        (bdir / "release_manifest.json").write_text(json.dumps(m), encoding="utf-8")
        rc, data, _ = self.run_guard_ps1(bdir)
        self.assertEqual(rc, 2)
        self.assertIsNotNone(data)
        self.assertFalse(data["ok"])

    def test_deploy_and_guard_powershell_ast_syntax_and_guard_before_install_writes(self):
        ps_check = (
            "$errs = $null; $tok = $null;"
            "[System.Management.Automation.Language.Parser]::ParseFile($args[0], [ref]$tok, [ref]$errs) | Out-Null;"
            "[System.Management.Automation.Language.Parser]::ParseFile($args[1], [ref]$tok, [ref]$errs) | Out-Null;"
            "Write-Output ('ERRCOUNT=' + $errs.Count)"
        )
        # Parse each file separately so errors count per file is exact
        for script in (REAL_DEPLOY, REAL_GUARD_PS1):
            cmd = (
                f"$errs = $null; $tok = $null; "
                f"[System.Management.Automation.Language.Parser]::ParseFile('{str(script)}', [ref]$tok, [ref]$errs) | Out-Null; "
                f"Write-Output ('ERRCOUNT=' + $errs.Count)"
            )
            r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("ERRCOUNT=0", r.stdout, r.stdout + r.stderr)
        txt = REAL_DEPLOY.read_text(encoding="utf-8")
        self.assertIn("[switch]$VerifyReleaseManifest", txt)
        self.assertIn("release_manifest_guard.ps1", txt)
        idx_guard = txt.index("& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $guardScript")
        idx_mkdir = txt.index("New-Item -ItemType Directory -Force -Path $binDir")
        self.assertLess(idx_guard, idx_mkdir)


class DeployTempInstallTests(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=str(TMP_BASE))
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        helper = P0P9BundleTests("setUp")
        helper.root = self.root
        self._helper = helper

    def _user_path(self) -> str:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", "[Environment]::GetEnvironmentVariable('Path', 'User')"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        return r.stdout.strip()

    def test_deploy_temp_install_no_user_env_changes_and_ocloc_path_roundtrip(self):
        self._helper.root = self.root
        repo, source = self._helper.make_fixture_repo_and_bin()
        oa = self._helper.make_fake_oneapi(self.root / "oa_dep")
        bundle = self.root / "bundle_dep"
        self.assertEqual(release.main([
            "build", "--repo-root", str(repo), "--source-bin", str(source),
            "--out-dir", str(bundle), "--commit", "dep_test",
            "--include-doctor", "--include-redist", "--oneapi-root", str(oa),
        ]), 0)

        up_before = self._user_path()
        prof_path = Path(os.environ["USERPROFILE"]) / "Documents" / "WindowsPowerShell" / "Microsoft.PowerShell_profile.ps1"
        prof_before = prof_path.read_bytes() if prof_path.is_file() else None
        install_root = self.root / "temp_install"

        r = subprocess.run([
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REAL_DEPLOY),
            "-SourceBinDir", str(bundle / "bin"), "-InstallRoot", str(install_root),
            "-VerifyReleaseManifest", "-NoUserEnvChanges",
            "-VenvPython", "python", "-TestbedRoot", "",
            "-OneApiRoot", str(self.root / "no_oneapi_root"), "-RepoRoot", str(repo),
        ], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        self.assertEqual(r.returncode, 0, (r.stderr or "")[-1000:] + (r.stdout or "")[-1000:])
        self.assertEqual(self._user_path(), up_before)
        self.assertEqual(prof_path.read_bytes() if prof_path.is_file() else None, prof_before)

        self.assertTrue((install_root / "bin" / "ocloc64.dll").is_file())
        self.assertTrue((install_root / "tools" / "xluda-doctor.cmd").is_file())
        self.assertTrue((install_root / "tools" / "doctor_exports.json").is_file())
        self.assertTrue((install_root / "COMPATIBILITY_BOUNDARIES.md").is_file())
        self.assertTrue((install_root / "licenses").is_dir())
        py_cmd = (install_root / "cli" / "cuda-a770-python.cmd").read_text(encoding="ascii")
        self.assertIn("OCLOC_PATH", py_cmd)

        ps = (
            f". '{install_root / 'profile.ps1'}';"
            "$before = [Environment]::GetEnvironmentVariable('OCLOC_PATH', 'Process');"
            "$path0 = $env:PATH;"
            "cuda-a770-on -Quiet;"
            "$onVal = $env:OCLOC_PATH;"
            "cuda-a770-off -Quiet;"
            "$offVal = [Environment]::GetEnvironmentVariable('OCLOC_PATH', 'Process');"
            "$offPath = $env:PATH;"
            "[ordered]@{before_null=($null -eq $before); off_null=($null -eq $offVal); on_ocloc=[string]$onVal; path_ok=($path0 -eq $offPath)} | ConvertTo-Json -Compress"
        )
        env = {k: v for k, v in os.environ.items() if k.upper() != "OCLOC_PATH"}
        r2 = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        line = [l for l in r2.stdout.splitlines() if l.strip().startswith("{")][-1]
        res = json.loads(line)
        self.assertTrue(res["before_null"])
        self.assertTrue(res["off_null"])
        self.assertTrue(res["path_ok"])
        self.assertEqual(res["on_ocloc"].lower(), str(install_root / "bin" / "ocloc64.dll").lower())

    def test_deploy_verify_manifest_refuses_tampered_bundle_before_creating_install_root(self):
        self._helper.root = self.root
        repo, source = self._helper.make_fixture_repo_and_bin()
        bundle = self.root / "bundle_tamper"
        self.assertEqual(release.main([
            "build", "--repo-root", str(repo), "--source-bin", str(source),
            "--out-dir", str(bundle), "--commit", "dep_test",
        ]), 0)
        # Tamper a manifest-listed file after packaging
        victim = bundle / "python" / "cuda_a770" / "__init__.py"
        victim.write_text("tampered\n", encoding="utf-8")
        install_root = self.root / "never_created_install"
        r = subprocess.run([
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REAL_DEPLOY),
            "-SourceBinDir", str(bundle / "bin"), "-InstallRoot", str(install_root),
            "-VerifyReleaseManifest", "-NoUserEnvChanges",
            "-VenvPython", "python", "-TestbedRoot", "",
            "-OneApiRoot", str(self.root / "no_oneapi"), "-RepoRoot", str(repo),
        ], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(install_root.exists(), "InstallRoot must not be created when manifest verification fails")


if __name__ == "__main__":
    unittest.main()
