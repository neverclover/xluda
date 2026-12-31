"""CPU-only release tests. All binaries, kernels and deployment scripts are fixtures."""
from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import package_release as release


TEMP_ROOT = Path(r"G:\xluda-esimd\tmp") / "RA3_RELEASE_ZIP"
RUNTIME = (
    "cuda_a770_core.dll",
    "nvcuda.dll",
    "cudart64_12.dll",
    "cuda_a770_ptx.dll",
    "cuda_a770_layerb_l0.dll",
    "cuda_a770_esimd.dll",
    "cuda-a770-run.exe",
)


class PackageReleaseTests(unittest.TestCase):
    def setUp(self):
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(dir=TEMP_ROOT))
        self.addCleanup(shutil.rmtree, self.root)
        self.repo = self.root / "repo"
        self.source = self.root / "runtime"
        self.bundle = self.root / "bundle"
        self.archive = self.root / "release test.zip"
        self.sidecar = self.root / "release test.zip.sha256"
        self.work = self.root / "unpacked"

        self.source.mkdir()
        for name in (*RUNTIME, "test_fake.exe", "TEST_OTHER.EXE", "test_fake.dll",
                     "runtime.dat", "notice.txt", "debug.pdb"):
            (self.source / name).write_bytes(name.encode())

        self.payload = (
            "python/cuda_a770/__init__.py",
            "python/cuda_a770/kernels_dg2/a.zebin",
            "python/cuda_a770/kernels_dg2/manifest.json",
            "tests/suite/test_example.py",
            "tests/suite/data/sample.txt",
            "scripts/deploy-terminal.ps1",
            "scripts/uninstall-terminal.ps1",
            "scripts/build_esimd_kernels.py",
        )
        excluded = (
            "python/cuda_a770/__pycache__/x.pyc",
            "python/cuda_a770/__pycache__/ignored.txt",
            "python/.git/config",
            "python/stale.pyo",
            "tests/suite/.git",
            "tests/suite/__pycache__/x.pyc",
            "tests/old.pyc",
            "tests/cache.a770bin",
            "tests/cache.zebin",
            "tests/sub/cache.a770bin/data.bin",
            "tests/sub/cache.zebin/data.bin",
            "scripts/other.py",
        )
        for name in (*self.payload, *excluded):
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())

    def build(self, **overrides):
        args = dict(
            repo_root=self.repo, source_bin=self.source, out_dir=self.bundle,
            commit="abc123", compiler_info="MSVC 2022",
        )
        return release.build_release_staging(**{**args, **overrides})

    def test_build_and_verify_exact_payload(self):
        extra_name = "RUNTIME.DAT" if os.name == "nt" else "runtime.dat"
        manifest = self.build(extra_runtime_files=[
            extra_name, "absent.dat", "test_fake.exe", "TEST_OTHER.EXE", "test_fake.dll",
        ])
        expected = set(self.payload) | {f"bin/{name}" for name in (*RUNTIME, "runtime.dat")}
        self.assertEqual(set(manifest["files"]), expected)
        self.assertEqual(manifest["format_version"], 1)
        self.assertEqual(manifest["commit"], "abc123")
        self.assertEqual(manifest["compiler_info"], "MSVC 2022")
        self.assertEqual(datetime.fromisoformat(manifest["created_utc"]).utcoffset(), timedelta(0))
        self.assertEqual(manifest["oneapi_runtime_note"],
                         "oneAPI runtime DLLs required unless installed separately")
        disk = (self.bundle / "release_manifest.json").read_text(encoding="utf-8")
        self.assertEqual(disk.strip(), json.dumps(manifest, sort_keys=True, indent=2))
        for name in expected:
            source = self.source / name[4:] if name.startswith("bin/") else self.repo / name
            data = source.read_bytes()
            self.assertEqual((self.bundle / name).read_bytes(), data)
            self.assertEqual(manifest["files"][name],
                             {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
        self.assertEqual(release.verify_manifest(self.bundle), {
            "ok": True, "checked_files": len(expected), "missing": [],
            "mismatched": [], "extra": [], "error": None,
        })

    def test_hash_spans_multiple_chunks(self):
        data = bytes(range(256)) * 8192 + b"tail"
        path = self.source / "large.dll"
        path.write_bytes(data)
        self.assertEqual(release.sha256_file(path), hashlib.sha256(data).hexdigest())

    def test_same_size_tamper_and_wrong_byte_count(self):
        manifest = self.build()
        name = "bin/nvcuda.dll"
        path = self.bundle / name
        original = path.read_bytes()
        path.write_bytes(b"!" + original[1:])
        result = release.verify_manifest(self.bundle)
        self.assertFalse(result["ok"])
        self.assertEqual(result["mismatched"], [name])
        path.write_bytes(original)
        manifest["files"][name]["bytes"] += 1
        (self.bundle / release.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(release.verify_manifest(self.bundle)["mismatched"], [name])

    def test_missing_and_allowed_extras(self):
        self.build()
        name = "bin/nvcuda.dll"
        (self.bundle / name).unlink()
        extra = "tests/suite/local.log"
        (self.bundle / extra).write_bytes(b"log")
        result = release.verify_manifest(self.bundle)
        self.assertFalse(result["ok"])
        self.assertEqual(result["missing"], [name])
        self.assertEqual(result["extra"], [extra])
        shutil.copyfile(self.source / "nvcuda.dll", self.bundle / name)
        self.assertFalse(release.verify_manifest(self.bundle)["ok"])
        for pattern in (extra, "tests/suite/*.log"):
            result = release.verify_manifest(self.bundle, allow_extra_patterns=(pattern,))
            self.assertTrue(result["ok"], result)

    def test_invalid_manifests_return_errors(self):
        self.bundle.mkdir()
        for data in (None, b"{", b"\xff", b"{}", b"[]", b'{"files": null}'):
            with self.subTest(data=data):
                if data is not None:
                    (self.bundle / release.MANIFEST_NAME).write_bytes(data)
                result = release.verify_manifest(self.bundle)
                self.assertFalse(result["ok"])
                self.assertTrue(result["error"])
                self.assertEqual(result["checked_files"], 0)

    def test_staging_guards_and_force_replacement(self):
        self.bundle.mkdir()
        stale = self.bundle / "old"
        stale.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.build()
        with self.assertRaisesRegex(ValueError, "file name"):
            self.build(force=True, extra_runtime_files=["../other.dat"])
        self.assertEqual(stale.read_bytes(), b"keep")
        self.build(force=True)
        self.assertFalse(stale.exists())
        self.assertTrue(release.verify_manifest(self.bundle)["ok"])
        for path in (self.source, self.source / "child", self.repo, self.repo / "inside", self.root):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.build(out_dir=path, force=True)
        with self.assertRaisesRegex(ValueError, "source_bin"):
            self.build(source_bin=self.bundle / "bin", force=True)

    def test_failed_self_check_restores_previous_stage(self):
        self.bundle.mkdir()
        old = self.bundle / "old"
        old.write_bytes(b"previous release")
        with patch.object(release, "verify_manifest", return_value={"ok": False}) as verify:
            with self.assertRaisesRegex(ValueError, "self-check failed"):
                self.build(force=True)
            verify.assert_called_once_with(self.bundle.resolve())
        self.assertEqual(list(self.bundle.iterdir()), [old])
        self.assertEqual(old.read_bytes(), b"previous release")

    def test_missing_required_dlls_leave_old_stage_untouched(self):
        self.build()
        for name in RUNTIME[:4]:
            with self.subTest(name=name):
                path = self.source / name
                path.unlink()
                with self.assertRaisesRegex(ValueError, name):
                    self.build(force=True)
                shutil.copyfile(self.bundle / "bin" / name, path)
                self.assertTrue(release.verify_manifest(self.bundle)["ok"])

    def test_zip_is_deterministic_and_round_trips(self):
        manifest = self.build()
        release.pack_zip(self.bundle, self.archive)
        first = self.archive.read_bytes()
        digest = hashlib.sha256(first).hexdigest()
        self.assertEqual(self.sidecar.read_bytes(), f"{digest}  {self.archive.name}\n".encode())
        os.utime(self.bundle / "bin/nvcuda.dll", (1000000000, 1000000000))
        release.pack_zip(self.bundle, self.archive)
        self.assertEqual(self.archive.read_bytes(), first)
        with zipfile.ZipFile(self.archive) as archive:
            self.assertEqual(archive.namelist(), sorted([release.MANIFEST_NAME, *manifest["files"]]))
            for info in archive.infolist():
                self.assertEqual(info.date_time, (2024, 1, 1, 0, 0, 0))
                self.assertEqual(info.compress_type, zipfile.ZIP_DEFLATED)
        self.work.mkdir()
        result = release.verify_zip(self.archive, self.work)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["checked_files"], len(manifest["files"]))
        with self.assertRaises(FileExistsError):
            release.verify_zip(self.archive, self.work)

    def test_sidecar_failure_prevents_extraction(self):
        self.build()
        release.pack_zip(self.bundle, self.archive)
        self.sidecar.unlink()
        self.assertFalse(release.verify_zip(self.archive, self.work)["ok"])
        self.sidecar.write_text(f"{'0' * 64}  {self.archive.name}\n", encoding="utf-8")
        result = release.verify_zip(self.archive, self.work)
        self.assertFalse(result["ok"])
        self.assertIn("SHA-256", result["error"])
        self.assertFalse(self.work.exists())

    def test_good_outer_digest_does_not_hide_tampered_payload(self):
        self.build()
        (self.bundle / "bin/nvcuda.dll").write_bytes(b"bad")
        release.pack_zip(self.bundle, self.archive)
        result = release.verify_zip(self.archive, self.work)
        self.assertFalse(result["ok"])
        self.assertEqual(result["mismatched"], ["bin/nvcuda.dll"])

    def test_zip_slip_is_rejected_before_any_extraction(self):
        outside = self.root / "evil"
        for name in ("../evil", r"..\evil", "a/../../evil", outside.as_posix()):
            with self.subTest(name=name):
                with zipfile.ZipFile(self.archive, "w") as archive:
                    archive.writestr("first.txt", b"must not be extracted either")
                    archive.writestr(name, b"escape")
                digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
                self.sidecar.write_text(f"{digest}  {self.archive.name}\n", encoding="utf-8")
                result = release.verify_zip(self.archive, self.work)
                self.assertFalse(result["ok"])
                self.assertIn("Unsafe", result["error"])
                self.assertFalse(outside.exists())
                self.assertFalse((self.work / "first.txt").exists())

    def run_cli(self, *args, status=0):
        process = subprocess.run(
            [sys.executable, "-B", release.__file__, *args],
            env={**os.environ, "TMPDIR": str(self.root), "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(process.returncode, status, process.stdout + process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result["ok"], status == 0)
        return result

    def test_cli_success_and_failure_json(self):
        self.run_cli(
            "build", "--repo-root", self.repo, "--source-bin", self.source,
            "--out-dir", self.bundle, "--commit", "xyz", "--compiler-info", "MSVC",
            "--extra-file", "runtime.dat", "--extra-file", "notice.txt", "--zip", self.archive,
        )
        self.assertTrue((self.bundle / "bin/runtime.dat").exists())
        self.assertTrue((self.bundle / "bin/notice.txt").exists())
        self.run_cli("verify", "--bundle-dir", self.bundle)
        self.run_cli("verify", "--zip", self.archive)
        self.run_cli("verify-zip", "--zip", self.archive, "--work-dir", self.work)
        self.run_cli("verify-zip", "--zip", self.archive, "--work-dir", self.work, status=2)
        (self.bundle / "bin/nvcuda.dll").unlink()
        result = self.run_cli("verify", "--bundle-dir", self.bundle, status=2)
        self.assertEqual(result["missing"], ["bin/nvcuda.dll"])

    def test_unicode_archive_and_payload_round_trip(self):
        name = "python/cuda_a770/示例/内核 Δ.txt"
        data = "第一行\ncafé\n".encode("utf-8")
        path = self.repo / name
        path.parent.mkdir()
        path.write_bytes(data)
        manifest = self.build()
        self.assertEqual(manifest["files"][name],
                         {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        archive = self.root / "发行包 Δ.zip"
        release.pack_zip(self.bundle, archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        self.assertEqual(archive.with_suffix(".zip.sha256").read_bytes(),
                         f"{digest}  {archive.name}\n".encode("utf-8"))
        with zipfile.ZipFile(archive) as packed:
            self.assertEqual(packed.read(name), data)
        result = release.verify_zip(archive, self.work)
        self.assertTrue(result["ok"], result)
        self.assertEqual((self.work / name).read_bytes(), data)

    def test_empty_directories_omitted_but_empty_files_preserved(self):
        directory = "tests/suite/empty"
        name = "tests/suite/data/zero.txt"
        (self.repo / directory).mkdir()
        (self.repo / name).touch()
        manifest = self.build()
        self.assertFalse((self.bundle / directory).exists())
        self.assertEqual(manifest["files"][name],
                         {"bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()})
        (self.bundle / directory).mkdir()
        release.pack_zip(self.bundle, self.archive)
        with zipfile.ZipFile(self.archive) as packed:
            self.assertNotIn(directory + "/", packed.namelist())
            self.assertEqual(packed.read(name), b"")
        result = release.verify_zip(self.archive, self.work)
        self.assertTrue(result["ok"], result)
        self.assertFalse((self.work / directory).exists())
        self.assertEqual((self.work / name).read_bytes(), b"")


class ReleaseValidationTests(unittest.TestCase):
    """Exercise individual validators without staging an entire fake repository."""

    def setUp(self):
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=TEMP_ROOT)))
        self.manifest = self.root / release.MANIFEST_NAME

    def test_unsupported_or_non_integer_manifest_version(self):
        for version in (0, 2, "1", None, True, 1.0):
            with self.subTest(version=version):
                self.manifest.write_text(
                    json.dumps({"format_version": version, "files": {}}), encoding="utf-8"
                )
                result = release.verify_manifest(self.root)
                self.assertFalse(result["ok"])
                self.assertIn("format_version", result["error"])
                self.assertEqual(result["checked_files"], 0)

    def test_manifest_byte_count_must_be_an_integer(self):
        (self.root / "one").write_bytes(b"x")
        for size in (True, 1.0, "1", -1):
            with self.subTest(size=size):
                record = {"sha256": hashlib.sha256(b"x").hexdigest(), "bytes": size}
                self.manifest.write_text(json.dumps({
                    "format_version": 1, "files": {"one": record},
                }), encoding="utf-8")
                result = release.verify_manifest(self.root)
                self.assertFalse(result["ok"])
                self.assertIn("one", result["error"])

    def test_eight_mib_random_file_with_partial_last_chunk(self):
        mib = 1024 * 1024
        data = os.urandom(8 * mib + 17)
        path = self.root / "random.bin"
        path.write_bytes(data)
        with path.open("rb") as source, patch.object(Path, "open") as mocked_open:
            read = mocked_open.return_value.__enter__.return_value.read
            read.side_effect = source.read
            self.assertEqual(release.sha256_file(path), hashlib.sha256(data).hexdigest())
            self.assertGreaterEqual(read.call_count, 9)
            for request in read.call_args_list:
                self.assertEqual(request.args, (mib,))

    def make_archive(self, members):
        archive = self.root / "input.zip"
        with zipfile.ZipFile(archive, "w") as packed:
            for name, data in members:
                packed.writestr(name, data)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        archive.with_suffix(".zip.sha256").write_text(
            f"{digest}  {archive.name}\n", encoding="utf-8"
        )
        return archive

    def test_absolute_and_drive_paths_rejected_before_extraction(self):
        for name in ("/rooted.txt", "C:/rooted.txt", "C:relative.txt", r"C:\rooted.txt"):
            with self.subTest(name=name):
                archive = self.make_archive([("first.txt", b"first"), (name, b"data")])
                with patch.object(zipfile.ZipFile, "extractall") as extract:
                    result = release.verify_zip(archive, self.root / "out")
                    extract.assert_not_called()
                self.assertFalse(result["ok"])
                self.assertIn("Unsafe", result["error"])

    def test_zip_file_cannot_also_be_a_parent_directory(self):
        for first, second in (("bin", "bin/tool.exe"), ("bin/tool.exe", "bin")):
            with self.subTest(first=first):
                archive = self.make_archive([("first.txt", b"first"), (first, b"a"), (second, b"b")])
                work = self.root / ("parent-first" if first == "bin" else "child-first")
                work.mkdir()
                result = release.verify_zip(archive, work)
                self.assertFalse(result["ok"])
                self.assertTrue(result["error"])
                self.assertEqual(list(work.iterdir()), [])

    def test_explicit_zip_directory_can_have_children(self):
        data = b"payload"
        record = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        manifest = {"format_version": 1, "files": {"bin/tool.exe": record}}
        archive = self.make_archive([
            ("bin/tool.exe", data), ("bin/", b""), (release.MANIFEST_NAME, json.dumps(manifest)),
        ])
        work = self.root / "out"
        result = release.verify_zip(archive, work)
        self.assertTrue(result["ok"], result)
        self.assertEqual((work / "bin/tool.exe").read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
