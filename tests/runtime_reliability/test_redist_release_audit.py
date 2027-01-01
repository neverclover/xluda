"""CPU-only release audit tests with disposable, synthetic text payloads."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import redist_release_audit as audit


TEMP_ROOT = Path(r"G:\xluda-esimd\tmp\NX3K2_RELEASE_AUDIT_TOOL")


class ReleaseAuditTests(unittest.TestCase):
    def setUp(self):
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=TEMP_ROOT)))
        self.stage = self.root / "release stage"
        self.stage.mkdir()
        self.manifest = self.stage / "release_manifest.json"
        self.files = {}

    def put(self, name, text="fixture"):
        path = self.stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
        data = text.encode("utf-8")
        self.files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        return path

    def write_manifest(self):
        document = {"format_version": 1, "files": self.files}
        self.manifest.write_text(json.dumps(document), encoding="utf-8")

    def cli(self, *args):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = audit.main([str(arg) for arg in args])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_package_manifest_required_runtime_and_licenses(self):
        self.put("bin/Core.dll")
        self.put("bin/Runtime.DLL")
        self.put("licenses/redist/LICENSE", "许可文本")
        self.put("licenses/empty.txt", "")
        self.write_manifest()
        result = audit.audit_staging_directory(
            self.stage, required_files=[r".\bin\Core.dll"], redist_dll_names=["RUNTIME.dll"]
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["checked_files"], 4)
        self.assertEqual(result["present_files_count"], 5)
        self.assertEqual(result["redist_dlls_present"], ["runtime.dll"])
        self.assertEqual(result["redist_dlls_missing"], [])
        self.assertEqual(result["license_files_found"], ["licenses/redist/LICENSE"])
        code, out, err = self.cli(
            self.stage, "--require", "bin/Core.dll", "--require", "bin/Runtime.DLL",
            "--redist-dll", "runtime.dll", "--redist-dll", "core.dll",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["redist_dlls_present"], ["core.dll", "runtime.dll"])

    def test_direct_digests_and_list_records_normalize_paths(self):
        self.put("bin/a.dll")
        digest = self.files["bin/a.dll"]["sha256"]
        for files in ({r".\bin\a.dll": digest.upper()},
                      [{"path": "./bin/a.dll", "sha256": digest.upper()}]):
            with self.subTest(files_type=type(files).__name__):
                document = {"files": files}
                self.assertEqual(audit._extract_manifest_entries(document), {"bin/a.dll": digest})
                self.manifest.write_text(json.dumps(document), encoding="utf-8")
                result = audit.audit_staging_directory(self.stage)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["checked_files"], 1)

    def test_chunked_hash_and_invalid_chunk_sizes(self):
        path = self.put("data.txt", "abcdefghi")
        with path.open("rb") as source, patch.object(Path, "open") as opened:
            read = opened.return_value.__enter__.return_value.read
            read.side_effect = source.read
            self.assertEqual(audit.sha256_file(str(path), chunk_size=4),
                             self.files["data.txt"]["sha256"])
            self.assertEqual([request.args for request in read.call_args_list], [(4,)] * 4)
        for size in (0, -1):
            with self.assertRaises(ValueError):
                audit.sha256_file(path, chunk_size=size)

    def test_same_size_tamper_is_counted_and_cli_fails(self):
        path = self.put("bin/one.dll", "first")
        self.put("readme.txt")
        self.write_manifest()
        path.write_text("other", encoding="utf-8")
        code, out, _ = self.cli(self.stage)
        self.assertEqual(code, 1)
        result = json.loads(out)
        self.assertFalse(result["ok"])
        self.assertEqual(result["checked_files"], 2)
        self.assertEqual(result["hash_mismatches"], ["bin/one.dll"])
        self.assertEqual(result["errors"], ["HASH_MISMATCH:bin/one.dll"])

    def test_read_failure_is_not_a_completed_hash(self):
        self.put("data.txt")
        self.write_manifest()
        with patch.object(audit, "sha256_file", side_effect=PermissionError):
            result = audit.audit_staging_directory(self.stage)
        self.assertEqual(result["errors"], ["HASH_READ_ERROR:data.txt"])
        self.assertEqual(result["checked_files"], 0)

    def test_walk_error_is_reported_even_if_no_payload_was_expected(self):
        self.write_manifest()
        folder = self.stage / "unreadable"
        folder.mkdir()
        scandir = os.scandir

        def scan(path):
            if Path(path) == folder:
                raise PermissionError(13, "denied", str(folder))
            return scandir(path)

        with patch.object(os, "scandir", side_effect=scan):
            result = audit.audit_staging_directory(self.stage)
        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"], ["DIRECTORY_READ_ERROR:unreadable"])

    def test_missing_manifest_entry_on_disk_and_required_path(self):
        removed = self.put("bin/gone.dll")
        self.put("bin/kept.dll")
        self.write_manifest()
        removed.unlink()
        result = audit.audit_staging_directory(
            self.stage, required_files=(r"bin\kept.dll", r".\docs\notice.md")
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["missing_from_disk"], ["bin/gone.dll"])
        self.assertEqual(result["missing_required_files"], ["docs/notice.md"])
        self.assertIn("MISSING_REQUIRED_FILE:docs/notice.md", result["errors"])
        self.assertEqual(result["checked_files"], 1)

    def test_extra_payload_is_unlisted_but_checksum_sidecar_is_exempt(self):
        self.write_manifest()
        self.put("new/data.txt")
        self.put("release.zip.sha256")
        result = audit.audit_staging_directory(self.stage)
        self.assertEqual(result["unlisted_files"], ["new/data.txt"])
        self.assertEqual(result["errors"], ["UNLISTED_FILE:new/data.txt"])

    def test_sensitive_names_are_reported_without_opening_payloads(self):
        names = [".env", "sub/.ENV.local", "keys.json", "sub/Auth.JSON"]
        for name in names:
            self.put(name, "")
        self.write_manifest()
        with patch.object(audit, "sha256_file", side_effect=AssertionError("Unexpected read")):
            result = audit.audit_staging_directory(self.stage)
        self.assertEqual(result["forbidden_files"], sorted(names))
        self.assertEqual(result["checked_files"], 0)
        self.assertFalse(result["ok"])
        for name in names:
            self.assertIn(f"FORBIDDEN_FILE:{name}", result["errors"])

    def test_cache_and_test_programs_are_forbidden(self):
        bad = ["a.pyc", "__pycache__/x.pyc", "lib/__PYCACHE__/data.txt", "test_foo.exe",
               "bin/TEST_UTIL.EXE", "pkg/B.PYC"]
        self.write_manifest()
        for name in bad + ["test_notes.md", "app.exe"]:
            self.put(name)
        result = audit.audit_staging_directory(self.stage)
        self.assertEqual(result["forbidden_files"], sorted(bad))
        for name in bad:
            self.assertIn(f"FORBIDDEN_FILE:{name}", result["errors"])

    def test_pth_exception_only_matches_the_requested_relative_path(self):
        self.put("sitecustomize.pth")
        self.put("lib/sitecustomize.pth")
        self.write_manifest()
        result = audit.audit_staging_directory(self.stage)
        self.assertEqual(result["forbidden_files"], ["lib/sitecustomize.pth", "sitecustomize.pth"])
        result = audit.audit_staging_directory(
            self.stage, allowed_pth_files=(r".\lib\sitecustomize.pth",)
        )
        self.assertEqual(result["forbidden_files"], ["sitecustomize.pth"])
        result = audit.audit_staging_directory(self.stage, allowed_pth_files=tuple(self.files))
        self.assertTrue(result["ok"], result)

    def test_no_dll_list_needs_no_license(self):
        self.put("bin/app.dll")
        self.write_manifest()
        result = audit.audit_staging_directory(self.stage)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["warnings"], ["no_redist_dll_list_supplied"])

    def test_missing_license_directory(self):
        self.put("bin/app.dll")
        self.put("licenses-old/notice.txt")
        self.write_manifest()
        result = audit.audit_staging_directory(self.stage, redist_dll_names=["app.dll"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["license_files_found"], [])
        self.assertIn("missing_redist_license_text", result["errors"])

    def test_empty_license_is_not_sufficient(self):
        self.put("bin/app.dll")
        self.put("LICENSES/notice.txt", "")
        self.write_manifest()
        result = audit.audit_staging_directory(self.stage, redist_dll_names=("app.dll",))
        self.assertEqual(result["license_files_found"], [])
        self.assertEqual(result["errors"], ["missing_redist_license_text"])

    def test_all_redist_dlls_missing_still_requires_license(self):
        self.write_manifest()
        result = audit.audit_staging_directory(self.stage, redist_dll_names=["Z.DLL", "a.dll"])
        self.assertEqual(result["redist_dlls_present"], [])
        self.assertEqual(result["redist_dlls_missing"], ["a.dll", "z.dll"])
        self.assertIn("MISSING_REDIST_DLL:a.dll", result["errors"])
        self.assertIn("missing_redist_license_text", result["errors"])

    def test_custom_license_directory_accepts_nonempty_nested_file(self):
        self.put("run.dll")
        self.put("third/party/terms/notice.html")
        self.write_manifest()
        result = audit.audit_staging_directory(
            self.stage, redist_dll_names=("run.dll",), license_dir_names=(r"third\party",)
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["license_files_found"], ["third/party/terms/notice.html"])

    def test_mocked_links_and_junction_prune_entire_subtrees(self):
        self.put("licenses/LICENSE")
        self.put("linked/sub/hidden.txt")
        self.put("linked-file")
        self.put("real.dll")
        self.write_manifest()
        with patch.object(Path, "is_symlink", lambda p: p.name in ("linked", "linked-file")), \
                patch.object(os.path, "isjunction", lambda p: Path(p).name == "licenses"), \
                patch.object(audit, "sha256_file", wraps=audit.sha256_file) as hashed:
            result = audit.audit_staging_directory(self.stage, redist_dll_names=["real.dll"])
        self.assertEqual(result["reparse_point_paths"], ["licenses", "linked", "linked-file"])
        self.assertEqual(result["present_files_count"], 2)
        self.assertEqual(result["license_files_found"], [])
        self.assertIn("REPARSE_POINT:licenses", result["errors"])
        self.assertIn("missing_redist_license_text", result["errors"])
        hashed.assert_called_once_with(self.stage / "real.dll")

    def test_hash_rejects_mocked_link_or_junction_before_open(self):
        path = self.put("data.txt")
        for attribute in ("is_symlink", "is_junction"):
            with (
                self.subTest(attribute=attribute),
                patch.object(Path, attribute, return_value=True),
                patch.object(Path, "open") as opened,
            ):
                with self.assertRaises(ValueError):
                    audit.sha256_file(path)
                opened.assert_not_called()

    def test_linked_manifest_is_never_loaded(self):
        self.write_manifest()
        with patch.object(Path, "is_symlink", lambda p: p == self.manifest), \
                patch.object(Path, "read_text") as read_text:
            result = audit.audit_staging_directory(self.stage)
        read_text.assert_not_called()
        self.assertEqual(result["reparse_point_paths"], ["release_manifest.json"])
        self.assertIn("UNSAFE_MANIFEST", result["errors"])

    def test_explicit_manifest_cannot_bypass_a_pruned_junction(self):
        nested = self.put("junction/manifest.json", "{}")
        with patch.object(Path, "is_junction", lambda p: p.name == "junction"), \
                patch.object(Path, "read_text") as read_text:
            result = audit.audit_staging_directory(self.stage, manifest_path=nested)
        read_text.assert_not_called()
        self.assertEqual(result["reparse_point_paths"], ["junction"])
        self.assertIn("UNSAFE_MANIFEST", result["errors"])

    def test_missing_manifest_does_not_suppress_security_checks(self):
        self.put("bad.pth")
        result = audit.audit_staging_directory(self.stage, required_files=["needed"])
        self.assertFalse(result["ok"])
        self.assertIn("MISSING_MANIFEST", result["errors"])
        self.assertEqual(result["forbidden_files"], ["bad.pth"])
        self.assertEqual(result["missing_required_files"], ["needed"])

    def test_corrupt_json_has_a_stable_error_without_input_text(self):
        secret = " ".join(("synthetic", "private", "sample"))
        self.manifest.write_text('{"files": ' + secret, encoding="utf-8")
        code, out, err = self.cli(self.stage)
        self.assertTrue(secret not in out)
        self.assertTrue(secret not in err)
        self.assertEqual(code, 1)
        result = json.loads(out)
        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"], ["INVALID_MANIFEST"])

    def test_unsafe_names_bad_digests_and_duplicate_records_fail_closed(self):
        digest = hashlib.sha256(b"").hexdigest()
        for files in (None, [1], {"a": "invalid"}, {"../escape": digest},
                      {"/absolute": digest}, {r"C:\outside": digest},
                      {"one": digest, "./one": digest}):
            with self.subTest(files_type=type(files).__name__):
                self.manifest.write_text(json.dumps({"files": files}), encoding="utf-8")
                with patch.object(audit, "sha256_file") as hashed:
                    result = audit.audit_staging_directory(self.stage)
                hashed.assert_not_called()
                self.assertEqual(result["errors"], ["INVALID_MANIFEST"])
        self.manifest.write_text('{"files": {}, "files": {}}', encoding="utf-8")
        self.assertEqual(audit.audit_staging_directory(self.stage)["errors"], ["INVALID_MANIFEST"])

    def test_cli_external_manifest_and_atomic_report(self):
        self.put("file.txt")
        self.write_manifest()
        external = self.manifest.rename(self.root / "external.json")
        output = self.root / "result.json"
        output.write_text("old", encoding="utf-8")
        with patch.object(os, "replace", wraps=os.replace) as replace:
            code, _, err = self.cli(self.stage, "--manifest", external, "--json", output)
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(output.read_text(encoding="utf-8"))["ok"])
        replace.assert_called_once()
        source, destination = map(Path, replace.call_args.args)
        self.assertEqual(source.suffix, ".tmp")
        self.assertEqual(source.parent, output.parent)
        self.assertEqual(destination, output)
        self.assertFalse(source.exists())

    def test_failed_report_replace_preserves_previous_output_and_cleans_temp(self):
        self.write_manifest()
        output = self.root / "result.json"
        output.write_text("old", encoding="utf-8")
        before = sorted(self.root.iterdir())
        with patch.object(os, "replace", side_effect=PermissionError):
            code, _, _ = self.cli(self.stage, "--json", output)
        self.assertEqual(code, 2)
        self.assertEqual(sorted(self.root.iterdir()), before)
        self.assertEqual(output.read_text(encoding="utf-8"), "old")

    def test_report_write_failure_closes_temp_before_cleanup(self):
        self.write_manifest()
        before = sorted(self.root.iterdir())
        create = tempfile.NamedTemporaryFile

        def unwritable(**kwargs):
            stream = create(**kwargs)
            stream.write = Mock(side_effect=OSError)
            return stream

        with patch.object(tempfile, "NamedTemporaryFile", side_effect=unwritable):
            code, _, _ = self.cli(self.stage, "--json", self.root / "out.json")
        self.assertEqual(code, 2)
        self.assertEqual(sorted(self.root.iterdir()), before)

    def test_cli_rejects_output_inside_stage_before_creating_temporary_file(self):
        self.put("bin/one.dll")
        self.write_manifest()
        before = sorted(self.stage.rglob("*"))
        outputs = [self.stage / "out.json", self.stage / "bin" / "out.json", self.manifest]
        if os.name == "nt":
            outputs.append(Path("\\\\?\\" + str(self.stage)) / "bin" / "out.json")
        with patch.object(tempfile, "NamedTemporaryFile") as create:
            for output in outputs:
                code, _, _ = self.cli(self.stage, "--json", output)
                self.assertEqual(code, 2)
            create.assert_not_called()
        self.assertEqual(sorted(self.stage.rglob("*")), before)

    def test_parent_relative_output_outside_stage_is_allowed(self):
        self.write_manifest()
        output = self.stage / ".." / "out.json"
        code, _, err = self.cli(self.stage, "--json", output)
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads((self.root / "out.json").read_text(encoding="utf-8"))["ok"])

    def test_cli_invalid_arguments_and_non_directory_return_two(self):
        file = self.put("data.txt")
        for args in ((), (file,), (self.root / "missing",), (self.stage, "--require", "../bad")):
            with self.subTest(args=args):
                code, _, err = self.cli(*args)
                self.assertEqual(code, 2)
                self.assertTrue(err)

    def test_audit_preserves_file_set_contents_and_modification_times(self):
        self.put("bin/data.txt")
        self.put("licenses/notice.md", "notice")
        self.write_manifest()
        self.put("unlisted.txt")

        def snapshot():
            return {p.relative_to(self.stage): (p.read_text(encoding="utf-8"), p.stat().st_mtime_ns)
                    for p in self.stage.rglob("*") if p.is_file()}

        before = snapshot()
        result = audit.audit_staging_directory(self.stage)
        self.assertFalse(result["ok"])
        self.assertEqual(snapshot(), before)

    def test_boundary_packager_records_match_normalized_disk_names(self):
        self.put("a/b.dll")
        record = self.files.pop("a/b.dll")
        for spelling in ("./a/b.dll", r"a\b.dll"):
            with self.subTest(spelling=spelling):
                self.files = {spelling: record}
                self.write_manifest()
                result = audit.audit_staging_directory(self.stage, required_files=["a/b.dll"])
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["checked_files"], 1)
                self.assertEqual(result["missing_from_disk"], [])
                self.assertEqual(result["unlisted_files"], [])
                self.assertEqual(result["hash_mismatches"], [])

    def test_boundary_mixed_case_forbidden_names_keep_original_spelling(self):
        sensitive = "config/KEYS.JSON"
        program = "bin/Test_X.exe"
        self.put(sensitive, "")
        executable = self.put(program)
        self.write_manifest()
        digest = self.files[program]["sha256"]
        with patch.object(audit, "sha256_file", return_value=digest) as hashed:
            result = audit.audit_staging_directory(self.stage)
        hashed.assert_called_once_with(executable)
        self.assertFalse(result["ok"])
        self.assertEqual(result["forbidden_files"], [program, sensitive])
        self.assertEqual(
            result["errors"], [f"FORBIDDEN_FILE:{program}", f"FORBIDDEN_FILE:{sensitive}"]
        )

    def test_boundary_cli_partial_redist_list_requires_both_dlls(self):
        self.put("bin/Runtime.DLL")
        self.put("licenses/redist/NOTICE")
        self.write_manifest()
        code, out, err = self.cli(
            self.stage, "--redist-dll", "MISSING.dll", "--redist-dll", "runtime.dll"
        )
        self.assertEqual(code, 1, err)
        result = json.loads(out)
        self.assertFalse(result["ok"])
        self.assertEqual(result["redist_dlls_present"], ["runtime.dll"])
        self.assertEqual(result["redist_dlls_missing"], ["missing.dll"])
        self.assertEqual(result["license_files_found"], ["licenses/redist/NOTICE"])
        self.assertEqual(result["errors"], ["MISSING_REDIST_DLL:missing.dll"])

    def test_boundary_nested_pycache_forbids_every_extension(self):
        blocked = ["src/pkg/__pycache__/data.json", "src/pkg/__pycache__/sub/module.pyc"]
        for name in [*blocked, "src/pkg/data.json", "src/pkg/__pycache__old/data.json"]:
            self.put(name)
        self.write_manifest()
        result = audit.audit_staging_directory(self.stage)
        self.assertFalse(result["ok"])
        self.assertEqual(result["forbidden_files"], blocked)
        self.assertEqual(result["errors"], [f"FORBIDDEN_FILE:{name}" for name in blocked])

    def test_boundary_manifest_alias_exempts_only_the_selected_entry(self):
        self.write_manifest()
        custom = self.manifest.rename(self.stage / "custom.json")
        self.put("sub/custom.json")
        aliases = [self.stage / "sub" / ".." / custom.name]
        if os.name == "nt":
            aliases.append(Path("\\\\?\\" + str(custom)))
        for alias in aliases:
            with self.subTest(alias=alias):
                self.assertTrue(alias.samefile(custom))
                result = audit.audit_staging_directory(self.stage, manifest_path=alias)
                self.assertEqual(result["unlisted_files"], ["sub/custom.json"])
                self.assertEqual(result["errors"], ["UNLISTED_FILE:sub/custom.json"])

    def test_boundary_cli_cannot_replace_external_manifest_with_report(self):
        self.write_manifest()
        external = self.manifest.rename(self.root / "external.json")
        for output in (external, self.stage / ".." / external.name):
            with (
                self.subTest(output=output),
                patch.object(os, "replace") as replace,
                patch.object(
                    tempfile, "NamedTemporaryFile", wraps=tempfile.NamedTemporaryFile
                ) as create,
            ):
                code, _, _ = self.cli(self.stage, "--manifest", external, "--json", output)
                self.assertEqual(code, 2)
                create.assert_not_called()
                replace.assert_not_called()

    def test_boundary_large_manifest_with_repeated_dot_prefixes(self):
        self.put("a/b.dll")
        record = self.files.pop("a/b.dll")
        missing = [f"parts/file{i:04}.dll" for i in range(4096)]
        self.files = {name.replace("/", "\\"): record for name in reversed(missing)}
        self.files[".\\" * 65536 + r"a\b.dll"] = record
        self.write_manifest()
        result = audit.audit_staging_directory(self.stage)
        self.assertFalse(result["ok"])
        self.assertEqual(result["checked_files"], 1)
        self.assertEqual(result["missing_from_disk"], missing)
        self.assertEqual(result["unlisted_files"], [])
        self.assertEqual(result["hash_mismatches"], [])


if __name__ == "__main__":
    unittest.main()
