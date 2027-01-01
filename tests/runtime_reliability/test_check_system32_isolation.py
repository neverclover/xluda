"""CPU-only tests of the read-only deployment audit."""

import codecs
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "xluda_runtime_reliability_system32_isolation",
    Path(__file__).resolve().parents[2] / "scripts/check_system32_isolation.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

BEGIN = "# >>> cuda-a770 >>>"
END = "# <<< cuda-a770 <<<"
ACTIVE = f'{BEGIN}\r\n. "$env:LOCALAPPDATA\\cuda-a770\\profile.ps1"\r\n{END}\r\n'
CLI = r"C:\Local\cuda-a770\cli"
BIN = r"C:\Local\cuda-a770\bin"


def codes(report):
    return [issue["code"] for issue in report["issues"]]


class IsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp_base = None
        if os.name == "nt":
            temp_base = Path(r"G:\xluda-esimd\tmp\W32C15_ISOLATION_CHECK")
            temp_base.mkdir(parents=True, exist_ok=True)
        cls.tmp = Path(tempfile.mkdtemp(dir=temp_base))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.root = cls.tmp / "cuda-a770"
        cls.cli = cls.root / "cli"
        cls.cli.mkdir(parents=True)
        cls.bad = cls.tmp / "bad"
        cls.bad.mkdir()
        cls.sample = cls.tmp / "sample"
        cls.sample.mkdir()
        cls.system = cls.tmp / "system"
        cls.system.mkdir()
        cls.conflicted_system = cls.tmp / "system-with-dll"
        cls.conflicted_system.mkdir()
        (cls.conflicted_system / "nvcuda.dll").touch()
        cls.absent = cls.tmp / "absent"
        cls.empty = cls.tmp / "empty"
        cls.empty.mkdir()

        (cls.cli / "z.CMD").write_bytes(b"@echo off\r\necho ok\r\nexit /b 0\r\n")
        (cls.cli / "a.cmd").write_bytes(
            b'@echo off\r\nset "PATH=C:\\Windows\\System32;%PATH%"\r\necho %PATH%\r\n'
        )
        (cls.cli / "ignored.txt").write_bytes(b"\n")
        (cls.cli / "folder.cmd").mkdir()
        (cls.bad / "bad.cmd").write_bytes(
            b"@echo off\r\necho ok\r\necho " + "中文".encode("utf-8") + b"\r\n"
        )
        (cls.bad / "bom.cmd").write_bytes(codecs.BOM_UTF8 + b"@echo off\r\n")
        (cls.bad / "line.cmd").write_bytes(b"ok\r\nbad\nagain\n")
        (cls.sample / "single.cmd").write_bytes(b"echo ok\r\n")
        (cls.system / "conflict.txt").write_bytes(b"fixture")
        cls.profile = cls.tmp / "profile.txt"
        cls.profile.write_bytes(codecs.BOM_UTF8 + ACTIVE.encode("utf-8"))
        cls.custom = cls.tmp / "custom.txt"
        cls.custom.write_bytes("[start]\r\ncuda_a770\r\n[stop]".encode("utf-16"))
        cls.uninstalled = cls.tmp / "plain.txt"
        cls.uninstalled.write_bytes(b"# unrelated\r\n")

    def check_bytes(self, data):
        # Directory discovery is real. The only stream opened is an in-memory fixture.
        with patch.object(mod, "open", create=True, return_value=io.BytesIO(data)):
            return mod.check_cli_wrappers(self.sample)

    def run_cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = mod.main([str(arg) for arg in args])
        return exit_code, output.getvalue()

    def test_clean_ascii_crlf_wrappers(self):
        report = mod.check_cli_wrappers(self.cli)
        self.assertTrue(report["ok"])
        self.assertEqual(report["issues"], [])
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["files"], ["a.cmd", "z.CMD"])
        self.assertEqual(report["checked_files"], 2)

    def test_missing_directory_and_read_errors(self):
        for path in (self.absent, self.profile):
            with self.subTest(path=path.name):
                report = mod.check_cli_wrappers(path)
                self.assertFalse(report["ok"])
                self.assertEqual(codes(report), ["CLI_DIR_MISSING"])
                self.assertEqual(report["checked_files"], 0)
                self.assertEqual(report["files"], [])
        with patch.object(mod, "open", create=True, side_effect=PermissionError):
            report = mod.check_cli_wrappers(self.sample)
        self.assertFalse(report["ok"])
        self.assertEqual(report["checked_files"], 1)
        self.assertEqual(codes(report), ["CMD_READ_ERROR"])

    def test_encoding_and_line_positions(self):
        report = mod.check_cli_wrappers(self.bad)
        self.assertFalse(report["ok"])
        self.assertEqual(report["checked_files"], 3)
        self.assertEqual(report["warnings"], [])
        # First two CRLF-terminated lines occupy 11 + 9 bytes, then "echo " is 5.
        self.assertEqual(report["issues"], [
            {"code": "NON_ASCII_CMD", "file": "bad.cmd", "line": 3, "offset": 25},
            {"code": "NON_ASCII_CMD", "file": "bom.cmd", "line": 1, "offset": 0},
            {"code": "BARE_LF_LINE_ENDING", "file": "line.cmd", "line": 2, "offset": 7},
        ])
        both = self.check_bytes(b"\n" + bytes([128]))
        self.assertEqual(codes(both), ["NON_ASCII_CMD", "BARE_LF_LINE_ENDING"])
        self.assertEqual(both["issues"][0]["line"], 2)
        self.assertEqual(both["issues"][1]["offset"], 0)

    def test_bounded_binary_read(self):
        data = b"a" * (256 * 1024)
        self.assertTrue(self.check_bytes(data)["ok"])
        report = self.check_bytes(data + b"b")
        self.assertFalse(report["ok"])
        self.assertEqual(codes(report), ["CMD_TOO_LARGE"])
        self.assertEqual(report["checked_files"], 1)

    def test_system32_write_commands_are_line_local(self):
        commands = [
            rb"echo x > C:\Windows\System32\test.txt",
            rb"@CoPy /y x.dll %SystemRoot%\SYSTEM32",
            rb"if exist x DeL C:\Windows\system32\x",
            rb"mOVE x C:\WINDOWS\SYSTEM32\y",
            rb"echo. >> %windir%\system32\z",
        ]
        report = self.check_bytes(b"\r\n".join(commands))
        self.assertFalse(report["ok"])
        self.assertEqual(codes(report), ["SYSTEM32_WRITE_COMMAND"] * 5)
        self.assertEqual([issue["line"] for issue in report["issues"]], [1, 2, 3, 4, 5])
        safe = self.check_bytes(
            b"echo C:\\Windows\\System32\r\ncopy src dst\r\necho ready > local.txt\r\n"
        )
        self.assertTrue(safe["ok"])
        self.assertEqual(safe["issues"], [])

    def test_profile_absent_optional_and_required(self):
        report = mod.check_profile_block("# user profile", BEGIN, END)
        self.assertTrue(report["ok"])
        self.assertEqual(report["state"], "not_installed")
        self.assertEqual((report["begin_count"], report["end_count"]), (0, 0))
        self.assertEqual(report["block_lines"], 0)
        self.assertEqual(report["issues"], [])
        required = mod.check_profile_block("", BEGIN, END, require_present=True)
        self.assertFalse(required["ok"])
        self.assertEqual(required["state"], "broken")
        self.assertEqual(codes(required), ["PROFILE_BLOCK_MISSING"])

    def test_profile_active_and_warning_body_only(self):
        report = mod.check_profile_block(ACTIVE, BEGIN, END, require_present=True)
        self.assertTrue(report["ok"])
        self.assertEqual(report["state"], "active")
        self.assertEqual((report["begin_count"], report["end_count"]), (1, 1))
        self.assertEqual(report["block_lines"], 1)
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["issues"], [])
        alias = mod.check_profile_block(f"{BEGIN}\n# line\nCUDA_A770\n{END}", BEGIN, END)
        self.assertEqual(alias["block_lines"], 2)
        self.assertEqual(alias["warnings"], [])
        for body, count in (("", 0), ("# unrelated", 1)):
            with self.subTest(body=body):
                text = f"cuda-a770-on\n{BEGIN}\n{body}\n{END}"
                empty = mod.check_profile_block(text, BEGIN, END)
                self.assertTrue(empty["ok"])
                self.assertEqual(empty["state"], "active")
                self.assertEqual(empty["block_lines"], count)
                self.assertEqual(empty["issues"], [])
                self.assertEqual(empty["warnings"], [{"code": "PROFILE_EMPTY_BLOCK"}])

    def test_profile_duplicate_and_unbalanced(self):
        cases = [
            (BEGIN + "\n" + ACTIVE, 2, 1, "PROFILE_DUPLICATE_MARKERS"),
            (ACTIVE + END, 1, 2, "PROFILE_DUPLICATE_MARKERS"),
            (ACTIVE * 2, 2, 2, "PROFILE_DUPLICATE_MARKERS"),
            (END + "\n" + BEGIN, 1, 1, "PROFILE_UNBALANCED_MARKERS"),
            (BEGIN, 1, 0, "PROFILE_UNBALANCED_MARKERS"),
            (END, 0, 1, "PROFILE_UNBALANCED_MARKERS"),
        ]
        for text, begins, ends, code in cases:
            with self.subTest(begins=begins, ends=ends):
                result = mod.check_profile_block(text, BEGIN, END)
                self.assertFalse(result["ok"])
                self.assertEqual(result["state"], "broken")
                self.assertEqual(codes(result), [code])
                self.assertEqual((result["begin_count"], result["end_count"]), (begins, ends))
                self.assertEqual(result["block_lines"], 0)
                self.assertEqual(result["warnings"], [])
        self.assertEqual(codes(mod.check_profile_block(ACTIVE, "", END)), ["PROFILE_INVALID_MARKERS"])

    def test_path_cli_only_and_missing(self):
        clean = mod.check_path_entries(CLI, CLI)
        self.assertTrue(clean["ok"])
        self.assertEqual(clean["cli_occurrences"], 1)
        self.assertEqual(clean["bin_on_path"], [])
        self.assertEqual(clean["cuda_entries"], [CLI])
        self.assertEqual(clean["issues"], [])
        missing = mod.check_path_entries(r' ;"";C:\Windows\System32;;C:\tools\bin;', CLI)
        self.assertFalse(missing["ok"])
        self.assertEqual(codes(missing), ["CLI_MISSING_IN_PATH"])
        self.assertEqual(missing["cli_occurrences"], 0)
        self.assertEqual(missing["cuda_entries"], [])

    def test_path_case_quotes_expansion_and_duplicates(self):
        variables = {"LocalAppData": r"C:\Local", "USERPROFILE": "C:\\Users\\demo"}
        path = r' ; "%LOCALAPPDATA%\cuda-a770\cli\" ;C:\Windows\System32; ;'
        report = mod.check_path_entries(path, CLI, env=variables)
        self.assertTrue(report["ok"])
        self.assertEqual(report["cli_occurrences"], 1)
        expanded = mod.check_path_entries(
            r"%userprofile%\apps\cuda-a770\cli", r"C:\Users\demo\apps\cuda-a770\cli", env=variables
        )
        self.assertTrue(expanded["ok"])
        self.assertEqual(expanded["cli_occurrences"], 1)
        for second in (CLI, CLI.upper(), "c:/local/cuda-a770/./cli/", r"%localappdata%\CUDA-A770\cli"):
            with self.subTest(second=second):
                dup = mod.check_path_entries(CLI + ";" + second, CLI, env=variables)
                self.assertFalse(dup["ok"])
                self.assertEqual(dup["cli_occurrences"], 2)
                self.assertEqual(codes(dup), ["DUPLICATE_CLI_IN_PATH"])

    def test_path_bin_descendants_and_boundaries(self):
        entries = [BIN, BIN.upper() + r"\tools", r"D:\Other\cuda-a770\bin\\"]
        report = mod.check_path_entries(";".join([CLI, *entries]), CLI)
        self.assertFalse(report["ok"])
        self.assertEqual(report["cli_occurrences"], 1)
        self.assertEqual(report["bin_on_path"], entries)
        self.assertEqual(report["cuda_entries"], [CLI, *entries])
        self.assertEqual(codes(report), ["INSTALL_BIN_ON_USER_PATH"] * 3)
        safe = mod.check_path_entries(
            CLI + r";C:\tools\bin;C:\Local\cuda-a770\binary;D:\old-cuda-a770\bin;C:\Intel\oneAPI",
            CLI,
        )
        self.assertTrue(safe["ok"])
        self.assertEqual(safe["bin_on_path"], [])
        suspicious = mod.check_path_entries(CLI + r";C:\Local\cuda-a770;D:\cuda-a770\oneAPI", CLI)
        self.assertFalse(suspicious["ok"])
        self.assertEqual(codes(suspicious), ["INSTALL_ROOT_ON_USER_PATH", "FORBIDDEN_PATH_ENTRY"])
        custom = mod.check_path_entries(r"D:\stage\cli;D:\stage\lib", r"D:\stage\cli", ("lib",))
        self.assertEqual(codes(custom), ["FORBIDDEN_PATH_ENTRY"])

    def test_system_directory_presence_named_probes_and_missing_policy(self):
        clean = mod.check_system32_isolation(self.system)
        self.assertTrue(clean["ok"])
        self.assertTrue(clean["system32_exists"])
        self.assertEqual(clean["checked_names"], ["nvcuda.dll", "cudart64_12.dll"])
        self.assertEqual(clean["present_conflicts"], [])
        conflict = mod.check_system32_isolation(
            self.system, must_absent_names=("absent.txt", "conflict.txt")
        )
        self.assertFalse(conflict["ok"])
        self.assertEqual(conflict["present_conflicts"], ["conflict.txt"])
        self.assertEqual(codes(conflict), ["SYSTEM32_DLL_CONFLICT"])
        self.assertEqual((self.system / "conflict.txt").read_bytes(), b"fixture")
        missing = mod.check_system32_isolation(self.absent)
        self.assertTrue(missing["ok"])
        self.assertFalse(missing["system32_exists"])
        strict = mod.check_system32_isolation(self.absent, allow_missing_dir=False)
        self.assertFalse(strict["ok"])
        self.assertEqual(codes(strict), ["SYSTEM32_DIR_MISSING"])
        self.assertFalse(self.absent.exists())
        invalid = mod.check_system32_isolation(self.system, must_absent_names=(r"..\profile.txt",))
        self.assertEqual(codes(invalid), ["INVALID_DLL_NAME"])

    def test_audit_skips_and_counts(self):
        options = {"install_root": self.root, "system32_dir": self.system}
        report = mod.audit_install(**options)
        self.assertTrue(report["ok"])
        self.assertTrue(report["checks"]["profile"]["skipped"])
        self.assertTrue(report["checks"]["path"]["skipped"])
        self.assertEqual(report["checks"]["cli"]["checked_files"], 2)
        self.assertEqual(report["summary"], {"total_issues": 0, "total_warnings": 0})
        path = f"{self.cli};{self.root / 'bin'}"
        report = mod.audit_install(**options, user_path=path, profile_text=ACTIVE)
        self.assertFalse(report["ok"])
        self.assertTrue(report["checks"]["profile"]["ok"])
        self.assertEqual(codes(report["checks"]["path"]), ["INSTALL_BIN_ON_USER_PATH"])
        self.assertEqual(report["summary"], {"total_issues": 1, "total_warnings": 0})
        warning = mod.audit_install(**options, profile_text=BEGIN + "\n" + END)
        self.assertTrue(warning["ok"])
        self.assertEqual(warning["summary"], {"total_issues": 0, "total_warnings": 1})
        empty = mod.audit_install(**options, user_path="", profile_text="", require_installed=True)
        self.assertFalse(empty["ok"])
        self.assertEqual(empty["summary"], {"total_issues": 2, "total_warnings": 0})

    def test_audit_counts_each_named_dll_conflict(self):
        names = ["nvcuda.dll", "cudart64_12.dll"]
        present = {self.system / name for name in names}
        with patch.object(mod.os.path, "exists", side_effect=lambda path: Path(path) in present):
            report = mod.audit_install(install_root=self.root, system32_dir=self.system,
                                       profile_text=BEGIN + "\n" + END)
        self.assertFalse(report["ok"])
        self.assertEqual(report["checks"]["system32"]["present_conflicts"], names)
        self.assertEqual(report["summary"], {"total_issues": 2, "total_warnings": 1})

    def test_cli_directory_exit_codes_and_output(self):
        code, output = self.run_cli("--cli-dir", self.cli)
        self.assertEqual(code, 0)
        self.assertIn("隔离审计通过", output)
        code, output = self.run_cli("--cli-dir", self.bad)
        self.assertEqual(code, 2)
        self.assertIn("NON_ASCII_CMD bad.cmd 第 3 行 字节偏移 25", output)
        code, output = self.run_cli("--cli-dir", self.bad, "--json")
        self.assertEqual(code, 2)
        report = json.loads(output)
        self.assertFalse(report["ok"])
        self.assertEqual(report["summary"], {"total_issues": 3, "total_warnings": 0})
        self.assertTrue(report["checks"]["system32"]["skipped"])
        code, output = self.run_cli("--cli-dir", self.empty, "--require-installed", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(codes(json.loads(output)["checks"]["cli"]), ["CLI_WRAPPERS_MISSING"])

    def test_cli_profile_reading_and_custom_markers(self):
        args = ["--install-root", self.root, "--system32-dir", self.system,
                "--user-path", self.cli, "--require-installed", "--json", "--profile-path"]
        code, output = self.run_cli(*args, self.profile)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["checks"]["profile"]["state"], "active")
        code, output = self.run_cli(*args, self.custom, "--begin-marker", "[start]", "--end-marker", "[stop]")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["summary"], {"total_issues": 0, "total_warnings": 0})
        for path, issue in ((self.uninstalled, "PROFILE_BLOCK_MISSING"), (self.absent, "PROFILE_READ_ERROR")):
            with self.subTest(issue=issue):
                code, output = self.run_cli(*args, path)
                self.assertEqual(code, 2)
                report = json.loads(output)
                self.assertEqual(codes(report["checks"]["profile"]), [issue])
                self.assertEqual(report["summary"]["total_issues"], 1)

    def test_real_install_read_only_report_structure(self):
        profile = Path(r"C:\Users\swh\Documents\WindowsPowerShell\Microsoft.PowerShell_profile.ps1")
        try:
            text = mod._read_profile(profile)
        except (OSError, ValueError):
            text = None
        report = mod.audit_install(
            install_root=r"C:\Users\swh\AppData\Local\cuda-a770", profile_text=text,
        )
        self.assertIsInstance(report["ok"], bool)
        self.assertEqual(set(report["checks"]), {"cli", "path", "profile", "system32"})
        self.assertIsInstance(report["summary"]["total_issues"], int)
        self.assertIsInstance(report["summary"]["total_warnings"], int)
        self.assertIsInstance(report["checks"]["cli"]["checked_files"], int)
        self.assertIsInstance(report["checks"]["system32"]["present_conflicts"], list)
        print("Real installation audit", json.dumps(report, ensure_ascii=True))

    def test_boundary_mixed_line_endings(self):
        # CRLF lines occupy 3 + 4 bytes, then the first bare LF follows "ccc".
        report = self.check_bytes(b"a\r\nbb\r\nccc\n\r\n\nlast\nend")
        self.assertFalse(report["ok"])
        self.assertEqual(report["checked_files"], 1)
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["issues"], [
            {"code": "BARE_LF_LINE_ENDING", "file": "single.cmd", "line": 3, "offset": 10},
        ])
        self.assertEqual(report["bare_lf_count"], 3)
        self.assertEqual(report["bare_lf_lines"], {"single.cmd": [3, 5, 6]})

        # Exactly 256 KiB, with a bare LF in every fourth byte.
        dense = self.check_bytes(b"x\r\n\n" * 65536)
        self.assertEqual(codes(dense), ["BARE_LF_LINE_ENDING"])
        self.assertEqual(dense["bare_lf_count"], 65536)
        self.assertEqual(dense["bare_lf_lines"]["single.cmd"], list(range(2, 131073, 2)))
        streams = [io.BytesIO(b"a\nb\r\nc\n"), io.BytesIO(b"x\r\ny\n")]
        with patch.object(mod, "open", create=True, side_effect=streams):
            mixed = mod.check_cli_wrappers(self.cli)
        self.assertEqual(codes(mixed), ["BARE_LF_LINE_ENDING"] * 2)
        self.assertEqual(mixed["bare_lf_count"], 3)
        self.assertEqual(mixed["bare_lf_lines"], {"a.cmd": [1, 3], "z.CMD": [2]})
        clean = mod.check_cli_wrappers(self.cli)
        self.assertEqual(clean["bare_lf_count"], 0)
        self.assertEqual(clean["bare_lf_lines"], {})

    def test_boundary_empty_and_quoted_path(self):
        for raw in ("", ";;;", ' ; "" ;  ; '):
            with self.subTest(raw=raw):
                report = mod.check_path_entries(raw, CLI)
                self.assertFalse(report["ok"])
                self.assertEqual(report["cli_occurrences"], 0)
                self.assertEqual(report["cuda_entries"], [])
                self.assertEqual(report["bin_on_path"], [])
                self.assertEqual(codes(report), ["CLI_MISSING_IN_PATH"])
        for expected in (CLI, r"C:\Program Files\XLUDA;stage\cuda-a770\cli"):
            with self.subTest(expected=expected):
                quoted = f' ;; "{expected}"  ;;; '
                report = mod.check_path_entries(quoted, expected)
                self.assertTrue(report["ok"])
                self.assertEqual(report["cli_occurrences"], 1)
                self.assertEqual(report["cuda_entries"], [expected])
                self.assertEqual(report["issues"], [])
                duplicate = mod.check_path_entries(quoted + f'"{expected.upper()}"', expected)
                self.assertEqual(duplicate["cli_occurrences"], 2)
                self.assertEqual(codes(duplicate), ["DUPLICATE_CLI_IN_PATH"])
        # A stray quote on an earlier entry must not hide a later bin directory.
        malformed = mod.check_path_entries(f'"unclosed;{CLI};{BIN}', CLI)
        self.assertEqual(malformed["cli_occurrences"], 1)
        self.assertEqual(malformed["bin_on_path"], [BIN])
        self.assertEqual(codes(malformed), ["INSTALL_BIN_ON_USER_PATH"])

    def test_boundary_markers_inside_profile_comments(self):
        for comments, counts in (
            (f"# example: {BEGIN} and {BEGIN}\r\n# example: {END}", (2, 1)),
            (f"<# backup\n{BEGIN}\n{END}\n#>\n" + ACTIVE, (2, 2)),
            (f"# old {END} and {END}\n" + ACTIVE, (1, 3)),
        ):
            with self.subTest(counts=counts):
                report = mod.check_profile_block(comments, BEGIN, END)
                self.assertFalse(report["ok"])
                self.assertEqual(report["state"], "broken")
                self.assertEqual((report["begin_count"], report["end_count"]), counts)
                self.assertEqual(report["block_lines"], 0)
                self.assertEqual(codes(report), ["PROFILE_DUPLICATE_MARKERS"])
                self.assertEqual(report["warnings"], [])

    def test_boundary_empty_dll_and_nonexistent_name(self):
        directory = self.conflicted_system
        dll = directory / "nvcuda.dll"
        self.assertEqual(dll.stat().st_size, 0)
        default = mod.check_system32_isolation(directory)
        self.assertTrue(default["system32_exists"])
        self.assertFalse(default["ok"])
        self.assertEqual(default["present_conflicts"], ["nvcuda.dll"])
        self.assertEqual(default["issues"], [{"code": "SYSTEM32_DLL_CONFLICT", "file": "nvcuda.dll"}])
        absent = "never-installed.dll"
        self.assertFalse((directory / absent).exists())
        missing = mod.check_system32_isolation(directory, must_absent_names=(absent,))
        self.assertTrue(missing["ok"])
        self.assertEqual(missing["checked_names"], [absent])
        self.assertEqual(missing["present_conflicts"], [])
        self.assertEqual(missing["issues"], [])
        single = mod.check_system32_isolation(directory, must_absent_names="nvcuda.dll")
        self.assertEqual(single["checked_names"], ["nvcuda.dll"])
        self.assertFalse(single["ok"])
        self.assertEqual(single["present_conflicts"], ["nvcuda.dll"])
        self.assertEqual(dll.stat().st_size, 0)
        self.assertFalse((directory / absent).exists())

    def test_boundary_json_report_and_exit_status(self):
        for directory, expected_code, conflicts in (
            (self.system, 0, []),
            (self.conflicted_system, 2, ["nvcuda.dll"]),
        ):
            with self.subTest(expected_code=expected_code):
                code, output = self.run_cli(
                    "--json", "--install-root", self.root, "--profile-path", self.profile,
                    "--user-path", f'"{self.cli}"', "--system32-dir", directory, "--require-installed",
                )
                report = json.loads(output)
                self.assertEqual(code, expected_code)
                self.assertEqual(set(report), {"ok", "checks", "summary"})
                self.assertIs(report["ok"], expected_code == 0)
                self.assertEqual(report["summary"], {"total_issues": len(conflicts), "total_warnings": 0})
                checks = report["checks"]
                self.assertEqual(set(checks), {"cli", "profile", "path", "system32"})
                for name in ("cli", "profile", "path"):
                    self.assertIs(checks[name]["ok"], True)
                    self.assertEqual(checks[name]["issues"], [])
                    self.assertEqual(checks[name]["warnings"], [])
                self.assertEqual(checks["cli"]["files"], ["a.cmd", "z.CMD"])
                self.assertEqual(checks["cli"]["checked_files"], 2)
                self.assertEqual(checks["cli"]["bare_lf_count"], 0)
                self.assertEqual(checks["cli"]["bare_lf_lines"], {})
                self.assertEqual(checks["profile"]["state"], "active")
                self.assertEqual(checks["profile"]["begin_count"], 1)
                self.assertEqual(checks["profile"]["end_count"], 1)
                self.assertEqual(checks["profile"]["block_lines"], 1)
                self.assertEqual(checks["path"]["cli_occurrences"], 1)
                self.assertEqual(checks["path"]["cuda_entries"], [str(self.cli)])
                self.assertEqual(checks["path"]["bin_on_path"], [])
                system = checks["system32"]
                self.assertIs(system["ok"], expected_code == 0)
                self.assertTrue(system["system32_exists"])
                self.assertEqual(system["checked_names"], ["nvcuda.dll", "cudart64_12.dll"])
                self.assertEqual(system["present_conflicts"], conflicts)
                self.assertEqual(codes(system), ["SYSTEM32_DLL_CONFLICT"] if conflicts else [])
                self.assertEqual(system["warnings"], [])


if __name__ == "__main__":
    unittest.main()
