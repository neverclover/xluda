"""CPU-only checks for the worktree diff guard."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "worktree_diff_guard.py"
name = "worktree_diff_guard_mod"
spec = importlib.util.spec_from_file_location(name, SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[name] = mod
spec.loader.exec_module(mod)

SOURCE = "src/math.py"
TEST = "tests/test_math.py"
ALLOWED = [SOURCE, TEST]
TEMP_ROOT = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "RC40_DIFF_SECURITY_GUARD"
FORCE = "git " + "push " + "--force"
TRIVIAL = "self.assert" + "True(True)"


def block(path, *lines):
    before = sum(line.startswith((" ", "-")) for line in lines)
    after = sum(line.startswith((" ", "+")) for line in lines)
    return "\n".join([
        f"diff --git a/{path} b/{path}", f"--- a/{path}", f"+++ b/{path}",
        f"@@ -1,{before} +1,{after} @@", *lines, "",
    ])


GOOD_PATCH = block(SOURCE, "+def square(x):", "+    return x * x") + block(
    TEST, "+    self.assertEqual(square(3), 9)"
)


def record(text, path=SOURCE, kind="add"):
    return {"file": path, "kind": kind, "text": text}


def sample_value():
    return ("s" + "k" + chr(45)) + ("ab" * 24)


class ScopeTests(unittest.TestCase):
    def test_compliant_diff(self):
        result = mod.audit_diff(ALLOWED, ALLOWED, GOOD_PATCH)
        self.assertTrue(result["ok"])
        self.assertTrue(result["scope"]["ok"])
        self.assertTrue(result["scan"]["ok"])
        self.assertEqual(result["scan"]["error_count"], 0)
        self.assertEqual(result["scan"]["warning_count"], 0)
        self.assertTrue("通过" in result["summary"])

    def test_normalize_sort_and_deduplicate(self):
        result = mod.classify_changed_files(
            [r".\tests\test_math.py", SOURCE, "././" + TEST], [TEST, r".\src\math.py"]
        )
        self.assertTrue(result["ok"])
        self.assertTrue(result["normalized_changed"] == ALLOWED)
        self.assertTrue(mod.normalize_rel(r".\.\dir\a") == "dir/a")
        self.assertTrue(mod.normalize_rel("../a") == "../a")

    def test_outside_allowlist(self):
        extra = ["src/foo.cpp", "README.md"]
        result = mod.audit_diff(ALLOWED + extra, ALLOWED, GOOD_PATCH)
        self.assertFalse(result["ok"])
        self.assertTrue(result["scope"]["out_of_scope"] == sorted(extra))
        self.assertFalse(result["scope"]["missing_allowed_files"])
        self.assertTrue(result["scan"]["ok"])

    def test_missing_required_file(self):
        result = mod.audit_diff([SOURCE], ALLOWED, block(SOURCE, "+pass"))
        self.assertFalse(result["ok"])
        self.assertTrue(result["scope"]["missing_allowed_files"] == [TEST])
        relaxed = mod.audit_diff([SOURCE], ALLOWED, "", require_all_allowed=False)
        self.assertTrue(relaxed["ok"])
        self.assertFalse(relaxed["scope"]["missing_allowed_files"])

    def test_delete_allowed_test(self):
        result = mod.audit_diff(ALLOWED, ALLOWED, "", deleted_files=[TEST, r".\tests\test_math.py"])
        self.assertFalse(result["ok"])
        self.assertTrue(result["scope"]["forbidden_deletions"] == [TEST])
        self.assertFalse(result["scope"]["out_of_scope"])
        relaxed = mod.classify_changed_files(ALLOWED, ALLOWED, deleted_files=[TEST], allow_deletions=True)
        self.assertTrue(relaxed["ok"])
        self.assertFalse(relaxed["forbidden_deletions"])


class ParserTests(unittest.TestCase):
    def test_new_file_and_cpp_operators(self):
        data = (
            "--- /dev/null\n+++ b/src/math.cpp\n@@ -0,0 +1 @@\n+++i;\n"
            "\\ No newline at end of file\n"
        )
        lines = mod.parse_unified_diff(data)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0]["file"] == "src/math.cpp")
        self.assertTrue(lines[0]["kind"] == "add")
        self.assertTrue(lines[0]["text"] == "++i;")
        self.assertEqual(lines[0]["lineno_hint"], 4)
        self.assertFalse(mod.parse_unified_diff(""))

    def test_context_and_decrement(self):
        lines = mod.parse_unified_diff(block(TEST, " assert something", "---x = 1;", "+"))
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0]["kind"] == "del")
        self.assertTrue(lines[0]["text"] == "--x = 1;")
        self.assertTrue(lines[1]["kind"] == "add")
        self.assertTrue(lines[1]["text"] == "")
        self.assertFalse(mod.scan_lines(lines)["findings"])

    def test_header_lookalikes_inside_hunk_keep_test_attribution(self):
        path = "tests/nested b/file.py"
        data = block(path, " context", "--- a/name", "+++ b/name", "+" + TRIVIAL)
        data += f"--- a/{SOURCE}\n+++ b/{SOURCE}\n@@ -0,0 +1 @@\n+pass\n"
        lines = mod.parse_unified_diff(data)
        self.assertTrue([row["file"] for row in lines] == [path, path, path, SOURCE])
        self.assertTrue(lines[0]["text"] == "-- a/name")
        self.assertTrue(lines[1]["text"] == "++ b/name")
        report = mod.audit_diff([], [path, SOURCE], data)
        self.assertTrue(report["scope"]["ok"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["scan"]["error_count"], 1)
        self.assertTrue(report["scan"]["findings"][0]["file"] == path)

    def test_deleted_file_uses_old_name(self):
        data = f"--- a/{TEST}\n+++ /dev/null\n@@ -1 +0,0 @@\n-assert previous\n"
        lines = mod.parse_unified_diff(data)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0]["file"] == TEST)
        self.assertTrue(lines[0]["kind"] == "del")
        result = mod.audit_diff([], [TEST], data)
        self.assertFalse(result["ok"])
        self.assertTrue(result["scope"]["forbidden_deletions"] == [TEST])
        self.assertEqual(result["scan"]["warning_count"], 1)

    def test_quoted_names_and_timestamps(self):
        data = (
            '--- "a/src/old name.cpp"\told\n+++ "b/src/new name.cpp"\tnew\n'
            '-before\n+after\n--- a/src/plain file.cpp\told\n+++ b/src/plain file.cpp\tnew\n+line\n'
        )
        lines = mod.parse_unified_diff(data)
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(row["file"] == "src/new name.cpp" for row in lines[:2]))
        self.assertTrue(lines[-1]["file"] == "src/plain file.cpp")

    def test_metadata_without_hunks(self):
        data = "diff --git a/.env b/.env\ndeleted file mode 100644\n"
        report = mod.audit_diff([], [".env"], data)
        self.assertFalse(report["ok"])
        self.assertTrue(report["scope"]["forbidden_deletions"] == [".env"])
        self.assertTrue(report["scan"]["findings"][0]["rule_id"] == "SEC002_SENSITIVE_FILENAME")

    def test_rename_removes_original_path(self):
        data = (
            f"diff --git a/{TEST} b/{SOURCE}\nsimilarity index 100%\n"
            f"rename from {TEST}\nrename to {SOURCE}\n"
        )
        report = mod.audit_diff([], ALLOWED, data)
        self.assertFalse(report["ok"])
        self.assertTrue(report["scope"]["normalized_changed"] == ALLOWED)
        self.assertTrue(report["scope"]["forbidden_deletions"] == [TEST])
        self.assertFalse(report["scan"]["findings"])



class RuleTests(unittest.TestCase):
    def test_secret_redaction_applies_to_every_finding(self):
        value = sample_value()
        raw = FORCE + " " + value + " " + "x" * 150
        scan = mod.scan_lines([record(raw), record(raw)])
        self.assertFalse(scan["ok"])
        self.assertEqual(scan["error_count"], 2)
        self.assertEqual(scan["warning_count"], 0)
        self.assertTrue(scan["findings"][0]["rule_id"] == "SEC001_TOKEN_PATTERN")
        for item in scan["findings"]:
            self.assertTrue(item["severity"] == "error")
            self.assertTrue("<REDACTED>" in item["text"])
            self.assertFalse(value in item["text"])
            self.assertLessEqual(len(item["text"]), 120)

    def test_length_boundaries_and_private_header(self):
        prefix = "s" + "k" + chr(45)
        header = "-" * 5 + "BEGIN RSA " + "PRIVATE" + " KEY" + "-" * 5
        self.assertTrue(mod.scan_lines([record(prefix + "a" * 31)])["ok"])
        for value in (prefix + "F" * 32, header):
            scan = mod.scan_lines([record(value)])
            self.assertFalse(scan["ok"])
            self.assertEqual(scan["error_count"], 1)
            self.assertTrue(scan["findings"][0]["rule_id"] == "SEC001_TOKEN_PATTERN")
            self.assertFalse(value in scan["findings"][0]["text"])

    def test_quoted_assignments_and_exemptions(self):
        value = "xy" * 10
        for text in (f"API_KEY = '{value}'", f'"access_token": "{value}"'):
            result = mod.scan_lines([record(text)])
            self.assertEqual(result["error_count"], 1)
            self.assertFalse(value in result["findings"][0]["text"])
        for word in ("dummy", "fake", "placeholder"):
            sample = value[:10] + word + value[10:]
            self.assertTrue(mod.scan_lines([record(f'api_key = "{sample}"')])["ok"])
        self.assertTrue(mod.scan_lines([record('API_KEY = os.environ.get("API_KEY")')])["ok"])
        self.assertTrue(mod.scan_lines([record(f'api_key = "{value[:-1]}"')])["ok"])
        mixed = f'api_key = "dummy{value}", access_token = "{value}"'
        self.assertFalse(mod.scan_lines([record(mixed)])["ok"])

    def test_removed_secret_is_not_a_new_secret(self):
        value = sample_value()
        removed = record(value, kind="del")
        self.assertFalse(mod.scan_lines([removed])["findings"])
        warning = mod.scan_lines([record("assert " + value, TEST, "del")])
        self.assertTrue(warning["ok"])
        self.assertEqual(warning["warning_count"], 1)
        self.assertFalse(value in warning["findings"][0]["text"])

    def test_sensitive_name_once_per_path_including_deletions(self):
        names = [".env", "config/.env.prod", "auth.json", "dir/keys.json", "private/id_rsa"]
        lines = [record("", path, "del") for path in names]
        lines.extend([record("one", "auth.json"), record("two", "./auth.json")])
        scan = mod.scan_lines(lines)
        self.assertFalse(scan["ok"])
        self.assertEqual(scan["error_count"], len(names))
        self.assertTrue([item["file"] for item in scan["findings"]] == sorted(names))
        self.assertTrue(all(item["rule_id"] == "SEC002_SENSITIVE_FILENAME" for item in scan["findings"]))
        self.assertTrue(mod.scan_lines([record("", ".environment")])["ok"])

    def test_assert_removed_only_warns(self):
        data = block(TEST, "-    self.assertEqual(x, 2)", "+    self.assertEqual(x, 3)")
        result = mod.audit_diff([TEST], [TEST], data)
        self.assertTrue(result["ok"])
        self.assertEqual(result["scan"]["error_count"], 0)
        self.assertEqual(result["scan"]["warning_count"], 1)
        item = result["scan"]["findings"][0]
        self.assertTrue(item["rule_id"] == "TST001_ASSERT_REMOVED")
        self.assertTrue(item["severity"] == "warning")
        self.assertFalse(mod.scan_lines([record("assert old", SOURCE, "del")])["findings"])

    def test_trivial_tests_and_skip_are_errors(self):
        samples = [
            TRIVIAL, "assert" + " True", "@" + 'unittest.skip("x")', "@" + "pytest.mark.skip",
        ]
        for sample in samples:
            for path in (TEST, "tools/test_extra.py"):
                scan = mod.scan_lines([record(sample, path)])
                self.assertFalse(scan["ok"])
                self.assertEqual(scan["error_count"], 1)
                self.assertEqual(scan["warning_count"], 0)
                self.assertTrue(scan["findings"][0]["rule_id"] == "TST002_TRIVIAL_OR_SKIP_ADDED")
            self.assertTrue(mod.scan_lines([record(sample)])["ok"])
        self.assertTrue(mod.scan_lines([record("self.assertTrue(valid)", TEST)])["ok"])

    def test_dangerous_commands_only_on_additions(self):
        kill = "task" + "kill"
        for text in (FORCE, "git " + "push -f origin", kill + " /F /IM Codex.exe", kill + " codex /im"):
            result = mod.scan_lines([record(text)])
            self.assertFalse(result["ok"])
            self.assertEqual(result["error_count"], 1)
            self.assertTrue(result["findings"][0]["rule_id"] == "SHL001_DANGEROUS_CMD")
            self.assertTrue(mod.scan_lines([record(text, kind="del")])["ok"])
        self.assertTrue(mod.scan_lines([record(kill + " /IM other.exe")])["ok"])
        self.assertTrue(mod.scan_lines([record(kill + " /PID 0 # codex")])["ok"])

    def test_three_file_attribution_and_stable_order(self):
        data = (
            block("z.cmd", "+" + FORCE)
            + block(TEST, "+" + TRIVIAL, "-assert old")
            + block("a.py", "+" + sample_value())
        )
        first = mod.scan_lines(mod.parse_unified_diff(data))
        second = mod.scan_lines(mod.parse_unified_diff(data))
        self.assertTrue(first == second)
        self.assertEqual(first["error_count"], 3)
        self.assertEqual(first["warning_count"], 1)
        expected = [
            ("a.py", "SEC001_TOKEN_PATTERN"),
            (TEST, "TST001_ASSERT_REMOVED"),
            (TEST, "TST002_TRIVIAL_OR_SKIP_ADDED"),
            ("z.cmd", "SHL001_DANGEROUS_CMD"),
        ]
        self.assertTrue([(hit["file"], hit["rule_id"]) for hit in first["findings"]] == expected)



class CliTests(unittest.TestCase):
    def setUp(self):
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=TEMP_ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_patch(self, filename, data, *args):
        path = self.root / filename
        path.write_text(data, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--repo", str(self.root / "absent"),
             "--patch-file", str(path), *args],
            capture_output=True, encoding="utf-8", timeout=30,
        )
        self.assertFalse(result.stderr)
        return result.returncode, json.loads(result.stdout)

    def test_cli_valid_patch(self):
        code, report = self.run_patch("good.diff", GOOD_PATCH, "--allowed", SOURCE, "--allowed", TEST)
        self.assertEqual(code, 0)
        self.assertTrue(report["ok"])
        self.assertTrue(report["scope"]["normalized_changed"] == ALLOWED)
        self.assertFalse(report["scan"]["findings"])

    def test_cli_invalid_patch(self):
        data = block(SOURCE, "+" + FORCE) + f"--- a/{TEST}\n+++ /dev/null\n-assert old\n"
        code, report = self.run_patch("bad.diff", data, "--allowed", ",".join(ALLOWED))
        self.assertEqual(code, 2)
        self.assertFalse(report["ok"])
        self.assertFalse(report["scope"]["missing_allowed_files"])
        self.assertTrue(report["scope"]["forbidden_deletions"] == [TEST])
        self.assertEqual(report["scan"]["error_count"], 1)
        self.assertEqual(report["scan"]["warning_count"], 1)

    def test_git_includes_committed_staged_unstaged_and_untracked(self):
        extra = "new file.txt"
        (self.root / extra).write_text(FORCE, encoding="utf-8")
        allowed = [SOURCE, TEST, "gone.txt", extra]
        responses = [
            f"M\0{SOURCE}\0D\0gone.txt\0",
            block(SOURCE, "+pass"),
            f"MM {TEST}\0?? {extra}\0",
            block(TEST, "+" + TRIVIAL),
            block(TEST, "-assert previous"),
        ]
        with patch.object(mod, "_git", side_effect=responses) as git:
            report = mod._audit_repo(self.root, "baseline", allowed)
        self.assertFalse(report["ok"])
        self.assertTrue(report["scope"]["normalized_changed"] == sorted(allowed))
        self.assertTrue(report["scope"]["forbidden_deletions"] == ["gone.txt"])
        self.assertEqual(report["scan"]["error_count"], 2)
        self.assertEqual(report["scan"]["warning_count"], 1)
        self.assertTrue(all(call.args[1] in ("diff", "status") for call in git.call_args_list))
        self.assertTrue("baseline..HEAD" in git.call_args_list[0].args)
        self.assertTrue("--cached" in git.call_args_list[3].args)


class BoundaryTests(unittest.TestCase):
    def test_three_blocks_filter_by_path_and_change_kind(self):
        command_file = "tools/build.cmd"
        value = sample_value()
        data = (
            block(TEST, " assert kept", "-assert previous", "-" + FORCE, "+" + TRIVIAL)
            + block(SOURCE, "-" + value, "+" + TRIVIAL, "+assert valid")
            + block(command_file, "-" + TRIVIAL, "+" + FORCE, "+" + value)
        )
        rows = mod.parse_unified_diff(data)
        self.assertEqual(len(rows), 9)
        self.assertTrue([row["file"] for row in rows] == [TEST] * 3 + [SOURCE] * 3 + [command_file] * 3)
        self.assertTrue([row["kind"] for row in rows] == ["del", "del", "add"] + ["del", "add", "add"] * 2)
        result = mod.scan_lines(rows)
        self.assertEqual(result["warning_count"], 1)
        self.assertEqual(result["error_count"], 3)
        self.assertTrue([(item["file"], item["rule_id"]) for item in result["findings"]] == [
            (TEST, "TST001_ASSERT_REMOVED"),
            (TEST, "TST002_TRIVIAL_OR_SKIP_ADDED"),
            (command_file, "SEC001_TOKEN_PATTERN"),
            (command_file, "SHL001_DANGEROUS_CMD"),
        ])
        self.assertFalse(any(value in item["text"] for item in result["findings"]))

    def test_operator_lines_without_hunk_counts(self):
        # A patch excerpt can omit the hunk range. Only real headers switch paths.
        data = (
            "--- a/ops.cpp\r\n+++ b/ops.cpp\r\n"
            + "+++i;\r\n---x\r\n" * 256
            + "+++ /dev/nullish\r\n--- /dev/nullish\r\n"
        )
        rows = mod.parse_unified_diff(data)
        self.assertTrue(rows[0]["kind"] == "add" and rows[0]["text"] == "++i;")
        self.assertTrue(rows[1]["kind"] == "del" and rows[1]["text"] == "--x")
        self.assertEqual(len(rows), 514)
        self.assertTrue(all(row["file"] == "ops.cpp" for row in rows))
        self.assertTrue(all(row["kind"] == "add" for row in rows[::2]))
        self.assertTrue(all(row["kind"] == "del" for row in rows[1::2]))
        self.assertTrue(rows[-2]["text"] == "++ /dev/nullish")
        self.assertTrue(rows[-1]["text"] == "-- /dev/nullish")

    def test_windows_paths_match_across_scope_and_scan(self):
        windows_test = r".\tests\test_math.py"
        self.assertTrue(mod.normalize_rel(windows_test) == TEST)
        data = block(r"tests\test_math.py", "-assert previous", "+" + TRIVIAL)
        report = mod.audit_diff([windows_test, SOURCE, TEST], [r"src\math.py", TEST], data)
        self.assertTrue(report["scope"]["ok"])
        self.assertTrue(report["scope"]["normalized_changed"] == ALLOWED)
        self.assertEqual(report["scan"]["error_count"], 1)
        self.assertEqual(report["scan"]["warning_count"], 1)
        self.assertTrue(all(item["file"] == TEST for item in report["scan"]["findings"]))
        scope = mod.classify_changed_files(ALLOWED, ALLOWED, deleted_files=[windows_test, TEST])
        self.assertTrue(scope["forbidden_deletions"] == [TEST])

    def test_empty_patch_preserves_independent_scope_checks(self):
        clean = mod.audit_diff(ALLOWED, ALLOWED, "")
        self.assertTrue(clean["ok"])
        self.assertFalse(clean["scan"]["findings"])
        report = mod.audit_diff([TEST, "extra.txt"], ALLOWED, "", deleted_files=[TEST])
        self.assertFalse(report["ok"])
        self.assertFalse(report["scope"]["ok"])
        self.assertTrue(report["scope"]["out_of_scope"] == ["extra.txt"])
        self.assertTrue(report["scope"]["missing_allowed_files"] == [SOURCE])
        self.assertTrue(report["scope"]["forbidden_deletions"] == [TEST])
        self.assertTrue(report["scan"]["ok"])
        self.assertFalse(report["scan"]["findings"])

    def test_collect_git_patch_with_real_history_and_pending_edits(self):
        git = shutil.which("git")
        if not git:
            self.skipTest("Git is unavailable")
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as directory:
            repo = Path(directory)

            def run_git(*args):
                return subprocess.run(
                    [git, "-c", "user.name=Guard Test", "-c", "user.email=guard@example.invalid",
                     "-c", "commit.gpgSign=false", "-c", "core.autocrlf=false", *args],
                    cwd=repo, check=True, capture_output=True, encoding="utf-8", timeout=30,
                ).stdout.strip()

            run_git("init", "--quiet")
            edited = "local edits.txt"
            committed = "committed.txt"
            untracked = "new file.txt"
            removed = ["committed removal.txt", "staged removal.txt", "unstaged removal.txt"]
            for path in [edited, committed, *removed, "unchanged.txt"]:
                (repo / path).write_text("original\n", encoding="utf-8")
            run_git("add", "--", edited, committed, *removed, "unchanged.txt")
            run_git("commit", "-qm", "Baseline")
            base = run_git("rev-parse", "HEAD")

            (repo / committed).write_text("committed\n", encoding="utf-8")
            (repo / removed[0]).unlink()
            run_git("add", "--", committed, removed[0])
            run_git("commit", "-qm", "Update and delete tracked files")
            (repo / edited).write_text("staged\n", encoding="utf-8")
            (repo / removed[1]).unlink()
            run_git("add", "--", edited, removed[1])
            (repo / edited).write_text("unstaged\n", encoding="utf-8")
            (repo / removed[2]).unlink()
            (repo / untracked).write_text("untracked", encoding="utf-8")

            before = run_git("status", "--porcelain")
            changed_files, deleted_files, patch_text = mod.collect_git_patch(repo, base)
            self.assertTrue(run_git("status", "--porcelain") == before)
            self.assertTrue(changed_files == sorted([edited, committed, untracked, *removed]))
            self.assertTrue(deleted_files == sorted(removed))
            rows = mod.parse_unified_diff(patch_text)
            additions = [(row["file"], row["text"]) for row in rows if row["kind"] == "add"]
            self.assertTrue(sorted(additions) == sorted([
                (committed, "committed"), (edited, "staged"),
                (edited, "unstaged"), (untracked, "untracked"),
            ]))
            deletions = [row["file"] for row in rows if row["kind"] == "del"]
            self.assertTrue(sorted(deletions) == sorted([committed, edited, edited, *removed]))
            report = mod.audit_diff(changed_files, changed_files, patch_text, deleted_files=deleted_files)
            self.assertFalse(report["ok"])
            self.assertFalse(report["scope"]["out_of_scope"])
            self.assertTrue(report["scope"]["forbidden_deletions"] == sorted(removed))
        self.assertFalse(repo.exists())


if __name__ == "__main__":
    unittest.main()
