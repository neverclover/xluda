"""CPU-only checks for exact marker edits and atomic file replacement."""

import codecs
import importlib.util
import os
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "marker_block_editor", ROOT / "tools" / "marker_block_editor.py"
)
editor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(editor)

BEGIN = "# >>> myapp begin >>>"
END = "# <<< myapp end <<<"
MARKERS = {"begin_marker": BEGIN, "end_marker": END}
BLOCK = f"{BEGIN}\nvalue\n{END}\n"
INVALID = (
    ([BEGIN, BEGIN, END], [0, 1], [2]),
    ([BEGIN, END, END], [0], [1, 2]),
    ([BEGIN], [0], []),
    ([END], [], [0]),
    ([END, BEGIN], [1], [0]),
    ([BEGIN, END, BEGIN, END], [0, 2], [1, 3]),
    ([BEGIN, BEGIN, END, END], [0, 1], [2, 3]),
)


class MarkerTextTests(unittest.TestCase):
    def test_split_join_roundtrip_and_exact_terminators(self):
        unusual = "a\vb\fc\u2028d\u2029e\rf"
        text = f"\r\n{unusual}\n中文\r\nlast\r"
        self.assertEqual(
            editor._split_lines_exact(text),
            [("", "\r\n"), (unusual, "\n"), ("中文", "\r\n"), ("last\r", "")],
        )
        for source in ("", "\n", "\r\n\n", "tail", "x\r\r\ny\nz", text):
            with self.subTest(source=source):
                self.assertEqual(editor._join_lines(editor._split_lines_exact(source)), source)

    def test_scan_matches_only_whole_stripped_lines(self):
        near = f"prefix {BEGIN}\n{END} suffix\r\nx\u2028{BEGIN}\n"
        self.assertEqual(
            editor.find_marker_lines(near, BEGIN, END),
            {"status": "absent", "begin_indices": [], "end_indices": []},
        )
        source = near + f" \t{BEGIN} \r\ncontent\n\t{END}  "
        self.assertEqual(
            editor.find_marker_lines(source, **MARKERS),
            {
                "status": "present",
                "begin_indices": [3],
                "end_indices": [5],
                "start_line": 3,
                "end_line": 5,
            },
        )

    def test_marker_validation(self):
        for bad in (None, 3, b"x", "", "\t ", " x", "x\t", "x\ry", "x\ny", "x\r\ny"):
            for begin, end in ((bad, END), (BEGIN, bad)):
                with self.subTest(begin=begin, end=end), self.assertRaises(ValueError):
                    editor.find_marker_lines("", begin, end)
        with self.assertRaises(ValueError):
            editor.upsert_block("", "text", begin_marker=END, end_marker=END)
        with self.assertRaises(ValueError):
            editor.remove_block("", begin_marker=BEGIN, end_marker=" ")

    def test_invalid_text_body_and_newline(self):
        for value in (None, 0, b"text", []):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    editor.find_marker_lines(value, **MARKERS)
                with self.assertRaises(ValueError):
                    editor.upsert_block(value, "", **MARKERS)
                with self.assertRaises(ValueError):
                    editor.remove_block(value, **MARKERS)
                with self.assertRaises(ValueError):
                    editor.upsert_block("", value, **MARKERS)
        for newline in ("", "\r", "\n\r", "\n\n", " ", b"\n", 1):
            with self.subTest(newline=newline), self.assertRaises(ValueError):
                editor.upsert_block("", "x", newline=newline, **MARKERS)

    def test_invalid_arrangements_report_all_indices_and_reject_both_edits(self):
        for lines, begins, ends in INVALID:
            source = "\r\n".join(lines)
            with self.subTest(lines=lines):
                self.assertEqual(
                    editor.find_marker_lines(source, **MARKERS),
                    {"status": "invalid", "begin_indices": begins, "end_indices": ends},
                )
                with self.assertRaises(ValueError):
                    editor.upsert_block(source, "new", **MARKERS)
                with self.assertRaises(ValueError):
                    editor.remove_block(source, **MARKERS)

    def test_body_cannot_introduce_extra_marker_lines(self):
        for body in (BEGIN, f"first\r  {END}\t\nlast", f"first\r\n{BEGIN}\n"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                editor.upsert_block("", body, **MARKERS)
        inline = f"see {BEGIN}\n{END} here"
        result = editor.upsert_block("", inline, **MARKERS)
        self.assertEqual(result, f"{BEGIN}\n{inline}\n{END}\n")
        self.assertEqual(editor.upsert_block(result, inline, **MARKERS), result)

    def test_append_inserts_only_a_missing_separator(self):
        crlf_block = BLOCK.replace("\n", "\r\n")
        for source, expected in (
            ("", BLOCK),
            ("A", "A\n" + BLOCK),
            ("A\n", "A\n" + BLOCK),
            ("A\n\n", "A\n\n" + BLOCK),
            ("A\r\n", "A\r\n" + crlf_block),
            ("A\r\nB\nC", "A\r\nB\nC\r\n" + crlf_block),
        ):
            with self.subTest(source=source):
                self.assertEqual(editor.upsert_block(source, "value", **MARKERS), expected)

    def test_explicit_newline_overrides_detection_only_for_new_text(self):
        source = "A\r\nB"
        updated = editor.upsert_block(source, "value", newline="\n", **MARKERS)
        self.assertEqual(updated, source + "\n" + BLOCK)
        updated = editor.upsert_block("A\n" + BLOCK + "B", "value", newline="\r\n", **MARKERS)
        self.assertEqual(updated, "A\n" + BLOCK.replace("\n", "\r\n") + "B")

    def test_lone_final_cr_and_appended_lf_form_a_new_crlf(self):
        first = editor.upsert_block("A\r", "value", **MARKERS)
        self.assertEqual(first, "A\r\n" + BLOCK)
        self.assertEqual(editor.upsert_block(first, "value", newline="\n", **MARKERS), first)
        second = editor.upsert_block(first, "value", **MARKERS)
        self.assertEqual(second, "A\r\n" + BLOCK.replace("\n", "\r\n"))
        self.assertEqual(editor.upsert_block(second, "value", **MARKERS), second)

    def test_replacement_normalizes_body_and_preserves_internal_blanks(self):
        for body, inside in (
            ("", ""),
            ("\r\n\n", ""),
            ("a\n\nb\n", "a\n\nb\n"),
            ("a\r\nb\nc\rd\r\n\r\n", "a\nb\nc\nd\n"),
            ("\n  \n\n", "\n  \n"),
            ("a\vb\fc\u2028d", "a\vb\fc\u2028d\n"),
        ):
            with self.subTest(body=body):
                self.assertEqual(
                    editor.upsert_block(BLOCK, body, **MARKERS),
                    f"{BEGIN}\n{inside}{END}\n",
                )

    def test_mixed_unicode_prefix_and_suffix_survive_each_edit(self):
        prefix = "前缀🙂\r\n\tline \n\n"
        suffix = "后缀☃\nuser\r\n末尾无换行"
        inserted = editor.upsert_block(prefix, "value", **MARKERS) + suffix
        self.assertEqual(inserted, prefix + BLOCK.replace("\n", "\r\n") + suffix)
        old = f"  {BEGIN}\t\n旧值\r\n\t{END} \n"
        source = prefix + old + suffix
        start, stop = len(prefix), len(prefix) + len(old)
        updated = editor.upsert_block(source, "新值\n\n二\r\n", **MARKERS)
        new = f"{BEGIN}\r\n新值\r\n\r\n二\r\n{END}\r\n"
        self.assertTrue(updated.startswith(source[:start]))
        self.assertEqual(updated[start:start + len(new)], new)
        self.assertEqual(updated[start + len(new):], source[stop:])
        for text in (source, inserted, updated):
            self.assertEqual(editor.remove_block(text, **MARKERS), prefix + suffix)

    def test_replace_unterminated_end_at_eof_adds_one_terminator(self):
        source = f"A\n{BEGIN}\nold\n{END}"
        self.assertEqual(editor.upsert_block(source, "value", **MARKERS), "A\n" + BLOCK)

    def test_remove_exact_range_including_final_marker_eol(self):
        untouched = "A\r\nB\nC"
        self.assertIs(editor.remove_block(untouched, **MARKERS), untouched)
        for source, expected in (
            (BLOCK, ""),
            (BLOCK.rstrip("\n"), ""),
            (BLOCK + "B\n", "B\n"),
            ("A\n" + BLOCK + "B\n", "A\nB\n"),
            ("A\n" + BLOCK, "A\n"),
            ("A\r\n" + BLOCK.rstrip("\n"), "A\r\n"),
            ("A\n\n" + BLOCK + "\nB", "A\n\n\nB"),
        ):
            with self.subTest(source=source):
                self.assertEqual(editor.remove_block(source, **MARKERS), expected)

    def test_upsert_idempotence_for_50_seeded_pairs(self):
        rng = random.Random(52)

        def sample():
            parts = ["a", "中", "🙂", " ", "\t", "\n", "\r\n", "\v", "\u2028"]
            return "".join(rng.choices(parts, k=rng.randrange(80)))

        for case in range(50):
            text, body = sample(), sample()
            with self.subTest(case=case):
                once = editor.upsert_block(text, body, **MARKERS)
                self.assertTrue(once.startswith(text))
                self.assertEqual(editor.find_marker_lines(once, **MARKERS)["status"], "present")
                self.assertEqual(editor.upsert_block(once, body, **MARKERS), once)


def reference_edit(text, body, newline=None):
    """Model valid inputs with a list of complete lines. None requests removal."""
    rows = []
    start = 0
    while start < len(text):
        lf = text.find("\n", start)
        stop = len(text) if lf == -1 else lf + 1
        rows.append(text[start:stop])
        start = stop

    stripped = [row.strip() for row in rows]
    if BEGIN in stripped:
        first = stripped.index(BEGIN)
        last = stripped.index(END) + 1
    else:
        first = last = len(rows)
    if body is None:
        del rows[first:last]
    else:
        eol = newline or ("\r\n" if "\r\n" in text else "\n")
        if first == len(rows) and rows and not rows[-1].endswith("\n"):
            rows[-1] += eol
        content = body.rstrip("\r\n")
        inside = re.split(r"\r\n?|\n", content) if content else []
        rows[first:last] = [line + eol for line in [BEGIN, *inside, END]]
    return "".join(rows)


class MarkerBoundaryTests(unittest.TestCase):
    def test_indented_markers_keep_the_previous_line_ending_and_spaces(self):
        prefix = "前🙂\nuser \t \r\n"
        suffix = "\t next\r\n尾"
        source = prefix + f"   {BEGIN}\t\nold\r\n \t{END}  \n" + suffix
        found = editor.find_marker_lines(source, **MARKERS)
        self.assertEqual(found["status"], "present")
        self.assertEqual((found["start_line"], found["end_line"]), (2, 4))
        updated = editor.upsert_block(source, "value", newline="\n", **MARKERS)
        self.assertEqual(updated.encode(), prefix.encode() + BLOCK.encode() + suffix.encode())
        self.assertEqual(editor.remove_block(source, **MARKERS), prefix + suffix)

    def test_begin_is_a_proper_substring_of_end(self):
        markers = dict(begin_marker="BEGIN", end_marker="BEGIN-END")
        self.assertEqual(
            editor.find_marker_lines("  BEGIN-END \n", **markers),
            {"status": "invalid", "begin_indices": [], "end_indices": [0]},
        )
        source = "BEGIN-END extra\n BEGIN\nold\n  BEGIN-END\t\nlast"
        found = editor.find_marker_lines(source, **markers)
        self.assertEqual(found["status"], "present")
        self.assertEqual(found["begin_indices"], [1])
        self.assertEqual(found["end_indices"], [3])
        updated = editor.upsert_block(source, "new", **markers)
        self.assertEqual(updated, "BEGIN-END extra\nBEGIN\nnew\nBEGIN-END\nlast")
        self.assertEqual(editor.remove_block(updated, **markers), "BEGIN-END extra\nlast")

    def test_similar_marker_lines_are_ordinary_body_content(self):
        body = f"   {BEGIN} extra\n{END}!\nmore {BEGIN}\n{END} comment"
        self.assertEqual(editor.find_marker_lines(body, **MARKERS)["status"], "absent")
        source = editor.upsert_block("before\n", body, **MARKERS)
        self.assertEqual(source, f"before\n{BEGIN}\n{body}\n{END}\n")
        found = editor.find_marker_lines(source, **MARKERS)
        self.assertEqual(found["status"], "present")
        self.assertEqual(found["begin_indices"], [1])
        self.assertEqual(found["end_indices"], [6])
        self.assertEqual(editor.remove_block(source, **MARKERS), "before\n")

    def test_lone_cr_without_any_lf_preserves_source_bytes(self):
        for source in ("\r", "前\r中🙂\r", "user\r\r"):
            for newline in (None, "\n", "\r\n"):
                with self.subTest(source=source, newline=newline):
                    result = editor.upsert_block(source, "value", newline=newline, **MARKERS)
                    eol = newline or "\n"
                    self.assertEqual(result.encode()[:len(source.encode())], source.encode())
                    self.assertEqual(result, source + eol + BLOCK.replace("\n", eol))
                    self.assertEqual(editor.remove_block(result, **MARKERS), source + eol)

    def test_30_seeded_alternating_sequences_match_the_line_model(self):
        rng = random.Random(5217)
        parts = ("a", "汉", "☂", "\t ", "\v", "\u2028", "\r", "\n", "\r\n", BEGIN + "!")

        def sample():
            return "".join(rng.choices(parts, k=rng.randrange(40)))

        for case in range(30):
            actual = sample()
            if case % 2:
                actual += rng.choice(("\r\n", "\n"))
                actual += f"  {BEGIN} \r\nold\n\t{END}" + rng.choice(("", "\n" + sample()))
            expected = actual
            upsert = rng.choice((True, False))
            for step in range(rng.randint(12, 36)):
                body = sample() if upsert else None
                newline = rng.choice((None, "\n", "\r\n"))
                with self.subTest(case=case, step=step, upsert=upsert):
                    expected = reference_edit(expected, body, newline)
                    if upsert:
                        actual = editor.upsert_block(actual, body, newline=newline, **MARKERS)
                    else:
                        actual = editor.remove_block(actual, **MARKERS)
                    self.assertEqual(actual, expected)
                    status = editor.find_marker_lines(actual, **MARKERS)["status"]
                    self.assertEqual(status, "present" if upsert else "absent")
                upsert = not upsert


class MarkerFileTests(unittest.TestCase):
    def setUp(self):
        root = Path(r"G:\xluda-esimd\tmp")
        (root / "NX2K3_C01_MARKER_BLOCK").mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=root, prefix="NX2K3_C01_MARKER_BLOCK/case-")
        self.root = Path(self.enterContext(directory))
        self.path = self.root / "settings.pth"

    def test_create_repeat_remove_repeat_with_original_status_and_byte_counts(self):
        path = self.root / "nested" / "more" / "settings.pth"
        expected = f"{BEGIN}\n中文\n{END}\n".encode()
        size = len(expected)
        created = editor.upsert_block_atomic(str(path), "中文", **MARKERS)
        self.assertEqual(
            created, dict(changed=True, status="absent", bytes_before=0, bytes_after=size)
        )
        self.assertEqual(path.read_bytes(), expected)
        os.utime(path, (1_600_000_000, 1_600_000_000))
        stamp = path.stat().st_mtime_ns
        repeated = editor.upsert_block_atomic(path, "中文", **MARKERS)
        self.assertEqual(
            repeated, dict(changed=False, status="present", bytes_before=size, bytes_after=size)
        )
        self.assertEqual(path.stat().st_mtime_ns, stamp)
        self.assertEqual(path.read_bytes(), expected)
        removed = editor.remove_block_atomic(path, **MARKERS)
        self.assertEqual(
            removed, dict(changed=True, status="present", bytes_before=size, bytes_after=0)
        )
        self.assertEqual(path.read_bytes(), b"")
        self.assertEqual(
            editor.remove_block_atomic(path, **MARKERS),
            dict(changed=False, status="absent", bytes_before=0, bytes_after=0),
        )

    def test_missing_file_removal_does_not_create_parents(self):
        path = self.root / "missing" / "settings.pth"
        self.assertEqual(
            editor.remove_block_atomic(path, **MARKERS),
            dict(changed=False, status="absent_file", bytes_before=0, bytes_after=0),
        )
        self.assertFalse(path.parent.exists())

    def test_invalid_files_remain_byte_identical_after_each_attempt(self):
        for lines, _, _ in INVALID:
            original = ("用户\r\n" + "\n".join(lines) + "\r\nfin").encode()
            self.path.write_bytes(original)
            with self.subTest(lines=lines):
                with self.assertRaises(ValueError):
                    editor.upsert_block_atomic(self.path, "new", **MARKERS)
                self.assertEqual(self.path.read_bytes(), original)
                with self.assertRaises(ValueError):
                    editor.remove_block_atomic(self.path, **MARKERS)
                self.assertEqual(self.path.read_bytes(), original)
                self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_crlf_append_preserves_existing_bytes(self):
        original = "用户 \r\n# comment\r\n".encode()
        self.path.write_bytes(original)
        editor.upsert_block_atomic(self.path, "value\n", **MARKERS)
        raw = self.path.read_bytes()
        self.assertIn(b"\r\n", raw)
        self.assertEqual(raw, original + BLOCK.replace("\n", "\r\n").encode())
        editor.remove_block_atomic(self.path, **MARKERS)
        self.assertEqual(self.path.read_bytes(), original)

    def test_mixed_endings_and_multibyte_sides_are_byte_identical(self):
        prefix, suffix = "🌲\r\n前\n".encode(), "尾\n末\r\nend".encode()
        original = prefix + BLOCK.encode() + suffix
        self.path.write_bytes(original)
        result = editor.upsert_block_atomic(self.path, "一\n二", **MARKERS)
        expected = prefix + f"{BEGIN}\r\n一\r\n二\r\n{END}\r\n".encode() + suffix
        self.assertEqual(self.path.read_bytes(), expected)
        self.assertEqual(result["bytes_before"], len(original))
        self.assertEqual(result["bytes_after"], len(expected))
        self.assertEqual(result["status"], "present")
        editor.remove_block_atomic(self.path, **MARKERS)
        self.assertEqual(self.path.read_bytes(), prefix + suffix)

    def test_explicit_encoding_roundtrip(self):
        original = "文\r\n".encode("utf-16")
        self.path.write_bytes(original)
        editor.upsert_block_atomic(self.path, "value", encoding="utf-16", **MARKERS)
        expected = "文\r\n" + BLOCK.replace("\n", "\r\n")
        self.assertEqual(self.path.read_bytes(), expected.encode("utf-16"))
        editor.remove_block_atomic(self.path, encoding="utf-16", **MARKERS)
        self.assertEqual(self.path.read_bytes(), original)

    def test_existing_bom_and_byte_order_survive_each_atomic_edit(self):
        native = "le" if sys.byteorder == "little" else "be"
        for encoding, signature, payload_codec in (
            ("utf_8_sig", b"", "utf-8"),
            ("utf-8-sig", codecs.BOM_UTF8, "utf-8"),
            ("utf-16", b"", f"utf-16-{native}"),
            ("utf-16", codecs.BOM_UTF16_BE, "utf-16-be"),
            ("utf-16", codecs.BOM_UTF16_LE, "utf-16-le"),
            ("utf-32", b"", f"utf-32-{native}"),
            ("utf-32", codecs.BOM_UTF32_BE, "utf-32-be"),
            ("utf-32", codecs.BOM_UTF32_LE, "utf-32-le"),
        ):
            with self.subTest(encoding=encoding, bom=bool(signature), payload_codec=payload_codec):
                prefix = signature + "前🙂\r\n".encode(payload_codec)
                suffix = "尾\nlast".encode(payload_codec)
                self.path.write_bytes(prefix + BLOCK.encode(payload_codec) + suffix)
                markers = dict(MARKERS, encoding=encoding)
                editor.upsert_block_atomic(self.path, "新", **markers)
                new = f"{BEGIN}\r\n新\r\n{END}\r\n".encode(payload_codec)
                self.assertEqual(self.path.read_bytes(), prefix + new + suffix)
                self.assertFalse(editor.upsert_block_atomic(self.path, "新", **markers)["changed"])
                editor.remove_block_atomic(self.path, **markers)
                self.assertEqual(self.path.read_bytes(), prefix + suffix)

    def test_new_file_uses_requested_signature_and_keeps_it_on_removal(self):
        for encoding in ("utf-8-sig", "utf-16", "utf-32"):
            with self.subTest(encoding=encoding):
                path = self.root / f"{encoding}.pth"
                markers = dict(MARKERS, encoding=encoding)
                editor.upsert_block_atomic(path, "value", **markers)
                self.assertEqual(path.read_bytes(), BLOCK.encode(encoding))
                editor.remove_block_atomic(path, **markers)
                self.assertEqual(path.read_bytes(), "".encode(encoding))

    def test_encoding_failures_do_not_write(self):
        self.path.write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            editor.remove_block_atomic(self.path, **MARKERS)
        self.assertEqual(self.path.read_bytes(), b"\xff")
        path = self.root / "missing" / "settings.pth"
        with self.assertRaises(UnicodeEncodeError):
            editor.upsert_block_atomic(path, "文", encoding="ascii", **MARKERS)
        self.assertFalse(path.parent.exists())

    def test_bad_encoding_is_rejected_even_without_input_bytes(self):
        for encoding in (None, "", "unknown-charset"):
            with self.subTest(encoding=encoding):
                with self.assertRaises(ValueError):
                    editor.upsert_block_atomic(self.path, "value", encoding=encoding, **MARKERS)
                with self.assertRaises(ValueError):
                    editor.remove_block_atomic(self.path, encoding=encoding, **MARKERS)
                self.assertFalse(self.path.exists())
        self.path.write_bytes(b"")
        with self.assertRaises(ValueError):
            editor.remove_block_atomic(self.path, encoding="unknown-charset", **MARKERS)
        self.assertEqual(self.path.read_bytes(), b"")

    def test_invalid_body_leaves_existing_block_unchanged(self):
        self.path.write_bytes(BLOCK.encode())
        with self.assertRaises(ValueError):
            editor.upsert_block_atomic(self.path, f"text\n  {BEGIN}", **MARKERS)
        self.assertEqual(self.path.read_bytes(), BLOCK.encode())

    def test_failed_replace_cleans_up_temporary_file(self):
        self.path.write_bytes(BLOCK.encode())
        with mock.patch.object(editor.os, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                editor.remove_block_atomic(self.path, **MARKERS)
        self.assertEqual(self.path.read_bytes(), BLOCK.encode())
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_temporary_name_collision_does_not_clobber_either_file(self):
        sibling = self.path.with_name(f"{self.path.name}.tmp.{os.getpid()}")
        sibling.write_bytes(b"in use")
        self.path.write_bytes(b"user\n")
        with self.assertRaises(FileExistsError):
            editor.upsert_block_atomic(self.path, "value", **MARKERS)
        self.assertEqual(self.path.read_bytes(), b"user\n")
        self.assertEqual(sibling.read_bytes(), b"in use")


if __name__ == "__main__":
    unittest.main()
