"""Offline CPU tests for the .def append-only export contract."""

import importlib.util
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/def_export_stability.py"
spec = importlib.util.spec_from_file_location("_def_export_stability", TARGET)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def snapshot(*entries):
    return mod.build_manifest({"m.def": "EXPORTS\n" + "\n".join(entries)})


class ParseDefTests(unittest.TestCase):
    def test_comments_directives_alias_and_bare_export(self):
        result = mod.parse_def_text("""
            ; ignored
            library demo.dll ; also ignored
            DESCRIPTION 'sample'

            eXpOrTs
                foo
                A = B @12 NONAME DATA PRIVATE ; alias
            iMpOrTs
                ignored @12
        """)
        self.assertEqual(result["module"], "demo.dll")
        self.assertEqual(list(result["exports"]), ["A", "foo"])
        self.assertEqual(result["exports"]["A"], {
            "ordinal": 12, "noname": True, "data": True, "private": True,
        })
        self.assertEqual(result["exports"]["foo"], {
            "ordinal": None, "noname": False, "data": False, "private": False,
        })

    def test_inline_quoted_names_and_repeated_modifiers(self):
        result = mod.parse_def_text(
            'LIBRARY lib\nEXPORTS "x = y"="internal name" @2 pRiVaTe data DATA Noname\n'
            'Call=_Call@8\nSTUBS\nignored',
            module_name="custom",
        )
        self.assertEqual(result["module"], "custom")
        self.assertEqual(list(result["exports"]), ["Call", "x = y"])
        self.assertEqual(result["exports"]["x = y"], {
            "ordinal": 2, "noname": True, "data": True, "private": True,
        })
        self.assertIsNone(result["exports"]["Call"]["ordinal"])

    def test_no_exports_or_empty_section(self):
        self.assertEqual(mod.parse_def_text("foo\n; EXPORTS"), {"module": None, "exports": {}})
        self.assertEqual(
            mod.parse_def_text('LIBRARY "a b"\nEXPORTS\nSECTIONS\nx'),
            {"module": "a b", "exports": {}},
        )
        with self.assertRaises((TypeError, ValueError)):
            mod.parse_def_text(None)

    def test_explicit_exports_named_like_section_headers(self):
        exports = mod.parse_def_text(
            "EXPORTS\ndata @1 DATA\ncode = other\nnext @3\nDATA READ WRITE\nignored"
        )["exports"]
        self.assertEqual(list(exports), ["code", "data", "next"])
        self.assertIs(exports["data"]["data"], True)
        self.assertEqual(exports["next"]["ordinal"], 3)

    def test_duplicate_names_including_aliases(self):
        with self.assertRaises(ValueError):
            mod.parse_def_text('EXPORTS\nA @1\n"A"=other @2')

    def test_duplicate_explicit_ordinals(self):
        with self.assertRaises(ValueError):
            mod.parse_def_text("EXPORTS\nA @2\nB @02")

    def test_invalid_ordinals_and_syntax(self):
        for entry in ("A @0", "A @-4", "@0", "@-1", "@5", "A @1.2", "A @1 @2", "A =", '"open', "A unknown"):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                mod.parse_def_text("EXPORTS\n" + entry)


class ManifestTests(unittest.TestCase):
    def test_sorted_path_keys_override_library_and_round_trip(self):
        one = {"z.def": "LIBRARY lib\nEXPORTS\nZ @1\nA", "子/a.def": "EXPORTS\n例 @1"}
        two = {"子/a.def": one["子/a.def"], "z.def": "EXPORTS\nA\nZ @1"}
        manifest = mod.build_manifest(one)
        self.assertEqual(list(mod.build_manifest(two)["modules"]), ["z.def", "子/a.def"])
        self.assertEqual(manifest["modules"]["z.def"]["module"], "z.def")
        data = mod.manifest_to_json(manifest)
        self.assertEqual(data, mod.manifest_to_json(mod.build_manifest(two)))
        self.assertEqual(data, json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
        self.assertEqual(mod.manifest_from_json(data), manifest)
        with self.assertRaises(ValueError):
            mod.manifest_to_json({"number": float("nan")})

    def test_reject_schema_version_and_bad_containers(self):
        for value in (2, True, 1.0, "1", None):
            with self.subTest(version=value), self.assertRaises(ValueError):
                mod.manifest_from_json(json.dumps({"schema_version": value, "modules": {}}))
        for modules in (
            [], {"m": None}, {"m": {"module": "m", "exports": []}},
            {"m": {"module": "other", "exports": {}}},
        ):
            with self.subTest(modules=modules), self.assertRaises(ValueError):
                mod.manifest_from_json(json.dumps({"schema_version": 1, "modules": modules}))
        with self.assertRaises(ValueError):
            mod.manifest_from_json('{"schema_version":1,"modules":{},"modules":{}}')

    def test_reject_invalid_fields_and_duplicate_ordinals_on_both_sides(self):
        valid = snapshot("A @1", "B @2")
        for field, value in (
            ("ordinal", True), ("ordinal", 0), ("ordinal", -1), ("ordinal", 1.0),
            ("ordinal", "3"), ("ordinal", 2), ("noname", 1), ("data", 0), ("private", None),
        ):
            with self.subTest(field=field, value=value):
                bad = deepcopy(valid)
                bad["modules"]["m.def"]["exports"]["A"][field] = value
                with self.assertRaises(ValueError):
                    mod.manifest_from_json(json.dumps(bad))
                with self.assertRaises(ValueError):
                    mod.compare_manifests(valid, bad)
                with self.assertRaises(ValueError):
                    mod.compare_manifests(bad, valid)

    def test_reject_missing_fields_and_unserializable_values(self):
        bad = snapshot("A")
        entry = bad["modules"]["m.def"]["exports"]["A"]
        del entry["ordinal"]
        with self.assertRaises(ValueError):
            mod.manifest_from_json(json.dumps(bad))
        entry["ordinal"] = object()
        with self.assertRaises(ValueError):
            mod.compare_manifests(snapshot(), bad)


class ComparisonTests(unittest.TestCase):
    def test_new_exports_pass_and_have_sorted_complete_report(self):
        report = mod.compare_manifests(snapshot("C @1"), snapshot("Z", "C @1", "B"))
        self.assertEqual(report, {
            "ok": True, "added": ["m.def:B", "m.def:Z"], "module_added": [],
            "removed": [], "removed_private_allowed": [], "module_removed": [],
            "ordinal_changed": [], "flags_changed": [], "renamed_at_ordinal": [],
        })

    def test_new_modules_include_their_exports(self):
        after = mod.build_manifest({"z.def": "EXPORTS Z @1", "a.def": "EXPORTS A @1"})
        report = mod.compare_manifests(mod.build_manifest({}), after)
        self.assertIs(report["ok"], True)
        self.assertEqual(report["module_added"], ["a.def", "z.def"])
        self.assertEqual(report["added"], ["a.def:A", "z.def:Z"])

    def test_public_removal_fails_even_with_private_opt_in(self):
        report = mod.compare_manifests(snapshot("A", "B"), snapshot("B"), allow_private_removal=True)
        self.assertIs(report["ok"], False)
        self.assertEqual(report["removed"], ["m.def:A"])
        self.assertEqual(report["module_removed"], [])

    def test_private_removal_requires_opt_in(self):
        before, after = snapshot("A PRIVATE"), snapshot()
        denied = mod.compare_manifests(before, after)
        self.assertIs(denied["ok"], False)
        self.assertEqual(denied["removed"], ["m.def:A"])
        self.assertEqual(denied["removed_private_allowed"], [])
        allowed = mod.compare_manifests(before, after, allow_private_removal=True)
        self.assertIs(allowed["ok"], True)
        self.assertEqual(allowed["removed"], [])
        self.assertEqual(allowed["removed_private_allowed"], ["m.def:A"])

    def test_removed_module_fails_even_if_empty_or_all_private(self):
        for before in (snapshot(), snapshot("A PRIVATE")):
            with self.subTest(before=before):
                report = mod.compare_manifests(before, mod.build_manifest({}), allow_private_removal=True)
                self.assertIs(report["ok"], False)
                self.assertEqual(report["module_removed"], ["m.def"])
                self.assertEqual(report["removed"], [])

    def test_ordinal_added_dropped_or_changed(self):
        for old, new in (("A", "A @5"), ("A @5", "A"), ("A @5", "A @6")):
            with self.subTest(old=old, new=new):
                report = mod.compare_manifests(snapshot(old), snapshot(new))
                self.assertIs(report["ok"], False)
                self.assertEqual(report["ordinal_changed"], ["m.def:A"])
                self.assertEqual(report["renamed_at_ordinal"], [])

    def test_rename_at_ordinal_also_reports_addition_and_removal(self):
        report = mod.compare_manifests(snapshot("A @5"), snapshot("B @5"))
        self.assertIs(report["ok"], False)
        self.assertEqual(report["removed"], ["m.def:A"])
        self.assertEqual(report["added"], ["m.def:B"])
        self.assertEqual(report["renamed_at_ordinal"], ["m.def:ordinal=5:A->B"])

    def test_reusing_private_ordinal_still_fails(self):
        report = mod.compare_manifests(
            snapshot("A @5 PRIVATE"), snapshot("B @5"), allow_private_removal=True
        )
        self.assertIs(report["ok"], False)
        self.assertEqual(report["removed"], [])
        self.assertEqual(report["removed_private_allowed"], ["m.def:A"])
        self.assertEqual(report["renamed_at_ordinal"], ["m.def:ordinal=5:A->B"])

    def test_ordinal_swap_sorted_lexicographically(self):
        report = mod.compare_manifests(snapshot("A @2", "B @10"), snapshot("A @10", "B @2"))
        self.assertEqual(report["ordinal_changed"], ["m.def:A", "m.def:B"])
        self.assertEqual(
            report["renamed_at_ordinal"], ["m.def:ordinal=10:B->A", "m.def:ordinal=2:A->B"]
        )

    def test_each_flag_change_fails_even_when_private_removal_allowed(self):
        for flag in ("NONAME", "DATA", "PRIVATE"):
            with self.subTest(flag=flag):
                report = mod.compare_manifests(
                    snapshot("A @1 " + flag), snapshot("A @1"), allow_private_removal=True
                )
                self.assertIs(report["ok"], False)
                self.assertEqual(report["flags_changed"], ["m.def:A"])
                self.assertEqual(report["ordinal_changed"], [])


class CliTests(unittest.TestCase):
    def setUp(self):
        parent = Path(r"G:\xluda-esimd\tmp\NX1C05_DEF_STABILITY")
        parent.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "m.def"
        self.source.write_text("LIBRARY old\nEXPORTS A @1\nB PRIVATE", encoding="utf-8")
        self.baseline = self.root / "base.json"

    def invoke(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = mod.main([str(arg) for arg in args])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_emit_file_and_directory_nonrecursive(self):
        nested = self.root / "nested"
        nested.mkdir()
        (nested / "skip.def").write_text("EXPORTS bad @0", encoding="utf-8")
        code, output, errors = self.invoke("--emit-defs", self.root)
        self.assertEqual((code, errors), (0, ""))
        self.assertEqual(mod.manifest_from_json(output), snapshot("A @1", "B PRIVATE"))
        self.assertEqual(self.invoke("--emit-defs", self.source, "--out", self.baseline), (0, "", ""))
        self.assertEqual(self.baseline.read_text(encoding="utf-8"), output)

    def test_compare_json_and_directory_in_separate_locations(self):
        self.assertEqual(self.invoke("--emit-defs", self.root, "--out", self.baseline), (0, "", ""))
        next_dir = self.root / "next"
        next_dir.mkdir()
        (next_dir / "m.def").write_text("EXPORTS A @1\nC", encoding="utf-8")
        args = ("--baseline", self.baseline, "--candidate")
        code, output, errors = self.invoke(*args, next_dir)
        self.assertEqual((code, errors), (2, ""))
        self.assertEqual(json.loads(output)["removed"], ["m.def:B"])
        candidate = self.root / "candidate.json"
        self.assertEqual(self.invoke("--emit-defs", next_dir, "--out", candidate), (0, "", ""))
        code, output, errors = self.invoke(*args, candidate, "--allow-private-removal")
        self.assertEqual((code, errors), (0, ""))
        report = json.loads(output)
        self.assertIs(report["ok"], True)
        self.assertEqual(report["added"], ["m.def:C"])
        self.assertEqual(report["removed_private_allowed"], ["m.def:B"])

    def test_invalid_inputs_return_three_with_single_line_diagnostic(self):
        self.baseline.write_text("{", encoding="utf-8")
        line = "bad_entry @-3"
        self.source.write_text("EXPORTS\n" + line, encoding="utf-8")
        for args in (
            (), ("--baseline", self.baseline), ("--emit-defs", self.source),
            ("--emit-defs", self.root / "missing.def"),
            ("--baseline", self.baseline, "--candidate", self.root),
            ("--emit-defs", self.root, self.source),
        ):
            with self.subTest(args=args):
                code, output, errors = self.invoke(*args)
                self.assertTrue(line not in output + errors)
                self.assertEqual((code, output), (3, ""))
                self.assertEqual(len(errors.splitlines()), 1)


class ExportBoundaryTests(unittest.TestCase):
    def test_crlf_and_mixed_case_match_canonical_source(self):
        canonical = "LIBRARY Demo\nEXPORTS\nFoo @8 NONAME DATA PRIVATE\nbar\n"
        mixed = (
            "liBRarY Demo\r\nDeSCRipTion sample\r\n\r\nexPORts\r\n"
            "\tFoo @8 Noname dAtA prIVate ; mixed case\r\nbar\r\n"
            "impORTs\r\nignored @8\r\n"
        )
        result = mod.parse_def_text(mixed)
        self.assertEqual(result, mod.parse_def_text(canonical))
        self.assertEqual(result["module"], "Demo")
        self.assertEqual(list(result["exports"]), ["Foo", "bar"])
        self.assertIs(result["exports"]["Foo"]["noname"], True)

    def test_alias_whitespace_and_separated_ordinal(self):
        expected = mod.parse_def_text("EXPORTS\nfoo=bar_internal @7")
        for declaration in (
            "  foo   =   bar_internal   @ 7  ",
            "\tfoo\t=\tbar_internal\t@\t007 ; comment",
            "foo = _bar_internal@8   @7",
        ):
            with self.subTest(declaration=declaration):
                result = mod.parse_def_text("EXPORTS\n" + declaration)
                self.assertEqual(result, expected)
                self.assertEqual(result["exports"]["foo"]["ordinal"], 7)

    def test_separated_ordinal_preserves_quoted_names_and_flags(self):
        exports = mod.parse_def_text(
            'EXPORTS "literal @ 7" = "target @ 9" @ 12 NONAME PRIVATE\n_Call@8'
        )["exports"]
        self.assertEqual(exports["literal @ 7"], {
            "ordinal": 12, "noname": True, "data": False, "private": True,
        })
        self.assertIsNone(exports["_Call@8"]["ordinal"])

    def test_ordinal_cannot_take_the_place_of_an_alias_target(self):
        for entry in ("@", "foo = @", "foo = @0", "foo = @7", "foo = @-1", "foo = @ 7"):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                mod.parse_def_text("EXPORTS\n" + entry)
        exports = mod.parse_def_text('EXPORTS foo = @name@8 @7\nbar = "@9" @8')["exports"]
        self.assertEqual(exports["foo"]["ordinal"], 7)
        self.assertEqual(exports["bar"]["ordinal"], 8)

    def test_invalid_and_repeated_separated_ordinals(self):
        for declaration in (
            "foo @", "foo @ 0", "foo @ -1", "foo @ 2.5", "foo @ DATA",
            "foo @ @7", "foo @ 2 @3", "foo @2 @ 3", "foo @ 7\nbar @07",
        ):
            with self.subTest(declaration=declaration), self.assertRaises(ValueError):
                mod.parse_def_text("EXPORTS\n" + declaration)

    def test_one_export_per_line_including_inline_first_entry(self):
        result = mod.parse_def_text('EXPORTS foo @1\nbar @2\n"one,two"')
        self.assertEqual(list(result["exports"]), ["bar", "foo", "one,two"])
        for source in ("EXPORTS foo bar", "EXPORTS\nfoo @1 bar @2", "EXPORTS\nfoo,bar"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                mod.parse_def_text(source)

    def test_all_report_lists_are_strictly_lexicographic(self):
        before = mod.build_manifest({
            "z.def": "EXPORTS removed\nhidden PRIVATE",
            "m.def": "EXPORTS Z @2 PRIVATE\nA @10 DATA",
            "a.def": "EXPORTS old\ninternal PRIVATE",
        })
        after = mod.build_manifest({
            "y.def": "EXPORTS fresh",
            "m.def": "EXPORTS Z @10\nA @2",
            "b.def": "EXPORTS added",
        })
        report = mod.compare_manifests(before, after, allow_private_removal=True)
        self.assertIs(report["ok"], False)
        for key, values in report.items():
            if key == "ok":
                continue
            with self.subTest(key=key):
                self.assertGreaterEqual(len(values), 2)
                self.assertEqual(values, sorted(set(values)))
        self.assertEqual(
            report["renamed_at_ordinal"], ["m.def:ordinal=10:A->Z", "m.def:ordinal=2:Z->A"]
        )

    def test_repository_nvrtc_exports_match_source_lines(self):
        # nvrtc.def contains one EXPORTS section of bare names through end of file.
        text = (ROOT / "src/nvrtc/nvrtc.def").read_text(encoding="utf-8-sig")
        lines = [line.partition(";")[0].strip() for line in text.splitlines()]
        start = next(i for i, line in enumerate(lines) if line.upper() == "EXPORTS")
        names = [line for line in lines[start + 1:] if line]
        self.assertGreater(len(names), 0)
        exports = mod.parse_def_text(text)["exports"]
        self.assertEqual(len(exports), len(names))
        self.assertEqual(list(exports), sorted(names))

    def test_large_reordered_table_isolates_one_ordinal_reuse(self):
        count = 4096
        entries = [f"api_{n} @{n}" for n in range(1, count + 1)]
        before = snapshot(*reversed(entries))
        self.assertEqual(len(before["modules"]["m.def"]["exports"]), count)
        self.assertIs(mod.compare_manifests(before, snapshot(*entries))["ok"], True)
        middle = count // 2
        entries[middle - 1] = f"replacement @{middle}"
        report = mod.compare_manifests(before, snapshot(*entries))
        self.assertIs(report["ok"], False)
        self.assertEqual(report["added"], ["m.def:replacement"])
        self.assertEqual(report["removed"], [f"m.def:api_{middle}"])
        self.assertEqual(report["ordinal_changed"], [])
        self.assertEqual(report["flags_changed"], [])
        self.assertEqual(
            report["renamed_at_ordinal"], [f"m.def:ordinal={middle}:api_{middle}->replacement"]
        )


if __name__ == "__main__":
    unittest.main()
