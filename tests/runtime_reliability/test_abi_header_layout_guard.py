"""CPU-only layout, ABI policy and command-line tests for the MSVC x64 guard."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import importlib.util
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "abi_header_layout_guard", ROOT / "tools" / "abi_header_layout_guard.py"
)
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)
compute = guard.compute_struct_layouts
diff = guard.diff_abi_layouts

DEMO = """typedef struct Demo {
    uint32_t stype;
    uint64_t handle;
    uint32_t count;
    uint16_t tag;
    char pad[3];
} Demo;"""


def extend_demo(declaration):
    return DEMO.replace("} Demo;", declaration + " } Demo;")


def layout_of(body):
    return compute("struct S { " + body + " };")["structs"]["S"]


class LayoutTests(unittest.TestCase):
    def test_demo_offsets_and_tail_padding(self):
        manifest = compute(DEMO)
        self.assertEqual(manifest["tag_aliases"], {})
        self.assertEqual(list(manifest["structs"]), ["Demo"])
        layout = manifest["structs"]["Demo"]
        self.assertEqual((layout["size"], layout["align"]), (32, 8))
        self.assertTrue(layout["has_extensible_prefix"])
        self.assertEqual(layout["fields"], [
            dict(name="stype", type="uint32", offset=0, size=4, count=1, align=4),
            dict(name="handle", type="uint64", offset=8, size=8, count=1, align=8),
            dict(name="count", type="uint32", offset=16, size=4, count=1, align=4),
            dict(name="tag", type="ushort", offset=20, size=2, count=1, align=2),
            dict(name="pad", type="char", offset=22, size=3, count=3, align=1),
        ])

    def test_primitive_names_and_layout_table(self):
        cases = [
            ("char", 1, ["char"]),
            ("schar", 1, ["signed char", "int8_t"]),
            ("uchar", 1, ["unsigned char", "uint8_t"]),
            ("bool", 1, ["bool"]),
            ("short", 2, ["short", "short int", "int16_t"]),
            ("ushort", 2, ["unsigned short", "uint16_t"]),
            ("int32", 4, ["int", "int32_t"]),
            ("uint32", 4, ["unsigned int", "uint32_t"]),
            ("long", 4, ["long", "long int"]),
            ("ulong", 4, ["unsigned long"]),
            ("float", 4, ["float"]),
            ("int64", 8, ["int64_t", "long long"]),
            ("uint64", 8, ["unsigned long long", "uint64_t", "size_t"]),
            ("double", 8, ["double"]),
        ]
        for key, width, names in cases:
            self.assertEqual(guard.PRIMITIVE_LAYOUT[key], (width, width))
            for name in names:
                with self.subTest(name=name):
                    self.assertEqual(guard.TYPE_CANON[name], key)
                    field = layout_of(f"{name} value;")["fields"][0]
                    self.assertEqual((field["type"], field["size"], field["align"]),
                                     (key, width, width))
        self.assertEqual(guard.PRIMITIVE_LAYOUT["ptr"], (8, 8))

    def test_llp64_and_pointer_alignment(self):
        layout = layout_of("long id; uint64_t *ptr; long int n; size_t length;")
        self.assertEqual((layout["size"], layout["align"]), (32, 8))
        self.assertEqual(
            [(f["type"], f["offset"], f["size"], f["align"]) for f in layout["fields"]],
            [("long", 0, 4, 4), ("ptr<uint64>", 8, 8, 8),
             ("long", 16, 4, 4), ("uint64", 24, 8, 8)],
        )

    def test_pointer_targets_qualifiers_and_arrays(self):
        layout = layout_of("""
            const char* label; void *data; char * plain; const void* context;
            uint32_t const *p; const unsigned int*q; int *slots[ 3 ];
        """)
        fields = layout["fields"]
        self.assertEqual([f["type"] for f in fields], [
            "ptr<const,char>", "ptr<void>", "ptr<char>", "ptr<const,void>",
            "ptr<const,uint32>", "ptr<const,uint32>", "ptr<int32>",
        ])
        self.assertEqual([(f["size"], f["align"]) for f in fields[:-1]], [(8, 8)] * 6)
        self.assertEqual(fields[-1], dict(name="slots", type="ptr<int32>", offset=48,
                                          count=3, size=24, align=8))
        self.assertEqual(layout["size"], 72)

    def test_nested_values_use_padded_stride_and_canonical_alias(self):
        manifest = compute("""
            typedef struct ZTag { int n; char c; } Inner;
            struct Outer { char c; Inner inner; struct ZTag more[2]; short end; };
            typedef struct ATag { struct Outer outer; } A;
        """)
        self.assertEqual(list(manifest["structs"]), ["A", "Inner", "Outer"])
        self.assertEqual(list(manifest["tag_aliases"].items()), [("ATag", "A"), ("ZTag", "Inner")])
        inner = manifest["structs"]["Inner"]
        self.assertEqual((inner["size"], inner["align"]), (8, 4))
        outer = manifest["structs"]["Outer"]
        self.assertEqual((outer["size"], outer["align"]), (32, 4))
        self.assertEqual(
            [(f["type"], f["offset"], f["size"]) for f in outer["fields"]],
            [("char", 0, 1), ("struct:Inner", 4, 8), ("struct:Inner", 12, 16),
             ("short", 28, 2)],
        )
        self.assertEqual(manifest["structs"]["A"]["fields"][0]["type"], "struct:Outer")

    def test_comments_whitespace_and_anonymous_typedef(self):
        result = compute("""
            // struct Fake { bad field; };
            typedef /* gap */ struct {
                unsigned/**/int size; // } union
                /* #if 0
                   struct Hidden { int x:4; }; */
                ; long
                long ticks;;
            } Record;
        """)
        self.assertEqual(result, compute("struct Record { uint32_t size; int64_t ticks; };"))

    def test_error_line_after_multiline_comment(self):
        header = "/* a long comment\n   with more lines */\n\nstruct Broken { int x:1; };"
        with self.assertRaisesRegex(ValueError, "line 4:"):
            compute(header)

    def test_explicit_tag_and_typedef_with_same_spelling(self):
        manifest = compute("""
            typedef struct Node { char x; } Byte;
            typedef struct { double value; } Node;
            struct Pair { struct Node first; Node second; };
        """)
        pair = manifest["structs"]["Pair"]
        self.assertEqual([(f["type"], f["offset"], f["size"]) for f in pair["fields"]],
                         [("struct:Byte", 0, 1), ("struct:Node", 8, 8)])
        self.assertEqual(pair["size"], 16)

    def test_prefix_depends_only_on_first_field_name_and_byte_size(self):
        for name in ("stype", "size", "struct_size", "_version"):
            with self.subTest(name=name):
                self.assertTrue(layout_of(f"int {name};")["has_extensible_prefix"])
                self.assertTrue(layout_of(f"size_t {name};")["has_extensible_prefix"])
        for body in ("char size;", "short stype;", "int n; int size;", "int version;"):
            with self.subTest(body=body):
                self.assertFalse(layout_of(body)["has_extensible_prefix"])

    def test_reject_unsupported_declarations(self):
        for body in (
            "int x:3;", "#pragma pack(1)\nint x;", "#if X\nint x;\n#endif",
            "union Value v;", "union { int x; float y; } data;",
            "struct { int x; } point;", "void (*cb)(int);", "void ( * cb)(int);",
            "MysteryType m;", "MysteryType *m;", "struct S self;", "void value;",
            "", "/* no fields */", "int x, y;", "int x; int x;", "int x",
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                layout_of(body)

    def test_reject_bad_array_bounds(self):
        for bound in ("[0]", "[-1]", "[N]", "[1+1]", "[2][3]", "[]", "[4u]", "[0x10]"):
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                layout_of(f"int arr{bound};")

    def test_reject_incomplete_or_conflicting_definitions(self):
        for header in (
            "struct S { int x;", "struct S int x; };", "struct S { int x; }; }",
            "typedef struct { int x; };", "struct S { int x; }",
            "struct F; struct S { struct F f; }; struct F { int n; };",
            "struct S { int x; }; struct S { long x; };",
            "typedef struct T { int x; } A; typedef struct T { int x; } B;",
            "#pragma pack(push, 1)\nstruct S { int x; };\n#pragma pack(pop)",
            "/* unterminated",
        ):
            with self.subTest(header=header), self.assertRaises(ValueError):
                compute(header)

    def test_real_layerb_stats_header(self):
        header = ROOT / "include" / "cuda_a770" / "a770_layerb_l0.h"
        result = compute(header.read_text(encoding="utf-8"))
        self.assertEqual(result["tag_aliases"]["a770_lb_stats_s"], "a770_lb_stats_t")
        layout = result["structs"]["a770_lb_stats_t"]
        self.assertEqual((layout["size"], layout["align"]), (40, 8))
        self.assertFalse(layout["has_extensible_prefix"])
        self.assertEqual([(f["name"], f["offset"], f["type"]) for f in layout["fields"]], [
            ("launches_immediate", 0, "uint64"),
            ("launches_queue_ring", 8, "uint64"),
            ("errors_total", 16, "uint64"),
            ("kernels_created", 24, "uint64"),
            ("kernels_destroyed", 32, "uint64"),
        ])


class CompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.base = compute(DEMO)

    def test_equal_and_equivalent_spelling(self):
        expected = dict(ok=True, added_structs=[], removed_structs=[], struct_errors={})
        self.assertEqual(diff(self.base, self.base), expected)
        equivalent = compute(DEMO.replace("uint32_t", "unsigned int"))
        self.assertEqual(diff(self.base, equivalent), expected)

    def test_append_within_old_tail_padding(self):
        candidate = compute(extend_demo("uint32_t extra;"))
        layout = candidate["structs"]["Demo"]
        self.assertEqual(layout["fields"][-1]["offset"], 28)
        self.assertEqual(layout["size"], 32)
        self.assertTrue(diff(self.base, candidate)["ok"])

    def test_append_beyond_old_size(self):
        candidate = compute(extend_demo("uint64_t extra;"))
        layout = candidate["structs"]["Demo"]
        self.assertEqual(layout["fields"][-1]["offset"], 32)
        self.assertEqual(layout["size"], 40)
        self.assertTrue(diff(self.base, candidate)["ok"])

    def test_prefix_edits_and_insertion_report_old_names_once(self):
        modified = compute(DEMO.replace("uint32_t stype", "int version"))
        self.assertEqual(diff(self.base, modified)["struct_errors"],
                         {"Demo": ["field_layout_changed:stype"]})
        inserted = compute(DEMO.replace("uint64_t handle;", "int between; uint64_t handle;"))
        result = diff(self.base, inserted)
        self.assertFalse(result["ok"])
        self.assertEqual(result["struct_errors"]["Demo"], [
            "field_layout_changed:count", "field_layout_changed:handle",
            "field_layout_changed:pad", "field_layout_changed:tag",
        ])

    def test_same_width_type_changes_are_breaking(self):
        for before, after in (("int", "long"), ("int*", "char*"), ("char*", "const char*")):
            with self.subTest(before=before, after=after):
                base = compute(f"struct S {{ {before} item; }};")
                candidate = compute(f"struct S {{ {after} item; }};")
                self.assertEqual(diff(base, candidate)["struct_errors"],
                                 {"S": ["field_layout_changed:item"]})

    def test_non_extensible_growth_even_when_padding_absorbs_it(self):
        base = compute("struct S { int x; char y; };")
        candidate = compute("struct S { int x; char y; char z; };")
        result = diff(base, candidate)
        self.assertFalse(result["ok"])
        self.assertEqual(result["struct_errors"], {"S": ["tail_growth_on_non_extensible_struct"]})

    def test_alignment_increase_on_extensible_tail(self):
        base = compute("struct S { int size; };")
        candidate = compute("struct S { int size; double x; };")
        result = diff(base, candidate)
        self.assertFalse(result["ok"])
        self.assertEqual(result["struct_errors"], {"S": ["alignment_increased:4->8"]})

    def test_remove_each_missing_field_and_report_shrink(self):
        result = diff(self.base, compute("struct Demo { uint32_t stype; uint64_t handle; };"))
        self.assertFalse(result["ok"])
        self.assertEqual(result["struct_errors"]["Demo"], [
            "field_removed:count", "field_removed:pad", "field_removed:tag", "size_shrunk:32->16",
        ])

    def test_same_count_reports_offset_and_all_size_errors(self):
        changed = deepcopy(self.base)
        layout = changed["structs"]["Demo"]
        layout["size"] = 24
        layout["fields"][1]["offset"] = 4
        self.assertEqual(diff(self.base, changed)["struct_errors"]["Demo"], [
            "field_layout_changed:handle", "size_changed_without_new_fields:32->24",
            "size_shrunk:32->24",
        ])
        layout["size"] = 40
        self.assertEqual(diff(self.base, changed)["struct_errors"]["Demo"], [
            "field_layout_changed:handle", "size_changed_without_new_fields:32->40",
        ])

    def test_sorted_additions_and_removals(self):
        more = compute(DEMO + "struct Z { char z; }; struct A { int a; };")
        self.assertEqual(diff(self.base, more),
                         dict(ok=True, added_structs=["A", "Z"], removed_structs=[], struct_errors={}))
        self.assertEqual(diff(more, self.base),
                         dict(ok=False, added_structs=[], removed_structs=["A", "Z"], struct_errors={}))

    def test_invalid_manifests_on_either_side(self):
        for bad in (None, [], {}, {"structs": []}, {"structs": {"Demo": {}}}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    diff(bad, self.base)
                with self.assertRaises(ValueError):
                    diff(self.base, bad)


class BoundaryTests(unittest.TestCase):
    def test_five_hand_calculated_field_orders(self):
        # Each triple gives the field offset, total byte size and alignment.
        cases = [
            ("char a; uint64_t b; char c; uint32_t d;",
             [(0, 1, 1), (8, 8, 8), (16, 1, 1), (20, 4, 4)], 24, 8),
            ("double a; char b; uint32_t c;",
             [(0, 8, 8), (8, 1, 1), (12, 4, 4)], 16, 8),
            ("uint16_t a; char b; double c; uint16_t d;",
             [(0, 2, 2), (2, 1, 1), (8, 8, 8), (16, 2, 2)], 24, 8),
            ("char a[3]; uint16_t b; uint32_t c; char d;",
             [(0, 3, 1), (4, 2, 2), (8, 4, 4), (12, 1, 1)], 16, 4),
            ("short a; char b; char c[2]; uint16_t d[3];",
             [(0, 2, 2), (2, 1, 1), (3, 2, 1), (6, 6, 2)], 12, 2),
        ]
        for body, expected, size, align in cases:
            with self.subTest(body=body):
                layout = layout_of(body)
                self.assertEqual(
                    [(f["offset"], f["size"], f["align"]) for f in layout["fields"]],
                    expected,
                )
                self.assertEqual((layout["size"], layout["align"]), (size, align))

    def test_fake_fields_and_semicolons_in_comments(self):
        layout = layout_of("""
            char first; /* uint64_t fake; */
            unsigned /* ; } ; */ int value; // int fake; ; ;
            /* ; int more;
               uint64_t fake; */ char last;
        """)
        self.assertEqual(layout, layout_of("char first; unsigned int value; char last;"))
        self.assertEqual([f["offset"] for f in layout["fields"]], [0, 4, 8])
        self.assertEqual((layout["size"], layout["align"]), (12, 4))

    def test_crlf_and_extra_whitespace_preserve_manifest(self):
        compact = "typedef struct T { unsigned int size; const char *p; short n[3]; } Data;"
        spaced = (
            "typedef  \r\n struct\tT \r\n{\r\n  unsigned  \r\n int   size ;\r\n\r\n"
            "  const\tchar  \r\n *  p ; // end\r\n\r\n"
            "  short   n  [ \r\n 3 ]  ;\r\n}\r\n  Data  ;\r\n"
        )
        self.assertEqual(compute(spaced), compute(compact))

    def test_alias_and_distinct_llp64_categories_in_one_prefix(self):
        base = compute("struct S { uint32_t size; int value; };")
        alias = compute("struct S { unsigned int size; int32_t value; };")
        changed = compute("struct S { unsigned int size; long value; };")
        for manifest, expected_type in ((base, "int32"), (alias, "int32"), (changed, "long")):
            fields = manifest["structs"]["S"]["fields"]
            self.assertEqual(fields[0]["type"], "uint32")
            self.assertEqual(fields[1]["type"], expected_type)
            self.assertEqual((fields[1]["offset"], fields[1]["size"]), (4, 4))
        self.assertTrue(diff(base, alias)["ok"])
        self.assertEqual(diff(base, changed)["struct_errors"],
                         {"S": ["field_layout_changed:value"]})

    def test_simultaneous_breaks_report_each_old_field_once(self):
        base = compute("struct S { uint32_t id; char legacy[16]; int retired; };")
        candidate = compute("struct S { char flag; double value; };")
        report = diff(base, candidate)
        self.assertFalse(report["ok"])
        self.assertEqual(report["struct_errors"], {"S": [
            "alignment_increased:4->8",
            "field_layout_changed:id",
            "field_layout_changed:legacy",
            "field_removed:retired",
            "size_shrunk:24->16",
        ]})

    def test_large_struct_keeps_order_and_reports_all_type_changes(self):
        body = "".join(f"char flag{i}; uint64_t value{i};" for i in range(512))
        header = "struct Wide {" + body + "};"
        base = compute(header)
        layout = base["structs"]["Wide"]
        self.assertEqual((layout["size"], layout["align"]), (8192, 8))
        self.assertEqual(len(layout["fields"]), 1024)
        self.assertEqual([f["offset"] for f in layout["fields"]], list(range(0, 8192, 8)))
        changed = compute(header.replace("uint64_t", "double"))
        self.assertEqual(diff(base, changed)["struct_errors"]["Wide"],
                         sorted(f"field_layout_changed:value{i}" for i in range(512)))

    def test_bom_cannot_hide_packing_directive(self):
        self.assertEqual(compute("\ufeff" + DEMO), compute(DEMO))
        with self.assertRaisesRegex(ValueError, "packing"):
            compute("\ufeff#pragma pack(push, 1)\r\nstruct S { char c; double d; };")

    def test_continued_line_comment_hides_entire_logical_line(self):
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=newline):
                body = newline.join(["char a; // int fake; \\", "uint64_t hidden;", "char b;"])
                self.assertEqual(layout_of(body), layout_of("char a; char b;"))
                header = "// continued \\" + newline + "comment" + newline + "struct S { int x:1; };"
                with self.assertRaisesRegex(ValueError, "line 3:"):
                    compute(header)

    def test_explicit_struct_alignment_cannot_disappear_from_manifest(self):
        for header in (
            "typedef struct __declspec(align(16)) S { int x; } S;",
            "struct alignas(16) S { int x; };",
            "__declspec(align(16)) struct S { int x; };",
            "_Alignas(16) struct S { int x; };",
        ):
            with self.subTest(header=header), self.assertRaises(ValueError):
                compute(header)

    def test_unrelated_alignment_and_quoted_directives_leave_layout_unchanged(self):
        other = """
            static __declspec(align(16)) int buffer[4];
            const char *example = "struct alignas(16) S { char x; };";
            /* #pragma pack(1) */
        """
        self.assertEqual(compute(other + DEMO), compute(DEMO))

    def test_type_keywords_cannot_substitute_for_missing_field_names(self):
        for body in ("long long;", "short int;", "int const;", "char *const;"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                layout_of(body)

    def test_reserved_struct_tags_and_aliases_are_invalid(self):
        for header in ("struct long { int n; };", "typedef struct { int n; } short;"):
            with self.subTest(header=header), self.assertRaises(ValueError):
                compute(header)


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.header = self.folder / "demo.h"
        self.header.write_text(DEMO, encoding="utf-8")
        self.base = self.folder / "base.json"

    def run_cli(self, expected, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = guard.main([str(arg) for arg in args])
        self.assertEqual(status, expected)
        if expected == 3:
            self.assertEqual(out.getvalue(), "")
            self.assertEqual(len(err.getvalue().splitlines()), 1)
            return err.getvalue()
        self.assertEqual(err.getvalue(), "")
        return out.getvalue()

    def test_emit_and_compare_multiple_headers_in_order(self):
        other = self.folder / "other.h"
        other.write_text("typedef struct T { Demo d; } Wrapper;", encoding="utf-8")
        out = self.run_cli(0, "--emit", self.header, self.header, other)
        result = json.loads(out)
        self.assertEqual(result["tag_aliases"], {"T": "Wrapper"})
        self.assertEqual(result["structs"]["Wrapper"]["size"], 32)
        self.assertEqual(out, json.dumps(result, indent=2, sort_keys=True) + "\n")
        self.base.write_text(out, encoding="utf-8")
        compared = self.run_cli(0, "--baseline", self.base, "--candidate", self.header, other)
        self.assertTrue(json.loads(compared)["ok"])
        other.write_text("struct Demo { int x; };", encoding="utf-8")
        self.assertIn("conflicting", self.run_cli(3, "--emit", self.header, other))

    def test_atomic_emit_and_header_or_json_candidate(self):
        self.base.write_text("old", encoding="utf-8")
        self.assertEqual(self.run_cli(0, "--emit", self.header, "--out", self.base), "")
        self.assertEqual(json.loads(self.base.read_text(encoding="utf-8")), compute(DEMO))
        args = ("--baseline", self.base, "--candidate")
        self.assertTrue(json.loads(self.run_cli(0, *args, self.base))["ok"])
        self.header.write_text(DEMO.replace("stype", "version"), encoding="utf-8")
        report = json.loads(self.run_cli(2, *args, self.header))
        self.assertEqual(report["struct_errors"], {"Demo": ["field_layout_changed:stype"]})
        candidate = self.folder / "changed.json"
        self.run_cli(0, "--emit", self.header, "--out", candidate)
        self.assertEqual(json.loads(self.run_cli(2, *args, candidate)), report)

    def test_failed_replace_preserves_destination_and_cleans_up(self):
        self.base.write_text("prior contents", encoding="utf-8")
        with patch.object(guard.os, "replace", side_effect=PermissionError("write denied")):
            error = self.run_cli(3, "--emit", self.header, "--out", self.base)
        self.assertIn("PermissionError", error)
        self.assertEqual(self.base.read_text(encoding="utf-8"), "prior contents")
        self.assertEqual(set(self.folder.iterdir()), {self.base, self.header})

    def test_input_errors_are_short_and_do_not_echo_source(self):
        error = self.run_cli(3, "--emit", self.folder / "missing.h")
        self.assertIn("FileNotFoundError", error)
        self.base.write_text("{broken", encoding="utf-8")
        error = self.run_cli(3, "--baseline", self.base, "--candidate", self.header)
        self.assertIn("invalid JSON", error)
        self.assertIn("line 1", error)
        self.header.write_text("struct S {\n  Unsupported sample_field;\n};", encoding="utf-8")
        error = self.run_cli(3, "--emit", self.header)
        self.assertIn("ValueError", error)
        self.assertIn("demo.h", error)
        self.assertTrue("sample_field" not in error)
        self.assertLess(len(error), 260)


if __name__ == "__main__":
    unittest.main()
