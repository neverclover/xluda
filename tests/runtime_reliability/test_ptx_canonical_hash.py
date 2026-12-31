"""Offline tests for canonical PTX hashes and entry parameter layouts."""

import hashlib
import importlib.util
from pathlib import Path
import sys
from time import perf_counter
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/ptx_canonical_hash.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_ptx_canonical_hash", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class CanonicalHashTests(unittest.TestCase):
    def test_hash_ignores_debug_noise_but_tracks_instructions(self):
        a = """// compiled yesterday
.version 8.0
.file 1 "a.ptx"
.entry run() {
    .loc 1 12 4
    mov.u32 %r1, 1; // initial value
    ret;
}
"""
        b = """/* built
today */
  .version 8.0
  .file 1 "b.ptx"
  .entry run() {
.loc 1 99 7 // other source
mov.u32   %r1, 1;
ret;
}"""
        expected = ".version 8.0\n.entry run() {\nmov.u32 %r1, 1;\nret;\n}\n"
        self.assertEqual(mod.normalize_ptx_for_hash(a), expected)
        self.assertEqual(mod.normalize_ptx_for_hash(b), expected)
        digest = mod.ptx_module_hash(a)
        self.assertEqual(digest, hashlib.sha256(expected.encode("utf-8")).hexdigest())
        self.assertEqual(digest, mod.ptx_module_hash(b))
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertNotEqual(digest, mod.ptx_module_hash(b.replace("%r1, 1;", "%r1, 2;")))

    def test_strings_are_opaque_even_with_escaped_quotes(self):
        literal = '.string "a; b // not comment /* keep"'
        self.assertEqual(mod.strip_ptx_comments(literal + "// gone"), literal)
        text = '  .string \t "a   b";   ' + literal + ";  // tail"
        self.assertEqual(mod.normalize_ptx_for_hash(text), '.string "a   b"; ' + literal + ";\n")
        self.assertNotEqual(mod.ptx_module_hash(text), mod.ptx_module_hash(text.replace("a   b", "a b")))
        escaped = r'.string "url: http://example.com/* \" // */ \\"'
        self.assertEqual(mod.strip_ptx_comments(escaped + "/*gone*/"), escaped)
        self.assertEqual(mod.normalize_ptx_for_hash(escaped), escaped + "\n")

    def test_block_comments_preserve_line_numbers_and_token_boundaries(self):
        text = "a/* first\nsecond\nthird */b // tail\nc/* open\nlast"
        stripped = mod.strip_ptx_comments(text)
        self.assertEqual(stripped, "a\n\nb \nc\n")
        self.assertEqual(stripped.count("\n"), text.count("\n"))
        self.assertEqual(mod.strip_ptx_comments("mov.u32/*gap*/%r1, 1;"), "mov.u32 %r1, 1;")
        self.assertEqual(mod.strip_ptx_comments("/*never closed"), "")
        self.assertEqual(mod.normalize_ptx_for_hash(" \n/*comment*/\n // ok\n"), "")

    def test_inline_comments_next_to_punctuation_do_not_change_the_hash(self):
        original = ".entry k() { mov.u32 %r1, 1; ret; }"
        annotated = ".entry/*name*/k(/*empty*/) { mov.u32 %r1/*dst*/, 1/*src*/; ret; }"
        self.assertEqual(mod.normalize_ptx_for_hash(annotated), original + "\n")
        self.assertEqual(mod.ptx_module_hash(original), mod.ptx_module_hash(annotated))

    def test_debug_switch_preserves_sections_and_similar_directives(self):
        debug = '.file 1 "a   b.ptx"\n.loc 1 8 5\n'
        keep = ".section .debug_info {\n.b8 1, 2\n}\n.local .u32 x;\n"
        text = '\t.file  1 "a   b.ptx"\r\n  .loc\t1  8 5 // debug\r\n' + keep
        self.assertEqual(mod.normalize_ptx_for_hash(text), keep)
        self.assertEqual(mod.normalize_ptx_for_hash(text, strip_file_directives=False), debug + keep)
        self.assertNotEqual(mod.ptx_module_hash(text), mod.ptx_module_hash(text.replace("1, 2", "2, 1")))

    def test_empty_module(self):
        empty_hash = hashlib.sha256(b"").hexdigest()
        self.assertEqual(mod.normalize_ptx_for_hash(""), "")
        self.assertEqual(mod.ptx_module_hash(""), empty_hash)
        result = mod.extract_ptx_entries("")
        self.assertEqual(result["entries"], [])
        self.assertIsNone(result["version"])
        self.assertEqual(result["targets"], [])
        self.assertEqual(result["module_hash"], empty_hash)


class ParameterTests(unittest.TestCase):
    def test_scalar_and_anonymous_parameters(self):
        p = mod.parse_param_decl(".param .u64 p")
        self.assertEqual(p["name"], "p")
        self.assertEqual(p["type"], ".u64")
        self.assertEqual(p["size_bytes"], 8)
        self.assertFalse(p["is_ptr"])
        self.assertTrue(p["had_param_keyword"])
        alpha = mod.parse_param_decl(".param .f32 alpha")
        self.assertEqual(alpha["name"], "alpha")
        self.assertEqual(alpha["size_bytes"], 4)
        self.assertIsNone(alpha["align"])
        self.assertIsNone(alpha["array_len"])
        anon = mod.parse_param_decl(".param .u32")
        self.assertIsNone(anon["name"])
        self.assertEqual(anon["size_bytes"], 4)
        self.assertFalse(mod.parse_param_decl(".u32 n")["had_param_keyword"])

    def test_pointer_width_and_kind(self):
        ptr = mod.parse_param_decl(".param .ptr .u64 ptr")
        self.assertEqual(ptr["size_bytes"], 8)
        self.assertTrue(ptr["is_ptr"])
        self.assertEqual(ptr["pointee_type"], ".u64")
        self.assertFalse(ptr["ptr_default_width"])
        self.assertEqual(mod.parse_param_decl(".ptr .u32 q")["size_bytes"], 4)
        default = mod.parse_param_decl(".param .ptr p")
        self.assertTrue(default["ptr_default_width"])
        self.assertIsNone(default["pointee_type"])
        self.assertEqual(default["size_bytes"], 8)
        trailing = mod.parse_param_decl(".param .u64 .ptr")
        self.assertTrue(trailing["is_ptr"])
        self.assertIsNone(trailing["name"])
        self.assertEqual(trailing["size_bytes"], 8)

    def test_aligned_array_and_element_widths(self):
        buf = mod.parse_param_decl(".param .align 16 .b8 buf[64]")
        self.assertEqual(buf["name"], "buf")
        self.assertEqual(buf["size_bytes"], 64)
        self.assertEqual(buf["array_len"], 64)
        self.assertEqual(buf["align"], 16)
        for width, types in [
            (1, ".b8 .u8 .s8"),
            (2, ".b16 .u16 .s16 .f16 .bf16"),
            (4, ".b32 .u32 .s32 .f32"),
            (8, ".b64 .u64 .s64 .f64"),
        ]:
            for scalar in types.split():
                with self.subTest(scalar=scalar):
                    array = mod.parse_param_decl(f".param {scalar} x [ 3 ]")
                    self.assertEqual(array["elem_size"], width)
                    self.assertEqual(array["size_bytes"], width * 3)

    def test_invalid_declarations_fail_explicitly(self):
        for decl in (".foo x", ".param .foo x", ".param .ptr .foo p"):
            with self.subTest(decl=decl), self.assertRaisesRegex(ValueError, r"unknown param type .*\.foo"):
                mod.parse_param_decl(decl)
        for length in ("0", "-1", "3.5", "", "N"):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "array length"):
                mod.parse_param_decl(f".param .b8 buf[{length}]")
        for decl in ("", ".param", ".align 0 .u32 p", ".u32 .u64 x", ".param .u32 .align"):
            with self.subTest(decl=decl), self.assertRaises(ValueError):
                mod.parse_param_decl(decl)


class EntryTests(unittest.TestCase):
    def test_multiline_signatures_and_launch_dimensions(self):
        text = """.version 8.1
.target sm_86
.address_size 64
.visible .entry k1(
    .param .u64 p,
    .param .align 16 .b8 buf[64],
    .param .f32 alpha,
    .param .u32 n
)
.maxntid 128, 2
{
    ret;
}

.entry k2(.param .ptr .u64 ptr, .param .b16 data[3])
.reqntid 64
{ ret; }
"""
        result = mod.extract_ptx_entries(text)
        self.assertEqual(result["version"], "8.1")
        self.assertEqual(result["targets"], ["sm_86"])
        self.assertEqual(result["module_hash"], mod.ptx_module_hash(text))
        self.assertEqual([e["name"] for e in result["entries"]], ["k1", "k2"])
        first, second = result["entries"]
        self.assertEqual(first["line"], 4)
        self.assertEqual(second["line"], 15)
        self.assertTrue(first["body_found"])
        self.assertTrue(second["body_found"])
        self.assertEqual([p["name"] for p in first["params"]], ["p", "buf", "alpha", "n"])
        self.assertEqual(first["param_abi"], [
            [8, 8, ".u64"], [64, 16, ".b8"], [4, 4, ".f32"], [4, 4, ".u32"],
        ])
        self.assertEqual(second["param_abi"], [[8, 8, ".ptr"], [6, 2, ".b16"]])
        self.assertEqual(first["maxntid"], [128, 2, 1])
        self.assertIsNone(first["reqntid"])
        self.assertEqual(second["reqntid"], [64, 1, 1])
        self.assertIsNone(second["maxntid"])

    def test_nested_bodies_comments_and_quoted_directives(self):
        text = """.target sm_90, texmode_independent
/* .entry fake() {
   still commented */
.string ".entry quoted() { .target sm_75"
.entry outer() .maxntid 256 {
    { { mov.u32 %r1, 1; } } // {
    .pragma "} .entry fake() {";
    /* { */ ret;
}
.func helper() { { ret; } }
.entry next$1(/* ) } */ .param .bf16 x) .reqntid 3, 4, 5 { ret; }
"""
        result = mod.extract_ptx_entries(text)
        self.assertEqual(result["targets"], ["sm_90", "texmode_independent"])
        entries = result["entries"]
        self.assertEqual([e["name"] for e in entries], ["outer", "next$1"])
        self.assertEqual([e["line"] for e in entries], [5, 11])
        self.assertEqual(entries[0]["params"], [])
        self.assertEqual(entries[0]["maxntid"], [256, 1, 1])
        self.assertEqual(entries[1]["reqntid"], [3, 4, 5])
        self.assertEqual(entries[1]["param_abi"], [[2, 2, ".bf16"]])

    def test_declarations_cannot_borrow_a_following_body_or_attributes(self):
        text = """.entry proto(.param .u32);
.entry before_func()
.func helper() { ret; }
.entry before_entry()
.visible .entry real() .maxntid 128, 1, 1 { ret; } .entry last()"""
        entries = mod.extract_ptx_entries(text)["entries"]
        self.assertEqual([e["body_found"] for e in entries], [False, False, False, True, False])
        self.assertEqual(entries[0]["param_abi"], [[4, 4, ".u32"]])
        self.assertIsNone(entries[2]["maxntid"])
        self.assertEqual(entries[3]["maxntid"], [128, 1, 1])
        self.assertEqual(entries[4]["line"], 5)

    def test_mixed_line_endings_and_pointer_qualifiers(self):
        text = (
            '.file 1 "kernel.ptx"\r\n/* comment\r*/ .entry copy(\n'
            ".param .u64 .ptr .global .align 16 dest,\r\n"
            ".param .b16 data[/* count */ 3]) .maxntid 32, 2 .reqntid 16, 1, 1 {}"
        )
        entry, = mod.extract_ptx_entries(text)["entries"]
        self.assertEqual(entry["line"], 3)
        self.assertEqual(entry["param_abi"], [[8, 16, ".ptr"], [6, 2, ".b16"]])
        self.assertEqual(entry["maxntid"], [32, 2, 1])
        self.assertEqual(entry["reqntid"], [16, 1, 1])

    def test_malformed_headers_and_non_text(self):
        for text in (
            ".version abc", ".target", ".entry () {}", ".entry broken(.param .u64 p",
            ".entry invalid(.foo x) {}", ".entry bad() .maxntid 1, 2, 3, 4 {}",
            ".entry bad() .reqntid x {}", ".entry unclosed() {", '.string "open',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                mod.extract_ptx_entries(text)
        with self.assertRaisesRegex(TypeError, "text must be str"):
            mod.ptx_module_hash(b"")
        with self.assertRaisesRegex(TypeError, "param_text must be str"):
            mod.parse_param_decl(None)


class BoundaryAndStressTests(unittest.TestCase):
    def test_alignment_before_type_after_type_and_after_array(self):
        for decl in (
            ".param .align 16 .b16 buf[12]",
            ".param .b16 .align 16 buf [ 12 ]",
            ".param .b16 buf[12] .align 16",
        ):
            with self.subTest(decl=decl):
                param = mod.parse_param_decl(decl)
                self.assertEqual(param["name"], "buf")
                self.assertEqual(param["array_len"], 12)
                self.assertEqual(param["size_bytes"], 24)
                self.assertEqual(param["align"], 16)
                entry, = mod.extract_ptx_entries(f".entry k({decl}) {{}}")["entries"]
                self.assertEqual(entry["param_abi"], [[24, 16, ".b16"]])
        self.assertEqual(mod.parse_param_decl(".param .b16 buf .align 16")["align"], 16)
        for invalid in (".b16 buf[0] .align 16", ".b16 buf[12] .align 0",
                        ".align 8 .b16 buf[12] .align 16", ".b16 buf[ .align 16 12 ]"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                mod.parse_param_decl(invalid)

    def test_crlf_and_missing_final_newline(self):
        source = (
            '.version 8.1\n.target sm_86\n.file 1 "kernel.ptx"\n'
            "/* line one\nline two */\n.entry k() { // start\n  ret;\n}"
        )
        expected = ".version 8.1\n.target sm_86\n.entry k() {\nret;\n}\n"
        digest = hashlib.sha256(expected.encode("utf-8")).hexdigest()
        for newline in ("\n", "\r\n"):
            for ending in ("", newline):
                with self.subTest(newline=newline, ending=ending):
                    text = source.replace("\n", newline) + ending
                    self.assertEqual(mod.normalize_ptx_for_hash(text), expected)
                    self.assertEqual(mod.ptx_module_hash(text), digest)
                    entry, = mod.extract_ptx_entries(text)["entries"]
                    self.assertEqual(entry["line"], 6)

    def test_escaped_quotes_keep_comment_markers_inside_literals(self):
        first = r'.string "say \" // keep   this \" /* keep */ end";'
        second = r'.string "odd \\\" /* still inside */ // here";'
        third = r'.string "even \\";'
        text = first + "// remove\n" + second + "/*remove*/\n" + third + "// remove"
        expected = "\n".join((first, second, third))
        self.assertEqual(mod.strip_ptx_comments(text), expected)
        self.assertEqual(mod.normalize_ptx_for_hash(text), expected + "\n")

    def test_500_entries_under_two_seconds(self):
        names = [f"kernel_{i}" for i in range(500)]
        text = ".version 8.1\n.target sm_86\n" + "".join(
            f".visible .entry {name}(.param .u64 p, .param .u32 n)\n"
            ".maxntid 128, 2\n{ { mov.u32 %r1, 1; } ret; }\n"
            for name in names
        )
        start = perf_counter()
        entries = mod.extract_ptx_entries(text)["entries"]
        elapsed = perf_counter() - start
        self.assertLess(elapsed, 2.0)
        self.assertEqual(len(entries), 500)
        self.assertEqual([entry["name"] for entry in entries], names)
        self.assertEqual(entries[-1]["line"], 1500)
        self.assertEqual(entries[-1]["maxntid"], [128, 2, 1])
        self.assertEqual(entries[-1]["param_abi"], [[8, 8, ".u64"], [4, 4, ".u32"]])

    def test_entry_without_parameters(self):
        for source, has_body in ((".entry k()", False), (".entry k() { ret; }", True)):
            with self.subTest(source=source):
                entry, = mod.extract_ptx_entries(source)["entries"]
                self.assertEqual(entry["name"], "k")
                self.assertEqual(entry["params"], [])
                self.assertEqual(entry["param_abi"], [])
                self.assertEqual(entry["body_found"], has_body)


if __name__ == "__main__":
    unittest.main()
