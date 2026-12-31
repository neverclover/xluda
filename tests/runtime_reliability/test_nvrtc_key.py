"""Offline tests for NVRTC keys without importing the CUDA hook package."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_nvrtc_key.py"
spec = importlib.util.spec_from_file_location("_xluda_runtime_test_nvrtc_key", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class IncludeDirTests(unittest.TestCase):
    def test_case_quotes_and_dot_segments(self):
        windows = "C:\\Foo\\Bar\\"
        posix = "c:/foo/bar"
        self.assertEqual(mod.normalize_include_dir(windows), posix)
        self.assertEqual(
            mod.normalize_include_dir(windows, case_insensitive=True),
            mod.normalize_include_dir(posix, case_insensitive=True),
        )
        self.assertNotEqual(
            mod.normalize_include_dir(windows, case_insensitive=False),
            mod.normalize_include_dir(posix, case_insensitive=False),
        )
        self.assertEqual(
            mod.normalize_include_dir('  "c:/Foo/./tmp/../Bar/" ', case_insensitive=False),
            "C:/Foo/Bar",
        )
        self.assertEqual(mod.normalize_include_dir(" 'Inc Dir/./' "), "inc dir")
        self.assertEqual(mod.normalize_include_dir(r"\\Server\Share\Inc"), "//server/share/inc")

    def test_roots_and_drive_relative_paths(self):
        self.assertEqual(mod.normalize_include_dir("C:\\"), "c:/")
        self.assertEqual(mod.normalize_include_dir("c:/", case_insensitive=False), "C:/")
        self.assertEqual(mod.normalize_include_dir("C:/foo/.."), "c:/")
        self.assertEqual(mod.normalize_include_dir("C:"), "c:")
        self.assertEqual(mod.normalize_include_dir("/"), "/")

    def test_invalid_directory(self):
        for path in ("", "  \t", '""', "'  '", None, 12):
            with self.subTest(path=path), self.assertRaises(ValueError):
                mod.normalize_include_dir(path)


class OptionsTests(unittest.TestCase):
    def test_search_order_and_first_occurrence(self):
        ab = mod.normalize_options_for_key(["-IA", "-IB"])
        ba = mod.normalize_options_for_key(["-IB", "-IA"])
        self.assertNotEqual(ab, ba)
        self.assertEqual(ab, ["-Ia", "-Ib"])
        self.assertEqual(ba, ["-Ib", "-Ia"])
        self.assertEqual(mod.normalize_options_for_key(["-IA", "-IA"]), ["-Ia"])
        self.assertEqual(
            mod.normalize_options_for_key(iter(["-I", "B", "-IA", "-Ib/.", "-I", "C"])),
            ["-Ib", "-Ia", "-Ic"],
        )

    def test_macro_order_spelling_and_conflicts(self):
        ab = mod.normalize_options_for_key(["-DA=1", "-DB=2"])
        self.assertEqual(ab, ["-DA=1", "-DB=2"])
        self.assertEqual(ab, mod.normalize_options_for_key(["-DB=2", "-DA=1"]))
        self.assertEqual(ab, mod.normalize_options_for_key(["-D", "B=2", "-DA=1", "-DA=1"]))
        self.assertEqual(mod.normalize_options_for_key(["-D", "FOO=x=y"]), ["-DFOO=x=y"])
        with self.assertRaises(ValueError):
            mod.normalize_options_for_key(["-DA=1", "-DA=2"])
        with self.assertRaises(ValueError):
            mod.normalize_options_for_key(["-DA", "-D", "A="])

    def test_standard_and_architecture(self):
        self.assertEqual(
            mod.normalize_options_for_key(["-std=c++17", "--std=c++17"]),
            ["--std=c++17"],
        )
        with self.assertRaises(ValueError):
            mod.normalize_options_for_key(["--std=c++14", "-std=c++17"])
        expected = ["--gpu-architecture=sm_86"]
        for tokens in (
            ["-arch=sm_86"],
            ["-arch", "sm_86"],
            ["--gpu-architecture", "compute_86"],
            ["--gpu-architecture=sm_86", "-arch", "86"],
        ):
            with self.subTest(tokens=tokens):
                self.assertEqual(mod.normalize_options_for_key(tokens), expected)
        with self.assertRaises(ValueError):
            mod.normalize_options_for_key(["-arch=sm_86", "--gpu-architecture", "sm_90"])

    def test_flags_library_values_and_verbatim_tail(self):
        self.assertEqual(
            mod.normalize_options_for_key(
                ["-z", "-a", "-z"], order_sensitive_extra=["tok2", "tok1"]
            ),
            ["-a", "-z", "tok2", "tok1"],
        )
        self.assertEqual(
            mod.normalize_options_for_key(["-L", "Lib", "-l", "foo"]), ["-LLib", "-lfoo"]
        )
        self.assertEqual(
            mod.normalize_options_for_key([], order_sensitive_extra=iter(["x", "x", " y "])),
            ["x", "x", " y "],
        )

    def test_reject_bare_or_incomplete_options(self):
        for tokens in (
            ["kernel.cu"], ["-I"], ["-I", "-DVALUE"], ["-D"], ["-D=2"],
            ["-L"], ["-l"], ["-arch"], ["--gpu-architecture="], ["--std="],
        ):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                mod.normalize_options_for_key(tokens)
        with self.assertRaises(TypeError):
            mod.normalize_options_for_key("-IA")
        with self.assertRaises(TypeError):
            mod.normalize_options_for_key([1])


class SourceTests(unittest.TestCase):
    def test_comment_markers_in_literals(self):
        source = 'const char* s = "http://x/*keep*/"; // real comment'
        stripped = mod.strip_source_comments_for_key(source)
        self.assertIn('"http://x/*keep*/"', stripped)
        self.assertNotIn("// real comment", stripped)
        self.assertEqual(stripped, 'const char* s = "http://x/*keep*/"; ')
        chars = r"char c = '/'; char q = '\''; char b = '\\';"
        self.assertEqual(mod.strip_source_comments_for_key(chars + "// gone\n"), chars + "\n")
        escaped = r'const char* s = "a\" //  /* text */ b";'
        self.assertEqual(mod.strip_source_comments_for_key(escaped + "// gone"), escaped)
        self.assertEqual(mod.normalize_source_for_key(escaped), escaped)

    def test_newlines_and_comment_separators(self):
        source = "int a = 1; /* line1\nline2 */ int b = 2;"
        stripped = mod.strip_source_comments_for_key(source)
        self.assertEqual(stripped.count("\n"), source.count("\n"))
        self.assertEqual(stripped.splitlines(), ["int a = 1;  ", " int b = 2;"])
        self.assertEqual(mod.strip_source_comments_for_key("x// text\r\ny"), "x\r\ny")
        self.assertEqual(mod.strip_source_comments_for_key("foo/**/bar"), "foo bar")
        self.assertEqual(mod.normalize_source_for_key("foo/* x */bar"), "foo bar")
        self.assertEqual(
            mod.normalize_source_for_key("#define A /*one\ntwo*/ 1"), "#define A\n1"
        )

    def test_include_header_names_are_opaque(self):
        angle = "#include <dir//folder/*not a comment*/two  spaces.h>"
        quoted = '#include "dir//a  b.cuh"'
        source = angle + " // real\n" + quoted + "/* real */"
        self.assertEqual(mod.strip_source_comments_for_key(source), angle + " \n" + quoted + " ")
        self.assertEqual(mod.normalize_source_for_key(source), angle + "\n" + quoted)
        self.assertEqual(
            mod.normalize_source_for_key("  #  include /*here*/ <a//b.h>"),
            "# include <a//b.h>",
        )
        self.assertEqual(mod.normalize_source_for_key("if (i < n) // test"), "if (i < n)")

    def test_horizontal_space_blank_lines_and_literal_spaces(self):
        spaced = "int  x   =  1 ;\n\n\tint y = 2;"
        compact = "int x = 1;\nint y = 2;"
        normalized = mod.normalize_source_for_key(spaced)
        self.assertEqual(normalized, mod.normalize_source_for_key(compact))
        self.assertEqual(normalized, compact)
        self.assertIn("int x", normalized)
        self.assertNotIn("intx", normalized)
        self.assertEqual(
            mod.normalize_source_for_key('  auto\t s = "a   b" ; \n'), 'auto s = "a   b";'
        )
        self.assertEqual(mod.normalize_source_for_key(" \t\n// only\n/**/\n"), "")

    def test_cpp_raw_string_and_numeric_separator(self):
        literal = 'u8R"tag(" //  x\n\n  /*y*/ )tag"'
        self.assertEqual(mod.normalize_source_for_key(literal + " // gone"), literal)
        self.assertEqual(mod.strip_source_comments_for_key("1'024/* bytes */"), "1'024 ")

    def test_continued_comment_and_include(self):
        hidden = "int a; // continued \\\nint b;\nint c;"
        visible = "int a; // ends here\nint b;\nint c;"
        self.assertEqual(mod.strip_source_comments_for_key(hidden), "int a; \n\nint c;")
        self.assertEqual(mod.normalize_source_for_key(hidden), "int a;\nint c;")
        self.assertNotEqual(
            mod.build_nvrtc_cache_key(hidden, [])["key"],
            mod.build_nvrtc_cache_key(visible, [])["key"],
        )
        header = "#include \\\r\n  <inc//my  file.h>"
        self.assertEqual(mod.strip_source_comments_for_key(header + "// note"), header)
        self.assertEqual(
            mod.normalize_source_for_key(header), "#include \\\n<inc//my  file.h>"
        )

    def test_malformed_source(self):
        for source in ("/* missing", 'auto s = "unclosed', "#include <no_end"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                mod.strip_source_comments_for_key(source)
        with self.assertRaises(TypeError):
            mod.normalize_source_for_key(None)


class CacheKeyTests(unittest.TestCase):
    SOURCE = '#include "config.h"\nint x = X;'

    def test_source_and_option_sensitivity(self):
        base = mod.build_nvrtc_cache_key(self.SOURCE, ["-IA", "-IB", "-DX=1"])["key"]
        equivalent = mod.build_nvrtc_cache_key(
            '#include "config.h" // selected\n\n int/**/x  =\tX ;',
            ["-I", "A", "-I", "b/.", "-D", "X=1"],
        )
        self.assertEqual(base, equivalent["key"])
        swapped = mod.build_nvrtc_cache_key(self.SOURCE, ["-IB", "-IA", "-DX=1"])
        changed = mod.build_nvrtc_cache_key(self.SOURCE, ["-IA", "-IB", "-DX=2"])
        self.assertNotEqual(base, swapped["key"])
        self.assertNotEqual(base, changed["key"])
        self.assertNotEqual(
            mod.build_nvrtc_cache_key('auto s = "a   b";', [])["key"],
            mod.build_nvrtc_cache_key('auto s = "a b";', [])["key"],
        )

    def test_header_contents_invalidate_same_source(self):
        first = hashlib.sha256(b"#define X 1").hexdigest()
        second = hashlib.sha256(b"#define X 2").hexdigest()
        original = mod.build_nvrtc_cache_key(
            self.SOURCE, [], include_hashes={r"INC\Helper.cuh": first.upper(), "CONFIG.H": first}
        )
        equivalent = mod.build_nvrtc_cache_key(
            self.SOURCE, [], include_hashes={"config.h": first, "inc/helper.cuh": first}
        )
        changed = mod.build_nvrtc_cache_key(
            self.SOURCE, [], include_hashes={"config.h": first, "inc/helper.cuh": second}
        )
        self.assertEqual(original, equivalent)
        self.assertNotEqual(original["key"], changed["key"])
        self.assertIs(original["used_include_hashes"], True)
        self.assertIsNone(original["warning"])

    def test_missing_and_explicitly_empty_header_maps(self):
        missing = mod.build_nvrtc_cache_key("int x;", [], include_hashes=None)
        empty = mod.build_nvrtc_cache_key("int x;", [], include_hashes={})
        self.assertEqual(missing, mod.build_nvrtc_cache_key("int x;", []))
        self.assertIs(missing["used_include_hashes"], False)
        self.assertIn("no_include_hashes", missing["warning"])
        self.assertEqual(
            missing["warning"],
            "no_include_hashes_provided_header_changes_will_not_invalidate_cache",
        )
        self.assertIs(empty["used_include_hashes"], True)
        self.assertIsNone(empty["warning"])
        self.assertEqual(missing["key"], empty["key"])

    def test_extra_context_architecture_and_order_sensitive_tokens(self):
        a = {"compiler": "v1", "config": {"b": 2, "a": 1}}
        b = {"config": {"a": 1, "b": 2}, "compiler": "v1"}
        self.assertEqual(
            mod.build_nvrtc_cache_key(self.SOURCE, [], extra_context=a)["key"],
            mod.build_nvrtc_cache_key(self.SOURCE, [], extra_context=b)["key"],
        )
        base = mod.build_nvrtc_cache_key(self.SOURCE, [])["key"]
        self.assertNotEqual(base, mod.build_nvrtc_cache_key(self.SOURCE, [], extra_context=a)["key"])
        self.assertNotEqual(
            base, mod.build_nvrtc_cache_key(self.SOURCE, [], arch_fingerprint="sm_90")["key"]
        )
        self.assertNotEqual(
            mod.build_nvrtc_cache_key(self.SOURCE, [], order_sensitive_extra=["b", "a"])["key"],
            mod.build_nvrtc_cache_key(self.SOURCE, [], order_sensitive_extra=["a", "b"])["key"],
        )

    def test_version_one_payload_bytes_and_digest(self):
        self.assertEqual(mod.KEY_FORMAT_VERSION, 1)
        self.assertEqual(mod.CACHE_NAMESPACE, "xluda_nvrtc_cache")
        actual = mod.build_nvrtc_cache_key(
            'auto  s = "\u03bb"; // text',
            ["-I", "B", "-IA", "-DX=2"],
            include_hashes={"Z.H": "A" * 64, r"A\B.h": "B" * 64},
            extra_context={"z": 1, "a": 2},
        )
        payload = {
            "ns": "xluda_nvrtc_cache",
            "fmt": 1,
            "source_norm": 'auto s = "\u03bb";',
            "options_norm": ["-Ib", "-Ia", "-DX=2"],
            "includes": [["a/b.h", "b" * 64], ["z.h", "a" * 64]],
            "arch": "sm_86",
            "extra": '{"a":2,"z":1}',
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        self.assertRegex(actual["key"], r"^[0-9a-f]{64}$")
        self.assertEqual(actual["key"], hashlib.sha256(encoded).hexdigest())
        self.assertEqual(actual["payload_digest_input_len"], len(encoded))

    def test_invalid_payload_inputs(self):
        with self.assertRaises(TypeError):
            mod.build_nvrtc_cache_key(b"int x;", [])
        with self.assertRaises(TypeError):
            mod.build_nvrtc_cache_key(self.SOURCE, [], include_hashes=[])
        for headers in ({"x.h": ""}, {"x.h": " "}, {"x.h": 7}, {"": "abc"}, {1: "abc"}):
            with self.subTest(headers=headers), self.assertRaises(ValueError):
                mod.build_nvrtc_cache_key(self.SOURCE, [], include_hashes=headers)
        for context in ([], {"invalid": object()}):
            with self.subTest(context=context), self.assertRaises(TypeError):
                mod.build_nvrtc_cache_key(self.SOURCE, [], extra_context=context)


class CacheKeyBoundaryTests(unittest.TestCase):
    def test_even_and_odd_backslashes_before_quote(self):
        for count in (1, 2, 3, 4, 4095, 4096):
            with self.subTest(backslashes=count):
                code = r'const char* p = "C:\\path' + "\\" * count + '"'
                if count % 2:
                    # The quote was escaped, so these comment markers are data.
                    code += '//keep  /*literal*/"'
                code += ";"
                source = code + " // comment\n"
                self.assertEqual(mod.strip_source_comments_for_key(source), code + " \n")
                self.assertEqual(mod.normalize_source_for_key(source), code)

    def test_crlf_and_lf_have_same_key(self):
        examples = {
            "ordinary": "int a; // note\n/* line\nline */ int b;\n",
            "continued": 'const char* s = "a\\\nb";\n',
            "raw": 'const char* s = R"(a  b\n// literal)";\n',
        }
        for name, lf in examples.items():
            with self.subTest(source=name):
                crlf = lf.replace("\n", "\r\n")
                self.assertEqual(
                    mod.strip_source_comments_for_key(crlf),
                    mod.strip_source_comments_for_key(lf).replace("\n", "\r\n"),
                )
                self.assertEqual(
                    mod.build_nvrtc_cache_key(crlf, [])["key"],
                    mod.build_nvrtc_cache_key(lf, [])["key"],
                )
        escaped = r'const char* s = "\r\n";'
        self.assertEqual(mod.normalize_source_for_key(escaped), escaped)

    def test_split_and_joined_macro_have_same_key(self):
        source = "int x = SIZE;"
        joined = mod.build_nvrtc_cache_key(source, ["-DSIZE=32", "-DDEBUG"])
        split = mod.build_nvrtc_cache_key(source, ["-D", "SIZE=32", "-D", "DEBUG"])
        self.assertEqual(split["key"], joined["key"])
        self.assertNotEqual(joined["key"], mod.build_nvrtc_cache_key(source, [])["key"])

    def test_header_path_case_and_separators_have_same_key(self):
        source = '#include "detail/helper.cuh"'
        digest = hashlib.sha256(b"int helper();").hexdigest()
        canonical = mod.build_nvrtc_cache_key(
            source, [], include_hashes={"detail/helper.cuh": digest}
        )
        for path in (r"detail\helper.cuh", "DETAIL/Helper.CUH", r"Detail\HELPER.cuh"):
            with self.subTest(path=path):
                other = mod.build_nvrtc_cache_key(source, [], include_hashes={path: digest})
                self.assertEqual(canonical["key"], other["key"])
        moved = mod.build_nvrtc_cache_key(source, [], include_hashes={"helper.cuh": digest})
        self.assertNotEqual(canonical["key"], moved["key"])

    def test_order_sensitive_extra_preserves_repeated_switch_order(self):
        first = ["--pre-include", "a.h", "--pre-include", "b.h"]
        second = ["--pre-include", "b.h", "--pre-include", "a.h"]
        options = ["-DX=1"]
        self.assertEqual(
            mod.normalize_options_for_key(options, order_sensitive_extra=first),
            options + first,
        )
        self.assertNotEqual(
            mod.build_nvrtc_cache_key("int x = X;", options, order_sensitive_extra=first)["key"],
            mod.build_nvrtc_cache_key("int x = X;", options, order_sensitive_extra=second)["key"],
        )


if __name__ == "__main__":
    unittest.main()
