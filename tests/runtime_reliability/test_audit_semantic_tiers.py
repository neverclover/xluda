"""CPU-only tests for the semantic tier audit."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import unittest

from scripts import audit_semantic_tiers as audit


class CppScannerTests(unittest.TestCase):
    def test_mask_preserves_positions_and_literal_delimiters(self):
        text = r'''/* } */"x\";{" // }
char c = '\''; /* {
return 0; */ auto s = R"tag("{;})tag";'''
        masked = audit.strip_cpp_comments_and_strings(text)
        self.assertEqual(len(masked), len(text))
        self.assertEqual(masked.splitlines()[0], '       "     "     ')
        self.assertIn("char c = '  ';", masked)
        self.assertEqual(masked.count(";"), 2)
        self.assertNotRegex(masked, r"[{}]|return")
        for i, character in enumerate(text):
            if character == "\n":
                self.assertEqual(masked[i], "\n")

    def test_digit_separators_and_utf8_characters_preserve_following_definitions(self):
        for value in ("u8'x'", "0xFF'FF", "1'234'567"):
            with self.subTest(value=value):
                source = f"int sample() {{ auto x = {value}; return 0; }} int after() {{ return 0; }}"
                functions = audit.extract_c_functions(source)
                self.assertEqual([f["name"] for f in functions], ["sample", "after"])

    def test_comments_and_string_contents_do_not_change_classification(self):
        source = r'''int stub(int a) {
    // return 0; "return 0;"
    (void)a; /* if (x) { } */
    return 0;
}
int prints() { printf("ok"); return 0; }
int tricky() { printf("return 0; \"}"); char c = '{'; return 0; }
'''
        functions = audit.extract_c_functions(source)
        self.assertEqual([f["name"] for f in functions], ["stub", "prints", "tricky"])
        self.assertEqual(audit.is_noop_success_body(functions[0]["body"]),
                         (True, "only_void_casts_and_return_success"))
        for function in functions[1:]:
            self.assertFalse(audit.is_noop_success_body(function["body"])[0])

    def test_multiline_exports_and_nested_braces(self):
        source = '''int foo(int x);
REGISTER_API(foo)
extern "C" __declspec(dllexport) int __stdcall foo(
    int* a,
    int b)
{ if (b) { *a = 1; } return 0; }
A770_CORE_API
std::vector<int>& values(int x = helper(0)) const noexcept(true)
{ return data; }
'''
        self.assertEqual(audit.extract_c_functions(source), [
            {"name": "foo", "start_line": 3, "body": " if (b) { *a = 1; } return 0; "},
            {"name": "values", "start_line": 7, "body": " return data; "},
        ])

    def test_skip_directives_macros_controls_and_class_members(self):
        source = r'''#define WRAP(x) \
    int x() { return 0; }
MACRO(arg) { return 0; }
A770_CORE_API DECLARE_FUNC(name) { return 0; }
if (x) { return 0; }
for (;;) { } while (x) { } switch (y) { } catch (...) { }
struct S { int member() { return 0; } };
namespace api {
extern "C" {
const char* cuName() { return "}"; } int a770_ok() { return 0; }
}
}'''
        functions = audit.extract_c_functions(source)
        self.assertEqual([(f["name"], f["start_line"]) for f in functions],
                         [("cuName", 10), ("a770_ok", 10)])

    def test_success_literals_labels_and_custom_status(self):
        for status in ("0", "CUDA_SUCCESS", "CUBLAS_STATUS_SUCCESS", "CUSPARSE_STATUS_SUCCESS",
                       "CUSOLVER_STATUS_SUCCESS", "CURAND_STATUS_SUCCESS", "cudaSuccess",
                       "zeSuccess", "ZE_RESULT_SUCCESS"):
            with self.subTest(status=status):
                body = f";(void)x; (void) y; done:\n return\n {status}; ;"
                self.assertTrue(audit.is_noop_success_body(body)[0])
        self.assertTrue(audit.is_noop_success_body("return OK", ("OK",))[0])
        self.assertFalse(audit.is_noop_success_body("return 0;", ("OK",))[0])

    def test_other_statements_are_not_stubs(self):
        for body in ("", "return 10;", "return 0; return 0;", "if (x) return 0;",
                     "for (;;) { } return 0;", "std::lock_guard guard(m); return 0;",
                     "(void)call(); return 0;", "{ work(); } return 0;",
                     "return compute();", "return 0 + 0;", 'return "0";',
                     "*out = nullptr; work(); return 0;"):
            with self.subTest(body=body):
                self.assertFalse(audit.is_noop_success_body(body)[0])


class AuditTests(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "RB2_TIER_AUDIT"
        root.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def write(self, name, text):
        path = self.directory / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_tier1_violation_has_signature_location(self):
        path = self.write("api.cpp", '''// exports
int real_fn(int x) { int result = helper(x); return 0; }
extern "C" int stub_fn(int x) {
    (void) x;
    return CUDA_SUCCESS;
}
''')
        result = audit.audit_sources([path], {"tier1_exact": ["stub_fn", "real_fn"]})
        self.assertFalse(result["ok"])
        self.assertEqual(result["scanned_files"], 1)
        self.assertEqual(result["functions_found"], 2)
        self.assertEqual(result["tier_counts"]["tier1_exact"], 2)
        self.assertEqual(result["tier1_stub_violations"], [
            {"function": "stub_fn", "file": str(path), "line": 3},
        ])
        self.assertEqual(result["tier1_missing_symbols"], [])

    def test_other_tiers_and_unclassified_policy(self):
        path = self.write("others.cc", '''int emulate() { return 0; }
int unsupported() { return 10; }
int other() { return cudaSuccess; }
''')
        registry = {"tier2_emulated": ["emulate"], "tier3_not_supported": ["unsupported"]}
        result = audit.audit_sources([path], registry)
        self.assertTrue(result["ok"])
        self.assertEqual(result["tier_counts"], {
            "tier1_exact": 0, "tier2_emulated": 1, "tier3_not_supported": 1,
        })
        self.assertEqual(result["tier_locations"]["tier2_emulated"][0]["line"], 1)
        self.assertEqual(result["tier_locations"]["tier3_not_supported"][0]["line"], 2)
        self.assertEqual(result["unclassified_noop_candidates"], [
            {"function": "other", "file": str(path), "line": 3},
        ])
        self.assertFalse(audit.audit_sources([path], registry, fail_on_unclassified=True)["ok"])

    def test_missing_tier1_prototype_is_not_a_definition(self):
        path = self.write("declarations.c", "int missing(void);\n")
        registry = {"tier1_exact": ["missing"]}
        for strict in (False, True):
            with self.subTest(strict=strict):
                result = audit.audit_sources([path], registry, check_missing=strict)
                self.assertEqual(result["tier1_missing_symbols"], ["missing"])
                self.assertEqual(result["ok"], not strict)

    def test_cleared_outputs_are_review_only(self):
        path = self.write("out.cpp", "int clear() { (void)x; *out = nullptr; *n = 0; return 0; }")
        result = audit.audit_sources([path], {"tier1_exact": ["clear"]},
                                     check_missing=True, fail_on_unclassified=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["clears_outputs_only"], [
            {"function": "clear", "file": str(path), "line": 1},
        ])

    def test_cli_recursive_sorted_scan_json_and_exit_codes(self):
        self.write("src/z.cpp", "int last() { return 0; }")
        self.write("src/a.c", "int first() { return 0; }")
        self.write("src/ignored.h", "int ignore() { return 0; }")
        nested = self.write("src/sub/b.cc", "int middle() { return 0; }")
        registry = self.write("tiers.json", '{"tier1_exact": ["missing"]}')
        output = self.directory / "report.json"
        command = [sys.executable, "-B", audit.__file__, "--src", self.directory / "src",
                   nested, "--registry", registry, "--json", output]
        for flags, expected in (([], 0), (["--fail-on-unclassified"], 2), (["--check-missing"], 2)):
            with self.subTest(flags=flags):
                run = subprocess.run(command + flags, capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(report, json.loads(run.stdout))
                self.assertEqual(report["ok"], expected == 0)
                self.assertEqual(report["scanned_files"], 3)
                self.assertEqual([e["function"] for e in report["unclassified_noop_candidates"]],
                                 ["first", "middle", "last"])

    def test_tier1_trailing_return_stub(self):
        path = self.write("exports.cpp", '''auto real() -> int { return (work(), 0); }
extern "C" auto stub(int x) noexcept -> int { (void)x; return (0); }
''')
        result = audit.audit_sources([path], {"tier1_exact": ["real", "stub"]})
        self.assertFalse(result["ok"])
        self.assertEqual(result["tier1_missing_symbols"], [])
        self.assertEqual(result["tier1_stub_violations"], [
            {"function": "stub", "file": str(path), "line": 2},
        ])


class ScannerBoundaryTests(unittest.TestCase):
    def test_crlf_macro_continuations_preserve_real_definitions(self):
        source = "\r\n".join([
            "int before() { return 1; }",
            "  #define FOO(x) do { \\",
            "    if (x) { return 0; } \\",
            "  } while(0)",
            "#define MAKE_API(name) \\",
            "    int name() { return CUDA_SUCCESS; }",
            "int after() noexcept {",
            "    FOO(1);",
            "    return 0;",
            "}",
        ])
        self.assertEqual(audit.extract_c_functions(source), [
            {"name": "before", "start_line": 1, "body": " return 1; "},
            {"name": "after", "start_line": 7, "body": "\r\n    FOO(1);\r\n    return 0;\r\n"},
        ])

    def test_continued_string_in_macro_does_not_expose_fake_function(self):
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=newline):
                source = newline.join([
                    "#define WRAP(fn) \\",
                    '    const char* msg = "hello\\',
                    'world"; \\',
                    "    int fn() { return 0; }",
                    "int actual() { return 1; }",
                ])
                self.assertEqual(audit.extract_c_functions(source), [
                    {"name": "actual", "start_line": 5, "body": " return 1; "},
                ])

    def test_noexcept_and_trailing_return_types(self):
        source = '''auto declared() noexcept -> int;
int plain() noexcept { return 0; }
auto simple() -> int { return 1; }
auto multi(int x) noexcept(noexcept(helper(x)))
    -> decltype(helper(x)) { return helper(x); }
auto values() noexcept -> const std::vector<int>& { return data; }
auto lambda = []() noexcept -> int { return 0; };
'''
        functions = audit.extract_c_functions(source)
        self.assertEqual([(f["name"], f["start_line"]) for f in functions],
                         [("plain", 2), ("simple", 3), ("multi", 4), ("values", 6)])

    def test_parenthesized_success_literals(self):
        for body in ("return (0);", "(void)x; return((CUDA_SUCCESS));",
                     "return ( /*status*/ (\n cudaSuccess ) );"):
            with self.subTest(body=body):
                self.assertEqual(audit.is_noop_success_body(body),
                                 (True, "only_void_casts_and_return_success"))
        self.assertTrue(audit.is_noop_success_body("return (OK);", ("OK",))[0])

    def test_parenthesized_expressions_are_not_success_literals(self):
        for expression in ("(10)", "(0 + 0)", "(work(), 0)", "(call())", "(int)0",
                           "(0) + (0)", "((0)", "(0))", "()"):
            with self.subTest(expression=expression):
                self.assertFalse(audit.is_noop_success_body(f"return {expression};")[0])

    def test_parse_500_empty_functions_within_two_seconds(self):
        source = "\r\n".join(f"void f{i}() {{}}" for i in range(500))
        start = perf_counter()
        functions = audit.extract_c_functions(source)
        elapsed = perf_counter() - start
        self.assertEqual(functions, [
            {"name": f"f{i}", "start_line": i + 1, "body": ""} for i in range(500)
        ])
        self.assertLess(elapsed, 2.0)


if __name__ == "__main__":
    unittest.main()
