"""CPU-only PTX link analysis, round-trip and command-line tests."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "tools/jitlink_ptx_verify.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_jitlink_ptx_verify", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

HEADER = ".version 8.0\n.target sm_86\n.address_size 64\n"


class ParseTests(unittest.TestCase):
    def test_comments_quoted_directives_and_return_parameters(self):
        text = r'''/* .version 9.1
        .target sm_120 .entry fake() {} */
        .version/*gap*/8.10 // .extern .func absent();
        .target sm_80, /* sm_99 */ texmode_independent
        .target sm_86
        .file 1 "dir//a\"/* .func false() {} .target sm_12 */"
        .extern .func (.param .b32 result) declared(.param .b32 a);
        .visible .func (.param .b32 result) $helper(
            .param .align 8 .b8 arg[8]
        ) /* ; */ { ret; }
        .visible .entry/* separator */run_1() .maxntid 32, 1, 1 { ret; }
        '''
        self.assertEqual(mod.parse_ptx_module(text, "lib.ptx"), {
            "name": "lib.ptx",
            "version": (8, 10),
            "version_raw": "8.10",
            "targets": ["sm_80", "texmode_independent", "sm_86"],
            "defined_entries": ["run_1"],
            "defined_funcs": ["$helper"],
            "extern_syms": ["declared"],
        })

    def test_empty_and_invalid_version(self):
        empty = mod.parse_ptx_module("// .version 8.1\n/* .func f() {} */")
        self.assertEqual(empty["name"], "<input>")
        self.assertIsNone(empty["version"])
        self.assertIsNone(empty["version_raw"])
        for key in ("targets", "defined_entries", "defined_funcs", "extern_syms"):
            self.assertEqual(empty[key], [])
        invalid = mod.parse_ptx_module(".version 8.x\n.target sm_86")
        self.assertIsNone(invalid["version"])
        self.assertEqual(invalid["version_raw"], "8.x")
        self.assertEqual(invalid["targets"], ["sm_86"])

    def test_prototype_does_not_capture_next_body(self):
        prototype = """.func (.param .b32 value) compute(
            .param .b32 x, .param .b32 y
        ) /* { */ ;
        .func local() { ret; }
        """
        definition = ".visible .func (.param .b32 v) compute(.param .b32 x, .param .b32 y) { ret; }"
        parsed = mod.parse_ptx_module(prototype)
        self.assertEqual(parsed["defined_funcs"], ["local"])
        self.assertEqual(parsed["extern_syms"], ["compute"])
        report = mod.analyze_link_inputs([HEADER + prototype, HEADER + definition])
        self.assertTrue(report["ok"])
        self.assertEqual(report["duplicate_symbols"], [])
        self.assertEqual(report["unresolved_externs"], [])
        self.assertEqual(report["total_defined_symbols"], 2)

    def test_nested_scopes_literals_and_directives_survive_emission(self):
        body = r'''.visible .entry first(.param .u64 ptr) {
    .reg .b32 %r<4>;
    .loc 1 8 0
    { { mov.b32 %r1, 7; } }
    .pragma "escaped\" ; } // /* .entry fake() { .version 1.0";
    /* } .func fake2() { */
    .target sm_123
    .version 7.0
    .address_size 32
    ret;
}
.func second() { /* { */ ret; }'''
        text = ".version 8.0 .target sm_86 .address_size 32\n" + body
        report = mod.analyze_link_inputs([text])
        self.assertTrue(report["ok"])
        self.assertEqual(report["total_defined_symbols"], 2)
        linked = mod.emit_linked_ptx_plan([text], report)
        self.assertTrue(linked.startswith(HEADER))
        self.assertIn(body, linked)
        parsed = mod.parse_ptx_module(linked)
        self.assertEqual(parsed["defined_entries"], ["first"])
        self.assertEqual(parsed["defined_funcs"], ["second"])
        self.assertEqual(parsed["targets"], ["sm_86"])
        self.assertEqual(parsed["version"], (8, 0))

    def test_headers_with_line_and_multiline_comments(self):
        headers = (
            "  .version 8.0 // original version\r\n"
            "\t.target sm_86, /* options\r\n*/ texmode_independent\r\n"
            "  .address_size 32  \r\n"
        )
        body = '.file 1 "folder//name.ptx"\r\n.entry one() { ret; }'
        inputs = [headers + body]
        linked = mod.emit_linked_ptx_plan(inputs, mod.analyze_link_inputs(inputs))
        self.assertEqual(linked, HEADER + body + "\n")
        shared_line = ".version 8.0 /* header\n*/ .target sm_86 " + body
        linked = mod.emit_linked_ptx_plan([shared_line], mod.analyze_link_inputs([shared_line]))
        self.assertIn("/* header\n*/", linked)
        self.assertIn(body, linked)
        self.assertEqual(mod.parse_ptx_module(linked)["defined_entries"], ["one"])


class LinkTests(unittest.TestCase):
    def test_mutual_externs_round_trip_in_input_order(self):
        left = ".extern .entry beta();\n.visible .entry alpha() { .reg .b32 %r; ret; }"
        right = ".extern .entry alpha();\n.entry beta() { { bar.sync 0; } ret; }"
        inputs = [("z", HEADER + left), ("a", HEADER + right)]
        report = mod.analyze_link_inputs(inputs)
        self.assertTrue(report["ok"])
        self.assertEqual(report["module_count"], 2)
        self.assertEqual(report["total_defined_symbols"], 2)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["link_target"], "sm_86")
        self.assertEqual(report["link_version"], [8, 0])
        linked = mod.emit_linked_ptx_plan(inputs, report)
        self.assertEqual(linked, HEADER + left + "\n" + right + "\n")
        parsed = mod.parse_ptx_module(linked)
        self.assertEqual(parsed["version"], (8, 0))
        self.assertEqual(parsed["targets"], ["sm_86"])
        self.assertEqual(parsed["defined_entries"], ["alpha", "beta"])
        self.assertEqual(parsed["extern_syms"], ["beta", "alpha"])
        self.assertTrue(mod.analyze_link_inputs([linked])["ok"])

    def test_function_duplicates_use_module_order_and_skip_declarations(self):
        inputs = [
            ("z", HEADER + ".func dup() { ret; }"),
            ("decl", HEADER + ".extern .func dup();"),
            ("a", HEADER + ".visible .func dup() { ret; }"),
            ("m", HEADER + ".func dup() { ret; }"),
        ]
        report = mod.analyze_link_inputs(inputs)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"], ["duplicate_symbols"])
        self.assertEqual(report["duplicate_symbols"], [
            {"symbol": "dup", "modules": ["z", "a", "m"]},
        ])
        self.assertEqual(report["total_defined_symbols"], 1)
        with self.assertRaisesRegex(ValueError, "^refuse to emit invalid linked PTX$"):
            mod.emit_linked_ptx_plan(inputs, report)

    def test_entry_function_collision_and_stale_report(self):
        inputs = [HEADER + ".entry x() {}", HEADER + ".func x() {}"]
        report = mod.analyze_link_inputs(inputs)
        self.assertFalse(report["ok"])
        self.assertEqual(report["duplicate_symbols"], [
            {"symbol": "x", "modules": ["input_0", "input_1"]},
        ])
        stale = mod.analyze_link_inputs(inputs[:1])
        with self.assertRaises(ValueError):
            mod.emit_linked_ptx_plan(inputs, stale)

    def test_emission_refuses_repeated_bodies_and_unfinished_input(self):
        for suffix in (".func first() {}", "/*", '.file 1 "open', ".func bad() {", ".entry bad("):
            inputs = [HEADER + ".entry first() {} " + suffix, HEADER + ".entry second() {}"]
            with self.subTest(suffix=suffix), self.assertRaisesRegex(
                ValueError, "^refuse to emit invalid linked PTX$"
            ):
                mod.emit_linked_ptx_plan(inputs, mod.analyze_link_inputs(inputs))

    def test_unresolved_externs_whitelist_and_data_definition(self):
        inputs = [
            HEADER + ".extern .func z(); .extern .func a(); .extern .func z();"
            ".extern .global .align 4 .b8 table[16], flags[2]; .extern .func impl();",
            HEADER + ".visible .global .align 4 .b8 table[16], flags[2] = {0, 1};"
            ".visible .func impl() { ret; } .extern .func a();",
        ]
        self.assertEqual(mod.parse_ptx_module(inputs[0])["extern_syms"],
                         ["z", "a", "z", "table", "flags", "impl"])
        report = mod.analyze_link_inputs(inputs)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"], ["unresolved_externs"])
        self.assertEqual(report["unresolved_externs"], ["a", "z"])
        self.assertEqual(report["unresolved_extern_modules"], {
            "a": ["input_0", "input_1"], "z": ["input_0"],
        })
        allowed = mod.analyze_link_inputs(inputs, known_external_symbols=iter(["z", "a"]))
        self.assertTrue(allowed["ok"])
        self.assertEqual(allowed["unresolved_externs"], [])
        self.assertEqual(allowed["errors"], [])

    def test_highest_version_uses_integer_components_and_custom_limit(self):
        inputs = [".version 8.9\n.target sm_86", ".version 8.10\n.target sm_86"]
        report = mod.analyze_link_inputs(inputs)
        self.assertTrue(report["ok"])
        self.assertEqual(report["warnings"], ["version_mismatch"])
        self.assertEqual(report["link_version"], [8, 10])
        self.assertTrue(mod.emit_linked_ptx_plan(inputs, report).startswith(".version 8.10\n"))
        strict = mod.analyze_link_inputs(inputs, max_ptx_version=(8, 9))
        self.assertFalse(strict["ok"])
        self.assertEqual(strict["errors"], ["version_above_limit"])
        self.assertEqual(strict["version_above_limit"], [{"module": "input_1", "version": [8, 10]}])
        self.assertTrue(mod.analyze_link_inputs([".version 9.0"])["ok"])

    def test_target_violation_and_promotion_are_per_module(self):
        inputs = [
            ("high", ".version 8.0 .target sm_70, sm_90 .target sm_100a"),
            ("equal", ".version 8.0 .target sm_80, sm_86"),
        ]
        report = mod.analyze_link_inputs(inputs, link_target_sm=86)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"], ["target_above_link_target"])
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["target_violations"], [
            {"module": "high", "target": "sm_90"},
            {"module": "high", "target": "sm_100a"},
        ])
        with self.assertRaisesRegex(ValueError, "^refuse to emit invalid linked PTX$"):
            mod.emit_linked_ptx_plan(inputs, report)
        upgraded = mod.analyze_link_inputs(inputs, link_target_sm=100)
        self.assertTrue(upgraded["ok"])
        self.assertEqual(upgraded["warnings"], ["lower_target_promoted"])
        self.assertEqual(upgraded["target_promotions"], [{"module": "equal", "target": "sm_86"}])
        linked = mod.emit_linked_ptx_plan(inputs, upgraded, link_target_sm=100)
        self.assertEqual(mod.parse_ptx_module(linked)["targets"], ["sm_100"])

    def test_all_errors_and_warnings_collected_together(self):
        inputs = [
            ("first", ".target sm_90 .entry x() {} .extern .func missing();"),
            ("second", ".version 9.1 .target sm_75 .func x() {}"),
            ("third", HEADER + ".func y() {}"),
            ("fourth", ".target sm_70 .entry y() {}"),
        ]
        report = mod.analyze_link_inputs(inputs)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"], [
            "duplicate_symbols", "missing_version_modules", "target_above_link_target",
            "unresolved_externs", "version_above_limit",
        ])
        self.assertEqual(report["warnings"], ["lower_target_promoted", "version_mismatch"])
        self.assertEqual(report["missing_version_modules"], ["first", "fourth"])
        self.assertEqual(report["duplicate_symbols"], [
            {"symbol": "x", "modules": ["first", "second"]},
            {"symbol": "y", "modules": ["third", "fourth"]},
        ])
        self.assertEqual(report["link_version"], [9, 1])
        self.assertEqual(report["module_count"], 4)
        self.assertEqual(report["total_defined_symbols"], 2)
        self.assertEqual(report["unresolved_externs"], ["missing"])
        self.assertEqual(report["target_violations"], [{"module": "first", "target": "sm_90"}])

    def test_all_versions_missing(self):
        report = mod.analyze_link_inputs([".target sm_86", ""])
        self.assertFalse(report["ok"])
        self.assertEqual(report["missing_version_modules"], ["input_0", "input_1"])
        self.assertEqual(report["errors"], ["missing_version_modules"])
        self.assertIsNone(report["link_version"])
        self.assertEqual(report["warnings"], [])

    def test_invalid_target_rejected_before_analysis(self):
        for value in (0, -1, 86.0, True, False, None, "86"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                mod.analyze_link_inputs([HEADER], link_target_sm=value)

    def test_edge_visible_and_unqualified_definitions_collide(self):
        for kind in (".entry", ".func"):
            for left, right in ((".visible ", ""), ("", ".visible ")):
                with self.subTest(kind=kind, left=left, right=right):
                    inputs = [
                        ("first", HEADER + f"{left}{kind} shared_name() {{ ret; }}"),
                        ("second", HEADER + f"{right}{kind} shared_name() {{ ret; }}"),
                    ]
                    report = mod.analyze_link_inputs(inputs)
                    self.assertFalse(report["ok"])
                    self.assertEqual(report["errors"], ["duplicate_symbols"])
                    self.assertEqual(report["duplicate_symbols"], [
                        {"symbol": "shared_name", "modules": ["first", "second"]},
                    ])
                    with self.assertRaises(ValueError):
                        mod.emit_linked_ptx_plan(inputs, report)

    def test_edge_mixed_extern_chain_is_deterministic(self):
        count = 128
        inputs = []
        for i in range(count):
            kind = ".entry" if i % 2 == 0 else ".func"
            next_kind = ".func" if i % 2 == 0 else ".entry"
            visibility = ".visible " if i % 3 else ""
            source = (
                f".version 8.{i % 11}\n.target sm_{80 + i % 7}\n"
                f".extern {next_kind} node{(i + 1) % count}();\n"
                f"{visibility}{kind} node{i}() {{ ret; }}\n"
            )
            inputs.append((f"unit{i}.ptx", source))

        partial = mod.analyze_link_inputs(inputs[:-1])
        self.assertEqual(partial["errors"], ["unresolved_externs"])
        self.assertEqual(partial["unresolved_externs"], ["node127"])
        self.assertEqual(partial["unresolved_extern_modules"], {"node127": ["unit126.ptx"]})

        first = mod.analyze_link_inputs(inputs)
        second = mod.analyze_link_inputs(inputs)
        self.assertTrue(first["ok"])
        self.assertEqual(first["warnings"], ["lower_target_promoted", "version_mismatch"])
        self.assertEqual(first["module_count"], count)
        self.assertEqual(first["total_defined_symbols"], count)
        self.assertEqual(first["unresolved_externs"], [])
        self.assertEqual(first["duplicate_symbols"], [])
        self.assertEqual(json.dumps(first), json.dumps(second))
        linked = mod.emit_linked_ptx_plan(inputs, first)
        self.assertEqual(linked, mod.emit_linked_ptx_plan(inputs, second))
        parsed = mod.parse_ptx_module(linked)
        self.assertEqual(parsed["version"], (8, 10))
        self.assertEqual(parsed["targets"], ["sm_86"])
        self.assertEqual(parsed["defined_entries"], [f"node{i}" for i in range(0, count, 2)])
        self.assertEqual(parsed["defined_funcs"], [f"node{i}" for i in range(1, count, 2)])
        self.assertEqual(parsed["extern_syms"], [f"node{(i + 1) % count}" for i in range(count)])
        self.assertTrue(mod.analyze_link_inputs([linked])["ok"])

    def test_edge_empty_inputs_rejected_even_with_previous_plan(self):
        valid = mod.analyze_link_inputs([HEADER + ".entry run() {}"])
        with self.subTest(stage="analysis"), self.assertRaisesRegex(ValueError, "at least one"):
            mod.analyze_link_inputs([])
        with self.subTest(stage="emission"), self.assertRaisesRegex(ValueError, "at least one"):
            mod.emit_linked_ptx_plan([], valid)


class CliTests(unittest.TestCase):
    def setUp(self):
        base = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "EXT03_JITLINK_PTX_VERIFY"
        base.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.first = root / "left.ptx"
        self.second = root / "right.ptx"
        self.out = root / "linked.ptx"
        self.report = root / "report.json"
        self.first.write_text(HEADER + ".entry x() { ret; }", encoding="utf-8")

    def run_cli(self, *options):
        return subprocess.run(
            [sys.executable, "-B", str(TARGET), str(self.first), str(self.second),
             "--out", str(self.out), "--json", str(self.report), *options],
            capture_output=True, text=True, timeout=30,
        )

    def test_valid_files_write_ptx_and_report(self):
        self.second.write_text(HEADER + ".entry y() { ret; }", encoding="utf-8")
        result = self.run_cli("--target-sm", "90")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertTrue(report["ok"])
        self.assertEqual(report, json.loads(result.stdout))
        self.assertEqual(report["link_target"], "sm_90")
        self.assertEqual(report["warnings"], ["lower_target_promoted"])
        parsed = mod.parse_ptx_module(self.out.read_text(encoding="utf-8"))
        self.assertEqual(parsed["targets"], ["sm_90"])
        self.assertEqual(parsed["defined_entries"], ["x", "y"])

    def test_duplicate_files_exit_two_without_writing_ptx(self):
        self.second.write_text(HEADER + ".visible .entry x() { ret; }", encoding="utf-8")
        result = self.run_cli()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(self.out.exists())
        report = json.loads(result.stdout)
        self.assertFalse(report["ok"])
        self.assertEqual(report, json.loads(self.report.read_text(encoding="utf-8")))
        self.assertEqual(report["errors"], ["duplicate_symbols"])
        self.assertEqual(report["duplicate_symbols"], [
            {"symbol": "x", "modules": [str(self.first), str(self.second)]},
        ])

    def test_high_target_leaves_previous_output_untouched(self):
        self.second.write_text(".version 8.0 .target sm_90", encoding="utf-8")
        self.out.write_text("old output", encoding="utf-8")
        result = self.run_cli()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads(result.stdout)["errors"], ["target_above_link_target"])
        self.assertEqual(self.out.read_text(encoding="utf-8"), "old output")

    def test_invalid_cli_target_still_produces_json(self):
        self.second.write_text(HEADER, encoding="utf-8")
        result = self.run_cli("--target-sm", "sm_86")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(self.out.exists())
        report = json.loads(result.stdout)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"], ["invalid_input"])
        self.assertEqual(report, json.loads(self.report.read_text(encoding="utf-8")))

    def test_json_path_cannot_overwrite_ptx_output(self):
        self.second.write_text(HEADER + ".func x() {}", encoding="utf-8")
        self.report = self.out
        result = self.run_cli()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(self.out.exists())
        self.assertEqual(json.loads(result.stdout)["errors"], ["conflicting_output_paths"])

    def test_edge_same_file_twice_counts_both_occurrences(self):
        self.second = self.first
        result = self.run_cli()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(self.out.exists())
        report = json.loads(result.stdout)
        self.assertFalse(report["ok"])
        self.assertEqual(report["module_count"], 2)
        self.assertEqual(report["total_defined_symbols"], 1)
        self.assertEqual(report["errors"], ["duplicate_symbols"])
        self.assertEqual(report["duplicate_symbols"], [
            {"symbol": "x", "modules": [str(self.first), str(self.first)]},
        ])

    def test_edge_crlf_and_no_final_newline_across_files(self):
        left = HEADER + ".extern .func helper();\n.entry run() {\n    ret;\n} // end of run"
        right = HEADER + ".func helper() {\n    .loc 1 7 0\n    ret;\n}\n"
        lf_inputs = [(str(self.first), left + "\n"), (str(self.second), right)]
        mixed = [(str(self.first), left.replace("\n", "\r\n")), (str(self.second), right)]
        self.first.write_bytes(mixed[0][1].encode("utf-8"))
        self.second.write_bytes(mixed[1][1].encode("utf-8"))
        expected = mod.analyze_link_inputs(lf_inputs)
        self.assertTrue(expected["ok"])
        self.assertEqual(mod.analyze_link_inputs(mixed), expected)
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), expected)
        linked = self.out.read_bytes().decode("utf-8")
        parsed = mod.parse_ptx_module(linked)
        self.assertEqual(parsed, mod.parse_ptx_module(mod.emit_linked_ptx_plan(lf_inputs, expected)))
        self.assertEqual(parsed["defined_entries"], ["run"])
        self.assertEqual(parsed["defined_funcs"], ["helper"])
        self.assertEqual(parsed["extern_syms"], ["helper"])
        self.assertEqual(linked, mod.emit_linked_ptx_plan(mixed, expected))


if __name__ == "__main__":
    unittest.main()
