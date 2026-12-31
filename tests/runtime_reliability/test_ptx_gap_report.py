"""CPU-only tests. Run with python -B -m unittest discover -s tests/runtime_reliability -v."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
try:
    import ptx_gap_report as ptx
finally:
    sys.path.pop(0)


class PtxScannerTests(unittest.TestCase):
    def test_comments_strings_and_lines(self):
        text = (
            '.file 1 "http://x/*" // ignore "this"\r\n'
            'mov.b32/* hide //\n */%r1, 0; /* next */ret;\n'
            r'.pragma "escaped \" // /* still quoted */"; // end'
        )
        clean = ptx.strip_ptx_comments(text)
        self.assertEqual(clean.count("\n"), text.count("\n"))
        self.assertIn("\r\n", clean)
        self.assertIn('"http://x/*"', clean)
        self.assertIn(r'"escaped \" // /* still quoted */"', clean)
        for comment in ("ignore", "hide", "next", "end"):
            self.assertNotIn(comment, clean)
        self.assertEqual(ptx.split_ptx_statements(clean)[2], ("ret;", 3))
        result = ptx.analyze_ptx("mov.b32/**/%r, 0; /* unterminated\nret;")
        self.assertEqual(result["opcode_counts"], {"mov.b32": 1})

    def test_metadata(self):
        text = (
            '// .version 9.1\n.version 8.0 .target sm_80, texmode_independent\n'
            '.file 2 ".target sm_60 .address_size 32"\n'
            '/* .target sm_70 */ .target sm_86, sm_90a\n.address_size 64\n'
        )
        self.assertEqual(ptx.extract_ptx_metadata(text), {
            "version": "8.0", "targets": ["sm_80", "sm_86", "sm_90a"], "address_size": 64,
        })
        self.assertEqual(ptx.extract_ptx_metadata(""), {
            "version": None, "targets": [], "address_size": None,
        })

    def test_predicates_directives_and_labels(self):
        cases = {
            "  @%p1 ld.global.u32 %r1, [%rd1];": "ld.global.u32",
            "\t@!%p2\tbra BB1;": "bra",
            " @%p1 @!%p2\tst.shared.v4.u32 [%r], {%a,%b,%c,%d};": "st.shared.v4.u32",
            "  ld.global.ca.u64\t%rd, [%ptr];": "ld.global.ca.u64",
            "bar.sync 0;": "bar.sync",
            "ret;": "ret",
            ".reg .b32 %r;": None,
            " .loc 1 2 3": None,
            ".pragma \"ret;\";": None,
            ".entry f()": None,
            "// ret;": None,
            "$L__BB0_1:": None,
            "BB1:": None,
            "": None,
        }
        for stmt, expected in cases.items():
            with self.subTest(stmt=stmt):
                self.assertEqual(ptx.classify_opcode(stmt), expected)

    def test_statement_boundaries(self):
        text = (
            '  .loc 1 2 3\n$L__BB0_1:\n @!%p2 bra BB1; BB1: {\n'
            r' .pragma "a\";b:{c}";' '\n'
            ' ld.global.L2::128B.v2.u32\n  {%r1,%r2}, [%rd]; } ret;'
        )
        self.assertEqual(ptx.split_ptx_statements(text), [
            (".loc 1 2 3", 1), ("$L__BB0_1:", 2), ("@!%p2 bra BB1;", 3),
            ("BB1:", 3), (r'.pragma "a\";b:{c}";', 4),
            ("ld.global.L2::128B.v2.u32\n  {%r1,%r2}, [%rd];", 5), ("ret;", 6),
        ])
        self.assertEqual(ptx.analyze_ptx(text)["opcode_counts"],
                         {"bra": 1, "ld.global.L2::128B.v2.u32": 1, "ret": 1})

    def test_two_kernels_and_global_instructions(self):
        text = """.version 8.0 .target sm_86
.address_size 64
mov.b32 %r0, 1;
/* .entry fake() {
   wgmma.mma_async; } */
.visible .entry first(
    .param .u64 p
)
.maxntid 64, 1, 1
{
    .reg .b32 %r<4>;
    .loc 1 4 0
$L__BB0_1:
    @%p1 ld.global.u32 %r1, [%rd];
    .pragma "ignore; } .entry bogus() { discard; :";
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d}, {%a}, {%b}, {%c};
    bar.sync 0;
    @!%p2 bra $L__BB0_1;
    ret;
}
.entry second {
BB1: ld.global.u32 %r2, [%rd];
    st.shared.u32 [%p], %r2;
    ret; }
nop;"""
        result = ptx.analyze_ptx(text)
        mma = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
        self.assertEqual(result["version"], "8.0")
        self.assertEqual(result["targets"], ["sm_86"])
        self.assertEqual(result["address_size"], 64)
        self.assertEqual(result["kernels"], [
            {"name": "__global__", "line": 3, "stmt_count": 2, "opcodes": {"mov.b32": 1, "nop": 1}},
            {"name": "first", "line": 6, "stmt_count": 5,
             "opcodes": {"ld.global.u32": 1, mma: 1, "bar.sync": 1, "bra": 1, "ret": 1}},
            {"name": "second", "line": 21, "stmt_count": 3,
             "opcodes": {"ld.global.u32": 1, "st.shared.u32": 1, "ret": 1}},
        ])
        self.assertEqual(result["opcode_counts"], {
            "mov.b32": 1, "nop": 1, "ld.global.u32": 2, mma: 1,
            "bar.sync": 1, "bra": 1, "ret": 2, "st.shared.u32": 1,
        })
        self.assertEqual(result["bucket_summary"], {
            "supported_basic": 9, "emulated_or_partial": 1,
            "review_needed": 0, "unsupported_dangerous": 0,
        })
        self.assertEqual(result["dangerous_hits"], [])

    def test_nested_scopes_and_function_prototype(self):
        text = """.extern .func (.param .u32 value) proto(.param .b32 arg);
.func (.param .b32 value) helper() { { { mov.b32 %r, 2; } } ret; }
.entry a() {
    { .reg .b32 %r; { wgmma.fence; } wgmma.fence; }
    ret;
}
.visible .entry b() { { wgmma.fence; } st.async.b32 [%r], 1; }
.entry empty {}"""
        result = ptx.analyze_ptx(text)
        self.assertEqual(result["kernels"], [
            {"name": "helper", "line": 2, "stmt_count": 2, "opcodes": {"mov.b32": 1, "ret": 1}},
            {"name": "a", "line": 3, "stmt_count": 3, "opcodes": {"wgmma.fence": 2, "ret": 1}},
            {"name": "b", "line": 7, "stmt_count": 2,
             "opcodes": {"wgmma.fence": 1, "st.async.b32": 1}},
            {"name": "empty", "line": 8, "stmt_count": 0, "opcodes": {}},
        ])
        self.assertEqual(result["top_unsupported"], [
            {"opcode": "wgmma.fence", "count": 3}, {"opcode": "st.async.b32", "count": 1},
        ])
        self.assertEqual(result["dangerous_hits"], [
            {"opcode": "wgmma.fence", "count": 2, "kernel": "a"},
            {"opcode": "st.async.b32", "count": 1, "kernel": "b"},
            {"opcode": "wgmma.fence", "count": 1, "kernel": "b"},
        ])

    def test_multiline_declarations_and_compact_headers(self):
        text = """\ufeff.version 8.0 .target sm_86 .address_size 64 .visible .entry one() { ret; }
.visible .global .align 8 .u64
   pointers[] =
   {item1, item2};
.visible
.entry two() {
    .reg .b32
        r1, r2;
    add.u32 r1, r2, 1;
}
.entry no_body()"""
        result = ptx.analyze_ptx(text)
        self.assertEqual(result["kernels"], [
            {"name": "one", "line": 1, "stmt_count": 1, "opcodes": {"ret": 1}},
            {"name": "two", "line": 6, "stmt_count": 1, "opcodes": {"add.u32": 1}},
        ])
        self.assertEqual(result["opcode_counts"], {"ret": 1, "add.u32": 1})


class PtxPolicyTests(unittest.TestCase):
    def test_default_prefix_boundaries(self):
        cases = {
            "supported_basic": ("fma.rn.f32", "shfl.sync.down", "shfl.idx", "bar.sync",
                                "bar.warp.sync", "barrier.sync.aligned", "st.global.u64"),
            "emulated_or_partial": ("mma.sync.aligned", "dp4a.s32.s32"),
            "review_needed": ("bar.arrive", "barrier.unknown", "bar.syncx", "mma.sp",
                              "atom.global", "red", "cp.async", "vote.sync", "redux.sync",
                              "cp.async.bulk_extra", "wgmma2", "addc", "unknown.op"),
            "unsupported_dangerous": ("wgmma", "cp.async.bulk.tensor", "mbarrier.init",
                                      "tensormap", "griddepcontrol", "setmaxnreg", "cluster",
                                      "mapa", "st.async.u32", "discard.global.L2"),
        }
        for bucket, opcodes in cases.items():
            for opcode in opcodes:
                with self.subTest(opcode=opcode):
                    summary = ptx.analyze_ptx(opcode + ";")["bucket_summary"]
                    self.assertEqual(summary[bucket], 1)
                    self.assertEqual(sum(summary.values()), 1)

    def test_policy_replaces_one_bucket(self):
        policy = {"supported_basic": ["custom", "wgmma"]}
        text = "custom.x; wgmma; mov.u32; cp.async.bulk; dp4a;"
        self.assertEqual(ptx.analyze_ptx(text, policy)["bucket_summary"], {
            "supported_basic": 2, "emulated_or_partial": 1,
            "review_needed": 1, "unsupported_dangerous": 1,
        })
        self.assertEqual(ptx.analyze_ptx(text)["bucket_summary"]["unsupported_dangerous"], 2)

    def test_policy_precedence_and_ties(self):
        policy = {"unsupported_dangerous": ["custom", "other"],
                  "supported_basic": ["custom", "custom.safe"]}
        result = ptx.analyze_ptx("other; custom.safe.u32; custom.unknown;", policy)
        self.assertEqual(result["bucket_summary"], {
            "supported_basic": 1, "emulated_or_partial": 0,
            "review_needed": 0, "unsupported_dangerous": 2,
        })
        self.assertEqual(result["top_unsupported"], [
            {"opcode": "custom.unknown", "count": 1}, {"opcode": "other", "count": 1},
        ])
        with self.assertRaises(ValueError):
            ptx.analyze_ptx("ret;", {"bad_bucket": ["mov"]})


class PtxCorpusTests(unittest.TestCase):
    def run_cli(self, source, *args):
        return subprocess.run(
            [sys.executable, "-B", TOOLS / "ptx_gap_report.py", source, *args],
            capture_output=True, timeout=30,
        )

    def test_recursive_report_determinism_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = root / "a"
            clean.mkdir()
            first = clean / "核.ptx"
            first.write_text(".entry ok() { mov.u32; atom.add; mma.sync; ret; }", encoding="utf-8")
            second = root / "b.ptx"
            second.write_bytes(b"// \xff\n.entry k { st.async.u32; atom.add; st.async.u32; ret; }")
            third = root / "z.ptx"
            third.write_text("vote.sync; cp.async.bulk.tensor;", encoding="utf-8")
            output = root / "ptx_gap_report.json"
            report = ptx.write_gap_report(root, output)
            before = output.read_bytes()
            self.assertEqual(json.loads(before), report)
            self.assertIn("核.ptx".encode(), before)
            self.assertEqual(report["format_version"], 1)
            self.assertEqual(report["file_count"], 3)
            self.assertEqual([f["path"] for f in report["files"]], ["a/核.ptx", "b.ptx", "z.ptx"])
            self.assertEqual(report["total_statements"], 10)
            self.assertEqual(report["bucket_summary"], {
                "supported_basic": 3, "emulated_or_partial": 1,
                "review_needed": 3, "unsupported_dangerous": 3,
            })
            self.assertEqual(report["opcode_counts"], {
                "mov.u32": 1, "atom.add": 2, "mma.sync": 1, "ret": 2,
                "st.async.u32": 2, "vote.sync": 1, "cp.async.bulk.tensor": 1,
            })
            self.assertEqual(report["top_review_needed"], [
                {"opcode": "atom.add", "count": 2}, {"opcode": "vote.sync", "count": 1},
            ])
            self.assertEqual(report["top_unsupported_dangerous"], [
                {"opcode": "st.async.u32", "count": 2},
                {"opcode": "cp.async.bulk.tensor", "count": 1},
            ])
            self.assertEqual(ptx.diff_corpus([third, second, first]), report)
            ptx.write_gap_report(root, output)
            self.assertEqual(output.read_bytes(), before)
            danger = self.run_cli(root, "--fail-on-dangerous")
            self.assertEqual(danger.returncode, 3, danger.stderr)
            self.assertEqual(danger.stdout, before)
            ok = self.run_cli(clean, "--fail-on-dangerous", "--json", output)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(ok.stdout, b"")
            self.assertEqual(json.loads(output.read_bytes()), ptx.diff_corpus([first]))
            single = self.run_cli(second)
            self.assertEqual(single.returncode, 0, single.stderr)
            self.assertEqual(json.loads(single.stdout), ptx.diff_corpus([second]))

    def test_empty_corpus(self):
        report = ptx.diff_corpus([])
        self.assertEqual(report["files"], [])
        self.assertEqual(report["total_statements"], 0)
        self.assertEqual(report["opcode_counts"], {})
        self.assertEqual(list(report["bucket_summary"].values()), [0, 0, 0, 0])

    def test_nested_only_corpus_with_custom_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "sub"
            nested.mkdir()
            (nested / "code.ptx").write_text("custom.x; custom.x; ret;", encoding="utf-8")
            policy = {"unsupported_dangerous": ["custom"]}
            report = ptx.write_gap_report(root, root / "out.json", policy)
            self.assertEqual(report["files"][0]["path"], "sub/code.ptx")
            self.assertEqual(report["bucket_summary"]["unsupported_dangerous"], 2)
            self.assertEqual(report["files"][0]["dangerous_hits"], [
                {"opcode": "custom.x", "count": 2, "kernel": "__global__"},
            ])


class PtxBoundaryTests(unittest.TestCase):
    def test_preprocessor_lines_keep_both_branches(self):
        text = (
            "  #if ENABLE_FAST\r\n"
            ".entry fast() {\r\n"
            "  #if HAS_ASYNC\r\n"
            "  cp.async.bulk.tensor;\r\n"
            "  #else\r\n"
            "  ld.global.u32 %r, [%rd];\r\n"
            "  #endif\r\n"
            "  ret;\r\n"
            "}\r\n"
            "#else\r\n"
            ".entry slow() { nop; }\r\n"
            "#endif"
        )
        self.assertEqual(ptx.split_ptx_statements(text), [
            (".entry fast()", 2), ("cp.async.bulk.tensor;", 4),
            ("ld.global.u32 %r, [%rd];", 6), ("ret;", 8),
            (".entry slow()", 11), ("nop;", 11),
        ])
        result = ptx.analyze_ptx(text)
        self.assertEqual(result["kernels"], [
            {"name": "fast", "line": 2, "stmt_count": 3,
             "opcodes": {"cp.async.bulk.tensor": 1, "ld.global.u32": 1, "ret": 1}},
            {"name": "slow", "line": 11, "stmt_count": 1, "opcodes": {"nop": 1}},
        ])
        self.assertEqual(result["dangerous_hits"], [
            {"kernel": "fast", "opcode": "cp.async.bulk.tensor", "count": 1},
        ])

    def test_preprocessor_macros_do_not_supply_metadata_or_instructions(self):
        text = (
            "\ufeff#define TARGET .target sm_50\r\n"
            "/* comment */ #define FAKE .entry hidden() { \\\r\n"
            "   wgmma.fence; } .version 1.0 .address_size 32\r\n"
            ".target sm_86\r\n"
            '.pragma "keep #if and //";\r\n'
            ".entry visible() { ret; }"
        )
        self.assertEqual(ptx.extract_ptx_metadata(text), {
            "version": None, "targets": ["sm_86"], "address_size": None,
        })
        self.assertIn(('.pragma "keep #if and //";', 5), ptx.split_ptx_statements(text))
        result = ptx.analyze_ptx(text)
        self.assertEqual(result["targets"], ["sm_86"])
        self.assertEqual(result["kernels"], [
            {"name": "visible", "line": 6, "stmt_count": 1, "opcodes": {"ret": 1}},
        ])

    def test_literal_hash_and_unevaluated_conditions(self):
        pragma = '.pragma "first line\n#if quoted\nlast line";'
        text = pragma + "\n#if 0\nwgmma.fence;\n#elif 1\nnop;\n#else\nret;\n#endif"
        self.assertEqual(ptx.split_ptx_statements(text), [
            (pragma, 1), ("wgmma.fence;", 5), ("nop;", 7), ("ret;", 9),
        ])
        result = ptx.analyze_ptx(text)
        self.assertEqual(result["opcode_counts"], {"wgmma.fence": 1, "nop": 1, "ret": 1})
        self.assertEqual(result["bucket_summary"]["unsupported_dangerous"], 1)

    def test_crlf_without_final_newline(self):
        text = "// header\r\n/* block\r\n*/ .entry k {\r\n BB1: ret;\r\n}\r\nnop;"
        self.assertFalse(text.endswith("\n"))
        self.assertEqual(ptx.split_ptx_statements(text), [
            (".entry k", 3), ("BB1:", 4), ("ret;", 4), ("nop;", 6),
        ])
        self.assertEqual(ptx.analyze_ptx(text)["kernels"], [
            {"name": "__global__", "line": 6, "stmt_count": 1, "opcodes": {"nop": 1}},
            {"name": "k", "line": 3, "stmt_count": 1, "opcodes": {"ret": 1}},
        ])

    def test_empty_and_comment_only_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "empty.ptx").write_bytes(b"")
            (root / "comments.ptx").write_bytes(
                b"/* .version 7.8 .entry phantom { wgmma.fence; } */\r\n// .target sm_80"
            )
            report = ptx.write_gap_report(root, root / "report.json")
            self.assertEqual(report["file_count"], 2)
            self.assertEqual(report["total_statements"], 0)
            self.assertEqual(report["opcode_counts"], {})
            for item in report["files"]:
                with self.subTest(path=item["path"]):
                    self.assertIsNone(item["version"])
                    self.assertEqual(item["targets"], [])
                    self.assertEqual(item["kernels"], [])
                    self.assertEqual(item["opcode_counts"], {})
                    self.assertEqual(item["dangerous_hits"], [])
                    self.assertEqual(sum(item["bucket_summary"].values()), 0)

    def test_duplicate_names_and_adjacent_entries(self):
        text = ".entry k(){ ret; }.entry k { nop; ret; } .visible .entry last(){ exit; }"
        result = ptx.analyze_ptx(text)
        self.assertEqual(result["kernels"], [
            {"name": "k", "line": 1, "stmt_count": 1, "opcodes": {"ret": 1}},
            {"name": "k", "line": 1, "stmt_count": 2, "opcodes": {"nop": 1, "ret": 1}},
            {"name": "last", "line": 1, "stmt_count": 1, "opcodes": {"exit": 1}},
        ])
        self.assertEqual(result["opcode_counts"], {"ret": 2, "nop": 1, "exit": 1})

    def test_predicated_vector_load_modifiers(self):
        stmt = "\t@%p1 @!%p2\tld.global.nc.v2.u32 {%r1, %r2}, [%rd];"
        self.assertEqual(ptx.classify_opcode(stmt), "ld.global.nc.v2.u32")
        result = ptx.analyze_ptx(".entry read() {" + stmt + "}")
        self.assertEqual(result["opcode_counts"], {"ld.global.nc.v2.u32": 1})
        self.assertEqual(result["bucket_summary"]["supported_basic"], 1)

    def test_ten_thousand_instruction_lines(self):
        instruction = "  @!%p2 ld.global.nc.v2.u32 {%r1, %r2}, [%rd]; // vector load\n"
        text = ".entry large() {\n" + instruction * 10_000 + "}"
        start = time.perf_counter()
        result = ptx.analyze_ptx(text)
        elapsed = time.perf_counter() - start
        self.assertEqual(result["opcode_counts"], {"ld.global.nc.v2.u32": 10_000})
        self.assertEqual(result["kernels"][0]["stmt_count"], 10_000)
        self.assertEqual(result["bucket_summary"]["supported_basic"], 10_000)
        self.assertLess(elapsed, 3.0)


class CalibratedSourceAlignedBucketTests(unittest.TestCase):
    def test_verified_supported_forms_land_in_supported_basic(self):
        import importlib.util as iu
        spec = iu.spec_from_file_location("ptx_gap_mod_cal", Path(__file__).resolve().parents[2] / "tools" / "ptx_gap_report.py")
        mod = iu.module_from_spec(spec)
        import sys as _s
        _s.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        tab = mod._prefix_table(None)
        supported_examples = [
            "sqrt.approx.ftz.f32", "sqrt.rn.f32", "ex2.approx.ftz.f32", "rsqrt.approx.ftz.f32",
            "rcp.approx.ftz.f32", "lg2.approx.ftz.f32", "sin.approx.ftz.f32", "cos.approx.ftz.f32",
            "tanh.approx.f32", "shf.l.wrap.b32", "shf.r.clamp.b32", "brev.b32", "brev.b64",
            "bfi.b32", "bfi.b64", "popc.b32", "popc.b64", "clz.b32", "clz.b64",
            "bfe.u32", "bfe.s32", "prmt.b32", "cvta.global.u64", "cvta.local.u64",
            "cvta.to.global.u64", "cvta.to.local.u64", "cvta.to.shared.u64",
            "atom.global.add.f32", "atom.global.add.u32", "red.global.add.f32",
            "ldmatrix.sync.aligned.m8n8.x4.b16", "ldmatrix.sync.aligned.m8n8.x4.trans.b16",
            "cp.async.cg.shared.global.L2::64B", "cp.async.ca.shared.global", "cp.async.commit_group",
            "cp.async.wait_group", "cp.async.wait_all",
        ]
        for op in supported_examples:
            with self.subTest(op=op):
                self.assertEqual(mod._bucket(op, tab), "supported_basic")

    def test_restricted_or_unverified_forms_stay_review_or_dangerous(self):
        import importlib.util as iu
        spec = iu.spec_from_file_location("ptx_gap_mod_cal2", Path(__file__).resolve().parents[2] / "tools" / "ptx_gap_report.py")
        mod = iu.module_from_spec(spec)
        import sys as _s
        _s.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        tab = mod._prefix_table(None)
        for op in (
            "cvta.to.shared::cluster.u64", "cvta.shared::cluster.u64", "bfe.u64", "bfind.b32",
            "atom.shared.sub.f16", "atom.global.exch.b32.extra", "ldmatrix.sync.aligned.m16n8.x4.b16",
            "call.uni", "trap", "cp.async", "cp.async.bulk_extra", "cp.async.commit_group_extra",
        ):
            with self.subTest(op=op):
                self.assertEqual(mod._bucket(op, tab), "review_needed")
        self.assertEqual(mod._bucket("cp.async.bulk.tensor.shared.global", tab), "unsupported_dangerous")


if __name__ == "__main__":
    unittest.main()
