"""Negative diagnostics, malformed-input safety, and entry isolation tests for cuda_a770_ptx.dll."""

import os
from pathlib import Path
import subprocess
import sys
import unittest

try:
    from .ptx_test_common import HEADER, ROOT, Ptx, isolated_cache_dir, kernel
except ImportError:
    from ptx_test_common import HEADER, ROOT, Ptx, isolated_cache_dir, kernel


# Each entry: (instruction_source, expected_reason_substring, expected_opcode_substring).
# Every entry fits on one line well inside the 240-byte diagnostic excerpt limit.
UNSUPPORTED = {
    # Unknown and unimplemented compute / sync opcodes
    "unknown_pred_op": ("@!%p1 foobar.bogus %r1, %r2;", "unsupported opcode", "foobar.bogus"),
    "wgmma_fence": ("wgmma.fence.sync.aligned;", "unsupported opcode", "wgmma.fence.sync.aligned"),
    "mbarrier_init": ("mbarrier.init.shared.b64 [%r1], %r2;", "mbarrier.init.shared.b64", "mbarrier.init"),
    "match_any": ("match.any.sync.b32 %r1, %r2, 0xffffffff;", "match.any.sync.b32", "match.any.sync.b32"),
    "movmatrix": ("movmatrix.sync.aligned.m8n8.trans.b16 %r1, %r2;", "movmatrix.sync.aligned", "movmatrix"),
    "elect_sync": ("elect.sync %r1|%p1, 0xffffffff;", "elect.sync", "elect.sync"),

    # mma shapes / types / layouts / tuple sizes not implemented by helpers
    "mma_tf32_k8": ("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%f1,%f2,%f3,%f4},"
                    " {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%f1,%f2,%f3,%f4};",
                    "unsupported mma shape", "mma.sync.aligned.m16n8k8"),
    "mma_tf32_k4": ("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 {%f1,%f2}, {%r1,%r2}, {%r3,%r4}, {%f1,%f2};",
                    "unsupported mma shape", "mma.sync.aligned.m16n8k4"),
    "mma_wrong_layout": ("mma.sync.aligned.m16n8k16.col.row.f32.f16.f16.f32 {%f1,%f2,%f3,%f4},"
                         " {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%f1,%f2,%f3,%f4};",
                         "unsupported mma shape", "col.row"),
    "mma_short_tuple": ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1}, {%r1}, {%r2}, {%f2};",
                        "operand tuple", "mma.sync.aligned"),

    # ldmatrix unsupported shape / tuple mismatch
    "ldmatrix_shape": ("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%r1,%r2}, [%rd1];",
                       "ldmatrix shape", "ldmatrix.sync.aligned.m16n16"),
    "ldmatrix_short_tuple": ("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r1}, [%rd1];",
                             "ldmatrix operands", "ldmatrix.sync.aligned"),

    # TMA bulk copies, mbarrier-based async completion
    "cp_async_bulk": ("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%rd1], [%rd2], 16, [%rd3];",
                      "unsupported copy modifier bulk", "cp.async.bulk"),
    "cp_reduce_async_bulk": ("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%rd1], [%rd2], %r1;",
                             "unsupported copy modifier reduce", "cp.reduce.async.bulk"),
    "cp_bulk_commit": ("cp.async.bulk.commit_group;", "unsupported copy modifier bulk", "cp.async.bulk.commit_group"),
    "cp_bulk_wait": ("cp.async.bulk.wait_group 0;", "unsupported copy modifier bulk", "cp.async.bulk.wait_group"),
    "cp_async_mbarrier": ("cp.async.mbarrier.arrive.b64 [%rd1];", "unsupported copy modifier mbarrier",
                          "cp.async.mbarrier.arrive"),
    "cp_async_missing_cacg": ("cp.async.shared.global [%r1], [%rd1], 16;", "unsupported copy form", "cp.async"),

    # Non-simple barriers (arrive / reduction) cannot be approximated by CTA barrier
    "bar_arrive": ("bar.arrive 0, 32;", "unsupported barrier form", "bar.arrive"),
    "barrier_arrive": ("barrier.arrive 1, 32;", "unsupported barrier form", "barrier.arrive"),
    "bar_red_or": ("bar.red.or.pred %p1, 0, %p2;", "unsupported barrier form", "bar.red.or.pred"),

    # Proxy fences and unsupported fence scopes
    "fence_proxy": ("fence.proxy.async;", "unsupported fence", "fence.proxy.async"),
    "fence_proxy_tensormap": ("fence.proxy.tensormap::generic.acquire.gpu [%rd1];", "unsupported fence", "fence.proxy"),
    "fence_cluster": ("fence.sc.cluster;", "unsupported fence", "fence.sc.cluster"),
    "membar_bad_level": ("membar.bogus;", "unsupported fence", "membar.bogus"),

    # Cluster address space / cluster scope / atomics not supported
    "store_cluster_space": ("st.shared::cluster.u32 [%rd1], %r1;", "state space modifier shared::cluster",
                            "st.shared::cluster"),
    "ld_shared_cluster": ("ld.shared::cluster.u32 %r1, [%rd1];", "state space modifier shared::cluster",
                          "ld.shared::cluster"),
    "cvta_cluster": ("cvta.to.shared::cluster.u64 %rd2, %rd1;", "cluster address conversion", "cvta.to.shared::cluster"),
    "atom_cluster_scope": ("atom.acq_rel.cluster.global.add.u32 %r1, [%rd1], %r2;", "modifier cluster",
                           "atom.acq_rel.cluster"),

    # Atomic unsupported operations, types, vector forms, arity
    "atom_unknown_op": ("atom.global.bogus.u32 %r1, [%rd1], %r2;", "unsupported atomic operation", "atom.global.bogus"),
    "atom_missing_op": ("atom.global.u32 %r1, [%rd1], %r2;", "atomic operation", "atom.global.u32"),
    "atom_f64_add": ("atom.global.add.f64 %d1, [%rd1], %d2;", "unsupported atomic type", "atom.global.add.f64"),
    "atom_f16_min": ("atom.global.min.noftz.f16 %h1, [%rd1], %h2;", "atomic operation for f16", "atom.global.min"),
    "atom_f32_cas": ("atom.global.cas.f32 %f1, [%rd1], %f2, %f3;", "atomic operation for f32", "atom.global.cas.f32"),
    "atom_short_operands": ("atom.global.add.u32 %r1, [%rd1];", "invalid atomic operands", "atom.global.add.u32"),
    "atom_cas_missing_val": ("atom.global.cas.b32 %r1, [%rd1], %r2;", "invalid atomic operands", "atom.global.cas.b32"),
    "red_cas_invalid": ("red.global.cas.b32 [%rd1], %r1, %r2;", "invalid atomic operands", "red.global.cas.b32"),
    "atom_vector_v2": ("atom.global.add.v2.f32 {%f1,%f2}, [%rd1], %f2;", "access width v2", "atom.global.add.v2"),

    # Load/store unsupported widths, tuple mismatches, unresolved symbols/parameters
    "load_b128": ("ld.global.b128 %r1, [%rd1];", "access width b128", "ld.global.b128"),
    "load_v16": ("ld.global.v16.u32 {%r1,%r2,%r3,%r4}, [%rd1];", "access width v16", "ld.global.v16"),
    "load_vector_width_mismatch": ("ld.global.v4.b32 {%r1,%r2}, [%rd1];", "vector width", "ld.global.v4.b32"),
    "load_scalar_tuple": ("ld.global.u32 {%r1}, [%rd1];", "vector width", "ld.global.u32"),
    "ld_param_missing": ("ld.param.u32 %r1, [missing];", "unresolved parameter missing", "ld.param.u32"),
    "ld_symbol_missing": ("ld.global.u32 %r1, [missing_sym];", "unresolved memory symbol missing_sym",
                          "ld.global.u32"),
    "ld_sink_discard": ("ld.global.u32 _, [%rd1];", "vector width", "ld.global.u32"),

    # Unsupported conversions (FP8 packed, multi-operand cvt.pack)
    "cvt_fp8_e4m3": ("cvt.rn.satfinite.e4m3x2.f32 %h1, %f1, %f2;", "unsupported conversion types",
                     "cvt.rn.satfinite.e4m3x2"),
    "cvt_fp8_e5m2": ("cvt.rn.f16x2.e5m2x2 %r1, %r2;", "unsupported conversion types", "cvt.rn.f16x2.e5m2x2"),
    "cvt_pack_multi": ("cvt.pack.sat.u8.s32.b32 %r1, %r2, %r3, %r4;", "unsupported conversion types", "cvt.pack"),

    # Invalid comparison, vote, reduction, 24-bit mul and branch operands
    "setp_unknown_cmp": ("setp.bogus.s32 %p1, %r1, %r2;", "unsupported comparison operation", "setp.bogus.s32"),
    "vote_unknown": ("vote.sync.bogus.pred %p1, %p2, 0xffffffff;", "unsupported vote operation", "vote.sync.bogus"),
    "redux_unknown": ("redux.sync.bogus.s32 %r1, %r2, 0xffffffff;", "unsupported reduction operation",
                      "redux.sync.bogus"),
    "mul24_bare_type": ("mul24.u32 %r1, %r2, %r3;", "24-bit multiply form", "mul24.u32"),
    "mad24_sat_lo": ("mad24.lo.sat.s32 %r1, %r2, %r3, %r4;", "24-bit multiply form", "mad24.lo.sat.s32"),
    "bra_indirect_reg": ("bra.uni %rd1;", "invalid branch target", "bra.uni"),
}


MALFORMED = {
    "null": (None, "ptx_text is null"),
    "empty": (b"", "Empty PTX"),
    "comment_only": (b"// .entry fake() {}\n/* more */", "No .entry or .func"),
    "unclosed_body": (kernel("mov.u32 %r1, 42;").rsplit(b"}", 1)[0], "unclosed PTX function body"),
    "unclosed_block": (kernel("{ { ret;")[:-2], "unclosed PTX block"),
    "unknown_character": (kernel("?;"), "expected a PTX opcode"),
    "missing_semicolon": (kernel("mov.u32 %r1, 42"), "missing ';'"),
    "broken_params": (b".entry bad(.param .u64 ptr !) { ret; }", "invalid function parameter"),
    "broken_predicate": (kernel("@!;"), "expected a predicate register"),
    "too_deep": (kernel("{" * 512 + "ret;" + "}" * 512), "nesting exceeds"),
    "missing_close_bracket": (kernel("ld.global.u32 %r1, [%rd1;"), "invalid operand"),
    "bad_pred_pair": (kernel("setp.eq.u32 %p1|123, %r1, %r2;"), "invalid operand"),
    "broken_mem_offset": (kernel("ld.global.u32 %r1, [%rd1 +];"), "invalid operand"),
    "trailing_junk_operand": (kernel("mov.u32 %r1, %r2 ?;"), "malformed instruction"),
    "unclosed_call_args": (kernel("call.uni leaf, ("), "unclosed PTX function body"),
}


def rejection_case(body, reason, opcode):
    def test(self):
        self.assertLessEqual(len(body.encode()), 220, "test line must fit full excerpt")
        rc, ocl, error = self.ptx.translate(kernel(body))
        self.assertEqual(rc, -1, f"expected failure, got success for {body}")
        self.assertEqual(ocl, b"")
        self.assertTrue(error)
        self.assertIn("kernel 'probe', line 11:", error)
        self.assertIn(reason, error)
        self.assertIn(opcode, error)
        self.assertIn(body, error)
    return test


def malformed_case(name):
    def test(self):
        child = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--malformed", name],
            capture_output=True, text=True, timeout=30, cwd=str(ROOT), env=os.environ.copy(),
        )
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
    return test


class PtxDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ptx = Ptx()

    def test_mixed_newlines_and_original_diagnostic(self):
        valid = kernel("mov.u32 %r1, 42;").replace(b".target sm_86\n", b".target sm_86\r\n")
        bad = valid.replace(b"mov.u32 %r1, 42;", b"@!%p1 foobar.bogus %r1, %r2; // original comment")
        rc, ocl, error = self.ptx.translate(bad)
        self.assertEqual(rc, -1)
        self.assertEqual(ocl, b"")
        self.assertIn("kernel 'probe', line 11", error)
        self.assertIn("@!%p1 foobar.bogus %r1, %r2; // original comment", error)
        self.assertIn("foobar.bogus", error)

    def test_diagnostic_indented_nested_block_line_number(self):
        lines = [
            ".version 8.0",
            ".target sm_86",
            ".address_size 64",
            ".visible .entry deep_k() {",
            "    .reg .b32 %r1;",
            "    {",
            "        {",
            "            mov.u32 %r1, 1;",
            "        }",
            "    }",
            "    {",
            "        @%p1 wgmma.fence.sync.aligned; // trailing marker",
            "        ret;",
            "    }",
            "}",
            "",
        ]
        # %p1 undeclared here: declare it on line 5.
        lines[4] = "    .reg .b32 %r1; .reg .pred %p1;"
        rc, ocl, error = self.ptx.translate("\n".join(lines).encode())
        self.assertEqual(rc, -1)
        self.assertEqual(ocl, b"")
        self.assertIn("line 12:", error)
        self.assertIn("wgmma.fence.sync.aligned;", error)
        self.assertIn("trailing marker", error)

    def test_diagnostic_long_line_truncation_safe(self):
        prefix = "mov.u32 %r1, %r2; " * 40 + "unknown_long_line_op %r1;" + " " + "x" * 300
        ptx = kernel(prefix)
        rc, _, error = self.ptx.translate(ptx)
        self.assertEqual(rc, -1)
        self.assertTrue(error)
        self.assertIn("kernel 'probe', line 11:", error)
        self.assertIn("...", error)

    def test_compile_entry_isolation_and_whole_module_failure(self):
        module = (HEADER + ".visible .entry good() { ret; }\n"
                  ".visible .entry bad() { foobar.bogus; ret; }\n").encode()
        with isolated_cache_dir("isolation") as cdir:
            rc, count, size, hit, error, ocl_src = self.ptx.compile(module, b"good")
            self.assertEqual(rc, 0, error)
            self.assertEqual(count, 1)
            self.assertGreater(size, 0)
            self.assertIn("good", ocl_src)

            cache_before = len(list(cdir.glob("*.a770bin")))
            self.assertGreaterEqual(cache_before, 1)
            for entry in (None, b"bad"):
                with self.subTest(entry=entry):
                    rc, count, size, hit, error, ocl_src = self.ptx.compile(module, entry)
                    self.assertEqual(rc, -4, error)
                    self.assertEqual(size, 0)
                    self.assertIn("kernel 'bad'", error)
                    self.assertIn("line ", error)
                    self.assertIn("foobar.bogus", error)
            self.assertEqual(len(list(cdir.glob("*.a770bin"))), cache_before)

        rc, sliced, error = self.ptx.slice(module, b"good")
        self.assertEqual(rc, 0, error)
        rc, ocl, error = self.ptx.translate(sliced)
        self.assertEqual(rc, 0, error)
        self.assertIn(b"good", ocl)

    def test_compile_reachable_helper_diagnostic(self):
        module = (HEADER + ".func broken() { wgmma.fence.sync.aligned; ret; }\n"
                  ".visible .entry caller() { call.uni broken, (); ret; }\n"
                  ".visible .entry other_ok() { ret; }\n").encode()
        with isolated_cache_dir("helper_diag"):
            rc, _, _, _, error, _ = self.ptx.compile(module, b"caller")
            self.assertEqual(rc, -4, error)
            self.assertIn("for 'caller'", error)
            self.assertIn("function 'broken', line", error)
            self.assertIn("wgmma.fence.sync.aligned;", error)

            rc, _, _, _, error, _ = self.ptx.compile(module, b"other_ok")
            self.assertEqual(rc, 0, error)

    def test_dangerous_ops_rejected_before_ocloc_no_cache_poison(self):
        tf32_body = ("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%f1,%f2,%f3,%f4},"
                     " {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%f1,%f2,%f3,%f4};")
        cases = [
            ("tf32_k", kernel(tf32_body, name="tf32_k"), "m16n8k8"),
            ("bulk_k", kernel("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd1], [%rd2], 16, [%rd3];",
                              name="bulk_k"), "cp.async.bulk"),
            ("atom_f64_k", kernel("atom.global.add.f64 %d1, [%rd1], %d2;", name="atom_f64_k"), "atom.global.add.f64"),
        ]
        with isolated_cache_dir("pre_ocloc_reject") as cdir:
            self.assertEqual(len(list(cdir.glob("*.a770bin"))), 0)
            for name, ptx, op in cases:
                entry = name.encode()
                rc, _, size, _, error, _ = self.ptx.compile(ptx, entry)
                self.assertEqual(rc, -4, f"{name}: {error}")
                self.assertEqual(size, 0)
                self.assertTrue(error)
                self.assertIn("translation failed", error)
                self.assertNotIn("ocloc failed", error)
                self.assertIn("line ", error)
                self.assertIn(op, error)

                rc, _, _, _, error_img, _ = self.ptx.compile(ptx, entry=None)
                self.assertEqual(rc, -4, f"{name} image: {error_img}")
                self.assertIn("PTX translation failed:", error_img)
                self.assertIn(op, error_img)
            self.assertEqual(len(list(cdir.glob("*.a770bin"))), 0)


for _label, (_body, _reason, _opcode) in UNSUPPORTED.items():
    setattr(PtxDiagnosticsTests, f"test_reject_{_label}", rejection_case(_body, _reason, _opcode))
for _label in MALFORMED:
    setattr(PtxDiagnosticsTests, f"test_boundary_{_label}", malformed_case(_label))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--malformed":
        _malformed, _expected = MALFORMED[sys.argv[2]]
        _rc, _ocl, _error = Ptx().translate(_malformed)
        if _rc != -1 or _expected not in _error:
            sys.exit(f"expected -1 and {_expected!r}, got {_rc}: {_error}")
    else:
        unittest.main()
