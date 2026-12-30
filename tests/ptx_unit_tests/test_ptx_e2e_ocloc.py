"""End-to-end offline ocloc compilation tests on the A770 ('dg2') target.

These tests compile emitted OpenCL C through in-process ocloc64.dll to native
binaries. ocloc is a CPU compiler; they do not require GPU submission.
"""

import os
import unittest

try:
    from .ptx_test_common import HEADER, Ptx, isolated_cache_dir
except ImportError:
    from ptx_test_common import HEADER, Ptx, isolated_cache_dir


def make_kernel(name, body, params=".param .u64 p0, .param .u64 p1", extra_decls=""):
    decls = (
        ".reg .b32 %r<32>;\n.reg .b64 %rd<16>;\n.reg .f32 %f<32>;\n.reg .f64 %d<16>;\n"
        ".reg .b16 %h<16>;\n.reg .pred %p<16>;\n" + extra_decls
    )
    return (
        HEADER + f".visible .entry {name}({params}) {{\n" + decls
        + "ld.param.u64 %rd1, [p0];\nld.param.u64 %rd2, [p1];\n"
        + body + "\nret;\n}\n"
    ).encode()


E2E_KERNELS = {
    "e2e_vec_fma": make_kernel("e2e_vec_fma",
        "mov.u32 %r1, %tid.x;\n"
        "mul.wide.u32 %rd3, %r1, 4;\n"
        "add.u64 %rd4, %rd1, %rd3;\n"
        "add.u64 %rd5, %rd2, %rd3;\n"
        "ld.global.f32 %f1, [%rd4];\n"
        "ld.global.f32 %f2, [%rd4+64];\n"
        "fma.rn.f32 %f3, %f1, %f2, %f1;\n"
        "st.global.f32 [%rd5], %f3;"),
    "e2e_int_carry_bits": make_kernel("e2e_int_carry_bits",
        "add.cc.u32 %r1, %r2, %r3;\n"
        "addc.u32 %r4, %r5, %r6;\n"
        "sub.cc.u32 %r7, %r1, %r4;\n"
        "subc.u32 %r8, %r7, %r6;\n"
        "mul24.hi.s32 %r9, %r1, %r4;\n"
        "mad24.lo.u32 %r10, %r1, %r4, %r9;\n"
        "lop3.b32 %r11, %r9, %r10, %r8, 0x96;\n"
        "bfe.u32 %r12, %r11, 4, 8;\n"
        "bfi.b32 %r13, %r12, %r11, 8, 4;\n"
        "prmt.b32 %r14, %r13, %r11, 0x1234;\n"
        "popc.b32 %r15, %r14;\n"
        "clz.b32 %r16, %r14;\n"
        "brev.b32 %r17, %r14;\n"
        "shf.r.clamp.b32 %r18, %r17, %r15, %r16;\n"
        "st.global.u32 [%rd1], %r18;"),
    "e2e_fp64_math": make_kernel("e2e_fp64_math",
        "ld.global.f64 %d1, [%rd1];\n"
        "ld.global.f64 %d2, [%rd2];\n"
        "add.rn.f64 %d3, %d1, %d2;\n"
        "mul.rn.f64 %d4, %d3, %d1;\n"
        "fma.rn.f64 %d5, %d4, %d2, %d1;\n"
        "cvt.rn.f32.f64 %f1, %d5;\n"
        "cvt.rn.f64.f32 %d6, %f1;\n"
        "setp.lt.f64 %p1, %d6, %d5;\n"
        "selp.f64 %d7, %d5, %d6, %p1;\n"
        "st.global.f64 [%rd2], %d7;"),
    "e2e_fp16_bf16": make_kernel("e2e_fp16_bf16",
        "ld.global.f32 %f1, [%rd1];\n"
        "cvt.rn.f16.f32 %h1, %f1;\n"
        "cvt.f32.f16 %f2, %h1;\n"
        "cvt.rn.bf16.f32 %h2, %f1;\n"
        "cvt.f32.bf16 %f3, %h2;\n"
        "fma.rn.f16 %h3, %h1, %h1, %h1;\n"
        "mov.b32 %r1, { %h1, %h3 };\n"
        "add.f16x2 %r2, %r1, %r1;\n"
        "cvt.rn.f16x2.f32 %r3, %f2, %f3;\n"
        "st.global.u32 [%rd1], %r2;\n"
        "st.global.u32 [%rd2], %r3;"),
    "e2e_shared_atomics_fences": make_kernel("e2e_shared_atomics_fences",
        ".reg .b32 %sh_off;\n"
        "mov.u32 %sh_off, sbuf;\n"
        "mov.u32 %r1, %tid.x;\n"
        "st.shared.u32 [%sh_off], %r1;\n"
        "bar.sync 0;\n"
        "ld.shared.u32 %r2, [%sh_off];\n"
        "atom.global.add.u32 %r3, [%rd1], %r2;\n"
        "red.global.add.u32 [%rd2], %r3;\n"
        "atom.global.add.f32 %f1, [%rd1], %f2;\n"
        "atom.global.add.noftz.f16 %h1, [%rd1], %h2;\n"
        "atom.global.add.u64 %rd3, [%rd1], %rd4;\n"
        "atom.acq_rel.gpu.global.cas.b32 %r4, [%rd2], %r3, %r5;\n"
        "membar.gl;\n"
        "fence.acq_rel.gpu;",
        extra_decls=".shared .align 16 .u32 sbuf[16];\n"),
    "e2e_warp_ops": make_kernel("e2e_warp_ops",
        "mov.u32 %r1, %laneid;\n"
        "shfl.sync.bfly.b32 %r2|%p1, %r1, 16, 31, 0xffffffff;\n"
        "shfl.sync.idx.b32 %r3, %r2, %r1, 31, 0xffffffff;\n"
        "shfl.sync.up.b32 %r4, %r3, 1, 31, 0xffffffff;\n"
        "shfl.sync.down.b32 %r5, %r4, 1, 0, 0xffffffff;\n"
        "vote.sync.ballot.b32 %r6, %p1, 0xffffffff;\n"
        "vote.sync.any.pred %p2, %p1, 0xffffffff;\n"
        "redux.sync.add.u32 %r7, %r5, 0xffffffff;\n"
        "redux.sync.min.s32 %r8, %r7, 0xffffffff;\n"
        "activemask.b32 %r9;\n"
        "bar.warp.sync -1;\n"
        "st.global.u32 [%rd1], %r9;"),
    "e2e_cp_async_and_hints": make_kernel("e2e_cp_async_and_hints",
        "mov.u32 %r1, 128;\n"
        "cvta.to.shared.u32 %r2, %rd1;\n"
        "prefetch.global.L2 [%rd1];\n"
        "prefetchu.L1 [%rd1];\n"
        "createpolicy.fractional.L2::evict_last.b64 %rd3, 1.0;\n"
        "cp.async.cg.shared.global.L2::128B [%r2], [%rd1], 16;\n"
        "cp.async.ca.shared.global [%r2], [%rd1], 8, %p1;\n"
        "cp.async.commit_group;\n"
        "cp.async.wait_group 0;\n"
        "ld.global.L2::cache_hint.u32 %r3, [%rd1], %rd3;\n"
        "st.global.u32 [%rd2], %r3;"),
    "e2e_mma_ldmatrix": make_kernel("e2e_mma_ldmatrix",
        "mov.u32 %r20, %laneid;\n"
        "shl.b32 %r21, %r20, 4;\n"
        "and.b32 %r21, %r21, 240;\n"
        "mov.u32 %r22, smem_m;\n"
        "add.u32 %r22, %r22, %r21;\n"
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r1,%r2}, [%r22];\n"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1,%f2,%f3,%f4},"
        " {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%f1,%f2,%f3,%f4};\n"
        "st.global.f32 [%rd1], %f1;",
        extra_decls=".shared .align 128 .b8 smem_m[1024];\n"),
    "e2e_multifunc_chain": (
        HEADER +
        ".func (.param .u32 ret) leaf_mul(.param .u32 a, .param .u32 b) {\n"
        "    .reg .u32 %t1;\n"
        "    ld.param.u32 %t1, [a];\n"
        "    .reg .u32 %t2;\n"
        "    ld.param.u32 %t2, [b];\n"
        "    mul.lo.u32 %t1, %t1, %t2;\n"
        "    st.param.u32 [ret], %t1;\n"
        "    ret;\n"
        "}\n"
        ".func (.param .u32 ret) mid_plus(.param .u32 a) {\n"
        "    .reg .u32 %t;\n"
        "    .reg .u32 %out;\n"
        "    ld.param.u32 %t, [a];\n"
        "    {\n"
        "        .param .u32 pa;\n"
        "        .param .u32 pb;\n"
        "        st.param.u32 [pa], %t;\n"
        "        st.param.u32 [pb], %t;\n"
        "        call (%out), leaf_mul, (pa, pb);\n"
        "    }\n"
        "    add.u32 %t, %out, 7;\n"
        "    st.param.u32 [ret], %t;\n"
        "    ret;\n"
        "}\n"
        ".visible .entry e2e_multifunc_chain(.param .u64 p0) {\n"
        "    .reg .u64 %rd1;\n"
        "    .reg .u32 %v, %res;\n"
        "    .param .u32 in0;\n"
        "    ld.param.u64 %rd1, [p0];\n"
        "    mov.u32 %v, 6;\n"
        "    st.param.u32 [in0], %v;\n"
        "    call (%res), mid_plus, (in0);\n"
        "    st.global.u32 [%rd1], %res;\n"
        "    ret;\n"
        "}\n"
    ).encode(),
    "e2e_loop_pred_labels": make_kernel("e2e_loop_pred_labels",
        "mov.u32 %r3, 0;\n"
        "mov.u32 %r4, 10;\n"
        "setp.eq.u32 %p3|%p4, %r3, 0;\n"
        "bra $loop_start;\n"
        "$loop_body:\n"
        "mul.lo.u32 %r5, %r3, %r3;\n"
        "add.u32 %r3, %r3, 1;\n"
        "$loop_start:\n"
        "setp.lt.u32 %p1, %r3, %r4;\n"
        "@%p1 bra $loop_body;\n"
        "@!%p1 bra $done_loop;\n"
        "bra $loop_start;\n"
        "$done_loop:\n"
        "st.global.u32 [%rd1], %r5;"),
}


def ocloc_or_skip(testcase, result):
    rc, count, size, hit, message, ocl_src = result
    if rc == -5 and "Failed to load ocloc64.dll" in message:
        testcase.skipTest(message)
    return result


class PtxE2EOclocTests(unittest.TestCase):
    def test_compile_single_entry_10_normal_kernels_and_cache(self):
        with isolated_cache_dir("e2e_ocloc") as cdir:
            ptx = Ptx()
            names = list(E2E_KERNELS)
            self.assertGreaterEqual(len(names), 10)
            for label in names:
                with self.subTest(kernel=label):
                    src = E2E_KERNELS[label]
                    res1 = ocloc_or_skip(self, ptx.compile(src, label.encode()))
                    rc, count, size, hit, message, ocl_src = res1
                    self.assertEqual(rc, 0, f"{label} compile failed: {message}")
                    self.assertEqual(count, 1, ocl_src[:1500])
                    self.assertGreater(size, 0)
                    self.assertFalse(hit, f"{label}: first compile in fresh cache dir must miss")
                    self.assertIn(label, ocl_src)
                    self.assertIn(b"__kernel", ocl_src.encode())

                    res2 = ocloc_or_skip(self, ptx.compile(src, label.encode()))
                    self.assertEqual(res2[0], 0, res2[4])
                    self.assertTrue(res2[3], f"{label}: second identical compile must hit disk cache")
                    self.assertEqual(res2[2], size)

            a770bins = list(cdir.glob("*.a770bin"))
            self.assertEqual(len(a770bins), len(names))

    def test_compile_image_multi_kernel_whole_module(self):
        module = (
            HEADER +
            ".visible .entry img_k0() { ret; }\n"
            ".visible .entry img_k1(.param .u32 x) { .reg .u32 %r1; ld.param.u32 %r1, [x]; add.u32 %r1, %r1, 1; ret; }\n"
            ".visible .entry img_k2() { .reg .u32 %r1; mov.u32 %r1, %tid.x; ret; }\n"
        ).encode()
        with isolated_cache_dir("e2e_image"):
            ptx = Ptx()
            res1 = ocloc_or_skip(self, ptx.compile(module, entry=None))
            self.assertEqual(res1[0], 0, res1[4])
            self.assertEqual(res1[1], 3)
            self.assertGreater(res1[2], 0)
            self.assertFalse(res1[3])
            res2 = ptx.compile(module, entry=None)
            self.assertEqual(res2[0], 0, res2[4])
            self.assertTrue(res2[3])

    def test_cache_dirs_are_independent(self):
        src = make_kernel("dir_k", "st.global.u32 [%rd1], %r1;")
        ptx = Ptx()
        with isolated_cache_dir("dir_a") as dir_a:
            r1 = ocloc_or_skip(self, ptx.compile(src, b"dir_k"))
            self.assertEqual(r1[0], 0, r1[4])
            self.assertFalse(r1[3])
            self.assertEqual(len(list(dir_a.glob("*.a770bin"))), 1)
            self.assertTrue(ptx.compile(src, b"dir_k")[3])
        with isolated_cache_dir("dir_b") as dir_b:
            r2 = ocloc_or_skip(self, ptx.compile(src, b"dir_k"))
            self.assertEqual(r2[0], 0, r2[4])
            self.assertFalse(r2[3])
            self.assertEqual(len(list(dir_b.glob("*.a770bin"))), 1)

    def test_cache_salt_isolates_single_entry_cache(self):
        src = make_kernel("salt_k", "st.global.u32 [%rd1], %r1;")
        ptx = Ptx()
        with isolated_cache_dir("salt") as cdir:
            os.environ["CUDA_A770_CACHE_SALT"] = "salt-alpha"
            r1 = ocloc_or_skip(self, ptx.compile(src, b"salt_k"))
            self.assertEqual(r1[0], 0, r1[4])
            self.assertFalse(r1[3])
            os.environ["CUDA_A770_CACHE_SALT"] = "salt-beta"
            r2 = ocloc_or_skip(self, ptx.compile(src, b"salt_k"))
            self.assertEqual(r2[0], 0, r2[4])
            self.assertFalse(r2[3])
            self.assertEqual(len(list(cdir.glob("*.a770bin"))), 2)
            os.environ["CUDA_A770_CACHE_SALT"] = "salt-alpha"
            r3 = ocloc_or_skip(self, ptx.compile(src, b"salt_k"))
            self.assertEqual(r3[0], 0, r3[4])
            self.assertTrue(r3[3])

    def test_unsupported_ptx_rejected_pre_ocloc(self):
        # Unsupported PTX never reaches ocloc and must return -4 with translation-failed message.
        src = make_kernel("bad_before_ocloc", "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
                          " [%rd1], [%rd2], 16, [%rd3];")
        with isolated_cache_dir("e2e_pre_ocloc") as cdir:
            ptx = Ptx()
            res = ptx.compile(src, b"bad_before_ocloc")
            self.assertEqual(res[0], -4, res[4])
            self.assertIn("PTX single-entry translation failed for 'bad_before_ocloc'", res[4])
            self.assertIn("cp.async.bulk", res[4])
            self.assertIn("line ", res[4])
            self.assertEqual(len(list(cdir.glob("*.a770bin"))), 0)


if __name__ == "__main__":
    unittest.main()
