"""Positive PTX -> OpenCL C compatibility regression tests.

Run from repo root:
    python -B -m unittest discover -s tests/ptx_unit_tests -v
"""

import re
import unittest

try:
    from .ptx_test_common import HEADER, REGS, ROOT, Ptx, kernel
except ImportError:
    from ptx_test_common import HEADER, REGS, ROOT, Ptx, kernel


COMPATIBILITY = {
    # Integer arithmetic and multiply variants
    "add_u32": ("add.u32 %r1, %r2, %r3;", " + "),
    "add_s32": ("add.s32 %r1, %r2, %r3;", " + "),
    "sub_s32": ("sub.s32 %r1, %r2, %r3;", " - "),
    "sub_u64": ("sub.u64 %rd1, %rd2, %rd3;", " - "),
    "add_s64": ("add.s64 %rd1, %rd2, %rd3;", " + "),
    "add_cc": ("add.cc.u32 %r1, %r2, %r3;", "__a770_cc"),
    "addc_cc": ("addc.cc.u32 %r1, %r2, %r3;", "__a770_cc"),
    "subc_cc": ("subc.cc.u32 %r1, %r2, %r3;", "__a770_cc"),
    "mul_lo_s32": ("mul.lo.s32 %r1, %r2, %r3;", " * "),
    "mul_lo_u64": ("mul.lo.u64 %rd1, %rd2, %rd3;", " * "),
    "mul_hi_u32": ("mul.hi.u32 %r1, %r2, %r3;", "mul_hi("),
    "mul_hi_s64": ("mul.hi.s64 %rd1, %rd2, %rd3;", "mul_hi("),
    "mul_wide_s32": ("mul.wide.s32 %rd1, %r2, %r3;", "ulong"),
    "mad_lo_s32": ("mad.lo.s32 %r1, %r2, %r3, %r4;", " * "),
    "mad_hi_u32": ("mad.hi.u32 %r1, %r2, %r3, %r4;", "mul_hi("),
    "madc_lo_u32": ("madc.lo.u32 %r1, %r2, %r3, %r4;", " + "),
    "mul24_lo_u32": ("mul24.lo.u32 %r1, %r2, %r3;", "a770_mul24("),
    "mul24_hi_s32": ("mul24.hi.s32 %r1, %r2, %r3;", "a770_mul24("),
    "mad24_lo_u32": ("mad24.lo.u32 %r1, %r2, %r3, %r4;", "a770_mul24("),
    "mad24_hi_sat_s32": ("mad24.hi.sat.s32 %r1, %r2, %r3, %r4;", "add_sat("),
    "div_u32": ("div.u32 %r1, %r2, %r3;", " / "),
    "rem_s32": ("rem.s32 %r1, %r2, %r3;", " % "),
    "div_approx_f32": ("div.approx.ftz.f32 %f1, %f2, %f3;", " / "),
    "abs_s32": ("abs.s32 %r1, %r2;", "abs("),
    "neg_s32": ("neg.s32 %r1, %r2;", "-"),
    "min_s32": ("min.s32 %r1, %r2, %r3;", "min("),
    "max_u64": ("max.u64 %rd1, %rd2, %rd3;", "max("),

    # FP32 arithmetic / transcendental / math
    "add_f32": ("add.rn.f32 %f1, %f2, %f3;", " + "),
    "add_f32_ftz_sat": ("add.ftz.sat.f32 %f1, %f2, %f3;", "clamp("),
    "sub_f32": ("sub.f32 %f1, %f2, %f3;", " - "),
    "mul_f32": ("mul.f32 %f1, %f2, %f3;", " * "),
    "mul_f32_sat": ("mul.sat.f32 %f1, %f2, %f3;", "clamp("),
    "fma_f32": ("fma.rn.f32 %f1, %f2, %f3, %f4;", "fma("),
    "mad_f32": ("mad.rn.f32 %f1, %f2, %f3, %f4;", "fma("),
    "rcp_f32": ("rcp.approx.ftz.f32 %f1, %f2;", "1.0f /"),
    "rsqrt_f32": ("rsqrt.approx.ftz.f32 %f1, %f2;", "rsqrt("),
    "sqrt_f32": ("sqrt.rn.f32 %f1, %f2;", "sqrt("),
    "ex2_f32": ("ex2.approx.ftz.f32 %f1, %f2;", "exp2("),
    "lg2_f32": ("lg2.approx.ftz.f32 %f1, %f2;", "log2("),
    "sin_f32": ("sin.approx.f32 %f1, %f2;", "sin("),
    "cos_f32": ("cos.approx.f32 %f1, %f2;", "cos("),
    "tanh_f32": ("tanh.approx.f32 %f1, %f2;", "tanh("),
    "min_f32": ("min.f32 %f1, %f2, %f3;", "fmin("),
    "max_f32": ("max.f32 %f1, %f2, %f3;", "fmax("),
    "copysign_f32": ("copysign.f32 %f1, %f2, %f3;", "copysign("),

    # FP64 (default Dekker df64 emulation)
    "add_f64": ("add.rn.f64 %d1, %d2, %d3;", "df64_add("),
    "sub_f64": ("sub.rn.f64 %d1, %d2, %d3;", "df64_sub("),
    "mul_f64": ("mul.rn.f64 %d1, %d2, %d3;", "df64_mul("),
    "div_f64": ("div.rn.f64 %d1, %d2, %d3;", "df64_div("),
    "fma_f64": ("fma.rn.f64 %d1, %d2, %d3, %d4;", "df64_fma("),
    "setp_f64_eq": ("setp.eq.f64 %p1, %d1, %d2;", "df64_cmp_eq("),

    # FP16 / BF16 / packed half arithmetic and conversions
    "add_f16": ("add.f16 %h1, %h2, %h3;", "__h2f("),
    "sub_f16": ("sub.f16 %h1, %h2, %h3;", "__f2h("),
    "mul_f16": ("mul.f16 %h1, %h2, %h3;", "__f2h("),
    "fma_f16": ("fma.rn.f16 %h1, %h2, %h3, %h4;", "__f2h(fma(__h2f("),
    "add_f16x2": ("add.f16x2 %r1, %r2, %r3;", "__f16x2_add("),
    "fma_f16x2": ("fma.rn.f16x2 %r1, %r2, %r3, %r4;", "__f16x2_fma("),
    "add_bf16x2": ("add.bf16x2 %r1, %r2, %r3;", "__bf16x2_add("),
    "cvt_f32_to_f16": ("cvt.rn.f16.f32 %h1, %f1;", "__f2h("),
    "cvt_f32_to_f16_sat": ("cvt.rn.sat.f16.f32 %h1, %f1;", "clamp("),
    "cvt_f16_to_f32": ("cvt.f32.f16 %f1, %h1;", "__h2f("),
    "cvt_bf16_to_f32": ("cvt.f32.bf16 %f1, %h1;", "__bf16_to_f32("),
    "cvt_f32_to_bf16": ("cvt.rn.bf16.f32 %h1, %f1;", "__f32_to_bf16("),
    "cvt_f16x2_pack": ("cvt.rn.f16x2.f32 %r1, %f2, %f1;", "__f16x2_pack("),
    "cvt_bf16x2_pack": ("cvt.rn.bf16x2.f32 %r1, %f2, %f1;", "__bf16x2_pack("),
    "cvt_f64_to_f32": ("cvt.rn.f32.f64 %f1, %d1;", "df64_to_f32("),

    # Scalar conversions and address conversion
    "cvt_f32_s32": ("cvt.rn.f32.s32 %f1, %r1;", "(float)("),
    "cvt_f32_u64": ("cvt.rn.f32.u64 %f1, %rd1;", "(float)("),
    "cvt_s32_f32": ("cvt.rzi.s32.f32 %r1, %f1;", "trunc("),
    "cvt_u32_f32_rn": ("cvt.rni.u32.f32 %r1, %f1;", "rint("),
    "cvt_s32_sat_f32": ("cvt.rni.sat.s32.f32 %r1, %f1;", "rint("),
    "cvt_u8_sat_s32": ("cvt.u8.sat.s32 %r1, %r2;", "clamp("),
    "cvt_s64_u64": ("cvt.s64.u64 %rd1, %rd2;", "(ulong)("),
    "cvt_u64_s64": ("cvt.u64.s64 %rd1, %rd2;", "(ulong)(long)("),
    "cvt_s16_s8": ("cvt.s16.s8 %r1, %r2;", ""),
    "cvta_to_global": ("cvta.to.global.u64 %rd2, %rd1;", "_rd1"),
    "cvta_to_shared": ("cvta.to.shared.u32 %r1, %rd1;", "_rd1"),

    # Bitwise, shifts and bit-manipulation intrinsics
    "and_b32": ("and.b32 %r1, %r2, %r3;", " & "),
    "and_pred": ("and.pred %p1, %p2, %p3;", " && "),
    "or_b64": ("or.b64 %rd1, %rd2, %rd3;", " | "),
    "xor_b32": ("xor.b32 %r1, %r2, %r3;", " ^ "),
    "not_b32": ("not.b32 %r1, %r2;", "~"),
    "not_pred": ("not.pred %p1, %p2;", "!"),
    "cnot_b32": ("cnot.b32 %r1, %r2;", " == 0u"),
    "shl_u32": ("shl.b32 %r1, %r2, %r3;", " << "),
    "shr_s32": ("shr.s32 %r1, %r2, %r3;", " >> "),
    "shf_l_wrap": ("shf.l.wrap.b32 %r1, %r2, %r3, %r4;", "a770_shf_l_wrap("),
    "popc_b32": ("popc.b32 %r1, %r2;", "popcount("),
    "clz_b64": ("clz.b64 %r1, %rd1;", "clz("),
    "brev_b32": ("brev.b32 %r1, %r2;", "a770_brev32("),
    "brev_b64": ("brev.b64 %rd1, %rd2;", "a770_brev64("),
    "bfe_u32": ("bfe.u32 %r1, %r2, %r3, %r4;", "a770_bfe_u32("),
    "bfi_b32": ("bfi.b32 %r1, %r2, %r3, %r4, %r5;", "a770_bfi_u32("),
    "prmt_b32": ("prmt.b32 %r1, %r2, %r3, %r4;", "a770_prmt_mode("),
    "sad_u32": ("sad.u32 %r1, %r2, %r3, %r4;", "abs_diff("),
    "dp4a_s32": ("dp4a.s32.s32 %r1, %r2, %r3, %r4;", "a770_dp4a_ss("),
    "dp4a_u32": ("dp4a.u32.u32 %r1, %r2, %r3, %r4;", "a770_dp4a_"),
    "dp2a_u32": ("dp2a.lo.u32 %r1, %r2, %r3, %r4;", ""),
    "lop3_b32": ("lop3.b32 %r1, %r2, %r3, %r4, 0x96;", "a770_lop3("),

    # Loads / stores (scalar, vector, non-coherent, volatile, hints)
    "ld_global_u32": ("ld.global.u32 %r1, [%rd1];", "__global uint*"),
    "ld_global_v2": ("ld.global.v2.u32 {%r1,%r2}, [%rd1];", "_lp[1]"),
    "ld_global_v4_f32": ("ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd1];", "as_uint(_lp[3])"),
    "ld_global_v4_u64": ("ld.global.v4.u64 {%rd1,%rd2,%rd3,%rd4}, [%rd2];", "_lp[3]"),
    "ld_global_v8_u8": (
        "ld.global.v8.u8 {%r1,%r2,%r3,%r4,%r5,%r6,%r7,%r8}, [%rd1];", "_lp[7]"),
    "st_global_u32": ("st.global.u32 [%rd1], %r1;", "__global uint*"),
    "st_global_v2": ("st.global.v2.u32 [%rd1], {%r1,%r2};", "_sp[1]"),
    "st_global_v4_f32": ("st.global.v4.f32 [%rd1], {%f1,%f2,%f3,%f4};", "_sp[3]"),
    "ld_shared_u32": ("ld.shared.u32 %r1, [%r2];", "__local"),
    "st_shared_f32": ("st.shared.f32 [%r2], %f1;", "__local"),
    "ld_local_u32": ("ld.local.u32 %r1, [%rd1];", "__private"),
    "st_local_u32": ("st.local.u32 [%rd1], %r1;", "__private"),
    "ld_generic_u32": ("ld.u32 %r1, [%rd1];", "_rd1"),
    "ld_global_nc": ("ld.global.nc.u32 %r1, [%rd1];", "__global"),
    "ld_global_nc_v2": ("ld.global.nc.v2.f32 {%f1,%f2}, [%rd1];", "_lp[1]"),
    "ld_volatile": ("ld.volatile.global.u32 %r1, [%rd1];", "volatile __global uint*"),
    "ld_mmio_volatile": ("ld.mmio.relaxed.sys.global.u32 %r1, [%rd1];", "volatile __global uint*"),
    "ld_L1_L2_hints": ("ld.global.L1::evict_last.L2::128B.u32 %r1, [%rd1];", "__global uint*"),
    "ld_L2_256B_hint": ("ld.global.L2::256B.u32 %r1, [%rd1];", "__global uint*"),
    "st_L1_hint": ("st.global.L1::no_allocate.f32 [%rd1], %f1;", "__global float*"),

    # Memory order/scope qualifiers must stay compatible on ordinary ld/st
    "ld_acquire_gpu": ("ld.acquire.gpu.global.u32 %r1, [%rd1];", "__global uint*"),
    "ld_relaxed_gpu_v2": ("ld.relaxed.gpu.global.v2.u32 {%r1,%r2}, [%rd1];", "_lp[1]"),
    "ld_relaxed_sys": ("ld.relaxed.sys.global.u32 %r1, [%rd1];", "__global uint*"),
    "st_release_gpu": ("st.release.gpu.global.u32 [%rd1], %r1;", "__global uint*"),
    "st_relaxed_cta": ("st.relaxed.cta.global.u32 [%rd1], %r1;", "__global uint*"),

    # Atomics and reductions (common operations and qualifiers)
    "atom_add": ("atom.global.add.u32 %r1, [%rd1], %r2;", "atomic_add("),
    "atom_add_s32": ("atom.global.add.s32 %r1, [%rd1], %r2;", "atomic_add("),
    "atom_add_u64": ("atom.global.add.u64 %rd2, [%rd1], %rd3;", "atom_add("),
    "atom_sub": ("atom.global.sub.u32 %r1, [%rd1], %r2;", "atomic_sub("),
    "atom_min_s32": ("atom.global.min.s32 %r1, [%rd1], %r2;", "atomic_min("),
    "atom_max_u32": ("atom.global.max.u32 %r1, [%rd1], %r2;", "atomic_max("),
    "atom_min_u64": ("atom.global.min.u64 %rd2, [%rd1], %rd3;", "atom_min("),
    "atom_and_b32": ("atom.global.and.b32 %r1, [%rd1], %r2;", "atomic_and("),
    "atom_or_b64": ("atom.global.or.b64 %rd2, [%rd1], %rd3;", "atom_or("),
    "atom_xor_b32": ("atom.global.xor.b32 %r1, [%rd1], %r2;", "atomic_xor("),
    "atom_exch": ("atom.global.exch.b32 %r1, [%rd1], %r2;", "atomic_xchg("),
    "atom_inc": ("atom.global.inc.u32 %r1, [%rd1], %r2;", "a770_atom_inc_g_u32("),
    "atom_dec": ("atom.global.dec.u32 %r1, [%rd1], %r2;", "a770_atom_dec_g_u32("),
    "atom_cas": ("atom.global.cas.b64 %rd2, [%rd1], %rd3, %rd4;", "atom_cmpxchg("),
    "atom_cas_b32": ("atom.global.cas.b32 %r1, [%rd1], %r2, %r3;", "atomic_cmpxchg("),
    "atom_add_f32": ("atom.global.add.f32 %f1, [%rd1], %f2;", "a770_atom_add_g_f32("),
    "atom_min_f32": ("atom.global.min.f32 %f1, [%rd1], %f2;", "a770_atom_min_g_f32("),
    "atom_max_f32": ("atom.global.max.f32 %f1, [%rd1], %f2;", "a770_atom_max_g_f32("),
    "atom_exch_f32": ("atom.global.exch.f32 %f1, [%rd1], %f2;", "atomic_xchg("),
    "atom_add_f16": ("atom.global.add.noftz.f16 %h1, [%rd1], %h2;", "a770_atom_add_g_f16("),
    "atom_shared_add": ("atom.shared.add.u32 %r1, [%r2], %r3;", "atomic_add("),
    "atom_relaxed_gpu": ("atom.relaxed.gpu.global.add.u32 %r1, [%rd1], %r2;", "atomic_add("),
    "atom_acq_rel_cas": ("atom.acq_rel.gpu.global.cas.b32 %r1, [%rd1], %r2, %r3;", "atomic_cmpxchg("),
    "atom_acquire_exch": ("atom.acquire.sys.global.exch.u32 %r1, [%rd1], %r2;", "atomic_xchg("),
    "atom_cache_hint": ("atom.global.L2::cache_hint.add.u32 %r1, [%rd1], %r2, %rd2;", "atomic_add("),
    "atom_sink_dest": ("atom.global.add.u32 _, [%rd1], %r2;", "atomic_add("),
    "red_add": ("red.global.add.u32 [%rd1], %r1;", "(void)atomic_add("),
    "red_add_f32": ("red.global.add.f32 [%rd1], %f1;", "(void)a770_atom_add_g_f32("),
    "red_and": ("red.global.and.b32 [%rd1], %r1;", "(void)atomic_and("),
    "red_add_s64": ("red.global.add.s64 [%rd1], %rd1;", "(void)atom_add("),

    # cp.async (synchronous emulation) and cache policies
    "cp_async_ca_16": ("cp.async.ca.shared.global [%r1], [%rd1], 16;", "a770_cp_async("),
    "cp_async_cg_128b": ("cp.async.cg.shared.global.L2::128B [%r1], [%rd1], 16;", "a770_cp_async("),
    "cp_async_shared_cta": ("cp.async.cg.shared::cta.global [%r1], [%rd1], 8;", "a770_cp_async("),
    "cp_async_src_size": ("cp.async.ca.shared.global [%r1], [%rd1], 16, %r2;", ", (uint)(_r2));"),
    "cp_async_ignore_src": ("cp.async.ca.shared.global [%r1], [%rd1], 16, %p1;", "? 0u :"),
    "cp_async_commit_wait": ("cp.async.commit_group;\ncp.async.wait_group 0;\ncp.async.wait_all;", "return;"),

    # Barriers, fences, warp vote/shuffle/reduction
    "bar_sync": ("bar.sync 0;", "barrier(CLK_LOCAL_MEM_FENCE"),
    "bar_sync_count": ("bar.sync 0, 32;", "barrier(CLK_LOCAL_MEM_FENCE"),
    "bar_sync_reg": ("bar.sync %r1;", "barrier(CLK_LOCAL_MEM_FENCE"),
    "bar_cta_sync": ("bar.cta.sync 1;", "barrier(CLK_LOCAL_MEM_FENCE"),
    "barrier_aligned": ("barrier.cta.sync.aligned 1;", "barrier(CLK_LOCAL_MEM_FENCE"),
    "barrier_sync_aligned": ("barrier.sync.aligned 2;", "barrier(CLK_LOCAL_MEM_FENCE"),
    "bar_warp_sync_imm": ("bar.warp.sync 0xffffffff;", "a770_bar_warp_sync(0xFFFFFFFFu)"),
    "bar_warp_sync_neg1": ("bar.warp.sync -1;", "a770_bar_warp_sync(0xFFFFFFFFu)"),
    "bar_warp_sync_reg": ("bar.warp.sync %r1;", "a770_bar_warp_sync(0xFFFFFFFFu)"),
    "bar_warp_sync_mask": ("bar.warp.sync 0x0000ffff;", "a770_bar_warp_sync(0xFFFFFFFFu)"),
    "membar_cta": ("membar.cta;", "memory_order_seq_cst, memory_scope_work_group"),
    "membar_gl": ("membar.gl;", "memory_order_seq_cst, memory_scope_device"),
    "membar_sys": ("membar.sys;", "memory_order_seq_cst, memory_scope_device"),
    "fence_sc_gpu": ("fence.sc.gpu;", "memory_order_seq_cst, memory_scope_device"),
    "fence_sc_sys": ("fence.sc.sys;", "memory_order_seq_cst, memory_scope_device"),
    "fence_acq_rel_cta": ("fence.acq_rel.cta;", "memory_order_acq_rel, memory_scope_work_group"),
    "fence_acq_rel_sys": ("fence.acq_rel.sys;", "memory_order_acq_rel, memory_scope_device"),
    "shfl_sync_bfly": ("shfl.sync.bfly.b32 %r1|%p1, %r2, 16, 31, 0xffffffff;", "a770_shfl_bfly("),
    "shfl_sync_idx": ("shfl.sync.idx.b32 %r1, %r2, %r3, 0x1f, 0xffffffff;", "a770_shfl_idx("),
    "shfl_sync_up": ("shfl.sync.up.b32 %r1, %r2, 1, 31, 0xffffffff;", "a770_shfl_up("),
    "shfl_sync_down": ("shfl.sync.down.b32 %r1, %r2, 1, 0, 0xffffffff;", "a770_shfl_down("),
    "shfl_sink_pred": ("shfl.sync.bfly.b32 %r1|_, %r2, 16, 31, 0xffffffff;", "a770_shfl_bfly("),
    "vote_ballot": ("vote.sync.ballot.b32 %r1, !%p1, 0xffffffff;", "a770_vote_ballot((!"),
    "vote_all": ("vote.sync.all.pred %p1, %p2, 0xffffffff;", "a770_vote_all("),
    "vote_any": ("vote.sync.any.pred %p1, %p2, 0xffffffff;", "a770_vote_any("),
    "vote_uni": ("vote.sync.uni.pred %p1, %p2, 0xffffffff;", "a770_vote_uni("),
    "activemask": ("activemask.b32 %r1;", "a770_activemask("),
    "redux_add": ("redux.sync.add.s32 %r1, %r2, 0xffffffff;", "_rv += _rt"),
    "redux_min_s32": ("redux.sync.min.s32 %r1, %r2, 0xffffffff;", "min((int)_rv, (int)_rt)"),
    "redux_max_u32": ("redux.sync.max.u32 %r1, %r2, 0xffffffff;", "max(_rv, _rt)"),
    "redux_and": ("redux.sync.and.b32 %r1, %r2, 0xffffffff;", "_rv &= _rt"),
    "redux_or": ("redux.sync.or.b32 %r1, %r2, 0xffffffff;", "_rv |= _rt"),
    "redux_xor": ("redux.sync.xor.b32 %r1, %r2, 0xffffffff;", "_rv ^= _rt"),

    # Special registers
    "spec_tid_x": ("mov.u32 %r1, %tid.x;", "get_local_id(0)"),
    "spec_tid_y": ("mov.u32 %r1, %tid.y;", "get_local_id(1)"),
    "spec_tid_z": ("mov.u32 %r1, %tid.z;", "get_local_id(2)"),
    "spec_ntid_x": ("mov.u32 %r1, %ntid.x;", "get_local_size(0)"),
    "spec_ntid_y": ("mov.u32 %r1, %ntid.y;", "get_local_size(1)"),
    "spec_ctaid_x": ("mov.u32 %r1, %ctaid.x;", "get_group_id(0)"),
    "spec_ctaid_z": ("mov.u32 %r1, %ctaid.z;", "get_group_id(2)"),
    "spec_nctaid_x": ("mov.u32 %r1, %nctaid.x;", "get_num_groups(0)"),
    "spec_laneid": ("mov.u32 %r1, %laneid;", "a770_laneid()"),
    "spec_lanemask_lt": ("mov.u32 %r1, %lanemask_lt;", "a770_laneid()"),
    "spec_warpid": ("mov.u32 %r1, %warpid;", "get_sub_group_id()"),
    "spec_clock": ("mov.u32 %r1, %clock;", "__a770_clk"),
    "spec_clock64": ("mov.u64 %rd1, %clock64;", "__a770_clk"),
    "spec_globaltimer": ("mov.u64 %rd1, %globaltimer;", "__a770_clk"),

    # Hints and benign instructions that remain compatible
    "prefetch_global": ("prefetch.global.L2 [%rd1];", "return;"),
    "prefetchu_l1": ("prefetchu.L1 [%rd1];", "return;"),
    "trap_returns": ("trap;", "return;"),
    "exit_returns": ("exit;", "return;"),
    "nop_hint": ("nop;", "return;"),
    "pmevent_hint": ("pmevent 3;", "return;"),
    "nanosleep_hint": ("nanosleep.u32 32;", "return;"),
    "brkpt_hint": ("brkpt;", "return;"),
    "discard_hint": ("discard.global.L2 [%rd1], 128;", "return;"),

    # Predicates, setp/selp/set and labels
    "selp_u32": ("selp.u32 %r1, %r2, %r3, %p1;", "? "),
    "selp_u64": ("selp.u64 %rd1, %rd2, %rd3, %p1;", "? "),
    "setp_eq": ("setp.eq.u32 %p1, %r1, %r2;", "=="),
    "setp_ne": ("setp.ne.u32 %p1, %r1, %r2;", "!="),
    "setp_lo": ("setp.lo.u32 %p1, %r1, %r2;", "<"),
    "setp_hs": ("setp.hs.u32 %p1, %r1, %r2;", ">="),
    "setp_f32_ltu": ("setp.ltu.f32 %p1, %f1, %f2;", "isnan("),
    "setp_f32_nan": ("setp.nan.f32 %p1, %f1, %f2;", "isnan("),
    "setp_f32_num": ("setp.num.f32 %p1, %f1, %f2;", "!"),
    "setp_bool_and": ("setp.lt.and.u32 %p1, %r1, %r2, %p2;", " && "),
    "setp_bool_or_neg": ("setp.lt.or.u32 %p1, %r1, %r2, !%p2;", " || "),
    "setp_bool_xor": ("setp.eq.xor.u32 %p1, %r1, %r2, %p2;", " ^ "),
    "set_eq_s32": ("set.eq.s32 %r1, %r2, %r3;", "0xFFFFFFFFu"),
    "mov_pred": ("mov.pred %p1, %p2;", ""),
    "mov_neg_imm": ("mov.u32 %r1, -1;", "0xffffffffu"),
    "mov_neg64_imm": ("mov.u64 %rd1, -16;", "0xfffffffffffffff0ull"),

    # Matrix instructions: all supported mma variants and ldmatrix layouts
    "ldmatrix_x1": ("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r1}, [%rd1];", "a770_ldmatrix_m8n8("),
    "ldmatrix_x2": ("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r1,%r2}, [%rd1];", "a770_ldmatrix_m8n8("),
    "ldmatrix_no_shared": ("ldmatrix.sync.aligned.m8n8.x4.b16 {%r1,%r2,%r3,%r4}, [%rd1];", "a770_ldmatrix_m8n8("),
    "ldmatrix_shared_cta": ("ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%r1,%r2}, [%rd1];", "a770_ldmatrix_m8n8("),
    "ldmatrix_reordered_mods": ("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r1,%r2,%r3,%r4}, [%rd1];", "a770_ldmatrix_m8n8("),
    "mma_f16": ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1,%f2,%f3,%f4},"
                " {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%f1,%f2,%f3,%f4};", "a770_mma_m16n8k16_f16("),
    "mma_bf16": ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f1,%f2,%f3,%f4},"
                 " {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%f1,%f2,%f3,%f4};", "a770_mma_m16n8k16_bf16("),
    "mma_packed_f16": ("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r1,%r2},"
                       " {%r3,%r4,%r5,%r6}, {%r7,%r8}, {%r1,%r2};", "a770_mma_m16n8k16_f16_f16("),
    "mma_s8_k16": ("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%r1,%r2,%r3,%r4},"
                   " {%r5,%r6}, {%r7}, {%r1,%r2,%r3,%r4};", "a770_mma_m16n8k16_s8("),
    "mma_s8_k32": ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1,%r2,%r3,%r4},"
                   " {%r5,%r6,%r7,%r8}, {%r1,%r2}, {%r1,%r2,%r3,%r4};", "a770_mma_m16n8k32_s8("),

    # Non-'%' identifier registers and predicates (valid PTX / inline asm)
    "nonpct_regs": (".reg .b32 r1;\n.reg .b32 r2;\nmov.u32 r1, 5;\nadd.u32 r2, r1, 7;", "r2 = "),
    "tex_2d_f32": ("tex.2d.v4.f32.f32 {%f1,%f2,%f3,%f4}, [%rd1, {%f5, %f6}];", "a770_tex_2d_v4_f32_f32("),
}


def strip_reg_inits(source):
    return "\n".join(
        line for line in source.splitlines()
        if not re.match(r"\s*(uint|ulong|int|ushort)\s+\w+\s*=\s*0;", line)
    )


class PtxCompatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ptx = Ptx()

    def ocl_slice(self, ocl, entry):
        match = re.search(rb"__kernel\s+[^\n]*\bvoid " + entry.encode() + rb"\(", ocl)
        self.assertIsNotNone(match, ocl[:1000])
        return ocl[match.start():].decode()

    def ocl(self, ptx, entry="probe", fp64_mode=0):
        rc, ocl, error = self.ptx.translate(ptx, fp64_mode)
        self.assertEqual(rc, 0, error)
        self.assertEqual(error, "")
        self.assertTrue(ocl)
        self.assertNotIn(b"unsupported ptx op", ocl)
        self.assertNotIn(b"#error", ocl)
        if entry is None:
            return ocl.decode()
        return self.ocl_slice(ocl, entry)

    def test_branch_and_predicate_negation(self):
        source = self.ocl(kernel("setp.eq.u32 %p1, %r1, %r2;\n"
                                 "@!%p1 bra $done;\n@%p1 mov.u32 %r1, 9;\n$done:"))
        self.assertIn("if (!", source)
        self.assertIn("goto ", source)
        self.assertRegex(source, r"goto (\w+);[\s\S]+\b\1:")

    def test_nonpct_predicate_and_nonpct_memory_register(self):
        ptx = (HEADER + ".visible .entry probe() {\n"
               + ".reg .u64 in_addr;\n.reg .u32 r1;\n.reg .pred p;\n"
               + "mov.u32 r1, 42;\n"
               + "setp.eq.u32 p, r1, 42;\n"
               + "@!p add.u32 r1, r1, 1;\n"
               + "@p st.u32 [in_addr], r1;\n"
               + "ld.u32 r1, [in_addr];\n"
               + "ret;\n}\n").encode()
        source = self.ocl(ptx)
        self.assertIn("in_addr", source)
        self.assertNotIn("(uintptr_t)(0", source)
        self.assertIn("if (", source)

    def test_nonpct_shfl_pair_inline_asm_style(self):
        ptx = (HEADER + ".visible .entry probe() {\n"
               + ".reg .f32 r0;\n.reg .pred p;\n.reg .b32 %r1;\n"
               + "{ .reg .f32 r0; .reg .pred p; shfl.sync.up.b32 r0|p, %r1, %r2, %r3, %r4; @p add.f32 r0, r0, %r1; mov.u32 %r1, r0; }\n"
               + "ret;\n}\n").encode()
        source = self.ocl(ptx)
        self.assertIn("a770_shfl_up(", source)

    def test_dual_predicate_boolean_and_alias(self):
        source = self.ocl(kernel("setp.eq.and.u32 %p1|%p2, %r1, %r2, !%p1;"))
        self.assertIn("int _sp_c =", source)
        self.assertIn("_sp_q", source)
        self.assertLess(source.index("int _sp_p ="), source.index("p1 = _sp_p;") if "p1 = _sp_p;" in source else source.index("_p1 = _sp_p;"))
        self.assertIn("_p1 = _sp_p;", source)
        self.assertIn("_p2 = _sp_q;", source)

    def test_dual_predicate_discard(self):
        source = self.ocl(kernel("setp.eq.or.u32 _|%p2, %r1, %r2, %p1;\n"
                                 "setp.ne.xor.u32 %p3|_, %r1, %r2, %p1;"))
        self.assertIn("_p2 = _sp_q;", source)
        self.assertIn("_p3 = _sp_p;", source)
        self.assertNotRegex(source, r"\b_ = _sp_[pq];")

    def test_setp_pred2_zluda_semantics_form(self):
        # From ZLUDA setp_pred2: p1|p2 without BoolOp, p4|p5 with xor.
        ptx = (HEADER + ".visible .entry probe() {\n" + REGS
               + "setp.lt.u32 %p1|%p2, %r1, %r2;\n"
               + "setp.lt.xor.u32 %p4|%p5, %r1, %r2, %p1;\nret;\n}\n").encode()
        source = self.ocl(ptx)
        self.assertIn("_sp_q", source)
        self.assertIn(" ^ ", source)

    def test_f64_fast_mode(self):
        source = self.ocl(kernel("fma.rn.f64 %d1, %d2, %d3, %d4;"), fp64_mode=1)
        self.assertIn("fma(", source)
        self.assertNotIn("df64_fma(", source)

    def test_cache_hints_and_prefetch(self):
        source = self.ocl(kernel("prefetch.global.L2 [%rd1];\n"
                                 "prefetchu.L1 [%rd1];\n"
                                 "createpolicy.fractional.L2::evict_last.b64 %rd2, 1.0;\n"
                                 "ld.global.L1::evict_last.L2::128B.L2::cache_hint.v4.f32"
                                 " {%f1,%f2,%f3,%f4}, [%rd1], %rd2;\n"
                                 "st.global.L1::no_allocate.f32 [%rd1], %f4;"))
        self.assertIn("as_uint(_lp[3])", source)
        self.assertIn("__global float*", source)
        code_only = strip_reg_inits(source)
        self.assertNotIn("prefetch", code_only)
        self.assertNotIn("createpolicy", code_only)
        self.assertNotIn("_rd2", code_only)

    def test_createpolicy_range_with_ld_cache_hint(self):
        source = self.ocl(kernel("createpolicy.range.L2::evict_last.L2::evict_unchanged.b64 %rd2, [%rd1], 1024, 2048;\n"
                                 "st.global.L2::cache_hint.u32 [%rd1], %r1, %rd2;"))
        self.assertIn("__global uint*", source)
        self.assertNotIn("_rd2", strip_reg_inits(source))

    def test_copy_is_synchronous_without_cta_wait(self):
        source = self.ocl(kernel("@%p1 cp.async.ca.shared.global.L2::128B [%rd1], [%rd2], 16, %r1;\n"
                                 "cp.async.commit_group;\ncp.async.wait_group 0;\ncp.async.wait_all;"))
        self.assertIn("if (_p1)", source)
        self.assertRegex(source, r"a770_cp_async\([^\n]*,\s*\(uint\)\(_r1\)\);")
        self.assertNotIn("barrier(", source)

    def test_copy_ignore_source_and_cache_policy(self):
        source = self.ocl(kernel("cp.async.cg.shared::cta.global.L2::cache_hint"
                                 " [%rd1], [%rd2], 16, !%p1, %rd3;"))
        self.assertIn("? 0u :", source)
        self.assertNotIn("_rd3", strip_reg_inits(source))

    def test_trap_in_nonvoid_function_uses_ret_value(self):
        module = (HEADER +
                  ".func (.param .u32 ret) helper(.param .u32 x) {\n"
                  "    .reg .u32 %t;\n"
                  "    .reg .pred %p1;\n"
                  "    ld.param.u32 %t, [x];\n"
                  "    mov.pred %p1, 1;\n"
                  "    @!%p1 trap;\n"
                  "    st.param.u32 [ret], %t;\n"
                  "    ret;\n"
                  "}\n"
                  ".visible .entry probe() { ret; }\n").encode()
        ocl = self.ocl(module, entry=None)
        self.assertIn("return _ret_val;", ocl)
        self.assertIn("helper(", ocl)

    def test_param_u64_without_space_and_multifunction_call(self):
        module = (HEADER +
                  ".func (.param.u64 ret) incr(.param.u64 input) {\n"
                  "    .reg .u64 %temp;\n"
                  "    ld.param.u64 %temp, [input];\n"
                  "    add.u64 %temp, %temp, 1;\n"
                  "    st.param.u64 [ret], %temp;\n"
                  "    ret;\n"
                  "}\n"
                  ".visible .entry probe(.param .u64 input, .param .u64 output) {\n"
                  "    .reg .u64 in_addr;\n"
                  "    .reg .u64 out_addr;\n"
                  "    .reg .u64 temp;\n"
                  "    ld.param.u64 in_addr, [input];\n"
                  "    ld.param.u64 out_addr, [output];\n"
                  "    .param.u64 incr_in;\n"
                  "    .param.u64 incr_out;\n"
                  "    st.param.b64 [incr_in], temp;\n"
                  "    call (incr_out), incr, (incr_in);\n"
                  "    ld.param.u64 temp, [incr_out];\n"
                  "    st.u64 [out_addr], temp;\n"
                  "    ret;\n"
                  "}\n").encode()
        source = self.ocl(module, entry=None)
        self.assertIn("incr(", source)
        self.assertIn("_callp_incr_out", source)
        self.assertNotIn("unsupported ptx op", source)

    def test_nested_blocks_labels_and_long_jumps(self):
        source = self.ocl(kernel("{\n  { .reg .u32 %r10; mov.u32 %r10, 1; }\n"
                                 "  bra _outer_done;\n"
                                 "  _inner: mov.u32 %r2, 3;\n"
                                 "  _outer_done:\n"
                                 "  nop;\n"
                                 "}"))
        self.assertIn("goto ", source)
        self.assertIn("_outer_done:", source)

    def test_long_comment_and_bom(self):
        ptx = b"\xef\xbb\xbf//" + b"a" * 65536 + b"\r\n" + kernel("mov.u32 %r1, 42;")
        source = self.ocl(ptx)
        self.assertIn("0x2au", source)
        self.assertIn("_r1", source)

    def test_mixed_newlines(self):
        valid = kernel("mov.u32 %r1, 42;").replace(b".target sm_86\n", b".target sm_86\r\n")
        self.assertIn("0x2au", self.ocl(valid))

    def test_functions_only(self):
        source = self.ocl((HEADER + ".func helper() { ret; }\n").encode(), entry=None)
        self.assertIn("static inline void helper()", source)
        self.assertNotIn("__kernel void", source)

    def test_fingerprint_canonical_probe_translates(self):
        # Exact kCanonicalMiniPtx from ocloc_compiler.cpp compute_build_translator_fingerprint().
        probe = (b".version 7.8\n.target sm_86\n.address_size 64\n"
                 b".visible .entry __a770_fp_probe(.param .u64 p, .param .u32 x) {\n"
                 b"  .reg .u64 %rd<2>; .reg .u32 %r<3>;\n"
                 b"  ld.param.u64 %rd1, [p]; ld.param.u32 %r1, [x]; "
                 b"dp4a.s32.s32 %r2, %r1, %r1, 0; st.global.u32 [%rd1], %r2; ret;\n}\n")
        rc, ocl, err = self.ptx.translate(probe, 0)
        self.assertEqual(rc, 0, err)
        self.assertIn(b"__kernel", ocl)
        self.assertIn(b"dp4a", ocl)

    def test_count_entries_and_slice(self):
        module = (HEADER + ".visible .entry one() { ret; }\n"
                  ".visible .entry two() { ret; }\n"
                  ".visible .entry three() { ret; }\n").encode()
        self.assertEqual(self.ptx.count_entries(module), 3)
        rc, sl, err = self.ptx.slice(module, b"two")
        self.assertEqual(rc, 0, err)
        self.assertIn(b".entry two", sl)
        self.assertNotIn(b".entry one", sl)
        self.ocl(sl, "two")
        rc, _, err = self.ptx.slice(module, b"does_not_exist")
        self.assertNotEqual(rc, 0)
        self.assertIn("does_not_exist", err)

    def test_slice_transitive_calls_and_const(self):
        module = (HEADER + """\
.const .align 4 .u32 keep_const = 37;
.const .align 4 .u32 drop_const = 101;
.func leaf() {
    .reg .u32 %r1;
    ld.const.u32 %r1, [keep_const];
    ret;
}
.func middle() { call.uni leaf, (); ret; }
.func unrelated() { ret; }
.visible .entry wanted() { call.uni middle, (); ret; }
.visible .entry other() {
    .reg .u32 %r1;
    ld.const.u32 %r1, [drop_const];
    call.uni unrelated, ();
    ret;
}
""").encode()
        rc, sliced, err = self.ptx.slice(module, b"wanted")
        self.assertEqual(rc, 0, err)
        for name in (b"wanted", b"middle", b"leaf", b"keep_const"):
            self.assertIn(name, sliced)
        for name in (b"other", b"unrelated", b"drop_const"):
            self.assertNotIn(name, sliced)
        self.ocl(sliced, "wanted")
        all_ocl = self.ocl(sliced, entry=None)
        self.assertIn("keep_const", all_ocl)
        self.assertIn("leaf();", all_ocl)
        self.assertIn("middle();", all_ocl)


def simple_compatibility_case(body, expected):
    def test(self):
        rc, ocl, error = self.ptx.translate(kernel(body))
        self.assertEqual(rc, 0, error)
        self.assertEqual(error, "")
        self.assertTrue(ocl)
        self.assertNotIn(b"unsupported ptx op", ocl)
        self.assertNotIn(b"#error", ocl)
        body_ocl = self.ocl_slice(ocl, "probe")
        if expected:
            self.assertIn(expected, body_ocl, body_ocl[-3000:])
    return test


for _label, (_case_body, _expected) in COMPATIBILITY.items():
    setattr(PtxCompatTests, f"test_compat_{_label}", simple_compatibility_case(_case_body, _expected))

FIXTURES = {
    "test_ptx_suite.cpp": 19,
    "test_cufftw_jitlink.cpp": 3,
    "test_driver_runtime.cpp": 1,
    "test_graph_replay.cpp": 1,
}


def fixture_case(ptx, entry):
    def test(self):
        rc, extracted, sass_only, error = self.ptx.extract(ptx)
        self.assertEqual(rc, 0, error)
        self.assertIn(entry.encode(), extracted)
        self.assertEqual(sass_only, 0)
        rc, sliced, error = self.ptx.slice(extracted, entry.encode())
        self.assertEqual(rc, 0, error)
        self.ocl(sliced, entry)
    return test


_seen_fixtures = set()
for _filename, _expected_count in FIXTURES.items():
    _text = (ROOT / "tests" / "c_suite" / _filename).read_text(encoding="utf-8")
    _fixtures = [
        (body.encode(), match[1])
        for body in re.findall(r'R"\((.*?)\)"', _text, re.S)
        if (match := re.search(r"\.entry\s+(\w+)", body))
    ]
    if len(_fixtures) != _expected_count:
        raise ValueError(f"{_filename}: found {len(_fixtures)} PTX fixtures, expected {_expected_count}")
    for _idx, (_ptx, _entry) in enumerate(_fixtures):
        _name = f"test_fixture_{_entry}_{_idx}"
        while _name in _seen_fixtures:
            _name += "_x"
        _seen_fixtures.add(_name)
        setattr(PtxCompatTests, _name, fixture_case(_ptx, _entry))


if __name__ == "__main__":
    unittest.main()
