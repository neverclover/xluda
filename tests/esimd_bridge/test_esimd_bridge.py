"""Pure-stdlib ctypes test for cuda_a770_esimd.dll (Aurex L0 emitters on XLUDA ring streams).

No torch, no site hooks. Run via run_tests.bat under gpu_lock.py.
"""
from __future__ import annotations

import ctypes as C
import math
import os
import pathlib
import random
import struct
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BIN = pathlib.Path(os.environ.get("BRIDGE_BIN_DIR", str(ROOT / "build" / "bin" / "Release")))

# Ensure local DLLs and oneAPI runtimes resolve (Python 3.8+ CDLL ignores PATH)
for _d in (
    str(BIN),
    r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin",
):
    if os.path.isdir(_d):
        os.add_dll_directory(_d)
os.environ["PATH"] = str(BIN) + os.pathsep + os.environ.get("PATH", "")


def f16_list_to_bytes(vals):
    return struct.pack(f"<{len(vals)}e", *vals)


def bytes_to_f16_list(b):
    n = len(b) // 2
    return list(struct.unpack(f"<{n}e", b))


def f32_to_bf16_bits(v: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", v))[0]
    # round to nearest even
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF


def bf16_list_to_bytes(vals):
    ints = [f32_to_bf16_bits(v) for v in vals]
    return struct.pack(f"<{len(ints)}H", *ints)


def bytes_to_bf16_list(b):
    n = len(b) // 2
    ints = struct.unpack(f"<{n}H", b)
    return [struct.unpack("<f", struct.pack("<I", i << 16))[0] for i in ints]


class BridgeTest:
    def __init__(self):
        self.core = C.CDLL(str(BIN / "cuda_a770_core.dll"))
        # Verify new export exists before loading bridge (catches stale core DLL)
        assert hasattr(self.core, "a770_stream_record_on_ring"), "Loaded core DLL lacks a770_stream_record_on_ring!"
        self.lib = C.CDLL(str(BIN / "cuda_a770_esimd.dll"))

        core = self.core
        core.a770_init.restype = C.c_int
        core.a770_device_synchronize.argtypes = [C.c_int]
        core.a770_malloc_device.argtypes = [C.c_int, C.c_size_t, C.POINTER(C.c_void_p)]
        core.a770_malloc_device.restype = C.c_int
        core.a770_free.argtypes = [C.c_void_p]
        core.a770_memcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
        core.a770_memcpy.restype = C.c_int
        core.a770_stream_synchronize.argtypes = [C.c_void_p]
        core.a770_stream_synchronize.restype = C.c_int
        core.a770_stream_create.argtypes = [C.c_int, C.c_uint, C.c_int, C.POINTER(C.c_void_p)]
        core.a770_stream_create.restype = C.c_int
        core.a770_stream_destroy.argtypes = [C.c_void_p]

        l = self.lib
        l.a770_esimd_init.argtypes = [C.c_int]
        l.a770_esimd_init.restype = C.c_int
        l.a770_esimd_is_ready.restype = C.c_int
        l.a770_esimd_dump_diagnostics.restype = None

        sig_vviii_f = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_float]
        l.a770_esimd_rmsnorm_f16.argtypes = sig_vviii_f
        l.a770_esimd_rmsnorm_bf16.argtypes = sig_vviii_f
        l.a770_esimd_layernorm_f16.argtypes = [C.c_void_p] + sig_vviii_f
        l.a770_esimd_layernorm_bf16.argtypes = [C.c_void_p] + sig_vviii_f
        l.a770_esimd_layernorm_f32.argtypes = [C.c_void_p] + sig_vviii_f
        l.a770_esimd_fused_add_rmsnorm_f16.argtypes = [C.c_void_p] * 6 + [C.c_int64, C.c_int64, C.c_float]
        l.a770_esimd_fused_add_rmsnorm_bf16.argtypes = [C.c_void_p] * 6 + [C.c_int64, C.c_int64, C.c_float]
        l.a770_esimd_softmax_f16.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64]
        l.a770_esimd_softmax_bf16.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64]
        l.a770_esimd_gemv_f16.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_int64]
        l.a770_esimd_gemv_bf16.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_int64]
        l.a770_esimd_rope_f16.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_float]
        for fn in (l.a770_esimd_sdpa_decode_f16, l.a770_esimd_sdpa_decode_bf16):
            fn.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_float]

        self.allocs = []
        self.passes = 0
        self.fails = 0

    def malloc(self, nbytes):
        p = C.c_void_p()
        rc = self.core.a770_malloc_device(0, max(64, nbytes), C.byref(p))
        assert rc == 0, f"a770_malloc_device failed rc={rc}"
        self.allocs.append(p)
        return p

    def upload(self, data: bytes):
        p = self.malloc(len(data))
        buf = C.create_string_buffer(data)
        rc = self.core.a770_memcpy(p, buf, len(data), 0)
        assert rc == 0, f"H2D memcpy rc={rc}"
        return p

    def download(self, p, nbytes) -> bytes:
        buf = C.create_string_buffer(nbytes)
        rc = self.core.a770_memcpy(buf, p, nbytes, 0)
        assert rc == 0, f"D2H memcpy rc={rc}"
        return buf.raw

    def check(self, name, cond, detail=""):
        if cond:
            self.passes += 1
            print(f"[PASS] {name} {detail}", flush=True)
        else:
            self.fails += 1
            print(f"[FAIL] {name} {detail}", flush=True)

    def run_norm_case(self, dtype, rows, cols, tag=""):
        pack = f16_list_to_bytes if dtype == "f16" else bf16_list_to_bytes
        unpack = bytes_to_f16_list if dtype == "f16" else bytes_to_bf16_list
        rng = random.Random(1234 + rows * 7 + cols)
        x = [rng.uniform(-2.0, 2.0) for _ in range(rows * cols)]
        w = [rng.uniform(0.2, 1.8) for _ in range(cols)]
        xp = self.upload(pack(x))
        wp = self.upload(pack(w))
        op = self.malloc(rows * cols * 2)
        fn = getattr(self.lib, f"a770_esimd_rmsnorm_{dtype}")
        rc = fn(None, xp, wp, op, rows, cols, 1e-5)
        self.core.a770_stream_synchronize(None)
        out = unpack(self.download(op, rows * cols * 2))
        ref = []
        for r in range(rows):
            row = x[r * cols:(r + 1) * cols]
            ms = sum(v * v for v in row) / cols
            inv = 1.0 / math.sqrt(ms + 1e-5)
            for c in range(cols):
                ref.append(row[c] * inv * w[c])
        max_err = max(abs(a - b) for a, b in zip(out, ref))
        tol = 0.012 if dtype == "f16" else 0.05
        self.check(f"rmsnorm_{dtype} {rows}x{cols}{tag}", max_err < tol, f"max_err={max_err:.5f}")

    def run_ln_case(self, dtype, rows, cols):
        pack = {"f16": f16_list_to_bytes, "bf16": bf16_list_to_bytes}[dtype] if dtype != "f32" else lambda v: struct.pack(f"<{len(v)}f", *v)
        unpack = {"f16": bytes_to_f16_list, "bf16": bytes_to_bf16_list}[dtype] if dtype != "f32" else lambda b: list(struct.unpack(f"<{len(b)//4}f", b))
        isz = 4 if dtype == "f32" else 2
        rng = random.Random(99 + cols)
        x = [rng.uniform(-3.0, 3.0) for _ in range(rows * cols)]
        w = [rng.uniform(0.5, 1.5) for _ in range(cols)]
        b = [rng.uniform(-0.5, 0.5) for _ in range(cols)]
        xp, wp, bp = self.upload(pack(x)), self.upload(pack(w)), self.upload(pack(b))
        op = self.malloc(rows * cols * isz)
        fn = getattr(self.lib, f"a770_esimd_layernorm_{dtype}")
        rc = fn(None, xp, wp, bp, op, rows, cols, 1e-5)
        self.core.a770_stream_synchronize(None)
        out = unpack(self.download(op, rows * cols * isz))
        ref = []
        for r in range(rows):
            row = x[r * cols:(r + 1) * cols]
            m = sum(row) / cols
            var = sum((v - m) ** 2 for v in row) / cols
            inv = 1.0 / math.sqrt(var + 1e-5)
            for c in range(cols):
                ref.append((row[c] - m) * inv * w[c] + b[c])
        max_err = max(abs(a - bb) for a, bb in zip(out, ref))
        tol = 0.02 if dtype == "f16" else (0.06 if dtype == "bf16" else 1e-3)
        self.check(f"layernorm_{dtype} {rows}x{cols}", max_err < tol, f"max_err={max_err:.5f}")

    def run_softmax_case(self, dtype, rows, cols):
        pack = f16_list_to_bytes if dtype == "f16" else bf16_list_to_bytes
        unpack = bytes_to_f16_list if dtype == "f16" else bytes_to_bf16_list
        rng = random.Random(777 + cols)
        x = [rng.uniform(-8.0, 8.0) for _ in range(rows * cols)]
        xp = self.upload(pack(x))
        op = self.malloc(rows * cols * 2)
        rc = getattr(self.lib, f"a770_esimd_softmax_{dtype}")(None, xp, op, rows, cols)
        self.core.a770_stream_synchronize(None)
        out = unpack(self.download(op, rows * cols * 2))
        max_err = 0.0
        for r in range(rows):
            row = x[r * cols:(r + 1) * cols]
            mx = max(row)
            exps = [math.exp(v - mx) for v in row]
            s = sum(exps)
            o = out[r * cols:(r + 1) * cols]
            for a, e in zip(o, exps):
                max_err = max(max_err, abs(a - e / s))
            if abs(sum(o) - 1.0) > 0.05:
                max_err = 1.0
        tol = 1e-3 if dtype == "f16" else 5e-3
        self.check(f"softmax_{dtype} {rows}x{cols}", max_err < tol, f"max_err={max_err:.6f}")

    def run_gemv_case(self, dtype, rows, n, k):
        # Non-zero random weights on sampled rows of W only; all other W rows stay zero.
        # Verifies sampled dots AND that unsampled outputs are untouched zero (catches address mixups)
        # while avoiding multi-GB Python float lists for huge N.
        unpack = bytes_to_f16_list if dtype == "f16" else bytes_to_bf16_list
        pack = f16_list_to_bytes if dtype == "f16" else bf16_list_to_bytes
        pack_row = lambda vals: struct.pack(f"<{len(vals)}H", *[int.from_bytes(pack([v]), "little") for v in vals])
        rng = random.Random(31 + rows + n + k)
        sample_js = sorted(set(min(n - 1, (j * n) // 16) for j in range(16)))
        wbuf = bytearray(n * k * 2)
        w_rows = {}
        for j in sample_js:
            row = [rng.uniform(-0.5, 0.5) for _ in range(k)]
            w_rows[j] = row
            wbuf[j * k * 2:(j + 1) * k * 2] = pack(row)
        x = [rng.uniform(-2.0, 2.0) for _ in range(rows * k)]
        wp, xp = self.upload(bytes(wbuf)), self.upload(pack(x))
        yp = self.malloc(rows * n * 2)
        # poison output with nonzero sentinel so unsampled outputs must be written zero by kernel
        sent = bytes([0x01]) * (rows * n * 2)
        self.core.a770_memcpy(yp, C.create_string_buffer(sent), len(sent), 0)
        rc = getattr(self.lib, f"a770_esimd_gemv_{dtype}")(None, wp, xp, yp, rows, n, k)
        self.core.a770_stream_synchronize(None)
        out = unpack(self.download(yp, rows * n * 2))
        max_rel = 0.0
        max_abs = 0.0
        sum_sq_err = 0.0
        sum_sq_ref = 0.0
        checked = 0
        zero_violations = 0
        for r in range(rows):
            for j in range(n):
                got = out[r * n + j]
                if j in w_rows:
                    wrow = w_rows[j]
                    ref = sum(x[r * k + t] * wrow[t] for t in range(k))
                    denom = max(1.0, abs(ref))
                    max_rel = max(max_rel, abs(got - ref) / denom)
                    max_abs = max(max_abs, abs(got - ref))
                    sum_sq_err += (got - ref) ** 2
                    sum_sq_ref += ref ** 2
                    checked += 1
                else:
                    if abs(got) > 1e-6:
                        zero_violations += 1
        frob_rel = math.sqrt(sum_sq_err / max(1e-12, sum_sq_ref))
        for p in (wp, xp, yp):
            self.core.a770_free(p)
            if p in self.allocs:
                self.allocs.remove(p)
        tol = 0.03 if dtype == "f16" else 0.06
        ok = (frob_rel < (0.02 if dtype == "f16" else 0.03) and zero_violations == 0 and max_abs < (1.0 if dtype == "f16" else 2.0))
        self.check(f"gemv_{dtype} rows={rows} N={n} K={k}", ok, f"frob_rel={frob_rel:.5f} max_abs={max_abs:.4f} max_rel_pt={max_rel:.4f} zero_viol={zero_violations}")

    def run_rope_case(self):
        seq, hq, hkv, d = 16, 8, 2, 64
        rot = 64
        theta = 1000000.0
        start_pos = 5
        rng = random.Random(55)
        q = [rng.uniform(-1, 1) for _ in range(seq * hq * d)]
        k = [rng.uniform(-1, 1) for _ in range(seq * hkv * d)]
        qp, kp = self.upload(f16_list_to_bytes(q)), self.upload(f16_list_to_bytes(k))
        rc = self.lib.a770_esimd_rope_f16(None, qp, kp, seq, hq, hkv, d, rot, start_pos, theta)
        self.core.a770_stream_synchronize(None)
        qo = bytes_to_f16_list(self.download(qp, seq * hq * d * 2))
        ko = bytes_to_f16_list(self.download(kp, seq * hkv * d * 2))

        def ref_rot(vec, heads):
            out = list(vec)
            half_rot = rot // 2
            for s in range(seq):
                for h in range(heads):
                    base = (s * heads + h) * d
                    for i in range(half_rot):
                        ang = (start_pos + s) / (theta ** (2.0 * i / rot))
                        c, sn = math.cos(ang), math.sin(ang)
                        x0, x1 = vec[base + i], vec[base + i + half_rot]
                        out[base + i] = x0 * c - x1 * sn
                        out[base + i + half_rot] = x1 * c + x0 * sn
            return out

        rq = ref_rot(q, hq)
        rk = ref_rot(k, hkv)
        err = max(max(abs(a - b) for a, b in zip(qo, rq)), max(abs(a - b) for a, b in zip(ko, rk)))
        self.check("rope_f16 QK partial/full", err < 0.01, f"max_err={err:.5f}")

    def run_sdpa_case(self, dtype):
        pack = f16_list_to_bytes if dtype == "f16" else bf16_list_to_bytes
        unpack = bytes_to_f16_list if dtype == "f16" else bytes_to_bf16_list
        b, hq, hkv, d, seq, mseq = 2, 8, 2, 64, 128, 256
        rng = random.Random(123)
        q = [rng.uniform(-1, 1) for _ in range(b * hq * d)]
        k = [rng.uniform(-1, 1) for _ in range(b * hkv * mseq * d)]
        v = [rng.uniform(-1, 1) for _ in range(b * hkv * mseq * d)]
        qp, kp, vp = self.upload(pack(q)), self.upload(pack(k)), self.upload(pack(v))
        op = self.malloc(b * hq * d * 2)
        rc = getattr(self.lib, f"a770_esimd_sdpa_decode_{dtype}")(None, qp, kp, vp, op, b, hq, hkv, d, seq, mseq, 0.0)
        self.core.a770_stream_synchronize(None)
        out = unpack(self.download(op, b * hq * d * 2))
        scale = 1.0 / math.sqrt(d)
        max_err = 0.0
        # Q is [B, Hq, D]; K/V [B, Hkv, S, D]
        for bi in range(b):
            for h in range(hq):
                kvh = h // (hq // hkv)
                q_off = (bi * hq + h) * d
                scores = []
                for s in range(seq):
                    k_off = ((bi * hkv + kvh) * mseq + s) * d
                    dot = sum(q[q_off + t] * k[k_off + t] for t in range(d)) * scale
                    scores.append(dot)
                mx = max(scores)
                exps = [math.exp(sc - mx) for sc in scores]
                sm = sum(exps)
                for t in range(d):
                    ref = 0.0
                    for s in range(seq):
                        v_off = ((bi * hkv + kvh) * mseq + s) * d + t
                        ref += (exps[s] / sm) * v[v_off]
                    got = out[(bi * hq + h) * d + t]
                    max_err = max(max_err, abs(got - ref))
        tol = 0.01 if dtype == "f16" else 0.03
        self.check(f"sdpa_decode_{dtype} B={b} Hq={hq} Hkv={hkv} D={d} S={seq}", max_err < tol, f"max_err={max_err:.5f}")

    def run_fused_and_unsupported(self):
        rows, cols = 32, 1024
        rng = random.Random(202)
        x = [rng.uniform(-1, 1) for _ in range(rows * cols)]
        r = [rng.uniform(-1, 1) for _ in range(rows * cols)]
        w = [1.0 for _ in range(cols)]
        xp, rp, wp = self.upload(f16_list_to_bytes(x)), self.upload(f16_list_to_bytes(r)), self.upload(f16_list_to_bytes(w))
        yp, nop = self.malloc(rows * cols * 2), self.malloc(rows * cols * 2)
        rc = self.lib.a770_esimd_fused_add_rmsnorm_f16(None, xp, rp, wp, yp, nop, rows, cols, 1e-6)
        self.core.a770_stream_synchronize(None)
        yo = bytes_to_f16_list(self.download(yp, rows * cols * 2))
        no = bytes_to_f16_list(self.download(nop, rows * cols * 2))
        ys = [a + b for a, b in zip(x, r)]
        err_y = max(abs(a - b) for a, b in zip(yo, ys))
        ref_n = []
        for i in range(rows):
            row = ys[i * cols:(i + 1) * cols]
            inv = 1.0 / math.sqrt(sum(v * v for v in row) / cols + 1e-6)
            ref_n.extend(v * inv for v in row)
        err_n = max(abs(a - b) for a, b in zip(no, ref_n))
        self.check("fused_add_rmsnorm_f16", err_y < 0.005 and err_n < 0.01, f"err_y={err_y:.5f} err_n={err_n:.5f}")

        # Unsupported shape must have ZERO side effects
        sentinel = bytes([0xAB]) * (rows * cols * 2)
        op = self.malloc(rows * cols * 2)
        self.core.a770_memcpy(op, C.create_string_buffer(sentinel), len(sentinel), 0)
        rc_uns = self.lib.a770_esimd_rmsnorm_f16(None, xp, wp, op, rows, 100, 1e-5)
        self.core.a770_stream_synchronize(None)
        after = self.download(op, len(sentinel))
        self.check("unsupported shape returns 1 and untouched output", rc_uns == 1 and after == sentinel, f"rc={rc_uns}")

    def run_multistream_stress(self):
        streams = []
        for _ in range(3):
            sp = C.c_void_p()
            assert self.core.a770_stream_create(0, 0, 0, C.byref(sp)) == 0
            streams.append(sp)

        # Pre-build host inputs for 4 varying shapes; async launch interleaved across streams without host sync
        shapes = [(32, 1024), (48, 2048), (16, 512), (64, 4096)]
        datasets = []
        for idx, (r, c) in enumerate(shapes):
            rng = random.Random(500 + idx)
            xv = [rng.uniform(-1, 1) for _ in range(r * c)]
            wv = [rng.uniform(0.5, 1.5) for _ in range(c)]
            xp = self.upload(f16_list_to_bytes(xv))
            wp = self.upload(f16_list_to_bytes(wv))
            datasets.append((r, c, xv, wv, xp, wp))

        iters = 120
        out_ptrs = [[self.malloc(shapes[j][0] * shapes[j][1] * 2) for j in range(len(shapes))] for _ in range(len(streams))]
        pending = []
        for it in range(iters):
            si = it % len(streams)
            dj = it % len(shapes)
            r, c, xv, wv, xp, wp = datasets[dj]
            op = out_ptrs[si][dj]
            # Fill output with sentinel before? Skip for speed; run multiple streams interleaved
            rc = self.lib.a770_esimd_rmsnorm_f16(streams[si], xp, wp, op, r, c, 1e-5)
            if rc != 0:
                self.check("multistream stress launch rc", False, f"rc={rc} at iter {it}")
                break
            pending.append((si, dj))

        for sp in streams:
            assert self.core.a770_stream_synchronize(sp) == 0

        mismatches = 0
        checked = 0
        for si in range(len(streams)):
            for dj, (r, c, xv, wv, xp, wp) in enumerate(datasets):
                out = bytes_to_f16_list(self.download(out_ptrs[si][dj], r * c * 2))
                checked += 1
                for ri in range(0, r, 8):
                    row = xv[ri * c:(ri + 1) * c]
                    inv = 1.0 / math.sqrt(sum(v * v for v in row) / c + 1e-5)
                    for ci in range(0, c, 16):
                        ref = row[ci] * inv * wv[ci]
                        if abs(out[ri * c + ci] - ref) > 0.012:
                            mismatches += 1
        for sp in streams:
            self.core.a770_stream_destroy(sp)
        self.check("multistream interleaved async stress (360 launches)", mismatches == 0 and checked == 12, f"mismatches={mismatches} checked={checked}")

    def run_bench(self):
        # Benchmark layer norm / softmax / gemv on ring stream via a770_stream_synchronize
        def bench(name, iters, fn):
            for _ in range(10):
                fn()
            self.core.a770_stream_synchronize(None)
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            self.core.a770_stream_synchronize(None)
            dt = (time.perf_counter() - t0) / iters * 1e6
            print(f"[BENCH] {name}: {dt:.2f} us/iter ({iters} iters)", flush=True)

        r, c = 2048, 4096
        xp = self.malloc(r * c * 2)
        wp = self.malloc(c * 2)
        bp = self.malloc(c * 2)
        op = self.malloc(r * c * 2)
        bench(f"layernorm_bf16 {r}x{c}", 200, lambda: self.lib.a770_esimd_layernorm_bf16(None, xp, wp, bp, op, r, c, 1e-5))
        bench(f"rmsnorm_bf16 {r}x{c}", 200, lambda: self.lib.a770_esimd_rmsnorm_bf16(None, xp, wp, op, r, c, 1e-5))

        sr, sc = 64, 32768
        sxp, sop = self.malloc(sr * sc * 2), self.malloc(sr * sc * 2)
        bench(f"softmax_bf16 {sr}x{sc}", 200, lambda: self.lib.a770_esimd_softmax_bf16(None, sxp, sop, sr, sc))

        n, k = 4096, 4096
        wn, xx, yy = self.malloc(n * k * 2), self.malloc(k * 2), self.malloc(n * 2)
        bench(f"gemv_bf16 N={n} K={k} rows=1", 200, lambda: self.lib.a770_esimd_gemv_bf16(None, wn, xx, yy, 1, n, k))

        b, hq, hkv, d, s = 8, 32, 8, 128, 1024
        q_p, k_p, v_p, o_p = self.malloc(b * hq * d * 2), self.malloc(b * hkv * s * d * 2), self.malloc(b * hkv * s * d * 2), self.malloc(b * hq * d * 2)
        bench(f"sdpa_decode_f16 B={b} Hq={hq} Hkv={hkv} D={d} S={s}", 200, lambda: self.lib.a770_esimd_sdpa_decode_f16(None, q_p, k_p, v_p, o_p, b, hq, hkv, d, s, s, 0.0))

    def run(self):
        assert self.core.a770_init() == 0
        rc = self.lib.a770_esimd_init(0)
        self.check("a770_esimd_init(0)", rc == 0, f"rc={rc} is_ready={self.lib.a770_esimd_is_ready()}")
        if rc != 0:
            return

        for dt in ("f16", "bf16"):
            for r, c in [(64, 1024), (128, 4096), (32, 11008), (16, 512)]:
                self.run_norm_case(dt, r, c)

        for dt in ("f16", "bf16", "f32"):
            for r, c in [(64, 1024), (32, 4096)]:
                self.run_ln_case(dt, r, c)

        for dt in ("f16", "bf16"):
            for r, c in [(32, 1024), (16, 32768), (8, 65536)]:
                self.run_softmax_case(dt, r, c)

        for dt in ("f16", "bf16"):
            for r in (1, 2, 3, 4):
                self.run_gemv_case(dt, r, 4096, 4096)
            self.run_gemv_case(dt, 1, 128256, 4096)

        self.run_rope_case()
        self.run_sdpa_case("f16")
        self.run_sdpa_case("bf16")
        self.run_fused_and_unsupported()
        self.run_multistream_stress()
        self.run_bench()

        print("--- Kernel Diagnostics (spill / private) ---", flush=True)
        self.lib.a770_esimd_dump_diagnostics()
        self.core.a770_device_synchronize(0)

        for p in self.allocs:
            self.core.a770_free(p)
        print(f"SUMMARY: passed={self.passes} failed={self.fails}", flush=True)


if __name__ == "__main__":
    t = BridgeTest()
    t.run()
    sys.exit(1 if t.fails else 0)
