"""Boundary and autograd tests for Layer B FP16 matmul -> .float() fusion.

Standalone regression test; does not modify or import any scored benchmark.
Run with xpu-daily after enabling cuda_a770 (e.g. CUDA_A770_AUTO_SHIM=1).
"""
from __future__ import annotations

import os
import subprocess
import sys
from functools import partial, reduce
from pathlib import Path

import torch
import torch.nn as nn


def _maybe_enable_shim() -> None:
    if os.environ.get("CUDA_A770_AUTO_SHIM") == "1" or "--auto-shim" in sys.argv:
        import cuda_a770

        cuda_a770.enable()


def _same_grad(u, v) -> bool:
    return (u is None and v is None) or (u is not None and v is not None and torch.equal(u, v))


def main() -> int:
    _maybe_enable_shim()
    import cuda_a770

    if "--env-off-child" in sys.argv:
        gen = torch.Generator(device="cpu").manual_seed(7)
        a = torch.randn(512, 128, generator=gen).half().cuda()
        b = torch.randn(128, 1024, generator=gen).half().cuda()
        got = torch.matmul(a, b).float()
        ok = torch.equal(got, torch.mm(a, b).float()) and got.dtype == torch.float32
        return 0 if ok else 1

    if not cuda_a770.is_enabled() or not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        print("[SKIP] cuda_a770 XPU hook is not active")
        return 0

    dev = torch.device("cuda")
    assert torch.empty(1, device=dev).device.type == "xpu"
    assert torch.mm is not torch.matmul

    checks = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append(bool(ok))
        print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""), flush=True)
        if not ok:
            raise AssertionError(f"{name}: {detail}")

    gen = torch.Generator(device="cpu").manual_seed(20261231)
    a = torch.randn(512, 128, generator=gen).half().to(dev)
    b = torch.randn(128, 1024, generator=gen).half().to(dev)
    c = torch.randn(512, 128, generator=gen).half().to(dev)
    d = torch.randn(128, 1024, generator=gen).half().to(dev)

    def native16(x, y):
        return torch.mm(x, y)

    def native_f32(x, y):
        return torch.mm(x, y).float()

    def wide_f32(x, y):
        return torch.mm(x.float(), y.float())

    ref64 = a.cpu().double() @ b.cpu().double()
    e_native = (native_f32(a, b).cpu().double() - ref64).abs().max().item()
    e_wide = (wide_f32(a, b).cpu().double() - ref64).abs().max().item()

    def assert_fused(name, out, x, y):
        ok = (
            out.dtype == torch.float32 and out.device.type == "xpu"
            and torch.equal(out, wide_f32(x, y)) and not torch.equal(out, native_f32(x, y))
        )
        record(name, ok)

    def assert_native_f32(name, out, x, y):
        record(name, out.dtype == torch.float32 and out.device.type == "xpu" and torch.equal(out, native_f32(x, y)))

    record("wide FP32 dot closer to FP64 reference than FP16-rounded dot", e_wide < e_native,
           f"max_abs_err {e_native:.6g} -> {e_wide:.6g}")

    assert_fused("a) torch.matmul(a, b).float()", torch.matmul(a, b).float(), a, b)

    def alias_fn(a, b):
        mm = torch.matmul
        return mm(a, b).float()
    assert_fused("a2) local alias mm(a, b).float()", alias_fn(a, b), a, b)
    assert_fused("a3) torch.matmul(a, b, out=None).float()", torch.matmul(a, b, out=None).float(), a, b)

    def stored_fn(a, b):
        t = torch.matmul(a, b)
        assert native16(a, b).dtype == t.dtype and torch.equal(t, native16(a, b))
        return t.float()
    assert_native_f32("b) t = matmul(a, b); t.float() native", stored_fn(a, b), a, b)

    def semi_fn(a, b):
        t = torch.matmul(a, b); return t.float()
    assert_native_f32("b2) semicolon stored temporary native", semi_fn(a, b), a, b)

    def arg_fn(a, b):
        return (lambda u, v: u)(torch.matmul(a, b), b)
    record("c) f(matmul(a, b), other) receives native FP16", torch.equal(arg_fn(a, b), native16(a, b)))

    def wrap_fn(a, b):
        return (lambda u: u)(torch.matmul(a, b)).float()
    assert_native_f32("c2) f(matmul(a, b)).float() native", wrap_fn(a, b), a, b)

    sum_left = torch.matmul(a, b).float() + torch.matmul(c, d)
    record("d) matmul(a,b).float() + matmul(c,d) fuses only first",
           torch.equal(sum_left, wide_f32(a, b) + native_f32(c, d)))
    sum_right = torch.matmul(a, b) + torch.matmul(c, d).float()
    record("d2) matmul(a,b) + matmul(c,d).float() fuses only second",
           torch.equal(sum_right, native_f32(a, b) + wide_f32(c, d)))

    record("e1) list comprehension of matmul().float() fuses",
           all(torch.equal(v, wide_f32(a, b)) for v in [torch.matmul(a, b).float() for _ in range(3)]))
    record("e2) list comprehension of bare matmul() stays FP16",
           all(torch.equal(v, native16(a, b)) for v in [torch.matmul(a, b) for _ in range(3)]))

    def loop_stored(a, b):
        out = []
        for _ in range(3):
            a1 = torch.matmul(a, b)
            b1 = a1.float()
            out.append((a1, b1))
        return out
    record("e3) loop a1=matmul; b1=a1.float() stays native",
           all(torch.equal(a1, native16(a, b)) and torch.equal(b1, native_f32(a, b)) for a1, b1 in loop_stored(a, b)))

    record("e4) generator of matmul().float() fuses on iteration",
           all(torch.equal(v, wide_f32(a, b)) for v in (torch.matmul(a, b).float() for _ in range(3))))

    out_buf = torch.empty((512, 1024), dtype=torch.float16, device=dev)
    ret = torch.matmul(a, b, out=out_buf)
    record("out= writes native FP16 into provided buffer and returns it",
           ret is out_buf and torch.equal(out_buf, native16(a, b)))
    record("matmul(out=out_buf).float() keeps native FP16 rounding",
           torch.equal(torch.matmul(a, b, out=out_buf).float(), native_f32(a, b)))

    for label, ctx in (
        ("autocast('cuda', fp16)", lambda: torch.autocast("cuda", dtype=torch.float16)),
        ("autocast('xpu', fp16)", lambda: torch.autocast("xpu", dtype=torch.float16)),
        ("amp.autocast('cuda', fp16)", lambda: torch.amp.autocast("cuda", dtype=torch.float16)),
        ("cuda.amp.autocast(fp16)", lambda: torch.cuda.amp.autocast(dtype=torch.float16)),
    ):
        with ctx():
            is_ac = torch.is_autocast_enabled("xpu")
            got = torch.matmul(a, b).float()
            ref = torch.mm(a, b).float()
        record(f"{label} blocks fusion", is_ac and torch.equal(got, ref))

    y0 = torch.matmul(a, b).float()
    bw_err = False
    try:
        y0.sum().backward()
    except RuntimeError:
        bw_err = True
    record("grad enabled with non-grad inputs produces non-grad output", not y0.requires_grad and y0.grad_fn is None and bw_err)

    for ga_flag, gb_flag in ((True, False), (False, True), (True, True)):
        xa = a.clone().detach().requires_grad_(ga_flag)
        xb = b.clone().detach().requires_grad_(gb_flag)
        ra = a.clone().detach().requires_grad_(ga_flag)
        rb = b.clone().detach().requires_grad_(gb_flag)
        got = torch.matmul(xa, xb).float()
        ref = torch.mm(ra, rb).float()
        got.sum().backward()
        ref.sum().backward()
        record(f"backward native for requires_grad=({ga_flag}, {gb_flag})",
               torch.equal(got, ref) and _same_grad(xa.grad, ra.grad) and _same_grad(xb.grad, rb.grad)
               and (xa.grad is None or xa.grad.dtype == torch.float16))

    with torch.no_grad():
        assert_fused("torch.no_grad() non-grad inputs still fuse", torch.matmul(a, b).float(), a, b)

    p = nn.Parameter(a.clone(), requires_grad=False)
    assert_native_f32("nn.Parameter subclass conservatively native", torch.matmul(p, b).float(), a, b)

    small_a = torch.randn(4, 128, generator=gen).half().to(dev)
    small_b = torch.randn(128, 64, generator=gen).half().to(dev)
    assert_native_f32("small skinny matmul .float() blocked by buffer guard", torch.matmul(small_a, small_b).float(), small_a, small_b)

    nc_a = torch.randn(128, 512, generator=gen).half().to(dev).t()
    assert_fused("non-contiguous FP16 input .float() exact", torch.matmul(nc_a, b).float(), nc_a, b)

    ba = torch.randn(2, 512, 128, generator=gen).half().to(dev)
    bb = torch.randn(2, 128, 1024, generator=gen).half().to(dev)
    record("3D batched matmul .float() stays native FP16 rounding",
           torch.equal(torch.matmul(ba, bb).float(), torch.bmm(ba, bb).float()))

    ra = torch.randn(512, 128, generator=gen).half().to(dev)
    rb = torch.randn(128, 512, generator=gen).half().to(dev)
    rc = torch.randn(512, 1024, generator=gen).half().to(dev)
    record("C-indirect reduce(torch.matmul, ...) stays native chain",
           torch.equal(reduce(torch.matmul, [ra, rb, rc]).float(), torch.mm(torch.mm(ra, rb), rc).float()))
    record("C-indirect next(map(partial(matmul))).float() stays native",
           torch.equal(next(map(partial(torch.matmul, other=b), [a])).float(), native_f32(a, b)))

    env = os.environ.copy()
    env["CUDA_A770_FUSE_MATMUL_FLOAT"] = "0"
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--env-off-child"], env=env, timeout=120)
    record("CUDA_A770_FUSE_MATMUL_FLOAT=0 disables fusion", proc.returncode == 0)

    cuda_a770.disable()
    assert_native_f32("cuda_a770.disable() restores native torch.matmul", torch.matmul(a, b).float(), a, b)

    print(f"=== MATMUL FLOAT FUSION TEST PASSED: {sum(checks)}/{len(checks)} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
