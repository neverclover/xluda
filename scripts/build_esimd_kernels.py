#!/usr/bin/env python3
"""Build XLUDA's self-written ESIMD kernels (paged decode SDPA + CSR seq_lens helper) into DG2 .zebin.

Outputs land in python/cuda_a770/kernels_dg2/ and their sha256/bytes are merged into manifest.json.
All intermediate files stay under build/esimd_kernels/ and G:\\xluda-esimd\\tmp (or TEMP).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src" / "esimd_kernels"
BUILD_ROOT = ROOT / "build" / "esimd_kernels"
OUT_DIR = ROOT / "python" / "cuda_a770" / "kernels_dg2"
TEMP_DIR = Path(os.environ.get("XLUDA_BUILD_TMP", r"G:\xluda-esimd\tmp"))

TEMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)

COMPILER_BIN = Path(r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin")
BIN_COMPILER = COMPILER_BIN / "compiler"
ICPX = str(COMPILER_BIN / "icpx.exe")
SPL = str(BIN_COMPILER / "sycl-post-link.exe")
LLVM_SPIRV = str(BIN_COMPILER / "llvm-spirv.exe")
LLVM_LINK = str(BIN_COMPILER / "llvm-link.exe")
CLIB_DIR = Path(r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib")
OCLOC = str(r"C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin\ocloc.exe")

SPIRV_FLAGS = [
    "-spirv-max-version=1.5",
    "-spirv-debug-info-version=nonsemantic-shader-200",
    "-spirv-allow-unknown-intrinsics=llvm.genx.",
    "-spirv-ext=-all,+SPV_EXT_shader_atomic_float_add,+SPV_EXT_shader_atomic_float_min_max,+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_float_controls,+SPV_KHR_bit_instructions,+SPV_KHR_expect_assume,+SPV_KHR_linkonce_odr,+SPV_INTEL_subgroups,+SPV_INTEL_media_block_io,+SPV_INTEL_device_side_avc_motion_estimation,+SPV_INTEL_fpga_loop_controls,+SPV_INTEL_unstructured_loop_controls,+SPV_INTEL_fpga_reg,+SPV_INTEL_blocking_pipes,+SPV_INTEL_function_pointers,+SPV_INTEL_kernel_attributes,+SPV_INTEL_io_pipes,+SPV_INTEL_inline_assembly,+SPV_INTEL_arbitrary_precision_integers,+SPV_INTEL_float_controls2,+SPV_INTEL_vector_compute,+SPV_INTEL_fast_composite,+SPV_INTEL_arbitrary_precision_fixed_point,+SPV_INTEL_arbitrary_precision_floating_point,+SPV_INTEL_variable_length_array,+SPV_INTEL_fp_fast_math_mode,+SPV_INTEL_long_composites,+SPV_INTEL_arithmetic_fence,+SPV_INTEL_global_variable_decorations,+SPV_INTEL_cache_controls,+SPV_INTEL_fpga_buffer_location,+SPV_INTEL_fpga_argument_interfaces,+SPV_INTEL_fpga_invocation_pipelining_attributes,+SPV_INTEL_fpga_latency_control,+SPV_KHR_shader_clock,+SPV_INTEL_bindless_images,+SPV_INTEL_task_sequence,+SPV_INTEL_int4,+SPV_EXT_float8,+SPV_INTEL_optnone,+SPV_INTEL_bfloat16_conversion,+SPV_INTEL_joint_matrix,+SPV_INTEL_hw_thread_queries,+SPV_KHR_uniform_group_instructions,+SPV_INTEL_masked_gather_scatter,+SPV_INTEL_tensor_float32_conversion,+SPV_KHR_non_semantic_info,+SPV_KHR_cooperative_matrix,+SPV_EXT_shader_atomic_float16_add,+SPV_INTEL_memory_access_aliasing",
]


def run_cmd(cmd, cwd, log_path, timeout=300):
    env = dict(os.environ)
    env["TEMP"] = str(TEMP_DIR)
    env["TMP"] = str(TEMP_DIR)
    p = subprocess.run(
        [str(c) for c in cmd], cwd=str(cwd), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", timeout=timeout,
    )
    Path(log_path).write_text(
        "CMD: " + subprocess.list2cmdline([str(c) for c in cmd]) + "\n" + p.stdout,
        encoding="utf-8",
    )
    if p.returncode != 0:
        print(f"[FAIL] rc={p.returncode} cmd={Path(str(cmd[0])).name} log={log_path}")
        print("\n".join(p.stdout.splitlines()[-35:]))
    return p.returncode, p.stdout


def entry_point_names(data):
    words = list(struct.unpack("<%dI" % (len(data) // 4), data))
    assert words[0] == 0x07230203, "not SPIR-V"
    names = []
    pos = 5
    while pos < len(words):
        wc = words[pos] >> 16
        op = words[pos] & 0xFFFF
        if op == 15:
            raw = b"".join(struct.pack("<I", x) for x in words[pos + 3:pos + wc])
            nul = raw.index(0)
            names.append(raw[:nul].decode("utf-8"))
        pos += wc
    return names


def parse_ze_info(dump_dir):
    ze_path = dump_dir / ".ze_info"
    if not ze_path.exists():
        return {}
    text = ze_path.read_text(encoding="utf-8", errors="replace")
    grfs = [int(m.group(1)) for m in re.finditer(r"grf_count:\s*(\d+)", text)]
    slms = [int(m.group(1)) for m in re.finditer(r"slm_size:\s*(\d+)", text)]
    arg_indices = sorted({int(m.group(1)) for m in re.finditer(r"arg_index:\s*(\d+)", text)})
    scratch = []
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if "per_thread_memory_buffers" in l:
            buf = []
            for j in range(i + 1, min(i + 14, len(lines))):
                if lines[j].startswith("...") or lines[j].startswith("  - name:"):
                    break
                buf.append(lines[j])
            for m in re.finditer(r"type:\s*scratch.*?size:\s*(\d+)", "\n".join(buf), re.S):
                scratch.append(int(m.group(1)))
    return {"grf_count": grfs, "slm_size": slms, "arg_indices": arg_indices, "scratch_sizes": scratch}


def build_target(tag, src_name, out_stem, expected_args, out_dir=None):
    dest_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    src = SRC_DIR / src_name
    work = BUILD_ROOT / f"{tag}_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    dest_dir.mkdir(parents=True, exist_ok=True)

    bc0, bc1, bc2 = work / "step0.bc", work / "step1.bc", work / "step2.bc"
    rc, _ = run_cmd(
        [ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
         "-O3", "-std=c++17", "-c", src, "-o", bc0],
        work, work / "1_icpx.log",
    )
    if rc != 0 or not bc0.exists():
        return None

    rc, _ = run_cmd([LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings"], work, work / "1b_llvm_link0.log")
    if rc != 0:
        return None
    dev_libs = sorted(CLIB_DIR.glob("libsycl-*.bc"))
    rc, _ = run_cmd([LLVM_LINK, "-only-needed", bc1] + dev_libs + ["-o", bc2, "--suppress-warnings"],
                    work, work / "1c_llvm_link1.log", timeout=300)
    if rc != 0 or not bc2.exists():
        return None

    table = work / "postlink.table"
    rc, _ = run_cmd(
        [SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
         "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
         "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
         "-split-esimd", "-lower-esimd",
         "-out-dir", work, "-o", table.name, bc2],
        work, work / "2_postlink.log",
    )
    if rc != 0 or not table.exists():
        return None

    rows = []
    for line in table.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("["):
            rows.append(line.split("|"))

    modules_out = []
    for i, row in enumerate(rows):
        code_p = Path(row[0])
        if not code_p.is_absolute():
            cand = (work / code_p).resolve()
            code_p = cand if cand.exists() else (work.parent / code_p).resolve()
        spv = work / f"mod{i}.spv"
        rc, _ = run_cmd([LLVM_SPIRV, code_p, "-o", spv] + SPIRV_FLAGS, work, work / f"3_spirv_{i}.log")
        if rc != 0 or not spv.exists():
            return None
        names = entry_point_names(spv.read_bytes())
        print(f"[{tag}] mod{i} entry points: {names}")
        if not names:
            continue
        if len(names) != 1:
            print(f"[FAIL] expected 1 kernel entry in ESIMD module, got {names}")
            return None

        bin_base = work / f"{tag}_native"
        for stale in (Path(str(bin_base) + ".bin"), Path(str(bin_base) + ".zebin")):
            if stale.exists():
                stale.unlink()
        rc, oclog = run_cmd(
            [OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
             "-output", bin_base, "-output_no_suffix"],
            work, work / f"4_ocloc_{i}.log",
        )
        bin_file = Path(str(bin_base) + ".bin")
        if rc != 0 or not bin_file.exists() or bin_file.read_bytes()[:4] != b"\x7fELF":
            print(f"[FAIL] ocloc did not produce native ELF for {tag}")
            return None
        m_spill = re.search(r"Spill memory used\s*=\s*(\d+)", oclog)
        spill_b = int(m_spill.group(1)) if m_spill else 0

        final_zebin = dest_dir / f"{out_stem}.zebin"
        shutil.copyfile(bin_file, final_zebin)

        dump_dir = BUILD_ROOT / f"{tag}_disasm"
        if dump_dir.exists():
            shutil.rmtree(dump_dir)
        run_cmd([OCLOC, "disasm", "-file", final_zebin, "-dump", dump_dir], work, work / f"5_disasm_{i}.log")
        ze_info = parse_ze_info(dump_dir)
        print(f"[OK] {final_zebin.name}: size={final_zebin.stat().st_size}B entry={names[0]} info={ze_info} spill={spill_b}")
        if spill_b != 0 or (ze_info.get("scratch_sizes") and any(ze_info["scratch_sizes"])):
            print(f"[FAIL] spill/scratch memory present for {tag}: spill={spill_b} {ze_info}")
            return None
        if ze_info.get("arg_indices") and ze_info["arg_indices"] != list(range(expected_args)):
            print(f"[FAIL] unexpected arg_indices {ze_info['arg_indices']} != 0..{expected_args - 1}")
            return None
        raw = final_zebin.read_bytes()
        modules_out.append({
            "entry_name": names[0],
            "num_args_expected": expected_args,
            "spill_bytes_ocloc": spill_b,
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            **ze_info,
        })

    return modules_out[0] if len(modules_out) == 1 else None


def main():
    targets = [
        ("paged_d128", "paged_decode_d128.cpp", "paged_decode_f16_d128", 12),
        ("paged_d64", "paged_decode_d64.cpp", "paged_decode_f16_d64", 12),
        ("seq_lens_csr", "seq_lens_from_csr.cpp", "seq_lens_from_csr", 5),
        ("silu_mul_f16", "silu_and_mul_f16.cpp", "silu_and_mul_f16", 4),
        ("gelu_mul_f16", "gelu_and_mul_f16.cpp", "gelu_and_mul_f16", 4),
        ("rope_packed_f16", "rope_packed_f16.cpp", "rope_packed_f16", 16),
        ("kv_append_f16", "kv_append_paged_f16.cpp", "kv_append_paged_f16", 21),
        ("gemv_bf16_t2b_opt", "gemv_bf16_opt.cpp", "gemv_bf16_t2b_opt", 5),
        ("swiglu_bf16_opt", "swiglu_bf16_opt.cpp", "swiglu_bf16_opt", 4),
        ("row_absmax_f16_opt", "row_absmax_f16_opt.cpp", "row_absmax_f16_opt", 4),
        ("gemm_skinny_f16_opt", "gemm_skinny_f16_opt.cpp", "gemm_skinny_f16_opt", 6),
        ("int8_dot_gemv_i32_opt", "int8_dot_gemv_i32_opt.cpp", "int8_dot_gemv_i32_opt", 5),
        ("gdn_recurrent_f32", "gdn_recurrent_f32.cpp", "gdn_recurrent_f32", 12),
        ("gdn_prep_bthd_f32", "gdn_prep_bthd_f32.cpp", "gdn_prep_bthd_f32", 19),
    ]
    # LayerNorm opt shares one compiled .zebin across fixed-group-size bx bucket stems
    # (group size is bound on the native kernel handle via zeKernelSetGroupSize, not baked in .zebin).
    ln_fanout_tag, ln_fanout_src, ln_fanout_n = ("layernorm_f16_t2b_opt", "layernorm_f16_opt.cpp", 6)
    ln_bx_buckets = (16, 48)
    ln_bucket_stems = [f"layernorm_f16_t2b_opt_bx{b}" for b in ln_bx_buckets]
    only = set()
    if "--only" in sys.argv:
        i = sys.argv.index("--only")
        if i + 1 < len(sys.argv):
            only = {s.strip() for s in sys.argv[i + 1].split(",") if s.strip()}
    manifest_path = OUT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.setdefault("kernels", {})
    manifest["custom_kernel_sources"] = "src/esimd_kernels (XLUDA custom ESIMD kernels: paged decode, activation/norm, opt BF16 GEMV & FP16 LayerNorm; math reference Aurex MIT, scripts/build_esimd_kernels.py)"

    all_ok = True
    for tag, src_name, out_stem, n_args in targets:
        if only and tag not in only and out_stem not in only:
            continue
        info = build_target(tag, src_name, out_stem, n_args)
        if not info:
            all_ok = False
            continue
        manifest["kernels"][f"{out_stem}.zebin"] = {
            "sha256": info["sha256"],
            "bytes": info["bytes"],
            "source": "src/esimd_kernels",
            "entry_name": info["entry_name"],
            "num_args": info["num_args_expected"],
        }
        print(f"[MANIFEST] {out_stem}.zebin sha256={info['sha256']}")

    want_ln = (not only) or (ln_fanout_tag in only) or any(s in only for s in ln_bucket_stems)
    if want_ln:
        keep_names = {f"{s}.zebin" for s in ln_bucket_stems} | {f"{ln_fanout_tag}.zebin"}
        # Remove stale opt LN bucket/base files from prior configurations so zebin == manifest == specs.
        for old_p in OUT_DIR.glob("layernorm_f16_t2b_opt*.zebin"):
            if old_p.name not in keep_names or old_p.name == f"{ln_fanout_tag}.zebin":
                old_p.unlink()
            manifest["kernels"].pop(old_p.name, None)
        staging = BUILD_ROOT / f"{ln_fanout_tag}_staging_out"
        if staging.exists():
            shutil.rmtree(staging)
        info = build_target(ln_fanout_tag, ln_fanout_src, ln_fanout_tag, ln_fanout_n, out_dir=staging)
        if not info:
            all_ok = False
        else:
            src_ze = staging / f"{ln_fanout_tag}.zebin"
            for b, stem in zip(ln_bx_buckets, ln_bucket_stems):
                dst = OUT_DIR / f"{stem}.zebin"
                shutil.copyfile(src_ze, dst)
                raw = dst.read_bytes()
                assert hashlib.sha256(raw).hexdigest() == info["sha256"]
                manifest["kernels"][f"{stem}.zebin"] = {
                    "sha256": info["sha256"],
                    "bytes": info["bytes"],
                    "source": "src/esimd_kernels",
                    "entry_name": info["entry_name"],
                    "num_args": ln_fanout_n,
                }
                print(f"[MANIFEST] {stem}.zebin (bx={b}) sha256={info['sha256'][:16]}...")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("BUILD_ALL_OK" if all_ok else "BUILD_FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
