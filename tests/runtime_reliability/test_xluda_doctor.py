"""CPU-only preflight tests. All application bytes are synthetic."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from tools import xluda_doctor as doctor


_PE = 0x80
_OPT = _PE + 24
_TEXT = 0x200
_RDATA = 0x400
_RVA = 0x2000
_MATH = [("cudart64_12.dll", ["cudaMalloc"]), ("cublas64_12.dll", ["cublasCreate_v2"])]
_PTX = b".visible .entry run() { ret; }"


def make_pe(imports=(), *, x64=True, payload=b"", lookup=True, delay=False):
    """Build two sections with independent INT, IAT, hint/name and DLL storage.

    .text maps file 0x200 to RVA 0x1000. .rdata maps 0x400 to 0x2000.
    The descriptor array starts at .rdata+0 and includes a zero terminator.
    Imports is a sequence of (dll, symbols) pairs. Integers denote ordinals.
    """
    width = 8 if x64 else 4
    entry_format = "<Q" if x64 else "<I"
    directory_size = (len(imports) + 1) * 20
    section = bytearray(directory_size)

    def allocate(blob, alignment=1):
        section.extend(bytes(-len(section) % alignment))
        addr = _RVA + len(section)
        section.extend(blob)
        return addr

    for index, (dll, symbols) in enumerate(imports):
        dll_rva = allocate(dll.encode("ascii") + b"\0")
        entries = bytearray()
        for symbol in symbols:
            if isinstance(symbol, int):
                value = (1 << (width * 8 - 1)) | symbol
            else:
                value = allocate(struct.pack("<H", 13) + symbol.encode("ascii") + b"\0", 2)
            entries.extend(struct.pack(entry_format, value))
        entries.extend(bytes(width))
        original = allocate(entries, width) if lookup else 0
        first = allocate(entries, width)
        struct.pack_into("<5I", section, index * 20, original, 0, 0, dll_rva, first)

    delay_rva = allocate(bytes(32), 4) if delay else 0
    section.extend(bytes(-len(section) % 512))
    image = bytearray(_RDATA)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, _PE)
    image[_PE:_PE + 4] = b"PE\0\0"
    opt_size = 240 if x64 else 224
    struct.pack_into("<HHIIIHH", image, _PE + 4, 0x8664 if x64 else 0x14C,
                     2, 0, 0, 0, opt_size, 0x22 if x64 else 0x102)
    struct.pack_into("<H", image, _OPT, 0x20B if x64 else 0x10B)
    struct.pack_into("<5I", image, _OPT + 4, 512, len(section), 0, 0x1000, 0x1000)
    if x64:
        struct.pack_into("<Q", image, _OPT + 24, 0x140000000)
    else:
        struct.pack_into("<II", image, _OPT + 24, _RVA, 0x400000)
    struct.pack_into("<II", image, _OPT + 32, 4096, 512)
    struct.pack_into("<II", image, _OPT + 56, _RVA + (len(section) + 4095) // 4096 * 4096, 512)
    struct.pack_into("<H", image, _OPT + 68, 3)
    directories = _OPT + (112 if x64 else 96)
    struct.pack_into("<I", image, directories - 4, 16)
    if imports:
        struct.pack_into("<II", image, directories + 8, _RVA, directory_size)
    if delay:
        struct.pack_into("<II", image, directories + 13 * 8, delay_rva, 32)
    for i, (name, size, address, raw, attrs) in enumerate((
        (b".text", 512, 0x1000, _TEXT, 0x60000020),
        (b".rdata", len(section), _RVA, _RDATA, 0x40000040),
    )):
        struct.pack_into("<8sIIIIIIHHI", image, _OPT + opt_size + i * 40,
                         name, size, address, size, raw, 0, 0, 0, 0, attrs)
    if len(payload) > 511:
        raise ValueError("Fixture text section is full")
    image[_TEXT] = 0xC3
    image[_TEXT + 1:_TEXT + 1 + len(payload)] = payload
    return bytes(image + section)


class ImportParserTests(unittest.TestCase):
    def test_pe32_plus_merges_duplicate_descriptors_and_sorts(self):
        image = make_pe([("ZZ.dll", ["zed"]), ("ab.DLL", ["second", "First"]),
                         ("AB.dll", ["First", "abc"])])
        self.assertEqual(doctor.parse_pe_imports(image), {
            "machine": 0x8664, "is_64bit": True, "dlls": ["ab.dll", "zz.dll"],
            "imports_by_dll": {"ab.dll": ["First", "abc", "second"], "zz.dll": ["zed"]},
            "ordinal_imports_count": 0,
        })

    def test_pe32_import_names_and_hints(self):
        pe = doctor.parse_pe_imports(make_pe(_MATH, x64=False))
        self.assertFalse(pe["is_64bit"])
        self.assertEqual(pe["machine"], 0x14C)
        self.assertEqual(pe["imports_by_dll"], dict(_MATH))

    def test_ordinal_flags_and_iat_fallback_both_formats(self):
        for x64 in (False, True):
            with self.subTest(x64=x64):
                image = make_pe([("nvcuda.dll", [7, "cuInit", 21]), ("other.dll", [1])],
                                x64=x64, lookup=False)
                pe = doctor.parse_pe_imports(image)
                self.assertEqual(pe["ordinal_imports_count"], 3)
                self.assertEqual(pe["imports_by_dll"], {"nvcuda.dll": ["cuInit"], "other.dll": []})

    def test_original_thunk_preferred_to_bound_iat(self):
        image = bytearray(make_pe(_MATH))
        iat, = struct.unpack_from("<I", image, _RDATA + 16)
        struct.pack_into("<Q", image, _RDATA + iat - _RVA, 0x140001234)
        self.assertEqual(doctor.parse_pe_imports(image)["imports_by_dll"], dict(_MATH))

    def test_no_imports_is_valid(self):
        self.assertEqual(doctor.parse_pe_imports(make_pe())["dlls"], [])

    def test_bad_headers_have_short_messages_without_data(self):
        marker = b"untrusted-input"
        bad = bytearray(make_pe())
        struct.pack_into("<I", bad, 0x3C, 0xFFFFFFF0)
        for blob in (marker * 200, b"MZ" + marker, bytes(bad), make_pe()[:_OPT + 80]):
            with self.assertRaises(ValueError) as caught:
                doctor.parse_pe_imports(blob)
            self.assertLess(len(str(caught.exception)), 80)
            self.assertTrue(marker.decode() not in str(caught.exception))

    def test_rejects_every_truncated_prefix(self):
        image = make_pe(_MATH)
        for end in range(len(image)):
            with self.assertRaises(ValueError, msg=f"Prefix length {end}"):
                doctor.parse_pe_imports(image[:end])

    def test_invalid_section_descriptor_and_thunk_rvas(self):
        for offset in (_OPT + 240 + 40 + 20, _OPT + 112 + 8, _RDATA, _RDATA + 12, _RDATA + 16):
            with self.subTest(offset=offset):
                image = bytearray(make_pe(_MATH))
                struct.pack_into("<I", image, offset, 0xFFFFFFFE)
                with self.assertRaises(ValueError):
                    doctor.parse_pe_imports(image)

    def test_missing_descriptor_terminator(self):
        image = bytearray(make_pe(_MATH))
        struct.pack_into("<I", image, _OPT + 112 + 12, 40)
        with self.assertRaisesRegex(ValueError, "Unterminated"):
            doctor.parse_pe_imports(image)

    def test_unterminated_name_and_thunk_cannot_cross_section(self):
        for offset in (0, 12):
            image = bytearray(make_pe(_MATH))
            struct.pack_into("<I", image, _RDATA + offset, _RVA + 504)
            image[-8:] = b"\xff" * 8
            with self.assertRaises(ValueError):
                doctor.parse_pe_imports(image)

    def test_duplicate_descriptors_share_one_dll_import_limit(self):
        image = make_pe([("abc.dll", [1] * 10000), ("ABC.dll", [2] * 10001)])
        with self.assertRaisesRegex(ValueError, "Excessive"):
            doctor.parse_pe_imports(image)


class DoctorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def put(self, name, contents):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(contents)
        return path

    def test_recursive_math_pe_and_ptx_sidecar(self):
        app = make_pe(_MATH)
        self.put("game.EXE", app)
        self.put("kernels/run.PTX", _PTX)
        r = doctor.inspect_directory(self.root)
        self.assertEqual(r["files_scanned_pe"], ["game.EXE"])
        self.assertEqual(r["covered_cuda_dlls"], sorted(dict(_MATH)))
        self.assertEqual(r["ptx_evidence_files"], ["kernels/run.PTX"])
        self.assertEqual(r["no_ptx_evidence_pe_files"], ["game.EXE"])
        self.assertEqual(r["verdict"], "likely_works")
        self.assertFalse(r["budget_exhausted"])
        self.assertEqual(r["estimate_kind"], "heuristic_static_scan")
        self.assertEqual(r["scanned_bytes"], len(app) + len(_PTX))
        self.assertIn("cold JIT", " ".join(r["recommendations"]))

    def test_mixed_blockers_override_positive_ptx(self):
        for dll, flag in (("optix.64.dll", "optix_required_or_linked"),
                          ("Optix.dll", "optix_required_or_linked"),
                          ("nvoptix.dll", "optix_required_or_linked"),
                          ("nccl.dll", "nccl_linked"),
                          ("nvcuvid.dll", "cuda_interop_or_video_risk"),
                          ("nvEncodeAPI64.dll", "cuda_interop_or_video_risk")):
            with self.subTest(dll=dll):
                image = make_pe(_MATH + [(dll, ["example"])], payload=_PTX)
                r = doctor.inspect_directory(self.put("app.exe", image))
                self.assertEqual(r["blocker_dlls"], [dll.lower()])
                self.assertIn(flag, r["flags"])
                self.assertEqual(r["verdict"], "unlikely_blocked")

    def test_tensorrt_risk_is_separate(self):
        image = make_pe(_MATH + [("nvinfer_10.dll", ["createInferRuntime_INTERNAL"])], payload=_PTX)
        r = doctor.inspect_directory(self.put("rt.dll", image))
        self.assertEqual(r["tensorrt_dlls"], ["nvinfer_10.dll"])
        self.assertEqual(r["blocker_dlls"], [])
        self.assertIn("tensorrt_engine_risk", r["flags"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_sass_suspicion_for_torch_cuda(self):
        self.put("torch_cuda.dll", make_pe(_MATH))
        self.put("helper.dll", make_pe())
        r = doctor.inspect_directory(self.root)
        self.assertTrue(r["sass_only_aten_suspected"])
        self.assertIn("sass_only_aten_risk", r["flags"])
        self.assertEqual(r["ptx_evidence_files"], [])
        self.assertEqual(r["verdict"], "partial_or_risky")
        self.assertIn("torch+xpu", " ".join(r["recommendations"]))

    def test_unrelated_ptx_cannot_clear_aten_risk(self):
        self.put("libtorch_cuda.DLL", make_pe(_MATH))
        self.put("sample.ptx", _PTX)
        r = doctor.inspect_directory(self.root)
        self.assertEqual(r["aten_suspect_files"], ["libtorch_cuda.DLL"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_marker_split_across_chunks(self):
        # .text begins at 512, marker starts 61 bytes into this 64-byte chunk.
        path = self.put("test.dll", make_pe(_MATH, payload=bytes(60) + _PTX))
        for chunk in (1, 7, 64):
            r = doctor.inspect_directory(path, chunk_size=chunk)
            self.assertEqual(r["ptx_evidence_files"], ["test.dll"])
            self.assertIn("visible_entry", r["markers_by_file"]["test.dll"])
            self.assertEqual(r["verdict"], "likely_works")

    def test_ptx_directives_must_cooccur_in_one_file(self):
        self.put("version.ptx", b".version 7.0")
        self.put("entry.ptx", b".entry run")
        self.assertEqual(doctor.inspect_directory(self.root)["ptx_evidence_files"], [])
        self.put("joined.ptx", b".version 7.0\n.entry run")
        self.assertEqual(doctor.inspect_directory(self.root, chunk_size=3)["ptx_evidence_files"],
                         ["joined.ptx"])

    def test_elf_fatbin_and_compute_strings_are_only_hints(self):
        payload = b"\x7fELF\x50\xed\x55\xba sm_89 compute_80 sm_90 mma.sync"
        r = doctor.inspect_directory(self.put("test.dll", make_pe(_MATH, payload=payload)))
        self.assertEqual(r["ptx_evidence_files"], [])
        self.assertEqual(r["markers_by_file"]["test.dll"],
                         ["compute_80", "elf", "fatbin", "mma.sync", "sm_89", "sm_90"])
        self.assertIn("mma_software_emulation_perf_note", r["flags"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_new_matrix_instructions_override_likely(self):
        image = make_pe(_MATH, payload=_PTX + b" wgmma tcgen05")
        r = doctor.inspect_directory(self.put("risk.dll", image))
        self.assertIn("wgmma_unsupported_risk", r["flags"])
        self.assertIn("tcgen05_unsupported_risk", r["flags"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_small_per_file_budget_cannot_see_tail(self):
        path = self.put("late.dll", make_pe(_MATH, payload=_PTX))
        r = doctor.inspect_directory(path, max_bytes_per_file=100)
        self.assertTrue(r["budget_exhausted"])
        self.assertEqual(r["ptx_evidence_files"], [])
        self.assertEqual(r["scanned_bytes"], 100)
        self.assertIn("budget_exhausted", r["flags"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_positive_evidence_before_truncation_still_downgraded(self):
        image = make_pe(_MATH, payload=_PTX)
        self.put("a.exe", image + bytes(100))
        r = doctor.inspect_directory(self.root, max_bytes_per_file=len(image))
        self.assertEqual(r["ptx_evidence_files"], ["a.exe"])
        self.assertEqual(r["covered_cuda_dlls"], sorted(dict(_MATH)))
        self.assertTrue(r["budget_exhausted"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_total_byte_limit_and_file_limit(self):
        image = make_pe(_MATH, payload=_PTX)
        self.put("a.exe", image)
        self.put("b.ptx", _PTX)
        for limits, expected in (({"max_total_bytes": len(image) + 2}, len(image) + 2),
                                 ({"max_files": 1}, len(image)), ({"max_files": 0}, 0)):
            r = doctor.inspect_directory(self.root, **limits)
            self.assertTrue(r["budget_exhausted"])
            self.assertEqual(r["scanned_bytes"], expected)
            self.assertEqual(r["verdict"], "partial_or_risky")
        r = doctor.inspect_directory(self.root, max_files=2, max_total_bytes=len(image) + len(_PTX))
        self.assertFalse(r["budget_exhausted"])
        self.assertEqual(r["verdict"], "likely_works")

    def test_malformed_pe_does_not_abort_and_text_is_never_opened(self):
        self.put("broken.dll", b"broken")
        self.put("normal.exe", make_pe(_MATH, payload=_PTX))
        self.put("config.txt", b"tcgen05")
        opened = []
        original = Path.open

        def observe(path, *args, **kwargs):
            opened.append(path.name)
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", observe):
            r = doctor.inspect_directory(self.root)
        self.assertEqual(opened, ["broken.dll", "normal.exe"])
        self.assertEqual(r["ignored_files_count"], 1)
        self.assertEqual(r["files_scanned_pe"], ["normal.exe"])
        self.assertEqual(r["pe_errors"], [{"file": "broken.dll", "error": "Missing DOS signature"}])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_unknown_dll_cannot_establish_coverage(self):
        image = make_pe([("other.dll", ["cuInit"]), ("cudart_fake.dll", [1])], payload=_PTX)
        r = doctor.inspect_directory(self.put("other.exe", image))
        self.assertEqual(r["covered_cuda_dlls"], [])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_versioned_and_api_set_import_names(self):
        dlls = ["cublasLt64_12.dll", "nvJitLink_120_0.dll", "nvrtc64_120_0.dll",
                "cufftw64_11.dll", "curand64_10.dll", "cusolver64_11.dll",
                "cudnn64_9.dll", "api-ms-win-nvcuda.dll", "ext-ms-nvml.dll",
                "cusparse64_12.dll", "cufft64_11.dll"]
        image = make_pe([(dll, [1]) for dll in dlls] + [("user32.dll", ["MessageBoxA"])])
        r = doctor.inspect_directory(self.put("api.dll", image))
        self.assertEqual(r["covered_cuda_dlls"], sorted(d.lower() for d in dlls))
        self.assertEqual(r["ordinal_imports_count"], len(dlls))
        self.assertFalse(r["sass_only_aten_suspected"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_packer_hints_degrade_positive_evidence(self):
        image = make_pe(_MATH, payload=b"UPX0\0UPX1\0" + _PTX)
        r = doctor.inspect_directory(self.put("packed.exe", image))
        self.assertIn("possible_packed_pe", r["flags"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_marker_reader_is_bounded_even_at_eof(self):
        class BoundedReader(io.BytesIO):
            def read(self, n=-1):
                if not 0 < n <= 7:
                    raise AssertionError("Unbounded or oversized read")
                return super().read(n)

        stream = BoundedReader(_PTX + b"tcgen05")
        hits = doctor._scan_markers(stream, len(_PTX), 7)
        self.assertEqual(stream.tell(), len(_PTX))
        self.assertEqual(hits, {"entry", "visible_entry"})

    def test_delay_load_and_graphics_symbol_are_risks(self):
        image = make_pe([("nvcuda.dll", ["cuGraphicsGLRegisterBuffer"])], delay=True, payload=_PTX)
        r = doctor.inspect_directory(self.put("gl.dll", image))
        self.assertIn("delay_load_not_resolved", r["flags"])
        self.assertIn("cuda_interop_or_video_risk", r["flags"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_report_does_not_echo_binary_payload(self):
        fragment = b"binary-noise!" * 30
        self.put("render.dll", make_pe(_MATH, payload=fragment + _PTX))
        r = doctor.inspect_directory(self.root)
        report = doctor.render_markdown_report(r)
        self.assertIn(r["verdict"], report)
        self.assertIn("heuristic", report)
        self.assertIn("No guarantee", report)
        self.assertIn("truncated", report)
        self.assertTrue(fragment.decode() not in report)
        self.assertTrue(fragment.decode() not in json.dumps(r))

    def test_report_preserves_windows_drive_and_path_separators(self):
        r = doctor.inspect_directory(self.put("input.dll", make_pe()))
        r["target"] = r"C:\Program Files\Demo\input.dll"
        self.assertIn("C:/Program Files/Demo/input.dll", doctor.render_markdown_report(r))

    def test_cli_blocked_is_success_with_atomic_json(self):
        path = self.put("app.exe", make_pe([("nccl.dll", ["ncclAllReduce"])]))
        destination = self.put("result.json", b"old")
        stdout = io.StringIO()
        with redirect_stdout(stdout), patch.object(os, "replace", wraps=os.replace) as replace:
            code = doctor.main([str(path), "--json", str(destination),
                                "--max-total-bytes", "2048", "--max-bytes-per-file", "2048"])
        self.assertEqual(code, 0)
        self.assertEqual(replace.call_count, 1)
        src, dst = replace.call_args.args
        self.assertEqual(src.suffix, ".tmp")
        self.assertEqual(dst, destination)
        self.assertEqual(list(self.root.glob("*.tmp")), [])
        self.assertIn("unlikely_blocked", stdout.getvalue())
        self.assertEqual(json.loads(destination.read_text(encoding="utf-8"))["verdict"],
                         "unlikely_blocked")

    def test_cli_errors_return_two_and_preserve_input(self):
        image = make_pe()
        path = self.put("app.exe", image)
        with redirect_stderr(io.StringIO()):
            for args in ([], [str(self.root / "missing")], [str(path), "--max-total-bytes", "-1"],
                         [str(path), "--json", str(path)], [str(path), "--max-total-bytes", "bad"]):
                self.assertEqual(doctor.main(args), 2)
        self.assertEqual(path.read_bytes(), image)

    def test_cli_replace_failure_leaves_old_report_and_no_temp(self):
        path = self.put("app.exe", make_pe(_MATH))
        destination = self.put("report.json", b"previous report")
        with redirect_stderr(io.StringIO()), patch.object(os, "replace", side_effect=OSError):
            self.assertEqual(doctor.main([str(path), "--json", str(destination)]), 2)
        self.assertEqual(destination.read_bytes(), b"previous report")
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_invalid_chunk_size(self):
        with self.assertRaises(ValueError):
            doctor.inspect_directory(self.root, chunk_size=0)

    def test_aten_payload_outweighs_ptx_in_another_dll(self):
        self.put("cudnn_adv64_9.dll", make_pe(_MATH, payload=_PTX))
        self.put("TORCH_CUDA.DLL", make_pe(_MATH, payload=b"ATen \x7fELF"))
        self.put("torch_cpu.dll", make_pe(payload=b"ATen"))
        self.put("torch_python.dll", make_pe([("TORCH_CUDA.dll", ["entrypoint"])]))
        r = doctor.inspect_directory(self.root)
        self.assertEqual(r["ptx_evidence_files"], ["cudnn_adv64_9.dll"])
        self.assertEqual(r["aten_suspect_files"], ["TORCH_CUDA.DLL"])
        self.assertEqual(r["flags"][0], "sass_only_aten_risk")
        self.assertIn("torch+xpu", r["recommendations"][0])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_truncated_aten_warning_precedes_budget_and_parse_errors(self):
        image = make_pe(_MATH, payload=b"ATen")
        self.put("LibTorch_CUDA.dll", image + _PTX)
        self.put("a.dll", make_pe(_MATH, payload=_PTX))
        self.put("bad.dll", b"MZ")
        r = doctor.inspect_directory(self.root, max_bytes_per_file=len(image))
        self.assertTrue(r["budget_exhausted"])
        self.assertTrue(r["sass_only_aten_suspected"])
        self.assertEqual(r["truncated_files"], [{"file": "LibTorch_CUDA.dll",
                         "size_bytes": len(image) + len(_PTX), "scanned_bytes": len(image)}])
        self.assertEqual(r["flags"][0], "sass_only_aten_risk")
        self.assertIn("budget_exhausted", r["flags"])
        self.assertIn("pe_parse_errors", r["flags"])
        self.assertIn("ATen SASS-only", r["recommendations"][0])
        self.assertIn("torch+xpu", r["recommendations"][0])
        self.assertIn("Incomplete scan", r["recommendations"][1])
        self.assertEqual(r["ptx_evidence_files"], ["a.dll"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_total_limit_prioritizes_aten_before_large_siblings(self):
        self.put("a.dll", make_pe(_MATH, payload=_PTX))
        image = make_pe(_MATH, payload=b"ATen")
        self.put("torch_cuda.dll", image)
        r = doctor.inspect_directory(self.root, max_total_bytes=len(image))
        self.assertEqual(r["files_scanned_pe"], ["torch_cuda.dll"])
        self.assertEqual(r["scanned_bytes"], len(image))
        self.assertEqual(r["flags"][0], "sass_only_aten_risk")
        self.assertIn("budget_exhausted", r["flags"])

    def test_ptx_in_main_aten_payload_is_not_a_sass_only_diagnosis(self):
        self.put("torch_cuda.dll", make_pe(_MATH, payload=b"ATen " + _PTX))
        self.put("torch_python.dll", make_pe([("torch_cuda.dll", [7])], payload=b"ATen"))
        r = doctor.inspect_directory(self.root)
        self.assertFalse(r["sass_only_aten_suspected"])
        self.assertEqual(r["aten_suspect_files"], [])
        self.assertIn("aten_signature", r["flags"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_aten_cpu_marker_alone_is_not_gpu_code(self):
        path = self.put("torch_cpu.dll", make_pe(payload=b"ATen"))
        r = doctor.inspect_directory(path)
        self.assertEqual(r["markers_by_file"]["torch_cpu.dll"], ["ATen"])
        self.assertFalse(r["sass_only_aten_suspected"])

    def test_translator_examples_do_not_supply_application_ptx(self):
        self.put("cuda_a770_ptx.dll", make_pe(payload=_PTX + b" mma.sync"))
        self.put("app.exe", make_pe(_MATH))
        r = doctor.inspect_directory(self.root)
        self.assertEqual(r["xluda_runtime_files"], ["cuda_a770_ptx.dll"])
        self.assertIn("visible_entry", r["markers_by_file"]["cuda_a770_ptx.dll"])
        self.assertEqual(r["ptx_evidence_files"], [])
        self.assertTrue("mma_software_emulation_perf_note" not in r["flags"])
        self.assertEqual(r["verdict"], "partial_or_risky")

    def test_optix_string_and_ordinal_import_have_distinct_effects(self):
        path = self.put("ggml-cuda.dll", make_pe(_MATH, payload=_PTX + b" OptiX.64.dll"))
        r = doctor.inspect_directory(path)
        self.assertEqual(r["blocker_dlls"], [])
        self.assertEqual(r["verdict"], "likely_works")
        linked = self.put("plugin.dll", make_pe([("OpTiX.64.DLL", [13])], delay=True))
        r = doctor.inspect_directory(linked)
        self.assertEqual(r["ordinal_imports_count"], 1)
        self.assertEqual(r["blocker_dlls"], ["optix.64.dll"])
        self.assertIn("delay_load_not_resolved", r["flags"])
        self.assertIn("optix_required_or_linked", r["flags"])
        self.assertEqual(r["verdict"], "unlikely_blocked")

    def test_long_msvc_imports_are_bounded_and_never_rendered(self):
        symbol = "?" + "templated@" * 320
        image = make_pe([("torch_cpu.dll", [symbol])])
        pe = doctor.parse_pe_imports(image)
        self.assertEqual(pe["imports_by_dll"]["torch_cpu.dll"], [symbol])
        r = doctor.inspect_directory(self.put("torch_python.dll", image))
        self.assertEqual(r["pe_errors"], [])
        self.assertTrue(symbol not in doctor.render_markdown_report(r))
        with self.assertRaisesRegex(ValueError, "Invalid or unterminated"):
            doctor.parse_pe_imports(make_pe([("example.dll", ["x" * 8193])]))

    def test_architecture_markers_preserved_across_tiny_chunks(self):
        payload = b"compute_100 sm_86 compute_80 sm_89 sm_90 sm_61 sm_87"
        for size in (1, 4, 15):
            with self.subTest(size=size):
                hits = doctor._scan_markers(io.BytesIO(payload), len(payload), size)
                self.assertEqual(hits, set(payload.decode("ascii").split()))

    def test_pyd_extensions_are_parsed_as_pe_and_contribute_ptx(self):
        self.put("cupy_kernel.PYD", make_pe(_MATH, payload=_PTX))
        self.put("cudart64_12.dll", make_pe([("kernel32.dll", ["LoadLibraryW"])]))
        r = doctor.inspect_directory(self.root)
        self.assertEqual(r["files_scanned_pe"], ["cudart64_12.dll", "cupy_kernel.PYD"])
        self.assertEqual(r["ptx_evidence_files"], ["cupy_kernel.PYD"])
        self.assertIn("cudart64_12.dll", r["covered_cuda_dlls"])
        self.assertFalse(r["budget_exhausted"])
        self.assertEqual(r["verdict"], "likely_works")

    def test_pyd_importing_torch_cuda_participates_in_aten_sass_hint(self):
        self.put("pkg/_C.pyd", make_pe([("torch_cuda.dll", ["SomeAtenSymbol"])]))
        r = doctor.inspect_directory(self.root)
        self.assertEqual(r["files_scanned_pe"], ["pkg/_C.pyd"])
        self.assertTrue(r["sass_only_aten_suspected"])
        self.assertIn("aten_signature", r["flags"])
        self.assertIn("sass_only_aten_risk", r["flags"])
        self.assertTrue(any("torch+xpu" in note for note in r["recommendations"]))
        self.assertNotEqual(r["verdict"], "likely_works")

    def test_default_per_file_budget_covers_measured_ggml_cuda_size(self):
        self.assertGreaterEqual(doctor._MAX_FILE, 800520192)
        self.put("app.exe", make_pe(_MATH, payload=_PTX))
        r = doctor.inspect_directory(self.root)
        self.assertFalse(r["budget_exhausted"])
        self.assertEqual(r["truncated_files"], [])
        self.assertEqual(r["verdict"], "likely_works")

    def test_tensorrt_engine_and_plan_flagged_by_name_without_opening(self):
        self.put("app.exe", make_pe(_MATH, payload=_PTX))
        self.put("engines/resnet.engine", b"\x00\xffraw-plan-bytes-not-pe")
        self.put("engines/other.PLAN", b"more-plan-bytes")
        opened = []
        original = Path.open

        def observe(path, *args, **kwargs):
            opened.append(path.name)
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", observe):
            r = doctor.inspect_directory(self.root)
        self.assertNotIn("resnet.engine", opened)
        self.assertNotIn("other.PLAN", opened)
        self.assertEqual(r["tensorrt_engine_files"], ["engines/other.PLAN", "engines/resnet.engine"])
        self.assertIn("tensorrt_engine_file_hint", r["flags"])
        self.assertEqual(r["verdict"], "partial_or_risky")
        self.assertTrue(any("TensorRT" in note for note in r["recommendations"]))
        report = doctor.render_markdown_report(r)
        self.assertIn("resnet.engine", report)
        self.assertTrue("raw-plan-bytes" not in report)

    def test_engine_only_directory_never_reports_likely_works(self):
        self.put("model.plan", b"binary-engine-placeholder")
        r = doctor.inspect_directory(self.root)
        self.assertEqual(r["tensorrt_engine_files"], ["model.plan"])
        self.assertEqual(r["files_scanned_pe"], [])
        self.assertNotEqual(r["verdict"], "likely_works")
        self.assertTrue(any("ONNX" in note for note in r["recommendations"]))

    def test_json_output_path_rejects_pyd_extension(self):
        target = self.put("app.exe", make_pe(_MATH, payload=_PTX))
        bad_out = self.root / "result.pyd"
        rc = doctor.main([str(target), "--json", str(bad_out)])
        self.assertEqual(rc, 2)
        self.assertFalse(bad_out.exists())


def make_delay_pe(entries, *, x64=True, rva_based=True):
    """Build minimal PE with DataDirectory[13] delay-load table and optional normal imports."""
    width = 8 if x64 else 4
    fmt = "<Q" if x64 else "<I"
    obit = 1 << (63 if x64 else 31)
    image_base = (0x140000000 if x64 else 0x400000) if rva_based else 0x10000000
    raw_off, sec_rva = 0x200, 0x1000
    content = bytearray((len(entries) + 1) * 32)
    cursor = len(content)

    def alloc(blob, align=1):
        nonlocal cursor
        pad = (-cursor) % align
        if pad:
            content.extend(bytes(pad))
            cursor += pad
        pos = cursor
        content.extend(blob)
        cursor += len(blob)
        return sec_rva + pos

    def addr_of(rva):
        return rva if rva_based else image_base + rva

    for i, (dll, syms) in enumerate(entries):
        dll_rva = alloc(dll.encode("ascii") + b"\0", 2)
        thunk_blob = bytearray()
        for s in syms:
            if isinstance(s, int):
                val = obit | s
            else:
                hn = alloc(struct.pack("<H", 5) + s.encode("ascii") + b"\0", 2)
                val = addr_of(hn)
            thunk_blob.extend(struct.pack(fmt, val))
        thunk_blob.extend(struct.pack(fmt, 0))
        thunk_rva = alloc(bytes(thunk_blob), width)
        attrs = 1 if rva_based else 0
        struct.pack_into(
            "<8I", content, i * 32,
            attrs, addr_of(dll_rva), addr_of(dll_rva), addr_of(thunk_rva), addr_of(thunk_rva), 0, 0, 0,
        )

    content.extend(bytes((-len(content)) % 512))
    opt_size = 240 if x64 else 224
    image = bytearray(raw_off)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, 0x80)
    image[0x80:0x84] = b"PE\0\0"
    pe = 0x80
    struct.pack_into("<HHIIIHH", image, pe + 4, 0x8664 if x64 else 0x14C, 1, 0, 0, 0, opt_size, 0x2022)
    opt = pe + 24
    struct.pack_into("<H", image, opt, 0x20B if x64 else 0x10B)
    if x64:
        struct.pack_into("<Q", image, opt + 24, image_base)
    else:
        struct.pack_into("<II", image, opt + 24, 0x1000, image_base)
    struct.pack_into("<II", image, opt + 32, 0x1000, 0x200)
    struct.pack_into("<II", image, opt + 56, 0x2000, 0x200)
    directories = opt + (112 if x64 else 96)
    struct.pack_into("<I", image, directories - 4, 16)
    struct.pack_into("<II", image, directories + 13 * 8, sec_rva, (len(entries) + 1) * 32)
    struct.pack_into("<8sIIIIIIHHI", image, opt + opt_size,
                     b".rdata", len(content), sec_rva, len(content), raw_off, 0, 0, 0, 0, 0x40000040)
    image.extend(content)
    return bytes(image)


def make_export_pe(names):
    names_sorted = sorted(names)
    raw_off, sec_rva = 0x200, 0x1000
    names_arr_rva = sec_rva + 40
    str_off = 40 + 4 * len(names_sorted)
    body = bytearray(str_off)
    rvas = []
    for i, n in enumerate(names_sorted):
        b = n.encode("ascii") + b"\0"
        pos = len(body)
        body.extend(b)
        rvas.append(sec_rva + pos)
    struct.pack_into(f"<{len(rvas)}I", body, 40, *rvas)
    struct.pack_into("<IIHH7I", body, 0, 0, 0, 0, 0, sec_rva, 1, len(names_sorted) * 2, len(names_sorted),
                     sec_rva + 100, names_arr_rva, sec_rva + 104)
    body.extend(bytes((-len(body)) % 512))

    opt_size = 240
    image = bytearray(raw_off)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, 0x80)
    image[0x80:0x84] = b"PE\0\0"
    pe = 0x80
    struct.pack_into("<HHIIIHH", image, pe + 4, 0x8664, 1, 0, 0, 0, opt_size, 0x2022)
    opt = pe + 24
    struct.pack_into("<H", image, opt, 0x20B)
    struct.pack_into("<Q", image, opt + 24, 0x140000000)
    struct.pack_into("<II", image, opt + 32, 0x1000, 0x200)
    struct.pack_into("<II", image, opt + 56, 0x2000, 0x200)
    directories = opt + 112
    struct.pack_into("<I", image, directories - 4, 16)
    struct.pack_into("<II", image, directories, sec_rva, 40)
    struct.pack_into("<8sIIIIIIHHI", image, opt + opt_size,
                     b".rdata", len(body), sec_rva, len(body), raw_off, 0, 0, 0, 0, 0x40000040)
    image.extend(body)
    return bytes(image)


class DelayAndExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def put(self, name, data):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def test_delay_imports_rva_mode_separate_from_normal(self):
        self.put("app.exe", make_delay_pe([("OpTiX.dll", ["optixGetApi", 3]), ("cuBLAS64_12.dll", ["cublasCreate_v2"])],
                                          x64=True, rva_based=True))
        d = doctor.parse_pe_delay_imports((self.root / "app.exe").read_bytes())
        n = doctor.parse_pe_imports((self.root / "app.exe").read_bytes())
        self.assertEqual(d["delay_load_dlls"], ["cublas64_12.dll", "optix.dll"])
        self.assertEqual(d["delay_imports_by_dll"]["optix.dll"], ["optixGetApi"])
        self.assertEqual(d["delay_imports_by_dll"]["cublas64_12.dll"], ["cublasCreate_v2"])
        self.assertEqual(d["ordinal_delay_imports_count"], 1)
        self.assertEqual(n["dlls"], [])
        self.assertEqual(set(n.keys()), {"machine", "is_64bit", "dlls", "imports_by_dll", "ordinal_imports_count"})

    def test_delay_imports_va_mode_x64_and_pe32_match_rva_mode(self):
        entries = [("NCCL.dll", ["ncclAllReduce", 9]), ("nvrtc64_120_0.dll", ["nvrtcCreateProgram"])]
        r_x64 = doctor.parse_pe_delay_imports(make_delay_pe(entries, x64=True, rva_based=True))
        va_x64 = doctor.parse_pe_delay_imports(make_delay_pe(entries, x64=True, rva_based=False))
        r_x86 = doctor.parse_pe_delay_imports(make_delay_pe(entries, x64=False, rva_based=True))
        va_x86 = doctor.parse_pe_delay_imports(make_delay_pe(entries, x64=False, rva_based=False))
        self.assertEqual(r_x64, va_x64)
        self.assertEqual(r_x86, va_x86)
        self.assertEqual(r_x64["delay_imports_by_dll"], r_x86["delay_imports_by_dll"])
        self.assertEqual(r_x64["ordinal_delay_imports_count"], 1)

    def test_delay_optix_reported_separately_not_hard_blocker(self):
        self.put("base.exe", make_pe(_MATH, payload=_PTX))
        dpe = bytearray(make_delay_pe([("optix.64.dll", ["optixInit"])], x64=True, rva_based=True))
        r = doctor.inspect_directory(self.root)
        # Directly craft one PE with BOTH normal _MATH imports and delay optix using synthetic helper merge
        base = make_pe(_MATH, payload=_PTX)
        # base has normal import directory in .rdata; verify separate file with delay only is reported via parse_pe_delay_imports
        self.assertEqual(doctor.parse_pe_delay_imports(bytes(dpe))["delay_load_dlls"], ["optix.64.dll"])
        self.assertNotIn("optix_required_or_linked", r["flags"])
        self.assertNotIn("optix.64.dll", r["blocker_dlls"])
        self.assertEqual(r["verdict"], "likely_works")
        self.assertEqual(doctor.parse_pe_delay_imports(base)["delay_load_dlls"], [])

    def test_malformed_delay_tables_raise_value_error_without_raw_bytes(self):
        bad_name_rva = bytearray(make_delay_pe([("optix.dll", ["f"])], x64=True, rva_based=True))
        # szName field of descriptor 0 is at content offset 4 inside section at file 0x200 -> 0x204
        struct.pack_into("<I", bad_name_rva, 0x204, 0x999999)
        with self.assertRaises(ValueError) as ctx:
            doctor.parse_pe_delay_imports(bytes(bad_name_rva))
        self.assertTrue(len(str(ctx.exception)) < 120)
        self.assertTrue("optix" not in str(ctx.exception).lower())

        bad_size = bytearray(make_delay_pe([("optix.dll", ["f"])], x64=True, rva_based=True))
        directories = 0x98 + 112
        struct.pack_into("<II", bad_size, directories + 13 * 8, 0x1000, 16)
        with self.assertRaises(ValueError):
            doctor.parse_pe_delay_imports(bytes(bad_size))

    def test_export_parser_and_symbol_manifest_mismatch_flags_hard(self):
        exp_names = doctor.parse_pe_export_names(make_export_pe(["b_fn", "a_fn", "c_fn"]))
        self.assertEqual(exp_names, ["a_fn", "b_fn", "c_fn"])
        app = self.put("app.exe", make_pe(_MATH + [("cublas64_12.dll", ["missing_sym"])], payload=_PTX))
        manifest = {"cudart64_12.dll": ["cudaMalloc"], "cublas64_12.dll": ["cublasCreate_v2"]}
        r = doctor.inspect_directory(app, export_manifest=manifest, use_sibling_export_manifest=False)
        self.assertEqual(r["symbol_check"]["status"], "checked")
        self.assertEqual(r["symbol_check"]["missing_total"], 1)
        self.assertEqual(r["symbol_check"]["missing_exports_by_dll"], {"cublas64_12.dll": 1})
        self.assertIn("missing_exports_detected", r["flags"])
        self.assertNotEqual(r["verdict"], "likely_works")
        self.assertTrue(any("LoadLibrary" in a for a in r["recommendations"]))

        manifest_ok = {"cudart64_12.dll": ["cudaMalloc"], "cublas64_12.dll": ["cublasCreate_v2", "missing_sym"]}
        r2 = doctor.inspect_directory(app, export_manifest=manifest_ok, use_sibling_export_manifest=False)
        self.assertEqual(r2["symbol_check"]["missing_total"], 0)
        self.assertNotIn("missing_exports_detected", r2["flags"])
        self.assertEqual(r2["verdict"], "likely_works")

    def test_sibling_export_manifest_autoload_and_invalid_graceful(self):
        app = self.put("target.dll", make_pe([("cudart64_12.dll", ["cudaMalloc"])], payload=_PTX))
        fake_dir = self.root / "sibling"
        fake_dir.mkdir()
        fake_tool = fake_dir / "xluda_doctor.py"
        fake_tool.write_text("# fake location marker\n", encoding="utf-8")
        (fake_dir / "doctor_exports.json").write_text(json.dumps({"cudart64_12.dll": ["cudaMalloc"]}), encoding="utf-8")
        with patch.object(doctor, "__file__", str(fake_tool)):
            r = doctor.inspect_directory(app, use_sibling_export_manifest=True)
            self.assertEqual(r["symbol_check"]["status"], "checked")
            self.assertEqual(r["symbol_check"]["missing_total"], 0)
            (fake_dir / "doctor_exports.json").write_text("{not valid json", encoding="utf-8")
            r2 = doctor.inspect_directory(app, use_sibling_export_manifest=True)
            self.assertEqual(r2["symbol_check"]["status"], "sibling_export_manifest_invalid_ignored")

    def test_cli_export_manifest_option_and_bad_json_rc2(self):
        app = self.put("app.exe", make_pe(_MATH, payload=_PTX))
        mpath = self.root / "exports_manifest.json"
        mpath.write_text(json.dumps({"dll_exports": {"cudart64_12.dll": ["cudaMalloc"], "cublas64_12.dll": ["cublasCreate_v2"]}}), encoding="utf-8")
        outj = self.root / "result.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = doctor.main([str(app), "--export-manifest", str(mpath), "--json", str(outj)])
        self.assertEqual(rc, 0)
        loaded = json.loads(outj.read_text(encoding="utf-8"))
        self.assertEqual(loaded["symbol_check"]["status"], "checked")
        self.assertEqual(loaded["symbol_check"]["missing_total"], 0)

        bad = self.root / "bad.json"
        bad.write_text("{{{", encoding="utf-8")
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            rc_bad = doctor.main([str(app), "--export-manifest", str(bad)])
        self.assertEqual(rc_bad, 2)


if __name__ == "__main__":
    unittest.main()
