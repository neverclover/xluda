"""CPU-only coverage of the zebin reader, including the checked-in DG2 kernels."""

import importlib.util
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_ze_info_metadata", ROOT / "tools/ze_info_metadata.py"
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


FIRST = """---
version: '1.70'
kernels:
  - name: First
    execution_env:
      grf_count: 128
      simd_size: 16
...
"""
SECOND = """---
version: '1.70'
kernels:
  - name: Second
...
"""
MULTI = """---
version: '1.70'
value: a:b:c
kernels:
  - name: First
    user_attributes:
      intel_reqd_sub_group_size: 16
      intel_reqd_workgroup_walk_order: [ 0, 1, 2 ]
    execution_env:
      grf_count: 0x80
      simd_size: 016
      has_no_stateless_write: true
      ratio: -1.25
    payload_arguments:
      - arg_type: arg_bypointer
        offset: 0x10
        size: 8
      - arg_type: arg_byvalue
        offset: 24
        size: 4
  - name: 'Second'
    execution_env:
      simd_size: 1
      ratio: 2.5e-2
    payload_arguments:
      - arg_type: arg_byvalue
        offset: 0
kernels_misc_info:
  - name: First
    args_info:
      - index: 0
        type_name: 'class.sycl::_V1::vec.64*;8'
...
"""


def elf(*sections, extended=False):
    """Place the table before the payloads so bounds can be corrupted independently."""
    count = 2 + len(sections)
    header = struct.pack(
        "<16sHHIQQQIHHHHHH", bytes([127, 69, 76, 70, 2, 1, 1]),
        1, 205, 1, 0, 0, 64, 0, 64, 0, 0, 64,
        0 if extended else count, 0xFFFF if extended else 1,
    )
    names = bytearray(b"\0.shstrtab\0")
    indices = []
    for name, _ in sections:
        indices.append(len(names))
        names.extend(name.encode("ascii") + b"\0")

    def section(index, kind, offset, size, link=0):
        return struct.pack("<IIQQQQIIQQ", index, kind, 0, 0, offset, size, link, 0, 1, 0)

    start = 64 + 64 * count
    table = bytearray(section(0, 0, 0, count, 1) if extended else bytes(64))
    table.extend(section(1, 3, start, len(names)))
    payload = bytearray(names)
    for index, (_, data) in zip(indices, sections):
        table.extend(section(index, 0xFF000011, start + len(payload), len(data)))
        payload.extend(data + b"\0")
    return header + table + payload


class ParseTests(unittest.TestCase):
    def test_scalars_and_vectors(self):
        parsed = mod.parse_ze_info(MULTI)
        self.assertEqual(parsed["warnings"], [])
        self.assertEqual(parsed["globals"]["version"], "1.70")
        self.assertEqual(parsed["globals"]["value"], "a:b:c")
        kernel = parsed["kernels"][0]
        attrs = kernel["user_attributes"]
        self.assertEqual(attrs["intel_reqd_sub_group_size"], 16)
        self.assertEqual(attrs["intel_reqd_workgroup_walk_order"], [0, 1, 2])
        execution = kernel["execution_env"]
        self.assertIs(type(execution["grf_count"]), int)
        self.assertEqual(execution["grf_count"], 128)
        self.assertEqual(execution["simd_size"], 16)
        self.assertEqual(execution["has_no_stateless_write"], "true")
        self.assertIs(type(execution["ratio"]), float)
        self.assertEqual(execution["ratio"], -1.25)
        self.assertEqual(parsed["kernels"][1]["execution_env"]["ratio"], 0.025)

    def test_list_boundaries_and_misc(self):
        parsed = mod.parse_ze_info(MULTI)
        self.assertEqual([k["name"] for k in parsed["kernels"]], ["First", "Second"])
        first, second = parsed["kernels"]
        self.assertEqual(first["payload_arguments"], [
            {"arg_type": "arg_bypointer", "offset": 16, "size": 8},
            {"arg_type": "arg_byvalue", "offset": 24, "size": 4},
        ])
        self.assertEqual(second["payload_arguments"], [{"arg_type": "arg_byvalue", "offset": 0}])
        self.assertNotIn("user_attributes", second)
        self.assertEqual(second["execution_env"]["simd_size"], 1)
        self.assertNotIn("kernels_misc_info", second)
        misc = parsed["globals"]["kernels_misc_info"]
        self.assertEqual(len(misc), 1)
        self.assertEqual(misc[0]["name"], "First")
        self.assertEqual(misc[0]["args_info"], [
            {"index": 0, "type_name": "class.sycl::_V1::vec.64*;8"},
        ])

    def test_blank_crlf_and_trailing_spaces(self):
        empty = {"kernels": [], "globals": {}, "warnings": []}
        self.assertEqual(mod.parse_ze_info(""), empty)
        self.assertEqual(mod.parse_ze_info("  \t\r\n  \n"), empty)
        self.assertEqual(mod.parse_ze_info("---\r\nkernels: []\r\n...\r\n"), empty)
        crlf = MULTI.replace("\n", "   \r\n")
        self.assertEqual(mod.parse_ze_info(crlf), mod.parse_ze_info(MULTI))

    def test_repeated_fields_and_bad_line_do_not_swallow_next_item(self):
        parsed = mod.parse_ze_info("""kernels:
  - name: foo
    offset: -0x10
    offset: 8
    offset: +16
    payload_arguments:
      - arg_type: a
    broken line
    payload_arguments:
      - arg_type: b
  - name: bar
""")
        first, second = parsed["kernels"]
        self.assertEqual(first["offset"], [-16, 8, 16])
        self.assertEqual(first["payload_arguments"], [{"arg_type": "a"}, {"arg_type": "b"}])
        self.assertEqual(second, {"name": "bar"})
        self.assertCountEqual(parsed["warnings"], [
            "line 4: repeated key offset",
            "line 5: repeated key offset",
            "line 8: unrecognized: broken line",
            "line 9: repeated key payload_arguments",
        ])

    def test_quotes_and_indentless_sequence(self):
        parsed = mod.parse_ze_info("""kernels:
- name: 007
  annotation: 'one''s:two'
  value: "0x40"
  offset: 0X20
- name: "b:c"
count: 2
""")
        self.assertEqual(parsed["warnings"], [])
        self.assertEqual(parsed["globals"], {"count": 2})
        self.assertEqual(parsed["kernels"][0], {
            "name": "007", "annotation": "one's:two", "value": "0x40", "offset": 32,
        })
        self.assertEqual(parsed["kernels"][1], {"name": "b:c"})

    def test_malformed_values_and_structure_are_reported(self):
        parsed = mod.parse_ze_info("kernels:\n  - offset: 0\n    v: [1, 2\n    f: 1e999\n\tbad: 1")
        self.assertEqual(parsed["kernels"], [{"offset": 0, "v": "[1, 2", "f": "1e999"}])
        self.assertEqual(len(parsed["warnings"]), 4)
        self.assertIn("kernels[0]: missing or ambiguous name", parsed["warnings"])
        self.assertIn("line 5: tab indentation: bad: 1", parsed["warnings"])
        self.assertEqual(mod.parse_ze_info("kernels: foo")["warnings"],
                         ["kernels: expected a sequence"])
        deep = "\n".join(" " * i + "child:" for i in range(100))
        self.assertIn("nesting limit exceeded", mod.parse_ze_info(deep)["warnings"][0])

    def test_broken_item_cannot_change_previous_kernel(self):
        parsed = mod.parse_ze_info("""kernels:
  - name: good
  - invalid
    execution_env:
      simd_size: 8
      work_group_walk_order_dimensions: [1,,3]
  - name: next
""")
        first, damaged, last = parsed["kernels"]
        self.assertEqual(first, {"name": "good"})
        self.assertEqual(damaged["execution_env"]["simd_size"], 8)
        self.assertEqual(damaged["execution_env"]["work_group_walk_order_dimensions"], "[1,,3]")
        self.assertEqual(last, {"name": "next"})
        self.assertEqual(parsed["warnings"], [
            "line 3: unrecognized: - invalid",
            "line 6: work_group_walk_order_dimensions: expected numeric vector",
            "kernels[1]: missing or ambiguous name",
        ])


class ExtractionTests(unittest.TestCase):
    def test_exact_names_preferred_over_printable_decoys(self):
        data = elf((".ze_info.extra", SECOND.encode()), (".ze_info", FIRST.encode() + bytes(4)),
                   (".strtab", SECOND.encode()))
        self.assertEqual(mod.extract_ze_info_texts(data), [FIRST])
        extended = elf((".other", SECOND.encode()), (".ze_info", FIRST.encode()), extended=True)
        self.assertEqual(mod.extract_ze_info_texts(extended), [FIRST])

    def test_section_and_document_order(self):
        crlf = SECOND.replace("\n", "\r\n")
        data = elf((".ze_info", crlf.encode()), (".ze_info", (FIRST + SECOND).encode()))
        self.assertEqual(mod.extract_ze_info_texts(data), [crlf, FIRST, SECOND])

    def test_out_of_range_section_fields_do_not_consume_other_payloads(self):
        data = elf((".ze_info", FIRST.encode()), (".ze_info", SECOND.encode()))
        fields = [(0, "I", len(data)), (4, "I", 8), (24, "Q", 1 << 63), (32, "Q", 1 << 63)]
        for field, fmt, value in fields:
            with self.subTest(field=field):
                damaged = bytearray(data)
                struct.pack_into("<" + fmt, damaged, 64 + 2 * 64 + field, value)
                self.assertEqual(mod.extract_ze_info_texts(bytes(damaged)), [SECOND])

    def test_repeated_offsets_cannot_amplify_large_payload(self):
        body = MULTI.encode()
        data = bytearray(elf((".ze_info", body), (".ze_info", b"")))
        struct.pack_into("<QQ", data, 64 + 3 * 64 + 24, data.index(body), len(body))
        self.assertEqual(mod.extract_ze_info_texts(bytes(data)), [MULTI])

    def test_fallback_when_table_unusable(self):
        data = elf((".other", FIRST.encode()))
        self.assertEqual(mod.extract_ze_info_texts(data), [FIRST])
        fields = [(40, "Q", 1 << 63), (58, "H", 0), (60, "H", 60000), (62, "H", 33)]
        for field, fmt, value in fields:
            with self.subTest(field=field):
                damaged = bytearray(data)
                struct.pack_into("<" + fmt, damaged, field, value)
                self.assertEqual(mod.extract_ze_info_texts(bytes(damaged)), [FIRST])
        self.assertEqual(mod.extract_ze_info_texts(data[:63]), [])
        self.assertEqual(mod.extract_ze_info_texts(data[:128]), [])

    def test_fallback_requires_named_kernel_and_limits_text(self):
        embedded = b"unused\n" + FIRST.encode() + b"unused\0" + SECOND.encode()
        invalid = elf((".ze_info", bytes([255, 1, 2])), (".other", embedded))
        self.assertEqual(mod.extract_ze_info_texts(invalid), [FIRST, SECOND])
        plain = "kernels:\n  - name: plain"
        self.assertEqual(mod.extract_ze_info_texts(b"\0" + plain.encode() + b"\0"), [plain])
        self.assertEqual(mod.extract_ze_info_texts(b"Version Kernel SPIR .ze_info\0"), [])
        misc = b"version: '1.70'\nkernels_misc_info:\n  - name: x"
        self.assertEqual(mod.extract_ze_info_texts(misc), [])
        self.assertEqual(mod.extract_ze_info_texts(b"kernels:\n  - arg_type: a\n"), [])
        self.assertEqual(mod.extract_ze_info_texts(b""), [])

    def test_invalid_named_sections_do_not_mask_fallback(self):
        for false_candidate in (
            b"version: '1.70'\nother: kernels:\n",
            b"version: '1.70'\nkernels:\n  - name: 'unfinished\n",
            b"kernels:\n  - name: '  '\n",
        ):
            with self.subTest(candidate=false_candidate):
                data = elf((".ze_info", false_candidate), (".other", b"abc" + FIRST.encode()))
                self.assertEqual(mod.extract_ze_info_texts(data), [FIRST])
        empty = "version: '1.70'\nkernels: []\n"
        self.assertEqual(mod.extract_ze_info_texts(elf((".ze_info", empty.encode()))), [empty])

    def test_summary_propagates_warning_locations(self):
        bad = SECOND.replace("...\n", "bad line\n...\n")
        data = elf((".ze_info", FIRST.encode()), (".ze_info", bad.encode()))
        with patch.object(Path, "read_bytes", return_value=data):
            summary = mod.summarize_zebin("two.zebin")
        self.assertEqual(summary["path"], "two.zebin")
        self.assertEqual(summary["file_bytes"], len(data))
        self.assertEqual(summary["text_blocks"], 2)
        self.assertEqual(summary["kernels_found"], ["First", "Second"])
        self.assertEqual(summary["parse_warnings"], ["block 2: line 5: unrecognized: bad line"])
        self.assertEqual(summary["parsed"][1]["warnings"], ["line 5: unrecognized: bad line"])

    def test_manifest_uses_exact_file_and_entry_name(self):
        root = Path("virtual")
        files = {
            root / "matching.zebin": (FIRST + SECOND).encode(),
            root / "wrong.zebin": SECOND.encode(),
            root / "empty.zebin": b"",
            root / "extra.zebin": FIRST.encode(),
        }
        manifest = {"kernels": {name + ".zebin": {"entry_name": "First"}
                                for name in ("matching", "wrong", "absent", "empty")}}
        with (
            patch.object(Path, "glob", return_value=list(files)),
            patch.object(Path, "is_file", return_value=True),
            patch.object(Path, "read_text", return_value=json.dumps(manifest)),
            patch.object(Path, "read_bytes", autospec=True, side_effect=files.__getitem__),
        ):
            report = mod.compare_with_manifest(root)
        self.assertEqual(report, {
            "manifest_count": 4, "with_metadata": 1,
            "missing_metadata_stems": ["absent", "empty", "wrong"], "extra_stems": ["extra"],
        })


class Dg2IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = ROOT / "python/cuda_a770/kernels_dg2"
        files = sorted(root.glob("*.zebin"))
        sizes = [p.stat().st_size for p in files]
        # Budget independent extraction, detailed summaries and the manifest audit.
        if any(size >= 2 * 1024**2 for size in sizes) or 3 * sum(sizes) > 15 * 1024**2:
            raise AssertionError("DG2 fixtures exceed the read budget")
        # Fixed from the initial DG2 survey. A failed extraction must not lower the floor.
        cls.minimum_coverage = 44 / 44
        cls.blocks = {p.name: mod.extract_ze_info_texts(p.read_bytes()) for p in files}
        cls.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["kernels"]
        cls.summaries = {p.name: mod.summarize_zebin(p) for p in files}
        cls.comparison = mod.compare_with_manifest(root)

    def test_entire_corpus(self):
        self.assertEqual(len(self.summaries), 44)
        self.assertEqual(self.summaries.keys(), self.manifest.keys())
        for filename, report in self.summaries.items():
            with self.subTest(filename=filename):
                entry = self.manifest[filename]
                self.assertEqual(report["file_bytes"], entry["bytes"])
                self.assertEqual(report["text_blocks"], 1)
                self.assertEqual(report["parse_warnings"], [])
                self.assertIn(entry["entry_name"], report["kernels_found"])
                doc = report["parsed"][0]
                self.assertEqual(doc["globals"]["version"], "1.70")
                kernel = next(k for k in doc["kernels"] if k["name"] == entry["entry_name"])
                self.assertEqual(kernel["execution_env"]["grf_count"], 128)
                self.assertIn(kernel["execution_env"]["simd_size"], (1, 16, 32))
                indices = {a["arg_index"] for a in kernel["payload_arguments"] if "arg_index" in a}
                self.assertEqual(indices, set(range(entry["num_args"])))

    def test_known_names_and_payloads(self):
        gelu = self.summaries["gelu_and_mul_f16.zebin"]
        self.assertEqual(gelu["kernels_found"], ["_ZTS19GeluAndMulF16Kernel"])
        kernel = gelu["parsed"][0]["kernels"][0]
        self.assertEqual(kernel["execution_env"]["simd_size"], 1)
        self.assertEqual(kernel["per_thread_payload_arguments"], [
            {"arg_type": "packed_local_ids", "offset": 0, "size": 6},
        ])
        fused = self.summaries["fused_add_rmsnorm_bf16.zebin"]["parsed"][0]
        self.assertEqual(fused["kernels"][0]["user_attributes"]["intel_reqd_sub_group_size"], 16)
        self.assertEqual(fused["kernels"][0]["execution_env"]["slm_size"], 32)
        info = fused["globals"]["kernels_misc_info"][0]
        self.assertEqual(len(info["args_info"]), 7)
        self.assertEqual(info["args_info"][0]["type_name"],
                         "class.sycl::_V1::ext::oneapi::bfloat16*;8")

    def test_helpers_and_manifest_coverage(self):
        self.assertEqual(self.summaries["rope_f16_q.zebin"]["kernels_found"], [
            "_ZTSN5aurex12_GLOBAL__N_118RopeF16QOnlyKernelE", "Intel_Symbol_Table_Void_Program",
        ])
        self.assertEqual(sum(len(s["kernels_found"]) for s in self.summaries.values()), 50)
        self.assertEqual(self.comparison, {
            "manifest_count": 44, "with_metadata": 44,
            "missing_metadata_stems": [], "extra_stems": [],
        })

    def test_extension_extraction_coverage(self):
        total = len(self.blocks)
        self.assertEqual(total, 44)
        missing = [
            filename for filename, blocks in self.blocks.items()
            if not any(self.manifest[filename]["entry_name"] in text for text in blocks)
        ]
        hits = total - len(missing)
        coverage = hits / total
        print(f"DG2 .ze_info extraction coverage: {hits}/{total} ({coverage:.2%})", flush=True)
        self.assertGreaterEqual(coverage, self.minimum_coverage, missing)
        self.assertEqual(missing, [])


class MetadataBoundaryTests(unittest.TestCase):
    def test_extension_nested_colons_and_signed_hex(self):
        parsed = mod.parse_ze_info("""kernels:
  - name: ns::worker
    payload_arguments:
      - arg_type: arg_byvalue
        source_offset: -0x10
        annotation: ns::detail::type:a:b::c:
      - arg_type: arg_bypointer
        offset: 0x20
    execution_env:
      simd_size: 16
""")
        self.assertEqual(parsed["warnings"], [])
        kernel, = parsed["kernels"]
        self.assertEqual(kernel["name"], "ns::worker")
        first, second = kernel["payload_arguments"]
        self.assertIs(type(first["source_offset"]), int)
        self.assertEqual(first["source_offset"], -16)
        self.assertEqual(first["annotation"], "ns::detail::type:a:b::c:")
        self.assertEqual(second, {"arg_type": "arg_bypointer", "offset": 32})
        self.assertEqual(kernel["execution_env"], {"simd_size": 16})

    def test_extension_same_name_records_keep_order_and_scope(self):
        records = "".join(
            f"  - name: First\n    execution_env:\n      slm_size: {i}\n"
            for i in range(256)
        )
        data = elf((".ze_info", ("kernels:\n" + records).encode()), (".ze_info", FIRST.encode()))
        with patch.object(Path, "read_bytes", return_value=data):
            report = mod.summarize_zebin("duplicates.zebin")
        self.assertEqual(report["parse_warnings"], [])
        self.assertEqual(report["text_blocks"], 2)
        self.assertEqual(report["kernels_found"], ["First"] * 257)
        one, two = report["parsed"]
        sizes = [k["execution_env"]["slm_size"] for k in one["kernels"]]
        self.assertEqual(sizes, list(range(256)))
        self.assertEqual(two["kernels"], [
            {"name": "First", "execution_env": {"grf_count": 128, "simd_size": 16}},
        ])

    def test_extension_non_utf8_in_named_section(self):
        prefix = b"---\nversion: '1.70'\nkernels:\n  - name: First\n    annotation: a"
        suffix = b":b\n    execution_env:\n      simd_size: 32\n...\n"
        damaged = prefix + bytes([255]) + suffix
        data = elf((".ze_info", damaged), (".other", SECOND.encode()))
        blocks = mod.extract_ze_info_texts(data)
        self.assertEqual(blocks, [prefix.decode() + "\ufffd" + suffix.decode()])
        parsed = mod.parse_ze_info(blocks[0])
        kernel, = parsed["kernels"]
        self.assertEqual(kernel["name"], "First")
        self.assertEqual(kernel["annotation"], "a\ufffd:b")
        self.assertEqual(kernel["execution_env"], {"simd_size": 32})
        self.assertEqual(parsed["warnings"], ["line 5: Unicode replacement character"])

    def test_extension_manifest_surplus_and_deficit_on_disk(self):
        parent = Path(r"G:\xluda-esimd\tmp\W32C04_ZE_INFO_META")
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=parent))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        for stem in ("alpha", "beta", "gamma.v2"):
            (root / f"{stem}.zebin").write_bytes(elf((".ze_info", FIRST.encode())))
        manifest = root / "manifest.json"
        for stems, missing, extra, matched in (
            (["alpha", "beta", "gamma.v2", "absent"], ["absent"], [], 3),
            (["alpha"], [], ["beta", "gamma.v2"], 1),
            (["gamma.v2", "absent", "beta"], ["absent"], ["alpha"], 2),
        ):
            with self.subTest(stems=stems):
                entries = {f"{stem}.zebin": {"entry_name": "First"} for stem in stems}
                original = json.dumps({"kernels": entries}).encode()
                manifest.write_bytes(original)
                self.assertEqual(mod.compare_with_manifest(root), {
                    "manifest_count": len(stems), "with_metadata": matched,
                    "missing_metadata_stems": missing, "extra_stems": extra,
                })
                self.assertEqual(manifest.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
