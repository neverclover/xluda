"""Exercise the PE reader with hand-laid-out images and a deployed DLL."""

import importlib.util
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest import mock


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_pe_export_parser",
    Path(__file__).resolve().parents[2] / "tools/pe_export_parser.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


PE = 0x80
OPT = PE + 24
DIR64 = OPT + 112
DIR32 = OPT + 96
SECTIONS64 = OPT + 240
EXPORT = 0x440
FUNCTIONS = 0x480
NAMES = 0x620
ORDINALS = 0x640


def _image(plus):
    """Three sections at file offsets 0x200, 0x400 and 0x600, each 512 bytes."""
    data = bytearray(0x800)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, PE)
    opt_size = 240 if plus else 224
    data[PE:OPT] = b"PE\0\0" + struct.pack(
        "<HHIIIHH", 0x8664 if plus else 0x014C, 3, 0, 0, 0, opt_size, 0x2002
    )
    if plus:
        struct.pack_into("<H", data, OPT, 0x20B)
        struct.pack_into("<Q", data, OPT + 24, 6 << 30)
        struct.pack_into("<I", data, OPT + 108, 16)
        data[DIR64:DIR64 + 8] = struct.pack("<II", 0x3040, 0xC0)
        struct.pack_into("<Q", data, DIR32, 0x1000)  # SizeOfHeapCommit
    else:
        struct.pack_into("<H", data, OPT, 0x10B)
        struct.pack_into("<II", data, OPT + 24, 0x3000, 0x400000)
        struct.pack_into("<I", data, OPT + 92, 16)
        data[DIR32:DIR32 + 8] = struct.pack("<II", 0x3040, 0xC0)
        struct.pack_into("<II", data, DIR64, 0x6100, 0x20)  # Resource directory
    struct.pack_into("<II", data, OPT + 32, 0x1000, 0x200)
    struct.pack_into("<II", data, OPT + 56, 0x7000, 0x200)
    sections = [
        (b".text", 0x380, 0x1000, 0x200),
        (b".edata", 0x200, 0x3000, 0x400),
        (b".rdata", 0x90, 0x6000, 0x600),
    ]
    for i, (name, vsize, va, raw) in enumerate(sections):
        at = OPT + opt_size + i * 40
        struct.pack_into("<8sIIII16x", data, at, name, vsize, va, 0x200, raw)

    # Four slots starting at 100. Names reference them in reverse order.
    data[EXPORT:EXPORT + 40] = struct.pack(
        "<IIHHIIIIIII", 0, 12345, 2, 7, 0x6000, 100, 4, 4, 0x3080, 0x6020, 0x6040
    )
    struct.pack_into("<4I", data, FUNCTIONS, 0x1020, 0, 0x30C0, 0x1160)
    struct.pack_into("<4I", data, NAMES, 0x6080, 0x60A0, 0x60C0, 0x60E0)
    struct.pack_into("<4H", data, ORDINALS, 3, 2, 1, 0)
    for at, value in [
        (0x4C0, b"NTDLL.RtlAllocateHeap"),
        (0x600, b"sample.dll"),
        (0x680, b"Alpha"),
        (0x6A0, b"Bridge"),
        (0x6C0, b"Hole"),
        (0x6E0, b"Zebra"),
    ]:
        data[at:at + len(value) + 1] = value + b"\0"
    return bytes(data)


def _patched(image, offset, fmt, *values):
    data = bytearray(image)
    struct.pack_into("<" + fmt, data, offset, *values)
    return bytes(data)


class PeExportParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pe64 = _image(True)
        cls.pe32 = _image(False)

    def test_pe32plus_headers(self):
        self.assertEqual(mod.IMAGE_DIRECTORY_ENTRY_EXPORT, 0)
        self.assertEqual(len(self.pe64), 0x800)
        self.assertEqual(self.pe64[DIR64:DIR64 + 8], struct.pack("<II", 0x3040, 192))
        h = mod.parse_pe_headers(self.pe64)
        self.assertEqual(h["machine"], 0x8664)
        self.assertIs(h["is_pe32plus"], True)
        self.assertEqual(h["image_base"], 6442450944)
        self.assertEqual(h["size_of_headers"], 512)
        self.assertEqual(h["export_rva"], 0x3040)
        self.assertEqual(h["export_size"], 0xC0)
        self.assertEqual(len(h["sections"]), 3)
        self.assertEqual(h["sections"][0]["name"], ".text")
        self.assertEqual(h["sections"][1], {
            "name": ".edata", "virtual_size": 512, "virtual_address": 0x3000,
            "size_of_raw_data": 512, "pointer_to_raw_data": 0x400,
        })
        self.assertEqual(h["sections"][2]["virtual_size"], 0x90)
        self.assertEqual(h["sections"][2]["pointer_to_raw_data"], 0x600)

    def test_pe32_headers(self):
        self.assertEqual(len(self.pe32), 0x800)
        self.assertEqual(self.pe32[DIR32:DIR32 + 8], struct.pack("<II", 0x3040, 192))
        self.assertEqual(self.pe32[DIR64:DIR64 + 8], struct.pack("<II", 0x6100, 32))
        h = mod.parse_pe_headers(self.pe32)
        self.assertEqual(h["machine"], 0x014C)
        self.assertIs(h["is_pe32plus"], False)
        self.assertEqual(h["image_base"], 0x400000)
        self.assertEqual(h["size_of_headers"], 0x200)
        self.assertEqual(h["export_rva"], 0x3040)
        self.assertEqual(h["export_size"], 192)
        self.assertEqual([s["virtual_address"] for s in h["sections"]],
                         [0x1000, 0x3000, 0x6000])

    def test_exact_exports_and_hole_in_both_formats(self):
        expected = [
            {"name": "Zebra", "ordinal": 100, "rva": 0x1020},
            {"name": "Bridge", "ordinal": 102, "rva": 0x30C0,
             "forwarder": "NTDLL.RtlAllocateHeap"},
            {"name": "Alpha", "ordinal": 103, "rva": 0x1160},
        ]
        for image in (self.pe32, self.pe64):
            with self.subTest(magic=image[OPT:OPT + 2]):
                result = mod.parse_exports(image)
                self.assertEqual(result["dll_name"], "sample.dll")
                self.assertEqual(result["export_dir_range"], [0x3040, 0x3100])
                self.assertEqual(result["named_count"], 3)
                self.assertEqual(result["ordinal_count"], 4)
                self.assertEqual(result["exports"], expected)
                self.assertEqual(result["by_name"], {e["name"]: e for e in expected})
                self.assertEqual(result["forwarders"], {"Bridge": "NTDLL.RtlAllocateHeap"})
                self.assertNotIn("Hole", result["by_name"])
                self.assertEqual(result["by_name"]["Bridge"]["ordinal"], 102)
                self.assertEqual(result["by_name"]["Alpha"]["rva"], 0x1160)

    def test_zero_directory_and_absent_directory_slot(self):
        empty = {
            "dll_name": None, "exports": [], "by_name": {},
            "forwarders": {}, "export_dir_range": [0, 0],
        }
        self.assertEqual(mod.parse_exports(_patched(self.pe64, DIR64, "I", 0)), empty)
        self.assertEqual(mod.parse_exports(_patched(self.pe32, DIR32 - 4, "I", 0)), empty)

    def test_ordinal_only_table_does_not_require_name_arrays(self):
        image = _patched(self.pe64, EXPORT + 24, "4I", 0, 0x3080, 0, 0)
        result = mod.parse_exports(image)
        self.assertEqual(result["dll_name"], "sample.dll")
        self.assertEqual(result["ordinal_count"], 4)
        self.assertEqual(result["named_count"], 0)
        self.assertEqual(result["exports"], [])
        self.assertEqual(result["by_name"], {})

    def test_aliases_sort_by_name_within_an_ordinal(self):
        image = _patched(self.pe32, ORDINALS + 4, "H", 0)
        result = mod.parse_exports(image)
        self.assertEqual(result["named_count"], 4)
        self.assertEqual([e["name"] for e in result["exports"]],
                         ["Hole", "Zebra", "Bridge", "Alpha"])
        self.assertEqual(result["by_name"]["Hole"]["ordinal"], 100)
        self.assertEqual(result["by_name"]["Hole"]["rva"], 0x1020)

    def test_header_rvas_are_file_offsets(self):
        data = bytearray(self.pe64)
        data[0x40:0x50] = data[NAMES:NAMES + 16]
        data[0x50:0x5B] = b"header.dll\0"
        struct.pack_into("<I", data, EXPORT + 12, 0x50)
        struct.pack_into("<I", data, EXPORT + 32, 0x40)
        result = mod.parse_exports(bytes(data))
        self.assertEqual(result["dll_name"], "header.dll")
        self.assertEqual(result["by_name"]["Zebra"]["ordinal"], 100)
        self.assertEqual(result["named_count"], 3)
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(data, EXPORT + 32, "I", 0x1FC))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(data, EXPORT + 12, "I", 0x200))

    def test_file_offsets_outside_headers_are_not_rvas(self):
        # These offsets contain valid data, but neither is in an RVA mapping.
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, DIR64, "I", EXPORT))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe32, EXPORT + 32, "I", NAMES))

    def test_forwarder_range_is_half_open(self):
        data = bytearray(self.pe64)
        data[EXPORT:EXPORT + 4] = b"A.B\0"
        struct.pack_into("<I", data, FUNCTIONS, 0x3040)
        struct.pack_into("<I", data, FUNCTIONS + 8, 0x3100)
        result = mod.parse_exports(bytes(data))
        self.assertEqual(result["forwarders"], {"Zebra": "A.B"})
        self.assertEqual(result["by_name"]["Zebra"]["forwarder"], "A.B")
        self.assertEqual(result["by_name"]["Bridge"],
                         {"name": "Bridge", "ordinal": 102, "rva": 0x3100})

    def test_forwarder_terminator_must_be_in_directory(self):
        data = bytearray(self.pe32)
        data[0x4FC:0x500] = b"A.B\0"
        struct.pack_into("<I", data, FUNCTIONS + 8, 0x30FC)
        self.assertEqual(mod.parse_exports(bytes(data))["forwarders"], {"Bridge": "A.B"})
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(data, DIR32 + 4, "I", 0xBF))

    def test_dos_and_pe_validation(self):
        self.assertTrue(issubclass(mod.PeFormatError, ValueError))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(self.pe64[:63])
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(b"ZZ" + self.pe64[2:])
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe64, 0x3C, "I", 32))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe64, 0x3C, "I", 0xFFFF0000))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe64, PE, "4s", b"PX\0\0"))

    def test_unsupported_machine_magic_and_section_counts(self):
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe64, PE + 4, "H", 0xAA64))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe32, OPT, "H", 0x107))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe64, OPT, "H", 0x10B))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe32, PE + 6, "H", 0))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe64, PE + 6, "H", 97))

    def test_truncated_optional_header_and_section_table(self):
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(self.pe64[:OPT + 239])
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe32, PE + 20, "H", 95))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe64, PE + 20, "H", 119))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(self.pe64[:SECTIONS64 + 3 * 40 - 1])
        with self.assertRaises(mod.PeFormatError):
            mod.parse_pe_headers(_patched(self.pe64, OPT + 60, "I", 0x1FF))

    def test_bad_directory_and_array_spans(self):
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, DIR64 + 4, "I", 39))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe32, DIR32 + 4, "I", 0xFFFFFFFF))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe32, EXPORT + 32, "I", 0xA000))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, EXPORT + 36, "I", 0x61FA))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, EXPORT + 28, "I", 0x31F8))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, EXPORT + 24, "I", 0xFFFFFFFF))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, SECTIONS64 + 40 + 20, "I", 0x800))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(self.pe64[:NAMES + 15])

    def test_bad_ordinal_index_and_duplicate_name(self):
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe32, ORDINALS, "H", 4))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, ORDINALS + 6, "H", 65535))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, NAMES, "I", 0x60E0))

    def test_string_bounds_and_encoding(self):
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(self.pe64[:0x6E5])  # "Zebra" without its NUL
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, EXPORT + 12, "I", 0))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe32, 0x680, "B", 255))
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(self.pe64, NAMES, "I", 0x6200))
        utf8 = _patched(self.pe32, 0x680, "6s", "Café".encode("utf-8"))
        self.assertEqual(mod.parse_exports(utf8)["by_name"]["Café"]["ordinal"], 103)

    def test_string_cannot_cross_into_next_raw_section(self):
        # A file-wide search for NUL would incorrectly concatenate .edata and .rdata.
        image = _patched(self.pe64, NAMES, "I", 0x31FD)
        valid = _patched(image, 0x5FD, "3s", b"AB\0")
        self.assertEqual(mod.parse_exports(valid)["by_name"]["AB"]["ordinal"], 103)
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(image, 0x5FD, "3s", b"ABC"))

    def test_summary_of_dll_without_exports(self):
        image = _patched(self.pe32, DIR32, "II", 0, 0)
        with mock.patch.object(mod, "_read_dll", return_value=image):
            summary = mod.summarize_dll("empty.dll", ["Alpha"])
        self.assertIsNone(summary["dll_name"])
        self.assertEqual(summary["total_named_exports"], 0)
        self.assertEqual(summary["forwarder_count"], 0)
        self.assertEqual(summary["present_expected"], [])
        self.assertEqual(summary["missing_expected"], ["Alpha"])
        self.assertIs(summary["all_present"], False)

    def test_summary_compares_distinct_case_sensitive_names(self):
        with mock.patch.object(mod, "_read_dll", return_value=self.pe64):
            expected = iter(["Zebra", "Bridge", "zebra", "Bridge", "Absent"])
            result = mod.summarize_dll(Path("sample.dll"), expected)
            self.assertEqual(result, {
                "path": "sample.dll", "dll_name": "sample.dll",
                "total_named_exports": 3, "forwarder_count": 1,
                "missing_expected": ["Absent", "zebra"],
                "present_expected": ["Bridge", "Zebra"], "all_present": False,
            })
            no_expectations = mod.summarize_dll("sample.dll")
            self.assertEqual(no_expectations["missing_expected"], [])
            self.assertEqual(no_expectations["present_expected"], [])
            self.assertIs(no_expectations["all_present"], True)

    def test_file_limit_precedes_read(self):
        oversized = SimpleNamespace(st_size=128 * 1024 * 1024 + 1)
        with mock.patch.object(Path, "stat", return_value=oversized):
            with mock.patch.object(Path, "open") as opening:
                with self.assertRaises(mod.PeFormatError):
                    mod.summarize_dll("oversized.dll")
                opening.assert_not_called()

    def test_zero_rva_ignores_stale_size_and_missing_section_data(self):
        for image, entry in ((self.pe32, DIR32), (self.pe64, DIR64)):
            with self.subTest(entry=entry):
                headers = _patched(image[:0x200], entry, "II", 0, 0xFFFFFFFF)
                self.assertEqual(mod.parse_pe_headers(headers)["export_rva"], 0)
                self.assertEqual(mod.parse_exports(headers), {
                    "dll_name": None, "exports": [], "by_name": {},
                    "forwarders": {}, "export_dir_range": [0, 0],
                })

    def test_header_resident_directory_and_last_address_table_byte(self):
        data = bytearray(self.pe32)
        # The DOS stub holds the directory and forwarder. The address table
        # fits exactly between the PE32 section table and SizeOfHeaders.
        struct.pack_into("<II", data, DIR32, 0x40, 0x30)
        data[0x40:0x68] = data[EXPORT:EXPORT + 40]
        data[0x68:0x70] = b"Test.Fn\0"
        struct.pack_into("<I", data, 0x40 + 28, 0x1F0)
        struct.pack_into("<4I", data, 0x1F0, 0x1020, 0, 0x68, 0x1160)
        result = mod.parse_exports(bytes(data))
        self.assertEqual(result["export_dir_range"], [0x40, 0x70])
        self.assertEqual(result["forwarders"], {"Bridge": "Test.Fn"})
        self.assertEqual(result["by_name"]["Alpha"],
                         {"name": "Alpha", "ordinal": 103, "rva": 0x1160})
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(data, 0x40 + 28, "I", 0x1F1))

    def test_repeated_name_distinct_ordinals_and_forwarder_precedence(self):
        # Exercise equal strings at different RVAs and a shared string RVA.
        for image in (self.pe32, self.pe64):
            copies = _patched(image, 0x6A0, "6s", b"Alpha\0")
            shared = _patched(image, NAMES + 4, "I", 0x6080)
            for source in (copies, shared):
                for first, second in ((3, 2), (2, 3)):
                    with self.subTest(magic=image[OPT:OPT + 2], shared=source is shared,
                                      first=first):
                        data = _patched(source, ORDINALS, "HH", first, second)
                        result = mod.parse_exports(data)
                        self.assertEqual(result["exports"], [
                            {"name": "Zebra", "ordinal": 100, "rva": 0x1020},
                            {"name": "Alpha", "ordinal": 102, "rva": 0x30C0,
                             "forwarder": "NTDLL.RtlAllocateHeap"},
                            {"name": "Alpha", "ordinal": 103, "rva": 0x1160},
                        ])
                        self.assertEqual(result["named_count"], 3)
                        self.assertEqual(len(result["by_name"]), 2)
                        self.assertEqual(result["by_name"]["Alpha"], result["exports"][-1])
                        self.assertEqual(result["forwarders"], {})

        # The forwarded record wins when it has the higher public ordinal.
        data = _patched(self.pe64, NAMES + 4, "I", 0x6080)
        data = _patched(data, ORDINALS, "4H", 2, 0, 1, 3)
        result = mod.parse_exports(data)
        self.assertEqual(result["by_name"]["Alpha"]["ordinal"], 102)
        self.assertEqual(result["forwarders"], {"Alpha": "NTDLL.RtlAllocateHeap"})
        with mock.patch.object(mod, "_read_dll", return_value=data):
            summary = mod.summarize_dll("sample.dll", ["Alpha", "Zebra"])
        self.assertEqual(summary["total_named_exports"], 2)
        self.assertEqual(summary["forwarder_count"], 1)
        self.assertIs(summary["all_present"], True)
        with self.assertRaises(mod.PeFormatError):
            mod.parse_exports(_patched(data, ORDINALS, "HH", 2, 2))

        # Traverse the full WORD index range in descending order.
        stress = mod.parse_exports(_full_ordinal_image(self.pe64))
        self.assertEqual(stress["named_count"], 65536)
        self.assertEqual(stress["ordinal_count"], 65536)
        self.assertEqual(stress["exports"][0]["ordinal"], 100)
        self.assertEqual(stress["exports"][-1]["ordinal"], 65635)
        self.assertEqual(stress["by_name"], {
            "Alpha": {"name": "Alpha", "ordinal": 65635, "rva": 0x1020},
        })

    def test_forwarder_neighbors_one_byte_either_side(self):
        data = bytearray(self.pe64)
        data[0x43F:0x445] = b"ZXA.B\0"
        data[0x4FF:0x503] = b"C.D\0"
        for rva in (0x303F, 0x3100, 0x3101):
            with self.subTest(rva=rva):
                result = mod.parse_exports(_patched(data, FUNCTIONS + 8, "I", rva))
                self.assertEqual(result["by_name"]["Bridge"],
                                 {"name": "Bridge", "ordinal": 102, "rva": rva})
                self.assertEqual(result["forwarders"], {})
        for rva, target in ((0x3040, "XA.B"), (0x3041, "A.B")):
            with self.subTest(rva=rva):
                result = mod.parse_exports(_patched(data, FUNCTIONS + 8, "I", rva))
                self.assertEqual(result["forwarders"], {"Bridge": target})
        # end - 1 is inside, but even the shortest nonempty string needs a NUL.
        with self.assertRaisesRegex(mod.PeFormatError, "unterminated string"):
            mod.parse_exports(_patched(data, FUNCTIONS + 8, "I", 0x30FF))


def _full_ordinal_image(image):
    """Extend .rdata with one function, name and ordinal entry per WORD value."""
    count = 1 << 16
    data = bytearray(image)
    functions = 0x6200  # First RVA after the original .rdata bytes.
    names = functions + 4 * count
    ordinals = names + 4 * count
    data.extend(struct.pack("<I", 0x1020) * count)
    data.extend(struct.pack("<I", 0x6080) * count)
    data.extend(struct.pack(f"<{count}H", *reversed(range(count))))
    raw_size = len(data) - 0x600
    struct.pack_into("<III", data, SECTIONS64 + 2 * 40 + 8, raw_size, 0x6000, raw_size)
    struct.pack_into("<I", data, OPT + 56, 0xA7000)
    struct.pack_into("<5I", data, EXPORT + 20, count, count, functions, names, ordinals)
    return bytes(data)


DLL = Path(r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll")
KNOWN = ["a770_lb_launch", "a770_lb_replay_run", "a770_lb_replay_reset"]
ABSENT = "xluda_nonexistent_symbol_zzz"


if DLL.is_file():
    class DeployedDllTests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            if DLL.stat().st_size > 128 * 1024 * 1024:
                raise ValueError("deployed DLL exceeds parser size limit")
            cls.parsed = mod.parse_exports(DLL.read_bytes())
            cls.known = mod.summarize_dll(DLL, expected_names=KNOWN)
            cls.mixed = mod.summarize_dll(DLL, expected_names=KNOWN + [ABSENT])

        def test_layerb_exports(self):
            self.assertTrue(self.parsed["dll_name"])
            self.assertIn("a770_lb_launch", self.parsed["by_name"])
            self.assertIn("a770_lb_replay_run", self.parsed["by_name"])
            self.assertIn("a770_lb_replay_reset", self.parsed["by_name"])
            self.assertEqual(self.known["dll_name"], self.parsed["dll_name"])
            self.assertEqual(self.known["total_named_exports"], self.parsed["named_count"])
            self.assertEqual(self.known["forwarder_count"], len(self.parsed["forwarders"]))

        def test_layerb_expected_names(self):
            self.assertIs(self.known["all_present"], True)
            self.assertEqual(self.known["present_expected"], sorted(KNOWN))
            self.assertEqual(self.known["missing_expected"], [])
            self.assertIs(self.mixed["all_present"], False)
            self.assertEqual(self.mixed["missing_expected"], [ABSENT])
            self.assertEqual(self.mixed["present_expected"], sorted(KNOWN))


NVCUDA = DLL.with_name("nvcuda.dll")


if NVCUDA.is_file():
    class DeployedDriverTests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            if NVCUDA.stat().st_size > 128 * 1024 * 1024:
                raise ValueError("deployed nvcuda.dll exceeds parser size limit")
            cls.parsed = mod.parse_exports(NVCUDA.read_bytes())

        def test_nvcuda_driver_exports(self):
            self.assertGreater(self.parsed["named_count"], 100)
            self.assertGreater(len(self.parsed["by_name"]), 100)
            self.assertIn("cuInit", self.parsed["by_name"])
            self.assertIn("cuDeviceGetAttribute", self.parsed["by_name"])
            self.assertIn("cuDeviceGetCount", self.parsed["by_name"])
            self.assertIn("cuDriverGetVersion", self.parsed["by_name"])


if __name__ == "__main__":
    unittest.main()
