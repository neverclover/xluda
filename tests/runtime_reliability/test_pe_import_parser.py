"""In-memory PE images and read-only checks of installed runtime DLLs."""

import importlib.util
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "_runtime_reliability_pe_import_parser",
    Path(__file__).resolve().parents[2] / "tools/pe_import_parser.py",
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def descriptor(original, name, first):
    return struct.pack("<IIIII", original, 0, 0, name, first)


class PeFixture:
    """Two sections with different RVA biases and an unmapped virtual tail."""

    pe = 0x80
    opt = pe + 24
    headers = 0x200
    imports = 0x1080
    ilt = 0x1100
    iat = 0x1140
    fallback = 0x1180

    def __init__(self, is_64, extra=0):
        machine, magic, opt_size = (0x8664, 0x20B, 240) if is_64 else (0x14C, 0x10B, 224)
        self.directory = self.opt + (112 if is_64 else 96) + 8
        self.section_table = self.opt + opt_size
        self.sections = [
            (b".idata", 0x1000, 0x1400, 0x200, 0x1000),
            (b".rdata", 0x3000, 0x1000 + extra, 0x1200, 0x1000 + extra),
        ]
        self.data = bytearray(0x2200 + extra)
        self.place(0, b"MZ")
        self.place(0x3C, struct.pack("<I", self.pe))
        self.place(self.pe, b"PE\0\0" + struct.pack(
            "<HHIIIHH", machine, 2, 0, 0, 0, opt_size, 0x2022 if is_64 else 0x2102
        ))
        self.place(self.opt, struct.pack("<H", magic))
        if is_64:
            self.place(self.opt + 24, struct.pack("<Q", 0x18000 << 16))
        else:
            self.place(self.opt + 28, struct.pack("<I", 0x400000))
        self.place(self.opt + 32, struct.pack("<II", 0x1000, 0x200))
        self.place(self.opt + 56, struct.pack("<II", 0x4000 + extra, self.headers))
        self.place(self.opt + 68, struct.pack("<H", 3))
        self.place(self.directory - 12, struct.pack("<I", 16))
        self.place(self.directory - 8, struct.pack("<II", 0x7FFF0000, 0x500))
        self.place(self.directory, struct.pack("<II", self.imports, 80))
        for i, (name, va, vsize, raw, size) in enumerate(self.sections):
            self.place(self.section_table + 40 * i, struct.pack(
                "<8sIIII12xI", name, vsize, va, size, raw, 0x40000040
            ))

        self.place(self.imports, (
            descriptor(self.ilt, 0x3010, self.iat)
            + descriptor(0, 0x3040, self.fallback)
            + bytes(20) + bytes([0xFF]) * 20
        ))
        self.place(0x3010, b"KERNEL32.dll\0")
        self.place(0x3040, b"MYDLL.dll\0")
        self.place(0x3100, struct.pack("<H", 7) + b"GetCurrentProcessId\0")
        self.place(0x3140, struct.pack("<H", 0x345) + b"CloseHandle\0")
        self.place(0x3180, struct.pack("<H", 0) + b"Init\0")

        self.entry = "<Q" if is_64 else "<I"
        self.flag = 0x80000000 << 32 if is_64 else 0x80000000
        noise = 0x4321 << (32 if is_64 else 16)
        self.place(self.ilt, self.thunks(0x3100, self.flag | noise | 0x1234, 0x3140, 0))
        # A different IAT makes an incorrect preference for FirstThunk visible.
        self.place(self.iat, self.thunks(self.flag | 1, self.flag | 2, self.flag | 3, 0))
        self.place(self.fallback, self.thunks(0x3180, 0, 0x7FFF0000))
        self.data = bytes(self.data)

    def thunks(self, *values):
        return b"".join(struct.pack(self.entry, value) for value in values)

    def place(self, rva, blob, target=None):
        if target is None:
            target = self.data
        if 0 <= rva and rva + len(blob) <= self.headers:
            offset = rva
        else:
            for _, va, _, raw, size in self.sections:
                if va <= rva and rva + len(blob) <= va + size:
                    offset = raw + rva - va
                    break
            else:
                raise ValueError(f"fixture write outside raw data at {rva:#x}")
        target[offset:offset + len(blob)] = blob

    def changed(self, *edits):
        copy = bytearray(self.data)
        for rva, blob in edits:
            self.place(rva, blob, copy)
        return bytes(copy)


class PeImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x64 = PeFixture(True)
        cls.x86 = PeFixture(False)
        cls.large = PeFixture(True, extra=0x81000)

    def test_layout_and_import_directory_index(self):
        for image, machine, magic, offset in (
            (self.x64, 0x8664, 0x20B, 120),
            (self.x86, 0x14C, 0x10B, 104),
        ):
            with self.subTest(machine=machine):
                layout = mod.parse_pe_layout(image.data)
                self.assertEqual(layout["machine"], machine)
                self.assertEqual(layout["magic"], magic)
                self.assertEqual(layout["is_64"], machine == 0x8664)
                self.assertEqual(layout["size_of_headers"], 0x200)
                self.assertEqual(image.directory, image.opt + offset)
                self.assertEqual(layout["import_rva"], 0x1080)
                self.assertEqual(layout["import_size"], 80)
                self.assertEqual(len(layout["sections"]), 2)
                self.assertEqual(layout["sections"][0], {
                    "virtual_address": 0x1000, "virtual_size": 0x1400,
                    "size_of_raw_data": 0x1000, "pointer_to_raw_data": 0x200,
                })

    def test_mapping_requires_entire_read_in_raw_bytes(self):
        offset = mod.parse_pe_layout(self.x64.data)["rva_to_offset"]
        self.assertEqual(offset(0), 0)
        self.assertEqual(offset(0x1FF), 0x1FF)
        self.assertEqual(offset(0x1000), 0x200)
        self.assertEqual(offset(0x1FFC, 4), 0x11FC)
        self.assertEqual(offset(0x3010, 13), 0x1210)
        self.assertEqual(offset(0x3FFF), 0x21FF)
        for rva, size in ((0x1FF, 2), (0x200, 1), (0x1FFC, 5), (0x2000, 1),
                          (0x23FF, 1), (0x2400, 1), (0x4000, 1), (-1, 1),
                          (0x1000, 0), (0x1000, -1), (0xFFFFFFFF, 2)):
            with self.subTest(rva=rva, size=size), self.assertRaises(mod.PeImportError):
                offset(rva, size)

    def test_pe32_plus_lookup_priority_and_iat_fallback(self):
        result = mod.parse_imports(self.x64.data)
        self.assertEqual(result["module_count"], 2)
        self.assertEqual(result["all_modules_lower"], ["kernel32.dll", "mydll.dll"])
        kernel, custom = result["modules"]
        self.assertEqual(kernel["dll"], "KERNEL32.dll")
        self.assertEqual(kernel["symbol_count"], 3)
        self.assertEqual(kernel["by_name_count"], 2)
        self.assertEqual(kernel["by_ordinal_count"], 1)
        self.assertEqual(kernel["symbols"], [
            {"name": "GetCurrentProcessId", "ordinal": None, "hint": 7},
            {"name": None, "ordinal": 0x1234},
            {"name": "CloseHandle", "ordinal": None, "hint": 0x345},
        ])
        self.assertEqual(custom["dll"], "MYDLL.dll")
        self.assertEqual(custom["symbol_count"], 1)
        self.assertEqual(custom["by_name_count"], 1)
        self.assertEqual(custom["by_ordinal_count"], 0)
        self.assertEqual(custom["symbols"], [{"name": "Init", "ordinal": None, "hint": 0}])

    def test_pe32_thunk_width_and_ordinal_mask(self):
        result = mod.parse_imports(self.x86.data)
        self.assertEqual(result["module_count"], 2)
        first, second = result["modules"]
        self.assertEqual(first["symbol_count"], 3)
        self.assertEqual(first["symbols"][0]["hint"], 7)
        self.assertEqual(first["symbols"][1], {"name": None, "ordinal": 0x1234})
        self.assertEqual(first["symbols"][2]["name"], "CloseHandle")
        self.assertEqual(second["symbols"][0]["name"], "Init")
        self.assertEqual(second["by_ordinal_count"], 0)

    def test_zero_directory_and_empty_descriptor_array(self):
        image = self.x64
        absent = image.changed((image.directory, struct.pack("<I", 0)))
        self.assertEqual(mod.parse_imports(absent), {"modules": [], "module_count": 0})
        empty = image.changed((image.imports, bytes(20)))
        self.assertEqual(mod.parse_imports(empty), {
            "modules": [], "module_count": 0, "all_modules_lower": [],
        })

    def test_dll_case_symbol_case_and_ordinal_only_import(self):
        with patch.object(Path, "read_bytes", return_value=self.x64.data):
            report = mod.check_required_imports("synthetic.dll", {
                "MYDLL.dll": iter(["Init"]),
                "kernel32.dll": ["CloseHandle", "closehandle", "4660", "4660"],
                "z.dll": ["Missing"],
                "A.DLL": [],
            })
        self.assertFalse(report["all_satisfied"])
        self.assertEqual(report["missing_dlls"], ["a.dll", "z.dll"])
        self.assertEqual(report["resolved_dlls"], ["kernel32.dll", "mydll.dll"])
        self.assertEqual(report["missing_symbols"], {"kernel32.dll": ["4660", "closehandle"]})

    def test_descriptor_order_and_repeated_dll_requirements(self):
        image = self.x64
        data = image.changed(
            (0x3040, b"abc.dll\0"), (0x3080, b"kernel32.DLL\0"),
            (image.imports + 40, descriptor(0, 0x3080, image.fallback) + bytes(20)),
        )
        result = mod.parse_imports(data)
        self.assertEqual([m["dll"] for m in result["modules"]],
                         ["KERNEL32.dll", "abc.dll", "kernel32.DLL"])
        self.assertEqual(result["all_modules_lower"], ["abc.dll", "kernel32.dll", "kernel32.dll"])
        with patch.object(Path, "read_bytes", return_value=data):
            report = mod.check_required_imports("synthetic.dll", {
                "KERNEL32.DLL": {"CloseHandle"}, "kernel32.dll": {"Init"},
            })
        self.assertTrue(report["all_satisfied"])
        self.assertEqual(report["resolved_dlls"], ["kernel32.dll"])
        self.assertEqual(report["missing_dlls"], [])
        self.assertEqual(report["missing_symbols"], {})

    def test_machine_magic_must_agree(self):
        for image, magic in ((self.x64, 0x10B), (self.x86, 0x20B)):
            with self.subTest(magic=magic), self.assertRaises(mod.PeImportError):
                mod.parse_imports(image.changed((image.opt, struct.pack("<H", magic))))
        with self.assertRaises(mod.PeImportError):
            mod.parse_pe_layout(self.x64.changed((self.x64.pe + 4, struct.pack("<H", 0xAA64))))

    def test_invalid_headers_and_sections(self):
        image = self.x64
        for invalid in (
            image.data[:63],
            image.changed((0, b"XX")),
            image.changed((0x3C, struct.pack("<I", 0xFFFFFFFF))),
            image.changed((image.pe, b"PX")),
            image.data[:image.opt + 1],
            image.changed((image.opt + 60, struct.pack("<I", 0x180))),
            image.changed((image.section_table + 12, struct.pack("<I", 0x100))),
            image.changed((image.section_table + 52, struct.pack("<I", 0x2000))),
            image.data[:-1],
        ):
            with self.assertRaises(mod.PeImportError):
                mod.parse_pe_layout(invalid)

    def test_directory_must_fit_optional_header_and_raw_data(self):
        for image in (self.x86, self.x64):
            for edit in (
                (image.directory - 12, struct.pack("<I", 1)),
                (image.directory - 12, struct.pack("<I", 17)),
                (image.pe + 20, struct.pack("<H", image.directory - image.opt + 7)),
                (image.directory, struct.pack("<II", 0x1FF0, 20)),
                (image.directory, struct.pack("<II", 0x4000, 20)),
                (image.directory, struct.pack("<II", image.imports, 19)),
                (image.directory, struct.pack("<II", image.imports, 0x1000)),
            ):
                with self.subTest(edit=edit, entry=image.entry), self.assertRaises(mod.PeImportError):
                    mod.parse_imports(image.changed(edit))

    def test_only_a_complete_all_zero_descriptor_terminates(self):
        image = self.x64
        with self.assertRaises(mod.PeImportError):
            mod.parse_imports(image.changed((image.directory + 4, struct.pack("<I", 59))))
        with self.assertRaises(mod.PeImportError):
            mod.parse_imports(image.changed(
                (image.directory, struct.pack("<II", 0x3FEC, 20)),
                (0x3FEC, descriptor(0, 0x3040, image.fallback)),
            ))
        for field in range(5):
            partial = image.changed((image.imports + 40 + field * 4, struct.pack("<I", 1)))
            with self.subTest(field=field), self.assertRaises(mod.PeImportError):
                mod.parse_imports(partial)

    def test_descriptor_limit_with_valid_entries(self):
        image = self.large
        entry = descriptor(0, 0x3040, image.fallback)
        directory = (image.directory, struct.pack("<II", 0x4000, 1026 * 20))
        at_limit = image.changed(directory, (0x4000, entry * 1024 + bytes(20)))
        self.assertEqual(mod.parse_imports(at_limit)["module_count"], 1024)
        too_many = image.changed(directory, (0x4000, entry * 1025 + bytes(20)))
        with self.assertRaisesRegex(mod.PeImportError, "1024"):
            mod.parse_imports(too_many)

    def test_thunk_limit_with_valid_ordinals(self):
        image = self.large
        source = (image.imports, struct.pack("<I", 0x4000))
        entry = image.thunks(image.flag | 9)
        at_limit = image.changed(source, (0x4000, entry * 65536 + bytes(8)))
        first = mod.parse_imports(at_limit)["modules"][0]
        self.assertEqual(first["symbol_count"], 65536)
        self.assertEqual(first["by_ordinal_count"], 65536)
        self.assertEqual(first["symbols"][-1], {"name": None, "ordinal": 9})
        too_many = image.changed(source, (0x4000, entry * 65537 + bytes(8)))
        with self.assertRaisesRegex(mod.PeImportError, "65536"):
            mod.parse_imports(too_many)

    def test_thunk_without_complete_zero_terminator(self):
        image = self.x64
        for rva in (0x1FF8, 0x1FF4, 0x3FF8):
            data = image.changed(
                (image.imports, struct.pack("<I", rva)),
                (rva, image.thunks(image.flag | 1)),
            )
            with self.subTest(rva=rva), self.assertRaises(mod.PeImportError):
                mod.parse_imports(data)

    def test_invalid_lookup_rva_and_name_record(self):
        image = self.x64
        for bad_rva in (0x1FFE, 0x2000, 0x3FFF, 0x4000, (1 << 32) | 0x3100):
            with self.subTest(rva=bad_rva), self.assertRaises(mod.PeImportError):
                mod.parse_imports(image.changed((image.ilt, image.thunks(bad_rva))))
        for bad in (descriptor(0, 0x3010, 0), descriptor(image.ilt, 0, image.iat),
                    descriptor(0x2000, 0x3010, image.iat)):
            with self.assertRaises(mod.PeImportError):
                mod.parse_imports(image.changed((image.imports, bad)))

    def test_names_at_byte_limit_and_strict_decoding(self):
        image = self.x64
        dll = (image.imports + 12, struct.pack("<I", 0x3400))
        by_name = (image.ilt, image.thunks(0x3800))
        name = "é" * 512
        data = image.changed(dll, by_name, (0x3400, b"A" * 512 + b"\0"),
                             (0x3800, struct.pack("<H", 91) + name.encode("utf-8") + b"\0"))
        first = mod.parse_imports(data)["modules"][0]
        self.assertEqual(first["dll"], "A" * 512)
        self.assertEqual(first["symbols"][0], {"name": name, "ordinal": None, "hint": 91})
        for rva, blob in ((0x3400, b"A" * 513 + b"\0"), (0x3802, b"B" * 1025 + b"\0"),
                          (0x3400, "é.dll\0".encode("utf-8")), (0x3802, b"\xff\0")):
            with self.subTest(rva=rva, size=len(blob)), self.assertRaises(mod.PeImportError):
                mod.parse_imports(image.changed(dll, by_name, (rva, blob)))

    def test_unterminated_names_cannot_borrow_nul_from_next_section(self):
        image = self.x64
        for pointer in ((image.imports + 12, struct.pack("<I", 0x1FFC)),
                        (image.ilt, image.thunks(0x1FFC))):
            with self.subTest(pointer=pointer), self.assertRaises(mod.PeImportError):
                mod.parse_imports(image.changed(pointer, (0x1FFC, b"ABCD")))

    def test_ilt_source_changes_only_when_original_thunk_is_zero(self):
        for image in (self.x86, self.x64):
            with self.subTest(entry=image.entry):
                tables = (
                    (image.ilt, image.thunks(0x3140, image.flag | 8, 0)),
                    (image.iat, image.thunks(image.flag | 9, 0x3100, 0)),
                )
                preferred = mod.parse_imports(image.changed(*tables))
                fallback = mod.parse_imports(image.changed(*tables, (image.imports, bytes(4))))
                self.assertEqual(preferred["modules"][0]["symbols"], [
                    {"name": "CloseHandle", "ordinal": None, "hint": 0x345},
                    {"name": None, "ordinal": 8},
                ])
                self.assertEqual(fallback["modules"][0]["symbols"], [
                    {"name": None, "ordinal": 9},
                    {"name": "GetCurrentProcessId", "ordinal": None, "hint": 7},
                ])
                self.assertEqual(preferred["modules"][1], fallback["modules"][1])

    def test_bound_iat_addresses_and_nonzero_descriptor_metadata(self):
        for image, base in ((self.x86, 0x75000000), (self.x64, 0x7FFA << 32)):
            with self.subTest(entry=image.entry):
                # A bound IAT holds absolute addresses, unusable as name RVAs.
                bound = image.changed(
                    (image.imports + 4, struct.pack("<II", 0x65432101, 0xFFFFFFFF)),
                    (image.iat, image.thunks(base + 16, base + 32, base + 48, 0)),
                )
                result = mod.parse_imports(bound)
                self.assertEqual(result, mod.parse_imports(image.data))
                self.assertEqual(result["modules"][0]["symbols"][0]["name"], "GetCurrentProcessId")
                self.assertEqual(result["modules"][0]["symbols"][1]["ordinal"], 0x1234)

    def test_duplicate_named_thunks_count_each_occurrence(self):
        image = self.x64
        data = image.changed(
            (image.ilt, image.thunks(0x3140, 0x3100, 0x3140, image.flag | 5, 0x31C0, 0)),
            (0x31C0, struct.pack("<H", 99) + b"CloseHandle\0"),
        )
        module = mod.parse_imports(data)["modules"][0]
        self.assertEqual(module["symbol_count"], 5)
        self.assertEqual(module["by_name_count"], 4)
        self.assertEqual(module["by_ordinal_count"], 1)
        self.assertEqual([s["name"] for s in module["symbols"]], [
            "CloseHandle", "GetCurrentProcessId", "CloseHandle", None, "CloseHandle",
        ])
        self.assertEqual([s.get("hint") for s in module["symbols"]], [0x345, 7, 0x345, None, 99])

    def test_adjacent_sections_reject_split_reads_and_virtual_tail(self):
        image = self.x64
        # The new section is contiguous with .rdata both on disk and in memory.
        section = struct.pack("<8sIIII12xI", b".last", 0x1000, 0x4000, 0x200,
                              len(image.data), 0x40000040)
        data = image.changed(
            (image.pe + 6, struct.pack("<H", 3)),
            (image.opt + 56, struct.pack("<I", 0x5000)),
            (image.section_table + 80, section),
            (image.ilt, image.thunks(0x3FFE, 0)),
            (0x3FFE, struct.pack("<H", 7)),
        ) + b"Split\0".ljust(0x200, b"\0")
        offset = mod.parse_pe_layout(data)["rva_to_offset"]
        self.assertEqual(offset(0x3FFE, 2), 0x21FE)
        self.assertEqual(offset(0x4000, 0x200), 0x2200)
        self.assertEqual(offset(0x41FF), 0x23FF)
        for rva, size in ((0x3FFF, 2), (0x41FF, 2), (0x4200, 1), (0x4FFF, 1)):
            with self.subTest(rva=rva), self.assertRaises(mod.PeImportError):
                offset(rva, size)
        # Even the two-byte hint and its first name byte must share a section.
        with self.assertRaises(mod.PeImportError):
            mod.parse_imports(data)


class InstalledDllTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll")
        if path.stat().st_size >= 2 * 1024 * 1024:
            raise ValueError("installed DLL exceeds the integration test size limit")
        cls.imports = mod.parse_imports(path.read_bytes())
        cls.found = mod.check_required_imports(path, {"kernel32.dll": {"GetCurrentProcessId"}})
        cls.missing = mod.check_required_imports(
            path, {"kernel32.dll": {"definitely_missing_symbol_999"}}
        )
        cls.runtime_imports = {path.name: cls.imports}
        for name in ("cuda_a770_core.dll", "cudart64_12.dll", "nvcuda.dll"):
            runtime = path.parent / name
            if runtime.stat().st_size > 30 * 1024 * 1024:
                raise ValueError(f"{name} exceeds the 30 MiB integration test limit")
            cls.runtime_imports[name] = mod.parse_imports(runtime.read_bytes())

    def test_installed_system_import(self):
        self.assertGreaterEqual(self.imports["module_count"], 2)
        self.assertIn("kernel32.dll", self.imports["all_modules_lower"])
        self.assertTrue(self.found["all_satisfied"])
        self.assertEqual(self.found["resolved_dlls"], ["kernel32.dll"])
        self.assertEqual(self.found["missing_dlls"], [])
        self.assertEqual(self.found["missing_symbols"], {})

    def test_installed_missing_symbol(self):
        self.assertFalse(self.missing["all_satisfied"])
        self.assertEqual(self.missing["missing_dlls"], [])
        self.assertEqual(self.missing["missing_symbols"], {
            "kernel32.dll": ["definitely_missing_symbol_999"],
        })

    def test_runtime_dll_import_counts(self):
        self.assertEqual(len(self.runtime_imports), 4)
        for filename, result in self.runtime_imports.items():
            with self.subTest(file=filename):
                self.assertGreater(result["module_count"], 0)
                self.assertEqual(result["module_count"], len(result["modules"]))
                for module in result["modules"]:
                    with self.subTest(dll=module["dll"]):
                        symbols = module["symbols"]
                        self.assertEqual(module["symbol_count"], len(symbols))
                        self.assertEqual(module["by_name_count"] + module["by_ordinal_count"],
                                         module["symbol_count"])
                        self.assertEqual(module["by_name_count"],
                                         sum(s["name"] is not None for s in symbols))
                        self.assertEqual(module["by_ordinal_count"],
                                         sum(s["ordinal"] is not None for s in symbols))


if __name__ == "__main__":
    unittest.main()
