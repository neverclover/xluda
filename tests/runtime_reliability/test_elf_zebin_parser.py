"""CPU-only ELF64 tests with in-memory fixtures and the repository's DG2 zebins."""

import hashlib
import importlib.util
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import mock_open, patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "runtime_reliability_elf_zebin_parser", ROOT / "tools/elf_zebin_parser.py"
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

TEXT, ZE_INFO, BSS, SYMTAB, STRTAB, SHSTRTAB = range(1, 7)
TEXT_BYTES = bytes([0x90, 0, 0xFE, 1])
METADATA = b"---\nkernels:\n  - name: kernel\n...\n"
STRINGS = b"\0kernel\0external\0buffer\0"
SECTION_NAMES = b"\0.text\0.ze_info\0.bss\0.symtab\0.strtab\0.shstrtab\0"
FUNCTION = {"name": "kernel", "value": 0, "size": 4, "info": 0x12, "shndx": TEXT}
EXTERNAL = {"name": "external", "value": 0, "size": 0, "info": 0x22, "shndx": 0}
OBJECT = {"name": "buffer", "value": 1 << 32, "size": 8, "info": 0x11, "shndx": BSS}


def _build_elf(*, sh_stride=64, sym_stride=24, dynamic=False):
    """Build a relocatable ELF with distinct section and symbol string tables."""
    image = bytearray(64)
    headers = [bytes(64)]
    names = SECTION_NAMES + (b".dynsym\0.dynstr\0" if dynamic else b"")

    def add(name, kind, payload, *, flags=0, link=0, info=0, align=1, stride=0, size=None):
        image.extend(bytes(-len(image) % align))
        headers.append(struct.pack(
            "<IIQQQQIIQQ", names.index(name + b"\0"), kind, flags, 0, len(image),
            len(payload) if size is None else size, link, info, align, stride,
        ))
        image.extend(payload)

    def symbol(offset, info, index, value, size):
        entry = struct.pack("<IBBHQQ", offset, info, 0, index, value, size)
        return entry.ljust(sym_stride or 24, b"\xa5")

    symbols = b"".join((
        symbol(0, 0, 0, 0, 0),
        symbol(STRINGS.index(b"kernel"), 0x12, TEXT, 0, 4),
        symbol(STRINGS.index(b"external"), 0x22, 0, 0, 0),
        symbol(STRINGS.index(b"buffer"), 0x11, BSS, 1 << 32, 8),
    ))
    add(b".text", 1, TEXT_BYTES, flags=6, align=4)
    add(b".ze_info", 0xFF000011, METADATA)
    add(b".bss", 8, b"", flags=3, align=8, size=(1 << 32) + 8)
    add(b".symtab", 2, symbols, link=STRTAB, info=1, align=8, stride=sym_stride)
    add(b".strtab", 3, STRINGS)
    add(b".shstrtab", 3, names)
    if dynamic:
        entries = symbol(0, 0, 0, 0, 0) + symbol(1, 0x12, TEXT, 1, 3)
        add(b".dynsym", 11, entries, link=8, info=1, align=8, stride=sym_stride)
        add(b".dynstr", 3, b"\0dynamic\0")

    image.extend(bytes(-len(image) % 8))
    ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    image[:64] = struct.pack(
        "<16sHHIQQQIHHHHHH", ident, 1, 205, 1, 0, 0, len(image), 0,
        64, 0, 0, sh_stride, len(headers), SHSTRTAB,
    )
    for header in headers:
        image.extend(header.ljust(sh_stride, b"\xa5"))
    return bytes(image)


def _changed(data, offset, fmt, *values):
    """Mutate only a private copy, using byte positions from the ELF64 ABI."""
    copy = bytearray(data)
    struct.pack_into("<" + fmt, copy, offset, *values)
    return copy


class ElfParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _build_elf()
        cls.shoff = len(cls.data) - 7 * 64
        cls.sh = [cls.shoff + index * 64 for index in range(7)]
        cls.symtab = struct.unpack_from("<Q", cls.data, cls.sh[SYMTAB] + 24)[0]
        cls.strtab = cls.data.index(STRINGS)
        cls.shstrtab = cls.data.index(SECTION_NAMES)

    def test_elf_header(self):
        self.assertEqual(mod.parse_elf_header(self.data), {
            "e_type": 1, "e_machine": 205, "e_shoff": self.shoff,
            "e_shentsize": 64, "e_shnum": 7, "e_shstrndx": SHSTRTAB,
        })
        self.assertEqual(self.shoff % 8, 0)
        self.assertEqual(self.data[self.shoff:self.shoff + 64], bytes(64))

    def test_section_names_and_contents(self):
        sections = mod.parse_sections(self.data)
        self.assertEqual([s["name"] for s in sections], [
            "", ".text", ".ze_info", ".bss", ".symtab", ".strtab", ".shstrtab",
        ])
        self.assertEqual(sections[TEXT], {
            "index": TEXT, "name": ".text", "type": 1, "flags": 6,
            "offset": 64, "size": 4, "link": 0, "entsize": 0,
        })
        self.assertEqual(sections[ZE_INFO]["type"], 0xFF000011)
        self.assertEqual(sections[SYMTAB]["link"], STRTAB)
        self.assertEqual(sections[SYMTAB]["size"], 96)
        self.assertEqual(sections[SYMTAB]["entsize"], 24)
        self.assertEqual(mod.extract_section(self.data, ".text"), TEXT_BYTES)
        self.assertEqual(mod.extract_section(self.data, ".ze_info"), METADATA)
        self.assertEqual(mod.extract_section(self.data, ".strtab"), STRINGS)
        self.assertEqual(mod.extract_section(self.data, ".shstrtab"), SECTION_NAMES)
        self.assertIsNone(mod.extract_section(self.data, ".tex"))
        self.assertIsNone(mod.extract_section(self.data, ".ZE_INFO"))

    def test_duplicate_names_return_first_match(self):
        data = _changed(self.data, self.sh[ZE_INFO], "I", SECTION_NAMES.index(b".text"))
        self.assertEqual(mod.parse_sections(data)[ZE_INFO]["name"], ".text")
        self.assertEqual(mod.extract_section(data, ".text"), TEXT_BYTES)
        self.assertIsNone(mod.extract_section(data, ".ze_info"))

    def test_nobits_has_no_file_extent(self):
        data = _changed(self.data, self.sh[BSS] + 24, "Q", len(self.data) + 99)
        bss = mod.parse_sections(data)[BSS]
        self.assertEqual(bss["type"], 8)
        self.assertEqual(bss["offset"], len(data) + 99)
        self.assertEqual(bss["size"], (1 << 32) + 8)
        self.assertEqual(mod.extract_section(data, ".bss"), b"")
        self.assertEqual(mod.list_symbols(data)[-1], OBJECT)

    def test_empty_file_backed_section_at_eof(self):
        data = _changed(self.data, self.sh[TEXT] + 24, "QQ", len(self.data), 0)
        self.assertEqual(mod.extract_section(data, ".text"), b"")
        self.assertEqual(mod.parse_sections(data)[TEXT]["offset"], len(data))
        with self.assertRaises(mod.ElfFormatError):
            mod.parse_sections(_changed(data, self.sh[TEXT] + 24, "Q", len(data) + 1))

    def test_named_symbols_and_defined_function_filter(self):
        self.assertEqual(mod.list_symbols(self.data), [FUNCTION, EXTERNAL, OBJECT])
        self.assertEqual(mod.list_symbols(self.data, func_only=True), [FUNCTION])
        data = _changed(self.data, self.symtab + 24, "I", len(STRINGS) - 1)
        self.assertEqual(mod.list_symbols(data), [EXTERNAL, OBJECT])
        self.assertEqual(mod.list_symbols(data, func_only=True), [])

    def test_padded_section_and_symbol_strides(self):
        data = _build_elf(sh_stride=80, sym_stride=32)
        self.assertEqual(mod.parse_elf_header(data)["e_shentsize"], 80)
        table = mod.parse_sections(data)[SYMTAB]
        self.assertEqual(table["entsize"], 32)
        self.assertEqual(table["size"], 128)
        self.assertEqual(mod.extract_section(data, ".ze_info"), METADATA)
        self.assertEqual(mod.list_symbols(data), [FUNCTION, EXTERNAL, OBJECT])
        with self.assertRaises(mod.ElfFormatError):
            mod.parse_sections(data[:-1])

    def test_zero_symbol_stride_defaults_to_24(self):
        data = _build_elf(sym_stride=0)
        self.assertEqual(mod.parse_sections(data)[SYMTAB]["entsize"], 0)
        self.assertEqual(mod.list_symbols(data), [FUNCTION, EXTERNAL, OBJECT])

    def test_multiple_symbol_tables_follow_their_own_links(self):
        data = _build_elf(dynamic=True)
        dynamic = {"name": "dynamic", "info": 0x12, "value": 1, "size": 3, "shndx": TEXT}
        self.assertEqual(mod.list_symbols(data), [FUNCTION, EXTERNAL, OBJECT, dynamic])
        self.assertEqual(mod.list_symbols(data, func_only=True), [FUNCTION, dynamic])
        sym_header = len(data) - (9 - SYMTAB) * 64
        self.assertEqual(mod.list_symbols(_changed(data, sym_header, "64s", b"")), [dynamic])

    def test_absent_symbol_tables(self):
        data = _changed(self.data, self.sh[SYMTAB], "64s", b"")
        self.assertIsNone(mod.extract_section(data, ".symtab"))
        self.assertEqual(mod.list_symbols(data), [])
        self.assertEqual(mod.list_symbols(data, func_only=True), [])

    def test_inspect_missing_and_empty_metadata_without_symbols(self):
        stripped = _changed(self.data, self.sh[SYMTAB], "64s", b"")
        empty = _changed(stripped, self.sh[ZE_INFO] + 32, "Q", 0)
        missing = _changed(stripped, self.sh[ZE_INFO], "64s", b"")
        for data, present in ((empty, True), (missing, False)):
            with self.subTest(present=present):
                with (
                    patch.object(Path, "open", mock_open(read_data=bytes(data))),
                    patch.object(mod.os, "fstat") as fstat,
                ):
                    fstat.return_value.st_size = len(data)
                    report = mod.inspect_zebin("fixture.zebin")
                self.assertIs(report["has_ze_info"], present)
                self.assertEqual(report["ze_info_size"], 0)
                self.assertEqual(report["all_symbol_count"], 0)
                self.assertEqual(report["func_symbols"], [])
                self.assertEqual(report["sha256"], hashlib.sha256(data).hexdigest())

    def test_utf8_section_and_symbol_names(self):
        data = _changed(self.data, self.shstrtab + 1, "5s", ".tés".encode())
        data[self.strtab + 1:self.strtab + 7] = "kérne".encode()
        self.assertEqual(mod.extract_section(data, ".tés"), TEXT_BYTES)
        self.assertEqual(mod.list_symbols(data)[0]["name"], "kérne")

    def test_truncated_headers_and_invalid_identification(self):
        for length in (0, 10, 63, len(self.data) - 1):
            with self.subTest(length=length):
                with self.assertRaises(mod.ElfFormatError):
                    mod.parse_elf_header(self.data[:length])
        for offset, value in ((0, 0), (4, 1), (5, 2)):
            with self.subTest(offset=offset):
                with self.assertRaises(mod.ElfFormatError):
                    mod.parse_elf_header(_changed(self.data, offset, "B", value))

    def test_section_table_bounds_and_extended_count(self):
        for offset in (0, 63, len(self.data) + 1, (1 << 64) - 1):
            with self.subTest(shoff=offset):
                with self.assertRaises(mod.ElfFormatError):
                    mod.parse_elf_header(_changed(self.data, 40, "Q", offset))
        with self.assertRaises(mod.ElfFormatError):
            mod.parse_elf_header(_changed(self.data, 58, "H", 63))
        with self.assertRaises(mod.ElfFormatError) as error:
            mod.parse_elf_header(_changed(self.data, 60, "H", 0))
        self.assertEqual(str(error.exception), "unsupported e_shnum==0")
        with self.assertRaises(mod.ElfFormatError):
            mod.parse_sections(_changed(self.data, 62, "H", 7))
        with self.assertRaises(mod.ElfFormatError):
            mod.parse_sections(_changed(self.data, 62, "H", TEXT))

    def test_file_backed_section_overruns(self):
        for index in (TEXT, ZE_INFO, SYMTAB, STRTAB, SHSTRTAB):
            with self.subTest(section=index):
                data = _changed(self.data, self.sh[index] + 24, "QQ", len(self.data) - 1, 2)
                with self.assertRaises(mod.ElfFormatError):
                    mod.parse_sections(data)
        with self.assertRaises(mod.ElfFormatError):
            mod.extract_section(_changed(self.data, self.sh[TEXT] + 32, "Q", 1 << 63), ".text")

    def test_section_names_must_end_inside_their_table(self):
        with self.assertRaises(mod.ElfFormatError):
            mod.parse_sections(_changed(self.data, self.sh[TEXT], "I", len(SECTION_NAMES)))
        last = self.shstrtab + len(SECTION_NAMES) - 1
        self.assertEqual(self.data[last:last + 2], bytes(2))
        with self.assertRaises(mod.ElfFormatError):
            mod.parse_sections(_changed(self.data, last, "B", 65))
        with self.assertRaises(mod.ElfFormatError):
            mod.parse_sections(_changed(self.data, self.shstrtab + 1, "B", 0xFF))

    def test_invalid_symbol_links_and_entry_sizes(self):
        for link in (0, TEXT, BSS, 7):
            with self.subTest(link=link):
                with self.assertRaises(mod.ElfFormatError):
                    mod.list_symbols(_changed(self.data, self.sh[SYMTAB] + 40, "I", link))
        for stride in (1, 16, 23, 25):
            with self.subTest(stride=stride):
                with self.assertRaises(mod.ElfFormatError):
                    mod.list_symbols(_changed(self.data, self.sh[SYMTAB] + 56, "Q", stride))
        with self.assertRaises(mod.ElfFormatError):
            mod.list_symbols(_changed(self.data, self.sh[SYMTAB] + 32, "Q", 95))

    def test_symbol_names_must_end_inside_their_table(self):
        with self.assertRaises(mod.ElfFormatError):
            mod.list_symbols(_changed(self.data, self.symtab + 24, "I", len(STRINGS)))
        last = self.strtab + len(STRINGS) - 1
        self.assertEqual(self.data[last:last + 2], bytes(2))
        # Even an object omitted from func_only has to be well formed.
        with self.assertRaises(mod.ElfFormatError):
            mod.list_symbols(_changed(self.data, last, "B", 65), func_only=True)
        with self.assertRaises(mod.ElfFormatError):
            mod.list_symbols(_changed(self.data, self.strtab + 1, "B", 0xFF))

    def test_symbol_section_indices(self):
        shndx = self.symtab + 24 + 6
        with self.assertRaises(mod.ElfFormatError):
            mod.list_symbols(_changed(self.data, shndx, "H", 7))
        absolute = _changed(self.data, shndx, "H", 0xFFF1)
        self.assertEqual(mod.list_symbols(absolute, func_only=True), [dict(FUNCTION, shndx=0xFFF1)])

    def test_boundary_nobits_at_maximum_offset(self):
        maximum = (1 << 64) - 1
        data = _changed(self.data, self.sh[BSS] + 24, "QQ", maximum, maximum)
        section = mod.parse_sections(data)[BSS]
        self.assertEqual(section["type"], 8)
        self.assertEqual((section["offset"], section["size"]), (maximum, maximum))
        self.assertEqual(mod.extract_section(data, ".bss"), b"")
        self.assertEqual(mod.extract_section(data, ".text"), TEXT_BYTES)
        # Changing only the type to PROGBITS makes the same range invalid.
        with self.assertRaises(mod.ElfFormatError):
            mod.parse_sections(_changed(data, self.sh[BSS] + 4, "I", 1))

    def test_boundary_empty_section_name_at_any_nul(self):
        for offset in (0, SECTION_NAMES.index(b"\0", 1), len(SECTION_NAMES) - 1):
            with self.subTest(sh_name=offset):
                data = _changed(self.data, self.sh[TEXT], "I", offset)
                section = mod.parse_sections(data)[TEXT]
                self.assertEqual(section["name"], "")
                self.assertEqual(section["size"], len(TEXT_BYTES))
                self.assertIsNone(mod.extract_section(data, ".text"))
                # The null section still comes first among the empty names.
                self.assertEqual(mod.extract_section(data, ""), b"")
                self.assertEqual(mod.extract_section(data, ".ze_info"), METADATA)

    def test_boundary_undefined_functions_in_both_symbol_tables(self):
        sh_stride, sym_stride = 80, 32
        data = _build_elf(sh_stride=sh_stride, sym_stride=sym_stride, dynamic=True)
        dyn_header = len(data) - 2 * sh_stride
        dyn_offset = struct.unpack_from("<Q", data, dyn_header + 24)[0]
        dynamic = {"name": "dynamic", "info": 0x12, "value": 1, "size": 3, "shndx": TEXT}
        self.assertEqual(mod.list_symbols(data, func_only=True), [FUNCTION, dynamic])
        # Keep the dynamic function's nonzero value and size but mark it SHN_UNDEF.
        external = _changed(data, dyn_offset + sym_stride + 6, "H", 0)
        self.assertEqual(mod.list_symbols(external), [
            FUNCTION, EXTERNAL, OBJECT, dict(dynamic, shndx=0),
        ])
        self.assertEqual(mod.list_symbols(external, func_only=True), [FUNCTION])

    def test_boundary_reject_elf32_and_big_endian_before_reading_sections(self):
        for elf_class, encoding in ((1, 1), (2, 2), (1, 2)):
            with self.subTest(elf_class=elf_class, encoding=encoding):
                data = _changed(self.data, 4, "BB", elf_class, encoding)
                with self.assertRaises(mod.ElfFormatError):
                    mod.parse_sections(data)
                with self.assertRaises(mod.ElfFormatError):
                    mod.extract_section(data, ".ze_info")
                with self.assertRaises(mod.ElfFormatError):
                    mod.list_symbols(data, func_only=True)


class RepositoryZebinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = []
        for filename in (
            "fused_add_rmsnorm_bf16.zebin", "gelu_and_mul_f16.zebin", "gemv_bf16_r1.zebin",
        ):
            path = ROOT / "python/cuda_a770/kernels_dg2" / filename
            if path.stat().st_size >= 2 * 1024 * 1024:
                raise AssertionError(f"oversized integration fixture {filename}")
            cls.samples.append((path, path.read_bytes(), mod.inspect_zebin(path)))

    def test_file_identity_and_section_ranges(self):
        self.assertEqual(len(self.samples), 3)
        for path, data, report in self.samples:
            with self.subTest(file=path.name):
                self.assertEqual(report["path"], str(path))
                self.assertEqual(report["size"], len(data))
                self.assertEqual(report["sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(data[:6], b"\x7fELF" + bytes([2, 1]))
                sections = report["sections"]
                self.assertGreater(len(sections), 0)
                self.assertEqual(len(sections), struct.unpack_from("<H", data, 60)[0])
                self.assertEqual(sections, mod.parse_sections(data))
                for index, section in enumerate(sections):
                    self.assertEqual(section["index"], index)
                    if section["type"] != 8:
                        self.assertLessEqual(section["offset"] + section["size"], len(data))

    def test_shared_string_table_and_kernel_definitions(self):
        for path, data, report in self.samples:
            with self.subTest(file=path.name):
                header = mod.parse_elf_header(data)
                self.assertEqual(header["e_machine"], 205)
                sections = report["sections"]
                by_name = {section["name"]: section for section in sections}
                self.assertEqual(by_name[".strtab"]["index"], header["e_shstrndx"])
                self.assertEqual(by_name[".symtab"]["link"], header["e_shstrndx"])
                self.assertEqual(by_name[".symtab"]["entsize"], 24)
                symbols = mod.list_symbols(data)
                self.assertEqual(report["all_symbol_count"], len(symbols))
                self.assertEqual(report["func_symbols"], mod.list_symbols(data, func_only=True))
                self.assertGreaterEqual(len(report["func_symbols"]), 1)
                for function in report["func_symbols"]:
                    self.assertIn(function, symbols)
                    self.assertEqual(function["info"] & 15, 2)
                    self.assertGreater(function["shndx"], 0)
                    text = sections[function["shndx"]]
                    self.assertEqual(text["name"], ".text." + function["name"])
                    self.assertGreater(function["size"], 0)
                    self.assertLessEqual(function["value"] + function["size"], text["size"])

    def test_raw_ze_info(self):
        for path, data, report in self.samples:
            with self.subTest(file=path.name):
                self.assertIs(report["has_ze_info"], True)
                raw = mod.extract_section(data, ".ze_info")
                self.assertIsNotNone(raw)
                self.assertEqual(report["ze_info_size"], len(raw))
                self.assertEqual(raw[:4], b"---\n")
                self.assertIn(b"kernels:", raw)
                self.assertIn(report["func_symbols"][0]["name"].encode(), raw)

    def test_size_limit_before_read(self):
        path, data, _ = self.samples[0]
        self.assertEqual(mod._MAX_FILE_SIZE, 256 * 1024 * 1024)
        with patch.object(mod, "_MAX_FILE_SIZE", len(data) - 1):
            with self.assertRaisesRegex(ValueError, "file exceeds"):
                mod.inspect_zebin(str(path))

    def test_boundary_missing_path_and_all_repository_zebins(self):
        directory = ROOT / "python/cuda_a770/kernels_dg2"
        with self.assertRaises(FileNotFoundError):
            mod.inspect_zebin(directory / "__missing_elf_fixture__.zebin")

        paths = sorted(directory.glob("*.zebin"))
        self.assertGreaterEqual(len(paths), 35)
        cached = {path: data for path, data, _ in self.samples}
        parsed = total_bytes = total_sections = 0
        for path in paths:
            with self.subTest(file=path.name):
                self.assertLess(path.stat().st_size, 2 * 1024 * 1024)
                data = cached[path] if path in cached else path.read_bytes()
                sections = mod.parse_sections(data)
                self.assertGreater(len(sections), 0)
                self.assertEqual(len(sections), struct.unpack_from("<H", data, 60)[0])
                self.assertEqual(sections[0]["name"], "")
                parsed += 1
                total_bytes += len(data)
                total_sections += len(sections)
        print(
            f"DG2 zebins parsed {parsed}/{len(paths)}, failures {len(paths) - parsed}, "
            f"bytes {total_bytes}, sections {total_sections}"
        )
        self.assertEqual(parsed, len(paths))


if __name__ == "__main__":
    unittest.main()
