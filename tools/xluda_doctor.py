"""Read-only Windows CUDA preflight. No target code is loaded or executed.

CLI exit codes: 0 for a completed diagnosis (including a blocked verdict),
2 for invalid arguments, paths or report I/O errors. Only the requested JSON
output is written. The scanner never resolves imports against the host.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile


_MAX_FILE = 1073741824
_MAX_TOTAL = 2147483648
_CHUNK = 8388608
_EXTENSIONS = {".exe", ".dll", ".pyd", ".ptx"}
_ENGINE_SUFFIXES = {".engine", ".plan"}
_ATEN_MODULES = {"torch_cuda.dll", "libtorch_cuda.dll"}
_XLUDA_MODULES = {"cuda_a770_core.dll", "cuda_a770_ptx.dll"}


def parse_pe_imports(data: bytes) -> dict:
    """Return normal PE imports, merging duplicate DLLs case-insensitively.

    Names retain symbol case. Ordinals are counted separately. Unsupported
    layouts, malformed tables and truncated structures raise ValueError.
    """
    imports, _ = _parse_pe(data, len(data))
    return imports


def _parse_pe(data: bytes | mmap.mmap, file_size: int) -> tuple[dict, bool]:
    # The scan may expose only a budgeted prefix. Check declared section
    # extents against the actual file, every dereference against the prefix.
    def unpack(fmt, pos):
        if pos < 0 or pos + struct.calcsize(fmt) > len(data):
            raise ValueError("Truncated PE structure")
        return struct.unpack_from(fmt, data, pos)

    if data[:2] != b"MZ":
        raise ValueError("Missing DOS signature")
    pe, = unpack("<I", 0x3C)
    if pe < 64 or data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("Invalid PE signature or offset")
    machine, count, opt_size = unpack("<HH12xH2x", pe + 4)
    opt = pe + 24
    magic, = unpack("<H", opt)
    is_64 = magic == 0x20B
    if not ((magic == 0x10B and machine == 0x14C)
            or (is_64 and machine in (0x8664, 0xAA64, 0x200))):
        raise ValueError("Unsupported PE machine or magic")
    directories = 112 if is_64 else 96
    table = opt + opt_size
    if not 1 <= count <= 96 or opt_size < directories or table + count * 40 > len(data):
        raise ValueError("Invalid PE header size")
    num_dirs, = unpack("<I", opt + directories - 4)
    if directories + num_dirs * 8 > opt_size:
        raise ValueError("Truncated PE data directories")

    def directory(index):
        if index >= num_dirs:
            return 0, 0
        return unpack("<II", opt + directories + index * 8)

    sections = []
    for i in range(count):
        base, size, raw = unpack("<III", table + i * 40 + 12)
        if size:
            if raw < table + count * 40 or raw + size > file_size or base + size > 1 << 32:
                raise ValueError("Invalid PE section bounds")
            sections.append((base, base + size, raw))

    def span(rva, width):
        # Never walk past the end of a file-backed section into unrelated data.
        for base, end, raw in sections:
            if base <= rva and rva + width <= end:
                pos = raw + rva - base
                limit = min(len(data), raw + end - base)
                if pos + width <= limit:
                    return pos, limit
        raise ValueError("Invalid or truncated PE import RVA")

    name_bytes = 0

    def name(rva, hint=0):
        nonlocal name_bytes
        start, end = span(rva, hint + 1)
        start += hint
        # MSVC template names in torch_python.dll can exceed 3 KiB. Bound
        # aggregate decoding too, including repeated references to long names.
        limit = 8192 if hint else 260
        stop = data.find(b"\0", start, min(end, start + limit + 1))
        if stop <= start:
            raise ValueError("Invalid or unterminated PE import name")
        name_bytes += stop - start
        if name_bytes > 16 * 1024 * 1024:
            raise ValueError("Excessive PE import name bytes")
        value = data[start:stop]
        if not value.isascii():
            raise ValueError("Invalid PE import characters")
        text = value.decode("ascii")
        if not text.isprintable():
            raise ValueError("Invalid PE import characters")
        return text

    by_dll = {}
    thunk_counts = {}
    ordinal_count = 0
    total_thunks = 0
    width, fmt = (8, "<Q") if is_64 else (4, "<I")
    ordinal_bit = 1 << (width * 8 - 1)
    imports, size = directory(1)
    if imports or size:
        if not imports or size < 20:
            raise ValueError("Invalid PE import directory")
        start, _ = span(imports, size)
        for i in range(min(size // 20, 4097)):
            descriptor = unpack("<5I", start + 20 * i)
            if not any(descriptor):
                break
            lookup, _, _, dll_rva, iat = descriptor
            if i == 4096 or not dll_rva or not iat:
                raise ValueError("Invalid or excessive PE import descriptors")
            dll = name(dll_rva).lower()
            symbols = by_dll.setdefault(dll, set())
            thunks, end = span(lookup or iat, width)
            for j in range(20001):
                pos = thunks + j * width
                if pos + width > end:
                    raise ValueError("Truncated PE thunk table")
                value, = unpack(fmt, pos)
                if not value:
                    span(iat, (j + 1) * width)
                    break
                total_thunks += 1
                thunk_counts[dll] = thunk_counts.get(dll, 0) + 1
                if thunk_counts[dll] > 20000 or total_thunks > 65536:
                    raise ValueError("Excessive PE imports")
                if value & ordinal_bit:
                    ordinal_count += 1
                else:
                    symbols.add(name(value, hint=2))
        else:
            raise ValueError("Unterminated PE import directory")
    return {
        "machine": machine,
        "is_64bit": is_64,
        "dlls": sorted(by_dll),
        "imports_by_dll": {key: sorted(by_dll[key]) for key in sorted(by_dll)},
        "ordinal_imports_count": ordinal_count,
    }, any(directory(13))


# Only fixed labels can leave this byte scanner. A fatbin or an ELF alone
# does not tell us whether the code needed at runtime has a PTX variant.
_MARKERS = {
    "visible_entry": b".visible .entry",
    "entry": b".entry",
    "version": b".version ",
    "target_sm": b".target sm_",
    "fatbin": b"\x50\xed\x55\xba",
    "fatbin_wrapper": b"\xb1\x43\x62\x46",
    "elf": b"\x7fELF",
    "UPX0": b"UPX0",
    "UPX1": b"UPX1",
    "mma.sync": b"mma.sync",
    "wgmma": b"wgmma",
    "tcgen05": b"tcgen05",
    "ATen": b"ATen",
    "torch_cuda": b"torch_cuda",
}
_ARCHES = (b"61", b"80", b"86", b"87", b"89", b"90", b"100")
# Search once per literal prefix instead of 14 passes over each large block.
_ARCH_PATTERNS = tuple(re.compile(prefix + b"(?:" + b"|".join(_ARCHES) + b")")
                       for prefix in (b"sm_", b"compute_"))
_OVERLAP = max(max(map(len, _MARKERS.values())), len(b"compute_100")) - 1


def _scan_markers(stream, limit, chunk_size):
    missing = dict(_MARKERS)
    arch_hits = set()
    tail = b""
    consumed = 0
    while consumed < limit:
        chunk = stream.read(min(chunk_size, limit - consumed, _CHUNK))
        if not chunk:
            raise OSError("Unexpected end of file")
        consumed += len(chunk)
        block = tail + chunk
        missing = {k: v for k, v in missing.items() if v not in block}
        for pattern in _ARCH_PATTERNS:
            arch_hits.update(match[0] for match in pattern.finditer(block))
        tail = block[-_OVERLAP:]
    return (_MARKERS.keys() - missing.keys()) | {arch.decode("ascii") for arch in arch_hits}


_COVERED = re.compile(
    r"(?:nvcuda|cudart|cublaslt|cublas|cudnn|cufftw?|curand|cusparse|cusolver|"
    r"nvrtc|nvjitlink|nvml)\d*(?:[_.-]\d+)*\.dll"
)
_INTEROP = ("cuGraphics", "cudaGraphics", "cuGL", "cudaGL", "cuD3D", "cudaD3D",
            "cuImportExternal", "cudaImportExternal", "cuVDPAU")


def _classify_imports(pe, covered, blockers, tensorrt, flags):
    if pe["machine"] != 0x8664:
        flags.add("non_x64_pe")
    for dll, symbols in pe["imports_by_dll"].items():
        base = dll.replace("\\", "/").rsplit("/", 1)[-1]
        stem = re.sub(r"^(?:api|ext)-ms-(?:win-)?", "", base)
        if _COVERED.fullmatch(stem):
            covered.add(base)
            if any(symbol.startswith(_INTEROP) for symbol in symbols):
                flags.add("cuda_interop_or_video_risk")
        elif stem.startswith(("optix", "nvoptix")):
            blockers.add(base)
            flags.add("optix_required_or_linked")
        elif stem.startswith("nccl"):
            blockers.add(base)
            flags.add("nccl_linked")
        elif stem.startswith(("nvcuvid", "nvencodeapi", "nvdec", "nvenc64")):
            blockers.add(base)
            flags.add("cuda_interop_or_video_risk")
        elif stem.startswith("nvinfer"):
            tensorrt.add(base)
            flags.add("tensorrt_engine_risk")


def _candidates(target, errors):
    if target.is_file():
        yield target, target.name
        return

    def walk_error(_):
        errors.append({"file": "(directory)", "error": "Directory unavailable"})

    for root, folders, files in os.walk(target, onerror=walk_error):
        parent = Path(root)
        folders[:] = sorted(d for d in folders if not (parent / d).is_symlink()
                            and not (parent / d).is_junction())
        # Large sibling math libraries can otherwise use up the budget before
        # the actual ATen payload is reached. Keep tie-breaking deterministic.
        for filename in sorted(files, key=lambda s: (s.lower() not in _ATEN_MODULES, s)):
            path = parent / filename
            yield path, path.relative_to(target).as_posix()


def inspect_directory(target: str | os.PathLike, *, max_bytes_per_file: int = _MAX_FILE,
                      max_total_bytes: int = _MAX_TOTAL, max_files: int = 4096,
                      chunk_size: int = _CHUNK) -> dict:
    """Scan regular .exe/.dll/.pyd/.ptx files in deterministic order, without loading them.

    Default per-file budget is 1 GiB so official large CUDA modules such as
    ggml-cuda.dll (~765 MiB) are scanned whole by default. Files ending in
    .engine or .plan are recorded by filename only (never opened or read).

    Budgets count distinct prefix bytes and eligible files. PE metadata reads
    use the same bounded prefix as the marker scan. No delay-load resolution,
    decompression or symbol availability check is performed.

    A visible entry or a version plus entry/target in one file suggests PTX.
    XLUDA's own translator strings are reported separately. Prioritize
    torch_cuda.dll and libtorch_cuda.dll within each directory. Missing PTX
    markers in either payload trigger the first warning even on a truncated
    scan, regardless of PTX in other DLLs. If neither payload is present,
    use references to torch_cuda or ATen with a fatbin as weaker hints.
    Neither a marker nor its absence proves kernel-level coverage.
    """
    limits = (max_bytes_per_file, max_total_bytes, max_files, chunk_size)
    if any(type(n) is not int or n < 0 for n in limits) or not chunk_size:
        raise ValueError("Invalid scan limits")
    root = Path(target)
    if root.is_symlink() or root.is_junction() or not (root.is_file() or root.is_dir()):
        raise ValueError("Expected a regular file or directory")

    flags, covered, blockers, tensorrt = set(), set(), set(), set()
    pe_files, ptx_files, evidence, no_evidence = [], [], [], []
    pe_errors, scan_errors, aten_suspects = [], [], []
    aten_modules, aten_hints, xluda_modules, truncated = [], [], [], []
    tensorrt_engine_files = []
    markers_by_file = {}
    ignored = scanned = attempted = ordinals = 0
    exhausted = False
    for path, relative in _candidates(root, scan_errors):
        suffix = path.suffix.lower()
        if suffix in _ENGINE_SUFFIXES:
            tensorrt_engine_files.append(relative)
            flags.add("tensorrt_engine_file_hint")
        if suffix not in _EXTENSIONS:
            ignored += 1
            continue
        if attempted >= max_files or scanned >= max_total_bytes:
            exhausted = True
            break
        attempted += 1
        is_pe = suffix != ".ptx"
        basename = path.name.lower()
        imports_torch = False
        pe = None
        try:
            mode = path.lstat().st_mode
            if not stat.S_ISREG(mode):
                scan_errors.append({"file": relative, "error": "Skipped link or special file"})
                continue
            with path.open("rb", buffering=0) as stream:
                size = os.fstat(stream.fileno()).st_size
                limit = min(size, max_bytes_per_file, max_total_bytes - scanned)
                if limit < size:
                    exhausted = True
                    truncated.append({"file": relative, "size_bytes": size, "scanned_bytes": limit})
                if is_pe:
                    try:
                        if not limit:
                            raise ValueError("Empty PE scan window")
                        with mmap.mmap(stream.fileno(), limit, access=mmap.ACCESS_READ) as view:
                            pe, delayed = _parse_pe(view, size)
                    except ValueError as exc:
                        pe_errors.append({"file": relative, "error": str(exc)})
                    else:
                        pe_files.append(relative)
                        ordinals += pe["ordinal_imports_count"]
                        _classify_imports(pe, covered, blockers, tensorrt, flags)
                        imports_torch = any("torch_cuda" in dll for dll in pe["dlls"])
                        if delayed:
                            flags.add("delay_load_not_resolved")
                else:
                    ptx_files.append(relative)
                try:
                    hits = _scan_markers(stream, limit, chunk_size)
                finally:
                    scanned += stream.tell()
        except OSError:
            scan_errors.append({"file": relative, "error": "File unavailable during scan"})
            continue

        if hits:
            markers_by_file[relative] = sorted(hits)
        if basename in _XLUDA_MODULES:
            # The translator contains PTX examples, opcode names and magic
            # numbers. Keep the raw hints for audit, outside workload evidence.
            xluda_modules.append(relative)
            continue
        if is_pe and {"UPX0", "UPX1"} <= hits:
            flags.add("possible_packed_pe")
        has_ptx = "visible_entry" in hits or (
            "version" in hits and bool(hits & {"entry", "target_sm"}))
        if has_ptx:
            evidence.append(relative)
        elif pe is not None:
            no_evidence.append(relative)
        if basename in _ATEN_MODULES:
            aten_modules.append(relative)
            flags.add("aten_signature")
            if not has_ptx:
                aten_suspects.append(relative)
        elif is_pe and (imports_torch or "torch_cuda" in hits or
                        ("ATen" in hits and hits & {"fatbin", "fatbin_wrapper"})):
            flags.add("aten_signature")
            if not has_ptx:
                aten_hints.append(relative)
        if "mma.sync" in hits:
            flags.add("mma_software_emulation_perf_note")
        for opcode in ("wgmma", "tcgen05"):
            if opcode in hits:
                flags.add(opcode + "_unsupported_risk")

    if not aten_modules:
        aten_suspects = aten_hints
    if aten_suspects:
        flags.add("sass_only_aten_risk")
    if exhausted:
        flags.add("budget_exhausted")
    if pe_errors:
        flags.add("pe_parse_errors")
    if scan_errors:
        flags.add("scan_errors")
    if not evidence:
        flags.add("no_ptx_evidence")
    result = {
        "target": str(root),
        "estimate_kind": "heuristic_static_scan",
        "files_scanned_pe": pe_files,
        "files_scanned_ptx": ptx_files,
        "ordinal_imports_count": ordinals,
        "pe_errors": pe_errors,
        "scan_errors": scan_errors,
        "ignored_files_count": ignored,
        "covered_cuda_dlls": sorted(covered),
        "blocker_dlls": sorted(blockers),
        "tensorrt_dlls": sorted(tensorrt),
        "tensorrt_engine_files": tensorrt_engine_files,
        "ptx_evidence_files": evidence,
        "no_ptx_evidence_pe_files": no_evidence,
        "sass_only_aten_suspected": bool(aten_suspects),
        "aten_suspect_files": aten_suspects,
        "aten_module_files": aten_modules,
        "xluda_runtime_files": xluda_modules,
        "truncated_files": truncated,
        "markers_by_file": markers_by_file,
        "flags": sorted(flags, key=lambda f: (f != "sass_only_aten_risk", f)),
        "scanned_bytes": scanned,
        "budget_exhausted": exhausted,
    }
    return _diagnose(result)


def _diagnose(result):
    flags = set(result["flags"])
    # Directory-wide co-occurrence is weak evidence, never a kernel-level proof.
    verdict = "partial_or_risky"
    if result["blocker_dlls"] and not result["budget_exhausted"]:
        verdict = "unlikely_blocked"
    elif (result["covered_cuda_dlls"] and result["ptx_evidence_files"]
          and not flags - {"mma_software_emulation_perf_note"}):
        verdict = "likely_works"

    advice = []
    if result["sass_only_aten_suspected"]:
        advice.append("ATen SASS-only risk. Use torch+xpu with Layer B for PyTorch. "
                      "Layer A cannot translate SASS-only kernels in Windows torch 2.5.1+cu124. "
                      "Missing PTX markers alone cannot confirm SASS-only code.")
    elif "aten_signature" in flags:
        advice.append("Check ATen kernel coverage individually. For PyTorch prefer torch+xpu "
                      "with Layer B even if some PTX is visible.")
    if result["budget_exhausted"]:
        advice.append("Incomplete scan. Increase byte budgets or scan individual files before deciding.")
    if result["pe_errors"] or result["scan_errors"]:
        advice.append("Check the listed files and rescan a complete, unpacked distribution.")
    if "optix_required_or_linked" in flags:
        advice.append("Disable OptiX tracing and denoising. Try Cycles CUDA or CPU instead.")
    if "nccl_linked" in flags:
        advice.append("Choose a single-GPU build without NCCL collectives.")
    if "cuda_interop_or_video_risk" in flags:
        advice.append("Avoid CUDA graphics interop and NVENC/NVDEC. Try CPU copies or Intel QSV.")
    if "tensorrt_engine_risk" in flags:
        advice.append("Check for TensorRT engine dependencies. Prefer an ONNX model with ORT CUDA EP.")
    if "tensorrt_engine_file_hint" in flags:
        advice.append("TensorRT .engine/.plan files detected by name. Serialized engines are GPU-specific "
                      "machine code and are not portable through XLUDA. Use an ONNX export with ORT CUDA EP "
                      "or a PTX-bearing source build.")
    if "non_x64_pe" in flags:
        advice.append("Use the Windows x64 build and matching x64 dependencies.")
    if "delay_load_not_resolved" in flags:
        advice.append("Check delay-loaded dependencies in the vendor documentation.")
    if "possible_packed_pe" in flags:
        advice.append("Possible UPX packing. Rescan an unpacked build supplied by the vendor.")
    if flags & {"wgmma_unsupported_risk", "tcgen05_unsupported_risk"}:
        advice.append("Check for unsupported wgmma/tcgen05 instructions. Seek an older PTX target.")
    if "mma_software_emulation_perf_note" in flags:
        advice.append("Supported mma.sync shapes use software emulation. Measure actual throughput.")
    if "no_ptx_evidence" in flags:
        advice.append("No PTX markers found in scanned bytes. Compressed or JIT-generated PTX "
                      "may be invisible. Check for a PTX-enabled build or library-only path.")
    else:
        advice.append("Check PTX coverage for each kernel. Allow time for cold JIT on first run.")
    if not result["covered_cuda_dlls"]:
        advice.append("No covered CUDA DLL imports detected. Check dynamically loaded dependencies.")
    result.update(verdict=verdict, recommendations=advice,
                  confidence="moderate" if verdict == "likely_works" else "low")
    return result


def _sample(names):
    # Bound and sanitize untrusted paths and import names for Markdown and terminals.
    shown = []
    for name in names[:8]:
        if len(name) > 100:
            name = name[:45] + "..." + name[-52:]
        shown.append(re.sub(r"[^\w.:/+ -]", "?", name.replace("\\", "/")))
    if len(names) > len(shown):
        shown.append("...")
    return ", ".join(shown) or "none"


def render_markdown_report(result: dict) -> str:
    """Render a bounded summary. Full file lists and fixed markers are in JSON."""
    r = result
    errors = r["pe_errors"] + r["scan_errors"]
    runtime = set(r["xluda_runtime_files"])
    markers = sorted({m for name, items in r["markers_by_file"].items()
                      if name not in runtime for m in items})
    lines = [
        "# XLUDA doctor",
        "",
        f"**{r['verdict']}** ({r['estimate_kind']}, {r['confidence']} confidence)",
        "",
        "> Static heuristic preflight only. No guarantee of execution. Success depends on "
        "PTX availability and runtime subsystem coverage. No target was executed.",
        "",
        "## Coverage",
        "",
        f"- **Target**  {_sample([r['target']])}",
        f"- **Scanned bytes**  {r['scanned_bytes']:,}",
        f"- **Budget exhausted (truncated)**  {r['budget_exhausted']}",
        f"- **Partial file reads**  {_sample([e['file'] for e in r['truncated_files']])}",
        f"- **Parsed PE files**  {len(r['files_scanned_pe'])}, PTX files  {len(r['files_scanned_ptx'])}, "
        f"ignored  {r['ignored_files_count']}",
        f"- **Errors**  {len(errors)} ({_sample([e['file'] for e in errors])})",
        f"- **Unresolved ordinal imports**  {r['ordinal_imports_count']}",
        "",
        "## Import and marker evidence",
        "",
        f"- **Covered DLL families**  {_sample(r['covered_cuda_dlls'])}",
        f"- **Blockers if required**  {_sample(r['blocker_dlls'])}",
        f"- **TensorRT imports**  {_sample(r['tensorrt_dlls'])}",
        f"- **TensorRT engine files (by name only)**  {_sample(r['tensorrt_engine_files'])}",
        f"- **XLUDA runtime files excluded from marker evidence**  {_sample(r['xluda_runtime_files'])}",
        f"- **PTX evidence**  {_sample(r['ptx_evidence_files'])}",
        f"- **PE files without visible PTX evidence**  {_sample(r['no_ptx_evidence_pe_files'])}",
        f"- **Suspected ATen SASS risk**  {_sample(r['aten_suspect_files'])}",
        f"- **Marker hints**  {', '.join(markers) or 'none'}",
        f"- **Flags**  {', '.join(r['flags']) or 'none'}",
        "",
        "DLL names do not verify exports or behavior. Optional plugins may be unused. "
        "Packed code, delay loads and dynamic imports may be missed. "
        "PTX in one file does not establish coverage for other files.",
        "",
        "## Recommendations",
        "",
        *("- " + note for note in r["recommendations"]),
    ]
    return "\n".join(lines) + "\n"


def _write_json(destination, result):
    if destination.suffix.lower() in _EXTENSIONS or destination == Path(result["target"]):
        raise ValueError("Choose a separate JSON output path")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         suffix=".tmp", delete=False) as output:
            tmp = Path(output.name)
            json.dump(result, output, indent=2)
            output.write("\n")
        os.replace(tmp, destination)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", type=Path, metavar="OUT")
    parser.add_argument("--max-bytes-per-file", type=int, default=_MAX_FILE)
    parser.add_argument("--max-total-bytes", type=int, default=_MAX_TOTAL)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        result = inspect_directory(args.path, max_bytes_per_file=args.max_bytes_per_file,
                                   max_total_bytes=args.max_total_bytes)
        if args.json:
            _write_json(args.json, result)
        print(render_markdown_report(result), end="")
    except (ValueError, OSError) as exc:
        print(f"xluda-doctor: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
