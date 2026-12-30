"""Shared ctypes bindings and isolated cache setup for PTX DLL unit tests."""

import atexit
from contextlib import contextmanager
import ctypes as C
import os
from pathlib import Path
import shutil
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "build"
BUILD_DIR.mkdir(parents=True, exist_ok=True)
DLL = Path(os.environ.get("CUDA_A770_PTX_DLL", str(BUILD_DIR / "bin" / "Release" / "cuda_a770_ptx.dll")))

PROCESS_CACHE_DIR = Path(tempfile.mkdtemp(prefix="ptx_unit_cache_", dir=str(BUILD_DIR)))
os.environ["CUDA_A770_CACHE_DIR"] = str(PROCESS_CACHE_DIR)
os.environ["CUDA_A770_CACHE_SALT"] = f"ptx-unit-{os.getpid()}-{uuid.uuid4().hex}"
os.environ["CUDA_A770_DUMP_KERNELS"] = "0"
atexit.register(shutil.rmtree, str(PROCESS_CACHE_DIR), True)

HEADER = ".version 8.0\n.target sm_86\n.address_size 64\n"
REGS = (
    ".reg .b32 %r<24>;\n"
    ".reg .b64 %rd<16>;\n"
    ".reg .f32 %f<24>;\n"
    ".reg .f64 %d<16>;\n"
    ".reg .b16 %h<16>;\n"
    ".reg .pred %p<16>;\n"
)


def kernel(body, name="probe", params=""):
    return (HEADER + f".visible .entry {name}({params}) {{\n" + REGS + body + "\nret;\n}\n").encode()


@contextmanager
def isolated_cache_dir(label="test"):
    cache_path = Path(tempfile.mkdtemp(prefix=f"ptx_{label}_", dir=str(BUILD_DIR)))
    prev_dir = os.environ.get("CUDA_A770_CACHE_DIR")
    prev_salt = os.environ.get("CUDA_A770_CACHE_SALT")
    os.environ["CUDA_A770_CACHE_DIR"] = str(cache_path)
    os.environ["CUDA_A770_CACHE_SALT"] = f"{label}-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        yield cache_path
    finally:
        if prev_dir is None:
            os.environ.pop("CUDA_A770_CACHE_DIR", None)
        else:
            os.environ["CUDA_A770_CACHE_DIR"] = prev_dir
        if prev_salt is None:
            os.environ.pop("CUDA_A770_CACHE_SALT", None)
        else:
            os.environ["CUDA_A770_CACHE_SALT"] = prev_salt
        shutil.rmtree(cache_path, ignore_errors=True)


class Ptx:
    def __init__(self, path=DLL):
        self.dll = C.CDLL(str(path))
        text, size, ptr = C.c_char_p, C.c_size_t, C.c_void_p
        buffer_args = [C.POINTER(ptr), C.POINTER(size), C.POINTER(C.c_char), size]
        module_args = [C.POINTER(ptr), C.POINTER(C.c_char), size]
        signatures = {
            "a770_ptx_translate_to_ocl": (C.c_int, [text, size, C.c_int, *buffer_args]),
            "a770_ptx_slice_single_entry": (C.c_int, [text, size, text, *buffer_args]),
            "a770_fatbin_extract_ptx": (C.c_int, [text, size, *buffer_args[:2], C.POINTER(C.c_int), *buffer_args[2:]]),
            "a770_ptx_compile_single_entry": (C.c_int, [text, size, text, text, text, *module_args]),
            "a770_ptx_compile_image": (C.c_int, [text, size, text, C.c_int, text, *module_args]),
            "a770_ptx_count_entries": (C.c_uint32, [text, size]),
            "a770_ptx_free_buffer": (None, [ptr]),
            "a770_compiled_destroy": (None, [ptr]),
            "a770_compiled_kernel_count": (C.c_uint32, [ptr]),
            "a770_compiled_was_cache_hit": (C.c_int, [ptr]),
            "a770_compiled_get_binary": (C.c_int, [ptr, C.POINTER(ptr), C.POINTER(size), C.POINTER(C.c_int)]),
            "a770_compiled_get_ocl_source": (C.c_char_p, [ptr]),
        }
        for name, (returns, args) in signatures.items():
            export = getattr(self.dll, name)
            export.restype, export.argtypes = returns, args

    def _buffer(self, fn, args, extra=()):
        out, size, err = C.c_void_p(1), C.c_size_t(999), C.create_string_buffer(8192)
        rc = fn(*args, C.byref(out), C.byref(size), *extra, err, len(err))
        if rc:
            if out.value or size.value:
                raise AssertionError(f"rc={rc}, output pointer/length were not cleared")
            return rc, b"", err.value.decode(errors="replace")
        if out.value in (None, 1) or size.value == 0:
            raise AssertionError("successful entry point returned no non-empty buffer")
        try:
            return rc, C.string_at(out.value, size.value), err.value.decode(errors="replace")
        finally:
            self.dll.a770_ptx_free_buffer(out)

    def translate(self, ptx, fp64_mode=0):
        return self._buffer(self.dll.a770_ptx_translate_to_ocl, (ptx, len(ptx or b""), fp64_mode))

    def slice(self, ptx, entry):
        return self._buffer(self.dll.a770_ptx_slice_single_entry, (ptx, len(ptx), entry))

    def extract(self, image):
        sass_only = C.c_int(-1)
        rc, data, err = self._buffer(
            self.dll.a770_fatbin_extract_ptx, (image, len(image)), (C.byref(sass_only),)
        )
        return rc, data, sass_only.value, err

    def count_entries(self, ptx):
        return self.dll.a770_ptx_count_entries(ptx, len(ptx))

    def compile(self, ptx, entry=None, device=b"dg2", is_opencl_source=0, extra_options=None):
        mod, err = C.c_void_p(1), C.create_string_buffer(8192)
        if entry is None:
            rc = self.dll.a770_ptx_compile_image(
                ptx, len(ptx or b""), device, is_opencl_source, extra_options,
                C.byref(mod), err, len(err)
            )
        else:
            rc = self.dll.a770_ptx_compile_single_entry(
                ptx, len(ptx), entry, device, extra_options,
                C.byref(mod), err, len(err)
            )
        message = err.value.decode(errors="replace")
        if rc:
            if mod.value:
                raise AssertionError(f"rc={rc}, output module was not cleared")
            return rc, 0, 0, False, message, ""
        if mod.value in (None, 1):
            raise AssertionError("successful compile returned no module handle")
        try:
            binary, size, is_spirv = C.c_void_p(), C.c_size_t(), C.c_int(-1)
            if self.dll.a770_compiled_get_binary(mod, C.byref(binary), C.byref(size), C.byref(is_spirv)):
                raise AssertionError("successful compile failed binary query")
            if not binary.value or size.value == 0:
                raise AssertionError("successful compile returned empty native binary")
            src = self.dll.a770_compiled_get_ocl_source(mod) or b""
            return (
                0,
                self.dll.a770_compiled_kernel_count(mod),
                size.value,
                bool(self.dll.a770_compiled_was_cache_hit(mod)),
                message,
                src.decode(errors="replace"),
            )
        finally:
            self.dll.a770_compiled_destroy(mod)
