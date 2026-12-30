"""Production Multi-Material Textured Blender 5.1 Cycles Studio Scene Verification.

Spawns unmodified Blender 5.1 (`blender.exe -b --factory-startup --python-use-system-env`)
with ZERO compute-capability environment variables (no `CUDA_A770_COMPUTE_CAP`,
no `CUDA_A770_PTX_TARGET_SM`), verifying:
  1. Zero-config process auto-profile in `nvcuda.dll` (`blender.exe` -> sm_87 -> pure PTX).
  2. Real CUDA texture object creation (`cuTexObjectCreate`) & GPU 2D RGBA sampling
     (`tex.2d.v4.f32.f32` -> `a770_tex_2d_v4_f32_f32`) on a 64x64 procedural colorful
     RGBA checkerboard + gradient texture wired to Principled BSDF Base Color.
  3. Multi-material studio render (textured cyclorama floor/backdrop, metallic gold sphere,
     transmissive crystal glass Suzanne monkey, warm & cool colored area lights) at
     256x256, 24 samples on BOTH CUDA GPU (`studio_gpu.png`) and Cycles CPU (`studio_cpu.png`).
  4. Quantitative parity & quality gates:
     - EXIT=0
     - cuTexObjectCreate count >= 1 & sampled on GPU
     - mean(|R - B|) > 5.0 (proving colored lighting + colorful texture)
     - 100.0% non-black pixels
     - MAE(GPU, CPU) < 3.0 / 255 (and PSNR >= 32.0 dB)

Usage:
  cuda-a770-python tests\\production_suite\\scen_blender_studio.py [--json <path>] [--bin-dir <dir>]
"""

from __future__ import annotations

import os
import sys

if os.name == "nt":
    try:
        import platform

        if hasattr(platform, "_wmi_query"):
            def _bypass_wmi_query(*_args, **_kwargs):
                raise OSError("WMI bypassed")
            platform._wmi_query = _bypass_wmi_query  # type: ignore[attr-defined]
        platform._wmi = None  # type: ignore[attr-defined]
    except Exception:
        pass

import argparse
import ctypes
import json
import math
import struct
import subprocess
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TESTBED = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed")))
DEFAULT_RELEASE_BIN = DEFAULT_TESTBED / "build" / "bin" / "Release"
DEFAULT_BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe")
DEFAULT_ONEAPI_ROOT = Path(r"C:\Program Files (x86)\Intel\oneAPI")
DEFAULT_OUT_DIR = DEFAULT_TESTBED / "results" / "blender_prod"
DEFAULT_CACHE_DIR = DEFAULT_TESTBED / "cache" / "ptx_blender_studio"
WMI_GUARD_DIR = REPO_ROOT / "tests" / "compat_suite" / "_blender_wmi_guard"


# ============================================================================
# Pure-Python PNG Encoder & Decoder (RGBA / RGB 8-bit, zero external deps)
# ============================================================================

def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def write_rgba_png(path: Path, width: int, height: int, rgba_rowsTopDown: List[bytes]) -> None:
    """Write an 8-bit RGBA PNG file from top-to-bottom row byte buffers."""
    raw = bytearray()
    for row in rgba_rowsTopDown:
        raw.append(0)  # Filter type 0 (None)
        raw.extend(row)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
    comp = zlib.compress(bytes(raw), level=6)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", comp)
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def generate_studio_checker_gradient_png(path: Path, width: int = 64, height: int = 64) -> None:
    """Generate a vibrant 64x64 RGBA procedural checkerboard + smooth color gradient PNG."""
    rows: List[bytes] = []
    tile = 8  # 8x8 pixel tiles -> 8x8 grid on 64x64
    for y in range(height):
        v = y / max(1, height - 1)
        row = bytearray(width * 4)
        ty = y // tile
        for x in range(width):
            u = x / max(1, width - 1)
            tx = x // tile
            parity = (tx + ty) & 1
            if parity == 0:
                # Warm coral-crimson to golden-amber gradient
                r = int(round(235.0 - 35.0 * v + 18.0 * u))
                g = int(round(78.0 + 132.0 * u))
                b = int(round(42.0 + 48.0 * v))
            else:
                # Cool cobalt-cyan to emerald-teal gradient
                r = int(round(36.0 + 52.0 * v))
                g = int(round(138.0 + 92.0 * (1.0 - v)))
                b = int(round(238.0 - 45.0 * u))
            off = x * 4
            row[off + 0] = max(0, min(255, r))
            row[off + 1] = max(0, min(255, g))
            row[off + 2] = max(0, min(255, b))
            row[off + 3] = 255
        rows.append(bytes(row))
    write_rgba_png(path, width, height, rows)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgb(path: Path) -> Tuple[int, int, List[Tuple[int, int, int]]]:
    """Decode an 8-bit RGB or RGBA PNG into (width, height, list_of_(R,G,B)_0_255)."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            raw = rgb.tobytes()
            pixels = [(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, len(raw), 3)]
            return w, h, pixels
    except Exception:
        pass

    blob = path.read_bytes()
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG: {path}")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_parts: List[bytes] = []
    while pos + 8 <= len(blob):
        length = struct.unpack(">I", blob[pos : pos + 4])[0]
        tag = blob[pos + 4 : pos + 8]
        payload = blob[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", payload)
        elif tag == b"IDAT":
            idat_parts.append(payload)
        elif tag == b"IEND":
            break

    if bit_depth != 8 or color_type not in (2, 6):
        raise ValueError(f"Unsupported PNG format bit_depth={bit_depth} color_type={color_type}")
    bpp = 3 if color_type == 2 else 4
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_parts))
    prev = bytearray(stride)
    pixels: List[Tuple[int, int, int]] = []
    off = 0
    for _ in range(height):
        ftype = raw[off]
        off += 1
        cur = bytearray(raw[off : off + stride])
        off += stride
        if ftype == 1:
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + _paeth(left, up, up_left)) & 0xFF
        for x in range(0, stride, bpp):
            pixels.append((cur[x], cur[x + 1], cur[x + 2]))
        prev = cur
    return width, height, pixels


# ============================================================================
# Inner Blender 5.1 Execution Mode (`--inside-blender`)
# ============================================================================

def _run_inside_blender(argv: List[str]) -> int:
    import bpy  # type: ignore
    import bmesh  # type: ignore
    from mathutils import Euler, Vector  # type: ignore

    parser = argparse.ArgumentParser()
    parser.add_argument("--inside-blender", action="store_true")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_png_path = out_dir / "studio_checker_64x64.png"
    gpu_png_path = out_dir / "studio_gpu.png"
    cpu_png_path = out_dir / "studio_cpu.png"

    info: Dict[str, Any] = {
        "blender_version": bpy.app.version_string,
        "compute_cap_env_in_blender": os.environ.get("CUDA_A770_COMPUTE_CAP"),
        "ptx_target_sm_env_in_blender": os.environ.get("CUDA_A770_PTX_TARGET_SM"),
        "nvcuda_loaded_path": None,
        "nvcuda_auto_compute_cap": None,
        "cuda_detected": False,
        "devices": [],
        "tex_create_count_before": 0,
        "tex_create_count_after_gpu": 0,
        "array_create_count_after_gpu": 0,
        "gpu_render_seconds": None,
        "cpu_render_seconds": None,
        "tex_png_path": str(tex_png_path),
        "gpu_png_path": str(gpu_png_path),
        "cpu_png_path": str(cpu_png_path),
        "error": None,
    }

    try:
        # 1. Discover Cycles CUDA device FIRST so Blender's C++ cuew loads nvcuda.dll natively!
        prefs = bpy.context.preferences
        cycles_addon = prefs.addons.get("cycles")
        if cycles_addon is None:
            raise RuntimeError("Cycles addon not available")
        cprefs = cycles_addon.preferences
        cprefs.compute_device_type = "CUDA"
        try:
            cprefs.refresh_devices()
        except Exception:
            pass
        try:
            dev_groups = cprefs.get_devices()
        except TypeError:
            dev_groups = cprefs.get_devices(None)

        flat_devices = []
        if isinstance(dev_groups, tuple):
            for grp in dev_groups:
                if grp:
                    flat_devices.extend(grp)
        elif hasattr(cprefs, "devices"):
            flat_devices = list(cprefs.devices)

        cuda_devices = []
        for d in flat_devices:
            d_info = {
                "name": getattr(d, "name", ""),
                "type": getattr(d, "type", ""),
                "id": getattr(d, "id", ""),
            }
            info["devices"].append(d_info)
            if d_info["type"] == "CUDA":
                cuda_devices.append(d)

        info["cuda_detected"] = len(cuda_devices) > 0

        # 2. Inspect the live nvcuda.dll module loaded in-process by Blender Cycles (winmode=0 honors PATH)
        k32 = ctypes.windll.kernel32
        k32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        k32.GetModuleHandleW.restype = ctypes.c_void_p
        h_existing = k32.GetModuleHandleW("nvcuda.dll")
        nvcuda = ctypes.WinDLL("nvcuda.dll", handle=h_existing) if h_existing else ctypes.WinDLL("nvcuda.dll", winmode=0)

        k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
        k32.GetModuleFileNameW.restype = ctypes.c_uint32
        wbuf = ctypes.create_unicode_buffer(2048)
        if k32.GetModuleFileNameW(ctypes.c_void_p(nvcuda._handle), wbuf, 2047) > 0:
            info["nvcuda_loaded_path"] = wbuf.value

        maj = ctypes.c_int(0)
        min_v = ctypes.c_int(0)
        nvcuda.cuDeviceComputeCapability.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        nvcuda.cuDeviceComputeCapability.restype = ctypes.c_int
        if nvcuda.cuDeviceComputeCapability(ctypes.byref(maj), ctypes.byref(min_v), 0) == 0:
            info["nvcuda_auto_compute_cap"] = [int(maj.value), int(min_v.value)]

        tex_count_fn = getattr(nvcuda, "a770_nvcuda_tex_create_count", None)
        arr_count_fn = getattr(nvcuda, "a770_nvcuda_array_create_count", None)
        if tex_count_fn is not None:
            tex_count_fn.argtypes = []
            tex_count_fn.restype = ctypes.c_uint64
            info["tex_create_count_before"] = int(tex_count_fn())
        if arr_count_fn is not None:
            arr_count_fn.argtypes = []
            arr_count_fn.restype = ctypes.c_uint64

        if not cuda_devices:
            raise RuntimeError("No CUDA devices detected by Cycles in zero-config mode")

        # 3. Build clean Multi-Material Textured Studio Scene
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)

        # 3a. Generate & pack 64x64 RGBA colorful checkerboard + gradient texture
        generate_studio_checker_gradient_png(tex_png_path, 64, 64)
        img = bpy.data.images.load(str(tex_png_path), check_existing=False)
        img.colorspace_settings.name = "sRGB"
        img.pack()

        # Build UV-mapped L-shaped studio floor + curved/angled backdrop mesh
        mesh_bg = bpy.data.meshes.new("StudioCycloramaMesh")
        obj_bg = bpy.data.objects.new("StudioCyclorama", mesh_bg)
        bpy.context.collection.objects.link(obj_bg)
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")

        # Profile along Y-Z from front floor (y=-3.2, z=0) -> bend -> top backdrop (y=2.4, z=3.4)
        profile_yz = [
            (-3.2, 0.0),
            (-1.2, 0.0),
            (0.6, 0.0),
            (1.5, 0.12),
            (1.95, 0.48),
            (2.15, 1.05),
            (2.22, 2.10),
            (2.22, 3.40),
        ]
        xs = [-3.2, -1.6, 0.0, 1.6, 3.2]
        grid_verts = []
        for j, (py, pz) in enumerate(profile_yz):
            row_v = []
            for i, px in enumerate(xs):
                row_v.append(bm.verts.new((px, py, pz)))
            grid_verts.append(row_v)
        bm.verts.ensure_lookup_table()

        u_max = 2.0  # 2x2 UV tiling so 64x64 checkerboard tiles are crisp and prominent
        v_max = 2.0
        nj = len(profile_yz) - 1
        ni = len(xs) - 1
        for j in range(nj):
            for i in range(ni):
                v00 = grid_verts[j][i]
                v10 = grid_verts[j][i + 1]
                v11 = grid_verts[j + 1][i + 1]
                v01 = grid_verts[j + 1][i]
                face = bm.faces.new((v00, v10, v11, v01))
                face.smooth = True
                uvs = [
                    (u_max * (i / ni), v_max * (j / nj)),
                    (u_max * ((i + 1) / ni), v_max * (j / nj)),
                    (u_max * ((i + 1) / ni), v_max * ((j + 1) / nj)),
                    (u_max * (i / ni), v_max * ((j + 1) / nj)),
                ]
                for loop, uv_coord in zip(face.loops, uvs):
                    loop[uv_layer].uv = uv_coord

        bm.to_mesh(mesh_bg)
        bm.free()

        mat_floor = bpy.data.materials.new(name="TexturedBackdropMat")
        mat_floor.use_nodes = True
        nt = mat_floor.node_tree
        nt.nodes.clear()
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")
        n_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n_bsdf.inputs["Roughness"].default_value = 0.52
        if "Specular IOR Level" in n_bsdf.inputs:
            n_bsdf.inputs["Specular IOR Level"].default_value = 0.35
        n_tex = nt.nodes.new("ShaderNodeTexImage")
        n_tex.image = img
        n_tex.interpolation = "Linear"
        n_tex.extension = "REPEAT"
        n_uv = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(n_uv.outputs["UV"], n_tex.inputs["Vector"])
        nt.links.new(n_tex.outputs["Color"], n_bsdf.inputs["Base Color"])
        nt.links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
        obj_bg.data.materials.append(mat_floor)

        # 3b. Metallic Gold Sphere
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=48, ring_count=24, radius=0.68, location=(-0.82, -0.05, 0.68)
        )
        sphere = bpy.context.active_object
        sphere.name = "MetallicGoldSphere"
        bpy.ops.object.shade_smooth()

        mat_gold = bpy.data.materials.new(name="GoldMetalMat")
        mat_gold.use_nodes = True
        g_bsdf = mat_gold.node_tree.nodes.get("Principled BSDF")
        g_bsdf.inputs["Base Color"].default_value = (1.0, 0.766, 0.336, 1.0)
        g_bsdf.inputs["Metallic"].default_value = 1.0
        g_bsdf.inputs["Roughness"].default_value = 0.16
        sphere.data.materials.append(mat_gold)

        # 3c. Transmissive Glass Suzanne Monkey
        bpy.ops.mesh.primitive_monkey_add(size=1.22, location=(0.76, -0.18, 0.76))
        suzanne = bpy.context.active_object
        suzanne.name = "GlassSuzanne"
        suzanne.rotation_euler = Euler((0.16, -0.08, -0.44), "XYZ")
        subsurf = suzanne.modifiers.new(name="Subsurf", type="SUBSURF")
        subsurf.levels = 1
        subsurf.render_levels = 1
        bpy.ops.object.shade_smooth()

        mat_glass = bpy.data.materials.new(name="CrystalGlassMat")
        mat_glass.use_nodes = True
        gl_bsdf = mat_glass.node_tree.nodes.get("Principled BSDF")
        gl_bsdf.inputs["Base Color"].default_value = (0.88, 0.96, 1.0, 1.0)
        gl_bsdf.inputs["Metallic"].default_value = 0.0
        gl_bsdf.inputs["Roughness"].default_value = 0.06
        gl_bsdf.inputs["IOR"].default_value = 1.47
        if "Transmission Weight" in gl_bsdf.inputs:
            gl_bsdf.inputs["Transmission Weight"].default_value = 0.95
        elif "Transmission" in gl_bsdf.inputs:
            gl_bsdf.inputs["Transmission"].default_value = 0.95
        suzanne.data.materials.append(mat_glass)

        # 3d. Colored Warm / Cool Area Lights
        def add_area_light(
            name: str,
            loc: Tuple[float, float, float],
            target: Tuple[float, float, float],
            color: Tuple[float, float, float],
            energy: float,
            size: float,
        ) -> None:
            ldata = bpy.data.lights.new(name=name, type="AREA")
            ldata.color = color
            ldata.energy = energy
            ldata.size = size
            lobj = bpy.data.objects.new(name=name, object_data=ldata)
            bpy.context.collection.objects.link(lobj)
            lobj.location = Vector(loc)
            direction = Vector(target) - Vector(loc)
            lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

        add_area_light(
            "WarmAmberKey",
            loc=(-2.6, -2.5, 3.1),
            target=(-0.15, 0.0, 0.65),
            color=(1.0, 0.66, 0.34),
            energy=165.0,
            size=2.8,
        )
        add_area_light(
            "CoolCyanFill",
            loc=(2.8, -2.1, 2.5),
            target=(0.15, 0.0, 0.65),
            color=(0.30, 0.68, 1.0),
            energy=130.0,
            size=2.8,
        )
        add_area_light(
            "TopStudioSoft",
            loc=(0.0, 0.6, 3.8),
            target=(0.0, 0.1, 0.5),
            color=(1.0, 0.88, 0.76),
            energy=75.0,
            size=3.2,
        )

        # World gentle studio ambient illumination (guarantees 100% non-black even in deep creases)
        world = bpy.context.scene.world
        if world is None:
            world = bpy.data.worlds.new("StudioWorld")
            bpy.context.scene.world = world
        world.use_nodes = True
        bg_node = world.node_tree.nodes.get("Background")
        if bg_node is not None:
            bg_node.inputs["Color"].default_value = (0.09, 0.11, 0.15, 1.0)
            bg_node.inputs["Strength"].default_value = 0.85

        # 3e. Camera framing both hero objects & UV-textured floor/backdrop
        cam_data = bpy.data.cameras.new(name="StudioCamera")
        cam_data.lens = 38.0
        cam_obj = bpy.data.objects.new(name="StudioCamera", object_data=cam_data)
        bpy.context.collection.objects.link(cam_obj)
        cam_loc = Vector((0.0, -3.55, 1.72))
        cam_target = Vector((0.0, 0.12, 0.68))
        cam_obj.location = cam_loc
        cam_obj.rotation_euler = (cam_target - cam_loc).to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.camera = cam_obj

        # 4. Cycles Deterministic Studio Settings (identical across GPU & CPU!)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.render.resolution_x = int(args.resolution)
        scene.render.resolution_y = int(args.resolution)
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "8"

        scene.cycles.samples = int(args.samples)
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.use_denoising = False
        scene.cycles.seed = 42
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 6
        if hasattr(scene.cycles, "caustics_reflective"):
            scene.cycles.caustics_reflective = False
        if hasattr(scene.cycles, "caustics_refractive"):
            scene.cycles.caustics_refractive = False
        if hasattr(scene.cycles, "blur_glossy"):
            scene.cycles.blur_glossy = 0.5
        if hasattr(scene.cycles, "sample_clamp_direct"):
            scene.cycles.sample_clamp_direct = 6.0
        if hasattr(scene.cycles, "sample_clamp_indirect"):
            scene.cycles.sample_clamp_indirect = 3.0

        # 5. Render #1: CUDA GPU (`studio_gpu.png`)
        for d in flat_devices:
            d.use = (getattr(d, "type", "") == "CUDA")
        cprefs.compute_device_type = "CUDA"
        scene.cycles.device = "GPU"
        scene.render.filepath = str(gpu_png_path)

        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        info["gpu_render_seconds"] = round(time.perf_counter() - t0, 3)

        if tex_count_fn is not None:
            info["tex_create_count_after_gpu"] = int(tex_count_fn())
        if arr_count_fn is not None:
            info["array_create_count_after_gpu"] = int(arr_count_fn())

        # 6. Render #2: Cycles CPU reference (`studio_cpu.png`)
        scene.cycles.device = "CPU"
        scene.render.filepath = str(cpu_png_path)

        t1 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        info["cpu_render_seconds"] = round(time.perf_counter() - t1, 3)

    except Exception as exc:
        import traceback

        info["error"] = f"{type(exc).__name__}: {exc}"
        info["traceback"] = traceback.format_exc()

    print("STUDIO_BLENDER_JSON=" + json.dumps(info), flush=True)
    return 0 if not info["error"] else 1


# ============================================================================
# Outer Orchestrator (`cuda-a770-python tests\production_suite\scen_blender_studio.py`)
# ============================================================================

def _resolve_bin_dir(explicit_bin_dir: Optional[str]) -> Path:
    if explicit_bin_dir:
        return Path(explicit_bin_dir).resolve()
    env_bin = os.environ.get("CUDA_A770_BIN_DIR")
    if env_bin and (Path(env_bin) / "nvcuda.dll").is_file():
        return Path(env_bin).resolve()
    if (DEFAULT_RELEASE_BIN / "nvcuda.dll").is_file():
        return DEFAULT_RELEASE_BIN
    installed = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "cuda-a770" / "bin"
    if (installed / "nvcuda.dll").is_file():
        return installed
    return DEFAULT_RELEASE_BIN


def _get_oneapi_bin_dirs(oneapi_root: Path) -> List[str]:
    subdirs = [
        "compiler/latest/bin",
        "umf/latest/bin",
        "tcm/latest/bin",
        "mkl/latest/bin",
        "dnnl/latest/bin",
        "tbb/latest/bin",
        "ocloc/latest/bin",
    ]
    out: List[str] = []
    for rel in subdirs:
        cand = oneapi_root / Path(rel)
        if cand.is_dir():
            out.append(str(cand))
    return out


def compute_image_parity_metrics(gpu_png: Path, cpu_png: Path) -> Dict[str, Any]:
    gw, gh, g_px = decode_png_rgb(gpu_png)
    cw, ch, c_px = decode_png_rgb(cpu_png)
    if (gw, gh) != (cw, ch) or len(g_px) != len(c_px) or not g_px:
        raise ValueError(f"Image size mismatch GPU=({gw}x{gh}) vs CPU=({cw}x{ch})")

    n = len(g_px)
    abs_err_sum = 0.0
    sq_err_sum = 0.0
    max_abs_err = 0
    non_black_gpu = 0
    non_black_cpu = 0
    rb_diff_sum = 0.0
    rg_diff_sum = 0.0
    r_sum = g_sum = b_sum = 0.0

    for (gr, gg, gb), (cr, cg, cb) in zip(g_px, c_px):
        if gr > 0 or gg > 0 or gb > 0:
            non_black_gpu += 1
        if cr > 0 or cg > 0 or cb > 0:
            non_black_cpu += 1
        dr = abs(gr - cr)
        dg = abs(gg - cg)
        db = abs(gb - cb)
        abs_err_sum += (dr + dg + db)
        sq_err_sum += (dr * dr + dg * dg + db * db)
        m = max(dr, dg, db)
        if m > max_abs_err:
            max_abs_err = m
        rb_diff_sum += abs(gr - gb)
        rg_diff_sum += abs(gr - gg)
        r_sum += gr
        g_sum += gg
        b_sum += gb

    total_ch = n * 3.0
    mae_255 = abs_err_sum / total_ch
    mae_norm = mae_255 / 255.0
    mse_255 = sq_err_sum / total_ch
    psnr_db = 99.0 if mse_255 <= 1e-12 else (10.0 * math.log10((255.0 * 255.0) / mse_255))

    # Also measure foreground/floor textured bottom strip (rows 75%..95%) specifically
    floor_start = (gh * 3 // 4) * gw
    floor_end = (gh * 95 // 100) * gw
    floor_slice_g = g_px[floor_start:floor_end]
    floor_slice_c = c_px[floor_start:floor_end]
    floor_mae_255 = 0.0
    floor_std_r = 0.0
    if floor_slice_g:
        fn = len(floor_slice_g)
        floor_mae_255 = sum(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])
            for a, b in zip(floor_slice_g, floor_slice_c)
        ) / (fn * 3.0)
        mean_fr = sum(a[0] for a in floor_slice_g) / fn
        floor_std_r = math.sqrt(sum((a[0] - mean_fr) ** 2 for a in floor_slice_g) / fn)

    return {
        "width": gw,
        "height": gh,
        "num_pixels": n,
        "gpu_png_bytes": gpu_png.stat().st_size,
        "cpu_png_bytes": cpu_png.stat().st_size,
        "non_black_gpu_pct": round(100.0 * non_black_gpu / n, 4),
        "non_black_cpu_pct": round(100.0 * non_black_cpu / n, 4),
        "mean_rgb_gpu": [round(r_sum / n, 3), round(g_sum / n, 3), round(b_sum / n, 3)],
        "mean_abs_r_minus_b": round(rb_diff_sum / n, 4),
        "mean_abs_r_minus_g": round(rg_diff_sum / n, 4),
        "mae_255": round(mae_255, 4),
        "mae_norm": round(mae_norm, 6),
        "mse_255": round(mse_255, 4),
        "max_abs_err_255": int(max_abs_err),
        "psnr_db": round(psnr_db, 3),
        "textured_floor_mae_255": round(floor_mae_255, 4),
        "textured_floor_std_r": round(floor_std_r, 3),
    }


def run_outer(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="Zero-Config Blender 5.1 Multi-Material Textured Studio Verification")
    parser.add_argument("--json", default=str(DEFAULT_OUT_DIR / "blender_studio_report.json"), help="Output JSON report path")
    parser.add_argument("--bin-dir", default="", help="Directory containing cuda-a770 nvcuda.dll & cuda_a770_ptx.dll")
    parser.add_argument("--blender-exe", default=str(DEFAULT_BLENDER_EXE), help="Path to blender.exe")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Directory for rendered studio PNGs")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="PTX binary cache directory")
    parser.add_argument("--resolution", type=int, default=256, help="Render width & height (default: 256)")
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples per pixel (default: 24)")
    parser.add_argument("--timeout", type=float, default=420.0, help="Subprocess timeout in seconds")
    args = parser.parse_args(argv)

    bin_dir = _resolve_bin_dir(args.bin_dir or None)
    blender_exe = Path(args.blender_exe)
    out_dir = Path(args.out_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    json_path = Path(args.json).resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    gpu_png = out_dir / "studio_gpu.png"
    cpu_png = out_dir / "studio_cpu.png"
    for p in (gpu_png, cpu_png):
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass

    if not blender_exe.is_file():
        raise FileNotFoundError(f"Blender executable not found: {blender_exe}")
    if not (bin_dir / "nvcuda.dll").is_file():
        raise FileNotFoundError(f"nvcuda.dll not found in bin_dir: {bin_dir}")

    # Build ZERO-CONFIG child environment: explicitly strip CUDA_A770_COMPUTE_CAP & CUDA_A770_PTX_TARGET_SM!
    env = os.environ.copy()
    env.pop("CUDA_A770_COMPUTE_CAP", None)
    env.pop("CUDA_A770_PTX_TARGET_SM", None)
    env.pop("CUDA_A770_AUTO_ENABLE", None)

    oneapi_root = Path(os.environ.get("ONEAPI_ROOT", str(DEFAULT_ONEAPI_ROOT)))
    prepend_dirs = [str(bin_dir)] + _get_oneapi_bin_dirs(oneapi_root)
    env["PATH"] = ";".join(prepend_dirs) + ";" + env.get("PATH", "")
    env["CUDA_A770_BIN_DIR"] = str(bin_dir)
    env["CUDA_A770_CACHE_DIR"] = str(cache_dir)
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"
    env["PYTHONUTF8"] = "1"

    if WMI_GUARD_DIR.is_dir():
        env["PYTHONPATH"] = str(WMI_GUARD_DIR)
    else:
        env.pop("PYTHONPATH", None)

    cmd = [
        str(blender_exe),
        "-b",
        "--factory-startup",
        "--python-use-system-env",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--inside-blender",
        "--out-dir",
        str(out_dir),
        "--resolution",
        str(args.resolution),
        "--samples",
        str(args.samples),
    ]

    print(f"=== Blender 5.1 Cycles Zero-Config Textured Studio Suite ===")
    print(f"  blender_exe : {blender_exe}")
    print(f"  bin_dir     : {bin_dir}")
    print(f"  out_dir     : {out_dir}")
    print(f"  zero_config : CUDA_A770_COMPUTE_CAP in env = {'CUDA_A770_COMPUTE_CAP' in env}")

    t0 = time.perf_counter()
    timed_out = False
    timeout_err = None
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=args.timeout,
        )
        rc_proc = proc.returncode
        out_s = proc.stdout or ""
        err_s = proc.stderr or ""
    except subprocess.TimeoutExpired as e:
        timed_out = True
        timeout_err = str(e)
        rc_proc = -1
        out_s = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, (bytes, bytearray)) else (e.stdout or "")
        err_s = e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, (bytes, bytearray)) else (e.stderr or "")
    wall_s = round(time.perf_counter() - t0, 3)
    combined = out_s + ("\n" + err_s if err_s else "")
    log_path = out_dir / "blender_console.log"
    try:
        log_path.write_text(combined, encoding="utf-8")
    except OSError:
        pass

    if timed_out:
        checks = {
            "exit_0": False,
            "zero_config_no_env": False,
            "cuda_a770_detected": False,
            "cuTexObjectCreate_invoked": False,
            "rgb_channels_differ": False,
            "non_black_100pct": False,
            "mae_under_3_of_255": False,
            "psnr_ge_32db": False,
            "texture_sampled_on_floor": False,
        }
        report = {
            "scenario": "scen_blender_studio",
            "status": "FAIL",
            "rc": rc_proc,
            "wall_seconds": wall_s,
            "bin_dir": str(bin_dir),
            "out_dir": str(out_dir),
            "zero_config": {
                "CUDA_A770_COMPUTE_CAP_in_env": None,
                "CUDA_A770_PTX_TARGET_SM_in_env": None,
                "auto_profile_compute_cap": None,
                "nvcuda_loaded_path": None,
            },
            "blender": {
                "version": None,
                "devices": [],
                "cuTexObjectCreate_calls": 0,
                "cuArrayCreate_calls": 0,
                "gpu_render_seconds": None,
                "cpu_render_seconds": None,
                "tex_png_path": str(out_dir / "studio_checker_64x64.png"),
                "gpu_png_path": str(gpu_png),
                "cpu_png_path": str(cpu_png),
                "error": f"Blender subprocess timed out after {args.timeout}s ({timeout_err}); console log: {log_path}",
            },
            "metrics": {},
            "checks": checks,
            "blender_log_tail": "\n".join(combined.splitlines()[-60:]),
        }
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  rc=timeout | wall={wall_s:.2f}s | console_log={log_path}")
        for k, ok in checks.items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
        print(f"  [ERROR] {report['blender']['error']}")
        print(f"  report_json : {json_path}")
        print("=== STUDIO_RESULT: FAIL ===")
        return 1

    inner: Dict[str, Any] = {}
    for line in combined.splitlines():
        if line.startswith("STUDIO_BLENDER_JSON="):
            inner = json.loads(line[len("STUDIO_BLENDER_JSON=") :])

    checks: Dict[str, bool] = {}
    metrics: Dict[str, Any] = {}

    checks["exit_0"] = (rc_proc == 0) and bool(inner) and not inner.get("error")
    checks["zero_config_no_env"] = (
        inner.get("compute_cap_env_in_blender") is None
        and inner.get("ptx_target_sm_env_in_blender") is None
        and inner.get("nvcuda_auto_compute_cap") == [8, 7]
    )
    checks["cuda_a770_detected"] = bool(inner.get("cuda_detected"))

    tex_created_delta = int(inner.get("tex_create_count_after_gpu", 0)) - int(inner.get("tex_create_count_before", 0))
    checks["cuTexObjectCreate_invoked"] = tex_created_delta >= 1

    if gpu_png.is_file() and cpu_png.is_file():
        metrics = compute_image_parity_metrics(gpu_png, cpu_png)
        checks["rgb_channels_differ"] = float(metrics["mean_abs_r_minus_b"]) > 5.0
        checks["non_black_100pct"] = float(metrics["non_black_gpu_pct"]) >= 100.0
        checks["mae_under_3_of_255"] = float(metrics["mae_255"]) < 3.0
        checks["psnr_ge_32db"] = float(metrics["psnr_db"]) >= 32.0
        checks["texture_sampled_on_floor"] = (
            float(metrics["textured_floor_std_r"]) > 10.0
            and float(metrics["textured_floor_mae_255"]) < 3.0
        )
    else:
        checks["rgb_channels_differ"] = False
        checks["non_black_100pct"] = False
        checks["mae_under_3_of_255"] = False
        checks["psnr_ge_32db"] = False
        checks["texture_sampled_on_floor"] = False

    all_passed = all(checks.values())

    report = {
        "scenario": "scen_blender_studio",
        "status": "PASS" if all_passed else "FAIL",
        "rc": rc_proc,
        "wall_seconds": wall_s,
        "bin_dir": str(bin_dir),
        "out_dir": str(out_dir),
        "zero_config": {
            "CUDA_A770_COMPUTE_CAP_in_env": inner.get("compute_cap_env_in_blender"),
            "CUDA_A770_PTX_TARGET_SM_in_env": inner.get("ptx_target_sm_env_in_blender"),
            "auto_profile_compute_cap": inner.get("nvcuda_auto_compute_cap"),
            "nvcuda_loaded_path": inner.get("nvcuda_loaded_path"),
        },
        "blender": {
            "version": inner.get("blender_version"),
            "devices": inner.get("devices", []),
            "cuTexObjectCreate_calls": tex_created_delta,
            "cuArrayCreate_calls": inner.get("array_create_count_after_gpu", 0),
            "gpu_render_seconds": inner.get("gpu_render_seconds"),
            "cpu_render_seconds": inner.get("cpu_render_seconds"),
            "tex_png_path": str(out_dir / "studio_checker_64x64.png"),
            "gpu_png_path": str(gpu_png),
            "cpu_png_path": str(cpu_png),
            "error": inner.get("error"),
        },
        "metrics": metrics,
        "checks": checks,
    }

    if not all_passed:
        report["blender_log_tail"] = "\n".join(combined.splitlines()[-60:])

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"  blender_ver : {inner.get('blender_version')} | rc={rc_proc} | wall={wall_s:.2f}s")
    print(f"  auto_cap    : {inner.get('nvcuda_auto_compute_cap')} (loaded: {inner.get('nvcuda_loaded_path')})")
    print(f"  tex_objects : cuTexObjectCreate={tex_created_delta} | cuArrayCreate={inner.get('array_create_count_after_gpu', 0)}")
    print(f"  render_time : GPU={inner.get('gpu_render_seconds')}s | CPU={inner.get('cpu_render_seconds')}s")
    if metrics:
        print(
            f"  quality     : MAE={metrics['mae_255']:.4f}/255 ({metrics['mae_norm']:.6f}) | "
            f"PSNR={metrics['psnr_db']:.2f} dB | mean(|R-B|)={metrics['mean_abs_r_minus_b']:.2f} | "
            f"non_black={metrics['non_black_gpu_pct']:.1f}%"
        )
        print(
            f"  floor_tex   : floor_std_R={metrics['textured_floor_std_r']:.2f} | "
            f"floor_MAE={metrics['textured_floor_mae_255']:.4f}/255"
        )
    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    if not all_passed and inner.get("error"):
        print(f"  [ERROR] {inner.get('error')}")
        if inner.get("traceback"):
            print(inner["traceback"])
    print(f"  report_json : {json_path}")
    print(f"=== STUDIO_RESULT: {'PASS' if all_passed else 'FAIL'} ===")
    return 0 if all_passed else 1


def main() -> int:
    if "--inside-blender" in sys.argv:
        idx = sys.argv.index("--")
        inner_argv = sys.argv[idx + 1 :] if idx >= 0 else [a for a in sys.argv[1:] if a != "--"]
        return _run_inside_blender(inner_argv)
    return run_outer(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
