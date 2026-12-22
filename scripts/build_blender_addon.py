"""Bundle `blender_addon/pdbprint_blender` + `src/core` via official `blender --command extension build`."""

import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER_ADDON_DIR = os.path.join(ROOT_DIR, "blender_addon", "pdbprint_blender")
CORE_DIR = os.path.join(ROOT_DIR, "src", "core")
DIST_DIR = os.path.join(ROOT_DIR, "dist")
VERSION = "0.6.8"

_EXT_LICENSE_TEXT = """GNU GENERAL PUBLIC LICENSE
Version 3, 29 June 2007 (or any later version)

Copyright (C) 2026 Yunjie Shi <shiyunjie@gmail.com>

This Blender extension is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

The shared host-agnostic modules under `core/` remain dual-compatible under the MIT License.
See https://www.gnu.org/licenses/gpl-3.0.txt for the full GPLv3 license text.
"""


def _find_blender_exe():
    env_p = os.environ.get("BLENDER_EXE")
    if env_p and os.path.isfile(env_p):
        return env_p
    for pat in (
        r"C:\Program Files\Blender Foundation\Blender*\blender.exe",
        r"D:\*Blender*\blender.exe",
    ):
        hits = sorted(glob.glob(pat), reverse=True)
        if hits:
            return hits[0]
    return shutil.which("blender")


_OPT_DEP_RE = re.compile(r"^(\s*)(?:import\s+(?:scipy|manifold3d)\b|from\s+(?:scipy|manifold3d)(?:\.[\w.]+)?\s+import\b).*$")


def _copy_clean_tree(src_dir, dst_dir, exclude_files=None, strip_optional_deps=False):
    excluded = set(exclude_files or ())
    for dirpath, dirnames, filenames in os.walk(src_dir):
        dirnames[:] = [d for d in sorted(dirnames) if d not in ("__pycache__", ".git", ".pytest_cache")]
        rel_dir = os.path.relpath(dirpath, src_dir)
        target_dir = dst_dir if rel_dir == "." else os.path.join(dst_dir, rel_dir)
        os.makedirs(target_dir, exist_ok=True)
        for fname in sorted(filenames):
            if fname.endswith((".pyc", ".pyo")) or fname in excluded:
                continue
            src_fp = os.path.join(dirpath, fname)
            dst_fp = os.path.join(target_dir, fname)
            if strip_optional_deps and fname.endswith(".py"):
                with open(src_fp, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                out_lines = [
                    _OPT_DEP_RE.sub(r'\1raise ImportError("Pure-NumPy Blender build")', ln)
                    for ln in lines
                ]
                with open(dst_fp, "w", encoding="utf-8") as f:
                    f.writelines(out_lines)
            else:
                shutil.copy2(src_fp, dst_fp)


def build_blender_zip(version=VERSION):
    if not os.path.isdir(BLENDER_ADDON_DIR):
        raise FileNotFoundError(f"Missing add-on dir: {BLENDER_ADDON_DIR}")
    if not os.path.isdir(CORE_DIR):
        raise FileNotFoundError(f"Missing core dir: {CORE_DIR}")

    os.makedirs(DIST_DIR, exist_ok=True)
    out_zip = os.path.join(DIST_DIR, f"pdbprint_blender-{version}.zip")

    stage = tempfile.mkdtemp(prefix="pdbprint_bl_stage_")
    try:
        _copy_clean_tree(BLENDER_ADDON_DIR, stage)
        _copy_clean_tree(
            CORE_DIR,
            os.path.join(stage, "core"),
            exclude_files={"update_check.py", "voxel_surface.py", "wrl_parser.py"},
            strip_optional_deps=True,
        )
        with open(os.path.join(stage, "LICENSE"), "w", encoding="utf-8") as f:
            f.write(_EXT_LICENSE_TEXT)

        blender_exe = _find_blender_exe()
        if blender_exe:
            cmd = [
                blender_exe,
                "--command",
                "extension",
                "build",
                "--source-dir",
                stage,
                "--output-filepath",
                out_zip,
            ]
            subprocess.run(cmd, check=True)
            vcmd = [blender_exe, "--command", "extension", "validate", out_zip]
            subprocess.run(vcmd, check=True)
        else:
            with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for dp, _, fns in os.walk(stage):
                    for fn in sorted(fns):
                        fp = os.path.join(dp, fn)
                        zf.write(fp, os.path.relpath(fp, stage).replace("\\", "/"))
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        required = {
            "blender_manifest.toml",
            "__init__.py",
            "blender_adapter.py",
            "operators.py",
            "panel.py",
            "LICENSE",
            "core/__init__.py",
            "core/export_3mf.py",
        }
        missing = required - names
        if missing:
            raise RuntimeError(f"ZIP verification failed, missing: {sorted(missing)}")
        if "core/update_check.py" in names:
            raise RuntimeError("Blender package must not include update_check.py")
        for n in sorted(names):
            if n.endswith(".py"):
                src_txt = zf.read(n).decode("utf-8", errors="ignore")
                for forbidden_mod in (
                    "import threading",
                    "import queue",
                    "import urllib",
                    "import scipy",
                    "from scipy",
                    "import manifold3d",
                    "from manifold3d",
                    "open_cloud",
                    "LEGACY_PALETTE_FILE",
                ):
                    if forbidden_mod in src_txt:
                        raise RuntimeError(f"Blender package policy violation ({forbidden_mod}) in {n}")

    size_kb = os.path.getsize(out_zip) / 1024.0
    print(f"[build_blender_addon] Built & validated {out_zip} ({len(names)} files, {size_kb:.1f} KB)")
    return out_zip


if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else VERSION
    build_blender_zip(ver)
