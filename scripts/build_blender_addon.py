"""Bundle `blender_addon/pdbprint_blender` + `src/core` into a Blender Add-on / Extension ZIP."""

import os
import sys
import zipfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER_ADDON_DIR = os.path.join(ROOT_DIR, "blender_addon", "pdbprint_blender")
CORE_DIR = os.path.join(ROOT_DIR, "src", "core")
DIST_DIR = os.path.join(ROOT_DIR, "dist")
VERSION = "0.6.0"


def _add_tree_to_zip(zf, src_dir, arc_prefix):
    added = 0
    for dirpath, dirnames, filenames in os.walk(src_dir):
        dirnames[:] = [d for d in sorted(dirnames) if d not in ("__pycache__", ".git", ".pytest_cache")]
        for fname in sorted(filenames):
            if fname.endswith((".pyc", ".pyo")):
                continue
            full_path = os.path.join(dirpath, fname)
            rel_path = os.path.relpath(full_path, src_dir).replace("\\", "/")
            arcname = f"{arc_prefix}/{rel_path}"
            zf.write(full_path, arcname)
            added += 1
    return added


def build_blender_zip(version=VERSION):
    if not os.path.isdir(BLENDER_ADDON_DIR):
        raise FileNotFoundError(f"Missing add-on dir: {BLENDER_ADDON_DIR}")
    if not os.path.isdir(CORE_DIR):
        raise FileNotFoundError(f"Missing core dir: {CORE_DIR}")

    os.makedirs(DIST_DIR, exist_ok=True)
    out_zip = os.path.join(DIST_DIR, f"Blender-PDBPrint-v{version}.zip")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        n_addon = _add_tree_to_zip(zf, BLENDER_ADDON_DIR, "pdbprint_blender")
        n_core = _add_tree_to_zip(zf, CORE_DIR, "pdbprint_blender/core")

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        required = {
            "pdbprint_blender/__init__.py",
            "pdbprint_blender/blender_manifest.toml",
            "pdbprint_blender/blender_adapter.py",
            "pdbprint_blender/operators.py",
            "pdbprint_blender/panel.py",
            "pdbprint_blender/core/__init__.py",
            "pdbprint_blender/core/export_3mf.py",
        }
        missing = required - names
        if missing:
            raise RuntimeError(f"ZIP verification failed, missing: {sorted(missing)}")

    size_kb = os.path.getsize(out_zip) / 1024.0
    print(f"[build_blender_addon] Built {out_zip} ({n_addon + n_core} files, {size_kb:.1f} KB)")
    return out_zip


if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else VERSION
    build_blender_zip(ver)
