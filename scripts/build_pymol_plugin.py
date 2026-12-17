"""Bundle `pymol_plugin/pdbprint_pymol` + `src/core` into a self-contained PyMOL Plugin ZIP."""

import os
import sys
import zipfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYMOL_PLUGIN_DIR = os.path.join(ROOT_DIR, "pymol_plugin", "pdbprint_pymol")
CORE_DIR = os.path.join(ROOT_DIR, "src", "core")
DIST_DIR = os.path.join(ROOT_DIR, "dist")
VERSION = "0.6.3"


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


def build_pymol_zip(version=VERSION):
    if not os.path.isdir(PYMOL_PLUGIN_DIR):
        raise FileNotFoundError(f"Missing plugin dir: {PYMOL_PLUGIN_DIR}")
    if not os.path.isdir(CORE_DIR):
        raise FileNotFoundError(f"Missing core dir: {CORE_DIR}")

    os.makedirs(DIST_DIR, exist_ok=True)
    out_zip = os.path.join(DIST_DIR, f"PyMOL-PDBPrint-v{version}.zip")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        n_plugin = _add_tree_to_zip(zf, PYMOL_PLUGIN_DIR, "pdbprint_pymol")
        n_core = _add_tree_to_zip(zf, CORE_DIR, "pdbprint_pymol/core")

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        required = {
            "pdbprint_pymol/__init__.py",
            "pdbprint_pymol/pymol_adapter.py",
            "pdbprint_pymol/pymol_tool.py",
            "pdbprint_pymol/core/__init__.py",
            "pdbprint_pymol/core/export_3mf.py",
            "pdbprint_pymol/core/voxel_surface.py",
            "pdbprint_pymol/core/wrl_parser.py",
        }
        missing = required - names
        if missing:
            raise RuntimeError(f"ZIP verification failed, missing: {sorted(missing)}")

    size_kb = os.path.getsize(out_zip) / 1024.0
    print(f"[build_pymol_plugin] Built {out_zip} ({n_plugin + n_core} files, {size_kb:.1f} KB)")
    return out_zip


if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else VERSION
    build_pymol_zip(ver)
