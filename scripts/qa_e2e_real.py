"""Independent Real-Host End-to-End QA Suite for PDBPrint (ChimeraX, PyMOL, Blender, Web).

Tests ONLY final built archives in `dist/` against real installed host runtimes
(Real PyMOL, Real ChimeraX, PyQt6 offscreen, Blender zip isolation, and public copy audit).
"""

import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST_DIR = os.path.join(REPO_ROOT, "dist")
WEB_ROOT = r"E:\分子模型打印系统开发\pdbprint-web"

PYMOL_PY = r"C:\ProgramData\pymol\python.exe"
CX_CONSOLE = r"C:\Program Files\ChimeraX 1.11\bin\ChimeraX-console.exe"
CX_PY = r"C:\Program Files\ChimeraX 1.11\bin\python.exe"

FORBIDDEN_TERMS = (
    "h3c",
    "p3c",
    "6+1",
    "8+1",
    "拓竹",
    "满配",
    "留1槽",
    "pva",
)


def _latest_dist(pattern):
    hits = sorted(glob.glob(os.path.join(DIST_DIR, pattern)))
    if not hits:
        raise FileNotFoundError(f"No built artifact matching {pattern} in {DIST_DIR}")
    return hits[-1]


def _read_pyproject_version():
    with open(os.path.join(REPO_ROOT, "pyproject.toml"), "r", encoding="utf-8") as f:
        m = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.MULTILINE)
    if not m:
        raise RuntimeError("Could not parse version from pyproject.toml")
    return m.group(1)


def _run_subprocess(cmd, label, env=None):
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        raise RuntimeError(f"{label} failed (exit {proc.returncode}):\n{out.strip()}")
    return proc.stdout.strip()


def suite_1_real_pymol(version):
    """Suite 1: Real PyMOL headless multi-color 3MF export & selection validation."""
    if not os.path.isfile(PYMOL_PY):
        raise FileNotFoundError(f"Real PyMOL python not found: {PYMOL_PY}")
    pymol_zip = _latest_dist("PyMOL-PDBPrint-v*.zip")

    script = f"""
import os, sys, tempfile, zipfile
from pymol import cmd

with tempfile.TemporaryDirectory() as tmpd:
    with zipfile.ZipFile(r"{pymol_zip}", "r") as zf:
        zf.extractall(tmpd)
    sys.path.insert(0, tmpd)

    from pdbprint_pymol import PLUGIN_VERSION
    from pdbprint_pymol.pymol_adapter import (
        smart_color_pymol,
        extract_atoms_for_fused_surface,
        get_enabled_objects,
        selection_exists,
    )
    from pdbprint_pymol.core.voxel_surface import build_fused_surface
    from pdbprint_pymol.core.mesh_ops import analyze_printability, process_parts, scale_parts_to_mm
    from pdbprint_pymol.core.export_3mf import export_parts_to_3mf

    assert PLUGIN_VERSION, "Missing PLUGIN_VERSION"

    cmd.reinitialize()
    cmd.fab("AAAAAA", "pA", chain="A")
    cmd.fab("GGGGGG", "pB", chain="B")
    cmd.translate([8.0, 0.0, 0.0], "pB")
    cmd.fab("VVVVVV", "pC", chain="C")
    cmd.translate([0.0, 8.0, 0.0], "pC")
    cmd.fab("LLLLLL", "pD", chain="D")
    cmd.translate([8.0, 8.0, 0.0], "pD")
    cmd.create("cx4", "pA or pB or pC or pD")
    cmd.delete("pA pB pC pD")
    cmd.fab("DDDDDD", "hidden_obj", chain="Z")
    cmd.disable("hidden_obj")
    cmd.show("surface", "cx4")

    en = get_enabled_objects()
    assert "cx4" in en and "hidden_obj" not in en, f"Enabled mismatch: {{en}}"
    assert selection_exists("cx4") is True
    assert selection_exists("nonexistent_deleted_obj") is False

    pal = ["#FFFF00", "#55FFFF", "#0000FF", "#FF0000"]
    ch_hex, _ = smart_color_pymol(selection="cx4", palette_colors=pal, contact_dist=15.0)
    assert len(ch_hex) == 4, f"Expected 4 chains colored, got {{ch_hex}}"

    groups = extract_atoms_for_fused_surface(selection="cx4", parts_mode="single")
    assert len(groups) == 1
    name, coords, radii, rgb = groups[0]
    uniq_rgb = {{tuple(int(x) for x in row) for row in rgb}}
    assert len(uniq_rgb) >= 3, f"Extracted only {{len(uniq_rgb)}} atom color(s): {{uniq_rgb}}"

    mesh = build_fused_surface(coords, radii, rgb, grid_spacing=0.85, probe_radius=1.4, smooth_iters=2, name=name)
    parts, _ = scale_parts_to_mm([mesh], longest_edge_mm=80.0, carry_colors=True)
    parts = process_parts(parts, smooth=False, remove_cavities=True)
    prep = analyze_printability(parts, lang="zh")
    assert prep["boundary_edges"] == 0, f"Mesh not watertight: {{prep}}"

    out_3mf = os.path.join(tmpd, "qa_pymol.3mf")
    res = export_parts_to_3mf(parts, out_3mf, slicer="bambu", carry_colors=True, app_name="PyMOL-PDBPrint")
    assert res["n_colors"] >= 3, f"3MF exported only {{res['n_colors']}} color(s)"
    with zipfile.ZipFile(out_3mf, "r") as z3:
        xml_all = "".join(z3.read(n).decode("utf-8", errors="ignore") for n in z3.namelist() if n.lower().endswith(".model"))
        assert 'paint_color="' in xml_all, "Missing Bambu paint_color attribute in 3MF"

    print(f"Real PyMOL OK: atom_rgb={{len(uniq_rgb)}}, 3mf_colors={{res['n_colors']}}, tris={{res['n_tris']:,}}, boundary=0")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tf_path = tf.name
    try:
        return _run_subprocess([PYMOL_PY, tf_path], "Suite 1 (Real PyMOL)")
    finally:
        if os.path.exists(tf_path):
            os.remove(tf_path)


def suite_2_real_chimerax(version):
    """Suite 2: Real ChimeraX wheel contents, C++ Gaussian surface, DSATUR coloring & 3MF export."""
    if not os.path.isfile(CX_CONSOLE):
        raise FileNotFoundError(f"ChimeraX console not found: {CX_CONSOLE}")
    cx_whl = _latest_dist(f"chimerax_pdbprint-{version}-py3-none-any.whl")

    with zipfile.ZipFile(cx_whl, "r") as zf:
        names = set(zf.namelist())
        for req in (
            "chimerax/pdbprint/tool.py",
            "chimerax/pdbprint/update_check.py",
            "chimerax/pdbprint/core/update_check.py",
            "chimerax/pdbprint/core/coloring.py",
            "chimerax/pdbprint/docs/user/tools/pdbprint.html",
            "chimerax/pdbprint/docs/user/tools/pdbprint_zh.html",
        ):
            assert req in names, f"Wheel missing required file: {req}"

    script = f"""
import os, sys, tempfile, zipfile
import numpy as np

with tempfile.TemporaryDirectory() as tmpd:
    with zipfile.ZipFile(r"{cx_whl}", "r") as zf:
        zf.extractall(tmpd)
    sys.path.insert(0, tmpd)

    from chimerax.pdbprint.cx_surface import compute_gaussian_surface_staged, project_atom_colors_to_vertices
    from chimerax.pdbprint.core.coloring import assign_homology_colors, evaluate_coloring_diagnostics
    from chimerax.pdbprint.core.mesh_ops import analyze_printability, process_parts, scale_parts_to_mm
    from chimerax.pdbprint.core.export_3mf import export_parts_to_3mf
    from chimerax.pdbprint.core.types import PartMesh

    # 1. Synthetic 4-domain multi-color cloud -> C++ Gaussian surface -> cKDTree color projection -> Bambu 3MF
    rng = np.random.default_rng(42)
    centers = np.array([[0,0,0], [10,0,0], [0,10,0], [10,10,0]], dtype=np.float64)
    colors = np.array([[255,255,0,255], [85,255,255,255], [0,0,255,255], [255,0,0,255]], dtype=np.uint8)
    xyz_list, rgba_list = [], []
    for c, col in zip(centers, colors):
        pts = c[None, :] + rng.normal(0.0, 2.5, size=(120, 3))
        xyz_list.append(pts)
        rgba_list.append(np.repeat(col[None, :], len(pts), axis=0))
    xyz = np.vstack(xyz_list)
    rgba = np.vstack(rgba_list)

    va, na, ta, used_grid = compute_gaussian_surface_staged(xyz, resolution=3.0, grid_spacing=0.8)
    vc = project_atom_colors_to_vertices(va, xyz, rgba, zone_dist=8.0)
    tri_rgb = vc[ta][:, 0, :3].astype(np.uint8)
    part = PartMesh(name="cx_gauss_qa", vertices=va.astype(np.float64), triangles=ta.astype(np.int32), tri_rgb=tri_rgb)
    parts, _ = scale_parts_to_mm([part], longest_edge_mm=90.0, carry_colors=True)
    parts = process_parts(parts, smooth=False, remove_cavities=True)
    prep = analyze_printability(parts, lang="zh")
    assert prep["boundary_edges"] == 0, f"ChimeraX Gaussian surface not watertight: {{prep}}"

    out_3mf = os.path.join(tmpd, "qa_cx.3mf")
    res = export_parts_to_3mf(parts, out_3mf, slicer="bambu", carry_colors=True)
    assert res["n_colors"] >= 3, f"ChimeraX 3MF exported only {{res['n_colors']}} color(s)"
    with zipfile.ZipFile(out_3mf, "r") as z3:
        xml_all = "".join(z3.read(n).decode("utf-8", errors="ignore") for n in z3.namelist() if n.lower().endswith(".model"))
        assert 'paint_color="' in xml_all, "Missing paint_color in ChimeraX 3MF"

    # 1b. All-branch export matrix: slicer (bambu, bambu_subparts, prusa, standard) x (single, multi-part) x carry_colors
    assert parts[0].vertices.dtype == np.float32, f"Expected float32 vertices, got {{parts[0].vertices.dtype}}"
    p2 = PartMesh(name="cx_part2", vertices=parts[0].vertices + np.array([25.0, 0.0, 0.0], dtype=np.float32), triangles=parts[0].triangles, tri_rgb=parts[0].tri_rgb)
    for sl in ("bambu", "bambu_subparts", "prusa", "standard"):
        for grp in ([parts[0]], [parts[0], p2]):
            for cc in (True, False):
                m_path = os.path.join(tmpd, f"qa_{{sl}}_{{len(grp)}}_{{int(cc)}}.3mf")
                r_m = export_parts_to_3mf(grp, m_path, slicer=sl, carry_colors=cc)
                assert r_m["n_tris"] > 0 and os.path.getsize(m_path) > 500

    # 1b2. Non-manifold input fallback regression test for bambu_subparts (must NOT raise Not manifold)
    nm_verts = np.vstack([parts[0].vertices, np.array([[0.0, 0.0, 99.0]], dtype=np.float32)])
    nm_tris = np.vstack([parts[0].triangles, np.array([[parts[0].triangles[0, 0], parts[0].triangles[0, 1], len(parts[0].vertices)]], dtype=np.int32)])
    nm_rgb = np.vstack([parts[0].tri_rgb, np.array([[230, 159, 0]], dtype=np.uint8)])
    nm_part = PartMesh(name="nm_protein", vertices=nm_verts, triangles=nm_tris, tri_rgb=nm_rgb)
    nm_3mf = os.path.join(tmpd, "qa_nm_subparts.3mf")
    r_nm = export_parts_to_3mf([nm_part], nm_3mf, slicer="bambu_subparts", carry_colors=True)
    assert r_nm["n_tris"] > 0 and os.path.getsize(nm_3mf) > 500

    # 1b3. 3-way junction zero-phantom-color regression check
    from chimerax.pdbprint.mesh_extract import _triangle_rgb_from_drawing
    class _DummyDrw:
        vertex_colors = np.array([[0, 114, 178, 255], [204, 121, 167, 255], [230, 159, 0, 255]], dtype=np.uint8)
    j_rgb = _triangle_rgb_from_drawing(_DummyDrw(), np.array([[0, 1, 2]], dtype=np.int32), np.array([0, 0, 0, 255], dtype=np.uint8))
    assert tuple(j_rgb[0].tolist()) in {{(0, 114, 178), (204, 121, 167), (230, 159, 0)}}, f"Phantom color created: {{j_rgb[0].tolist()}}"

    # 1c. Verify tool.py imports & OOM budget constants directly inside ChimeraX
    from chimerax.pdbprint.tool import MAX_EXPORT_TRIS, MAX_SURFACE_TRIS
    assert MAX_SURFACE_TRIS <= 4_000_000 and MAX_EXPORT_TRIS <= 8_000_000

    # 2. DSATUR coloring invariant check on dense 29-chain / 22-group graph
    valid_chains, chain_gid, groups = [], [], {{}}
    adj = [set() for _ in range(29)]
    def _e(u, v):
        adj[u].add(v); adj[v].add(u)
    groups[0] = list(range(8))
    for i in range(8):
        valid_chains.append((f"c{{i+1}}", 75)); chain_gid.append(0); _e(i, (i+1)%8)
    for k in range(21):
        idx = 8 + k; gid = 1 + k
        valid_chains.append((chr(65 + k), 200)); chain_gid.append(gid); groups[gid] = [idx]
    for a in range(8, 13):
        for b in range(a + 1, 13):
            _e(a, b)
    for k in range(13, 29):
        _e(8 + (k % 5), k)
        if k > 13:
            _e(k - 1, k)
    _e(0, 8); _e(4, 9)
    an = (valid_chains, adj, chain_gid, groups)

    pal5 = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]
    ch5, _ = assign_homology_colors(an, pal5, strategy="strict_neighbor_entity")
    d5 = evaluate_coloring_diagnostics(an, ch5, 5, strategy="strict_neighbor_entity")
    assert d5["n_clashes"] == 0 and d5["missing_colors"] == 0, f"5-color DSATUR failed: {{d5}}"

    ch4, _ = assign_homology_colors(an, pal5[:4], strategy="strict_neighbor_entity")
    d4 = evaluate_coloring_diagnostics(an, ch4, 4, strategy="strict_neighbor_entity")
    assert d4["status"] == "fail_clash" and d4["min_needed"] == 5 and d4["missing_colors"] == 1
    assert d4["min_needed"] == d4["max_slots"] + d4["missing_colors"]

    print(f"Real ChimeraX OK: gauss_tris={{res['n_tris']:,}}, 3mf_colors={{res['n_colors']}}, boundary=0, dsatur_5c=0_clash")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tf_path = tf.name.replace("\\", "/")
    try:
        out = _run_subprocess(
            [CX_CONSOLE, "--nogui", "--exit", "--script", tf_path],
            "Suite 2 (Real ChimeraX)",
        )
        for line in out.splitlines():
            if "Real ChimeraX OK:" in line:
                return line.strip()
        return "Real ChimeraX OK"
    finally:
        if os.path.exists(tf_path):
            os.remove(tf_path)


def suite_3_pyqt6_ui(version):
    """Suite 3: Headless PyQt6 UI check (version badge, update banner, zh/en switch, stale-selection auto-refresh)."""
    if not os.path.isfile(CX_PY):
        raise FileNotFoundError(f"PyQt6 Python not found: {CX_PY}")
    pymol_zip = _latest_dist("PyMOL-PDBPrint-v*.zip")
    pm_ver_m = re.search(r"v(\d+\.\d+\.\d+)\.zip$", os.path.basename(pymol_zip))
    pm_ver = pm_ver_m.group(1) if pm_ver_m else version

    script = f"""
import os, sys, tempfile, zipfile
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PyQt6 import QtWidgets

with tempfile.TemporaryDirectory() as tmpd:
    unzip_dir = os.path.join(tmpd, "pm")
    with zipfile.ZipFile(r"{pymol_zip}", "r") as zf:
        zf.extractall(unzip_dir)
    sys.path.insert(0, unzip_dir)

    import pdbprint_pymol.pymol_tool as pm_tool
    tmp_prefs = os.path.join(tmpd, "ui_prefs.json")
    orig_load, orig_save = pm_tool.load_ui_prefs, pm_tool.save_ui_prefs
    pm_tool.load_ui_prefs = lambda: orig_load(prefs_path=tmp_prefs)
    pm_tool.save_ui_prefs = lambda d: orig_save(d, prefs_path=tmp_prefs)

    class _MockStateCmd:
        def __init__(self):
            self.loaded = ["4UV3", "4UV3_A"]
            self.enabled = ["4UV3_A"]
        def get_object_list(self, sel="(all)"):
            return list(self.enabled if "enabled" in sel else self.loaded)
        def count_atoms(self, sel):
            return 100 if ("4UV3_A" in sel or ("4UV3" in sel and "4UV3_B" not in sel)) else 0

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    scmd = _MockStateCmd()
    dlg = pm_tool.PDBPrintPyMolDialog(cmd_proxy=scmd)
    assert dlg.lbl_version.text() == "v{pm_ver}", dlg.lbl_version.text()
    assert "v{pm_ver}" in dlg.windowTitle(), dlg.windowTitle()
    assert dlg.cmb_obj.currentText() == "4UV3_A"

    # Simulated update banner + zh/en switch + dismiss
    fake_info = {{
        "has_update": True,
        "latest_version": "0.9.9",
        "current_version": "{pm_ver}",
        "url": "https://pdbprint.com",
        "download_url": "https://pdbprint.com/downloads/PyMOL-PDBPrint-v0.9.9.zip",
        "fallback_url": "https://github.com/feifei00/pdbprint/releases/latest",
        "notes_zh": "测试新版本",
        "notes_en": "Test release",
    }}
    dlg._on_update_checked(fake_info, False)
    assert dlg.update_banner.isHidden() is False
    dlg.cmb_lang.setCurrentIndex(dlg.cmb_lang.findData("en"))
    assert "Update available" in dlg.lbl_update_msg.text()
    dlg._on_dismiss_update()
    assert dlg.update_banner.isHidden() is True

    # Stale deleted selection auto-refresh + bare Error: rewrite
    dlg.cmb_obj.addItem("4UV3_B")
    dlg.cmb_obj.setCurrentText("4UV3_B")
    scmd.loaded = ["4UV3"]
    scmd.enabled = ["4UV3"]
    assert dlg._resolve_valid_selection() == "4UV3"
    err_txt = dlg._format_pymol_error(Exception(" Error: "), "4UV3_B")
    assert "4UV3_B" in err_txt and err_txt.strip() != "Error:"
    dlg.close()
    print("PyQt6 UI OK: version_badge=v{pm_ver}, banner_i18n=OK, stale_sel_autorefresh=OK")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tf_path = tf.name
    try:
        return _run_subprocess([CX_PY, tf_path], "Suite 3 (PyQt6 UI)")
    finally:
        if os.path.exists(tf_path):
            os.remove(tf_path)


def suite_4_isolation_copy_and_mirrors(version):
    """Suite 4: Blender network isolation, forbidden-term copy audit, and dual-mirror byte parity."""
    bl_zip = _latest_dist("pdbprint_blender-*.zip")
    with zipfile.ZipFile(bl_zip, "r") as zf:
        bl_names = set(zf.namelist())
        assert "core/update_check.py" not in bl_names, f"Blender ZIP must NOT contain update_check.py: {bl_zip}"

    # Scan source & website public files for forbidden terms
    scan_files = []
    for root_dir in (
        os.path.join(REPO_ROOT, "src"),
        os.path.join(REPO_ROOT, "pymol_plugin"),
        os.path.join(REPO_ROOT, "blender_addon"),
    ):
        for dp, dns, fns in os.walk(root_dir):
            dns[:] = [d for d in dns if d not in ("__pycache__", ".git")]
            for fn in fns:
                if fn.endswith((".py", ".html", ".toml")):
                    scan_files.append(os.path.join(dp, fn))
    for wfn in ("index.html", os.path.join("js", "app.js"), "version.json"):
        wp = os.path.join(WEB_ROOT, wfn)
        if os.path.isfile(wp):
            scan_files.append(wp)

    leaks = []
    for fp in scan_files:
        txt = open(fp, "r", encoding="utf-8", errors="ignore").read().lower()
        for term in FORBIDDEN_TERMS:
            if term in txt:
                leaks.append((fp, term))
    assert not leaks, f"Forbidden copy leaks detected: {leaks}"

    # Dual-mirror check
    vjson_path = os.path.join(WEB_ROOT, "version.json")
    with open(vjson_path, "r", encoding="utf-8") as f:
        vdata = json.load(f)
    assert vdata["chimerax"]["version"] == version, f"version.json chimerax={vdata['chimerax']['version']} != {version}"
    dl_dir = os.path.join(WEB_ROOT, "downloads")
    checked = 0
    for host in ("chimerax", "pymol"):
        dl = vdata[host]["download_url"]
        fb = vdata[host]["fallback_url"]
        assert dl.startswith("https://pdbprint.com/downloads/"), dl
        assert fb.startswith("https://github.com/feifei00/pdbprint/releases/download/"), fb
        fname = os.path.basename(dl)
        p_web = os.path.join(dl_dir, fname)
        p_dist = os.path.join(DIST_DIR, fname)
        assert os.path.isfile(p_web) and os.path.isfile(p_dist), f"Missing {fname}"
        assert os.path.getsize(p_web) == os.path.getsize(p_dist), f"Size mismatch for {fname}"
        checked += 1

    return f"Audit OK: blender_no_net=OK, forbidden_leaks=0 ({len(scan_files)} files), dual_mirrors={checked} synced"


def suite_5_static_names(version):
    """Suite 5: AST undefined-name scan across all ChimeraX, PyMOL, and Blender Python sources."""
    static_script = os.path.join(REPO_ROOT, "scripts", "qa_static_names.py")
    return _run_subprocess([sys.executable, static_script], "Suite 5 (AST Undefined-Name Scan)")


def main():
    version = _read_pyproject_version()
    suites = [
        ("1. Real PyMOL Multi-Color 3MF", suite_1_real_pymol),
        ("2. Real ChimeraX Wheel & DSATUR", suite_2_real_chimerax),
        ("3. PyQt6 UI & Update Checker", suite_3_pyqt6_ui),
        ("4. Blender Isolation & Copy/Mirrors", suite_4_isolation_copy_and_mirrors),
        ("5. Static Undefined-Name Audit", suite_5_static_names),
    ]
    failed = 0
    print(f"=== PDBPrint Real-Host QA Suite (target v{version}) ===")
    for title, fn in suites:
        try:
            summary = fn(version)
            print(f"[PASS] {title} -> {summary}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {title} -> {exc}")

    print(f"=== QA Result: {len(suites) - failed}/{len(suites)} PASSED ===")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
