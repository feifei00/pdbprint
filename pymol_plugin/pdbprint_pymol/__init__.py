"""PyMOL Plugin entry point for PDBPrint Multi-Color Protein 3D Printing (Native 3MF)."""

PLUGIN_VERSION = "0.6.6"

from .core.color_quant import apply_color_quantization
from .core.export_3mf import export_parts_to_3mf
from .core.mesh_ops import process_parts, scale_parts_to_mm
from .core.orientation import optimize_parts_orientation
from .core.prefs import load_palettes, load_ui_prefs
from .core.voxel_surface import build_fused_surface
from .pymol_adapter import (
    extract_atoms_for_fused_surface,
    extract_parts_via_wrl,
    hide_low_plddt_pymol,
    smart_color_pymol,
)

_DIALOG_REF = None


def run_plugin_gui(app=None):
    """Open or raise the PDBPrint PyMOL Studio dialog."""
    global _DIALOG_REF
    from .pymol_tool import PDBPrintPyMolDialog

    if _DIALOG_REF is not None:
        try:
            _DIALOG_REF.refresh_objects()
            _DIALOG_REF.show()
            _DIALOG_REF.raise_()
            _DIALOG_REF.activateWindow()
            return _DIALOG_REF
        except Exception:
            _DIALOG_REF = None

    _DIALOG_REF = PDBPrintPyMolDialog()
    _DIALOG_REF.show()
    return _DIALOG_REF


def pdbprint():
    """PyMOL command `pdbprint` -> opens PDBPrint Studio GUI."""
    return run_plugin_gui()


def pdbprint_export(
    output_path,
    selection="all",
    mode="fused",
    size_mm=120.0,
    grid=0.65,
    probe=1.4,
    smooth_iters=3,
    slicer="bambu",
    auto_orient="off",
    smart_color=1,
    plddt_cutoff=0.0,
    cmd_override=None,
):
    """
    Headless PyMOL command:
      pdbprint_export out.3mf [, selection=all [, mode=fused [, size_mm=120 [, grid=0.65 ]]]]
    """
    prefs = load_ui_prefs()
    palettes = load_palettes()
    pal = palettes.get(prefs.get("palette_name"), next(iter(palettes.values())))[:int(prefs.get("color_count", 8))]

    if int(smart_color):
        smart_color_pymol(selection=selection, palette_colors=pal, cmd_override=cmd_override)

    cutoff = float(plddt_cutoff)
    if cutoff > 0.0:
        hide_low_plddt_pymol(selection=selection, threshold=cutoff, cmd_override=cmd_override)

    if str(mode).lower() == "wrl":
        raw_parts = extract_parts_via_wrl(selection=selection, cmd_override=cmd_override)
    else:
        groups = extract_atoms_for_fused_surface(
            selection=selection,
            parts_mode="single",
            exclude_plddt_below=cutoff if cutoff > 0.0 else None,
            cmd_override=cmd_override,
        )
        raw_parts = [
            build_fused_surface(
                coords,
                radii,
                rgb,
                grid_spacing=float(grid),
                probe_radius=float(probe),
                smooth_iters=int(smooth_iters),
                name=name,
            )
            for name, coords, radii, rgb in groups
        ]

    parts, _ = scale_parts_to_mm(raw_parts, longest_edge_mm=float(size_mm), carry_colors=True)
    parts = process_parts(parts, smooth=True, max_flat_mm=0.05, remove_cavities=True)
    parts, _ = apply_color_quantization(parts, max_colors=15)
    if str(auto_orient) != "off":
        parts, _, _ = optimize_parts_orientation(parts, mode=str(auto_orient))

    res = export_parts_to_3mf(
        parts,
        output_path,
        slicer=str(slicer),
        carry_colors=True,
        app_name="PyMOL-PDBPrint",
    )
    print(f"[PDBPrint] Exported {res['output_path']} ({res['n_tris']:,} tris, {res['n_colors']} colors)")
    return res


def __init_plugin__(app=None):
    """PyMOL Plugin Manager entry point."""
    try:
        from pymol.plugins import addmenuitemqt
        addmenuitemqt("PDBPrint Studio (3D Print 3MF)...", run_plugin_gui)
    except Exception:
        pass

    try:
        from pymol import cmd
        cmd.extend("pdbprint", pdbprint)
        cmd.extend("pdbprint_export", pdbprint_export)
    except Exception:
        pass
