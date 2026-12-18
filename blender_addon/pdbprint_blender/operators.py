"""Blender Properties and Staged Modal Operators for PDBPrint 3MF Studio."""

import os
import time

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from .blender_adapter import extract_blender_parts
from .core.color_quant import analyze_color_cost, apply_color_quantization
from .core.export_3mf import export_parts_to_3mf
from .core.i18n import I18N
from .core.magnets import (
    MagnetSpec,
    apply_magnet_holes,
    find_interface_magnet_sites,
    split_parts_with_plane,
)
from .core.mesh_ops import analyze_printability, process_parts, scale_parts_to_mm
from .core.orientation import optimize_parts_orientation
from .core.prefs import load_palettes, load_ui_prefs
from .core.types import PartMesh

_PALETTE_ITEMS_CACHE = []

RUNTIME_STATE = {
    "running": False,
    "progress": 0,
    "stage": "",
    "elapsed": 0.0,
    "status": "",
    "last_report": "",
    "error": "",
    "cancel_flag": None,
}


class _CancelFlag:
    """Single-threaded cancellation flag compatible with core cancel_event interface."""

    def __init__(self):
        self._cancelled = False

    def set(self):
        self._cancelled = True

    def is_set(self):
        return self._cancelled


def _palette_enum_items(self, context):
    global _PALETTE_ITEMS_CACHE
    if not _PALETTE_ITEMS_CACHE:
        pals = load_palettes()
        _PALETTE_ITEMS_CACHE = [(k, k, f"{len(v)} colors") for k, v in pals.items()]
    return _PALETTE_ITEMS_CACHE


class PDBPrintSceneProperties(bpy.types.PropertyGroup):
    lang: EnumProperty(
        name="Language",
        items=[("zh", "中文", "Chinese"), ("en", "English", "English")],
        default="en",
    )
    scope: EnumProperty(
        name="Scope",
        items=[
            ("selected", "Selected Objects", "Export selected objects (or visible if none selected)"),
            ("visible", "All Visible Objects", "Export all visible objects"),
        ],
        default="selected",
    )
    parts_mode: EnumProperty(
        name="Parts",
        items=[
            ("single", "One piece", "Merge into single multi-color paint_color 3MF mesh"),
            ("per_object", "One part per object", "Keep each top-level object as a separate 3MF part"),
        ],
        default="single",
    )
    scale_mode: EnumProperty(
        name="Sizing",
        items=[
            ("longest_edge", "Longest Edge (mm)", "Uniformly scale longest axis to target mm"),
            ("fixed_mm", "Fixed Scale (mm/unit)", "Multiply Blender scene units by scale factor"),
        ],
        default="longest_edge",
    )
    size_mm: FloatProperty(name="Longest Edge (mm)", default=120.0, min=5.0, max=600.0)
    scale_factor: FloatProperty(name="Scale (mm/unit)", default=10.0, min=0.01, max=1000.0)
    smooth: BoolProperty(name="Smooth for Printing", default=True)
    smooth_mm: FloatProperty(name="Max Facet Sag (mm)", default=0.05, min=0.01, max=1.0)
    remove_cavities: BoolProperty(name="Remove Interior Cavities", default=True)
    carry_colors: BoolProperty(name="Carry Colors into 3MF", default=True)
    merge_colors: BoolProperty(name="Limit Max Colors", default=False)
    merge_count: IntProperty(name="Max Colors", default=8, min=2, max=15)
    snap_palette: BoolProperty(name="Snap to Filament Palette", default=False)
    palette_name: EnumProperty(name="Filament Palette", items=_palette_enum_items)
    slicer: EnumProperty(
        name="Target Slicer",
        items=[
            ("bambu", "Bambu Studio / OrcaSlicer (paint_color)", "Single-mesh paint_color 3MF"),
            ("prusa", "PrusaSlicer (mmu_segmentation)", "mmu_segmentation 3MF"),
            ("standard", "Standard 3MF", "Core + Materials 3MF"),
        ],
        default="bambu",
    )
    auto_orient: EnumProperty(
        name="Auto Orientation",
        items=[
            ("off", "Keep Blender Orientation", "No re-orientation"),
            ("min_toolchanges", "Min Toolchanges", "Minimize filament swaps along Z"),
            ("min_support", "Min Support Area", "Minimize overhang area > 45 deg"),
        ],
        default="off",
    )
    split_enable: BoolProperty(name="Half-Split Pocket Clipping", default=False)
    split_axis: EnumProperty(
        name="Split Axis",
        items=[("x", "X", "YZ plane"), ("y", "Y", "XZ plane"), ("z", "Z", "XY plane")],
        default="x",
    )
    magnet_enable: BoolProperty(name="Interface Magnet Holes", default=False)
    magnet_diam_mm: FloatProperty(name="Magnet Ø (mm)", default=4.0, min=1.5, max=15.0)
    print_check: BoolProperty(name="Run DFM Printability Report", default=True)
    output_dir: StringProperty(
        name="Output Folder",
        subtype="DIR_PATH",
        default=os.path.join(os.path.expanduser("~"), "Desktop"),
    )


def _run_pipeline(raw_parts, cfg, out_path=None, inspect_only=False, progress_cb=None, cancel_event=None):
    parts, _ = scale_parts_to_mm(
        raw_parts,
        longest_edge_mm=cfg["size_mm"] if cfg["scale_mode"] == "longest_edge" else None,
        scale_mm_per_angstrom=cfg["scale_factor"] if cfg["scale_mode"] == "fixed_mm" else None,
        carry_colors=cfg["carry_colors"],
    )

    if progress_cb:
        progress_cb(25, cfg["tr"]["stage_clean"])
    parts = process_parts(
        parts,
        smooth=cfg["smooth"],
        max_flat_mm=cfg["smooth_mm"],
        remove_cavities=cfg["remove_cavities"],
    )
    if cancel_event and cancel_event.is_set():
        raise InterruptedError()

    if progress_cb:
        progress_cb(45, cfg["tr"]["stage_color"])
    if cfg["carry_colors"]:
        if cfg["snap_palette"] and cfg["active_palette"]:
            parts, _ = apply_color_quantization(parts, target_palette_hex=cfg["active_palette"])
        elif cfg["merge_colors"]:
            parts, _ = apply_color_quantization(parts, max_colors=cfg["merge_count"])

    if inspect_only:
        if progress_cb:
            progress_cb(80, cfg["tr"]["stage_dfm"])
        p_rep = analyze_printability(parts, lang=cfg["lang"])
        c_rep = analyze_color_cost(parts, lang=cfg["lang"])
        if progress_cb:
            progress_cb(100, "Done")
        return {"print_rep": p_rep, "cost_rep": c_rep}

    neg_map = {}
    if cfg["split_enable"] or cfg["magnet_enable"]:
        if progress_cb:
            progress_cb(60, cfg["tr"]["stage_orient"])
        spec = MagnetSpec(diam_mm=cfg["magnet_diam_mm"])
        if cfg["split_enable"]:
            parts, sites = split_parts_with_plane(parts, axis=cfg["split_axis"], spec=spec)
        else:
            sites = find_interface_magnet_sites(parts, spec)
        if sites:
            parts, neg_map, _ = apply_magnet_holes(parts, sites, spec, engine="auto")

    if cfg["auto_orient"] != "off":
        if progress_cb:
            progress_cb(72, cfg["tr"]["stage_orient"])
        parts, rot_m, o_rep = optimize_parts_orientation(parts, mode=cfg["auto_orient"])
        shift = o_rep.get("shift") if o_rep else None
        if neg_map and shift is not None:
            shift_arr = np.asarray(shift, dtype=np.float64)
            rot_neg = {}
            for pidx, cavs in neg_map.items():
                rot_neg[pidx] = [
                    PartMesh(
                        name=c.name,
                        vertices=(c.vertices.astype(np.float64) @ rot_m.T - shift_arr).astype(np.float32),
                        triangles=c.triangles.copy(),
                        tri_rgb=c.tri_rgb.copy(),
                    )
                    for c in cavs
                ]
            neg_map = rot_neg

    p_rep = None
    if cfg["print_check"]:
        if progress_cb:
            progress_cb(82, cfg["tr"]["stage_dfm"])
        p_rep = analyze_printability(parts, lang=cfg["lang"])

    def _wcb(f):
        if progress_cb:
            progress_cb(85 + int(round(15.0 * f)), cfg["tr"]["stage_write"])

    res = export_parts_to_3mf(
        parts,
        out_path,
        slicer=cfg["slicer"],
        carry_colors=cfg["carry_colors"],
        negative_parts_map=neg_map,
        progress_cb=_wcb,
        cancel_event=cancel_event,
        app_name="Blender-PDBPrint",
    )
    if progress_cb:
        progress_cb(100, cfg["tr"]["stage_write"])
    return {"res": res, "print_rep": p_rep}


def _build_cfg(props):
    lang = props.lang if props.lang in I18N else "en"
    tr = I18N[lang]
    pals = load_palettes()
    prefs = load_ui_prefs()
    active_pal = pals.get(props.palette_name, next(iter(pals.values())))[:int(prefs.get("color_count", 8))]
    return {
        "lang": lang,
        "tr": tr,
        "scale_mode": props.scale_mode,
        "size_mm": float(props.size_mm),
        "scale_factor": float(props.scale_factor),
        "smooth": bool(props.smooth),
        "smooth_mm": float(props.smooth_mm),
        "remove_cavities": bool(props.remove_cavities),
        "carry_colors": bool(props.carry_colors),
        "merge_colors": bool(props.merge_colors),
        "merge_count": int(props.merge_count),
        "snap_palette": bool(props.snap_palette),
        "active_palette": active_pal,
        "slicer": props.slicer,
        "auto_orient": props.auto_orient,
        "split_enable": bool(props.split_enable),
        "split_axis": props.split_axis,
        "magnet_enable": bool(props.magnet_enable),
        "magnet_diam_mm": float(props.magnet_diam_mm),
        "print_check": bool(props.print_check),
    }


def _format_dfm_summary(p_rep):
    if not p_rep or not p_rep.get("ok"):
        return ""
    dims = p_rep["dims_mm"]
    return (
        f"Dims: {dims[0]:.1f}x{dims[1]:.1f}x{dims[2]:.1f} mm | "
        f"Tris: {p_rep['triangles']:,} | Colors: {p_rep['n_colors']} | "
        f"Bodies: {p_rep['printed_bodies']} | Watertight: {p_rep['watertight']} | "
        f"PLA: ~{p_rep['pla_weight_g']:.1f}g"
    )


class PDBPRINT_OT_inspect_mesh(bpy.types.Operator):
    bl_idname = "pdbprint.inspect_mesh"
    bl_label = "Inspect Mesh & Color Cost"
    bl_description = "Run 0.45mm printability, manifoldness, and color-cost analysis"

    def execute(self, context):
        props = context.scene.pdbprint
        cfg = _build_cfg(props)
        raw_parts = extract_blender_parts(
            context, scope=props.scope, parts_mode=props.parts_mode, carry_colors=cfg["carry_colors"]
        )
        if not raw_parts:
            self.report({"WARNING"}, cfg["tr"]["warn_no_mesh"])
            return {"CANCELLED"}
        out = _run_pipeline(raw_parts, cfg, inspect_only=True)
        summary = _format_dfm_summary(out["print_rep"])
        RUNTIME_STATE["last_report"] = summary
        RUNTIME_STATE["status"] = summary
        print(f"[PDBPrint DFM] {summary}")
        self.report({"INFO"}, summary)
        return {"FINISHED"}


class PDBPRINT_OT_export_3mf(bpy.types.Operator):
    bl_idname = "pdbprint.export_3mf"
    bl_label = "Export Multi-Color 3MF"
    bl_description = "Export evaluated meshes & MolecularNodes instances as native single-mesh paint_color 3MF"

    filepath: StringProperty(subtype="FILE_PATH", default="")
    filter_glob: StringProperty(default="*.3mf", options={"HIDDEN"})
    blocking: BoolProperty(default=False, options={"HIDDEN"})

    _timer = None
    _state = None
    _t0 = 0.0

    def invoke(self, context, event):
        if RUNTIME_STATE["running"]:
            self.report({"WARNING"}, "PDBPrint export already running.")
            return {"CANCELLED"}
        props = context.scene.pdbprint
        if not self.filepath:
            out_dir = bpy.path.abspath(props.output_dir or os.path.expanduser("~/Desktop"))
            if not os.path.isdir(out_dir):
                out_dir = os.path.expanduser("~")
            self.filepath = os.path.join(out_dir, "protein_pdbprint.3mf")
        if event is None or getattr(context.window_manager, "fileselect_add", None) is None:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if RUNTIME_STATE["running"]:
            self.report({"WARNING"}, "PDBPrint export already running.")
            return {"CANCELLED"}

        props = context.scene.pdbprint
        cfg = _build_cfg(props)
        out_path = bpy.path.abspath(self.filepath) if self.filepath else os.path.join(
            os.path.expanduser("~"), "Desktop", "protein_pdbprint.3mf"
        )
        if not out_path.lower().endswith(".3mf"):
            out_path += ".3mf"

        raw_parts = extract_blender_parts(
            context, scope=props.scope, parts_mode=props.parts_mode, carry_colors=cfg["carry_colors"]
        )
        if not raw_parts:
            self.report({"WARNING"}, cfg["tr"]["warn_no_mesh"])
            return {"CANCELLED"}

        if self.blocking:
            t0 = time.perf_counter()
            out = _run_pipeline(raw_parts, cfg, out_path=out_path, inspect_only=False)
            summary = _format_dfm_summary(out.get("print_rep"))
            RUNTIME_STATE["last_report"] = summary
            msg = cfg["tr"]["status_export_ok"].format(
                path=out["res"]["output_path"],
                n_tris=out["res"]["n_tris"],
                n_colors=out["res"]["n_colors"],
                elapsed=time.perf_counter() - t0,
            )
            RUNTIME_STATE["status"] = msg
            print(f"[PDBPrint] {msg}")
            self.report({"INFO"}, msg)
            return {"FINISHED"}

        cancel_flag = _CancelFlag()
        RUNTIME_STATE.update({
            "running": True,
            "progress": 5,
            "stage": cfg["tr"]["stage_clean"],
            "elapsed": 0.0,
            "error": "",
            "cancel_flag": cancel_flag,
        })
        self._state = {
            "step": 0,
            "parts": raw_parts,
            "neg_map": {},
            "p_rep": None,
            "res": None,
            "cfg": cfg,
            "out_path": out_path,
            "cancel_flag": cancel_flag,
        }
        self._t0 = time.perf_counter()
        wm = context.window_manager
        wm.progress_begin(0, 100)
        self._timer = wm.event_timer_add(0.02, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _run_next_stage(self):
        st = self._state
        cfg = st["cfg"]
        step = st["step"]
        cancel_flag = st["cancel_flag"]
        if cancel_flag.is_set():
            raise InterruptedError()

        if step == 0:
            RUNTIME_STATE["progress"] = 15
            RUNTIME_STATE["stage"] = cfg["tr"]["stage_clean"]
            parts, _ = scale_parts_to_mm(
                st["parts"],
                longest_edge_mm=cfg["size_mm"] if cfg["scale_mode"] == "longest_edge" else None,
                scale_mm_per_angstrom=cfg["scale_factor"] if cfg["scale_mode"] == "fixed_mm" else None,
                carry_colors=cfg["carry_colors"],
            )
            st["parts"] = parts
        elif step == 1:
            RUNTIME_STATE["progress"] = 30
            RUNTIME_STATE["stage"] = cfg["tr"]["stage_clean"]
            st["parts"] = process_parts(
                st["parts"],
                smooth=cfg["smooth"],
                max_flat_mm=cfg["smooth_mm"],
                remove_cavities=cfg["remove_cavities"],
            )
        elif step == 2:
            RUNTIME_STATE["progress"] = 45
            RUNTIME_STATE["stage"] = cfg["tr"]["stage_color"]
            if cfg["carry_colors"]:
                if cfg["snap_palette"] and cfg["active_palette"]:
                    st["parts"], _ = apply_color_quantization(st["parts"], target_palette_hex=cfg["active_palette"])
                elif cfg["merge_colors"]:
                    st["parts"], _ = apply_color_quantization(st["parts"], max_colors=cfg["merge_count"])
        elif step == 3:
            RUNTIME_STATE["progress"] = 60
            RUNTIME_STATE["stage"] = cfg["tr"]["stage_orient"]
            if cfg["split_enable"] or cfg["magnet_enable"]:
                spec = MagnetSpec(diam_mm=cfg["magnet_diam_mm"])
                if cfg["split_enable"]:
                    st["parts"], sites = split_parts_with_plane(st["parts"], axis=cfg["split_axis"], spec=spec)
                else:
                    sites = find_interface_magnet_sites(st["parts"], spec)
                if sites:
                    st["parts"], st["neg_map"], _ = apply_magnet_holes(st["parts"], sites, spec, engine="auto")
        elif step == 4:
            RUNTIME_STATE["progress"] = 72
            RUNTIME_STATE["stage"] = cfg["tr"]["stage_orient"]
            if cfg["auto_orient"] != "off":
                parts, rot_m, o_rep = optimize_parts_orientation(st["parts"], mode=cfg["auto_orient"])
                shift = o_rep.get("shift") if o_rep else None
                if st["neg_map"] and shift is not None:
                    shift_arr = np.asarray(shift, dtype=np.float64)
                    rot_neg = {}
                    for pidx, cavs in st["neg_map"].items():
                        rot_neg[pidx] = [
                            PartMesh(
                                name=c.name,
                                vertices=(c.vertices.astype(np.float64) @ rot_m.T - shift_arr).astype(np.float32),
                                triangles=c.triangles.copy(),
                                tri_rgb=c.tri_rgb.copy(),
                            )
                            for c in cavs
                        ]
                    st["neg_map"] = rot_neg
                st["parts"] = parts
        elif step == 5:
            RUNTIME_STATE["progress"] = 84
            RUNTIME_STATE["stage"] = cfg["tr"]["stage_dfm"]
            if cfg["print_check"]:
                st["p_rep"] = analyze_printability(st["parts"], lang=cfg["lang"])
        elif step == 6:
            RUNTIME_STATE["progress"] = 90
            RUNTIME_STATE["stage"] = cfg["tr"]["stage_write"]

            def _wcb(f):
                RUNTIME_STATE["progress"] = 85 + int(round(15.0 * f))

            st["res"] = export_parts_to_3mf(
                st["parts"],
                st["out_path"],
                slicer=cfg["slicer"],
                carry_colors=cfg["carry_colors"],
                negative_parts_map=st["neg_map"],
                progress_cb=_wcb,
                cancel_event=cancel_flag,
                app_name="Blender-PDBPrint",
            )
            RUNTIME_STATE["progress"] = 100
            return True

        st["step"] += 1
        return False

    def modal(self, context, event):
        if event.type == "ESC" and RUNTIME_STATE["cancel_flag"] is not None:
            RUNTIME_STATE["cancel_flag"].set()

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        RUNTIME_STATE["elapsed"] = time.perf_counter() - self._t0
        cfg = self._state["cfg"]
        wm = context.window_manager
        try:
            done = self._run_next_stage()
        except InterruptedError:
            wm.event_timer_remove(self._timer)
            wm.progress_end()
            RUNTIME_STATE["running"] = False
            RUNTIME_STATE["status"] = cfg["tr"]["status_cancelled"]
            self.report({"WARNING"}, RUNTIME_STATE["status"])
            return {"CANCELLED"}
        except Exception as exc:
            wm.event_timer_remove(self._timer)
            wm.progress_end()
            RUNTIME_STATE["running"] = False
            RUNTIME_STATE["status"] = cfg["tr"]["status_export_err"].format(err=str(exc))
            self.report({"ERROR"}, RUNTIME_STATE["status"])
            return {"CANCELLED"}

        wm.progress_update(RUNTIME_STATE["progress"])
        for area in getattr(context.screen, "areas", ()):
            if area.type == "VIEW_3D":
                area.tag_redraw()

        if not done:
            return {"RUNNING_MODAL"}

        wm.event_timer_remove(self._timer)
        wm.progress_end()
        RUNTIME_STATE["running"] = False

        summary = _format_dfm_summary(self._state.get("p_rep"))
        if summary:
            RUNTIME_STATE["last_report"] = summary
        res = self._state["res"]
        msg = cfg["tr"]["status_export_ok"].format(
            path=res["output_path"],
            n_tris=res["n_tris"],
            n_colors=res["n_colors"],
            elapsed=RUNTIME_STATE["elapsed"],
        )
        RUNTIME_STATE["status"] = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class PDBPRINT_OT_cancel(bpy.types.Operator):
    bl_idname = "pdbprint.cancel"
    bl_label = "Cancel Export"

    def execute(self, context):
        ev = RUNTIME_STATE.get("cancel_flag")
        if ev is not None:
            ev.set()
        return {"FINISHED"}


class PDBPRINT_OT_open_cloud(bpy.types.Operator):
    bl_idname = "pdbprint.open_cloud"
    bl_label = "Upload & Instant Quote at pdbprint.com"

    def execute(self, context):
        bpy.ops.wm.url_open(url="https://pdbprint.com")
        return {"FINISHED"}


CLASSES = (
    PDBPrintSceneProperties,
    PDBPRINT_OT_inspect_mesh,
    PDBPRINT_OT_export_3mf,
    PDBPRINT_OT_cancel,
    PDBPRINT_OT_open_cloud,
)
