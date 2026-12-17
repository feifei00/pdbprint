"""PyMOL Qt Studio Dialog for PDBPrint Multi-Color 3D Print (Native paint_color 3MF)."""

import os
import random
import sys
import threading
import time

import numpy as np

try:
    from pymol.Qt import QtWidgets, QtCore, QtGui
except ImportError:
    try:
        from PyQt6 import QtWidgets, QtCore, QtGui
    except ImportError:
        try:
            from PyQt5 import QtWidgets, QtCore, QtGui
        except ImportError:
            from PySide6 import QtWidgets, QtCore, QtGui

from . import PLUGIN_VERSION
from .core.color_quant import analyze_color_cost, apply_color_quantization
from .core.coloring import (
    RESIDUE_STRATEGIES,
    assign_homology_colors,
    evaluate_coloring_diagnostics,
    format_diagnostics_html,
)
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
from .core.prefs import DEFAULT_UI_PREFS, load_palettes, load_ui_prefs, save_ui_prefs
from .core.types import PartMesh
from .core.update_check import fetch_latest_release, should_auto_check
from .core.voxel_surface import build_fused_surface
from .pymol_adapter import (
    analyze_pymol_chains,
    apply_chain_colors,
    apply_residue_coloring_pymol,
    extract_atoms_for_fused_surface,
    extract_parts_via_wrl,
    fetch_pdb_structure,
    get_enabled_objects,
    get_loaded_objects,
    hide_low_plddt_pymol,
    selection_exists,
)

_Signal = getattr(QtCore, "Signal", None) or QtCore.pyqtSignal


def _pick_ui_font_family(lang):
    """Return a single native OS font family name (avoiding Qt5 comma-list fallback to SimSun)."""
    if sys.platform.startswith("win"):
        return "Microsoft YaHei UI" if lang == "zh" else "Segoe UI"
    if sys.platform == "darwin":
        return "PingFang SC" if lang == "zh" else "Helvetica Neue"
    return "Noto Sans CJK SC" if lang == "zh" else "Noto Sans"


class _PyMolUpdateWorker(QtCore.QThread):
    """Background worker fetching static update metadata for PyMOL-PDBPrint."""

    checked = _Signal(object, bool)

    def __init__(self, current_version, is_manual=False, parent=None):
        super().__init__(parent)
        self.current_version = current_version
        self.is_manual = bool(is_manual)

    def run(self):
        info = fetch_latest_release(
            host="pymol",
            current_version=self.current_version,
        )
        self.checked.emit(info, self.is_manual)


class _PyMolExportWorker(QtCore.QThread):
    """Non-blocking background worker for Surface Nets voxel fusion, DFM checks, and 3MF export."""

    progress = _Signal(int, str)
    finished_ok = _Signal(dict)
    failed = _Signal(str)
    cancelled = _Signal()

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job
        self.cancel_event = threading.Event()

    def request_cancel(self):
        self.cancel_event.set()

    def run(self):
        try:
            job = self.job
            tr = job["tr"]
            t0 = time.perf_counter()

            raw_parts = list(job.get("pre_parts") or [])
            atom_groups = job.get("atom_groups") or []

            if atom_groups:
                n_grp = len(atom_groups)
                raw_parts = []
                for idx, (pname, coords, radii, rgb) in enumerate(atom_groups):
                    if self.cancel_event.is_set():
                        raise InterruptedError()

                    def _vox_cb(f, i=idx):
                        pct = 5 + int(round(35.0 * (i + f) / max(1, n_grp)))
                        self.progress.emit(pct, tr["pymol_stage_voxel"])

                    mesh = build_fused_surface(
                        coords,
                        radii,
                        rgb,
                        grid_spacing=job["grid_spacing"],
                        probe_radius=job["probe_radius"],
                        smooth_iters=job["smooth_iters"],
                        name=pname,
                        progress_cb=_vox_cb,
                        cancel_event=self.cancel_event,
                    )
                    if len(mesh.triangles) > 0:
                        raw_parts.append(mesh)

            if not raw_parts:
                raise ValueError(tr["warn_no_mesh"])

            parts, _ = scale_parts_to_mm(
                raw_parts,
                longest_edge_mm=job["longest_edge_mm"],
                scale_mm_per_angstrom=job["scale_mm_per_angstrom"],
                carry_colors=job["carry_colors"],
            )

            self.progress.emit(45, tr["stage_clean"])
            parts = process_parts(
                parts,
                smooth=job["smooth"],
                max_flat_mm=job["max_flat_mm"],
                remove_cavities=job["remove_cavities"],
            )
            if self.cancel_event.is_set():
                raise InterruptedError()

            self.progress.emit(58, tr["stage_color"])
            if job["carry_colors"]:
                if job["snap_palette"] and job["active_palette"]:
                    parts, _ = apply_color_quantization(parts, target_palette_hex=job["active_palette"])
                elif job["merge_colors"] is not None:
                    parts, _ = apply_color_quantization(parts, max_colors=job["merge_colors"])

            if self.cancel_event.is_set():
                raise InterruptedError()

            mode = job["mode"]
            if mode == "inspect":
                self.progress.emit(78, tr["stage_dfm"])
                print_rep = analyze_printability(parts, lang=job["lang"])
                cost_rep = analyze_color_cost(parts, lang=job["lang"])
                self.progress.emit(100, tr["status_preview_ok"].format(
                    n_tris=print_rep.get("triangles", 0),
                    n_colors=cost_rep.get("n_colors", 0),
                    boundary=print_rep.get("boundary_edges", 0),
                ))
                self.finished_ok.emit({
                    "mode": "inspect",
                    "print_rep": print_rep,
                    "cost_rep": cost_rep,
                    "elapsed": time.perf_counter() - t0,
                })
                return

            neg_map = {}
            mag_rep = None
            if job["split_enable"] or job["magnet_enable"]:
                self.progress.emit(68, tr["stage_orient"])
                mag_spec = job["mag_spec"]
                if job["split_enable"]:
                    parts, sites = split_parts_with_plane(
                        parts,
                        axis=job["split_axis"],
                        offset_mm=job["split_offset"],
                        spec=mag_spec,
                    )
                else:
                    sites = find_interface_magnet_sites(parts, mag_spec)
                if sites:
                    parts, neg_map, mag_rep = apply_magnet_holes(
                        parts,
                        sites,
                        mag_spec,
                        engine=job["magnet_engine"],
                    )

            orient_rep = None
            if job["orient_mode"] != "off":
                self.progress.emit(75, tr["stage_orient"])
                parts, rot_m, orient_rep = optimize_parts_orientation(parts, mode=job["orient_mode"])
                shift = orient_rep.get("shift") if orient_rep else None
                if neg_map and shift is not None:
                    shift_arr = np.asarray(shift, dtype=np.float64)
                    rot_neg = {}
                    for pidx, cavs in neg_map.items():
                        rot_cavs = []
                        for cav in cavs:
                            rv = (cav.vertices.astype(np.float64) @ rot_m.T - shift_arr).astype(np.float32)
                            rot_cavs.append(PartMesh(
                                name=cav.name,
                                vertices=rv,
                                triangles=cav.triangles.copy(),
                                tri_rgb=cav.tri_rgb.copy(),
                            ))
                        rot_neg[pidx] = rot_cavs
                    neg_map = rot_neg

            print_rep = None
            if job["print_check"]:
                self.progress.emit(82, tr["stage_dfm"])
                print_rep = analyze_printability(parts, lang=job["lang"])

            if self.cancel_event.is_set():
                raise InterruptedError()

            def _write_cb(frac):
                self.progress.emit(85 + int(round(15.0 * frac)), tr["stage_write"])

            res = export_parts_to_3mf(
                parts,
                job["out_path"],
                slicer=job["slicer"],
                carry_colors=job["carry_colors"],
                negative_parts_map=neg_map,
                progress_cb=_write_cb,
                cancel_event=self.cancel_event,
                app_name="PyMOL-PDBPrint",
            )
            self.progress.emit(100, tr["stage_write"])
            self.finished_ok.emit({
                "mode": "export",
                "res": res,
                "print_rep": print_rep,
                "mag_rep": mag_rep,
                "orient_rep": orient_rep,
                "elapsed": time.perf_counter() - t0,
            })
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class PDBPrintPyMolDialog(QtWidgets.QDialog):
    """Unified Studio Dialog for PyMOL-PDBPrint."""

    def __init__(self, cmd_proxy=None, parent=None):
        super().__init__(parent)
        self.cmd_proxy = cmd_proxy
        self.prefs = load_ui_prefs()
        self.palettes = load_palettes()
        self.lang = self.prefs.get("lang", "zh")
        if self.lang not in I18N:
            self.lang = "zh"

        self.chain_hex = {}
        self.groups = {}
        self.valid_chains = []
        self._last_analysis = None
        self._last_diag = None
        self._last_stats_mode = "actual"
        self._loading_ui = True
        self._worker = None
        self._update_worker = None
        self._pending_update_info = None
        self._app_version = PLUGIN_VERSION
        self._job_start_ts = 0.0
        self._job_status_base = ""
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._tick_elapsed)

        self.setMinimumWidth(820)
        self.setMinimumHeight(700)
        self.resize(900, 860)
        self._build_ui()
        self._apply_theme_font()
        self._apply_i18n()
        self._load_prefs_to_ui()
        self._loading_ui = False
        self.refresh_objects()
        QtCore.QTimer.singleShot(2000, self._maybe_auto_check_updates)

    def _tr(self):
        return I18N[self.lang]

    def _apply_theme_font(self):
        """Apply single-family anti-aliased QFont and point-based QSS matching Windows HiDPI."""
        fam = _pick_ui_font_family(self.lang)
        qfont = QtGui.QFont(fam, 10)
        strat_enum = getattr(QtGui.QFont, "StyleStrategy", QtGui.QFont)
        prefer_aa = getattr(strat_enum, "PreferAntialias", None)
        if prefer_aa is not None:
            qfont.setStyleStrategy(prefer_aa)
        self.setFont(qfont)
        self.setStyleSheet(
            f"""
            QDialog, QWidget {{
                font-family: "{fam}";
                font-size: 10pt;
                color: #1E293B;
            }}
            QDialog {{
                background: #F8FAFC;
            }}
            QGroupBox {{
                font-family: "{fam}";
                font-size: 10pt;
                font-weight: bold;
                color: #0F172A;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                margin-top: 12px;
                padding: 12px 10px 8px 10px;
                background: #FFFFFF;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
            }}
            QLabel, QCheckBox, QRadioButton {{
                font-family: "{fam}";
                font-size: 10pt;
                color: #1E293B;
                background: transparent;
            }}
            QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
                font-family: "{fam}";
                font-size: 10pt;
                min-height: 28px;
                padding: 2px 6px;
            }}
            QPushButton {{
                font-family: "{fam}";
                font-size: 10pt;
                min-height: 30px;
                padding: 4px 10px;
                border-radius: 4px;
            }}
            """
        )
        self.lbl_header.setStyleSheet(
            f'font-family: "{fam}"; font-size: 13pt; font-weight: bold; color: #0F172A;'
        )
        self.lbl_version.setStyleSheet(
            f'font-family: "{fam}"; font-size: 9pt; font-weight: bold; '
            "color: #334155; background: #E2E8F0; padding: 2px 8px; border-radius: 10px;"
        )
        self.lbl_stats.setStyleSheet(
            f'font-family: "{fam}"; background:#1E293B; color:#F8FAFC; padding:10px 12px; '
            'border-radius:6px; font-size:10pt;'
        )
        self.txt_report.setStyleSheet(
            f'font-family: "{fam}"; font-size: 9.5pt; background: #FFFFFF; border: 1px solid #CBD5E1; '
            'border-radius: 5px; padding: 5px;'
        )
        self.lbl_status.setStyleSheet(f'font-family: "{fam}"; font-size: 9.5pt; color: #334155;')
        self.update_banner.setStyleSheet(
            "QFrame { background-color: #ECFDF5; border: 1px solid #34D399; border-radius: 6px; }"
        )
        self.lbl_update_msg.setStyleSheet(
            f'font-family: "{fam}"; font-size: 9.5pt; font-weight: bold; color: #065F46; background: transparent; border: none;'
        )
        self.btn_upgrade_now.setStyleSheet(
            f'font-family: "{fam}"; font-size: 9.5pt; font-weight: bold; background-color: #059669; '
            "color: #FFFFFF; padding: 4px 10px; border-radius: 4px;"
        )
        self.btn_dismiss_update.setStyleSheet(
            f'font-family: "{fam}"; font-size: 9.5pt; color: #047857; padding: 4px 8px;'
        )
        self.chk_auto_update.setStyleSheet(
            f'font-family: "{fam}"; font-size: 9pt; color: #64748B; background: transparent;'
        )

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Header
        top = QtWidgets.QHBoxLayout()
        self.lbl_header = QtWidgets.QLabel()
        self.lbl_header.setStyleSheet("font-size: 17px; font-weight: bold; color: #0F172A;")
        self.lbl_version = QtWidgets.QLabel(f"v{self._app_version}")
        top.addWidget(self.lbl_header)
        top.addWidget(self.lbl_version)
        top.addStretch(1)
        self.lbl_lang = QtWidgets.QLabel()
        self.cmb_lang = QtWidgets.QComboBox()
        self.cmb_lang.addItem("中文", "zh")
        self.cmb_lang.addItem("English", "en")
        self.cmb_lang.currentIndexChanged.connect(self._on_lang_changed)
        self.btn_check_update = QtWidgets.QPushButton()
        self.btn_check_update.clicked.connect(lambda: self._start_update_check(manual=True))
        self.btn_reset = QtWidgets.QPushButton()
        self.btn_reset.clicked.connect(self._reset_defaults)
        top.addWidget(self.lbl_lang)
        top.addWidget(self.cmb_lang)
        top.addWidget(self.btn_check_update)
        top.addWidget(self.btn_reset)
        root.addLayout(top)

        self.update_banner = QtWidgets.QFrame()
        ub_lay = QtWidgets.QHBoxLayout(self.update_banner)
        ub_lay.setContentsMargins(10, 6, 10, 6)
        self.lbl_update_msg = QtWidgets.QLabel()
        self.lbl_update_msg.setWordWrap(True)
        self.btn_upgrade_now = QtWidgets.QPushButton()
        self.btn_upgrade_now.clicked.connect(self._on_upgrade_clicked)
        self.btn_dismiss_update = QtWidgets.QPushButton()
        self.btn_dismiss_update.setFlat(True)
        self.btn_dismiss_update.clicked.connect(self._on_dismiss_update)
        ub_lay.addWidget(self.lbl_update_msg, 1)
        ub_lay.addWidget(self.btn_upgrade_now)
        ub_lay.addWidget(self.btn_dismiss_update)
        self.update_banner.hide()
        root.addWidget(self.update_banner)

        # Scrollable container for Steps 1–3 so nothing ever clips or squishes
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        no_frame = getattr(QtWidgets.QFrame, "Shape", QtWidgets.QFrame).NoFrame
        scroll.setFrameShape(no_frame)
        body_w = QtWidgets.QWidget()
        body_lay = QtWidgets.QVBoxLayout(body_w)
        body_lay.setContentsMargins(2, 2, 6, 2)
        body_lay.setSpacing(10)
        scroll.setWidget(body_w)
        root.addWidget(scroll, 1)

        # Step 1: Object + Palette + Coloring
        self.grp_step1 = QtWidgets.QGroupBox()
        s1_lay = QtWidgets.QVBoxLayout(self.grp_step1)
        s1_lay.setSpacing(7)

        obj_row = QtWidgets.QHBoxLayout()
        self.lbl_obj = QtWidgets.QLabel()
        self.cmb_obj = QtWidgets.QComboBox()
        self.cmb_obj.setEditable(True)
        self.cmb_obj.setMinimumWidth(160)
        self.btn_refresh_obj = QtWidgets.QPushButton("↻")
        self.btn_refresh_obj.setFixedWidth(34)
        self.btn_refresh_obj.clicked.connect(self.refresh_objects)
        self.txt_fetch = QtWidgets.QLineEdit()
        self.txt_fetch.setMaximumWidth(170)
        self.btn_fetch = QtWidgets.QPushButton()
        self.btn_fetch.clicked.connect(self._fetch_pdb)
        obj_row.addWidget(self.lbl_obj)
        obj_row.addWidget(self.cmb_obj, 1)
        obj_row.addWidget(self.btn_refresh_obj)
        obj_row.addWidget(self.txt_fetch)
        obj_row.addWidget(self.btn_fetch)
        s1_lay.addLayout(obj_row)

        pal_row = QtWidgets.QHBoxLayout()
        self.lbl_scheme = QtWidgets.QLabel()
        self.cmb_palette = QtWidgets.QComboBox()
        self.cmb_palette.currentIndexChanged.connect(self._on_palette_changed)
        self.lbl_color_cnt = QtWidgets.QLabel()
        self.spn_color_cnt = QtWidgets.QSpinBox()
        self.spn_color_cnt.setRange(2, 15)
        self.spn_color_cnt.valueChanged.connect(self._on_color_cnt_changed)
        pal_row.addWidget(self.lbl_scheme)
        pal_row.addWidget(self.cmb_palette, 1)
        pal_row.addWidget(self.lbl_color_cnt)
        pal_row.addWidget(self.spn_color_cnt)
        s1_lay.addLayout(pal_row)

        swatch_host = QtWidgets.QWidget()
        self.swatch_grid = QtWidgets.QGridLayout(swatch_host)
        self.swatch_grid.setContentsMargins(0, 2, 0, 2)
        self.swatch_grid.setSpacing(6)
        s1_lay.addWidget(swatch_host)
        self.swatch_btns = []

        strat_row = QtWidgets.QHBoxLayout()
        self.lbl_strat = QtWidgets.QLabel()
        self.cmb_strat = QtWidgets.QComboBox()
        for key in (
            "strict_neighbor_entity",
            "entity_graph",
            "entity_shades",
            "graph",
            "secondary_structure",
            "plddt_confidence",
        ):
            self.cmb_strat.addItem(key, key)
        self.cmb_strat.currentIndexChanged.connect(self._preview_cached_coloring)
        self.btn_apply_col = QtWidgets.QPushButton()
        self.btn_apply_col.setStyleSheet(
            "background:#0F766E; color:white; font-weight:bold; padding:5px 14px;"
        )
        self.btn_apply_col.clicked.connect(self._apply_coloring)
        self.btn_shuffle = QtWidgets.QPushButton()
        self.btn_shuffle.clicked.connect(self._shuffle_coloring)
        strat_row.addWidget(self.lbl_strat)
        strat_row.addWidget(self.cmb_strat, 1)
        strat_row.addWidget(self.btn_apply_col)
        strat_row.addWidget(self.btn_shuffle)
        s1_lay.addLayout(strat_row)

        self.lbl_stats = QtWidgets.QLabel()
        self.lbl_stats.setWordWrap(True)
        self.lbl_stats.setStyleSheet(
            "background:#1E293B; color:#E2E8F0; padding:8px 10px; border-radius:6px; font-size:12px;"
        )
        s1_lay.addWidget(self.lbl_stats)
        body_lay.addWidget(self.grp_step1)

        # Step 2: Geometry Source
        self.grp_step2 = QtWidgets.QGroupBox()
        s2_lay = QtWidgets.QVBoxLayout(self.grp_step2)
        s2_lay.setSpacing(6)

        self.rad_fused = QtWidgets.QRadioButton()
        self.rad_wrl = QtWidgets.QRadioButton()
        self.rad_fused.setChecked(True)
        s2_lay.addWidget(self.rad_fused)

        vox_row = QtWidgets.QHBoxLayout()
        vox_row.addSpacing(20)
        self.lbl_grid = QtWidgets.QLabel()
        self.spn_grid = QtWidgets.QDoubleSpinBox()
        self.spn_grid.setRange(0.25, 3.0)
        self.spn_grid.setSingleStep(0.05)
        self.lbl_probe = QtWidgets.QLabel()
        self.spn_probe = QtWidgets.QDoubleSpinBox()
        self.spn_probe.setRange(0.0, 4.0)
        self.spn_probe.setSingleStep(0.1)
        self.lbl_smooth_it = QtWidgets.QLabel()
        self.spn_smooth_it = QtWidgets.QSpinBox()
        self.spn_smooth_it.setRange(0, 8)
        vox_row.addWidget(self.lbl_grid)
        vox_row.addWidget(self.spn_grid)
        vox_row.addWidget(self.lbl_probe)
        vox_row.addWidget(self.spn_probe)
        vox_row.addWidget(self.lbl_smooth_it)
        vox_row.addWidget(self.spn_smooth_it)
        vox_row.addStretch(1)
        s2_lay.addLayout(vox_row)

        plddt_row = QtWidgets.QHBoxLayout()
        plddt_row.addSpacing(20)
        self.chk_plddt = QtWidgets.QCheckBox()
        self.spn_plddt = QtWidgets.QDoubleSpinBox()
        self.spn_plddt.setRange(10.0, 95.0)
        self.spn_plddt.setSingleStep(5.0)
        plddt_row.addWidget(self.chk_plddt)
        plddt_row.addWidget(self.spn_plddt)
        plddt_row.addStretch(1)
        s2_lay.addLayout(plddt_row)

        s2_lay.addWidget(self.rad_wrl)
        body_lay.addWidget(self.grp_step2)

        # Step 3: Print Export, Magnets & Inspection
        self.grp_step3 = QtWidgets.QGroupBox()
        s3_lay = QtWidgets.QVBoxLayout(self.grp_step3)
        s3_lay.setSpacing(6)

        size_row = QtWidgets.QHBoxLayout()
        self.rad_edge = QtWidgets.QRadioButton()
        self.spn_edge = QtWidgets.QDoubleSpinBox()
        self.spn_edge.setRange(10.0, 500.0)
        self.spn_edge.setSingleStep(10.0)
        self.rad_scale = QtWidgets.QRadioButton()
        self.spn_scale = QtWidgets.QDoubleSpinBox()
        self.spn_scale.setRange(0.1, 20.0)
        self.spn_scale.setSingleStep(0.1)
        size_row.addWidget(self.rad_edge)
        size_row.addWidget(self.spn_edge)
        size_row.addWidget(self.rad_scale)
        size_row.addWidget(self.spn_scale)
        size_row.addStretch(1)
        s3_lay.addLayout(size_row)

        mesh_row = QtWidgets.QHBoxLayout()
        self.chk_smooth = QtWidgets.QCheckBox()
        self.spn_smooth_mm = QtWidgets.QDoubleSpinBox()
        self.spn_smooth_mm.setRange(0.01, 1.0)
        self.spn_smooth_mm.setSingleStep(0.02)
        self.chk_cavities = QtWidgets.QCheckBox()
        mesh_row.addWidget(self.chk_smooth)
        mesh_row.addWidget(self.spn_smooth_mm)
        mesh_row.addWidget(self.chk_cavities)
        mesh_row.addStretch(1)
        s3_lay.addLayout(mesh_row)

        col_row1 = QtWidgets.QHBoxLayout()
        self.chk_colors = QtWidgets.QCheckBox()
        self.chk_merge = QtWidgets.QCheckBox()
        self.spn_merge = QtWidgets.QSpinBox()
        self.spn_merge.setRange(2, 15)
        col_row1.addWidget(self.chk_colors)
        col_row1.addWidget(self.chk_merge)
        col_row1.addWidget(self.spn_merge)
        col_row1.addStretch(1)
        s3_lay.addLayout(col_row1)

        col_row2 = QtWidgets.QHBoxLayout()
        col_row2.addSpacing(20)
        self.chk_snap = QtWidgets.QCheckBox()
        col_row2.addWidget(self.chk_snap)
        col_row2.addStretch(1)
        s3_lay.addLayout(col_row2)

        mag_row1 = QtWidgets.QHBoxLayout()
        self.chk_magnet = QtWidgets.QCheckBox()
        mag_row1.addWidget(self.chk_magnet)
        mag_row1.addStretch(1)
        s3_lay.addLayout(mag_row1)

        mag_row2 = QtWidgets.QHBoxLayout()
        self.chk_split = QtWidgets.QCheckBox()
        self.cmb_split_axis = QtWidgets.QComboBox()
        self.cmb_split_axis.addItems(["X", "Y", "Z"])
        self.spn_mag_d = QtWidgets.QDoubleSpinBox()
        self.spn_mag_d.setRange(2.0, 12.0)
        self.spn_mag_d.setPrefix("Ø ")
        self.spn_mag_d.setSuffix(" mm")
        mag_row2.addWidget(self.chk_split)
        mag_row2.addWidget(self.cmb_split_axis)
        mag_row2.addWidget(self.spn_mag_d)
        mag_row2.addStretch(1)
        s3_lay.addLayout(mag_row2)

        opt_grid = QtWidgets.QGridLayout()
        opt_grid.setSpacing(6)
        self.lbl_parts = QtWidgets.QLabel()
        self.cmb_parts = QtWidgets.QComboBox()
        self.cmb_parts.addItem("single", "single")
        self.cmb_parts.addItem("per_chain", "per_chain")
        self.lbl_orient = QtWidgets.QLabel()
        self.cmb_orient = QtWidgets.QComboBox()
        for ok in ("off", "min_toolchanges", "min_support"):
            self.cmb_orient.addItem(ok, ok)
        self.lbl_slicer = QtWidgets.QLabel()
        self.cmb_slicer = QtWidgets.QComboBox()
        for sk in ("bambu", "prusa", "standard"):
            self.cmb_slicer.addItem(sk, sk)
        opt_grid.addWidget(self.lbl_parts, 0, 0)
        opt_grid.addWidget(self.cmb_parts, 0, 1)
        opt_grid.addWidget(self.lbl_orient, 0, 2)
        opt_grid.addWidget(self.cmb_orient, 0, 3)
        opt_grid.addWidget(self.lbl_slicer, 1, 0)
        opt_grid.addWidget(self.cmb_slicer, 1, 1, 1, 3)
        opt_grid.setColumnStretch(1, 1)
        opt_grid.setColumnStretch(3, 1)
        s3_lay.addLayout(opt_grid)

        dir_row = QtWidgets.QHBoxLayout()
        self.lbl_dir = QtWidgets.QLabel()
        self.txt_dir = QtWidgets.QLineEdit()
        self.btn_browse = QtWidgets.QPushButton()
        self.btn_browse.clicked.connect(self._browse_dir)
        self.chk_dfm = QtWidgets.QCheckBox()
        dir_row.addWidget(self.lbl_dir)
        dir_row.addWidget(self.txt_dir, 1)
        dir_row.addWidget(self.btn_browse)
        dir_row.addWidget(self.chk_dfm)
        s3_lay.addLayout(dir_row)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_inspect = QtWidgets.QPushButton()
        self.btn_inspect.setMinimumHeight(34)
        self.btn_inspect.clicked.connect(self._inspect_mesh)
        self.btn_export = QtWidgets.QPushButton()
        self.btn_export.setMinimumHeight(34)
        self.btn_export.setStyleSheet(
            "background-color: #059669; color: white; font-weight: bold; padding: 6px 14px; border-radius: 5px;"
        )
        self.btn_export.clicked.connect(self._export_3mf)
        self.btn_one_click = QtWidgets.QPushButton()
        self.btn_one_click.setMinimumHeight(34)
        self.btn_one_click.setStyleSheet(
            "background-color: #0284C7; color: white; font-weight: bold; padding: 6px 14px; border-radius: 5px;"
        )
        self.btn_one_click.clicked.connect(self._one_click_workflow)
        btn_row.addWidget(self.btn_inspect, 1)
        btn_row.addWidget(self.btn_export, 1)
        btn_row.addWidget(self.btn_one_click, 1)
        s3_lay.addLayout(btn_row)

        self.btn_cloud = QtWidgets.QPushButton()
        self.btn_cloud.setMinimumHeight(32)
        self.btn_cloud.setStyleSheet(
            "background-color: #4F46E5; color: white; font-weight: bold; padding: 6px; border-radius: 5px;"
        )
        self.btn_cloud.clicked.connect(self._open_pdbprint_cloud)
        s3_lay.addWidget(self.btn_cloud)
        body_lay.addWidget(self.grp_step3)

        # Log / Inspection report box (compact & readable)
        self.txt_report = QtWidgets.QTextBrowser()
        self.txt_report.setMaximumHeight(110)
        self.txt_report.setStyleSheet(
            "font-size: 12px; background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 5px; padding: 4px;"
        )
        root.addWidget(self.txt_report)

        # Bottom Progress + Cancel bar
        prog_row = QtWidgets.QHBoxLayout()
        self.lbl_status = QtWidgets.QLabel()
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("font-size: 12px; color: #334155;")
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximumWidth(220)
        self.progress_bar.setVisible(False)
        self.btn_cancel = QtWidgets.QPushButton()
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel_worker)
        self.chk_auto_update = QtWidgets.QCheckBox()
        self.chk_auto_update.toggled.connect(self._on_auto_update_toggled)
        prog_row.addWidget(self.lbl_status, 1)
        prog_row.addWidget(self.progress_bar)
        prog_row.addWidget(self.btn_cancel)
        prog_row.addWidget(self.chk_auto_update)
        root.addLayout(prog_row)

    def _populate_palette_combo(self, selected_name=None):
        self.cmb_palette.blockSignals(True)
        self.cmb_palette.clear()
        for name in self.palettes:
            self.cmb_palette.addItem(name, name)
        idx = self.cmb_palette.findData(selected_name) if selected_name else 0
        self.cmb_palette.setCurrentIndex(max(0, idx))
        self.cmb_palette.blockSignals(False)
        self._refresh_swatches()

    def _active_palette_colors(self):
        name = self.cmb_palette.currentData()
        pal = list(self.palettes.get(name, []))
        cnt = int(self.spn_color_cnt.value())
        if len(pal) < cnt:
            fallback = ["#3B7EA1", "#E8C56E", "#C84B4B", "#7A9E7E", "#8338EC", "#F4A261", "#6C757D", "#EFECE6"]
            while len(pal) < cnt:
                pal.append(fallback[len(pal) % len(fallback)])
        return pal[:cnt]

    def _on_color_cnt_changed(self):
        self._refresh_swatches()
        self._preview_cached_coloring()

    def _refresh_swatches(self):
        while self.swatch_grid.count():
            item = self.swatch_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.swatch_btns.clear()
        colors = self._active_palette_colors()
        cols = 5 if len(colors) <= 10 else 8
        fam = _pick_ui_font_family(self.lang)
        for idx, hx in enumerate(colors):
            c = QtGui.QColor(hx)
            lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
            fg = "#111111" if lum > 140 else "#FFFFFF"
            btn = QtWidgets.QPushButton(f"{idx + 1} · {hx}")
            btn.setMinimumHeight(32)
            btn.setStyleSheet(
                f'font-family: "{fam}"; background-color: {hx}; color: {fg}; font-size: 9pt; '
                "font-weight: bold; padding: 3px 6px; border: 1px solid #475569; border-radius: 4px;"
            )
            btn.clicked.connect(lambda _=False, i=idx: self._pick_slot_color(i))
            self.swatch_grid.addWidget(btn, idx // cols, idx % cols)
            self.swatch_btns.append(btn)

    def _pick_slot_color(self, slot_idx):
        name = self.cmb_palette.currentData()
        colors = list(self.palettes.get(name, []))
        if slot_idx >= len(colors):
            return
        cur = QtGui.QColor(colors[slot_idx])
        picked = QtWidgets.QColorDialog.getColor(cur, self, self._tr()["pick_slot_title"].format(n=slot_idx + 1))
        if picked.isValid():
            colors[slot_idx] = picked.name().upper()
            self.palettes[name] = colors
            self._refresh_swatches()
            self._preview_cached_coloring()

    def _on_palette_changed(self):
        self._refresh_swatches()
        self._preview_cached_coloring()

    def _on_lang_changed(self):
        self.lang = self.cmb_lang.currentData() or "zh"
        self.prefs["lang"] = self.lang
        save_ui_prefs(self.prefs)
        self._apply_theme_font()
        self._refresh_swatches()
        self._apply_i18n()

    def _apply_i18n(self):
        tr = self._tr()
        self.setWindowTitle(f"{tr['pymol_title']} · v{self._app_version}")
        self.lbl_header.setText(tr["header_title"])
        self.lbl_version.setText(f"v{self._app_version}")
        self.lbl_lang.setText(tr["lang_label"])
        self.btn_check_update.setText(tr["btn_check_update"])
        self.btn_reset.setText(tr["btn_reset"])
        self.chk_auto_update.setText(tr["chk_auto_update"])
        self.btn_upgrade_now.setText(tr["btn_upgrade_now"])
        self.btn_dismiss_update.setText(tr["btn_dismiss_update"])
        if self._pending_update_info:
            self._refresh_update_banner_text()

        self.grp_step1.setTitle(tr["box_strat"])
        self.lbl_obj.setText(tr["pymol_obj_selector"])
        self.txt_fetch.setPlaceholderText(tr["pymol_fetch_placeholder"])
        self.btn_fetch.setText(tr["pymol_btn_fetch"])
        self.lbl_scheme.setText(tr["lbl_scheme"])
        self.lbl_color_cnt.setText(tr["lbl_color_count"])
        self.lbl_strat.setText(tr["lbl_strategy"])
        strat_keys = [
            "strict_neighbor_entity",
            "entity_graph",
            "entity_shades",
            "graph",
            "secondary_structure",
            "plddt_confidence",
        ]
        self.cmb_strat.blockSignals(True)
        for i, k in enumerate(strat_keys):
            self.cmb_strat.setItemText(i, tr[f"strat_{k}"])
        self.cmb_strat.blockSignals(False)
        self.btn_apply_col.setText(tr["btn_apply_color"])
        self.btn_shuffle.setText(tr["btn_shuffle"])
        if self._last_diag is not None and self.chain_hex:
            self._render_stats_card(self.chain_hex, self._last_diag, mode=self._last_stats_mode)
        elif not self.chain_hex:
            self.lbl_stats.setText(tr["stats_empty"])

        self.grp_step2.setTitle(tr["pymol_mode_label"])
        self.rad_fused.setText(tr["pymol_mode_fused"])
        self.rad_wrl.setText(tr["pymol_mode_wrl"])
        self.lbl_grid.setText(tr["pymol_grid_res"])
        self.lbl_probe.setText(tr["pymol_probe_radius"])
        self.lbl_smooth_it.setText(tr["pymol_smooth_iters"])
        self.chk_plddt.setText(tr["pymol_plddt_trim"])

        self.grp_step3.setTitle(tr["pymol_box_export"])
        self.rad_edge.setText(tr["radio_longest_edge"])
        self.rad_scale.setText(tr["radio_scale"])
        self.chk_smooth.setText(tr["chk_smooth"])
        self.chk_cavities.setText(tr["chk_remove_cavities"])
        self.chk_colors.setText(tr["chk_carry_colors"])
        self.chk_merge.setText(tr["chk_merge_colors"])
        self.chk_snap.setText(tr["chk_snap_palette"])
        self.chk_magnet.setText(tr["chk_magnet_enable"])
        self.chk_split.setText(tr["chk_split_enable"])
        self.lbl_parts.setText(tr["lbl_parts_mode"])
        self.cmb_parts.setItemText(0, tr["parts_single"])
        self.cmb_parts.setItemText(1, tr["parts_per_chain"])
        self.lbl_slicer.setText(tr["lbl_slicer_mode"])
        self.cmb_slicer.setItemText(0, tr["slicer_bambu"])
        self.cmb_slicer.setItemText(1, tr["slicer_prusa"])
        self.cmb_slicer.setItemText(2, tr["slicer_standard"])
        self.lbl_orient.setText(tr["lbl_auto_orient"])
        self.cmb_orient.setItemText(0, tr["orient_off"])
        self.cmb_orient.setItemText(1, tr["orient_min_toolchanges"])
        self.cmb_orient.setItemText(2, tr["orient_min_support"])
        self.lbl_dir.setText(tr["lbl_export_dir"])
        self.btn_browse.setText(tr["btn_browse"])
        self.chk_dfm.setText("DFM")
        self.btn_inspect.setText(tr["btn_preview_cost"])
        self.btn_export.setText(tr["btn_export_3mf"])
        self.btn_one_click.setText(tr["btn_one_click"])
        self.btn_cloud.setText(tr["btn_order_pdbprint"])
        self.btn_cancel.setText(tr["btn_cancel"])
        if not self._is_busy():
            self.lbl_status.setText(tr["status_ready"])

    def _load_prefs_to_ui(self):
        p = self.prefs
        self.cmb_lang.blockSignals(True)
        li = self.cmb_lang.findData(self.lang)
        if li >= 0:
            self.cmb_lang.setCurrentIndex(li)
        self.cmb_lang.blockSignals(False)

        self.spn_color_cnt.setValue(int(p.get("color_count", 8)))
        self._populate_palette_combo(p.get("palette_name"))
        si = self.cmb_strat.findData(p.get("strategy", "strict_neighbor_entity"))
        if si >= 0:
            self.cmb_strat.setCurrentIndex(si)

        if p.get("pymol_mode", "fused") == "wrl":
            self.rad_wrl.setChecked(True)
        else:
            self.rad_fused.setChecked(True)
        self.spn_grid.setValue(float(p.get("pymol_grid", 0.65)))
        self.spn_probe.setValue(float(p.get("pymol_probe", 1.4)))
        self.spn_smooth_it.setValue(int(p.get("pymol_smooth_iters", 3)))
        self.chk_plddt.setChecked(bool(p.get("pymol_plddt_trim", False)))
        self.spn_plddt.setValue(float(p.get("pymol_plddt_cutoff", 70.0)))

        if p.get("export_longest_edge", True):
            self.rad_edge.setChecked(True)
        else:
            self.rad_scale.setChecked(True)
        self.spn_edge.setValue(float(p.get("export_size_mm", 120.0)))
        self.spn_scale.setValue(float(p.get("export_scale", 1.0)))
        self.chk_smooth.setChecked(bool(p.get("export_smooth", True)))
        self.spn_smooth_mm.setValue(float(p.get("export_smooth_mm", 0.05)))
        self.chk_cavities.setChecked(bool(p.get("export_remove_cavities", True)))
        self.chk_colors.setChecked(bool(p.get("export_colors", True)))
        self.chk_merge.setChecked(bool(p.get("export_merge", False)))
        self.spn_merge.setValue(int(p.get("export_merge_count", 8)))
        self.chk_snap.setChecked(bool(p.get("export_snap_palette", False)))
        self.chk_magnet.setChecked(bool(p.get("magnet_enable", False)))
        self.chk_split.setChecked(bool(p.get("split_enable", False)))
        self.spn_mag_d.setValue(float(p.get("magnet_diam_mm", 4.0)))
        self.txt_dir.setText(p.get("export_dir", os.path.expanduser("~/Desktop")))
        self.chk_dfm.setChecked(bool(p.get("export_check", True)))
        self.chk_auto_update.blockSignals(True)
        self.chk_auto_update.setChecked(bool(p.get("auto_check_updates", True)))
        self.chk_auto_update.blockSignals(False)

    def _save_ui_to_prefs(self):
        self.prefs.update({
            "lang": self.lang,
            "palette_name": self.cmb_palette.currentData(),
            "color_count": int(self.spn_color_cnt.value()),
            "strategy": self.cmb_strat.currentData(),
            "pymol_mode": "wrl" if self.rad_wrl.isChecked() else "fused",
            "pymol_grid": float(self.spn_grid.value()),
            "pymol_probe": float(self.spn_probe.value()),
            "pymol_smooth_iters": int(self.spn_smooth_it.value()),
            "pymol_plddt_trim": bool(self.chk_plddt.isChecked()),
            "pymol_plddt_cutoff": float(self.spn_plddt.value()),
            "export_longest_edge": bool(self.rad_edge.isChecked()),
            "export_size_mm": float(self.spn_edge.value()),
            "export_scale": float(self.spn_scale.value()),
            "export_smooth": bool(self.chk_smooth.isChecked()),
            "export_smooth_mm": float(self.spn_smooth_mm.value()),
            "export_remove_cavities": bool(self.chk_cavities.isChecked()),
            "export_colors": bool(self.chk_colors.isChecked()),
            "export_merge": bool(self.chk_merge.isChecked()),
            "export_merge_count": int(self.spn_merge.value()),
            "export_snap_palette": bool(self.chk_snap.isChecked()),
            "magnet_enable": bool(self.chk_magnet.isChecked()),
            "split_enable": bool(self.chk_split.isChecked()),
            "magnet_diam_mm": float(self.spn_mag_d.value()),
            "export_dir": self.txt_dir.text().strip(),
            "export_slicer": self.cmb_slicer.currentData(),
            "export_auto_orient": self.cmb_orient.currentData(),
            "export_check": bool(self.chk_dfm.isChecked()),
            "auto_check_updates": bool(self.chk_auto_update.isChecked()),
        })
        save_ui_prefs(self.prefs)

    def _reset_defaults(self):
        self.prefs = dict(DEFAULT_UI_PREFS)
        self.prefs["lang"] = self.lang
        save_ui_prefs(self.prefs)
        self._load_prefs_to_ui()
        self.lbl_status.setText(self._tr()["status_reset"])

    def refresh_objects(self):
        cur = self.cmb_obj.currentText().strip()
        objs = get_loaded_objects(cmd_override=self.cmd_proxy)
        enabled_objs = get_enabled_objects(cmd_override=self.cmd_proxy)
        self.cmb_obj.blockSignals(True)
        self.cmb_obj.clear()
        self.cmb_obj.addItem("enabled")
        self.cmb_obj.addItem("all")
        for o in objs:
            self.cmb_obj.addItem(o)
        if cur and (cur in ("enabled", "all") or cur in objs):
            self.cmb_obj.setCurrentText(cur)
        elif enabled_objs:
            self.cmb_obj.setCurrentText(enabled_objs[0])
        elif objs:
            self.cmb_obj.setCurrentText(objs[0])
        else:
            self.cmb_obj.setCurrentText("enabled")
        self.cmb_obj.blockSignals(False)

    def _current_selection(self):
        return self.cmb_obj.currentText().strip() or "enabled"

    def _resolve_valid_selection(self):
        cur = self._current_selection()
        if selection_exists(cur, cmd_override=self.cmd_proxy):
            return cur
        self.refresh_objects()
        new_sel = self._current_selection()
        if new_sel != cur and selection_exists(new_sel, cmd_override=self.cmd_proxy):
            self.lbl_status.setText(self._tr()["status_sel_autorefreshed"].format(old=cur, new=new_sel))
        return new_sel

    def _format_pymol_error(self, exc, sel):
        msg = str(exc or "").strip()
        if not msg or msg.lower() in ("error:", "error"):
            return self._tr()["warn_invalid_sel"].format(sel=sel)
        return msg

    def _fetch_pdb(self):
        code = self.txt_fetch.text().strip()
        if not code:
            return
        try:
            fetched = fetch_pdb_structure(code, cmd_override=self.cmd_proxy)
            self.refresh_objects()
            self.cmb_obj.setCurrentText(fetched)
            self.lbl_status.setText(f"Loaded PDB: {fetched}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self._tr()["warn_title"], str(exc))

    def _render_stats_card(self, chain_hex, diag, mode="actual"):
        self.lbl_stats.setText(format_diagnostics_html(diag, chain_hex, self._tr(), mode=mode))

    def _preview_cached_coloring(self):
        if self._loading_ui or self._last_analysis is None:
            return
        strat = self.cmb_strat.currentData()
        if strat in RESIDUE_STRATEGIES:
            self.lbl_stats.setText(self._tr()["stats_empty"])
            return
        pal = self._active_palette_colors()
        ch_hex, _ = assign_homology_colors(self._last_analysis, pal, strategy=strat)
        diag = evaluate_coloring_diagnostics(self._last_analysis, ch_hex, len(pal), strategy=strat)
        self.chain_hex = ch_hex
        self._last_diag = diag
        self._last_stats_mode = "preview"
        self._render_stats_card(ch_hex, diag, mode="preview")

    def _apply_coloring(self, shuffle_seed=None):
        tr = self._tr()
        sel = self._resolve_valid_selection()
        pal = self._active_palette_colors()
        strat = self.cmb_strat.currentData()
        self._save_ui_to_prefs()

        try:
            if strat in RESIDUE_STRATEGIES:
                self._last_analysis = None
                self._last_diag = None
                counts = apply_residue_coloring_pymol(sel, pal, strategy=strat, cmd_override=self.cmd_proxy)
                total_res = sum(counts.values())
                msg = tr["status_res_colored"].format(strat=strat, n_res=total_res, n_colors=len(counts))
                self.lbl_stats.setText(msg)
                self.lbl_status.setText(msg)
                return True

            analysis = analyze_pymol_chains(
                selection=sel,
                contact_dist=float(self.prefs.get("contact_dist", 7.0)),
                cmd_override=self.cmd_proxy,
            )
            chain_hex, (valid_chains, groups) = assign_homology_colors(
                analysis,
                pal,
                strategy=strat,
                shuffle_seed=shuffle_seed,
            )
            if not chain_hex:
                QtWidgets.QMessageBox.warning(self, tr["warn_title"], tr["warn_no_chains"])
                return False
            apply_chain_colors(sel, chain_hex, cmd_override=self.cmd_proxy)
            diag = evaluate_coloring_diagnostics(analysis, chain_hex, len(pal), strategy=strat)

            self._last_analysis = analysis
            self._last_diag = diag
            self._last_stats_mode = "actual"
            self.chain_hex = chain_hex
            self.valid_chains = valid_chains
            self.groups = groups
            self._render_stats_card(chain_hex, diag, mode="actual")
            used_cols = diag["n_used"]
            self.lbl_status.setText(tr["status_colored"].format(
                used=used_cols, n_groups=len(groups), n_chains=len(chain_hex)
            ))
            return True
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, tr["warn_title"], self._format_pymol_error(exc, sel))
            return False

    def _shuffle_coloring(self):
        self._apply_coloring(shuffle_seed=random.randint(1, 999999))

    def _browse_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, self._tr()["browse_dir_title"], self.txt_dir.text())
        if d:
            self.txt_dir.setText(d)

    def _open_pdbprint_cloud(self):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl("https://pdbprint.com"))
        self.lbl_status.setText(self._tr()["status_cloud_opened"])

    def _is_busy(self):
        return self._worker is not None and self._worker.isRunning()

    def _set_busy(self, busy, indeterminate=False):
        for btn in (self.btn_apply_col, self.btn_shuffle, self.btn_inspect, self.btn_export, self.btn_one_click):
            btn.setEnabled(not busy)
        self.progress_bar.setVisible(busy)
        self.btn_cancel.setVisible(busy)
        if busy:
            self._job_start_ts = time.perf_counter()
            self._timer.start()
            if indeterminate:
                self.progress_bar.setRange(0, 0)
            else:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(0)
        else:
            self._timer.stop()

    def _tick_elapsed(self):
        if self._job_status_base:
            el = time.perf_counter() - self._job_start_ts
            self.lbl_status.setText(f"{self._job_status_base} ({el:.1f}s)")

    def _cancel_worker(self):
        if self._worker is not None:
            self._worker.request_cancel()
            self.btn_cancel.setEnabled(False)

    def _collect_job(self, mode="export", out_path=None):
        tr = self._tr()
        sel = self._resolve_valid_selection()
        if self.chk_plddt.isChecked():
            hide_low_plddt_pymol(sel, threshold=float(self.spn_plddt.value()), cmd_override=self.cmd_proxy)

        parts_mode = self.cmb_parts.currentData() or "single"
        if self.chk_magnet.isChecked() and parts_mode == "single":
            parts_mode = "per_chain"

        use_wrl = self.rad_wrl.isChecked()
        pre_parts = []
        atom_groups = []

        if use_wrl:
            self.lbl_status.setText(tr["pymol_stage_wrl"])
            QtWidgets.QApplication.processEvents()
            pre_parts = extract_parts_via_wrl(sel, cmd_override=self.cmd_proxy)
            if not pre_parts:
                raise ValueError(tr["warn_no_mesh"])
        else:
            self.lbl_status.setText(tr["pymol_stage_extract"])
            QtWidgets.QApplication.processEvents()
            atom_groups = extract_atoms_for_fused_surface(
                sel,
                parts_mode=parts_mode,
                exclude_plddt_below=float(self.spn_plddt.value()) if self.chk_plddt.isChecked() else None,
                cmd_override=self.cmd_proxy,
            )
            if not atom_groups:
                raise ValueError(tr["warn_no_struct"])

        return {
            "mode": mode,
            "tr": tr,
            "lang": self.lang,
            "pre_parts": pre_parts,
            "atom_groups": atom_groups,
            "grid_spacing": float(self.spn_grid.value()),
            "probe_radius": float(self.spn_probe.value()),
            "smooth_iters": int(self.spn_smooth_it.value()),
            "longest_edge_mm": float(self.spn_edge.value()) if self.rad_edge.isChecked() else None,
            "scale_mm_per_angstrom": float(self.spn_scale.value()) if self.rad_scale.isChecked() else None,
            "smooth": bool(self.chk_smooth.isChecked()),
            "max_flat_mm": float(self.spn_smooth_mm.value()),
            "remove_cavities": bool(self.chk_cavities.isChecked()),
            "carry_colors": bool(self.chk_colors.isChecked()),
            "merge_colors": int(self.spn_merge.value()) if self.chk_merge.isChecked() else None,
            "snap_palette": bool(self.chk_snap.isChecked()),
            "active_palette": self._active_palette_colors(),
            "magnet_enable": bool(self.chk_magnet.isChecked()),
            "split_enable": bool(self.chk_split.isChecked()),
            "split_axis": self.cmb_split_axis.currentText().lower(),
            "split_offset": 0.0,
            "mag_spec": MagnetSpec(diam_mm=float(self.spn_mag_d.value())),
            "magnet_engine": "auto",
            "orient_mode": self.cmb_orient.currentData() or "off",
            "slicer": self.cmb_slicer.currentData() or "bambu",
            "print_check": bool(self.chk_dfm.isChecked()),
            "out_path": out_path,
        }

    def _start_worker(self, job):
        self._set_busy(True, indeterminate=False)
        self._worker = _PyMolExportWorker(job, parent=self)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished_ok.connect(self._on_worker_finished)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.cancelled.connect(self._on_worker_cancelled)
        self._worker.start()

    def _on_worker_progress(self, pct, msg):
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(int(pct))
        self._job_status_base = msg
        el = time.perf_counter() - self._job_start_ts
        self.lbl_status.setText(f"{msg} ({el:.1f}s)")

    def _on_worker_finished(self, payload):
        self._set_busy(False)
        tr = self._tr()
        if payload["mode"] == "inspect":
            html = (payload["print_rep"].get("html", "") + "<br><br>" + payload["cost_rep"].get("html", ""))
            self.txt_report.setHtml(html)
            self.lbl_status.setText(tr["status_preview_ok"].format(
                n_tris=payload["print_rep"].get("triangles", 0),
                n_colors=payload["cost_rep"].get("n_colors", 0),
                boundary=payload["print_rep"].get("boundary_edges", 0),
            ))
        else:
            res = payload["res"]
            if payload.get("print_rep"):
                self.txt_report.setHtml(payload["print_rep"].get("html", ""))
            self.lbl_status.setText(tr["status_export_ok"].format(
                path=res["output_path"],
                n_tris=res["n_tris"],
                n_colors=res["n_colors"],
                elapsed=payload["elapsed"],
            ))

    def _on_worker_failed(self, err):
        self._set_busy(False)
        tr = self._tr()
        self.lbl_status.setText(tr["status_export_err"].format(err=err))
        QtWidgets.QMessageBox.critical(self, tr["err_export_title"], str(err))

    def _on_worker_cancelled(self):
        self._set_busy(False)
        self.btn_cancel.setEnabled(True)
        self.lbl_status.setText(self._tr()["status_cancelled"])

    def _inspect_mesh(self):
        if self._is_busy():
            return
        self._save_ui_to_prefs()
        sel = self._current_selection()
        try:
            job = self._collect_job(mode="inspect")
            self._start_worker(job)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self._tr()["warn_title"], self._format_pymol_error(exc, sel))

    def _export_3mf(self):
        if self._is_busy():
            return
        self._save_ui_to_prefs()
        tr = self._tr()
        sel = self._resolve_valid_selection()
        base = "protein" if sel in ("all", "enabled", "") else sel.replace(" ", "_")
        out_dir = self.txt_dir.text().strip() or os.path.expanduser("~/Desktop")
        default_path = os.path.join(out_dir, f"{base}_pdbprint.3mf")
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(self, tr["save_file_title"], default_path, "3MF (*.3mf)")
        if not out_path:
            return
        try:
            job = self._collect_job(mode="export", out_path=out_path)
            self._start_worker(job)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, tr["warn_title"], self._format_pymol_error(exc, sel))

    def _one_click_workflow(self):
        if self._is_busy():
            return
        self._apply_coloring()
        self._export_3mf()

    def _on_auto_update_toggled(self, checked):
        if self._loading_ui:
            return
        self.prefs["auto_check_updates"] = bool(checked)
        save_ui_prefs(self.prefs)

    def _maybe_auto_check_updates(self):
        if should_auto_check(self.prefs):
            self._start_update_check(manual=False)

    def _start_update_check(self, manual=False):
        if self._update_worker is not None and self._update_worker.isRunning():
            return
        if manual:
            self.lbl_status.setText(self._tr()["status_checking_update"])
        w = _PyMolUpdateWorker(
            self._app_version,
            is_manual=bool(manual),
            parent=self,
        )
        w.checked.connect(self._on_update_checked)
        w.finished.connect(lambda: setattr(self, "_update_worker", None))
        self._update_worker = w
        w.start()

    def _refresh_update_banner_text(self):
        info = self._pending_update_info
        if not info:
            return
        note = info.get("notes_zh") if self.lang == "zh" else info.get("notes_en")
        if not note:
            note = info.get("notes_en") or info.get("notes_zh") or ""
        notes_part = f" — {note}" if note else ""
        self.lbl_update_msg.setText(
            self._tr()["update_banner_fmt"].format(
                ver=info.get("latest_version", ""),
                cur=info.get("current_version", self._app_version),
                notes=notes_part,
            )
        )

    def _on_update_checked(self, info, is_manual):
        tr = self._tr()
        if info is None:
            if is_manual:
                self.lbl_status.setText(tr["status_update_check_fail"])
            return
        self.prefs["last_update_check_ts"] = time.time()
        save_ui_prefs(self.prefs)
        if info.get("has_update"):
            latest_ver = str(info.get("latest_version") or "")
            if is_manual or self.prefs.get("dismissed_update_version") != latest_ver:
                self._pending_update_info = info
                self._refresh_update_banner_text()
                self.update_banner.show()
        else:
            self._pending_update_info = None
            self.update_banner.hide()
            if is_manual:
                self.lbl_status.setText(tr["status_up_to_date"].format(cur=self._app_version))

    def _on_upgrade_clicked(self):
        info = self._pending_update_info or {}
        target = info.get("download_url") or info.get("url") or "https://github.com/feifei00/pdbprint/releases/latest"
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(str(target)))
        self.lbl_status.setText(self._tr()["status_upgrade_pymol_opened"])

    def _on_dismiss_update(self):
        info = self._pending_update_info or {}
        latest_ver = str(info.get("latest_version") or "")
        self.update_banner.hide()
        if latest_ver:
            self.prefs["dismissed_update_version"] = latest_ver
            save_ui_prefs(self.prefs)

    def closeEvent(self, event):
        if self._is_busy():
            self._worker.request_cancel()
            self._worker.wait(2000)
        if self._update_worker is not None and self._update_worker.isRunning():
            self._update_worker.wait(1500)
        self._timer.stop()
        super().closeEvent(event)
