"""ChimeraX ToolInstance UI for PDBPrint Multi-Color 3D Print Studio (Native 3MF Engine)."""

import gc
import importlib.metadata
import json
import math
import os
import random
import threading
import time
from collections import defaultdict

import numpy as np

from chimerax.atomic import all_atomic_structures
from chimerax.core.commands import run
from chimerax.core.tools import ToolInstance
from chimerax.ui import MainToolWindow

try:
    from Qt import QtWidgets, QtCore, QtGui
except ImportError:
    from PyQt6 import QtWidgets, QtCore, QtGui

from .cartoon_struts import build_printable_cartoon, clear_print_helper_models
from .color_quant import analyze_color_cost, apply_color_quantization
from .coloring import (
    RESIDUE_STRATEGIES,
    analyze_structure_chains,
    apply_residue_coloring,
    evaluate_coloring_diagnostics,
    format_diagnostics_html,
    smart_color_chains,
)
from .cx_surface import (
    compute_auto_grid_spacing,
    compute_gaussian_surface_staged,
    compute_ses_surface_staged,
    project_atom_colors_to_vertices,
)
from .export_3mf import export_parts_to_3mf
from .i18n import I18N
from .magnets import (
    MagnetSpec,
    apply_magnet_holes,
    clear_magnet_preview,
    find_interface_magnet_sites,
    preview_magnet_sites_in_chimerax,
    split_parts_with_plane,
)
from .mesh_extract import PartMesh, extract_scene_parts
from .mesh_ops import analyze_printability, process_parts
from .molecule_print import build_printable_molecule
from .orientation import optimize_parts_orientation
from .prefs import (
    CONFIG_DIR,
    DEFAULT_UI_PREFS,
    load_palettes,
    load_ui_prefs,
    save_palettes,
    save_ui_prefs,
)
from .update_check import fetch_latest_release, should_auto_check

_Signal = getattr(QtCore, "Signal", None) or QtCore.pyqtSignal

# Memory-safety budgets (a 3.8 M-triangle surface already produced 11.4 M-element edge arrays -> NumPy OOM)
MAX_SURFACE_TRIS = 3_500_000
MAX_EXPORT_TRIS = 6_000_000
_OOM_TAG = "__OOM__:"


def _get_installed_cx_version():
    """Return installed ChimeraX-PDBPrint bundle version with safe fallback."""
    try:
        return importlib.metadata.version("ChimeraX-PDBPrint")
    except Exception:
        return "0.7.1"


class _UpdateCheckWorker(QtCore.QThread):
    """Non-blocking background worker fetching static update metadata."""

    checked = _Signal(object, bool)

    def __init__(self, current_version, is_manual=False, parent=None):
        super().__init__(parent)
        self.current_version = current_version
        self.is_manual = bool(is_manual)

    def run(self):
        info = fetch_latest_release(
            host="chimerax",
            current_version=self.current_version,
        )
        self.checked.emit(info, self.is_manual)


class _ExportWorker(QtCore.QThread):
    """Background worker executing pure NumPy/SciPy mesh processing & 3MF writing off the Qt GUI thread."""

    progress = _Signal(int, str)
    finished_ok = _Signal(dict)
    cancelled = _Signal()
    failed = _Signal(str)

    def __init__(self, mode, parts, cfg, lang="zh", parent=None):
        super().__init__(parent)
        self.mode = mode
        self.parts = parts
        self.cfg = cfg
        self.lang = lang
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def _check_cancel(self):
        if self.cancel_event.is_set():
            raise InterruptedError("Operation cancelled")

    def run(self):
        try:
            cfg = self.cfg
            parts = self.parts
            self._check_cancel()

            self.progress.emit(20, "stage_clean")
            parts = process_parts(
                parts,
                smooth=cfg["smooth"],
                max_flat_mm=cfg["max_flat_mm"],
                remove_cavities=cfg["remove_cavities"],
            )
            self.parts = None
            gc.collect()
            self._check_cancel()

            if cfg["carry_colors"] and (cfg["target_pal"] or cfg["max_c"]):
                self.progress.emit(36, "stage_color")
                parts, _ = apply_color_quantization(
                    parts,
                    max_colors=cfg["max_c"],
                    target_palette_hex=cfg["target_pal"],
                )
            self._check_cancel()

            self.progress.emit(48, "stage_orient")
            neg_map = {}
            mag_stats = None
            if cfg["want_split"] or cfg["want_mag"]:
                spec = cfg["magnet_spec"]
                sites = []
                if cfg["want_split"]:
                    parts, sites = split_parts_with_plane(
                        parts,
                        axis=cfg["split_axis"],
                        offset_mm=cfg["split_offset_mm"],
                        spec=spec,
                    )
                elif cfg["want_mag"]:
                    sites = find_interface_magnet_sites(parts, spec)

                self._check_cancel()
                if sites and (cfg["want_mag"] or cfg["want_split"]):
                    parts, neg_map, mag_stats = apply_magnet_holes(
                        parts,
                        sites,
                        spec,
                        engine=cfg["magnet_engine"],
                    )

            self._check_cancel()
            orient_cmp = None
            if self.mode == "preview":
                from .core.orientation import compare_orientations
                orient_cmp = compare_orientations(parts, layer_height_mm=0.20)
            if cfg["orient_mode"] != "off":
                parts, R, orient_stats = optimize_parts_orientation(
                    parts, mode=cfg["orient_mode"], layer_height_mm=0.20
                )
                shift = orient_stats.get("shift")
                if neg_map and shift is not None:
                    shift_arr = np.asarray(shift, dtype=np.float64)
                    rot_neg_map = {}
                    for pidx, cavs in neg_map.items():
                        rot_cavs = []
                        for cav in cavs:
                            rv = (cav.vertices.astype(np.float64) @ R.T - shift_arr).astype(np.float32)
                            rot_cavs.append(PartMesh(
                                name=cav.name,
                                vertices=rv,
                                triangles=cav.triangles.copy(),
                                tri_rgb=cav.tri_rgb.copy(),
                            ))
                        rot_neg_map[pidx] = rot_cavs
                    neg_map = rot_neg_map

            self._check_cancel()
            p_rep = None
            c_rep = None
            if self.mode == "preview" or cfg["print_check"]:
                self.progress.emit(64, "stage_dfm")
                p_rep = analyze_printability(parts, lang=self.lang)
                if self.mode == "preview":
                    c_rep = analyze_color_cost(parts, layer_height_mm=0.20, lang=self.lang)

            self._check_cancel()
            if self.mode == "preview":
                self.progress.emit(100, "stage_dfm")
                self.finished_ok.emit({
                    "mode": "preview",
                    "p_rep": p_rep,
                    "c_rep": c_rep,
                    "orient_cmp": orient_cmp,
                    "mag_stats": mag_stats,
                })
                return

            self.progress.emit(72, "stage_write")
            last_pct = [72]

            def _on_write_progress(frac):
                pct = min(99, 72 + int(27 * frac))
                if pct > last_pct[0]:
                    last_pct[0] = pct
                    self.progress.emit(pct, "stage_write")

            res = export_parts_to_3mf(
                parts,
                cfg["save_path"],
                slicer=cfg["slicer"],
                carry_colors=cfg["carry_colors"],
                negative_parts_map=neg_map,
                progress_cb=_on_write_progress,
                cancel_event=self.cancel_event,
                subpart_res=cfg.get("subpart_res", 240),
            )
            self.progress.emit(100, "stage_write")
            self.finished_ok.emit({"mode": "export", "res": res, "p_rep": p_rep, "mag_stats": mag_stats})
        except InterruptedError:
            self.cancelled.emit()
        except MemoryError as exc:
            gc.collect()
            self.failed.emit(_OOM_TAG + str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))


class _FuseSurfaceWorker(QtCore.QThread):
    """Background worker running ChimeraX C++ Gaussian/SES surface + multi-threaded cKDTree color projection off the GUI thread."""

    progress = _Signal(int, str)
    finished_ok = _Signal(dict)
    cancelled = _Signal()
    failed = _Signal(str)

    def __init__(
        self,
        struct_obj,
        xyz,
        radii,
        atom_rgba,
        probe,
        grid,
        zone_dist,
        engine="gaussian",
        gauss_res=3.0,
        parent=None,
    ):
        super().__init__(parent)
        self.struct_obj = struct_obj
        self.xyz = xyz
        self.radii = radii
        self.atom_rgba = atom_rgba
        self.probe = probe
        self.grid = grid
        self.zone_dist = zone_dist
        self.engine = engine
        self.gauss_res = gauss_res
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def _build_surface(self, grid):
        if self.engine == "gaussian":
            return compute_gaussian_surface_staged(
                self.xyz,
                resolution=self.gauss_res,
                grid_spacing=grid,
                progress_cb=self.progress.emit,
                cancel_event=self.cancel_event,
            )
        return compute_ses_surface_staged(
            self.xyz,
            self.radii,
            probe_radius=self.probe,
            grid_spacing=grid,
            progress_cb=self.progress.emit,
            cancel_event=self.cancel_event,
        )

    def run(self):
        try:
            grid = float(self.grid)
            va = na = ta = None
            used_grid = grid
            for _attempt in range(4):
                va, na, ta, used_grid = self._build_surface(grid)
                if self.cancel_event.is_set():
                    raise InterruptedError("Operation cancelled")
                n_tris = int(len(ta))
                if n_tris <= MAX_SURFACE_TRIS:
                    break
                # Triangle count scales ~ 1/grid^2: coarsen the grid and re-run (cheap C++ stage) until within budget
                grid = max(float(used_grid), grid) * math.sqrt(n_tris / MAX_SURFACE_TRIS) * 1.08
                va = na = ta = None
                gc.collect()
            if ta is None or len(ta) > int(MAX_SURFACE_TRIS * 1.5):
                raise MemoryError("surface exceeds triangle budget")

            self.progress.emit(88, "stage_fuse_color")
            vc = project_atom_colors_to_vertices(
                va, self.xyz, self.atom_rgba, zone_dist=self.zone_dist
            )
            if self.cancel_event.is_set():
                raise InterruptedError("Operation cancelled")

            self.progress.emit(100, "stage_fuse_color")
            self.finished_ok.emit({
                "struct_obj": self.struct_obj,
                "va": va,
                "na": na,
                "ta": ta,
                "vc": vc,
                "used_grid": used_grid,
                "req_grid": self.grid,
            })
        except InterruptedError:
            self.cancelled.emit()
        except MemoryError as exc:
            gc.collect()
            self.failed.emit(_OOM_TAG + str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))


class PDBPrintTool(ToolInstance):
    SESSION_ENDURING = False
    SESSION_SAVE = False

    @property
    def help(self):
        """Return language-aware ChimeraX help URL for context menu and Help button."""
        return "help:user/tools/pdbprint_zh.html" if self.lang == "zh" else "help:user/tools/pdbprint.html"

    def __init__(self, session, tool_name):
        super().__init__(session, tool_name)
        self.display_name = "PDBPrint"
        self.prefs = load_ui_prefs()
        self.lang = self.prefs.get("lang", "zh")
        self.palettes = load_palettes()
        self.current_colors = []
        self.color_buttons = []
        self._seed_counter = 0
        self._last_stats_mode = None
        self._last_group_view = None
        self._current_chain_hex = {}
        self._declined_sym_models = set()
        self._inline_colors = {
            "hbond": "#EFECE6",
            "disulfide": "#FACC15",
            "carbon": "#6C757D",
            "pi": "#E8C56E",
        }
        self._loading_prefs = True
        self._worker = None
        self._fuse_worker = None
        self._update_worker = None
        self._pending_update_info = None
        self._app_version = _get_installed_cx_version()
        self._pending_export_path = None
        self._task_t0 = 0.0

        self.tool_window = MainToolWindow(self)
        self._build_ui(self.tool_window.ui_area)
        self._elapsed_timer = QtCore.QTimer(self.tool_window.ui_area)
        self._elapsed_timer.setInterval(200)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)
        self._apply_language(self.lang, save_pref=False)
        self._refresh_combo(select_name=self.prefs.get("palette_name"))
        self._restore_state_from_prefs()
        self._connect_persistence_signals()
        self._loading_prefs = False
        self.tool_window.manage(None)
        QtCore.QTimer.singleShot(2000, self._maybe_auto_check_updates)

    def delete(self):
        for w in (self._worker, self._fuse_worker):
            if w is not None and w.isRunning():
                w.cancel()
                w.wait(3000)
        if self._update_worker is not None and self._update_worker.isRunning():
            self._update_worker.wait(1500)
        try:
            self._elapsed_timer.stop()
        except Exception:
            pass
        try:
            self._persist_current_state()
        except Exception:
            pass
        if hasattr(self, "tool_window") and self.tool_window is not None:
            self.tool_window.cleanup()
        super().delete()

    def _tr(self, key, **kw):
        text = I18N.get(self.lang, I18N["zh"]).get(key, key)
        return text.format(**kw) if kw else text

    def _build_ui(self, parent):
        parent.setMinimumWidth(930)
        root_layout = QtWidgets.QVBoxLayout(parent)

        # Header + Language Switcher + Reset
        header_row = QtWidgets.QHBoxLayout()
        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(2)
        title_top_row = QtWidgets.QHBoxLayout()
        title_top_row.setSpacing(8)
        self.lbl_header_title = QtWidgets.QLabel()
        self.lbl_header_title.setStyleSheet("font-size:15px; font-weight:bold;")
        self.lbl_version = QtWidgets.QLabel(f"v{self._app_version}")
        self.lbl_version.setStyleSheet(
            "font-size:11px; font-weight:bold; color:#334155; background:#E2E8F0; "
            "padding:2px 7px; border-radius:9px;"
        )
        title_top_row.addWidget(self.lbl_header_title)
        title_top_row.addWidget(self.lbl_version)
        title_top_row.addStretch(1)
        self.lbl_header_sub = QtWidgets.QLabel()
        self.lbl_header_sub.setStyleSheet("font-size:11px; color:#64748B;")
        title_col.addLayout(title_top_row)
        title_col.addWidget(self.lbl_header_sub)
        header_row.addLayout(title_col, 1)

        self.lbl_lang = QtWidgets.QLabel()
        self.combo_lang = QtWidgets.QComboBox()
        self.combo_lang.addItem("中文 (简体)", "zh")
        self.combo_lang.addItem("English", "en")
        self.combo_lang.setCurrentIndex(0 if self.lang == "zh" else 1)
        self.combo_lang.currentIndexChanged.connect(self._on_language_changed)
        self.btn_reset = QtWidgets.QPushButton()
        self.btn_reset.clicked.connect(self._reset_defaults)
        self.btn_check_update = QtWidgets.QPushButton()
        self.btn_check_update.clicked.connect(lambda: self._start_update_check(manual=True))
        self.btn_help = QtWidgets.QPushButton()
        self.btn_help.clicked.connect(self._open_help)
        header_row.addWidget(self.lbl_lang)
        header_row.addWidget(self.combo_lang)
        header_row.addWidget(self.btn_check_update)
        header_row.addWidget(self.btn_help)
        header_row.addWidget(self.btn_reset)
        root_layout.addLayout(header_row)

        self.update_banner = QtWidgets.QFrame()
        self.update_banner.setStyleSheet(
            "QFrame { background-color:#ECFDF5; border:1px solid #34D399; border-radius:6px; }"
        )
        ub_lay = QtWidgets.QHBoxLayout(self.update_banner)
        ub_lay.setContentsMargins(10, 6, 10, 6)
        self.lbl_update_msg = QtWidgets.QLabel()
        self.lbl_update_msg.setWordWrap(True)
        self.lbl_update_msg.setStyleSheet("color:#065F46; font-weight:bold; border:none;")
        self.btn_upgrade_now = QtWidgets.QPushButton()
        self.btn_upgrade_now.setStyleSheet(
            "background-color:#059669; color:white; font-weight:bold; padding:4px 10px; border-radius:4px;"
        )
        self.btn_upgrade_now.clicked.connect(self._on_upgrade_clicked)
        self.btn_dismiss_update = QtWidgets.QPushButton()
        self.btn_dismiss_update.setFlat(True)
        self.btn_dismiss_update.setStyleSheet("color:#047857; padding:4px 8px;")
        self.btn_dismiss_update.clicked.connect(self._on_dismiss_update)
        ub_lay.addWidget(self.lbl_update_msg, 1)
        ub_lay.addWidget(self.btn_upgrade_now)
        ub_lay.addWidget(self.btn_dismiss_update)
        self.update_banner.hide()
        root_layout.addWidget(self.update_banner)

        cols_layout = QtWidgets.QHBoxLayout()
        left_col = QtWidgets.QVBoxLayout()
        right_col = QtWidgets.QVBoxLayout()
        cols_layout.addLayout(left_col, 1)
        cols_layout.addLayout(right_col, 1)
        root_layout.addLayout(cols_layout, 1)

        # Left Column: Presets
        self.box_preset = QtWidgets.QGroupBox()
        v1 = QtWidgets.QVBoxLayout(self.box_preset)
        r1 = QtWidgets.QHBoxLayout()
        self.lbl_scheme = QtWidgets.QLabel()
        self.combo_name = QtWidgets.QComboBox()
        self.combo_name.currentTextChanged.connect(self._on_select_palette)
        r1.addWidget(self.lbl_scheme)
        r1.addWidget(self.combo_name, 1)
        v1.addLayout(r1)

        r2 = QtWidgets.QHBoxLayout()
        self.preset_btns = {}
        for key, slot in (
            ("btn_save", self._save_current),
            ("btn_save_as", self._save_as),
            ("btn_rename", self._rename),
            ("btn_delete", self._delete),
            ("btn_import", self._import),
            ("btn_export", self._export),
        ):
            btn = QtWidgets.QPushButton()
            btn.clicked.connect(slot)
            r2.addWidget(btn)
            self.preset_btns[key] = btn
        v1.addLayout(r2)
        left_col.addWidget(self.box_preset)

        # Left Column: Filament Swatches
        self.box_colors = QtWidgets.QGroupBox()
        v2 = QtWidgets.QVBoxLayout(self.box_colors)
        top_bar = QtWidgets.QHBoxLayout()
        self.lbl_color_count = QtWidgets.QLabel()
        self.spin_count = QtWidgets.QSpinBox()
        self.spin_count.setRange(2, 15)
        self.spin_count.valueChanged.connect(self._on_count_changed)
        top_bar.addWidget(self.lbl_color_count)
        top_bar.addWidget(self.spin_count)
        top_bar.addStretch()

        self.lbl_contact_dist = QtWidgets.QLabel()
        self.spin_dist = QtWidgets.QDoubleSpinBox()
        self.spin_dist.setRange(3.0, 15.0)
        self.spin_dist.setValue(7.0)
        self.spin_dist.setSingleStep(1.0)
        top_bar.addWidget(self.lbl_contact_dist)
        top_bar.addWidget(self.spin_dist)
        v2.addLayout(top_bar)

        self.grid_widget = QtWidgets.QWidget()
        self.grid_layout = QtWidgets.QGridLayout(self.grid_widget)
        self.grid_layout.setContentsMargins(0, 6, 0, 6)
        v2.addWidget(self.grid_widget)
        left_col.addWidget(self.box_colors)

        # Left Column: Step 1 Coloring Strategy
        self.box_strat = QtWidgets.QGroupBox()
        sv = QtWidgets.QVBoxLayout(self.box_strat)
        s_row = QtWidgets.QHBoxLayout()
        self.lbl_strategy = QtWidgets.QLabel()
        self.combo_strategy = QtWidgets.QComboBox()
        for data_val in (
            "strict_neighbor_entity",
            "entity_graph",
            "entity_shades",
            "graph",
            "secondary_structure",
            "plddt_confidence",
        ):
            self.combo_strategy.addItem("", data_val)
        self.combo_strategy.currentIndexChanged.connect(self._preview_strategy_stats)
        s_row.addWidget(self.lbl_strategy)
        s_row.addWidget(self.combo_strategy, 1)
        sv.addLayout(s_row)

        self.lbl_color_stats = QtWidgets.QLabel()
        self.lbl_color_stats.setWordWrap(True)
        self.lbl_color_stats.setStyleSheet(
            "background:#1E293B; color:#F8FAFC; padding:9px 11px; border-radius:6px; font-size:10pt;"
        )
        sv.addWidget(self.lbl_color_stats)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_apply_color = QtWidgets.QPushButton()
        self.btn_apply_color.setMinimumHeight(34)
        self.btn_shuffle = QtWidgets.QPushButton()
        self.btn_shuffle.setMinimumHeight(34)
        self.btn_scan_groups = QtWidgets.QPushButton()
        self.btn_scan_groups.setMinimumHeight(34)
        self.btn_apply_color.clicked.connect(lambda: self._apply_colors(shuffle=False))
        self.btn_shuffle.clicked.connect(lambda: self._apply_colors(shuffle=True))
        self.btn_scan_groups.clicked.connect(self._scan_groups_only)
        btn_row.addWidget(self.btn_apply_color, 2)
        btn_row.addWidget(self.btn_shuffle, 1)
        btn_row.addWidget(self.btn_scan_groups, 1)
        sv.addLayout(btn_row)
        self.btn_expand_sym = QtWidgets.QPushButton()
        self.btn_expand_sym.setMinimumHeight(30)
        self.btn_expand_sym.setStyleSheet(
            "QPushButton { background-color:#FEF3C7; color:#92400E; border:1px solid #F59E0B; "
            "border-radius:5px; font-weight:600; padding:4px 8px; } "
            "QPushButton:hover { background-color:#FDE68A; }"
        )
        self.btn_expand_sym.setVisible(False)
        self.btn_expand_sym.clicked.connect(self._expand_sym_clicked)
        sv.addWidget(self.btn_expand_sym)
        left_col.addWidget(self.box_strat)

        # Left Column: Step 2 Manual Override
        self.box_manual = QtWidgets.QGroupBox()
        mv = QtWidgets.QVBoxLayout(self.box_manual)
        self.manual_scroll = QtWidgets.QScrollArea()
        self.manual_scroll.setWidgetResizable(True)
        self.manual_scroll.setMinimumHeight(130)
        self.manual_container = QtWidgets.QWidget()
        self.manual_layout = QtWidgets.QVBoxLayout(self.manual_container)
        self.manual_layout.setContentsMargins(4, 4, 4, 4)
        self.lbl_manual_placeholder = QtWidgets.QLabel()
        self.manual_layout.addWidget(self.lbl_manual_placeholder)
        self.manual_scroll.setWidget(self.manual_container)
        mv.addWidget(self.manual_scroll)
        left_col.addWidget(self.box_manual, 1)

        # Right Column: Step 3 Printable Builder (Surface / Cartoon / Molecule Tabs)
        self.box_fuse = QtWidgets.QGroupBox()
        step3_v = QtWidgets.QVBoxLayout(self.box_fuse)
        self.tab_builder = QtWidgets.QTabWidget()

        # --- Tab 0: Unified Fused Surface ---
        tab_surf = QtWidgets.QWidget()
        fuse_v = QtWidgets.QVBoxLayout(tab_surf)

        eng_row = QtWidgets.QHBoxLayout()
        self.lbl_surf_engine = QtWidgets.QLabel()
        self.combo_surf_engine = QtWidgets.QComboBox()
        for val in ("ses", "gaussian"):
            self.combo_surf_engine.addItem("", val)
        self.combo_surf_engine.currentIndexChanged.connect(self._update_surface_controls)
        eng_row.addWidget(self.lbl_surf_engine)
        eng_row.addWidget(self.combo_surf_engine, 1)
        fuse_v.addLayout(eng_row)

        fuse_params = QtWidgets.QHBoxLayout()
        self.spin_gauss_res = QtWidgets.QDoubleSpinBox()
        self.spin_gauss_res.setRange(1.0, 8.0)
        self.spin_gauss_res.setSingleStep(0.2)
        self.spin_probe = QtWidgets.QDoubleSpinBox()
        self.spin_probe.setRange(1.0, 5.0)
        self.spin_probe.setSingleStep(0.1)
        self.spin_grid = QtWidgets.QDoubleSpinBox()
        self.spin_grid.setRange(0.20, 2.50)
        self.spin_grid.setSingleStep(0.05)
        self.spin_zone = QtWidgets.QDoubleSpinBox()
        self.spin_zone.setRange(2.0, 15.0)
        self.spin_zone.setSingleStep(1.0)
        self.lbl_gauss_res = QtWidgets.QLabel()
        self.lbl_probe = QtWidgets.QLabel()
        self.lbl_grid = QtWidgets.QLabel()
        self.lbl_zone = QtWidgets.QLabel()
        fuse_params.addWidget(self.lbl_gauss_res)
        fuse_params.addWidget(self.spin_gauss_res)
        fuse_params.addWidget(self.lbl_probe)
        fuse_params.addWidget(self.spin_probe)
        fuse_params.addWidget(self.lbl_grid)
        fuse_params.addWidget(self.spin_grid)
        fuse_params.addWidget(self.lbl_zone)
        fuse_params.addWidget(self.spin_zone)
        fuse_v.addLayout(fuse_params)

        self.chk_auto_grid = QtWidgets.QCheckBox()
        self.chk_auto_grid.toggled.connect(self._update_surface_controls)
        fuse_v.addWidget(self.chk_auto_grid)
        self.chk_clean_lig = QtWidgets.QCheckBox()
        self.chk_auto_reproject = QtWidgets.QCheckBox()
        fuse_v.addWidget(self.chk_clean_lig)
        fuse_v.addWidget(self.chk_auto_reproject)

        self.lbl_surf_hint = QtWidgets.QLabel()
        self.lbl_surf_hint.setWordWrap(True)
        self.lbl_surf_hint.setStyleSheet(
            "background:#F1F5F9; color:#475569; border-radius:4px; padding:4px 8px; font-size:11px;"
        )
        self.lbl_surf_hint.setVisible(False)
        fuse_v.addWidget(self.lbl_surf_hint)

        self.spin_grid.valueChanged.connect(self._update_surf_hint)
        self.spin_gauss_res.valueChanged.connect(self._update_surf_hint)
        self.spin_probe.valueChanged.connect(self._update_surf_hint)

        fuse_btns = QtWidgets.QHBoxLayout()
        self.btn_fuse = QtWidgets.QPushButton()
        self.btn_fuse.setMinimumHeight(34)
        self.btn_fuse.clicked.connect(lambda _checked=False: self._fuse_and_project())
        self.btn_proj_only = QtWidgets.QPushButton()
        self.btn_proj_only.setMinimumHeight(34)
        self.btn_proj_only.clicked.connect(self._manual_reproject_only)
        self.btn_clear_surface = QtWidgets.QPushButton()
        self.btn_clear_surface.setMinimumHeight(34)
        self.btn_clear_surface.clicked.connect(self._clear_fused_surface)
        fuse_btns.addWidget(self.btn_fuse, 2)
        fuse_btns.addWidget(self.btn_proj_only, 1)
        fuse_btns.addWidget(self.btn_clear_surface, 1)
        fuse_v.addLayout(fuse_btns)
        self.tab_builder.addTab(tab_surf, "")

        # --- Tab 1: Cartoon Ribbon + H-Bonds / Disulfide / Auto-Struts ---
        tab_cart = QtWidgets.QWidget()
        cart_v = QtWidgets.QVBoxLayout(tab_cart)
        c_dim_row = QtWidgets.QHBoxLayout()
        self.lbl_c_width = QtWidgets.QLabel()
        self.spin_c_width = QtWidgets.QDoubleSpinBox()
        self.spin_c_width.setRange(1.2, 6.0)
        self.spin_c_width.setSingleStep(0.2)
        self.lbl_c_thick = QtWidgets.QLabel()
        self.spin_c_thick = QtWidgets.QDoubleSpinBox()
        self.spin_c_thick.setRange(0.6, 4.0)
        self.spin_c_thick.setSingleStep(0.1)
        self.lbl_c_coil = QtWidgets.QLabel()
        self.spin_c_coil = QtWidgets.QDoubleSpinBox()
        self.spin_c_coil.setRange(0.8, 4.0)
        self.spin_c_coil.setSingleStep(0.1)
        c_dim_row.addWidget(self.lbl_c_width)
        c_dim_row.addWidget(self.spin_c_width)
        c_dim_row.addWidget(self.lbl_c_thick)
        c_dim_row.addWidget(self.spin_c_thick)
        c_dim_row.addWidget(self.lbl_c_coil)
        c_dim_row.addWidget(self.spin_c_coil)
        cart_v.addLayout(c_dim_row)

        hb_row = QtWidgets.QHBoxLayout()
        self.lbl_hbond_mode = QtWidgets.QLabel()
        self.combo_hbond = QtWidgets.QComboBox()
        for val in ("alpha_beta", "beta_only", "all", "off"):
            self.combo_hbond.addItem("", val)
        self.lbl_strut_mm = QtWidgets.QLabel()
        self.spin_hbond_mm = QtWidgets.QDoubleSpinBox()
        self.spin_hbond_mm.setRange(0.8, 3.5)
        self.spin_hbond_mm.setSingleStep(0.2)
        self.btn_hb_color = QtWidgets.QPushButton()
        self.btn_hb_color.setMinimumWidth(92)
        self.btn_hb_color.clicked.connect(
            lambda: self._pick_inline_color("hbond", self.btn_hb_color)
        )
        hb_row.addWidget(self.lbl_hbond_mode)
        hb_row.addWidget(self.combo_hbond, 1)
        hb_row.addWidget(self.lbl_strut_mm)
        hb_row.addWidget(self.spin_hbond_mm)
        hb_row.addWidget(self.btn_hb_color)
        cart_v.addLayout(hb_row)

        ss_row = QtWidgets.QHBoxLayout()
        self.chk_disulfide = QtWidgets.QCheckBox()
        self.btn_ss_color = QtWidgets.QPushButton()
        self.btn_ss_color.setMinimumWidth(92)
        self.btn_ss_color.clicked.connect(
            lambda: self._pick_inline_color("disulfide", self.btn_ss_color)
        )
        ss_row.addWidget(self.chk_disulfide, 1)
        ss_row.addWidget(self.btn_ss_color)
        cart_v.addLayout(ss_row)

        auto_row = QtWidgets.QHBoxLayout()
        self.chk_autostruts = QtWidgets.QCheckBox()
        self.chk_verify_hbonds = QtWidgets.QCheckBox()
        auto_row.addWidget(self.chk_autostruts, 1)
        auto_row.addWidget(self.chk_verify_hbonds, 1)
        cart_v.addLayout(auto_row)

        lig_row = QtWidgets.QHBoxLayout()
        self.chk_clean_cartoon_lig = QtWidgets.QCheckBox()
        lig_row.addWidget(self.chk_clean_cartoon_lig)
        cart_v.addLayout(lig_row)

        plddt_row = QtWidgets.QHBoxLayout()
        self.chk_trim_plddt = QtWidgets.QCheckBox()
        self.lbl_plddt_cutoff = QtWidgets.QLabel()
        self.spin_plddt_cutoff = QtWidgets.QDoubleSpinBox()
        self.spin_plddt_cutoff.setRange(20.0, 90.0)
        self.spin_plddt_cutoff.setSingleStep(5.0)
        self.spin_plddt_cutoff.setDecimals(1)
        plddt_row.addWidget(self.chk_trim_plddt, 1)
        plddt_row.addWidget(self.lbl_plddt_cutoff)
        plddt_row.addWidget(self.spin_plddt_cutoff)
        cart_v.addLayout(plddt_row)

        c_btn_row = QtWidgets.QHBoxLayout()
        self.btn_build_cartoon = QtWidgets.QPushButton()
        self.btn_build_cartoon.setMinimumHeight(34)
        self.btn_build_cartoon.clicked.connect(self._build_cartoon)
        self.btn_clear_cartoon_struts = QtWidgets.QPushButton()
        self.btn_clear_cartoon_struts.setMinimumHeight(34)
        self.btn_clear_cartoon_struts.clicked.connect(self._clear_cartoon_struts)
        c_btn_row.addWidget(self.btn_build_cartoon, 2)
        c_btn_row.addWidget(self.btn_clear_cartoon_struts, 1)
        cart_v.addLayout(c_btn_row)
        self.tab_builder.addTab(tab_cart, "")

        # --- Tab 2: Small-Molecule Ball-and-Stick / Multi-Bonds / Pi-Rings ---
        tab_mol = QtWidgets.QWidget()
        mol_v = QtWidgets.QVBoxLayout(tab_mol)
        m_row1 = QtWidgets.QHBoxLayout()
        self.lbl_mol_style = QtWidgets.QLabel()
        self.combo_mol_style = QtWidgets.QComboBox()
        for val in ("ball_stick", "stick", "vdw"):
            self.combo_mol_style.addItem("", val)
        self.chk_keep_h = QtWidgets.QCheckBox()
        m_row1.addWidget(self.lbl_mol_style)
        m_row1.addWidget(self.combo_mol_style, 1)
        m_row1.addWidget(self.chk_keep_h)
        mol_v.addLayout(m_row1)

        m_row2 = QtWidgets.QHBoxLayout()
        self.lbl_atom_scale = QtWidgets.QLabel()
        self.spin_atom_scale = QtWidgets.QDoubleSpinBox()
        self.spin_atom_scale.setRange(0.20, 1.20)
        self.spin_atom_scale.setSingleStep(0.05)
        self.lbl_h_scale = QtWidgets.QLabel()
        self.spin_h_scale = QtWidgets.QDoubleSpinBox()
        self.spin_h_scale.setRange(0.15, 1.00)
        self.spin_h_scale.setSingleStep(0.05)
        self.lbl_bond_r = QtWidgets.QLabel()
        self.spin_bond_r = QtWidgets.QDoubleSpinBox()
        self.spin_bond_r.setRange(0.10, 0.80)
        self.spin_bond_r.setSingleStep(0.04)
        m_row2.addWidget(self.lbl_atom_scale)
        m_row2.addWidget(self.spin_atom_scale)
        m_row2.addWidget(self.lbl_h_scale)
        m_row2.addWidget(self.spin_h_scale)
        m_row2.addWidget(self.lbl_bond_r)
        m_row2.addWidget(self.spin_bond_r)
        mol_v.addLayout(m_row2)

        m_row3 = QtWidgets.QHBoxLayout()
        self.chk_multi_bonds = QtWidgets.QCheckBox()
        self.lbl_aromatic = QtWidgets.QLabel()
        self.combo_aromatic = QtWidgets.QComboBox()
        for val in ("kekule", "pi_ring"):
            self.combo_aromatic.addItem("", val)
        m_row3.addWidget(self.chk_multi_bonds)
        m_row3.addWidget(self.lbl_aromatic)
        m_row3.addWidget(self.combo_aromatic, 1)
        mol_v.addLayout(m_row3)

        m_row4 = QtWidgets.QHBoxLayout()
        self.chk_cpk_colors = QtWidgets.QCheckBox()
        self.btn_carbon_color = QtWidgets.QPushButton()
        self.btn_carbon_color.setFixedWidth(74)
        self.btn_carbon_color.clicked.connect(
            lambda: self._pick_inline_color("carbon", self.btn_carbon_color)
        )
        self.btn_pi_color = QtWidgets.QPushButton()
        self.btn_pi_color.setFixedWidth(74)
        self.btn_pi_color.clicked.connect(
            lambda: self._pick_inline_color("pi", self.btn_pi_color)
        )
        m_row4.addWidget(self.chk_cpk_colors, 1)
        m_row4.addWidget(self.btn_carbon_color)
        m_row4.addWidget(self.btn_pi_color)
        mol_v.addLayout(m_row4)

        mol_btns = QtWidgets.QHBoxLayout()
        self.btn_build_mol = QtWidgets.QPushButton()
        self.btn_build_mol.setMinimumHeight(34)
        self.btn_build_mol.clicked.connect(self._build_molecule)
        self.btn_clear_mol = QtWidgets.QPushButton()
        self.btn_clear_mol.setMinimumHeight(34)
        self.btn_clear_mol.clicked.connect(self._clear_molecule_mesh)
        mol_btns.addWidget(self.btn_build_mol, 2)
        mol_btns.addWidget(self.btn_clear_mol, 1)
        mol_v.addLayout(mol_btns)
        self.tab_builder.addTab(tab_mol, "")

        # --- Tab 3: Magnets & Pocket Clipping ---
        tab_mag = QtWidgets.QWidget()
        mag_v = QtWidgets.QVBoxLayout(tab_mag)
        self.chk_magnet_enable = QtWidgets.QCheckBox()
        mag_v.addWidget(self.chk_magnet_enable)

        split_row = QtWidgets.QHBoxLayout()
        self.chk_split_enable = QtWidgets.QCheckBox()
        self.lbl_split_axis = QtWidgets.QLabel()
        self.combo_split_axis = QtWidgets.QComboBox()
        for ax in ("x", "y", "z"):
            self.combo_split_axis.addItem(ax.upper(), ax)
        self.lbl_split_offset = QtWidgets.QLabel()
        self.spin_split_offset = QtWidgets.QDoubleSpinBox()
        self.spin_split_offset.setRange(-100.0, 100.0)
        self.spin_split_offset.setSingleStep(2.0)
        split_row.addWidget(self.chk_split_enable, 1)
        split_row.addWidget(self.lbl_split_axis)
        split_row.addWidget(self.combo_split_axis)
        split_row.addWidget(self.lbl_split_offset)
        split_row.addWidget(self.spin_split_offset)
        mag_v.addLayout(split_row)

        mspec_row = QtWidgets.QHBoxLayout()
        self.lbl_mag_diam = QtWidgets.QLabel()
        self.spin_mag_diam = QtWidgets.QDoubleSpinBox()
        self.spin_mag_diam.setRange(2.0, 12.0)
        self.spin_mag_diam.setSingleStep(0.5)
        self.lbl_mag_depth = QtWidgets.QLabel()
        self.spin_mag_depth = QtWidgets.QDoubleSpinBox()
        self.spin_mag_depth.setRange(1.0, 8.0)
        self.spin_mag_depth.setSingleStep(0.5)
        self.lbl_mag_tol = QtWidgets.QLabel()
        self.spin_mag_tol = QtWidgets.QDoubleSpinBox()
        self.spin_mag_tol.setRange(0.05, 0.60)
        self.spin_mag_tol.setSingleStep(0.05)
        self.lbl_mag_pairs = QtWidgets.QLabel()
        self.spin_mag_pairs = QtWidgets.QSpinBox()
        self.spin_mag_pairs.setRange(1, 4)
        mspec_row.addWidget(self.lbl_mag_diam)
        mspec_row.addWidget(self.spin_mag_diam)
        mspec_row.addWidget(self.lbl_mag_depth)
        mspec_row.addWidget(self.spin_mag_depth)
        mspec_row.addWidget(self.lbl_mag_tol)
        mspec_row.addWidget(self.spin_mag_tol)
        mspec_row.addWidget(self.lbl_mag_pairs)
        mspec_row.addWidget(self.spin_mag_pairs)
        mag_v.addLayout(mspec_row)

        meng_row = QtWidgets.QHBoxLayout()
        self.lbl_mag_engine = QtWidgets.QLabel()
        self.combo_mag_engine = QtWidgets.QComboBox()
        for val in ("auto", "negative_part"):
            self.combo_mag_engine.addItem("", val)
        meng_row.addWidget(self.lbl_mag_engine)
        meng_row.addWidget(self.combo_mag_engine, 1)
        mag_v.addLayout(meng_row)

        mbtn_row = QtWidgets.QHBoxLayout()
        self.btn_preview_magnets = QtWidgets.QPushButton()
        self.btn_preview_magnets.setMinimumHeight(32)
        self.btn_preview_magnets.clicked.connect(self._preview_magnets)
        self.btn_clear_magnets = QtWidgets.QPushButton()
        self.btn_clear_magnets.setMinimumHeight(32)
        self.btn_clear_magnets.clicked.connect(self._clear_magnets)
        mbtn_row.addWidget(self.btn_preview_magnets, 2)
        mbtn_row.addWidget(self.btn_clear_magnets, 1)
        mag_v.addLayout(mbtn_row)
        self.tab_builder.addTab(tab_mag, "")

        step3_v.addWidget(self.tab_builder)
        right_col.addWidget(self.box_fuse)

        # Right Column: Step 4 Native 3MF Engine
        self.box_export = QtWidgets.QGroupBox()
        exp_v = QtWidgets.QVBoxLayout(self.box_export)

        size_grid = QtWidgets.QGridLayout()
        self.radio_longest_edge = QtWidgets.QRadioButton()
        self.spin_size_mm = QtWidgets.QDoubleSpinBox()
        self.spin_size_mm.setRange(10.0, 400.0)
        self.spin_size_mm.setSingleStep(5.0)
        self.spin_size_mm.setDecimals(2)

        self.radio_scale = QtWidgets.QRadioButton()
        self.spin_scale = QtWidgets.QDoubleSpinBox()
        self.spin_scale.setRange(0.05, 50.0)
        self.spin_scale.setSingleStep(0.1)
        self.spin_scale.setDecimals(3)

        self.radio_longest_edge.toggled.connect(self._update_export_controls)
        self.radio_scale.toggled.connect(self._update_export_controls)

        size_grid.addWidget(self.radio_longest_edge, 0, 0)
        size_grid.addWidget(self.spin_size_mm, 0, 1)
        size_grid.addWidget(self.radio_scale, 1, 0)
        size_grid.addWidget(self.spin_scale, 1, 1)
        exp_v.addLayout(size_grid)

        smooth_row = QtWidgets.QHBoxLayout()
        self.chk_smooth = QtWidgets.QCheckBox()
        self.spin_smooth_mm = QtWidgets.QDoubleSpinBox()
        self.spin_smooth_mm.setRange(0.05, 1.00)
        self.spin_smooth_mm.setSingleStep(0.01)
        self.spin_smooth_mm.setDecimals(3)
        self.lbl_smooth_mm = QtWidgets.QLabel()
        self.chk_smooth.toggled.connect(self._update_export_controls)
        smooth_row.addWidget(self.chk_smooth)
        smooth_row.addWidget(self.spin_smooth_mm)
        smooth_row.addWidget(self.lbl_smooth_mm)
        smooth_row.addStretch()
        exp_v.addLayout(smooth_row)

        self.chk_remove_cavities = QtWidgets.QCheckBox()
        exp_v.addWidget(self.chk_remove_cavities)

        self.chk_carry_colors = QtWidgets.QCheckBox()
        self.chk_carry_colors.toggled.connect(self._update_export_controls)
        exp_v.addWidget(self.chk_carry_colors)

        merge_row = QtWidgets.QHBoxLayout()
        self.chk_merge_colors = QtWidgets.QCheckBox()
        self.spin_merge_count = QtWidgets.QSpinBox()
        self.spin_merge_count.setRange(2, 16)
        self.lbl_merge_colors = QtWidgets.QLabel()
        self.chk_merge_colors.toggled.connect(self._update_export_controls)
        merge_row.addSpacing(18)
        merge_row.addWidget(self.chk_merge_colors)
        merge_row.addWidget(self.spin_merge_count)
        merge_row.addWidget(self.lbl_merge_colors)
        merge_row.addStretch()
        exp_v.addLayout(merge_row)

        snap_row = QtWidgets.QHBoxLayout()
        self.chk_snap_palette = QtWidgets.QCheckBox()
        snap_row.addSpacing(18)
        snap_row.addWidget(self.chk_snap_palette)
        exp_v.addLayout(snap_row)

        self.btn_preview_cost = QtWidgets.QPushButton()
        self.btn_preview_cost.setMinimumHeight(30)
        self.btn_preview_cost.clicked.connect(self._preview_mesh_and_cost)
        exp_v.addWidget(self.btn_preview_cost)

        meta_grid = QtWidgets.QGridLayout()
        self.lbl_parts_mode = QtWidgets.QLabel()
        self.combo_parts = QtWidgets.QComboBox()
        for val in ("single", "per_chain", "per_model"):
            self.combo_parts.addItem("", val)
        self.lbl_slicer_mode = QtWidgets.QLabel()
        self.combo_slicer = QtWidgets.QComboBox()
        for val in ("bambu", "bambu_subparts", "prusa", "standard"):
            self.combo_slicer.addItem("", val)
        self.combo_slicer.currentIndexChanged.connect(self._update_export_controls)
        self.lbl_subpart_res = QtWidgets.QLabel()
        self.spin_subpart_res = QtWidgets.QSpinBox()
        self.spin_subpart_res.setRange(80, 400)
        self.spin_subpart_res.setSingleStep(20)
        self.spin_subpart_res.setValue(240)
        self.lbl_subpart_res_hint = QtWidgets.QLabel()
        self.lbl_subpart_res_hint.setStyleSheet("color:#64748B; font-size:11px;")
        self.subpart_res_row = QtWidgets.QWidget()
        sr_h = QtWidgets.QHBoxLayout(self.subpart_res_row)
        sr_h.setContentsMargins(0, 0, 0, 0)
        sr_h.addWidget(self.spin_subpart_res)
        sr_h.addWidget(self.lbl_subpart_res_hint, 1)
        self.lbl_auto_orient = QtWidgets.QLabel()
        self.combo_auto_orient = QtWidgets.QComboBox()
        for val in ("off", "min_toolchanges", "min_support"):
            self.combo_auto_orient.addItem("", val)
        meta_grid.addWidget(self.lbl_parts_mode, 0, 0)
        meta_grid.addWidget(self.combo_parts, 0, 1)
        meta_grid.addWidget(self.lbl_slicer_mode, 1, 0)
        meta_grid.addWidget(self.combo_slicer, 1, 1)
        meta_grid.addWidget(self.lbl_subpart_res, 2, 0)
        meta_grid.addWidget(self.subpart_res_row, 2, 1)
        meta_grid.addWidget(self.lbl_auto_orient, 3, 0)
        meta_grid.addWidget(self.combo_auto_orient, 3, 1)
        meta_grid.setColumnStretch(1, 1)
        exp_v.addLayout(meta_grid)

        self.lbl_orient_cmp = QtWidgets.QLabel()
        self.lbl_orient_cmp.setWordWrap(True)
        self.lbl_orient_cmp.setStyleSheet(
            "background:#F1F5F9; color:#334155; border-radius:4px; padding:4px 8px; font-size:11px;"
        )
        self.lbl_orient_cmp.setVisible(False)
        exp_v.addWidget(self.lbl_orient_cmp)

        self.chk_print_check = QtWidgets.QCheckBox()
        exp_v.addWidget(self.chk_print_check)

        dir_row = QtWidgets.QHBoxLayout()
        self.lbl_export_dir = QtWidgets.QLabel()
        self.edit_export_dir = QtWidgets.QLineEdit()
        self.btn_browse_dir = QtWidgets.QPushButton()
        self.btn_browse_dir.clicked.connect(self._browse_export_dir)
        dir_row.addWidget(self.lbl_export_dir)
        dir_row.addWidget(self.edit_export_dir, 1)
        dir_row.addWidget(self.btn_browse_dir)
        exp_v.addLayout(dir_row)

        exp_btns = QtWidgets.QHBoxLayout()
        self.btn_export_3mf = QtWidgets.QPushButton()
        self.btn_export_3mf.setMinimumHeight(38)
        self.btn_export_3mf.setStyleSheet("background-color:#059669; color:white; font-weight:bold; border-radius:5px;")
        self.btn_export_3mf.clicked.connect(lambda: self._export_3mf(auto_fuse=False))

        self.btn_one_click_all = QtWidgets.QPushButton()
        self.btn_one_click_all.setMinimumHeight(38)
        self.btn_one_click_all.setStyleSheet("background-color:#0284C7; color:white; font-weight:bold; border-radius:5px;")
        self.btn_one_click_all.clicked.connect(lambda: self._export_3mf(auto_fuse=True))

        exp_btns.addWidget(self.btn_export_3mf, 1)
        exp_btns.addWidget(self.btn_one_click_all, 1)
        exp_v.addLayout(exp_btns)

        self.btn_order_pdbprint = QtWidgets.QPushButton()
        self.btn_order_pdbprint.setMinimumHeight(30)
        self.btn_order_pdbprint.setStyleSheet("background-color:#4F46E5; color:white; font-weight:bold; border-radius:5px;")
        self.btn_order_pdbprint.clicked.connect(self._open_pdbprint_cloud)
        exp_v.addWidget(self.btn_order_pdbprint)
        right_col.addWidget(self.box_export, 1)

        prog_row = QtWidgets.QHBoxLayout()
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setFixedHeight(16)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.hide()
        self.lbl_elapsed = QtWidgets.QLabel()
        self.lbl_elapsed.setStyleSheet("color:#64748B; font-size:11px;")
        self.lbl_elapsed.hide()
        self.btn_cancel_task = QtWidgets.QPushButton()
        self.btn_cancel_task.setFixedHeight(22)
        self.btn_cancel_task.clicked.connect(self._cancel_active_worker)
        self.btn_cancel_task.hide()
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.lbl_elapsed)
        prog_row.addWidget(self.btn_cancel_task)
        root_layout.addLayout(prog_row)

        status_row = QtWidgets.QHBoxLayout()
        self.lbl_status = QtWidgets.QLabel()
        self.lbl_status.setWordWrap(True)
        self.chk_auto_update = QtWidgets.QCheckBox()
        self.chk_auto_update.setStyleSheet("color:#64748B; font-size:11px;")
        status_row.addWidget(self.lbl_status, 1)
        status_row.addWidget(self.chk_auto_update)
        root_layout.addLayout(status_row)

    def _estimate_surf_cost(self, struct_obj, engine, grid, gauss_res, probe, auto_grid):
        from .cx_surface import compute_auto_grid_spacing
        atoms = getattr(struct_obj, "atoms", None)
        if atoms is None or len(atoms) == 0:
            return grid, 0.0, grid
        coords = np.asarray(atoms.scene_coords, dtype=np.float32)
        span = np.maximum(coords.max(axis=0) - coords.min(axis=0), 1.0)
        pad = 2.0 * float(probe) + 4.0 if engine == "ses" else 3.0 * float(gauss_res) + 4.0
        target_mm = float(self.spin_size_mm.value()) if self.radio_longest_edge.isChecked() else 120.0
        scale_val = float(self.spin_scale.value()) if not self.radio_longest_edge.isChecked() else None
        rec_grid = compute_auto_grid_spacing(
            coords, target_longest_mm=target_mm, scale_mm_per_angstrom=scale_val, engine=engine, resolution=gauss_res
        )
        eff_grid = rec_grid if auto_grid else max(0.20, float(grid))
        dims = (span + 2.0 * pad) / eff_grid
        mvox = float(dims[0] * dims[1] * dims[2]) / 1e6
        if mvox > 35.0:
            vol_a3 = float((span[0] + 2.0 * pad) * (span[1] + 2.0 * pad) * (span[2] + 2.0 * pad))
            safe_g = round((vol_a3 / 35_000_000.0) ** (1.0 / 3.0), 2)
            rec_grid = max(rec_grid, safe_g)
        return eff_grid, mvox, round(rec_grid, 2)

    def _update_surf_hint(self):
        if self._loading_prefs:
            return
        structs = all_atomic_structures(self.session)
        if not structs:
            self.lbl_surf_hint.setVisible(False)
            return
        engine = self.combo_surf_engine.currentData() or "ses"
        eff_grid, mvox, rec_grid = self._estimate_surf_cost(
            structs[0],
            engine,
            round(self.spin_grid.value(), 2),
            round(self.spin_gauss_res.value(), 2),
            round(self.spin_probe.value(), 2),
            self.chk_auto_grid.isChecked(),
        )
        if not self.chk_auto_grid.isChecked() and mvox > 25.0:
            self.lbl_surf_hint.setStyleSheet(
                "background:#FEF3C7; color:#92400E; border:1px solid #F59E0B; "
                "border-radius:4px; padding:4px 8px; font-size:11px; font-weight:600;"
            )
            self.lbl_surf_hint.setText(self._tr("surf_hint_warn", grid=eff_grid, mvox=mvox, rec=rec_grid))
        else:
            self.lbl_surf_hint.setStyleSheet(
                "background:#F1F5F9; color:#475569; border-radius:4px; padding:4px 8px; font-size:11px;"
            )
            self.lbl_surf_hint.setText(self._tr("surf_hint_ready", eff=eff_grid, mvox=mvox))
        self.lbl_surf_hint.setVisible(True)

    def _update_surface_controls(self):
        is_gauss = (self.combo_surf_engine.currentData() or "ses") == "gaussian"
        self.lbl_gauss_res.setVisible(is_gauss)
        self.spin_gauss_res.setVisible(is_gauss)
        self.lbl_probe.setVisible(not is_gauss)
        self.spin_probe.setVisible(not is_gauss)
        self.spin_grid.setEnabled(not self.chk_auto_grid.isChecked())
        self._update_surf_hint()

    def _update_export_controls(self):
        by_edge = self.radio_longest_edge.isChecked()
        self.spin_size_mm.setEnabled(by_edge)
        self.spin_scale.setEnabled(not by_edge)
        self.spin_smooth_mm.setEnabled(self.chk_smooth.isChecked())
        carry = self.chk_carry_colors.isChecked()
        self.chk_merge_colors.setEnabled(carry)
        self.spin_merge_count.setEnabled(carry and self.chk_merge_colors.isChecked())
        self.chk_snap_palette.setEnabled(carry)
        is_sub = (self.combo_slicer.currentData() or "bambu") == "bambu_subparts"
        self.lbl_subpart_res.setVisible(is_sub)
        self.subpart_res_row.setVisible(is_sub)

    def _on_language_changed(self):
        lang = self.combo_lang.currentData()
        if lang and lang != self.lang:
            self._apply_language(lang, save_pref=True)

    def _apply_language(self, lang, save_pref=True):
        self.lang = lang if lang in I18N else "zh"
        if save_pref:
            self.prefs["lang"] = self.lang
            save_ui_prefs(self.prefs)

        self.tool_window.title = f"{self._tr('win_title')} (v{self._app_version})"
        self.lbl_header_title.setText(self._tr("header_title"))
        self.lbl_version.setText(f"v{self._app_version}")
        self.lbl_header_sub.setText(self._tr("header_sub"))
        self.lbl_lang.setText(self._tr("lang_label"))
        self.btn_check_update.setText(self._tr("btn_check_update"))
        self.btn_help.setText(self._tr("btn_help"))
        self.btn_reset.setText(self._tr("btn_reset"))
        self.chk_auto_update.setText(self._tr("chk_auto_update"))
        self.btn_upgrade_now.setText(self._tr("btn_upgrade_now"))
        self.btn_dismiss_update.setText(self._tr("btn_dismiss_update"))
        if self._pending_update_info:
            self._refresh_update_banner_text()

        self.box_preset.setTitle(self._tr("box_preset"))
        self.lbl_scheme.setText(self._tr("lbl_scheme"))
        for k, btn in self.preset_btns.items():
            btn.setText(self._tr(k))

        self.box_colors.setTitle(self._tr("box_colors"))
        self.lbl_color_count.setText(self._tr("lbl_color_count"))
        self.lbl_contact_dist.setText(self._tr("lbl_contact_dist"))

        self.box_strat.setTitle(self._tr("box_strat"))
        self.lbl_strategy.setText(self._tr("lbl_strategy"))
        strat_keys = (
            "strat_strict_neighbor_entity",
            "strat_entity_graph",
            "strat_entity_shades",
            "strat_graph",
            "strat_secondary_structure",
            "strat_plddt_confidence",
        )
        self.combo_strategy.blockSignals(True)
        for i, sk in enumerate(strat_keys):
            self.combo_strategy.setItemText(i, self._tr(sk))
        self.combo_strategy.blockSignals(False)

        self.btn_apply_color.setText(self._tr("btn_apply_color"))
        self.btn_shuffle.setText(self._tr("btn_shuffle"))
        self.btn_scan_groups.setText(self._tr("btn_scan_groups"))

        self.box_manual.setTitle(self._tr("box_manual"))
        if getattr(self, "lbl_manual_placeholder", None) is not None:
            try:
                self.lbl_manual_placeholder.setText(self._tr("manual_placeholder"))
            except RuntimeError:
                pass

        self.box_fuse.setTitle(self._tr("box_fuse"))
        self.tab_builder.setTabText(0, self._tr("tab_surface"))
        self.tab_builder.setTabText(1, self._tr("tab_cartoon"))
        self.tab_builder.setTabText(2, self._tr("tab_molecule"))
        self.tab_builder.setTabText(3, self._tr("tab_magnets"))

        self.lbl_surf_engine.setText(self._tr("lbl_surf_engine"))
        self.combo_surf_engine.blockSignals(True)
        for i in range(self.combo_surf_engine.count()):
            val = self.combo_surf_engine.itemData(i)
            if val:
                self.combo_surf_engine.setItemText(i, self._tr(f"surf_eng_{val}"))
        self.combo_surf_engine.blockSignals(False)
        self.lbl_gauss_res.setText(self._tr("lbl_gauss_res"))
        self.lbl_probe.setText(self._tr("lbl_probe"))
        self.lbl_grid.setText(self._tr("lbl_grid"))
        self.lbl_zone.setText(self._tr("lbl_zone"))
        self.chk_auto_grid.setText(self._tr("chk_auto_grid"))
        self.chk_clean_lig.setText(self._tr("chk_clean_lig"))
        self.chk_auto_reproject.setText(self._tr("chk_auto_reproject"))
        self.btn_fuse.setText(self._tr("btn_fuse"))
        self.btn_proj_only.setText(self._tr("btn_reproject"))
        self.btn_clear_surface.setText(self._tr("btn_clear_surface"))

        self.lbl_c_width.setText(self._tr("lbl_c_width"))
        self.lbl_c_thick.setText(self._tr("lbl_c_thick"))
        self.lbl_c_coil.setText(self._tr("lbl_c_coil"))
        self.lbl_hbond_mode.setText(self._tr("lbl_hbond_mode"))
        self.combo_hbond.blockSignals(True)
        for i, hk in enumerate(("hb_alpha_beta", "hb_beta_only", "hb_all", "hb_off")):
            self.combo_hbond.setItemText(i, self._tr(hk))
        self.combo_hbond.blockSignals(False)
        self.lbl_strut_mm.setText(self._tr("lbl_strut_mm"))
        self.btn_hb_color.setText(self._tr("btn_hb_color"))
        self.chk_disulfide.setText(self._tr("chk_disulfide"))
        self.btn_ss_color.setText(self._tr("btn_ss_color"))
        self.chk_autostruts.setText(self._tr("chk_autostruts"))
        self.chk_verify_hbonds.setText(self._tr("chk_verify_hbonds"))
        self.chk_clean_cartoon_lig.setText(self._tr("chk_clean_cartoon_lig"))
        self.chk_trim_plddt.setText(self._tr("chk_trim_plddt"))
        self.lbl_plddt_cutoff.setText(self._tr("lbl_plddt_cutoff"))
        self.btn_build_cartoon.setText(self._tr("btn_build_cartoon"))
        self.btn_clear_cartoon_struts.setText(self._tr("btn_clear_cartoon_struts"))

        self.lbl_mol_style.setText(self._tr("lbl_mol_style"))
        self.combo_mol_style.blockSignals(True)
        for i, mk in enumerate(("mol_ball_stick", "mol_stick", "mol_vdw")):
            self.combo_mol_style.setItemText(i, self._tr(mk))
        self.combo_mol_style.blockSignals(False)
        self.chk_keep_h.setText(self._tr("chk_keep_h"))
        self.lbl_atom_scale.setText(self._tr("lbl_atom_scale"))
        self.lbl_h_scale.setText(self._tr("lbl_h_scale"))
        self.lbl_bond_r.setText(self._tr("lbl_bond_r"))
        self.chk_multi_bonds.setText(self._tr("chk_multi_bonds"))
        self.lbl_aromatic.setText(self._tr("lbl_aromatic"))
        self.combo_aromatic.blockSignals(True)
        for i, ak in enumerate(("aro_kekule", "aro_pi_ring")):
            self.combo_aromatic.setItemText(i, self._tr(ak))
        self.combo_aromatic.blockSignals(False)
        self.chk_cpk_colors.setText(self._tr("chk_cpk_colors"))
        self.btn_carbon_color.setText(self._tr("btn_carbon_color"))
        self.btn_pi_color.setText(self._tr("btn_pi_color"))
        self.btn_build_mol.setText(self._tr("btn_build_mol"))
        self.btn_clear_mol.setText(self._tr("btn_clear_mol"))

        self.chk_magnet_enable.setText(self._tr("chk_magnet_enable"))
        self.chk_split_enable.setText(self._tr("chk_split_enable"))
        self.lbl_split_axis.setText(self._tr("lbl_split_axis"))
        self.lbl_split_offset.setText(self._tr("lbl_split_offset"))
        self.lbl_mag_diam.setText(self._tr("lbl_mag_diam"))
        self.lbl_mag_depth.setText(self._tr("lbl_mag_depth"))
        self.lbl_mag_tol.setText(self._tr("lbl_mag_tol"))
        self.lbl_mag_pairs.setText(self._tr("lbl_mag_pairs"))
        self.lbl_mag_engine.setText(self._tr("lbl_mag_engine"))
        self.combo_mag_engine.blockSignals(True)
        for i, mk in enumerate(("mag_eng_auto", "mag_eng_negpart")):
            self.combo_mag_engine.setItemText(i, self._tr(mk))
        self.combo_mag_engine.blockSignals(False)
        self.btn_preview_magnets.setText(self._tr("btn_preview_magnets"))
        self.btn_clear_magnets.setText(self._tr("btn_clear_magnets"))

        self.box_export.setTitle(self._tr("box_export"))
        self.radio_longest_edge.setText(self._tr("radio_longest_edge"))
        self.radio_scale.setText(self._tr("radio_scale"))
        self.chk_smooth.setText(self._tr("chk_smooth"))
        self.chk_remove_cavities.setText(self._tr("chk_remove_cavities"))
        self.lbl_smooth_mm.setText(self._tr("suffix_mm"))
        self.chk_carry_colors.setText(self._tr("chk_carry_colors"))
        self.chk_merge_colors.setText(self._tr("chk_merge_colors"))
        self.lbl_merge_colors.setText(self._tr("suffix_colors"))
        self.chk_snap_palette.setText(self._tr("chk_snap_palette"))
        self.btn_preview_cost.setText(self._tr("btn_preview_cost"))
        self.lbl_parts_mode.setText(self._tr("lbl_parts_mode"))
        self.lbl_slicer_mode.setText(self._tr("lbl_slicer_mode"))
        self.lbl_subpart_res.setText(self._tr("lbl_subpart_res"))
        self.lbl_subpart_res_hint.setText(self._tr("lbl_subpart_res_hint"))
        self.lbl_auto_orient.setText(self._tr("lbl_auto_orient"))

        self.combo_parts.blockSignals(True)
        for i, k in enumerate(("parts_single", "parts_per_chain", "parts_per_model")):
            self.combo_parts.setItemText(i, self._tr(k))
        self.combo_parts.blockSignals(False)

        self.combo_slicer.blockSignals(True)
        for i in range(self.combo_slicer.count()):
            val = self.combo_slicer.itemData(i)
            if val:
                self.combo_slicer.setItemText(i, self._tr(f"slicer_{val}"))
        self.combo_slicer.blockSignals(False)

        self.combo_auto_orient.blockSignals(True)
        for i, k in enumerate(("orient_off", "orient_min_toolchanges", "orient_min_support")):
            self.combo_auto_orient.setItemText(i, self._tr(k))
        self.combo_auto_orient.blockSignals(False)

        self.chk_print_check.setText(self._tr("chk_print_check"))
        self.lbl_export_dir.setText(self._tr("lbl_export_dir"))
        self.btn_browse_dir.setText(self._tr("btn_browse"))
        self.btn_export_3mf.setText(self._tr("btn_export_3mf"))
        self.btn_one_click_all.setText(self._tr("btn_one_click"))
        self.btn_order_pdbprint.setText(self._tr("btn_order_pdbprint"))
        self.btn_cancel_task.setText(self._tr("btn_cancel"))

        if self.current_colors:
            self._rebuild_swatches()
        if self._last_stats_mode is not None:
            mode, ch_map, diag = self._last_stats_mode
            self._update_color_stats_label(ch_map, mode=mode, diag=diag)
        else:
            self.lbl_color_stats.setText(self._tr("stats_empty"))
        if self._last_group_view is not None:
            self._rebuild_manual_panel(*self._last_group_view)
        self.lbl_status.setText(self._tr("status_ready"))

    def _rebuild_swatches(self):
        for b in self.color_buttons:
            self.grid_layout.removeWidget(b)
            b.deleteLater()
        self.color_buttons.clear()

        cols = 4
        slot_prefix = self._tr("slot_prefix")
        for idx, hex_c in enumerate(self.current_colors):
            btn = QtWidgets.QPushButton(f"{slot_prefix} {idx + 1}\n{hex_c.upper()}")
            btn.setMinimumHeight(44)
            self._style_swatch(btn, hex_c)
            btn.clicked.connect(lambda checked=False, i=idx: self._pick_color(i))
            self.grid_layout.addWidget(btn, idx // cols, idx % cols)
            self.color_buttons.append(btn)

    def _style_swatch(self, btn, hex_c):
        c = QtGui.QColor(hex_c)
        lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
        text_color = "#111111" if lum > 140 else "#FFFFFF"
        btn.setStyleSheet(
            f"background-color: {hex_c}; color: {text_color}; "
            "font-weight: bold; border-radius: 4px; border: 1px solid #555;"
        )

    def _pick_inline_color(self, key, btn):
        cur = QtGui.QColor(self._inline_colors[key])
        col = QtWidgets.QColorDialog.getColor(cur, self.tool_window.ui_area, btn.text())
        if col.isValid():
            hex_c = col.name().upper()
            self._inline_colors[key] = hex_c
            self._style_swatch(btn, hex_c)
            self._persist_current_state()

    def _refresh_inline_swatches(self):
        self._style_swatch(self.btn_hb_color, self._inline_colors["hbond"])
        self._style_swatch(self.btn_ss_color, self._inline_colors["disulfide"])
        self._style_swatch(self.btn_carbon_color, self._inline_colors["carbon"])
        self._style_swatch(self.btn_pi_color, self._inline_colors["pi"])

    def _pick_color(self, idx):
        cur = QtGui.QColor(self.current_colors[idx])
        col = QtWidgets.QColorDialog.getColor(cur, self.tool_window.ui_area, self._tr("pick_slot_title", n=idx + 1))
        if col.isValid():
            hex_c = col.name().upper()
            self.current_colors[idx] = hex_c
            self.color_buttons[idx].setText(f"{self._tr('slot_prefix')} {idx + 1}\n{hex_c}")
            self._style_swatch(self.color_buttons[idx], hex_c)

    def _on_count_changed(self, new_count):
        while len(self.current_colors) < new_count:
            self.current_colors.append("#{:06X}".format(random.randint(0x222222, 0xEEEEEE)))
        self.current_colors = self.current_colors[:new_count]
        self._rebuild_swatches()
        if not self._loading_prefs:
            self.spin_merge_count.setValue(int(new_count))
            self._preview_strategy_stats()
        self._persist_current_state()

    def _refresh_combo(self, select_name=None):
        self.combo_name.blockSignals(True)
        self.combo_name.clear()
        for k in self.palettes:
            self.combo_name.addItem(k)
        if select_name and select_name in self.palettes:
            self.combo_name.setCurrentText(select_name)
        self.combo_name.blockSignals(False)
        cur = self.combo_name.currentText()
        if cur in self.palettes:
            self._on_select_palette(cur)

    def _on_select_palette(self, name):
        if name not in self.palettes:
            return
        self.current_colors = list(self.palettes[name])
        self.spin_count.blockSignals(True)
        self.spin_count.setValue(len(self.current_colors))
        self.spin_count.blockSignals(False)
        self._rebuild_swatches()
        if not self._loading_prefs:
            self.spin_merge_count.setValue(len(self.current_colors))
        self._persist_current_state()
        if not self._loading_prefs and self._current_chain_hex and all_atomic_structures(self.session):
            self._apply_colors(shuffle=False)

    def _restore_state_from_prefs(self):
        self._loading_prefs = True
        try:
            p = self.prefs
            pname = p.get("palette_name")
            if pname and pname in self.palettes:
                self.combo_name.blockSignals(True)
                self.combo_name.setCurrentText(pname)
                self.combo_name.blockSignals(False)
                self._on_select_palette(pname)

            cnt = int(p.get("color_count", len(self.current_colors) or 8))
            self.spin_count.blockSignals(True)
            self.spin_count.setValue(max(2, min(15, cnt)))
            self.spin_count.blockSignals(False)
            self._on_count_changed(self.spin_count.value())

            self.spin_dist.setValue(float(p.get("contact_dist", 7.0)))
            strat_idx = self.combo_strategy.findData(p.get("strategy", "strict_neighbor_entity"))
            if strat_idx >= 0:
                self.combo_strategy.setCurrentIndex(strat_idx)

            se_idx = self.combo_surf_engine.findData(p.get("surf_engine", "ses"))
            if se_idx >= 0:
                self.combo_surf_engine.setCurrentIndex(se_idx)
            self.spin_gauss_res.setValue(float(p.get("gauss_res", 3.0)))
            self.spin_probe.setValue(float(p.get("probe", 1.4)))
            self.spin_grid.setValue(float(p.get("grid", 0.65)))
            self.chk_auto_grid.setChecked(bool(p.get("auto_grid", True)))
            self.spin_zone.setValue(float(p.get("zone", 6.0)))
            self.chk_clean_lig.setChecked(bool(p.get("clean_lig", True)))
            self.chk_auto_reproject.setChecked(bool(p.get("auto_reproject", False)))
            self._update_surface_controls()

            self.tab_builder.setCurrentIndex(max(0, min(3, int(p.get("build_tab_idx", 0)))))
            self.spin_c_width.setValue(float(p.get("cartoon_width", 2.6)))
            self.spin_c_thick.setValue(float(p.get("cartoon_thickness", 1.3)))
            self.spin_c_coil.setValue(float(p.get("cartoon_coil_d", 1.5)))
            hb_idx = self.combo_hbond.findData(p.get("hbond_mode", "alpha_beta"))
            if hb_idx >= 0:
                self.combo_hbond.setCurrentIndex(hb_idx)
            self.spin_hbond_mm.setValue(float(p.get("hbond_mm", 1.4)))
            self._inline_colors["hbond"] = str(p.get("hbond_color", "#EFECE6"))
            self.chk_disulfide.setChecked(bool(p.get("enable_disulfide", True)))
            self._inline_colors["disulfide"] = str(p.get("disulfide_color", "#FACC15"))
            self.chk_autostruts.setChecked(bool(p.get("enable_autostruts", True)))
            self.chk_verify_hbonds.setChecked(bool(p.get("cartoon_verify_hbonds", False)))
            self.chk_clean_cartoon_lig.setChecked(not bool(p.get("keep_ligands", True)))
            self.chk_trim_plddt.setChecked(bool(p.get("trim_low_plddt", False)))
            self.spin_plddt_cutoff.setValue(float(p.get("plddt_cutoff", 50.0)))

            ms_idx = self.combo_mol_style.findData(p.get("mol_style", "ball_stick"))
            if ms_idx >= 0:
                self.combo_mol_style.setCurrentIndex(ms_idx)
            self.chk_keep_h.setChecked(bool(p.get("mol_keep_h", True)))
            self.spin_atom_scale.setValue(float(p.get("mol_atom_scale", 0.45)))
            self.spin_h_scale.setValue(float(p.get("mol_h_scale", 0.35)))
            self.spin_bond_r.setValue(float(p.get("mol_bond_r", 0.26)))
            self.chk_multi_bonds.setChecked(bool(p.get("mol_multi_bonds", True)))
            ar_idx = self.combo_aromatic.findData(p.get("mol_aromatic_mode", "kekule"))
            if ar_idx >= 0:
                self.combo_aromatic.setCurrentIndex(ar_idx)
            self.chk_cpk_colors.setChecked(bool(p.get("mol_apply_cpk", True)))
            self._inline_colors["carbon"] = str(p.get("mol_carbon_hex", "#6C757D"))
            self._inline_colors["pi"] = str(p.get("mol_pi_hex", "#E8C56E"))
            self._refresh_inline_swatches()

            self.chk_magnet_enable.setChecked(bool(p.get("magnet_enable", False)))
            self.chk_split_enable.setChecked(bool(p.get("split_enable", False)))
            ax_idx = self.combo_split_axis.findData(p.get("split_axis", "x"))
            if ax_idx >= 0:
                self.combo_split_axis.setCurrentIndex(ax_idx)
            self.spin_split_offset.setValue(float(p.get("split_offset_mm", 0.0)))
            self.spin_mag_diam.setValue(float(p.get("magnet_diam_mm", 4.0)))
            self.spin_mag_depth.setValue(float(p.get("magnet_depth_mm", 2.0)))
            self.spin_mag_tol.setValue(float(p.get("magnet_tol_mm", 0.20)))
            self.spin_mag_pairs.setValue(int(p.get("magnet_max_pairs", 2)))
            me_idx = self.combo_mag_engine.findData(p.get("magnet_engine", "auto"))
            if me_idx >= 0:
                self.combo_mag_engine.setCurrentIndex(me_idx)

            if p.get("export_longest_edge", True):
                self.radio_longest_edge.setChecked(True)
            else:
                self.radio_scale.setChecked(True)
            self.spin_size_mm.setValue(float(p.get("export_size_mm", 120.0)))
            self.spin_scale.setValue(float(p.get("export_scale", 1.0)))
            self.chk_smooth.setChecked(bool(p.get("export_smooth", True)))
            self.spin_smooth_mm.setValue(max(0.05, float(p.get("export_smooth_mm", 0.15))))
            self.chk_remove_cavities.setChecked(bool(p.get("export_remove_cavities", True)))
            self.chk_carry_colors.setChecked(bool(p.get("export_colors", True)))
            self.chk_merge_colors.setChecked(bool(p.get("export_merge", False)))
            self.spin_merge_count.setValue(int(p.get("export_merge_count", 8)))
            self.chk_snap_palette.setChecked(bool(p.get("export_snap_palette", False)))

            p_idx = self.combo_parts.findData(p.get("export_parts", "single"))
            if p_idx >= 0:
                self.combo_parts.setCurrentIndex(p_idx)
            s_idx = self.combo_slicer.findData(p.get("export_slicer", "bambu"))
            if s_idx >= 0:
                self.combo_slicer.setCurrentIndex(s_idx)
            self.spin_subpart_res.setValue(max(80, min(400, int(p.get("subpart_res", 240)))))
            o_idx = self.combo_auto_orient.findData(p.get("export_auto_orient", "off"))
            if o_idx >= 0:
                self.combo_auto_orient.setCurrentIndex(o_idx)

            self.chk_print_check.setChecked(bool(p.get("export_check", True)))
            self.chk_auto_update.setChecked(bool(p.get("auto_check_updates", True)))
            self.edit_export_dir.setText(p.get("export_dir") or DEFAULT_UI_PREFS["export_dir"])
            self._update_export_controls()
        finally:
            self._loading_prefs = False

    def _persist_current_state(self, *args):
        if self._loading_prefs:
            return
        self.prefs.update({
            "lang": self.lang,
            "export_dir": self.edit_export_dir.text().strip() or DEFAULT_UI_PREFS["export_dir"],
            "palette_name": self.combo_name.currentText(),
            "color_count": int(self.spin_count.value()),
            "contact_dist": round(float(self.spin_dist.value()), 2),
            "strategy": self.combo_strategy.currentData() or "strict_neighbor_entity",
            "surf_engine": self.combo_surf_engine.currentData() or "ses",
            "gauss_res": round(float(self.spin_gauss_res.value()), 2),
            "probe": round(float(self.spin_probe.value()), 2),
            "grid": round(float(self.spin_grid.value()), 2),
            "auto_grid": bool(self.chk_auto_grid.isChecked()),
            "zone": round(float(self.spin_zone.value()), 1),
            "clean_lig": bool(self.chk_clean_lig.isChecked()),
            "auto_reproject": bool(self.chk_auto_reproject.isChecked()),
            "build_tab_idx": int(self.tab_builder.currentIndex()),
            "cartoon_width": round(float(self.spin_c_width.value()), 2),
            "cartoon_thickness": round(float(self.spin_c_thick.value()), 2),
            "cartoon_coil_d": round(float(self.spin_c_coil.value()), 2),
            "hbond_mode": self.combo_hbond.currentData() or "alpha_beta",
            "hbond_mm": round(float(self.spin_hbond_mm.value()), 2),
            "hbond_color": self._inline_colors["hbond"],
            "enable_disulfide": bool(self.chk_disulfide.isChecked()),
            "disulfide_color": self._inline_colors["disulfide"],
            "enable_autostruts": bool(self.chk_autostruts.isChecked()),
            "cartoon_verify_hbonds": bool(self.chk_verify_hbonds.isChecked()),
            "keep_ligands": not bool(self.chk_clean_cartoon_lig.isChecked()),
            "trim_low_plddt": bool(self.chk_trim_plddt.isChecked()),
            "plddt_cutoff": round(float(self.spin_plddt_cutoff.value()), 1),
            "mol_style": self.combo_mol_style.currentData() or "ball_stick",
            "mol_keep_h": bool(self.chk_keep_h.isChecked()),
            "mol_atom_scale": round(float(self.spin_atom_scale.value()), 2),
            "mol_h_scale": round(float(self.spin_h_scale.value()), 2),
            "mol_bond_r": round(float(self.spin_bond_r.value()), 2),
            "mol_multi_bonds": bool(self.chk_multi_bonds.isChecked()),
            "mol_aromatic_mode": self.combo_aromatic.currentData() or "kekule",
            "mol_apply_cpk": bool(self.chk_cpk_colors.isChecked()),
            "mol_carbon_hex": self._inline_colors["carbon"],
            "mol_pi_hex": self._inline_colors["pi"],
            "magnet_enable": bool(self.chk_magnet_enable.isChecked()),
            "split_enable": bool(self.chk_split_enable.isChecked()),
            "split_axis": self.combo_split_axis.currentData() or "x",
            "split_offset_mm": round(float(self.spin_split_offset.value()), 2),
            "magnet_diam_mm": round(float(self.spin_mag_diam.value()), 2),
            "magnet_depth_mm": round(float(self.spin_mag_depth.value()), 2),
            "magnet_tol_mm": round(float(self.spin_mag_tol.value()), 2),
            "magnet_max_pairs": int(self.spin_mag_pairs.value()),
            "magnet_engine": self.combo_mag_engine.currentData() or "auto",
            "export_longest_edge": bool(self.radio_longest_edge.isChecked()),
            "export_size_mm": round(float(self.spin_size_mm.value()), 2),
            "export_scale": round(float(self.spin_scale.value()), 3),
            "export_smooth": bool(self.chk_smooth.isChecked()),
            "export_smooth_mm": round(float(self.spin_smooth_mm.value()), 3),
            "export_remove_cavities": bool(self.chk_remove_cavities.isChecked()),
            "export_colors": bool(self.chk_carry_colors.isChecked()),
            "export_merge": bool(self.chk_merge_colors.isChecked()),
            "export_merge_count": int(self.spin_merge_count.value()),
            "export_snap_palette": bool(self.chk_snap_palette.isChecked()),
            "export_parts": self.combo_parts.currentData() or "single",
            "export_slicer": self.combo_slicer.currentData() or "bambu",
            "subpart_res": int(self.spin_subpart_res.value()),
            "export_check": bool(self.chk_print_check.isChecked()),
            "export_auto_orient": self.combo_auto_orient.currentData() or "off",
            "auto_check_updates": bool(self.chk_auto_update.isChecked()),
        })
        save_ui_prefs(self.prefs)

    def _connect_persistence_signals(self):
        for w in (
            self.spin_dist, self.spin_gauss_res, self.spin_probe, self.spin_grid, self.spin_zone,
            self.spin_c_width, self.spin_c_thick, self.spin_c_coil, self.spin_hbond_mm,
            self.spin_plddt_cutoff,
            self.spin_atom_scale, self.spin_h_scale, self.spin_bond_r,
            self.spin_split_offset, self.spin_mag_diam, self.spin_mag_depth,
            self.spin_mag_tol, self.spin_mag_pairs,
            self.spin_size_mm, self.spin_scale, self.spin_smooth_mm, self.spin_merge_count,
        ):
            w.valueChanged.connect(self._persist_current_state)
        self.spin_dist.valueChanged.connect(lambda _v=0: self._loading_prefs or self._preview_strategy_stats())
        for cb in (
            self.combo_strategy, self.combo_surf_engine, self.combo_hbond, self.combo_mol_style,
            self.combo_aromatic, self.combo_split_axis, self.combo_mag_engine,
            self.combo_parts, self.combo_slicer, self.combo_auto_orient,
        ):
            cb.currentIndexChanged.connect(self._persist_current_state)
        self.tab_builder.currentChanged.connect(self._persist_current_state)
        for chk in (
            self.chk_auto_grid, self.chk_clean_lig, self.chk_auto_reproject, self.chk_disulfide,
            self.chk_autostruts, self.chk_verify_hbonds, self.chk_clean_cartoon_lig, self.chk_trim_plddt, self.chk_keep_h,
            self.chk_multi_bonds, self.chk_cpk_colors,
            self.chk_magnet_enable, self.chk_split_enable,
            self.radio_longest_edge, self.radio_scale, self.chk_smooth,
            self.chk_remove_cavities,
            self.chk_carry_colors, self.chk_merge_colors, self.chk_snap_palette,
            self.chk_print_check, self.chk_auto_update,
        ):
            chk.toggled.connect(self._persist_current_state)
        self.edit_export_dir.editingFinished.connect(self._persist_current_state)

    def _maybe_auto_check_updates(self):
        if should_auto_check(self.prefs):
            self._start_update_check(manual=False)

    def _start_update_check(self, manual=False):
        if self._update_worker is not None and self._update_worker.isRunning():
            return
        if manual:
            self.lbl_status.setText(self._tr("status_checking_update"))
        w = _UpdateCheckWorker(
            self._app_version,
            is_manual=bool(manual),
            parent=self.tool_window.ui_area,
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
            self._tr(
                "update_banner_fmt",
                ver=info.get("latest_version", ""),
                cur=info.get("current_version", self._app_version),
                notes=notes_part,
            )
        )

    def _on_update_checked(self, info, is_manual):
        if info is None:
            if is_manual:
                self.lbl_status.setText(self._tr("status_update_check_fail"))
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
                self.lbl_status.setText(self._tr("status_up_to_date", cur=self._app_version))

    def _on_upgrade_clicked(self):
        info = self._pending_update_info or {}
        self.lbl_status.setText(self._tr("status_upgrading_cx"))
        dl_url = str(info.get("download_url") or "").strip()
        fb_url = str(info.get("fallback_url") or "").strip()
        candidates = []
        for u in (dl_url, fb_url):
            if u and u.lower().endswith(".whl") and u not in candidates:
                candidates.append(u)

        installed = False
        if candidates:
            for cand in candidates:
                try:
                    run(self.session, f"toolshed install {cand} reinstall true")
                    installed = True
                    break
                except Exception:
                    continue
        else:
            try:
                run(self.session, "toolshed install ChimeraX-PDBPrint")
                installed = True
            except Exception:
                installed = False

        if installed:
            self.lbl_status.setText(self._tr("status_upgrade_cx_ok"))
            QtWidgets.QMessageBox.information(
                self.tool_window.ui_area,
                self._tr("btn_upgrade_now"),
                self._tr("status_upgrade_cx_ok"),
            )
            return

        target = dl_url or fb_url or info.get("url") or "https://cxtoolshed.rbvi.ucsf.edu/apps/chimeraxpdbprint"
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(str(target)))

    def _on_dismiss_update(self):
        info = self._pending_update_info or {}
        latest_ver = str(info.get("latest_version") or "")
        self.update_banner.hide()
        if latest_ver:
            self.prefs["dismissed_update_version"] = latest_ver
            save_ui_prefs(self.prefs)

    def _open_help(self):
        run(self.session, f"help {self.help}", log=False)

    def _reset_defaults(self):
        cur_lang = self.lang
        self.prefs = dict(DEFAULT_UI_PREFS)
        self.prefs["lang"] = cur_lang
        save_ui_prefs(self.prefs)
        self._restore_state_from_prefs()
        self.lbl_status.setText(self._tr("status_reset"))

    def _save_current(self):
        name = self.combo_name.currentText()
        if not name:
            return
        self.palettes[name] = list(self.current_colors)
        save_palettes(self.palettes)
        self.lbl_status.setText(self._tr("status_saved", name=name))

    def _save_as(self):
        name, ok = QtWidgets.QInputDialog.getText(
            self.tool_window.ui_area, self._tr("dlg_save_as_title"), self._tr("dlg_save_as_prompt")
        )
        name = name.strip()
        if ok and name:
            self.palettes[name] = list(self.current_colors)
            save_palettes(self.palettes)
            self._refresh_combo(select_name=name)
            self.lbl_status.setText(self._tr("status_created", name=name))

    def _rename(self):
        old = self.combo_name.currentText()
        if not old:
            return
        new, ok = QtWidgets.QInputDialog.getText(
            self.tool_window.ui_area, self._tr("dlg_rename_title"), self._tr("dlg_rename_prompt"), text=old
        )
        new = new.strip()
        if ok and new and new != old:
            self.palettes[new] = self.palettes.pop(old)
            save_palettes(self.palettes)
            self._refresh_combo(select_name=new)

    def _delete(self):
        name = self.combo_name.currentText()
        if len(self.palettes) <= 1:
            return
        if name in self.palettes:
            del self.palettes[name]
            save_palettes(self.palettes)
            self._refresh_combo()

    def _import(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.tool_window.ui_area, self._tr("dlg_import_title"), CONFIG_DIR, "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError(self._tr("dlg_invalid_json"))
            self.palettes.update(data)
            save_palettes(self.palettes)
            self._refresh_combo(select_name=next(iter(data.keys()), None))
            self.lbl_status.setText(self._tr("status_imported", count=len(data)))
        except Exception as e:
            QtWidgets.QMessageBox.critical(self.tool_window.ui_area, self._tr("dlg_import_err"), str(e))

    def _export(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.tool_window.ui_area,
            self._tr("dlg_export_title"),
            os.path.join(CONFIG_DIR, "palettes_backup.json"),
            "JSON Files (*.json)",
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.palettes, f, ensure_ascii=False, indent=2)
        self.lbl_status.setText(self._tr("status_exported_json", path=path))

    def _reproject_surfaces(self, struct_obj, force=False):
        if not force and not self.chk_auto_reproject.isChecked():
            return False
        atoms = getattr(struct_obj, "atoms", None)
        if atoms is None or len(atoms) == 0:
            return False
        zone_dist = round(self.spin_zone.value(), 1)
        xyz = np.asarray(atoms.coords, dtype=np.float32)
        rgba = np.asarray(atoms.colors, dtype=np.uint8)
        reprojected = False
        for child in struct_obj.child_models():
            if "surface" in (child.name or "").lower():
                verts = getattr(child, "vertices", None)
                if verts is not None and len(verts) > 0:
                    child.vertex_colors = project_atom_colors_to_vertices(
                        verts, xyz, rgba, zone_dist=zone_dist
                    )
                    reprojected = True
        return reprojected

    def _manual_reproject_only(self):
        structs = all_atomic_structures(self.session)
        if not structs:
            return
        self.lbl_status.setText(self._tr("status_reproj_busy"))
        QtWidgets.QApplication.processEvents()
        ok = self._reproject_surfaces(structs[0], force=True)
        self.lbl_status.setText(self._tr("status_reproj_ok" if ok else "status_reproj_none"))

    def _rebuild_manual_panel(self, struct_obj, valid_chains, groups, chain_hex):
        self._last_group_view = (struct_obj, valid_chains, groups, dict(chain_hex))
        self.lbl_manual_placeholder = None
        while self.manual_layout.count():
            item = self.manual_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        for gid in sorted(groups.keys()):
            members = groups[gid]
            cids = [valid_chains[i][0] for i in members]
            aa_len = valid_chains[members[0]][1]
            first_hex = chain_hex.get(cids[0], "#888888")

            row_w = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(row_w)
            hl.setContentsMargins(0, 2, 0, 2)
            lbl = QtWidgets.QLabel(
                self._tr("group_row", gid=gid + 1, n=len(cids), cids=",".join(cids), aa=aa_len)
            )
            hl.addWidget(lbl, 1)

            btn_grp = QtWidgets.QPushButton(self._tr("btn_color_group"))
            self._style_swatch(btn_grp, first_hex)
            btn_grp.setFixedWidth(92)
            btn_grp.clicked.connect(
                lambda checked=False, cs=cids, b=btn_grp: self._manual_color_chains(struct_obj, cs, b)
            )
            hl.addWidget(btn_grp)
            self.manual_layout.addWidget(row_w)

            sub_w = QtWidgets.QWidget()
            sub_l = QtWidgets.QHBoxLayout(sub_w)
            sub_l.setContentsMargins(12, 0, 0, 4)
            for cid in cids:
                hc = chain_hex.get(cid, first_hex)
                cb = QtWidgets.QPushButton(cid)
                cb.setFixedSize(36, 24)
                self._style_swatch(cb, hc)
                cb.clicked.connect(
                    lambda checked=False, c=cid, b=cb: self._manual_color_chains(struct_obj, [c], b)
                )
                sub_l.addWidget(cb)
            sub_l.addStretch()
            self.manual_layout.addWidget(sub_w)

    def _update_color_stats_label(self, chain_hex, mode="actual", diag=None):
        self._last_stats_mode = (mode, dict(chain_hex), diag)
        if not chain_hex:
            self.lbl_color_stats.setText(self._tr("stats_empty"))
            return
        if diag is not None:
            self.lbl_color_stats.setText(
                format_diagnostics_html(diag, chain_hex, I18N.get(self.lang, I18N["zh"]), mode=mode)
            )
        else:
            buckets = defaultdict(list)
            for cid, hc in chain_hex.items():
                buckets[hc].append(cid)
            detail = " | ".join(f"{hc}({','.join(cs)})" for hc, cs in buckets.items())
            self.lbl_color_stats.setText(
                self._tr(
                    "stats_fmt",
                    prefix=self._tr(f"stats_{mode}"),
                    n_used=len(buckets),
                    max_slots=len(self.current_colors),
                    detail=detail,
                )
            )

    def _preview_strategy_stats(self):
        structs = all_atomic_structures(self.session)
        if not structs or not self.current_colors:
            return
        strategy = self.combo_strategy.currentData()
        if strategy in RESIDUE_STRATEGIES:
            self.lbl_color_stats.setText(self._tr("stats_empty"))
            return
        analysis = analyze_structure_chains(structs[0], contact_dist=float(self.spin_dist.value()))
        from .coloring import assign_homology_colors
        chain_hex, _ = assign_homology_colors(analysis, self.current_colors, strategy=strategy)
        diag = evaluate_coloring_diagnostics(analysis, chain_hex, len(self.current_colors), strategy=strategy)
        self._update_color_stats_label(chain_hex, mode="preview", diag=diag)

    def _manual_color_chains(self, struct_obj, cids, btn):
        col = QtWidgets.QColorDialog.getColor(
            QtGui.QColor("#38BDF8"),
            self.tool_window.ui_area,
            self._tr("pick_chain_title", cids=",".join(cids)),
        )
        if not col.isValid():
            return
        hex_c = col.name().upper()
        mid = struct_obj.id_string
        run(self.session, f"color #{mid}/{','.join(cids)} {hex_c}", log=False)
        self._style_swatch(btn, hex_c)
        for c in cids:
            self._current_chain_hex[c] = hex_c
        strategy = self.combo_strategy.currentData() or "strict_neighbor_entity"
        diag = None
        if strategy not in RESIDUE_STRATEGIES:
            analysis = analyze_structure_chains(struct_obj, contact_dist=float(self.spin_dist.value()))
            diag = evaluate_coloring_diagnostics(
                analysis, self._current_chain_hex, len(self.current_colors), strategy=strategy
            )
        self._update_color_stats_label(self._current_chain_hex, mode="manual", diag=diag)
        reproj = self._reproject_surfaces(struct_obj)
        self.lbl_status.setText(
            self._tr("status_manual_reproj" if reproj else "status_manual", cids=",".join(cids), hex=hex_c)
        )

    @staticmethod
    def _detect_expandable_assembly(struct_obj, n_valid_chains):
        meta = getattr(struct_obj, "metadata", None)
        if not isinstance(meta, dict):
            return None
        hdr = meta.get("pdbx_struct_assembly")
        data = meta.get("pdbx_struct_assembly data")
        if not hdr or not data or len(hdr) < 2:
            return None
        cols = list(hdr[1:])
        n_cols = len(cols)
        if n_cols == 0:
            return None
        try:
            idx_id = cols.index("id")
            idx_cnt = cols.index("oligomeric_count")
        except ValueError:
            return None
        idx_det = cols.index("details") if "details" in cols else -1
        best = None
        for i in range(0, len(data) - n_cols + 1, n_cols):
            row = data[i : i + n_cols]
            try:
                cnt = int(row[idx_cnt])
            except (TypeError, ValueError):
                continue
            if cnt > max(n_valid_chains, 1) and (n_valid_chains <= 2 or cnt >= 4 * n_valid_chains):
                asm_id = str(row[idx_id])
                details = str(row[idx_det]) if idx_det >= 0 else "assembly"
                if "crystal" in details.lower():
                    continue
                if best is None or cnt > best[2]:
                    best = (asm_id, details, cnt)
        return best

    def _refresh_sym_button(self, struct_obj, n_valid_chains):
        info = self._detect_expandable_assembly(struct_obj, n_valid_chains)
        if info is None:
            self.btn_expand_sym.setVisible(False)
            return None
        asm_id, _, cnt = info
        self.btn_expand_sym.setText(self._tr("btn_expand_sym_fmt", asm_id=asm_id, count=cnt))
        self.btn_expand_sym.setVisible(True)
        return info

    def _perform_expand_assembly(self, struct_obj, asm_id):
        # Close any graphical sym-clone models (e.g. "1lp3 assembly 1") before expanding real copies
        clone_prefix = f"{struct_obj.name} assembly"
        old_clones = [
            m for m in self.session.models.list()
            if len(m.id) == 1 and m.id != struct_obj.id and (m.name or "").startswith(clone_prefix)
        ]
        if old_clones:
            self.session.models.close(old_clones)
        before_ids = {m.id for m in self.session.models.list()}
        run(self.session, f"sym #{struct_obj.id_string} assembly {asm_id} copies true", log=False)
        new_roots = [m for m in self.session.models.list() if m.id not in before_ids and len(m.id) == 1]
        if new_roots:
            sym_root = new_roots[-1]
            run(self.session, f"combine #{sym_root.id_string} close true", log=False)
            self.session.models.close([struct_obj])
        self.btn_expand_sym.setVisible(False)
        structs = all_atomic_structures(self.session)
        if structs:
            new_s = structs[0]
            self.lbl_status.setText(self._tr("status_sym_expanded", asm_id=asm_id, n_chains=len(new_s.chains)))
            return new_s, True
        return struct_obj, False

    def _expand_sym_clicked(self):
        structs = all_atomic_structures(self.session)
        if not structs:
            return
        struct_obj = structs[0]
        analysis = analyze_structure_chains(struct_obj, contact_dist=float(self.spin_dist.value()))
        info = self._detect_expandable_assembly(struct_obj, len(analysis[0]))
        if info is None:
            self.btn_expand_sym.setVisible(False)
            return
        new_s, expanded = self._perform_expand_assembly(struct_obj, info[0])
        if expanded:
            self._apply_colors(shuffle=False)

    def _maybe_expand_assembly(self, struct_obj, n_valid_chains):
        info = self._refresh_sym_button(struct_obj, n_valid_chains)
        if info is None:
            return struct_obj, False
        key = (struct_obj.id_string, struct_obj.name)
        clone_prefix = f"{struct_obj.name} assembly"
        has_graphical_clone = any(
            len(m.id) == 1 and m.id != struct_obj.id and (m.name or "").startswith(clone_prefix)
            for m in self.session.models.list()
        )
        if key in self._declined_sym_models and not has_graphical_clone:
            return struct_obj, False
        asm_id, details, cnt = info
        ans = QtWidgets.QMessageBox.question(
            self.tool_window.ui_area,
            self._tr("title_sym_expand"),
            self._tr(
                "msg_sym_expand",
                name=struct_obj.name,
                n_chains=n_valid_chains,
                asm_id=asm_id,
                details=details,
                count=cnt,
            ),
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.Yes,
        )
        if ans != QtWidgets.QMessageBox.StandardButton.Yes:
            self._declined_sym_models.add(key)
            return struct_obj, False
        return self._perform_expand_assembly(struct_obj, asm_id)

    def _scan_groups_only(self):
        structs = all_atomic_structures(self.session)
        if not structs:
            QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_struct"))
            return
        struct_obj = structs[0]
        valid_chains, _, _, groups = analyze_structure_chains(struct_obj, contact_dist=float(self.spin_dist.value()))
        struct_obj, expanded = self._maybe_expand_assembly(struct_obj, len(valid_chains))
        if expanded:
            valid_chains, _, _, groups = analyze_structure_chains(struct_obj, contact_dist=float(self.spin_dist.value()))
        if not valid_chains:
            self.lbl_status.setText(self._tr("warn_no_chains"))
            return
        self._rebuild_manual_panel(struct_obj, valid_chains, groups, {})
        self.lbl_status.setText(self._tr("status_scanned", n_chains=len(valid_chains), n_groups=len(groups)))

    def _apply_colors(self, shuffle=False):
        structs = all_atomic_structures(self.session)
        if not structs:
            QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_struct"))
            return False

        struct_obj = structs[0]
        mid = struct_obj.id_string
        strategy = self.combo_strategy.currentData()
        if strategy in RESIDUE_STRATEGIES:
            counts = apply_residue_coloring(self.session, struct_obj, self.current_colors, strategy=strategy)
            self._reproject_surfaces(struct_obj)
            self.lbl_status.setText(
                self._tr(
                    "status_res_colored",
                    strat=self._tr(f"strat_{strategy}"),
                    n_res=sum(counts.values()),
                    n_colors=len(counts),
                )
            )
            return True

        seed = None
        if shuffle:
            self._seed_counter += 1
            seed = self._seed_counter

        from .coloring import assign_homology_colors
        analysis = analyze_structure_chains(struct_obj, contact_dist=float(self.spin_dist.value()))
        if not shuffle:
            struct_obj, expanded = self._maybe_expand_assembly(struct_obj, len(analysis[0]))
            if expanded:
                mid = struct_obj.id_string
                analysis = analyze_structure_chains(struct_obj, contact_dist=float(self.spin_dist.value()))
        chain_hex, (valid_chains, groups) = assign_homology_colors(
            analysis,
            self.current_colors,
            strategy=strategy,
            shuffle_seed=seed,
        )
        if not chain_hex:
            self.lbl_status.setText(self._tr("warn_no_chains"))
            return False

        hex_buckets = defaultdict(list)
        for cid, hc in chain_hex.items():
            hex_buckets[hc].append(cid)
        for hc, cids in hex_buckets.items():
            run(self.session, f"color #{mid}/{','.join(cids)} {hc}", log=False)

        self._current_chain_hex = dict(chain_hex)
        diag = evaluate_coloring_diagnostics(analysis, chain_hex, len(self.current_colors), strategy=strategy)
        self._update_color_stats_label(self._current_chain_hex, mode="actual", diag=diag)
        self._rebuild_manual_panel(struct_obj, valid_chains, groups, chain_hex)
        reprojected = self._reproject_surfaces(struct_obj)

        used_colors = len(hex_buckets)
        if reprojected:
            self.lbl_status.setText(self._tr("status_colored_reproj", used=used_colors, n_groups=len(groups)))
        else:
            self.lbl_status.setText(
                self._tr("status_colored", used=used_colors, n_groups=len(groups), n_chains=len(valid_chains))
            )
        return True

    def _fuse_and_project(self, then_export_path=None):
        if self._is_busy():
            return False
        structs = all_atomic_structures(self.session)
        if not structs:
            QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_struct"))
            return False

        struct_obj = structs[0]
        mid = struct_obj.id_string
        engine = self.combo_surf_engine.currentData() or "ses"
        gauss_res = round(self.spin_gauss_res.value(), 2)
        probe = round(self.spin_probe.value(), 2)
        grid = round(self.spin_grid.value(), 2)
        zone_dist = round(self.spin_zone.value(), 1)

        if not self.chk_auto_grid.isChecked():
            eff_g, mvox, rec_g = self._estimate_surf_cost(struct_obj, engine, grid, gauss_res, probe, False)
            if mvox > 40.0:
                ans = QtWidgets.QMessageBox.question(
                    self.tool_window.ui_area,
                    self._tr("title_surf_preflight"),
                    self._tr(
                        "msg_surf_preflight",
                        grid=eff_g,
                        name=struct_obj.name,
                        n_atoms=len(struct_obj.atoms),
                        mvox=mvox,
                        rec=rec_g,
                    ),
                    QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                    QtWidgets.QMessageBox.StandardButton.Yes,
                )
                if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                    return False
                grid = rec_g
                self.spin_grid.setValue(rec_g)

        if self._task_t0 <= 0:
            self._task_t0 = time.perf_counter()

        try:
            clear_print_helper_models(self.session, prefixes=("Print_",))
            if self.chk_clean_lig.isChecked():
                for child in struct_obj.child_models():
                    if "surface" not in (child.name or "").lower():
                        run(self.session, f"hide #{child.id_string} models", log=False)

            run(self.session, f"hide #{mid} atoms,cartoons", log=False)
            run(self.session, f"surface close #{mid}", log=False)
            old_surfs = [cm for cm in struct_obj.child_models() if "surface" in (cm.name or "").lower()]
            if old_surfs:
                self.session.models.close(old_surfs)

            atoms = struct_obj.atoms
            if atoms is None or len(atoms) == 0:
                self._task_t0 = 0.0
                QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_struct"))
                return False

            if self.chk_clean_lig.isChecked():
                from chimerax.atomic import Atoms
                poly_atoms = [a for a in atoms if a.residue is not None and a.residue.polymer_type > 0]
                if poly_atoms:
                    sel_atoms = Atoms(poly_atoms)
                else:
                    non_solv = [
                        a for a in atoms
                        if a.residue is None or (
                            not getattr(a.residue, "is_solvent", False)
                            and (a.residue.name or "").upper() not in ("HOH", "WAT", "DOD")
                        )
                    ]
                    sel_atoms = Atoms(non_solv) if non_solv else atoms
            else:
                sel_atoms = atoms

            radii = np.asarray(sel_atoms.radii, dtype=np.float32)
            valid = np.isfinite(radii) & (radii > 0.0)
            if not np.any(valid):
                self._task_t0 = 0.0
                QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_struct"))
                return False

            xyz = np.asarray(sel_atoms.coords, dtype=np.float32)[valid].copy()
            radii = radii[valid].copy()
            rgba = np.asarray(sel_atoms.colors, dtype=np.uint8)[valid].copy()
        except Exception as e:
            self._task_t0 = 0.0
            self.lbl_status.setText(self._tr("status_fuse_err", err=e))
            QtWidgets.QMessageBox.critical(self.tool_window.ui_area, self._tr("err_fuse_title"), str(e))
            return False

        if self.chk_auto_grid.isChecked():
            longest = float(self.spin_size_mm.value()) if self.radio_longest_edge.isChecked() else None
            scale = float(self.spin_scale.value()) if self.radio_scale.isChecked() else None
            grid = compute_auto_grid_spacing(
                xyz,
                target_longest_mm=longest or 120.0,
                scale_mm_per_angstrom=scale,
                engine=engine,
                resolution=gauss_res,
            )

        self._pending_export_path = then_export_path
        init_key = "stage_fuse_gauss" if engine == "gaussian" else "stage_fuse_sas"
        self._set_busy(True, cancellable=True, indeterminate=False, status_key=init_key)
        self.btn_cancel_task.setEnabled(True)
        w = _FuseSurfaceWorker(
            struct_obj,
            xyz,
            radii,
            rgba,
            probe,
            grid,
            zone_dist,
            engine=engine,
            gauss_res=gauss_res,
            parent=self.tool_window.ui_area,
        )
        w.progress.connect(self._on_worker_progress)
        w.finished_ok.connect(self._on_fuse_finished)
        w.cancelled.connect(self._on_fuse_cancelled)
        w.failed.connect(self._on_fuse_failed)
        self._fuse_worker = w
        w.start()
        return True

    def _on_fuse_finished(self, payload):
        from chimerax.core.models import Surface

        elapsed = time.perf_counter() - self._task_t0 if self._task_t0 > 0 else 0.0
        self._fuse_worker = None
        struct_obj = payload["struct_obj"]
        va = payload["va"]
        na = payload["na"]
        ta = payload["ta"]
        vc = payload["vc"]
        used_grid = payload["used_grid"]
        req_grid = payload["req_grid"]

        surf = Surface("Print_FusedSurface", self.session)
        surf.set_geometry(va, na, ta)
        surf.vertex_colors = vc
        self.session.models.add([surf], parent=struct_obj)

        if used_grid > req_grid + 0.01:
            self.session.logger.info(
                f"[PDBPrint] Grid spacing auto-adjusted from {req_grid:.2f} Å to {used_grid:.2f} Å "
                "to stay within safe RAM budget.",
            )

        save_path = self._pending_export_path
        self._pending_export_path = None
        if save_path:
            self._start_export_after_extract(save_path)
            return

        self._set_busy(False)
        n_tris = len(ta)
        if n_tris > 1_200_000:
            self.lbl_surf_hint.setStyleSheet(
                "background:#FEF3C7; color:#92400E; border:1px solid #F59E0B; "
                "border-radius:4px; padding:4px 8px; font-size:11px; font-weight:600;"
            )
            self.lbl_surf_hint.setText(self._tr("surf_hint_built_heavy", n_tris=n_tris, grid=used_grid, elapsed=elapsed))
        else:
            self.lbl_surf_hint.setStyleSheet(
                "background:#DCFCE7; color:#166534; border:1px solid #86EFAC; "
                "border-radius:4px; padding:4px 8px; font-size:11px; font-weight:600;"
            )
            self.lbl_surf_hint.setText(self._tr("surf_hint_built_ok", n_tris=n_tris, grid=used_grid, elapsed=elapsed))
        self.lbl_surf_hint.setVisible(True)
        self.lbl_status.setText(
            self._tr(
                "status_fuse_ok",
                surf_id=surf.id_string,
                n_tris=n_tris,
                grid=used_grid,
                elapsed=elapsed,
            )
        )

    def _on_fuse_cancelled(self):
        self._pending_export_path = None
        self._fuse_worker = None
        self._set_busy(False)
        self.btn_cancel_task.setEnabled(True)
        self.lbl_status.setText(self._tr("status_cancelled"))

    def _humanize_error(self, err):
        err = str(err)
        if err.startswith(_OOM_TAG):
            return self._tr("err_oom_hint")
        return err

    def _on_fuse_failed(self, err):
        err = self._humanize_error(err)
        self._pending_export_path = None
        self._fuse_worker = None
        self._set_busy(False)
        self.btn_cancel_task.setEnabled(True)
        self.lbl_status.setText(self._tr("status_fuse_err", err=err))
        QtWidgets.QMessageBox.critical(self.tool_window.ui_area, self._tr("err_fuse_title"), err)

    def _restore_structure_view(self, struct_obj):
        """Restore ChimeraX ribbon/ligand or atomic display after clearing generated print surfaces."""
        mid = struct_obj.id_string
        for child in struct_obj.child_models():
            if "surface" not in (child.name or "").lower():
                run(self.session, f"show #{child.id_string} models", log=False)
        if any(r.polymer_type > 0 for r in struct_obj.residues):
            run(self.session, f"show #{mid} cartoons", log=False)
            run(self.session, f"show #{mid} & ligand atoms", log=False)
        else:
            run(self.session, f"show #{mid} atoms", log=False)

    def _clear_fused_surface(self):
        if self._is_busy():
            return
        clear_print_helper_models(self.session, prefixes=("Print_FusedSurface",))
        for st in all_atomic_structures(self.session):
            run(self.session, f"surface close #{st.id_string}", log=False)
            old_surfs = [cm for cm in st.child_models() if "surface" in (cm.name or "").lower()]
            if old_surfs:
                self.session.models.close(old_surfs)
            self._restore_structure_view(st)
        self.lbl_status.setText(self._tr("status_surf_cleared"))

    def _clear_molecule_mesh(self):
        if self._is_busy():
            return
        clear_print_helper_models(self.session, prefixes=("Print_Molecule",))
        for st in all_atomic_structures(self.session):
            self._restore_structure_view(st)
        self.lbl_status.setText(self._tr("status_mol_cleared"))

    def _build_cartoon(self):
        structs = all_atomic_structures(self.session)
        if not structs:
            QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_struct"))
            return False

        self._set_busy(True, cancellable=False, indeterminate=True, status_key="status_cartoon_busy")
        try:
            longest = float(self.spin_size_mm.value()) if self.radio_longest_edge.isChecked() else 120.0
            res = build_printable_cartoon(
                self.session,
                structs[0],
                width=float(self.spin_c_width.value()),
                thickness=float(self.spin_c_thick.value()),
                coil_diam=float(self.spin_c_coil.value()),
                hbond_mode=self.combo_hbond.currentData() or "alpha_beta",
                strut_mm=float(self.spin_hbond_mm.value()),
                hbond_color=self._inline_colors["hbond"],
                enable_disulfide=bool(self.chk_disulfide.isChecked()),
                disulfide_color=self._inline_colors["disulfide"],
                enable_autostruts=bool(self.chk_autostruts.isChecked()),
                keep_ligands=not bool(self.chk_clean_cartoon_lig.isChecked()),
                target_longest_edge_mm=longest,
                trim_low_plddt=bool(self.chk_trim_plddt.isChecked()),
                plddt_cutoff=float(self.spin_plddt_cutoff.value()),
                show_hbond_verify=bool(self.chk_verify_hbonds.isChecked()),
            )
            self.lbl_status.setText(
                self._tr(
                    "status_cartoon_ok",
                    hb=res["n_hbonds"],
                    ss=res["n_disulfides"],
                    st=res["n_autostruts"],
                )
            )
            return True
        except Exception as e:
            self.lbl_status.setText(self._tr("status_fuse_err", err=e))
            QtWidgets.QMessageBox.critical(self.tool_window.ui_area, self._tr("err_fuse_title"), str(e))
            return False
        finally:
            self._set_busy(False)

    def _clear_cartoon_struts(self):
        n_closed = clear_print_helper_models(self.session, prefixes=("Print_",))
        if n_closed:
            self.lbl_status.setText(self._tr("status_struts_cleared", n=n_closed))
        else:
            self.lbl_status.setText(self._tr("status_struts_none"))

    def _build_molecule(self):
        structs = all_atomic_structures(self.session)
        if not structs:
            QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_struct"))
            return False

        self._set_busy(True, cancellable=False, indeterminate=True, status_key="status_mol_busy")
        try:
            res = build_printable_molecule(
                self.session,
                structs[0],
                style=self.combo_mol_style.currentData() or "ball_stick",
                keep_hydrogens=bool(self.chk_keep_h.isChecked()),
                atom_scale=float(self.spin_atom_scale.value()),
                h_scale=float(self.spin_h_scale.value()),
                bond_radius=float(self.spin_bond_r.value()),
                show_multi_bonds=bool(self.chk_multi_bonds.isChecked()),
                aromatic_mode=self.combo_aromatic.currentData() or "kekule",
                apply_cpk=bool(self.chk_cpk_colors.isChecked()),
                carbon_hex=self._inline_colors["carbon"],
                pi_ring_hex=self._inline_colors["pi"],
            )
            self.lbl_status.setText(
                self._tr(
                    "status_mol_ok",
                    n_atoms=res["n_atoms"],
                    n_bonds=res["n_bonds"],
                    nd=res["n_double"],
                    nt=res["n_triple"],
                    na=res["n_aromatic_rings"],
                )
            )
            return True
        except Exception as e:
            self.lbl_status.setText(self._tr("status_fuse_err", err=e))
            QtWidgets.QMessageBox.critical(self.tool_window.ui_area, self._tr("err_fuse_title"), str(e))
            return False
        finally:
            self._set_busy(False)

    def _browse_export_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self.tool_window.ui_area, self._tr("browse_dir_title"), self.edit_export_dir.text().strip()
        )
        if d:
            self.edit_export_dir.setText(d)
            self._persist_current_state()

    def _magnet_spec(self):
        return MagnetSpec(
            diam_mm=float(self.spin_mag_diam.value()),
            depth_mm=float(self.spin_mag_depth.value()),
            radial_tol_mm=float(self.spin_mag_tol.value()),
            depth_tol_mm=float(self.spin_mag_tol.value()),
            max_per_pair=int(self.spin_mag_pairs.value()),
        )

    def _preview_magnets(self):
        parts_mode = self.combo_parts.currentData() or "single"
        if self.chk_magnet_enable.isChecked() and not self.chk_split_enable.isChecked() and parts_mode == "single":
            parts_mode = "per_chain"
        longest = float(self.spin_size_mm.value()) if self.radio_longest_edge.isChecked() else None
        scale = float(self.spin_scale.value()) if self.radio_scale.isChecked() else None

        parts, tf = extract_scene_parts(
            self.session,
            parts_mode=parts_mode,
            longest_edge_mm=longest,
            scale_mm_per_angstrom=scale,
            carry_colors=True,
            return_transform=True,
        )
        if not parts:
            QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_mesh"))
            return
        spec = self._magnet_spec()
        try:
            if self.chk_split_enable.isChecked():
                _, sites = split_parts_with_plane(
                    parts,
                    axis=self.combo_split_axis.currentData() or "x",
                    offset_mm=float(self.spin_split_offset.value()),
                    spec=spec,
                )
            else:
                sites = find_interface_magnet_sites(parts, spec)
            if not sites:
                clear_magnet_preview(self.session)
                self.lbl_status.setText(self._tr("status_mag_none"))
                return
            structs = all_atomic_structures(self.session)
            preview_magnet_sites_in_chimerax(
                self.session, sites, spec, tf, parent_model=structs[0] if structs else None
            )
            self.lbl_status.setText(
                self._tr("status_mag_preview", n_sites=len(sites), n_holes=len(sites) * 2)
            )
        except Exception as e:
            self.lbl_status.setText(self._tr("status_fuse_err", err=e))
            QtWidgets.QMessageBox.critical(self.tool_window.ui_area, self._tr("err_fuse_title"), str(e))

    def _clear_magnets(self):
        clear_magnet_preview(self.session)
        self.lbl_status.setText(self._tr("status_mag_cleared"))

    def _set_stage(self, key):
        self.lbl_status.setText(self._tr(key))
        QtWidgets.QApplication.processEvents()

    def _tick_elapsed(self):
        if self._task_t0 > 0:
            self.lbl_elapsed.setText(f"{time.perf_counter() - self._task_t0:.1f}s")

    def _set_busy(self, busy, cancellable=False, indeterminate=False, status_key=None):
        action_btns = (
            self.btn_apply_color,
            self.btn_shuffle,
            self.btn_scan_groups,
            self.btn_fuse,
            self.btn_proj_only,
            self.btn_clear_surface,
            self.btn_build_cartoon,
            self.btn_clear_cartoon_struts,
            self.btn_build_mol,
            self.btn_clear_mol,
            self.btn_preview_cost,
            self.btn_export_3mf,
            self.btn_one_click_all,
        )
        for btn in action_btns:
            btn.setEnabled(not busy)

        if busy:
            if self._task_t0 <= 0:
                self._task_t0 = time.perf_counter()
            if indeterminate:
                self.progress_bar.setRange(0, 0)
            else:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(5)
            self.progress_bar.show()
            self.lbl_elapsed.setText("0.0s")
            self.lbl_elapsed.show()
            self.btn_cancel_task.setVisible(bool(cancellable))
            if not self._elapsed_timer.isActive():
                self._elapsed_timer.start()
            if status_key:
                self.lbl_status.setText(self._tr(status_key))
            self.tool_window.ui_area.repaint()
            QtWidgets.QApplication.processEvents()
        else:
            self._elapsed_timer.stop()
            self._task_t0 = 0.0
            self.progress_bar.hide()
            self.progress_bar.setRange(0, 100)
            self.lbl_elapsed.hide()
            self.btn_cancel_task.hide()

    def _is_busy(self):
        return (
            (self._worker is not None and self._worker.isRunning())
            or (self._fuse_worker is not None and self._fuse_worker.isRunning())
        )

    def _cancel_active_worker(self):
        self._pending_export_path = None
        for w in (self._worker, self._fuse_worker):
            if w is not None and w.isRunning():
                w.cancel()
                self.btn_cancel_task.setEnabled(False)

    def _collect_worker_cfg(self, save_path=None):
        carry = bool(self.chk_carry_colors.isChecked())
        return {
            "smooth": bool(self.chk_smooth.isChecked()),
            "max_flat_mm": max(0.05, float(self.spin_smooth_mm.value())),
            "remove_cavities": bool(self.chk_remove_cavities.isChecked()),
            "carry_colors": carry,
            "target_pal": list(self.current_colors) if (carry and self.chk_snap_palette.isChecked()) else None,
            "max_c": int(self.spin_merge_count.value()) if (carry and self.chk_merge_colors.isChecked()) else None,
            "want_split": bool(self.chk_split_enable.isChecked()),
            "want_mag": bool(self.chk_magnet_enable.isChecked()),
            "split_axis": self.combo_split_axis.currentData() or "x",
            "split_offset_mm": float(self.spin_split_offset.value()),
            "magnet_spec": self._magnet_spec(),
            "magnet_engine": self.combo_mag_engine.currentData() or "auto",
            "orient_mode": self.combo_auto_orient.currentData() or "off",
            "print_check": bool(self.chk_print_check.isChecked()),
            "slicer": self.combo_slicer.currentData() or "bambu",
            "subpart_res": int(self.spin_subpart_res.value()),
            "save_path": save_path,
        }

    def _extract_raw_parts_from_ui(self):
        parts_mode = self.combo_parts.currentData() or "single"
        want_split = bool(self.chk_split_enable.isChecked())
        want_mag = bool(self.chk_magnet_enable.isChecked())
        if want_mag and not want_split and parts_mode == "single":
            parts_mode = "per_chain"
        longest = float(self.spin_size_mm.value()) if self.radio_longest_edge.isChecked() else None
        scale = float(self.spin_scale.value()) if self.radio_scale.isChecked() else None
        carry = bool(self.chk_carry_colors.isChecked())
        return extract_scene_parts(
            self.session,
            parts_mode=parts_mode,
            longest_edge_mm=longest,
            scale_mm_per_angstrom=scale,
            carry_colors=carry,
        )

    def _on_worker_progress(self, pct, stage_key):
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(pct)
        if stage_key:
            self.lbl_status.setText(self._tr(stage_key))

    def _on_worker_finished(self, payload):
        elapsed = time.perf_counter() - self._task_t0 if self._task_t0 > 0 else 0.0
        self._set_busy(False)
        self._worker = None

        p_rep = payload.get("p_rep")
        c_rep = payload.get("c_rep")
        orient_cmp = payload.get("orient_cmp")
        mag_stats = payload.get("mag_stats")
        if orient_cmp:
            from .core.orientation import format_orientation_comparison_html
            self.session.logger.info(format_orientation_comparison_html(orient_cmp, lang=self.lang), is_html=True)
            m0 = orient_cmp["off"]
            mt = orient_cmp["min_toolchanges"]
            ms = orient_cmp["min_support"]
            if self.lang.startswith("zh"):
                self.lbl_orient_cmp.setText(
                    f"原: {m0['tool_changes']}次 · 支撑 {m0['support_vol_cm3']:.1f}cm³ · 高{m0['height_mm']:.0f}mm  |  "
                    f"最少换料: {mt['tool_changes']}次 · 支撑 {mt['support_vol_cm3']:.1f}cm³ · 高{mt['height_mm']:.0f}mm  |  "
                    f"最少悬垂: {ms['tool_changes']}次 · 支撑 {ms['support_vol_cm3']:.1f}cm³ · 高{ms['height_mm']:.0f}mm"
                )
            else:
                self.lbl_orient_cmp.setText(
                    f"Orig: {m0['tool_changes']} swaps · supp {m0['support_vol_cm3']:.1f}cm³ · H {m0['height_mm']:.0f}mm  |  "
                    f"MinSwaps: {mt['tool_changes']} swaps · supp {mt['support_vol_cm3']:.1f}cm³ · H {mt['height_mm']:.0f}mm  |  "
                    f"MinSupp: {ms['tool_changes']} swaps · supp {ms['support_vol_cm3']:.1f}cm³ · H {ms['height_mm']:.0f}mm"
                )
            self.lbl_orient_cmp.setVisible(True)
        if p_rep:
            self.session.logger.info(p_rep["html"], is_html=True)
        if c_rep:
            self.session.logger.info(c_rep["html"], is_html=True)
        if mag_stats and mag_stats.get("n_sites", 0) > 0:
            self.session.logger.info(
                f"<b>[Magnets]</b> sites={mag_stats['n_sites']} | "
                f"manifold3d_holes={mag_stats['n_holes_manifold']} | "
                f"negative_part_holes={mag_stats['n_holes_negpart']} ({mag_stats['engine_used']})",
                is_html=True,
            )

        if payload.get("mode") == "preview":
            self.lbl_status.setText(
                self._tr(
                    "status_preview_ok",
                    n_tris=p_rep["triangles"],
                    n_colors=c_rep["n_colors"],
                    boundary=p_rep["boundary_edges"],
                )
            )
            return

        res = payload["res"]
        norm_path = res["output_path"].replace("\\", "/")
        self.lbl_status.setText(
            self._tr(
                "status_export_ok",
                path=norm_path,
                n_tris=res["n_tris"],
                n_colors=res["n_colors"],
                elapsed=elapsed,
            )
        )

    def _on_worker_cancelled(self):
        self._set_busy(False)
        self.btn_cancel_task.setEnabled(True)
        self._worker = None
        self.lbl_status.setText(self._tr("status_cancelled"))

    def _on_worker_failed(self, err):
        err = self._humanize_error(err)
        self._set_busy(False)
        self.btn_cancel_task.setEnabled(True)
        self._worker = None
        self.lbl_status.setText(self._tr("status_export_err", err=err))
        QtWidgets.QMessageBox.critical(self.tool_window.ui_area, self._tr("err_export_title"), err)

    def _launch_worker(self, mode, parts, cfg):
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(12)
        self.btn_cancel_task.setEnabled(True)
        self.btn_cancel_task.setVisible(True)
        w = _ExportWorker(mode, parts, cfg, lang=self.lang, parent=self.tool_window.ui_area)
        w.progress.connect(self._on_worker_progress)
        w.finished_ok.connect(self._on_worker_finished)
        w.cancelled.connect(self._on_worker_cancelled)
        w.failed.connect(self._on_worker_failed)
        self._worker = w
        w.start()

    def _open_pdbprint_cloud(self):
        from importlib import metadata as importlib_metadata
        try:
            ver = importlib_metadata.version("ChimeraX-PDBPrint")
        except Exception:
            ver = "0.6.4"
        slicer = self.combo_slicer.currentData() or "bambu"
        url = f"https://pdbprint.com/?source=chimerax&version={ver}&slicer={slicer}"
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))
        self.lbl_status.setText(self._tr("status_cloud_opened"))

    def _prepare_export_parts(self, with_magnets=False, update_status=False):
        parts_mode = self.combo_parts.currentData() or "single"
        want_split = bool(self.chk_split_enable.isChecked())
        want_mag = bool(self.chk_magnet_enable.isChecked())
        if want_mag and not want_split and parts_mode == "single":
            parts_mode = "per_chain"

        longest = float(self.spin_size_mm.value()) if self.radio_longest_edge.isChecked() else None
        scale = float(self.spin_scale.value()) if self.radio_scale.isChecked() else None
        carry = bool(self.chk_carry_colors.isChecked())

        if update_status:
            self._set_stage("stage_extract")
        parts = extract_scene_parts(
            self.session,
            parts_mode=parts_mode,
            longest_edge_mm=longest,
            scale_mm_per_angstrom=scale,
            carry_colors=carry,
        )
        if not parts:
            return ([], {}, None) if with_magnets else []

        if update_status:
            self._set_stage("stage_clean")
        parts = process_parts(
            parts,
            smooth=bool(self.chk_smooth.isChecked()),
            max_flat_mm=float(self.spin_smooth_mm.value()),
            remove_cavities=bool(self.chk_remove_cavities.isChecked()),
        )

        if carry:
            if update_status:
                self._set_stage("stage_color")
            target_pal = list(self.current_colors) if self.chk_snap_palette.isChecked() else None
            max_c = int(self.spin_merge_count.value()) if self.chk_merge_colors.isChecked() else None
            if target_pal or max_c:
                parts, _ = apply_color_quantization(parts, max_colors=max_c, target_palette_hex=target_pal)

        if update_status:
            self._set_stage("stage_orient")
        neg_map = {}
        mag_stats = None
        if want_split or want_mag:
            spec = self._magnet_spec()
            sites = []
            if want_split:
                parts, sites = split_parts_with_plane(
                    parts,
                    axis=self.combo_split_axis.currentData() or "x",
                    offset_mm=float(self.spin_split_offset.value()),
                    spec=spec,
                )
            elif want_mag:
                sites = find_interface_magnet_sites(parts, spec)

            if sites and (want_mag or want_split):
                parts, neg_map, mag_stats = apply_magnet_holes(
                    parts,
                    sites,
                    spec,
                    engine=self.combo_mag_engine.currentData() or "auto",
                )

        orient_mode = self.combo_auto_orient.currentData() or "off"
        if orient_mode != "off":
            parts, R, orient_stats = optimize_parts_orientation(parts, mode=orient_mode, layer_height_mm=0.20)
            shift = orient_stats.get("shift")
            if neg_map and shift is not None:
                shift_arr = np.asarray(shift, dtype=np.float64)
                rot_neg_map = {}
                for pidx, cavs in neg_map.items():
                    rot_cavs = []
                    for cav in cavs:
                        rv = (cav.vertices.astype(np.float64) @ R.T - shift_arr).astype(np.float32)
                        rot_cavs.append(PartMesh(
                            name=cav.name,
                            vertices=rv,
                            triangles=cav.triangles.copy(),
                            tri_rgb=cav.tri_rgb.copy(),
                        ))
                    rot_neg_map[pidx] = rot_cavs
                neg_map = rot_neg_map

        if with_magnets:
            return parts, neg_map, mag_stats
        return parts

    def _preview_mesh_and_cost(self):
        if self._is_busy():
            return
        self._task_t0 = time.perf_counter()
        self._set_busy(True, cancellable=False, indeterminate=True, status_key="stage_extract")
        parts = self._extract_raw_parts_from_ui()
        if not parts:
            self._set_busy(False)
            QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_mesh"))
            return
        if not self._check_tri_budget(parts):
            return
        self._launch_worker("preview", parts, self._collect_worker_cfg())

    def _check_tri_budget(self, parts):
        total = int(sum(len(p.triangles) for p in parts))
        if total <= MAX_EXPORT_TRIS:
            return True
        msg = self._tr("warn_too_many_tris", n=total, cap=MAX_EXPORT_TRIS)
        ans = QtWidgets.QMessageBox.question(
            self.tool_window.ui_area,
            self._tr("warn_title"),
            msg,
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if ans == QtWidgets.QMessageBox.StandardButton.Yes:
            return True
        self._set_busy(False)
        self._task_t0 = 0.0
        self.lbl_status.setText(msg)
        return False

    def _start_export_after_extract(self, save_path):
        self._set_busy(True, cancellable=False, indeterminate=True, status_key="stage_extract")
        try:
            parts = self._extract_raw_parts_from_ui()
            if not parts:
                self._set_busy(False)
                QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_mesh"))
                return
            if not self._check_tri_budget(parts):
                return
            self._launch_worker("export", parts, self._collect_worker_cfg(save_path=save_path))
        except Exception as e:
            self._set_busy(False)
            self.lbl_status.setText(self._tr("status_export_err", err=e))
            QtWidgets.QMessageBox.critical(self.tool_window.ui_area, self._tr("err_export_title"), str(e))

    def _export_3mf(self, auto_fuse=False):
        if self._is_busy():
            return
        structs = all_atomic_structures(self.session)
        raw_name = (structs[0].name if structs else "protein") or "protein"
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw_name.strip()) or "protein"
        out_dir = self.edit_export_dir.text().strip() or DEFAULT_UI_PREFS["export_dir"]
        slicer = self.combo_slicer.currentData() or "bambu"
        default_path = os.path.join(out_dir, f"{safe_name}_{slicer}.3mf")

        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.tool_window.ui_area, self._tr("save_file_title"), default_path, "3MF Files (*.3mf)"
        )
        if not save_path:
            return
        if not save_path.lower().endswith(".3mf"):
            save_path += ".3mf"

        self._task_t0 = time.perf_counter()
        if auto_fuse:
            if not structs:
                self._task_t0 = 0.0
                QtWidgets.QMessageBox.warning(self.tool_window.ui_area, self._tr("warn_title"), self._tr("warn_no_struct"))
                return
            tab_idx = int(self.tab_builder.currentIndex())
            if tab_idx == 2:
                if not self._build_molecule():
                    return
            elif tab_idx == 1:
                if not self._apply_colors(shuffle=False):
                    return
                if not self._build_cartoon():
                    return
            else:
                if not self._apply_colors(shuffle=False):
                    return
                self._fuse_and_project(then_export_path=save_path)
                return

        self._start_export_after_extract(save_path)
