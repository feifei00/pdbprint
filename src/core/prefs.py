"""Cross-platform palette & UI preferences persistence."""

import json
import os

from .i18n import I18N

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".chimerax_pdbprint")
PALETTE_FILE = os.path.join(CONFIG_DIR, "palettes.json")
PREFS_FILE = os.path.join(CONFIG_DIR, "ui_prefs.json")
LEGACY_CONFIG_DIRS = [
    os.path.join(os.path.expanduser("~"), ".chimerax_protein3mf"),
]

DEFAULT_PALETTES = {
    "Matte PLA 自然柔和 (8色)": [
        "#EFECE6",
        "#3B7EA1",
        "#7A9E7E",
        "#D9825B",
        "#E8C56E",
        "#B68EA8",
        "#C84B4B",
        "#6C757D",
    ],
    "Okabe-Ito 顶刊色盲友好 (8色)": [
        "#0072B2",
        "#E69F00",
        "#009E73",
        "#CC79A7",
        "#56B4E9",
        "#D55E00",
        "#F0E442",
        "#8C96A0",
    ],
    "PDB-101 Goodsell 科研风 (8色)": [
        "#76C893",
        "#52B69A",
        "#6BAED6",
        "#F4A261",
        "#E5989B",
        "#B39DDB",
        "#F3E5AB",
        "#D4C5B9",
    ],
    "莫兰迪哑光雕塑 (8色)": [
        "#5C6B73",
        "#D97757",
        "#5B8C85",
        "#E0B566",
        "#7D8CC4",
        "#A37E9D",
        "#EAE4DC",
        "#C98CA7",
    ],
    "高对比科研标准 (8色)": [
        "#E63946",
        "#457B9D",
        "#F4A261",
        "#2A9D8F",
        "#E9C46A",
        "#8338EC",
        "#F1FAEE",
        "#6C757D",
    ],
}

DEFAULT_UI_PREFS = {
    "lang": "zh",
    "export_dir": os.path.join(os.path.expanduser("~"), "Desktop"),
    "palette_name": "Matte PLA 自然柔和 (8色)",
    "color_count": 8,
    "contact_dist": 7.0,
    "strategy": "strict_neighbor_entity",
    "surf_engine": "ses",
    "gauss_res": 3.0,
    "probe": 1.4,
    "grid": 0.65,
    "auto_grid": True,
    "zone": 6.0,
    "clean_lig": True,
    "auto_reproject": False,
    "build_tab_idx": 0,
    "cartoon_width": 2.6,
    "cartoon_thickness": 1.3,
    "cartoon_coil_d": 1.5,
    "hbond_mode": "alpha_beta",
    "hbond_mm": 1.4,
    "hbond_color": "#EFECE6",
    "enable_disulfide": True,
    "disulfide_color": "#FACC15",
    "enable_autostruts": True,
    "keep_ligands": True,
    "cartoon_verify_hbonds": False,
    "trim_low_plddt": False,
    "plddt_cutoff": 50.0,
    "mol_style": "ball_stick",
    "mol_keep_h": True,
    "mol_atom_scale": 0.45,
    "mol_h_scale": 0.35,
    "mol_bond_r": 0.26,
    "mol_multi_bonds": True,
    "mol_aromatic_mode": "kekule",
    "mol_apply_cpk": True,
    "mol_carbon_hex": "#6C757D",
    "mol_pi_hex": "#E8C56E",
    "magnet_enable": False,
    "split_enable": False,
    "split_axis": "x",
    "split_offset_mm": 0.0,
    "magnet_diam_mm": 4.0,
    "magnet_depth_mm": 2.0,
    "magnet_tol_mm": 0.20,
    "magnet_max_pairs": 2,
    "magnet_engine": "auto",
    "export_longest_edge": True,
    "export_size_mm": 120.0,
    "export_scale": 1.0,
    "export_smooth": True,
    "export_smooth_mm": 0.15,
    "export_colors": True,
    "export_merge": False,
    "export_merge_count": 8,
    "export_snap_palette": False,
    "export_parts": "single",
    "export_slicer": "bambu",
    "subpart_res": 240,
    "export_check": True,
    "export_remove_cavities": True,
    "export_auto_orient": "off",
    "pymol_mode": "fused",
    "pymol_grid": 0.65,
    "pymol_probe": 1.4,
    "pymol_smooth_iters": 3,
    "pymol_plddt_trim": False,
    "pymol_plddt_cutoff": 70.0,
    "auto_check_updates": True,
    "last_update_check_ts": 0.0,
    "dismissed_update_version": "",
}


def _find_legacy_file(filename, legacy_dirs=None):
    dirs = legacy_dirs if legacy_dirs is not None else LEGACY_CONFIG_DIRS
    for d in dirs:
        cand = os.path.join(d, filename)
        if os.path.exists(cand):
            return cand
    return None


def load_ui_prefs(prefs_path=None, legacy_dirs=None):
    path = prefs_path or PREFS_FILE
    defaults = dict(DEFAULT_UI_PREFS)
    src_path = path if os.path.exists(path) else _find_legacy_file("ui_prefs.json", legacy_dirs=legacy_dirs)
    if src_path and os.path.exists(src_path):
        try:
            with open(src_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                defaults.update(data)
            if src_path != path:
                try:
                    save_ui_prefs(defaults, prefs_path=path)
                except OSError:
                    pass
        except Exception:
            pass
    if defaults.get("lang") not in I18N:
        defaults["lang"] = "zh"
    return defaults


def save_ui_prefs(prefs, prefs_path=None):
    path = prefs_path or PREFS_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(prefs, f, ensure_ascii=False, indent=2)


def load_palettes(palettes_path=None, legacy_dirs=None):
    path = palettes_path or PALETTE_FILE
    if not os.path.exists(path):
        legacy_p = _find_legacy_file("palettes.json", legacy_dirs=legacy_dirs)
        candidates = [legacy_p] if legacy_p and os.path.exists(legacy_p) else []
        for cand in candidates:
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    legacy = json.load(f)
                if isinstance(legacy, dict) and legacy:
                    merged = {k: list(v) for k, v in DEFAULT_PALETTES.items()}
                    merged.update(legacy)
                    try:
                        save_palettes(merged, palettes_path=path)
                    except OSError:
                        pass
                    return merged
            except Exception:
                pass

    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data:
                updated = False
                for k, v in DEFAULT_PALETTES.items():
                    if k not in data:
                        data[k] = list(v)
                        updated = True
                if updated:
                    try:
                        save_palettes(data, palettes_path=path)
                    except OSError:
                        pass
                return data
        except Exception:
            pass

    try:
        save_palettes(DEFAULT_PALETTES, palettes_path=path)
    except OSError:
        pass
    return {k: list(v) for k, v in DEFAULT_PALETTES.items()}


def save_palettes(palettes, palettes_path=None):
    path = palettes_path or PALETTE_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(palettes, f, ensure_ascii=False, indent=2)
