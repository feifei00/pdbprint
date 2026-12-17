"""PyMOL runtime adapter bridging `pymol.cmd` with host-agnostic `pdbprint_pymol.core`."""

from collections import defaultdict
import os
import tempfile

import numpy as np

from .core.coloring import (
    RESIDUE_STRATEGIES,
    analyze_chains_from_arrays,
    assign_homology_colors,
    evaluate_coloring_diagnostics,
)
from .core.color_quant import hex_to_rgb
from .core.wrl_parser import parse_wrl_to_parts

_COLOR_CACHE = {}


def _get_cmd(cmd_override=None):
    if cmd_override is not None:
        return cmd_override
    from pymol import cmd
    return cmd


def get_loaded_objects(cmd_override=None):
    """Return list of currently loaded PyMOL object names."""
    cmd = _get_cmd(cmd_override)
    try:
        objs = list(cmd.get_object_list("(all)"))
    except Exception:
        objs = []
    return objs


def get_enabled_objects(cmd_override=None):
    """Return list of currently enabled (visible) PyMOL object names."""
    cmd = _get_cmd(cmd_override)
    try:
        return list(cmd.get_object_list("(enabled)"))
    except Exception:
        return get_loaded_objects(cmd_override=cmd)


def selection_exists(selection, cmd_override=None):
    """Return True if a PyMOL object name or selection expression is currently valid."""
    sel = (selection or "").strip()
    if not sel:
        return False
    if sel in ("all", "enabled"):
        return True
    cmd = _get_cmd(cmd_override)
    objs = get_loaded_objects(cmd_override=cmd)
    if objs and sel in objs:
        return True
    if hasattr(cmd, "count_atoms"):
        try:
            return int(cmd.count_atoms(f"({sel})")) > 0
        except Exception:
            return False
    return bool(not objs)


def fetch_pdb_structure(pdb_id, cmd_override=None):
    """Fetch a PDB/mmCIF structure into PyMOL by 4-char ID."""
    cmd = _get_cmd(cmd_override)
    code = (pdb_id or "").strip().lower()
    if not code:
        raise ValueError("Empty PDB ID")
    cmd.fetch(code, async_=0)
    return code


def _color_tuple_to_u8(cmd, color_id):
    if color_id in _COLOR_CACHE:
        return _COLOR_CACHE[color_id]
    try:
        tup = cmd.get_color_tuple(color_id)
        if tup is not None and len(tup) >= 3:
            rgb = (
                int(max(0, min(255, round(float(tup[0]) * 255.0)))),
                int(max(0, min(255, round(float(tup[1]) * 255.0)))),
                int(max(0, min(255, round(float(tup[2]) * 255.0)))),
            )
            _COLOR_CACHE[color_id] = rgb
            return rgb
    except Exception:
        pass
    try:
        cid_int = int(color_id)
        if cid_int >= 0x40000000:
            rgb = ((cid_int >> 16) & 0xFF, (cid_int >> 8) & 0xFF, cid_int & 0xFF)
            _COLOR_CACHE[color_id] = rgb
            return rgb
    except Exception:
        pass
    return (210, 210, 210)


def analyze_pymol_chains(selection="all", contact_dist=7.0, cmd_override=None):
    """Extract polymer chains and contact graph from a PyMOL selection."""
    cmd = _get_cmd(cmd_override)
    sel = (selection or "all").strip() or "all"
    model = cmd.get_model(f"({sel}) and polymer")
    atoms = getattr(model, "atom", []) or []

    by_chain_res = defaultdict(lambda: defaultdict(list))
    by_chain_pts = defaultdict(list)

    for a in atoms:
        if (getattr(a, "symbol", "") or "").strip().upper() == "H":
            continue
        cid = (getattr(a, "chain", "") or "_").strip() or "_"
        rkey = (str(getattr(a, "segi", "") or ""), str(getattr(a, "resi", "") or ""))
        resn = (getattr(a, "resn", "") or "UNK").strip()
        by_chain_res[cid][rkey] = resn
        by_chain_pts[cid].append(a.coord)

    chain_records = []
    for cid in by_chain_res:
        res_map = by_chain_res[cid]
        pts = by_chain_pts[cid]
        if len(res_map) < 5 or not pts:
            continue
        seq_sig = tuple(res_map.values())
        pts_arr = np.asarray(pts, dtype=np.float32)
        chain_records.append((cid, seq_sig, pts_arr))

    return analyze_chains_from_arrays(chain_records, contact_dist=contact_dist)


def smart_color_pymol(
    selection="all",
    palette_colors=None,
    strategy="strict_neighbor_entity",
    contact_dist=7.0,
    shuffle_seed=None,
    cmd_override=None,
):
    """Assign and apply homology/contact-graph colors across chains in PyMOL."""
    cmd = _get_cmd(cmd_override)
    pal = list(palette_colors or ["#3B7EA1", "#E8C56E", "#C84B4B", "#7A9E7E"])
    analysis = analyze_pymol_chains(selection=selection, contact_dist=contact_dist, cmd_override=cmd)
    chain_hex, meta = assign_homology_colors(
        analysis,
        pal,
        strategy=strategy,
        shuffle_seed=shuffle_seed,
    )
    apply_chain_colors(selection, chain_hex, cmd_override=cmd)
    return chain_hex, meta


def apply_chain_colors(selection, chain_hex_map, cmd_override=None):
    """Define PyMOL custom RGB colors and apply them per chain."""
    cmd = _get_cmd(cmd_override)
    sel = (selection or "all").strip() or "all"
    _COLOR_CACHE.clear()
    for cid, hx in chain_hex_map.items():
        rgb = hex_to_rgb(hx)
        cname = f"pdbp_{hx.lstrip('#').upper()}"
        cmd.set_color(cname, [float(rgb[0]) / 255.0, float(rgb[1]) / 255.0, float(rgb[2]) / 255.0])
        if cid == "_":
            cmd.color(cname, f'({sel}) and chain ""')
        else:
            cmd.color(cname, f"({sel}) and chain {cid}")


def apply_residue_coloring_pymol(selection, palette_colors, strategy="secondary_structure", cmd_override=None):
    """Apply secondary structure or AlphaFold pLDDT colors to PyMOL residues."""
    cmd = _get_cmd(cmd_override)
    sel = (selection or "all").strip() or "all"
    _COLOR_CACHE.clear()

    pal = list(palette_colors or [])
    while len(pal) < 4:
        pal.extend(["#E63946", "#457B9D", "#7A9E7E", "#E8C56E"])

    def _set_hex(hx):
        rgb = hex_to_rgb(hx)
        cname = f"pdbp_{hx.lstrip('#').upper()}"
        cmd.set_color(cname, [float(rgb[0]) / 255.0, float(rgb[1]) / 255.0, float(rgb[2]) / 255.0])
        return cname

    counts = {}
    if strategy == "secondary_structure":
        try:
            cmd.dss(sel)
        except Exception:
            pass
        c_helix = _set_hex(pal[0])
        c_sheet = _set_hex(pal[1])
        c_loop = _set_hex(pal[2])
        c_nuc = _set_hex(pal[3])
        cmd.color(c_loop, f"({sel}) and polymer")
        cmd.color(c_helix, f"({sel}) and polymer and ss h")
        cmd.color(c_sheet, f"({sel}) and polymer and ss s")
        cmd.color(c_nuc, f"({sel}) and polymer.nucleic")
        model = cmd.get_model(f"({sel}) and polymer and name CA")
        for a in getattr(model, "atom", []) or []:
            ss = (getattr(a, "ss", "") or "").upper()
            hx = pal[0] if ss == "H" else (pal[1] if ss == "S" else pal[2])
            counts[hx] = counts.get(hx, 0) + 1
        return counts

    # AlphaFold pLDDT B-factor bins
    bins = (
        ("#0053D6", "b > 90 or b = 90"),
        ("#65CBF3", "(b > 70 or b = 70) and b < 90"),
        ("#FFDB13", "(b > 50 or b = 50) and b < 70"),
        ("#FF7D45", "b < 50"),
    )
    for hx, cond in bins:
        cname = _set_hex(hx)
        cmd.color(cname, f"({sel}) and polymer and ({cond})")
    model = cmd.get_model(f"({sel}) and polymer and name CA")
    for a in getattr(model, "atom", []) or []:
        bf = float(getattr(a, "b", 100.0))
        hx = "#0053D6" if bf >= 90.0 else ("#65CBF3" if bf >= 70.0 else ("#FFDB13" if bf >= 50.0 else "#FF7D45"))
        counts[hx] = counts.get(hx, 0) + 1
    return counts


def hide_low_plddt_pymol(selection="all", threshold=70.0, cmd_override=None):
    """Hide low-confidence AlphaFold residues when B-factors lie on 0..100 pLDDT scale."""
    cmd = _get_cmd(cmd_override)
    sel = (selection or "all").strip() or "all"
    model = cmd.get_model(f"({sel}) and polymer and name CA")
    atoms = getattr(model, "atom", []) or []
    if not atoms:
        return 0
    bvals = [float(getattr(a, "b", 100.0)) for a in atoms]
    if max(bvals) > 100.5 or min(bvals) < 0.0:
        return 0
    # Do not trim if uniform dummy B-factor
    if max(bvals) - min(bvals) < 1e-3:
        return 0
    low_count = sum(1 for b in bvals if b < float(threshold))
    if low_count > 0:
        cmd.hide("everything", f"({sel}) and polymer and b < {float(threshold):.2f}")
    return low_count


def extract_atoms_for_fused_surface(
    selection="all",
    parts_mode="single",
    exclude_plddt_below=None,
    cmd_override=None,
):
    """
    Extract atom `(coords, radii, rgb_u8)` grouped for single or per-chain fused surface generation.
    Must run on PyMOL's main thread (reads `cmd.iterate_state` & `cmd.get_color_tuple`).
    Returns list of `(part_name, coords_f64, radii_f32, rgb_u8)`.
    """
    cmd = _get_cmd(cmd_override)
    sel = (selection or "all").strip() or "all"
    _COLOR_CACHE.clear()

    rows = []
    if hasattr(cmd, "iterate_state"):
        try:
            state = int(cmd.get_state()) if hasattr(cmd, "get_state") else 1
        except Exception:
            state = 1
        if state <= 0:
            state = 1
        raw_rows = []
        cmd.iterate_state(
            state,
            f"({sel}) and not solvent and visible",
            "rows.append((chain, x, y, z, vdw, color, elem, b))",
            space={"rows": raw_rows},
        )
        if not raw_rows:
            cmd.iterate_state(
                state,
                f"({sel}) and not solvent",
                "rows.append((chain, x, y, z, vdw, color, elem, b))",
                space={"rows": raw_rows},
            )
        rows = [
            (
                cid,
                (float(x), float(y), float(z)),
                vdw,
                col_id,
                elem,
                b,
            )
            for (cid, x, y, z, vdw, col_id, elem, b) in raw_rows
        ]
    else:
        # Minimal test-mock fallback when `iterate_state` is absent
        model = cmd.get_model(f"({sel}) and not solvent and visible")
        atoms = getattr(model, "atom", []) or []
        if not atoms:
            model = cmd.get_model(f"({sel}) and not solvent")
            atoms = getattr(model, "atom", []) or []
        rows = [
            (
                getattr(a, "chain", ""),
                a.coord,
                getattr(a, "vdw", 1.7),
                getattr(a, "color", 0),
                getattr(a, "symbol", ""),
                getattr(a, "b", 100.0),
            )
            for a in atoms
        ]

    if not rows:
        return []

    check_plddt = exclude_plddt_below is not None
    if check_plddt:
        bvals = [float(r[5]) for r in rows]
        if max(bvals) > 100.5 or min(bvals) < 0.0 or (max(bvals) - min(bvals) < 1e-3):
            check_plddt = False

    groups = defaultdict(lambda: ([], [], []))
    cutoff = float(exclude_plddt_below) if check_plddt else -1.0

    for cid_raw, coord, vdw_raw, col_id, elem, b_val in rows:
        if (elem or "").strip().upper() == "H":
            continue
        if check_plddt and float(b_val) < cutoff:
            continue
        cid = (cid_raw or "_").strip() or "_"
        key = f"chain_{cid}" if parts_mode == "per_chain" else (sel if sel not in ("all", "enabled") else "protein")
        vdw = float(vdw_raw or 1.7)
        if vdw <= 0.1:
            vdw = 1.7
        rgb = _color_tuple_to_u8(cmd, col_id)
        coords_l, rad_l, rgb_l = groups[key]
        coords_l.append(coord)
        rad_l.append(vdw)
        rgb_l.append(rgb)

    out = []
    for name, (cs, rs, cols) in groups.items():
        if not cs:
            continue
        out.append((
            name,
            np.asarray(cs, dtype=np.float64),
            np.asarray(rs, dtype=np.float32),
            np.asarray(cols, dtype=np.uint8),
        ))
    return out


def extract_parts_via_wrl(selection="all", cmd_override=None):
    """Export current PyMOL scene representations to temp VRML2 and parse into raw PartMesh list."""
    cmd = _get_cmd(cmd_override)
    sel = (selection or "all").strip() or "all"
    fd, tmp_wrl = tempfile.mkstemp(prefix="pdbprint_pymol_", suffix=".wrl")
    os.close(fd)
    try:
        cmd.save(tmp_wrl, selection=sel, format="wrl")
        if not os.path.exists(tmp_wrl) or os.path.getsize(tmp_wrl) == 0:
            return []
        name = sel if sel != "all" else "pymol_scene"
        return parse_wrl_to_parts(tmp_wrl, name=name)
    finally:
        if os.path.exists(tmp_wrl):
            try:
                os.remove(tmp_wrl)
            except OSError:
                pass
