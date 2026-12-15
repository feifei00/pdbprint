"""Printable Small-Molecule / Ball-and-Stick builder (H atoms, double/triple bonds, Kekule vs pi-ring)."""

from collections import defaultdict

import numpy as np
from chimerax.core.commands import run

from .cartoon_struts import clear_print_helper_models
from .geom_primitives import (
    attach_colored_surface,
    hex_to_rgba,
    make_cylinder,
    make_sphere,
    make_torus_with_spokes,
)

DEFAULT_CPK_COLORS = {
    "C": "#6C757D",
    "N": "#3050F8",
    "O": "#E63946",
    "S": "#E8C56E",
    "P": "#F4A261",
    "H": "#EFECE6",
    "F": "#2A9D8F",
    "CL": "#2A9D8F",
    "BR": "#A52A2A",
    "I": "#8338EC",
}

DEFAULT_VDW_RADII = {
    "H": 1.10,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
}


def _infer_bond_order(bond, aromatic_bond_keys):
    """Return 1, 2, 3, or 1.5 (aromatic), inferring from geometry if PDB lacks explicit bond orders."""
    a1, a2 = bond.atoms
    key = tuple(sorted((id(a1), id(a2))))
    if key in aromatic_bond_keys:
        return 1.5

    explicit = getattr(bond, "order", 1)
    if explicit and explicit > 1:
        return int(explicit)

    e1, e2 = a1.element.name.upper(), a2.element.name.upper()
    if e1 == "H" or e2 == "H":
        return 1

    d = float(np.linalg.norm(a1.coord - a2.coord))
    pair = tuple(sorted((e1, e2)))
    deg1 = len(a1.neighbors)
    deg2 = len(a2.neighbors)

    if pair == ("C", "N"):
        if d <= 1.21 and (deg1 <= 2 or deg2 <= 2):
            return 3
        if d <= 1.31 and deg1 <= 3 and deg2 <= 3:
            return 2
    elif pair == ("C", "C"):
        if d <= 1.24 and deg1 <= 2 and deg2 <= 2:
            return 3
        if d <= 1.37 and deg1 <= 3 and deg2 <= 3:
            return 2
    elif pair == ("C", "O"):
        if d <= 1.28 and (deg1 == 1 or deg2 == 1):
            return 2
    elif pair == ("N", "N") and d <= 1.18:
        return 3
    elif pair == ("N", "O") and d <= 1.26:
        return 2
    elif pair in (("O", "P"), ("O", "S")) and d <= 1.50 and (deg1 == 1 or deg2 == 1):
        return 2
    return 1


def detect_aromatic_6rings(atoms, bonds):
    """Find planar 6-membered rings (aromatic bond lengths 1.32-1.46 A or sp2 C/N ring)."""
    adj = defaultdict(set)
    atom_by_id = {id(a): a for a in atoms}
    for b in bonds:
        a1, a2 = b.atoms
        if a1.element.name == "H" or a2.element.name == "H":
            continue
        adj[id(a1)].add(id(a2))
        adj[id(a2)].add(id(a1))

    cycles = set()
    for start in sorted(adj.keys()):
        def _dfs(curr, path, visited):
            if len(path) == 6:
                if start in adj[curr]:
                    # Canonical cycle tuple by rotation
                    min_idx = int(np.argmin(path))
                    rot = path[min_idx:] + path[:min_idx]
                    rev = rot[:1] + rot[1:][::-1]
                    cycles.add(min(tuple(rot), tuple(rev)))
                return
            for nb in adj[curr]:
                if nb < start or nb in visited:
                    continue
                _dfs(nb, path + [nb], visited | {nb})

        _dfs(start, [start], {start})

    aromatic_rings = []
    for cyc in cycles:
        ring_atoms = [atom_by_id[aid] for aid in cyc]
        if not all(a.element.name.upper() in ("C", "N") for a in ring_atoms):
            continue
        pts = np.asarray([a.coord for a in ring_atoms], dtype=np.float64)
        centered = pts - pts.mean(axis=0)
        _, svals, _ = np.linalg.svd(centered, full_matrices=False)
        if svals[2] > 0.16:
            continue
        # Check ring edge lengths are intermediate/aromatic (1.30 - 1.48 A)
        lengths = [
            float(np.linalg.norm(pts[k] - pts[(k + 1) % 6]))
            for k in range(6)
        ]
        if max(lengths) <= 1.48 and min(lengths) >= 1.28:
            aromatic_rings.append(ring_atoms)
    return aromatic_rings


def _local_bond_offset_dir(a1, a2):
    """Return unit vector perpendicular to bond axis in the local molecular plane."""
    axis = a2.coord - a1.coord
    ax_len = float(np.linalg.norm(axis))
    if ax_len < 1e-6:
        return np.array([1.0, 0.0, 0.0])
    w = axis / ax_len

    ref_vec = None
    for a, other in ((a1, a2), (a2, a1)):
        for nb in a.neighbors:
            if nb is not other:
                cand = nb.coord - a.coord
                perp = cand - np.dot(cand, w) * w
                n = float(np.linalg.norm(perp))
                if n > 1e-4:
                    ref_vec = perp / n
                    break
        if ref_vec is not None:
            break

    if ref_vec is not None:
        return ref_vec
    fallback = np.array([0.0, 1.0, 0.0]) if abs(w[1]) < 0.8 else np.array([1.0, 0.0, 0.0])
    perp = np.cross(w, fallback)
    return perp / max(float(np.linalg.norm(perp)), 1e-6)


def _atom_rgba(atom, apply_cpk=True, carbon_hex="#6C757D"):
    if not apply_cpk:
        return np.asarray(atom.color, dtype=np.uint8)
    sym = atom.element.name.upper()
    if sym == "C":
        return hex_to_rgba(carbon_hex)
    hx = DEFAULT_CPK_COLORS.get(sym, "#94A3B8")
    return hex_to_rgba(hx)


def build_printable_molecule(
    session,
    struct_obj,
    style="ball_stick",
    keep_hydrogens=True,
    atom_scale=0.45,
    h_scale=0.35,
    bond_radius=0.26,
    show_multi_bonds=True,
    aromatic_mode="kekule",
    apply_cpk=True,
    carbon_hex="#6C757D",
    pi_ring_hex="#E8C56E",
):
    """Build a watertight multi-color ball-and-stick/stick/VDW mesh model (`Print_Molecule`)."""
    mid = struct_obj.id_string
    clear_print_helper_models(session, prefixes=("Print_",))
    run(session, f"surface close #{mid}", log=False)
    run(session, f"hide #{mid} atoms,cartoons", log=False)

    atoms = [
        a for a in struct_obj.atoms
        if keep_hydrogens or a.element.name.upper() != "H"
    ]
    if not atoms:
        return {"n_atoms": 0, "n_bonds": 0, "n_double": 0, "n_triple": 0, "n_aromatic_rings": 0}

    atom_set = set(atoms)
    bonds = [b for b in struct_obj.bonds if b.atoms[0] in atom_set and b.atoms[1] in atom_set]

    aromatic_rings = detect_aromatic_6rings(atoms, bonds)
    aromatic_bond_keys = set()
    for ring_atoms in aromatic_rings:
        for k in range(6):
            key = tuple(sorted((id(ring_atoms[k]), id(ring_atoms[(k + 1) % 6]))))
            aromatic_bond_keys.add(key)

    chunks = []
    # 1. Atom spheres
    for a in atoms:
        sym = a.element.name.upper()
        vdw = DEFAULT_VDW_RADII.get(sym, float(getattr(a, "radius", 1.7) or 1.7))
        if style == "vdw":
            r = vdw * 1.0
        elif style == "stick":
            r = float(bond_radius) * (0.85 if sym == "H" else 1.05)
        else:
            r = vdw * (float(h_scale) if sym == "H" else float(atom_scale))
        sph = make_sphere(a.coord, radius=max(r, 0.12), lat_seg=10, lon_seg=16)
        if sph is not None:
            chunks.append((*sph, _atom_rgba(a, apply_cpk=apply_cpk, carbon_hex=carbon_hex)))

    # 2. Bonds (split at midpoint for crisp two-tone boundary)
    n_double = 0
    n_triple = 0
    if style != "vdw":
        for b in bonds:
            a1, a2 = b.atoms
            c1 = _atom_rgba(a1, apply_cpk=apply_cpk, carbon_hex=carbon_hex)
            c2 = _atom_rgba(a2, apply_cpk=apply_cpk, carbon_hex=carbon_hex)
            p1, p2 = a1.coord, a2.coord
            order = _infer_bond_order(b, aromatic_bond_keys)

            # Determine offsets based on bond order & aromatic mode
            offsets = [np.zeros(3, dtype=np.float64)]
            r_cyl = float(bond_radius)
            if show_multi_bonds:
                if order == 3:
                    n_triple += 1
                    r_cyl = float(bond_radius) * 0.52
                    d_perp = _local_bond_offset_dir(a1, a2) * (r_cyl * 2.35)
                    offsets = [-d_perp, np.zeros(3, dtype=np.float64), d_perp]
                elif order == 2 or (order == 1.5 and aromatic_mode == "kekule"):
                    # In kekule mode we alternate double bonds cleanly below; handle regular C=O/C=C here
                    if order == 2:
                        n_double += 1
                        r_cyl = float(bond_radius) * 0.62
                        d_perp = _local_bond_offset_dir(a1, a2) * (r_cyl * 1.55)
                        offsets = [-d_perp, d_perp]

            # Aromatic ring bonds (order == 1.5) are rendered once in the ring loop below
            if order == 1.5:
                continue

            for off in offsets:
                q1, q2 = p1 + off, p2 + off
                qmid = 0.5 * (q1 + q2)
                h1 = make_cylinder(q1, qmid, radius=r_cyl, segments=12, extend=0.04)
                h2 = make_cylinder(qmid, q2, radius=r_cyl, segments=12, extend=0.04)
                if h1 is not None:
                    chunks.append((*h1, c1))
                if h2 is not None:
                    chunks.append((*h2, c2))

        # Render aromatic ring perimeter edges cleanly
        rendered_aro_edges = set()
        pi_rgba = hex_to_rgba(pi_ring_hex)
        for ring_atoms in aromatic_rings:
            ring_pts = np.asarray([a.coord for a in ring_atoms], dtype=np.float64)
            ring_center = ring_pts.mean(axis=0)
            for k in range(6):
                a1, a2 = ring_atoms[k], ring_atoms[(k + 1) % 6]
                ekey = tuple(sorted((id(a1), id(a2))))
                if ekey in rendered_aro_edges:
                    continue
                rendered_aro_edges.add(ekey)
                c1 = _atom_rgba(a1, apply_cpk=apply_cpk, carbon_hex=carbon_hex)
                c2 = _atom_rgba(a2, apply_cpk=apply_cpk, carbon_hex=carbon_hex)
                p1, p2 = a1.coord, a2.coord

                if aromatic_mode == "kekule" and show_multi_bonds and (k % 2 == 0):
                    n_double += 1
                    r_cyl = float(bond_radius) * 0.62
                    inward = ring_center - 0.5 * (p1 + p2)
                    inward_n = float(np.linalg.norm(inward))
                    d_perp = (inward / inward_n if inward_n > 1e-4 else _local_bond_offset_dir(a1, a2)) * (r_cyl * 1.45)
                    offsets = [np.zeros(3), d_perp]
                else:
                    r_cyl = float(bond_radius)
                    offsets = [np.zeros(3)]

                for off in offsets:
                    q1, q2 = p1 + off, p2 + off
                    qmid = 0.5 * (q1 + q2)
                    h1 = make_cylinder(q1, qmid, radius=r_cyl, segments=12, extend=0.04)
                    h2 = make_cylinder(qmid, q2, radius=r_cyl, segments=12, extend=0.04)
                    if h1 is not None:
                        chunks.append((*h1, c1))
                    if h2 is not None:
                        chunks.append((*h2, c2))

            if aromatic_mode == "pi_ring":
                # Average ring radius ~ 1.39 A -> inner pi ring ~ 0.62 * avg_r
                avg_r = float(np.mean(np.linalg.norm(ring_pts - ring_center, axis=1)))
                torus_meshes = make_torus_with_spokes(
                    ring_pts,
                    ring_radius=avg_r * 0.58,
                    tube_radius=float(bond_radius) * 0.68,
                    spoke_indices=(0, 2, 4),
                )
                for tv, tt in torus_meshes:
                    chunks.append((tv, tt, pi_rgba))

    attach_colored_surface(session, "Print_Molecule", chunks, parent_model=struct_obj)
    return {
        "n_atoms": len(atoms),
        "n_bonds": len(bonds),
        "n_double": n_double,
        "n_triple": n_triple,
        "n_aromatic_rings": len(aromatic_rings),
    }
