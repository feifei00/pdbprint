"""Printable Cartoon ribbon builder with H-bond, Disulfide, and Auto-Strut reinforcements."""

import numpy as np
from chimerax.core.commands import run
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree

from .geom_primitives import attach_colored_surface, hex_to_rgba, make_cylinder, make_sphere


def clear_print_helper_models(session, prefixes=("Print_",)):
    """Recursively close all Print_* helper models (Surfaces & PseudobondGroups). Returns closed count."""
    targets = []
    seen_ids = set()

    def _collect(m):
        if m is None or id(m) in seen_ids:
            return
        name = getattr(m, "name", "") or ""
        if any(name.startswith(pfx) for pfx in prefixes):
            seen_ids.add(id(m))
            targets.append(m)
            return
        for cm in getattr(m, "child_models", lambda: ())():
            _collect(cm)

    for m in session.models.list():
        _collect(m)

    pb_mgr = getattr(session, "pb_manager", None)
    if pb_mgr is not None:
        for grp in getattr(pb_mgr, "groups", ()) or ():
            _collect(grp)

    if targets:
        session.models.close(targets)
    return len(targets)


def _angstrom_per_mm(struct_obj, target_longest_edge_mm=120.0):
    coords = np.asarray([a.coord for a in struct_obj.atoms], dtype=np.float64)
    if len(coords) == 0:
        return 1.0
    extent = float(np.max(coords.max(axis=0) - coords.min(axis=0)))
    scale_mm_per_a = float(target_longest_edge_mm or 120.0) / max(extent, 1.0)
    return 1.0 / scale_mm_per_a


def _backbone_atom(res, atom_name):
    for a in res.atoms:
        if a.name == atom_name:
            return a
    return None


def _detect_hbond_pairs(session, struct_obj, hbond_mode="alpha_beta"):
    """
    Detect backbone N-O hydrogen bonds filtered by secondary structure.
    Uses ChimeraX Mills & Dean `find_hbonds` when available (with cKDTree distance fallback).
    Returns `(ca_coord_pairs, no_atom_pairs, engine_label)`.
    """
    if hbond_mode == "off":
        return [], [], "off"

    def _pair_allowed(ri, rj):
        if ri is None or rj is None or ri is rj:
            return False
        if ri.polymer_type != 1 or rj.polymer_type != 1:
            return False
        if ri.chain_id == rj.chain_id and abs(int(ri.number) - int(rj.number)) < 3:
            return False
        if hbond_mode == "alpha_beta":
            return bool((ri.is_helix or ri.is_strand) and (rj.is_helix or rj.is_strand))
        if hbond_mode == "beta_only":
            return bool(ri.is_strand and rj.is_strand)
        return True

    residues = [r for r in struct_obj.residues if r is not None and r.polymer_type == 1]
    n_atoms_list, o_atoms_list = [], []
    n_pts, n_res = [], []
    o_pts, o_res = [], []

    for r in residues:
        aca = _backbone_atom(r, "CA")
        if aca is None:
            continue
        an = _backbone_atom(r, "N")
        ao = _backbone_atom(r, "O")
        if an is not None:
            n_atoms_list.append(an)
            n_pts.append(an.coord)
            n_res.append(r)
        if ao is not None:
            o_atoms_list.append(ao)
            o_pts.append(ao.coord)
            o_res.append(r)

    if not n_atoms_list or not o_atoms_list:
        return [], [], "none"

    seen_pairs = set()
    ca_pairs = []
    no_atom_pairs = []

    try:
        from chimerax.atomic import Atoms
        from chimerax.hbonds import find_hbonds

        raw_hbonds = find_hbonds(
            session,
            [struct_obj],
            inter_model=False,
            intra_model=True,
            donors=Atoms(n_atoms_list),
            acceptors=Atoms(o_atoms_list),
            status=False,
        )
        for d_atom, a_atom in raw_hbonds:
            ri, rj = d_atom.residue, a_atom.residue
            if not _pair_allowed(ri, rj):
                continue
            ci = _backbone_atom(ri, "CA")
            cj = _backbone_atom(rj, "CA")
            if ci is None or cj is None:
                continue
            key = tuple(sorted((id(ri), id(rj))))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            ca_pairs.append((ci.coord, cj.coord))
            no_atom_pairs.append((d_atom, a_atom))
        return ca_pairs, no_atom_pairs, "Mills-Dean find_hbonds"
    except Exception:
        pass

    n_arr = np.asarray(n_pts, dtype=np.float64)
    o_arr = np.asarray(o_pts, dtype=np.float64)
    tree_o = cKDTree(o_arr)
    neighbors = tree_o.query_ball_point(n_arr, r=3.55)

    for i, j_list in enumerate(neighbors):
        ri = n_res[i]
        ci = _backbone_atom(ri, "CA")
        for j in j_list:
            rj = o_res[j]
            if not _pair_allowed(ri, rj):
                continue
            d_no = float(np.linalg.norm(n_arr[i] - o_arr[j]))
            if not (2.4 <= d_no <= 3.55):
                continue
            cj = _backbone_atom(rj, "CA")
            if cj is None:
                continue
            key = tuple(sorted((id(ri), id(rj))))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            ca_pairs.append((ci.coord, cj.coord))
            no_atom_pairs.append((n_atoms_list[i], o_atoms_list[j]))

    return ca_pairs, no_atom_pairs, "distance-fallback"


def _detect_disulfide_pairs(struct_obj):
    """Detect CYS SG-SG disulfide bridges (1.65 - 2.55 A) and return [(CA1, SG1, SG2, CA2), ...]."""
    sg_atoms = [
        a for a in struct_obj.atoms
        if a.name == "SG" and a.residue is not None and a.residue.name == "CYS"
    ]
    if len(sg_atoms) < 2:
        return []

    pts = np.asarray([a.coord for a in sg_atoms], dtype=np.float64)
    tree = cKDTree(pts)
    pairs = []
    for i, j in tree.query_pairs(r=2.55):
        d = float(np.linalg.norm(pts[i] - pts[j]))
        if d < 1.65:
            continue
        r1, r2 = sg_atoms[i].residue, sg_atoms[j].residue
        ca1 = _backbone_atom(r1, "CA") or sg_atoms[i]
        ca2 = _backbone_atom(r2, "CA") or sg_atoms[j]
        pairs.append((ca1.coord, pts[i], pts[j], ca2.coord))
    return pairs


def _detect_autostruts(struct_obj, keep_ligands=True):
    """
    Use Minimum Spanning Tree across chains (and kept ligands) to bridge any disconnected
    or long-gap components with solid struts.
    """
    components = []
    for ch in struct_obj.chains:
        poly_pts = [
            a.coord
            for r in ch.residues
            if r is not None and r.polymer_type > 0
            for a in r.atoms
            if a.element.name != "H"
        ]
        if len(poly_pts) >= 5:
            components.append(("chain", ch.chain_id, np.asarray(poly_pts, dtype=np.float64)))

    if keep_ligands:
        # Group non-water ligand residues into separate spatial components
        for r in struct_obj.residues:
            if r is None or r.polymer_type > 0 or (r.name or "").upper() in ("HOH", "WAT", "DOD", "H2O"):
                continue
            l_pts = [a.coord for a in r.atoms if a.element.name != "H"]
            if len(l_pts) >= 4:
                components.append(("ligand", f"{r.chain_id}:{r.name}:{r.number}", np.asarray(l_pts, dtype=np.float64)))

    n = len(components)
    if n < 2:
        return []

    trees = [cKDTree(c[2]) for c in components]
    dist_mat = np.zeros((n, n), dtype=np.float64)
    closest_pts = {}

    for i in range(n):
        for j in range(i + 1, n):
            dists, idxs = trees[j].query(components[i][2])
            k_min = int(np.argmin(dists))
            d_min = float(dists[k_min])
            # Slight eps so MST includes edges even if touching
            dist_mat[i, j] = dist_mat[j, i] = max(d_min, 0.01)
            p_i = components[i][2][k_min]
            p_j = components[j][2][int(idxs[k_min])]
            closest_pts[(i, j)] = (p_i, p_j, d_min)

    mst = minimum_spanning_tree(csr_matrix(dist_mat)).tocoo()
    struts = []
    for i, j in zip(mst.row.tolist(), mst.col.tolist()):
        a, b = (i, j) if i < j else (j, i)
        p_i, p_j, d_min = closest_pts[(a, b)]
        is_lig = components[a][0] == "ligand" or components[b][0] == "ligand"
        if is_lig or d_min > 3.5:
            struts.append((p_i, p_j))
    return struts


def trim_low_plddt_residues(session, struct_obj, cutoff=50.0):
    """Trim disordered AlphaFold low-pLDDT tails while protecting X-ray crystal B-factors."""
    poly_res = [r for r in struct_obj.residues if r is not None and r.polymer_type != 0 and len(r.atoms) > 0]
    if not poly_res:
        return {"trimmed": 0, "remaining": 0, "skipped_reason": "no_polymer"}

    all_bfs = []
    ss_bfs = []
    coil_bfs = []
    res_means = []
    for r in poly_res:
        bfs = [float(a.bfactor) for a in r.atoms if a.bfactor is not None]
        if not bfs:
            continue
        m_bf = float(np.mean(bfs))
        all_bfs.extend(bfs)
        res_means.append((r, m_bf))
        if getattr(r, "ss_type", 0) != 0:
            ss_bfs.extend(bfs)
        else:
            coil_bfs.extend(bfs)

    if not all_bfs:
        return {"trimmed": 0, "remaining": len(poly_res), "skipped_reason": "no_bfactor"}

    min_bf = float(min(all_bfs))
    max_bf = float(max(all_bfs))
    if max_bf > 100.5 or min_bf < 0.0:
        return {"trimmed": 0, "remaining": len(poly_res), "skipped_reason": "non_plddt_range"}

    if ss_bfs and coil_bfs:
        mean_ss = float(np.mean(ss_bfs))
        mean_coil = float(np.mean(coil_bfs))
        # In crystal structures, ordered helix/sheet cores have lower B-factor than coil loops
        if mean_ss < mean_coil - 3.0:
            return {"trimmed": 0, "remaining": len(poly_res), "skipped_reason": "crystal_bfactor"}

    low_res = [r for r, m_bf in res_means if m_bf < float(cutoff)]
    if not low_res or len(low_res) >= len(res_means):
        return {"trimmed": 0, "remaining": len(poly_res), "skipped_reason": "nothing_trimmed"}

    from chimerax.atomic import Atoms
    atoms_to_del = []
    for r in low_res:
        atoms_to_del.extend(list(r.atoms))
    if atoms_to_del:
        Atoms(atoms_to_del).delete()

    return {
        "trimmed": len(low_res),
        "remaining": len(res_means) - len(low_res),
        "skipped_reason": None,
    }


def build_printable_cartoon(
    session,
    struct_obj,
    width=2.6,
    thickness=1.3,
    coil_diam=1.5,
    hbond_mode="alpha_beta",
    strut_mm=1.4,
    hbond_color="#EFECE6",
    enable_disulfide=True,
    disulfide_color="#FACC15",
    enable_autostruts=True,
    strut_color="#94A3B8",
    keep_ligands=True,
    target_longest_edge_mm=120.0,
    trim_low_plddt=False,
    plddt_cutoff=50.0,
    show_hbond_verify=False,
):
    """Apply print-thickened cartoon style and add watertight H-bond, Disulfide, and Auto-Strut meshes."""
    mid = struct_obj.id_string
    clear_print_helper_models(session, prefixes=("Print_",))

    trim_info = {"trimmed": 0, "remaining": len(struct_obj.residues), "skipped_reason": None}
    if trim_low_plddt:
        trim_info = trim_low_plddt_residues(session, struct_obj, cutoff=plddt_cutoff)

    run(session, f"delete #{mid} & solvent", log=False)
    if not keep_ligands:
        # Delete all non-polymer species (ligands, metal ions, buffers, waters) cleanly via Python Atoms API
        from chimerax.atomic import Atoms
        non_poly_atoms = [a for a in struct_obj.atoms if a.residue is None or a.residue.polymer_type == 0]
        if non_poly_atoms:
            Atoms(non_poly_atoms).delete()
        for child in list(struct_obj.child_models()):
            if "surface" not in (child.name or "").lower() and not (child.name or "").startswith("Print_"):
                try:
                    run(session, f"hide #{child.id_string} models", log=False)
                except Exception:
                    pass

    # Close any prior molecular surfaces so cartoon isn't buried inside
    run(session, f"surface close #{mid}", log=False)
    run(session, f"hide #{mid} atoms", log=False)
    run(session, f"cartoon #{mid}", log=False)
    run(
        session,
        f"cartoon style #{mid} width {width:.2f} thickness {thickness:.2f} xsection oval arrows true",
        log=False,
    )
    run(
        session,
        f"cartoon style #{mid} & coil width {coil_diam:.2f} thickness {coil_diam:.2f} xsection round",
        log=False,
    )

    if keep_ligands:
        run(session, f"show #{mid} & ligand atoms", log=False)
        run(session, f"style #{mid} & ligand stick", log=False)

    a_per_mm = _angstrom_per_mm(struct_obj, target_longest_edge_mm=target_longest_edge_mm)
    strut_rad_a = max(0.32, 0.5 * float(strut_mm) * a_per_mm)

    # 1. Hydrogen bond struts
    hb_pairs, no_atom_pairs, hb_engine = _detect_hbond_pairs(session, struct_obj, hbond_mode=hbond_mode)
    hb_chunks = []
    hb_rgba = hex_to_rgba(hbond_color)
    for p1, p2 in hb_pairs:
        cyl = make_cylinder(p1, p2, radius=strut_rad_a, segments=10, extend=0.4)
        if cyl is not None:
            hb_chunks.append((*cyl, hb_rgba))
    if hb_chunks:
        attach_colored_surface(session, "Print_HBonds", hb_chunks, parent_model=struct_obj)

    if show_hbond_verify and no_atom_pairs:
        pbg = struct_obj.pseudobond_group("Print_HBondVerify", create_type=1)
        pbg.color = np.array([0, 229, 255, 255], dtype=np.uint8)
        pbg.dashes = 6
        pbg.radius = 0.12
        for d_atom, a_atom in no_atom_pairs:
            pbg.new_pseudobond(d_atom, a_atom)

    if no_atom_pairs:
        sample_lbls = [
            f"{da.residue.chain_id}:{da.residue.number}({da.name})-"
            f"{aa.residue.chain_id}:{aa.residue.number}({aa.name})[{float(np.linalg.norm(da.coord - aa.coord)):.2f}A]"
            for da, aa in no_atom_pairs[:5]
        ]
        session.logger.info(
            f"[PDBPrint] H-Bonds ({hb_engine}, mode={hbond_mode}): {len(hb_pairs)} strut(s) | "
            f"samples: {', '.join(sample_lbls)}"
        )

    # 2. Disulfide bonds
    ss_pairs = _detect_disulfide_pairs(struct_obj) if enable_disulfide else []
    ss_chunks = []
    ss_rgba = hex_to_rgba(disulfide_color)
    ss_rad = strut_rad_a * 1.15
    for ca1, sg1, sg2, ca2 in ss_pairs:
        for p_a, p_b in ((ca1, sg1), (sg1, sg2), (sg2, ca2)):
            cyl = make_cylinder(p_a, p_b, radius=ss_rad, segments=12, extend=0.2)
            if cyl is not None:
                ss_chunks.append((*cyl, ss_rgba))
        for joint in (sg1, sg2):
            sph = make_sphere(joint, radius=ss_rad * 1.18, lat_seg=8, lon_seg=12)
            if sph is not None:
                ss_chunks.append((*sph, ss_rgba))
    if ss_chunks:
        attach_colored_surface(session, "Print_Disulfides", ss_chunks, parent_model=struct_obj)

    # 3. Auto-Struts for floating chains / ligands
    auto_pairs = _detect_autostruts(struct_obj, keep_ligands=keep_ligands) if enable_autostruts else []
    auto_chunks = []
    auto_rgba = hex_to_rgba(strut_color)
    auto_rad = strut_rad_a * 1.15
    for p1, p2 in auto_pairs:
        cyl = make_cylinder(p1, p2, radius=auto_rad, segments=12, extend=0.5)
        if cyl is not None:
            auto_chunks.append((*cyl, auto_rgba))
    if auto_chunks:
        attach_colored_surface(session, "Print_AutoStruts", auto_chunks, parent_model=struct_obj)

    return {
        "n_hbonds": len(hb_pairs),
        "hb_engine": hb_engine,
        "n_disulfides": len(ss_pairs),
        "n_autostruts": len(auto_pairs),
        "n_trimmed": trim_info.get("trimmed", 0),
        "trim_skipped": trim_info.get("skipped_reason"),
        "strut_radius_A": round(strut_rad_a, 3),
    }
