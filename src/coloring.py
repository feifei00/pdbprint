"""ChimeraX-side wrapper over host-agnostic `core.coloring`."""

from collections import defaultdict

import numpy as np

from .core.coloring import (
    _ANALYSIS_CACHE,
    RESIDUE_STRATEGIES,
    _shade_hex,
    analyze_chains_from_arrays,
    assign_homology_colors,
    color_dist,
    evaluate_coloring_diagnostics,
    format_diagnostics_html,
    pick_max_contrast,
)


def analyze_structure_chains(structure, contact_dist=7.0):
    """Extract polymer chains, sequence homology groups, and all-heavy-atom contact graph."""
    cache_key = (id(structure), len(structure.chains), round(float(contact_dist), 2))
    if cache_key in _ANALYSIS_CACHE:
        return _ANALYSIS_CACHE[cache_key]

    chain_records = []
    for ch in structure.chains:
        poly_res = [r for r in ch.residues if r is not None and r.polymer_type > 0]
        if len(poly_res) < 5:
            continue
        all_pts = [
            a.coord
            for r in poly_res
            for a in r.atoms
            if a.element.name != "H"
        ]
        if not all_pts:
            continue
        pts_arr = np.asarray(all_pts, dtype=np.float32)
        seq_sig = tuple(r.name for r in poly_res)
        chain_records.append((ch.chain_id, seq_sig, pts_arr))

    return analyze_chains_from_arrays(chain_records, contact_dist=contact_dist, cache_key=cache_key)


def smart_color_chains(
    structure,
    palette_colors,
    strategy="strict_neighbor_entity",
    contact_dist=7.0,
    shuffle_seed=None,
):
    """Assign high-contrast filament colors to ChimeraX polymer chains."""
    analysis = analyze_structure_chains(structure, contact_dist=contact_dist)
    return assign_homology_colors(
        analysis,
        palette_colors,
        strategy=strategy,
        shuffle_seed=shuffle_seed,
    )


def apply_residue_coloring(session, structure, palette_colors, strategy="secondary_structure"):
    """Apply secondary-structure or AlphaFold pLDDT color scheme directly to ChimeraX residues."""
    from chimerax.core.commands import run

    mid = structure.id_string
    pal = list(palette_colors or [])
    while len(pal) < 4:
        pal.extend(["#E63946", "#457B9D", "#7A9E7E", "#E8C56E"])

    if strategy == "secondary_structure":
        buckets = {
            pal[0]: [],
            pal[1]: [],
            pal[2]: [],
            pal[3]: [],
        }
        for r in structure.residues:
            if r is None or r.polymer_type == 0:
                continue
            if r.polymer_type > 1:
                buckets[pal[3]].append(r)
            elif r.is_helix:
                buckets[pal[0]].append(r)
            elif r.is_strand:
                buckets[pal[1]].append(r)
            else:
                buckets[pal[2]].append(r)
        counts = {}
        for hx, res_list in buckets.items():
            if not res_list:
                continue
            by_chain = defaultdict(list)
            for r in res_list:
                by_chain[r.chain_id].append(str(r.number))
            spec = " ".join(f"#{mid}/{cid}:{','.join(nums)}" for cid, nums in by_chain.items())
            run(session, f"color {spec} {hx}", log=False)
            counts[hx] = len(res_list)
        return counts

    plddt_bins = (
        ("#0053D6", lambda b: b >= 90.0),
        ("#65CBF3", lambda b: 70.0 <= b < 90.0),
        ("#FFDB13", lambda b: 50.0 <= b < 70.0),
        ("#FF7D45", lambda b: b < 50.0),
    )
    buckets = {hx: [] for hx, _ in plddt_bins}
    for r in structure.residues:
        if r is None or r.polymer_type == 0 or not r.atoms:
            continue
        bf = float(np.mean([a.bfactor for a in r.atoms]))
        for hx, pred in plddt_bins:
            if pred(bf):
                buckets[hx].append(r)
                break
    counts = {}
    for hx, res_list in buckets.items():
        if not res_list:
            continue
        by_chain = defaultdict(list)
        for r in res_list:
            by_chain[r.chain_id].append(str(r.number))
        spec = " ".join(f"#{mid}/{cid}:{','.join(nums)}" for cid, nums in by_chain.items())
        run(session, f"color {spec} {hx}", log=False)
        counts[hx] = len(res_list)
    return counts
