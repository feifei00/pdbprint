"""Host-agnostic sequence homology grouping & spatial contact graph coloring."""

import html as _html
import random
from collections import defaultdict

import numpy as np

_ANALYSIS_CACHE = {}

RESIDUE_STRATEGIES = ("secondary_structure", "plddt_confidence")


def _shade_hex(hex_c, factor):
    """Derive bright/dark variants of a base hue (factor > 1 lighter, < 1 darker)."""
    h = hex_c.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    if factor >= 1.0:
        t = min(0.65, factor - 1.0)
        r = int(round(r + (255 - r) * t))
        g = int(round(g + (255 - g) * t))
        b = int(round(b + (255 - b) * t))
    else:
        t = max(0.35, factor)
        r = int(round(r * t))
        g = int(round(g * t))
        b = int(round(b * t))
    return f"#{max(0, min(255, r)):02X}{max(0, min(255, g)):02X}{max(0, min(255, b)):02X}"


def analyze_chains_from_arrays(chain_records, contact_dist=7.0, cache_key=None):
    """Extract homology groups and contact adjacency from `[(chain_id, seq_sig, heavy_coords), ...]`."""
    if cache_key is not None and cache_key in _ANALYSIS_CACHE:
        return _ANALYSIS_CACHE[cache_key]

    valid_chains = []
    coords_list = []
    aabbs = []
    seq_keys = []

    for cid, seq_sig, heavy_coords in chain_records:
        pts_arr = np.asarray(heavy_coords, dtype=np.float32)
        if len(pts_arr) == 0 or len(seq_sig) < 5:
            continue
        valid_chains.append((str(cid), int(len(seq_sig))))
        coords_list.append(pts_arr)
        aabbs.append((pts_arr.min(axis=0), pts_arr.max(axis=0)))
        seq_keys.append(tuple(seq_sig))

    n = len(valid_chains)
    adj = [set() for _ in range(n)]
    thresh_sq = float(contact_dist) * float(contact_dist)
    try:
        from scipy.spatial import cKDTree
        trees = [cKDTree(c) for c in coords_list]
    except Exception:
        trees = None

    for i in range(n):
        bmin_i, bmax_i = aabbs[i]
        for j in range(i + 1, n):
            bmin_j, bmax_j = aabbs[j]
            if np.any(bmin_i - bmax_j > contact_dist) or np.any(bmin_j - bmax_i > contact_dist):
                continue
            if trees is not None:
                if any(trees[i].query_ball_tree(trees[j], contact_dist)):
                    adj[i].add(j)
                    adj[j].add(i)
            else:
                ci = coords_list[i]
                cj = coords_list[j]
                # Chunked distance check (safe without SciPy)
                hit = False
                for s in range(0, len(ci), 256):
                    blk = ci[s:s + 256]
                    d2 = np.sum((blk[:, None, :] - cj[None, :, :]) ** 2, axis=-1)
                    if np.min(d2) <= thresh_sq:
                        hit = True
                        break
                if hit:
                    adj[i].add(j)
                    adj[j].add(i)

    seq_to_gid = {}
    chain_gid = []
    groups = defaultdict(list)
    for idx, sk in enumerate(seq_keys):
        if sk not in seq_to_gid:
            seq_to_gid[sk] = len(seq_to_gid)
        gid = seq_to_gid[sk]
        chain_gid.append(gid)
        groups[gid].append(idx)

    res = (valid_chains, adj, chain_gid, groups)
    if cache_key is not None:
        _ANALYSIS_CACHE[cache_key] = res
    return res


def color_dist(hex1, hex2):
    """Weighted perceptual RGB distance for high physical contrast."""
    h1, h2 = hex1.lstrip("#"), hex2.lstrip("#")
    r1, g1, b1 = int(h1[0:2], 16), int(h1[2:4], 16), int(h1[4:6], 16)
    r2, g2, b2 = int(h2[0:2], 16), int(h2[2:4], 16), int(h2[4:6], 16)
    return (2 * (r1 - r2) ** 2 + 4 * (g1 - g2) ** 2 + 3 * (b1 - b2) ** 2) ** 0.5


def pick_max_contrast(avail, nb_colors, palette_colors, load_arr):
    if not nb_colors:
        return min(avail, key=lambda c: load_arr[c])
    return max(
        avail,
        key=lambda c: (
            min(color_dist(palette_colors[c], palette_colors[nc]) for nc in nb_colors),
            -load_arr[c],
        ),
    )


def assign_homology_colors(
    analysis_result,
    palette_colors,
    strategy="strict_neighbor_entity",
    shuffle_seed=None,
):
    """Assign high-contrast filament colors given `(valid_chains, adj, chain_gid, groups)`."""
    valid_chains, adj, chain_gid, groups = analysis_result
    n = len(valid_chains)
    if n == 0:
        return {}, (valid_chains, groups)

    num_colors = len(palette_colors)
    color_indices = list(range(num_colors))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(color_indices)

    chain_hex = {}

    if strategy == "entity_graph":
        g_ids = sorted(groups.keys())
        g_idx_map = {gid: idx for idx, gid in enumerate(g_ids)}
        m = len(g_ids)
        g_adj_list = [set() for _ in range(m)]
        for i in range(n):
            gi = g_idx_map[chain_gid[i]]
            for j in adj[i]:
                gj = g_idx_map[chain_gid[j]]
                if gi != gj:
                    g_adj_list[gi].add(gj)
                    g_adj_list[gj].add(gi)
        g_weights = [sum(valid_chains[i][1] for i in groups[g]) for g in g_ids]
        g_assign = _dsatur_color_with_prefs(
            g_adj_list,
            color_indices,
            palette_colors,
            g_weights,
            prefer_fresh_global=True,
        )
        for i, (cid, _) in enumerate(valid_chains):
            chain_hex[cid] = palette_colors[g_assign[g_idx_map[chain_gid[i]]]]

    elif strategy == "strict_neighbor_entity":
        weights = [valid_chains[i][1] for i in range(n)]
        c_assign = _dsatur_color_with_prefs(
            adj,
            color_indices,
            palette_colors,
            weights,
            group_ids=chain_gid,
            prefer_same_group=True,
        )
        for i, (cid, _) in enumerate(valid_chains):
            chain_hex[cid] = palette_colors[c_assign[i]]

    elif strategy == "entity_shades":
        g_ids = sorted(groups.keys())
        g_order = sorted(
            g_ids,
            key=lambda g: len(groups[g]) * valid_chains[groups[g][0]][1],
            reverse=True,
        )
        g_base = {g: palette_colors[color_indices[k % num_colors]] for k, g in enumerate(g_order)}
        shade_factors = [1.0, 1.32, 0.70, 1.50]
        for g in g_ids:
            members = groups[g]
            base_hex = g_base[g]
            local_assign = {}
            for u in sorted(members, key=lambda idx: len(adj[idx] & set(members)), reverse=True):
                used_s = {local_assign[v] for v in adj[u] if v in local_assign}
                s_idx = next((k for k in range(len(shade_factors)) if k not in used_s), 0)
                local_assign[u] = s_idx
                chain_hex[valid_chains[u][0]] = _shade_hex(base_hex, shade_factors[s_idx])

    else:  # "graph"
        weights = [valid_chains[i][1] for i in range(n)]
        c_assign = _dsatur_color_with_prefs(
            adj,
            color_indices,
            palette_colors,
            weights,
        )
        for i, (cid, _) in enumerate(valid_chains):
            chain_hex[cid] = palette_colors[c_assign[i]]

    return chain_hex, (valid_chains, groups)


def _dsatur_canonical(adj_list):
    """Return canonical greedy DSATUR 0-based color assignment."""
    n = len(adj_list)
    if n == 0:
        return []
    colors = [-1] * n
    sat_sets = [set() for _ in range(n)]
    degrees = [len(adj_list[i]) for i in range(n)]
    uncolored = set(range(n))

    while uncolored:
        u = max(uncolored, key=lambda x: (len(sat_sets[x]), degrees[x], -x))
        uncolored.remove(u)
        used = sat_sets[u]
        c = 0
        while c in used:
            c += 1
        colors[u] = c
        for v in adj_list[u]:
            if v in uncolored:
                sat_sets[v].add(c)

    return colors


def _dsatur_min_colors(adj_list):
    """Return chromatic upper-bound (usually exact on protein subunit graphs) via DSATUR."""
    colors = _dsatur_canonical(adj_list)
    return (max(colors) + 1) if colors else 0


def _count_graph_clashes(adj_list, assign):
    """Count adjacent edges sharing identical assigned colors."""
    clashes = 0
    for u, nbs in enumerate(adj_list):
        cu = assign[u]
        for v in nbs:
            if v > u and assign[v] == cu:
                clashes += 1
    return clashes


def _dsatur_color_with_prefs(
    adj_list,
    color_indices,
    palette_colors,
    weights,
    group_ids=None,
    prefer_same_group=False,
    prefer_fresh_global=False,
):
    """DSATUR graph coloring with homology/contrast preferences and zero-clash canonical fallback."""
    n = len(adj_list)
    if n == 0:
        return []

    num_palette = len(palette_colors)
    c_assign = [-1] * n
    sat_sets = [set() for _ in range(n)]
    c_load = [0] * num_palette
    group_used_colors = defaultdict(list)
    used_global = set()
    uncolored = set(range(n))

    while uncolored:
        u = max(uncolored, key=lambda x: (len(sat_sets[x]), len(adj_list[x]), weights[x], -x))
        uncolored.remove(u)
        nb_colors = {c_assign[v] for v in adj_list[u] if c_assign[v] != -1}
        avail = [c for c in color_indices if c not in nb_colors]

        if avail:
            if prefer_same_group and group_ids is not None:
                gid = group_ids[u]
                same_seq_avail = [c for c in group_used_colors[gid] if c in avail]
                if same_seq_avail:
                    chosen = same_seq_avail[0]
                else:
                    other_colors = {c for og, cs in group_used_colors.items() if og != gid for c in cs}
                    fresh = [c for c in avail if c not in other_colors]
                    pool = fresh if fresh else avail
                    chosen = pick_max_contrast(
                        pool,
                        nb_colors | other_colors if fresh else nb_colors,
                        palette_colors,
                        c_load,
                    )
            elif prefer_fresh_global:
                fresh = [c for c in avail if c not in used_global]
                pool = fresh if fresh else avail
                chosen = pick_max_contrast(
                    pool,
                    nb_colors | used_global if fresh else nb_colors,
                    palette_colors,
                    c_load,
                )
            else:
                chosen = pick_max_contrast(avail, nb_colors, palette_colors, c_load)
        else:
            chosen = min(
                color_indices,
                key=lambda c: (sum(1 for v in adj_list[u] if c_assign[v] == c), c_load[c]),
            )

        c_assign[u] = chosen
        c_load[chosen] += weights[u]
        used_global.add(chosen)
        if group_ids is not None and chosen not in group_used_colors[group_ids[u]]:
            group_used_colors[group_ids[u]].append(chosen)
        for v in adj_list[u]:
            if v in uncolored:
                sat_sets[v].add(chosen)

    if _count_graph_clashes(adj_list, c_assign) > 0:
        canon = _dsatur_canonical(adj_list)
        if canon and (max(canon) + 1) <= len(color_indices):
            c_assign = [color_indices[c] for c in canon]

    return c_assign


def evaluate_coloring_diagnostics(
    analysis_result,
    chain_hex,
    num_colors,
    strategy="strict_neighbor_entity",
):
    """
    Evaluate whether `chain_hex` satisfies the selected coloring rule across all chains/groups,
    computing clash count, minimum required colors via DSATUR, and exact color deficit.
    """
    valid_chains, adj, chain_gid, groups = analysis_result
    n = len(valid_chains)
    slots = max(1, int(num_colors))
    if n == 0:
        return {
            "n_chains": 0,
            "n_groups": 0,
            "n_used": 0,
            "max_slots": slots,
            "ok": True,
            "status": "ok",
            "n_clashes": 0,
            "clash_sample": "",
            "homology_splits": 0,
            "same_seq_contacts": 0,
            "min_needed": 0,
            "missing_colors": 0,
        }

    adjacent_clashes = []
    hetero_clashes = []
    same_seq_contacts = 0
    for i in range(n):
        cid_i = valid_chains[i][0]
        hx_i = chain_hex.get(cid_i)
        for j in adj[i]:
            if j <= i:
                continue
            cid_j = valid_chains[j][0]
            if chain_gid[i] == chain_gid[j]:
                same_seq_contacts += 1
            if hx_i is not None and hx_i == chain_hex.get(cid_j):
                pair = f"{cid_i}-{cid_j}"
                adjacent_clashes.append(pair)
                if chain_gid[i] != chain_gid[j]:
                    hetero_clashes.append(pair)

    homology_splits = 0
    for members in groups.values():
        g_cols = {chain_hex.get(valid_chains[i][0]) for i in members if valid_chains[i][0] in chain_hex}
        if len(g_cols) > 1:
            homology_splits += 1

    g_ids = sorted(groups.keys())
    g_idx_map = {gid: k for k, gid in enumerate(g_ids)}
    g_adj_list = [set() for _ in g_ids]
    for i in range(n):
        gi = g_idx_map[chain_gid[i]]
        for j in adj[i]:
            gj = g_idx_map[chain_gid[j]]
            if gi != gj:
                g_adj_list[gi].add(gj)
                g_adj_list[gj].add(gi)

    min_colors_chain = max(1, _dsatur_min_colors(adj))
    min_colors_group = max(1, _dsatur_min_colors(g_adj_list))

    if strategy == "entity_graph":
        min_needed = min_colors_group
        clashes = hetero_clashes
        ok = len(clashes) == 0
        status = "ok" if ok else "fail_clash"
        missing = 0 if ok else max(1, min_needed - slots)
    elif strategy == "strict_neighbor_entity":
        min_needed = min_colors_chain
        if len(adjacent_clashes) > 0:
            ok = False
            status = "fail_clash"
            clashes = adjacent_clashes
            missing = max(1, min_needed - slots)
        elif homology_splits > 0 and same_seq_contacts == 0:
            ok = False
            status = "warn_split"
            clashes = []
            min_needed = max(min_colors_group, slots + 1)
            missing = max(1, min_needed - slots)
        elif homology_splits > 0 and same_seq_contacts > 0:
            ok = True
            status = "ok_homomer_split"
            clashes = []
            missing = 0
        else:
            ok = True
            status = "ok"
            clashes = []
            missing = 0
    elif strategy == "entity_shades":
        min_needed = max(1, len(groups))
        clashes = adjacent_clashes
        if len(clashes) > 0:
            ok = False
            status = "fail_clash"
            missing = max(1, min_colors_chain - slots)
        elif slots < len(groups):
            ok = False
            status = "warn_group_reuse"
            missing = max(1, len(groups) - slots)
        else:
            ok = True
            status = "ok"
            missing = 0
    else:  # "graph"
        min_needed = min_colors_chain
        clashes = adjacent_clashes
        ok = len(clashes) == 0
        status = "ok" if ok else "fail_clash"
        missing = 0 if ok else max(1, min_needed - slots)

    n_used = max(1, len(set(chain_hex.values()))) if chain_hex else 0
    if ok:
        missing = 0
        if n_used > 0:
            min_needed = min(min_needed, n_used)
    else:
        min_needed = max(min_needed, slots + 1)
        missing = min_needed - slots

    return {
        "n_chains": n,
        "n_groups": len(groups),
        "n_used": n_used,
        "max_slots": slots,
        "ok": ok,
        "status": status,
        "n_clashes": len(clashes),
        "clash_sample": ", ".join(clashes[:4]) + ("..." if len(clashes) > 4 else ""),
        "homology_splits": homology_splits,
        "same_seq_contacts": same_seq_contacts,
        "min_needed": min_needed,
        "missing_colors": missing,
    }


def format_diagnostics_html(diag, chain_hex, strings, mode="actual"):
    """Format a 4-line dark-card HTML summary with chain count, minimum colors needed, verdict, and allocation."""
    buckets = {}
    for cid, hc in chain_hex.items():
        buckets.setdefault(hc, []).append(cid)
    detail = " | ".join(f"{hc}({','.join(cs)})" for hc, cs in buckets.items())
    if len(detail) > 180:
        detail = detail[:177] + "..."

    prefix = strings[f"stats_{mode}"]
    header = _html.escape(strings["diag_header"].format(
        n_chains=diag["n_chains"],
        n_groups=diag["n_groups"],
        n_used=diag["n_used"],
        max_slots=diag["max_slots"],
    ))

    if diag["missing_colors"] == 0:
        min_line = strings["diag_min_ok"].format(
            min_needed=diag["min_needed"],
            max_slots=diag["max_slots"],
        )
        m_col = "#38BDF8"
    else:
        min_line = strings["diag_min_short"].format(
            min_needed=diag["min_needed"],
            max_slots=diag["max_slots"],
            missing=diag["missing_colors"],
        )
        m_col = "#FCA5A5"

    status = diag.get("status", "ok")
    if status == "ok":
        verdict = strings["diag_ok"].format(min_needed=diag["min_needed"])
        v_col = "#4ADE80"
    elif status == "ok_homomer_split":
        verdict = strings["diag_ok_homomer"].format(
            homo_contacts=diag["same_seq_contacts"],
            splits=diag["homology_splits"],
            min_needed=diag["min_needed"],
        )
        v_col = "#4ADE80"
    elif status == "warn_split":
        verdict = strings["diag_warn_split"].format(
            splits=diag["homology_splits"],
            min_needed=diag["min_needed"],
            missing=diag["missing_colors"],
        )
        v_col = "#FBBF24"
    elif status == "warn_group_reuse":
        verdict = strings["diag_warn_group_reuse"].format(
            n_groups=diag["n_groups"],
            max_slots=diag["max_slots"],
            min_needed=diag["min_needed"],
            missing=diag["missing_colors"],
        )
        v_col = "#FBBF24"
    else:
        verdict = strings["diag_fail_clash"].format(
            n_clashes=diag["n_clashes"],
            sample=diag["clash_sample"],
            min_needed=diag["min_needed"],
            missing=diag["missing_colors"],
        )
        v_col = "#F87171"

    alloc_lbl = _html.escape(strings["diag_alloc_prefix"])
    return (
        "<div style='line-height: 150%; font-size: 10pt;'>"
        f"<b style='color:#F8FAFC;'>{_html.escape(prefix)}</b> · <span style='color:#F8FAFC;'>{header}</span><br>"
        f"<span style='color:{m_col}; font-weight:bold;'>{_html.escape(min_line)}</span><br>"
        f"<span style='color:{v_col}; font-weight:bold;'>{_html.escape(verdict)}</span><br>"
        f"<span style='color:#CBD5E1; font-size:9.5pt;'>{alloc_lbl}: {_html.escape(detail)}</span>"
        "</div>"
    )
