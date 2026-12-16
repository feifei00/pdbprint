"""Host-agnostic sequence homology grouping & spatial contact graph coloring."""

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
        g_adj = {g: set() for g in g_ids}
        for i in range(n):
            gi = chain_gid[i]
            for j in adj[i]:
                gj = chain_gid[j]
                if gi != gj:
                    g_adj[gi].add(gj)
                    g_adj[gj].add(gi)
        g_order = sorted(
            g_ids,
            key=lambda g: (len(g_adj[g]), len(groups[g]) * valid_chains[groups[g][0]][1]),
            reverse=True,
        )
        g_color = {}
        g_load = [0] * num_colors
        used_global = set()
        for g in g_order:
            adj_used = {g_color[nb] for nb in g_adj[g] if nb in g_color}
            fresh = [c for c in color_indices if c not in used_global]
            avail = fresh if fresh else [c for c in color_indices if c not in adj_used]
            chosen = (
                pick_max_contrast(
                    avail,
                    adj_used | used_global if fresh else adj_used,
                    palette_colors,
                    g_load,
                )
                if avail
                else min(
                    color_indices,
                    key=lambda c: (sum(1 for nb in g_adj[g] if g_color.get(nb) == c), g_load[c]),
                )
            )
            g_color[g] = chosen
            used_global.add(chosen)
            g_load[chosen] += sum(valid_chains[i][1] for i in groups[g])
        for i, (cid, _) in enumerate(valid_chains):
            chain_hex[cid] = palette_colors[g_color[chain_gid[i]]]

    elif strategy == "strict_neighbor_entity":
        group_deg = {g: max(len(adj[i]) for i in ms) for g, ms in groups.items()}
        order = sorted(
            range(n),
            key=lambda idx: (group_deg[chain_gid[idx]], -chain_gid[idx], len(adj[idx])),
            reverse=True,
        )
        c_assign = [-1] * n
        c_load = [0] * num_colors
        group_used_colors = defaultdict(list)

        for u in order:
            nb_colors = {c_assign[v] for v in adj[u] if c_assign[v] != -1}
            avail = [c for c in color_indices if c not in nb_colors]
            gid = chain_gid[u]
            if avail:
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
            else:
                chosen = min(
                    color_indices,
                    key=lambda c: (sum(1 for v in adj[u] if c_assign[v] == c), c_load[c]),
                )
            c_assign[u] = chosen
            c_load[chosen] += valid_chains[u][1]
            if chosen not in group_used_colors[gid]:
                group_used_colors[gid].append(chosen)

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
        order = sorted(range(n), key=lambda idx: (len(adj[idx]), valid_chains[idx][1]), reverse=True)
        c_assign = [-1] * n
        c_load = [0] * num_colors
        for u in order:
            nb_colors = {c_assign[v] for v in adj[u] if c_assign[v] != -1}
            avail = [c for c in color_indices if c not in nb_colors]
            chosen = (
                pick_max_contrast(avail, nb_colors, palette_colors, c_load)
                if avail
                else min(
                    color_indices,
                    key=lambda c: (sum(1 for v in adj[u] if c_assign[v] == c), c_load[c]),
                )
            )
            c_assign[u] = chosen
            c_load[chosen] += valid_chains[u][1]
        for i, (cid, _) in enumerate(valid_chains):
            chain_hex[cid] = palette_colors[c_assign[i]]

    return chain_hex, (valid_chains, groups)
