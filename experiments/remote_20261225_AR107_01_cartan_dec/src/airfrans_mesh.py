"""Native-vertex mixed boundary-layer quad + wake triangle DEC complex builder for AirfRANS.

Every vertex is an exact native VTU vertex (zero target interpolation). Preserves exact
airfoil surface polyline + graded native C-grid boundary-layer quads + outer wake triangles,
with exact d_1 @ d_0 == 0 and unit-edge Whitney LSQ Gram condition number O(1).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv
from matplotlib.path import Path as MplPath
from scipy.spatial import Delaunay, cKDTree

from src.mesh_dec import (
    build_polygonal_dec_complex,
    compute_harmonic_flux,
    compute_whitney_pinv,
)


def _trace_native_cgrid_rings(
    pos: np.ndarray,
    quads: np.ndarray,
    surf_loop: np.ndarray,
    ring_steps: Tuple[int, ...] = (0, 1, 3, 7, 14, 24),
) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """Trace native C-grid normal rays outward from ordered airfoil surface loop vertices.

    Returns (ring_vertex_ids [R, M], used_ring_steps, bl_quad_faces_global_ids).
    """
    # Build quad adjacency: vertex -> list of incident quad indices
    n_v = pos.shape[0]
    v_to_q: List[List[int]] = [[] for _ in range(n_v)]
    for qi in range(quads.shape[0]):
        for a in range(4):
            v_to_q[int(quads[qi, a])].append(qi)

    # Also build edge -> opposite vertices in shared quads
    # For a vertex v on ring k with previous ring vertex prev_v (or on surface),
    # find the normal-direction neighbor across incident quads.
    max_step = max(ring_steps)
    m = len(surf_loop)
    surf_set = set(int(v) for v in surf_loop)

    # Precompute vertex -> neighbor set along quad edges
    adj: List[List[int]] = [[] for _ in range(n_v)]
    for qi in range(quads.shape[0]):
        q = quads[qi]
        for a in range(4):
            u, v = int(q[a]), int(q[(a + 1) % 4])
            adj[u].append(v)
            adj[v].append(u)

    # Trace each ray from surf_loop[j] outward through C-grid
    rays = np.full((max_step + 1, m), -1, dtype=np.int64)
    rays[0] = surf_loop
    valid_col = np.ones(m, dtype=bool)

    for j in range(m):
        v0 = int(surf_loop[j])
        # First step: unique quad-edge neighbor of v0 NOT on surf_set
        cands = [nb for nb in set(adj[v0]) if nb not in surf_set]
        if len(cands) == 0:
            valid_col[j] = False
            continue
        # If multiple (e.g. trailing edge corner), pick the one most aligned with outward direction
        if len(cands) == 1:
            v1 = cands[0]
        else:
            # Pick neighbor with smallest positive distance away from airfoil
            d0 = [np.linalg.norm(pos[c] - pos[v0]) for c in cands]
            v1 = cands[int(np.argmin(d0))]
        rays[1, j] = v1
        prev_v, curr_v = v0, v1
        for step in range(2, max_step + 1):
            # Find opposite neighbor across the 2 quads sharing edge (prev_v, curr_v)
            shared_q = [qi for qi in v_to_q[curr_v] if prev_v in quads[qi]]
            side_nbs = set()
            for qi in shared_q:
                q = quads[qi]
                for a in range(4):
                    if int(q[a]) == curr_v:
                        side_nbs.add(int(q[(a + 1) % 4]))
                        side_nbs.add(int(q[(a + 3) % 4]))
            # Next ray vertex is neighbor of curr_v NOT in side_nbs (and != prev_v)
            next_cands = [nb for nb in set(adj[curr_v]) if nb not in side_nbs and nb != prev_v]
            if not next_cands:
                valid_col[j] = False
                break
            if len(next_cands) == 1:
                nxt = next_cands[0]
            else:
                d_prev = pos[curr_v] - pos[prev_v]
                d_prev /= max(float(np.linalg.norm(d_prev)), 1e-12)
                scores = [
                    float(np.dot((pos[c] - pos[curr_v]) / max(float(np.linalg.norm(pos[c] - pos[curr_v])), 1e-12), d_prev))
                    for c in next_cands
                ]
                nxt = next_cands[int(np.argmax(scores))]
            rays[step, j] = nxt
            prev_v, curr_v = curr_v, nxt

    # Filter to valid rays and subsample tangentially to ~220 rays (preserving leading/trailing edge)
    valid_idx = np.where(valid_col)[0]
    if len(valid_idx) < 40:
        raise RuntimeError(f"Too few valid C-grid rays: {len(valid_idx)}")
    rays_valid = rays[:, valid_idx]
    ring_arr = rays_valid[list(ring_steps), :]  # (R, M_valid)

    # Subsample tangentially by stride while keeping closed loop
    target_m = 200
    stride = max(1, ring_arr.shape[1] // target_m)
    keep_cols = np.arange(0, ring_arr.shape[1], stride, dtype=np.int64)
    ring_sub = ring_arr[:, keep_cols]  # (R, M_sub)
    # Remove any duplicate columns where outer ring merges
    n_r, n_c = ring_sub.shape
    bl_quads: List[List[int]] = []
    for r in range(n_r - 1):
        for c in range(n_c):
            cn = (c + 1) % n_c
            v00 = int(ring_sub[r, c])
            v10 = int(ring_sub[r, cn])
            v11 = int(ring_sub[r + 1, cn])
            v01 = int(ring_sub[r + 1, c])
            if len({v00, v10, v11, v01}) == 4:
                bl_quads.append([v00, v10, v11, v01])
            elif len({v00, v10, v11, v01}) == 3:
                uniq = []
                for vv in (v00, v10, v11, v01):
                    if vv not in uniq:
                        uniq.append(vv)
                bl_quads.append(uniq)
    return ring_sub, np.array(ring_steps, dtype=np.int64), bl_quads


def _order_surface_loop(surf_pos: np.ndarray) -> np.ndarray:
    """Order 2D closed airfoil contour vertices via nearest-neighbor chaining from trailing edge."""
    n = surf_pos.shape[0]
    # Start at trailing edge (max x)
    start = int(np.argmax(surf_pos[:, 0]))
    visited = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    curr = start
    tree = cKDTree(surf_pos)
    for k in range(n):
        order[k] = curr
        visited[curr] = True
        if k == n - 1:
            break
        _, idxs = tree.query(surf_pos[curr], k=min(16, n))
        nxt = -1
        for cand in idxs:
            if not visited[int(cand)]:
                nxt = int(cand)
                break
        if nxt < 0:
            rem = np.where(~visited)[0]
            dists = np.linalg.norm(surf_pos[rem] - surf_pos[curr], axis=1)
            nxt = int(rem[int(np.argmin(dists))])
        curr = nxt
    # Ensure CCW ordering
    pts = surf_pos[order]
    s_area = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
    if s_area < 0:
        order = order[::-1].copy()
    return order


def build_airfrans_mixed_dec_sample(
    root: str,
    sim_name: str,
    target_outer_nodes: int = 2400,
    rot_angle: float = 0.0,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Build native-vertex mixed BL-quad + wake-triangle DEC complex for one AirfRANS sim."""
    from airfrans.simulation import Simulation

    sim = Simulation(root=root, name=sim_name)
    g = sim.internal
    pos_all = np.asarray(g.points[:, :2], dtype=np.float64)
    u_all = np.asarray(g.point_data["U"][:, :2], dtype=np.float64)
    p_all = np.asarray(g.point_data["p"], dtype=np.float64)
    nut_all = np.asarray(g.point_data["nut"], dtype=np.float64)
    sdf_all = np.maximum(-np.asarray(g.point_data["implicit_distance"], dtype=np.float64), 0.0)
    quads_all = np.asarray(g.cells, dtype=np.int64).reshape(-1, 5)[:, 1:]

    # Map airfoil surface points to exact native internal vertex indices
    surf_mask = np.asarray(sim.surface, dtype=bool)
    surf_global_ids = np.where(surf_mask)[0]
    order_local = _order_surface_loop(pos_all[surf_global_ids])
    surf_loop_global = surf_global_ids[order_local]

    # Trace exact native C-grid boundary-layer quad rings
    ring_steps = (0, 1, 3, 7, 14, 24)
    ring_sub, _, bl_quads_global = _trace_native_cgrid_rings(
        pos_all, quads_all, surf_loop_global, ring_steps=ring_steps
    )
    bl_vert_set = set(int(v) for v in ring_sub.ravel())
    outer_ring_pos = pos_all[ring_sub[-1]]
    outer_poly = MplPath(outer_ring_pos)

    # Select graded native VTU vertices outside the BL polygon covering full wake [-0.8, 2.5] x [-0.9, 0.9]
    in_box = (
        (pos_all[:, 0] >= -0.8)
        & (pos_all[:, 0] <= 2.5)
        & (pos_all[:, 1] >= -0.9)
        & (pos_all[:, 1] <= 0.9)
    )
    cand_ids = np.where(in_box)[0]
    cand_ids = np.array([v for v in cand_ids if int(v) not in bl_vert_set], dtype=np.int64)
    inside_bl = outer_poly.contains_points(pos_all[cand_ids])
    cand_ids = cand_ids[~inside_bl]

    # Deterministic graded sampling: higher density near BL & wake (x in [0.5, 2.5], |y| < 0.35)
    rng = np.random.default_rng(seed + (abs(hash(sim_name)) % 100000))
    c_pos = pos_all[cand_ids]
    c_sdf = sdf_all[cand_ids]
    in_wake = (c_pos[:, 0] >= 0.5) & (c_pos[:, 0] <= 2.5) & (np.abs(c_pos[:, 1]) <= 0.35)
    weights = 1.0 / (c_sdf + 0.04) + np.where(in_wake, 6.0, 0.0)
    weights /= weights.sum()
    n_pick = min(target_outer_nodes, len(cand_ids))
    picked_outer = rng.choice(cand_ids, size=n_pick, replace=False, p=weights)

    # Outer Delaunay triangulation connecting outer_ring vertices + picked_outer vertices
    outer_ring_ids = np.unique(ring_sub[-1])
    tri_vert_global = np.concatenate([outer_ring_ids, picked_outer])
    tri = Delaunay(pos_all[tri_vert_global])
    tri_faces_global: List[List[int]] = []
    for simp in tri.simplices:
        g_simp = [int(tri_vert_global[simp[0]]), int(tri_vert_global[simp[1]]), int(tri_vert_global[simp[2]])]
        cent = pos_all[g_simp].mean(axis=0)
        # Drop any triangle whose centroid lies inside the BL polygon
        if not outer_poly.contains_point(cent):
            tri_faces_global.append(g_simp)

    # Combine all BL quads + outer wake triangles into compact local indexing
    all_faces_global = bl_quads_global + tri_faces_global
    used_global = np.unique(np.concatenate([np.array(f, dtype=np.int64) for f in all_faces_global]))
    g2l = np.full(pos_all.shape[0], -1, dtype=np.int64)
    g2l[used_global] = np.arange(len(used_global), dtype=np.int64)
    local_faces = [[int(g2l[v]) for v in f] for f in all_faces_global]

    pos = pos_all[used_global].copy()
    u_tgt = u_all[used_global].copy()
    p_tgt = p_all[used_global].copy()
    nut_tgt = nut_all[used_global].copy()
    sdf = sdf_all[used_global].copy()
    is_airfoil = surf_mask[used_global].astype(np.float64)

    # Exact airfoil surface normals on our local vertices (from sim.normals)
    normals_all = np.asarray(sim.normals[:, :2], dtype=np.float64)
    normals = normals_all[used_global].copy()

    # Exact surface loop & ring1 local indices for C_L / C_D evaluation
    surf_local_loop = g2l[ring_sub[0]]
    ring1_local_loop = g2l[ring_sub[1]]

    # Reference C_L / C_D from official Simulation
    (cd_ref, cdp_ref, cdv_ref), (cl_ref, clp_ref, clv_ref) = sim.force_coefficient(reference=True)

    # Freestream vector U_inf
    u_inf_mag = float(sim.inlet_velocity)
    aoa = float(sim.angle_of_attack)
    d_inflow = np.array([math.cos(aoa), math.sin(aoa)], dtype=np.float64)
    u_inf_vec = u_inf_mag * d_inflow

    # Apply optional zero-shot rigid rotation (rotates pos, normals, U_inf, and target U!)
    if abs(rot_angle) > 1e-12:
        c, s = math.cos(rot_angle), math.sin(rot_angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        pos = pos @ rot.T
        normals = normals @ rot.T
        d_inflow = d_inflow @ rot.T
        u_inf_vec = u_inf_vec @ rot.T
        u_tgt = u_tgt @ rot.T

    # Build exact mixed quad+tri DEC complex & harmonic potential-flow flux (airfoil Neumann BC!)
    t_harm0 = time.perf_counter()
    dec = build_polygonal_dec_complex(pos, local_faces)
    es, ed = dec["edge_src"], dec["edge_dst"]
    # Unit-edge directional projection of freestream -> interior+airfoil divergence-free phi_harm
    # Fixing q=0 ONLY on the outer far-field boundary enforces zero normal penetration on airfoil wall!
    phi_raw = dec["edge_unit"] @ d_inflow
    outer_bnd_mask = (dec["is_bnd_vert"] > 0.5) & (is_airfoil < 0.5)
    int_mask = ~outer_bnd_mask
    # Solve (d0^T d0)_{int,int} q_int = -(d0^T phi_raw)_{int} to get BOTH phi_harm AND SE(2)-invariant potential q_harm
    import scipy.sparse.linalg as _spla
    lap = (dec["d0"].T @ dec["d0"]).tocsc()
    div_raw = dec["d0"].T @ phi_raw
    int_idx = np.where(int_mask)[0]
    q_harm = np.zeros(dec["n_v"], dtype=np.float64)
    q_harm[int_idx] = _spla.spsolve(lap[int_idx, :][:, int_idx], -div_raw[int_idx])
    phi_harm = phi_raw + dec["d0"] @ q_harm
    q_harm_norm = q_harm / (float(np.std(q_harm)) + 1e-6)
    phi_harm_ms = (time.perf_counter() - t_harm0) * 1000.0
    w_pinv = compute_whitney_pinv(dec["n_v"], es, ed, dec["edge_unit"])

    # Build deterministic SE(2)-invariant ~180-node coarse DEC complex (Approved Branch #1)
    # Seed coarse centroids with 24 evenly spaced airfoil nodes + 156 farthest-point field nodes (purely metric!)
    af_seed_idx = surf_local_loop[np.linspace(0, len(surf_local_loop) - 1, 24, endpoint=False, dtype=int)]
    c_seeds = list(int(v) for v in af_seed_idx)
    d_min = np.min(np.linalg.norm(pos[:, None, :] - pos[c_seeds][None, :, :], axis=2), axis=1)
    for _ in range(156):
        nxt = int(np.argmax(d_min))
        c_seeds.append(nxt)
        d_new = np.linalg.norm(pos - pos[nxt][None, :], axis=1)
        d_min = np.minimum(d_min, d_new)
    c_seeds_arr = np.array(c_seeds, dtype=np.int64)
    c_pos = pos[c_seeds_arr]
    c_tree = cKDTree(c_pos)
    _, c_cluster_id = c_tree.query(pos, k=1)
    c_cluster_id = c_cluster_id.astype(np.int64)
    c_cluster_cnt = np.maximum(np.bincount(c_cluster_id, minlength=len(c_pos)).astype(np.float64), 1.0)
    # Coarse Delaunay triangulation excluding airfoil interior
    c_af_poly = MplPath(pos[surf_local_loop])
    c_tri = Delaunay(c_pos)
    c_faces = [
        simp.tolist() for simp in c_tri.simplices
        if not c_af_poly.contains_point(c_pos[simp].mean(axis=0))
    ]
    c_dec = build_polygonal_dec_complex(c_pos, c_faces)
    c_is_af = np.zeros(len(c_pos), dtype=np.float64)
    c_is_af[:24] = 1.0
    c_phi_raw = c_dec["edge_unit"] @ d_inflow
    c_outer_bnd = (c_dec["is_bnd_vert"] > 0.5) & (c_is_af < 0.5)
    c_phi_harm = compute_harmonic_flux(c_dec["d0"], c_phi_raw, ~c_outer_bnd)
    c_sdf = sdf[c_seeds_arr]
    c_q_harm = q_harm_norm[c_seeds_arr]
    c_node_feat = np.stack(
        [
            c_sdf,
            np.log1p(c_sdf / 0.05),
            c_is_af,
            c_q_harm,
        ],
        axis=1,
    )
    c_edge_feat = np.stack(
        [
            np.log(np.maximum(c_dec["edge_len"], 1e-12) / float(c_dec["edge_len"].mean())),
            c_dec["is_bnd_edge"],
            np.abs(c_phi_harm),
            c_phi_harm ** 2,
        ],
        axis=1,
    )
    c_curl_harm = c_dec["d1"] @ c_phi_harm
    c_face_feat = np.stack(
        [
            np.log(np.maximum(c_dec["face_area"], 1e-14) / float(c_dec["face_area"].mean())),
            np.log(np.maximum(c_dec["face_perim"], 1e-12) / float(c_dec["face_perim"].mean())),
            c_dec["face_is_quad"],
            np.abs(c_curl_harm),
        ],
        axis=1,
    )

    # Strictly SE(2)-invariant coordinate-free features (ZERO raw x,y!)
    mean_elen = float(dec["edge_len"].mean())
    mean_varea = float(dec["vert_area"].mean())
    mean_farea = float(dec["face_area"].mean())
    mean_fperim = float(dec["face_perim"].mean())

    n_dot_inflow = np.einsum("nd,d->n", normals, d_inflow)
    d_perp = np.array([-d_inflow[1], d_inflow[0]], dtype=np.float64)
    n_dot_perp = np.einsum("nd,d->n", normals, d_perp)
    log_uinf = np.full((dec["n_v"], 1), math.log(max(u_inf_mag, 1.0) / 50.0), dtype=np.float64)
    uinf_norm = np.full((dec["n_v"], 1), u_inf_mag / 100.0, dtype=np.float64)

    node_feat = np.concatenate(
        [
            sdf[:, None],
            np.log1p(sdf / 0.01)[:, None],
            is_airfoil[:, None],
            dec["is_bnd_vert"][:, None],
            n_dot_inflow[:, None],
            n_dot_perp[:, None],
            np.log(np.maximum(dec["vert_area"], 1e-14) / mean_varea)[:, None],
            np.log(dec["deg"])[:, None],
            log_uinf,
            uinf_norm,
            q_harm_norm[:, None],
        ],
        axis=1,
    )
    edge_feat = np.stack(
        [
            np.log(np.maximum(dec["edge_len"], 1e-12) / mean_elen),
            dec["is_bnd_edge"],
            np.abs(phi_harm),
            phi_harm ** 2,
        ],
        axis=1,
    )
    curl_harm = dec["d1"] @ phi_harm
    face_feat = np.stack(
        [
            np.log(np.maximum(dec["face_area"], 1e-14) / mean_farea),
            np.log(np.maximum(dec["face_perim"], 1e-12) / mean_fperim),
            dec["face_is_quad"],
            np.abs(curl_harm),
        ],
        axis=1,
    )

    # GraFINS-style features: single global freestream d_inflow + 8 airfoil boundary anchors
    af_pts = pos[surf_local_loop]
    x_ref = af_pts.mean(axis=0)
    rel_pos = pos - x_ref
    anc_idx = np.linspace(0, len(af_pts) - 1, 8, endpoint=False, dtype=int)
    anchors = af_pts[anc_idx]
    anc_dists = np.stack([np.linalg.norm(pos - a[None, :], axis=1) for a in anchors], axis=1)
    grafins_node_feat = np.concatenate(
        [
            node_feat,
            (rel_pos @ d_inflow)[:, None],
            (rel_pos @ d_perp)[:, None],
            anc_dists,
        ],
        axis=1,
    )
    grafins_edge_proj = np.stack([dec["edge_unit"] @ d_inflow, dec["edge_unit"] @ d_perp], axis=1)

    # Raw coordinate features (for Transolver +RotAug) and 2-line Freestream-Canonicalized features
    coord_node_feat = np.concatenate(
        [
            pos,
            np.broadcast_to(u_inf_vec / 100.0, pos.shape),
            sdf[:, None],
            normals,
            is_airfoil[:, None],
        ],
        axis=1,
    )
    # 2-line Freestream-Canonicalized coords: translate airfoil centroid to 0 & rotate d_inflow -> (1, 0)
    canon_pos = np.stack([rel_pos @ d_inflow, rel_pos @ d_perp], axis=1)
    canon_normals = np.stack([n_dot_inflow, n_dot_perp], axis=1)
    canon_uinf = np.broadcast_to(np.array([u_inf_mag / 100.0, 0.0]), pos.shape)
    canon_coord_node_feat = np.concatenate(
        [
            canon_pos,
            canon_uinf,
            sdf[:, None],
            canon_normals,
            is_airfoil[:, None],
        ],
        axis=1,
    )

    # Wake mask (invariant: downstream of airfoil centroid along d_inflow by 0.5..2.0 chord, |perp| < 0.35)
    wake_mask = ((rel_pos @ d_inflow) >= 0.45) & ((rel_pos @ d_inflow) <= 2.1) & (np.abs(rel_pos @ d_perp) <= 0.35)

    # Normalized physical targets: u/U_inf, p/(0.5*U_inf^2), nut/(U_inf * 1e-3)
    q_dyn = 0.5 * (u_inf_mag ** 2)
    target = np.concatenate(
        [
            u_tgt / u_inf_mag,
            (p_tgt / q_dyn)[:, None],
            (nut_tgt / (u_inf_mag * 1e-3))[:, None],
        ],
        axis=1,
    )

    return {
        "sim_name": sim_name,
        "pos": pos.astype(np.float32),
        "node_feat": node_feat.astype(np.float32),
        "edge_feat": edge_feat.astype(np.float32),
        "face_feat": face_feat.astype(np.float32),
        "edge_src": es.astype(np.int64),
        "edge_dst": ed.astype(np.int64),
        "edge_unit": dec["edge_unit"].astype(np.float32),
        "whitney_pinv": w_pinv.astype(np.float32),
        "phi_harm": phi_harm.astype(np.float32),
        "inv_deg": (1.0 / dec["deg"]).astype(np.float32),
        "d1_rows": dec["d1_rows"].astype(np.int64),
        "d1_cols": dec["d1_cols"].astype(np.int64),
        "d1_vals": dec["d1_vals"].astype(np.float32),
        "fv_f": dec["fv_f"].astype(np.int64),
        "fv_v": dec["fv_v"].astype(np.int64),
        "face_deg": dec["face_deg"].astype(np.float32),
        "grafins_node_feat": grafins_node_feat.astype(np.float32),
        "grafins_edge_proj": grafins_edge_proj.astype(np.float32),
        "coord_node_feat": coord_node_feat.astype(np.float32),
        "canon_coord_node_feat": canon_coord_node_feat.astype(np.float32),
        "d_inflow": d_inflow.astype(np.float32),
        "u_inf_mag": np.float32(1.0),  # targets are already scaled by u_inf_mag!
        "u_inf_raw": np.float32(u_inf_mag),
        "target": target.astype(np.float32),
        "is_airfoil": is_airfoil.astype(np.float32),
        "wake_mask": wake_mask.astype(np.bool_),
        "surf_local_loop": surf_local_loop.astype(np.int64),
        "ring1_local_loop": ring1_local_loop.astype(np.int64),
        "normals": normals.astype(np.float32),
        "ref_cl": np.float32(cl_ref),
        "ref_cd": np.float32(cd_ref),
        "ref_cdp": np.float32(cdp_ref),
        "ref_cdv": np.float32(cdv_ref),
        "exactness_err": np.float32(dec["exactness_err"]),
        "n_quads": np.int64(int(dec["face_is_quad"].sum())),
        "n_tris": np.int64(int(dec["n_f"] - dec["face_is_quad"].sum())),
        "phi_harm_ms": np.float32(phi_harm_ms),
        "c_cluster_id": c_cluster_id,
        "c_cluster_cnt": c_cluster_cnt.astype(np.float32),
        "c_node_feat": c_node_feat.astype(np.float32),
        "c_edge_feat": c_edge_feat.astype(np.float32),
        "c_face_feat": c_face_feat.astype(np.float32),
        "c_edge_src": c_dec["edge_src"].astype(np.int64),
        "c_edge_dst": c_dec["edge_dst"].astype(np.int64),
        "c_phi_harm": c_phi_harm.astype(np.float32),
        "c_inv_deg": (1.0 / c_dec["deg"]).astype(np.float32),
        "c_d1_rows": c_dec["d1_rows"].astype(np.int64),
        "c_d1_cols": c_dec["d1_cols"].astype(np.int64),
        "c_d1_vals": c_dec["d1_vals"].astype(np.float32),
        "c_fv_f": c_dec["fv_f"].astype(np.int64),
        "c_fv_v": c_dec["fv_v"].astype(np.int64),
        "c_face_deg": c_dec["face_deg"].astype(np.float32),
    }


def eval_cl_cd_from_pred(
    sample: Dict[str, np.ndarray],
    pred_norm: np.ndarray,
) -> Tuple[float, float, float]:
    """Compute pressure lift C_L, pressure drag C_{D,p}, and total C_D (with viscous BL shear) on airfoil loop.

    pred_norm has columns [u_x/U_inf, u_y/U_inf, p/(0.5 U_inf^2), nut/(U_inf*1e-3)].
    Uses exact airfoil surface loop + Ring-1 boundary-layer vertices (strictly SO(2)-invariant!).
    """
    loop = sample["surf_local_loop"]
    r1 = sample["ring1_local_loop"]
    pos = sample["pos"].astype(np.float64)
    d_in = sample["d_inflow"].astype(np.float64)
    d_perp = np.array([-d_in[1], d_in[0]], dtype=np.float64)
    u_inf = float(sample["u_inf_raw"])
    nu_lam = 1.56e-5

    p0 = pos[loop]
    p1 = np.roll(p0, -1, axis=0)
    seg = p1 - p0
    seg_len = np.linalg.norm(seg, axis=1)
    # Outward normal for CCW airfoil loop (fluid outside -> inward to airfoil is (-dy, dx), outward is (dy, -dx))
    # Let's determine outward direction strictly from Ring-1 vector (always points into fluid!)
    r1_pos = pos[r1]
    n_cand = np.stack([seg[:, 1], -seg[:, 0]], axis=1) / np.maximum(seg_len[:, None], 1e-12)
    r1_mid = 0.5 * (r1_pos + np.roll(r1_pos, -1, axis=0)) - 0.5 * (p0 + p1)
    # Align n_out to point into the fluid (same half-space as r1_mid)
    sgn = np.where(np.einsum("id,id->i", n_cand, r1_mid) >= 0.0, 1.0, -1.0)
    n_out = n_cand * sgn[:, None]

    # Dimensionless pressure Cp = p / (0.5 U_inf^2) -> force_p / (0.5 rho U_inf^2) = sum(-Cp * n_out * ds)
    cp_node = pred_norm[loop, 2].astype(np.float64)
    cp_mid = 0.5 * (cp_node + np.roll(cp_node, -1))
    cf_p = np.sum((-cp_mid[:, None] * n_out) * seg_len[:, None], axis=0)

    # Viscous wall shear stress using exact Ring-1 boundary-layer velocity (u_surf = 0 no-slip)
    t_hat = seg / np.maximum(seg_len[:, None], 1e-12)
    dn = np.maximum(np.einsum("id,id->i", r1_mid, n_out), 1e-7)
    u_r1 = 0.5 * (pred_norm[r1, :2] + np.roll(pred_norm[r1, :2], -1, axis=0)).astype(np.float64) * u_inf
    u_tan = np.einsum("id,id->i", u_r1, t_hat)
    tau_w = nu_lam * (u_tan / dn)  # kinematic shear stress; / (0.5 * U_inf^2) -> Cf
    cf_v = np.sum(((tau_w / (0.5 * u_inf ** 2))[:, None] * t_hat) * seg_len[:, None], axis=0)

    cl = float(np.dot(cf_p + cf_v, d_perp))
    cdp = float(np.dot(cf_p, d_in))
    cd = float(np.dot(cf_p + cf_v, d_in))
    return cl, cd, cdp
