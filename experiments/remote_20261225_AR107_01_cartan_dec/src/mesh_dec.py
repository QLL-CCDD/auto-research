"""Discrete Exterior Calculus (DEC) mixed tri+quad complex and 2D SUPG reference solver."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import Delaunay


def build_polygonal_dec_complex(
    pos: np.ndarray,
    faces: Sequence[Sequence[int]],
    edge_flips: Optional[np.ndarray] = None,
    face_flips: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Build exact oriented d_0 (|E|x|V|) and d_1 (|F|x|E|) for mixed tri+quad 2D meshes.

    Guarantees d_1 @ d_0 == 0 identically for arbitrary triangles and quads (and k-gons).
    All geometric features are strictly SE(2)-invariant (zero raw coordinates).
    """
    pos = np.asarray(pos, dtype=np.float64)
    n_v = pos.shape[0]
    oriented_faces: List[Tuple[int, ...]] = []
    face_areas: List[float] = []
    face_perims: List[float] = []
    face_is_quad: List[float] = []

    edge_to_id: Dict[Tuple[int, int], int] = {}
    edge_pairs: List[Tuple[int, int]] = []

    for f in faces:
        verts = [int(v) for v in f]
        k = len(verts)
        if k < 3:
            continue
        pts = pos[verts]
        # Signed shoelace area; enforce CCW orientation (preserved under SE(2))
        x, y = pts[:, 0], pts[:, 1]
        s_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        if abs(s_area) < 1e-18:
            continue
        if s_area < 0.0:
            verts = list(reversed(verts))
            pts = pos[verts]
            s_area = -s_area
        oriented_faces.append(tuple(verts))
        face_areas.append(s_area)
        diffs = np.roll(pts, -1, axis=0) - pts
        face_perims.append(float(np.sum(np.linalg.norm(diffs, axis=1))))
        face_is_quad.append(1.0 if k == 4 else 0.0)
        for a in range(k):
            u, v = verts[a], verts[(a + 1) % k]
            key = (u, v) if u < v else (v, u)
            if key not in edge_to_id:
                edge_to_id[key] = len(edge_pairs)
                edge_pairs.append(key)

    n_e = len(edge_pairs)
    n_f = len(oriented_faces)
    edge_src = np.array([e[0] for e in edge_pairs], dtype=np.int64)
    edge_dst = np.array([e[1] for e in edge_pairs], dtype=np.int64)

    if edge_flips is not None:
        flips = np.asarray(edge_flips, dtype=np.int8)
        assert flips.shape == (n_e,)
        swap = flips < 0
        src_new = np.where(swap, edge_dst, edge_src)
        dst_new = np.where(swap, edge_src, edge_dst)
        edge_src, edge_dst = src_new, dst_new

    # Build sparse d_0: row e has -1 at edge_src[e], +1 at edge_dst[e]
    e_idx = np.arange(n_e, dtype=np.int64)
    d0 = sp.coo_matrix(
        (
            np.concatenate([-np.ones(n_e), np.ones(n_e)]),
            (np.concatenate([e_idx, e_idx]), np.concatenate([edge_src, edge_dst])),
        ),
        shape=(n_e, n_v),
        dtype=np.float64,
    ).tocsr()

    # Build sparse d_1: for each oriented face f=(v_0..v_{k-1}), match each boundary edge
    d1_rows: List[int] = []
    d1_cols: List[int] = []
    d1_vals: List[float] = []
    edge_face_count = np.zeros(n_e, dtype=np.int32)
    face_v_rows: List[int] = []
    face_v_cols: List[int] = []

    if face_flips is not None:
        f_flips = np.asarray(face_flips, dtype=np.int8)
        assert f_flips.shape == (n_f,)
    else:
        f_flips = np.ones(n_f, dtype=np.int8)

    for f_id, verts in enumerate(oriented_faces):
        k = len(verts)
        f_sign = float(f_flips[f_id])
        for a in range(k):
            u, v = verts[a], verts[(a + 1) % k]
            face_v_rows.append(f_id)
            face_v_cols.append(u)
            key = (u, v) if u < v else (v, u)
            eid = edge_to_id[key]
            edge_face_count[eid] += 1
            sign = 1.0 if (edge_src[eid] == u and edge_dst[eid] == v) else -1.0
            d1_rows.append(f_id)
            d1_cols.append(eid)
            d1_vals.append(f_sign * sign)

    d1 = sp.coo_matrix(
        (np.array(d1_vals, dtype=np.float64), (np.array(d1_rows), np.array(d1_cols))),
        shape=(n_f, n_e),
        dtype=np.float64,
    ).tocsr()

    # Exactness verification: d_1 @ d_0 == 0
    exactness_err = float(np.abs((d1 @ d0).data).max()) if (d1 @ d0).nnz > 0 else 0.0
    if exactness_err > 1e-12:
        raise RuntimeError(f"DEC complex failed d_1 @ d_0 = 0: max_err={exactness_err}")

    # Intrinsic SE(2)-invariant edge & vertex & face geometry
    edge_vec = pos[edge_dst] - pos[edge_src]
    edge_len = np.linalg.norm(edge_vec, axis=1)
    edge_unit = edge_vec / np.maximum(edge_len[:, None], 1e-12)

    deg = np.zeros(n_v, dtype=np.float64)
    np.add.at(deg, edge_src, 1.0)
    np.add.at(deg, edge_dst, 1.0)
    deg = np.maximum(deg, 1.0)

    is_bnd_edge = (edge_face_count == 1).astype(np.float64)
    is_bnd_vert = np.zeros(n_v, dtype=np.float64)
    bnd_e = np.where(edge_face_count == 1)[0]
    is_bnd_vert[edge_src[bnd_e]] = 1.0
    is_bnd_vert[edge_dst[bnd_e]] = 1.0

    # Vertex dual area (1/k of each incident face area)
    f_areas = np.array(face_areas, dtype=np.float64)
    f_perims = np.array(face_perims, dtype=np.float64)
    f_quad = np.array(face_is_quad, dtype=np.float64)
    f_deg = np.array([len(v) for v in oriented_faces], dtype=np.float64)
    vert_area = np.zeros(n_v, dtype=np.float64)
    for f_id, verts in enumerate(oriented_faces):
        share = f_areas[f_id] / len(verts)
        for v in verts:
            vert_area[v] += share

    # Face-to-vertex averaging indices
    fv_f = np.array(face_v_rows, dtype=np.int64)
    fv_v = np.array(face_v_cols, dtype=np.int64)

    return {
        "n_v": n_v,
        "n_e": n_e,
        "n_f": n_f,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_vec": edge_vec,
        "edge_unit": edge_unit,
        "edge_len": edge_len,
        "deg": deg,
        "vert_area": vert_area,
        "face_area": f_areas,
        "face_perim": f_perims,
        "face_is_quad": f_quad,
        "face_deg": f_deg,
        "is_bnd_edge": is_bnd_edge,
        "is_bnd_vert": is_bnd_vert,
        "d0": d0,
        "d1": d1,
        "d1_rows": np.array(d1_rows, dtype=np.int64),
        "d1_cols": np.array(d1_cols, dtype=np.int64),
        "d1_vals": np.array(d1_vals, dtype=np.float64),
        "fv_f": fv_f,
        "fv_v": fv_v,
        "exactness_err": exactness_err,
    }


def compute_harmonic_flux(
    d0: sp.csr_matrix,
    phi_raw: np.ndarray,
    interior_mask: np.ndarray,
) -> np.ndarray:
    """Project raw 1-cochain phi_raw onto exact interior divergence-free subspace.

    Solves (d_0^T d_0)_{int,int} q_int = -(d_0^T phi_raw)_{int}, q_bnd = 0,
    returning phi_harm = phi_raw + d_0 q with ||(d_0^T phi_harm)_int|| ~ 1e-15.
    Strictly SE(d)-invariant and 1-cochain orientation-equivariant.
    """
    phi_raw = np.asarray(phi_raw, dtype=np.float64)
    interior_mask = np.asarray(interior_mask, dtype=bool)
    n_v = d0.shape[1]
    int_idx = np.where(interior_mask)[0]
    if len(int_idx) == 0:
        return phi_raw.copy()
    lap = (d0.T @ d0).tocsc()
    div_raw = d0.T @ phi_raw
    lhs = lap[int_idx, :][:, int_idx]
    rhs = -div_raw[int_idx]
    q = np.zeros(n_v, dtype=np.float64)
    q[int_idx] = spla.spsolve(lhs, rhs)
    phi_harm = phi_raw + d0 @ q
    return phi_harm


def compute_whitney_pinv(
    n_v: int,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_unit: np.ndarray,
) -> np.ndarray:
    """Precompute scale-invariant 2x2 Whitney least-squares inverse per vertex.

    Uses unit edge directions so condition number is O(1) even on 1000:1 boundary-layer quads.
    Returns inv_G of shape (n_v, 2, 2) such that u_hat_i = inv_G[i] @ sum_{e ni i} v_e * e_hat_e.
    """
    g = np.zeros((n_v, 2, 2), dtype=np.float64)
    outer = edge_unit[:, :, None] * edge_unit[:, None, :]  # (E, 2, 2)
    np.add.at(g, edge_src, outer)
    np.add.at(g, edge_dst, outer)
    # Regularize slightly for degenerate corner vertices
    g[:, 0, 0] += 1e-6
    g[:, 1, 1] += 1e-6
    det = g[:, 0, 0] * g[:, 1, 1] - g[:, 0, 1] * g[:, 1, 0]
    inv_g = np.zeros_like(g)
    inv_g[:, 0, 0] = g[:, 1, 1] / det
    inv_g[:, 1, 1] = g[:, 0, 0] / det
    inv_g[:, 0, 1] = -g[:, 0, 1] / det
    inv_g[:, 1, 0] = -g[:, 1, 0] / det
    return inv_g


def generate_unstructured_unit_square(
    n_side: int = 38,
    jitter: float = 0.28,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an unstructured 2D Delaunay triangulation on [0, 1]^2 (~n_side^2 nodes)."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 1.0, n_side)
    ys = np.linspace(0.0, 1.0, n_side)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    h = 1.0 / (n_side - 1)
    interior = (pts[:, 0] > 1e-9) & (pts[:, 0] < 1 - 1e-9) & (pts[:, 1] > 1e-9) & (pts[:, 1] < 1 - 1e-9)
    pts[interior] += rng.uniform(-jitter * h, jitter * h, size=(int(interior.sum()), 2))
    tri = Delaunay(pts)
    return pts, tri.simplices.astype(np.int64)


def solve_2d_supg_advection_diffusion(
    pos: np.ndarray,
    tris: np.ndarray,
    vel_fn,
    rhs_fn,
    bc_fn,
    nu: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Independent P1-SUPG Finite Element reference solver (zero inverse crime).

    Solves -nu * lap(u) + v . grad(u) = f on unstructured triangulation with Dirichlet BC.
    Returns (u_sol, vel_at_nodes).
    """
    n_v = pos.shape[0]
    vel_nodes = vel_fn(pos)
    rhs_nodes = rhs_fn(pos)

    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    b = np.zeros(n_v, dtype=np.float64)

    p0 = pos[tris[:, 0]]
    p1 = pos[tris[:, 1]]
    p2 = pos[tris[:, 2]]
    d10 = p1 - p0
    d20 = p2 - p0
    area = 0.5 * np.abs(d10[:, 0] * d20[:, 1] - d10[:, 1] * d20[:, 0])
    h_k = np.sqrt(2.0 * area)

    # P1 basis gradients on each triangle: grad_phi shape (T, 3, 2)
    # Using signed area for exact orientation
    det_j = d10[:, 0] * d20[:, 1] - d10[:, 1] * d20[:, 0]
    g0 = np.stack([p1[:, 1] - p2[:, 1], p2[:, 0] - p1[:, 0]], axis=1) / det_j[:, None]
    g1 = np.stack([p2[:, 1] - p0[:, 1], p0[:, 0] - p2[:, 0]], axis=1) / det_j[:, None]
    g2 = np.stack([p0[:, 1] - p1[:, 1], p1[:, 0] - p0[:, 0]], axis=1) / det_j[:, None]
    grad_phi = np.stack([g0, g1, g2], axis=1)  # (T, 3, 2)

    # Element centroid velocity & source
    v_el = (vel_nodes[tris[:, 0]] + vel_nodes[tris[:, 1]] + vel_nodes[tris[:, 2]]) / 3.0
    v_norm = np.linalg.norm(v_el, axis=1)
    f_el = (rhs_nodes[tris[:, 0]] + rhs_nodes[tris[:, 1]] + rhs_nodes[tris[:, 2]]) / 3.0

    # Classical Brooks-Hughes SUPG stabilization parameter tau_K
    pe_k = np.maximum(v_norm * h_k / (2.0 * max(nu, 1e-12)), 1e-12)
    xi = np.where(pe_k < 50.0, 1.0 / np.tanh(pe_k) - 1.0 / pe_k, 1.0 - 1.0 / pe_k)
    tau_k = np.where(v_norm > 1e-12, (h_k / (2.0 * np.maximum(v_norm, 1e-12))) * xi, 0.0)

    # v . grad_phi_j: shape (T, 3)
    v_dot_g = np.einsum("td,tjd->tj", v_el, grad_phi)

    # Assemble local 3x3 matrices vectorized
    # Diff: nu * area * (grad_phi_i . grad_phi_j)
    diff_loc = nu * area[:, None, None] * np.einsum("tid,tjd->tij", grad_phi, grad_phi)
    # Galerkin advection: (area / 3) * (v . grad_phi_j)
    adv_loc = (area[:, None, None] / 3.0) * v_dot_g[:, None, :]
    # SUPG stabilization: tau_K * area * (v . grad_phi_i) * (v . grad_phi_j)
    supg_loc = (tau_k * area)[:, None, None] * (v_dot_g[:, :, None] * v_dot_g[:, None, :])
    k_loc = diff_loc + adv_loc + supg_loc  # (T, 3, 3)

    # Local RHS: f_el * area * (1/3 + tau_K * (v . grad_phi_i))
    rhs_loc = (f_el * area)[:, None] * (1.0 / 3.0 + tau_k[:, None] * v_dot_g)

    for a in range(3):
        np.add.at(b, tris[:, a], rhs_loc[:, a])
        for c in range(3):
            rows.append(tris[:, a])
            cols.append(tris[:, c])
            vals.append(k_loc[:, a, c])

    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_v, n_v),
        dtype=np.float64,
    ).tolil()

    # Apply Dirichlet BCs on domain boundary (detected via edge count == 1)
    bnd_mask = (
        (pos[:, 0] <= 1e-8)
        | (pos[:, 0] >= 1.0 - 1e-8)
        | (pos[:, 1] <= 1e-8)
        | (pos[:, 1] >= 1.0 - 1e-8)
    )
    bnd_idx = np.where(bnd_mask)[0]
    bc_vals = bc_fn(pos[bnd_idx])
    for idx, val in zip(bnd_idx, bc_vals):
        A.rows[idx] = [idx]
        A.data[idx] = [1.0]
        b[idx] = val

    u_sol = spla.spsolve(A.tocsc(), b)
    return u_sol, vel_nodes
