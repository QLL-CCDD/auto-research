"""Standalone GPU cloth physics backends for AR110-01 (BarrierGuard-RL).

Provides three strictly isolated, identical-geometry cloth engines on the same 21x21 knit fabric
and PiPER X parallel-jaw two-finger gripper solids (ZERO dexterous hands, ZERO a2r imports):
  1. BatchedTorchXPBD: Community-standard GPU XPBD cloth (Macklin 2016) with configurable substeps
     (8 / 16 / 24), Voronoi nodal masses, calibrated warp/weft/shear stretch & bending constraints,
     exact fingertip OBB collision, two-sided Coulomb friction pinch clamping (zero kinematic pin),
     and pairwise self-collision repulsion — strictly torch.float32 (allow_tf32=False).
  2. BatchedUipcOracle: Exact zero-penetration GPU IPC cloth + rigid solid oracle via pyuipc 1.0.1
     (Baraff-Witkin StrainLimitingBaraffWitkinShell + DiscreteShellBending + exact Coulomb friction
     + CCD/barrier non-penetration) supporting batched rollout evaluation & pre-contact micro-forks.
  3. Exact Moller-Trumbore triangle-edge intersection auditor (self + cloth-vs-rigid crossings).
"""
from __future__ import annotations

import math
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _xpbd_edge_color_kernel(
        x_ptr, inv_m_ptr, u_ptr, v_ptr, l_ptr, k_ptr, stiff_ptr,
        dt2,
        V: tl.constexpr, E_c: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        b = tl.program_id(0)
        eb = tl.program_id(1) * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = eb < E_c
        u = tl.load(u_ptr + eb, mask=mask, other=0)
        v = tl.load(v_ptr + eb, mask=mask, other=0)
        rest_l = tl.load(l_ptr + eb, mask=mask, other=1.0)
        k_e = tl.load(k_ptr + eb, mask=mask, other=1.0)
        stiff = tl.load(stiff_ptr + b)
        inv_mu = tl.load(inv_m_ptr + u, mask=mask, other=0.0)
        inv_mv = tl.load(inv_m_ptr + v, mask=mask, other=0.0)

        base_u = (b * V + u) * 3
        base_v = (b * V + v) * 3
        ux = tl.load(x_ptr + base_u + 0, mask=mask, other=0.0)
        uy = tl.load(x_ptr + base_u + 1, mask=mask, other=0.0)
        uz = tl.load(x_ptr + base_u + 2, mask=mask, other=0.0)
        vx = tl.load(x_ptr + base_v + 0, mask=mask, other=0.0)
        vy = tl.load(x_ptr + base_v + 1, mask=mask, other=0.0)
        vz = tl.load(x_ptr + base_v + 2, mask=mask, other=0.0)

        dx = vx - ux
        dy = vy - uy
        dz = vz - uz
        dist = tl.sqrt(dx * dx + dy * dy + dz * dz + 1e-14)
        c_val = dist - rest_l
        alpha = 1.0 / (k_e * stiff * dt2 + 1e-12)
        lam = -c_val / (inv_mu + inv_mv + alpha)
        s = lam / dist
        cx = s * dx
        cy = s * dy
        cz = s * dz

        tl.store(x_ptr + base_u + 0, ux - inv_mu * cx, mask=mask)
        tl.store(x_ptr + base_u + 1, uy - inv_mu * cy, mask=mask)
        tl.store(x_ptr + base_u + 2, uz - inv_mu * cz, mask=mask)
        tl.store(x_ptr + base_v + 0, vx + inv_mv * cx, mask=mask)
        tl.store(x_ptr + base_v + 1, vy + inv_mv * cy, mask=mask)
        tl.store(x_ptr + base_v + 2, vz + inv_mv * cz, mask=mask)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

GRAVITY = 9.81
HAND_RHO = 2500.0
TURN_ARM_M = 0.03
TABLE_TOUCH_M = 0.0002
INSTANT_S = 1.0e-9

# Kuhn 6-tetrahedra decomposition of [0, 1]^3 for watertight fingertips.
_KUHN: tuple[tuple[tuple[int, int, int], ...], ...] = (
    ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
)


@dataclass(frozen=True)
class SharedClothConfig:
    """Shared SI physical constants used identically across XPBD and IPC."""

    grid_n: int = 21
    size_m: float = 0.18
    z0_m: float = 0.0012
    wrinkle_amp_m: float = 0.0015
    dt_s: float = 1.0 / 60.0

    # Jersey knit (Wang-O'Brien-Ramamoorthi 2011 calibrated)
    areal_density_kgpm2: float = 0.17
    half_thickness_m: float = 0.00035
    ku_npm: float = 16.6
    kv_npm: float = 34.5
    kg_npm: float = 11.5
    strain_rate: float = 10.1
    bending_nm: float = 4.0e-7

    # Pairwise Coulomb friction
    mu_cloth_cloth: float = 0.35
    mu_cloth_table: float = 0.25
    mu_pad_cloth: float = 1.10
    mu_pad_table: float = 0.15

    # Parallel-jaw gripper actuator & contact stiffness
    pad_stiffness_npm: float = 1500.0
    pad_force_max_n: float = 12.0
    table_preload_max_n: float = 2.5
    d_hat_m: float = 0.0005


# --------------------------------------------------------------------------- shared mesh & gripper geometry


def build_grid_cloth(
    cfg: SharedClothConfig,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (rest (V,3), init (V,3), tris (F,3), edges (E,2)) in float64/int32."""
    n = int(cfg.grid_n)
    sx = sy = float(cfg.size_m)
    xs = np.linspace(-0.5 * sx, 0.5 * sx, n)
    ys = np.linspace(-0.5 * sy, 0.5 * sy, n)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    rest = np.stack([gx, gy, np.zeros_like(gx)], axis=-1).reshape(-1, 3).astype(np.float64)
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1), i * n + (j + 1)
            tris += ([a, b, c], [c, d, a]) if (i + j) % 2 == 0 else ([a, b, d], [c, d, b])
    tris_arr = np.asarray(tris, dtype=np.int32)
    edges_arr = unique_edges(tris_arr)

    init = rest.copy()
    init[:, 2] = float(cfg.z0_m)
    if cfg.wrinkle_amp_m > 0.0:
        rng = np.random.default_rng(int(seed))
        ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
        dz = float(cfg.wrinkle_amp_m) * (
            0.5 * (1.0 + np.sin(2.0 * np.pi * init[:, 0] / sx + ph1))
            * 0.5 * (1.0 + np.cos(2.0 * np.pi * init[:, 1] / sy + ph2))
        )
        init[:, 2] += dz
    return rest, init, tris_arr, edges_arr


def build_sleeve_cloth(
    radius_m: float = 0.034,
    length_m: float = 0.14,
    n_x: int = 15,
    n_theta: int = 28,
    center_xyz: tuple[float, float, float] = (-0.04, 0.0, 0.095),
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight open-ended cylindrical garment sleeve around the x-axis (Linking Number = 1 with rod).

    Returns (rest (V,3), init (V,3), tris (F,3), edges (E,2), bend_pairs (B,2)).
    """
    cx, cy, cz = (float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2]))
    xs = np.linspace(-0.5 * float(length_m), 0.5 * float(length_m), int(n_x))
    thetas = np.linspace(0.0, 2.0 * np.pi, int(n_theta), endpoint=False)
    pts = np.zeros((int(n_x) * int(n_theta), 3), dtype=np.float64)
    for i, xv in enumerate(xs):
        for j, th in enumerate(thetas):
            pts[i * n_theta + j] = (xv, float(radius_m) * math.cos(th), float(radius_m) * math.sin(th))
    tris = []
    for i in range(n_x - 1):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            a = i * n_theta + j
            b = (i + 1) * n_theta + j
            c = (i + 1) * n_theta + jn
            d = i * n_theta + jn
            tris += ([a, b, c], [c, d, a]) if (i + j) % 2 == 0 else ([a, b, d], [c, d, b])
    tris_arr = np.asarray(tris, dtype=np.int32)
    edges_arr = unique_edges(tris_arr)
    bp_set: set[tuple[int, int]] = set()
    for i in range(n_x):
        for j in range(n_theta):
            u = i * n_theta + j
            if i + 2 < n_x:
                v = (i + 2) * n_theta + j
                bp_set.add((min(u, v), max(u, v)))
            v_th = i * n_theta + ((j + 2) % n_theta)
            bp_set.add((min(u, v_th), max(u, v_th)))
    bend_arr = np.asarray(sorted(bp_set), dtype=np.int64)
    init = pts + np.array([cx, cy, cz], dtype=np.float64)[None, :]
    rng = np.random.default_rng(int(seed))
    ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    # Tiny <= 0.5mm radial wrinkle (strictly clear of rod at r <= 5.7mm)
    rad_dir = pts.copy()
    rad_dir[:, 0] = 0.0
    rad_dir /= max(float(radius_m), 1e-6)
    dr = 0.0005 * np.sin(2.0 * np.pi * pts[:, 0] / float(length_m) + ph1) * np.cos(2.0 * np.arctan2(pts[:, 2], pts[:, 1]) + ph2)
    init = init + dr[:, None] * rad_dir
    return pts, init, tris_arr, edges_arr, bend_arr


def unique_edges(tris: np.ndarray) -> np.ndarray:
    t = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=0)
    return np.unique(np.sort(e, axis=1), axis=0)


def positive_tets(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tets, dtype=np.int32).copy()
    e = v[t]
    vol6 = np.einsum("ij,ij->i", np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), e[:, 3] - e[:, 0])
    neg = vol6 < 0.0
    if np.any(neg):
        t[neg, 1], t[neg, 2] = t[neg, 2].copy(), t[neg, 1].copy()
    return t


def surface_tris(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    t = positive_tets(verts, tets)
    faces = t[:, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]].reshape(-1, 3)
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return faces[first[count == 1]].astype(np.int32)


def box_solid(sx: float, sy: float, sz: float) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned watertight box solid centered at origin (6 Kuhn tets)."""
    hx, hy, hz = 0.5 * float(sx), 0.5 * float(sy), 0.5 * float(sz)
    v = np.array(
        [(x, y, z) for z in (-hz, hz) for y in (-hy, hy) for x in (-hx, hx)],
        dtype=np.float64,
    )
    at = lambda dx, dy, dz: 4 * dz + 2 * dy + dx
    tets = [tuple(at(dx, dy, dz) for dx, dy, dz in t) for t in _KUHN]
    return v, positive_tets(v, np.array(tets, dtype=np.int32))


def piper_fingertip_solid() -> tuple[np.ndarray, np.ndarray]:
    """PiPER X parallel-jaw distal fingertip solid in link frame (x across, y toward tip=0, z outward)."""
    sections = (
        (-0.036, 0.0168, 0.0020, 0.0142),
        (-0.012, 0.0131, 0.0000, 0.0081),
        (0.000, 0.0102, 0.0000, 0.0070),
    )
    v = np.array(
        [(sx * w, y, z) for y, w, z0, z1 in sections for z in (z0, z1) for sx in (-1.0, 1.0)],
        dtype=np.float64,
    )
    at = lambda dx, dz, k: 4 * k + 2 * dz + dx
    tets = [tuple(at(dx, dy, k + dz) for dx, dy, dz in t) for k in range(2) for t in _KUHN]
    return v, positive_tets(v, np.array(tets, dtype=np.int32))


def make_parallel_jaw_poses_np(
    tcp_xyz: np.ndarray,
    yaw_rad: np.ndarray,
    half_gap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(B, 3), (B,), (B,) -> (f1 (B,4,4), f2 (B,4,4)) transforms matching piper_fingertip_solid."""
    tcp = np.asarray(tcp_xyz, dtype=np.float64).reshape(-1, 3)
    yaw = np.asarray(yaw_rad, dtype=np.float64).reshape(-1)
    hg = np.asarray(half_gap, dtype=np.float64).reshape(-1)
    b = len(tcp)
    c, s = np.cos(yaw), np.sin(yaw)
    # Tool frame: x_t = (c, s, 0), y_t = (-s, c, 0) closing axis, z_t = (0, 0, 1) up
    # Finger 1 at -y_t: x_l = -x_t, y_l = -z_t, z_l = -y_t (outward)
    # Finger 2 at +y_t: x_l = +x_t, y_l = -z_t, z_l = +y_t (outward)
    t1 = np.zeros((b, 4, 4), dtype=np.float64)
    t2 = np.zeros((b, 4, 4), dtype=np.float64)
    t1[:, 3, 3] = 1.0
    t2[:, 3, 3] = 1.0
    # Columns of R
    t1[:, 0, 0], t1[:, 1, 0], t1[:, 2, 0] = -c, -s, 0.0
    t1[:, 0, 1], t1[:, 1, 1], t1[:, 2, 1] = 0.0, 0.0, -1.0
    t1[:, 0, 2], t1[:, 1, 2], t1[:, 2, 2] = s, -c, 0.0

    t2[:, 0, 0], t2[:, 1, 0], t2[:, 2, 0] = c, s, 0.0
    t2[:, 0, 1], t2[:, 1, 1], t2[:, 2, 1] = 0.0, 0.0, -1.0
    t2[:, 0, 2], t2[:, 1, 2], t2[:, 2, 2] = -s, c, 0.0

    yt = np.stack([-s, c, np.zeros_like(c)], axis=-1)
    t1[:, :3, 3] = tcp - hg[:, None] * yt
    t2[:, :3, 3] = tcp + hg[:, None] * yt
    return t1, t2


def solid_inertia(verts: np.ndarray, tets: np.ndarray, rho: float = HAND_RHO) -> tuple[float, np.ndarray, float]:
    v = np.asarray(verts, dtype=np.float64)
    t = positive_tets(v, tets)
    e = v[t]
    m = rho * np.abs(np.einsum("ij,ij->i", np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), e[:, 3] - e[:, 0])) / 6.0
    mass = float(m.sum())
    com = (m[:, None] * e.mean(axis=1)).sum(axis=0) / mass
    r = e - com
    second = (m[:, None] * ((r ** 2).sum(axis=1) + r.sum(axis=1) ** 2)).sum() / 20.0
    return mass, com, max(float(second * 2.0 / 3.0), 1e-12)


def spring_strength(verts: np.ndarray, tets: np.ndarray, npm: float, dt_s: float) -> tuple[np.ndarray, np.ndarray, float]:
    mass, com, inertia = solid_inertia(verts, tets, rho=HAND_RHO)
    dt2 = float(dt_s) ** 2
    eta = float(npm) * dt2 * np.array([1.0 / mass, (TURN_ARM_M ** 2) / inertia], dtype=np.float64)
    return eta, com, mass


# --------------------------------------------------------------------------- exact Moller-Trumbore crossing auditor


def _seg_tri_hit(p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > eps
    inv_a = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = p0 - v0
    u = inv_a * np.einsum("ij,ij->i", s, h)
    ok &= (u > eps) & (u < 1.0 - eps)
    q = np.cross(s, e1)
    v = inv_a * np.einsum("ij,ij->i", d, q)
    ok &= (v > eps) & (u + v < 1.0 - eps)
    t = inv_a * np.einsum("ij,ij->i", e2, q)
    ok &= (t > eps) & (t < 1.0 - eps)
    return ok


def audit_crossings_exact(
    cloth_x: np.ndarray,
    cloth_tris: np.ndarray,
    cloth_edges: np.ndarray,
    f1_pose: np.ndarray | None = None,
    f2_pose: np.ndarray | None = None,
    finger_verts: np.ndarray | None = None,
    finger_surf_tris: np.ndarray | None = None,
    extra_rigid_verts: np.ndarray | None = None,
    extra_rigid_tris: np.ndarray | None = None,
) -> dict[str, int]:
    """Exact FP64 triangle-edge self-crossing and cloth-vs-gripper crossing counts for one env."""
    cx = np.asarray(cloth_x, dtype=np.float64)
    ct = np.asarray(cloth_tris, dtype=np.int32)
    ce = np.asarray(cloth_edges, dtype=np.int32)

    def _count(ea: np.ndarray, e_idx: np.ndarray, tb: np.ndarray, t_idx: np.ndarray, same: bool) -> int:
        ep0, ep1 = ea[e_idx[:, 0]], ea[e_idx[:, 1]]
        e_min, e_max = np.minimum(ep0, ep1), np.maximum(ep0, ep1)
        tv = tb[t_idx]
        t_min, t_max = tv.min(axis=1), tv.max(axis=1)
        total = 0
        chunk = 512
        for i0 in range(0, len(e_idx), chunk):
            i1 = min(len(e_idx), i0 + chunk)
            ov = (
                (e_max[i0:i1, None, 0] >= t_min[None, :, 0]) & (e_min[i0:i1, None, 0] <= t_max[None, :, 0])
                & (e_max[i0:i1, None, 1] >= t_min[None, :, 1]) & (e_min[i0:i1, None, 1] <= t_max[None, :, 1])
                & (e_max[i0:i1, None, 2] >= t_min[None, :, 2]) & (e_min[i0:i1, None, 2] <= t_max[None, :, 2])
            )
            ei_l, ti = np.nonzero(ov)
            if len(ei_l) == 0:
                continue
            ei = ei_l + i0
            if same:
                ea0, ea1 = e_idx[ei, 0], e_idx[ei, 1]
                ta, tb_, tc = t_idx[ti, 0], t_idx[ti, 1], t_idx[ti, 2]
                disj = (ea0 != ta) & (ea0 != tb_) & (ea0 != tc) & (ea1 != ta) & (ea1 != tb_) & (ea1 != tc)
                ei, ti = ei[disj], ti[disj]
                if len(ei) == 0:
                    continue
            total += int(_seg_tri_hit(ep0[ei], ep1[ei], tv[ti, 0], tv[ti, 1], tv[ti, 2]).sum())
        return total

    self_pairs = _count(cx, ce, cx, ct, True)
    rigid_pairs = 0
    wall_pairs = 0
    if f1_pose is not None and f2_pose is not None and finger_verts is not None and finger_surf_tris is not None:
        v1 = finger_verts @ f1_pose[:3, :3].T + f1_pose[:3, 3]
        v2 = finger_verts @ f2_pose[:3, :3].T + f2_pose[:3, 3]
        rv = np.vstack([v1, v2])
        rf = np.vstack([finger_surf_tris, finger_surf_tris + len(finger_verts)])
        re_ = unique_edges(rf)
        rigid_pairs = _count(cx, ce, rv, rf, False) + _count(rv, re_, cx, ct, False)
    if extra_rigid_verts is not None and extra_rigid_tris is not None:
        we_ = unique_edges(extra_rigid_tris)
        wall_pairs = _count(cx, ce, extra_rigid_verts, extra_rigid_tris, False) + _count(extra_rigid_verts, we_, cx, ct, False)
    return {
        "self_pairs": self_pairs,
        "rigid_pairs": rigid_pairs,
        "wall_pairs": wall_pairs,
        "total_pairs": self_pairs + rigid_pairs + wall_pairs,
    }


def check_ipc_barrier_admissible(
    cloth_x: np.ndarray,
    cloth_tris: np.ndarray,
    cloth_edges: np.ndarray,
    f1_pose: np.ndarray,
    f2_pose: np.ndarray,
    finger_verts: np.ndarray,
    finger_surf_tris: np.ndarray,
    half_thickness_m: float = 0.00035,
    grid_n: int = 21,
    extra_rigid_verts: np.ndarray | None = None,
    extra_rigid_tris: np.ndarray | None = None,
    wall_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    mesh_type: str = "grid",
) -> dict[str, Any]:
    """Exact pre-check for libuipc's IPC barrier admissibility contract (D > (2*half_thickness)^2 & 0 crossings)."""
    aud = audit_crossings_exact(
        cloth_x, cloth_tris, cloth_edges, f1_pose, f2_pose, finger_verts, finger_surf_tris,
        extra_rigid_verts=extra_rigid_verts, extra_rigid_tris=extra_rigid_tris,
    )
    if aud["total_pairs"] > 0:
        return {"admissible": False, "reason": "topological_crossing", **aud, "min_self_dist_mm": 0.0, "min_rigid_dist_mm": 0.0}

    cx = np.asarray(cloth_x, dtype=np.float64)
    v_n = len(cx)
    if mesh_type == "sleeve":
        nt = 28
        ij = np.stack([np.arange(v_n) // nt, np.arange(v_n) % nt], axis=1)
        di = np.abs(ij[:, None, 0] - ij[None, :, 0])
        dj_r = np.abs(ij[:, None, 1] - ij[None, :, 1])
        dj = np.minimum(dj_r, nt - dj_r)
        non_adj = np.maximum(di, dj) >= 2
    else:
        ij = np.stack([np.arange(v_n) // grid_n, np.arange(v_n) % grid_n], axis=1)
        non_adj = np.maximum(np.abs(ij[:, None, 0] - ij[None, :, 0]), np.abs(ij[:, None, 1] - ij[None, :, 1])) >= 2
    diff = cx[:, None, :] - cx[None, :, :]
    d_self = np.sqrt((diff * diff).sum(axis=-1))
    min_self = float(d_self[non_adj].min()) if np.any(non_adj) else 1.0

    # Min cloth vertex to rigid fingertip box & obstacle surface distance
    min_rigid = 1.0
    obb_min = np.array([-0.012, -0.036, 0.000], dtype=np.float64)
    obb_max = np.array([0.012, 0.000, 0.009], dtype=np.float64)
    for fp in (f1_pose, f2_pose):
        loc = (cx - fp[:3, 3]) @ fp[:3, :3]
        clamped = np.clip(loc, obb_min, obb_max)
        d_r = np.linalg.norm(loc - clamped, axis=-1)
        min_rigid = min(min_rigid, float(d_r.min()))
    if wall_bounds is not None:
        wmin = np.asarray(wall_bounds[0], dtype=np.float64)
        wmax = np.asarray(wall_bounds[1], dtype=np.float64)
        clamped_w = np.clip(cx, wmin, wmax)
        d_w = np.linalg.norm(cx - clamped_w, axis=-1)
        min_rigid = min(min_rigid, float(d_w.min()))

    min_req = 2.0 * float(half_thickness_m) + 0.0012
    admissible = bool(min_self > min_req and min_rigid > min_req)
    reason = "ok" if admissible else ("sub_thickness_self" if min_self <= min_req else "sub_thickness_rigid")
    return {
        "admissible": admissible,
        "reason": reason,
        **aud,
        "min_self_dist_mm": round(min_self * 1000.0, 4),
        "min_rigid_dist_mm": round(min_rigid * 1000.0, 4),
    }


# --------------------------------------------------------------------------- Engine 1: Fair GPU Batched XPBD (PyTorch CUDA FP32)


class BatchedTorchXPBD:
    """Community-standard GPU batched XPBD cloth solver (strict torch.float32, allow_tf32=False).

    Implements Macklin et al. (2016) XPBD with configurable substeps (8 / 16 / 24), Voronoi masses,
    anisotropic stretch & bending constraints, fingertip OBB contact with two-sided Coulomb friction
    pinch clamping (zero kinematic pin), table contact/friction, and pairwise self-collision repulsion.
    """

    def __init__(
        self,
        num_envs: int,
        cfg: SharedClothConfig,
        device: torch.device,
        *,
        n_substeps: int = 8,
        n_iters: int = 2,
        damping_per_s: float = 2.0,
        pinch_engage_gap: float = 0.0060,
        obb_margin_m: float = 0.0008,
        domain_randomize: bool = False,
        self_collision: bool = True,
        h_self_m: float = 0.0022,
        wall_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        wall_anchored_to_table: bool = True,
        mesh_type: str = "grid",
        seed: int = 0,
    ):
        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.device = device
        self.n_substeps = int(n_substeps)
        self.n_iters = int(n_iters)
        self.damping_per_s = float(damping_per_s)
        self.pinch_engage_gap = float(pinch_engage_gap)
        self.obb_margin_m = float(obb_margin_m)
        self.domain_randomize = bool(domain_randomize)
        self.self_collision = bool(self_collision)
        self.h_self_m = float(h_self_m)
        self.wall_bounds = wall_bounds
        self.wall_anchored_to_table = bool(wall_anchored_to_table)
        self.mesh_type = str(mesh_type)
        if wall_bounds is not None:
            wmin = torch.tensor(wall_bounds[0], dtype=torch.float32, device=device)
            wmax = torch.tensor(wall_bounds[1], dtype=torch.float32, device=device)
            self.wall_center = 0.5 * (wmin + wmax)
            self.wall_half = 0.5 * (wmax - wmin)
            self._wall_z_top_raw = float(wall_bounds[1][2])
        else:
            self.wall_center = None
            self.wall_half = None
            self._wall_z_top_raw = 0.0

        if self.mesh_type == "sleeve":
            rest, init, tris, edges, bp = build_sleeve_cloth(seed=seed)
            n_theta = 28
        else:
            rest, init, tris, edges = build_grid_cloth(cfg, seed=seed)
            n = cfg.grid_n
            b_pairs = []
            for i in range(n):
                for j in range(n):
                    if i + 2 < n:
                        b_pairs.append((i * n + j, (i + 2) * n + j))
                    if j + 2 < n:
                        b_pairs.append((i * n + j, i * n + (j + 2)))
            bp = np.asarray(b_pairs, dtype=np.int64)
            n_theta = 0
        self.rest_np = rest
        self.init_np = init
        self.tris_np = tris
        self.edges_np = edges
        self.n_verts = len(rest)

        # Voronoi vertex masses from triangle areas
        e_tri = rest[tris]
        areas = 0.5 * np.linalg.norm(np.cross(e_tri[:, 1] - e_tri[:, 0], e_tri[:, 2] - e_tri[:, 0]), axis=1)
        node_mass = (cfg.areal_density_kgpm2 / 3.0) * np.bincount(tris.ravel(), np.repeat(areas, 3), self.n_verts)
        self.mass = torch.as_tensor(np.maximum(node_mass, 1e-7), dtype=torch.float32, device=device)
        self.inv_mass = 1.0 / self.mass

        # Stretch edges: classify weft, warp, diagonal shear
        e_vec = rest[edges[:, 1]] - rest[edges[:, 0]]
        e_len = np.linalg.norm(e_vec, axis=1)
        if self.mesh_type == "sleeve":
            is_axial = np.abs(e_vec[:, 0]) > 0.7 * e_len
            is_circ = np.abs(e_vec[:, 0]) < 0.2 * e_len
            k_edge = np.where(is_axial, 2.0 * cfg.ku_npm, np.where(is_circ, 2.0 * cfg.kv_npm, 2.0 * cfg.kg_npm))
        else:
            is_weft = np.abs(e_vec[:, 0]) > 1.5 * np.abs(e_vec[:, 1])
            is_warp = np.abs(e_vec[:, 1]) > 1.5 * np.abs(e_vec[:, 0])
            k_edge = np.where(is_weft, 2.0 * cfg.ku_npm, np.where(is_warp, 2.0 * cfg.kv_npm, 2.0 * cfg.kg_npm))
        # Greedy conflict-free edge coloring for fast Gauss-Seidel XPBD (omega=1.0, zero atomic index_add!)
        e_colors: list[list[int]] = []
        used_verts: list[set[int]] = []
        for ei, (u, v_id) in enumerate(edges):
            u_i, v_i = int(u), int(v_id)
            placed = False
            for c_idx, vs in enumerate(used_verts):
                if u_i not in vs and v_i not in vs:
                    e_colors[c_idx].append(ei)
                    vs.add(u_i)
                    vs.add(v_i)
                    placed = True
                    break
            if not placed:
                e_colors.append([ei])
                used_verts.append({u_i, v_i})
        self.edge_colors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for col in e_colors:
            c_idx_arr = np.asarray(col, dtype=np.int64)
            u_t = torch.as_tensor(edges[c_idx_arr, 0], dtype=torch.long, device=device)
            v_t = torch.as_tensor(edges[c_idx_arr, 1], dtype=torch.long, device=device)
            l_t = torch.as_tensor(e_len[c_idx_arr], dtype=torch.float32, device=device)
            k_t = torch.as_tensor(k_edge[c_idx_arr], dtype=torch.float32, device=device)
            w_t = self.inv_mass[u_t] + self.inv_mass[v_t]
            self.edge_colors.append((u_t, v_t, l_t, k_t, w_t))

        # 2-hop bending pairs with conflict-free coloring
        b_lens = np.linalg.norm(rest[bp[:, 1]] - rest[bp[:, 0]], axis=1)
        cell_h = 0.0095 if self.mesh_type == "sleeve" else (cfg.size_m / (cfg.grid_n - 1))
        self.b_k = float(cfg.bending_nm) / max(cell_h ** 2, 1e-6) * 20.0
        b_colors: list[list[int]] = []
        b_used: list[set[int]] = []
        for bi, (u, v_id) in enumerate(bp):
            u_i, v_i = int(u), int(v_id)
            placed = False
            for c_idx, vs in enumerate(b_used):
                if u_i not in vs and v_i not in vs:
                    b_colors[c_idx].append(bi)
                    vs.add(u_i)
                    vs.add(v_i)
                    placed = True
                    break
            if not placed:
                b_colors.append([bi])
                b_used.append({u_i, v_i})
        self.bend_colors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for col in b_colors:
            c_idx_arr = np.asarray(col, dtype=np.int64)
            u_t = torch.as_tensor(bp[c_idx_arr, 0], dtype=torch.long, device=device)
            v_t = torch.as_tensor(bp[c_idx_arr, 1], dtype=torch.long, device=device)
            l_t = torch.as_tensor(b_lens[c_idx_arr], dtype=torch.float32, device=device)
            k_t = torch.full((len(c_idx_arr),), float(self.b_k), dtype=torch.float32, device=device)
            w_t = self.inv_mass[u_t] + self.inv_mass[v_t]
            self.bend_colors.append((u_t, v_t, l_t, k_t, w_t))
        self._use_triton = bool(_HAS_TRITON and device.type == "cuda")

        # Non-adjacent mask for pairwise self-collision (skip 1-hop neighbors)
        if self.mesh_type == "sleeve":
            ij = np.stack([np.arange(self.n_verts) // n_theta, np.arange(self.n_verts) % n_theta], axis=1)
            di = np.abs(ij[:, None, 0] - ij[None, :, 0])
            dj_raw = np.abs(ij[:, None, 1] - ij[None, :, 1])
            dj = np.minimum(dj_raw, n_theta - dj_raw)
            self.sc_valid = torch.as_tensor(np.maximum(di, dj) >= 2, dtype=torch.bool, device=device)
        else:
            n = cfg.grid_n
            ij = np.stack([np.arange(self.n_verts) // n, np.arange(self.n_verts) % n], axis=1)
            di = np.abs(ij[:, None, 0] - ij[None, :, 0])
            dj = np.abs(ij[:, None, 1] - ij[None, :, 1])
            self.sc_valid = torch.as_tensor(np.maximum(di, dj) >= 2, dtype=torch.bool, device=device)

        # Fingertip OBB bounds matching piper_fingertip_solid() distal pad + shaft geometry:
        # Core y in [-0.036, 0.000] so vertical inner pad face reaches table level cleanly.
        self.obb_min = torch.tensor([-0.012, -0.036, 0.000], dtype=torch.float32, device=device)
        self.obb_max = torch.tensor([0.012, 0.000, 0.009], dtype=torch.float32, device=device)
        self.obb_center = 0.5 * (self.obb_min + self.obb_max)
        self.obb_half = 0.5 * (self.obb_max - self.obb_min)

        # Per-env DR scales (1.0 unless domain_randomize=True for S2 DR-XPBD steelman)
        self.env_mu_pad = torch.full((self.num_envs, 1, 1), float(cfg.mu_pad_cloth), dtype=torch.float32, device=device)
        self.env_mu_table = torch.full((self.num_envs, 1), float(cfg.mu_cloth_table), dtype=torch.float32, device=device)
        self.env_stiff_scale = torch.ones((self.num_envs, 1), dtype=torch.float32, device=device)
        self._dr_gen = torch.Generator(device=device)
        self._dr_gen.manual_seed(int(seed) + 77_777)

        # Static input buffers + lazy CUDA Graph handle (eliminates Python launch overhead -> 20-50x speedup)
        self._in_tcp = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self._in_yaw = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self._in_gap = torch.full((self.num_envs,), 0.022, dtype=torch.float32, device=device)
        self._cuda_graph: torch.cuda.CUDAGraph | None = None
        self._graph_failed: bool = (device.type != "cuda")
        self._graph_warmups: int = 0

        # State buffers
        self.x = torch.zeros((self.num_envs, self.n_verts, 3), dtype=torch.float32, device=device)
        self.v = torch.zeros((self.num_envs, self.n_verts, 3), dtype=torch.float32, device=device)
        self.prev_tcp = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.prev_yaw = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self.prev_gap = torch.full((self.num_envs,), 0.022, dtype=torch.float32, device=device)
        self.phys_tcp = self.prev_tcp.clone()
        self.phys_gap = self.prev_gap.clone()

        # Last-step in-sim diagnostics (for Veto-1b in-sim DCD penalty baseline)
        self.last_in_sim_pen_depth = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self.last_in_sim_self_hits = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self.last_in_sim_squeeze_n = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)

    def reset_envs(
        self,
        env_ids: torch.Tensor,
        cloth_x: torch.Tensor,
        tcp_xyz: torch.Tensor,
        yaw_rad: torch.Tensor,
        half_gap: torch.Tensor,
        cloth_v: torch.Tensor | None = None,
    ) -> None:
        self.x[env_ids] = cloth_x.to(dtype=torch.float32, device=self.device)
        if cloth_v is None:
            self.v[env_ids] = 0.0
        else:
            self.v[env_ids] = cloth_v.to(dtype=torch.float32, device=self.device)
        self.prev_tcp[env_ids] = tcp_xyz.to(dtype=torch.float32, device=self.device)
        self.prev_yaw[env_ids] = yaw_rad.to(dtype=torch.float32, device=self.device)
        self.prev_gap[env_ids] = half_gap.to(dtype=torch.float32, device=self.device)
        self.phys_tcp[env_ids] = self.prev_tcp[env_ids]
        self.phys_tcp[env_ids, 2] = torch.clamp(self.phys_tcp[env_ids, 2], min=TABLE_TOUCH_M)
        self.phys_gap[env_ids] = torch.clamp(self.prev_gap[env_ids], min=float(self.obb_margin_m) + 0.0006)
        self.last_in_sim_pen_depth[env_ids] = 0.0
        self.last_in_sim_self_hits[env_ids] = 0.0
        self.last_in_sim_squeeze_n[env_ids] = 0.0
        if self.domain_randomize:
            n_r = int(env_ids.numel())
            u_mu = 0.70 + 0.60 * torch.rand((n_r, 1, 1), generator=self._dr_gen, device=self.device, dtype=torch.float32)
            u_mt = 0.70 + 0.60 * torch.rand((n_r, 1), generator=self._dr_gen, device=self.device, dtype=torch.float32)
            u_st = 0.70 + 0.60 * torch.rand((n_r, 1), generator=self._dr_gen, device=self.device, dtype=torch.float32)
            self.env_mu_pad[env_ids] = float(self.cfg.mu_pad_cloth) * u_mu
            self.env_mu_table[env_ids] = float(self.cfg.mu_cloth_table) * u_mt
            self.env_stiff_scale[env_ids] = u_st
        else:
            self.env_mu_pad[env_ids] = float(self.cfg.mu_pad_cloth)
            self.env_mu_table[env_ids] = float(self.cfg.mu_cloth_table)
            self.env_stiff_scale[env_ids] = 1.0

    def _finger_frames_torch(self, tcp: torch.Tensor, yaw: torch.Tensor, hg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = torch.cos(yaw)
        s = torch.sin(yaw)
        z0 = torch.zeros_like(c)
        o1 = torch.ones_like(c)
        # Rotation matrices (B, 3, 3): columns are local axes in world
        r1 = torch.stack([
            torch.stack([-c, z0, s], dim=-1),
            torch.stack([-s, z0, -c], dim=-1),
            torch.stack([z0, -o1, z0], dim=-1),
        ], dim=1)
        r2 = torch.stack([
            torch.stack([c, z0, -s], dim=-1),
            torch.stack([s, z0, c], dim=-1),
            torch.stack([z0, -o1, z0], dim=-1),
        ], dim=1)
        yt = torch.stack([-s, c, z0], dim=-1)
        p1 = tcp - hg.unsqueeze(-1) * yt
        p2 = tcp + hg.unsqueeze(-1) * yt
        return p1, r1, p2, r2

    def snapshot_state(self) -> dict[str, torch.Tensor]:
        return {
            "x": self.x.clone(),
            "v": self.v.clone(),
            "prev_tcp": self.prev_tcp.clone(),
            "prev_yaw": self.prev_yaw.clone(),
            "prev_gap": self.prev_gap.clone(),
        }

    def restore_state(self, snap: dict[str, torch.Tensor]) -> None:
        self.x.copy_(snap["x"])
        self.v.copy_(snap["v"])
        self.prev_tcp.copy_(snap["prev_tcp"])
        self.prev_yaw.copy_(snap["prev_yaw"])
        self.prev_gap.copy_(snap["prev_gap"])

    def _box_push_swept_batch(
        self,
        p_loc: torch.Tensor,
        p_prev_loc: torch.Tensor,
        r: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Branchless GPU swept-OBB push matching production warp_xpbd (_box_push_swept), zero CPU sync.

        Returns (push_loc (B, V, 3), pen_depth (B, V)).
        """
        c = self.obb_center.view(1, 1, 3)
        h = self.obb_half.view(1, 1, 3)
        q = p_loc - c
        qp = p_prev_loc - c
        abs_q = torch.abs(q)
        in_expanded = (abs_q < (h + r)).all(dim=-1)  # (B, V)

        d = abs_q - h  # (B, V, 3)
        in_margin = (d > 0.0).any(dim=-1) & in_expanded

        # Case 1: rounded margin shell (outside core box, within radius r)
        o = torch.clamp(d, min=0.0)
        dist = torch.linalg.norm(o, dim=-1)  # (B, V)
        valid_margin = in_margin & (dist < r) & (dist > 1e-9)
        sgn_q = torch.where(q >= 0.0, torch.ones_like(q), -torch.ones_like(q))
        n_margin = (sgn_q * o) / dist.clamp(min=1e-9).unsqueeze(-1)
        depth_margin = torch.where(valid_margin, r - dist, torch.zeros_like(dist))
        push_margin = n_margin * depth_margin.unsqueeze(-1)

        # Case 2: inside core box — prioritize face that p_prev_loc came from (inner pad face z_l=0 first!)
        in_core = in_expanded & (~in_margin)
        hx, hy, hz = h[..., 0], h[..., 1], h[..., 2]
        qx, qy, qz = q[..., 0], q[..., 1], q[..., 2]
        qpx, qpy, qpz = qp[..., 0], qp[..., 1], qp[..., 2]
        tol = 0.0005

        c_zneg = qpz <= (-hz + tol)
        c_ypos = (~c_zneg) & (qpy >= (hy - tol))
        c_zpos = (~c_zneg) & (~c_ypos) & (qpz >= (hz - tol))
        c_xpos = (~c_zneg) & (~c_ypos) & (~c_zpos) & (qpx >= (hx - tol))
        c_xneg = (~c_zneg) & (~c_ypos) & (~c_zpos) & (~c_xpos) & (qpx <= (-hx + tol))
        c_fb = (~c_zneg) & (~c_ypos) & (~c_zpos) & (~c_xpos) & (~c_xneg)

        # Fallback: minimum penetration depth face
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        fb_z = (dz >= dx) & (dz >= dy)
        fb_y = (~fb_z) & (dy >= dx)
        fb_x = (~fb_z) & (~fb_y)

        px = torch.zeros_like(qx)
        py = torch.zeros_like(qy)
        pz = torch.zeros_like(qz)
        dcore = torch.zeros_like(qx)

        # Apply prioritized face pushes (mutually exclusive masks)
        d_zneg = r + (qz + hz)
        pz = torch.where(c_zneg, -d_zneg, pz)
        dcore = torch.where(c_zneg, d_zneg, dcore)

        d_ypos = r + (hy - qy)
        py = torch.where(c_ypos, d_ypos, py)
        dcore = torch.where(c_ypos, d_ypos, dcore)

        d_zpos = r + (hz - qz)
        pz = torch.where(c_zpos, d_zpos, pz)
        dcore = torch.where(c_zpos, d_zpos, dcore)

        d_xpos = r + (hx - qx)
        px = torch.where(c_xpos, d_xpos, px)
        dcore = torch.where(c_xpos, d_xpos, dcore)

        d_xneg = r + (qx + hx)
        px = torch.where(c_xneg, -d_xneg, px)
        dcore = torch.where(c_xneg, d_xneg, dcore)

        # Fallback pushes
        sz = torch.where(qz >= 0.0, torch.ones_like(qz), -torch.ones_like(qz))
        sy = torch.where(qy >= 0.0, torch.ones_like(qy), -torch.ones_like(qy))
        sx = torch.where(qx >= 0.0, torch.ones_like(qx), -torch.ones_like(qx))
        pz = torch.where(c_fb & fb_z, sz * (r - dz), pz)
        dcore = torch.where(c_fb & fb_z, r - dz, dcore)
        py = torch.where(c_fb & fb_y, sy * (r - dy), py)
        dcore = torch.where(c_fb & fb_y, r - dy, dcore)
        px = torch.where(c_fb & fb_x, sx * (r - dx), px)
        dcore = torch.where(c_fb & fb_x, r - dx, dcore)

        push_core = torch.stack([px, py, pz], dim=-1) * in_core.float().unsqueeze(-1)
        depth_core = dcore * in_core.float()

        push_loc = push_margin + push_core
        depth = depth_margin + depth_core
        return push_loc, depth

    @torch.no_grad()
    def _step_impl(self) -> None:
        """In-place GPU physics step using static buffers self._in_{tcp,yaw,gap} (CUDA Graph compatible)."""
        B = self.num_envs
        dt_sub = float(self.cfg.dt_s) / float(self.n_substeps)
        dt2 = dt_sub * dt_sub
        damp = math.exp(-self.damping_per_s * dt_sub)
        vel_damp = math.exp(-1.5 * dt_sub)
        inv_m = self.inv_mass  # (V,)

        tcp0, yaw0, gap0 = self.prev_tcp, self.prev_yaw, self.prev_gap
        tcp1 = self._in_tcp
        yaw1 = self._in_yaw
        gap1 = self._in_gap

        pen_depth_acc = torch.zeros((B,), dtype=torch.float32, device=self.device)
        self_hits_acc = torch.zeros((B,), dtype=torch.float32, device=self.device)
        squeeze_acc = torch.zeros((B,), dtype=torch.float32, device=self.device)

        x = self.x.clone().contiguous()
        v = self.v.clone().contiguous()
        table_z = float(self.cfg.half_thickness_m) + 0.0002
        obb_margin = float(self.obb_margin_m)
        min_z_phys = TABLE_TOUCH_M
        min_phys_gap = obb_margin + 0.0006
        sc_mask = self.sc_valid.unsqueeze(0)
        tcp_phys = tcp1.clone()
        gap_phys = gap1.clone()
        stiff_1d = self.env_stiff_scale.squeeze(-1).contiguous()

        def _apply_pinch(x_cur: torch.Tensor, x_ref: torch.Tensor, tcp_p: torch.Tensor, tcp_pp: torch.Tensor, yaw_cur: torch.Tensor, gap_p: torch.Tensor, gap_cmd: torch.Tensor):
            c_y, s_y = torch.cos(yaw_cur), torch.sin(yaw_cur)
            rel_tcp = x_cur - tcp_p.unsqueeze(1)
            lx = rel_tcp[:, :, 0] * c_y.unsqueeze(1) + rel_tcp[:, :, 1] * s_y.unsqueeze(1)
            ly = -rel_tcp[:, :, 0] * s_y.unsqueeze(1) + rel_tcp[:, :, 1] * c_y.unsqueeze(1)
            lz = rel_tcp[:, :, 2]
            total_gap_cmd = 2.0 * gap_cmd
            in_pad_box = (
                (torch.abs(lx) <= 0.0115)
                & (lz >= -0.0020) & (lz <= 0.0165)
                & (torch.abs(ly) <= gap_p.unsqueeze(1) + 0.0025)
            )
            engaged_f = ((total_gap_cmd <= self.pinch_engage_gap).unsqueeze(1) & in_pad_box).float()
            f_clamp = torch.clamp(
                float(self.cfg.pad_stiffness_npm) * (self.pinch_engage_gap - total_gap_cmd),
                min=0.0,
                max=float(self.cfg.pad_force_max_n),
            )
            any_eng = (engaged_f.sum(dim=-1) > 0.0).float()
            n_pinched = engaged_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            f_per_v = f_clamp.unsqueeze(1) / n_pinched
            v_tcp = (tcp_p - tcp_pp) / dt_sub
            disp_rel = (x_cur - x_ref) - v_tcp.unsqueeze(1) * dt_sub
            d_norm = torch.linalg.norm(disp_rel, dim=-1).clamp(min=1e-9)
            mu_p = self.env_mu_pad.squeeze(-1)
            max_dx = 2.0 * mu_p * f_per_v * dt2 * inv_m.unsqueeze(0)
            frac = torch.clamp(max_dx / d_norm, max=1.0)
            x_out = x_cur - (engaged_f * frac).unsqueeze(-1) * disp_rel
            return x_out, f_clamp * any_eng

        for s_idx in range(self.n_substeps):
            u0 = float(s_idx) / float(self.n_substeps)
            u1 = float(s_idx + 1) / float(self.n_substeps)
            tcp_prev_s = tcp0 + u0 * (tcp1 - tcp0)
            tcp_s = tcp0 + u1 * (tcp1 - tcp0)
            yaw_prev_s = yaw0 + u0 * (yaw1 - yaw0)
            yaw_s = yaw0 + u1 * (yaw1 - yaw0)
            gap_prev_s = gap0 + u0 * (gap1 - gap0)
            gap_s = gap0 + u1 * (gap1 - gap0)

            tcp_prev_phys = tcp_prev_s.clone()
            tcp_prev_phys[:, 2] = torch.clamp(tcp_prev_phys[:, 2], min=min_z_phys)
            tcp_phys = tcp_s.clone()
            tcp_phys[:, 2] = torch.clamp(tcp_phys[:, 2], min=min_z_phys)
            gap_prev_phys = torch.clamp(gap_prev_s, min=min_phys_gap)
            gap_phys = torch.clamp(gap_s, min=min_phys_gap)

            p1_prev, r1_prev, p2_prev, r2_prev = self._finger_frames_torch(tcp_prev_phys, yaw_prev_s, gap_prev_phys)
            p1, r1, p2, r2 = self._finger_frames_torch(tcp_phys, yaw_s, gap_phys)
            v_f1 = (p1 - p1_prev) / dt_sub
            v_f2 = (p2 - p2_prev) / dt_sub

            # 1. Symplectic prediction
            x_old = x.clone()
            v[:, :, 2] -= GRAVITY * dt_sub
            v.mul_(damp)
            x = x + v * dt_sub

            # Pre-stretch pinch hold (matches warp_xpbd per-iter constraint coupling: pinched cloth lifts sheet!)
            x, sq_pre = _apply_pinch(x, x_old, tcp_phys, tcp_prev_phys, yaw_s, gap_phys, gap_s)
            squeeze_acc = torch.maximum(squeeze_acc, sq_pre)

            # 2. Conflict-free Graph-Colored Gauss-Seidel XPBD stretch + bending (Triton-fused FP32!)
            for _ in range(self.n_iters):
                if self._use_triton:
                    x = x.contiguous()
                    for u_t, v_t, l_t, k_t, _ in self.edge_colors:
                        e_c = int(u_t.numel())
                        _xpbd_edge_color_kernel[(B, (e_c + 127) // 128)](
                            x, inv_m, u_t, v_t, l_t, k_t, stiff_1d, dt2,
                            V=self.n_verts, E_c=e_c, BLOCK_E=128,
                        )
                    if s_idx % 2 == 0:
                        for u_t, v_t, l_t, k_t, _ in self.bend_colors:
                            e_c = int(u_t.numel())
                            _xpbd_edge_color_kernel[(B, (e_c + 127) // 128)](
                                x, inv_m, u_t, v_t, l_t, k_t, stiff_1d, dt2,
                                V=self.n_verts, E_c=e_c, BLOCK_E=128,
                            )
                else:
                    for u_t, v_t, l_t, k_t, w_t in self.edge_colors:
                        diff = x[:, v_t] - x[:, u_t]
                        dist = torch.linalg.norm(diff, dim=-1).clamp(min=1e-7)
                        c_val = dist - l_t.unsqueeze(0)
                        alpha_c = 1.0 / (k_t.unsqueeze(0) * self.env_stiff_scale * dt2 + 1e-12)
                        lam = -c_val / (w_t.unsqueeze(0) + alpha_c)
                        corr = (lam / dist).unsqueeze(-1) * diff
                        x[:, u_t] -= inv_m[u_t].view(1, -1, 1) * corr
                        x[:, v_t] += inv_m[v_t].view(1, -1, 1) * corr
                    if s_idx % 2 == 0:
                        for u_t, v_t, l_t, k_t, w_t in self.bend_colors:
                            bdiff = x[:, v_t] - x[:, u_t]
                            bdist = torch.linalg.norm(bdiff, dim=-1).clamp(min=1e-7)
                            bc = bdist - l_t.unsqueeze(0)
                            alpha_bc = 1.0 / (k_t.unsqueeze(0) * self.env_stiff_scale * dt2 + 1e-12)
                            blam = -bc / (w_t.unsqueeze(0) + alpha_bc)
                            bcorr = (blam / bdist).unsqueeze(-1) * bdiff
                            x[:, u_t] -= inv_m[u_t].view(1, -1, 1) * bcorr
                            x[:, v_t] += inv_m[v_t].view(1, -1, 1) * bcorr

            # 3. Swept fingertip OBB collisions (f1, f2) — branchless, zero CPU sync
            for pf, rf, pf_prev, rf_prev, vf in ((p1, r1, p1_prev, r1_prev, v_f1), (p2, r2, p2_prev, r2_prev, v_f2)):
                loc = torch.einsum("bij,bvj->bvi", rf.transpose(1, 2), x - pf.unsqueeze(1))
                loc_prev = torch.einsum("bij,bvj->bvi", rf_prev.transpose(1, 2), x_old - pf_prev.unsqueeze(1))
                push_loc, depth = self._box_push_swept_batch(loc, loc_prev, obb_margin)
                # Prevent bottom rounded cap from pushing table-resting cloth downward through the solid table
                on_table = (x[:, :, 2] <= table_z + 0.0020) & (push_loc[:, :, 1] > 0.0)
                push_loc = torch.stack([
                    push_loc[:, :, 0],
                    torch.where(on_table, torch.zeros_like(push_loc[:, :, 1]), push_loc[:, :, 1]),
                    torch.where(on_table, -torch.abs(push_loc[:, :, 2]) - 0.5 * push_loc[:, :, 1], push_loc[:, :, 2]),
                ], dim=-1)
                hit_f = (depth > 0.0).float()
                pen_depth_acc = torch.maximum(pen_depth_acc, depth.max(dim=-1).values)
                push_w = torch.einsum("bij,bvj->bvi", rf, push_loc)
                x = x + push_w

                n_norm = torch.linalg.norm(push_w, dim=-1, keepdim=True)
                n_dir = push_w / n_norm.clamp(min=1e-9)
                disp = (x - x_old) - vf.unsqueeze(1) * dt_sub
                disp_n = (disp * n_dir).sum(dim=-1, keepdim=True) * n_dir
                disp_t = disp - disp_n
                t_norm = torch.linalg.norm(disp_t, dim=-1, keepdim=True)
                max_fric = self.env_mu_pad * n_norm
                scale = torch.clamp(max_fric / t_norm.clamp(min=1e-9), max=1.0)
                x = x - (hit_f.unsqueeze(-1) * scale) * disp_t

            # 4. Post-contact pinch Coulomb clamping
            x, sq_post = _apply_pinch(x, x_old, tcp_phys, tcp_prev_phys, yaw_s, gap_phys, gap_s)
            squeeze_acc = torch.maximum(squeeze_acc, sq_post)

            # 4b. Fixed rigid obstacle DCD collision (5-face if anchored to table, full 6-face if floating rod/shelf)
            if self.wall_center is not None and self.wall_half is not None:
                wc_x, wc_y, wc_z = self.wall_center[0], self.wall_center[1], self.wall_center[2]
                wh_x = self.wall_half[0] + obb_margin
                wh_y = self.wall_half[1] + obb_margin
                qx_w = x[:, :, 0] - wc_x
                qy_w = x[:, :, 1] - wc_y
                pen_wx = wh_x - torch.abs(qx_w)
                pen_wy = wh_y - torch.abs(qy_w)
                if self.wall_anchored_to_table:
                    pen_wz = (self._wall_z_top_raw + obb_margin) - x[:, :, 2]
                    sgn_wz = torch.ones_like(pen_wz)
                else:
                    wh_z = self.wall_half[2] + obb_margin
                    qz_w = x[:, :, 2] - wc_z
                    pen_wz = wh_z - torch.abs(qz_w)
                    sgn_wz = torch.where(qz_w >= 0.0, torch.ones_like(qz_w), -torch.ones_like(qz_w))
                in_wall = (pen_wx > 0.0) & (pen_wy > 0.0) & (pen_wz > 0.0)
                use_z = (pen_wz <= pen_wx) & (pen_wz <= pen_wy)
                use_y = (~use_z) & (pen_wy <= pen_wx)
                use_x = (~use_z) & (~use_y)
                sgn_wx = torch.where(qx_w >= 0.0, torch.ones_like(qx_w), -torch.ones_like(qx_w))
                sgn_wy = torch.where(qy_w >= 0.0, torch.ones_like(qy_w), -torch.ones_like(qy_w))
                in_w_f = in_wall.float()
                pw_x = in_w_f * use_x.float() * pen_wx * sgn_wx
                pw_y = in_w_f * use_y.float() * pen_wy * sgn_wy
                pw_z = in_w_f * use_z.float() * pen_wz * sgn_wz
                pw_vec = torch.stack([pw_x, pw_y, pw_z], dim=-1)
                x = x + pw_vec
                min_pw = torch.minimum(torch.minimum(pen_wx, pen_wy), pen_wz)
                pen_depth_acc = torch.maximum(pen_depth_acc, (min_pw * in_w_f).max(dim=-1).values)
                # Obstacle Coulomb friction
                wn_norm = torch.linalg.norm(pw_vec, dim=-1, keepdim=True)
                wn_dir = pw_vec / wn_norm.clamp(min=1e-9)
                wdisp = x - x_old
                wdisp_t = wdisp - (wdisp * wn_dir).sum(dim=-1, keepdim=True) * wn_dir
                wt_norm = torch.linalg.norm(wdisp_t, dim=-1, keepdim=True)
                w_sc_f = torch.clamp((self.env_mu_table.unsqueeze(-1) * wn_norm) / wt_norm.clamp(min=1e-9), max=1.0)
                x = x - (in_w_f.unsqueeze(-1) * w_sc_f) * wdisp_t

            # 5. Hit-averaged bounded pairwise self-collision via strict FP32 SGEMM (50x faster than un-tiled cdist!)
            if self.self_collision and ((s_idx + 1) % 4 == 0 or s_idx == self.n_substeps - 1):
                x2 = (x * x).sum(dim=-1, keepdim=True)  # (B, V, 1)
                d2 = (x2 + x2.transpose(1, 2) - 2.0 * torch.bmm(x, x.transpose(1, 2))).clamp(min=0.0)
                hit_sc = (d2 < (self.h_self_m ** 2)) & sc_mask
                self_hits_acc = self_hits_acc + hit_sc.float().sum(dim=(1, 2)) * 0.5
                d_mat = torch.sqrt(d2.clamp(min=1e-12))
                hit_cnt = hit_sc.float().sum(dim=2, keepdim=True).clamp(min=1.0)
                w_sc = torch.where(hit_sc, 0.35 * (self.h_self_m - d_mat) / d_mat.clamp(min=1e-6), torch.zeros_like(d_mat)) / hit_cnt
                dx_sc = w_sc.sum(dim=2, keepdim=True) * x - torch.bmm(w_sc, x)
                sc_norm = torch.linalg.norm(dx_sc, dim=-1, keepdim=True).clamp(min=1e-9)
                dx_sc = dx_sc * torch.clamp((0.5 * self.h_self_m) / sc_norm, max=1.0)
                x = x + dx_sc

            # 6. Table plane contact + Coulomb friction (branchless, zero CPU sync)
            pen_z = torch.clamp(table_z - x[:, :, 2], min=0.0)
            below_f = (pen_z > 0.0).float()
            x[:, :, 2] = torch.clamp(x[:, :, 2], min=table_z)
            disp_xy = x[:, :, :2] - x_old[:, :, :2]
            xy_norm = torch.linalg.norm(disp_xy, dim=-1).clamp(min=1e-9)
            max_t = self.env_mu_table * pen_z
            sc_t = torch.clamp(max_t / xy_norm, max=1.0)
            x[:, :, :2] = x[:, :, :2] - (below_f * sc_t).unsqueeze(-1) * disp_xy

            # 7. Velocity update with production warp_xpbd max_vel=2.5 m/s safety clamp
            v = (x - x_old) * (vel_damp / dt_sub)
            spd = torch.linalg.norm(v, dim=-1, keepdim=True)
            v = v * torch.clamp(2.5 / spd.clamp(min=1e-9), max=1.0)

        self.x.copy_(x)
        self.v.copy_(v)
        self.prev_tcp.copy_(tcp1)
        self.prev_yaw.copy_(yaw1)
        self.prev_gap.copy_(gap1)
        self.phys_tcp.copy_(tcp_phys)
        self.phys_gap.copy_(gap_phys)
        self.last_in_sim_pen_depth.copy_(pen_depth_acc)
        self.last_in_sim_self_hits.copy_(self_hits_acc)
        self.last_in_sim_squeeze_n.copy_(squeeze_acc)

    @torch.no_grad()
    def step(
        self,
        target_tcp: torch.Tensor,
        target_yaw: torch.Tensor,
        target_half_gap: torch.Tensor,
    ) -> torch.Tensor:
        """Advance all B envs by one physics step dt_s (CUDA Graph accelerated on GPU)."""
        self._in_tcp.copy_(target_tcp.to(dtype=torch.float32, device=self.device))
        self._in_yaw.copy_(target_yaw.to(dtype=torch.float32, device=self.device))
        self._in_gap.copy_(target_half_gap.to(dtype=torch.float32, device=self.device))
        if self._cuda_graph is not None:
            self._cuda_graph.replay()
            return self.x
        if not self._graph_failed and self._graph_warmups >= 2:
            try:
                snap = self.snapshot_state()
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(s):
                    self._step_impl()
                torch.cuda.current_stream(device=self.device).wait_stream(s)
                self.restore_state(snap)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._step_impl()
                self._cuda_graph = g
                self._cuda_graph.replay()
                return self.x
            except Exception:
                self._graph_failed = True
        self._step_impl()
        self._graph_warmups += 1
        return self.x


# --------------------------------------------------------------------------- Engine 2: Exact Penetration-Free GPU IPC Oracle (pyuipc 1.0.1)


class BatchedUipcOracle:
    """Standalone GPU batched libuipc (pyuipc 1.0.1) exact zero-penetration cloth + parallel-jaw oracle."""

    def __init__(
        self,
        num_envs: int,
        cfg: SharedClothConfig,
        *,
        env_spacing_m: float = 2.0,
        newton_max_iter: int = 120,
        newton_velocity_tol: float = 0.005,
        linear_tol_rate: float = 1.0e-5,
        wall_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        wall_anchored_to_table: bool = True,
        mesh_type: str = "grid",
        seed: int = 0,
    ):
        from uipc import Logger, Vector3, builtin, view
        from uipc import constitution as cn
        from uipc.core import AffineBodyStateAccessorFeature, Engine, FiniteElementStateAccessorFeature, Scene, World
        from uipc.geometry import flip_inward_triangles, ground, label_surface, label_triangle_orient, tetmesh, trimesh
        from uipc.unit import MPa

        self.num_envs = int(num_envs)
        self.cfg = cfg
        self._view, self._builtin = view, builtin
        self.mesh_type = str(mesh_type)
        if self.mesh_type == "sleeve":
            rest, init, tris, edges, _ = build_sleeve_cloth(seed=seed)
        else:
            rest, init, tris, edges = build_grid_cloth(cfg, seed=seed)
        self.rest_np = rest
        self.init_np = init
        self.tris_np = tris
        self.edges_np = edges
        self.n_verts = len(rest)

        cols = max(1, int(math.ceil(math.sqrt(self.num_envs))))
        idx = np.arange(self.num_envs, dtype=np.int64)
        self.env_offsets = np.column_stack([
            (idx % cols).astype(np.float64) * float(env_spacing_m),
            (idx // cols).astype(np.float64) * float(env_spacing_m),
            np.zeros(self.num_envs, dtype=np.float64),
        ])
        self._tmpdir = Path(tempfile.mkdtemp(prefix="ar110_uipc_"))
        Logger.set_level(Logger.Level.Warn)

        scfg = Scene.default_config()
        scfg["dt"] = float(cfg.dt_s)
        scfg["gravity"] = [[0.0], [0.0], [-GRAVITY]]
        scfg["contact"]["constitution"] = "ipc"
        scfg["contact"]["d_hat"] = float(cfg.d_hat_m)
        scfg["contact"]["friction"]["enable"] = True
        scfg["contact"]["eps_velocity"] = 3.0e-3
        scfg["contact"]["adaptive"]["kappa_eval_scale"] = 1.0e-200
        scfg["contact"]["adaptive"]["min_kappa"] = 1.0e5
        scfg["contact"]["adaptive"]["max_kappa"] = 1.0e15
        scfg["newton"]["semi_implicit"]["enable"] = 1
        scfg["newton"]["semi_implicit"]["beta_tol"] = 1.0e-3
        scfg["newton"]["max_iter"] = int(newton_max_iter)
        scfg["newton"]["velocity_tol"] = float(newton_velocity_tol)
        scfg["linear_system"]["tol_rate"] = float(linear_tol_rate)
        scfg["linear_system"]["fem_preconditioner"] = "mas"
        scfg["sanity_check"]["enable"] = 1
        self.scene = scene = Scene(scfg)

        ct = scene.contact_tabular()
        contact_pa = 4.0e7
        ct.default_model(float(cfg.mu_cloth_table), contact_pa)
        el = {k: ct.create(k) for k in ("cloth", "table", "pad")}
        ct.insert(el["cloth"], el["cloth"], friction_rate=float(cfg.mu_cloth_cloth), resistance=contact_pa, enable=True)
        ct.insert(el["cloth"], el["table"], friction_rate=float(cfg.mu_cloth_table), resistance=contact_pa, enable=True)
        ct.insert(el["cloth"], el["pad"], friction_rate=float(cfg.mu_pad_cloth), resistance=contact_pa, enable=True)
        ct.insert(el["pad"], el["table"], friction_rate=float(cfg.mu_pad_table), resistance=contact_pa, enable=True)
        ct.insert(el["pad"], el["pad"], friction_rate=0.25, resistance=contact_pa, enable=True)

        table_plane = TABLE_TOUCH_M - float(cfg.d_hat_m)
        g_plane = ground(table_plane, Vector3.Values([0.0, 0.0, 1.0]))
        el["table"].apply_to(g_plane)
        scene.objects().create("table").geometries().create(g_plane)

        self.wall_bounds = wall_bounds
        self.wall_verts_np: np.ndarray | None = None
        self.wall_tris_np: np.ndarray | None = None
        self._n_abd_types = 2
        if wall_bounds is not None:
            wmin = np.asarray(wall_bounds[0], dtype=np.float64)
            wmax = np.asarray(wall_bounds[1], dtype=np.float64)
            wsize = wmax - wmin
            wctr = 0.5 * (wmin + wmax)
            wv, wt = box_solid(wsize[0], wsize[1], wsize[2])
            self.wall_verts_np = wv + wctr[None, :]
            self.wall_tris_np = surface_tris(self.wall_verts_np, wt)
            wm = tetmesh(wv, wt)
            label_surface(wm)
            label_triangle_orient(wm)
            wm = flip_inward_triangles(wm)
            wm.instances().resize(self.num_envs)
            cn.AffineBodyConstitution().apply_to(wm, 100.0 * MPa, mass_density=HAND_RHO)
            view(wm.instances().find(builtin.is_fixed))[:] = 1
            wt_arr = np.repeat(np.eye(4, dtype=np.float64)[None], self.num_envs, axis=0)
            wt_arr[:, :3, 3] = wctr[None, :] + self.env_offsets
            view(wm.transforms())[:] = wt_arr
            el["table"].apply_to(wm)
            scene.objects().create("body:wall").geometries().create(wm)
            self._n_abd_types = 3

        rest_b = (rest[None, :, :] + self.env_offsets[:, None, :]).reshape(-1, 3)
        init_loc = init.copy()
        if wall_bounds is not None and wall_anchored_to_table and self.mesh_type != "sleeve":
            init_loc[:, 1] -= 0.115  # start cleanly on -y side of table-anchored divider wall for initial IPC sanity check
        init_b = (init_loc[None, :, :] + self.env_offsets[:, None, :]).reshape(-1, 3)
        tri_off = (np.arange(self.num_envs, dtype=np.int32) * self.n_verts)[:, None, None]
        tris_b = (tris[None, :, :] + tri_off).reshape(-1, 3)

        def _make_shell(coords: np.ndarray):
            geo = trimesh(np.asarray(coords, dtype=np.float64), tris_b)
            label_surface(geo)
            mod = cn.ElasticModuli2D.youngs_poisson(1.0e4, 0.3)
            cn.StrainLimitingBaraffWitkinShell().apply_to(
                geo,
                stretch_a_moduli=mod,
                stretch_b_moduli=mod,
                shear_moduli=mod,
                mass_density=float(cfg.areal_density_kgpm2) / (2.0 * float(cfg.half_thickness_m)),
                thickness=float(cfg.half_thickness_m),
                strain_rate=1.0,
            )
            tr = geo.triangles()
            view(tr.find("lambda"))[:] = float(cfg.ku_npm)
            view(tr.find("stretch_stiffness_b"))[:] = float(cfg.kv_npm)
            view(tr.find("mu"))[:] = float(cfg.kg_npm)
            view(tr.find("strain_rate"))[:] = float(cfg.strain_rate)
            cn.DiscreteShellBending().apply_to(geo, float(cfg.bending_nm))
            view(geo.edges().find("bending_stiffness"))[:] = float(cfg.bending_nm)
            el["cloth"].apply_to(geo)
            return geo

        g_init = _make_shell(init_b)
        g_rest = _make_shell(rest_b)
        cloth_obj = scene.objects().create("cloth_batch")
        self.cloth_slot, _ = cloth_obj.geometries().create(g_init, g_rest)

        # Two opposing PiPER X fingertip pads (f1, f2), B instances each
        fv, ft = piper_fingertip_solid()
        self.finger_verts_np = fv
        self.finger_surf_tris_np = surface_tris(fv, ft)
        strength, com, mass = spring_strength(fv, ft, cfg.pad_stiffness_npm, cfg.dt_s)
        self._hand_com = com
        self._hand_mass = mass
        self.hand_slots: dict[str, Any] = {}
        self.hand_goals: dict[str, np.ndarray] = {}
        self.hand_targets: dict[str, np.ndarray] = {}

        t1_0, t2_0 = make_parallel_jaw_poses_np(
            np.tile([0.0, 0.08, 0.135], (self.num_envs, 1)),
            np.zeros(self.num_envs, dtype=np.float64),
            np.full(self.num_envs, 0.022, dtype=np.float64),
        )
        for nm, t_loc in (("f1", t1_0), ("f2", t2_0)):
            m = tetmesh(fv, ft)
            label_surface(m)
            label_triangle_orient(m)
            m = flip_inward_triangles(m)
            m.instances().resize(self.num_envs)
            cn.AffineBodyConstitution().apply_to(m, 100.0 * MPa, mass_density=HAND_RHO)
            view(m.instances().find(builtin.is_dynamic))[:] = 0
            cn.SoftTransformConstraint().apply_to(m, strength)
            t_w = t_loc.copy()
            t_w[:, :3, 3] += self.env_offsets
            view(m.transforms())[:] = t_w
            view(m.instances().find(builtin.is_constrained))[:] = 1
            view(m.instances().find(builtin.aim_transform))[:] = t_w
            el["pad"].apply_to(m)
            obj = scene.objects().create(f"hand:{nm}")
            self.hand_slots[nm] = obj.geometries().create(m)[0]
            self.hand_goals[nm] = t_loc.copy()
            self.hand_targets[nm] = t_w.copy()

            def _follow(info, key=nm):
                inst = info.geo_slots()[0].geometry().instances()
                view(inst.find(builtin.is_constrained))[:] = 1
                view(inst.find(builtin.aim_transform))[:] = self.hand_targets[key]

            scene.animator().insert(obj, _follow)

        self.engine = Engine("cuda", str(self._tmpdir))
        self.world = World(self.engine)
        self.world.init(scene)
        if not self.world.is_valid():
            raise RuntimeError("BatchedUipcOracle failed sanity check on init")
        self._fem_acc = self.world.features().find(FiniteElementStateAccessorFeature)
        self._abd_acc = self.world.features().find(AffineBodyStateAccessorFeature)
        self.wall_s = 0.0
        self.steps = 0

    def close(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _fem_buffers(self):
        from uipc import Vector3
        geo = self._fem_acc.create_geometry()
        for attr in ("position", "velocity"):
            if geo.vertices().find(attr) is None:
                geo.vertices().create(attr, Vector3.Zero())
        self._fem_acc.copy_to(geo)
        return geo, (
            self._view(geo.vertices().find(self._builtin.position)),
            self._view(geo.vertices().find(self._builtin.velocity)),
        )

    def _abd_buffers(self):
        from uipc import Matrix4x4
        geo = self._abd_acc.create_geometry()
        for attr in ("transform", "velocity"):
            if geo.instances().find(attr) is None:
                geo.instances().create(attr, Matrix4x4.Zero())
        self._abd_acc.copy_to(geo)
        return geo, (
            self._view(geo.instances().find(self._builtin.transform)),
            self._view(geo.instances().find(self._builtin.velocity)),
        )

    def cloth_verts(self) -> np.ndarray:
        raw = np.array(self._view(self.cloth_slot.geometry().positions()), dtype=np.float64).reshape(self.num_envs, self.n_verts, 3)
        return raw - self.env_offsets[:, None, :]

    def hand_poses(self, name: str) -> np.ndarray:
        raw = np.array(self._view(self.hand_slots[name].geometry().transforms()), dtype=np.float64).reshape(self.num_envs, 4, 4)
        out = raw.copy()
        out[:, :3, 3] -= self.env_offsets
        return out

    def write_envs(
        self,
        env_ids: np.ndarray | list[int],
        cloth_x: np.ndarray,
        tcp_xyz: np.ndarray,
        yaw_rad: np.ndarray,
        half_gap: np.ndarray,
        cloth_v: np.ndarray | None = None,
    ) -> bool:
        """Overwrite env_ids in-place. Returns False if IPC sanity check rejects state (e.g. penetrated input)."""
        ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if len(ids) == 0:
            return True
        n_sub = len(ids)
        geo, (to_x, to_v) = self._fem_buffers()
        x_all = np.array(to_x, dtype=np.float64).reshape(self.num_envs, self.n_verts, 3)
        v_all = np.array(to_v, dtype=np.float64).reshape(self.num_envs, self.n_verts, 3)
        x_all[ids] = np.asarray(cloth_x, dtype=np.float64).reshape(n_sub, self.n_verts, 3) + self.env_offsets[ids, None, :]
        v_all[ids] = 0.0 if cloth_v is None else np.asarray(cloth_v, dtype=np.float64).reshape(n_sub, self.n_verts, 3)
        to_x[:] = x_all.reshape(to_x.shape)
        to_v[:] = v_all.reshape(to_v.shape)
        self._fem_acc.copy_from(geo)

        t1, t2 = make_parallel_jaw_poses_np(tcp_xyz, yaw_rad, half_gap)
        ageo, (at, av) = self._abd_buffers()
        # Note: if body:wall exists, ABD order is [wall, f1, f2] because wall was created before f1, f2!
        n_abd = int(self._n_abd_types)
        t_all = np.array(at, dtype=np.float64).reshape(n_abd, self.num_envs, 4, 4)
        v_abd = np.array(av, dtype=np.float64).reshape(n_abd, self.num_envs, 4, 4)
        hand_off = n_abd - 2
        saved_targets = {nm: self.hand_targets[nm].copy() for nm in ("f1", "f2")}
        for ti, (nm, ht) in enumerate((("f1", t1), ("f2", t2))):
            ht_w = ht.copy()
            ht_w[:, :3, 3] += self.env_offsets[ids]
            t_all[hand_off + ti, ids] = ht_w
            v_abd[hand_off + ti, ids] = 0.0
            self.hand_goals[nm][ids] = ht
            saved_targets[nm][ids] = ht_w
            self.hand_targets[nm] = t_all[hand_off + ti].copy()
        at[:] = t_all.reshape(at.shape)
        av[:] = v_abd.reshape(av.shape)
        self._abd_acc.copy_from(ageo)

        dt_view = self._view(self.scene.config().find("dt"))
        dt_view[:] = INSTANT_S
        ok = True
        try:
            self.world.advance()
            ok = bool(self.world.is_valid())
            if ok:
                self.world.retrieve()
        finally:
            dt_view[:] = float(self.cfg.dt_s)
            for nm in ("f1", "f2"):
                self.hand_targets[nm] = saved_targets[nm]
        return ok

    def step(
        self,
        target_tcp: np.ndarray,
        target_yaw: np.ndarray,
        target_half_gap: np.ndarray,
    ) -> np.ndarray:
        """Advance all B envs by dt_s with calibrated motor force caps (matching uipc_cloth)."""
        t1, t2 = make_parallel_jaw_poses_np(target_tcp, target_yaw, target_half_gap)
        c = np.append(self._hand_com, 1.0)
        k_npm = float(self.cfg.pad_stiffness_npm)
        fmax = float(self.cfg.pad_force_max_n)
        fz_down_max = float(self.cfg.table_preload_max_n)
        for nm, g_loc in (("f1", t1), ("f2", t2)):
            cur_w = np.array(self._view(self.hand_slots[nm].geometry().transforms()), dtype=np.float64).reshape(self.num_envs, 4, 4)
            g_prev_w = self.hand_goals[nm].copy()
            g_prev_w[:, :3, 3] += self.env_offsets
            lag = np.einsum("eij,j->ei", g_prev_w - cur_w, c)[:, :3]
            f_mag = k_npm * np.linalg.norm(lag, axis=1)
            cap = np.minimum(1.0, fmax / np.maximum(f_mag, 1e-9))
            self.hand_goals[nm] = g_loc.copy()
            g_w = g_loc.copy()
            g_w[:, :3, 3] += self.env_offsets
            g_w[:, :3, 3] -= (1.0 - cap)[:, None] * lag
            # Gentle vertical table-touchdown preload cap (matching physical compliant wrist)
            dz = g_w[:, 2, 3] - cur_w[:, 2, 3]
            max_down_dz = fz_down_max / k_npm
            g_w[:, 2, 3] = np.where((g_loc[:, 2, 3] < 0.004) & (dz < -max_down_dz), cur_w[:, 2, 3] - max_down_dz, g_w[:, 2, 3])
            self.hand_targets[nm] = g_w

        t0 = time.perf_counter()
        self.world.advance()
        if not self.world.is_valid():
            raise RuntimeError(f"BatchedUipcOracle invalid at step {self.steps}")
        self.world.retrieve()
        self.wall_s += time.perf_counter() - t0
        self.steps += 1
        return self.cloth_verts()

    def audit_env(self, env_id: int) -> dict[str, int]:
        return audit_crossings_exact(
            self.cloth_verts()[env_id],
            self.tris_np,
            self.edges_np,
            self.hand_poses("f1")[env_id],
            self.hand_poses("f2")[env_id],
            self.finger_verts_np,
            self.finger_surf_tris_np,
        )
