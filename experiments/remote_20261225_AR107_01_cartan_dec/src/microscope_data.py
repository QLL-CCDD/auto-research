"""Dataset generation for Stage-0a 2D High-Peclet and Double-Vortex microscopes."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from src.mesh_dec import compute_harmonic_flux, solve_2d_supg_advection_diffusion


def make_pde_sample(
    pos: np.ndarray,
    tris: np.ndarray,
    dec: Dict[str, np.ndarray],
    nu: float,
    rng: np.random.Generator,
    regime: str = "uniform_pe",
    rot_angle: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Generate one independent SUPG-FEM PDE sample with coordinate-free & GraFINS features."""
    s1 = rng.uniform(0.2, 0.8, size=2)
    s2 = rng.uniform(0.2, 0.8, size=2)
    a1 = rng.uniform(-2.0, 2.0)
    a2 = rng.uniform(-2.0, 2.0)
    bc_a = rng.uniform(-1.0, 1.0)
    bc_b = rng.uniform(-1.0, 1.0)
    bc_k = rng.uniform(1.0, 2.0)

    def rhs_fn(p: np.ndarray) -> np.ndarray:
        r1 = np.sum((p - s1) ** 2, axis=1)
        r2 = np.sum((p - s2) ** 2, axis=1)
        return a1 * np.exp(-r1 / 0.015) + a2 * np.exp(-r2 / 0.015)

    def bc_fn(p: np.ndarray) -> np.ndarray:
        return bc_a * np.sin(math.pi * bc_k * p[:, 0]) + bc_b * np.cos(math.pi * bc_k * p[:, 1])

    if regime == "uniform_pe":
        ang = rng.uniform(0.0, 2.0 * math.pi)
        vx, vy = math.cos(ang), math.sin(ang)

        def vel_fn(p: np.ndarray) -> np.ndarray:
            return np.broadcast_to(np.array([vx, vy], dtype=np.float64), p.shape).copy()

    else:
        c1 = rng.uniform(0.6, 1.4) * rng.choice([-1.0, 1.0])
        c2 = rng.uniform(0.6, 1.4) * rng.choice([-1.0, 1.0])
        c3 = rng.uniform(-0.4, 0.4)

        def vel_fn(p: np.ndarray) -> np.ndarray:
            x, y = p[:, 0], p[:, 1]
            u_x = (
                c1 * 2.0 * math.pi * np.sin(math.pi * x) * np.cos(2.0 * math.pi * y)
                + c2 * math.pi * np.sin(2.0 * math.pi * x) * np.cos(math.pi * y)
                + c3 * math.pi * np.sin(math.pi * x) * np.cos(math.pi * y)
            )
            u_y = -(
                c1 * math.pi * np.cos(math.pi * x) * np.sin(2.0 * math.pi * y)
                + c2 * 2.0 * math.pi * np.cos(2.0 * math.pi * x) * np.sin(math.pi * y)
                + c3 * math.pi * np.cos(math.pi * x) * np.sin(math.pi * y)
            )
            vel = np.stack([u_x, u_y], axis=1)
            v_rms = float(np.sqrt(np.mean(np.sum(vel ** 2, axis=1)))) + 1e-8
            return vel / v_rms

    u_sol, vel_nodes = solve_2d_supg_advection_diffusion(pos, tris, vel_fn, rhs_fn, bc_fn, nu)
    rhs_nodes = rhs_fn(pos)
    bnd_mask = dec["is_bnd_vert"] > 0.5
    bc_input = np.where(bnd_mask, u_sol, 0.0)

    if abs(rot_angle) > 1e-12:
        c, s = math.cos(rot_angle), math.sin(rot_angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        pos_use = (pos - 0.5) @ rot.T + 0.5
        vel_use = vel_nodes @ rot.T
    else:
        pos_use = pos
        vel_use = vel_nodes

    es, ed = dec["edge_src"], dec["edge_dst"]
    edge_vec = pos_use[ed] - pos_use[es]
    edge_len = np.linalg.norm(edge_vec, axis=1)
    edge_unit = edge_vec / np.maximum(edge_len[:, None], 1e-12)

    v_mid = 0.5 * (vel_use[es] + vel_use[ed])
    v_scale = float(np.sqrt(np.mean(np.sum(vel_use ** 2, axis=1)))) + 1e-8
    phi_raw = np.einsum("ed,ed->e", v_mid, edge_unit) / v_scale
    phi_harm = compute_harmonic_flux(dec["d0"], phi_raw, ~bnd_mask)

    mean_elen = float(edge_len.mean())
    mean_varea = float(dec["vert_area"].mean())
    mean_farea = float(dec["face_area"].mean())
    mean_fperim = float(dec["face_perim"].mean())

    v_mag_node = np.linalg.norm(vel_use, axis=1) / v_scale
    log_pe = np.full((pos.shape[0], 1), math.log10(max(1.0 / max(nu, 1e-9), 1.0)), dtype=np.float64)
    node_feat = np.concatenate(
        [
            rhs_nodes[:, None],
            bc_input[:, None],
            dec["is_bnd_vert"][:, None],
            v_mag_node[:, None],
            np.log(np.maximum(dec["vert_area"], 1e-12) / mean_varea)[:, None],
            np.log(dec["deg"])[:, None],
            log_pe,
        ],
        axis=1,
    )
    edge_feat = np.stack(
        [
            np.log(np.maximum(edge_len, 1e-12) / mean_elen),
            dec["is_bnd_edge"],
            np.abs(phi_harm),
            phi_harm ** 2,
        ],
        axis=1,
    )
    curl_harm = dec["d1"] @ phi_harm
    # Strictly S1 & S2 invariant face features (abs/sq of curl_harm, zero sign dependence on face flip S2)
    face_feat = np.stack(
        [
            np.log(np.maximum(dec["face_area"], 1e-12) / mean_farea),
            np.log(np.maximum(dec["face_perim"], 1e-12) / mean_fperim),
            dec["face_is_quad"],
            np.abs(curl_harm),
        ],
        axis=1,
    )

    v_mean = vel_use.mean(axis=0)
    if np.linalg.norm(v_mean) > 1e-4:
        d_inflow = v_mean / np.linalg.norm(v_mean)
    else:
        _, _, vt = np.linalg.svd(vel_use, full_matrices=False)
        d_inflow = vt[0]
    d_perp = np.array([-d_inflow[1], d_inflow[0]], dtype=np.float64)
    x_ref = pos_use.mean(axis=0)
    rel_pos = pos_use - x_ref
    anchors = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    if abs(rot_angle) > 1e-12:
        anchors = (anchors - 0.5) @ rot.T + 0.5
    anchor_dists = np.stack([np.linalg.norm(pos_use - a[None, :], axis=1) for a in anchors], axis=1)
    grafins_node_feat = np.concatenate(
        [
            node_feat,
            (rel_pos @ d_inflow)[:, None],
            (rel_pos @ d_perp)[:, None],
            anchor_dists,
        ],
        axis=1,
    )
    grafins_edge_proj = np.stack([edge_unit @ d_inflow, edge_unit @ d_perp], axis=1)

    return {
        "node_feat": node_feat.astype(np.float32),
        "edge_feat": edge_feat.astype(np.float32),
        "face_feat": face_feat.astype(np.float32),
        "phi_harm": phi_harm.astype(np.float32),
        "grafins_node_feat": grafins_node_feat.astype(np.float32),
        "grafins_edge_proj": grafins_edge_proj.astype(np.float32),
        "d_inflow": d_inflow.astype(np.float32),
        "target": u_sol[:, None].astype(np.float32),
    }
