"""Stage-0a Part 1: 5 Zero-Tolerance Algebraic Invariant Assertions for Cartan-DEC.

Tests BOTH pure triangular meshes AND mixed triangle+quad meshes (like AirfRANS boundary layers)
in strict torch.float32 (allow_tf32=False). Writes results/stage0a_algebraic_assertions.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.mesh_dec import (
    build_polygonal_dec_complex,
    compute_harmonic_flux,
    compute_whitney_pinv,
)
from src.operators import (
    CochainPDESolver,
    apply_d1,
    apply_hodge_diffusion,
    apply_skew_advection,
    enforce_strict_fp32,
)


def make_mixed_tri_quad_mesh(nx: int = 12, ny: int = 10, seed: int = 42) -> Tuple[np.ndarray, List[List[int]]]:
    """Create a mixed quad (boundary-layer bottom strip) + triangle (outer region) mesh."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 1.0, nx)
    # Graded y spacing to mimic anisotropic boundary-layer quads
    ys = np.concatenate([np.geomspace(1e-3, 0.15, ny // 2) - 1e-3, np.linspace(0.25, 1.0, ny - ny // 2)])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pos = np.stack([gx.ravel(), gy.ravel()], axis=1)
    # Slight interior jitter outside first boundary layer
    for i in range(1, nx - 1):
        for j in range(2, ny - 1):
            idx = i * ny + j
            pos[idx] += rng.uniform(-0.005, 0.005, size=2)
    faces: List[List[int]] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00 = i * ny + j
            v10 = (i + 1) * ny + j
            v11 = (i + 1) * ny + (j + 1)
            v01 = i * ny + (j + 1)
            if j < ny // 2:
                # Keep exact quad in boundary layer
                faces.append([v00, v10, v11, v01])
            else:
                # Split into 2 triangles in outer field
                faces.append([v00, v10, v11])
                faces.append([v00, v11, v01])
    return pos, faces


def build_torch_batch(
    pos: np.ndarray,
    faces: List[List[int]],
    vel_field: np.ndarray,
    node_scalars: np.ndarray,
    device: torch.device,
    edge_flips: np.ndarray | None = None,
    face_flips: np.ndarray | None = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, np.ndarray]]:
    dec = build_polygonal_dec_complex(pos, faces, edge_flips=edge_flips, face_flips=face_flips)
    es, ed = dec["edge_src"], dec["edge_dst"]
    v_mid = 0.5 * (vel_field[es] + vel_field[ed])
    v_mag = np.maximum(np.linalg.norm(vel_field, axis=1).mean(), 1e-8)
    phi_raw = np.einsum("ed,ed->e", v_mid, dec["edge_unit"]) / v_mag
    int_mask = dec["is_bnd_vert"] < 0.5
    phi_harm = compute_harmonic_flux(dec["d0"], phi_raw, int_mask)

    mean_elen = float(dec["edge_len"].mean())
    mean_farea = float(dec["face_area"].mean())
    mean_fperim = float(dec["face_perim"].mean())

    node_feat = np.concatenate(
        [
            node_scalars,
            np.log(np.maximum(dec["vert_area"], 1e-12) / float(dec["vert_area"].mean()))[:, None],
            np.log(dec["deg"])[:, None],
            dec["is_bnd_vert"][:, None],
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
    # Strictly S1 & S2 invariant face features
    face_feat = np.stack(
        [
            np.log(np.maximum(dec["face_area"], 1e-12) / mean_farea),
            np.log(np.maximum(dec["face_perim"], 1e-12) / mean_fperim),
            dec["face_is_quad"],
            np.abs(curl_harm),
        ],
        axis=1,
    )
    w_pinv = compute_whitney_pinv(dec["n_v"], es, ed, dec["edge_unit"])

    batch = {
        "node_feat": torch.tensor(node_feat, dtype=torch.float32, device=device),
        "edge_feat": torch.tensor(edge_feat, dtype=torch.float32, device=device),
        "face_feat": torch.tensor(face_feat, dtype=torch.float32, device=device),
        "edge_src": torch.tensor(es, dtype=torch.long, device=device),
        "edge_dst": torch.tensor(ed, dtype=torch.long, device=device),
        "edge_unit": torch.tensor(dec["edge_unit"], dtype=torch.float32, device=device),
        "whitney_pinv": torch.tensor(w_pinv, dtype=torch.float32, device=device),
        "phi_harm": torch.tensor(phi_harm, dtype=torch.float32, device=device),
        "inv_deg": torch.tensor(1.0 / dec["deg"], dtype=torch.float32, device=device),
        "d1_rows": torch.tensor(dec["d1_rows"], dtype=torch.long, device=device),
        "d1_cols": torch.tensor(dec["d1_cols"], dtype=torch.long, device=device),
        "d1_vals": torch.tensor(dec["d1_vals"], dtype=torch.float32, device=device),
        "fv_f": torch.tensor(dec["fv_f"], dtype=torch.long, device=device),
        "fv_v": torch.tensor(dec["fv_v"], dtype=torch.long, device=device),
        "face_deg": torch.tensor(dec["face_deg"], dtype=torch.float32, device=device),
        "u_inf_mag": torch.tensor(float(v_mag), dtype=torch.float32, device=device),
    }
    return batch, dec


def run_all_assertions() -> Dict[str, object]:
    enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    pos, faces = make_mixed_tri_quad_mesh(nx=12, ny=10, seed=42)
    n_v = pos.shape[0]
    vel_field = np.stack([1.0 + 0.3 * np.sin(math.pi * pos[:, 1]), 0.2 * np.cos(math.pi * pos[:, 0])], axis=1)
    node_scalars = rng.standard_normal((n_v, 2))

    batch, dec = build_torch_batch(pos, faces, vel_field, node_scalars, device)

    model = CochainPDESolver(
        node_in_dim=batch["node_feat"].shape[1],
        edge_feat_dim=batch["edge_feat"].shape[1],
        face_feat_dim=batch["face_feat"].shape[1],
        hidden_dim=48,
        n_layers=3,
        out_scalar_dim=2,
        predict_velocity=True,
        mode="cartan_dec",
    ).to(device)
    model.eval()

    with torch.no_grad():
        out_orig, aux = model(batch, return_aux=True)
        h1, phi, alpha = aux["h1"], aux["phi"], aux["alpha"]
        es, ed = batch["edge_src"], batch["edge_dst"]

        # Check discrete interior divergence-freedom of learned phi
        div_phi = torch.zeros(n_v, dtype=torch.float32, device=device)
        div_phi.index_add_(0, ed, phi)
        div_phi.index_add_(0, es, -phi)
        int_mask_t = torch.tensor(dec["is_bnd_vert"] < 0.5, device=device)
        div_int_max = float(div_phi[int_mask_t].abs().max().item())

        # Assertion 1: Exact skew-symmetry <u, A_skew(phi) u> == 0 (< 1e-6)
        u_rand = torch.randn(n_v, 16, dtype=torch.float32, device=device)
        au = apply_skew_advection(u_rand, es, ed, phi)
        inner_skew = (u_rand * au).sum(dim=0).abs()
        denom_skew = u_rand.norm(dim=0) * au.norm(dim=0) + 1e-12
        skew_residual = float((inner_skew / denom_skew).max().item())

        # Assertion 2: Global accretivity (both scalar & multi-channel W_spd) Re<u, M_theta u W_spd> >= -1e-6 * ||u||^2
        m_diff = apply_hodge_diffusion(u_rand, es, ed, h1)
        m_upw = apply_hodge_diffusion(u_rand, es, ed, 0.5 * alpha * phi.abs())
        m_skew = -0.5 * apply_skew_advection(u_rand, es, ed, phi)
        m_u = m_diff + m_upw + m_skew
        rayleigh = (u_rand * m_u).sum(dim=0) / (u_rand.pow(2).sum(dim=0) + 1e-12)
        min_rayleigh = float(rayleigh.min().item())

        # Multi-channel D_theta-weighted accretivity with layer W_spd
        u_ch = torch.randn(n_v, 48, dtype=torch.float32, device=device)
        m_uch = apply_hodge_diffusion(u_ch, es, ed, h1 + 0.5 * alpha * phi.abs()) - 0.5 * apply_skew_advection(u_ch, es, ed, phi)
        w_spd = aux["w_spd"]
        d_diag = aux["d_diag"]
        # <U, D^{-1} M U W_spd>_D = tr(U^T M U W_spd)
        layer_accretive_rayleigh = float(
            (u_ch * (m_uch @ w_spd)).sum().item() / ((u_ch.pow(2) * d_diag.unsqueeze(-1)).sum().item() + 1e-12)
        )

        # High-Pe CFL boundedness check: scale phi by 1e4 -> ||D^{-1} M u|| / ||u|| stays O(1)
        phi_1e4 = 1e4 * phi
        alpha_1 = torch.ones_like(alpha)
        sym_1e4 = h1 + 0.5 * alpha_1 * phi_1e4.abs()
        d_1e4 = torch.zeros(n_v, dtype=torch.float32, device=device)
        d_1e4.index_add_(0, es, sym_1e4)
        d_1e4.index_add_(0, ed, sym_1e4)
        d_1e4 = d_1e4 + 1e-4
        m_1e4_u = (apply_hodge_diffusion(u_rand, es, ed, sym_1e4) - 0.5 * apply_skew_advection(u_rand, es, ed, phi_1e4)) / d_1e4.unsqueeze(-1)
        cfl_ratio_pe1e4 = float((m_1e4_u.norm(dim=0) / (u_rand.norm(dim=0) + 1e-12)).max().item())

        # Assertion 3: Exact first-order upwind decoupling at alpha=1 (downstream -> upstream < 1e-7)
        # Test single-edge 2x2 local operator for positive and negative phi
        e_test = torch.tensor([0], dtype=torch.long, device=device)
        d_test = torch.tensor([1], dtype=torch.long, device=device)
        max_down_to_up = 0.0
        for phi_val in [1.75, -2.30, 0.42, -0.09]:
            p_t = torch.tensor([phi_val], dtype=torch.float32, device=device)
            eye = torch.eye(2, dtype=torch.float32, device=device)
            blk = apply_hodge_diffusion(eye, e_test, d_test, 0.5 * p_t.abs()) - 0.5 * apply_skew_advection(eye, e_test, d_test, p_t)
            # If phi > 0 (0->1), node 0 is upstream, node 1 is downstream -> blk[0, 1] must be 0
            # If phi < 0 (1->0), node 1 is upstream, node 0 is downstream -> blk[1, 0] must be 0
            down_to_up = abs(float(blk[0, 1].item())) if phi_val > 0 else abs(float(blk[1, 0].item()))
            max_down_to_up = max(max_down_to_up, down_to_up)

        # Assertion 4: SE(2) rigid rotation + translation + 50% random edge flips S1 + 50% random face flips S2 (< 1e-5)
        theta = 2.3911  # ~137 degrees
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        shift = np.array([17.3, -9.4], dtype=np.float64)
        pos_rot = pos @ rot.T + shift
        vel_rot = vel_field @ rot.T
        e_flips = rng.choice(np.array([-1, 1], dtype=np.int8), size=dec["n_e"])
        f_flips = rng.choice(np.array([-1, 1], dtype=np.int8), size=dec["n_f"])
        batch_rot, _ = build_torch_batch(
            pos_rot, faces, vel_rot, node_scalars, device, edge_flips=e_flips, face_flips=f_flips
        )
        out_rot = model(batch_rot)

        # Also check Whitney pinv condition number on anisotropic boundary-layer quads
        w_cond_max = float(np.linalg.cond(np.linalg.inv(batch["whitney_pinv"].cpu().numpy())).max())

        # Scalar outputs (cols 2:) must be strictly invariant
        scalar_diff = float((out_orig[:, 2:] - out_rot[:, 2:]).abs().max().item())
        # Whitney 1-cochain velocity (cols :2) must be strictly SO(2)-equivariant
        rot_t = torch.tensor(rot, dtype=torch.float32, device=device)
        vel_orig_rotated = out_orig[:, :2] @ rot_t.T
        vel_equiv_diff = float((vel_orig_rotated - out_rot[:, :2]).abs().max().item())

        # Assertion 5: Exact nested degeneration to RHMP at phi=0 (< 1e-6)
        rhmp = CochainPDESolver(
            node_in_dim=batch["node_feat"].shape[1],
            edge_feat_dim=batch["edge_feat"].shape[1],
            face_feat_dim=batch["face_feat"].shape[1],
            hidden_dim=48,
            n_layers=3,
            out_scalar_dim=2,
            predict_velocity=True,
            mode="rhmp",
        ).to(device)
        rhmp.eval()
        # Copy all shared parameters from Cartan-DEC into RHMP
        c_sd = model.state_dict()
        r_sd = rhmp.state_dict()
        for k in r_sd:
            if k in c_sd:
                r_sd[k] = c_sd[k].clone()
            elif ".h1_mlp.0." in k:
                src_k = k.replace(".h1_mlp.0.", ".edge_trunk.0.")
                r_sd[k] = c_sd[src_k].clone()
            elif ".h1_mlp.2." in k:
                src_k = k.replace(".h1_mlp.2.", ".edge_trunk.2.")
                r_sd[k] = c_sd[src_k][:1].clone()
            else:
                raise KeyError(f"Unmapped shared key {k}")
        rhmp.load_state_dict(r_sd)
        out_zero_phi = model(batch, force_zero_phi=True)
        out_rhmp = rhmp(batch)
        rhmp_degen_diff = float((out_zero_phi - out_rhmp).abs().max().item())

    checks = {
        "d1_d0_exactness_mixed_tri_quad": {
            "value": float(dec["exactness_err"]),
            "threshold": 1e-12,
            "passed": float(dec["exactness_err"]) <= 1e-12,
        },
        "learned_phi_interior_divergence": {
            "value": div_int_max,
            "threshold": 1e-5,
            "passed": div_int_max < 1e-5,
        },
        "1_skew_symmetry_residual": {
            "value": skew_residual,
            "threshold": 1e-6,
            "passed": skew_residual < 1e-6,
        },
        "2a_global_accretivity_min_rayleigh": {
            "value": min_rayleigh,
            "threshold": -1e-6,
            "passed": min_rayleigh >= -1e-6,
        },
        "2b_layer_wspd_accretivity_rayleigh": {
            "value": layer_accretive_rayleigh,
            "threshold": -1e-6,
            "passed": layer_accretive_rayleigh >= -1e-6,
        },
        "2c_pe1e4_cfl_normalized_operator_norm": {
            "value": cfl_ratio_pe1e4,
            "threshold": 5.0,
            "passed": cfl_ratio_pe1e4 <= 5.0,
        },
        "3_upwind_alpha1_downstream_to_upstream": {
            "value": max_down_to_up,
            "threshold": 1e-7,
            "passed": max_down_to_up < 1e-7,
        },
        "4a_se2_plus_S1_edge_and_S2_face_flip_scalar_diff": {
            "value": scalar_diff,
            "threshold": 1e-5,
            "passed": scalar_diff < 1e-5,
        },
        "4b_se2_plus_S1_edge_and_S2_face_flip_whitney_vel_equiv_diff": {
            "value": vel_equiv_diff,
            "threshold": 1e-5,
            "passed": vel_equiv_diff < 1e-5,
        },
        "4c_whitney_unit_edge_gram_max_cond": {
            "value": w_cond_max,
            "threshold": 100.0,
            "passed": w_cond_max < 100.0,
        },
        "5_phi_zero_degeneration_to_rhmp": {
            "value": rhmp_degen_diff,
            "threshold": 1e-6,
            "passed": rhmp_degen_diff < 1e-6,
        },
    }
    all_passed = all(v["passed"] for v in checks.values())
    report = {
        "stage": "stage0a_algebraic_assertions",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": "torch.float32",
        "allow_tf32": False,
        "mesh_stats": {
            "n_v": int(dec["n_v"]),
            "n_e": int(dec["n_e"]),
            "n_f": int(dec["n_f"]),
            "n_quads": int(dec["face_is_quad"].sum()),
            "n_tris": int(dec["n_f"] - dec["face_is_quad"].sum()),
        },
        "all_passed": all_passed,
        "checks": checks,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0a_algebraic_assertions.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_passed:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    run_all_assertions()
