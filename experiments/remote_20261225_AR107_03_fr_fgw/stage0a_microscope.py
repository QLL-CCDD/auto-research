"""
Stage-0a Microscope & Hard Assertions for AR107-03 (FR-FGW).

Executes on a single physical GPU (A100 FP64 native 1:2) with strict numerical accounting:
  - Neural / upstream ops: torch.float32, allow_tf32=False (checked explicitly)
  - Outer Fisher-Rao / Schur Cholesky / Woodbury / Krylov: torch.float64

Tests included:
  T1. Hard Assertions:
      - Exact self-adjointness of H_FR (< 1e-11) on non-uniform (a,b) & symmetric/asymmetric D
      - Exact FP64 central finite-difference gradient agreement (< 1e-8) for:
        (a) Euclidean low-rank Pure GW (alpha=1.0) & FGW (alpha=0.5): Exact Woodbury, Veto-1a, Veto-1b
        (b) Full-rank geodesic Pure GW (alpha=1.0) & FGW (alpha=0.5): Spectral-Woodbury PCG, Veto-1a, Veto-1b
        Verified on explicit P*-dependent loss L(P*) = <W, P*> + 0.5 ||P*^T H||_F^2 (Danskin fails!).
  T2. Gradient Fidelity Phase Diagram (alpha x eps):
      - Compare FR-FGW exact gradient against:
        * Veto-1c-detach (TorchGW exact _loop.py: detaches outer quadratic cost, =0 at alpha=1)
        * Veto-1c-jfb1 (stronger 1-step outer JFB: retains dM(P_detach)/dtheta, drops H_FR^{-1})
        * Trunc-BPTT-K5 and Trunc-BPTT-K10 (last K=5, 10 outer GW steps differentiated from P*)
        * Veto-1d (Unrolled Sinkhorn-GW BPTT)
      - Logs kappa(S_P), lambda_min(H_FR), cosine similarity, and relative L2 gradient error.
  T3. Kronecker Rank r = d1 * d2 Crossover, Full-Rank Geodesic Preconditioner Crossover & Memory Scaling:
      - T3a: Real SNARE-seq (n=1047) Euclidean low-rank embeddings d in {2,4,6,8,12,16,20,24}
             (r = d^2 in {4..576}) across eps in {0.05, 0.02, 0.01}:
             FR-FGW-Woodbury (full setup+solve) vs Veto-1a-LR (low-rank matvec FR-CG) vs
             Veto-1a-dense (dense matvec FR-CG) vs Veto-1b (raw GMRES).
      - T3b: Real SNARE-seq (n=1047) kNN-geodesic full-rank metric & TUDataset (ENZYMES/PROTEINS)
             shortest-path graph metrics: Spectral-Woodbury PCG/PMINRES across r_X=r_Y in {2,4,6,8}
             vs Veto-1a (r=0) vs Veto-1b (raw GMRES).
      - T3c: Peak GPU memory & wall-clock scaling for n in {128, 256, 512, 1047, 2048}:
             FR-FGW vs Veto-1a vs Veto-1b vs Trunc-BPTT-K5/K10 vs Veto-1d (Unrolled BPTT).
  T4. Forward Saddle-Escape & Mode-Selective Curvature Flooring:
      - Symmetric / near-bifurcation GW instances comparing Sinkhorn-GW vs AA-GW vs A-KL-BAPG vs
        Safeguarded Birkhoff-Newton-CG.
      - Mode-selective curvature flooring vs isotropic damping near lambda_min(H_FR) -> 0.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path
from sklearn.neighbors import kneighbors_graph

from fr_fgw_core import (
    ContractedWoodburySolver,
    FisherRaoHessianOperator,
    FisherRaoProjector,
    compute_M_of_P,
    compute_fgw_energy,
    polish_fgw_newton,
    pullback_from_lambda,
    solve_backward_fr_spectral_woodbury,
    solve_backward_fr_woodbury_exact,
    solve_backward_veto1a_fr_cg,
    solve_backward_veto1b_raw_gmres,
    solve_backward_veto1c_1step_jfb,
    solve_fgw_forward,
    truncated_outer_implicit_sinkhorn,
    unrolled_fgw_bptt,
)


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def setup_determinism(seed: int = 42) -> torch.device:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA GPU is required for AR107-03 Stage-0a!"
    return torch.device("cuda:0")


def pairwise_sq_dist(X: torch.Tensor) -> torch.Tensor:
    sq = torch.sum(X * X, dim=1, keepdim=True)
    D = sq + sq.T - 2.0 * (X @ X.T)
    return torch.clamp(D, min=0.0)


def normalize_distance_matrix(D: np.ndarray) -> np.ndarray:
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    mx = float(np.max(D))
    if mx > 0:
        D = D / mx
    return D


def load_snareseq_data(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    snare_dir = data_dir / "SNARE"
    X_atac = np.load(snare_dir / "SNAREseq_atac_feat.npy").astype(np.float64)
    Y_rna = np.load(snare_dir / "SNAREseq_rna_feat.npy").astype(np.float64)
    y_atac = np.loadtxt(snare_dir / "SNAREseq_atac_types.txt", dtype=int)
    y_rna = np.loadtxt(snare_dir / "SNAREseq_rna_types.txt", dtype=int)
    # Standard L2-row normalization as in SCOT
    X_atac = X_atac / np.maximum(np.linalg.norm(X_atac, axis=1, keepdims=True), 1e-12)
    Y_rna = Y_rna / np.maximum(np.linalg.norm(Y_rna, axis=1, keepdims=True), 1e-12)
    return X_atac, Y_rna, y_atac, y_rna


def build_knn_geodesic(X: np.ndarray, k: int = 25) -> np.ndarray:
    """Build connected kNN shortest-path geodesic distance matrix (standard SCOT protocol)."""
    n = X.shape[0]
    for kk in (k, k + 15, k + 35, 100):
        A = kneighbors_graph(X, n_neighbors=min(kk, n - 1), mode="distance", include_self=False)
        A = 0.5 * (A + A.T)
        D = shortest_path(A, directed=False, unweighted=False)
        if np.all(np.isfinite(D)):
            return normalize_distance_matrix(D)
    # Fallback: replace any inf with 2 * max finite
    finite_max = np.max(D[np.isfinite(D)])
    D[~np.isfinite(D)] = 2.0 * finite_max
    return normalize_distance_matrix(D)


def load_tudataset_graphs(zip_path: Path, name: str, max_graphs: int = 20) -> List[Dict]:
    """Parse TU Dortmund zip archive directly without requiring PyG."""
    extract_dir = zip_path.parent / name
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(zip_path.parent)
    base = extract_dir / name
    edges = np.loadtxt(f"{base}_A.txt", delimiter=",", dtype=int)
    graph_ind = np.loadtxt(f"{base}_graph_indicator.txt", dtype=int)
    labels = np.loadtxt(f"{base}_graph_labels.txt", dtype=int)

    n_graphs = len(labels)
    # Group nodes per graph (1-indexed in TU format)
    nodes_by_g: Dict[int, List[int]] = {g: [] for g in range(1, n_graphs + 1)}
    for node_id, gid in enumerate(graph_ind, start=1):
        nodes_by_g[int(gid)].append(node_id)

    edges_by_g: Dict[int, List[Tuple[int, int]]] = {g: [] for g in range(1, n_graphs + 1)}
    for u, v in edges:
        gu = int(graph_ind[u - 1])
        gv = int(graph_ind[v - 1])
        if gu == gv:
            edges_by_g[gu].append((int(u), int(v)))

    # Select diverse graphs spanning medium-to-large sizes
    gids = sorted(range(1, n_graphs + 1), key=lambda g: len(nodes_by_g[g]), reverse=True)
    selected = gids[:max_graphs]

    graphs = []
    for gid in selected:
        nodelist = nodes_by_g[gid]
        n = len(nodelist)
        idx_map = {nid: i for i, nid in enumerate(nodelist)}
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for u, v in edges_by_g[gid]:
            G.add_edge(idx_map[u], idx_map[v])
        # Shortest-path distance matrix (disconnected pairs set to max_finite + 1)
        D = np.full((n, n), np.inf, dtype=np.float64)
        for i, lengths in nx.all_pairs_shortest_path_length(G):
            for j, dist in lengths.items():
                D[i, j] = float(dist)
        finite = D[np.isfinite(D)]
        mx = float(np.max(finite)) if len(finite) > 0 else 1.0
        D[~np.isfinite(D)] = mx + 1.0
        D = normalize_distance_matrix(D)
        graphs.append({"gid": gid, "n": n, "label": int(labels[gid - 1]), "D": D})
    return graphs


def cosine_and_relerr(g_hat: torch.Tensor, g_ref: torch.Tensor) -> Tuple[float, float]:
    a = g_hat.reshape(-1).double()
    b = g_ref.reshape(-1).double()
    na = torch.linalg.norm(a).item()
    nb = torch.linalg.norm(b).item()
    if nb < 1e-30:
        return 1.0 if na < 1e-30 else 0.0, 0.0
    if na < 1e-30:
        return 0.0, 1.0
    cos = torch.dot(a, b).item() / (na * nb)
    rel = torch.linalg.norm(a - b).item() / nb
    return cos, rel


# ---------------------------------------------------------------------------
# TEST 1: Hard Assertions — Self-Adjointness (<1e-11) & FP64 Central FD (<1e-8)
# ---------------------------------------------------------------------------

def run_test1_hard_assertions(device: torch.device) -> Dict:
    print("\n=== [Test 1] Hard Assertions: Self-Adjointness (<1e-11) & FP64 Central FD (<1e-8) ===")
    rng = torch.Generator(device=device)
    rng.manual_seed(42)

    # 1a. Self-adjointness on non-uniform (a,b), symmetric AND asymmetric D_X, D_Y
    n, m = 18, 14
    a_raw = torch.rand(n, dtype=torch.float64, device=device, generator=rng) + 0.3
    b_raw = torch.rand(m, dtype=torch.float64, device=device, generator=rng) + 0.3
    a = a_raw / a_raw.sum()
    b = b_raw / b_raw.sum()

    P_raw = torch.rand((n, m), dtype=torch.float64, device=device, generator=rng) + 0.1
    # Make exact marginal P via Sinkhorn
    M_rand = torch.randn((n, m), dtype=torch.float64, device=device, generator=rng) * 0.3
    fwd_sa = solve_fgw_forward(
        M_rand,
        pairwise_sq_dist(torch.randn((n, 3), dtype=torch.float64, device=device, generator=rng) * 0.5),
        pairwise_sq_dist(torch.randn((m, 3), dtype=torch.float64, device=device, generator=rng) * 0.5),
        a, b, alpha=0.5, eps=0.2, mode="sinkhorn", max_outer=100, tol_outer=1e-13, sinkhorn_tol=1e-13
    )
    P_sa = fwd_sa.P
    proj_sa = FisherRaoProjector(P_sa, eta_s=1e-12, compute_cond=True, use_normalized_laplacian=True)

    # Also verify Pi_T idempotency & conditioning gain: normalized hat_S_P vs legacy unnormalized S_P + 1e-10 I
    proj_legacy = FisherRaoProjector(P_sa, eta_s=1e-10, compute_cond=True, use_normalized_laplacian=False)
    Z_idemp = torch.randn((n, m), dtype=torch.float64, device=device, generator=rng)
    pz_norm = proj_sa.project(Z_idemp)
    idemp_err_norm = (torch.linalg.norm(proj_sa.project(pz_norm) - pz_norm) / torch.linalg.norm(pz_norm)).item()
    pz_leg = proj_legacy.project(Z_idemp)
    idemp_err_leg = (torch.linalg.norm(proj_legacy.project(pz_leg) - pz_leg) / torch.linalg.norm(pz_leg)).item()
    print(f"  Projector comparison (n={n},m={m}): "
          f"normalized hat_S_P kap={proj_sa.kappa_S_P:.2e} idemp={idemp_err_norm:.2e} | "
          f"legacy S_P+1e-10 kap={proj_legacy.kappa_S_P:.2e} idemp={idemp_err_leg:.2e}")

    sa_results = {}
    for sym_flag, label in [(True, "symmetric_D"), (False, "asymmetric_D")]:
        Dx = torch.randn((n, n), dtype=torch.float64, device=device, generator=rng)
        Dy = torch.randn((m, m), dtype=torch.float64, device=device, generator=rng)
        if sym_flag:
            Dx = 0.5 * (Dx + Dx.T)
            Dy = 0.5 * (Dy + Dy.T)
        op = FisherRaoHessianOperator(proj_sa, Dx, Dy, alpha=0.8, eps=0.1, symmetric_D=sym_flag)
        max_err = 0.0
        for _ in range(10):
            U = proj_sa.project(torch.randn((n, m), dtype=torch.float64, device=device, generator=rng))
            V = proj_sa.project(torch.randn((n, m), dtype=torch.float64, device=device, generator=rng))
            lhs = torch.sum(U * op.apply(V)).item()
            rhs = torch.sum(op.apply(U) * V).item()
            denom = torch.linalg.norm(U).item() * torch.linalg.norm(V).item()
            max_err = max(max_err, abs(lhs - rhs) / max(denom, 1e-30))
        sa_results[label] = {
            "max_rel_asym_err": max_err,
            "passed_lt_1e11": bool(max_err < 1e-11),
            "kappa_S_P": proj_sa.kappa_S_P,
        }
        print(f"  Self-adjointness [{label}]: err = {max_err:.3e} (PASS={max_err < 1e-11})")

    # 1b. FP64 Central Finite Differences (<1e-8) across 4 regimes:
    #   (1) Euclidean Pure GW (alpha=1.0)
    #   (2) Euclidean FGW (alpha=0.5)
    #   (3) Full-rank Geodesic/Graph Pure GW (alpha=1.0)
    #   (4) Full-rank Geodesic/Graph FGW (alpha=0.5)
    n_fd, m_fd, d_fd = 12, 10, 3
    a_fd = torch.rand(n_fd, dtype=torch.float64, device=device, generator=rng) + 0.5
    a_fd = a_fd / a_fd.sum()
    b_fd = torch.rand(m_fd, dtype=torch.float64, device=device, generator=rng) + 0.5
    b_fd = b_fd / b_fd.sum()

    # Downstream explicit P*-dependent loss: L(P*) = <W_loss, P*> + 0.5 * || (P*)^T H_node ||_F^2
    # (Danskin/Envelope theorem does NOT apply!)
    W_loss = torch.randn((n_fd, m_fd), dtype=torch.float64, device=device, generator=rng)
    H_node = torch.randn((n_fd, 4), dtype=torch.float64, device=device, generator=rng)

    def downstream_loss(P: torch.Tensor) -> torch.Tensor:
        H_pool = P.T @ H_node
        return torch.sum(W_loss * P) + 0.5 * torch.sum(H_pool * H_pool)

    def downstream_grad_P(P: torch.Tensor) -> torch.Tensor:
        H_pool = P.T @ H_node
        return W_loss + H_node @ H_pool.T

    fd_cases = {}
    h_fd = 1e-5
    eps_fd = 0.15  # well-conditioned interior local min so FD is crystal sharp

    X_base = torch.randn((n_fd, d_fd), dtype=torch.float64, device=device, generator=rng) * 0.45
    Y_base = torch.randn((m_fd, d_fd), dtype=torch.float64, device=device, generator=rng) * 0.45
    C_base = torch.randn((n_fd, m_fd), dtype=torch.float64, device=device, generator=rng) * 0.3

    # Full-rank symmetric positive distance matrices (non-Euclidean perturbed graph metrics)
    A_gX = torch.randn((n_fd, n_fd), dtype=torch.float64, device=device, generator=rng) * 0.25
    D_X_full_base = torch.abs(0.5 * (A_gX + A_gX.T))
    D_X_full_base.fill_diagonal_(0.0)
    A_gY = torch.randn((m_fd, m_fd), dtype=torch.float64, device=device, generator=rng) * 0.25
    D_Y_full_base = torch.abs(0.5 * (A_gY + A_gY.T))
    D_Y_full_base.fill_diagonal_(0.0)

    configs = [
        ("euclidean_pure_gw", True, 1.0),
        ("euclidean_fgw_0.5", True, 0.5),
        ("fullrank_pure_gw", False, 1.0),
        ("fullrank_fgw_0.5", False, 0.5),
    ]

    for case_name, is_euclid, alpha_val in configs:
        if is_euclid:
            D_X = pairwise_sq_dist(X_base)
            D_Y = pairwise_sq_dist(Y_base)
        else:
            D_X = D_X_full_base.clone()
            D_Y = D_Y_full_base.clone()
        C_in = None if alpha_val == 1.0 else C_base.clone()

        fwd = solve_fgw_forward(
            C_in, D_X, D_Y, a_fd, b_fd, alpha=alpha_val, eps=eps_fd,
            mode="sinkhorn", max_outer=150, tol_outer=1e-12, sinkhorn_tol=1e-13
        )
        P_star, kkt_star = polish_fgw_newton(
            fwd.P, C_in, D_X, D_Y, a_fd, b_fd, alpha=alpha_val, eps=eps_fd, max_steps=10, kkt_tol=1e-14
        )
        G_P = downstream_grad_P(P_star)

        # Solve backward with all exact arms using normalized bipartite Laplacian (eta_s=1e-12)
        # AND compare against legacy unnormalized S_P + 1e-10 I to quantify the conditioning fix!
        arm_outputs = {}
        if is_euclid:
            sig_X = torch.full((d_fd,), -2.0, dtype=torch.float64, device=device)
            sig_Y = torch.full((d_fd,), -2.0, dtype=torch.float64, device=device)
            arm_outputs["fr_woodbury_norm_hatS"] = solve_backward_fr_woodbury_exact(
                P_star, G_P, X_base, sig_X, Y_base, sig_Y, alpha=alpha_val, eps=eps_fd,
                eta_s=1e-12, compute_cond=True, use_normalized_laplacian=True
            )
            arm_outputs["fr_woodbury_legacy_unnorm"] = solve_backward_fr_woodbury_exact(
                P_star, G_P, X_base, sig_X, Y_base, sig_Y, alpha=alpha_val, eps=eps_fd,
                eta_s=1e-10, compute_cond=True, use_normalized_laplacian=False
            )
            arm_outputs["veto1a_fr_cg"] = solve_backward_veto1a_fr_cg(
                P_star, G_P, D_X, D_Y, alpha=alpha_val, eps=eps_fd,
                low_rank_factors=(X_base, sig_X, Y_base, sig_Y), tol=1e-12, eta_s=1e-12
            )
            arm_outputs["veto1b_raw_gmres"] = solve_backward_veto1b_raw_gmres(
                P_star, G_P, D_X, D_Y, alpha=alpha_val, eps=eps_fd,
                low_rank_factors=(X_base, sig_X, Y_base, sig_Y), tol=1e-12, eta_s=1e-12
            )
        else:
            arm_outputs["fr_spec_wb_norm_hatS"] = solve_backward_fr_spectral_woodbury(
                P_star, G_P, D_X, D_Y, alpha=alpha_val, eps=eps_fd,
                r_X=3, r_Y=3, eig_method="eigh", tol=1e-12, eta_s=1e-12, compute_cond=True,
                use_normalized_laplacian=True
            )
            arm_outputs["fr_spec_wb_legacy_unnorm"] = solve_backward_fr_spectral_woodbury(
                P_star, G_P, D_X, D_Y, alpha=alpha_val, eps=eps_fd,
                r_X=3, r_Y=3, eig_method="eigh", tol=1e-12, eta_s=1e-10, compute_cond=True,
                use_normalized_laplacian=False
            )
            arm_outputs["veto1a_fr_cg"] = solve_backward_veto1a_fr_cg(
                P_star, G_P, D_X, D_Y, alpha=alpha_val, eps=eps_fd, tol=1e-12, eta_s=1e-12
            )
            arm_outputs["veto1b_raw_gmres"] = solve_backward_veto1b_raw_gmres(
                P_star, G_P, D_X, D_Y, alpha=alpha_val, eps=eps_fd, tol=1e-12, eta_s=1e-12
            )

        # Compute true FP64 central finite difference along 12 random directions in (X/D_X, C)
        fd_dirs = []
        for k_dir in range(8):
            if is_euclid:
                dX_dir = torch.randn_like(X_base)
                dX_dir = dX_dir / torch.linalg.norm(dX_dir)
                dC_dir = torch.randn_like(C_base) if C_in is not None else None
                if dC_dir is not None:
                    dC_dir = dC_dir / torch.linalg.norm(dC_dir)

                # Plus / minus solves warm-started from P_star and Newton-polished to KKT < 1e-13
                DX_p = pairwise_sq_dist(X_base + h_fd * dX_dir)
                DX_m = pairwise_sq_dist(X_base - h_fd * dX_dir)
                C_p = (C_in + h_fd * dC_dir) if C_in is not None else None
                C_m = (C_in - h_fd * dC_dir) if C_in is not None else None

                P_p, _ = polish_fgw_newton(P_star.clone(), C_p, DX_p, D_Y, a_fd, b_fd, alpha=alpha_val, eps=eps_fd, max_steps=10, kkt_tol=1e-14)
                P_m, _ = polish_fgw_newton(P_star.clone(), C_m, DX_m, D_Y, a_fd, b_fd, alpha=alpha_val, eps=eps_fd, max_steps=10, kkt_tol=1e-14)
                fd_val = (downstream_loss(P_p).item() - downstream_loss(P_m).item()) / (2.0 * h_fd)
                fd_dirs.append(("euclid", dX_dir, dC_dir, fd_val))
            else:
                dDX_dir = torch.randn_like(D_X)
                dDX_dir = 0.5 * (dDX_dir + dDX_dir.T)
                dDX_dir.fill_diagonal_(0.0)
                dDX_dir = dDX_dir / torch.linalg.norm(dDX_dir)
                dC_dir = torch.randn_like(C_base) if C_in is not None else None
                if dC_dir is not None:
                    dC_dir = dC_dir / torch.linalg.norm(dC_dir)

                C_p = (C_in + h_fd * dC_dir) if C_in is not None else None
                C_m = (C_in - h_fd * dC_dir) if C_in is not None else None
                P_p, _ = polish_fgw_newton(P_star.clone(), C_p, D_X + h_fd * dDX_dir, D_Y, a_fd, b_fd, alpha=alpha_val, eps=eps_fd, max_steps=10, kkt_tol=1e-14)
                P_m, _ = polish_fgw_newton(P_star.clone(), C_m, D_X - h_fd * dDX_dir, D_Y, a_fd, b_fd, alpha=alpha_val, eps=eps_fd, max_steps=10, kkt_tol=1e-14)
                fd_val = (downstream_loss(P_p).item() - downstream_loss(P_m).item()) / (2.0 * h_fd)
                fd_dirs.append(("full", dDX_dir, dC_dir, fd_val))

        case_report = {
            "forward_kkt_res": kkt_star,
            "forward_iters": fwd.outer_iters,
            "arms": {},
        }
        for arm_name, bres in arm_outputs.items():
            # Compute analytic gradients wrt X (via autograd on M(P_star)) or D_X & C
            if is_euclid:
                X_req = X_base.clone().detach().requires_grad_(True)
                C_req = C_in.clone().detach().requires_grad_(True) if C_in is not None else None
                M_req = compute_M_of_P(P_star.detach(), C_req, pairwise_sq_dist(X_req), D_Y.detach(), a_fd, b_fd, alpha_val)
                inputs = [X_req] + ([C_req] if C_req is not None else [])
                grads = torch.autograd.grad(M_req, inputs, grad_outputs=bres.Lambda)
                g_X = grads[0]
                g_C = grads[1] if C_req is not None else None
            else:
                pb = pullback_from_lambda(bres.Lambda, P_star, C_in, D_X, D_Y, a_fd, b_fd, alpha_val)
                g_DX = pb["grad_D_X"]
                g_C = pb["grad_C"]

            an_vals, fd_vals = [], []
            for mode_d, d1, dC, fdv in fd_dirs:
                if mode_d == "euclid":
                    av = torch.sum(g_X * d1).item()
                else:
                    av = torch.sum(g_DX * d1).item()
                if dC is not None and g_C is not None:
                    av += torch.sum(g_C * dC).item()
                an_vals.append(av)
                fd_vals.append(fdv)

            an_t = torch.tensor(an_vals, dtype=torch.float64)
            fd_t = torch.tensor(fd_vals, dtype=torch.float64)
            rel_err = (torch.linalg.norm(an_t - fd_t) / torch.clamp(torch.linalg.norm(fd_t), min=1e-30)).item()
            max_abs = torch.max(torch.abs(an_t - fd_t)).item()
            case_report["arms"][arm_name] = {
                "rel_fd_err": rel_err,
                "max_abs_fd_err": max_abs,
                "passed_lt_1e8": bool(rel_err < 1e-8),
                "linear_rel_res": bres.rel_res,
                "iters": bres.iters,
                "kappa_S_P": bres.kappa_S_P,
                "lambda_min_H": bres.lambda_min_H,
            }
            print(f"  FD [{case_name} | {arm_name}]: rel_err={rel_err:.3e} (PASS={rel_err < 1e-8}), "
                  f"iters={bres.iters}, lmin={bres.lambda_min_H}")

        fd_cases[case_name] = case_report

    all_sa_pass = all(v["passed_lt_1e11"] for v in sa_results.values())
    all_fd_pass = all(
        arm["passed_lt_1e8"]
        for c in fd_cases.values()
        for k_arm, arm in c["arms"].items()
        if "legacy" not in k_arm
    )
    return {
        "self_adjointness": sa_results,
        "projector_norm_vs_legacy": {
            "norm_kappa": proj_sa.kappa_S_P,
            "norm_idemp_err": idemp_err_norm,
            "legacy_kappa": proj_legacy.kappa_S_P,
            "legacy_idemp_err": idemp_err_leg,
        },
        "finite_difference": fd_cases,
        "all_sa_passed": all_sa_pass,
        "all_fd_passed": all_fd_pass,
    }


# ---------------------------------------------------------------------------
# TEST 2: Gradient Fidelity Phase Diagram (Veto-1c-detach, Veto-1c-jfb1, Trunc-BPTT-K5/K10)
# ---------------------------------------------------------------------------

def run_test2_gradient_phase_diagram(
    device: torch.device,
    X_snare: np.ndarray,
    Y_snare: np.ndarray,
    tu_graphs: List[Dict],
) -> Dict:
    print("\n=== [Test 2] Gradient Fidelity Phase Diagram (alpha x eps): FR-FGW vs Veto-1c & Trunc-BPTT ===")
    rng = torch.Generator(device=device)
    rng.manual_seed(123)

    # Use a 128-cell real SNARE-seq subset (Euclidean d=8 PCA projections + real kNN geodesic)
    # and a real ENZYMES graph pair for FGW (n=40..60)
    idx_sub = np.random.RandomState(42).choice(X_snare.shape[0], size=96, replace=False)
    # Project ATAC (19-d) and RNA (10-d) to d=8 via SVD / first 8 dims
    X_sub = torch.tensor(X_snare[idx_sub, :8], dtype=torch.float64, device=device)
    Y_sub = torch.tensor(Y_snare[idx_sub, :8], dtype=torch.float64, device=device)
    D_X_euc = pairwise_sq_dist(X_sub)
    D_Y_euc = pairwise_sq_dist(Y_sub)
    D_X_euc = D_X_euc / D_X_euc.max()
    D_Y_euc = D_Y_euc / D_Y_euc.max()

    # Also build real ENZYMES graph pair (full-rank shortest-path metrics)
    g1, g2 = tu_graphs[0], tu_graphs[1]
    D_X_tu = torch.tensor(g1["D"], dtype=torch.float64, device=device)
    D_Y_tu = torch.tensor(g2["D"], dtype=torch.float64, device=device)

    results = {}
    for regime_name, D_X, D_Y in [
        ("snareseq_euclidean_96", D_X_euc, D_Y_euc),
        (f"enzymes_shortestpath_{g1['n']}x{g2['n']}", D_X_tu, D_Y_tu),
    ]:
        n, m = D_X.shape[0], D_Y.shape[0]
        a = torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)
        b = torch.full((m,), 1.0 / m, dtype=torch.float64, device=device)
        C = torch.rand((n, m), dtype=torch.float64, device=device, generator=rng)
        # Structured downstream pooling/alignment loss (no iid white-noise W_l masking structural modes!):
        # L(P*) = 0.5 * || (P*)^T H_struct ||_F^2 where H_struct are smooth spectral/feature coordinates
        evals_x, evecs_x = torch.linalg.eigh(D_X - D_X.mean(1, keepdim=True) - D_X.mean(0, keepdim=True) + D_X.mean())
        top_idx = torch.argsort(torch.abs(evals_x), descending=True)[:6]
        H_l = evecs_x[:, top_idx] * math.sqrt(n)  # smooth node embeddings O(1)

        grid_rows = []
        for alpha_val in [0.2, 0.5, 0.8, 1.0]:
            for eps_val in [0.2, 0.1, 0.05, 0.02, 0.01, 0.005]:
                C_in = None if alpha_val == 1.0 else C
                fwd = solve_fgw_forward(
                    C_in, D_X, D_Y, a, b, alpha=alpha_val, eps=eps_val,
                    mode="sinkhorn", max_outer=60, tol_outer=1e-9, sinkhorn_tol=1e-9, sinkhorn_max_iter=400
                )
                P_star, kkt_star = polish_fgw_newton(
                    fwd.P, C_in, D_X, D_Y, a, b, alpha=alpha_val, eps=eps_val, max_steps=6, kkt_tol=1e-11
                )
                G_P = H_l @ (P_star.T @ H_l).T

                # Reference exact gradient via FR-FGW Spectral-Woodbury (tol=1e-11)
                ref_res = solve_backward_fr_spectral_woodbury(
                    P_star, G_P, D_X, D_Y, alpha=alpha_val, eps=eps_val,
                    r_X=6, r_Y=6, eig_method="eigh", tol=1e-11, max_iter=400,
                    eta_s=1e-12, compute_cond=True
                )
                pb_ref = pullback_from_lambda(ref_res.Lambda, P_star, C_in, D_X, D_Y, a, b, alpha_val)
                # Normalize scale between grad_D_X and grad_C? Report SEPARATELY so neither masks the other!
                def pack_grad(pb_dict):
                    parts = [pb_dict["grad_D_X"].reshape(-1)]
                    if pb_dict["grad_C"] is not None:
                        parts.append(pb_dict["grad_C"].reshape(-1))
                    return torch.cat(parts)

                g_ref_all = pack_grad(pb_ref)
                g_ref_DX = pb_ref["grad_D_X"]

                # Veto-1c-detach (TorchGW exact _loop.py: detaches outer quadratic cost M)
                jfb_res = solve_backward_veto1c_1step_jfb(P_star, G_P, eps=eps_val, eta_s=1e-12)
                pb_torchgw = pullback_from_lambda(
                    jfb_res.Lambda, P_star, C_in, D_X, D_Y, a, b, alpha_val,
                    detach_quad_for_torchgw=True
                )
                cos_torchgw_all, rel_torchgw_all = cosine_and_relerr(pack_grad(pb_torchgw), g_ref_all)
                cos_torchgw_DX, rel_torchgw_DX = cosine_and_relerr(pb_torchgw["grad_D_X"], g_ref_DX)
                cos_torchgw_C = float("nan")
                if pb_ref["grad_C"] is not None:
                    cos_torchgw_C, _ = cosine_and_relerr(pb_torchgw["grad_C"], pb_ref["grad_C"])

                # Veto-1c-jfb1 (stronger 1-step outer JFB: differentiates M(P_star.detach()) wrt D_X & C)
                pb_jfb1 = pullback_from_lambda(
                    jfb_res.Lambda, P_star, C_in, D_X, D_Y, a, b, alpha_val,
                    detach_quad_for_torchgw=False
                )
                cos_jfb1_all, rel_jfb1_all = cosine_and_relerr(pack_grad(pb_jfb1), g_ref_all)
                cos_jfb1_DX, rel_jfb1_DX = cosine_and_relerr(pb_jfb1["grad_D_X"], g_ref_DX)
                cos_jfb1_C = cos_torchgw_C  # identical on C

                # Veto-1e (Poisonous truncated baseline): Last-K outer GW + Inner Implicit Sinkhorn (K=3,5,10)
                # Symmetrize D_X_sym = 0.5*(DX_req + DX_req.T) so autograd grad wrt DX_req matches symmetric pullback!
                veto1e_metrics = {}
                for k_out in (3, 5, 10):
                    DX_req = D_X.clone().detach().requires_grad_(True)
                    C_req = C_in.clone().detach().requires_grad_(True) if C_in is not None else None
                    DX_sym = 0.5 * (DX_req + DX_req.T)
                    P_tr = truncated_outer_implicit_sinkhorn(
                        C_req, DX_sym, D_Y.detach(), a, b, alpha=alpha_val, eps=eps_val,
                        k_outer=k_out, P_init=P_star.detach(), sinkhorn_tol=1e-9, sinkhorn_max_iter=300
                    )
                    loss_tr = 0.5 * torch.sum((P_tr.T @ H_l) ** 2)
                    inps = [DX_req] + ([C_req] if C_req is not None else [])
                    gs = torch.autograd.grad(loss_tr, inps)
                    g_tr_DX = gs[0]
                    g_tr_all = torch.cat([g.reshape(-1) for g in gs])
                    c_all, r_all = cosine_and_relerr(g_tr_all, g_ref_all)
                    c_dx, r_dx = cosine_and_relerr(g_tr_DX, g_ref_DX)
                    c_c = cosine_and_relerr(gs[1], pb_ref["grad_C"])[0] if C_req is not None else float("nan")
                    veto1e_metrics[f"K{k_out}"] = {
                        "cos_all": c_all, "rel_all": r_all,
                        "cos_DX": c_dx, "rel_DX": r_dx,
                        "cos_C": c_c,
                    }

                row = {
                    "alpha": alpha_val,
                    "eps": eps_val,
                    "fwd_iters": fwd.outer_iters,
                    "fwd_kkt_res": kkt_star,
                    "ref_converged": ref_res.converged,
                    "ref_rel_res": ref_res.rel_res,
                    "ref_iters": ref_res.iters,
                    "kappa_hat_S_P": ref_res.kappa_S_P,
                    "lambda_min_H": ref_res.lambda_min_H,
                    "torchgw_detach_cos_all": cos_torchgw_all,
                    "torchgw_detach_cos_DX": cos_torchgw_DX,
                    "torchgw_detach_cos_C": cos_torchgw_C,
                    "jfb1_cos_all": cos_jfb1_all,
                    "jfb1_cos_DX": cos_jfb1_DX,
                    "jfb1_rel_DX": rel_jfb1_DX,
                    "jfb1_cos_C": cos_jfb1_C,
                    "veto1e_trunc_implicit_sinkhorn": veto1e_metrics,
                }
                grid_rows.append(row)
                print(f"  [{regime_name}] a={alpha_val:.1f} eps={eps_val:<5.3f} | "
                      f"lmin={ref_res.lambda_min_H:+.3f} kap={ref_res.kappa_S_P:.2e} | "
                      f"DX cos(rel): JFB1={cos_jfb1_DX:.3f}({rel_jfb1_DX:.2f}) "
                      f"V1e(K3/5/10)={veto1e_metrics['K3']['cos_DX']:.3f}/{veto1e_metrics['K5']['cos_DX']:.3f}/{veto1e_metrics['K10']['cos_DX']:.3f} | "
                      f"C cos: JFB1={cos_jfb1_C:.3f}")

        results[regime_name] = grid_rows

    return results


# ---------------------------------------------------------------------------
# TEST 3: Kronecker Rank r = d1*d2 Crossover, Full-Rank Geodesic Crossover & Memory Scaling
# ---------------------------------------------------------------------------

def run_test3_crossover_and_scaling(
    device: torch.device,
    X_snare: np.ndarray,
    Y_snare: np.ndarray,
    tu_graphs: List[Dict],
) -> Dict:
    print("\n=== [Test 3] Kronecker Rank Crossover, Geodesic Preconditioner & Memory Scaling ===")
    n_snare = X_snare.shape[0]
    a_sn = torch.full((n_snare,), 1.0 / n_snare, dtype=torch.float64, device=device)
    b_sn = torch.full((n_snare,), 1.0 / n_snare, dtype=torch.float64, device=device)
    rng = torch.Generator(device=device)
    rng.manual_seed(777)
    G_P_sn = torch.randn((n_snare, n_snare), dtype=torch.float64, device=device, generator=rng)

    # --- T3a: Euclidean low-rank Kronecker rank r = d^2 crossover on n=1047 SNARE-seq ---
    print("\n--- T3a: Euclidean Low-Rank Kronecker Rank r = d^2 Crossover (n=1047) ---")
    # Build orthonormal + realistic feature embeddings up to d=24 from SNARE-seq (+ random orthogonal extension for d>10)
    rng_np = np.random.RandomState(42)
    X_pad = np.hstack([X_snare, rng_np.randn(n_snare, max(0, 24 - X_snare.shape[1])) * 0.15])
    Y_pad = np.hstack([Y_snare, rng_np.randn(n_snare, max(0, 24 - Y_snare.shape[1])) * 0.15])

    t3a_rows = []
    for d in [2, 4, 6, 8, 12, 16, 20, 24]:
        X_d = torch.tensor(X_pad[:, :d], dtype=torch.float64, device=device)
        Y_d = torch.tensor(Y_pad[:, :d], dtype=torch.float64, device=device)
        # Normalize so max pairwise squared dist = 1.0 (consistent eps scale)
        DX_raw = pairwise_sq_dist(X_d)
        DY_raw = pairwise_sq_dist(Y_d)
        sX = math.sqrt(DX_raw.max().item())
        sY = math.sqrt(DY_raw.max().item())
        X_d = X_d / sX
        Y_d = Y_d / sY
        D_X = pairwise_sq_dist(X_d)
        D_Y = pairwise_sq_dist(Y_d)
        sig_X = torch.full((d,), -2.0, dtype=torch.float64, device=device)
        sig_Y = torch.full((d,), -2.0, dtype=torch.float64, device=device)

        for eps_val in [0.05, 0.02, 0.01]:
            fwd = solve_fgw_forward(
                None, D_X, D_Y, a_sn, b_sn, alpha=1.0, eps=eps_val,
                mode="sinkhorn", max_outer=50, tol_outer=1e-7, sinkhorn_tol=1e-8, sinkhorn_max_iter=300
            )
            P_star = fwd.P

            # Warmup once per (d, eps)
            _ = solve_backward_fr_woodbury_exact(
                P_star, G_P_sn, X_d, sig_X, Y_d, sig_Y, alpha=1.0, eps=eps_val, eta_s=1e-12
            )

            # Time each arm (median of 3 runs for low noise)
            def bench_arm(fn, n_rep=3):
                outs = [fn() for _ in range(n_rep)]
                outs_sorted = sorted(outs, key=lambda o: o.total_ms)
                return outs_sorted[len(outs_sorted) // 2]

            res_wb = bench_arm(lambda: solve_backward_fr_woodbury_exact(
                P_star, G_P_sn, X_d, sig_X, Y_d, sig_Y, alpha=1.0, eps=eps_val,
                eta_s=1e-12, compute_cond=False
            ))
            res_v1a_lr = bench_arm(lambda: solve_backward_veto1a_fr_cg(
                P_star, G_P_sn, None, None, alpha=1.0, eps=eps_val,
                low_rank_factors=(X_d, sig_X, Y_d, sig_Y), tol=1e-10, max_iter=300, eta_s=1e-12
            ))
            res_v1a_dense = bench_arm(lambda: solve_backward_veto1a_fr_cg(
                P_star, G_P_sn, D_X, D_Y, alpha=1.0, eps=eps_val,
                low_rank_factors=None, tol=1e-10, max_iter=300, eta_s=1e-12
            ))
            res_v1b_lr = bench_arm(lambda: solve_backward_veto1b_raw_gmres(
                P_star, G_P_sn, None, None, alpha=1.0, eps=eps_val,
                low_rank_factors=(X_d, sig_X, Y_d, sig_Y), tol=1e-10, restart=30, max_iter=300, eta_s=1e-12
            ), n_rep=1)
            res_v1b_dense = bench_arm(lambda: solve_backward_veto1b_raw_gmres(
                P_star, G_P_sn, D_X, D_Y, alpha=1.0, eps=eps_val,
                low_rank_factors=None, tol=1e-10, restart=30, max_iter=300, eta_s=1e-12
            ), n_rep=1)

            # Separate condition number check outside timing (normalized hat_S_P vs legacy S_P)
            proj_diag = FisherRaoProjector(P_star, eta_s=1e-12, compute_cond=True, use_normalized_laplacian=True)
            proj_leg = FisherRaoProjector(P_star, eta_s=1e-10, compute_cond=True, use_normalized_laplacian=False)
            cos_v1a, rel_v1a = cosine_and_relerr(res_v1a_lr.Lambda, res_wb.Lambda)
            cos_v1b, rel_v1b = cosine_and_relerr(res_v1b_dense.Lambda, res_wb.Lambda)

            row = {
                "n": n_snare,
                "d": d,
                "r_kronecker": d * d,
                "eps": eps_val,
                "kappa_hat_S_P": proj_diag.kappa_S_P,
                "kappa_legacy_S_P": proj_leg.kappa_S_P,
                "lambda_min_legacy_S_P": proj_leg.lambda_min_S_P,
                "lambda_min_H": res_wb.lambda_min_H,
                "fr_woodbury_ms": res_wb.total_ms,
                "fr_woodbury_setup_ms": res_wb.setup_ms,
                "fr_woodbury_solve_ms": res_wb.solve_ms,
                "fr_woodbury_rel_res": res_wb.rel_res,
                "veto1a_lr_ms": res_v1a_lr.total_ms,
                "veto1a_lr_iters": res_v1a_lr.iters,
                "veto1a_lr_rel_res": res_v1a_lr.rel_res,
                "veto1a_dense_ms": res_v1a_dense.total_ms,
                "veto1a_dense_iters": res_v1a_dense.iters,
                "veto1a_dense_rel_res": res_v1a_dense.rel_res,
                "veto1b_lr_ms": res_v1b_lr.total_ms,
                "veto1b_lr_iters": res_v1b_lr.iters,
                "veto1b_lr_rel_res": res_v1b_lr.rel_res,
                "veto1b_dense_ms": res_v1b_dense.total_ms,
                "veto1b_dense_iters": res_v1b_dense.iters,
                "veto1b_dense_rel_res": res_v1b_dense.rel_res,
                "speedup_vs_v1a_lr": res_v1a_lr.total_ms / max(res_wb.total_ms, 1e-6),
                "speedup_vs_v1a_dense": res_v1a_dense.total_ms / max(res_wb.total_ms, 1e-6),
                "speedup_vs_v1b_dense": res_v1b_dense.total_ms / max(res_wb.total_ms, 1e-6),
                "speedup_vs_v1b_lr": res_v1b_lr.total_ms / max(res_wb.total_ms, 1e-6),
                "v1a_vs_wb_rel_diff": rel_v1a,
                "v1b_vs_wb_rel_diff": rel_v1b,
            }
            t3a_rows.append(row)
            print(f"  d={d:2d} (r={d*d:3d}) eps={eps_val:.3f} | "
                  f"WB={res_wb.total_ms:6.2f}ms (setup={res_wb.setup_ms:5.2f}) | "
                  f"V1a-LR={res_v1a_lr.total_ms:6.2f}ms ({res_v1a_lr.iters:3d}it, {row['speedup_vs_v1a_lr']:.2f}x) | "
                  f"V1a-Dn={res_v1a_dense.total_ms:7.2f}ms ({res_v1a_dense.iters:3d}it, {row['speedup_vs_v1a_dense']:.2f}x) | "
                  f"V1b-Dn={res_v1b_dense.total_ms:7.2f}ms ({res_v1b_dense.iters:3d}it, {row['speedup_vs_v1b_dense']:.2f}x) | "
                  f"lmin={res_wb.lambda_min_H:+.3f}")

    # --- T3b: Full-rank kNN-Geodesic SNARE-seq (n=1047) & TUDataset Spectral-Woodbury Crossover ---
    print("\n--- T3b: Full-Rank Geodesic SNARE-seq (n=1047) & TUDataset Spectral-Woodbury Crossover ---")
    D_X_geo = torch.tensor(build_knn_geodesic(X_snare, k=25), dtype=torch.float64, device=device)
    D_Y_geo = torch.tensor(build_knn_geodesic(Y_snare, k=25), dtype=torch.float64, device=device)

    t3b_snare = []
    for eps_val in [0.05, 0.02, 0.01, 0.005, 0.002]:
        fwd = solve_fgw_forward(
            None, D_X_geo, D_Y_geo, a_sn, b_sn, alpha=1.0, eps=eps_val,
            mode="sinkhorn", max_outer=60, tol_outer=1e-7, sinkhorn_tol=1e-8, sinkhorn_max_iter=300
        )
        P_star = fwd.P
        proj_diag = FisherRaoProjector(P_star, eta_s=1e-12, compute_cond=True, use_normalized_laplacian=True)
        proj_leg = FisherRaoProjector(P_star, eta_s=1e-10, compute_cond=True, use_normalized_laplacian=False)

        # Warmup
        _ = solve_backward_veto1a_fr_cg(
            P_star, G_P_sn, D_X_geo, D_Y_geo, alpha=1.0, eps=eps_val, tol=1e-10, max_iter=300
        )

        res_v1a = solve_backward_veto1a_fr_cg(
            P_star, G_P_sn, D_X_geo, D_Y_geo, alpha=1.0, eps=eps_val, tol=1e-10, max_iter=300
        )
        res_v1b = solve_backward_veto1b_raw_gmres(
            P_star, G_P_sn, D_X_geo, D_Y_geo, alpha=1.0, eps=eps_val, tol=1e-10, restart=30, max_iter=300
        )
        spec_arms = {}
        for r_side in [2, 4, 6, 8]:
            res_sp = solve_backward_fr_spectral_woodbury(
                P_star, G_P_sn, D_X_geo, D_Y_geo, alpha=1.0, eps=eps_val,
                r_X=r_side, r_Y=r_side, eig_method="rsvd", tol=1e-10, max_iter=300
            )
            spec_arms[f"r{r_side}x{r_side}"] = {
                "total_ms": res_sp.total_ms,
                "setup_ms": res_sp.setup_ms,
                "solve_ms": res_sp.solve_ms,
                "iters": res_sp.iters,
                "rel_res": res_sp.rel_res,
                "converged": res_sp.converged,
                "lambda_min_H": res_sp.lambda_min_H,
                "speedup_vs_v1a": res_v1a.total_ms / max(res_sp.total_ms, 1e-6),
                "speedup_vs_v1b": res_v1b.total_ms / max(res_sp.total_ms, 1e-6),
            }
        row = {
            "n": n_snare,
            "eps": eps_val,
            "kappa_hat_S_P": proj_diag.kappa_S_P,
            "kappa_legacy_S_P": proj_leg.kappa_S_P,
            "lambda_min_legacy_S_P": proj_leg.lambda_min_S_P,
            "veto1a_ms": res_v1a.total_ms,
            "veto1a_iters": res_v1a.iters,
            "veto1a_rel_res": res_v1a.rel_res,
            "veto1a_converged": res_v1a.converged,
            "veto1b_ms": res_v1b.total_ms,
            "veto1b_iters": res_v1b.iters,
            "veto1b_rel_res": res_v1b.rel_res,
            "veto1b_converged": res_v1b.converged,
            "spec_woodbury": spec_arms,
        }
        t3b_snare.append(row)
        best_r = min(spec_arms.items(), key=lambda kv: kv[1]["total_ms"])
        print(f"  SNARE-geo eps={eps_val:.3f} kap={proj_diag.kappa_S_P:.2e} | "
              f"Best SpecWB ({best_r[0]})={best_r[1]['total_ms']:.2f}ms ({best_r[1]['iters']}it) | "
              f"V1a={res_v1a.total_ms:.2f}ms ({res_v1a.iters}it, {best_r[1]['speedup_vs_v1a']:.2f}x) | "
              f"V1b={res_v1b.total_ms:.2f}ms ({res_v1b.iters}it, conv={res_v1b.converged}, {best_r[1]['speedup_vs_v1b']:.2f}x)")

    # TUDataset graphs (PROTEINS large graphs n=100..620 matched to m=32 prototype or symmetric)
    t3b_tu = []
    for g in tu_graphs[:4]:
        n_g = g["n"]
        m_g = min(n_g, 32)
        D_Xg = torch.tensor(g["D"], dtype=torch.float64, device=device)
        D_Yg = torch.tensor(tu_graphs[min(5, len(tu_graphs)-1)]["D"][:m_g, :m_g], dtype=torch.float64, device=device)
        a_g = torch.full((n_g,), 1.0 / n_g, dtype=torch.float64, device=device)
        b_g = torch.full((m_g,), 1.0 / m_g, dtype=torch.float64, device=device)
        C_g = torch.rand((n_g, m_g), dtype=torch.float64, device=device, generator=rng)
        G_Pg = torch.randn((n_g, m_g), dtype=torch.float64, device=device, generator=rng)
        for eps_val in [0.05, 0.01]:
            fwd = solve_fgw_forward(
                C_g, D_Xg, D_Yg, a_g, b_g, alpha=0.5, eps=eps_val,
                mode="sinkhorn", max_outer=50, tol_outer=1e-7, sinkhorn_tol=1e-8, sinkhorn_max_iter=300
            )
            P_star = fwd.P
            res_sp = solve_backward_fr_spectral_woodbury(
                P_star, G_Pg, D_Xg, D_Yg, alpha=0.5, eps=eps_val,
                r_X=4, r_Y=4, eig_method="rsvd", tol=1e-10, max_iter=300, compute_cond=True
            )
            res_v1a = solve_backward_veto1a_fr_cg(
                P_star, G_Pg, D_Xg, D_Yg, alpha=0.5, eps=eps_val, tol=1e-10, max_iter=300
            )
            res_v1b = solve_backward_veto1b_raw_gmres(
                P_star, G_Pg, D_Xg, D_Yg, alpha=0.5, eps=eps_val, tol=1e-10, restart=30, max_iter=300
            )
            t3b_tu.append({
                "gid": g["gid"], "n": n_g, "m": m_g, "eps": eps_val,
                "kappa_S_P": res_sp.kappa_S_P,
                "spec_wb_ms": res_sp.total_ms, "spec_wb_iters": res_sp.iters,
                "veto1a_ms": res_v1a.total_ms, "veto1a_iters": res_v1a.iters,
                "veto1b_ms": res_v1b.total_ms, "veto1b_iters": res_v1b.iters, "veto1b_conv": res_v1b.converged,
                "speedup_vs_v1a": res_v1a.total_ms / max(res_sp.total_ms, 1e-6),
                "speedup_vs_v1b": res_v1b.total_ms / max(res_sp.total_ms, 1e-6),
            })

    # --- T3c: Peak GPU Memory & Wall-Clock Scaling vs Unrolled BPTT & Trunc-BPTT (n = 128..2048) ---
    print("\n--- T3c: Peak GPU Memory & Wall-Clock Scaling (n = 128, 256, 512, 1047, 2048) ---")
    t3c_rows = []
    for n_sz in [128, 256, 512, 1047, 2048]:
        d_mem = 8
        X_m = torch.randn((n_sz, d_mem), dtype=torch.float64, device=device, generator=rng)
        Y_m = torch.randn((n_sz, d_mem), dtype=torch.float64, device=device, generator=rng)
        X_m = X_m / math.sqrt(pairwise_sq_dist(X_m).max().item())
        Y_m = Y_m / math.sqrt(pairwise_sq_dist(Y_m).max().item())
        DX_m = pairwise_sq_dist(X_m)
        DY_m = pairwise_sq_dist(Y_m)
        a_m = torch.full((n_sz,), 1.0 / n_sz, dtype=torch.float64, device=device)
        b_m = torch.full((n_sz,), 1.0 / n_sz, dtype=torch.float64, device=device)
        G_Pm = torch.randn((n_sz, n_sz), dtype=torch.float64, device=device, generator=rng)
        sig_m = torch.full((d_mem,), -2.0, dtype=torch.float64, device=device)
        eps_m = 0.02

        fwd = solve_fgw_forward(
            None, DX_m, DY_m, a_m, b_m, alpha=1.0, eps=eps_m,
            mode="sinkhorn", max_outer=60, tol_outer=1e-8, sinkhorn_tol=1e-9
        )
        P_star = fwd.P.detach()

        def measure_mem_and_time(fn):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            try:
                out = fn()
                torch.cuda.synchronize(device)
                dt = (time.perf_counter() - t0) * 1000.0
                peak_delta_mib = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024.0 ** 2)
                return {"ms": dt, "peak_delta_mib": peak_delta_mib, "oom": False, "out": out}
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                return {"ms": float("nan"), "peak_delta_mib": float("nan"), "oom": True, "out": None}

        m_wb = measure_mem_and_time(lambda: solve_backward_fr_woodbury_exact(
            P_star, G_Pm, X_m, sig_m, Y_m, sig_m, alpha=1.0, eps=eps_m, eta_s=1e-12
        ))
        m_v1a = measure_mem_and_time(lambda: solve_backward_veto1a_fr_cg(
            P_star, G_Pm, DX_m, DY_m, alpha=1.0, eps=eps_m, tol=1e-10, max_iter=200, eta_s=1e-12
        ))
        m_v1b = measure_mem_and_time(lambda: solve_backward_veto1b_raw_gmres(
            P_star, G_Pm, DX_m, DY_m, alpha=1.0, eps=eps_m, tol=1e-10, restart=30, max_iter=200, eta_s=1e-12
        ))

        # Veto-1e (Truncated last-K outer GW + Inner Implicit Sinkhorn, O(K n^2) memory!)
        def run_veto1e(k_out):
            DX_req = DX_m.clone().detach().requires_grad_(True)
            DX_sym = 0.5 * (DX_req + DX_req.T)
            P_out = truncated_outer_implicit_sinkhorn(
                None, DX_sym, DY_m.detach(), a_m, b_m, alpha=1.0, eps=eps_m,
                k_outer=k_out, P_init=P_star.detach(), sinkhorn_tol=1e-9, sinkhorn_max_iter=500
            )
            loss = torch.sum(G_Pm * P_out)
            return torch.autograd.grad(loss, DX_req)[0]

        m_v1e_k5 = measure_mem_and_time(lambda: run_veto1e(5))
        m_v1e_k10 = measure_mem_and_time(lambda: run_veto1e(10))

        # Unrolled BPTT (k_outer=20, k_inner=20) in FP32 and FP64
        def run_bptt(k_out, k_in, dtype, from_pstar):
            DX_req = DX_m.to(dtype).detach().requires_grad_(True)
            DX_sym = 0.5 * (DX_req + DX_req.T)
            DY_d = DY_m.to(dtype).detach()
            a_d = a_m.to(dtype)
            b_d = b_m.to(dtype)
            P0 = P_star.to(dtype).detach() if from_pstar else None
            P_out = unrolled_fgw_bptt(None, DX_sym, DY_d, a_d, b_d, alpha=1.0, eps=eps_m,
                                      k_outer=k_out, k_inner=k_in, P_init=P0)
            loss = torch.sum(G_Pm.to(dtype) * P_out)
            g = torch.autograd.grad(loss, DX_req)[0]
            return g

        m_tr5 = measure_mem_and_time(lambda: run_bptt(5, 20, torch.float32, True))
        m_tr10 = measure_mem_and_time(lambda: run_bptt(10, 20, torch.float32, True))
        m_bptt_fp32 = measure_mem_and_time(lambda: run_bptt(20, 20, torch.float32, False))
        if n_sz <= 1047:
            m_bptt_fp64 = measure_mem_and_time(lambda: run_bptt(20, 20, torch.float64, False))
        else:
            m_bptt_fp64 = {"ms": float("nan"), "peak_delta_mib": float("nan"), "oom": True, "out": None}

        # Compare gradient cosine against exact FR-FGW Woodbury
        pb_ref = pullback_from_lambda(m_wb["out"].Lambda, P_star, None, DX_m, DY_m, a_m, b_m, 1.0)["grad_D_X"]
        cos_v1e5 = cosine_and_relerr(m_v1e_k5["out"], pb_ref)[0] if not m_v1e_k5["oom"] else float("nan")
        cos_v1e10 = cosine_and_relerr(m_v1e_k10["out"], pb_ref)[0] if not m_v1e_k10["oom"] else float("nan")
        cos_tr5 = cosine_and_relerr(m_tr5["out"], pb_ref)[0] if not m_tr5["oom"] else float("nan")
        cos_tr10 = cosine_and_relerr(m_tr10["out"], pb_ref)[0] if not m_tr10["oom"] else float("nan")
        cos_bptt32 = cosine_and_relerr(m_bptt_fp32["out"], pb_ref)[0] if not m_bptt_fp32["oom"] else float("nan")

        mem_ratio_fp32 = (m_bptt_fp32["peak_delta_mib"] / max(m_wb["peak_delta_mib"], 1e-3)) if not m_bptt_fp32["oom"] else float("inf")
        mem_ratio_fp64 = (m_bptt_fp64["peak_delta_mib"] / max(m_wb["peak_delta_mib"], 1e-3)) if not m_bptt_fp64["oom"] else float("inf")

        row = {
            "n": n_sz,
            "fr_wb_ms": m_wb["ms"], "fr_wb_mem_mib": m_wb["peak_delta_mib"],
            "v1a_ms": m_v1a["ms"], "v1a_mem_mib": m_v1a["peak_delta_mib"],
            "v1b_ms": m_v1b["ms"], "v1b_mem_mib": m_v1b["peak_delta_mib"],
            "veto1e_k5_ms": m_v1e_k5["ms"], "veto1e_k5_mem_mib": m_v1e_k5["peak_delta_mib"], "veto1e_k5_cos": cos_v1e5,
            "veto1e_k10_ms": m_v1e_k10["ms"], "veto1e_k10_mem_mib": m_v1e_k10["peak_delta_mib"], "veto1e_k10_cos": cos_v1e10,
            "trunc_k5_fp32_ms": m_tr5["ms"], "trunc_k5_fp32_mem_mib": m_tr5["peak_delta_mib"], "trunc_k5_cos": cos_tr5, "trunc_k5_oom": m_tr5["oom"],
            "trunc_k10_fp32_ms": m_tr10["ms"], "trunc_k10_fp32_mem_mib": m_tr10["peak_delta_mib"], "trunc_k10_cos": cos_tr10, "trunc_k10_oom": m_tr10["oom"],
            "bptt20x20_fp32_ms": m_bptt_fp32["ms"], "bptt20x20_fp32_mem_mib": m_bptt_fp32["peak_delta_mib"], "bptt20x20_fp32_cos": cos_bptt32, "bptt20x20_fp32_oom": m_bptt_fp32["oom"],
            "bptt20x20_fp64_ms": m_bptt_fp64["ms"], "bptt20x20_fp64_mem_mib": m_bptt_fp64["peak_delta_mib"], "bptt20x20_fp64_oom": m_bptt_fp64["oom"],
            "mem_reduction_vs_bptt_fp32": mem_ratio_fp32,
            "mem_reduction_vs_bptt_fp64": mem_ratio_fp64,
        }
        t3c_rows.append(row)
        print(f"  n={n_sz:4d} | WB: {m_wb['peak_delta_mib']:6.1f} MiB ({m_wb['ms']:6.1f}ms) | "
              f"V1e-K5: {m_v1e_k5['peak_delta_mib']:6.1f} MiB ({m_v1e_k5['ms']:6.1f}ms, cos={cos_v1e5:.3f}) | "
              f"V1e-K10: {m_v1e_k10['peak_delta_mib']:6.1f} MiB ({m_v1e_k10['ms']:6.1f}ms, cos={cos_v1e10:.3f}) | "
              f"BPTT20x20(FP32): {m_bptt_fp32['peak_delta_mib']:7.1f} MiB ({mem_ratio_fp32:.1f}x)")

    return {
        "t3a_euclidean_kronecker_crossover": t3a_rows,
        "t3b_snareseq_geodesic_crossover": t3b_snare,
        "t3b_tudataset_crossover": t3b_tu,
        "t3c_memory_and_time_scaling": t3c_rows,
    }


# ---------------------------------------------------------------------------
# TEST 4: Forward Saddle-Escape (Birkhoff-Newton-CG vs Veto-1e) & Curvature Flooring
# ---------------------------------------------------------------------------

def run_test4_saddle_escape_and_flooring(device: torch.device) -> Dict:
    print("\n=== [Test 4] Forward Saddle-Escape & Mode-Selective Curvature Flooring ===")
    # Construct a canonical symmetric 2-cluster / ring-automorphism pure-GW problem initialized at
    # uniform P_0 = a b^T (exact symmetry saddle point where grad_FR = 0 but lambda_min(H_FR) < 0!)
    n = 32
    a = torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)
    b = torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)

    # Ring graph (exact dihedral symmetry!) + 2-community symmetric block graph
    def make_ring_dist(n_nodes: int) -> torch.Tensor:
        idx = torch.arange(n_nodes, dtype=torch.float64, device=device)
        diff = torch.abs(idx[:, None] - idx[None, :])
        D = torch.minimum(diff, n_nodes - diff)
        return D / D.max()

    def make_sbm_dist(n_nodes: int) -> torch.Tensor:
        # 2 symmetric blocks of size n/2
        half = n_nodes // 2
        D = torch.full((n_nodes, n_nodes), 1.0, dtype=torch.float64, device=device)
        D[:half, :half] = 0.2
        D[half:, half:] = 0.2
        D.fill_diagonal_(0.0)
        return D

    saddle_reports = {}
    for name, D_X, D_Y, eps_s in [
        ("symmetric_ring_32", make_ring_dist(n), make_ring_dist(n), 0.02),
        ("symmetric_2block_32", make_sbm_dist(n), make_sbm_dist(n), 0.02),
    ]:
        # Initialize at exact uniform coupling a b^T (exact saddle!)
        P0 = a[:, None] * b[None, :]
        # Check initial lambda_min(H_FR) at P0 via exact eigh on small problem
        proj0 = FisherRaoProjector(P0, eta_s=1e-12, compute_cond=True)
        sig_X0, U_X0 = torch.linalg.eigh(D_X - D_X.mean(1, keepdim=True) - D_X.mean(0, keepdim=True) + D_X.mean())
        sig_Y0, U_Y0 = torch.linalg.eigh(D_Y - D_Y.mean(1, keepdim=True) - D_Y.mean(0, keepdim=True) + D_Y.mean())
        keepX = torch.abs(sig_X0) > 1e-10
        keepY = torch.abs(sig_Y0) > 1e-10
        wb0 = ContractedWoodburySolver(
            proj0, U_X0[:, keepX], sig_X0[keepX], U_Y0[:, keepY], sig_Y0[keepY],
            alpha=1.0, eps=eps_s
        )
        init_lmin = wb0.lambda_min_H

        # Veto-1h: 1-line random symmetry-breaking initialization P0_rand = Sinkhorn(1e-2 * N(0,1))
        from fr_fgw_core import sinkhorn_log_domain
        gen_r = torch.Generator(device=device)
        gen_r.manual_seed(2026)
        M_noise = 1e-2 * torch.randn((n, n), dtype=torch.float64, device=device, generator=gen_r)
        P0_rand, _, _, _, _ = sinkhorn_log_domain(M_noise, a, b, eps=1.0, tol=1e-12, max_iter=200)

        arm_res = {}
        for tag, mode, init_P in [
            ("sinkhorn_uniform", "sinkhorn", P0),
            ("aa_uniform", "aa", P0),
            ("bapg_uniform", "bapg", P0),
            ("birkhoff_newton_uniform", "birkhoff_newton", P0),
            ("veto1h_sinkhorn_randinit", "sinkhorn", P0_rand),
            ("veto1h_aa_randinit", "aa", P0_rand),
        ]:
            fres = solve_fgw_forward(
                None, D_X, D_Y, a, b, alpha=1.0, eps=eps_s,
                mode=mode, max_outer=120, tol_outer=1e-11, sinkhorn_tol=1e-12, P_init=init_P
            )
            # Check final lambda_min
            proj_f = FisherRaoProjector(fres.P, eta_s=1e-12, compute_cond=False)
            wb_f = ContractedWoodburySolver(
                proj_f, U_X0[:, keepX], sig_X0[keepX], U_Y0[:, keepY], sig_Y0[keepY],
                alpha=1.0, eps=eps_s
            )
            arm_res[tag] = {
                "final_energy": fres.energy,
                "init_energy": fres.energy_trace[0],
                "energy_drop": fres.energy_trace[0] - fres.energy,
                "outer_iters": fres.outer_iters,
                "wall_ms": fres.wall_ms,
                "kkt_res": fres.kkt_res,
                "saddle_escapes": fres.saddle_escapes,
                "final_lambda_min_H": wb_f.lambda_min_H,
                "monotone": all(fres.energy_trace[i + 1] <= fres.energy_trace[i] + 1e-11
                                for i in range(len(fres.energy_trace) - 1)),
            }
            print(f"  Saddle [{name} | {tag:24s}]: drop={arm_res[tag]['energy_drop']:.6f}, "
                  f"final_E={fres.energy:.6f}, final_lmin={wb_f.lambda_min_H:+.3f}, "
                  f"escapes={fres.saddle_escapes}, iters={fres.outer_iters}, ms={fres.wall_ms:.1f}")
        saddle_reports[name] = {"init_lambda_min_H": init_lmin, "modes": arm_res}

    # Mode-selective curvature flooring vs isotropic damping near a bifurcation (lambda_min ~ 0.005)
    # Use 2D embeddings where we sweep eps down until lambda_min(H_r) approaches 0
    rng = torch.Generator(device=device)
    rng.manual_seed(99)
    n_b = 40
    a_b = torch.full((n_b,), 1.0 / n_b, dtype=torch.float64, device=device)
    X_b = torch.randn((n_b, 4), dtype=torch.float64, device=device, generator=rng)
    Y_b = X_b + 0.05 * torch.randn((n_b, 4), dtype=torch.float64, device=device, generator=rng)
    X_b = X_b / math.sqrt(pairwise_sq_dist(X_b).max().item())
    Y_b = Y_b / math.sqrt(pairwise_sq_dist(Y_b).max().item())
    DX_b = pairwise_sq_dist(X_b)
    DY_b = pairwise_sq_dist(Y_b)
    sig_b = torch.full((4,), -2.0, dtype=torch.float64, device=device)
    G_Pb = torch.randn((n_b, n_b), dtype=torch.float64, device=device, generator=rng)

    # Pick an eps where an unstable/near-zero eigenvalue appears at uniform/near-saddle P
    P_near = a_b[:, None] * a_b[None, :]
    # Find eps_crit where lambda_min(H_r) at P_near is ~0.001
    proj_b = FisherRaoProjector(P_near, eta_s=1e-12)
    wb_probe = ContractedWoodburySolver(proj_b, X_b, sig_b, Y_b, sig_b, alpha=1.0, eps=1.0)
    max_spec = 1.0 - wb_probe.lambda_min_H  # largest eig of (1/eps) Pi_T M Pi_T at eps=1
    eps_crit = max_spec / 0.998  # makes lambda_min(H_FR) = 0.002!
    wb_exact = ContractedWoodburySolver(proj_b, X_b, sig_b, Y_b, sig_b, alpha=1.0, eps=eps_crit, curvature_floor=None)
    wb_floor = ContractedWoodburySolver(proj_b, X_b, sig_b, Y_b, sig_b, alpha=1.0, eps=eps_crit, curvature_floor=0.1)

    rhs_b = -(1.0 / eps_crit) * proj_b.project(proj_b.S * G_Pb)
    V_exact = wb_exact.apply(rhs_b)
    V_floor = wb_floor.apply(rhs_b)
    # Isotropic damping: (H_FR + 0.1 I)^{-1} -> shift ALL eigenvalues by +0.1!
    # Compare stable-subspace fidelity (projection onto modes with mu > 0.1)
    op_b = FisherRaoHessianOperator(proj_b, None, None, alpha=1.0, eps=eps_crit, low_rank_factors=(X_b, sig_b, Y_b, sig_b))
    from fr_fgw_core import solve_pcg
    V_iso = solve_pcg(lambda W: op_b.apply(W) + 0.1 * W, rhs_b, tol=1e-12, max_iter=300).x

    # Project onto orthogonal complement of the single unstable eigenvector (mu_0 = 0.002)
    _, w_min = wb_exact.min_eigenvector()
    def stable_part(V):
        return V - torch.sum(V * w_min) * w_min

    _, err_floor_stable = cosine_and_relerr(stable_part(V_floor), stable_part(V_exact))
    _, err_iso_stable = cosine_and_relerr(stable_part(V_iso), stable_part(V_exact))

    flooring_report = {
        "eps_crit": eps_crit,
        "lambda_min_H": wb_exact.lambda_min_H,
        "n_floored_modes": wb_floor.n_floored,
        "norm_exact_blowup": torch.linalg.norm(V_exact).item(),
        "norm_mode_selective_floor": torch.linalg.norm(V_floor).item(),
        "norm_isotropic_damping": torch.linalg.norm(V_iso).item(),
        "stable_subspace_rel_err_mode_selective": err_floor_stable,
        "stable_subspace_rel_err_isotropic": err_iso_stable,
    }
    print(f"  Curvature Flooring (lmin={wb_exact.lambda_min_H:.4f}): "
          f"||V_exact||={flooring_report['norm_exact_blowup']:.1f} -> "
          f"||V_floor||={flooring_report['norm_mode_selective_floor']:.2f}, "
          f"stable-mode err: mode-selective={err_floor_stable:.2e} vs isotropic={err_iso_stable:.2e}")

    return {
        "saddle_escape": saddle_reports,
        "curvature_flooring": flooring_report,
    }


def main() -> None:
    device = setup_determinism(42)
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Running AR107-03 Stage-0a Microscope on {gpu_name} | torch {torch.__version__} | allow_tf32={torch.backends.cuda.matmul.allow_tf32}")

    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    out_path = base_dir / "stage0a_results.json"

    t_start = time.perf_counter()
    X_snare, Y_snare, y_atac, y_rna = load_snareseq_data(data_dir)
    tu_enzymes = load_tudataset_graphs(data_dir / "TU" / "ENZYMES.zip", "ENZYMES", max_graphs=12)
    tu_proteins = load_tudataset_graphs(data_dir / "TU" / "PROTEINS.zip", "PROTEINS", max_graphs=12)
    print(f"Loaded SNARE-seq: X={X_snare.shape}, Y={Y_snare.shape} | ENZYMES={len(tu_enzymes)} graphs | PROTEINS={len(tu_proteins)} graphs")

    t1 = run_test1_hard_assertions(device)
    t2 = run_test2_gradient_phase_diagram(device, X_snare, Y_snare, tu_enzymes)
    t3 = run_test3_crossover_and_scaling(device, X_snare, Y_snare, tu_proteins)
    t4 = run_test4_saddle_escape_and_flooring(device)

    # Evaluate Stage-0a STOP / PASS gates strictly per scope.json
    # Gate 1: Self-adjointness <1e-11 & FD <1e-8
    gate1_pass = bool(t1["all_sa_passed"] and t1["all_fd_passed"])

    # Gate 2: Veto-1c (TorchGW 1-step JFB) structural grad_D_X cosine must NOT exceed 0.90 on FGW alpha>=0.5, eps<=0.05
    fgw_rows = [
        r for rows in t2.values() for r in rows
        if r["alpha"] >= 0.5 and r["eps"] <= 0.05
    ]
    max_torchgw_cos_DX = max(r["torchgw_detach_cos_DX"] for r in fgw_rows)
    min_jfb1_cos_DX = min(r["jfb1_cos_DX"] for r in fgw_rows)
    max_jfb1_cos_DX = max(r["jfb1_cos_DX"] for r in fgw_rows)
    gate2_pass = bool(max_torchgw_cos_DX <= 0.90)

    # Gate 3: >= 2.0x backward speedup vs Veto-1b (raw GMRES) AND >= 5x peak memory cut vs Veto-1d at n=1047
    row_1047_mem = [r for r in t3["t3c_memory_and_time_scaling"] if r["n"] == 1047][0]
    speedups_v1b_euc = [r["speedup_vs_v1b_dense"] for r in t3["t3a_euclidean_kronecker_crossover"] if r["d"] <= 16]
    speedups_v1b_geo = [
        max(v["speedup_vs_v1b"] for v in r["spec_woodbury"].values())
        for r in t3["t3b_snareseq_geodesic_crossover"]
    ]
    gate3_mem_pass = bool(row_1047_mem["mem_reduction_vs_bptt_fp32"] >= 5.0 or row_1047_mem["bptt20x20_fp32_oom"])
    gate3_spd_pass = bool(max(speedups_v1b_euc) >= 2.0 and max(speedups_v1b_geo) >= 2.0)

    summary = {
        "meta": {
            "idea_id": "AR107-03",
            "stage": "Stage-0a",
            "gpu": gpu_name,
            "torch_version": torch.__version__,
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "probe_seed": 42,
            "wall_total_sec": time.perf_counter() - t_start,
            "datasets": {
                "snareseq_shape": [list(X_snare.shape), list(Y_snare.shape)],
                "enzymes_loaded": len(tu_enzymes),
                "proteins_loaded": len(tu_proteins),
            },
        },
        "gates": {
            "gate1_exact_algebra_and_fd": gate1_pass,
            "gate2_torchgw_fails_lt_0.90": gate2_pass,
            "max_torchgw_detach_cos_DX_fgw_eps_le_0.05": max_torchgw_cos_DX,
            "min_jfb1_strong_cos_DX_fgw_eps_le_0.05": min_jfb1_cos_DX,
            "max_jfb1_strong_cos_DX_fgw_eps_le_0.05": max_jfb1_cos_DX,
            "gate3_speedup_vs_gmres_ge_2x": gate3_spd_pass,
            "max_speedup_vs_v1b_euclidean_d_le_16": max(speedups_v1b_euc),
            "max_speedup_vs_v1b_geodesic": max(speedups_v1b_geo),
            "gate3_mem_reduction_vs_bptt_ge_5x_n1047": gate3_mem_pass,
            "mem_reduction_fp32_n1047": row_1047_mem["mem_reduction_vs_bptt_fp32"],
            "stage0a_overall_pass": bool(gate1_pass and gate2_pass and gate3_spd_pass and gate3_mem_pass),
        },
        "test1_hard_assertions": t1,
        "test2_gradient_phase_diagram": t2,
        "test3_crossover_and_scaling": t3,
        "test4_saddle_escape_and_flooring": t4,
    }
    atomic_write_json(out_path, summary)
    print(f"\n=== Stage-0a COMPLETE in {summary['meta']['wall_total_sec']:.1f}s -> {out_path} ===")
    print(json.dumps(summary["gates"], indent=2))


if __name__ == "__main__":
    main()
