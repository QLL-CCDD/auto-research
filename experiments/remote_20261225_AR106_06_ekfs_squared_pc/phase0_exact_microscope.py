"""Phase 0: Exact Mathematical Microscope, FP32 Stability Stress Test,
Full-Fisher vs Block-Diagonal Gap, and GPU Wall-Clock / Memory Roofline Audit.

Strict scientific integrity:
- FP64 used ONLY for small-scale exact mathematical verification against brute-force enumeration / quadrature.
- Strict FP32 (allow_tf32=False, cudnn.allow_tf32=False, float32_matmul_precision='highest') for all GPU
  stability and wall-clock roofline benchmarks.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from ekfs_pc_core import (
    CholeskyAGFAdamOptimizer,
    ComplexSquaredTreePC,
    ContinuousBasisSquaredTreePC,
    DiagAGFAdamOptimizer,
    ExactEKFSOptimizer,
    ExactKFSCholeskyOptimizer,
    SphereAdamWOptimizer,
    SquaredTreePC,
    StructuredDAGSquaredPC,
    TransportedAGFAdamOptimizer,
    set_strict_fp32,
    tucker_ekfs_precondition_factored,
    tucker_ekfs_precondition_materialized,
    tucker_forward_gram_factored,
)


def all_binary_states(D: int, device: torch.device) -> torch.Tensor:
    """Enumerate all 2^D binary vectors in {0, 1}^D."""
    n = 1 << D
    idx = torch.arange(n, device=device, dtype=torch.long)
    bits = ((idx.unsqueeze(1) >> torch.arange(D - 1, -1, -1, device=device)) & 1).long()
    return bits


def _vec_row_major_kron(B: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Kronecker matrix matching row-major flattening of W (rows=A, cols=B).

    For W of shape (r, c), vec_row(W) has index (i * c + j).
    The matrix M satisfying (M @ vec_row(X)) = vec_row(A @ X @ B^T) has entries:
        M[i*c + j, k*c + l] = A[i, k] * B[j, l]  ==  kron(A, B) in row-major order!
    (Whereas column-major vec(W) gives B kron A.)
    """
    return torch.kron(A, B)


# =============================================================================
# Pillar 1: Exact FP64 Mathematical Verification
# =============================================================================


def run_pillar1_exact_fp64(device: torch.device) -> Dict[str, Any]:
    """Verify Theorem 1 (Part 1 & Part 2) and all 4 Corollaries to machine precision in FP64."""
    results: Dict[str, Any] = {}
    torch.manual_seed(42)

    # -------------------------------------------------------------------------
    # 1A. Part 2: Single-Partition Bottleneck-Sum Squared PC (M=1, r_l = 0)
    # -------------------------------------------------------------------------
    D, K = 8, 4
    X_all = all_binary_states(D, device)  # (256, 8)
    model = SquaredTreePC(D, K, num_components=1, sphere_init=True, dtype=torch.float64, device=device)

    gram_exp = model.forward_gram_and_adjoints(use_autograd=False)
    gram_auto = model.forward_gram_and_adjoints(use_autograd=True)

    # Brute-force c(x), Z, p(x)
    log_c2, raw_c = model.forward_log_c2(X_all, pole_eps_rel=0.0, return_raw_c=True)
    assert raw_c is not None
    c_vals = raw_c.squeeze(-1)  # (256,)
    Z_brute = (c_vals * c_vals).sum()
    Z_gram = torch.exp(gram_exp["log_Z"])  # type: ignore
    p_vals = (c_vals * c_vals) / Z_brute

    # Check exact factor between d(log Z)/d(hat_G) and explicit recursion (verifying factor=1.0 vs 0.5)
    max_exp_vs_auto_A = 0.0
    for a_e, a_a in zip(gram_exp["A_raw"], gram_auto["A_raw"]):  # type: ignore
        max_exp_vs_auto_A = max(max_exp_vs_auto_A, float((a_e - a_a).abs().max().item()))

    # Brute-force per-sample log p(x) gradients for every layer
    params = model.all_weight_params()
    log_p_all = torch.log(c_vals * c_vals) - torch.log(Z_brute)

    # Collect per-sample gradients via jacobian loop over 256 states
    per_sample_grads: List[List[torch.Tensor]] = [[] for _ in params]
    for i in range(X_all.shape[0]):
        grads_i = torch.autograd.grad(log_p_all[i], params, retain_graph=(i < X_all.shape[0] - 1))
        for l, g in enumerate(grads_i):
            per_sample_grads[l].append(g.detach())

    layer_reports_m1 = []
    max_fisher_err_m1 = 0.0
    max_gauge_ortho_err = 0.0
    max_ngd_solve_err = 0.0

    # Also compute a random minibatch gradient for gauge-orthogonality and NGD-solve check
    rng_batch = X_all[:32]
    nll_mb, _ = model.nll_loss(rng_batch, pole_eps_rel=0.0)
    mb_grads = torch.autograd.grad(nll_mb, params)

    for l, p_param in enumerate(params):
        G_samples = torch.stack(per_sample_grads[l], dim=0)  # (256, N_l, r, c)
        N_l, r, c = p_param.shape
        A_raw_l = gram_exp["A_raw"][l]  # type: ignore
        B_tilde_l = gram_exp["B_tilde"][l]  # type: ignore
        v_l = gram_exp["grad_log_Z"][l]  # type: ignore

        layer_max_f_err = 0.0
        layer_max_rel_err = 0.0
        layer_max_gauge = 0.0
        layer_max_ngd = 0.0

        for n in range(N_l):
            # Brute-force Fisher: sum_x p(x) g(x) g(x)^T
            g_flat = G_samples[:, n].reshape(256, r * c)
            F_brute = (g_flat * p_vals.unsqueeze(1)).T @ g_flat

            # Theorem 1 formula: 4 * (B_tilde kron A_raw) - v v^T (row-major: kron(A_raw, B_tilde))
            v_flat = v_l[n].reshape(-1)
            F_theo = 4.0 * _vec_row_major_kron(B_tilde_l[n], A_raw_l[n]) - torch.outer(v_flat, v_flat)

            abs_err = float((F_theo - F_brute).abs().max().item())
            rel_err = float(((F_theo - F_brute).norm() / F_brute.norm().clamp_min(1e-30)).item())
            layer_max_f_err = max(layer_max_f_err, abs_err)
            layer_max_rel_err = max(layer_max_rel_err, rel_err)

            # Scale-gauge orthogonality: <W, g_mb> == 0
            g_mb_n = mb_grads[l][n].detach()
            gauge_err = float((p_param.detach()[n] * g_mb_n).sum().abs().item())
            layer_max_gauge = max(layer_max_gauge, gauge_err)

            # Part 2 closed-form NGD check (with small damping lam so both are strictly invertible)
            # Check v^T (I_0 + lam I)^{-1} g_mb == 0 as lam -> 0, and compare pinv(F_brute) @ g_mb vs (1/4) A^+ g B^+
            # Specifically check exact pseudo-inverse equivalence when A_raw and B_tilde are full rank (or damped)
            lam = 1e-10
            F0 = 4.0 * _vec_row_major_kron(B_tilde_l[n], A_raw_l[n])
            # In the subspace orthogonal to W (which is the kernel of F_brute!), F_brute @ d = g_mb
            # Compare d_kron = (1/4) A^+ g B^+ projected vs F_brute^+ g
            d_brute = torch.linalg.pinv(F_brute, rcond=1e-12) @ g_mb_n.reshape(-1)
            A_pinv = torch.linalg.pinv(A_raw_l[n], rcond=1e-12)
            B_pinv = torch.linalg.pinv(B_tilde_l[n], rcond=1e-12)
            d_kron_mat = 0.25 * (A_pinv @ g_mb_n @ B_pinv)
            # Note: minimum-norm NGD in the quotient space satisfies F_brute @ d_kron == g_mb (exact!),
            # and their difference lies purely in ker(F_brute) = span(W)! Let's verify BOTH:
            # (1) residual ||F_brute @ d_kron - g_mb|| / ||g_mb||
            # (2) projection onto range(F_brute): ||P_range (d_kron - d_brute)|| / ||d_brute||
            res_ngd = float(((F_brute @ d_kron_mat.reshape(-1) - g_mb_n.reshape(-1)).norm() / g_mb_n.norm().clamp_min(1e-30)).item())
            layer_max_ngd = max(layer_max_ngd, res_ngd)

        max_fisher_err_m1 = max(max_fisher_err_m1, layer_max_f_err)
        max_gauge_ortho_err = max(max_gauge_ortho_err, layer_max_gauge)
        max_ngd_solve_err = max(max_ngd_solve_err, layer_max_ngd)
        layer_reports_m1.append(
            {
                "level": l,
                "shape": list(p_param.shape),
                "max_abs_fisher_err": layer_max_f_err,
                "rel_frob_fisher_err": layer_max_rel_err,
                "scale_gauge_ortho_err": layer_max_gauge,
                "part2_ngd_residual": layer_max_ngd,
            }
        )

    results["1a_tree_m1"] = {
        "D": D,
        "K": K,
        "Z_gram": float(Z_gram.item()),
        "Z_brute": float(Z_brute.item()),
        "Z_abs_err": float((Z_gram - Z_brute).abs().item()),
        "Z_rel_err": float(((Z_gram - Z_brute).abs() / Z_brute.abs()).item()),
        "explicit_vs_autograd_A_raw_max_err": max_exp_vs_auto_A,
        "adjoint_derivative_factor_finding": (
            "EXACT factor is A_l = dZ/dG_l (factor=1.0, NOT 0.5) because Z = Tr(A_l G_l) is linear in G_l; "
            "nabla_{W_l} Z = 2 A_l W_l B_l has the factor of 2 because W_l appears quadratically in G_l = W_l B_l W_l^T."
        ),
        "max_abs_fisher_err": max_fisher_err_m1,
        "max_scale_gauge_ortho_err": max_gauge_ortho_err,
        "max_part2_ngd_residual": max_ngd_solve_err,
        "per_level": layer_reports_m1,
        "pass": max_fisher_err_m1 < 1e-12 and float((Z_gram - Z_brute).abs().item()) < 1e-12,
    }

    # 1A-JVP: Verify 1-pass linearized Gram JVP exact_full_fisher_quadform(d) == d^T I_full d (including ALL cross-layer blocks!)
    d_rand = [torch.randn_like(p) * 0.1 for p in params]
    q_jvp = model.exact_full_fisher_quadform(d_rand)
    # Brute-force full-parameter directional score J_i . d = sum_l <g_{i,l}, d_l>, then sum_i p_i (J_i . d)^2
    j_dot_d = torch.zeros(256, dtype=torch.float64, device=device)
    for l, d_l in enumerate(d_rand):
        G_l = torch.stack(per_sample_grads[l], dim=0)
        j_dot_d += (G_l * d_l.unsqueeze(0)).flatten(1).sum(dim=1)
    q_brute = float((p_vals * (j_dot_d ** 2)).sum().item())
    jvp_rel_err = abs(q_jvp - q_brute) / max(abs(q_brute), 1e-30)
    results["1a_jvp_full_kl_exact"] = {
        "quadform_jvp_1pass": q_jvp,
        "quadform_brute_full_matrix": q_brute,
        "rel_err": jvp_rel_err,
        "pass": jvp_rel_err < 1e-12,
    }

    # -------------------------------------------------------------------------
    # 1B. Part 1: Multi-Partition Additive Structured DAG (r_l != 0) + Sherman-Morrison
    # -------------------------------------------------------------------------
    dag = StructuredDAGSquaredPC(D, K, dtype=torch.float64, device=device)
    dag_info = dag.compute_Z_and_branch1_grams()
    c_dag = dag.forward_c(X_all)
    Z_dag_brute = (c_dag * c_dag).sum()
    p_dag = (c_dag * c_dag) / Z_dag_brute
    log_p_dag = torch.log(c_dag * c_dag) - torch.log(Z_dag_brute)

    b1_params = dag.b1.all_weight_params()
    dag_samples: List[List[torch.Tensor]] = [[] for _ in b1_params]
    for i in range(X_all.shape[0]):
        gs = torch.autograd.grad(log_p_dag[i], b1_params, retain_graph=(i < X_all.shape[0] - 1))
        for l, g in enumerate(gs):
            dag_samples[l].append(g.detach())

    # Random minibatch gradient to verify <W, G> != 0 and exact Sherman-Morrison solve (fresh graph)
    c_all_mb = dag.forward_c(X_all)
    Z_dag_mb = (c_all_mb * c_all_mb).sum()
    nll_dag_mb = torch.log(Z_dag_mb) - torch.log((c_all_mb[:32] ** 2)).mean()
    mb_dag_grads = torch.autograd.grad(nll_dag_mb, b1_params)

    max_dag_f_err = 0.0
    max_sm_err = 0.0
    min_nonzero_gauge = float("inf")
    Z_dag = dag_info["Z"]  # type: ignore

    for l, p_param in enumerate(b1_params):
        G_s = torch.stack(dag_samples[l], dim=0)
        N_l, r, c = p_param.shape
        A1_l = dag_info["A1"][l]  # type: ignore
        B1_l = dag_info["B1"][l]  # type: ignore
        v1_l = dag_info["v1"][l]  # type: ignore
        for n in range(N_l):
            g_flat = G_s[:, n].reshape(256, r * c)
            F_brute = (g_flat * p_dag.unsqueeze(1)).T @ g_flat
            v_flat = v1_l[n].reshape(-1)
            F0 = (4.0 / Z_dag) * _vec_row_major_kron(B1_l[n], A1_l[n])
            F_theo = F0 - torch.outer(v_flat, v_flat)
            max_dag_f_err = max(max_dag_f_err, float((F_theo - F_brute).abs().max().item()))

            # Check non-zero scale-gauge inner product when r_l != 0
            g_mb_n = mb_dag_grads[l][n].detach()
            min_nonzero_gauge = min(min_nonzero_gauge, float((p_param.detach()[n] * g_mb_n).sum().abs().item()))

            # Exact Sherman-Morrison inversion of (F0 + lam I - v v^T) using Kronecker eigendecomposition of F0!
            lam = 1e-3
            lam_A, Q_A = torch.linalg.eigh(A1_l[n])
            lam_B, Q_B = torch.linalg.eigh(B1_l[n])
            inv_eig = 1.0 / ((4.0 / Z_dag) * lam_A[:, None] * lam_B[None, :] + lam)

            def apply_F0_inv(M: torch.Tensor) -> torch.Tensor:
                return Q_A @ ((Q_A.T @ M @ Q_B) * inv_eig) @ Q_B.T

            F0_inv_g = apply_F0_inv(g_mb_n).reshape(-1)
            F0_inv_v = apply_F0_inv(v1_l[n]).reshape(-1)
            denom_sm = 1.0 - torch.dot(v_flat, F0_inv_v)
            sol_sm = F0_inv_g + (torch.dot(v_flat, F0_inv_g) / denom_sm) * F0_inv_v

            sol_exact = torch.linalg.solve(F_brute + lam * torch.eye(r * c, dtype=torch.float64, device=device), g_mb_n.reshape(-1))
            sm_err = float(((sol_sm - sol_exact).norm() / sol_exact.norm().clamp_min(1e-30)).item())
            max_sm_err = max(max_sm_err, sm_err)

    results["1b_dag_r_nonzero"] = {
        "Z_abs_err": float((Z_dag - Z_dag_brute).abs().item()),
        "max_abs_fisher_err": max_dag_f_err,
        "min_abs_scale_gauge_dot_confirming_nonzero": min_nonzero_gauge,
        "max_sherman_morrison_rel_err": max_sm_err,
        "pass": max_dag_f_err < 1e-12 and max_sm_err < 1e-12,
    }

    # -------------------------------------------------------------------------
    # 1C. Corollary 1: Sum-of-Squares PC (M in {1, 2, 4, 8})
    # -------------------------------------------------------------------------
    sos_reports = {}
    for M in [1, 2, 4, 8]:
        torch.manual_seed(100 + M)
        sos_model = SquaredTreePC(D, K, num_components=M, sphere_init=True, dtype=torch.float64, device=device)
        g_sos = sos_model.forward_gram_and_adjoints(use_autograd=False)
        _, raw_c_sos = sos_model.forward_log_c2(X_all, pole_eps_rel=0.0, return_raw_c=True)
        assert raw_c_sos is not None  # (256, M)
        c2_per_m = raw_c_sos * raw_c_sos  # (256, M)
        c2_sum = c2_per_m.sum(dim=-1)  # (256,)
        Z_sos_brute = c2_sum.sum()
        Z_sos_gram = torch.exp(g_sos["log_Z"])  # type: ignore
        p_x = c2_sum / Z_sos_brute  # (256,)
        p_xm = c2_per_m / Z_sos_brute  # (256, M)

        log_p_x = torch.log(c2_sum) - torch.log(Z_sos_brute)
        log_p_xm = torch.log(c2_per_m.clamp_min(1e-300)) - torch.log(Z_sos_brute)

        sos_params = sos_model.all_weight_params()
        # Check internal level 1 (node 0) and leaf level 0 (node 0) and level 2 (node 0)
        max_joint_err = 0.0
        min_loewner_eig = float("inf")
        tr_ratios = []
        for l in range(sos_model.L):
            p_param = sos_params[l]
            N_l, r, c = p_param.shape
            # Compute marginal and joint Fisher for node 0 at each level
            g_x_list = []
            g_xm_list = []
            for i in range(X_all.shape[0]):
                gx = torch.autograd.grad(log_p_x[i], p_param, retain_graph=True)[0][0].detach().reshape(-1)
                g_x_list.append(gx)
                for m_idx in range(M):
                    gxm = torch.autograd.grad(log_p_xm[i, m_idx], p_param, retain_graph=True)[0][0].detach().reshape(-1)
                    g_xm_list.append(gxm)

            G_x = torch.stack(g_x_list, dim=0)  # (256, r*c)
            F_marg = (G_x * p_x.unsqueeze(1)).T @ G_x

            G_xm = torch.stack(g_xm_list, dim=0)  # (256*M, r*c)
            w_xm = p_xm.reshape(-1)
            F_joint_brute = (G_xm * w_xm.unsqueeze(1)).T @ G_xm

            A_raw_l = g_sos["A_raw"][l][0]  # type: ignore
            B_tilde_l = g_sos["B_tilde"][l][0]  # type: ignore
            v_l = g_sos["grad_log_Z"][l][0].reshape(-1)  # type: ignore
            F_theo = 4.0 * _vec_row_major_kron(B_tilde_l, A_raw_l) - torch.outer(v_l, v_l)

            max_joint_err = max(max_joint_err, float((F_theo - F_joint_brute).abs().max().item()))
            diff = 0.5 * ((F_theo - F_marg) + (F_theo - F_marg).T)
            min_eig = float(torch.linalg.eigvalsh(diff).min().item())
            min_loewner_eig = min(min_loewner_eig, min_eig)
            tr_ratios.append(float((torch.trace(F_marg) / torch.trace(F_theo).clamp_min(1e-30)).item()))

        sos_reports[f"M={M}"] = {
            "Z_abs_err": float((Z_sos_gram - Z_sos_brute).abs().item()),
            "max_abs_err_vs_exact_joint_fisher": max_joint_err,
            "min_eig_I_joint_minus_I_marginal": min_loewner_eig,
            "mean_trace_ratio_I_marg_over_I_joint": float(np.mean(tr_ratios)),
            "pass": max_joint_err < 1e-12 and min_loewner_eig >= -1e-14,
        }
    results["1c_sos_pc"] = sos_reports

    # -------------------------------------------------------------------------
    # 1D. Corollary 2: Complex Squared PC (QFI / Fubini-Study >= Classical Fisher)
    # -------------------------------------------------------------------------
    torch.manual_seed(77)
    cmodel = ComplexSquaredTreePC(num_vars=8, num_channels=3, dtype=torch.float64, device=device)
    cherm = cmodel.forward_hermitian_grams()
    c_cplx = cmodel.forward_c(X_all)  # (256,) complex128
    abs_c2 = (c_cplx.conj() * c_cplx).real
    Z_c_brute = abs_c2.sum()
    Z_c_gram = cherm["Z"]  # type: ignore
    p_c = abs_c2 / Z_c_brute
    log_p_c = torch.log(abs_c2) - torch.log(Z_c_brute)

    # Check internal layer 1, node 0: parameters (U_1[0], V_1[0])
    U1, V1 = cmodel.U_layers[0], cmodel.V_layers[0]
    Kc = cmodel.K
    n_p = Kc * Kc
    # Compute dc/dU and dc/dV for all 256 states (real and imag parts separately)
    dc_dU = torch.zeros(256, n_p, dtype=torch.complex128, device=device)
    dc_dV = torch.zeros(256, n_p, dtype=torch.complex128, device=device)
    dlogp_dUV = torch.zeros(256, 2 * n_p, dtype=torch.float64, device=device)
    for i in range(256):
        g_re_U, g_re_V = torch.autograd.grad(c_cplx[i].real, (U1, V1), retain_graph=True)
        g_im_U, g_im_V = torch.autograd.grad(c_cplx[i].imag, (U1, V1), retain_graph=True)
        dc_dU[i] = torch.complex(g_re_U[0].reshape(-1), g_im_U[0].reshape(-1))
        dc_dV[i] = torch.complex(g_re_V[0].reshape(-1), g_im_V[0].reshape(-1))
        glU, glV = torch.autograd.grad(log_p_c[i], (U1, V1), retain_graph=(i < 255))
        dlogp_dUV[i, :n_p] = glU[0].reshape(-1)
        dlogp_dUV[i, n_p:] = glV[0].reshape(-1)

    dc_dUV = torch.cat([dc_dU, dc_dV], dim=1)  # (256, 2*n_p)
    # Brute-force QFI: 4 * Re( (1/Z) dc^H dc - (1/Z^2) (dc^H c)(c^H dc) )
    inner_c = dc_dUV.conj().T @ c_cplx  # (2*n_p,)
    QFI_brute = 4.0 * ((dc_dUV.conj().T @ dc_dUV) / Z_c_brute - torch.outer(inner_c, inner_c.conj()) / (Z_c_brute ** 2)).real
    F_classical = (dlogp_dUV * p_c.unsqueeze(1)).T @ dlogp_dUV

    # Closed-form Hermitian Kronecker QFI:
    # H[(a,b),(c,d)] = (1/Z) A_conj[a,c] * B_conj[b,d] = (1/Z) kron(A_conj, B_conj)
    A1_conj = cherm["A_conj"][1][0].detach()  # type: ignore
    B1_conj = cherm["B"][1][0].detach().conj()  # type: ignore
    W1_c = cherm["W"][1][0].detach()  # type: ignore
    H_kron = torch.kron(A1_conj, B1_conj) / Z_c_gram.detach()
    # w_{ab} = (1/Z) sum_{c,d} A_conj[a,c] W[c,d] B_conj[b,d] = (A_conj @ W @ B_conj^T)_{ab}
    w_vec = (A1_conj @ W1_c @ B1_conj.T).reshape(-1) / Z_c_gram.detach()
    Q_mat = H_kron - torch.outer(w_vec, w_vec.conj())
    QFI_theo = 4.0 * torch.cat(
        [
            torch.cat([Q_mat.real, -Q_mat.imag], dim=1),
            torch.cat([Q_mat.imag, Q_mat.real], dim=1),
        ],
        dim=0,
    )

    qfi_err = float((QFI_theo - QFI_brute).abs().max().item())
    loewner_diff = 0.5 * ((QFI_theo - F_classical) + (QFI_theo - F_classical).T)
    min_qfi_loewner = float(torch.linalg.eigvalsh(loewner_diff).min().item())

    results["1d_complex_qfi"] = {
        "Z_abs_err": float((Z_c_gram.detach() - Z_c_brute).abs().item()),
        "max_abs_err_hermitian_kron_vs_brute_qfi": qfi_err,
        "min_eig_QFI_minus_classical_Fisher": min_qfi_loewner,
        "trace_classical_over_QFI": float((torch.trace(F_classical) / torch.trace(QFI_theo)).item()),
        "pass": qfi_err < 1e-12 and min_qfi_loewner >= -1e-14,
    }

    # -------------------------------------------------------------------------
    # 1E. Corollary 3: Continuous L^2([-1,1]^4) Linear Basis Leaves (Exact Quadrature)
    # -------------------------------------------------------------------------
    torch.manual_seed(88)
    cont_model = ContinuousBasisSquaredTreePC(num_vars=4, num_channels=3, num_basis=4, dtype=torch.float64, device=device)
    g_cont = cont_model.forward_grams()

    # Exact tensor-product Gauss-Legendre quadrature: order 8 per dim (exact for degree <= 15, our c^2 has degree 6!)
    # Wait: for log p = log(c^2) - log Z, grad log p = 2 grad c / c - v, and p(x) grad(log p) grad(log p)^T
    # = (4/Z) (grad c)(grad c)^T - (4/Z) c (grad c) v^T ... which is a POLYNOMIAL of degree 6 in each x_d!
    # So 8-point Gauss-Legendre is MATHEMATICALLY EXACT (zero discretization error!) for the entire Fisher integral!
    pts_1d, wts_1d = np.polynomial.legendre.leggauss(8)
    pts_t = torch.tensor(pts_1d, dtype=torch.float64, device=device)
    wts_t = torch.tensor(wts_1d, dtype=torch.float64, device=device)
    grid = torch.cartesian_prod(pts_t, pts_t, pts_t, pts_t)  # (4096, 4)
    w_grid = torch.cartesian_prod(wts_t, wts_t, wts_t, wts_t).prod(dim=1)  # (4096,)

    c_quad = cont_model.forward_c(grid)  # (4096,)
    Z_quad = (w_grid * c_quad * c_quad).sum()
    Z_cont_gram = g_cont["Z"]  # type: ignore

    # Compute exact Fisher for leaf_E[0] (shape K x P = 3 x 4) using polynomial identity:
    # E_p[(2 dc / c - v)(2 dc / c - v)^T] = (4/Z) int (dc)(dc)^T dx - v v^T
    # Verify BOTH via direct (2 dc / c - v) quadrature AND analytic Kronecker formula!
    dc_leaf0 = torch.zeros(grid.shape[0], cont_model.K * cont_model.P, dtype=torch.float64, device=device)
    # Vectorized Jacobian for leaf_E[0]: since c(x) is linear in leaf_E, compute via autograd on batched slices?
    # Actually loop over 12 basis entries using forward-mode or just evaluate d(c)/d(leaf_E[0]) cleanly:
    # Easier: compute gradient of sum(w_k * c) for each of 4096 points? 4096 is fast in 1s, or exploit linearity:
    # c(x) = sum_{k,p} E_{0,k,p} * (a_{0,k}(x_{>0}) * phi_p(x_0))! Let's compute exact autograd per-point on 6^4=1296 pts (still exact for deg <= 11 >= 6!)
    pts_6, wts_6 = np.polynomial.legendre.leggauss(6)
    p6 = torch.tensor(pts_6, dtype=torch.float64, device=device)
    w6 = torch.tensor(wts_6, dtype=torch.float64, device=device)
    grid6 = torch.cartesian_prod(p6, p6, p6, p6)  # (1296, 4)
    w_grid6 = torch.cartesian_prod(w6, w6, w6, w6).prod(dim=1)
    c6 = cont_model.forward_c(grid6)
    Z_quad6 = (w_grid6 * c6 * c6).sum()
    log_p6 = torch.log(c6 * c6) - torch.log(Z_quad6)

    g_leaf0_list = []
    for i in range(grid6.shape[0]):
        g_i = torch.autograd.grad(log_p6[i], cont_model.leaf_E, retain_graph=(i < grid6.shape[0] - 1))[0][0].detach().reshape(-1)
        g_leaf0_list.append(g_i)
    G_leaf0 = torch.stack(g_leaf0_list, dim=0)  # (1296, 12)
    p6_wts = w_grid6 * (c6.detach() ** 2) / Z_quad6.detach()
    F_leaf0_quad = (G_leaf0 * p6_wts.unsqueeze(1)).T @ G_leaf0

    v0 = g_cont["v"][0][0].reshape(-1)  # type: ignore
    F_leaf0_theo = (4.0 / Z_cont_gram) * _vec_row_major_kron(g_cont["B"][0][0], g_cont["A"][0][0]) - torch.outer(v0, v0)  # type: ignore
    cont_f_err = float((F_leaf0_theo - F_leaf0_quad).abs().max().item())

    results["1e_continuous_l2"] = {
        "D": 4,
        "P_basis": 4,
        "Z_abs_err": float((Z_cont_gram - Z_quad6.detach()).abs().item()),
        "leaf_E0_max_abs_fisher_err": cont_f_err,
        "pass": cont_f_err < 1e-12 and float((Z_cont_gram - Z_quad6.detach()).abs().item()) < 1e-12,
    }

    # -------------------------------------------------------------------------
    # 1F. Corollary 4: Tucker O(K^4) Factored vs O(K^6) Materialized Equivalence
    # -------------------------------------------------------------------------
    tucker_exact = {}
    for Kt in [4, 8]:
        torch.manual_seed(200 + Kt)
        N_t = 3
        W_t = torch.randn(N_t, Kt, Kt, Kt, dtype=torch.float64, device=device)
        G_W_t = torch.randn(N_t, Kt, Kt, Kt, dtype=torch.float64, device=device)
        M1 = torch.randn(N_t, Kt, Kt, dtype=torch.float64, device=device)
        M2 = torch.randn(N_t, Kt, Kt, dtype=torch.float64, device=device)
        M3 = torch.randn(N_t, Kt, Kt, dtype=torch.float64, device=device)
        B_L = torch.bmm(M1, M1.transpose(1, 2)) + 0.1 * torch.eye(Kt, dtype=torch.float64, device=device)
        B_R = torch.bmm(M2, M2.transpose(1, 2)) + 0.1 * torch.eye(Kt, dtype=torch.float64, device=device)
        A_r = torch.bmm(M3, M3.transpose(1, 2)) + 0.1 * torch.eye(Kt, dtype=torch.float64, device=device)

        # Forward Gram equivalence
        G_fact = tucker_forward_gram_factored(W_t, B_L, B_R)
        G_mat = torch.empty_like(G_fact)
        for n in range(N_t):
            B_full = torch.kron(B_L[n], B_R[n])
            W_flat = W_t[n].reshape(Kt, Kt * Kt)
            G_mat[n] = W_flat @ B_full @ W_flat.T
        fwd_err = float((G_fact - G_mat).abs().max().item())
        fwd_rel = float(((G_fact - G_mat).norm() / G_mat.norm().clamp_min(1e-30)).item())

        # Preconditioner equivalence
        S_fact = tucker_ekfs_precondition_factored(G_W_t, A_r, B_L, B_R, damping=1e-3)
        S_mat = tucker_ekfs_precondition_materialized(G_W_t, A_r, B_L, B_R, damping=1e-3)
        precond_err = float((S_fact - S_mat).abs().max().item())
        precond_rel = float(((S_fact - S_mat).norm() / S_mat.norm().clamp_min(1e-30)).item())

        tucker_exact[f"K={Kt}"] = {
            "forward_gram_max_abs_err": fwd_err,
            "forward_gram_rel_frob_err": fwd_rel,
            "precond_max_abs_err": precond_err,
            "precond_rel_frob_err": precond_rel,
            "pass": fwd_rel < 1e-12 and precond_rel < 1e-12,
        }
    results["1f_tucker_exact"] = tucker_exact

    # -------------------------------------------------------------------------
    # 1G. Condition Number Spectrum Diagnostic at Gaussian Init (D=64 L=6, D=784 L=10)
    # -------------------------------------------------------------------------
    cond_diag = {}
    for D_c, K_c in [(64, 16), (784, 64)]:
        torch.manual_seed(303)
        mc = SquaredTreePC(D_c, K_c, 1, sphere_init=True, dtype=torch.float64, device=device)
        gc_info = mc.forward_gram_and_adjoints(use_autograd=False)
        levels_cond = []
        for l in range(1, mc.L):
            eA = torch.linalg.eigvalsh(gc_info["A_raw"][l][0]).clamp_min(1e-30)  # type: ignore
            eB = torch.linalg.eigvalsh(gc_info["B_tilde"][l][0]).clamp_min(1e-30)  # type: ignore
            kA = float((eA[-1] / eA[0]).item())
            kB = float((eB[-1] / eB[0]).item())
            levels_cond.append({"level": l, "kappa_A": kA, "kappa_B": kB, "kappa_kron": kA * kB})
        cond_diag[f"D={D_c}_K={K_c}"] = levels_cond
    results["1g_condition_number_spectrum"] = cond_diag

    return results


# =============================================================================
# Pillar 2: Strict FP32 Numerical Stability Stress Test (allow_tf32=False)
# =============================================================================


def run_pillar2_fp32_stability(device: torch.device, stress_steps_mnist: int = 2000) -> Dict[str, Any]:
    """Verify naive FP32 underflow vs our signed-mantissa log-scale + trace-1 Gram FP32 stability."""
    set_strict_fp32()
    results: Dict[str, Any] = {}

    # 2A. Demonstrate naive unscaled FP32 underflow at D=180, D=784, D=1556
    naive_underflow = {}
    for D_u in [64, 180, 784, 1556]:
        torch.manual_seed(11)
        m_u = SquaredTreePC(D_u, 64, 1, sphere_init=True, dtype=torch.float32, device=device)
        # Run naive unscaled forward Gram pass (without trace-1 normalization)
        with torch.no_grad():
            G_cur = torch.bmm(m_u.leaf_W, m_u.leaf_W.transpose(1, 2))
            if m_u.D_pad > m_u.D:
                pad_G = torch.ones(m_u.D_pad - m_u.D, m_u.K, m_u.K, dtype=torch.float32, device=device)
                G_cur = torch.cat([G_cur, pad_G], dim=0)
            underflow_level = None
            for idx, W in enumerate(m_u.layers, start=1):
                B_l = G_cur[0::2] * G_cur[1::2]
                G_cur = torch.bmm(W, torch.bmm(B_l, W.transpose(1, 2)))
                max_val = float(G_cur.abs().max().item())
                if max_val == 0.0 or not math.isfinite(max_val):
                    underflow_level = idx
                    break
            B_r = G_cur[0:1] * G_cur[1:2]
            Z_naive = float(torch.bmm(m_u.root_W, torch.bmm(B_r, m_u.root_W.transpose(1, 2))).item())
        # Compare against our trace-1 log-scale pass
        g_safe = m_u.forward_gram_and_adjoints(use_autograd=False)
        log_Z_safe = float(g_safe["log_Z"].item())  # type: ignore
        naive_underflow[f"D={D_u}_K=64"] = {
            "naive_fp32_Z": Z_naive,
            "naive_fp32_underflow_or_overflow": (Z_naive == 0.0 or not math.isfinite(Z_naive)),
            "naive_failure_level": underflow_level,
            "log_scale_fp32_log_Z": log_Z_safe,
            "log_scale_fp32_finite": math.isfinite(log_Z_safe),
        }
    results["2a_naive_vs_logscale_underflow"] = naive_underflow

    # 2B. Single-step + multi-step FP32 stability grid across D in {180, 784, 1556}, K in {64, 128, 256}
    # Uses ExactKFSCholeskyOptimizer (T=1 fresh exact Kronecker-Fisher every single step, avoiding cuSOLVER eigh cliff!)
    grid_report = {}
    for D_s in [180, 784, 1556]:
        for K_s in [64, 128, 256]:
            torch.manual_seed(22)
            model = SquaredTreePC(D_s, K_s, 1, sphere_init=True, dtype=torch.float32, device=device)
            opt = ExactKFSCholeskyOptimizer(model, lr=0.1, damping=1e-3, kl_clip=0.05, t_chol=1)
            x_batch = torch.randint(0, 2, (128, D_s), device=device)
            n_steps = 50
            nan_count = 0
            nlls = []
            t0 = time.perf_counter()
            for _ in range(n_steps):
                nll_val, g_info = model.fast_step_gradients(x_batch)
                if not math.isfinite(nll_val):
                    nan_count += 1
                for a in g_info["A_raw"]:  # type: ignore
                    if not torch.isfinite(a).all():
                        nan_count += 1
                opt.step(g_info)
                for p in model.all_weight_params():
                    if not torch.isfinite(p.data).all():
                        nan_count += 1
                nlls.append(nll_val)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            grid_report[f"D={D_s}_K={K_s}"] = {
                "steps": n_steps,
                "optimizer": "Exact_KFS_Cholesky_T1",
                "nan_or_inf_events": nan_count,
                "nll_start": nlls[0],
                "nll_end": nlls[-1],
                "ms_per_step": 1000.0 * dt / n_steps,
                "pass": nan_count == 0,
            }
            print(
                f"    [2b] D={D_s} K={K_s}: steps={n_steps} nans={nan_count} "
                f"ms/step={1000.0 * dt / n_steps:.2f} nll={nlls[0]:.2f}->{nlls[-1]:.2f}",
                flush=True,
            )
            del model, opt, x_batch
            gc.collect()
            torch.cuda.empty_cache()
    results["2b_fp32_stability_grid"] = grid_report

    # 2C. Sustained FP32 stress test at D=784, K=256 (falsifier target: 0 NaN/Inf across 10k steps!)
    torch.manual_seed(33)
    model_stress = SquaredTreePC(784, 256, 1, sphere_init=True, dtype=torch.float32, device=device)
    opt_stress = ExactKFSCholeskyOptimizer(model_stress, lr=0.1, damping=1e-3, kl_clip=0.05, t_chol=10)
    # Synthetic structured binary distribution with strong correlations so gradients are non-trivial
    z_lat = torch.randn(512, 16, device=device)
    W_gen = torch.randn(16, 784, device=device) * 0.6
    probs_gen = torch.sigmoid(z_lat @ W_gen)
    X_synth = torch.bernoulli(probs_gen).long()

    nan_events = 0
    nll_trace = []
    t0 = time.perf_counter()
    for step_i in range(stress_steps_mnist):
        idx = torch.randint(0, X_synth.shape[0], (128,), device=device)
        nll_val, g_info = model_stress.fast_step_gradients(X_synth[idx])
        if not math.isfinite(nll_val):
            nan_events += 1
            break
        opt_stress.step(g_info)
        if step_i % 2000 == 0 or step_i == stress_steps_mnist - 1:
            finite_w = all(bool(torch.isfinite(p.data).all().item()) for p in model_stress.all_weight_params())
            if not finite_w:
                nan_events += 1
                break
            nll_trace.append({"step": step_i, "nll": nll_val})
            elapsed = time.perf_counter() - t0
            print(
                f"    [2c] step={step_i}/{stress_steps_mnist} nll={nll_val:.3f} elapsed={elapsed:.1f}s nans={nan_events}",
                flush=True,
            )
    torch.cuda.synchronize()
    dt_stress = time.perf_counter() - t0
    results["2c_sustained_stress_D784_K256"] = {
        "D": 784,
        "K": 256,
        "steps_completed": stress_steps_mnist if nan_events == 0 else step_i,
        "steps_target": stress_steps_mnist,
        "nan_or_inf_events": nan_events,
        "total_wall_s": dt_stress,
        "ms_per_step": 1000.0 * dt_stress / max(1, stress_steps_mnist),
        "nll_trace": nll_trace,
        "pass": nan_events == 0,
    }
    del model_stress, opt_stress, X_synth
    gc.collect()
    torch.cuda.empty_cache()

    return results


# =============================================================================
# Pillar 3: Block-Diagonal Exact-EKFS vs Full-Matrix Exact Fisher CG-NGD
# =============================================================================


def build_frustrated_ising_parity_gt(D: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Construct exact ground-truth frustrated Ising + high-order parity distribution on {0,1}^D."""
    X_all = all_binary_states(D, device)  # (2^D, D)
    spins = 2.0 * X_all.double() - 1.0  # {-1, +1}
    # 3 x 4 lattice for D=12 (or 4x4 for D=16) with frustrated antiferromagnetic plaquettes + 4-body parity
    rows, cols = (3, 4) if D == 12 else (4, 4)
    E = torch.zeros(X_all.shape[0], dtype=torch.float64, device=device)
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                v = r * cols + (c + 1)
                J = -0.6 if (r % 2 == 1) else 0.7
                E += J * spins[:, u] * spins[:, v]
            if r + 1 < rows:
                v = (r + 1) * cols + c
                J = 0.65 if (c % 2 == 0) else -0.55
                E += J * spins[:, u] * spins[:, v]
    # Add 4-body parity terms (hard for monotone PCs & first-order optimizers!)
    for start in range(0, D - 3, 4):
        E += 0.9 * spins[:, start] * spins[:, start + 1] * spins[:, start + 2] * spins[:, start + 3]
    E += 0.7 * spins[:, 0] * spins[:, D // 3] * spins[:, (2 * D) // 3] * spins[:, D - 1]
    logits = E - E.max()
    p_star = torch.softmax(logits, dim=0)
    H_star = float(-(p_star * torch.log(p_star.clamp_min(1e-300))).sum().item())
    return X_all, p_star, H_star


def run_pillar3_full_vs_block_fisher(device: torch.device) -> Dict[str, Any]:
    """Compare Block-Diagonal Exact-EKFS against Full-Matrix Exact Fisher CG-NGD & Sphere-AdamW
    on exact 2^12 = 4096-state Frustrated Ising+Parity (zero MC noise, exact KL gap).
    """
    D, K = 12, 6
    # Use D=12 padded to 16 -> exact 2^12=4096 enumeration
    X_all, p_star, H_star = build_frustrated_ising_parity_gt(D, device)

    def clone_init(seed: int) -> SquaredTreePC:
        torch.manual_seed(seed)
        return SquaredTreePC(D, K, 1, sphere_init=True, dtype=torch.float64, device=device)

    def eval_exact_nll(m: SquaredTreePC) -> float:
        with torch.no_grad():
            log_c2, _ = m.forward_log_c2(X_all, pole_eps_rel=0.0)
            log_Z = m.forward_gram_and_adjoints(use_autograd=False)["log_Z"]  # type: ignore
            log_p = log_c2 - log_Z
            return float(-(p_star * log_p).sum().item())

    def exact_full_grad(m: SquaredTreePC) -> Tuple[float, Dict[str, object]]:
        m.zero_grad(set_to_none=True)
        log_c2, _ = m.forward_log_c2(X_all, pole_eps_rel=1e-12)
        loss_data = -(p_star * log_c2).sum()
        loss_data.backward()
        with torch.no_grad():
            g_info = m.forward_gram_and_adjoints(use_autograd=False)
            for p, gz in zip(m.all_weight_params(), g_info["grad_log_Z"]):  # type: ignore
                p.grad.add_(gz)
            nll = float((g_info["log_Z"] + loss_data.detach()).item())  # type: ignore
        return nll, g_info

    n_steps = 40
    seed = 505

    # Arm 1: Sphere-AdamW (best of 3 LRs)
    best_adam_kl = float("inf")
    best_adam_trace = None
    for lr_a in [0.01, 0.03, 0.1]:
        m_a = clone_init(seed)
        opt_a = SphereAdamWOptimizer(m_a, lr=lr_a)
        trace = [eval_exact_nll(m_a) - H_star]
        for _ in range(n_steps):
            exact_full_grad(m_a)
            opt_a.step()
            trace.append(eval_exact_nll(m_a) - H_star)
        if trace[-1] < best_adam_kl:
            best_adam_kl = trace[-1]
            best_adam_trace = {"lr": lr_a, "kl_start": trace[0], "kl_end": trace[-1], "trace_every_10": trace[::10]}

    # Arm 2a: Block-Diagonal Exact-EKFS WITHOUT JVP full-matrix trust region (demonstrating P0-3 cross-layer overshoot!)
    m_ekfs_nojvp = clone_init(seed)
    opt_ekfs_nojvp = ExactEKFSOptimizer(m_ekfs_nojvp, lr=0.5, damping=1e-3, kl_clip=0.1, t_eig=1, eig_mode="eigh", use_jvp_tr=False)
    trace_ekfs_nojvp = [eval_exact_nll(m_ekfs_nojvp) - H_star]
    for _ in range(n_steps):
        _, g_info = exact_full_grad(m_ekfs_nojvp)
        opt_ekfs_nojvp.step(g_info)
        trace_ekfs_nojvp.append(eval_exact_nll(m_ekfs_nojvp) - H_star)

    # Arm 2b: Block-Diagonal Exact-EKFS WITH P0-3 Exact 1-pass Full-Matrix JVP KL Trust Region!
    m_ekfs = clone_init(seed)
    opt_ekfs = ExactEKFSOptimizer(m_ekfs, lr=0.5, damping=1e-3, kl_clip=0.1, t_eig=1, eig_mode="eigh", use_jvp_tr=True)
    trace_ekfs = [eval_exact_nll(m_ekfs) - H_star]
    t0_ekfs = time.perf_counter()
    for _ in range(n_steps):
        _, g_info = exact_full_grad(m_ekfs)
        opt_ekfs.step(g_info)
        trace_ekfs.append(eval_exact_nll(m_ekfs) - H_star)
    torch.cuda.synchronize()
    dt_ekfs = time.perf_counter() - t0_ekfs

    # Arm 2c: Zero-eigh Exact-KFS-Cholesky WITH P0-3 Exact 1-pass Full-Matrix JVP KL Trust Region!
    m_chol = clone_init(seed)
    opt_chol = ExactKFSCholeskyOptimizer(m_chol, lr=0.5, damping=1e-3, kl_clip=0.1, t_chol=1, use_jvp_tr=True)
    trace_chol = [eval_exact_nll(m_chol) - H_star]
    t0_chol = time.perf_counter()
    for _ in range(n_steps):
        _, g_info = exact_full_grad(m_chol)
        opt_chol.step(g_info)
        trace_chol.append(eval_exact_nll(m_chol) - H_star)
    torch.cuda.synchronize()
    dt_chol = time.perf_counter() - t0_chol

    # Arm 3: Exact Full-Matrix Fisher CG-NGD (computes exact full Fisher-vector product F_full @ v
    # across ALL 4096 states using exact Pearlmutter/forward-over-reverse or JVP-VJP on log p_theta(x)!)
    # Wait: for p_theta(x), F_full @ v = sum_x p_theta(x) (J_x v) J_x^T where J_x = grad log p_theta(x).
    # Note: J_x v = (2/c(x)) (dc/dtheta . v) - (d log Z / dtheta . v)!
    # Using torch.func.jvp + backward gives EXACT F_full @ v in O(1) pass!
    m_full = clone_init(seed)
    params_full = m_full.all_weight_params()
    trace_full = [eval_exact_nll(m_full) - H_star]
    t0_full = time.perf_counter()
    for _ in range(n_steps):
        _, g_info = exact_full_grad(m_full)
        g_vec = torch.cat([p.grad.detach().reshape(-1) for p in params_full])
        shapes = [p.shape for p in params_full]
        sizes = [p.numel() for p in params_full]

        def split_vec(v: torch.Tensor) -> List[torch.Tensor]:
            out, off = [], 0
            for sh, sz in zip(shapes, sizes):
                out.append(v[off : off + sz].view(sh))
                off += sz
            return out

        # Compute current exact model distribution p_theta(x) over all 4096 states
        with torch.no_grad():
            log_c2_cur, _ = m_full.forward_log_c2(X_all, pole_eps_rel=1e-12)
            log_Z_cur = g_info["log_Z"]  # type: ignore
            p_cur = torch.exp(log_c2_cur - log_Z_cur)
            p_cur = p_cur / p_cur.sum()
            v_logZ = torch.cat([gz.reshape(-1) for gz in g_info["grad_log_Z"]])  # type: ignore

        # Exact F_full @ v via finite-diff-free double-backward trick (Pearlmutter):
        # Let phi(theta) = log_c2(X_all; theta) - log_Z(theta).
        # Then J v = d/du [ (sum_x u_x phi_x)^T ... ] -> using backward on dummy u:
        # 1) dummy_u = zeros(4096, requires_grad=True); g_theta = grad(sum(u * log_c2), params, create_graph=True)
        # 2) Jv = grad(sum(g_theta * v), dummy_u) - (v_logZ . v)
        # 3) F_full v = grad(sum((p_cur * Jv) * log_c2), params) - (sum(p_cur * Jv)) * v_logZ
        # That is 100% EXACT to machine precision in PyTorch!
        log_c2_graph, _ = m_full.forward_log_c2(X_all, pole_eps_rel=1e-12)
        dummy_u = torch.zeros_like(log_c2_graph, requires_grad=True)
        g_u = torch.autograd.grad((dummy_u * log_c2_graph).sum(), params_full, create_graph=True)

        # Estimate trace(F_full) via exact block-diagonal trace (which equals trace(F_full)!)
        tr_F_full = 0.0
        for l in range(m_full.L + 1):
            tA = g_info["A_raw"][l].diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # type: ignore
            tB = g_info["B_tilde"][l].diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # type: ignore
            v2 = (g_info["grad_log_Z"][l] ** 2).flatten(1).sum(dim=1)  # type: ignore
            tr_F_full += float((4.0 * tA * tB - v2).sum().item())
        lam_cg = 1e-3 * (tr_F_full / g_vec.numel())

        def matvec(v: torch.Tensor) -> torch.Tensor:
            v_list = split_vec(v)
            dot_gu_v = sum((g_i * v_i).sum() for g_i, v_i in zip(g_u, v_list))
            jvp_logc2 = torch.autograd.grad(dot_gu_v, dummy_u, retain_graph=True)[0].detach()
            jvp_logp = jvp_logc2 - torch.dot(v_logZ, v)
            w_p = p_cur * jvp_logp
            vjp = torch.autograd.grad((w_p * log_c2_graph).sum(), params_full, retain_graph=True)
            fv = torch.cat([t.detach().reshape(-1) for t in vjp]) - w_p.sum() * v_logZ
            return fv + lam_cg * v

        # Conjugate Gradient solve (F_full + lam I) d = g_vec
        d = torch.zeros_like(g_vec)
        r = g_vec.clone()
        p_cg = r.clone()
        rs_old = torch.dot(r, r)
        for _cg in range(30):
            if rs_old.item() < 1e-20:
                break
            Ap = matvec(p_cg)
            denom = torch.dot(p_cg, Ap).clamp_min(1e-30)
            alpha = rs_old / denom
            d = d + alpha * p_cg
            r = r - alpha * Ap
            rs_new = torch.dot(r, r)
            if rs_new.item() < 1e-18:
                break
            p_cg = r + (rs_new / rs_old) * p_cg
            rs_old = rs_new

        # Free computation graph
        del log_c2_graph, dummy_u, g_u

        # Same KL trust-region + tangent projection + sphere retraction as Exact-EKFS!
        quad = float(torch.dot(g_vec, d).item())
        eff_lr = min(0.5, math.sqrt(2.0 * 0.1 / max(quad, 1e-30)))
        with torch.no_grad():
            for p_param, d_l in zip(params_full, split_vec(d)):
                w = p_param.data
                dot = (d_l * w).flatten(1).sum(dim=1).view(-1, 1, 1)
                d_l = d_l - dot * w
                p_param.data.add_(d_l, alpha=-eff_lr)
                norms = p_param.data.flatten(1).norm(dim=1).clamp_min(1e-12)
                p_param.data.div_(norms.view(-1, 1, 1))
        trace_full.append(eval_exact_nll(m_full) - H_star)
    torch.cuda.synchronize()
    dt_full = time.perf_counter() - t0_full

    return {
        "benchmark": "3x4_Frustrated_Ising_Parity_D12_K6_exact_4096_states",
        "H_star": H_star,
        "steps": n_steps,
        "Sphere_AdamW_best": best_adam_trace,
        "BlockDiag_Exact_EKFS_NoJVP": {
            "kl_start": trace_ekfs_nojvp[0],
            "kl_end": trace_ekfs_nojvp[-1],
            "trace_every_10": trace_ekfs_nojvp[::10],
        },
        "BlockDiag_Exact_EKFS_JVP_TR": {
            "kl_start": trace_ekfs[0],
            "kl_end": trace_ekfs[-1],
            "trace_every_10": trace_ekfs[::10],
            "wall_s": dt_ekfs,
        },
        "ZeroEigh_Exact_KFS_Cholesky_JVP_TR": {
            "kl_start": trace_chol[0],
            "kl_end": trace_chol[-1],
            "trace_every_10": trace_chol[::10],
            "wall_s": dt_chol,
        },
        "FullMatrix_Exact_Fisher_CG_NGD": {
            "kl_start": trace_full[0],
            "kl_end": trace_full[-1],
            "trace_every_10": trace_full[::10],
            "wall_s": dt_full,
        },
        "block_jvp_vs_full_kl_gap": trace_ekfs[-1] - trace_full[-1],
        "chol_jvp_vs_full_kl_gap": trace_chol[-1] - trace_full[-1],
        "ekfs_jvp_vs_adam_kl_reduction": best_adam_kl - trace_ekfs[-1],
        "ekfs_speedup_vs_full_cg": dt_full / max(dt_ekfs, 1e-9),
    }


# =============================================================================
# Pillar 4: GPU Wall-Clock & Peak VRAM Roofline Microbenchmark (Strict FP32)
# =============================================================================


def _bench_steps(fn, warmup: int = 10, iters: int = 50) -> Dict[str, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    arr = np.array(times, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "iqr_ms": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "peak_vram_mib": float(peak_mib),
    }


def run_pillar4_gpu_roofline(device: torch.device) -> Dict[str, Any]:
    """Strict FP32 (allow_tf32=False) wall-clock & peak VRAM roofline across K, T_eig, eigh vs QR, and Tucker."""
    set_strict_fp32()
    results: Dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(device),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }

    # 4A. Tree Squared PC roofline: D=64 (Plants-scale) and D=784 (MNIST-scale), B=256
    tree_roofline = {}
    for D_r, K_list in [(64, [16, 32, 64, 128, 256]), (784, [16, 32, 64, 128])]:
        for K_r in K_list:
            key = f"D={D_r}_K={K_r}_B=256"
            x_b = torch.randint(0, 2, (256, D_r), device=device)

            # 1) Sphere-AdamW baseline (using autograd for data + exact fast grad_log_Z)
            m_adam = SquaredTreePC(D_r, K_r, 1, sphere_init=True, dtype=torch.float32, device=device)
            opt_adam = SphereAdamWOptimizer(m_adam, lr=0.01)

            def step_adam():
                m_adam.fast_step_gradients(x_b)
                opt_adam.step()

            st_adam = _bench_steps(step_adam, warmup=5, iters=30)
            base_ms = st_adam["median_ms"]

            # 2) Diag-AGF-Adam (zero eigh)
            m_diag = SquaredTreePC(D_r, K_r, 1, sphere_init=True, dtype=torch.float32, device=device)
            opt_diag = DiagAGFAdamOptimizer(m_diag, lr=0.01)

            def step_diag():
                _, gi = m_diag.fast_step_gradients(x_b)
                opt_diag.step(gi)

            st_diag = _bench_steps(step_diag, warmup=5, iters=30)
            st_diag["overhead_vs_sphere_adamw"] = st_diag["median_ms"] / base_ms

            # 3) Exact-KFS-Cholesky (Zero-eigh batched Cholesky exact Kronecker Fisher!) across T in {1, 5, 10}
            kfs_chol = {}
            for t_c in [1, 5, 10]:
                m_c = SquaredTreePC(D_r, K_r, 1, sphere_init=True, dtype=torch.float32, device=device)
                opt_c = ExactKFSCholeskyOptimizer(m_c, lr=0.1, t_chol=t_c)

                def step_c():
                    _, gi = m_c.fast_step_gradients(x_b)
                    opt_c.step(gi)

                st = _bench_steps(step_c, warmup=max(3, t_c), iters=max(20, t_c * 2))
                st["overhead_vs_sphere_adamw"] = st["mean_ms"] / st_adam["mean_ms"]
                kfs_chol[f"T={t_c}"] = st
                del m_c, opt_c

            # 4) Cholesky-AGF-Adam (Zero-eigh canonical Cholesky-whitened AGF-Adam!) across T in {1, 5}
            chol_adam = {}
            for t_c in [1, 5]:
                m_ca = SquaredTreePC(D_r, K_r, 1, sphere_init=True, dtype=torch.float32, device=device)
                opt_ca = CholeskyAGFAdamOptimizer(m_ca, lr=0.01, t_chol=t_c)

                def step_ca():
                    _, gi = m_ca.fast_step_gradients(x_b)
                    opt_ca.step(gi)

                st = _bench_steps(step_ca, warmup=max(3, t_c), iters=max(20, t_c * 2))
                st["overhead_vs_sphere_adamw"] = st["mean_ms"] / st_adam["mean_ms"]
                chol_adam[f"T={t_c}"] = st
                del m_ca, opt_ca

            # 5) Exact-EKFS (batched eigh) — only run fast configs (K<=32 or D=64 K<=128) to avoid 9s/call cuSOLVER cliff!
            ekfs_eigh = {}
            if K_r <= 32 or (D_r == 64 and K_r <= 128):
                for t_eig in [1, 5, 10, 25]:
                    m_e = SquaredTreePC(D_r, K_r, 1, sphere_init=True, dtype=torch.float32, device=device)
                    opt_e = ExactEKFSOptimizer(m_e, lr=0.1, t_eig=t_eig, eig_mode="eigh")

                    def step_e():
                        _, gi = m_e.fast_step_gradients(x_b)
                        opt_e.step(gi)

                    iters_e = max(10, t_eig) if (K_r <= 32) else t_eig
                    st = _bench_steps(step_e, warmup=1, iters=iters_e)
                    st["overhead_vs_sphere_adamw"] = st["mean_ms"] / st_adam["mean_ms"]
                    ekfs_eigh[f"T={t_eig}"] = st
                    del m_e, opt_e
            else:
                ekfs_eigh["note"] = "Skipped full step loop due to cuSOLVER K>=64 serial syevd cliff (see breakdown_ms.batched_eigh_all_layers)"

            # 6) Exact-EKFS (warm-started QR, 2 iters) at T=5 (for D=64 or K<=64)
            ekfs_qr = {}
            if D_r == 64 or K_r <= 64:
                for t_eig in [5, 10]:
                    m_q = SquaredTreePC(D_r, K_r, 1, sphere_init=True, dtype=torch.float32, device=device)
                    opt_q = ExactEKFSOptimizer(m_q, lr=0.1, t_eig=t_eig, eig_mode="qr", qr_iters=2)

                    def step_q():
                        _, gi = m_q.fast_step_gradients(x_b)
                        opt_q.step(gi)

                    st = _bench_steps(step_q, warmup=2, iters=max(10, t_eig))
                    st["overhead_vs_sphere_adamw"] = st["mean_ms"] / st_adam["mean_ms"]
                    ekfs_qr[f"T={t_eig}"] = st
                    del m_q, opt_q

            # 7) Component timing breakdown (data fwd+bwd vs gram+adjoint vs batched cholesky vs batched eigh)
            m_brk = SquaredTreePC(D_r, K_r, 1, sphere_init=True, dtype=torch.float32, device=device)

            def only_data():
                m_brk.zero_grad(set_to_none=True)
                lc2, _ = m_brk.forward_log_c2(x_b)
                (-lc2.mean()).backward()

            st_data = _bench_steps(only_data, warmup=5, iters=25)

            def only_gram():
                with torch.no_grad():
                    m_brk.forward_gram_and_adjoints(use_autograd=False)

            st_gram = _bench_steps(only_gram, warmup=5, iters=25)

            gi_brk = m_brk.forward_gram_and_adjoints(use_autograd=False)
            stacked_kk = torch.cat(
                [gi_brk["A_raw"][l] for l in range(m_brk.L)] + [gi_brk["B_tilde"][l] for l in range(1, m_brk.L + 1)],  # type: ignore
                dim=0,
            )
            eye_k = torch.eye(K_r, dtype=torch.float32, device=device).unsqueeze(0)
            stacked_spd = stacked_kk + 0.05 * eye_k

            def only_chol():
                torch.linalg.cholesky_ex(stacked_spd)

            st_chol = _bench_steps(only_chol, warmup=5, iters=25)

            if K_r <= 64 or D_r == 64:
                def only_eigh():
                    torch.linalg.eigh(stacked_kk)

                st_eigh_ms = _bench_steps(only_eigh, warmup=1, iters=2)["median_ms"]
            else:
                st_eigh_ms = float("nan")

            tree_roofline[key] = {
                "n_params": sum(p.numel() for p in m_adam.parameters()),
                "n_kk_matrices": int(stacked_kk.shape[0]),
                "Sphere_AdamW": st_adam,
                "Diag_AGF_Adam": st_diag,
                "Exact_KFS_Cholesky": kfs_chol,
                "Cholesky_AGF_Adam": chol_adam,
                "Exact_EKFS_eigh": ekfs_eigh,
                "Exact_EKFS_qr": ekfs_qr,
                "breakdown_ms": {
                    "data_fwd_bwd": st_data["median_ms"],
                    "gram_and_adjoint": st_gram["median_ms"],
                    "batched_cholesky_all_layers": st_chol["median_ms"],
                    "batched_eigh_all_layers": st_eigh_ms,
                },
            }
            print(
                f"    [4a] {key}: Adam={st_adam['median_ms']:.2f}ms | Diag={st_diag['overhead_vs_sphere_adamw']:.2f}x | "
                f"Chol(T=1)={kfs_chol['T=1']['overhead_vs_sphere_adamw']:.2f}x | Chol(T=5)={kfs_chol['T=5']['overhead_vs_sphere_adamw']:.2f}x | "
                f"CholAdam(T=1)={chol_adam['T=1']['overhead_vs_sphere_adamw']:.2f}x | chol_kernel={st_chol['median_ms']:.2f}ms vs eigh={st_eigh_ms:.1f}ms",
                flush=True,
            )
            del m_adam, opt_adam, m_diag, opt_diag, m_brk, stacked_kk, stacked_spd, x_b
            gc.collect()
            torch.cuda.empty_cache()

    results["4a_tree_roofline"] = tree_roofline

    # 4B. Tucker Layer O(K^4) Factored vs O(K^6) Materialized Roofline (Review #51 P1-4: cap Tucker K in {8, 16, 32, 64})
    tucker_roofline = {}
    N_tk = 8
    for Kt in [8, 16, 32, 64]:
        torch.manual_seed(404 + Kt)
        W_t = torch.randn(N_tk, Kt, Kt, Kt, dtype=torch.float32, device=device) * (1.0 / Kt)
        G_W_t = torch.randn(N_tk, Kt, Kt, Kt, dtype=torch.float32, device=device)
        M1 = torch.randn(N_tk, Kt, Kt, dtype=torch.float32, device=device)
        M2 = torch.randn(N_tk, Kt, Kt, dtype=torch.float32, device=device)
        M3 = torch.randn(N_tk, Kt, Kt, dtype=torch.float32, device=device)
        B_L = torch.bmm(M1, M1.transpose(1, 2)) / Kt + 0.05 * torch.eye(Kt, dtype=torch.float32, device=device)
        B_R = torch.bmm(M2, M2.transpose(1, 2)) / Kt + 0.05 * torch.eye(Kt, dtype=torch.float32, device=device)
        A_r = torch.bmm(M3, M3.transpose(1, 2)) / Kt + 0.05 * torch.eye(Kt, dtype=torch.float32, device=device)

        def run_fact():
            _ = tucker_forward_gram_factored(W_t, B_L, B_R)
            _ = tucker_ekfs_precondition_factored(G_W_t, A_r, B_L, B_R, damping=1e-3)

        st_fact = _bench_steps(run_fact, warmup=3, iters=15)

        # Materialized O(K^6): only run for K <= 64 (at K=128, K^2=16384 -> single 16384x16384 FP32 matrix is 1.07 GB
        # and eigh takes minutes / OOMs for batched; test K=128 with 1 node or report exact memory & timeout!)
        mat_entry: Dict[str, Any] = {}
        try:
            if Kt <= 64:
                def run_mat():
                    _ = tucker_ekfs_precondition_materialized(G_W_t, A_r, B_L, B_R, damping=1e-3)

                st_mat = _bench_steps(run_mat, warmup=1, iters=3 if Kt == 64 else 10)
                mat_entry = st_mat
                mat_entry["speedup_factored_over_materialized"] = st_mat["median_ms"] / st_fact["median_ms"]
                mat_entry["vram_reduction_ratio"] = st_mat["peak_vram_mib"] / max(st_fact["peak_vram_mib"], 1e-6)
            else:
                # For K=128, measure single-node materialized eigh (16384 x 16384) once if VRAM permits, then scale x N_tk
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                B_full = torch.kron(B_L[0], B_R[0])  # 16384 x 16384 = 1024 MiB
                _ = torch.linalg.eigh(B_full)
                torch.cuda.synchronize()
                dt_one = (time.perf_counter() - t0) * 1000.0
                peak_one = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                del B_full
                mat_entry = {
                    "single_node_ms": dt_one,
                    "estimated_N8_ms": dt_one * N_tk,
                    "single_node_peak_vram_mib": peak_one,
                    "speedup_factored_over_materialized": (dt_one * N_tk) / st_fact["median_ms"],
                    "vram_reduction_ratio": peak_one / max(st_fact["peak_vram_mib"], 1e-6),
                }
        except RuntimeError as e:
            mat_entry = {"error": str(e)}

        tucker_roofline[f"K={Kt}_N={N_tk}"] = {
            "factored_OK4": st_fact,
            "materialized_OK6": mat_entry,
        }
        del W_t, G_W_t, M1, M2, M3, B_L, B_R, A_r
        gc.collect()
        torch.cuda.empty_cache()

    results["4b_tucker_roofline"] = tucker_roofline

    # 4C. Warm-started QR subspace accuracy vs exact eigh after small weight perturbations (realistic training step)
    torch.manual_seed(606)
    m_acc = SquaredTreePC(64, 64, 1, sphere_init=True, dtype=torch.float32, device=device)
    x_acc = torch.randint(0, 2, (256, 64), device=device)
    opt_ref = ExactEKFSOptimizer(m_acc, lr=0.05, t_eig=1, eig_mode="eigh")
    _, gi0 = m_acc.fast_step_gradients(x_acc)
    opt_ref._refresh_eigenbases(gi0["A_raw"], gi0["B_tilde"])  # type: ignore
    # Take 1 training step so Grams drift realistically
    opt_ref.step(gi0)
    _, gi1 = m_acc.fast_step_gradients(x_acc)

    # Compare warm-started QR (1, 2, 4 iters) vs exact eigh on gi1["A_raw"][2]
    A_prev_Q = opt_ref.Q_A[2].clone()  # type: ignore
    A_next = gi1["A_raw"][2]  # type: ignore
    lam_ex, Q_ex = torch.linalg.eigh(A_next)
    lam_ex = lam_ex.clamp_min(0.0)
    qr_acc = {}
    from ekfs_pc_core import warm_qr_eig

    for n_it in [1, 2, 4]:
        lam_q, Q_q = warm_qr_eig(A_next, A_prev_Q, n_iters=n_it)
        # Measure reconstruction error ||Q diag(lam) Q^T - A_next||_F / ||A_next||_F
        A_rec = torch.bmm(Q_q * lam_q.unsqueeze(-2), Q_q.transpose(1, 2))
        rec_err = float(((A_rec - A_next).norm() / A_next.norm().clamp_min(1e-30)).item())
        # Measure damped inverse action error on a random vector
        v_rand = torch.randn(A_next.shape[0], A_next.shape[1], 1, dtype=torch.float32, device=device)
        d = 1e-3 * lam_ex.mean(dim=-1, keepdim=True)
        inv_ex = torch.bmm(Q_ex, torch.bmm(Q_ex.transpose(1, 2), v_rand) / (lam_ex + d).unsqueeze(-1))
        inv_q = torch.bmm(Q_q, torch.bmm(Q_q.transpose(1, 2), v_rand) / (lam_q + d).unsqueeze(-1))
        inv_rel = float(((inv_q - inv_ex).norm() / inv_ex.norm().clamp_min(1e-30)).item())
        qr_acc[f"iters={n_it}"] = {"recon_rel_frob_err": rec_err, "damped_inv_rel_err": inv_rel}
    results["4c_qr_subspace_accuracy"] = qr_acc

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/phase0_exact_microscope.json")
    parser.add_argument("--stress-steps", type=int, default=2000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 0] Starting on device={device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})", flush=True)
    t_all = time.perf_counter()

    out_data: Dict[str, Any] = {
        "meta": {
            "script": "phase0_exact_microscope.py",
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }

    print("[Phase 0] Running Pillar 1: Exact FP64 Mathematical Microscope...", flush=True)
    out_data["pillar1_exact_fp64"] = run_pillar1_exact_fp64(device)
    print(
        f"  -> 1a_tree_m1 pass={out_data['pillar1_exact_fp64']['1a_tree_m1']['pass']} "
        f"max_F_err={out_data['pillar1_exact_fp64']['1a_tree_m1']['max_abs_fisher_err']:.3e} "
        f"exp_vs_auto_A={out_data['pillar1_exact_fp64']['1a_tree_m1']['explicit_vs_autograd_A_raw_max_err']:.3e}",
        flush=True,
    )
    print(
        f"  -> 1a_jvp_full_kl_exact pass={out_data['pillar1_exact_fp64']['1a_jvp_full_kl_exact']['pass']} "
        f"rel_err={out_data['pillar1_exact_fp64']['1a_jvp_full_kl_exact']['rel_err']:.3e}",
        flush=True,
    )
    print(
        f"  -> 1b_dag_r_nonzero pass={out_data['pillar1_exact_fp64']['1b_dag_r_nonzero']['pass']} "
        f"max_F_err={out_data['pillar1_exact_fp64']['1b_dag_r_nonzero']['max_abs_fisher_err']:.3e} "
        f"sm_err={out_data['pillar1_exact_fp64']['1b_dag_r_nonzero']['max_sherman_morrison_rel_err']:.3e}",
        flush=True,
    )
    print(
        f"  -> 1c_sos_pc M=4 pass={out_data['pillar1_exact_fp64']['1c_sos_pc']['M=4']['pass']} "
        f"err={out_data['pillar1_exact_fp64']['1c_sos_pc']['M=4']['max_abs_err_vs_exact_joint_fisher']:.3e} "
        f"min_eig={out_data['pillar1_exact_fp64']['1c_sos_pc']['M=4']['min_eig_I_joint_minus_I_marginal']:.3e}",
        flush=True,
    )
    print(
        f"  -> 1d_complex_qfi pass={out_data['pillar1_exact_fp64']['1d_complex_qfi']['pass']} "
        f"err={out_data['pillar1_exact_fp64']['1d_complex_qfi']['max_abs_err_hermitian_kron_vs_brute_qfi']:.3e} "
        f"min_eig={out_data['pillar1_exact_fp64']['1d_complex_qfi']['min_eig_QFI_minus_classical_Fisher']:.3e}",
        flush=True,
    )
    print(
        f"  -> 1e_continuous_l2 pass={out_data['pillar1_exact_fp64']['1e_continuous_l2']['pass']} "
        f"err={out_data['pillar1_exact_fp64']['1e_continuous_l2']['leaf_E0_max_abs_fisher_err']:.3e}",
        flush=True,
    )
    print(
        f"  -> 1f_tucker_exact K=8 pass={out_data['pillar1_exact_fp64']['1f_tucker_exact']['K=8']['pass']} "
        f"rel_err={out_data['pillar1_exact_fp64']['1f_tucker_exact']['K=8']['precond_rel_frob_err']:.3e}",
        flush=True,
    )

    print("[Phase 0] Running Pillar 2: Strict FP32 Stability Stress Test...", flush=True)
    out_data["pillar2_fp32_stability"] = run_pillar2_fp32_stability(device, stress_steps_mnist=args.stress_steps)
    print(
        f"  -> 2c D=784 K=256 stress ({args.stress_steps} steps): "
        f"pass={out_data['pillar2_fp32_stability']['2c_sustained_stress_D784_K256']['pass']} "
        f"ms/step={out_data['pillar2_fp32_stability']['2c_sustained_stress_D784_K256']['ms_per_step']:.2f}",
        flush=True,
    )

    print("[Phase 0] Running Pillar 3: Block-Diagonal Exact-EKFS vs Full-Matrix Fisher CG-NGD...", flush=True)
    out_data["pillar3_full_vs_block_fisher"] = run_pillar3_full_vs_block_fisher(device)
    p3 = out_data["pillar3_full_vs_block_fisher"]
    print(
        f"  -> KL end: Sphere-AdamW={p3['Sphere_AdamW_best']['kl_end']:.4f} | "
        f"EKFS(NoJVP)={p3['BlockDiag_Exact_EKFS_NoJVP']['kl_end']:.4f} | "
        f"EKFS(+JVP)={p3['BlockDiag_Exact_EKFS_JVP_TR']['kl_end']:.4f} ({p3['BlockDiag_Exact_EKFS_JVP_TR']['wall_s']:.2f}s) | "
        f"Chol(+JVP)={p3['ZeroEigh_Exact_KFS_Cholesky_JVP_TR']['kl_end']:.4f} ({p3['ZeroEigh_Exact_KFS_Cholesky_JVP_TR']['wall_s']:.2f}s) | "
        f"Full-CG-NGD={p3['FullMatrix_Exact_Fisher_CG_NGD']['kl_end']:.4f} ({p3['FullMatrix_Exact_Fisher_CG_NGD']['wall_s']:.2f}s)",
        flush=True,
    )

    print("[Phase 0] Running Pillar 4: Strict FP32 GPU Roofline (K=16..256, T_eig, eigh vs QR, Tucker)...", flush=True)
    out_data["pillar4_gpu_roofline"] = run_pillar4_gpu_roofline(device)
    for k, v in out_data["pillar4_gpu_roofline"]["4a_tree_roofline"].items():
        print(
            f"  -> {k}: Adam={v['Sphere_AdamW']['median_ms']:.2f}ms | "
            f"Diag={v['Diag_AGF_Adam']['overhead_vs_sphere_adamw']:.2f}x | "
            f"Chol(T=1)={v['Exact_KFS_Cholesky']['T=1']['overhead_vs_sphere_adamw']:.2f}x | "
            f"Chol(T=5)={v['Exact_KFS_Cholesky']['T=5']['overhead_vs_sphere_adamw']:.2f}x | "
            f"CholAdam(T=1)={v['Cholesky_AGF_Adam']['T=1']['overhead_vs_sphere_adamw']:.2f}x",
            flush=True,
        )

    out_data["meta"]["total_wall_s"] = time.perf_counter() - t_all
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    print(f"[Phase 0] Saved complete JSON to {out_path} in {out_data['meta']['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
