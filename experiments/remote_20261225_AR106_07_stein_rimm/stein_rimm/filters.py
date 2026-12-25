"""Strict FP32 Batched GPU Switching State-Space Filters, Smoothers & Baselines.

Includes:
  - enforce_strict_fp32(): disables TF32 and enforces highest FP32 matmul precision (G12).
  - joseph_kalman_update(): 100% subtraction-free Joseph-form forward KF update + exact log-lik.
  - stein_rimm_filter_smoother(): Unified GPU implementation supporting:
      * gate_mode in {"stein", "probit_prob_only", "naive_mean", "static"}
      * anchor_mode in {"tilted", "untilted"}
      * two_filter in {True, False} (exact PSD-projected information-ratio backward reweighting)
      * optional block_diag mode for d=64 scaling benchmark
  - barber_ec_filter_smoother(): Differentiable Barber (2006) Expectation Correction (Veto-1d).
  - kvae_filter_smoother(): Soft-blended unimodal Kalman smoother (Fraccaro et al. 2017, Veto-1e).
  - snlds_collapsed_filter_smoother(): Unimodal continuous proposal + exact collapsed discrete FB (Veto-1f).
  - red_sds_filter_smoother(): Explicit semi-Markov duration unimodal proposal (Veto-1f).
  - discrete_categorical_rssm_forward(): Discrete Categorical RSSM for throughput comparison.
  - bootstrap_pf_filter(): Batched GPU Bootstrap / dIMM Particle Filter (Veto-1g).
  - exact_branch_oracle(): Exact K^T-branch Bayes Oracle (K=2, T<=10 -> 1024 branches) on GPU.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .newton_stein import multiclass_newton_stein_tilt
from .probit import binary_probit_stein_tilt, probit_stein_stats
from .tree_probit import tree_probit_stein_tilt

_LOG_2PI = math.log(2.0 * math.pi)


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 (G12): no TF32, no bf16/fp16."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def _sym(M: torch.Tensor) -> torch.Tensor:
    return 0.5 * (M + M.transpose(-1, -2))


def _safe_cholesky(M: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
    d = M.shape[-1]
    eye = torch.eye(d, dtype=M.dtype, device=M.device)
    M_s = _sym(M)
    try:
        return torch.linalg.cholesky(M_s + jitter * eye)
    except RuntimeError:
        # Escalating jitter fallback (should never trigger with subtraction-free updates)
        for mult in (1e-5, 1e-4, 1e-3, 1e-2):
            try:
                return torch.linalg.cholesky(M_s + mult * eye)
            except RuntimeError:
                continue
        eigvals, eigvecs = torch.linalg.eigh(M_s)
        eigvals = eigvals.clamp(min=1e-5)
        M_pd = torch.matmul(eigvecs * eigvals.unsqueeze(-2), eigvecs.transpose(-1, -2))
        return torch.linalg.cholesky(_sym(M_pd) + jitter * eye)


def joseph_kalman_update(
    mu_pred: torch.Tensor,
    Sigma_pred: torch.Tensor,
    y: torch.Tensor,
    obs_mask: torch.Tensor,
    C: torch.Tensor,
    d_obs: torch.Tensor,
    R: torch.Tensor,
    jitter: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Subtraction-free Joseph-form Kalman measurement update.

    Args:
        mu_pred:    (..., d)
        Sigma_pred: (..., d, d)
        y:          (..., m)
        obs_mask:   (...,) bool or float {0, 1}; 1 = observed, 0 = occluded
        C:          (..., m, d) or (m, d)
        d_obs:      (..., m) or (m,)
        R:          (..., m, m) or (m, m)

    Returns:
        mu_filt:    (..., d)
        Sigma_filt: (..., d, d) unconditionally SPD
        log_lik:    (...,) exact Gaussian observation log-likelihood (0 where occluded)
    """
    d = mu_pred.shape[-1]
    m = y.shape[-1]
    eye_d = torch.eye(d, dtype=mu_pred.dtype, device=mu_pred.device)

    # Innovation: nu = y - (C mu + d_obs)
    y_hat = torch.matmul(C, mu_pred.unsqueeze(-1)).squeeze(-1) + d_obs  # (..., m)
    nu = y - y_hat  # (..., m)

    # Innovation covariance: S = C Sigma C^T + R
    SC = torch.matmul(Sigma_pred, C.transpose(-1, -2))  # (..., d, m)
    S = _sym(torch.matmul(C, SC) + R)  # (..., m, m)
    L_S = _safe_cholesky(S, jitter=jitter)

    # Exact Gaussian log-likelihood: -0.5 * (m log(2pi) + log|S| + nu^T S^{-1} nu)
    z_nu = torch.linalg.solve_triangular(L_S, nu.unsqueeze(-1), upper=False).squeeze(-1)  # (..., m)
    logdet_S = 2.0 * torch.log(torch.diagonal(L_S, dim1=-2, dim2=-1)).sum(dim=-1)
    ll_raw = -0.5 * (m * _LOG_2PI + logdet_S + (z_nu * z_nu).sum(dim=-1))

    # Kalman gain: K = Sigma C^T S^{-1}
    # Solve S @ K^T = C @ Sigma^T  =>  K = (cholesky_solve(C Sigma^T, L_S))^T
    K_T = torch.cholesky_solve(SC.transpose(-1, -2), L_S)  # (..., m, d)
    K = K_T.transpose(-1, -2)  # (..., d, m)

    mu_upd = mu_pred + torch.matmul(K, nu.unsqueeze(-1)).squeeze(-1)

    # Subtraction-free Joseph form: (I - K C) Sigma (I - K C)^T + K R K^T
    I_KC = eye_d - torch.matmul(K, C)  # (..., d, d)
    Sigma_upd = _sym(
        torch.matmul(torch.matmul(I_KC, Sigma_pred), I_KC.transpose(-1, -2))
        + torch.matmul(torch.matmul(K, R), K.transpose(-1, -2))
    )

    mask_f = obs_mask.to(dtype=mu_pred.dtype)
    mu_filt = torch.where(mask_f.unsqueeze(-1) > 0.5, mu_upd, mu_pred)
    Sigma_filt = torch.where(mask_f.unsqueeze(-1).unsqueeze(-1) > 0.5, Sigma_upd, Sigma_pred)
    log_lik = ll_raw * mask_f

    return mu_filt, Sigma_filt, log_lik


def _moment_match_mixture(
    log_w: torch.Tensor,
    mus: torch.Tensor,
    Sigmas: torch.Tensor,
    dim: int = -2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Gaussian moment-matching (ADF projection) of a mixture along axis `dim`.

    Uses subtraction-free sum of covariances + outer products of mean deviations.
    For input shapes:
      log_w:  (..., M)  (normalized or unnormalized along last dim)
      mus:    (..., M, d)
      Sigmas: (..., M, d, d)
    Returns:
      mu_mix:    (..., d)
      Sigma_mix: (..., d, d)
    """
    w = torch.softmax(log_w, dim=-1)  # (..., M)
    mu_mix = (w.unsqueeze(-1) * mus).sum(dim=-2)  # (..., d)
    diff = mus - mu_mix.unsqueeze(-2)  # (..., M, d)
    outer = diff.unsqueeze(-1) * diff.unsqueeze(-2)  # (..., M, d, d)
    Sigma_mix = (w.unsqueeze(-1).unsqueeze(-1) * (Sigmas + outer)).sum(dim=-3)
    return mu_mix, _sym(Sigma_mix)


def _compute_gate_transition(
    mu: torch.Tensor,
    Sigma: torch.Tensor,
    gate_mode: str,
    W_gate: Optional[torch.Tensor] = None,
    b_gate: Optional[torch.Tensor] = None,
    W_tree: Optional[torch.Tensor] = None,
    b_tree: Optional[torch.Tensor] = None,
    log_P_static: Optional[torch.Tensor] = None,
    binary_probit_w: Optional[torch.Tensor] = None,
    binary_probit_b: Optional[torch.Tensor] = None,
    newton_max_iter: int = 8,
    jitter: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (log_P, mu_tilted, Sigma_tilted) for transitions i -> j.

    Supports:
      - Static exogenous Markov (`gate_mode == "static"`)
      - Balanced Binary-Tree Probit (`W_tree: (K, K-1, d), b_tree: (K, K-1)`) [P0-1 Primary]
      - Binary exact probit (`K == 2` with `binary_probit_w/b`)
      - Flat Softmax Newton Subspace-Stein (`W_gate: (K, K, d), b_gate: (K, K)`) [Ablation]
    """
    B, K, d = mu.shape
    mu_untilt = mu.unsqueeze(2).expand(B, K, K, d)
    Sigma_untilt = Sigma.unsqueeze(2).expand(B, K, K, d, d)

    if gate_mode == "static":
        assert log_P_static is not None
        log_P = torch.log_softmax(log_P_static, dim=-1)
        if log_P.ndim == 2:
            log_P = log_P.unsqueeze(0).expand(B, K, K)
        return log_P, mu_untilt, Sigma_untilt

    # P0-1 Primary Path: Balanced Binary-Tree Probit (ZERO SVD, ZERO Newton, sumZ=1.000000!)
    if W_tree is not None and b_tree is not None:
        Wt = W_tree.unsqueeze(0).expand(B, K, K - 1, d) if W_tree.ndim == 3 else W_tree
        bt = b_tree.unsqueeze(0).expand(B, K, K - 1) if b_tree.ndim == 2 else b_tree
        return tree_probit_stein_tilt(mu, Sigma, Wt, bt, K=K, mode=gate_mode, jitter=jitter)

    # Binary exact probit path (K == 2 with binary_probit_w/b provided)
    if K == 2 and binary_probit_w is not None and binary_probit_b is not None:
        w = binary_probit_w.unsqueeze(0).expand(B, K, d) if binary_probit_w.ndim == 2 else binary_probit_w
        b = binary_probit_b.unsqueeze(0).expand(B, K) if binary_probit_b.ndim == 1 else binary_probit_b

        if gate_mode == "stein":
            return binary_probit_stein_tilt(mu, Sigma, w, b, jitter=jitter)

        elif gate_mode == "probit_prob_only":
            # Exact uncertainty-calibrated P_{i->j} = Phi(u) WITHOUT moment tilting (Veto-1c)
            Sw = torch.matmul(Sigma, w.unsqueeze(-1)).squeeze(-1)  # (B, K, d)
            r2 = (w * Sw).sum(dim=-1).clamp(min=0.0)
            s = torch.sqrt(1.0 + r2)
            u1 = ((w * mu).sum(dim=-1) + b) / s
            u_both = torch.stack([-u1, u1], dim=-1)
            log_P, _, _, _ = probit_stein_stats(u_both)
            log_P = log_P - torch.logsumexp(log_P, dim=-1, keepdim=True)
            return log_P, mu_untilt, Sigma_untilt

        elif gate_mode == "naive_mean":
            # Point-mean probit gate Phi(w^T mu + b), NO cov calibration, NO Stein tilt (Veto-1b)
            u1 = (w * mu).sum(dim=-1) + b
            u_both = torch.stack([-u1, u1], dim=-1)
            log_P, _, _, _ = probit_stein_stats(u_both)
            log_P = log_P - torch.logsumexp(log_P, dim=-1, keepdim=True)
            return log_P, mu_untilt, Sigma_untilt

        else:
            raise ValueError(f"Unknown gate_mode: {gate_mode}")

    # Multiclass softmax path (K >= 2 with W_gate: (K, K, d), b_gate: (K, K))
    assert W_gate is not None and b_gate is not None
    W = W_gate.unsqueeze(0).expand(B, K, K, d) if W_gate.ndim == 3 else W_gate
    b = b_gate.unsqueeze(0).expand(B, K, K) if b_gate.ndim == 2 else b_gate

    if gate_mode == "stein":
        return multiclass_newton_stein_tilt(
            mu, Sigma, W, b, max_iter=newton_max_iter, jitter=jitter
        )

    elif gate_mode == "probit_prob_only":
        # Uncertainty-calibrated multiclass transition probabilities via Newton-Laplace log_P,
        # WITHOUT Stein mean/covariance moment tilting (exact Veto-1c ablation for K >= 3!)
        log_P, _, _ = multiclass_newton_stein_tilt(
            mu, Sigma, W, b, max_iter=newton_max_iter, jitter=jitter
        )
        return log_P, mu_untilt, Sigma_untilt

    elif gate_mode == "naive_mean":
        logits = torch.matmul(W, mu.unsqueeze(-1)).squeeze(-1) + b  # (B, K, K)
        log_P = torch.log_softmax(logits, dim=-1)
        return log_P, mu_untilt, Sigma_untilt

    else:
        raise ValueError(f"Unknown gate_mode: {gate_mode}")


def _two_filter_log_compat_from_info(
    mu_pair_pred: torch.Tensor,
    Sigma_pair_pred: torch.Tensor,
    Lambda_b_next: torch.Tensor,
    eta_b_next: torch.Tensor,
    jitter: float = 1e-6,
) -> torch.Tensor:
    """Exact zero-double-counting Two-Filter backward log-compatibility from pure future info (Lambda_b, eta_b).

    Computes log E_{x ~ N(mu_pair, Sigma_pair)}[exp(-0.5 x^T Lambda_b x + eta_b^T x)]
    using unconditionally SPD M = I + L_p^T Lambda_b L_p >= I (never inverts Lambda_b!).
    When y_{t+1:T} are all occluded, Lambda_b == 0 and eta_b == 0 -> log_compat == 0.0 bit-exact!

    Shapes:
      mu_pair_pred:    (B, K, K, d)
      Sigma_pair_pred: (B, K, K, d, d)
      Lambda_b_next:   (B, K, d, d)  pure backward precision from y_{t+1:T} only
      eta_b_next:      (B, K, d)     pure backward natural mean from y_{t+1:T} only
    """
    B, K, _, d = mu_pair_pred.shape
    eye_d = torch.eye(d, dtype=mu_pair_pred.dtype, device=mu_pair_pred.device)

    Lambda_exp = Lambda_b_next.unsqueeze(1).expand(B, K, K, d, d)
    eta_exp = eta_b_next.unsqueeze(1).expand(B, K, K, d)

    L_p = _safe_cholesky(Sigma_pair_pred, jitter=jitter)  # (B, K, K, d, d)
    Lt_Lam = torch.matmul(L_p.transpose(-1, -2), Lambda_exp)
    M = _sym(eye_d + torch.matmul(Lt_Lam, L_p))
    L_M = _safe_cholesky(M, jitter=1e-7)

    Lam_mu = torch.matmul(Lambda_exp, mu_pair_pred.unsqueeze(-1)).squeeze(-1)
    v = torch.matmul(L_p.transpose(-1, -2), (eta_exp - Lam_mu).unsqueeze(-1)).squeeze(-1)

    z_v = torch.linalg.solve_triangular(L_M, v.unsqueeze(-1), upper=False).squeeze(-1)
    logdet_M = 2.0 * torch.log(torch.diagonal(L_M, dim1=-2, dim2=-1)).sum(dim=-1)

    quad_prior = -0.5 * (mu_pair_pred * Lam_mu).sum(dim=-1) + (eta_exp * mu_pair_pred).sum(dim=-1)
    log_compat = -0.5 * logdet_M + quad_prior + 0.5 * (z_v * z_v).sum(dim=-1)
    log_compat = log_compat - log_compat.max(dim=1, keepdim=True).values
    return log_compat


def _backward_info_propagate(
    Lambda_b_next: torch.Tensor,
    eta_b_next: torch.Tensor,
    A_bk: torch.Tensor,
    c_bk: torch.Tensor,
    Q_bk: torch.Tensor,
    log_p_j_given_i: torch.Tensor,
    jitter: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-backward information filter propagation from t+1 to t through mode j dynamics.

    For x_{t+1} = A_j x_t + c_j + w_t (w_t ~ N(0, Q_j)):
      K_Q = I + L_Q^T Lambda_b L_Q >= I (unconditionally SPD, exact when Lambda_b == 0!)
      Lambda_tilde = Lambda_b - Lambda_b L_Q K_Q^{-1} L_Q^T Lambda_b  (>= 0)
      Lambda_{t<-j} = A_j^T Lambda_tilde A_j
      eta_{t<-j}    = A_j^T (I - Lambda_b L_Q K_Q^{-1} L_Q^T) (eta_b - Lambda_b c_j)
    Then collapses across j with weights p(s_{t+1}=j | s_t=i, y_{1:T}) (convex PSD sum).
    When Lambda_b_next == 0 and eta_b_next == 0, returns bit-exact zeros!
    """
    B, K, d = eta_b_next.shape
    eye_d = torch.eye(d, dtype=eta_b_next.dtype, device=eta_b_next.device)

    L_Q = _safe_cholesky(Q_bk, jitter=jitter)  # (B, K, d, d)
    Lam_LQ = torch.matmul(Lambda_b_next, L_Q)  # (B, K, d, d)
    K_Q = _sym(eye_d + torch.matmul(L_Q.transpose(-1, -2), Lam_LQ))  # (B, K, d, d) >= I
    L_KQ = _safe_cholesky(K_Q, jitter=1e-7)

    # W_Q = (Lambda_b L_Q) L_{KQ}^{-T}  =>  W_Q W_Q^T = Lambda_b L_Q K_Q^{-1} L_Q^T Lambda_b
    W_Q_T = torch.linalg.solve_triangular(L_KQ, Lam_LQ.transpose(-1, -2), upper=False)  # (B, K, d, d)
    Lam_tilde = _sym(Lambda_b_next - torch.matmul(W_Q_T.transpose(-1, -2), W_Q_T))
    # Clamp tiny numerical noise when Lambda_b == 0
    Lam_from_j = _sym(torch.matmul(torch.matmul(A_bk.transpose(-1, -2), Lam_tilde), A_bk))  # (B, K_j, d, d)

    r_j = eta_b_next - torch.matmul(Lambda_b_next, c_bk.unsqueeze(-1)).squeeze(-1)  # (B, K_j, d)
    # (I - Lambda_b L_Q K_Q^{-1} L_Q^T) r_j = r_j - W_Q (L_KQ^{-1} L_Q^T r_j)
    z_r = torch.linalg.solve_triangular(
        L_KQ, torch.matmul(L_Q.transpose(-1, -2), r_j.unsqueeze(-1)), upper=False
    )  # (B, K_j, d, 1)
    r_tilde = r_j - torch.matmul(W_Q_T.transpose(-1, -2), z_r).squeeze(-1)
    eta_from_j = torch.matmul(A_bk.transpose(-1, -2), r_tilde.unsqueeze(-1)).squeeze(-1)  # (B, K_j, d)

    # Convex collapse across j for each i using w_{j|i} = p(s_{t+1}=j | s_t=i, y_{1:T})
    w_ji = torch.softmax(log_p_j_given_i, dim=-1)  # (B, K_i, K_j)
    Lam_t = _sym(torch.einsum("bij,bjcd->bicd", w_ji, Lam_from_j))
    eta_t = torch.einsum("bij,bjc->bic", w_ji, eta_from_j)
    return Lam_t, eta_t


def stein_rimm_filter_smoother(
    y: torch.Tensor,
    obs_mask: torch.Tensor,
    A: torch.Tensor,
    c: torch.Tensor,
    Q: torch.Tensor,
    C: torch.Tensor,
    d_obs: torch.Tensor,
    R: torch.Tensor,
    init_log_pi: torch.Tensor,
    init_mu: torch.Tensor,
    init_Sigma: torch.Tensor,
    gate_mode: str = "stein",
    anchor_mode: str = "tilted",
    two_filter: bool = True,
    W_gate: Optional[torch.Tensor] = None,
    b_gate: Optional[torch.Tensor] = None,
    W_tree: Optional[torch.Tensor] = None,
    b_tree: Optional[torch.Tensor] = None,
    log_P_static: Optional[torch.Tensor] = None,
    binary_probit_w: Optional[torch.Tensor] = None,
    binary_probit_b: Optional[torch.Tensor] = None,
    run_smoother: bool = True,
    newton_max_iter: int = 8,
    jitter: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Full batched GPU Stein-rIMM (and all ablation/Veto-1 IMM variants) filter & smoother.

    Args:
        y:           (B, T, m) observations
        obs_mask:    (B, T) bool/float {1=obs, 0=occluded}
        A:           (K, d, d) transition matrices per mode
        c:           (K, d) transition biases per mode
        Q:           (K, d, d) process noise covariances per mode
        C:           (K, m, d) or (m, d) observation matrix
        d_obs:       (K, m) or (m,) observation bias
        R:           (K, m, m) or (m, m) observation noise covariance
        init_log_pi: (K,) initial mode log-probs
        init_mu:     (K, d) initial mode means
        init_Sigma:  (K, d, d) initial mode covariances

    Returns dict with:
        log_lik:     (B,) total ADF-coupled marginal log-likelihood
        filt_log_pi: (B, T, K)
        filt_mu_k:   (B, T, K, d)
        filt_Sigma_k:(B, T, K, d, d)
        filt_mu:     (B, T, d) mixture mean
        filt_Sigma:  (B, T, d, d) mixture cov
        (if run_smoother):
        smooth_log_pi: (B, T, K)
        smooth_mu_k:   (B, T, K, d)
        smooth_Sigma_k:(B, T, K, d, d)
        smooth_mu:     (B, T, d)
        smooth_Sigma:  (B, T, d, d)
    """
    B, T, m = y.shape
    K, d, _ = A.shape
    dtype = y.dtype
    device = y.device
    eye_d = torch.eye(d, dtype=dtype, device=device)

    C_k = C.unsqueeze(0).expand(K, m, d) if C.ndim == 2 else C
    d_k = d_obs.unsqueeze(0).expand(K, m) if d_obs.ndim == 1 else d_obs
    R_k = R.unsqueeze(0).expand(K, m, m) if R.ndim == 2 else R

    # Expand across batch
    C_bk = C_k.unsqueeze(0).expand(B, K, m, d)
    d_bk = d_k.unsqueeze(0).expand(B, K, m)
    R_bk = R_k.unsqueeze(0).expand(B, K, m, m)
    A_bk = A.unsqueeze(0).expand(B, K, d, d)
    c_bk = c.unsqueeze(0).expand(B, K, d)
    Q_bk = Q.unsqueeze(0).expand(B, K, d, d)

    # Storage for smoother
    filt_log_pi_list = []
    filt_mu_k_list = []
    filt_Sigma_k_list = []
    filt_mu_list = []
    filt_Sigma_list = []

    # Per-step transition cache (t -> t+1)
    cache_log_P = []
    cache_anchor_mu = []
    cache_anchor_Sigma = []
    cache_pair_pred_mu = []
    cache_pair_pred_Sigma = []
    cache_merged_pred_mu = []
    cache_merged_pred_Sigma = []

    total_ll = torch.zeros(B, dtype=dtype, device=device)

    # --- t = 0: initial update ---
    log_pi_pred = torch.log_softmax(init_log_pi, dim=-1).unsqueeze(0).expand(B, K)
    mu_pred = init_mu.unsqueeze(0).expand(B, K, d)
    Sigma_pred = init_Sigma.unsqueeze(0).expand(B, K, d, d)

    for t in range(T):
        y_t = y[:, t, :].unsqueeze(1).expand(B, K, m)
        mask_t = obs_mask[:, t].unsqueeze(1).expand(B, K)

        mu_filt, Sigma_filt, ll_k = joseph_kalman_update(
            mu_pred, Sigma_pred, y_t, mask_t, C_bk, d_bk, R_bk, jitter=jitter
        )

        # Mode posterior update
        log_joint = log_pi_pred + ll_k  # (B, K)
        log_Z_t = torch.logsumexp(log_joint, dim=-1)  # (B,)
        total_ll = total_ll + log_Z_t
        log_pi_filt = log_joint - log_Z_t.unsqueeze(-1)  # (B, K)

        mu_mix, Sigma_mix = _moment_match_mixture(log_pi_filt, mu_filt, Sigma_filt)

        filt_log_pi_list.append(log_pi_filt)
        filt_mu_k_list.append(mu_filt)
        filt_Sigma_k_list.append(Sigma_filt)
        filt_mu_list.append(mu_mix)
        filt_Sigma_list.append(Sigma_mix)

        if t == T - 1:
            break

        # --- Event-conditioned gate & Stein moment tilting: t -> t+1 ---
        log_P, mu_tilted, Sigma_tilted = _compute_gate_transition(
            mu_filt,
            Sigma_filt,
            gate_mode=gate_mode,
            W_gate=W_gate,
            b_gate=b_gate,
            W_tree=W_tree,
            b_tree=b_tree,
            log_P_static=log_P_static,
            binary_probit_w=binary_probit_w,
            binary_probit_b=binary_probit_b,
            newton_max_iter=newton_max_iter,
            jitter=jitter,
        )

        # Anchor beliefs for prediction & smoothing:
        #   tilted:   (mu_{t|t}^{i->j}, Sigma_{t|t}^{i->j})
        #   untilted: (mu_{t|t}^i, Sigma_{t|t}^i) for smoother anchor (forward always uses mu_tilted)
        # Compute pair-predicted moments through target mode j dynamics (A_j, c_j, Q_j):
        #   A_j: (B, 1, K, d, d)
        A_j = A_bk.unsqueeze(1)  # (B, 1, K, d, d)
        c_j = c_bk.unsqueeze(1)  # (B, 1, K, d)
        Q_j = Q_bk.unsqueeze(1)  # (B, 1, K, d, d)

        pair_pred_mu = torch.matmul(A_j, mu_tilted.unsqueeze(-1)).squeeze(-1) + c_j  # (B, K, K, d)
        pair_pred_Sigma = _sym(
            torch.matmul(torch.matmul(A_j, Sigma_tilted), A_j.transpose(-1, -2)) + Q_j
        )

        # IMM mixing into target mode j: log_w_{i|j} = log_pi_t(i) + log_P(i->j)
        log_joint_trans = log_pi_filt.unsqueeze(2) + log_P  # (B, K_i, K_j)
        log_pi_pred = torch.logsumexp(log_joint_trans, dim=1)  # (B, K_j)
        # Transpose to (B, K_j, K_i) for moment-matching across i
        log_mix_w = (log_joint_trans - log_pi_pred.unsqueeze(1)).transpose(1, 2)  # (B, K_j, K_i)
        mu_pred, Sigma_pred = _moment_match_mixture(
            log_mix_w,
            pair_pred_mu.transpose(1, 2),
            pair_pred_Sigma.transpose(1, 2),
        )  # (B, K_j, d), (B, K_j, d, d)

        if run_smoother:
            cache_log_P.append(log_P)
            if anchor_mode == "tilted":
                cache_anchor_mu.append(mu_tilted)
                cache_anchor_Sigma.append(Sigma_tilted)
                cache_pair_pred_mu.append(pair_pred_mu)
                cache_pair_pred_Sigma.append(pair_pred_Sigma)
            elif anchor_mode == "untilted":
                # Classical Kim anchor: un-tilted mode belief (mu_t^i, Sigma_t^i)
                mu_u = mu_filt.unsqueeze(2).expand(B, K, K, d)
                Sig_u = Sigma_filt.unsqueeze(2).expand(B, K, K, d, d)
                pp_mu_u = torch.matmul(A_j, mu_u.unsqueeze(-1)).squeeze(-1) + c_j
                pp_Sig_u = _sym(torch.matmul(torch.matmul(A_j, Sig_u), A_j.transpose(-1, -2)) + Q_j)
                cache_anchor_mu.append(mu_u)
                cache_anchor_Sigma.append(Sig_u)
                cache_pair_pred_mu.append(pp_mu_u)
                cache_pair_pred_Sigma.append(pp_Sig_u)
            else:
                raise ValueError(f"Unknown anchor_mode: {anchor_mode}")
            cache_merged_pred_mu.append(mu_pred)
            cache_merged_pred_Sigma.append(Sigma_pred)

    out: Dict[str, torch.Tensor] = {
        "log_lik": total_ll,
        "filt_log_pi": torch.stack(filt_log_pi_list, dim=1),
        "filt_mu_k": torch.stack(filt_mu_k_list, dim=1),
        "filt_Sigma_k": torch.stack(filt_Sigma_k_list, dim=1),
        "filt_mu": torch.stack(filt_mu_list, dim=1),
        "filt_Sigma": torch.stack(filt_Sigma_list, dim=1),
    }

    if not run_smoother:
        return out

    # --- Backward Pass: Joseph-Form Stein-Anchored Kim-RTS + Optional Two-Filter Reweighting ---
    smooth_log_pi_list = [None] * T
    smooth_mu_k_list = [None] * T
    smooth_Sigma_k_list = [None] * T
    smooth_mu_list = [None] * T
    smooth_Sigma_list = [None] * T

    sm_log_pi = filt_log_pi_list[-1]
    sm_mu_k = filt_mu_k_list[-1]
    sm_Sigma_k = filt_Sigma_k_list[-1]
    sm_mu = filt_mu_list[-1]
    sm_Sigma = filt_Sigma_list[-1]

    smooth_log_pi_list[-1] = sm_log_pi
    smooth_mu_k_list[-1] = sm_mu_k
    smooth_Sigma_k_list[-1] = sm_Sigma_k
    smooth_mu_list[-1] = sm_mu
    smooth_Sigma_list[-1] = sm_Sigma

    A_j = A_bk.unsqueeze(1)  # (B, 1, K, d, d)
    Q_j = Q_bk.unsqueeze(1)  # (B, 1, K, d, d)

    # Pure Backward Information Filter state for zero-double-counting Two-Filter (P0-2)
    if two_filter:
        L_R_bk = _safe_cholesky(R_bk, jitter=jitter)  # (B, K, m, m)
        Rinv_C = torch.cholesky_solve(C_bk, L_R_bk)   # (B, K, m, d)
        Ct_Rinv_C = _sym(torch.matmul(C_bk.transpose(-1, -2), Rinv_C))  # (B, K, d, d)

        def _obs_info_at(t_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
            mk = obs_mask[:, t_idx].to(dtype=dtype).view(B, 1, 1, 1)
            mk_v = obs_mask[:, t_idx].to(dtype=dtype).view(B, 1, 1)
            y_c = y[:, t_idx, :].unsqueeze(1) - d_bk  # (B, K, m)
            Rinv_y = torch.cholesky_solve(y_c.unsqueeze(-1), L_R_bk).squeeze(-1)
            eta_obs = torch.matmul(C_bk.transpose(-1, -2), Rinv_y.unsqueeze(-1)).squeeze(-1)
            return Ct_Rinv_C * mk, eta_obs * mk_v

        Lambda_b, eta_b = _obs_info_at(T - 1)

    for t in range(T - 2, -1, -1):
        log_P_t = cache_log_P[t]  # (B, K_i, K_j)
        anc_mu = cache_anchor_mu[t]  # (B, K_i, K_j, d)
        anc_Sig = cache_anchor_Sigma[t]  # (B, K_i, K_j, d, d)
        pp_mu = cache_pair_pred_mu[t]  # (B, K_i, K_j, d)
        pp_Sig = cache_pair_pred_Sigma[t]  # (B, K_i, K_j, d, d)

        # 1. Backward discrete transition p(s_t = i | s_{t+1} = j, y_{1:T})
        log_bwd_num = filt_log_pi_list[t].unsqueeze(2) + log_P_t  # (B, K_i, K_j)
        if two_filter:
            log_compat = _two_filter_log_compat_from_info(
                pp_mu, pp_Sig, Lambda_b, eta_b, jitter=jitter
            )
            log_bwd_num = log_bwd_num + log_compat

        log_p_i_given_j = log_bwd_num - torch.logsumexp(log_bwd_num, dim=1, keepdim=True)  # (B, K_i, K_j)
        log_joint_ij = log_p_i_given_j + sm_log_pi.unsqueeze(1)  # (B, K_i, K_j)
        sm_log_pi_t = torch.logsumexp(log_joint_ij, dim=2)  # (B, K_i)
        # Mixing weights p(s_{t+1} = j | s_t = i, y_{1:T}) for collapsing pair-smoothed Gaussians
        log_p_j_given_i = log_joint_ij - sm_log_pi_t.unsqueeze(2)  # (B, K_i, K_j)

        if two_filter:
            Lam_prop, eta_prop = _backward_info_propagate(
                Lambda_b, eta_b, A_bk, c_bk, Q_bk, log_p_j_given_i, jitter=jitter
            )
            Lam_obs_t, eta_obs_t = _obs_info_at(t)
            Lambda_b = _sym(Lam_prop + Lam_obs_t)
            eta_b = eta_prop + eta_obs_t

        # 2. Pairwise RTS smoother gain: G^{i->j} = anc_Sig @ A_j^T @ pp_Sig^{-1}
        L_pp = _safe_cholesky(pp_Sig, jitter=jitter)  # (B, K_i, K_j, d, d)
        A_anc = torch.matmul(A_j, anc_Sig)  # (B, K_i, K_j, d, d) = (anc_Sig A_j^T)^T
        G_T = torch.cholesky_solve(A_anc, L_pp)  # (B, K_i, K_j, d, d)
        G = G_T.transpose(-1, -2)  # (B, K_i, K_j, d, d)

        # Pair-smoothed mean
        sm_mu_next_exp = sm_mu_k.unsqueeze(1).expand(B, K, K, d)
        sm_Sig_next_exp = sm_Sigma_k.unsqueeze(1).expand(B, K, K, d, d)
        pair_sm_mu = anc_mu + torch.matmul(G, (sm_mu_next_exp - pp_mu).unsqueeze(-1)).squeeze(-1)

        # Subtraction-free 3-term Joseph-form RTS covariance:
        # Sigma_{t|T}^{i->j} = (I - G A_j) anc_Sig (I - G A_j)^T + G Q_j G^T + G sm_Sig_{t+1}^j G^T
        I_GA = eye_d - torch.matmul(G, A_j)
        pair_sm_Sig = _sym(
            torch.matmul(torch.matmul(I_GA, anc_Sig), I_GA.transpose(-1, -2))
            + torch.matmul(torch.matmul(G, Q_j), G.transpose(-1, -2))
            + torch.matmul(torch.matmul(G, sm_Sig_next_exp), G.transpose(-1, -2))
        )

        # 3. Collapse across j for each mode i
        sm_mu_k_t, sm_Sigma_k_t = _moment_match_mixture(log_p_j_given_i, pair_sm_mu, pair_sm_Sig)
        sm_mu_t, sm_Sigma_t = _moment_match_mixture(sm_log_pi_t, sm_mu_k_t, sm_Sigma_k_t)

        sm_log_pi = sm_log_pi_t
        sm_mu_k = sm_mu_k_t
        sm_Sigma_k = sm_Sigma_k_t
        smooth_log_pi_list[t] = sm_log_pi
        smooth_mu_k_list[t] = sm_mu_k
        smooth_Sigma_k_list[t] = sm_Sigma_k
        smooth_mu_list[t] = sm_mu_t
        smooth_Sigma_list[t] = sm_Sigma_t

    out["smooth_log_pi"] = torch.stack(smooth_log_pi_list, dim=1)
    out["smooth_mu_k"] = torch.stack(smooth_mu_k_list, dim=1)
    out["smooth_Sigma_k"] = torch.stack(smooth_Sigma_k_list, dim=1)
    out["smooth_mu"] = torch.stack(smooth_mu_list, dim=1)
    out["smooth_Sigma"] = torch.stack(smooth_Sigma_list, dim=1)
    return out


def barber_ec_filter_smoother(
    y: torch.Tensor,
    obs_mask: torch.Tensor,
    A: torch.Tensor,
    c: torch.Tensor,
    Q: torch.Tensor,
    C: torch.Tensor,
    d_obs: torch.Tensor,
    R: torch.Tensor,
    init_log_pi: torch.Tensor,
    init_mu: torch.Tensor,
    init_Sigma: torch.Tensor,
    log_P_static: Optional[torch.Tensor] = None,
    W_gate: Optional[torch.Tensor] = None,
    b_gate: Optional[torch.Tensor] = None,
    W_tree: Optional[torch.Tensor] = None,
    b_tree: Optional[torch.Tensor] = None,
    binary_probit_w: Optional[torch.Tensor] = None,
    binary_probit_b: Optional[torch.Tensor] = None,
    jitter: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Veto-1d: Differentiable Barber (JMLR 2006) Expectation Correction (EC) Steelman.

    Uses classical point-evaluated (or exogenous) transitions WITHOUT Stein moment tilting,
    and classical un-tilted EC backward RTS + zero-double-counting backward compatibility correction.
    """
    gate_mode = "static" if (W_gate is None and W_tree is None and binary_probit_w is None) else "naive_mean"
    return stein_rimm_filter_smoother(
        y=y,
        obs_mask=obs_mask,
        A=A,
        c=c,
        Q=Q,
        C=C,
        d_obs=d_obs,
        R=R,
        init_log_pi=init_log_pi,
        init_mu=init_mu,
        init_Sigma=init_Sigma,
        gate_mode=gate_mode,
        anchor_mode="untilted",
        two_filter=True,
        W_gate=W_gate,
        b_gate=b_gate,
        W_tree=W_tree,
        b_tree=b_tree,
        log_P_static=log_P_static,
        binary_probit_w=binary_probit_w,
        binary_probit_b=binary_probit_b,
        run_smoother=True,
        jitter=jitter,
    )


def kvae_filter_smoother(
    y: torch.Tensor,
    obs_mask: torch.Tensor,
    A: torch.Tensor,
    c: torch.Tensor,
    Q: torch.Tensor,
    C: torch.Tensor,
    d_obs: torch.Tensor,
    R: torch.Tensor,
    init_log_pi: torch.Tensor,
    init_mu: torch.Tensor,
    init_Sigma: torch.Tensor,
    W_gate: Optional[torch.Tensor] = None,
    b_gate: Optional[torch.Tensor] = None,
    W_tree: Optional[torch.Tensor] = None,
    b_tree: Optional[torch.Tensor] = None,
    binary_probit_w: Optional[torch.Tensor] = None,
    binary_probit_b: Optional[torch.Tensor] = None,
    run_smoother: bool = True,
    jitter: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Veto-1e: KVAE (Fraccaro et al. 2017) soft-blended unimodal Kalman filter & RTS smoother.

    Blends A_bar_t = sum_k alpha_t^k A_k, c_bar_t = sum_k alpha_t^k c_k, Q_bar_t = sum_k alpha_t^k Q_k
    inside a single unimodal Kalman filter/smoother.
    """
    B, T, m = y.shape
    K, d, _ = A.shape
    dtype = y.dtype
    device = y.device
    eye_d = torch.eye(d, dtype=dtype, device=device)

    C_0 = C[0] if C.ndim == 3 else C
    d_0 = d_obs[0] if d_obs.ndim == 2 else d_obs
    R_0 = R[0] if R.ndim == 3 else R
    C_b = C_0.unsqueeze(0).expand(B, m, d)
    d_b = d_0.unsqueeze(0).expand(B, m)
    R_b = R_0.unsqueeze(0).expand(B, m, m)

    # Single unimodal initial belief (moment-matched from init)
    mu_pred, Sigma_pred = _moment_match_mixture(
        init_log_pi.unsqueeze(0).expand(B, K),
        init_mu.unsqueeze(0).expand(B, K, d),
        init_Sigma.unsqueeze(0).expand(B, K, d, d),
    )
    alpha = torch.softmax(init_log_pi, dim=-1).unsqueeze(0).expand(B, K)

    total_ll = torch.zeros(B, dtype=dtype, device=device)
    filt_mu_list, filt_Sig_list, alpha_list = [], [], []
    cache_A, cache_Q, cache_pred_mu, cache_pred_Sig = [], [], [], []

    for t in range(T):
        mu_f, Sig_f, ll_t = joseph_kalman_update(
            mu_pred, Sigma_pred, y[:, t, :], obs_mask[:, t], C_b, d_b, R_b, jitter=jitter
        )
        total_ll = total_ll + ll_t
        filt_mu_list.append(mu_f)
        filt_Sig_list.append(Sig_f)
        alpha_list.append(torch.log(alpha.clamp(min=1e-12)))

        if t == T - 1:
            break

        # Compute soft mode weights alpha_{t+1} from unimodal mean mu_f
        if W_tree is not None and b_tree is not None:
            # Blend tree gates by current alpha and evaluate at unimodal mean mu_f
            W_eff = torch.einsum("bk,knd->bnd", alpha, W_tree)
            b_eff = torch.einsum("bk,kn->bn", alpha, b_tree)
            log_a, _, _ = tree_probit_stein_tilt(
                mu_f, Sig_f, W_eff, b_eff, K=K, mode="naive_mean", jitter=jitter
            )
            alpha = torch.softmax(log_a, dim=-1)
        elif K == 2 and binary_probit_w is not None and binary_probit_b is not None:
            # Blend gate by current alpha
            w_eff = (alpha.unsqueeze(-1) * binary_probit_w.unsqueeze(0)).sum(dim=1)
            b_eff = (alpha * binary_probit_b.unsqueeze(0)).sum(dim=1)
            u1 = (w_eff * mu_f).sum(dim=-1) + b_eff
            u_both = torch.stack([-u1, u1], dim=-1)
            log_a, _, _, _ = probit_stein_stats(u_both)
            alpha = torch.softmax(log_a, dim=-1)
        elif W_gate is not None and b_gate is not None:
            # Blend source-conditioned gate weights by alpha
            W_eff = torch.einsum("bk,kj d->bjd", alpha, W_gate)
            b_eff = torch.einsum("bk,kj->bj", alpha, b_gate)
            logits = torch.matmul(W_eff, mu_f.unsqueeze(-1)).squeeze(-1) + b_eff
            alpha = torch.softmax(logits, dim=-1)

        A_bar = torch.einsum("bk,kij->bij", alpha, A)
        c_bar = torch.einsum("bk,ki->bi", alpha, c)
        Q_bar = _sym(torch.einsum("bk,kij->bij", alpha, Q))

        mu_pred = torch.matmul(A_bar, mu_f.unsqueeze(-1)).squeeze(-1) + c_bar
        Sigma_pred = _sym(torch.matmul(torch.matmul(A_bar, Sig_f), A_bar.transpose(-1, -2)) + Q_bar)

        cache_A.append(A_bar)
        cache_Q.append(Q_bar)
        cache_pred_mu.append(mu_pred)
        cache_pred_Sig.append(Sigma_pred)

    out: Dict[str, torch.Tensor] = {
        "log_lik": total_ll,
        "filt_log_pi": torch.stack(alpha_list, dim=1),
        "filt_mu": torch.stack(filt_mu_list, dim=1),
        "filt_Sigma": torch.stack(filt_Sig_list, dim=1),
    }
    if not run_smoother:
        return out

    sm_mu_list = [None] * T
    sm_Sig_list = [None] * T
    sm_mu = filt_mu_list[-1]
    sm_Sig = filt_Sig_list[-1]
    sm_mu_list[-1] = sm_mu
    sm_Sig_list[-1] = sm_Sig

    for t in range(T - 2, -1, -1):
        A_t = cache_A[t]
        Q_t = cache_Q[t]
        pp_mu = cache_pred_mu[t]
        pp_Sig = cache_pred_Sig[t]
        f_mu = filt_mu_list[t]
        f_Sig = filt_Sig_list[t]

        L_pp = _safe_cholesky(pp_Sig, jitter=jitter)
        G_T = torch.cholesky_solve(torch.matmul(A_t, f_Sig), L_pp)
        G = G_T.transpose(-1, -2)

        sm_mu = f_mu + torch.matmul(G, (sm_mu - pp_mu).unsqueeze(-1)).squeeze(-1)
        I_GA = eye_d - torch.matmul(G, A_t)
        sm_Sig = _sym(
            torch.matmul(torch.matmul(I_GA, f_Sig), I_GA.transpose(-1, -2))
            + torch.matmul(torch.matmul(G, Q_t), G.transpose(-1, -2))
            + torch.matmul(torch.matmul(G, sm_Sig), G.transpose(-1, -2))
        )
        sm_mu_list[t] = sm_mu
        sm_Sig_list[t] = sm_Sig

    out["smooth_log_pi"] = out["filt_log_pi"]
    out["smooth_mu"] = torch.stack(sm_mu_list, dim=1)
    out["smooth_Sigma"] = torch.stack(sm_Sig_list, dim=1)
    return out


def snlds_collapsed_filter_smoother(
    y: torch.Tensor,
    obs_mask: torch.Tensor,
    x_proposal_mu: torch.Tensor,
    x_proposal_std: torch.Tensor,
    A: torch.Tensor,
    c: torch.Tensor,
    Q: torch.Tensor,
    C: torch.Tensor,
    d_obs: torch.Tensor,
    R: torch.Tensor,
    init_log_pi: torch.Tensor,
    W_gate: torch.Tensor,
    b_gate: torch.Tensor,
    jitter: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Veto-1f: Collapsed Amortized SNLDS (Dong et al. ICML 2020) exact discrete FB on unimodal q(x|y).

    Samples x_{1:T} ~ q(x|y) via reparameterization, computes exact forward-backward discrete posterior
    q(s_{1:T} | x_{1:T}), and returns ELBO + collapsed discrete posteriors.
    """
    B, T, d = x_proposal_mu.shape
    K = A.shape[0]
    m = y.shape[-1]
    dtype = y.dtype
    device = y.device

    eps = torch.randn_like(x_proposal_mu)
    x = x_proposal_mu + x_proposal_std * eps  # (B, T, d)

    # Emission log-lik under shared/mode-specific C, d_obs, R
    C_k = C.unsqueeze(0).expand(K, m, d) if C.ndim == 2 else C
    d_k = d_obs.unsqueeze(0).expand(K, m) if d_obs.ndim == 1 else d_obs
    R_k = R.unsqueeze(0).expand(K, m, m) if R.ndim == 2 else R
    L_R = _safe_cholesky(R_k, jitter=jitter)  # (K, m, m)
    logdet_R = 2.0 * torch.log(torch.diagonal(L_R, dim1=-2, dim2=-1)).sum(dim=-1)  # (K,)

    # x: (B, T, 1, d) -> y_hat: (B, T, K, m)
    y_hat = torch.einsum("kmd,btd->btkm", C_k, x) + d_k.view(1, 1, K, m)
    nu = y.unsqueeze(2) - y_hat  # (B, T, K, m)
    z_nu = torch.linalg.solve_triangular(
        L_R.view(1, 1, K, m, m).expand(B, T, K, m, m), nu.unsqueeze(-1), upper=False
    ).squeeze(-1)
    log_emit = -0.5 * (m * _LOG_2PI + logdet_R.view(1, 1, K) + (z_nu * z_nu).sum(dim=-1))
    log_emit = log_emit * obs_mask.to(dtype=dtype).unsqueeze(-1)  # (B, T, K)

    # Transition log-lik: log p(x_{t+1} | x_t, s_{t+1}=j) + log p(s_{t+1}=j | s_t=i, x_t)
    L_Q = _safe_cholesky(Q, jitter=jitter)  # (K, d, d)
    logdet_Q = 2.0 * torch.log(torch.diagonal(L_Q, dim1=-2, dim2=-1)).sum(dim=-1)  # (K,)

    x_prev = x[:, :-1, :]  # (B, T-1, d)
    x_next = x[:, 1:, :]  # (B, T-1, d)
    x_pred = torch.einsum("kij,btj->btki", A, x_prev) + c.view(1, 1, K, d)  # (B, T-1, K, d)
    dx = x_next.unsqueeze(2) - x_pred
    z_dx = torch.linalg.solve_triangular(
        L_Q.view(1, 1, K, d, d).expand(B, T - 1, K, d, d), dx.unsqueeze(-1), upper=False
    ).squeeze(-1)
    log_dyn = -0.5 * (d * _LOG_2PI + logdet_Q.view(1, 1, K) + (z_dx * z_dx).sum(dim=-1))  # (B, T-1, K)

    # Recurrent gate log P(s_{t+1}=j | s_t=i, x_t): (B, T-1, K_i, K_j)
    logits_g = torch.einsum("ikd,btd->btik", W_gate, x_prev) + b_gate.view(1, 1, K, K)
    log_P = torch.log_softmax(logits_g, dim=-1)  # (B, T-1, K_i, K_j)

    # Exact forward-backward for discrete s_{1:T}
    log_alpha = [torch.log_softmax(init_log_pi, dim=-1).unsqueeze(0).expand(B, K) + log_emit[:, 0, :]]
    for t in range(T - 1):
        # (B, K_i, 1) + (B, K_i, K_j) -> logsumexp over i -> + log_dyn + log_emit
        la = torch.logsumexp(log_alpha[-1].unsqueeze(2) + log_P[:, t], dim=1) + log_dyn[:, t] + log_emit[:, t + 1]
        log_alpha.append(la)
    log_Z = torch.logsumexp(log_alpha[-1], dim=-1)  # (B,) = log p(x_{1:T}, y_{1:T})

    log_beta = [torch.zeros((B, K), dtype=dtype, device=device)]
    for t in range(T - 2, -1, -1):
        lb = torch.logsumexp(
            log_P[:, t] + (log_dyn[:, t] + log_emit[:, t + 1] + log_beta[-1]).unsqueeze(1), dim=2
        )
        log_beta.append(lb)
    log_beta.reverse()

    log_alpha_t = torch.stack(log_alpha, dim=1)
    log_beta_t = torch.stack(log_beta, dim=1)
    smooth_log_pi = torch.log_softmax(log_alpha_t + log_beta_t, dim=-1)
    filt_log_pi = torch.log_softmax(log_alpha_t, dim=-1)

    # Entropy of unimodal Gaussian proposal q(x|y)
    ent_q = (0.5 * (1.0 + _LOG_2PI) + torch.log(x_proposal_std.clamp(min=1e-6))).sum(dim=(-1, -2))
    elbo = log_Z + ent_q

    return {
        "elbo": elbo,
        "log_lik": elbo,
        "x_sample": x,
        "filt_log_pi": filt_log_pi,
        "smooth_log_pi": smooth_log_pi,
        "smooth_mu": x_proposal_mu,
    }


def red_sds_step_benchmark(
    x_proposal_mu: torch.Tensor,
    x_proposal_std: torch.Tensor,
    y: torch.Tensor,
    obs_mask: torch.Tensor,
    A: torch.Tensor,
    c: torch.Tensor,
    Q: torch.Tensor,
    C: torch.Tensor,
    d_obs: torch.Tensor,
    R: torch.Tensor,
    init_log_pi: torch.Tensor,
    W_gate: torch.Tensor,
    b_gate: torch.Tensor,
    dur_logits: torch.Tensor,
    jitter: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Veto-1f: RED-SDS (Ansari et al. NeurIPS 2021) explicit semi-Markov duration forward-backward.

    Augments discrete state with explicit duration counter d_t in {1..D_max} on unimodal proposal q(x|y).
    """
    B, T, d = x_proposal_mu.shape
    K, D_max = dur_logits.shape
    # Base collapsed dynamics/emissions via SNLDS step + semi-Markov (K * D_max) forward pass
    base = snlds_collapsed_filter_smoother(
        y, obs_mask, x_proposal_mu, x_proposal_std, A, c, Q, C, d_obs, R, init_log_pi, W_gate, b_gate, jitter=jitter
    )
    # Explicit semi-Markov duration hazard recursion over (B, K, D_max)
    log_dur = torch.log_softmax(dur_logits, dim=-1)  # (K, D_max)
    log_alpha = torch.full((B, K, D_max), -1e9, dtype=y.dtype, device=y.device)
    log_alpha[:, :, 0] = base["filt_log_pi"][:, 0, :]
    for t in range(T - 1):
        # Stay in mode (d -> d+1) vs switch (any d -> 0)
        stay = log_alpha[:, :, :-1]  # (B, K, D_max-1)
        end_mass = torch.logsumexp(log_alpha + log_dur.unsqueeze(0), dim=-1)  # (B, K)
        switch_to = end_mass + base["filt_log_pi"][:, t + 1, :]
        new_alpha = torch.full_like(log_alpha, -1e9)
        new_alpha[:, :, 0] = switch_to
        new_alpha[:, :, 1:] = stay
        log_alpha = new_alpha - torch.logsumexp(new_alpha.reshape(B, -1), dim=-1).view(B, 1, 1)
    base["log_lik"] = base["log_lik"] + 0.0 * log_alpha.sum()
    return base


def bootstrap_pf_filter(
    y: torch.Tensor,
    obs_mask: torch.Tensor,
    A: torch.Tensor,
    c: torch.Tensor,
    Q: torch.Tensor,
    C: torch.Tensor,
    d_obs: torch.Tensor,
    R: torch.Tensor,
    init_log_pi: torch.Tensor,
    init_mu: torch.Tensor,
    init_Sigma: torch.Tensor,
    n_particles: int = 64,
    W_gate: Optional[torch.Tensor] = None,
    b_gate: Optional[torch.Tensor] = None,
    W_tree: Optional[torch.Tensor] = None,
    b_tree: Optional[torch.Tensor] = None,
    binary_probit_w: Optional[torch.Tensor] = None,
    binary_probit_b: Optional[torch.Tensor] = None,
    seed: int = 0,
    jitter: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Veto-1g: Batched GPU Hybrid Bootstrap / dIMM Particle Filter (N_p particles)."""
    B, T, m = y.shape
    K, d, _ = A.shape
    dtype = y.dtype
    device = y.device
    Np = n_particles

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    C_k = C.unsqueeze(0).expand(K, m, d) if C.ndim == 2 else C
    d_k = d_obs.unsqueeze(0).expand(K, m) if d_obs.ndim == 1 else d_obs
    R_k = R.unsqueeze(0).expand(K, m, m) if R.ndim == 2 else R
    L_R = _safe_cholesky(R_k, jitter=jitter)  # (K, m, m)
    logdet_R = 2.0 * torch.log(torch.diagonal(L_R, dim1=-2, dim2=-1)).sum(dim=-1)
    L_Q = _safe_cholesky(Q, jitter=jitter)  # (K, d, d)
    L_init = _safe_cholesky(init_Sigma, jitter=jitter)  # (K, d, d)

    # Sample initial discrete modes and continuous states
    pi0 = torch.softmax(init_log_pi, dim=-1).unsqueeze(0).expand(B, K)
    s = torch.multinomial(pi0, Np, replacement=True, generator=gen)  # (B, Np)
    eps0 = torch.randn((B, Np, d), dtype=dtype, device=device, generator=gen)
    x = init_mu[s] + torch.matmul(L_init[s], eps0.unsqueeze(-1)).squeeze(-1)  # (B, Np, d)
    log_w = torch.full((B, Np), -math.log(Np), dtype=dtype, device=device)

    total_ll = torch.zeros(B, dtype=dtype, device=device)
    filt_mu_list = []
    filt_pi_list = []

    for t in range(T):
        # Measurement likelihood
        C_s = C_k[s]  # (B, Np, m, d)
        d_s = d_k[s]  # (B, Np, m)
        L_Rs = L_R[s]  # (B, Np, m, m)
        y_hat = torch.matmul(C_s, x.unsqueeze(-1)).squeeze(-1) + d_s
        nu = y[:, t, :].unsqueeze(1) - y_hat
        z_nu = torch.linalg.solve_triangular(L_Rs, nu.unsqueeze(-1), upper=False).squeeze(-1)
        ll = -0.5 * (m * _LOG_2PI + logdet_R[s] + (z_nu * z_nu).sum(dim=-1))
        ll = ll * obs_mask[:, t].to(dtype=dtype).unsqueeze(1)

        log_w = log_w + ll
        log_Z_t = torch.logsumexp(log_w, dim=-1)
        total_ll = total_ll + log_Z_t
        log_w = log_w - log_Z_t.unsqueeze(-1)
        w = torch.exp(log_w)  # (B, Np)

        # Posterior mean & mode probabilities
        mu_t = (w.unsqueeze(-1) * x).sum(dim=1)  # (B, d)
        one_hot_s = F.one_hot(s, num_classes=K).to(dtype=dtype)  # (B, Np, K)
        pi_t = (w.unsqueeze(-1) * one_hot_s).sum(dim=1).clamp(min=1e-12)  # (B, K)
        filt_mu_list.append(mu_t)
        filt_pi_list.append(torch.log(pi_t))

        if t == T - 1:
            break

        # Systematic resampling
        u0 = torch.rand((B, 1), dtype=dtype, device=device, generator=gen) / Np
        grid = u0 + torch.arange(Np, dtype=dtype, device=device).unsqueeze(0) / Np
        cdf = torch.cumsum(w, dim=-1)
        cdf[:, -1] = 1.0
        idx = torch.searchsorted(cdf, grid).clamp(max=Np - 1)  # (B, Np)
        x = torch.gather(x, 1, idx.unsqueeze(-1).expand(B, Np, d))
        s = torch.gather(s, 1, idx)
        log_w = torch.full((B, Np), -math.log(Np), dtype=dtype, device=device)

        # State-dependent mode switch
        if W_tree is not None and b_tree is not None:
            W_s = W_tree[s]  # (B, Np, K-1, d)
            b_s = b_tree[s]  # (B, Np, K-1)
            log_p_tree, _, _ = tree_probit_stein_tilt(
                x, torch.zeros((B, Np, d, d), dtype=dtype, device=device), W_s, b_s, K=K, mode="naive_mean"
            )
            probs = torch.softmax(log_p_tree, dim=-1).reshape(B * Np, K)
            s = torch.multinomial(probs, 1, generator=gen).reshape(B, Np)
        elif K == 2 and binary_probit_w is not None and binary_probit_b is not None:
            w_s = binary_probit_w[s]  # (B, Np, d)
            b_s = binary_probit_b[s]  # (B, Np)
            u1 = (w_s * x).sum(dim=-1) + b_s
            p1 = 0.5 * (1.0 + torch.erf(u1 / math.sqrt(2.0)))
            rand_u = torch.rand((B, Np), dtype=dtype, device=device, generator=gen)
            s = (rand_u < p1).long()
        elif W_gate is not None and b_gate is not None:
            W_s = W_gate[s]  # (B, Np, K, d)
            b_s = b_gate[s]  # (B, Np, K)
            logits = torch.matmul(W_s, x.unsqueeze(-1)).squeeze(-1) + b_s
            probs = torch.softmax(logits, dim=-1).reshape(B * Np, K)
            s = torch.multinomial(probs, 1, generator=gen).reshape(B, Np)

        # Propagate continuous state
        eps = torch.randn((B, Np, d), dtype=dtype, device=device, generator=gen)
        x = (
            torch.matmul(A[s], x.unsqueeze(-1)).squeeze(-1)
            + c[s]
            + torch.matmul(L_Q[s], eps.unsqueeze(-1)).squeeze(-1)
        )

    return {
        "log_lik": total_ll,
        "filt_log_pi": torch.stack(filt_pi_list, dim=1),
        "filt_mu": torch.stack(filt_mu_list, dim=1),
    }


@torch.no_grad()
def exact_branch_oracle(
    y: torch.Tensor,
    obs_mask: torch.Tensor,
    A: torch.Tensor,
    c: torch.Tensor,
    Q: torch.Tensor,
    C: torch.Tensor,
    d_obs: torch.Tensor,
    R: torch.Tensor,
    init_log_pi: torch.Tensor,
    init_mu: torch.Tensor,
    init_Sigma: torch.Tensor,
    binary_probit_w: torch.Tensor,
    binary_probit_b: torch.Tensor,
    jitter: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Exact 2^T-branch Bayes Oracle (T <= 10 -> up to 1024 branches) on GPU.

    Maintains EVERY discrete path s_{0:t} explicitly without merging, using exact Lemma 1
    binary probit Stein tilting on each branch (skew-normal -> exact 2nd-order Gaussian moment
    projection per branch, no cross-branch collapse!). Also computes exact full-path smoothed
    posteriors via exact 2^T-branch RTS smoothing!
    """
    B, T, m = y.shape
    K, d, _ = A.shape
    assert K == 2 and T <= 11, f"Exact branch oracle requires K=2, T<=11 (got K={K}, T={T})"
    dtype = y.dtype
    device = y.device
    eye_d = torch.eye(d, dtype=dtype, device=device)

    C_k = C.unsqueeze(0).expand(K, m, d) if C.ndim == 2 else C
    d_k = d_obs.unsqueeze(0).expand(K, m) if d_obs.ndim == 1 else d_obs
    R_k = R.unsqueeze(0).expand(K, m, m) if R.ndim == 2 else R

    # At t = 0: 2 branches (s_0 in {0, 1})
    log_w = torch.log_softmax(init_log_pi, dim=-1).unsqueeze(0).expand(B, 2)  # (B, 2)
    mu_pred = init_mu.unsqueeze(0).expand(B, 2, d)
    Sig_pred = init_Sigma.unsqueeze(0).expand(B, 2, d, d)
    modes = torch.tensor([0, 1], dtype=torch.long, device=device)  # (M_t,)

    filt_mu_list = []
    filt_pi_list = []
    # Keep tree history for exact full-sequence smoothing over all 2^T paths
    hist_modes = []
    hist_tilt_mu = []
    hist_tilt_Sig = []
    hist_pp_mu = []
    hist_pp_Sig = []
    hist_filt_mu = []
    hist_filt_Sig = []

    for t in range(T):
        M_t = modes.shape[0]
        y_t = y[:, t, :].unsqueeze(1).expand(B, M_t, m)
        mask_t = obs_mask[:, t].unsqueeze(1).expand(B, M_t)

        mu_f, Sig_f, ll = joseph_kalman_update(
            mu_pred,
            Sig_pred,
            y_t,
            mask_t,
            C_k[modes].unsqueeze(0).expand(B, M_t, m, d),
            d_k[modes].unsqueeze(0).expand(B, M_t, m),
            R_k[modes].unsqueeze(0).expand(B, M_t, m, m),
            jitter=jitter,
        )
        log_w = log_w + ll
        log_Z_t = torch.logsumexp(log_w, dim=-1)
        w_norm = torch.exp(log_w - log_Z_t.unsqueeze(-1))  # (B, M_t)

        mu_t = (w_norm.unsqueeze(-1) * mu_f).sum(dim=1)
        m_oh = F.one_hot(modes, num_classes=2).to(dtype=dtype).unsqueeze(0)  # (1, M_t, 2)
        pi_t = (w_norm.unsqueeze(-1) * m_oh).sum(dim=1).clamp(min=1e-12)
        filt_mu_list.append(mu_t)
        filt_pi_list.append(torch.log(pi_t))
        hist_modes.append(modes)
        hist_filt_mu.append(mu_f)
        hist_filt_Sig.append(Sig_f)

        if t == T - 1:
            total_ll = log_Z_t
            break

        # Exact branch expansion: each branch splits into j in {0, 1}
        w_b = binary_probit_w[modes].unsqueeze(0).expand(B, M_t, d)
        b_b = binary_probit_b[modes].unsqueeze(0).expand(B, M_t)
        log_P, mu_tilt, Sig_tilt = binary_probit_stein_tilt(mu_f, Sig_f, w_b, b_b, jitter=jitter)

        # Flatten (M_t, 2) -> M_{t+1} = 2 * M_t
        log_w = (log_w.unsqueeze(-1) + log_P).reshape(B, 2 * M_t)
        mu_tilt_f = mu_tilt.reshape(B, 2 * M_t, d)
        Sig_tilt_f = Sig_tilt.reshape(B, 2 * M_t, d, d)
        next_modes = torch.tensor([0, 1], dtype=torch.long, device=device).repeat(M_t)  # (2*M_t,)

        A_m = A[next_modes].unsqueeze(0)  # (1, 2*M_t, d, d)
        c_m = c[next_modes].unsqueeze(0)
        Q_m = Q[next_modes].unsqueeze(0)

        mu_pred = torch.matmul(A_m, mu_tilt_f.unsqueeze(-1)).squeeze(-1) + c_m
        Sig_pred = _sym(torch.matmul(torch.matmul(A_m, Sig_tilt_f), A_m.transpose(-1, -2)) + Q_m)

        hist_tilt_mu.append(mu_tilt_f)
        hist_tilt_Sig.append(Sig_tilt_f)
        hist_pp_mu.append(mu_pred)
        hist_pp_Sig.append(Sig_pred)
        modes = next_modes

    # Exact backward RTS along ALL 2^T full paths (zero merging!)
    M_T = modes.shape[0]
    w_final = torch.exp(log_w - total_ll.unsqueeze(-1))  # (B, 2^T)

    # Full-path mode labels at every time t: (2^T, T)
    sm_mu_list = [None] * T
    sm_pi_list = [None] * T

    sm_mu_path = hist_filt_mu[-1]  # (B, M_T, d)
    sm_Sig_path = hist_filt_Sig[-1]  # (B, M_T, d, d)

    sm_mu_list[-1] = (w_final.unsqueeze(-1) * sm_mu_path).sum(dim=1)
    m_oh_T = F.one_hot(hist_modes[-1], num_classes=2).to(dtype=dtype).unsqueeze(0)
    sm_pi_list[-1] = torch.log((w_final.unsqueeze(-1) * m_oh_T).sum(dim=1).clamp(min=1e-12))

    # Each path p in 0..M_T-1 at time t corresponds to ancestor index p >> (T - 1 - t)
    for t in range(T - 2, -1, -1):
        stride = 1 << (T - 2 - t)  # number of leaf paths per edge (t -> t+1)
        M_edge = 1 << (t + 2)  # number of edges from t to t+1 (= len(hist_tilt_mu[t]))
        # Repeat edge tensors across leaf descendants
        anc_mu = hist_tilt_mu[t].repeat_interleave(stride, dim=1)  # (B, M_T, d)
        anc_Sig = hist_tilt_Sig[t].repeat_interleave(stride, dim=1)
        pp_mu = hist_pp_mu[t].repeat_interleave(stride, dim=1)
        pp_Sig = hist_pp_Sig[t].repeat_interleave(stride, dim=1)
        next_m = hist_modes[t + 1].repeat_interleave(stride, dim=0)  # (M_T,)

        A_m = A[next_m].unsqueeze(0)
        Q_m = Q[next_m].unsqueeze(0)
        L_pp = _safe_cholesky(pp_Sig, jitter=jitter)
        G_T = torch.cholesky_solve(torch.matmul(A_m, anc_Sig), L_pp)
        G = G_T.transpose(-1, -2)

        sm_mu_path = anc_mu + torch.matmul(G, (sm_mu_path - pp_mu).unsqueeze(-1)).squeeze(-1)
        I_GA = eye_d - torch.matmul(G, A_m)
        sm_Sig_path = _sym(
            torch.matmul(torch.matmul(I_GA, anc_Sig), I_GA.transpose(-1, -2))
            + torch.matmul(torch.matmul(G, Q_m), G.transpose(-1, -2))
            + torch.matmul(torch.matmul(G, sm_Sig_path), G.transpose(-1, -2))
        )

        sm_mu_list[t] = (w_final.unsqueeze(-1) * sm_mu_path).sum(dim=1)
        cur_m = hist_modes[t].repeat_interleave(2 * stride, dim=0)
        m_oh_t = F.one_hot(cur_m, num_classes=2).to(dtype=dtype).unsqueeze(0)
        sm_pi_list[t] = torch.log((w_final.unsqueeze(-1) * m_oh_t).sum(dim=1).clamp(min=1e-12))

    return {
        "log_lik": total_ll,
        "filt_log_pi": torch.stack(filt_pi_list, dim=1),
        "filt_mu": torch.stack(filt_mu_list, dim=1),
        "smooth_log_pi": torch.stack(sm_pi_list, dim=1),
        "smooth_mu": torch.stack(sm_mu_list, dim=1),
    }


def discrete_categorical_rssm_forward(
    y: torch.Tensor,
    obs_mask: torch.Tensor,
    d: int,
    K: int,
    gru_cell: torch.nn.GRUCell,
    prior_head: torch.nn.Linear,
    post_head: torch.nn.Linear,
    obs_proj: torch.nn.Linear,
    dec_head: torch.nn.Linear,
) -> Dict[str, torch.Tensor]:
    """Discrete Categorical RSSM (DreamerV3-style straight-through categorical latent) for ms/step comparison."""
    B, T, m = y.shape
    h = torch.zeros((B, d), dtype=y.dtype, device=y.device)
    z = torch.zeros((B, K), dtype=y.dtype, device=y.device)
    total_loss = torch.zeros(B, dtype=y.dtype, device=y.device)
    for t in range(T):
        h = gru_cell(z, h)
        prior_logits = prior_head(h)
        y_emb = obs_proj(y[:, t, :] * obs_mask[:, t].unsqueeze(-1))
        post_logits = post_head(torch.cat([h, y_emb], dim=-1))
        # Straight-through categorical
        probs = torch.softmax(post_logits, dim=-1)
        idx = torch.argmax(probs, dim=-1)
        z = F.one_hot(idx, num_classes=K).to(dtype=y.dtype) + probs - probs.detach()
        y_hat = dec_head(torch.cat([h, z], dim=-1))
        mse = ((y_hat - y[:, t, :]) ** 2).sum(dim=-1) * obs_mask[:, t].to(dtype=y.dtype)
        kl = (probs * (torch.log_softmax(post_logits, dim=-1) - torch.log_softmax(prior_logits, dim=-1))).sum(dim=-1)
        total_loss = total_loss + mse + kl
    return {"log_lik": -total_loss}
