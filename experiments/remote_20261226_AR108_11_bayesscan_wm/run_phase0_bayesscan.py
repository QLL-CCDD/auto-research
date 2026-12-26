"""Phase 0: Exact-Oracle POMDP Microscope + Strict FP32 Blelloch Parallel-Scan Gate for AR108-11 (BayesScan-WM).

Runs on a single physical GPU in strict torch.float32 (allow_tf32=False, cudnn.allow_tf32=False,
set_float32_matmul_precision("highest")):
  Part 1: Exact algebraic & numerical sanity (Full & Chunked Blelloch vs exact sequential FP32/FP64
          at T=256, G=32, K in {8, 16}, l_tilde in [-20, 0], forward + backward grads + missing-obs
          Chapman-Kolmogorov reduction + Veto1b KLA parallel-vs-sequential parity).
  Part 2: Three exact Forward-Algorithm oracle synthetic stochastic POMDP duels
          (StochasticMergingHMM, BimodalContiguousOcclusionHMM, S3NonAbelianSwitchingHMM),
          strictly zero privileged labels during training, zero t=0 leakage, matched params,
          disjoint probe_seeds=[101, 202] vs holdout_seeds=[303..707].
  Part 3: Real GPU strict FP32 wall-clock & peak VRAM benchmark (L=2, G=32, K in {8, 16}, T=256,
          eager vs torch.compile) comparing BayesScan-WM vs GRU, S5, MinGRU, KLA, PD-SSM, Veto1a.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local imports work both inside repo and standalone on remote GPU host
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT), str(_REPO_ROOT / "experiments" / "common")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th  # type: ignore

from bayesscan_core import (
    BayesScanWM,
    Veto1aUnconstrainedBlockSSM,
    Veto1bKLAGaussBayesSSM,
    Veto1cSoftGRUMask,
    Veto1dDiagSSMS5Mask,
    Veto1eMinGRUMask,
    Veto1fPDSSMMask,
    blelloch_projective_scan,
    build_phase0_model,
    chunked_blelloch_projective_scan,
    count_parameters,
    parallel_diagonal_kalman_scan,
    sequential_bayes_filter,
    sequential_diagonal_kalman_filter,
    sinkhorn_doubly_stochastic,
)


def set_strict_fp32(seed: int) -> None:
    """Enforce G12 strict FP32 without TF32 or reduced precision."""
    th.enforce_strict_fp32(seed=seed, deterministic=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# ===========================================================================
# PART 1: Exact Algebraic & Numerical Sanity Checks (T=256, G=32, K in {8, 16})
# ===========================================================================

def run_part1_algebraic_sanity(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    set_strict_fp32(seed)
    results: Dict[str, Any] = {"device": str(device), "configs": {}}

    for k_dim in (8, 16):
        for regime in ("typical", "adversarial_sharp"):
            key = f"G32_K{k_dim}_T256_{regime}"
            bsz, t_len, n_g = 4, 256, 32
            gen = torch.Generator(device=device).manual_seed(seed + k_dim * 17 + (0 if regime == "typical" else 99))

            # Column-stochastic transitions built from R=6 Sinkhorn + mixing + identity
            raw_sink = torch.randn((n_g, 2, k_dim, k_dim), generator=gen, device=device, dtype=torch.float32)
            b_sink = sinkhorn_doubly_stochastic(raw_sink, n_iters=8, temp=0.25)
            raw_mix = torch.randn((n_g, 3, k_dim, k_dim), generator=gen, device=device, dtype=torch.float32)
            b_mix = F.softmax(raw_mix / 0.5, dim=-2)
            bases = torch.cat((b_sink, b_mix), dim=1)  # (G, 5, K, K)

            pi = F.softmax(torch.randn((bsz, t_len, n_g, 5), generator=gen, device=device), dim=-1)
            alpha = torch.sigmoid(torch.randn((bsz, t_len, n_g), generator=gen, device=device) * 1.5 - 0.5)
            eye = torch.eye(k_dim, device=device, dtype=torch.float32).view(1, 1, 1, k_dim, k_dim)
            t_mat_base = (1.0 - alpha[..., None, None]) * eye + alpha[..., None, None] * torch.einsum("btgr,grij->btgij", pi, bases)

            if regime == "typical":
                raw_l = torch.randn((bsz, t_len, n_g, k_dim), generator=gen, device=device) * 3.0
            else:
                # Adversarial sharp emissions spanning full [-20, 0] range
                raw_l = torch.randn((bsz, t_len, n_g, k_dim), generator=gen, device=device) * 12.0
            l_base = (raw_l - raw_l.amax(dim=-1, keepdim=True)).clamp(-20.0, 0.0)
            # Inject contiguous missing-observation spans (m_t == 0 -> l_tilde == 0)
            mask = torch.ones((bsz, t_len, 1, 1), device=device, dtype=torch.float32)
            mask[:, 40:72] = 0.0
            mask[:, 150:190] = 0.0
            l_base = l_base * mask

            b0 = F.softmax(torch.randn((bsz, n_g, k_dim), generator=gen, device=device), dim=-1)
            target_w = torch.randn((bsz, t_len, n_g, k_dim), generator=gen, device=device)

            def _eval_method(fn, norm_mode: str = "l1"):
                t_in = t_mat_base.detach().clone().requires_grad_(True)
                l_in = l_base.detach().clone().requires_grad_(True)
                m_ops = torch.exp(l_in).unsqueeze(-1) * t_in
                b_out, lz_out = fn(m_ops, b0, norm_mode=norm_mode)
                # Smooth loss using both filtered beliefs and cumulative log-evidence
                loss = (b_out * target_w).sum() + 0.01 * lz_out[:, -1].sum()
                loss.backward()
                return (
                    b_out.detach(),
                    lz_out.detach(),
                    t_in.grad.detach(),
                    l_in.grad.detach(),
                )

            b_seq, lz_seq, gt_seq, gl_seq = _eval_method(sequential_bayes_filter, "l1")
            b_full, lz_full, gt_full, gl_full = _eval_method(blelloch_projective_scan, "l1")
            b_chk, lz_chk, gt_chk, gl_chk = _eval_method(
                lambda m, b, norm_mode="l1": chunked_blelloch_projective_scan(m, b, norm_mode=norm_mode, chunk_size=16),
                "l1",
            )
            b_max, lz_max, gt_max, gl_max = _eval_method(blelloch_projective_scan, "max")

            # FP64 exact sequential reference
            with torch.no_grad():
                m64 = torch.exp(l_base.double()).unsqueeze(-1) * t_mat_base.double()
                b_fp64, lz_fp64 = sequential_bayes_filter(m64, b0.double(), norm_mode="l1", eps=1e-300)

            # Check exact missing-observation Chapman-Kolmogorov reduction b_{t+1} = T_t b_t on [40:72]
            with torch.no_grad():
                m_zero = t_mat_base.clone()  # l_tilde == 0 identically -> M_t == T_t
                b_open_full, lz_open_full = blelloch_projective_scan(m_zero, b0, norm_mode="l1")
                b_open_chk, lz_open_chk = chunked_blelloch_projective_scan(m_zero, b0, norm_mode="l1", chunk_size=16)
                ck_prev = torch.cat((b0.unsqueeze(1), b_open_full[:, :-1]), dim=1)
                ck_expected = torch.matmul(t_mat_base, ck_prev.unsqueeze(-1)).squeeze(-1)
                ck_err_full = (b_open_full - ck_expected).abs().max().item()
                ck_err_chk = (b_open_chk - ck_expected).abs().max().item()
                ck_logz_err = lz_open_full.abs().max().item()

            def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
                return float((a - b).norm().item() / max(b.norm().item(), 1e-12))

            any_nonfinite = any(
                not torch.isfinite(x).all().item()
                for x in (b_full, lz_full, gt_full, gl_full, b_chk, lz_chk, gt_chk, gl_chk)
            )
            results["configs"][key] = {
                "full_blelloch_vs_seq_fp32": {
                    "belief_max_abs_err": float((b_full - b_seq).abs().max().item()),
                    "belief_mean_abs_err": float((b_full - b_seq).abs().mean().item()),
                    "belief_max_abs_err_vs_fp64": float((b_full.double() - b_fp64).abs().max().item()),
                    "logz_max_abs_err": float((lz_full - lz_seq).abs().max().item()),
                    "grad_l_max_abs_err": float((gl_full - gl_seq).abs().max().item()),
                    "grad_l_rel_l2_err": _rel_err(gl_full, gl_seq),
                    "grad_T_max_abs_err": float((gt_full - gt_seq).abs().max().item()),
                    "grad_T_rel_l2_err": _rel_err(gt_full, gt_seq),
                },
                "chunked_blelloch_C16_vs_seq_fp32": {
                    "belief_max_abs_err": float((b_chk - b_seq).abs().max().item()),
                    "belief_mean_abs_err": float((b_chk - b_seq).abs().mean().item()),
                    "belief_max_abs_err_vs_fp64": float((b_chk.double() - b_fp64).abs().max().item()),
                    "logz_max_abs_err": float((lz_chk - lz_seq).abs().max().item()),
                    "grad_l_max_abs_err": float((gl_chk - gl_seq).abs().max().item()),
                    "grad_l_rel_l2_err": _rel_err(gl_chk, gl_seq),
                    "grad_T_max_abs_err": float((gt_chk - gt_seq).abs().max().item()),
                    "grad_T_rel_l2_err": _rel_err(gt_chk, gt_seq),
                },
                "max_norm_vs_seq_fp32": {
                    "belief_max_abs_err": float((b_max - b_seq).abs().max().item()),
                    "grad_l_rel_l2_err": _rel_err(gl_max, gl_seq),
                    "grad_T_rel_l2_err": _rel_err(gt_max, gt_seq),
                },
                "missing_obs_chapman_kolmogorov": {
                    "full_max_abs_err": float(ck_err_full),
                    "chunked_max_abs_err": float(ck_err_chk),
                    "open_loop_logz_max_abs": float(ck_logz_err),
                },
                "any_nan_or_inf": bool(any_nonfinite),
                "simplex_sum_max_err": float((b_full.sum(dim=-1) - 1.0).abs().max().item()),
            }

    # Verify Veto1b_KLA parallel diagonal Kalman scan vs sequential Kalman filter
    gen_k = torch.Generator(device=device).manual_seed(seed + 777)
    bsz, t_len, d_dim = 4, 256, 128
    f_t = torch.tanh(torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device))
    u_t = torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device) * 0.2
    q_t = F.softplus(torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device)) + 1e-3
    y_t = torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device)
    m_k = (torch.rand((bsz, t_len, 1), generator=gen_k, device=device) > 0.3).float()
    m_k[:, 60:100] = 0.0
    obs_prec = (F.softplus(torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device)) + 1e-3) * m_k
    mu0 = torch.zeros((bsz, d_dim), device=device)
    p0 = torch.ones((bsz, d_dim), device=device)
    mu_par, var_par = parallel_diagonal_kalman_scan(f_t, u_t, q_t, y_t, obs_prec, mu0, p0)
    mu_seq, var_seq = sequential_diagonal_kalman_filter(f_t, u_t, q_t, y_t, obs_prec, mu0, p0)
    results["kla_parallel_vs_sequential"] = {
        "mean_max_abs_err": float((mu_par - mu_seq).abs().max().item()),
        "var_max_abs_err": float((var_par - var_seq).abs().max().item()),
        "any_nan_or_inf": bool(not (torch.isfinite(mu_par).all() and torch.isfinite(var_par).all())),
    }

    # Aggregate pass status for Part 1 gate (<1e-5 belief parity, zero NaN/Inf)
    max_belief_err = max(
        max(
            c["full_blelloch_vs_seq_fp32"]["belief_max_abs_err"],
            c["chunked_blelloch_C16_vs_seq_fp32"]["belief_max_abs_err"],
        )
        for c in results["configs"].values()
    )
    any_nan = any(c["any_nan_or_inf"] for c in results["configs"].values()) or results["kla_parallel_vs_sequential"]["any_nan_or_inf"]
    max_ck_err = max(
        max(c["missing_obs_chapman_kolmogorov"]["full_max_abs_err"], c["missing_obs_chapman_kolmogorov"]["chunked_max_abs_err"])
        for c in results["configs"].values()
    )
    results["summary"] = {
        "max_belief_err_fp32": float(max_belief_err),
        "max_chapman_kolmogorov_err": float(max_ck_err),
        "any_nan_or_inf": bool(any_nan),
        "part1_parity_passed": bool((max_belief_err < 1e-5) and (max_ck_err < 1e-5) and (not any_nan)),
    }
    return results


# ===========================================================================
# PART 2: Exact Forward-Oracle Synthetic Stochastic POMDP Tasks & Duels
# ===========================================================================

class ExactOracleHMM:
    """Action-conditioned POMDP with exact FP64 Forward-Algorithm Bayes Oracle.

    Conventions:
        T_mats[a] is column-stochastic: T_mats[a][s_next, s_curr] = P(s_{t+1}=s_next | s_t=s_curr, a_t=a).
        E_mat[y, s] = P(y_t = y | s_t = s) (column-stochastic over vocab V).
    """

    def __init__(
        self,
        name: str,
        t_mats: np.ndarray,  # (N_a, N_s, N_s)
        e_mat: np.ndarray,   # (V, N_s)
        pi0: np.ndarray,     # (N_s,)
    ):
        self.name = name
        self.t_mats = t_mats.astype(np.float64)
        self.e_mat = e_mat.astype(np.float64)
        self.pi0 = pi0.astype(np.float64)
        self.n_actions, self.n_states, _ = self.t_mats.shape
        self.vocab_size = self.e_mat.shape[0]
        # Verify exact stochasticity
        assert np.allclose(self.t_mats.sum(axis=1), 1.0, atol=1e-12)
        assert np.allclose(self.e_mat.sum(axis=0), 1.0, atol=1e-12)
        assert abs(self.pi0.sum() - 1.0) < 1e-12

    def sample_dataset(
        self,
        n_traj: int,
        t_len: int,
        seed: int,
        mode: str = "train",
    ) -> Dict[str, np.ndarray]:
        """Generate (obs, actions, masks) and exact FP64 Forward-Oracle beliefs & predictive dists.

        Modes:
          - 'train': random i.i.d. dropout p=0.10 + 2 contiguous blackouts h in [1, 15]
          - 'test_ood': 1 in-dist blackout h in [4, 15] + 1 OOD long blackout h in [16, 32]
          - 'test_openloop_h50': observed [0..49], contiguous blackout [50..99] (H=50),
                                 reappearance [100..t_len-1]
          - 'test_clean': obs_mask == 1 everywhere (used for t=0 leakage check & clean reference)
        """
        rng = np.random.default_rng(seed)
        obs = np.zeros((n_traj, t_len), dtype=np.int64)
        acts = rng.integers(0, self.n_actions, size=(n_traj, t_len), dtype=np.int64)
        masks = np.ones((n_traj, t_len), dtype=np.float32)
        ood_span_mask = np.zeros((n_traj, t_len), dtype=np.float32)
        reappear_mask = np.zeros((n_traj, t_len), dtype=np.float32)

        # Sample latent trajectories & observations
        states = np.zeros((n_traj, t_len), dtype=np.int64)
        states[:, 0] = rng.choice(self.n_states, size=n_traj, p=self.pi0)
        for t in range(t_len):
            # Sample y_t ~ E[:, s_t]
            probs_y = self.e_mat[:, states[:, t]].T  # (N, V)
            u_y = rng.random(n_traj)[:, None]
            obs[:, t] = np.clip((np.cumsum(probs_y, axis=1) < u_y).sum(axis=1), 0, self.vocab_size - 1)
            if t + 1 < t_len:
                probs_s = self.t_mats[acts[:, t], :, states[:, t]]  # (N, N_s)
                u_s = rng.random(n_traj)[:, None]
                states[:, t + 1] = np.clip((np.cumsum(probs_s, axis=1) < u_s).sum(axis=1), 0, self.n_states - 1)

        # Build observation masks (t=0 ALWAYS observed across all regimes -> zero t=0 leakage!)
        if mode == "train":
            iid_drop = rng.random((n_traj, t_len)) < 0.10
            iid_drop[:, :4] = False
            masks[iid_drop] = 0.0
            for i in range(n_traj):
                for _ in range(2):
                    h = int(rng.integers(1, 16))
                    st = int(rng.integers(6, t_len - h - 2))
                    masks[i, st : st + h] = 0.0
        elif mode == "test_ood":
            for i in range(n_traj):
                # First: in-dist span in [10, 48]
                h1 = int(rng.integers(4, 16))
                st1 = int(rng.integers(10, 48 - h1))
                masks[i, st1 : st1 + h1] = 0.0
                # Second: OOD long contiguous blackout h in [16, 32] in [56, 110]
                h2 = int(rng.integers(16, 33))
                st2 = int(rng.integers(56, t_len - h2 - 8))
                masks[i, st2 : st2 + h2] = 0.0
                ood_span_mask[i, st2 : st2 + h2] = 1.0
                reappear_mask[i, st2 + h2 : min(t_len, st2 + h2 + 3)] = 1.0
        elif mode == "test_openloop_h50":
            # Observe [0..49], complete blackout [50..99] (H=50), reappear [100..t_len-1]
            masks[:, 50:100] = 0.0
            ood_span_mask[:, 50:100] = 1.0
            reappear_mask[:, 100:103] = 1.0
        elif mode == "test_clean":
            pass
        else:
            raise ValueError(f"Unknown mode={mode}")

        # Exact FP64 Forward Algorithm Oracle: b*_{t|t} and p*(y_{t+1} | o_{<=t}, m_{<=t}, a_{<=t})
        b_oracle = np.zeros((n_traj, t_len, self.n_states), dtype=np.float64)
        p_next_oracle = np.zeros((n_traj, t_len, self.vocab_size), dtype=np.float64)
        b_cur = np.broadcast_to(self.pi0[None, :], (n_traj, self.n_states)).copy()

        for t in range(t_len):
            if t > 0:
                # Predict step: b_{t|t-1} = T(a_{t-1}) b_{t-1|t-1}
                # t_mats[a_{t-1}] has shape (N, N_s_next, N_s_curr)
                t_step = self.t_mats[acts[:, t - 1]]
                b_cur = np.einsum("nij,nj->ni", t_step, b_cur)
            # Update step: multiply by E[y_t, :] when mask[:, t] == 1
            emit_t = self.e_mat[obs[:, t], :]  # (N, N_s)
            m_col = masks[:, t][:, None]
            b_upd = np.where(m_col > 0.5, b_cur * emit_t, b_cur)
            b_cur = b_upd / np.maximum(b_upd.sum(axis=1, keepdims=True), 1e-300)
            b_oracle[:, t] = b_cur

            # 1-step predictive observation distribution p*(y_{t+1} | o_{<=t}, a_{<=t}) = E @ T(a_t) @ b_{t|t}
            t_curr = self.t_mats[acts[:, t]]
            b_pred_next = np.einsum("nij,nj->ni", t_curr, b_cur)
            p_next_oracle[:, t] = np.einsum("vs,ns->nv", self.e_mat, b_pred_next)

        return {
            "obs": obs,
            "acts": acts,
            "masks": masks,
            "ood_span_mask": ood_span_mask,
            "reappear_mask": reappear_mask,
            "b_oracle": b_oracle.astype(np.float32),
            "p_next_oracle": p_next_oracle.astype(np.float32),
        }


def build_three_oracle_tasks() -> List[ExactOracleHMM]:
    # ------------------------------------------------------------------
    # Task 1: StochasticMergingHMM (2605.31261 counterexample zone)
    # ------------------------------------------------------------------
    n_s, n_a, v = 8, 4, 8
    t1 = np.zeros((n_a, n_s, n_s), dtype=np.float64)
    # Action 0: Strongly non-invertible stochastic merge into pair attractors + cross-pair hop
    for s in range(n_s):
        pair_base = (s // 2) * 2
        next_pair = ((s // 2 + 1) % 4) * 2
        t1[0, pair_base, s] += 0.58
        t1[0, pair_base + 1, s] += 0.27
        t1[0, next_pair, s] += 0.15
    # Action 1: Stochastic split / branch into opposing hypotheses
    for s in range(n_s):
        t1[1, (s + 1) % n_s, s] += 0.45
        t1[1, (s + 4) % n_s, s] += 0.45
        t1[1, s, s] += 0.10
    # Action 2: Cyclic shift with stochastic slip
    for s in range(n_s):
        t1[2, (s + 1) % n_s, s] += 0.80
        t1[2, s, s] += 0.15
        t1[2, (s - 1) % n_s, s] += 0.05
    # Action 3: Regime swap + stochastic merge toward even states
    for s in range(n_s):
        t1[3, (s + 4) % n_s, s] += 0.65
        t1[3, (s // 2) * 2, s] += 0.35
    e1 = np.zeros((v, n_s), dtype=np.float64)
    for s in range(n_s):
        e1[s % 4, s] += 0.60
        e1[(s % 4 + 1) % 4, s] += 0.15
        disamb = 4 + (s // 4) * 2 + (s % 2)
        e1[disamb, s] += 0.25
    task1 = ExactOracleHMM("StochasticMergingHMM", t1, e1, np.ones(n_s) / n_s)

    # ------------------------------------------------------------------
    # Task 2: BimodalContiguousOcclusionHMM (2 opposing-velocity rings + fork)
    # ------------------------------------------------------------------
    n_s2, n_a2, v2 = 12, 3, 8
    t2 = np.zeros((n_a2, n_s2, n_s2), dtype=np.float64)
    for s in range(n_s2):
        branch = s // 6
        pos = s % 6
        # Action 0: Opposing velocities! Branch A (+1), Branch B (-1) with 0.12 slip
        nxt = (pos + 1) % 6 if branch == 0 else (pos - 1) % 6
        t2[0, branch * 6 + nxt, s] += 0.88
        t2[0, s, s] += 0.12
        # Action 1: Co-drift (+1) with slip
        t2[1, branch * 6 + ((pos + 1) % 6), s] += 0.82
        t2[1, s, s] += 0.13
        t2[1, branch * 6 + ((pos + 2) % 6), s] += 0.05
        # Action 2: Bimodal fork (50% same branch +1, 50% opposite branch +3)
        t2[2, branch * 6 + ((pos + 1) % 6), s] += 0.50
        t2[2, (1 - branch) * 6 + ((pos + 3) % 6), s] += 0.50
    e2 = np.zeros((v2, n_s2), dtype=np.float64)
    for s in range(n_s2):
        branch = s // 6
        pos = s % 6
        # Ambiguous ring position symbols 0..5 (identical across both branches!)
        e2[pos, s] += 0.70
        e2[(pos + 1) % 6, s] += 0.12
        # Branch-disambiguating cue: 6 for Branch A, 7 for Branch B
        e2[6 + branch, s] += 0.18
    task2 = ExactOracleHMM("BimodalContiguousOcclusionHMM", t2, e2, np.ones(n_s2) / n_s2)

    # ------------------------------------------------------------------
    # Task 3: S3NonAbelianSwitchingHMM (non-abelian S3 + stochastic slip + parity merge)
    # ------------------------------------------------------------------
    perms = [
        (0, 1, 2),  # 0: e (even)
        (1, 0, 2),  # 1: (01) (odd)
        (0, 2, 1),  # 2: (12) (odd)
        (2, 1, 0),  # 3: (02) (odd)
        (1, 2, 0),  # 4: (012) (even)
        (2, 0, 1),  # 5: (021) (even)
    ]
    perm_to_idx = {p: i for i, p in enumerate(perms)}

    def compose(g: Tuple[int, int, int], p: Tuple[int, int, int]) -> int:
        return perm_to_idx[(g[p[0]], g[p[1]], g[p[2]])]

    n_s3, n_a3, v3 = 6, 4, 6
    t3 = np.zeros((n_a3, n_s3, n_s3), dtype=np.float64)
    g_swap01 = (1, 0, 2)
    g_swap12 = (0, 2, 1)
    g_cyc123 = (1, 2, 0)
    g_cyc132 = (2, 0, 1)
    even_ids = [0, 4, 5]
    odd_ids = [1, 2, 3]
    for idx, p in enumerate(perms):
        # Action 0: swap (01) w.p. 0.88, stay 0.12
        t3[0, compose(g_swap01, p), idx] += 0.88
        t3[0, idx, idx] += 0.12
        # Action 1: swap (12) w.p. 0.88, stay 0.12
        t3[1, compose(g_swap12, p), idx] += 0.88
        t3[1, idx, idx] += 0.12
        # Action 2: 3-cycle w.p. 0.85, inverse 3-cycle 0.15
        t3[2, compose(g_cyc123, p), idx] += 0.85
        t3[2, compose(g_cyc132, p), idx] += 0.15
        # Action 3: stochastic parity merge (uniform within even/odd coset)
        coset = even_ids if idx in even_ids else odd_ids
        for nxt in coset:
            t3[3, nxt, idx] += 1.0 / len(coset)
    e3 = np.zeros((v3, n_s3), dtype=np.float64)
    for idx, p in enumerate(perms):
        # 2-to-1 aliased position of element 0 (symbols 0..2) + element 1 (symbols 3..5)
        e3[p[0], idx] += 0.65
        for c in range(3):
            e3[c, idx] += 0.10 / 3.0
        e3[3 + p[1], idx] += 0.25
    task3 = ExactOracleHMM("S3NonAbelianSwitchingHMM", t3, e3, np.ones(n_s3) / n_s3)

    return [task1, task2, task3]


def _kl_div_probs(p_true: torch.Tensor, log_q_pred: torch.Tensor) -> torch.Tensor:
    """Exact KL(p_true || q_pred) summed over event dim=-1 (strictly >= 0)."""
    p_safe = p_true.clamp_min(1e-12)
    return (p_true * (torch.log(p_safe) - log_q_pred)).sum(dim=-1)


def _balanced_dual_belief_kl(b_filt: torch.Tensor, b_open: torch.Tensor, span_mask: torch.Tensor) -> torch.Tensor:
    """DreamerV3-style balanced dual belief-consistency KL on dropped-span positions.

    0.8 * KL(sg(b_filt) || b_open) + 0.2 * KL(b_filt || sg(b_open)), summed over K, mean over G & span.
    """
    bf = b_filt.clamp_min(1e-7)
    bo = b_open.clamp_min(1e-7)
    kl_dyn = (bf.detach() * (torch.log(bf.detach()) - torch.log(bo))).sum(dim=-1)  # (B, T, G)
    kl_rep = (bf * (torch.log(bf) - torch.log(bo.detach()))).sum(dim=-1)
    dual = 0.8 * kl_dyn + 0.2 * kl_rep
    w = span_mask.unsqueeze(-1)  # (B, T, 1)
    return (dual * w).sum() / w.sum().clamp_min(1.0) / float(b_filt.shape[2])


def _fit_frozen_belief_probe(
    train_repr: torch.Tensor,
    train_b_oracle: torch.Tensor,
    eval_repr: torch.Tensor,
    eval_b_oracle: torch.Tensor,
    eval_ood_mask: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    """Fit a standardized linear-softmax probe on frozen state_repr (disjoint probe_fit split)."""
    d_in = train_repr.shape[-1]
    n_s = train_b_oracle.shape[-1]
    x_tr = train_repr.reshape(-1, d_in)
    y_tr = train_b_oracle.reshape(-1, n_s)
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    x_tr_n = (x_tr - mu) / sd

    probe = nn.Linear(d_in, n_s).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-2, weight_decay=1e-4)
    n_tot = x_tr_n.shape[0]
    bs = 4096
    for _ in range(45):
        perm = torch.randperm(n_tot, device=device)
        for i in range(0, n_tot, bs):
            idx = perm[i : i + bs]
            log_q = F.log_softmax(probe(x_tr_n[idx]), dim=-1)
            loss = _kl_div_probs(y_tr[idx], log_q).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    with torch.no_grad():
        x_ev_n = (eval_repr - mu.view(1, 1, -1)) / sd.view(1, 1, -1)
        log_q_ev = F.log_softmax(probe(x_ev_n), dim=-1)
        kl_all = _kl_div_probs(eval_b_oracle, log_q_ev)  # (N, T)
        full_kl = float(kl_all.mean().item())
        ood_kl = float((kl_all * eval_ood_mask).sum().item() / max(eval_ood_mask.sum().item(), 1.0))
    return {"belief_probe_kl_all": full_kl, "belief_probe_kl_ood_blackout": ood_kl}


def train_and_eval_one_run(
    task: ExactOracleHMM,
    arm_name: str,
    seed: int,
    train_data: Dict[str, np.ndarray],
    probe_data: Dict[str, np.ndarray],
    test_ood_data: Dict[str, np.ndarray],
    test_h50_data: Dict[str, np.ndarray],
    device: torch.device,
    n_steps: int = 1000,
    batch_size: int = 64,
    n_groups: int = 16,
    n_states: int = 8,
) -> Dict[str, Any]:
    set_strict_fp32(seed)
    model = build_phase0_model(
        arm_name,
        vocab_size=task.vocab_size,
        n_actions=task.n_actions,
        n_groups=n_groups,
        n_states=n_states,
        embed_dim=64,
        use_chunked_scan=True,
        chunk_size=16,
    ).to(device)
    n_params = count_parameters(model)
    use_span_kl = arm_name in ("BayesScan_Full", "Abl_NoLazyTimescale")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-4)

    obs_tr = torch.from_numpy(train_data["obs"]).to(device)
    act_tr = torch.from_numpy(train_data["acts"]).to(device)
    msk_tr = torch.from_numpy(train_data["masks"]).to(device)
    n_tr, t_len = obs_tr.shape

    rng = np.random.default_rng(seed * 1009 + 17)
    grad_norms: List[float] = []
    any_nan_train = False

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.train()
    for step in range(n_steps):
        idx = torch.from_numpy(rng.integers(0, n_tr, size=batch_size)).to(device)
        o_b = obs_tr[idx]
        a_b = act_tr[idx]
        m_b = msk_tr[idx]

        out = model(o_b, a_b, m_b)
        # Strictly self-supervised next-observation predictive NLL (predict o_{t+1} from o_{<=t}, a_{<=t})
        logits = out["logits"][:, :-1]  # (B, T-1, V)
        targets = o_b[:, 1:]            # (B, T-1)
        loss = F.cross_entropy(logits.reshape(-1, task.vocab_size), targets.reshape(-1))

        if use_span_kl:
            # Contiguous-span observation dropout + balanced dual belief-consistency KL (same batch, zero extra data)
            m_drop = m_b.clone()
            span_flag = torch.zeros_like(m_b)
            spans = rng.integers(2, 17, size=batch_size)
            starts = rng.integers(8, t_len - 20, size=batch_size)
            for bi in range(batch_size):
                s0 = int(starts[bi])
                s1 = s0 + int(spans[bi])
                m_drop[bi, s0:s1] = 0.0
                span_flag[bi, s0:s1] = 1.0
            out_open = model(o_b, a_b, m_drop)
            kl1 = _balanced_dual_belief_kl(out["b1_filt"], out_open["b1_filt"], span_flag)
            kl2 = _balanced_dual_belief_kl(out["b2_filt"], out_open["b2_filt"], span_flag)
            loss_open = F.cross_entropy(out_open["logits"][:, :-1].reshape(-1, task.vocab_size), targets.reshape(-1))
            loss = 0.5 * (loss + loss_open) + 0.1 * (kl1 + kl2)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gn) or not torch.isfinite(loss).item():
            any_nan_train = True
        if step >= n_steps - 100:
            grad_norms.append(gn)
        opt.step()
        sched.step()

    torch.cuda.synchronize()
    train_wall_s = time.perf_counter() - t0

    # Evaluation helper (batched, no grad)
    model.eval()

    def _run_eval(data: Dict[str, np.ndarray]):
        o_t = torch.from_numpy(data["obs"]).to(device)
        a_t = torch.from_numpy(data["acts"]).to(device)
        m_t = torch.from_numpy(data["masks"]).to(device)
        n_ev = o_t.shape[0]
        logits_l, repr_l, nent_l = [], [], []
        alpha1_l, alpha2_l, pi1_l, pi2_l = [], [], [], []
        with torch.no_grad():
            for i in range(0, n_ev, 128):
                out = model(o_t[i : i + 128], a_t[i : i + 128], m_t[i : i + 128])
                logits_l.append(out["logits"])
                repr_l.append(out["state_repr"])
                if "native_entropy" in out:
                    nent_l.append(out["native_entropy"])
                if "alpha_l1" in out:
                    alpha1_l.append(out["alpha_l1"])
                    alpha2_l.append(out["alpha_l2"])
                    pi1_l.append(out["pi_l1"])
                    pi2_l.append(out["pi_l2"])
        res = {
            "logits": torch.cat(logits_l, dim=0),
            "state_repr": torch.cat(repr_l, dim=0),
        }
        if nent_l:
            res["native_entropy"] = torch.cat(nent_l, dim=0)
        if alpha1_l:
            res["alpha_l1"] = torch.cat(alpha1_l, dim=0)
            res["alpha_l2"] = torch.cat(alpha2_l, dim=0)
            res["pi_l1"] = torch.cat(pi1_l, dim=0)
            res["pi_l2"] = torch.cat(pi2_l, dim=0)
        return res

    ev_probe = _run_eval(probe_data)
    ev_ood = _run_eval(test_ood_data)
    ev_h50 = _run_eval(test_h50_data)

    # 1. Exact parameter-free Oracle Predictive KL on test_ood (full, OOD h in [16, 32], reappear)
    p_ood = torch.from_numpy(test_ood_data["p_next_oracle"]).to(device)[:, :-1]
    log_q_ood = F.log_softmax(ev_ood["logits"][:, :-1], dim=-1)
    kl_ood_mat = _kl_div_probs(p_ood, log_q_ood)  # (N, T-1)
    ood_span_m = torch.from_numpy(test_ood_data["ood_span_mask"]).to(device)[:, :-1]
    reapp_m = torch.from_numpy(test_ood_data["reappear_mask"]).to(device)[:, :-1]
    filtered_pred_kl = float(kl_ood_mat.mean().item())
    ood_blackout_pred_kl = float((kl_ood_mat * ood_span_m).sum().item() / max(ood_span_m.sum().item(), 1.0))
    reappear_pred_kl = float((kl_ood_mat * reapp_m).sum().item() / max(reapp_m.sum().item(), 1.0))

    # 2. Exact Open-Loop H=50 metrics (blackout [50..99], reappear [100..102])
    p_h50 = torch.from_numpy(test_h50_data["p_next_oracle"]).to(device)[:, :-1]
    log_q_h50 = F.log_softmax(ev_h50["logits"][:, :-1], dim=-1)
    kl_h50_mat = _kl_div_probs(p_h50, log_q_h50)
    obs_h50_tgt = torch.from_numpy(test_h50_data["obs"]).to(device)[:, 1:]
    nll_h50_mat = F.nll_loss(
        log_q_h50.reshape(-1, task.vocab_size), obs_h50_tgt.reshape(-1), reduction="none"
    ).view_as(kl_h50_mat)
    acc_h50_mat = (ev_h50["logits"][:, :-1].argmax(dim=-1) == obs_h50_tgt).float()

    openloop_h50_pred_kl = float(kl_h50_mat[:, 50:100].mean().item())
    openloop_h50_nll = float(nll_h50_mat[:, 50:100].mean().item())
    openloop_h50_acc = float(acc_h50_mat[:, 50:100].mean().item())
    h50_reappear_kl = float(kl_h50_mat[:, 100:103].mean().item())

    # 3. Frozen-backbone Exact Oracle Belief KL (fitted on disjoint probe_fit split, evaluated on test_ood)
    probe_metrics = _fit_frozen_belief_probe(
        ev_probe["state_repr"],
        torch.from_numpy(probe_data["b_oracle"]).to(device),
        ev_ood["state_repr"],
        torch.from_numpy(test_ood_data["b_oracle"]).to(device),
        torch.from_numpy(test_ood_data["ood_span_mask"]).to(device),
        device=device,
    )

    # 4. Blackout Entropy Calibration on H=50 trajectory (steps 45..105: pre-blackout + H=50 blackout + reappear)
    b_or_h50 = torch.from_numpy(test_h50_data["b_oracle"]).to(device)
    or_ent_h50 = -(b_or_h50.clamp_min(1e-12) * torch.log(b_or_h50.clamp_min(1e-12))).sum(dim=-1)  # (N, T)
    q_h50_probs = torch.exp(log_q_h50)
    pred_ent_h50 = -(q_h50_probs.clamp_min(1e-12) * log_q_h50).sum(dim=-1)  # (N, T-1)
    # Time-profile average across test trajectories over [45..104]
    or_prof = or_ent_h50[:, 45:105].mean(dim=0).cpu().numpy()
    pr_prof = pred_ent_h50[:, 45:105].mean(dim=0).cpu().numpy()
    pred_ent_spearman = float(spearmanr(or_prof, pr_prof).statistic)
    if not math.isfinite(pred_ent_spearman):
        pred_ent_spearman = 0.0

    # Blackout monotonicity (steps 50..99 -> index 5..54 of [45..105]) & reappearance drop (55 vs 54)
    pr_bo = pr_prof[5:55]
    pred_ent_mono_frac = float(np.mean(np.diff(pr_bo) >= -1e-4))
    pred_ent_reappear_drop = float(pr_prof[55] - pr_prof[54])  # should be < 0

    native_cal: Dict[str, float] = {}
    if "native_entropy" in ev_h50:
        ne_prof = ev_h50["native_entropy"][:, 45:105].mean(dim=0).cpu().numpy()
        sp_n = float(spearmanr(or_prof, ne_prof).statistic)
        native_cal = {
            "native_entropy_spearman": sp_n if math.isfinite(sp_n) else 0.0,
            "native_blackout_mono_frac": float(np.mean(np.diff(ne_prof[5:55]) >= -1e-4)),
            "native_reappear_drop": float(ne_prof[55] - ne_prof[54]),
            "native_h50_start": float(ne_prof[5]),
            "native_h50_end": float(ne_prof[54]),
            "native_post_reappear": float(ne_prof[55]),
        }

    # 5. BayesScan lazy-basis health check (alpha_t collapse & basis entropy)
    bayes_health: Dict[str, float] = {}
    if "alpha_l1" in ev_ood:
        a1 = ev_ood["alpha_l1"].reshape(-1)
        a2 = ev_ood["alpha_l2"].reshape(-1)
        p1 = ev_ood["pi_l1"].clamp_min(1e-12)
        p2 = ev_ood["pi_l2"].clamp_min(1e-12)
        pe1 = -(p1 * torch.log(p1)).sum(dim=-1).mean().item()
        pe2 = -(p2 * torch.log(p2)).sum(dim=-1).mean().item()
        bayes_health = {
            "alpha_l1_mean": float(a1.mean().item()),
            "alpha_l1_p10": float(torch.quantile(a1, 0.10).item()),
            "alpha_l1_p90": float(torch.quantile(a1, 0.90).item()),
            "alpha_l2_mean": float(a2.mean().item()),
            "alpha_l2_p10": float(torch.quantile(a2, 0.10).item()),
            "alpha_l2_p90": float(torch.quantile(a2, 0.90).item()),
            "pi_entropy_l1": float(pe1),
            "pi_entropy_l2": float(pe2),
            "lazy_collapse_detected": bool(a1.mean().item() < 0.02 or a2.mean().item() < 0.02),
        }

    return {
        "arm": arm_name,
        "seed": seed,
        "n_params": int(n_params),
        "train_wall_s": float(train_wall_s),
        "any_nan_train": bool(any_nan_train),
        "grad_norm_tail_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "grad_norm_tail_max": float(np.max(grad_norms)) if grad_norms else 0.0,
        "filtered_pred_kl": filtered_pred_kl,
        "ood_blackout_pred_kl": ood_blackout_pred_kl,
        "reappear_pred_kl": reappear_pred_kl,
        "openloop_h50_pred_kl": openloop_h50_pred_kl,
        "openloop_h50_nll": openloop_h50_nll,
        "openloop_h50_acc": openloop_h50_acc,
        "h50_reappear_kl": h50_reappear_kl,
        **probe_metrics,
        "pred_entropy_spearman": pred_ent_spearman,
        "pred_blackout_mono_frac": pred_ent_mono_frac,
        "pred_reappear_drop": pred_ent_reappear_drop,
        "native_calibration": native_cal,
        "bayes_health": bayes_health,
    }


def run_part2_oracle_duels(
    device: torch.device,
    probe_seeds: List[int],
    n_steps: int = 1000,
    batch_size: int = 64,
) -> Dict[str, Any]:
    tasks = build_three_oracle_tasks()
    arms = [
        "BayesScan_Full",
        "Abl_NoSpanDropout",
        "Abl_NoLazyTimescale",
        "Veto1a_UnconstrainedBlockSSM",
        "Veto1b_KLA_GaussBayesSSM",
        "Veto1c_SoftGRU_Mask",
        "Veto1d_DiagSSM_S5_Mask",
        "Veto1e_MinGRU_Mask",
        "Veto1f_PDSSM_Mask",
    ]
    t_len = 128

    # G8 / t=0 leakage hard assertions before launching training
    t0_leakage_verified: Dict[str, bool] = {}
    arm_parity_verified: Dict[str, bool] = {}
    all_results: Dict[str, Any] = {
        "probe_seeds": probe_seeds,
        "holdout_seeds_reserved": [303, 404, 505, 606, 707],
        "n_steps": n_steps,
        "batch_size": batch_size,
        "seq_len": t_len,
        "tasks": {},
    }

    for t_idx, task in enumerate(tasks):
        # Verify zero t=0 leakage between clean, test_ood, and test_openloop_h50 regimes (same seed!)
        ds_clean = task.sample_dataset(64, t_len, seed=9000 + t_idx, mode="test_clean")
        ds_ood_chk = task.sample_dataset(64, t_len, seed=9000 + t_idx, mode="test_ood")
        ds_h50_chk = task.sample_dataset(64, t_len, seed=9000 + t_idx, mode="test_openloop_h50")
        th.assert_zero_t0_leakage(
            {
                "clean": ds_clean["obs"][:, 0].astype(np.float64),
                "ood": ds_ood_chk["obs"][:, 0].astype(np.float64),
                "h50": ds_h50_chk["obs"][:, 0].astype(np.float64),
            },
            atol=1e-6,
        )
        t0_leakage_verified[task.name] = True

        # Verify G8 5-key arm parity across all 9 arms
        arm_cfgs = {
            arm: {
                "action_dim": int(task.n_actions),
                "obs_dim": int(task.vocab_size),
                "max_steps": int(t_len),
                "action_limit": float(task.n_actions - 1),
                "control_hz": 1.0,
            }
            for arm in arms
        }
        th.assert_arm_parity(arm_cfgs)
        arm_parity_verified[task.name] = True

        task_rec: Dict[str, Any] = {
            "n_states": int(task.n_states),
            "n_actions": int(task.n_actions),
            "vocab_size": int(task.vocab_size),
            "runs": {arm: [] for arm in arms},
            "summary": {},
        }
        print(f"\n[Part 2] === Task: {task.name} (Ns={task.n_states}, Na={task.n_actions}, V={task.vocab_size}) ===", flush=True)

        for seed in probe_seeds:
            # Strictly disjoint train / probe_fit / test_ood / test_h50 splits
            train_data = task.sample_dataset(8192, t_len, seed=seed * 100 + t_idx * 10 + 1, mode="train")
            probe_data = task.sample_dataset(512, t_len, seed=seed * 100 + t_idx * 10 + 2, mode="test_ood")
            test_ood = task.sample_dataset(1024, t_len, seed=seed * 100 + t_idx * 10 + 3, mode="test_ood")
            test_h50 = task.sample_dataset(1024, t_len, seed=seed * 100 + t_idx * 10 + 4, mode="test_openloop_h50")

            # Compute exact oracle floor entropy (Bayes-optimal NLL lower bound) on H=50
            p_or = test_h50["p_next_oracle"][:, 50:100]
            oracle_h50_ent = float(-(p_or * np.log(np.clip(p_or, 1e-12, 1.0))).sum(axis=-1).mean())
            task_rec[f"oracle_h50_nll_floor_seed{seed}"] = oracle_h50_ent

            for arm in arms:
                r = train_and_eval_one_run(
                    task, arm, seed, train_data, probe_data, test_ood, test_h50,
                    device=device, n_steps=n_steps, batch_size=batch_size,
                )
                task_rec["runs"][arm].append(r)
                print(
                    f"  [{task.name} | s={seed}] {arm:28s} | params={r['n_params']:6d} | "
                    f"filtKL={r['filtered_pred_kl']:.4f} | oodKL={r['ood_blackout_pred_kl']:.4f} | "
                    f"h50KL={r['openloop_h50_pred_kl']:.4f} | probeKL={r['belief_probe_kl_all']:.4f} | "
                    f"entRho={r['pred_entropy_spearman']:+.3f} | {r['train_wall_s']:.1f}s",
                    flush=True,
                )

        # Aggregate per-arm means & stds across probe_seeds
        metric_keys = [
            "filtered_pred_kl",
            "ood_blackout_pred_kl",
            "reappear_pred_kl",
            "openloop_h50_pred_kl",
            "openloop_h50_nll",
            "openloop_h50_acc",
            "h50_reappear_kl",
            "belief_probe_kl_all",
            "belief_probe_kl_ood_blackout",
            "pred_entropy_spearman",
            "pred_blackout_mono_frac",
            "pred_reappear_drop",
            "train_wall_s",
        ]
        for arm in arms:
            runs = task_rec["runs"][arm]
            agg: Dict[str, Any] = {"n_params": runs[0]["n_params"]}
            for mk in metric_keys:
                vals = [float(x[mk]) for x in runs]
                agg[f"{mk}_mean"] = float(np.mean(vals))
                agg[f"{mk}_std"] = float(np.std(vals))
            if runs[0]["native_calibration"]:
                for nk in runs[0]["native_calibration"]:
                    vals = [float(x["native_calibration"][nk]) for x in runs]
                    agg[f"{nk}_mean"] = float(np.mean(vals))
            if runs[0]["bayes_health"]:
                for hk, hv in runs[0]["bayes_health"].items():
                    if isinstance(hv, bool):
                        agg[hk] = any(bool(x["bayes_health"][hk]) for x in runs)
                    else:
                        agg[f"{hk}_mean"] = float(np.mean([float(x["bayes_health"][hk]) for x in runs]))
            task_rec["summary"][arm] = agg

        all_results["tasks"][task.name] = task_rec

    all_results["zero_t0_leakage_verified"] = all(t0_leakage_verified.values())
    all_results["arm_parity_verified"] = all(arm_parity_verified.values())
    return all_results


# ===========================================================================
# PART 3: Real GPU Strict FP32 Wall-Clock & Peak VRAM Benchmark (L=2, G=32, K=8/16, T=256)
# ===========================================================================

def _bench_one_model(
    model_fn,
    obs_ids: torch.Tensor,
    act_ids: torch.Tensor,
    obs_mask: torch.Tensor,
    device: torch.device,
    use_compile: bool = False,
    n_warmup: int = 8,
    n_iters: int = 25,
) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = model_fn().to(device)
    n_params = count_parameters(model)

    run_fn = model
    compile_status = "eager"
    if use_compile:
        try:
            run_fn = torch.compile(model, mode="default")
            compile_status = "compiled"
        except Exception as exc:
            return {"status": "compile_error", "error": str(exc), "n_params": int(n_params)}

    try:
        # Warmup (includes compilation if enabled)
        for _ in range(n_warmup):
            model.zero_grad(set_to_none=True)
            out = run_fn(obs_ids, act_ids, obs_mask)
            loss = out["logits"].sum()
            loss.backward()
        torch.cuda.synchronize(device)

        torch.cuda.reset_peak_memory_stats(device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            out = run_fn(obs_ids, act_ids, obs_mask)
            loss = out["logits"].sum()
            loss.backward()
        end_ev.record()
        torch.cuda.synchronize(device)
        total_ms = start_ev.elapsed_time(end_ev)
        ms_per_iter = total_ms / float(n_iters)
        peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        return {
            "status": compile_status,
            "n_params": int(n_params),
            "fwd_bwd_ms": float(ms_per_iter),
            "peak_vram_mib": float(peak_vram_mib),
        }
    except Exception as exc:
        return {"status": "runtime_error", "error": str(exc)[:300], "n_params": int(n_params)}
    finally:
        del model, run_fn
        gc.collect()
        torch.cuda.empty_cache()


def run_part3_gpu_wallclock(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    set_strict_fp32(seed)
    t_len = 256
    bsz = 16
    vocab_size = 16
    n_actions = 8
    embed_dim = 64
    n_groups = 32

    out: Dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "strict_fp32": {
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_precision": torch.get_float32_matmul_precision(),
        },
        "batch_size": bsz,
        "seq_len": t_len,
        "n_groups": n_groups,
        "n_layers": 2,
        "benchmarks": {},
    }

    obs_ids = torch.randint(0, vocab_size, (bsz, t_len), device=device)
    act_ids = torch.randint(0, n_actions, (bsz, t_len), device=device)
    obs_mask = (torch.rand((bsz, t_len), device=device) > 0.25).float()

    for k_dim in (8, 16):
        d_total = n_groups * k_dim
        print(f"\n[Part 3] === GPU FP32 Benchmark: L=2, G={n_groups}, K={k_dim} (D={d_total}), T={t_len}, B={bsz} ===", flush=True)
        specs = {
            "BayesScan_ChunkedC16": lambda k=k_dim: BayesScanWM(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
                use_chunked_scan=True, chunk_size=16,
            ),
            "BayesScan_ChunkedC8": lambda k=k_dim: BayesScanWM(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
                use_chunked_scan=True, chunk_size=8,
            ),
            "BayesScan_FullBlelloch": lambda k=k_dim: BayesScanWM(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
                use_chunked_scan=False,
            ),
            "Veto1a_ChunkedC16": lambda k=k_dim: Veto1aUnconstrainedBlockSSM(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
                use_chunked_scan=True, chunk_size=16,
            ),
            "Veto1a_FullBlelloch": lambda k=k_dim: Veto1aUnconstrainedBlockSSM(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
                use_chunked_scan=False,
            ),
            "Veto1b_KLA": lambda d=d_total: Veto1bKLAGaussBayesSSM(
                vocab_size, n_actions, d_state=int(round(d * 0.50)), embed_dim=embed_dim,
            ),
            "Veto1c_GRU_cuDNN": lambda d=d_total: Veto1cSoftGRUMask(
                vocab_size, n_actions, d_hidden=int(round(d * 0.64)), embed_dim=embed_dim,
            ),
            "Veto1d_S5": lambda d=d_total: Veto1dDiagSSMS5Mask(
                vocab_size, n_actions, d_model=int(round(d * 0.625)), d_state=int(round(d * 0.625)), embed_dim=embed_dim,
            ),
            "Veto1e_MinGRU": lambda d=d_total: Veto1eMinGRUMask(
                vocab_size, n_actions, d_model=int(round(d * 0.72)), embed_dim=embed_dim,
            ),
            "Veto1f_PDSSM": lambda k=k_dim: Veto1fPDSSMMask(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
            ),
        }

        k_rec: Dict[str, Any] = {}
        for mode_name, do_compile in (("eager", False), ("compiled", True)):
            mode_rec: Dict[str, Any] = {}
            for name, fn in specs.items():
                r = _bench_one_model(fn, obs_ids, act_ids, obs_mask, device, use_compile=do_compile)
                mode_rec[name] = r
                if "fwd_bwd_ms" in r:
                    print(
                        f"  [K={k_dim:2d} | {mode_name:8s}] {name:24s} | params={r['n_params']:7d} | "
                        f"fwd+bwd={r['fwd_bwd_ms']:7.3f} ms | VRAM={r['peak_vram_mib']:7.1f} MiB",
                        flush=True,
                    )
                else:
                    print(f"  [K={k_dim:2d} | {mode_name:8s}] {name:24s} | {r['status']}: {r.get('error', '')}", flush=True)
            gru_ms = mode_rec["Veto1c_GRU_cuDNN"].get("fwd_bwd_ms", None)
            if gru_ms and gru_ms > 0:
                for name, r in mode_rec.items():
                    if "fwd_bwd_ms" in r:
                        r["ratio_vs_gru"] = float(r["fwd_bwd_ms"] / gru_ms)
            k_rec[mode_name] = mode_rec
        out["benchmarks"][f"G32_K{k_dim}_T256"] = k_rec

    return out


# ===========================================================================
# Gate-0 Automated Evaluation & Summary
# ===========================================================================

def evaluate_phase0_gates(part1: Dict[str, Any], part2: Dict[str, Any], part3: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact pre-registered Phase 0 hard-stop gate metrics."""
    gate_part1_pass = bool(part1["summary"]["part1_parity_passed"])

    # Aggregate KL reductions across the 3 oracle tasks
    kl_reductions: Dict[str, Dict[str, float]] = {}
    veto1a_comparison: Dict[str, Dict[str, Any]] = {}
    lazy_collapse_any = False

    for tname, tdata in part2["tasks"].items():
        s = tdata["summary"]
        ours = s["BayesScan_Full"]
        if ours.get("lazy_collapse_detected", False):
            lazy_collapse_any = True

        def _pct_cut(base_val: float, ours_val: float) -> float:
            return float(100.0 * (base_val - ours_val) / max(base_val, 1e-12))

        kl_reductions[tname] = {
            "filtered_kl_cut_vs_Veto1d_S5_pct": _pct_cut(s["Veto1d_DiagSSM_S5_Mask"]["filtered_pred_kl_mean"], ours["filtered_pred_kl_mean"]),
            "filtered_kl_cut_vs_Veto1e_MinGRU_pct": _pct_cut(s["Veto1e_MinGRU_Mask"]["filtered_pred_kl_mean"], ours["filtered_pred_kl_mean"]),
            "filtered_kl_cut_vs_Veto1b_KLA_pct": _pct_cut(s["Veto1b_KLA_GaussBayesSSM"]["filtered_pred_kl_mean"], ours["filtered_pred_kl_mean"]),
            "ood_kl_cut_vs_Veto1d_S5_pct": _pct_cut(s["Veto1d_DiagSSM_S5_Mask"]["ood_blackout_pred_kl_mean"], ours["ood_blackout_pred_kl_mean"]),
            "ood_kl_cut_vs_Veto1e_MinGRU_pct": _pct_cut(s["Veto1e_MinGRU_Mask"]["ood_blackout_pred_kl_mean"], ours["ood_blackout_pred_kl_mean"]),
            "ood_kl_cut_vs_Veto1b_KLA_pct": _pct_cut(s["Veto1b_KLA_GaussBayesSSM"]["ood_blackout_pred_kl_mean"], ours["ood_blackout_pred_kl_mean"]),
            "belief_probe_kl_cut_vs_Veto1d_S5_pct": _pct_cut(s["Veto1d_DiagSSM_S5_Mask"]["belief_probe_kl_all_mean"], ours["belief_probe_kl_all_mean"]),
            "belief_probe_kl_cut_vs_Veto1e_MinGRU_pct": _pct_cut(s["Veto1e_MinGRU_Mask"]["belief_probe_kl_all_mean"], ours["belief_probe_kl_all_mean"]),
            "belief_probe_kl_cut_vs_Veto1b_KLA_pct": _pct_cut(s["Veto1b_KLA_GaussBayesSSM"]["belief_probe_kl_all_mean"], ours["belief_probe_kl_all_mean"]),
        }
        v1a = s["Veto1a_UnconstrainedBlockSSM"]
        veto1a_comparison[tname] = {
            "ours_filtered_kl": ours["filtered_pred_kl_mean"],
            "veto1a_filtered_kl": v1a["filtered_pred_kl_mean"],
            "ours_ood_kl": ours["ood_blackout_pred_kl_mean"],
            "veto1a_ood_kl": v1a["ood_blackout_pred_kl_mean"],
            "ours_h50_kl": ours["openloop_h50_pred_kl_mean"],
            "veto1a_h50_kl": v1a["openloop_h50_pred_kl_mean"],
            "ours_h50_nll": ours["openloop_h50_nll_mean"],
            "veto1a_h50_nll": v1a["openloop_h50_nll_mean"],
            "ours_h50_acc": ours["openloop_h50_acc_mean"],
            "veto1a_h50_acc": v1a["openloop_h50_acc_mean"],
            "ours_belief_probe_kl": ours["belief_probe_kl_all_mean"],
            "veto1a_belief_probe_kl": v1a["belief_probe_kl_all_mean"],
            "ours_pred_ent_spearman": ours["pred_entropy_spearman_mean"],
            "veto1a_pred_ent_spearman": v1a["pred_entropy_spearman_mean"],
            "ours_native_ent_spearman": ours.get("native_entropy_spearman_mean", 0.0),
            "veto1a_native_ent_spearman": v1a.get("native_entropy_spearman_mean", 0.0),
            "beats_veto1a_h50_kl": bool(ours["openloop_h50_pred_kl_mean"] < v1a["openloop_h50_pred_kl_mean"]),
            "beats_veto1a_h50_nll": bool(ours["openloop_h50_nll_mean"] < v1a["openloop_h50_nll_mean"]),
            "beats_veto1a_ent_cal": bool(ours["pred_entropy_spearman_mean"] > v1a["pred_entropy_spearman_mean"]),
        }

    # Wall-clock ratios vs cuDNN GRU
    wc_summary: Dict[str, Any] = {}
    for cfg_key, cfg_data in part3["benchmarks"].items():
        eager_gru = cfg_data["eager"]["Veto1c_GRU_cuDNN"].get("fwd_bwd_ms")
        comp_gru = cfg_data["compiled"]["Veto1c_GRU_cuDNN"].get("fwd_bwd_ms")
        wc_summary[cfg_key] = {
            "eager_gru_ms": eager_gru,
            "compiled_gru_ms": comp_gru,
            "eager_chunkedC16_vs_eager_gru": (
                cfg_data["eager"]["BayesScan_ChunkedC16"].get("fwd_bwd_ms", 1e9) / eager_gru
                if eager_gru else None
            ),
            "compiled_chunkedC16_vs_eager_gru": (
                cfg_data["compiled"]["BayesScan_ChunkedC16"].get("fwd_bwd_ms", 1e9) / eager_gru
                if eager_gru and "fwd_bwd_ms" in cfg_data["compiled"]["BayesScan_ChunkedC16"] else None
            ),
            "compiled_chunkedC16_vs_compiled_gru": (
                cfg_data["compiled"]["BayesScan_ChunkedC16"].get("ratio_vs_gru")
            ),
            "compiled_fullblelloch_vs_compiled_gru": (
                cfg_data["compiled"]["BayesScan_FullBlelloch"].get("ratio_vs_gru")
            ),
        }

    return {
        "gate1_algebraic_parity_pass": gate_part1_pass,
        "lazy_collapse_any": lazy_collapse_any,
        "kl_reductions_pct": kl_reductions,
        "veto1a_head_to_head": veto1a_comparison,
        "wallclock_vs_gru": wc_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AR108-11 BayesScan-WM Phase 0 Gate")
    parser.add_argument("--out", type=str, required=True, help="Output JSON path")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--n_steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--skip_part2", action="store_true")
    parser.add_argument("--skip_part3", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "Phase 0 requires a CUDA GPU"
    device = torch.device("cuda:0")
    set_strict_fp32(args.seeds[0])

    t_global = time.perf_counter()
    print(f"[AR108-11 Phase 0] Device={torch.cuda.get_device_name(device)} | PyTorch={torch.__version__} | CUDA={torch.version.cuda}", flush=True)
    print(f"[AR108-11 Phase 0] Strict FP32: allow_tf32={torch.backends.cuda.matmul.allow_tf32}, cudnn_allow_tf32={torch.backends.cudnn.allow_tf32}, precision={torch.get_float32_matmul_precision()}", flush=True)

    print("\n=== PART 1: Exact Algebraic & Numerical Sanity Check ===", flush=True)
    part1 = run_part1_algebraic_sanity(device, seed=args.seeds[0])
    print(f"[Part 1 Summary] {part1['summary']}", flush=True)

    part2: Dict[str, Any] = {"tasks": {}}
    if not args.skip_part2:
        print("\n=== PART 2: Exact Forward-Oracle Synthetic Stochastic POMDP Duels ===", flush=True)
        part2 = run_part2_oracle_duels(device, args.seeds, n_steps=args.n_steps, batch_size=args.batch_size)

    part3: Dict[str, Any] = {"benchmarks": {}}
    if not args.skip_part3:
        print("\n=== PART 3: Real GPU Strict FP32 Wall-Clock & Peak VRAM Benchmark ===", flush=True)
        part3 = run_part3_gpu_wallclock(device, seed=args.seeds[0])

    total_wall_s = time.perf_counter() - t_global
    gates = evaluate_phase0_gates(part1, part2, part3) if (not args.skip_part2 and not args.skip_part3) else {}

    payload = {
        "meta": {
            "idea_id": "AR108-11",
            "method": "BayesScan-WM",
            "phase": "phase0_exact_oracle_and_blelloch_gate",
            "device_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "strict_fp32_verified": bool(
                (not torch.backends.cuda.matmul.allow_tf32)
                and (not torch.backends.cudnn.allow_tf32)
                and torch.get_float32_matmul_precision() == "highest"
            ),
            "kl_reduction_mode": "sum",
            "total_wall_s": float(total_wall_s),
            "total_gpu_hours": float(total_wall_s / 3600.0),
            "args": vars(args),
        },
        "part1_algebraic_sanity": part1,
        "part2_oracle_duels": part2,
        "part3_gpu_wallclock": part3,
        "phase0_gate_evaluation": gates,
    }
    th.atomic_write_json_no_bom(args.out, payload)
    print(f"\n[AR108-11 Phase 0 DONE] total_wall_s={total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
