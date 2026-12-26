"""Phase 0 v2 (External Review #82 P0-1..P0-6 Patched):
Exact-Oracle POMDP Microscope + RegC4 Adjoint Stability + Free-Bits Calibration + Strict FP32 Wall-Clock Gate.

Strict torch.float32 (allow_tf32=False, cudnn.allow_tf32=False, set_float32_matmul_precision("highest")).
All P0-1..P0-6 requirements verified on a single physical GPU:
  Part 1:
    - P0-1 RegC4 slow-head 4-segment switch stress test (unpatched collapse vs P0-1 patched 0 NaN/Inf)
    - P0-1 ProjectiveBayesScanFn custom reverse adjoint vector scan forward+backward parity vs FP32/FP64
    - P0-1 Missing-observation exact Chapman-Kolmogorov reduction b_{t+1} = T_t b_t
    - P0-2 Sinkhorn near-permutation spectral check (|lambda_2| >= 0.90)
    - P0-3 Self-supervised noisy HMM free_bits unit test (free_bits=0.0 vs 0.5 vs 1.0)
  Part 2:
    - 3 Exact Forward-Oracle POMDPs (StochasticMergingHMM, BimodalContiguousOcclusionHMM, S3NonAbelianSwitchingHMM)
    - P0-4 Symmetric contiguous-span blackout augmentation across ALL arms (BayesScan + Veto1a..1h incl. GatedDeltaNet)
    - P0-2 Proper scoring rules (Exact Oracle KL, NLL, Brier, 10-bin ECE, Acc)
    - P0-5 Explicit L=1 (K=8, K=16) vs L=2 (K=8) mean-field Jensen gap on coupled bimodal (X_t, Y_t)
  Part 3:
    - P0-1 & P0-4 Real GPU strict FP32 wall-clock & peak VRAM (L=2, G=32, K=8 primary + K=16, T=256, eager vs compile)
    - Transparent 1x and 2x (double-scan) BayesScan cost vs BOTH DreamerV3_Serial_GRUCell and Veto1c_cuDNN_nnGRU
    - Direct peak VRAM comparison: P0-1 custom adjoint vs old autograd Blelloch (verifying 3-5x VRAM reduction)
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    DEFAULT_ETA_MIN,
    DEFAULT_L_MAX,
    POPGYM_MAZE_BLACKLIST,
    BayesScanLayer,
    BayesScanWM,
    DreamerV3SerialGRUCellRSSM,
    Veto1aUnconstrainedBlockSSM,
    Veto1bKLAGaussBayesSSM,
    Veto1cSoftGRUMask,
    Veto1dDiagSSMS5Mask,
    Veto1eMinGRUMask,
    Veto1fPDSSMMask,
    Veto1hGatedDeltaNetMask,
    apply_transition_floor,
    assert_not_maze_task,
    blelloch_projective_scan,
    build_phase0_model,
    chunked_blelloch_projective_scan,
    count_parameters,
    parallel_diagonal_kalman_scan,
    projective_bayes_scan,
    sequential_bayes_filter,
    sequential_diagonal_kalman_filter,
    sinkhorn_doubly_stochastic,
)


def set_strict_fp32(seed: int) -> None:
    th.enforce_strict_fp32(seed=seed, deterministic=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# ===========================================================================
# Proper Scoring Rules (P0-2: Oracle KL, NLL, Brier, 10-bin ECE, TV)
# ===========================================================================

def compute_proper_scoring_rules(
    logits: torch.Tensor,      # (..., V)
    targets: torch.Tensor,     # (...) int64
    p_oracle: torch.Tensor,    # (..., V) float32
    mask: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Compute exact Oracle KL, NLL, Brier score, 10-bin ECE, TV distance, and top-1 Acc."""
    v_dim = logits.shape[-1]
    log_q = F.log_softmax(logits, dim=-1)
    q = torch.exp(log_q)
    p_safe = p_oracle.clamp_min(1e-12)
    kl = (p_oracle * (torch.log(p_safe) - log_q)).sum(dim=-1)
    tv = 0.5 * (p_oracle - q).abs().sum(dim=-1)
    nll = F.nll_loss(log_q.reshape(-1, v_dim), targets.reshape(-1), reduction="none").view_as(targets).float()
    y_oh = F.one_hot(targets, num_classes=v_dim).float()
    brier = ((q - y_oh) ** 2).sum(dim=-1)
    conf, pred = q.max(dim=-1)
    correct = (pred == targets).float()

    if mask is not None:
        m = mask.bool()
        if m.sum().item() == 0:
            return {"kl": 0.0, "tv": 0.0, "nll": 0.0, "brier": 0.0, "ece": 0.0, "acc": 0.0}
        kl_v, tv_v, nll_v, br_v = kl[m], tv[m], nll[m], brier[m]
        conf_v, corr_v = conf[m], correct[m]
    else:
        kl_v, tv_v, nll_v, br_v = kl.reshape(-1), tv.reshape(-1), nll.reshape(-1), brier.reshape(-1)
        conf_v, corr_v = conf.reshape(-1), correct.reshape(-1)

    # 10-bin Expected Calibration Error (ECE)
    ece = 0.0
    n_tot = float(conf_v.numel())
    edges = torch.linspace(0.0, 1.0, 11, device=conf_v.device)
    for bi in range(10):
        lo, hi = edges[bi], edges[bi + 1]
        in_bin = (conf_v >= lo) & (conf_v <= hi if bi == 9 else conf_v < hi)
        cnt = in_bin.sum().item()
        if cnt > 0:
            ece += (cnt / n_tot) * abs(corr_v[in_bin].mean().item() - conf_v[in_bin].mean().item())

    return {
        "kl": float(kl_v.mean().item()),
        "tv": float(tv_v.mean().item()),
        "nll": float(nll_v.mean().item()),
        "brier": float(br_v.mean().item()),
        "ece": float(ece),
        "acc": float(corr_v.mean().item()),
    }


def _kl_div_probs(p_true: torch.Tensor, log_q_pred: torch.Tensor) -> torch.Tensor:
    return (p_true * (torch.log(p_true.clamp_min(1e-12)) - log_q_pred)).sum(dim=-1)


def _balanced_dual_belief_kl(
    b_filt: torch.Tensor,
    b_open: torch.Tensor,
    span_mask: torch.Tensor,
    free_bits: float = 0.5,
) -> torch.Tensor:
    """P0-3: DreamerV3 balanced dual belief-consistency KL with per-head free_bits floor."""
    bf = b_filt.clamp_min(1e-7)
    bo = b_open.clamp_min(1e-7)
    kl_dyn = (bf.detach() * (torch.log(bf.detach()) - torch.log(bo))).sum(dim=-1)  # (B, T, G)
    kl_rep = (bf * (torch.log(bf) - torch.log(bo.detach()))).sum(dim=-1)
    if free_bits > 0.0:
        kl_dyn = torch.clamp_min(kl_dyn, free_bits)
        kl_rep = torch.clamp_min(kl_rep, free_bits)
    dual = 0.8 * kl_dyn + 0.2 * kl_rep
    w = span_mask.unsqueeze(-1)
    return (dual * w).sum() / w.sum().clamp_min(1.0) / float(b_filt.shape[2])


# ===========================================================================
# PART 1: P0-1 RegC4 Stress Test + Custom Adjoint Parity + P0-2 Sinkhorn Check
# ===========================================================================

def run_part1_p01_p02_checks(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    set_strict_fp32(seed)
    res: Dict[str, Any] = {"device": str(device), "regc4_stress": {}, "general_parity": {}, "sinkhorn_spectral": {}}

    # ------------------------------------------------------------------
    # 1a. P0-1 RegC4 Slow-Head 4-Segment Switch Stress Test (Unpatched vs Patched)
    # ------------------------------------------------------------------
    for k_dim in (8, 16):
        bsz, t_len, n_g = 2, 256, 32
        gen = torch.Generator(device=device).manual_seed(seed + k_dim * 31)
        # Slow-head transition: alpha = 0.01 (99% identity, 1% sparse permutation)
        eye = torch.eye(k_dim, device=device, dtype=torch.float32)
        perm = torch.roll(eye, shifts=1, dims=0)
        t_raw = (0.99 * eye + 0.01 * perm).view(1, 1, 1, k_dim, k_dim).expand(bsz, t_len, n_g, k_dim, k_dim).clone()

        # 4 contiguous 64-step segments favoring disjoint states k=0, 1, 2, 3
        b0 = torch.full((bsz, n_g, k_dim), 1.0 / k_dim, device=device, dtype=torch.float32)
        target_w = torch.randn((bsz, t_len, n_g, k_dim), generator=gen, device=device)

        def _run_regc4(eta_min: float, l_max: float, mode: str) -> Dict[str, Any]:
            t_eff = apply_transition_floor(t_raw, eta_min=eta_min).detach().clone().requires_grad_(True)
            l_seg = torch.full((bsz, t_len, n_g, k_dim), -l_max, device=device, dtype=torch.float32)
            for q in range(4):
                l_seg[:, q * 64 : (q + 1) * 64, :, q] = 0.0
            l_in = l_seg.detach().clone().requires_grad_(True)
            m_ops = torch.exp(l_in).unsqueeze(-1) * t_eff
            if mode == "old_autograd_blelloch":
                b_out, lz_out = blelloch_projective_scan(m_ops, b0, norm_mode="l1")
            elif mode == "p01_custom_adjoint":
                b_out, lz_out = projective_bayes_scan(m_ops, b0, chunk_size=16, use_chunked=True)
            else:
                b_out, lz_out = sequential_bayes_filter(m_ops, b0, norm_mode="l1")
            loss = (b_out * target_w).sum() + 0.01 * lz_out[:, -1].sum()
            loss.backward()

            # FP64 exact sequential reference for the SAME (t_eff, l_seg)
            with torch.no_grad():
                m64 = torch.exp(l_seg.double()).unsqueeze(-1) * apply_transition_floor(t_raw.double(), eta_min=eta_min)
                b64, _ = sequential_bayes_filter(m64, b0.double(), norm_mode="l1", eps=1e-300)

            gt = t_eff.grad.detach()
            gl = l_in.grad.detach()
            any_nf = any(not torch.isfinite(x).all().item() for x in (b_out, lz_out, gt, gl))
            b_err = float((b_out.detach().double() - b64).abs().max().item()) if torch.isfinite(b_out).all() else float("inf")
            gt_max = float(gt.abs().max().item()) if torch.isfinite(gt).all() else float("inf")
            gl_max = float(gl.abs().max().item()) if torch.isfinite(gl).all() else float("inf")
            return {
                "eta_min": eta_min,
                "l_max": l_max,
                "any_nan_or_inf": bool(any_nf),
                "belief_max_err_vs_fp64": b_err,
                "grad_T_max_abs": gt_max,
                "grad_l_max_abs": gl_max,
                "_b_out": b_out.detach(),
                "_gt": gt,
                "_gl": gl,
            }

        unpatched_l8 = _run_regc4(eta_min=0.0, l_max=8.0, mode="old_autograd_blelloch")
        unpatched_l20 = _run_regc4(eta_min=0.0, l_max=20.0, mode="old_autograd_blelloch")
        patched_p01 = _run_regc4(eta_min=DEFAULT_ETA_MIN, l_max=DEFAULT_L_MAX, mode="p01_custom_adjoint")
        ref_seq_p01 = _run_regc4(eta_min=DEFAULT_ETA_MIN, l_max=DEFAULT_L_MAX, mode="seq_ref")

        def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
            return float((a - b).norm().item() / max(b.norm().item(), 1e-12))

        res["regc4_stress"][f"G32_K{k_dim}_T256"] = {
            "unpatched_eta0_l8": {k: v for k, v in unpatched_l8.items() if not k.startswith("_")},
            "unpatched_eta0_l20": {k: v for k, v in unpatched_l20.items() if not k.startswith("_")},
            "patched_p01_eta1e3_l6": {
                **{k: v for k, v in patched_p01.items() if not k.startswith("_")},
                "grad_T_rel_err_vs_seq": _rel(patched_p01["_gt"], ref_seq_p01["_gt"]),
                "grad_l_rel_err_vs_seq": _rel(patched_p01["_gl"], ref_seq_p01["_gl"]),
            },
        }

    # ------------------------------------------------------------------
    # 1b. General FP32 Parity (Custom Adjoint vs Sequential FP32/FP64) + Chapman-Kolmogorov
    # ------------------------------------------------------------------
    for k_dim in (8, 16):
        bsz, t_len, n_g = 4, 256, 32
        gen = torch.Generator(device=device).manual_seed(seed + k_dim * 73)
        raw_sink = torch.randn((n_g, 2, k_dim, k_dim), generator=gen, device=device)
        b_sink = sinkhorn_doubly_stochastic(raw_sink, n_iters=10, temp=0.12)
        b_mix = F.softmax(torch.randn((n_g, 3, k_dim, k_dim), generator=gen, device=device) / 0.4, dim=-2)
        bases = torch.cat((b_sink, b_mix), dim=1)
        pi = F.softmax(torch.randn((bsz, t_len, n_g, 5), generator=gen, device=device), dim=-1)
        alpha = torch.sigmoid(torch.randn((bsz, t_len, n_g), generator=gen, device=device))
        eye = torch.eye(k_dim, device=device).view(1, 1, 1, k_dim, k_dim)
        t_base = apply_transition_floor(
            (1.0 - alpha[..., None, None]) * eye + alpha[..., None, None] * torch.einsum("btgr,grij->btgij", pi, bases),
            eta_min=DEFAULT_ETA_MIN,
        )
        raw_l = torch.randn((bsz, t_len, n_g, k_dim), generator=gen, device=device) * 4.0
        l_base = (raw_l - raw_l.amax(dim=-1, keepdim=True)).clamp(-DEFAULT_L_MAX, 0.0)
        l_base[:, 40:80] = 0.0
        l_base[:, 150:190] = 0.0
        b0 = F.softmax(torch.randn((bsz, n_g, k_dim), generator=gen, device=device), dim=-1)
        tw = torch.randn((bsz, t_len, n_g, k_dim), generator=gen, device=device)

        def _eval_pair(fn):
            ti = t_base.detach().clone().requires_grad_(True)
            li = l_base.detach().clone().requires_grad_(True)
            b0i = b0.detach().clone().requires_grad_(True)
            bo, lzo = fn(torch.exp(li).unsqueeze(-1) * ti, b0i)
            loss = (bo * tw).sum() + 0.05 * lzo[:, -1].sum()
            loss.backward()
            return bo.detach(), lzo.detach(), ti.grad.detach(), li.grad.detach(), b0i.grad.detach()

        b_seq, lz_seq, gt_seq, gl_seq, gb0_seq = _eval_pair(lambda m, b: sequential_bayes_filter(m, b, norm_mode="l1"))
        b_adj, lz_adj, gt_adj, gl_adj, gb0_adj = _eval_pair(lambda m, b: projective_bayes_scan(m, b, chunk_size=16, use_chunked=True))

        with torch.no_grad():
            b_open, lz_open = projective_bayes_scan(t_base, b0, chunk_size=16, use_chunked=True)
            ck_prev = torch.cat((b0.unsqueeze(1), b_open[:, :-1]), dim=1)
            ck_err = float((b_open - torch.matmul(t_base, ck_prev.unsqueeze(-1)).squeeze(-1)).abs().max().item())

        def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
            return float((a - b).norm().item() / max(b.norm().item(), 1e-12))

        res["general_parity"][f"G32_K{k_dim}_T256"] = {
            "belief_max_abs_err": float((b_adj - b_seq).abs().max().item()),
            "logz_max_abs_err": float((lz_adj - lz_seq).abs().max().item()),
            "grad_T_rel_l2_err": _rel(gt_adj, gt_seq),
            "grad_l_rel_l2_err": _rel(gl_adj, gl_seq),
            "grad_b0_rel_l2_err": _rel(gb0_adj, gb0_seq),
            "missing_obs_ck_max_err": ck_err,
            "missing_obs_logz_max_abs": float(lz_open.abs().max().item()),
            "any_nan_or_inf": bool(any(not torch.isfinite(x).all().item() for x in (b_adj, lz_adj, gt_adj, gl_adj, gb0_adj))),
        }

    # ------------------------------------------------------------------
    # 1c. P0-2 Sinkhorn Near-Permutation Spectral Verification (|lambda_2| >= 0.90)
    # ------------------------------------------------------------------
    for k_dim in (8, 16):
        layer = BayesScanLayer(ctrl_dim=64, obs_dim=64, n_groups=32, n_states=k_dim, n_bases_total=6, sinkhorn_temp=0.12).to(device)
        with torch.no_grad():
            _, b_sink = layer.get_bases()  # (G, n_sink, K, K)
            b_np = b_sink.cpu().numpy()
            lam2_list = []
            for g in range(b_np.shape[0]):
                for r in range(b_np.shape[1]):
                    eigs = np.sort(np.abs(np.linalg.eigvals(b_np[g, r])))[::-1]
                    lam2_list.append(float(eigs[1]))
            a_init = torch.sigmoid(layer.alpha_bias).cpu().numpy()
        res["sinkhorn_spectral"][f"K{k_dim}"] = {
            "sinkhorn_temp": 0.12,
            "lambda2_min": float(np.min(lam2_list)),
            "lambda2_mean": float(np.mean(lam2_list)),
            "frac_lambda2_ge_090": float(np.mean([x >= 0.90 for x in lam2_list])),
            "alpha_init_min": float(np.min(a_init)),
            "alpha_init_max": float(np.max(a_init)),
            "frac_heads_alpha_gt_050": float(np.mean(a_init > 0.50)),
            "frac_heads_alpha_lt_005": float(np.mean(a_init < 0.05)),
        }

    # Parallel KLA parity
    gen_k = torch.Generator(device=device).manual_seed(seed + 777)
    bsz, t_len, d_dim = 4, 256, 128
    f_t = torch.tanh(torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device))
    u_t = torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device) * 0.2
    q_t = F.softplus(torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device)) + 1e-3
    y_t = torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device)
    m_k = (torch.rand((bsz, t_len, 1), generator=gen_k, device=device) > 0.3).float()
    m_k[:, 60:100] = 0.0
    obs_prec = (F.softplus(torch.randn((bsz, t_len, d_dim), generator=gen_k, device=device)) + 1e-3) * m_k
    mu0, p0 = torch.zeros((bsz, d_dim), device=device), torch.ones((bsz, d_dim), device=device)
    mu_p, v_p = parallel_diagonal_kalman_scan(f_t, u_t, q_t, y_t, obs_prec, mu0, p0)
    mu_s, v_s = sequential_diagonal_kalman_filter(f_t, u_t, q_t, y_t, obs_prec, mu0, p0)
    res["kla_parallel_vs_sequential"] = {
        "mean_max_abs_err": float((mu_p - mu_s).abs().max().item()),
        "var_max_abs_err": float((v_p - v_s).abs().max().item()),
    }

    regc4_ok = all(
        (not v["patched_p01_eta1e3_l6"]["any_nan_or_inf"])
        and (v["patched_p01_eta1e3_l6"]["belief_max_err_vs_fp64"] < 1e-5)
        and (v["patched_p01_eta1e3_l6"]["grad_l_rel_err_vs_seq"] < 1e-3)
        for v in res["regc4_stress"].values()
    )
    gen_ok = all(
        (not v["any_nan_or_inf"])
        and (v["belief_max_abs_err"] < 1e-5)
        and (v["grad_l_rel_l2_err"] < 1e-4)
        and (v["missing_obs_ck_max_err"] < 1e-5)
        for v in res["general_parity"].values()
    )
    sink_ok = all(v["lambda2_min"] >= 0.90 for v in res["sinkhorn_spectral"].values())
    res["summary"] = {
        "p01_regc4_stress_passed": bool(regc4_ok),
        "p01_general_adjoint_parity_passed": bool(gen_ok),
        "p02_sinkhorn_lambda2_ge_090_passed": bool(sink_ok),
        "p06_maze_blacklist_active": sorted(POPGYM_MAZE_BLACKLIST),
    }
    return res


# ===========================================================================
# PART 2: Exact Forward-Oracle Synthetic POMDP Tasks & Symmetric Duels
# ===========================================================================

class ExactOracleHMM:
    def __init__(self, name: str, t_mats: np.ndarray, e_mat: np.ndarray, pi0: np.ndarray):
        assert_not_maze_task(name)
        self.name = name
        self.t_mats = t_mats.astype(np.float64)
        self.e_mat = e_mat.astype(np.float64)
        self.pi0 = pi0.astype(np.float64)
        self.n_actions, self.n_states, _ = self.t_mats.shape
        self.vocab_size = self.e_mat.shape[0]
        assert np.allclose(self.t_mats.sum(axis=1), 1.0, atol=1e-12)
        assert np.allclose(self.e_mat.sum(axis=0), 1.0, atol=1e-12)

    def sample_dataset(self, n_traj: int, t_len: int, seed: int, mode: str = "train") -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        obs = np.zeros((n_traj, t_len), dtype=np.int64)
        acts = rng.integers(0, self.n_actions, size=(n_traj, t_len), dtype=np.int64)
        masks = np.ones((n_traj, t_len), dtype=np.float32)
        ood_span_mask = np.zeros((n_traj, t_len), dtype=np.float32)
        reappear_mask = np.zeros((n_traj, t_len), dtype=np.float32)

        states = np.zeros((n_traj, t_len), dtype=np.int64)
        states[:, 0] = rng.choice(self.n_states, size=n_traj, p=self.pi0)
        for t in range(t_len):
            probs_y = self.e_mat[:, states[:, t]].T
            u_y = rng.random(n_traj)[:, None]
            obs[:, t] = np.clip((np.cumsum(probs_y, axis=1) < u_y).sum(axis=1), 0, self.vocab_size - 1)
            if t + 1 < t_len:
                probs_s = self.t_mats[acts[:, t], :, states[:, t]]
                u_s = rng.random(n_traj)[:, None]
                states[:, t + 1] = np.clip((np.cumsum(probs_s, axis=1) < u_s).sum(axis=1), 0, self.n_states - 1)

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
                h1 = int(rng.integers(4, 16))
                st1 = int(rng.integers(10, 48 - h1))
                masks[i, st1 : st1 + h1] = 0.0
                h2 = int(rng.integers(16, 33))
                st2 = int(rng.integers(56, t_len - h2 - 8))
                masks[i, st2 : st2 + h2] = 0.0
                ood_span_mask[i, st2 : st2 + h2] = 1.0
                reappear_mask[i, st2 + h2 : min(t_len, st2 + h2 + 3)] = 1.0
        elif mode == "test_openloop_h50":
            masks[:, 50:100] = 0.0
            ood_span_mask[:, 50:100] = 1.0
            reappear_mask[:, 100:103] = 1.0
        elif mode == "test_clean":
            pass
        else:
            raise ValueError(f"Unknown mode={mode}")

        b_oracle = np.zeros((n_traj, t_len, self.n_states), dtype=np.float64)
        p_next_oracle = np.zeros((n_traj, t_len, self.vocab_size), dtype=np.float64)
        b_cur = np.broadcast_to(self.pi0[None, :], (n_traj, self.n_states)).copy()
        for t in range(t_len):
            if t > 0:
                b_cur = np.einsum("nij,nj->ni", self.t_mats[acts[:, t - 1]], b_cur)
            emit_t = self.e_mat[obs[:, t], :]
            b_upd = np.where(masks[:, t][:, None] > 0.5, b_cur * emit_t, b_cur)
            b_cur = b_upd / np.maximum(b_upd.sum(axis=1, keepdims=True), 1e-300)
            b_oracle[:, t] = b_cur
            b_pred_next = np.einsum("nij,nj->ni", self.t_mats[acts[:, t]], b_cur)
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
    # Task 1: StochasticMergingHMM (2605.31261 counterexample zone)
    n_s, n_a, v = 8, 4, 8
    t1 = np.zeros((n_a, n_s, n_s), dtype=np.float64)
    for s in range(n_s):
        pair_base = (s // 2) * 2
        next_pair = ((s // 2 + 1) % 4) * 2
        t1[0, pair_base, s] += 0.58
        t1[0, pair_base + 1, s] += 0.27
        t1[0, next_pair, s] += 0.15
        t1[1, (s + 1) % n_s, s] += 0.45
        t1[1, (s + 4) % n_s, s] += 0.45
        t1[1, s, s] += 0.10
        t1[2, (s + 1) % n_s, s] += 0.80
        t1[2, s, s] += 0.15
        t1[2, (s - 1) % n_s, s] += 0.05
        t1[3, (s + 4) % n_s, s] += 0.65
        t1[3, (s // 2) * 2, s] += 0.35
    e1 = np.zeros((v, n_s), dtype=np.float64)
    for s in range(n_s):
        e1[s % 4, s] += 0.60
        e1[(s % 4 + 1) % 4, s] += 0.15
        e1[4 + (s // 4) * 2 + (s % 2), s] += 0.25
    task1 = ExactOracleHMM("StochasticMergingHMM", t1, e1, np.ones(n_s) / n_s)

    # Task 2: BimodalContiguousOcclusionHMM (coupled bimodal (X_t, Y_t), Ns=12 -> tests P0-5 Jensen gap)
    n_s2, n_a2, v2 = 12, 3, 8
    t2 = np.zeros((n_a2, n_s2, n_s2), dtype=np.float64)
    for s in range(n_s2):
        branch, pos = s // 6, s % 6
        nxt = (pos + 1) % 6 if branch == 0 else (pos - 1) % 6
        t2[0, branch * 6 + nxt, s] += 0.88
        t2[0, s, s] += 0.12
        t2[1, branch * 6 + ((pos + 1) % 6), s] += 0.82
        t2[1, s, s] += 0.13
        t2[1, branch * 6 + ((pos + 2) % 6), s] += 0.05
        t2[2, branch * 6 + ((pos + 1) % 6), s] += 0.50
        t2[2, (1 - branch) * 6 + ((pos + 3) % 6), s] += 0.50
    e2 = np.zeros((v2, n_s2), dtype=np.float64)
    for s in range(n_s2):
        branch, pos = s // 6, s % 6
        e2[pos, s] += 0.70
        e2[(pos + 1) % 6, s] += 0.12
        e2[6 + branch, s] += 0.18
    task2 = ExactOracleHMM("BimodalContiguousOcclusionHMM", t2, e2, np.ones(n_s2) / n_s2)

    # Task 3: S3NonAbelianSwitchingHMM (non-abelian S3 + stochastic slip + parity merge)
    perms = [(0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)]
    p2i = {p: i for i, p in enumerate(perms)}

    def comp(g, p):
        return p2i[(g[p[0]], g[p[1]], g[p[2]])]

    n_s3, n_a3, v3 = 6, 4, 6
    t3 = np.zeros((n_a3, n_s3, n_s3), dtype=np.float64)
    evens, odds = [0, 4, 5], [1, 2, 3]
    for idx, p in enumerate(perms):
        t3[0, comp((1, 0, 2), p), idx] += 0.88
        t3[0, idx, idx] += 0.12
        t3[1, comp((0, 2, 1), p), idx] += 0.88
        t3[1, idx, idx] += 0.12
        t3[2, comp((1, 2, 0), p), idx] += 0.85
        t3[2, comp((2, 0, 1), p), idx] += 0.15
        for nxt in (evens if idx in evens else odds):
            t3[3, nxt, idx] += 1.0 / 3.0
    e3 = np.zeros((v3, n_s3), dtype=np.float64)
    for idx, p in enumerate(perms):
        e3[p[0], idx] += 0.65
        for c in range(3):
            e3[c, idx] += 0.10 / 3.0
        e3[3 + p[1], idx] += 0.25
    task3 = ExactOracleHMM("S3NonAbelianSwitchingHMM", t3, e3, np.ones(n_s3) / n_s3)
    return [task1, task2, task3]


def _fit_frozen_belief_probe(
    train_repr: torch.Tensor,
    train_b_oracle: torch.Tensor,
    eval_repr: torch.Tensor,
    eval_b_oracle: torch.Tensor,
    eval_ood_mask: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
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
    for _ in range(40):
        perm = torch.randperm(n_tot, device=device)
        for i in range(0, n_tot, 4096):
            idx = perm[i : i + 4096]
            loss = _kl_div_probs(y_tr[idx], F.log_softmax(probe(x_tr_n[idx]), dim=-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    with torch.no_grad():
        x_ev_n = (eval_repr - mu.view(1, 1, -1)) / sd.view(1, 1, -1)
        kl_all = _kl_div_probs(eval_b_oracle, F.log_softmax(probe(x_ev_n), dim=-1))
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
    n_steps: int = 800,
    batch_size: int = 64,
    free_bits: float = 0.5,
    symmetric_span_aug: bool = True,
) -> Dict[str, Any]:
    set_strict_fp32(seed)
    model = build_phase0_model(
        arm_name,
        vocab_size=task.vocab_size,
        n_actions=task.n_actions,
        n_groups=16,
        n_states=8,
        embed_dim=64,
        use_chunked_scan=True,
        chunk_size=16,
    ).to(device)
    n_params = count_parameters(model)
    is_bayes = isinstance(model, BayesScanWM)
    use_dual_kl = arm_name in ("BayesScan_Full_L2", "Abl_SingleLayer_L1", "Abl_SingleLayer_L1_K16", "Abl_NoFreeBits_L2")
    eff_free_bits = 0.0 if arm_name == "Abl_NoFreeBits_L2" else free_bits
    use_second_pass = symmetric_span_aug and (arm_name != "Abl_NoSpanKL_L2")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-4)

    obs_tr = torch.from_numpy(train_data["obs"]).to(device)
    act_tr = torch.from_numpy(train_data["acts"]).to(device)
    msk_tr = torch.from_numpy(train_data["masks"]).to(device)
    n_tr, t_len = obs_tr.shape

    rng = np.random.default_rng(seed * 1009 + 17)
    grad_norms: List[float] = []
    any_nan_train = False
    warmup_steps = int(0.15 * n_steps)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.train()
    for step in range(n_steps):
        idx = torch.from_numpy(rng.integers(0, n_tr, size=batch_size)).to(device)
        o_b, a_b, m_b = obs_tr[idx], act_tr[idx], msk_tr[idx]
        # P0-1: l_max warmup [-4, 0] -> [-6, 0]
        cur_lmax = 4.0 if step < warmup_steps else DEFAULT_L_MAX

        out = model(o_b, a_b, m_b, l_max=cur_lmax) if is_bayes else model(o_b, a_b, m_b)
        targets = o_b[:, 1:]
        loss = F.cross_entropy(out["logits"][:, :-1].reshape(-1, task.vocab_size), targets.reshape(-1))

        # P0-4 Symmetric contiguous-span blackout augmentation across ALL arms!
        if use_second_pass:
            m_drop = m_b.clone()
            span_flag = torch.zeros_like(m_b)
            spans = rng.integers(2, 17, size=batch_size)
            starts = rng.integers(8, t_len - 20, size=batch_size)
            for bi in range(batch_size):
                s0 = int(starts[bi])
                s1 = s0 + int(spans[bi])
                m_drop[bi, s0:s1] = 0.0
                span_flag[bi, s0:s1] = 1.0
            out_open = model(o_b, a_b, m_drop, l_max=cur_lmax) if is_bayes else model(o_b, a_b, m_drop)
            loss_open = F.cross_entropy(out_open["logits"][:, :-1].reshape(-1, task.vocab_size), targets.reshape(-1))
            loss = 0.5 * (loss + loss_open)
            if use_dual_kl and is_bayes:
                kl1 = _balanced_dual_belief_kl(out["b1_filt"], out_open["b1_filt"], span_flag, free_bits=eff_free_bits)
                kl2 = _balanced_dual_belief_kl(out["b2_filt"], out_open["b2_filt"], span_flag, free_bits=eff_free_bits)
                loss = loss + 0.1 * (kl1 + kl2)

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
    model.eval()

    def _run_eval(data: Dict[str, np.ndarray]):
        o_t = torch.from_numpy(data["obs"]).to(device)
        a_t = torch.from_numpy(data["acts"]).to(device)
        m_t = torch.from_numpy(data["masks"]).to(device)
        logits_l, repr_l, a1_l, a2_l = [], [], [], []
        with torch.no_grad():
            for i in range(0, o_t.shape[0], 128):
                out = model(o_t[i : i + 128], a_t[i : i + 128], m_t[i : i + 128])
                logits_l.append(out["logits"])
                repr_l.append(out["state_repr"])
                if "alpha_l1" in out:
                    a1_l.append(out["alpha_l1"])
                    a2_l.append(out["alpha_l2"])
        r = {"logits": torch.cat(logits_l, dim=0), "state_repr": torch.cat(repr_l, dim=0)}
        if a1_l:
            r["alpha_l1"] = torch.cat(a1_l, dim=0)
            r["alpha_l2"] = torch.cat(a2_l, dim=0)
        return r

    ev_probe = _run_eval(probe_data)
    ev_ood = _run_eval(test_ood_data)
    ev_h50 = _run_eval(test_h50_data)

    # Proper scoring rules on test_ood (full, OOD h in [16, 32], reappear)
    p_ood = torch.from_numpy(test_ood_data["p_next_oracle"]).to(device)[:, :-1]
    y_ood = torch.from_numpy(test_ood_data["obs"]).to(device)[:, 1:]
    ood_m = torch.from_numpy(test_ood_data["ood_span_mask"]).to(device)[:, :-1]
    reapp_m = torch.from_numpy(test_ood_data["reappear_mask"]).to(device)[:, :-1]
    sr_full = compute_proper_scoring_rules(ev_ood["logits"][:, :-1], y_ood, p_ood)
    sr_ood = compute_proper_scoring_rules(ev_ood["logits"][:, :-1], y_ood, p_ood, mask=ood_m)
    sr_reapp = compute_proper_scoring_rules(ev_ood["logits"][:, :-1], y_ood, p_ood, mask=reapp_m)

    # Proper scoring rules on open-loop H=50 ([50..99]), short open-loop h=4 ([50..54]), and reappear ([100..103])
    p_h50 = torch.from_numpy(test_h50_data["p_next_oracle"]).to(device)[:, :-1]
    y_h50 = torch.from_numpy(test_h50_data["obs"]).to(device)[:, 1:]
    sr_h4 = compute_proper_scoring_rules(ev_h50["logits"][:, 50:54], y_h50[:, 50:54], p_h50[:, 50:54])
    sr_h50 = compute_proper_scoring_rules(ev_h50["logits"][:, 50:100], y_h50[:, 50:100], p_h50[:, 50:100])
    sr_h50_reapp = compute_proper_scoring_rules(ev_h50["logits"][:, 100:103], y_h50[:, 100:103], p_h50[:, 100:103])

    probe_metrics = _fit_frozen_belief_probe(
        ev_probe["state_repr"],
        torch.from_numpy(probe_data["b_oracle"]).to(device),
        ev_ood["state_repr"],
        torch.from_numpy(test_ood_data["b_oracle"]).to(device),
        torch.from_numpy(test_ood_data["ood_span_mask"]).to(device),
        device=device,
    )

    bayes_health: Dict[str, Any] = {}
    if "alpha_l1" in ev_ood:
        a1 = ev_ood["alpha_l1"].reshape(-1)
        a2 = ev_ood["alpha_l2"].reshape(-1)
        bayes_health = {
            "alpha_l1_mean": float(a1.mean().item()),
            "alpha_l1_p10": float(torch.quantile(a1, 0.10).item()),
            "alpha_l1_p90": float(torch.quantile(a1, 0.90).item()),
            "alpha_l2_mean": float(a2.mean().item()),
            "alpha_l2_p10": float(torch.quantile(a2, 0.10).item()),
            "alpha_l2_p90": float(torch.quantile(a2, 0.90).item()),
            "lazy_collapse_detected": bool(a1.mean().item() < 0.05 or a2.mean().item() < 0.05),
        }

    return {
        "arm": arm_name,
        "seed": seed,
        "n_params": int(n_params),
        "train_wall_s": float(train_wall_s),
        "any_nan_train": bool(any_nan_train),
        "grad_norm_tail_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "filtered_pred_kl": sr_full["kl"],
        "filtered_nll": sr_full["nll"],
        "filtered_brier": sr_full["brier"],
        "filtered_ece": sr_full["ece"],
        "filtered_acc": sr_full["acc"],
        "ood_blackout_pred_kl": sr_ood["kl"],
        "ood_blackout_tv": sr_ood["tv"],
        "ood_blackout_acc": sr_ood["acc"],
        "reappear_pred_kl": sr_reapp["kl"],
        "openloop_h4_pred_kl": sr_h4["kl"],
        "openloop_h4_tv": sr_h4["tv"],
        "openloop_h50_pred_kl": sr_h50["kl"],
        "openloop_h50_tv": sr_h50["tv"],
        "openloop_h50_nll": sr_h50["nll"],
        "openloop_h50_brier": sr_h50["brier"],
        "openloop_h50_ece": sr_h50["ece"],
        "openloop_h50_acc": sr_h50["acc"],
        "h50_reappear_kl": sr_h50_reapp["kl"],
        **probe_metrics,
        "bayes_health": bayes_health,
    }


def run_part2_and_p03_calibration(
    device: torch.device,
    probe_seeds: List[int],
    n_steps: int = 800,
    batch_size: int = 64,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    tasks = build_three_oracle_tasks()
    t_len = 128

    # ------------------------------------------------------------------
    # P0-3 Self-Supervised Noisy HMM Calibration Unit Test (free_bits=0.0 vs 0.5 vs 1.0)
    # ------------------------------------------------------------------
    print("\n[Part 2 - P0-3] === Self-Supervised Noisy HMM free_bits Calibration Test ===", flush=True)
    t_noisy = tasks[0]
    tr_n = t_noisy.sample_dataset(8192, t_len, seed=10101, mode="train")
    pr_n = t_noisy.sample_dataset(512, t_len, seed=10102, mode="test_ood")
    te_n = t_noisy.sample_dataset(1024, t_len, seed=10103, mode="test_ood")
    h50_n = t_noisy.sample_dataset(1024, t_len, seed=10104, mode="test_openloop_h50")
    p03_cal: Dict[str, Any] = {}
    for fb_label, arm_key, fb_val in (
        ("free_bits_0.0_unpatched", "Abl_NoFreeBits_L2", 0.0),
        ("free_bits_0.5_patched", "BayesScan_Full_L2", 0.5),
        ("free_bits_1.0_patched", "BayesScan_Full_L2", 1.0),
    ):
        r_fb = train_and_eval_one_run(
            t_noisy, arm_key, probe_seeds[0], tr_n, pr_n, te_n, h50_n,
            device=device, n_steps=600, batch_size=batch_size, free_bits=fb_val,
        )
        p03_cal[fb_label] = {
            "filtered_pred_kl": r_fb["filtered_pred_kl"],
            "ood_blackout_pred_kl": r_fb["ood_blackout_pred_kl"],
            "openloop_h50_pred_kl": r_fb["openloop_h50_pred_kl"],
            "filtered_acc": r_fb["filtered_acc"],
            "belief_probe_kl_all": r_fb["belief_probe_kl_all"],
            "alpha_l1_mean": r_fb["bayes_health"].get("alpha_l1_mean"),
            "alpha_l2_mean": r_fb["bayes_health"].get("alpha_l2_mean"),
        }
        print(
            f"  [P0-3] {fb_label:26s} | filtKL={r_fb['filtered_pred_kl']:.4f} | "
            f"oodKL={r_fb['ood_blackout_pred_kl']:.4f} | probeKL={r_fb['belief_probe_kl_all']:.4f} | "
            f"acc={r_fb['filtered_acc']:.4f} | a1={r_fb['bayes_health'].get('alpha_l1_mean', 0):.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Full Symmetric 3-Task Exact Forward-Oracle Duels (P0-2, P0-4, P0-5)
    # ------------------------------------------------------------------
    base_arms = [
        "BayesScan_Full_L2",
        "Abl_NoSpanKL_L2",
        "Abl_SingleLayer_L1",
        "Veto1a_UnconstrainedBlockSSM",
        "Veto1b_KLA_GaussBayesSSM",
        "Veto1c_SoftGRU_Mask",
        "Veto1d_DiagSSM_S5_Mask",
        "Veto1e_MinGRU_Mask",
        "Veto1f_PDSSM_Mask",
        "Veto1h_GatedDeltaNet_Mask",
    ]
    all_results: Dict[str, Any] = {
        "probe_seeds": probe_seeds,
        "holdout_seeds_reserved": [303, 404, 505, 606, 707],
        "n_steps": n_steps,
        "batch_size": batch_size,
        "seq_len": t_len,
        "symmetric_span_augmentation": True,
        "free_bits": 0.5,
        "tasks": {},
    }
    t0_ok: Dict[str, bool] = {}
    ap_ok: Dict[str, bool] = {}

    for t_idx, task in enumerate(tasks):
        arms = list(base_arms)
        if task.name == "BimodalContiguousOcclusionHMM":
            # P0-5: Add L=1 K=16 (>= Ns=12) alongside L=1 K=8 and L=2 K=8 to quantify mean-field Jensen gap
            arms.insert(3, "Abl_SingleLayer_L1_K16")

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
        t0_ok[task.name] = True

        th.assert_arm_parity({
            arm: {
                "action_dim": int(task.n_actions),
                "obs_dim": int(task.vocab_size),
                "max_steps": int(t_len),
                "action_limit": float(task.n_actions - 1),
                "control_hz": 1.0,
            }
            for arm in arms
        })
        ap_ok[task.name] = True

        task_rec: Dict[str, Any] = {
            "n_states": int(task.n_states),
            "n_actions": int(task.n_actions),
            "vocab_size": int(task.vocab_size),
            "runs": {arm: [] for arm in arms},
            "summary": {},
        }
        print(f"\n[Part 2] === Task: {task.name} (Ns={task.n_states}, Na={task.n_actions}, V={task.vocab_size}) ===", flush=True)

        for seed in probe_seeds:
            tr = task.sample_dataset(8192, t_len, seed=seed * 100 + t_idx * 10 + 1, mode="train")
            pr = task.sample_dataset(512, t_len, seed=seed * 100 + t_idx * 10 + 2, mode="test_ood")
            te = task.sample_dataset(1024, t_len, seed=seed * 100 + t_idx * 10 + 3, mode="test_ood")
            h50 = task.sample_dataset(1024, t_len, seed=seed * 100 + t_idx * 10 + 4, mode="test_openloop_h50")

            # Oracle reference ceilings (exact Bayes-optimal NLL & Acc)
            p_or_ood = te["p_next_oracle"][:, :-1]
            y_or_ood = te["obs"][:, 1:]
            or_ood_acc = float((p_or_ood.argmax(axis=-1) == y_or_ood).mean())
            p_or_h50 = h50["p_next_oracle"][:, 50:100]
            y_or_h50 = h50["obs"][:, 51:101]
            task_rec[f"oracle_ood_acc_seed{seed}"] = or_ood_acc
            task_rec[f"oracle_h50_acc_seed{seed}"] = float((p_or_h50.argmax(axis=-1) == y_or_h50).mean())
            task_rec[f"oracle_h50_nll_floor_seed{seed}"] = float(-(p_or_h50 * np.log(np.clip(p_or_h50, 1e-12, 1.0))).sum(axis=-1).mean())

            for arm in arms:
                r = train_and_eval_one_run(
                    task, arm, seed, tr, pr, te, h50,
                    device=device, n_steps=n_steps, batch_size=batch_size,
                    free_bits=0.5, symmetric_span_aug=True,
                )
                task_rec["runs"][arm].append(r)
                print(
                    f"  [{task.name} | s={seed}] {arm:28s} | p={r['n_params']:6d} | "
                    f"filtKL={r['filtered_pred_kl']:.4f} | oodKL={r['ood_blackout_pred_kl']:.4f} | "
                    f"h50KL={r['openloop_h50_pred_kl']:.4f} | probeKL={r['belief_probe_kl_all']:.4f} | "
                    f"ECE={r['filtered_ece']:.4f} | Brier={r['filtered_brier']:.4f} | {r['train_wall_s']:.1f}s",
                    flush=True,
                )

        metric_keys = [
            "filtered_pred_kl", "filtered_nll", "filtered_brier", "filtered_ece", "filtered_acc",
            "ood_blackout_pred_kl", "ood_blackout_tv", "ood_blackout_acc", "reappear_pred_kl",
            "openloop_h4_pred_kl", "openloop_h4_tv",
            "openloop_h50_pred_kl", "openloop_h50_tv", "openloop_h50_nll", "openloop_h50_brier",
            "openloop_h50_ece", "openloop_h50_acc", "h50_reappear_kl",
            "belief_probe_kl_all", "belief_probe_kl_ood_blackout", "train_wall_s",
        ]
        for arm in arms:
            runs = task_rec["runs"][arm]
            agg: Dict[str, Any] = {"n_params": runs[0]["n_params"]}
            for mk in metric_keys:
                vals = [float(x[mk]) for x in runs]
                agg[f"{mk}_mean"] = float(np.mean(vals))
                agg[f"{mk}_std"] = float(np.std(vals))
            if runs[0]["bayes_health"]:
                for hk, hv in runs[0]["bayes_health"].items():
                    if isinstance(hv, bool):
                        agg[hk] = any(bool(x["bayes_health"][hk]) for x in runs)
                    else:
                        agg[f"{hk}_mean"] = float(np.mean([float(x["bayes_health"][hk]) for x in runs]))
            task_rec["summary"][arm] = agg
        all_results["tasks"][task.name] = task_rec

    all_results["zero_t0_leakage_verified"] = all(t0_ok.values())
    all_results["arm_parity_verified"] = all(ap_ok.values())
    return p03_cal, all_results


# ===========================================================================
# PART 3: P0-1 & P0-4 Real GPU Strict FP32 Wall-Clock & Peak VRAM Benchmark
#         (K=8 Primary + K=16, 1x & 2x Scan vs DreamerV3 GRUCell & cuDNN GRU)
# ===========================================================================

def _bench_one(
    model_fn,
    obs_ids: torch.Tensor,
    act_ids: torch.Tensor,
    obs_mask: torch.Tensor,
    device: torch.device,
    use_compile: bool = False,
    double_scan: bool = False,
    n_warmup: int = 6,
    n_iters: int = 20,
) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = model_fn().to(device)
    n_params = count_parameters(model)
    run_fn = model
    status = "eager"
    if use_compile:
        try:
            run_fn = torch.compile(model, mode="default")
            status = "compiled"
        except Exception as exc:
            return {"status": "compile_error", "error": str(exc)[:200], "n_params": int(n_params)}

    obs_mask_2 = obs_mask.clone()
    obs_mask_2[:, 64:96] = 0.0
    try:
        for _ in range(n_warmup):
            model.zero_grad(set_to_none=True)
            out1 = run_fn(obs_ids, act_ids, obs_mask)
            loss = out1["logits"].sum()
            if double_scan:
                out2 = run_fn(obs_ids, act_ids, obs_mask_2)
                loss = loss + out2["logits"].sum()
            loss.backward()
        torch.cuda.synchronize(device)

        torch.cuda.reset_peak_memory_stats(device)
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            out1 = run_fn(obs_ids, act_ids, obs_mask)
            loss = out1["logits"].sum()
            if double_scan:
                out2 = run_fn(obs_ids, act_ids, obs_mask_2)
                loss = loss + out2["logits"].sum()
            loss.backward()
        e_ev.record()
        torch.cuda.synchronize(device)
        ms = s_ev.elapsed_time(e_ev) / float(n_iters)
        vram = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        return {"status": status, "n_params": int(n_params), "fwd_bwd_ms": float(ms), "peak_vram_mib": float(vram)}
    except Exception as exc:
        return {"status": "runtime_error", "error": str(exc)[:250], "n_params": int(n_params)}
    finally:
        del model, run_fn
        gc.collect()
        torch.cuda.empty_cache()


def run_part3_gpu_wallclock(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    set_strict_fp32(seed)
    t_len, bsz, vocab_size, n_actions, embed_dim, n_groups = 256, 16, 16, 8, 64, 32
    obs_ids = torch.randint(0, vocab_size, (bsz, t_len), device=device)
    act_ids = torch.randint(0, n_actions, (bsz, t_len), device=device)
    obs_mask = (torch.rand((bsz, t_len), device=device) > 0.25).float()

    out: Dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "batch_size": bsz,
        "seq_len": t_len,
        "n_groups": n_groups,
        "n_layers": 2,
        "benchmarks": {},
    }

    for k_dim in (8, 16):
        d_tot = n_groups * k_dim
        print(f"\n[Part 3] === GPU FP32 Benchmark: L=2, G={n_groups}, K={k_dim} (D={d_tot}), T={t_len}, B={bsz} ===", flush=True)
        specs = [
            ("BayesScan_P01_Adjoint_1x", False, lambda k=k_dim: BayesScanWM(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
                use_custom_adjoint=True, use_chunked_scan=True, chunk_size=16)),
            ("BayesScan_P01_Adjoint_2x", True, lambda k=k_dim: BayesScanWM(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
                use_custom_adjoint=True, use_chunked_scan=True, chunk_size=16)),
            ("BayesScan_OldAutograd_1x", False, lambda k=k_dim: BayesScanWM(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
                use_custom_adjoint=False, use_chunked_scan=False)),
            ("Veto1a_ChunkedC16", False, lambda k=k_dim: Veto1aUnconstrainedBlockSSM(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim,
                use_chunked_scan=True, chunk_size=16)),
            ("DreamerV3_Serial_GRUCell", False, lambda k=k_dim, d=d_tot: DreamerV3SerialGRUCellRSSM(
                vocab_size, n_actions, d_hidden=int(round(d * 0.64)), embed_dim=embed_dim, n_stoch=n_groups, n_cls=k)),
            ("Veto1c_cuDNN_nnGRU", False, lambda d=d_tot: Veto1cSoftGRUMask(
                vocab_size, n_actions, d_hidden=int(round(d * 0.64)), embed_dim=embed_dim)),
            ("Veto1b_KLA", False, lambda d=d_tot: Veto1bKLAGaussBayesSSM(
                vocab_size, n_actions, d_state=int(round(d * 0.50)), embed_dim=embed_dim)),
            ("Veto1d_S5", False, lambda d=d_tot: Veto1dDiagSSMS5Mask(
                vocab_size, n_actions, d_model=int(round(d * 0.625)), d_state=int(round(d * 0.625)), embed_dim=embed_dim)),
            ("Veto1e_MinGRU", False, lambda d=d_tot: Veto1eMinGRUMask(
                vocab_size, n_actions, d_model=int(round(d * 0.72)), embed_dim=embed_dim)),
            ("Veto1f_PDSSM", False, lambda k=k_dim: Veto1fPDSSMMask(
                vocab_size, n_actions, n_groups=n_groups, n_states=k, embed_dim=embed_dim)),
            ("Veto1h_GatedDeltaNet", False, lambda d=d_tot: Veto1hGatedDeltaNetMask(
                vocab_size, n_actions, d_model=int(round(d * 0.65)), n_groups=16, k_dim=8, embed_dim=embed_dim)),
        ]
        k_rec: Dict[str, Any] = {}
        for mode_name, do_compile in (("eager", False), ("compiled", True)):
            m_rec: Dict[str, Any] = {}
            for name, dbl, fn in specs:
                r = _bench_one(fn, obs_ids, act_ids, obs_mask, device, use_compile=do_compile, double_scan=dbl)
                m_rec[name] = r
                if "fwd_bwd_ms" in r:
                    print(
                        f"  [K={k_dim:2d} | {mode_name:8s}] {name:26s} | p={r['n_params']:7d} | "
                        f"fwd+bwd={r['fwd_bwd_ms']:7.3f} ms | VRAM={r['peak_vram_mib']:7.1f} MiB",
                        flush=True,
                    )
                else:
                    print(f"  [K={k_dim:2d} | {mode_name:8s}] {name:26s} | {r['status']}: {r.get('error', '')}", flush=True)
            cell_ms = m_rec["DreamerV3_Serial_GRUCell"].get("fwd_bwd_ms")
            cudnn_ms = m_rec["Veto1c_cuDNN_nnGRU"].get("fwd_bwd_ms")
            old_vram = m_rec["BayesScan_OldAutograd_1x"].get("peak_vram_mib")
            for name, r in m_rec.items():
                if "fwd_bwd_ms" in r:
                    if cell_ms:
                        r["ratio_vs_dreamerv3_grucell"] = float(r["fwd_bwd_ms"] / cell_ms)
                    if cudnn_ms:
                        r["ratio_vs_cudnn_nngru"] = float(r["fwd_bwd_ms"] / cudnn_ms)
                    if old_vram and name.startswith("BayesScan_P01"):
                        r["vram_reduction_vs_old_autograd_x"] = float(old_vram / max(r["peak_vram_mib"], 1e-6))
            k_rec[mode_name] = m_rec
        out["benchmarks"][f"G32_K{k_dim}_T256"] = k_rec
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="AR108-11 BayesScan-WM Phase 0 v2 (P0-1..P0-6 Patched)")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--n_steps", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "Phase 0 v2 requires a CUDA GPU"
    device = torch.device("cuda:0")
    set_strict_fp32(args.seeds[0])

    t0 = time.perf_counter()
    print(f"[AR108-11 Phase 0 v2 (P0-1..P0-6 Patched)] Device={torch.cuda.get_device_name(device)} | PyTorch={torch.__version__}", flush=True)

    print("\n=== PART 1: P0-1 RegC4 Stress + Custom Reverse Adjoint Parity + P0-2 Sinkhorn Check ===", flush=True)
    part1 = run_part1_p01_p02_checks(device, seed=args.seeds[0])
    print(f"[Part 1 Summary] {part1['summary']}", flush=True)

    print("\n=== PART 2: P0-3 Free-Bits Calibration + Symmetric 3-Task Exact-Oracle Duels (P0-2/P0-4/P0-5) ===", flush=True)
    p03_cal, part2 = run_part2_and_p03_calibration(device, args.seeds, n_steps=args.n_steps, batch_size=args.batch_size)

    print("\n=== PART 3: P0-1 & P0-4 Real GPU Strict FP32 Wall-Clock & Peak VRAM Benchmark ===", flush=True)
    part3 = run_part3_gpu_wallclock(device, seed=args.seeds[0])

    wall_s = time.perf_counter() - t0
    payload = {
        "meta": {
            "idea_id": "AR108-11",
            "method": "BayesScan-WM (v2 P0-1..P0-6 Patched)",
            "phase": "phase0_v2_p0_patched_gate",
            "device_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "strict_fp32_verified": bool(
                (not torch.backends.cuda.matmul.allow_tf32)
                and (not torch.backends.cudnn.allow_tf32)
                and torch.get_float32_matmul_precision() == "highest"
            ),
            "kl_reduction_mode": "sum",
            "total_wall_s": float(wall_s),
            "total_gpu_hours": float(wall_s / 3600.0),
            "args": vars(args),
        },
        "part1_p01_p02_checks": part1,
        "p03_free_bits_calibration": p03_cal,
        "part2_symmetric_oracle_duels": part2,
        "part3_gpu_wallclock_vram": part3,
    }
    th.atomic_write_json_no_bom(args.out, payload)
    print(f"\n[AR108-11 Phase 0 v2 DONE] wall_s={wall_s:.1f}s ({wall_s/3600.0:.4f} GPUh) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
