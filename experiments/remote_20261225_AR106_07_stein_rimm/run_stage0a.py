#!/usr/bin/env python3
"""AR106-07 Stage-0a Lean 6-Arm Core Matrix Suite (Post-External-Review #63, Strict FP32).

Runs all 4 Stage-0a benchmarks across 3 disjoint probe seeds [101, 102, 103] on the SAME physical GPU:
  1. Visual 64x64 Elastic Bouncing Ball (10-step visual occlusion, KVAE-style Stein-SVAE decomposition, P0-3)
  2. Lorenz-63 Chaotic Attractor (20-step wing-crossing occlusion, 2D partial obs)
  3. Real Dancing Bees (official abdulfatir/REDSDS/data/bee.sh, K=3 real biological switching, 12-step occlusion)
  4. Honest Exogenous-Switching Negative Control (L2 gate shrinkage cleanly recovers Static-IMM)

Core 6-Arm Matrix + Symmetric Filter x Smoother Attribution (P0-2/P0-4/P1-5):
  - Ours_TreeProbit_Stein_rIMM (TwoFilter + NaiveKim symmetric)
  - Veto1c_ProbitProbOnly      (TwoFilter + NaiveKim symmetric)
  - Veto1b_NaiveMean           (TwoFilter + NaiveKim symmetric)
  - Veto1d_Differentiable_Barber_EC
  - Veto1e_KVAE
  - Veto1f_SNLDS_REDSDS
  - Veto1h_Discrete_CatRSSM    (BOTH Same-Epoch AND Same-Wall-Clock!)
  - Veto1a_Static_IMM          (TwoFilter + NaiveKim)
  - Veto1g_PF_N64              (on learned model)

Strict FP32 (allow_tf32=False), ZERO regime labels in train/val, atomic UTF-8 JSON output.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from stein_rimm import (
    barber_ec_filter_smoother,
    bootstrap_pf_filter,
    enforce_strict_fp32,
    kvae_filter_smoother,
    snlds_collapsed_filter_smoother,
    stein_rimm_filter_smoother,
)
from stein_rimm.filters import red_sds_step_benchmark


def atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def hungarian_acc(pred: np.ndarray, true: np.ndarray, K: int) -> Tuple[Dict[int, int], float]:
    pf = pred.reshape(-1)
    tf = true.reshape(-1)
    cm = np.zeros((K, K), dtype=np.int64)
    for tl, pl in zip(tf, pf):
        if 0 <= tl < K and 0 <= pl < K:
            cm[tl, pl] += 1
    ri, ci = linear_sum_assignment(-cm)
    acc = float(cm[ri, ci].sum()) / max(float(len(tf)), 1.0)
    return {int(p): int(t) for t, p in zip(ri, ci)}, acc


# ==============================================================================
# Shared Trainable Models (Strict Parameter-Matched FP32)
# ==============================================================================
class GeneralTreeSSM(nn.Module):
    """Parameter-matched Switching SSM with Balanced Binary-Tree Probit gates for arbitrary (K, d, m)."""

    def __init__(self, K: int, d: int, m: int, C_init: Optional[torch.Tensor] = None,
                 learn_C: bool = False, device: torch.device = torch.device("cuda")):
        super().__init__()
        self.K, self.d, self.m = K, d, m
        self.learn_C = learn_C

        A_list = []
        for k in range(K):
            mat = 0.88 * torch.eye(d, dtype=torch.float32) + 0.08 * torch.randn(d, d, dtype=torch.float32)
            # Keep spectral radius < 0.98
            sv = torch.linalg.svdvals(mat).max()
            if sv > 0.96:
                mat = mat * (0.96 / sv)
            A_list.append(mat)
        self.A_raw = nn.Parameter(torch.stack(A_list).to(device))
        self.c = nn.Parameter((0.25 * torch.randn(K, d, dtype=torch.float32)).to(device))
        self.log_q = nn.Parameter(torch.full((K, d), math.log(0.15), dtype=torch.float32, device=device))
        self.log_r = nn.Parameter(torch.full((m,), math.log(0.25), dtype=torch.float32, device=device))
        self.init_log_pi = nn.Parameter(torch.zeros(K, dtype=torch.float32, device=device))
        self.init_mu = nn.Parameter((0.3 * torch.randn(K, d, dtype=torch.float32)).to(device))
        self.log_init_std = nn.Parameter(torch.full((K, d), math.log(0.8), dtype=torch.float32, device=device))

        # Balanced Binary-Tree Probit gates: K source modes x (K-1) internal nodes
        self.W_tree = nn.Parameter((0.35 * torch.randn(K, K - 1, d, dtype=torch.float32)).to(device))
        self.b_tree = nn.Parameter(torch.zeros(K, K - 1, dtype=torch.float32, device=device))
        b_stat = torch.full((K, K), -1.0, dtype=torch.float32, device=device)
        b_stat.fill_diagonal_(1.5)
        self.log_P_static = nn.Parameter(b_stat)

        if C_init is None:
            C0 = torch.eye(m, d, dtype=torch.float32, device=device)
        else:
            C0 = C_init.to(dtype=torch.float32, device=device)
        if learn_C:
            self.C = nn.Parameter(C0)
            self.d_obs = nn.Parameter(torch.zeros(m, dtype=torch.float32, device=device))
        else:
            self.register_buffer("C", C0)
            self.register_buffer("d_obs", torch.zeros(m, dtype=torch.float32, device=device))

    def get_params(self):
        Q = torch.diag_embed(torch.exp(2.0 * self.log_q.clamp(-4.0, 1.2)))
        R = torch.diag_embed(torch.exp(2.0 * self.log_r.clamp(-4.0, 1.2)))
        init_Sig = torch.diag_embed(torch.exp(2.0 * self.log_init_std.clamp(-3.0, 2.0)))
        return self.A_raw, self.c, Q, self.C, self.d_obs, R, self.init_log_pi, self.init_mu, init_Sig


class GeneralREDSDS(nn.Module):
    """Veto-1f: Amortized Unimodal BiGRU Continuous Proposal + Collapsed Discrete/Semi-Markov FB."""

    def __init__(self, K: int, d: int, m: int, C_init: Optional[torch.Tensor] = None,
                 learn_C: bool = False, hidden: int = 32, device: torch.device = torch.device("cuda")):
        super().__init__()
        self.enc = nn.GRU(m + 1, hidden, batch_first=True, bidirectional=True).to(device)
        self.head_mu = nn.Linear(2 * hidden, d).to(device)
        self.head_logstd = nn.Linear(2 * hidden, d).to(device)
        self.ssm = GeneralTreeSSM(K, d, m, C_init=C_init, learn_C=learn_C, device=device)
        self.W_gate = nn.Parameter((0.35 * torch.randn(K, K, d, dtype=torch.float32)).to(device))
        b_init = torch.full((K, K), -1.0, dtype=torch.float32, device=device)
        b_init.fill_diagonal_(1.5)
        self.b_gate = nn.Parameter(b_init)
        self.dur_logits = nn.Parameter(torch.zeros(K, 8, dtype=torch.float32, device=device))

    def forward(self, y: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        inp = torch.cat([y * obs_mask.unsqueeze(-1), obs_mask.unsqueeze(-1)], dim=-1)
        h, _ = self.enc(inp)
        mu = self.head_mu(h)
        std = torch.exp(self.head_logstd(h).clamp(-3.5, 0.5))
        A, c, Q, C, d_obs, R, init_lp, _, _ = self.ssm.get_params()
        return red_sds_step_benchmark(
            mu, std, y, obs_mask, A, c, Q, C, d_obs, R, init_lp, self.W_gate, self.b_gate, self.dur_logits
        )


class GeneralDiscreteCatRSSM(nn.Module):
    """P0-4 Killer Steelman: Bidirectional-Smoothed Discrete-Categorical-RSSM (GRU + K-discrete ST)."""

    def __init__(self, K: int, d: int, m: int, C_init: Optional[torch.Tensor] = None,
                 hidden: int = 40, device: torch.device = torch.device("cuda")):
        super().__init__()
        self.K, self.d, self.m, self.hidden = K, d, m, hidden
        self.obs_bi = nn.GRU(m + 1, hidden, batch_first=True, bidirectional=True).to(device)
        self.gru = nn.GRUCell(K + d, hidden).to(device)
        self.prior_z = nn.Linear(hidden, K).to(device)
        self.post_z = nn.Linear(hidden + 2 * hidden, K).to(device)
        self.prior_x = nn.Linear(hidden + K, 2 * d).to(device)
        self.post_x = nn.Linear(hidden + 2 * hidden + K, 2 * d).to(device)
        self.log_r = nn.Parameter(torch.full((m,), math.log(0.25), dtype=torch.float32, device=device))
        if C_init is None:
            self.register_buffer("C", torch.eye(m, d, dtype=torch.float32, device=device))
        else:
            self.register_buffer("C", C_init.to(dtype=torch.float32, device=device))

    def forward(self, y: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, m = y.shape
        dtype, device = y.dtype, y.device
        inp = torch.cat([y * obs_mask.unsqueeze(-1), obs_mask.unsqueeze(-1)], dim=-1)
        ctx, _ = self.obs_bi(inp)

        h = torch.zeros(B, self.hidden, dtype=dtype, device=device)
        z = torch.zeros(B, self.K, dtype=dtype, device=device)
        x = torch.zeros(B, self.d, dtype=dtype, device=device)

        x_mus, log_pis = [], []
        total_elbo = torch.zeros(B, dtype=dtype, device=device)
        r_var = torch.exp(2.0 * self.log_r.clamp(-4.0, 1.2))

        for t in range(T):
            h = self.gru(torch.cat([z, x], dim=-1), h)
            pr_logits = self.prior_z(h)
            po_logits = self.post_z(torch.cat([h, ctx[:, t]], dim=-1))
            po_probs = torch.softmax(po_logits, dim=-1)
            idx = po_probs.argmax(dim=-1)
            z = F.one_hot(idx, num_classes=self.K).to(dtype=dtype) + po_probs - po_probs.detach()

            pr_mu, pr_ls = self.prior_x(torch.cat([h, z], dim=-1)).chunk(2, dim=-1)
            pr_std = torch.exp(pr_ls.clamp(-3.5, 1.0))
            po_mu, po_ls = self.post_x(torch.cat([h, ctx[:, t], z], dim=-1)).chunk(2, dim=-1)
            po_std = torch.exp(po_ls.clamp(-3.5, 1.0))

            x_cur = po_mu + po_std * torch.randn_like(po_mu) if self.training else po_mu
            x = x_cur

            y_hat = torch.matmul(x_cur, self.C.T)
            ll_y = -0.5 * (
                m * math.log(2.0 * math.pi)
                + torch.log(r_var).sum()
                + (((y[:, t] - y_hat) ** 2) / r_var).sum(dim=-1)
            ) * obs_mask[:, t]
            kl_z = (po_probs * (torch.log_softmax(po_logits, dim=-1) - torch.log_softmax(pr_logits, dim=-1))).sum(dim=-1)
            kl_x = (
                torch.log(pr_std / po_std)
                + (po_std ** 2 + (po_mu - pr_mu) ** 2) / (2.0 * pr_std ** 2)
                - 0.5
            ).sum(dim=-1)
            total_elbo = total_elbo + ll_y - kl_z - kl_x
            x_mus.append(po_mu)
            log_pis.append(torch.log_softmax(po_logits, dim=-1))

        return {
            "log_lik": total_elbo,
            "smooth_mu": torch.stack(x_mus, dim=1),
            "smooth_log_pi": torch.stack(log_pis, dim=1),
        }


def run_vector_ssm_suite(
    bench_name: str,
    data_fn,
    K: int,
    d: int,
    m: int,
    C_init: Optional[torch.Tensor],
    seeds: List[int],
    device: torch.device,
    n_epochs: int = 50,
    batch_size: int = 160,
    lr: float = 2.5e-2,
    gate_l2: float = 1e-4,
    eval_obs_space: bool = False,
) -> Dict[str, Any]:
    """Generic 6-Arm Core Matrix + Symmetric Filter x Smoother runner for vector SSM benchmarks."""
    print(f"\n=== STAGE-0A BENCHMARK: {bench_name} (K={K}, d={d}, m={m}) ===", flush=True)
    train_arms = [
        "Ours_TreeProbit_Stein",
        "Veto1c_ProbitProbOnly",
        "Veto1b_NaiveMean",
        "Veto1a_Static_IMM",
        "Veto1e_KVAE",
        "Veto1f_REDSDS",
        "Veto1h_Discrete_CatRSSM_SameEpoch",
        "Veto1h_Discrete_CatRSSM_SameWallClock",
    ]
    eval_names = [
        "Ours_TreeProbit_Stein__TwoFilter",
        "Ours_TreeProbit_Stein__NaiveKim",
        "Abl_Stein_UntiltAnchor__NaiveKim",
        "Veto1c_ProbitProbOnly__TwoFilter",
        "Veto1c_ProbitProbOnly__NaiveKim",
        "Veto1b_NaiveMean__TwoFilter",
        "Veto1b_NaiveMean__NaiveKim",
        "Veto1a_Static_IMM__TwoFilter",
        "Veto1a_Static_IMM__NaiveKim",
        "Veto1e_KVAE",
        "Veto1f_REDSDS",
        "Veto1h_Discrete_CatRSSM_SameEpoch",
        "Veto1h_Discrete_CatRSSM_SameWallClock",
        "Veto1g_PF_N64_on_Learned",
    ]
    per_arm: Dict[str, List[Dict[str, float]]] = {k: [] for k in eval_names}

    for seed in seeds:
        (xs_tr, ys_tr, ss_tr, mk_tr), (xs_va, ys_va, ss_va, mk_va), (xs_te, ys_te, ss_te, mk_te) = data_fn(seed)
        T = ys_tr.shape[1]
        n_train = ys_tr.shape[0]
        y_tr_t, m_tr_t = torch.tensor(ys_tr, device=device), torch.tensor(mk_tr, device=device)
        y_va_t, m_va_t = torch.tensor(ys_va, device=device), torch.tensor(mk_va, device=device)
        x_te_t = torch.tensor(xs_te, device=device)
        y_te_t, m_te_t = torch.tensor(ys_te, device=device), torch.tensor(mk_te, device=device)
        occ_te = (m_te_t < 0.5)
        occ_np = (mk_te < 0.5)

        def _score(tout: Dict[str, torch.Tensor], tr_s: float, n_p: int, C_mat: Optional[torch.Tensor]) -> Dict[str, float]:
            sm_mu = tout["smooth_mu"] if "smooth_mu" in tout else tout["filt_mu"]
            log_pi = tout["smooth_log_pi"] if "smooth_log_pi" in tout else tout["filt_log_pi"]
            if eval_obs_space and C_mat is not None:
                pred_eval = torch.matmul(sm_mu, C_mat.T)
                target_eval = x_te_t
            else:
                pred_eval = sm_mu
                target_eval = x_te_t
            sm_rmse = float(torch.sqrt(((pred_eval - target_eval) ** 2).mean()).item())
            occ_rmse = float(torch.sqrt(((pred_eval[occ_te] - target_eval[occ_te]) ** 2).mean()).item()) if occ_te.any() else sm_rmse
            pred_s = log_pi.argmax(dim=-1).cpu().numpy()
            if ss_te is not None:
                map_p2t, full_acc = hungarian_acc(pred_s, ss_te, K)
                mapped = np.vectorize(lambda z: map_p2t.get(int(z), 0))(pred_s)
                occ_acc = float((mapped[occ_np] == ss_te[occ_np]).mean() * 100.0) if occ_np.any() else full_acc * 100.0
                full_acc_pct = full_acc * 100.0
            else:
                full_acc_pct, occ_acc = 0.0, 0.0
            return {
                "test_nll_per_step": float(-tout["log_lik"].mean().item() / T),
                "smooth_rmse": sm_rmse,
                "occ_smooth_rmse": occ_rmse,
                "regime_acc_pct": full_acc_pct,
                "occ_regime_acc_pct": occ_acc,
                "train_sec": tr_s,
                "n_params": float(n_p),
            }

        stein_wall_s = 10.0
        trained: Dict[str, Tuple[nn.Module, float]] = {}

        for tname in train_arms:
            torch.manual_seed(seed)
            if tname == "Veto1f_REDSDS":
                model = GeneralREDSDS(K, d, m, C_init=C_init, device=device)
                cur_lr = 1e-2
            elif tname.startswith("Veto1h_Discrete_CatRSSM"):
                model = GeneralDiscreteCatRSSM(K, d, m, C_init=C_init, hidden=40, device=device)
                cur_lr = 5e-3
            else:
                model = GeneralTreeSSM(K, d, m, C_init=C_init, device=device)
                cur_lr = lr

            opt = torch.optim.Adam(model.parameters(), lr=cur_lr)
            best_vll, best_sd = -1e18, None
            max_ep = 400 if tname == "Veto1h_Discrete_CatRSSM_SameWallClock" else n_epochs

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(max_ep):
                if tname == "Veto1h_Discrete_CatRSSM_SameWallClock" and (time.perf_counter() - t0) >= stein_wall_s:
                    break
                model.train()
                perm = torch.randperm(n_train, device=device)
                for i0 in range(0, n_train, batch_size):
                    idx = perm[i0 : i0 + batch_size]
                    yb, mb = y_tr_t[idx], m_tr_t[idx]
                    opt.zero_grad(set_to_none=True)
                    if tname in ("Veto1f_REDSDS", "Veto1h_Discrete_CatRSSM_SameEpoch", "Veto1h_Discrete_CatRSSM_SameWallClock"):
                        out = model(yb, mb)
                        reg = 0.0
                    else:
                        A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = model.get_params()
                        if tname == "Veto1e_KVAE":
                            out = kvae_filter_smoother(yb, mb, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, W_tree=model.W_tree, b_tree=model.b_tree, run_smoother=False)
                        elif tname == "Veto1a_Static_IMM":
                            out = stein_rimm_filter_smoother(yb, mb, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode="static", log_P_static=model.log_P_static, run_smoother=False)
                        else:
                            gm = {"Ours_TreeProbit_Stein": "stein", "Veto1c_ProbitProbOnly": "probit_prob_only", "Veto1b_NaiveMean": "naive_mean"}[tname]
                            out = stein_rimm_filter_smoother(yb, mb, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode=gm, W_tree=model.W_tree, b_tree=model.b_tree, run_smoother=False)
                        reg = gate_l2 * (model.W_tree ** 2).sum() if tname != "Veto1a_Static_IMM" else 0.0
                    loss = -out["log_lik"].mean() / T + reg
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()

                if (ep + 1) % 5 == 0 or ep == max_ep - 1:
                    model.eval()
                    with torch.no_grad():
                        if tname in ("Veto1f_REDSDS", "Veto1h_Discrete_CatRSSM_SameEpoch", "Veto1h_Discrete_CatRSSM_SameWallClock"):
                            vout = model(y_va_t, m_va_t)
                        else:
                            A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = model.get_params()
                            if tname == "Veto1e_KVAE":
                                vout = kvae_filter_smoother(y_va_t, m_va_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, W_tree=model.W_tree, b_tree=model.b_tree, run_smoother=False)
                            elif tname == "Veto1a_Static_IMM":
                                vout = stein_rimm_filter_smoother(y_va_t, m_va_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode="static", log_P_static=model.log_P_static, run_smoother=False)
                            else:
                                gm = {"Ours_TreeProbit_Stein": "stein", "Veto1c_ProbitProbOnly": "probit_prob_only", "Veto1b_NaiveMean": "naive_mean"}[tname]
                                vout = stein_rimm_filter_smoother(y_va_t, m_va_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode=gm, W_tree=model.W_tree, b_tree=model.b_tree, run_smoother=False)
                        vll = float(vout["log_lik"].mean().item())
                        if math.isfinite(vll) and vll > best_vll:
                            best_vll = vll
                            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            if best_sd is not None:
                model.load_state_dict(best_sd)
            model.eval()
            trained[tname] = (model, tr_s)
            if tname == "Ours_TreeProbit_Stein":
                stein_wall_s = tr_s
            print(f"    [{bench_name} seed={seed}] trained {tname} in {tr_s:.1f}s (best_vll={best_vll:.2f})", flush=True)

        # Symmetric test evaluation
        with torch.no_grad():
            for tname, gm_str, prefix in [
                ("Ours_TreeProbit_Stein", "stein", "Ours_TreeProbit_Stein"),
                ("Veto1c_ProbitProbOnly", "probit_prob_only", "Veto1c_ProbitProbOnly"),
                ("Veto1b_NaiveMean", "naive_mean", "Veto1b_NaiveMean"),
                ("Veto1a_Static_IMM", "static", "Veto1a_Static_IMM"),
            ]:
                mdl, tr_s = trained[tname]
                n_p = sum(p.numel() for p in mdl.parameters())
                A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = mdl.get_params()
                kw = {"log_P_static": mdl.log_P_static} if gm_str == "static" else {"W_tree": mdl.W_tree, "b_tree": mdl.b_tree}
                anc = "tilted" if gm_str == "stein" else "untilted"
                for tf_flag, suf in [(True, "TwoFilter"), (False, "NaiveKim")]:
                    tout = stein_rimm_filter_smoother(
                        y_te_t, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                        gate_mode=gm_str, anchor_mode=anc, two_filter=tf_flag, run_smoother=True, **kw,
                    )
                    per_arm[f"{prefix}__{suf}"].append(_score(tout, tr_s, n_p, C))
                if gm_str == "stein":
                    tout_u = stein_rimm_filter_smoother(
                        y_te_t, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                        gate_mode="stein", anchor_mode="untilted", two_filter=False, run_smoother=True, **kw,
                    )
                    per_arm["Abl_Stein_UntiltAnchor__NaiveKim"].append(_score(tout_u, tr_s, n_p, C))

            for bname in ["Veto1e_KVAE", "Veto1f_REDSDS", "Veto1h_Discrete_CatRSSM_SameEpoch", "Veto1h_Discrete_CatRSSM_SameWallClock"]:
                mdl, tr_s = trained[bname]
                n_p = sum(p.numel() for p in mdl.parameters())
                if bname == "Veto1e_KVAE":
                    A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = mdl.get_params()
                    tout = kvae_filter_smoother(y_te_t, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, W_tree=mdl.W_tree, b_tree=mdl.b_tree, run_smoother=True)
                    C_eval = C
                else:
                    tout = mdl(y_te_t, m_te_t)
                    C_eval = mdl.C if hasattr(mdl, "C") else mdl.ssm.C
                per_arm[bname].append(_score(tout, tr_s, n_p, C_eval))

            s_mdl, _ = trained["Ours_TreeProbit_Stein"]
            A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = s_mdl.get_params()
            t0_pf = time.perf_counter()
            pf_out = bootstrap_pf_filter(
                y_te_t, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                n_particles=64, W_tree=s_mdl.W_tree, b_tree=s_mdl.b_tree, seed=seed,
            )
            torch.cuda.synchronize()
            per_arm["Veto1g_PF_N64_on_Learned"].append(_score(pf_out, time.perf_counter() - t0_pf, sum(p.numel() for p in s_mdl.parameters()), C))

    summary = {}
    for aname in eval_names:
        recs = per_arm[aname]
        agg = {f"{k}_mean": round(float(np.mean([r[k] for r in recs])), 4) for k in recs[0]}
        for k in recs[0]:
            agg[f"{k}_std"] = round(float(np.std([r[k] for r in recs])), 4)
        summary[aname] = agg
        print(
            f"  {aname:38s} | NLL={agg['test_nll_per_step_mean']:6.3f} | SmRMSE={agg['smooth_rmse_mean']:.4f} | "
            f"OccRMSE={agg['occ_smooth_rmse_mean']:.4f} | RegAcc={agg['regime_acc_pct_mean']:5.2f}% | "
            f"OccAcc={agg['occ_regime_acc_pct_mean']:5.2f}% | t={agg['train_sec_mean']:.1f}s",
            flush=True,
        )
    return {"summary": summary, "seeds": seeds}


# ==============================================================================
# BENCHMARK 1: Visual 64x64 Elastic Bouncing Ball (KVAE-Style Stein-SVAE, P0-3)
# ==============================================================================
def _generate_visual_bouncing_ball(n_seq: int, T: int, seed: int, occ_len: int = 10, img_size: int = 64):
    """64x64 Visual Elastic Bouncing Ball with gravity & floor/ceiling contact switches + 10-step occlusion.

    State x_t = [pos_y, vel_y] (normalized to [-1, 1] x [-1, 1]):
      Regime 0: Falling / Free-flight downward (vel_y < 0, gravity pulls down)
      Regime 1: Post-bounce rising upward (vel_y >= 0 after elastic floor bounce at y = -0.8)
    Rendered as 64x64 anti-aliased grayscale frames + slight pixel noise; 10-step blackout spans bounce!
    """
    rng = np.random.default_rng(seed)
    xs = np.zeros((n_seq, T, 2), dtype=np.float32)  # [pos, vel]
    ss = np.zeros((n_seq, T), dtype=np.int64)        # 0=falling, 1=rising (contact-driven sign flip!)
    masks = np.ones((n_seq, T), dtype=np.float32)

    dt = 0.14
    g = -1.6
    y_floor = -0.80
    y_ceil = 0.85

    for n in range(n_seq):
        y = float(rng.uniform(-0.2, 0.7))
        v = float(rng.uniform(-0.8, 0.8))
        for t in range(T):
            s_t = 1 if v >= 0.0 else 0
            xs[n, t] = [y, v]
            ss[n, t] = s_t
            # Physics step with elastic contact bounce
            v_next = v + g * dt + float(rng.normal(0, 0.02))
            y_next = y + v_next * dt
            if y_next < y_floor:
                y_next = y_floor + abs(y_next - y_floor)
                v_next = abs(v_next) * 0.98
            elif y_next > y_ceil:
                y_next = y_ceil - abs(y_next - y_ceil)
                v_next = -abs(v_next) * 0.98
            y, v = y_next, v_next

        # Place 10-step visual occlusion spanning a bounce event if possible
        switches = np.where(np.diff(ss[n]) != 0)[0]
        valid_sw = [c for c in switches if 6 <= c <= T - occ_len - 4]
        if valid_sw:
            c0 = int(rng.choice(valid_sw))
            t_occ = max(4, min(T - occ_len - 3, c0 - occ_len // 2))
        else:
            t_occ = int(rng.integers(6, T - occ_len - 4))
        masks[n, t_occ : t_occ + occ_len] = 0.0

    # Render 64x64 anti-aliased frames (vectorized)
    grid_y = np.linspace(-1.1, 1.1, img_size, dtype=np.float32)
    grid_x = np.linspace(-1.1, 1.1, img_size, dtype=np.float32)
    gy, gx = np.meshgrid(grid_y, grid_x, indexing="ij")  # (H, W)
    # Horizontal drift is slow sinusoid or fixed center so y-position is unambiguous
    x_center = np.zeros((n_seq, T), dtype=np.float32)
    ball_r2 = 0.14 ** 2
    imgs = np.zeros((n_seq, T, 1, img_size, img_size), dtype=np.float32)
    for n in range(n_seq):
        yc = xs[n, :, 0][:, None, None]  # (T, 1, 1)
        xc = x_center[n, :][:, None, None]
        dist2 = (gy[None] - yc) ** 2 + (gx[None] - xc) ** 2
        frame = np.exp(-0.5 * dist2 / ball_r2)
        frame += rng.normal(0.0, 0.03, size=frame.shape).astype(np.float32)
        imgs[n, :, 0] = np.clip(frame, 0.0, 1.0)
    return xs, imgs, ss, masks


class PixelEncoderDecoder(nn.Module):
    """Shared lightweight 64x64 CNN encoder q_phi(a_t | I_t) and decoder p_theta(I_t | a_t)."""

    def __init__(self, a_dim: int = 2):
        super().__init__()
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 16, 4, stride=2, padding=1), nn.ReLU(),   # 32x32
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.ReLU(),  # 16x16
            nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.ReLU(),  # 8x8
            nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.ReLU(),  # 4x4
            nn.Flatten(),
        )
        self.enc_mu = nn.Linear(32 * 4 * 4, a_dim)
        self.enc_logstd = nn.Linear(32 * 4 * 4, a_dim)

        self.dec_fc = nn.Linear(a_dim, 32 * 4 * 4)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1), nn.ReLU(),  # 8x8
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1), nn.ReLU(),  # 16x16
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),  # 32x32
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Sigmoid(),  # 64x64
        )

    def encode(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C, H, W = imgs.shape
        h = self.enc_conv(imgs.reshape(B * T, C, H, W))
        mu = self.enc_mu(h).reshape(B, T, -1)
        std = torch.exp(self.enc_logstd(h).clamp(-3.5, 0.2)).reshape(B, T, -1)
        return mu, std

    def decode(self, a: torch.Tensor) -> torch.Tensor:
        B, T, D = a.shape
        h = F.relu(self.dec_fc(a.reshape(B * T, D))).reshape(B * T, 32, 4, 4)
        return self.dec_conv(h).reshape(B, T, 1, 64, 64)


def run_visual_bouncing_ball_stage0a(device: torch.device, seeds: List[int]) -> Dict[str, Any]:
    """Suite 1a: Visual 64x64 Elastic Bouncing Ball (10-step visual occlusion, P0-3 KVAE decomposition)."""
    print("\n=== STAGE-0A SUITE 1A: Visual 64x64 Elastic Bouncing Ball (10-Step Occlusion, KVAE-Style Stein-SVAE) ===", flush=True)
    K, d, a_dim, T = 2, 4, 2, 40
    n_train, n_val, n_test = 160, 40, 80
    n_epochs_ae = 25   # shared VAE/AE warm-up (identical across all arms, or joint KVAE training!)
    n_epochs_joint = 35
    batch_size = 80

    train_arms = [
        "Ours_Stein_SVAE_KVAEDecomp",
        "Veto1c_ProbitProbOnly_SVAE",
        "Veto1b_NaiveMean_SVAE",
        "Veto1a_Static_IMM_SVAE",
        "Veto1e_KVAE",
        "Veto1f_REDSDS_Pixel",
        "Veto1h_Discrete_CatRSSM_SameEpoch",
        "Veto1h_Discrete_CatRSSM_SameWallClock",
    ]
    eval_names = [
        "Ours_Stein_SVAE__TwoFilter",
        "Ours_Stein_SVAE__NaiveKim",
        "Veto1c_ProbitProbOnly__TwoFilter",
        "Veto1c_ProbitProbOnly__NaiveKim",
        "Veto1b_NaiveMean__TwoFilter",
        "Veto1b_NaiveMean__NaiveKim",
        "Veto1a_Static_IMM__TwoFilter",
        "Veto1e_KVAE",
        "Veto1f_REDSDS_Pixel",
        "Veto1h_Discrete_CatRSSM_SameEpoch",
        "Veto1h_Discrete_CatRSSM_SameWallClock",
    ]
    per_arm: Dict[str, List[Dict[str, float]]] = {k: [] for k in eval_names}
    C_obs = torch.zeros(a_dim, d, dtype=torch.float32, device=device)
    C_obs[0, 0] = 1.0
    C_obs[1, 1] = 1.0

    for seed in seeds:
        xs_tr, im_tr, ss_tr, mk_tr = _generate_visual_bouncing_ball(n_train, T, seed=seed * 10 + 1, occ_len=10)
        xs_va, im_va, ss_va, mk_va = _generate_visual_bouncing_ball(n_val, T, seed=seed * 10 + 2, occ_len=10)
        xs_te, im_te, ss_te, mk_te = _generate_visual_bouncing_ball(n_test, T, seed=seed * 10 + 3, occ_len=10)

        im_tr_t, m_tr_t = torch.tensor(im_tr, device=device), torch.tensor(mk_tr, device=device)
        im_va_t, m_va_t = torch.tensor(im_va, device=device), torch.tensor(mk_va, device=device)
        im_te_t, m_te_t = torch.tensor(im_te, device=device), torch.tensor(mk_te, device=device)
        occ_te = (m_te_t < 0.5)
        occ_np = (mk_te < 0.5)

        # Train shared pixel encoder-decoder backbone ONCE per seed so every arm starts from identical visual features
        # then fine-tune jointly end-to-end with P0-3 KVAE decomposition E_q[log p(I|a) - log q(a|I) + log p_hat_IMM(a)]!
        torch.manual_seed(seed)
        base_ae = PixelEncoderDecoder(a_dim=a_dim).to(device)
        opt_ae = torch.optim.Adam(base_ae.parameters(), lr=3e-3)
        for _ep in range(n_epochs_ae):
            perm = torch.randperm(n_train, device=device)
            for i0 in range(0, n_train, batch_size):
                idx = perm[i0 : i0 + batch_size]
                ib, mb = im_tr_t[idx], m_tr_t[idx]
                mu_a, std_a = base_ae.encode(ib)
                a_s = mu_a + std_a * torch.randn_like(mu_a)
                rec = base_ae.decode(a_s)
                # Pixel reconstruction + light Gaussian prior regularizer during warm-up
                mse = (((rec - ib) ** 2).mean(dim=(-1, -2, -3)) * mb).sum() / mb.sum().clamp(min=1.0)
                kl0 = 1e-4 * (mu_a ** 2 + std_a ** 2 - 2.0 * torch.log(std_a) - 1.0).mean()
                opt_ae.zero_grad(set_to_none=True)
                (mse + kl0).backward()
                opt_ae.step()
        base_ae_sd = {k: v.detach().clone() for k, v in base_ae.state_dict().items()}

        stein_wall_s = 10.0
        trained: Dict[str, Tuple[nn.Module, nn.Module, float, int]] = {}

        for tname in train_arms:
            torch.manual_seed(seed)
            ae = PixelEncoderDecoder(a_dim=a_dim).to(device)
            ae.load_state_dict(base_ae_sd)
            if tname == "Veto1f_REDSDS_Pixel":
                dyn = GeneralREDSDS(K, d, a_dim, C_init=C_obs, device=device)
                cur_lr = 1e-2
            elif tname.startswith("Veto1h_Discrete_CatRSSM"):
                dyn = GeneralDiscreteCatRSSM(K, d, a_dim, C_init=C_obs, hidden=40, device=device)
                cur_lr = 5e-3
            else:
                dyn = GeneralTreeSSM(K, d, a_dim, C_init=C_obs, device=device)
                cur_lr = 1.5e-2

            opt = torch.optim.Adam([
                {"params": dyn.parameters(), "lr": cur_lr},
                {"params": ae.parameters(), "lr": 5e-4},
            ])
            best_vobj, best_sd = -1e18, None
            max_ep = 300 if tname == "Veto1h_Discrete_CatRSSM_SameWallClock" else n_epochs_joint
            neg_kl_cnt = 0

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(max_ep):
                if tname == "Veto1h_Discrete_CatRSSM_SameWallClock" and (time.perf_counter() - t0) >= stein_wall_s:
                    break
                ae.train(); dyn.train()
                perm = torch.randperm(n_train, device=device)
                for i0 in range(0, n_train, batch_size):
                    idx = perm[i0 : i0 + batch_size]
                    ib, mb = im_tr_t[idx], m_tr_t[idx]
                    opt.zero_grad(set_to_none=True)
                    mu_a, std_a = ae.encode(ib)
                    eps_a = torch.randn_like(mu_a)
                    a_s = mu_a + std_a * eps_a
                    rec = ae.decode(a_s)

                    # P0-3 Exact KVAE-Style Decomposition:
                    #   log p_theta(I|a) - log q_phi(a|I) + log p_hat_IMM(a)
                    pix_ll = -0.5 * (((rec - ib) ** 2).sum(dim=(-1, -2, -3)) / (0.08 ** 2)) * mb  # (B, T)
                    log_q_a = (-0.5 * (math.log(2.0 * math.pi) + 2.0 * torch.log(std_a) + eps_a ** 2)).sum(dim=-1) * mb

                    if tname in ("Veto1f_REDSDS_Pixel", "Veto1h_Discrete_CatRSSM_SameEpoch", "Veto1h_Discrete_CatRSSM_SameWallClock"):
                        dout = dyn(a_s, mb)
                        reg = 0.0
                    else:
                        A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = dyn.get_params()
                        if tname == "Veto1e_KVAE":
                            dout = kvae_filter_smoother(a_s, mb, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, W_tree=dyn.W_tree, b_tree=dyn.b_tree, run_smoother=False)
                        elif tname == "Veto1a_Static_IMM_SVAE":
                            dout = stein_rimm_filter_smoother(a_s, mb, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode="static", log_P_static=dyn.log_P_static, run_smoother=False)
                        else:
                            gm = {"Ours_Stein_SVAE_KVAEDecomp": "stein", "Veto1c_ProbitProbOnly_SVAE": "probit_prob_only", "Veto1b_NaiveMean_SVAE": "naive_mean"}[tname]
                            dout = stein_rimm_filter_smoother(a_s, mb, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode=gm, W_tree=dyn.W_tree, b_tree=dyn.b_tree, run_smoother=False)
                        reg = 1e-4 * (dyn.W_tree ** 2).sum() if tname != "Veto1a_Static_IMM_SVAE" else 0.0

                    # Scale pixel likelihood vs latent prior cleanly (standard beta=1 KVAE weighting)
                    kl_term = (log_q_a.sum(dim=-1) - dout["log_lik"])
                    if ep == max_ep - 1:
                        neg_kl_cnt += int((kl_term < 0.0).sum().item())
                    elbo = (pix_ll.sum(dim=-1) - kl_term).mean() / T
                    loss = -elbo + reg
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(dyn.parameters()) + list(ae.parameters()), 5.0)
                    opt.step()

                if (ep + 1) % 5 == 0 or ep == max_ep - 1:
                    ae.eval(); dyn.eval()
                    with torch.no_grad():
                        mu_va, std_va = ae.encode(im_va_t)
                        rec_va = ae.decode(mu_va)
                        pix_va = -0.5 * (((rec_va - im_va_t) ** 2).sum(dim=(-1, -2, -3)) / (0.08 ** 2)) * m_va_t
                        if tname in ("Veto1f_REDSDS_Pixel", "Veto1h_Discrete_CatRSSM_SameEpoch", "Veto1h_Discrete_CatRSSM_SameWallClock"):
                            vout = dyn(mu_va, m_va_t)
                        else:
                            A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = dyn.get_params()
                            if tname == "Veto1e_KVAE":
                                vout = kvae_filter_smoother(mu_va, m_va_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, W_tree=dyn.W_tree, b_tree=dyn.b_tree, run_smoother=False)
                            elif tname == "Veto1a_Static_IMM_SVAE":
                                vout = stein_rimm_filter_smoother(mu_va, m_va_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode="static", log_P_static=dyn.log_P_static, run_smoother=False)
                            else:
                                gm = {"Ours_Stein_SVAE_KVAEDecomp": "stein", "Veto1c_ProbitProbOnly_SVAE": "probit_prob_only", "Veto1b_NaiveMean_SVAE": "naive_mean"}[tname]
                                vout = stein_rimm_filter_smoother(mu_va, m_va_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode=gm, W_tree=dyn.W_tree, b_tree=dyn.b_tree, run_smoother=False)
                        vobj = float((pix_va.sum(dim=-1) + vout["log_lik"]).mean().item())
                        if math.isfinite(vobj) and vobj > best_vobj:
                            best_vobj = vobj
                            best_sd = (
                                {k: v.detach().clone() for k, v in ae.state_dict().items()},
                                {k: v.detach().clone() for k, v in dyn.state_dict().items()},
                            )
            torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            if best_sd is not None:
                ae.load_state_dict(best_sd[0])
                dyn.load_state_dict(best_sd[1])
            ae.eval(); dyn.eval()
            trained[tname] = (ae, dyn, tr_s, neg_kl_cnt)
            if tname == "Ours_Stein_SVAE_KVAEDecomp":
                stein_wall_s = tr_s
            print(f"    [Visual64 seed={seed}] trained {tname} in {tr_s:.1f}s (neg_kl={neg_kl_cnt})", flush=True)

        # Evaluate on test split: decode smoothed latent -> 64x64 occluded frame MSE + linear-probe ball y-pos RMSE + contact regime acc!
        def _eval_visual(ae_m: nn.Module, tout: Dict[str, torch.Tensor], C_mat: torch.Tensor, tr_s: float, neg_kl: int):
            a_smooth = torch.matmul(tout["smooth_mu"], C_mat.T)  # (B, T, a_dim)
            rec_imgs = ae_m.decode(a_smooth)  # (B, T, 1, 64, 64)
            occ_pix_mse = float(((rec_imgs[occ_te] - im_te_t[occ_te]) ** 2).mean().item())
            full_pix_mse = float(((rec_imgs - im_te_t) ** 2).mean().item())
            # Extract ball y-center from decoded 64x64 frame via center-of-mass (ZERO labels!)
            gy_t = torch.linspace(-1.1, 1.1, 64, device=device).view(1, 1, 1, 64, 1)
            w_img = (rec_imgs - 0.15).clamp(min=0.0)
            y_pred = (w_img * gy_t).sum(dim=(-1, -2, -3)) / w_img.sum(dim=(-1, -2, -3)).clamp(min=1e-4)  # (B, T)
            y_true = torch.tensor(xs_te[:, :, 0], device=device)
            occ_pos_rmse = float(torch.sqrt(((y_pred[occ_te] - y_true[occ_te]) ** 2).mean()).item())
            full_pos_rmse = float(torch.sqrt(((y_pred - y_true) ** 2).mean()).item())
            pred_s = tout["smooth_log_pi"].argmax(dim=-1).cpu().numpy()
            map_p2t, full_acc = hungarian_acc(pred_s, ss_te, K)
            mapped = np.vectorize(lambda z: map_p2t.get(int(z), 0))(pred_s)
            occ_acc = float((mapped[occ_np] == ss_te[occ_np]).mean() * 100.0)
            return {
                "occ_pix_mse": occ_pix_mse,
                "full_pix_mse": full_pix_mse,
                "occ_pos_rmse": occ_pos_rmse,
                "full_pos_rmse": full_pos_rmse,
                "regime_acc_pct": full_acc * 100.0,
                "occ_regime_acc_pct": occ_acc,
                "train_sec": tr_s,
                "neg_kl_final_ep": float(neg_kl),
            }

        with torch.no_grad():
            for tname, gm_str, prefix in [
                ("Ours_Stein_SVAE_KVAEDecomp", "stein", "Ours_Stein_SVAE"),
                ("Veto1c_ProbitProbOnly_SVAE", "probit_prob_only", "Veto1c_ProbitProbOnly"),
                ("Veto1b_NaiveMean_SVAE", "naive_mean", "Veto1b_NaiveMean"),
                ("Veto1a_Static_IMM_SVAE", "static", "Veto1a_Static_IMM"),
            ]:
                ae_m, dyn_m, tr_s, nkl = trained[tname]
                mu_te, _ = ae_m.encode(im_te_t)
                A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = dyn_m.get_params()
                kw = {"log_P_static": dyn_m.log_P_static} if gm_str == "static" else {"W_tree": dyn_m.W_tree, "b_tree": dyn_m.b_tree}
                anc = "tilted" if gm_str == "stein" else "untilted"
                pairs = [(True, "TwoFilter")] if gm_str == "static" else [(True, "TwoFilter"), (False, "NaiveKim")]
                for tf_flag, suf in pairs:
                    tout = stein_rimm_filter_smoother(
                        mu_te, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                        gate_mode=gm_str, anchor_mode=anc, two_filter=tf_flag, run_smoother=True, **kw,
                    )
                    per_arm[f"{prefix}__{suf}"].append(_eval_visual(ae_m, tout, C, tr_s, nkl))

            for bname in ["Veto1e_KVAE", "Veto1f_REDSDS_Pixel", "Veto1h_Discrete_CatRSSM_SameEpoch", "Veto1h_Discrete_CatRSSM_SameWallClock"]:
                ae_m, dyn_m, tr_s, nkl = trained[bname]
                mu_te, _ = ae_m.encode(im_te_t)
                if bname == "Veto1e_KVAE":
                    A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = dyn_m.get_params()
                    tout = kvae_filter_smoother(mu_te, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, W_tree=dyn_m.W_tree, b_tree=dyn_m.b_tree, run_smoother=True)
                    C_ev = C
                else:
                    tout = dyn_m(mu_te, m_te_t)
                    C_ev = dyn_m.C if hasattr(dyn_m, "C") else dyn_m.ssm.C
                per_arm[bname].append(_eval_visual(ae_m, tout, C_ev, tr_s, nkl))

    summary = {}
    for aname in eval_names:
        recs = per_arm[aname]
        agg = {f"{k}_mean": round(float(np.mean([r[k] for r in recs])), 5) for k in recs[0]}
        for k in recs[0]:
            agg[f"{k}_std"] = round(float(np.std([r[k] for r in recs])), 5)
        summary[aname] = agg
        print(
            f"  {aname:38s} | OccPixMSE={agg['occ_pix_mse_mean']:.5f} | OccPosRMSE={agg['occ_pos_rmse_mean']:.4f} | "
            f"RegAcc={agg['regime_acc_pct_mean']:5.2f}% | OccAcc={agg['occ_regime_acc_pct_mean']:5.2f}% | t={agg['train_sec_mean']:.1f}s",
            flush=True,
        )
    return {"summary": summary, "seeds": seeds}


# ==============================================================================
# BENCHMARK 2: Lorenz-63 (20-Step Wing-Crossing Occlusion, 2D Partial Obs)
# ==============================================================================
def _lorenz63_data_fn(seed: int):
    def _gen(n_seq: int, T: int, s: int, occ_len: int = 20):
        rng = np.random.default_rng(s)
        sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
        dt = 0.025
        xs = np.zeros((n_seq, T, 3), dtype=np.float32)
        ss = np.zeros((n_seq, T), dtype=np.int64)
        masks = np.ones((n_seq, T), dtype=np.float32)
        for n in range(n_seq):
            st = rng.normal(0.0, 6.0, size=3).astype(np.float64)
            st[2] = abs(st[2]) + 15.0
            # Burn-in onto attractor
            for _ in range(150):
                dx = np.array([sigma * (st[1] - st[0]), st[0] * (rho - st[2]) - st[1], st[0] * st[1] - beta * st[2]])
                st = st + dt * dx
            for t in range(T):
                xs[n, t] = (st - np.array([0.0, 0.0, 25.0])) / 12.0
                ss[n, t] = 1 if st[0] >= 0.0 else 0  # Left wing vs Right wing!
                # RK2 integration
                k1 = np.array([sigma * (st[1] - st[0]), st[0] * (rho - st[2]) - st[1], st[0] * st[1] - beta * st[2]])
                mid = st + 0.5 * dt * k1
                k2 = np.array([sigma * (mid[1] - mid[0]), mid[0] * (rho - mid[2]) - mid[1], mid[0] * mid[1] - beta * mid[2]])
                st = st + dt * k2
            # 20-step occlusion window
            t0 = int(rng.integers(15, T - occ_len - 10))
            masks[n, t0 : t0 + occ_len] = 0.0
        # 2D noisy partial obs: (x, z) (y unobserved!)
        ys = xs[:, :, [0, 2]] + 0.15 * rng.standard_normal((n_seq, T, 2)).astype(np.float32)
        return xs, ys, ss, masks

    return (
        _gen(160, 70, seed * 10 + 1, occ_len=20),
        _gen(40, 70, seed * 10 + 2, occ_len=20),
        _gen(80, 70, seed * 10 + 3, occ_len=20),
    )


# ==============================================================================
# BENCHMARK 3: Real Dancing Bees (Official abdulfatir/REDSDS/data/bee.sh, K=3)
# ==============================================================================
def _ensure_dancing_bees(data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    os.makedirs(data_dir, exist_ok=True)
    npz_tr = os.path.join(data_dir, "bee.npz")
    npz_te = os.path.join(data_dir, "bee_test.npz")
    if not (os.path.exists(npz_tr) and os.path.exists(npz_te)):
        zip_path = os.path.join(data_dir, "psslds.zip")
        if not os.path.exists(zip_path):
            url = "https://sites.cc.gatech.edu/~borg/ijcv_psslds/psslds.zip"
            print(f"  Downloading official Dancing Bees from {url} ...", flush=True)
            urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

        mapping = {"waggle": 0, "turn_right": 1, "turn_left": 2}

        def _prep(seq_ids: List[int], out_path: str):
            data_y, data_z = [], []
            ctx = 80  # 80-step sliding windows around changepoints (matches REDSDS protocol cleanly)
            for sid in seq_ids:
                seq_path = os.path.join(data_dir, "psslds", "zips", "data", f"sequence{sid}")
                x = np.loadtxt(os.path.join(seq_path, "btf", "ximage.btf"))
                x = (x - x.mean()) / (x.std() + 1e-8)
                y = np.loadtxt(os.path.join(seq_path, "btf", "yimage.btf"))
                y = (y - y.mean()) / (y.std() + 1e-8)
                th = np.loadtxt(os.path.join(seq_path, "btf", "timage.btf"))
                labs = np.loadtxt(os.path.join(seq_path, "btf", "label0.btf"), dtype=str).tolist()
                z = np.array([mapping[l] for l in labs], dtype=np.int64)
                obs = np.stack([x, y, np.sin(th), np.cos(th)], axis=1).astype(np.float32)
                cp = np.where(np.concatenate([[1], np.diff(z)]) != 0)[0]
                for c in cp:
                    if c + ctx <= len(z):
                        data_y.append(obs[c : c + ctx])
                        data_z.append(z[c : c + ctx])
                # Also add non-overlapping stride windows to ensure strong coverage
                for c in range(0, len(z) - ctx + 1, ctx // 2):
                    data_y.append(obs[c : c + ctx])
                    data_z.append(z[c : c + ctx])
            np.savez(out_path, y=np.stack(data_y, 0), z=np.stack(data_z, 0))

        _prep([1, 3, 4, 5, 6], npz_tr)
        _prep([2], npz_te)

    tr = np.load(npz_tr)
    te = np.load(npz_te)
    return tr["y"], tr["z"], te["y"], te["z"]


def make_bees_data_fn(data_dir: str):
    y_all_tr, z_all_tr, y_all_te, z_all_te = _ensure_dancing_bees(data_dir)
    print(f"  Loaded Real Dancing Bees: train={y_all_tr.shape}, test={y_all_te.shape} (K=3 regimes)", flush=True)

    def _fn(seed: int):
        rng = np.random.default_rng(seed + 900)
        n_tr_tot = len(y_all_tr)
        perm = rng.permutation(n_tr_tot)
        n_val = max(16, int(0.15 * n_tr_tot))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]

        def _mask_split(y_arr, z_arr, occ_len: int = 12):
            N, T, _ = y_arr.shape
            mk = np.ones((N, T), dtype=np.float32)
            for i in range(N):
                t0 = int(rng.integers(12, T - occ_len - 10))
                mk[i, t0 : t0 + occ_len] = 0.0
            # x_true == clean real observations y_arr (evaluating occluded 4D trajectory reconstruction!)
            return y_arr.copy(), y_arr.copy(), z_arr.copy(), mk

        return (
            _mask_split(y_all_tr[tr_idx], z_all_tr[tr_idx], occ_len=12),
            _mask_split(y_all_tr[va_idx], z_all_tr[va_idx], occ_len=12),
            _mask_split(y_all_te, z_all_te, occ_len=12),
        )

    return _fn


# ==============================================================================
# BENCHMARK 4: Honest Exogenous Negative Control (L2 Shrinkage -> Static-IMM)
# ==============================================================================
def _exogenous_control_data_fn(seed: int):
    """Exogenous Markov switching (state-independent P_ij) testing L2 gate shrinkage scope boundary."""
    def _gen(n_seq: int, T: int, s: int):
        rng = np.random.default_rng(s)
        A = np.array([[[0.92, 0.25], [-0.25, 0.92]], [[0.75, -0.35], [0.35, 0.75]]], dtype=np.float32)
        c = np.array([[0.3, 0.0], [-0.3, 0.0]], dtype=np.float32)
        P = np.array([[0.90, 0.10], [0.12, 0.88]], dtype=np.float32)
        xs = np.zeros((n_seq, T, 2), dtype=np.float32)
        ss = np.zeros((n_seq, T), dtype=np.int64)
        mk = np.ones((n_seq, T), dtype=np.float32)
        for n in range(n_seq):
            s_t = int(rng.integers(0, 2))
            x_t = rng.normal(0.0, 0.5, size=2).astype(np.float32)
            for t in range(T):
                xs[n, t] = x_t; ss[n, t] = s_t
                s_t = int(rng.choice(2, p=P[s_t]))
                x_t = A[s_t] @ x_t + c[s_t] + 0.12 * rng.standard_normal(2).astype(np.float32)
            t0 = int(rng.integers(8, T - 14))
            mk[n, t0 : t0 + 8] = 0.0
        ys = xs + 0.20 * rng.standard_normal((n_seq, T, 2)).astype(np.float32)
        return xs, ys, ss, mk

    return _gen(160, 45, seed * 10 + 1), _gen(40, 45, seed * 10 + 2), _gen(80, 45, seed * 10 + 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    args = parser.parse_args()

    enforce_strict_fp32()
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    t_start = time.perf_counter()

    print(f"AR106-07 Stage-0a Lean 6-Arm Suite | Device: {gpu_name} | PyTorch: {torch.__version__} | "
          f"TF32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    payload: Dict[str, Any] = {
        "meta": {
            "idea_id": "AR106-07",
            "stage": "stage0a_lean_6arm_post_review63",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "strict_fp32": True,
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "probe_seeds": args.seeds,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }

    # 1. Visual 64x64 Elastic Bouncing Ball (KVAE-style Stein-SVAE, 10-step occlusion)
    payload["suite1a_visual64_bouncing_ball"] = run_visual_bouncing_ball_stage0a(device, args.seeds)

    # 2. Lorenz-63 (20-step wing-crossing occlusion, 2D partial obs (x, z))
    C_lorenz = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    payload["suite1b_lorenz63_20step_occ"] = run_vector_ssm_suite(
        "Lorenz-63 (20-Step Wing-Crossing Occlusion)", _lorenz63_data_fn,
        K=2, d=3, m=2, C_init=C_lorenz, seeds=args.seeds, device=device, n_epochs=45, lr=2e-2,
    )

    # 3. Real Dancing Bees (Official abdulfatir/REDSDS, K=3, 12-step occlusion)
    bees_fn = make_bees_data_fn(os.path.join(args.data_dir, "bees"))
    payload["suite2a_real_dancing_bees_K3"] = run_vector_ssm_suite(
        "Real Dancing Bees (REDSDS Official, K=3, 12-Step Occlusion)", bees_fn,
        K=3, d=4, m=4, C_init=torch.eye(4, dtype=torch.float32, device=device),
        seeds=args.seeds, device=device, n_epochs=45, lr=1.5e-2,
    )

    # 4. Honest Exogenous-Switching Negative Control (with stronger L2 gate shrinkage=1e-2)
    payload["suite2b_exogenous_negative_control"] = run_vector_ssm_suite(
        "Exogenous Markov Negative Control (L2 Shrinkage -> Static-IMM)", _exogenous_control_data_fn,
        K=2, d=2, m=2, C_init=torch.eye(2, dtype=torch.float32, device=device),
        seeds=args.seeds, device=device, n_epochs=40, lr=2e-2, gate_l2=1e-2,
    )

    wall_s = time.perf_counter() - t_start
    payload["meta"]["total_wall_seconds"] = round(wall_s, 2)
    payload["meta"]["est_gpuh"] = round(wall_s / 3600.0, 4)

    atomic_write_json(args.out_json, payload)
    print(f"\n=== Stage-0a Complete in {wall_s:.1f}s ({wall_s/3600.0:.4f} GPUh) -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
