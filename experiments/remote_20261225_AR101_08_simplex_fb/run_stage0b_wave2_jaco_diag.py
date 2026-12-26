#!/usr/bin/env python3
"""
Stage-0b Wave 2 Card 1: Jaco 1M Root-Cause Diagnostic & Surgical Ablation (AR101-08).

Distinguishes fixable prototype-coverage / z-alignment defects from an irreducible
non-negative rank boundary on sparse 3D reaching (jaco RND 1M, mean(r) ~ 0.010).

Strict compliance:
  - Strict IEEE FP32 (allow_tf32=False), zero AMP/bf16/fp16.
  - Imports experiments/common/tier1_harness.py and enforces 5-key arm parity.
  - Exact same official controllable_agent preprocess=True architecture across all arms.
  - Zero modification to Wave-1 JSONs; writes stage0b_wave2_jaco_diag_s101.json atomically.
  - Strictly budgeted <= 1.50 GPUh on RTX 5090.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("MUJOCO_GL", "disabled")

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR, _THIS_DIR.parent / "common"]:
    if (_cand / "tier1_harness.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import tier1_harness  # noqa: E402
from exorl_data import DOMAIN_TASKS, ExORLEnv, ExORLReplayBuffer  # noqa: E402
from run_stage0b_exorl import compute_iqm, precompute_or_load_inference_labels  # noqa: E402
from simplex_fb_core import (  # noqa: E402
    BackwardNet,
    LogZEMA,
    SimplexFBMath,
    TwinForwardNet,
    TwoStreamActor,
    enforce_strict_fp32,
    project_sphere,
    project_zero_mean_sphere,
    sample_sphere,
    sample_zero_mean_sphere,
    soft_clip_logits,
)


class DiagAgent:
    """Surgical diagnostic agent supporting signed FB reference and Simplex-FB coverage/rank ablations."""

    def __init__(
        self,
        arm: str,
        obs_dim: int,
        act_dim: int,
        z_dim: int,
        device: torch.device,
        batch_size: int = 1024,
        gamma: float = 0.98,
        lr: float = 1e-4,
        lr_actor: float = 1e-4,
        tau: float = 0.01,
        clip_val: float = 10.0,
        lambda_marg: float = 0.0,
        lambda_div: float = 0.0,
        tau_bhatt: float = 0.15,
        sparse_z_mix: bool = False,
    ) -> None:
        self.arm = arm
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.device = device
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.clip_val = clip_val
        self.lambda_marg = lambda_marg
        self.lambda_div = lambda_div
        self.tau_bhatt = tau_bhatt
        self.sparse_z_mix = sparse_z_mix
        self.is_simplex = arm.startswith("simplex")

        self.fwd = TwinForwardNet(obs_dim, act_dim, z_dim, hidden_dim=1024, feature_dim=512, preprocess=True).to(device)
        self.bwd = BackwardNet(obs_dim, z_dim, hidden_dim=512, norm_l2=(not self.is_simplex)).to(device)
        self.tfwd = copy.deepcopy(self.fwd).to(device)
        self.tbwd = copy.deepcopy(self.bwd).to(device)
        self.actor = TwoStreamActor(obs_dim, z_dim, act_dim, hidden_dim=1024, feature_dim=512, preprocess=True).to(device)

        for p in self.tfwd.parameters():
            p.requires_grad_(False)
        for p in self.tbwd.parameters():
            p.requires_grad_(False)

        self.lz_ema = LogZEMA(z_dim, eta=0.01).to(device)
        self.lz_tgt = LogZEMA(z_dim, eta=0.01).to(device)
        self.opt_fb = torch.optim.Adam(list(self.fwd.parameters()) + list(self.bwd.parameters()), lr=lr)
        self.opt_act = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)

        self.eye_B = torch.eye(batch_size, dtype=torch.float32, device=device)
        self.off_w_B = 1.0 - self.eye_B
        self.inv_off_B = 1.0 / float(batch_size * (batch_size - 1))

    def _sample_z_batch(self, obs_for_mix: torch.Tensor) -> torch.Tensor:
        B = obs_for_mix.shape[0]
        if self.is_simplex:
            z = sample_zero_mean_sphere(B, self.z_dim, self.device)
        else:
            z = sample_sphere(B, self.z_dim, self.device)

        n_mix = B // 2
        with torch.no_grad():
            perm = torch.randperm(B, device=self.device)[:n_mix]
            s_mix = obs_for_mix[perm]
            if self.is_simplex:
                if self.sparse_z_mix:
                    # Half real state-prototype vectors, half sharp 1-to-4 prototype target tasks
                    n_half = n_mix // 2
                    raw_b = self.bwd(s_mix[:n_half])
                    b_clip = soft_clip_logits(raw_b, clip_val=self.clip_val)
                    log_B = b_clip - self.lz_ema.log_z.detach().unsqueeze(0)
                    B_mix = torch.exp(log_B)
                    z1 = project_zero_mean_sphere(B_mix)

                    # Sparse k-hot prototype targets (matching sparse 1% spatial reward z)
                    n_sp = n_mix - n_half
                    raw_sp = torch.zeros((n_sp, self.z_dim), device=self.device, dtype=torch.float32)
                    idx_k = torch.randint(0, self.z_dim, (n_sp, 3), device=self.device)
                    w_k = torch.rand((n_sp, 3), device=self.device, dtype=torch.float32) + 0.1
                    raw_sp.scatter_add_(1, idx_k, w_k)
                    z2 = project_zero_mean_sphere(raw_sp)
                    z[:n_half] = z1
                    z[n_half:n_mix] = z2
                else:
                    raw_b = self.bwd(s_mix)
                    b_clip = soft_clip_logits(raw_b, clip_val=self.clip_val)
                    log_B = b_clip - self.lz_ema.log_z.detach().unsqueeze(0)
                    z[:n_mix] = project_zero_mean_sphere(torch.exp(log_B))
            else:
                z[:n_mix] = project_sphere(self.bwd(s_mix))
        return z

    def _sample_noisy_action(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        mu = self.actor(obs, z)
        noise = (torch.randn_like(mu) * 0.2).clamp(-0.3, 0.3)
        return (mu + noise).clamp(-1.0, 1.0)

    def train_step(self, obs: torch.Tensor, act: torch.Tensor, nobs: torch.Tensor,
                   disc: torch.Tensor, log_diag: bool = False) -> Dict[str, float]:
        z = self._sample_z_batch(nobs)
        discount = (self.gamma * disc).unsqueeze(-1)

        with torch.no_grad():
            next_act = self._sample_noisy_action(nobs, z)
            tf1_raw, tf2_raw = self.tfwd(nobs, next_act, z)
            tb_raw = self.tbwd(nobs)

        self.opt_fb.zero_grad(set_to_none=True)
        diag: Dict[str, float] = {}

        if self.is_simplex:
            f1_raw, f2_raw = self.fwd(obs, act, z)
            raw_b = self.bwd(nobs)
            F1, lF1 = SimplexFBMath.forward_simplex(f1_raw)
            F2, lF2 = SimplexFBMath.forward_simplex(f2_raw)
            b_clip = soft_clip_logits(raw_b, clip_val=self.clip_val)
            lz = self.lz_ema.update(b_clip)
            B_e, lB_e, _ = SimplexFBMath.backward_ema_basis(raw_b, lz, clip_val=self.clip_val)

            with torch.no_grad():
                tF1, _ = SimplexFBMath.forward_simplex(tf1_raw)
                tF2, _ = SimplexFBMath.forward_simplex(tf2_raw)
                tb_clip = soft_clip_logits(tb_raw, clip_val=self.clip_val)
                tlz = self.lz_tgt.update(tb_clip)
                tB_e, _, _ = SimplexFBMath.backward_ema_basis(tb_raw, tlz, clip_val=self.clip_val)

            breg = SimplexFBMath.bregman_kl_bellman_loss(
                F1, lF1, F2, lF2, B_e, lB_e, tF1, tF2, tB_e, gamma=self.gamma
            )
            loss = breg["loss"] + 1e-4 * raw_b.pow(2).mean()

            # Marginal prototype coverage regularizer: KL(Unif(d) || mean_j w(s'_j))
            # Keeps all d prototypes spatially active without breaking simplex convex-hull geometry.
            w_state = F.softmax(lB_e, dim=-1)  # exact normalized prototype responsibility per state [B, d]
            w_marg = w_state.mean(dim=0).clamp_min(1e-8)  # [d]
            kl_marg = (-math.log(self.z_dim) - torch.log(w_marg).mean())
            if self.lambda_marg > 0.0:
                loss = loss + self.lambda_marg * kl_marg

            if self.lambda_div > 0.0:
                div_l, _, _ = SimplexFBMath.bhattacharyya_diversity_loss(
                    b_clip, tau_0=self.tau_bhatt, log_B_ema=lB_e
                )
                loss = loss + self.lambda_div * div_l

            if log_diag:
                with torch.no_grad():
                    diag["fb_loss"] = float(breg["loss"].item())
                    diag["mean_m_off"] = float(breg["mean_m_off"].item())
                    diag["H_F_ratio"] = float(SimplexFBMath.simplex_entropy_ratio(F1).item())
                    ent_s = -(w_state * torch.log(w_state.clamp_min(1e-12))).sum(dim=-1)
                    diag["eff_proto_state"] = float(torch.exp(ent_s).mean().item())
                    ent_m = -(w_marg * torch.log(w_marg.clamp_min(1e-12))).sum()
                    diag["eff_proto_marg"] = float(torch.exp(ent_m).item())
                    diag["kl_marg"] = float(kl_marg.item())
        else:
            f1, f2 = self.fwd(obs, act, z)
            b_vec = self.bwd(nobs)
            M1 = f1 @ b_vec.T
            M2 = f2 @ b_vec.T
            with torch.no_grad():
                tM = torch.min(tf1_raw @ tb_raw.T, tf2_raw @ tb_raw.T)
            fb_off = 0.5 * (((M1 - discount * tM).pow(2) * self.off_w_B).sum() * self.inv_off_B
                            + ((M2 - discount * tM).pow(2) * self.off_w_B).sum() * self.inv_off_B)
            fb_diag = -(M1.diag().mean() + M2.diag().mean())
            Cov = b_vec @ b_vec.T
            orth = (Cov.pow(2) * self.off_w_B).sum() * self.inv_off_B - 2.0 * Cov.diag().mean()
            loss = fb_off + fb_diag + orth
            if log_diag:
                with torch.no_grad():
                    diag["fb_loss"] = float((fb_off + fb_diag).item())
                    diag["neg_mass"] = float(torch.clamp(-M1, min=0.0).mean().item())

        loss.backward()
        fb_params = list(self.fwd.parameters()) + list(self.bwd.parameters())
        torch.nn.utils.clip_grad_norm_(fb_params, 10.0)
        self.opt_fb.step()

        # Actor update
        self.opt_act.zero_grad(set_to_none=True)
        pi_a = self._sample_noisy_action(obs, z)
        qf1_raw, qf2_raw = self.fwd(obs, pi_a, z)
        if self.is_simplex:
            qf1, _ = SimplexFBMath.forward_simplex(qf1_raw)
            qf2, _ = SimplexFBMath.forward_simplex(qf2_raw)
        else:
            qf1, qf2 = qf1_raw, qf2_raw
        q1 = (qf1 * z).sum(dim=-1)
        q2 = (qf2 * z).sum(dim=-1)
        act_loss = -torch.min(q1, q2).mean()
        act_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_act.step()

        with torch.no_grad():
            torch._foreach_lerp_(list(self.tfwd.parameters()), list(self.fwd.parameters()), self.tau)
            torch._foreach_lerp_(list(self.tbwd.parameters()), list(self.bwd.parameters()), self.tau)

        if log_diag:
            diag["act_q"] = float(torch.min(q1, q2).mean().item())
        return diag

    @torch.no_grad()
    def compute_b_matrix(self, obs_M: np.ndarray) -> torch.Tensor:
        self.bwd.eval()
        chunks = []
        for i in range(0, obs_M.shape[0], 10_000):
            x = torch.from_numpy(obs_M[i:i + 10_000]).to(self.device, dtype=torch.float32)
            chunks.append(self.bwd(x))
        self.bwd.train()
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def diagnose_representation(
        self,
        domain: str,
        obs_M: np.ndarray,
        rewards_by_task: Dict[str, np.ndarray],
    ) -> Tuple[dict, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Step 1a zero-cost deep representation & reward projection R^2(r, B) audit on M=50,000 states."""
        raw_b = self.compute_b_matrix(obs_M)  # [M, d]
        M, d = raw_b.shape
        tasks = DOMAIN_TASKS[domain]

        if self.is_simplex:
            b_clip = soft_clip_logits(raw_b, clip_val=self.clip_val)
            log_P = F.log_softmax(b_clip, dim=0)  # [M, d]
            P_M = torch.exp(log_P)
            B_feat = float(M) * P_M  # exact empirical density ratio B_k(s') = M * P_k(s'), E_M[B_k]=1

            # Prototype spatial coverage telemetry
            w_s = F.softmax(log_P, dim=-1)  # [M, d] per-state normalized responsibilities
            ent_s = -(w_s * torch.log(w_s.clamp_min(1e-12))).sum(dim=-1)
            eff_proto_state = float(torch.exp(ent_s).mean().item())

            w_m = w_s.mean(dim=0).clamp_min(1e-12)
            eff_proto_marg = float(torch.exp(-(w_m * torch.log(w_m)).sum()).item())
            argmax_proto = torch.argmax(w_s, dim=-1)
            n_unique_argmax = int(torch.unique(argmax_proto).numel())

            # Bhattacharyya Gram matrix on M states (exact!)
            U = torch.exp(0.5 * log_P).T  # [d, M]
            G = torch.matmul(U, U.T)  # [d, d]
            off = ~torch.eye(d, dtype=torch.bool, device=G.device)
            mean_bhatt_off = float(G[off].mean().item())
            frac_bhatt_gt05 = float((G[off] > 0.5).float().mean().item())

            proto_stats = {
                "eff_proto_state": round(eff_proto_state, 3),
                "eff_proto_marg": round(eff_proto_marg, 3),
                "n_unique_argmax": n_unique_argmax,
                "mean_bhatt_offdiag": round(mean_bhatt_off, 4),
                "frac_bhatt_gt_0.5": round(frac_bhatt_gt05, 4),
            }
        else:
            B_feat = raw_b
            # Effective rank of signed B covariance
            Bc = B_feat - B_feat.mean(dim=0, keepdim=True)
            cov = (Bc.T @ Bc) / float(M)
            eigvals = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
            p_eig = eigvals / eigvals.sum()
            eff_rank = float(torch.exp(-(p_eig * torch.log(p_eig)).sum()).item())
            proto_stats = {
                "signed_B_eff_rank": round(eff_rank, 3),
                "signed_B_cov_diag_mean": round(float(cov.diag().mean().item()), 4),
            }

        # Linear least-squares projection R^2(r, B) + zero-shot recall on top-1% target states
        # Add intercept column so R^2 measures pure variance explained in span(1, B)
        Bc = B_feat - B_feat.mean(dim=0, keepdim=True)
        # Normal equations with tiny ridge 1e-4 for numerical stability in FP64
        Bc64 = Bc.to(torch.float64)
        gram64 = (Bc64.T @ Bc64) / float(M) + 1e-4 * torch.eye(d, dtype=torch.float64, device=self.device)

        per_task_diag = {}
        z_std_dict: Dict[str, torch.Tensor] = {}
        z_ridge_dict: Dict[str, torch.Tensor] = {}

        for t in tasks:
            r_t = torch.from_numpy(rewards_by_task[t]).to(self.device, dtype=torch.float32)
            r_c = r_t - r_t.mean()
            var_r = float((r_c.pow(2).mean()).item())

            # 1) Best linear projection in span(1, B)
            rhs64 = (Bc64.T @ r_c.to(torch.float64)) / float(M)
            w_ols = torch.linalg.solve(gram64, rhs64).to(torch.float32)
            r_hat_ols = Bc @ w_ols
            mse_ols = float(((r_c - r_hat_ols).pow(2).mean()).item())
            r2_ols = max(-1.0, 1.0 - mse_ols / max(var_r, 1e-12))

            # 2) Standard zero-shot inferred z
            if self.is_simplex:
                _, z_std = SimplexFBMath.infer_z_from_rewards(raw_b, r_t, clip_val=self.clip_val)
                z_ridge = project_zero_mean_sphere(w_ols)
            else:
                z_std = project_sphere(torch.matmul(r_t, raw_b) / float(M))
                z_ridge = project_sphere(w_ols)

            z_std_dict[t] = z_std
            z_ridge_dict[t] = z_ridge

            # 3) Zero-shot score correlation & top-1% target recall
            pred_std = (B_feat @ z_std)
            pred_std_c = pred_std - pred_std.mean()
            corr_std = float(
                ((pred_std_c * r_c).mean() / (pred_std_c.std().clamp_min(1e-12) * r_c.std().clamp_min(1e-12))).item()
            )
            k_top = max(1, M // 100)
            true_top = torch.topk(r_t, k_top).indices
            pred_top_std = torch.topk(pred_std, k_top).indices
            pred_top_ols = torch.topk(r_hat_ols, k_top).indices
            true_mask = torch.zeros(M, dtype=torch.bool, device=self.device)
            true_mask[true_top] = True
            recall_std = float(true_mask[pred_top_std].float().mean().item())
            recall_ols = float(true_mask[pred_top_ols].float().mean().item())

            # Prototype concentration on true top-1% target states (Simplex only)
            extra = {}
            if self.is_simplex:
                w_target = w_s[true_top].mean(dim=0)
                w_bg = w_s[~true_mask].mean(dim=0)
                # TV distance between target-state prototype distribution and background
                tv_target_bg = float(0.5 * (w_target - w_bg).abs().sum().item())
                extra["tv_target_vs_bg"] = round(tv_target_bg, 4)

            per_task_diag[t] = {
                "r2_linear_B": round(r2_ols, 4),
                "corr_zs_std": round(corr_std, 4),
                "top1pct_recall_zs_std": round(recall_std, 4),
                "top1pct_recall_ols": round(recall_ols, 4),
                **extra,
            }

        # Pairwise cosine similarity across the 4 task z vectors
        zs_mat = torch.stack([F.normalize(z_std_dict[t], dim=0) for t in tasks], dim=0)
        cos_mat = zs_mat @ zs_mat.T
        off4 = ~torch.eye(len(tasks), dtype=torch.bool, device=cos_mat.device)
        mean_task_cos = float(cos_mat[off4].mean().item())

        report = {
            "proto_stats": proto_stats,
            "mean_r2_linear_B": round(float(np.mean([v["r2_linear_B"] for v in per_task_diag.values()])), 4),
            "mean_corr_zs_std": round(float(np.mean([v["corr_zs_std"] for v in per_task_diag.values()])), 4),
            "mean_top1pct_recall_zs_std": round(float(np.mean([v["top1pct_recall_zs_std"] for v in per_task_diag.values()])), 4),
            "mean_top1pct_recall_ols": round(float(np.mean([v["top1pct_recall_ols"] for v in per_task_diag.values()])), 4),
            "task_z_pairwise_cos": round(mean_task_cos, 4),
            "per_task": per_task_diag,
        }
        return report, z_std_dict, z_ridge_dict

    @torch.no_grad()
    def eval_with_z(self, domain: str, z_by_task: Dict[str, torch.Tensor],
                    num_episodes: int = 30, eval_seed: int = 3101) -> dict:
        self.actor.eval()
        tasks = DOMAIN_TASKS[domain]
        per_task = {}
        all_rets = []
        for t_idx, t in enumerate(tasks):
            z = z_by_task[t].unsqueeze(0)
            env = ExORLEnv(t, seed=eval_seed + t_idx * 100)
            ep_rets = []
            for _ in range(num_episodes):
                obs = env.reset()
                done = False
                ep_r = 0.0
                while not done:
                    obs_t = torch.from_numpy(obs).to(self.device, dtype=torch.float32).unsqueeze(0)
                    a = self.actor(obs_t, z).squeeze(0).cpu().numpy()
                    obs, r, done = env.step(a)
                    ep_r += r
                ep_rets.append(ep_r)
            all_rets.extend(ep_rets)
            per_task[t] = {
                "mean": round(float(np.mean(ep_rets)), 2),
                "iqm": round(compute_iqm(ep_rets), 2),
                "std": round(float(np.std(ep_rets)), 2),
            }
        self.actor.train()
        return {
            "domain_mean": round(float(np.mean([v["mean"] for v in per_task.values()])), 2),
            "domain_iqm": round(compute_iqm(all_rets), 2),
            "num_episodes_per_task": num_episodes,
            "per_task": per_task,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--eval_episodes", type=int, default=30)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    buf = ExORLReplayBuffer.load_or_build_cache("jaco", "rnd", max_transitions=1_000_000)
    gpu_buf = buf.to_gpu_tensors(device)
    obs_M, rewards_by_task = precompute_or_load_inference_labels(
        buf, "jaco", 1_000_000, num_states=50_000, seed=args.seed
    )

    arm_specs = [
        {
            "name": "fb_d50_ref_25k",
            "z_dim": 50, "steps": 25_000, "clip_val": 10.0,
            "lambda_marg": 0.0, "lambda_div": 0.0, "sparse_z_mix": False, "lr_actor": 1e-4,
        },
        {
            "name": "simplex_base_d128_25k",
            "z_dim": 128, "steps": 25_000, "clip_val": 10.0,
            "lambda_marg": 0.0, "lambda_div": 0.0, "sparse_z_mix": False, "lr_actor": 1e-4,
        },
        {
            "name": "simplex_cov_d128_40k",
            "z_dim": 128, "steps": 40_000, "clip_val": 10.0,
            "lambda_marg": 0.5, "lambda_div": 0.05, "sparse_z_mix": False, "lr_actor": 1e-4,
        },
        {
            "name": "simplex_cov_d256_c15_40k",
            "z_dim": 256, "steps": 40_000, "clip_val": 15.0,
            "lambda_marg": 0.5, "lambda_div": 0.05, "sparse_z_mix": False, "lr_actor": 1e-4,
        },
        {
            "name": "simplex_cov_sparsez_d128_40k",
            "z_dim": 128, "steps": 40_000, "clip_val": 12.0,
            "lambda_marg": 0.5, "lambda_div": 0.05, "sparse_z_mix": True, "lr_actor": 3e-4,
        },
    ]

    tier1_harness.assert_arm_parity({
        s["name"]: {
            "action_dim": buf.act_dim, "obs_dim": buf.obs_dim,
            "max_steps": 250, "action_limit": 1.0, "control_hz": 25,
        }
        for s in arm_specs
    })

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "experiment": "AR101-08_stage0b_wave2_jaco_diag",
            "domain": "jaco",
            "max_transitions": 1_000_000,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "strict_fp32": True,
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "arms": {},
        }

    for spec in arm_specs:
        name = spec["name"]
        if name in payload["arms"]:
            print(f"[SKIP] {name} already completed in {out_path}", flush=True)
            continue

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        agent = DiagAgent(
            arm=name, obs_dim=buf.obs_dim, act_dim=buf.act_dim, z_dim=spec["z_dim"],
            device=device, batch_size=args.batch_size,
            clip_val=spec["clip_val"], lambda_marg=spec["lambda_marg"],
            lambda_div=spec["lambda_div"], sparse_z_mix=spec["sparse_z_mix"],
            lr_actor=spec["lr_actor"],
        )

        buf_size = gpu_buf["obs"].shape[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        last_diag: Dict[str, float] = {}
        for step in range(1, spec["steps"] + 1):
            idx = torch.randint(0, buf_size, (args.batch_size,), device=device)
            want_diag = (step == spec["steps"]) or (step % 10_000 == 0)
            d_step = agent.train_step(
                gpu_buf["obs"][idx], gpu_buf["action"][idx],
                gpu_buf["next_obs"][idx], gpu_buf["discount"][idx],
                log_diag=want_diag,
            )
            if want_diag:
                last_diag = d_step
                if step % 20_000 == 0 or step == spec["steps"]:
                    torch.cuda.synchronize()
                    sps_now = step / max(time.perf_counter() - t0, 1e-6)
                    print(f"[{name}] step={step}/{spec['steps']} sps={sps_now:.1f} diag={ {k: round(v, 4) for k, v in last_diag.items()} }", flush=True)

        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        sps = spec["steps"] / max(wall_s, 1e-6)

        rep_diag, z_std, z_ridge = agent.diagnose_representation("jaco", obs_M, rewards_by_task)
        ev_std = agent.eval_with_z("jaco", z_std, num_episodes=args.eval_episodes, eval_seed=3000 + args.seed)
        ev_ridge = agent.eval_with_z("jaco", z_ridge, num_episodes=args.eval_episodes, eval_seed=3000 + args.seed)

        payload["arms"][name] = {
            "spec": spec,
            "train_wall_s": round(wall_s, 2),
            "steps_per_sec": round(sps, 2),
            "final_diag": {k: round(v, 5) for k, v in last_diag.items()},
            "rep_diag": rep_diag,
            "eval_zs_std": ev_std,
            "eval_zs_ridge": ev_ridge,
        }
        tmp = out_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, out_path)

        print(
            f"[DONE][{name}] wall={wall_s:.0f}s sps={sps:.1f} | "
            f"R2={rep_diag['mean_r2_linear_B']:.4f} recall1%={rep_diag['mean_top1pct_recall_zs_std']:.4f}/{rep_diag['mean_top1pct_recall_ols']:.4f} "
            f"cos={rep_diag['task_z_pairwise_cos']:.3f} proto={rep_diag['proto_stats']} | "
            f"IQM_std={ev_std['domain_iqm']:.2f} Mean_std={ev_std['domain_mean']:.2f} | "
            f"IQM_ridge={ev_ridge['domain_iqm']:.2f} Mean_ridge={ev_ridge['domain_mean']:.2f}",
            flush=True,
        )

    print("\n=== JACO ROOT-CAUSE DIAGNOSTIC SUMMARY ===", flush=True)
    for k, v in payload["arms"].items():
        rd = v["rep_diag"]
        print(
            f"{k:30s} | R2={rd['mean_r2_linear_B']:.4f} | rec1%={rd['mean_top1pct_recall_zs_std']:.3f}/{rd['mean_top1pct_recall_ols']:.3f} | "
            f"cos={rd['task_z_pairwise_cos']:+.3f} | IQM={v['eval_zs_std']['domain_iqm']:5.2f} (ridge={v['eval_zs_ridge']['domain_iqm']:5.2f}) | "
            f"Mean={v['eval_zs_std']['domain_mean']:5.2f} (ridge={v['eval_zs_ridge']['domain_mean']:5.2f}) | {rd['proto_stats']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
