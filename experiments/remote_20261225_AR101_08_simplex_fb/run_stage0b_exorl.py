#!/usr/bin/env python3
"""
Stage-0b Funnel Wave 1: ExORL Offline Zero-Shot RL Crucible for AR101-08 (Simplex-FB).

Strictly complies with all Review #44 P0/P1 patches & Leader Stage-0b ruling:
  - Strict IEEE FP32 (allow_tf32=False), zero AMP/bf16/fp16.
  - Strictly excludes point_mass_maze navigation (jaco, walker, quadruped, cheetah only).
  - Official facebookresearch/controllable_agent preprocess=True two-stream ntanh architecture
    across ALL arms, verified via experiments/common/tier1_harness.py assert_arm_parity.
  - Component 3 (Bhattacharyya) removed (lambda_div=0.0) per approved Stage-0a evidence.
  - Disjoint probe_seeds=[101, 202]; Wave 1 runs seed=101 on jaco (RND 1M) & walker (RND 100k).
  - M=50,000 unlabeled states with exact dm_control physics reward relabeling (precomputed once
    per domain and shared identically across all arms), 50 deterministic eval episodes per task.
  - 9-arm steelman matrix on same physical GPU per domain (G12):
      1. FB (d=50)
      2. FB (d=128)  [+ 3. FB-EqualWC (d=128) at 1.25x gradient steps]
      4. VC-FB (d=128, official zero-shot-rl logsumexp CQL + Lagrange alpha)
      5. 1-line Pos-FB (d=128, softplus F, B + off-diag L2)
      6. Normalized-FB (d=128, log-linear softmax_{s^+}(F^T B))
      7. Simplex-FB (no-div, no-OOD, d=128)
      8. Simplex-FB (no-div, Simplex-CQL, d=128)
      9. Simplex-FB (no-div, z-Pess beta=2.0, d=128)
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

# Reuse shared tier1_harness (CRN/Bootstrap/arm-parity) from experiments/common or local src
_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR, _THIS_DIR.parent / "common"]:
    if (_cand / "tier1_harness.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import tier1_harness  # noqa: E402
from exorl_data import DOMAIN_TASKS, ExORLEnv, ExORLReplayBuffer  # noqa: E402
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


def compute_iqm(values: List[float]) -> float:
    """Interquartile Mean (IQM) per Agarwal et al. (rliable) / ExORL standard."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 0.0
    lo = int(math.floor(0.25 * n))
    hi = int(math.ceil(0.75 * n))
    if hi <= lo:
        return float(arr.mean())
    return float(arr[lo:hi].mean())


def precompute_or_load_inference_labels(
    buf: ExORLReplayBuffer,
    domain: str,
    max_transitions: int,
    num_states: int = 50_000,
    seed: int = 101,
    cache_dir: str = "/root/autodl-tmp/qll/exorl",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Precompute M=50,000 exact dm_control physics rewards for all 4 tasks of a domain once."""
    tasks = DOMAIN_TASKS[domain]
    cache_path = Path(cache_dir) / f"infer_labels_{domain}_{max_transitions}_M{num_states}_s{seed}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        obs_M = d["obs_M"].astype(np.float32)
        rewards_by_task = {t: d[f"r_{t}"].astype(np.float32) for t in tasks}
        return obs_M, rewards_by_task

    rng = np.random.default_rng(seed)
    actual_M = min(num_states, buf.size)
    idx = rng.choice(buf.size, size=actual_M, replace=False)
    obs_M = np.ascontiguousarray(buf.next_obs[idx], dtype=np.float32)
    phys_M = buf.next_physics[idx]

    rewards_by_task: Dict[str, np.ndarray] = {}
    t0 = time.time()
    for t in tasks:
        env = ExORLEnv(t, seed=seed)
        rs = np.empty((actual_M,), dtype=np.float32)
        for i in range(actual_M):
            rs[i] = env.reward_from_physics(phys_M[i])
        rewards_by_task[t] = rs
        print(
            f"[InferCache] {t:26s} M={actual_M} mean={rs.mean():.4f} max={rs.max():.4f} "
            f"p99={np.quantile(rs, 0.99):.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    save_dict = {"obs_M": obs_M}
    for t, rs in rewards_by_task.items():
        save_dict[f"r_{t}"] = rs
    tmp_path = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp_path, **save_dict)
    os.replace(tmp_path, cache_path)
    return obs_M, rewards_by_task


class ZeroShotAgent:
    """Unified official controllable_agent preprocess=True trainer for all 9 Stage-0b arms."""

    def __init__(
        self,
        arm: str,
        obs_dim: int,
        act_dim: int,
        z_dim: int,
        device: torch.device,
        batch_size: int = 512,
        gamma: float = 0.98,
        lr: float = 1e-4,
        tau: float = 0.01,
        ortho_coef: float = 1.0,
        z_mix_ratio: float = 0.5,
        stddev_train: float = 0.2,
        stddev_clip: float = 0.3,
        alpha_ood: float = 0.05,
        z_pess_beta: float = 2.0,
    ) -> None:
        self.arm = arm
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.device = device
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.ortho_coef = ortho_coef
        self.z_mix_ratio = z_mix_ratio
        self.stddev_train = stddev_train
        self.stddev_clip = stddev_clip
        self.alpha_ood = alpha_ood
        self.z_pess_beta = z_pess_beta

        self.is_simplex = arm.startswith("simplex_fb")
        self.is_pos = arm == "pos_fb_d128"
        self.is_norm = arm == "norm_fb_d128"
        self.is_vcfb = arm == "vc_fb_d128"

        self.fwd = TwinForwardNet(obs_dim, act_dim, z_dim, hidden_dim=1024, feature_dim=512, preprocess=True).to(device)
        self.bwd = BackwardNet(obs_dim, z_dim, hidden_dim=512, norm_l2=(not self.is_simplex and not self.is_pos)).to(device)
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
        self.opt_act = torch.optim.Adam(self.actor.parameters(), lr=lr)

        # Official VC-FB (2309.15178) Lagrange multiplier
        self.vc_log_alpha = torch.zeros(1, device=device, dtype=torch.float32, requires_grad=True)
        self.opt_vc_alpha = torch.optim.Adam([self.vc_log_alpha], lr=lr)
        self.vc_target_penalty = 50.0

        self.eye_B = torch.eye(batch_size, dtype=torch.float32, device=device)
        self.off_w_B = 1.0 - self.eye_B
        self.inv_off_B = 1.0 / float(batch_size * (batch_size - 1))

    def _sample_z_batch(self, obs_for_mix: torch.Tensor) -> torch.Tensor:
        B = obs_for_mix.shape[0]
        if self.is_simplex:
            z = sample_zero_mean_sphere(B, self.z_dim, self.device)
        else:
            z = sample_sphere(B, self.z_dim, self.device)

        n_mix = int(round(B * self.z_mix_ratio))
        if n_mix > 0:
            with torch.no_grad():
                perm = torch.randperm(B, device=self.device)[:n_mix]
                s_mix = obs_for_mix[perm]
                if self.is_simplex:
                    raw_b = self.bwd(s_mix)
                    b_clip = soft_clip_logits(raw_b, clip_val=10.0)
                    log_B = b_clip - self.lz_ema.log_z.detach().unsqueeze(0)
                    B_mix = torch.exp(log_B)
                    mix_z = project_zero_mean_sphere(B_mix)
                elif self.is_pos:
                    B_mix = F.softplus(self.bwd(s_mix))
                    mix_z = project_sphere(B_mix)
                else:
                    B_mix = self.bwd(s_mix)
                    mix_z = project_sphere(B_mix)
            # Batch rows are i.i.d. random transitions, so replacing the first n_mix rows is exact & zero-sync
            z[:n_mix] = mix_z
        return z

    def _sample_noisy_action(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        mu = self.actor(obs, z)
        noise = torch.randn_like(mu) * self.stddev_train
        noise = noise.clamp(-self.stddev_clip, self.stddev_clip)
        return (mu + noise).clamp(-1.0, 1.0)

    def train_step(self, obs: torch.Tensor, act: torch.Tensor, nobs: torch.Tensor,
                   disc: torch.Tensor, log_diag: bool = False) -> Dict[str, float]:
        B = obs.shape[0]
        z = self._sample_z_batch(nobs)
        discount = (self.gamma * disc).unsqueeze(-1)  # [B, 1]

        with torch.no_grad():
            next_act = self._sample_noisy_action(nobs, z)
            tf1_raw, tf2_raw = self.tfwd(nobs, next_act, z)
            tb_raw = self.tbwd(nobs)

        self.opt_fb.zero_grad(set_to_none=True)
        diag_metrics: Dict[str, float] = {}

        if self.is_simplex:
            use_ood = self.arm in ("simplex_fb_cql", "simplex_fb_zpess")
            if use_ood:
                # 50% uniform random OOD + 50% detached policy actions (B//2 total -> ~1.15x wallclock)
                n_rand = B // 4
                n_pi = B // 4
                n_ood = n_rand + n_pi
                with torch.no_grad():
                    a_rand = torch.empty((n_rand, self.act_dim), device=self.device, dtype=torch.float32).uniform_(-1.0, 1.0)
                    a_pi = self._sample_noisy_action(obs[n_rand:n_ood], z[n_rand:n_ood])
                    a_ood = torch.cat([a_rand, a_pi], dim=0)
                obs_cat = torch.cat([obs, obs[:n_ood]], dim=0)
                act_cat = torch.cat([act, a_ood], dim=0)
                z_cat = torch.cat([z, z[:n_ood]], dim=0)
                f1_cat, f2_cat = self.fwd(obs_cat, act_cat, z_cat)
                f1_raw, fo1_raw = f1_cat[:B], f1_cat[B:]
                f2_raw, fo2_raw = f2_cat[:B], f2_cat[B:]
            else:
                f1_raw, f2_raw = self.fwd(obs, act, z)

            raw_b = self.bwd(nobs)
            F1, lF1 = SimplexFBMath.forward_simplex(f1_raw)
            F2, lF2 = SimplexFBMath.forward_simplex(f2_raw)
            b_clip = soft_clip_logits(raw_b, clip_val=10.0)
            lz = self.lz_ema.update(b_clip)
            B_e, lB_e, _ = SimplexFBMath.backward_ema_basis(raw_b, lz, clip_val=10.0)

            with torch.no_grad():
                tF1, _ = SimplexFBMath.forward_simplex(tf1_raw)
                tF2, _ = SimplexFBMath.forward_simplex(tf2_raw)
                tb_clip = soft_clip_logits(tb_raw, clip_val=10.0)
                tlz = self.lz_tgt.update(tb_clip)
                tB_e, _, _ = SimplexFBMath.backward_ema_basis(tb_raw, tlz, clip_val=10.0)

            breg = SimplexFBMath.bregman_kl_bellman_loss(
                F1, lF1, F2, lF2, B_e, lB_e, tF1, tF2, tB_e, gamma=self.gamma
            )
            # Component 3 removed (lambda_div=0.0 per Stage-0a ruling); tiny 1e-4 logit centering
            loss = breg["loss"] + 1e-4 * raw_b.pow(2).mean()

            if self.arm == "simplex_fb_cql":
                ood_l = 0.5 * (
                    SimplexFBMath.ood_simplex_cql_loss(fo1_raw, z[:n_ood])
                    + SimplexFBMath.ood_simplex_cql_loss(fo2_raw, z[:n_ood])
                )
                loss = loss + self.alpha_ood * ood_l
                if log_diag:
                    diag_metrics["ood_loss"] = float(ood_l.item())
            elif self.arm == "simplex_fb_zpess":
                ood_l = 0.5 * (
                    SimplexFBMath.ood_antipodal_pessimism_kl(fo1_raw, z[:n_ood], beta=self.z_pess_beta)
                    + SimplexFBMath.ood_antipodal_pessimism_kl(fo2_raw, z[:n_ood], beta=self.z_pess_beta)
                )
                loss = loss + self.alpha_ood * ood_l
                if log_diag:
                    diag_metrics["ood_loss"] = float(ood_l.item())

            if log_diag:
                with torch.no_grad():
                    diag_metrics["fb_loss"] = float(breg["loss"].item())
                    diag_metrics["mean_m_off"] = float(breg["mean_m_off"].item())
                    diag_metrics["neg_mass"] = 0.0
                    diag_metrics["H_F_ratio"] = float(SimplexFBMath.simplex_entropy_ratio(F1).item())
                    P_s = torch.exp(lB_e).clamp_min(1e-12)
                    w = P_s / P_s.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    diag_metrics["eff_proto"] = float(torch.exp(-(w * torch.log(w.clamp_min(1e-12))).sum(-1)).mean().item())

        elif self.is_norm:
            f1_raw, f2_raw = self.fwd(obs, act, z)
            b_vec = self.bwd(nobs)
            scale = 1.0 / math.sqrt(self.z_dim)
            l1 = (f1_raw @ b_vec.T) * scale
            l2 = (f2_raw @ b_vec.T) * scale
            with torch.no_grad():
                pb = 0.5 * (F.softmax((tf1_raw @ tb_raw.T) * scale, dim=-1)
                            + F.softmax((tf2_raw @ tb_raw.T) * scale, dim=-1))
                qt = (1.0 - self.gamma) * self.eye_B + self.gamma * pb
            loss = -0.5 * ((qt * F.log_softmax(l1, dim=-1)).sum(-1).mean()
                           + (qt * F.log_softmax(l2, dim=-1)).sum(-1).mean())
            if log_diag:
                with torch.no_grad():
                    diag_metrics["fb_loss"] = float(loss.item())
                    diag_metrics["neg_mass"] = 0.0

        else:
            # Official FB, Pos-FB, VC-FB
            f1_raw, f2_raw = self.fwd(obs, act, z)
            b_vec = self.bwd(nobs)
            if self.is_pos:
                f1 = F.softplus(f1_raw)
                f2 = F.softplus(f2_raw)
                b_pos = F.softplus(b_vec)
                b_vec = b_pos * (math.sqrt(self.z_dim) / b_pos.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                with torch.no_grad():
                    tf1 = F.softplus(tf1_raw)
                    tf2 = F.softplus(tf2_raw)
                    tb_pos = F.softplus(tb_raw)
                    tb_vec = tb_pos * (math.sqrt(self.z_dim) / tb_pos.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            else:
                f1, f2 = f1_raw, f2_raw
                tb_vec = tb_raw

            M1 = f1 @ b_vec.T
            M2 = f2 @ b_vec.T
            with torch.no_grad():
                tM = torch.min(tf1 @ tb_vec.T, tf2 @ tb_vec.T) if self.is_pos else torch.min(tf1_raw @ tb_vec.T, tf2_raw @ tb_vec.T)
            fb_off = 0.5 * (((M1 - discount * tM).pow(2) * self.off_w_B).sum() * self.inv_off_B
                            + ((M2 - discount * tM).pow(2) * self.off_w_B).sum() * self.inv_off_B)
            fb_diag = -(M1.diag().mean() + M2.diag().mean())
            Cov = b_vec @ b_vec.T
            orth = (Cov.pow(2) * self.off_w_B).sum() * self.inv_off_B - 2.0 * Cov.diag().mean()
            loss = fb_off + fb_diag + self.ortho_coef * orth

            if self.is_vcfb:
                # Official VC-FB (2309.15178): 4 uniform OOD + 2 actor current + 2 ID = 8 samples
                n_u, n_p = 4, 2
                with torch.no_grad():
                    obs_u = obs.repeat(n_u, 1)
                    z_u = z.repeat(n_u, 1)
                    a_u = torch.empty((n_u * B, self.act_dim), device=self.device, dtype=torch.float32).uniform_(-1.0, 1.0)
                    obs_p = obs.repeat(n_p, 1)
                    z_p = z.repeat(n_p, 1)
                    a_p = self._sample_noisy_action(obs_p, z_p)
                fu1, fu2 = self.fwd(obs_u, a_u, z_u)
                fp1, fp2 = self.fwd(obs_p, a_p, z_p)
                fid1 = f1.repeat(n_p, 1)
                fid2 = f2.repeat(n_p, 1)
                cat_f1 = torch.cat([fu1, fp1, fid1], dim=0)
                cat_f2 = torch.cat([fu2, fp2, fid2], dim=0)
                z_rep = z.repeat(n_u + 2 * n_p, 1)
                cql_q1 = (cat_f1 * z_rep).sum(-1).reshape(n_u + 2 * n_p, B)
                cql_q2 = (cat_f2 * z_rep).sum(-1).reshape(n_u + 2 * n_p, B)
                cql_lse = torch.logsumexp(cql_q1, dim=0).mean() + torch.logsumexp(cql_q2, dim=0).mean()
                q1_id = (f1 * z).sum(-1)
                q2_id = (f2 * z).sum(-1)
                cql_pen = cql_lse - (q1_id + q2_id).mean()

                alpha = torch.clamp(self.vc_log_alpha.exp(), min=0.0, max=1e4)
                alpha_loss = -0.5 * alpha * (cql_pen.detach() - self.vc_target_penalty)
                self.opt_vc_alpha.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self.opt_vc_alpha.step()
                alpha_val = torch.clamp(self.vc_log_alpha.exp(), min=0.0, max=1e4).detach()
                loss = loss + alpha_val * cql_pen
                if log_diag:
                    diag_metrics["vc_alpha"] = float(alpha_val.item())
                    diag_metrics["vc_pen"] = float(cql_pen.item())

            if log_diag:
                with torch.no_grad():
                    diag_metrics["fb_loss"] = float((fb_off + fb_diag).item())
                    diag_metrics["neg_mass"] = float(torch.clamp(-M1, min=0.0).mean().item())

        loss.backward()
        fb_params = list(self.fwd.parameters()) + list(self.bwd.parameters())
        if self.is_vcfb:
            torch.nn.utils.clip_grad_value_(fb_params, 1.0)
        else:
            torch.nn.utils.clip_grad_norm_(fb_params, 10.0)
        self.opt_fb.step()

        # Actor update (identical across all arms)
        self.opt_act.zero_grad(set_to_none=True)
        pi_a = self._sample_noisy_action(obs, z)
        qf1_raw, qf2_raw = self.fwd(obs, pi_a, z)
        if self.is_simplex:
            qf1, _ = SimplexFBMath.forward_simplex(qf1_raw)
            qf2, _ = SimplexFBMath.forward_simplex(qf2_raw)
        elif self.is_pos:
            qf1, qf2 = F.softplus(qf1_raw), F.softplus(qf2_raw)
        else:
            qf1, qf2 = qf1_raw, qf2_raw
        q1 = (qf1 * z).sum(dim=-1)
        q2 = (qf2 * z).sum(dim=-1)
        act_loss = -torch.min(q1, q2).mean()
        act_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_act.step()

        # Soft EMA update for target networks (fused foreach_lerp_, bit-identical IEEE FP32)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.tfwd.parameters()), list(self.fwd.parameters()), self.tau)
            torch._foreach_lerp_(list(self.tbwd.parameters()), list(self.bwd.parameters()), self.tau)

        if log_diag:
            diag_metrics["act_q"] = float(torch.min(q1, q2).mean().item())
        return diag_metrics

    @torch.no_grad()
    def infer_z(self, obs_M: np.ndarray, rewards_M: np.ndarray) -> torch.Tensor:
        """Exact O(1) zero-shot task inference on M=50,000 states."""
        chunk = 10_000
        b_chunks = []
        for i in range(0, obs_M.shape[0], chunk):
            x = torch.from_numpy(obs_M[i:i + chunk]).to(self.device, dtype=torch.float32)
            b_chunks.append(self.bwd(x))
        b_all = torch.cat(b_chunks, dim=0)
        r_t = torch.from_numpy(rewards_M).to(self.device, dtype=torch.float32)

        if self.is_simplex:
            _, z_sphere = SimplexFBMath.infer_z_from_rewards(b_all, r_t, clip_val=10.0)
            return z_sphere
        elif self.is_pos:
            B_pos = F.softplus(b_all)
            B_pos = B_pos * (math.sqrt(self.z_dim) / B_pos.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            z = torch.matmul(r_t, B_pos) / float(r_t.shape[0])
            return project_sphere(z)
        else:
            z = torch.matmul(r_t, b_all) / float(r_t.shape[0])
            return project_sphere(z)

    @torch.no_grad()
    def eval_domain(
        self,
        domain: str,
        obs_M: np.ndarray,
        rewards_by_task: Dict[str, np.ndarray],
        num_episodes: int = 50,
        eval_seed: int = 1000,
    ) -> dict:
        self.actor.eval()
        self.bwd.eval()
        tasks = DOMAIN_TASKS[domain]
        per_task: Dict[str, dict] = {}
        all_returns: List[float] = []

        for t_idx, task_name in enumerate(tasks):
            z = self.infer_z(obs_M, rewards_by_task[task_name]).unsqueeze(0)
            env = ExORLEnv(task_name, seed=eval_seed + t_idx * 100)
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
            all_returns.extend(ep_rets)
            per_task[task_name] = {
                "mean": round(float(np.mean(ep_rets)), 2),
                "std": round(float(np.std(ep_rets)), 2),
                "iqm": round(compute_iqm(ep_rets), 2),
                "median": round(float(np.median(ep_rets)), 2),
                "min": round(float(np.min(ep_rets)), 2),
                "max": round(float(np.max(ep_rets)), 2),
                "episodes": [round(float(x), 2) for x in ep_rets],
            }

        self.actor.train()
        self.bwd.train()
        return {
            "domain_mean": round(float(np.mean([v["mean"] for v in per_task.values()])), 2),
            "domain_iqm": round(compute_iqm(all_returns), 2),
            "num_episodes_per_task": num_episodes,
            "per_task": per_task,
        }


def run_arm(
    arm: str,
    domain: str,
    gpu_buf: Dict[str, torch.Tensor],
    obs_dim: int,
    act_dim: int,
    obs_M: np.ndarray,
    rewards_by_task: Dict[str, np.ndarray],
    num_steps: int,
    equalwc_steps: Optional[int],
    eval_every: int,
    eval_episodes_mid: int,
    eval_episodes_final: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    save_ckpt_dir: Optional[str] = None,
) -> Dict[str, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    z_dim = 50 if arm == "fb_d50" else 128

    agent = ZeroShotAgent(
        arm=arm, obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim,
        device=device, batch_size=batch_size,
    )
    buf_size = gpu_buf["obs"].shape[0]
    total_steps = equalwc_steps if equalwc_steps is not None else num_steps

    curve = []
    t_train_start = time.perf_counter()
    train_wall_s = 0.0
    last_metrics: Dict[str, float] = {}
    results_out: Dict[str, dict] = {}

    torch.cuda.synchronize()
    t_seg_start = time.perf_counter()
    for step in range(1, total_steps + 1):
        want_mid = eval_every > 0 and (step % eval_every == 0) and step != num_steps and step != total_steps
        want_diag = want_mid or (step == num_steps) or (equalwc_steps is not None and step == equalwc_steps)
        idx = torch.randint(0, buf_size, (batch_size,), device=device)
        step_metrics = agent.train_step(
            gpu_buf["obs"][idx], gpu_buf["action"][idx],
            gpu_buf["next_obs"][idx], gpu_buf["discount"][idx],
            log_diag=want_diag,
        )
        if want_diag:
            torch.cuda.synchronize()
            train_wall_s += time.perf_counter() - t_seg_start
            last_metrics = step_metrics

        if want_mid:
            ev = agent.eval_domain(domain, obs_M, rewards_by_task, num_episodes=eval_episodes_mid, eval_seed=2000 + seed)
            sps = step / max(train_wall_s, 1e-6)
            rec = {"step": step, "steps_per_sec": round(sps, 2), "domain_iqm": ev["domain_iqm"],
                   "domain_mean": ev["domain_mean"], "diag": {k: round(v, 4) for k, v in last_metrics.items()}}
            curve.append(rec)
            print(
                f"[{domain}][{arm}] step={step:6d}/{total_steps} sps={sps:6.1f} "
                f"IQM={ev['domain_iqm']:6.2f} Mean={ev['domain_mean']:6.2f} diag={rec['diag']}",
                flush=True,
            )
            torch.cuda.synchronize()
            t_seg_start = time.perf_counter()

        if step == num_steps:
            sps = step / max(train_wall_s, 1e-6)
            ev_final = agent.eval_domain(domain, obs_M, rewards_by_task, num_episodes=eval_episodes_final, eval_seed=3000 + seed)
            results_out[arm] = {
                "arm": arm,
                "z_dim": z_dim,
                "seed": seed,
                "num_steps": step,
                "batch_size": batch_size,
                "train_wall_s": round(train_wall_s, 2),
                "steps_per_sec": round(sps, 2),
                "final_diag": {k: round(v, 5) for k, v in last_metrics.items()},
                "eval_final": ev_final,
                "learning_curve": list(curve),
            }
            print(
                f"[FINAL][{domain}][{arm}] steps={step} sps={sps:.2f} wall={train_wall_s:.1f}s "
                f"IQM={ev_final['domain_iqm']:.2f} Mean={ev_final['domain_mean']:.2f} "
                f"tasks={ {k: v['mean'] for k, v in ev_final['per_task'].items()} }",
                flush=True,
            )
            if save_ckpt_dir and arm in ("simplex_fb_no_ood", "fb_d128"):
                ckpt_dir = Path(save_ckpt_dir)
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_path = ckpt_dir / f"{domain}_{arm}_s{seed}_step{step}.pt"
                torch.save(
                    {
                        "arm": arm,
                        "domain": domain,
                        "seed": seed,
                        "step": step,
                        "z_dim": z_dim,
                        "obs_dim": obs_dim,
                        "act_dim": act_dim,
                        "domain_iqm": ev_final["domain_iqm"],
                        "domain_mean": ev_final["domain_mean"],
                        "fwd": agent.fwd.state_dict(),
                        "bwd": agent.bwd.state_dict(),
                        "actor": agent.actor.state_dict(),
                        "lz_ema": agent.lz_ema.state_dict(),
                    },
                    ckpt_path,
                )
                results_out[arm]["checkpoint_path"] = str(ckpt_path)
            torch.cuda.synchronize()
            t_seg_start = time.perf_counter()

        if equalwc_steps is not None and step == equalwc_steps:
            sps = step / max(train_wall_s, 1e-6)
            ev_eq = agent.eval_domain(domain, obs_M, rewards_by_task, num_episodes=eval_episodes_final, eval_seed=3000 + seed)
            eq_name = "fb_equalwc_d128"
            results_out[eq_name] = {
                "arm": eq_name,
                "z_dim": z_dim,
                "seed": seed,
                "num_steps": step,
                "batch_size": batch_size,
                "train_wall_s": round(train_wall_s, 2),
                "steps_per_sec": round(sps, 2),
                "final_diag": {k: round(v, 5) for k, v in last_metrics.items()},
                "eval_final": ev_eq,
                "learning_curve": list(curve),
            }
            print(
                f"[FINAL][{domain}][{eq_name}] steps={step} sps={sps:.2f} wall={train_wall_s:.1f}s "
                f"IQM={ev_eq['domain_iqm']:.2f} Mean={ev_eq['domain_mean']:.2f} "
                f"tasks={ {k: v['mean'] for k, v in ev_eq['per_task'].items()} }",
                flush=True,
            )

    return results_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["jaco", "walker", "quadruped", "cheetah"])
    ap.add_argument("--max_transitions", type=int, required=True)
    ap.add_argument("--num_steps", type=int, default=200_000)
    ap.add_argument("--equalwc_mult", type=float, default=1.25)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--infer_M", type=int, default=50_000)
    ap.add_argument("--eval_every", type=int, default=50_000)
    ap.add_argument("--eval_episodes_mid", type=int, default=10)
    ap.add_argument("--eval_episodes_final", type=int, default=50)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--arms", nargs="+", default=[
        "fb_d50", "fb_d128", "vc_fb_d128", "pos_fb_d128", "norm_fb_d128",
        "simplex_fb_no_ood", "simplex_fb_cql", "simplex_fb_zpess",
    ])
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--save_ckpt_dir", default="", help="Optional remote dir to save best/final .pt weights (outside git repo).")
    args = ap.parse_args()

    enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load ExORL buffer & pin on GPU
    buf = ExORLReplayBuffer.load_or_build_cache(args.domain, "rnd", max_transitions=args.max_transitions)
    gpu_buf = buf.to_gpu_tensors(device)
    obs_M, rewards_by_task = precompute_or_load_inference_labels(
        buf, args.domain, args.max_transitions, num_states=args.infer_M, seed=args.seed
    )

    # Mandatory 5-key arm parity check via shared tier1_harness before GPU training!
    max_ep_steps = 250 if args.domain == "jaco" else 1000
    arm_cfgs = {
        a: {
            "action_dim": buf.act_dim,
            "obs_dim": buf.obs_dim,
            "max_steps": max_ep_steps,
            "action_limit": 1.0,
            "control_hz": 25 if args.domain == "jaco" else 50,
        }
        for a in args.arms
    }
    tier1_harness.assert_arm_parity(arm_cfgs)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Resume cleanly if partial arms already finished in out_json
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "experiment": "AR101-08_stage0b_exorl_wave1",
            "domain": args.domain,
            "algo": "rnd",
            "max_transitions": args.max_transitions,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "num_steps": args.num_steps,
            "equalwc_mult": args.equalwc_mult,
            "infer_M": int(obs_M.shape[0]),
            "eval_episodes_final": args.eval_episodes_final,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "strict_fp32": True,
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "arms": {},
        }

    for arm in args.arms:
        if arm in payload["arms"] and (arm != "fb_d128" or "fb_equalwc_d128" in payload["arms"]):
            print(f"[SKIP] {arm} already completed in {out_path}", flush=True)
            continue
        eq_steps = int(round(args.num_steps * args.equalwc_mult)) if arm == "fb_d128" else None
        res_dict = run_arm(
            arm=arm, domain=args.domain, gpu_buf=gpu_buf,
            obs_dim=buf.obs_dim, act_dim=buf.act_dim,
            obs_M=obs_M, rewards_by_task=rewards_by_task,
            num_steps=args.num_steps, equalwc_steps=eq_steps,
            eval_every=args.eval_every,
            eval_episodes_mid=args.eval_episodes_mid,
            eval_episodes_final=args.eval_episodes_final,
            batch_size=args.batch_size, seed=args.seed, device=device,
            save_ckpt_dir=(args.save_ckpt_dir or None),
        )
        payload["arms"].update(res_dict)
        # Recompute wallclock ratios vs fb_d128 whenever fb_d128 is present
        if "fb_d128" in payload["arms"]:
            fb_sps = payload["arms"]["fb_d128"]["steps_per_sec"]
            for k, v in payload["arms"].items():
                v["wallclock_ratio_vs_fb128"] = round(fb_sps / max(v["steps_per_sec"], 1e-6), 3)
        tmp_out = out_path.with_suffix(".tmp.json")
        tmp_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_out, out_path)

    print("\n=== STAGE-0B WAVE 1 SUMMARY ===", flush=True)
    for k, v in payload["arms"].items():
        ev = v["eval_final"]
        print(
            f"{k:22s} | IQM={ev['domain_iqm']:6.2f} | Mean={ev['domain_mean']:6.2f} | "
            f"sps={v['steps_per_sec']:6.1f} | ratio={v.get('wallclock_ratio_vs_fb128', 0):.3f}x | "
            f"tasks={ {tk.replace(args.domain + '_', ''): tv['mean'] for tk, tv in ev['per_task'].items()} }",
            flush=True,
        )


if __name__ == "__main__":
    main()
