"""Phase 0a-core Batch 1 (seed=101) End-to-End Runner for AR109-02 (ForkCRN-WM).

Strictly FP32 (torch.float32, allow_tf32=False), same physical GPU (G12),
uniform P0-3 pre-update ReturnEMA across all arms, G8 5-key parity & zero t=0 leakage checks.

Arms:
  - B0_Vanilla: Official R2-Dreamer (G=1, B=1024)
  - Veto1b_BatchLOO: 1-line cross-root batch LOO centering (G=1, B=1024)
  - Veto1c_IndepNoise_GradW_G2: M=512 x G=2 independent RSSM noise + analytic score-norm-weighted
    2-fold cross-fitted hat_beta_t^grad,cf + P0-1 legal repval boot backfill
  - ForkCRN_GradW_G2: M=512 x G=2 shared unimix=0.01 Gumbel-Max CRN + same hat_beta_t^grad,cf
    + P0-1 legal repval boot backfill
  - ForkCRN_CriticDecoupled_M1024_G2 (Breakout): M=1024 x G=2 CRN for actor; critic/repval use
    branch j=0 over all 1024 unique roots (100% Critic ESS, untouched repval)
  - Veto1j_Pathwise_ST_DynamicsGrad (MetaWorld): Dynamics backpropagation (ac_grads=True) through
    straight-through RSSM + reparameterized continuous actor

Records BOTH equal-env-step AND equal-wall-clock evaluation curves + mid/end online probes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/root/qll/ar-exp/AR109-02/inductor_cache")

R2D_ROOT = "/root/qll/ar-exp/AR109-02/r2dreamer"
sys.path.insert(0, R2D_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.common import tier1_harness as _tier1_harness  # noqa: F401
except Exception:
    _tier1_harness = None

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tensordict import TensorDict

import dreamer as dreamer_mod
import envs.atari as atari_mod
import envs.metaworld as mw_mod
import envs.wrappers as wrappers_mod
import networks as networks_mod
import tools
from buffer import Buffer
from forkcrn_core import (
    assert_arm_parity,
    assert_zero_t0_leakage,
    compute_analytic_score_norm_sq,
    compute_cross_fitted_beta,
    imagine_forked,
    patch_r2dreamer_fp32,
    sample_gumbel,
    sample_onehot_gumbel_crn,
)


def patch_return_ema_pre_update() -> None:
    """Audit #61 P0-3: Read pre-update ema_vals for offset/scale BEFORE in-place EMA update.
    Applied identically to ALL arms for strict G8 parity and exact Theorem 1 measurability.
    """
    def _pre_update_call(self, x):
        flat = torch.flatten(x.detach())
        srt, _ = torch.sort(flat)
        n = srt.shape[0]
        pos = self.range.to(srt.dtype) * (n - 1)
        lo = pos.floor().long().clamp_(0, n - 1)
        hi = pos.ceil().long().clamp_(0, n - 1)
        frac = pos - pos.floor()
        x_quantile = srt[lo] + (srt[hi] - srt[lo]) * frac
        # Read scale/offset BEFORE mutating ema_vals (P0-3)
        scale = torch.clip(self.ema_vals[1] - self.ema_vals[0], min=1.0).clone().detach()
        offset = self.ema_vals[0].clone().detach()
        self.ema_vals.copy_(self.alpha * x_quantile.detach() + (1.0 - self.alpha) * self.ema_vals)
        return offset, scale

    networks_mod.ReturnEMA.__call__ = _pre_update_call


class ForkCRNDreamer(dreamer_mod.Dreamer):
    """Unified R2-Dreamer subclass implementing all Phase 0a-core arms cleanly under identical backbone."""

    def __init__(self, config, obs_space, act_space, arm_name: str, compile_mode: str = "reduce-overhead"):
        self.arm_name = str(arm_name)
        self._upd_counter = 0
        # Prevent parent __init__ from compiling before we bind our _cal_grad
        orig_compile = bool(config.compile)
        config.compile = False
        super().__init__(config, obs_space, act_space)
        config.compile = orig_compile
        self._cal_grad_eager = self._cal_grad
        if orig_compile and compile_mode != "none":
            self._cal_grad = torch.compile(self._cal_grad, mode=compile_mode)

    @torch.no_grad()
    def _imagine_fork(self, start_stoch, start_deter, imag_horizon: int, G: int, use_crn: bool):
        M, S, K = start_stoch.shape
        D = start_deter.shape[-1]
        unimix = float(self._frozen_rssm._unimix_ratio)
        stoch = start_stoch.unsqueeze(1).expand(M, G, S, K).reshape(M * G, S, K)
        deter = start_deter.unsqueeze(1).expand(M, G, D).reshape(M * G, D)

        feats = []
        actions = []
        for step in range(imag_horizon):
            feat = self._frozen_rssm.get_feat(stoch, deter)
            action = self._frozen_actor(feat).rsample()
            feats.append(feat)
            actions.append(action)
            if step < imag_horizon - 1:
                deter = self._frozen_rssm._deter_net(stoch, deter, action)
                prior_logit = self._frozen_rssm._img_net(deter)
                if use_crn and G > 1:
                    g = sample_gumbel((M, 1, S, K), device=stoch.device, dtype=torch.float32)
                    g = g.expand(M, G, S, K).reshape(M * G, S, K)
                    stoch = sample_onehot_gumbel_crn(prior_logit, unimix, g)
                else:
                    stoch = self._frozen_rssm.get_dist(prior_logit).rsample()
        return (
            torch.stack(feats, dim=1).reshape(M, G, imag_horizon, -1),
            torch.stack(actions, dim=1).reshape(M, G, imag_horizon, -1),
        )

    def _imagine_pathwise(self, start_stoch, start_deter, imag_horizon: int):
        """Audit #61 P1-5: Straight-through pathwise dynamics backpropagation (ac_grads=True)."""
        stoch, deter = start_stoch, start_deter
        feats = []
        actions = []
        entropies = []
        for step in range(imag_horizon):
            feat = self._frozen_rssm.get_feat(stoch, deter)
            pol = self.actor(feat)  # live actor weights so gradients flow back to actor
            action = pol.rsample()  # reparameterized continuous action
            feats.append(feat)
            actions.append(action)
            entropies.append(pol.entropy())
            if step < imag_horizon - 1:
                # Straight-through categorical RSSM transition through frozen world-model weights
                stoch, deter = self._frozen_rssm.img_step(stoch, deter, action)
        return (
            torch.stack(feats, dim=1),
            torch.stack(actions, dim=1),
            torch.stack(entropies, dim=1),
        )

    def _lambda_return_diff(self, last, term, reward, value, boot, disc, lamb):
        """Differentiable version of _lambda_return (identical arithmetic to parent, without @no_grad)."""
        live = (1.0 - tools.to_f32(term))[:, 1:] * disc
        cont = (1.0 - tools.to_f32(last))[:, 1:] * lamb
        interm = reward[:, 1:] + (1.0 - cont) * live * boot[:, 1:]
        out = [boot[:, -1]]
        for i in reversed(range(live.shape[1])):
            out.append(interm[:, i] + live[:, i] * cont[:, i] * out[-1])
        return torch.stack(list(reversed(out))[:-1], 1)

    def _cal_grad(self, data, initial):
        """Identical world-model & replay-value training to NM512/r2dreamer/dreamer.py,
        with clean per-arm imagination & actor-critic update.
        """
        B, T = data.shape[:2]
        losses = {}
        metrics = {}

        # === 1. World-Model Representation & Dynamics (100% identical to upstream dreamer.py:L395-470) ===
        embed = self.encoder(data)
        post_stoch, post_deter, post_logit = self.rssm.observe(embed, data["action"], initial, data["is_first"])
        _, prior_logit = self.rssm.prior(post_deter)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        losses["dyn"] = torch.mean(dyn_loss)
        losses["rep"] = torch.mean(rep_loss)

        feat = self.rssm.get_feat(post_stoch, post_deter)
        if self.rep_loss == "r2dreamer":
            x1 = self.prj(feat[:, :].reshape(B * T, -1))
            x2 = embed.reshape(B * T, -1).detach()
            x1_norm = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
            x2_norm = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)
            c = torch.mm(x1_norm.T, x2_norm) / (B * T)
            invariance_loss = (torch.diagonal(c) - 1.0).pow(2).sum()
            off_diag_mask = ~torch.eye(x1.shape[-1], dtype=torch.bool, device=x1.device)
            redundancy_loss = c[off_diag_mask].pow(2).sum()
            losses["barlow"] = invariance_loss + self.barlow_lambd * redundancy_loss
        elif self.rep_loss == "dreamer":
            dec_dists = self.decoder(post_stoch, post_deter)
            for k, d in dec_dists.items():
                losses[k] = torch.mean(-d.log_prob(data[k]))
        else:
            raise NotImplementedError(self.rep_loss)

        losses["rew"] = torch.mean(-self.reward(feat).log_prob(tools.to_f32(data["reward"])))
        cont = 1.0 - tools.to_f32(data["is_terminal"])
        losses["con"] = torch.mean(-self.cont(feat).log_prob(cont))

        disc = 1.0 - 1.0 / self.horizon
        H_plus = self.imag_horizon + 1
        H = self.imag_horizon
        arm = self.arm_name

        # === 2. Imagination & Actor-Critic Update ===
        if arm in ("B0_Vanilla", "Veto1b_BatchLOO"):
            start = (
                post_stoch.reshape(-1, *post_stoch.shape[2:]).detach(),
                post_deter.reshape(-1, *post_deter.shape[2:]).detach(),
            )
            imag_feat, imag_action = self._imagine(start, H_plus)
            imag_feat, imag_action = imag_feat.detach(), imag_action.detach()
            imag_reward = self._frozen_reward(imag_feat).mode()
            imag_cont = self._frozen_cont(imag_feat).mean
            imag_value = self._frozen_value(imag_feat).mode()
            imag_slow_value = self._frozen_slow_value(imag_feat).mode()
            weight = torch.cumprod(imag_cont * disc, dim=1)
            ret = self._lambda_return(torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_reward, imag_value, imag_value, disc, self.lamb)
            ret_offset, ret_scale = self.return_ema(ret)
            delta = ret - imag_value[:, :-1]  # (B*T, H, 1)
            if arm == "Veto1b_BatchLOO":
                loo_b = (delta.sum(dim=0, keepdim=True) - delta) / float(delta.shape[0] - 1)
                adv = (delta - loo_b) / ret_scale
            else:
                adv = delta / ret_scale

            policy = self.actor(imag_feat)
            logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
            entropy = policy.entropy()[:, :-1].unsqueeze(-1)
            losses["policy"] = torch.mean(weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy))

            imag_value_dist = self.value(imag_feat)
            tar_padded = torch.cat([ret, 0.0 * ret[:, -1:]], dim=1)
            losses["value"] = torch.mean(
                weight[:, :-1].detach()
                * (-imag_value_dist.log_prob(tar_padded.detach()) - imag_value_dist.log_prob(imag_slow_value.detach()))[:, :-1].unsqueeze(-1)
            )
            boot = ret[:, 0].reshape(B, T, 1)

        elif arm in ("Veto1c_IndepNoise_GradW_G2", "ForkCRN_GradW_G2"):
            # Matched-B = 1024: select M = B * (T//2) = 512 unique roots spanning ALL B episodes via static 0::2 slice
            # (SliceSampler draws uniformly random window starts, so 0::2 is identically distributed, reduces temporal
            # autocorrelation, keeps first B//2 vs last B//2 episodes strictly disjoint for 2-fold CV, and avoids any
            # torch.compile graph break / dynamic slice recompile).
            use_crn = (arm == "ForkCRN_GradW_G2")
            sel_stoch = post_stoch[:, 0::2].detach()  # (B, T//2, S, K)
            sel_deter = post_deter[:, 0::2].detach()  # (B, T//2, D)
            T_sub = sel_stoch.shape[1]
            M = B * T_sub
            G = 2

            imag_feat_mg, imag_act_mg = self._imagine_fork(
                sel_stoch.reshape(M, *sel_stoch.shape[2:]),
                sel_deter.reshape(M, *sel_deter.shape[2:]),
                H_plus, G=G, use_crn=use_crn,
            )
            imag_feat = imag_feat_mg.reshape(M * G, H_plus, -1).detach()
            imag_action = imag_act_mg.reshape(M * G, H_plus, -1).detach()

            imag_reward = self._frozen_reward(imag_feat).mode()
            imag_cont = self._frozen_cont(imag_feat).mean
            imag_value = self._frozen_value(imag_feat).mode()
            imag_slow_value = self._frozen_slow_value(imag_feat).mode()
            weight = torch.cumprod(imag_cont * disc, dim=1)
            ret = self._lambda_return(torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_reward, imag_value, imag_value, disc, self.lamb)
            ret_offset, ret_scale = self.return_ema(ret)

            # Audit #61 P0-2: Analytic score-norm-weighted 2-fold cross-fitted hat_beta_t^grad,cf
            delta_mg = (ret - imag_value[:, :-1])[:, :, 0].reshape(M, G, H)
            w_mg = weight[:, :-1, 0].reshape(M, G, H)
            with torch.no_grad():
                pol_frozen = self._frozen_actor(imag_feat[:, :-1, :])
                sn2 = compute_analytic_score_norm_sq(pol_frozen).reshape(M, G, H)
                w_eff = (w_mg ** 2) * sn2
                beta_cf, loo, rho_hat, _ = compute_cross_fitted_beta(delta_mg, weights=w_eff)
                adv_mg = (delta_mg - beta_cf * loo) / ret_scale
            adv = adv_mg.reshape(M * G, H, 1)

            policy = self.actor(imag_feat)
            logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
            entropy = policy.entropy()[:, :-1].unsqueeze(-1)
            losses["policy"] = torch.mean(weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy))

            imag_value_dist = self.value(imag_feat)
            tar_padded = torch.cat([ret, 0.0 * ret[:, -1:]], dim=1)
            losses["value"] = torch.mean(
                weight[:, :-1].detach()
                * (-imag_value_dist.log_prob(tar_padded.detach()) - imag_value_dist.log_prob(imag_slow_value.detach()))[:, :-1].unsqueeze(-1)
            )

            # Audit #61 P0-1: Legal repval boot backfill (sibling mean for imagined slots, frozen_value for non-imagined slots)
            with torch.no_grad():
                boot_full = self._frozen_value(feat.detach()).mode().clone()  # (B, T, 1)
                ret0_mean = ret[:, 0, 0].reshape(B, T_sub, G).mean(dim=2, keepdim=True)  # (B, T_sub, 1)
                boot_full[:, 0::2, :] = ret0_mean
                boot = boot_full

            metrics["fork/rho_mean"] = torch.mean(rho_hat)
            metrics["fork/beta_t0"] = torch.mean(beta_cf[:, :, 0])
            metrics["fork/beta_t14"] = torch.mean(beta_cf[:, :, -1])

        elif arm == "ForkCRN_CriticDecoupled_M1024_G2":
            # Audit #61 P0-1 Critic-Decoupled variant:
            # All M = B*T = 1024 unique roots get G=2 CRN rollouts (2048 total) for Actor;
            # Critic (losses["value"]) and repval (boot) use ONLY branch j=0 over ALL 1024 unique roots (100% ESS, untouched repval!)
            M = B * T
            G = 2
            imag_feat_mg, imag_act_mg = self._imagine_fork(
                post_stoch.reshape(M, *post_stoch.shape[2:]).detach(),
                post_deter.reshape(M, *post_deter.shape[2:]).detach(),
                H_plus, G=G, use_crn=True,
            )
            imag_feat = imag_feat_mg.reshape(M * G, H_plus, -1).detach()
            imag_action = imag_act_mg.reshape(M * G, H_plus, -1).detach()

            imag_reward = self._frozen_reward(imag_feat).mode()
            imag_cont = self._frozen_cont(imag_feat).mean
            imag_value = self._frozen_value(imag_feat).mode()
            imag_slow_value = self._frozen_slow_value(imag_feat).mode()
            weight = torch.cumprod(imag_cont * disc, dim=1)
            ret = self._lambda_return(torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_reward, imag_value, imag_value, disc, self.lamb)
            ret_offset, ret_scale = self.return_ema(ret)

            delta_mg = (ret - imag_value[:, :-1])[:, :, 0].reshape(M, G, H)
            w_mg = weight[:, :-1, 0].reshape(M, G, H)
            with torch.no_grad():
                pol_frozen = self._frozen_actor(imag_feat[:, :-1, :])
                sn2 = compute_analytic_score_norm_sq(pol_frozen).reshape(M, G, H)
                w_eff = (w_mg ** 2) * sn2
                beta_cf, loo, rho_hat, _ = compute_cross_fitted_beta(delta_mg, weights=w_eff)
                adv_mg = (delta_mg - beta_cf * loo) / ret_scale
            adv = adv_mg.reshape(M * G, H, 1)

            policy = self.actor(imag_feat)
            logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
            entropy = policy.entropy()[:, :-1].unsqueeze(-1)
            losses["policy"] = torch.mean(weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy))

            # Critic & repval strictly on branch j=0 over ALL M=1024 unique roots!
            imag_feat_j0 = imag_feat_mg[:, 0, :, :].detach()  # (M, H_plus, F)
            ret_j0 = ret.reshape(M, G, H, 1)[:, 0, :, :]      # (M, H, 1)
            slow_j0 = imag_slow_value.reshape(M, G, H_plus, 1)[:, 0, :, :]
            weight_j0 = weight.reshape(M, G, H_plus, 1)[:, 0, :, :]

            imag_value_dist = self.value(imag_feat_j0)
            tar_padded = torch.cat([ret_j0, 0.0 * ret_j0[:, -1:]], dim=1)
            losses["value"] = torch.mean(
                weight_j0[:, :-1].detach()
                * (-imag_value_dist.log_prob(tar_padded.detach()) - imag_value_dist.log_prob(slow_j0.detach()))[:, :-1].unsqueeze(-1)
            )
            boot = ret_j0[:, 0].reshape(B, T, 1)

            metrics["fork/rho_mean"] = torch.mean(rho_hat)
            metrics["fork/beta_t0"] = torch.mean(beta_cf[:, :, 0])
            metrics["fork/beta_t14"] = torch.mean(beta_cf[:, :, -1])

        elif arm == "Veto1j_Pathwise_ST_DynamicsGrad":
            # Audit #61 P1-5: Pathwise dynamics backprop (ac_grads=True) through frozen RSSM + reward + cont + value
            start_st = post_stoch.reshape(-1, *post_stoch.shape[2:]).detach()
            start_dt = post_deter.reshape(-1, *post_deter.shape[2:]).detach()
            imag_feat, imag_action, ent_seq = self._imagine_pathwise(start_st, start_dt, H_plus)
            imag_reward = self._frozen_reward(imag_feat).mode()
            imag_cont = self._frozen_cont(imag_feat).mean
            imag_value = self._frozen_value(imag_feat).mode()
            with torch.no_grad():
                imag_slow_value = self._frozen_slow_value(imag_feat.detach()).mode()
            weight = torch.cumprod(imag_cont * disc, dim=1)
            ret = self._lambda_return_diff(
                torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_reward, imag_value, imag_value, disc, self.lamb
            )
            ret_offset, ret_scale = self.return_ema(ret.detach())
            # Pathwise actor objective: maximize normalized lambda-return + entropy
            entropy = ent_seq[:, :-1].unsqueeze(-1)
            losses["policy"] = torch.mean(
                weight[:, :-1].detach() * (-(ret - ret_offset.detach()) / ret_scale.detach() - self.act_entropy * entropy)
            )
            # Critic loss strictly detached from actor pathwise graph
            imag_value_dist = self.value(imag_feat.detach())
            ret_det = ret.detach()
            tar_padded = torch.cat([ret_det, 0.0 * ret_det[:, -1:]], dim=1)
            losses["value"] = torch.mean(
                weight[:, :-1].detach()
                * (-imag_value_dist.log_prob(tar_padded) - imag_value_dist.log_prob(imag_slow_value))[:, :-1].unsqueeze(-1)
            )
            boot = ret_det[:, 0].reshape(B, T, 1)

        else:
            raise ValueError(f"Unknown arm: {arm}")

        # === 3. Replay-based value learning (identical to upstream dreamer.py:L532-558) ===
        last_r = tools.to_f32(data["is_last"])
        term_r = tools.to_f32(data["is_terminal"])
        reward_r = tools.to_f32(data["reward"])
        feat_r = self.rssm.get_feat(post_stoch, post_deter)
        value_r = self._frozen_value(feat_r).mode()
        slow_value_r = self._frozen_slow_value(feat_r).mode()
        weight_r = 1.0 - last_r
        ret_r = self._lambda_return(last_r, term_r, reward_r, value_r, boot, disc, self.lamb)
        ret_r_padded = torch.cat([ret_r, 0.0 * ret_r[:, -1:]], dim=1)
        value_dist_r = self.value(feat_r)
        losses["repval"] = torch.mean(
            weight_r[:, :-1]
            * (-value_dist_r.log_prob(ret_r_padded.detach()) - value_dist_r.log_prob(slow_value_r.detach()))[:, :-1].unsqueeze(-1)
        )

        total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
        total_loss.backward()
        metrics["opt/loss"] = total_loss.detach()
        return (post_stoch, post_deter), metrics

    def update(self, replay_buffer):
        self._upd_counter += 1
        return super().update(replay_buffer)


def make_env(suite: str, task: str, seed: int, sticky: bool = False):
    if suite == "atari":
        e = atari_mod.Atari(
            task, action_repeat=4, size=(64, 64), gray=False, noops=30,
            lives="unused", sticky=sticky, actions="needed", length=108000,
            pooling=2, aggregate="max", resize="pillow", autostart=False,
            clip_reward=False, seed=seed,
        )
        e = wrappers_mod.OneHotAction(e)
        e = wrappers_mod.TimeLimit(e, 108000 // 4)
        return wrappers_mod.Dtype(e)
    elif suite == "metaworld":
        e = mw_mod.MetaWorld(task, action_repeat=2, size=(64, 64), camera="corner2", seed=seed)
        e = wrappers_mod.TimeLimit(e, 500 // 2)
        return wrappers_mod.Dtype(e)
    raise ValueError(suite)


def load_cfg(suite: str, task: str, compile_flag: bool = True):
    env_yaml = "atari100k.yaml" if suite == "atari" else "metaworld.yaml"
    base_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/configs.yaml")
    env_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/env/{env_yaml}")
    model_base = OmegaConf.load(f"{R2D_ROOT}/configs/model/_base_.yaml")
    model_size = OmegaConf.load(f"{R2D_ROOT}/configs/model/size12M.yaml")
    model_cfg = OmegaConf.merge(model_base, model_size)
    cfg = OmegaConf.merge(base_cfg, {"env": env_cfg, "model": model_cfg})
    cfg.env.task = f"{suite}_{task}"
    cfg.model.compile = compile_flag
    cfg.model.rep_loss = "r2dreamer"
    cfg.logdir = "/root/qll/ar-exp/AR109-02/results/tmp_phase0a_b1"
    cfg.device = "cuda:0"
    cfg.seed = 101
    OmegaConf.resolve(cfg)
    return cfg


def obs_to_td(obs: Dict, rew: float, device: torch.device) -> TensorDict:
    d = {}
    for k, v in obs.items():
        t = torch.as_tensor(v)
        if k == "image":
            t = t.to(torch.uint8)
        elif k in ("is_first", "is_last", "is_terminal"):
            t = t.to(torch.bool)
        else:
            t = t.to(torch.float32)
        t = t.unsqueeze(0)
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        d[k] = t
    d["reward"] = torch.tensor([[float(rew)]], dtype=torch.float32)
    return TensorDict(d, batch_size=[1], device=device)


@torch.no_grad()
def evaluate_policy(
    agent: ForkCRNDreamer,
    suite: str,
    task: str,
    sticky: bool,
    n_episodes: int = 10,
    eval_seed_base: int = 10001,
    deterministic: Optional[bool] = None,
    max_eval_steps: int = 3000,
) -> Dict:
    """Fast batched evaluation over n_episodes in parallel (single B=n_episodes GPU forward per step).

    For discrete Atari with autostart=False, default evaluation samples from pi_theta (DreamerV3 Atari-100k
    standard; prevents early greedy argmax NOOP deadlock on Breakout). For continuous MetaWorld, uses deterministic mode.
    Also enforces max_eval_steps safety cap identically across all arms so no arm can stall on a no-FIRE loop.
    """
    if deterministic is None:
        deterministic = (suite != "atari")
    agent.eval()
    device = agent.device
    envs = []
    obs_list = []
    for i in range(n_episodes):
        tools.set_seed_everywhere(eval_seed_base + i)
        e = make_env(suite, task, seed=eval_seed_base + i, sticky=sticky)
        if suite == "metaworld":
            e.env.env._env.reset(seed=eval_seed_base + i)
        obs_list.append(e.reset())
        envs.append(e)

    st = agent.get_initial_state(n_episodes)
    active = np.ones(n_episodes, dtype=bool)
    returns = np.zeros(n_episodes, dtype=np.float64)
    successes = np.zeros(n_episodes, dtype=np.float64)
    lengths = np.zeros(n_episodes, dtype=np.int32)
    step_i = 0

    while active.any() and step_i < max_eval_steps:
        # Stack observations into batch (n_episodes, ...)
        d = {}
        for k in obs_list[0].keys():
            arr = np.stack([o[k] for o in obs_list], axis=0)
            t = torch.as_tensor(arr)
            if k == "image":
                t = t.to(torch.uint8)
            elif k in ("is_first", "is_last", "is_terminal"):
                t = t.to(torch.bool)
            else:
                t = t.to(torch.float32)
            if t.ndim == 1:
                t = t.unsqueeze(-1)
            d[k] = t
        d["reward"] = torch.zeros((n_episodes, 1), dtype=torch.float32)
        td = TensorDict(d, batch_size=[n_episodes], device=device)
        act, st = agent.act(td, st, eval=deterministic)
        act_np = act.detach().cpu().numpy()

        for i in range(n_episodes):
            if not active[i]:
                continue
            obs_next, rew, done, _ = envs[i].step(act_np[i])
            obs_list[i] = obs_next
            returns[i] += float(rew)
            if "log_success" in obs_next:
                successes[i] = max(successes[i], float(np.asarray(obs_next["log_success"]).item()))
            lengths[i] += 1
            if done:
                active[i] = False
        step_i += 1

    for e in envs:
        e.close()
    agent.train()
    return {
        "n_episodes": n_episodes,
        "deterministic": bool(deterministic),
        "truncated_count": int(active.sum()),
        "mean_return": round(float(np.mean(returns)), 4),
        "std_return": round(float(np.std(returns)), 4),
        "median_return": round(float(np.median(returns)), 4),
        "max_return": round(float(np.max(returns)), 4),
        "mean_success_rate": round(float(np.mean(successes)), 4) if suite == "metaworld" else None,
        "mean_length": round(float(np.mean(lengths)), 1),
    }


@torch.no_grad()
def quick_online_probe(agent: ForkCRNDreamer, buf: Buffer, M_roots: int = 512) -> Dict:
    """Fast (~2s) online microscope snapshot: delta_rho_cen(t1..14), stoch_match_t14, weff_p95/p05, beta_cf."""
    batch, _, initial = buf.sample(prefer_online=False)
    data = agent.preprocess(batch.clone())
    B, T = data.shape[:2]
    embed = agent._frozen_encoder(data)
    post_stoch, post_deter, _ = agent._frozen_rssm.observe(embed, data["action"], initial, data["is_first"])
    st_pool = post_stoch.reshape(B * T, *post_stoch.shape[2:])[:M_roots]
    dt_pool = post_deter.reshape(B * T, *post_deter.shape[2:])[:M_roots]
    H_plus = agent.imag_horizon + 1
    H = agent.imag_horizon
    disc = 1.0 - 1.0 / agent.horizon

    def _roll(use_crn: bool):
        f, _, s = imagine_forked(agent, st_pool, dt_pool, H_plus, num_branches=2, use_crn=use_crn)
        flat = f.reshape(M_roots * 2, H_plus, -1)
        r = agent._frozen_reward(flat).mode()
        c = agent._frozen_cont(flat).mean
        v = agent._frozen_value(flat).mode()
        w = torch.cumprod(c * disc, dim=1)[:, :-1, 0].reshape(M_roots, 2, H)
        ret = agent._lambda_return(torch.zeros_like(c), 1.0 - c, r, v, v, disc, agent.lamb)
        d = (ret - v[:, :-1])[:, :, 0].reshape(M_roots, 2, H)
        pol = agent._frozen_actor(flat[:, :-1, :])
        sn2 = compute_analytic_score_norm_sq(pol).reshape(M_roots, 2, H)
        weff = (w ** 2) * sn2
        beta_cf, _, rho_w, _ = compute_cross_fitted_beta(d, weights=weff)
        # Pearson centered
        x = d[:, 0, :] - d[:, 0, :].mean(dim=0, keepdim=True)
        y = d[:, 1, :] - d[:, 1, :].mean(dim=0, keepdim=True)
        pear = (x * y).mean(dim=0) / (x.std(dim=0) * y.std(dim=0) + 1e-8)
        sm = (s[:, 0, :H].argmax(dim=-1) == s[:, 1, :H].argmax(dim=-1)).to(torch.float32).mean(dim=(0, 2))
        return pear, sm, weff, beta_cf, rho_w

    p_crn, sm_crn, weff_crn, beta_crn, rho_crn = _roll(True)
    p_ind, sm_ind, _, _, rho_ind = _roll(False)
    d_cen = (p_crn - p_ind).cpu().numpy()
    weff_flat = weff_crn.reshape(-1)
    return {
        "delta_rho_cen_t0": round(float(d_cen[0]), 4),
        "mean_delta_rho_cen_t1_14": round(float(np.mean(d_cen[1:])), 4),
        "delta_rho_cen_t14": round(float(d_cen[-1]), 4),
        "stoch_match_crn_t14": round(float(sm_crn[-1].item()), 4),
        "stoch_match_ind_t14": round(float(sm_ind[-1].item()), 4),
        "weff_p95_to_p05": round(float(torch.quantile(weff_flat, 0.95) / (torch.quantile(weff_flat, 0.05) + 1e-12)), 2),
        "beta_cf_t0": round(float(beta_crn[:, :, 0].mean().item()), 4),
        "beta_cf_t14": round(float(beta_crn[:, :, -1].mean().item()), 4),
        "mean_rho_crn_gradw": round(float(rho_crn.mean().item()), 4),
        "mean_rho_ind_gradw": round(float(rho_ind.mean().item()), 4),
    }


def run_single_arm(
    suite: str,
    task: str,
    sticky: bool,
    arm_name: str,
    seed: int,
    total_env_steps: int,
    eval_every_steps: int,
    eval_episodes: int,
    compile_mode: str,
    smoke: bool = False,
) -> Dict:
    """Run one complete end-to-end training trajectory on strict FP32 and record dual-axis curves."""
    tools.set_seed_everywhere(seed)
    device = torch.device("cuda:0")
    cfg = load_cfg(suite, task, compile_flag=(compile_mode != "none"))

    # Use 1 train env for Atari (official atari100k.yaml env_num=1) and 1 for MetaWorld (clean deterministic step counting)
    env = make_env(suite, task, seed=seed, sticky=sticky)
    if suite == "metaworld":
        env.env.env._env.reset(seed=seed)

    action_repeat = int(cfg.env.action_repeat)
    train_ratio = float(cfg.env.train_ratio)
    batch_steps = int(cfg.batch_size * cfg.batch_length)  # 1024
    # Exact upstream trainer.py:L21 update cadence: Every(batch_steps / train_ratio * action_repeat)
    env_steps_per_update = (batch_steps / train_ratio) * action_repeat  # Atari: 32, MetaWorld: 4

    agent = ForkCRNDreamer(cfg.model, env.observation_space, env.action_space, arm_name=arm_name, compile_mode=compile_mode).to(device)
    buf_cfg = OmegaConf.create({
        "batch_size": int(cfg.batch_size),
        "batch_length": int(cfg.batch_length),
        "max_size": 105000 if suite == "atari" else 55000,
        "device": "cuda:0",
        "storage_device": "cuda:0",
        "online": True,
        "update_latents": False,
    })
    buf = Buffer(buf_cfg)

    t_wall_start = time.perf_counter()
    eval_time_excluded_s = 0.0
    train_upd_time_s = 0.0
    first_compile_s = None

    obs = env.reset()
    agent_state = agent.get_initial_state(1)
    ep_id = 0
    env_step = 0
    data_step = 0
    updates_done = 0
    update_credit = 0.0
    train_ep_returns = []
    cur_ret = 0.0
    eval_curve = []
    online_probes = {}

    # Step 0 evaluation (before any updates)
    if not smoke:
        t_ev0 = time.perf_counter()
        ev0 = evaluate_policy(agent, suite, task, sticky, n_episodes=eval_episodes)
        eval_time_excluded_s += time.perf_counter() - t_ev0
        ev0["env_step"] = 0
        ev0["updates_done"] = 0
        ev0["train_wall_s"] = 0.0
        eval_curve.append(ev0)
    next_eval_step = eval_every_steps
    mid_probe_step = total_env_steps // 2
    did_mid_probe = False

    # Initial transition
    trans = obs_to_td(obs, 0.0, device)
    with torch.no_grad():
        act, agent_state = agent.act(trans.clone(), agent_state, eval=False)
    trans["action"] = act
    trans["stoch"] = agent_state["stoch"]
    trans["deter"] = agent_state["deter"]
    trans["episode"] = torch.tensor([ep_id], dtype=torch.int32, device=device)
    buf.add_transition(trans.detach())

    min_data_steps_before_update = int(cfg.batch_length) + 2  # 66, matching trainer.py:L170
    # Warmup slightly more (128 data steps) so SliceSampler with batch_size=16 never starves
    min_data_steps_before_update = max(min_data_steps_before_update, 128)

    while env_step < total_env_steps:
        act_np = act[0].detach().cpu().numpy()
        next_obs, rew, done, _ = env.step(act_np)
        env_step += action_repeat
        data_step += 1
        cur_ret += float(rew)
        if done:
            train_ep_returns.append(cur_ret)
            cur_ret = 0.0

        trans = obs_to_td(next_obs, rew, device)
        with torch.no_grad():
            act, agent_state = agent.act(trans.clone(), agent_state, eval=False)
        done_t = torch.tensor([bool(done)], dtype=torch.bool, device=device)
        trans["action"] = act * ~done_t.unsqueeze(-1)
        trans["stoch"] = agent_state["stoch"]
        trans["deter"] = agent_state["deter"]
        trans["episode"] = torch.tensor([ep_id], dtype=torch.int32, device=device)
        buf.add_transition(trans.detach())

        if done:
            next_obs = env.reset()
            trans = obs_to_td(next_obs, 0.0, device)
            with torch.no_grad():
                act, agent_state = agent.act(trans.clone(), agent_state, eval=False)
            trans["action"] = act
            trans["stoch"] = agent_state["stoch"]
            trans["deter"] = agent_state["deter"]
            trans["episode"] = torch.tensor([ep_id], dtype=torch.int32, device=device)
            buf.add_transition(trans.detach())

        if data_step > min_data_steps_before_update:
            update_credit += float(action_repeat) / env_steps_per_update
            while update_credit >= 1.0:
                t_u0 = time.perf_counter()
                agent.update(buf)
                dt_u = time.perf_counter() - t_u0
                if updates_done == 0:
                    first_compile_s = round(dt_u, 2)
                else:
                    train_upd_time_s += dt_u
                updates_done += 1
                update_credit -= 1.0
                if smoke and updates_done >= 5:
                    break
            if smoke and updates_done >= 5:
                break

        if not smoke and not did_mid_probe and env_step >= mid_probe_step:
            did_mid_probe = True
            t_p0 = time.perf_counter()
            online_probes["mid_50pct"] = quick_online_probe(agent, buf)
            online_probes["mid_50pct"]["env_step"] = env_step
            online_probes["mid_50pct"]["updates_done"] = updates_done
            eval_time_excluded_s += time.perf_counter() - t_p0

        if not smoke and env_step >= next_eval_step:
            t_ev0 = time.perf_counter()
            ev = evaluate_policy(agent, suite, task, sticky, n_episodes=eval_episodes)
            ev_dt = time.perf_counter() - t_ev0
            eval_time_excluded_s += ev_dt
            train_wall_so_far = (time.perf_counter() - t_wall_start) - eval_time_excluded_s
            ev["env_step"] = env_step
            ev["updates_done"] = updates_done
            ev["train_wall_s"] = round(train_wall_so_far, 2)
            eval_curve.append(ev)
            print(
                f"  [{suite}_{task} | {arm_name} | s{seed}] step={env_step}/{total_env_steps} upd={updates_done} "
                f"train_wall={train_wall_so_far:.1f}s eval_ret={ev['mean_return']:.3f} "
                f"eval_sr={ev['mean_success_rate']} nf_skip={agent._nf_skipped}",
                flush=True,
            )
            next_eval_step += eval_every_steps

    if not smoke:
        t_p0 = time.perf_counter()
        online_probes["end_100pct"] = quick_online_probe(agent, buf)
        online_probes["end_100pct"]["env_step"] = env_step
        online_probes["end_100pct"]["updates_done"] = updates_done
        if suite == "atari":
            # Also log final greedy-mode evaluation (capped at 3000 steps) alongside standard stochastic Atari-100k eval
            online_probes["final_greedy_eval"] = evaluate_policy(
                agent, suite, task, sticky, n_episodes=eval_episodes, deterministic=True, max_eval_steps=3000
            )
        eval_time_excluded_s += time.perf_counter() - t_p0

    env.close()
    total_wall_s = time.perf_counter() - t_wall_start
    pure_train_wall_s = total_wall_s - eval_time_excluded_s
    ms_per_upd = (train_upd_time_s * 1000.0 / max(1, updates_done - 1)) if updates_done > 1 else 0.0

    # Summary metrics: final eval, AUC over eval_curve, best eval
    final_ev = eval_curve[-1] if eval_curve else {}
    auc_ret = float(np.mean([e["mean_return"] for e in eval_curve[1:]])) if len(eval_curve) > 1 else None
    auc_sr = (
        float(np.mean([e["mean_success_rate"] for e in eval_curve[1:] if e["mean_success_rate"] is not None]))
        if (suite == "metaworld" and len(eval_curve) > 1)
        else None
    )

    res = {
        "arm": arm_name,
        "suite": suite,
        "task": task,
        "sticky": sticky,
        "seed": seed,
        "total_env_steps": env_step,
        "updates_done": updates_done,
        "nonfinite_updates_skipped": int(agent._nf_skipped),
        "first_step_compile_s": first_compile_s,
        "steady_ms_per_update": round(ms_per_upd, 2),
        "pure_train_wall_s": round(pure_train_wall_s, 2),
        "total_wall_s": round(total_wall_s, 2),
        "gpuh": round(total_wall_s / 3600.0, 5),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
        "train_episodes_finished": len(train_ep_returns),
        "train_mean_last10_return": round(float(np.mean(train_ep_returns[-10:])), 4) if train_ep_returns else None,
        "final_eval_return": final_ev.get("mean_return"),
        "final_eval_success_rate": final_ev.get("mean_success_rate"),
        "auc_eval_return": round(auc_ret, 4) if auc_ret is not None else None,
        "auc_eval_success_rate": round(auc_sr, 4) if auc_sr is not None else None,
        "eval_curve": eval_curve,
        "online_probes": online_probes,
    }
    del agent, buf
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return res


def interpolate_wallclock_curve(runs: List[Dict]) -> Dict:
    """Compute fair equal-wall-clock interpolated eval returns at common time grid across all arms."""
    valid = [r for r in runs if r.get("eval_curve") and len(r["eval_curve"]) >= 2]
    if not valid:
        return {}
    min_max_t = min(r["eval_curve"][-1]["train_wall_s"] for r in valid)
    if min_max_t <= 0:
        return {}
    grid_s = [round(min_max_t * f, 1) for f in (0.25, 0.50, 0.75, 1.0)]
    out = {"common_wall_clock_grid_s": grid_s, "arms": {}}
    for r in valid:
        ts = [e["train_wall_s"] for e in r["eval_curve"]]
        ys = [e["mean_return"] for e in r["eval_curve"]]
        interp_y = [round(float(np.interp(g, ts, ys)), 4) for g in grid_s]
        entry = {"return_at_grid": interp_y, "return_at_common_end": interp_y[-1]}
        if r["suite"] == "metaworld":
            srs = [float(e["mean_success_rate"] or 0.0) for e in r["eval_curve"]]
            interp_sr = [round(float(np.interp(g, ts, srs)), 4) for g in grid_s]
            entry["sr_at_grid"] = interp_sr
            entry["sr_at_common_end"] = interp_sr[-1]
        out["arms"][r["arm"]] = entry
    return out


def verify_suite_parity(suite: str, task: str, sticky: bool, arm_names: List[str], seed: int) -> Dict:
    """Verify G8 5-key parity and zero t=0 leakage across all arms before training."""
    obs_by_arm = {}
    cfg_by_arm = {}
    ctrl_hz = 15 if suite == "atari" else 25
    max_steps = 27000 if suite == "atari" else 250
    for arm in arm_names:
        tools.set_seed_everywhere(seed)
        e = make_env(suite, task, seed=seed, sticky=sticky)
        if suite == "metaworld":
            e.env.env._env.reset(seed=seed)
        o = e.reset()
        obs_by_arm[arm] = torch.as_tensor(o["image"])
        act_dim = int(e.action_space.shape[0])
        act_lim = 1.0
        cfg_by_arm[arm] = {
            "action_dim": act_dim,
            "obs_dim": tuple(o["image"].shape),
            "max_steps": max_steps,
            "action_limit": act_lim,
            "control_hz": ctrl_hz,
        }
        e.close()
    assert_zero_t0_leakage(obs_by_arm, atol=1e-6)
    assert_arm_parity(cfg_by_arm)
    return {"zero_t0_leakage": True, "arm_parity_5keys": True, "arms_checked": arm_names}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["breakout", "seaquest", "metaworld", "all"], required=True)
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arms to run")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--compile_mode", type=str, default="reduce-overhead")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    patch_r2dreamer_fp32(dreamer_mod)
    patch_return_ema_pre_update()

    out_path = Path(args.out)
    # Support resuming from existing partial JSON
    if out_path.exists() and not args.smoke:
        report = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        report = {
            "meta": {
                "experiment": f"AR109-02_Phase0a_Core_Batch1_{args.suite}_s{args.seed}",
                "gpu_name": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "compute_dtype": str(dreamer_mod.COMPUTE_DTYPE),
                "compile_mode": args.compile_mode,
                "return_ema_pre_update_all_arms": True,
                "seed": args.seed,
                "smoke": args.smoke,
            },
            "parity_checks": {},
            "runs": {},
            "wall_clock_comparison": {},
        }

    suites_to_run = []
    if args.suite in ("breakout", "all"):
        suites_to_run.append((
            "atari", "breakout", True,
            ["B0_Vanilla", "Veto1b_BatchLOO", "Veto1c_IndepNoise_GradW_G2", "ForkCRN_GradW_G2", "ForkCRN_CriticDecoupled_M1024_G2"],
            400_000, 50_000, 10,
        ))
    if args.suite == "seaquest":
        suites_to_run.append((
            "atari", "seaquest", True,
            ["B0_Vanilla", "Veto1b_BatchLOO", "Veto1c_IndepNoise_GradW_G2", "ForkCRN_GradW_G2"],
            400_000, 50_000, 10,
        ))
    if args.suite in ("metaworld", "all"):
        suites_to_run.append((
            "metaworld", "peg-insert-side", False,
            ["B0_Vanilla", "Veto1b_BatchLOO", "Veto1c_IndepNoise_GradW_G2", "ForkCRN_GradW_G2", "Veto1j_Pathwise_ST_DynamicsGrad"],
            100_000, 12_500, 10,
        ))

    allowed_arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else None

    t_all0 = time.perf_counter()
    for suite, task, sticky, arms, total_steps, eval_every, eval_eps in suites_to_run:
        if allowed_arms is not None:
            arms = [a for a in arms if a in allowed_arms]
            assert len(arms) == len(allowed_arms), f"Requested arms {allowed_arms} not all valid for {suite}"
        skey = f"{suite}_{task}"
        report["parity_checks"][skey] = verify_suite_parity(suite, task, sticky, arms, args.seed)
        if skey not in report["runs"]:
            report["runs"][skey] = {}

        for arm in arms:
            if arm in report["runs"][skey] and not args.smoke:
                print(f"[SKIP existing] {skey} / {arm}", flush=True)
                continue
            print(f"\n=== Running {skey} | {arm} | seed={args.seed} | steps={total_steps} | smoke={args.smoke} ===", flush=True)
            # Note: Pathwise uses graph-retained imagination; use mode='default' if reduce-overhead conflicts with grad graph
            cmode = "default" if (arm == "Veto1j_Pathwise_ST_DynamicsGrad" and args.compile_mode == "reduce-overhead") else args.compile_mode
            res = run_single_arm(
                suite=suite,
                task=task,
                sticky=sticky,
                arm_name=arm,
                seed=args.seed,
                total_env_steps=total_steps,
                eval_every_steps=eval_every,
                eval_episodes=eval_eps,
                compile_mode=cmode,
                smoke=args.smoke,
            )
            report["runs"][skey][arm] = res
            if not args.smoke:
                report["wall_clock_comparison"][skey] = interpolate_wallclock_curve(list(report["runs"][skey].values()))
            # Atomic write after EVERY arm so zero progress can ever be lost!
            tmp_path = out_path.with_suffix(".tmp.json")
            tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            tmp_path.replace(out_path)
            print(
                f"=== FINISHED {skey} | {arm}: final_ret={res['final_eval_return']} sr={res['final_eval_success_rate']} "
                f"auc_ret={res['auc_eval_return']} ms/upd={res['steady_ms_per_update']} pure_train={res['pure_train_wall_s']}s "
                f"total={res['total_wall_s']}s ({res['gpuh']:.4f} GPUh) ===",
                flush=True,
            )

    report["meta"]["session_wall_s"] = round(time.perf_counter() - t_all0, 2)
    report["meta"]["total_gpuh_sum"] = round(
        sum(r["gpuh"] for s in report["runs"].values() for r in s.values()), 5
    )
    tmp_path = out_path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"\n[DONE] Saved {out_path} | total_gpuh_sum={report['meta']['total_gpuh_sum']}", flush=True)


if __name__ == "__main__":
    main()
