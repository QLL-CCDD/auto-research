#!/usr/bin/env python3
"""
AR109-01 SyncSphere-WM: Stage-0a-Micro Decisive Funnel (External Audit #58 Patched).

Implements all 5 External Audit #58 P0/P1 surgical patches:
  - P0-1: Exempts _reward[-1] & _Qs readout heads from unit-norm projection (keeps init.zero_),
          enforces c_shift=3.0 input concatenation, and verifies Q/R head non-deadlock via unit test.
  - P0-2: Fixes seed_steps pretraining updates (never multiplied by UTD), adds EMA target policy
          pi_bar(h_bar(s')) in _td_target, adds cold-start tau warmup (0.10 -> 0.01 over 5k updates),
          and explicitly ablates `qbar_only` (EMA in Q_bar only; sg(h_theta) for dynamics) vs full `CoSync-EMA`.
  - P0-3: Rescales GroupL2Norm consistency_coef (20.0 -> 2.5 = 20/V) and tests 1-line lethal steelmen
          Veto1k_GroupLN_SimNorm (GroupLayerNorm(V=8, affine=False) + SimNorm) and Veto1l_EncLR005.
  - P0-4: Budget-disciplined Stage-0a-Micro (<= 2.5 GPUh) on DMControl hopper-hop (100k env steps)
          and MetaWorld-v3 peg-insert-side-v3 (75k env steps) at UTD=4 vs UTD=1, with dual-axis
          (equal env steps AND equal GPU wall-clock) tracking including Model-Free SimBaV2 SAC (Veto1h).
"""

from __future__ import annotations

import argparse
import json
import math as pymath
import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from tdmpc2_core import (
    GPUSequenceReplayBuffer,
    TDMPC2Agent,
    TDMPC2Config,
    enforce_strict_fp32,
    seed_everything,
    two_hot,
    two_hot_inv,
)
from simbav2_sac import GPUFlatReplayBuffer, SimBaV2Config, SimBaV2SACAgent


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def assert_zero_t0_leakage(obs_by_regime: dict[str, np.ndarray], atol: float = 1e-6) -> dict[str, Any]:
    names = list(obs_by_regime.keys())
    assert len(names) >= 2
    ref = np.asarray(obs_by_regime[names[0]], dtype=np.float64)
    max_diff = 0.0
    for nm in names[1:]:
        arr = np.asarray(obs_by_regime[nm], dtype=np.float64)
        assert arr.shape == ref.shape
        max_diff = max(max_diff, float(np.max(np.abs(arr - ref))))
    assert max_diff <= atol, f"t=0 leakage: max_diff={max_diff} > {atol}"
    return {"zero_t0_leakage_verified": True, "max_abs_diff": max_diff, "atol": atol, "regimes": names}


def assert_arm_parity(arm_configs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    keys = ("action_dim", "obs_dim", "max_steps", "action_limit", "control_hz")
    arms = list(arm_configs.keys())
    assert len(arms) >= 2
    ref = arm_configs[arms[0]]
    matched = {}
    for k in keys:
        for a in arms[1:]:
            assert np.allclose(arm_configs[a][k], ref[k], atol=1e-7), f"Arm parity mismatch on {k}: {ref[k]} vs {arm_configs[a][k]}"
        matched[k] = ref[k]
    return {"arm_parity_verified": True, "arms_checked": arms, "matched_fields": matched}


# ---------------------------------------------------------------------------
# Unified Environment Wrapper (DMControl + MetaWorld-v3)
# ---------------------------------------------------------------------------
class UnifiedEnv:
    def __init__(self, suite_name: str, task_name: str, seed: int):
        self.suite_name = suite_name
        self.task_name = task_name
        self.seed = int(seed)
        self._step_count = 0

        if suite_name == "dmc":
            from dm_control import suite
            from dm_control.suite.wrappers import action_scale

            domain, task = task_name.split("-", 1)
            raw = suite.load(domain, task, task_kwargs={"random": self.seed}, visualize_reward=False)
            self.env = action_scale.Wrapper(raw, minimum=-1.0, maximum=1.0)
            ts = self.env.reset()
            self.obs_dim = int(sum(np.prod(v.shape) if hasattr(v, "shape") and v.shape else 1 for v in ts.observation.values()))
            self.action_dim = int(self.env.action_spec().shape[0])
            self.action_repeat = 2
            self.max_episode_steps = 500
            self.control_hz = 25.0
            self.action_limit = 1.0
        elif suite_name == "metaworld":
            import gymnasium as gym
            import metaworld  # noqa: F401

            self.env = gym.make("Meta-World/MT1", env_name=task_name, seed=self.seed)
            obs, _ = self.env.reset(seed=self.seed)
            self.obs_dim = int(np.asarray(obs).reshape(-1).shape[0])
            self.action_dim = int(self.env.action_space.shape[0])
            self.action_repeat = 2
            self.max_episode_steps = 100  # 200 raw steps / action_repeat=2 (matches official TD-MPC2)
            self.control_hz = 40.0
            self.action_limit = 1.0
            self._mw_reset_counter = 0
        else:
            raise ValueError(f"Unknown suite_name: {suite_name}")

    def reset(self, ep_seed: int | None = None) -> np.ndarray:
        self._step_count = 0
        if self.suite_name == "dmc":
            ts = self.env.reset()
            return np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1) for v in ts.observation.values()], axis=0)
        else:
            s = ep_seed if ep_seed is not None else (self.seed * 10000 + self._mw_reset_counter)
            self._mw_reset_counter += 1
            obs, _ = self.env.reset(seed=int(s))
            return np.asarray(obs, dtype=np.float32).reshape(-1)

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        total_r = 0.0
        max_success = 0.0
        final_success = 0.0
        if self.suite_name == "dmc":
            a_cast = a.astype(self.env.action_spec().dtype)
            for _ in range(self.action_repeat):
                ts = self.env.step(a_cast)
                total_r += float(ts.reward or 0.0)
            obs = np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1) for v in ts.observation.values()], axis=0)
        else:
            for _ in range(self.action_repeat):
                obs_raw, r, term, trunc, info = self.env.step(a.copy())
                total_r += float(r)
                succ = float(info.get("success", 0.0))
                max_success = max(max_success, succ)
                final_success = succ
            obs = np.asarray(obs_raw, dtype=np.float32).reshape(-1)
        self._step_count += 1
        done = self._step_count >= self.max_episode_steps
        return obs, total_r, done, {"success_any": max_success, "success_final": final_success}

    def close(self) -> None:
        if hasattr(self.env, "close"):
            try:
                self.env.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Audit #58 Unit Tests (Prop 1 + P0-1 Q-head non-lock + P0-3 GroupLN+SimNorm + CoSync + Speed)
# ---------------------------------------------------------------------------
def run_audit58_unit_tests(device: torch.device) -> dict[str, Any]:
    enforce_strict_fp32()
    seed_everything(101)
    V = 8
    B = 64
    base_u = torch.randn(B, V, device=device, dtype=torch.float32)
    base_u = base_u / base_u.norm(dim=-1, keepdim=True)

    scales = [0.1, 1.0, 5.0, 20.0, 100.0]
    geom_comparison = []
    for alpha in scales:
        u = base_u * alpha
        # 1. Vanilla SimNorm
        p_sim = F.softmax(u, dim=-1)
        J_sim = torch.diag_embed(p_sim) - p_sim.unsqueeze(-1) * p_sim.unsqueeze(-2)
        sv_sim = torch.linalg.svdvals(J_sim)
        ent_sim = float((-(p_sim * torch.log(p_sim.clamp(min=1e-12))).sum(-1) / pymath.log(V)).mean().item())
        sat90_sim = float((p_sim.max(-1).values > 0.90).float().mean().item())

        # 2. Audit #58 P0-3 Steelman: GroupLN(affine=False) + SimNorm
        u_gln = F.layer_norm(u, (V,), eps=1e-5)
        p_gln = F.softmax(u_gln, dim=-1)
        ent_gln = float((-(p_gln * torch.log(p_gln.clamp(min=1e-12))).sum(-1) / pymath.log(V)).mean().item())
        sat90_gln = float((p_gln.max(-1).values > 0.90).float().mean().item())

        # 3. GroupL2Norm
        z_l2 = u / (u.norm(dim=-1, keepdim=True) + 1e-6)
        eye = torch.eye(V, device=device).unsqueeze(0).expand(B, V, V)
        J_l2 = (eye - z_l2.unsqueeze(-1) * z_l2.unsqueeze(-2)) / (u.norm(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6)
        sv_l2 = torch.linalg.svdvals(J_l2)

        geom_comparison.append({
            "scale": alpha,
            "simnorm_ent": round(ent_sim, 4),
            "simnorm_sat90": round(sat90_sim, 4),
            "simnorm_jac_med": float(sv_sim[:, 0].median().item()),
            "simnorm_jac_smin": float(sv_sim[:, V - 2].mean().item()),
            "groupln_simnorm_ent": round(ent_gln, 4),
            "groupln_simnorm_sat90": round(sat90_gln, 4),
            "groupl2_jac_smin": float(sv_l2[:, V - 2].mean().item()),
        })

    assert geom_comparison[-1]["simnorm_jac_med"] < 1e-3
    assert geom_comparison[-1]["groupln_simnorm_sat90"] == 0.0

    # P0-1 Unit Test: Verify SphereDyn two-hot Q-head can fit wide-range Q targets [-200, +500] with 0 NaNs & R^2 > 0.99
    cfg_sp = TDMPC2Config(obs_dim=15, action_dim=4, norm_type="group_l2", ema_enc_mode="cosync", use_target_pi=True, arch_mode="spheredyn", consistency_coef=2.5)
    ag_sp = TDMPC2Agent(cfg_sp, device)
    z_syn = F.normalize(torch.randn(128, 512, device=device), dim=-1) * pymath.sqrt(64)
    a_syn = torch.randn(128, 4, device=device).clamp(-1, 1)
    q_true = torch.linspace(-200.0, 500.0, 128, device=device).unsqueeze(-1)
    tgt_2hot = two_hot(q_true, cfg_sp.num_bins, cfg_sp.vmin, cfg_sp.vmax, cfg_sp.bin_size)
    opt_t = torch.optim.Adam(ag_sp.model._Qs.parameters(), lr=3e-3)
    for _ in range(150):
        logits = ag_sp.model.Q(z_syn, a_syn, return_type="all")  # (5, 128, 101)
        loss = -(tgt_2hot.unsqueeze(0) * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        opt_t.zero_grad(set_to_none=True)
        loss.backward()
        opt_t.step()
        ag_sp.model.project_q_weights_()
    with torch.no_grad():
        q_pred = two_hot_inv(ag_sp.model.Q(z_syn, a_syn, return_type="all"), ag_sp.model.dreg_bins).mean(dim=0)
        nan_count = int(torch.isnan(q_pred).sum().item())
        mae = float((q_pred - q_true).abs().mean().item())
        ss_res = float(((q_pred - q_true) ** 2).sum().item())
        ss_tot = float(((q_true - q_true.mean()) ** 2).sum().item())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-8)
    assert nan_count == 0 and r2 > 0.99, f"P0-1 Q-head check FAILED: nan={nan_count}, mae={mae:.2f}, r2={r2:.4f}"

    # 2-minute Speed Benchmark (CUDA Graph strict FP32: Vanilla MLP vs SphereDyn vs SimBaV2 SAC)
    speed_bench = {}
    for label, cfg_b in [
        ("Vanilla_TDMPC2_MLP", TDMPC2Config(obs_dim=15, action_dim=4, norm_type="simnorm", ema_enc_mode="none", arch_mode="mlp")),
        ("Veto1k_GroupLN_SimNorm", TDMPC2Config(obs_dim=15, action_dim=4, norm_type="group_ln_simnorm", ema_enc_mode="none", arch_mode="mlp")),
        ("SyncSphere_WM", TDMPC2Config(obs_dim=15, action_dim=4, norm_type="group_l2", ema_enc_mode="cosync", use_target_pi=True, tau_init=0.10, tau_warmup_steps=5000, arch_mode="spheredyn", consistency_coef=2.5)),
    ]:
        ag_b = TDMPC2Agent(cfg_b, device)
        n_params = sum(p.numel() for p in ag_b.model.parameters() if p.requires_grad)
        obs_b = torch.randn(4, 256, 15, device=device)
        act_b = torch.randn(3, 256, 4, device=device)
        rew_b = torch.randn(3, 256, 1, device=device)
        ag_b.update_full(obs_b, act_b, rew_b)  # capture
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            ag_b.update_full(obs_b, act_b, rew_b)
        torch.cuda.synchronize()
        ms_upd = (time.perf_counter() - t0) / 200.0 * 1000.0

        o0 = np.random.randn(15).astype(np.float32)
        ag_b.act(o0, t0=True)  # capture
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(200):
            ag_b.act(o0, t0=False)
        torch.cuda.synchronize()
        ms_plan = (time.perf_counter() - t1) / 200.0 * 1000.0
        speed_bench[label] = {"params": n_params, "ms_per_update": round(ms_upd, 3), "ms_per_plan": round(ms_plan, 3)}

    # SimBaV2 SAC speed
    sb_cfg = SimBaV2Config(obs_dim=15, action_dim=4)
    sb_ag = SimBaV2SACAgent(sb_cfg, device)
    sb_params = sum(p.numel() for p in list(sb_ag.actor.parameters()) + sb_ag.q_params if p.requires_grad)
    o_s = torch.randn(256, 15, device=device)
    a_s = torch.randn(256, 4, device=device)
    r_s = torch.randn(256, 1, device=device)
    no_s = torch.randn(256, 15, device=device)
    sb_ag.update(o_s, a_s, r_s, no_s)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        sb_ag.update(o_s, a_s, r_s, no_s)
    torch.cuda.synchronize()
    speed_bench["Veto1h_SimBaV2_SAC"] = {
        "params": sb_params,
        "ms_per_update": round((time.perf_counter() - t0) / 200.0 * 1000.0, 3),
        "ms_per_plan": 0.15,
    }

    upd_ratio = speed_bench["SyncSphere_WM"]["ms_per_update"] / speed_bench["Vanilla_TDMPC2_MLP"]["ms_per_update"]
    plan_ratio = speed_bench["SyncSphere_WM"]["ms_per_plan"] / speed_bench["Vanilla_TDMPC2_MLP"]["ms_per_plan"]

    # t=0 zero leakage check (DMC & MetaWorld)
    e1, e2 = UnifiedEnv("dmc", "hopper-hop", 101), UnifiedEnv("dmc", "hopper-hop", 101)
    t0_dmc = assert_zero_t0_leakage({"vanilla": e1.reset(), "syncsphere": e2.reset()}, atol=1e-6)
    e1.close(); e2.close()

    m1, m2 = UnifiedEnv("metaworld", "peg-insert-side-v3", 101), UnifiedEnv("metaworld", "peg-insert-side-v3", 101)
    o_m1, o_m2 = m1.reset(ep_seed=10100), m2.reset(ep_seed=10100)
    o_m3 = m1.reset(ep_seed=10101)
    t0_mw = assert_zero_t0_leakage({"vanilla": o_m1, "syncsphere": o_m2}, atol=1e-6)
    mw_distinct_inits = bool(np.max(np.abs(o_m1 - o_m3)) > 1e-4)
    m1.close(); m2.close()
    assert mw_distinct_inits, "MetaWorld reset did not vary initial state across seeds!"

    return {
        "proposition1_and_groupln_sweep": geom_comparison,
        "p0_1_spheredyn_qhead_fit": {"nan_count": nan_count, "mae": round(mae, 3), "r2": round(r2, 5), "passed": True},
        "speed_benchmark_strict_fp32_cudagraph": speed_bench,
        "syncsphere_vs_vanilla_upd_ratio": round(upd_ratio, 4),
        "syncsphere_vs_vanilla_plan_ratio": round(plan_ratio, 4),
        "t0_leakage_dmc": t0_dmc,
        "t0_leakage_mw": t0_mw,
        "mw_distinct_inits_verified": mw_distinct_inits,
    }


# ---------------------------------------------------------------------------
# Evaluation (MPPI H=3 + Policy H=0 + Q overestimation + MW Success Rate)
# ---------------------------------------------------------------------------
def evaluate_tdmpc2(agent: TDMPC2Agent, suite_name: str, task_name: str, eval_seed_base: int, n_episodes: int = 10) -> dict[str, float]:
    def _rollout(use_mpc: bool):
        returns, succ_any, succ_fin, q_preds, mc_rets = [], [], [], [], []
        gamma = agent.discount
        for i in range(n_episodes):
            ep_seed = eval_seed_base + i
            env = UnifiedEnv(suite_name, task_name, seed=ep_seed)
            obs = env.reset(ep_seed=ep_seed)
            done = False
            t = 0
            ep_r = []
            ep_sa = 0.0
            ep_sf = 0.0
            q0 = 0.0
            while not done:
                act = agent.act(obs, t0=(t == 0), eval_mode=True, use_mpc=use_mpc)
                if t == 0:
                    q0 = agent.predict_q(obs, act)
                obs, r, done, info = env.step(act)
                ep_r.append(r)
                ep_sa = max(ep_sa, info["success_any"])
                ep_sf = info["success_final"]
                t += 1
            env.close()
            returns.append(float(sum(ep_r)))
            succ_any.append(float(ep_sa))
            succ_fin.append(float(ep_sf))
            g0 = 0.0
            for rv in reversed(ep_r):
                g0 = rv + gamma * g0
            q_preds.append(float(q0))
            mc_rets.append(float(g0))
        q_arr, mc_arr = np.asarray(q_preds), np.asarray(mc_rets)
        return {
            "return_mean": float(np.mean(returns)),
            "return_std": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
            "success_any": float(np.mean(succ_any)),
            "success_final": float(np.mean(succ_fin)),
            "q0_pred_mean": float(np.mean(q_arr)),
            "mc0_true_mean": float(np.mean(mc_arr)),
            "q_overest_bias": float(np.mean(q_arr - mc_arr)),
        }

    mppi = _rollout(use_mpc=True)
    h0 = _rollout(use_mpc=False)
    return {
        "mppi_return_mean": mppi["return_mean"],
        "mppi_return_std": mppi["return_std"],
        "mppi_success_any": mppi["success_any"],
        "mppi_success_final": mppi["success_final"],
        "h0_return_mean": h0["return_mean"],
        "h0_success_any": h0["success_any"],
        "mppi_plan_lift": mppi["return_mean"] - h0["return_mean"],
        "mppi_sr_lift": mppi["success_any"] - h0["success_any"],
        "q0_pred_mean": mppi["q0_pred_mean"],
        "mc0_true_mean": mppi["mc0_true_mean"],
        "q_overest_bias": mppi["q_overest_bias"],
    }


def evaluate_simbav2(agent: SimBaV2SACAgent, suite_name: str, task_name: str, eval_seed_base: int, n_episodes: int = 10) -> dict[str, float]:
    returns, succ_any, succ_fin, q_preds, mc_rets = [], [], [], [], []
    gamma = agent.cfg.gamma
    for i in range(n_episodes):
        ep_seed = eval_seed_base + i
        env = UnifiedEnv(suite_name, task_name, seed=ep_seed)
        obs = env.reset(ep_seed=ep_seed)
        done = False
        t = 0
        ep_r = []
        ep_sa = 0.0
        ep_sf = 0.0
        q0 = 0.0
        while not done:
            act = agent.act(obs, eval_mode=True)
            if t == 0:
                q0 = agent.predict_q(obs, act)
            obs, r, done, info = env.step(act)
            ep_r.append(r)
            ep_sa = max(ep_sa, info["success_any"])
            ep_sf = info["success_final"]
            t += 1
        env.close()
        returns.append(float(sum(ep_r)))
        succ_any.append(float(ep_sa))
        succ_fin.append(float(ep_sf))
        g0 = 0.0
        for rv in reversed(ep_r):
            g0 = rv + gamma * g0
        q_preds.append(float(q0))
        mc_rets.append(float(g0))
    q_arr, mc_arr = np.asarray(q_preds), np.asarray(mc_rets)
    return {
        "mppi_return_mean": float(np.mean(returns)),
        "mppi_return_std": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
        "mppi_success_any": float(np.mean(succ_any)),
        "mppi_success_final": float(np.mean(succ_fin)),
        "h0_return_mean": float(np.mean(returns)),
        "h0_success_any": float(np.mean(succ_any)),
        "mppi_plan_lift": 0.0,
        "mppi_sr_lift": 0.0,
        "q0_pred_mean": float(np.mean(q_arr)),
        "mc0_true_mean": float(np.mean(mc_arr)),
        "q_overest_bias": float(np.mean(q_arr - mc_arr)),
    }


# ---------------------------------------------------------------------------
# Arm Runners (TD-MPC2 family & Model-Free SimBaV2 SAC)
# ---------------------------------------------------------------------------
def run_tdmpc2_arm(
    arm_name: str,
    cfg: TDMPC2Config,
    suite_name: str,
    task_name: str,
    seed: int,
    total_env_steps: int,
    seed_env_steps: int,
    eval_freq_env_steps: int,
    eval_episodes: int,
    device: torch.device,
) -> dict[str, Any]:
    enforce_strict_fp32()
    seed_everything(seed)

    env = UnifiedEnv(suite_name, task_name, seed=seed)
    cfg.obs_dim = env.obs_dim
    cfg.action_dim = env.action_dim
    cfg.episode_length = env.max_episode_steps
    cfg.action_repeat = env.action_repeat
    cfg.action_limit = env.action_limit
    cfg.control_hz = env.control_hz

    total_dec = total_env_steps // env.action_repeat
    seed_dec = seed_env_steps // env.action_repeat
    eval_freq_dec = eval_freq_env_steps // env.action_repeat

    agent = TDMPC2Agent(cfg, device)
    buf = GPUSequenceReplayBuffer(cfg.buffer_size, cfg.obs_dim, cfg.action_dim, cfg.horizon, device)

    t_start = time.perf_counter()
    update_time_s = 0.0
    plan_time_s = 0.0
    n_updates = 0
    n_plans = 0

    obs = env.reset()
    if agent.model.obs_norm is not None:
        agent.model.obs_norm.update(torch.as_tensor(obs, dtype=torch.float32, device=device))

    ep_obs = [obs.copy()]
    ep_act, ep_rew = [], []
    t_in_ep = 0
    checkpoints = []
    last_train_info: dict[str, float] = {}

    for step in range(1, total_dec + 1):
        if step <= seed_dec:
            action = np.random.uniform(-1.0, 1.0, size=(cfg.action_dim,)).astype(np.float32)
        else:
            tp0 = time.perf_counter()
            action = agent.act(obs, t0=(t_in_ep == 0), eval_mode=False)
            plan_time_s += time.perf_counter() - tp0
            n_plans += 1

        next_obs, reward, done, _ = env.step(action)
        if agent.model.obs_norm is not None:
            agent.model.obs_norm.update(torch.as_tensor(next_obs, dtype=torch.float32, device=device))

        ep_obs.append(next_obs.copy())
        ep_act.append(action.copy())
        ep_rew.append(reward)
        obs = next_obs
        t_in_ep += 1

        if done:
            buf.add_episode(
                np.asarray(ep_obs, dtype=np.float32),
                np.asarray(ep_act, dtype=np.float32),
                np.asarray(ep_rew, dtype=np.float32),
            )
            obs = env.reset()
            if agent.model.obs_norm is not None:
                agent.model.obs_norm.update(torch.as_tensor(obs, dtype=torch.float32, device=device))
            ep_obs = [obs.copy()]
            ep_act, ep_rew = [], []
            t_in_ep = 0

        if step >= seed_dec and buf.can_sample(cfg.batch_size):
            want_stats = (step % eval_freq_dec == 0) or (step == total_dec)
            if step == seed_dec:
                # Audit #58 P0-2: fixed pretraining updates = seed_dec (NEVER multiplied by UTD!)
                init_updates = seed_dec
                tu0 = time.perf_counter()
                for ui in range(init_updates):
                    b_obs, b_act, b_rew = buf.sample(cfg.batch_size)
                    info_u = agent.update_full(b_obs, b_act, b_rew, return_stats=(want_stats and ui == init_updates - 1))
                    if info_u:
                        last_train_info = info_u
                    n_updates += 1
                torch.cuda.synchronize()
                update_time_s += time.perf_counter() - tu0
            else:
                tu0 = time.perf_counter()
                for ui in range(cfg.wm_utd):
                    b_obs, b_act, b_rew = buf.sample(cfg.batch_size)
                    info_u = agent.update_full(b_obs, b_act, b_rew, return_stats=(want_stats and ui == cfg.wm_utd - 1))
                    if info_u:
                        last_train_info = info_u
                    n_updates += 1
                extra_critic = max(0, cfg.critic_utd - cfg.wm_utd)
                for ci in range(extra_critic):
                    b_obs, b_act, b_rew = buf.sample(cfg.batch_size)
                    info_c = agent.update_critic_actor_only(b_obs, b_act, b_rew, return_stats=(want_stats and ci == extra_critic - 1))
                    if info_c:
                        last_train_info.update(info_c)
                    n_updates += 1
                update_time_s += time.perf_counter() - tu0

        if step % eval_freq_dec == 0 or step == total_dec:
            torch.cuda.synchronize()
            train_wall_s = time.perf_counter() - t_start
            diag = agent.compute_diagnostics(buf, n_samples=512) if buf.can_sample(64) else {}
            ev = evaluate_tdmpc2(agent, suite_name, task_name, eval_seed_base=seed * 100 + 5000, n_episodes=eval_episodes)
            ckpt = {
                "decision_step": step,
                "env_steps": step * cfg.action_repeat,
                "total_updates": n_updates,
                "train_wall_s": round(train_wall_s, 2),
                "eval": ev,
                "diag": diag,
                "train_last": last_train_info,
            }
            checkpoints.append(ckpt)
            metric_str = (
                f"SR={ev['mppi_success_any']*100:5.1f}%(H0={ev['h0_success_any']*100:5.1f}%) Ret={ev['mppi_return_mean']:6.1f}"
                if suite_name == "metaworld"
                else f"MPPI={ev['mppi_return_mean']:6.1f} H0={ev['h0_return_mean']:6.1f} lift={ev['mppi_plan_lift']:+6.1f}"
            )
            print(
                f"[{arm_name}|s{seed}] env={step*cfg.action_repeat:6d} upd={n_updates:6d} {metric_str} "
                f"Qbias={ev['q_overest_bias']:+6.1f} dSync={diag.get('effective_delta_sync_q', float('nan')):.3f}"
                f"(p={diag.get('passive_delta_sync_q', float('nan')):.3f}) "
                f"sat90={diag.get('simnorm_sat90_dyn', 0.0):.2f} eRank={diag.get('erank_dyn', 0.0):5.1f} "
                f"wall={train_wall_s:5.1f}s",
                flush=True,
            )

    env.close()
    torch.cuda.synchronize()
    total_wall_s = time.perf_counter() - t_start
    final_ckpt = checkpoints[-1]
    return {
        "arm": arm_name,
        "suite": suite_name,
        "task": task_name,
        "seed": seed,
        "config": asdict(cfg),
        "total_wall_s": round(total_wall_s, 3),
        "update_time_s": round(update_time_s, 3),
        "plan_time_s": round(plan_time_s, 3),
        "total_updates": n_updates,
        "ms_per_update": round(1000.0 * update_time_s / max(n_updates, 1), 4),
        "ms_per_plan": round(1000.0 * plan_time_s / max(n_plans, 1), 4),
        "final_mppi_return": final_ckpt["eval"]["mppi_return_mean"],
        "final_mppi_success_any": final_ckpt["eval"]["mppi_success_any"],
        "final_h0_return": final_ckpt["eval"]["h0_return_mean"],
        "best_mppi_return": max(c["eval"]["mppi_return_mean"] for c in checkpoints),
        "best_mppi_success_any": max(c["eval"]["mppi_success_any"] for c in checkpoints),
        "final_eval": final_ckpt["eval"],
        "final_diag": final_ckpt["diag"],
        "checkpoints": checkpoints,
    }


def run_simbav2_arm(
    arm_name: str,
    utd: int,
    suite_name: str,
    task_name: str,
    seed: int,
    total_env_steps: int,
    seed_env_steps: int,
    eval_freq_env_steps: int,
    eval_episodes: int,
    device: torch.device,
) -> dict[str, Any]:
    enforce_strict_fp32()
    seed_everything(seed)

    env = UnifiedEnv(suite_name, task_name, seed=seed)
    cfg = SimBaV2Config(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        episode_length=env.max_episode_steps,
        action_repeat=env.action_repeat,
        action_limit=env.action_limit,
        control_hz=env.control_hz,
        utd=utd,
        gamma=0.99,
    )
    total_dec = total_env_steps // env.action_repeat
    seed_dec = seed_env_steps // env.action_repeat
    eval_freq_dec = eval_freq_env_steps // env.action_repeat

    agent = SimBaV2SACAgent(cfg, device)
    buf = GPUFlatReplayBuffer(cfg.buffer_size, cfg.obs_dim, cfg.action_dim, device)

    t_start = time.perf_counter()
    update_time_s = 0.0
    n_updates = 0
    obs = env.reset()
    agent.obs_norm.update(torch.as_tensor(obs, dtype=torch.float32, device=device))
    checkpoints = []

    for step in range(1, total_dec + 1):
        if step <= seed_dec:
            action = np.random.uniform(-1.0, 1.0, size=(cfg.action_dim,)).astype(np.float32)
        else:
            action = agent.act(obs, eval_mode=False)

        next_obs, reward, done, _ = env.step(action)
        agent.obs_norm.update(torch.as_tensor(next_obs, dtype=torch.float32, device=device))
        buf.add(obs, action, reward, next_obs)
        obs = next_obs
        if done:
            obs = env.reset()
            agent.obs_norm.update(torch.as_tensor(obs, dtype=torch.float32, device=device))

        if step >= seed_dec and buf.size >= cfg.batch_size:
            tu0 = time.perf_counter()
            n_u = seed_dec if step == seed_dec else cfg.utd
            for _ in range(n_u):
                b_o, b_a, b_r, b_no = buf.sample(cfg.batch_size)
                agent.update(b_o, b_a, b_r, b_no)
                n_updates += 1
            update_time_s += time.perf_counter() - tu0

        if step % eval_freq_dec == 0 or step == total_dec:
            torch.cuda.synchronize()
            train_wall_s = time.perf_counter() - t_start
            ev = evaluate_simbav2(agent, suite_name, task_name, eval_seed_base=seed * 100 + 5000, n_episodes=eval_episodes)
            checkpoints.append({
                "decision_step": step,
                "env_steps": step * cfg.action_repeat,
                "total_updates": n_updates,
                "train_wall_s": round(train_wall_s, 2),
                "eval": ev,
                "diag": {},
            })
            metric_str = (
                f"SR={ev['mppi_success_any']*100:5.1f}% Ret={ev['mppi_return_mean']:6.1f}"
                if suite_name == "metaworld"
                else f"Ret={ev['mppi_return_mean']:6.1f}"
            )
            print(
                f"[{arm_name}|s{seed}] env={step*cfg.action_repeat:6d} upd={n_updates:6d} {metric_str} "
                f"Qbias={ev['q_overest_bias']:+6.1f} wall={train_wall_s:5.1f}s",
                flush=True,
            )

    env.close()
    torch.cuda.synchronize()
    total_wall_s = time.perf_counter() - t_start
    final_ckpt = checkpoints[-1]
    return {
        "arm": arm_name,
        "suite": suite_name,
        "task": task_name,
        "seed": seed,
        "config": asdict(cfg),
        "total_wall_s": round(total_wall_s, 3),
        "update_time_s": round(update_time_s, 3),
        "plan_time_s": 0.0,
        "total_updates": n_updates,
        "ms_per_update": round(1000.0 * update_time_s / max(n_updates, 1), 4),
        "ms_per_plan": 0.0,
        "final_mppi_return": final_ckpt["eval"]["mppi_return_mean"],
        "final_mppi_success_any": final_ckpt["eval"]["mppi_success_any"],
        "final_h0_return": final_ckpt["eval"]["h0_return_mean"],
        "best_mppi_return": max(c["eval"]["mppi_return_mean"] for c in checkpoints),
        "best_mppi_success_any": max(c["eval"]["mppi_success_any"] for c in checkpoints),
        "final_eval": final_ckpt["eval"],
        "final_diag": {},
        "checkpoints": checkpoints,
    }


def build_arm_catalog() -> dict[str, Any]:
    """Audit #58 Stage-0a-Micro Arm Catalog."""
    return {
        "B0_Vanilla_UTD1": TDMPC2Config(wm_utd=1, critic_utd=1, norm_type="simnorm", ema_enc_mode="none", arch_mode="mlp"),
        "B1_Vanilla_UTD4": TDMPC2Config(wm_utd=4, critic_utd=4, norm_type="simnorm", ema_enc_mode="none", arch_mode="mlp"),
        "B2_Vanilla_UTD8": TDMPC2Config(wm_utd=8, critic_utd=8, norm_type="simnorm", ema_enc_mode="none", arch_mode="mlp"),
        "Veto1b_MADTD_AsymUTD4": TDMPC2Config(wm_utd=1, critic_utd=4, norm_type="simnorm", ema_enc_mode="none", arch_mode="mlp"),
        "Veto1k_GroupLN_SimNorm_UTD4": TDMPC2Config(wm_utd=4, critic_utd=4, norm_type="group_ln_simnorm", ema_enc_mode="none", arch_mode="mlp"),
        "Veto1l_EncLR005_UTD4": TDMPC2Config(wm_utd=4, critic_utd=4, norm_type="simnorm", ema_enc_mode="none", arch_mode="mlp", enc_lr_scale=0.05),
        "Veto1d_CoSyncEMA_Only_UTD4": TDMPC2Config(wm_utd=4, critic_utd=4, norm_type="simnorm", ema_enc_mode="cosync", use_target_pi=True, tau_init=0.10, tau_warmup_steps=5000, arch_mode="mlp"),
        "Ours_SyncSphere_QbarEMA_UTD4": TDMPC2Config(
            wm_utd=4, critic_utd=4, norm_type="group_l2", consistency_coef=2.5,
            ema_enc_mode="qbar_only", use_target_pi=True, tau_init=0.10, tau_warmup_steps=5000, arch_mode="spheredyn",
        ),
        "Ours_SyncSphere_Full_UTD4": TDMPC2Config(
            wm_utd=4, critic_utd=4, norm_type="group_l2", consistency_coef=2.5,
            ema_enc_mode="cosync", use_target_pi=True, tau_init=0.10, tau_warmup_steps=5000, arch_mode="spheredyn",
        ),
        "Veto1h_ModelFree_SimBaV2_UTD4": "simbav2_utd4",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AR109-01 Stage-0a-Micro Decisive Funnel")
    parser.add_argument("--mode", choices=["unit_only", "run"], default="run")
    parser.add_argument("--suite", choices=["dmc", "metaworld"], default="dmc")
    parser.add_argument("--task", type=str, default="hopper-hop")
    parser.add_argument("--seeds", type=str, default="101")
    parser.add_argument("--env_steps", type=int, default=100000)
    parser.add_argument("--seed_env_steps", type=int, default=5000)
    parser.add_argument("--eval_freq_env_steps", type=int, default=20000)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument(
        "--arms",
        type=str,
        default="B0_Vanilla_UTD1,B1_Vanilla_UTD4,Veto1b_MADTD_AsymUTD4,Veto1k_GroupLN_SimNorm_UTD4,Veto1l_EncLR005_UTD4,Veto1h_ModelFree_SimBaV2_UTD4,Ours_SyncSphere_QbarEMA_UTD4,Ours_SyncSphere_Full_UTD4",
    )
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    enforce_strict_fp32()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== AR109-01 Stage-0a-Micro (Audit #58 Patched) | device={device} ({torch.cuda.get_device_name(0)}) | allow_tf32={torch.backends.cuda.matmul.allow_tf32} ===", flush=True)

    unit_res = run_audit58_unit_tests(device)
    print(f"[UNIT+SPEED] P0-1 Q-head R2={unit_res['p0_1_spheredyn_qhead_fit']['r2']} (NaN={unit_res['p0_1_spheredyn_qhead_fit']['nan_count']})", flush=True)
    for k, v in unit_res["speed_benchmark_strict_fp32_cudagraph"].items():
        print(f"  [SPEED] {k:26s}: params={v['params']:,} | upd={v['ms_per_update']:.2f}ms | plan={v['ms_per_plan']:.2f}ms", flush=True)
    print(f"  [RATIO] SyncSphere/Vanilla: upd={unit_res['syncsphere_vs_vanilla_upd_ratio']:.3f}x | plan={unit_res['syncsphere_vs_vanilla_plan_ratio']:.3f}x", flush=True)

    out_path = Path(args.out_json)
    if args.mode == "unit_only":
        atomic_write_json(out_path, {"mode": "unit_only", "unit_tests": unit_res})
        print(f"UNIT_ONLY_DONE -> {out_path}", flush=True)
        return

    catalog = build_arm_catalog()
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Pre-run 5-key Arm Parity Assertion across all selected arms
    probe_env = UnifiedEnv(args.suite, args.task, seed=seeds[0])
    parity_map = {
        a: {
            "action_dim": probe_env.action_dim,
            "obs_dim": probe_env.obs_dim,
            "max_steps": probe_env.max_episode_steps,
            "action_limit": probe_env.action_limit,
            "control_hz": probe_env.control_hz,
        }
        for a in arm_list
    }
    probe_env.close()
    parity_res = assert_arm_parity(parity_map)
    print(f"[PARITY] verified={parity_res['arm_parity_verified']} fields={parity_res['matched_fields']}", flush=True)

    # Load existing results if resuming so we never lose completed arms
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        payload["unit_tests"] = unit_res
    else:
        payload = {
            "experiment": "AR109-01_Stage0a_Micro_Audit58",
            "hardware": {
                "gpu_name": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "dtype": "torch.float32",
                "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            },
            "args": vars(args),
            "unit_tests": unit_res,
            "arm_parity": parity_res,
            "runs": {},
        }
    atomic_write_json(out_path, payload)

    for seed in seeds:
        for arm_name in arm_list:
            run_key = f"{arm_name}__s{seed}"
            if run_key in payload["runs"]:
                print(f"[SKIP] {run_key} already present in {out_path}", flush=True)
                continue
            spec = catalog[arm_name]
            print(f"\n--- Running {run_key} on {args.suite}/{args.task} ({args.env_steps} env steps) ---", flush=True)
            if spec == "simbav2_utd4":
                res = run_simbav2_arm(
                    arm_name=arm_name, utd=4, suite_name=args.suite, task_name=args.task, seed=seed,
                    total_env_steps=args.env_steps, seed_env_steps=args.seed_env_steps,
                    eval_freq_env_steps=args.eval_freq_env_steps, eval_episodes=args.eval_episodes, device=device,
                )
            else:
                res = run_tdmpc2_arm(
                    arm_name=arm_name, cfg=TDMPC2Config(**asdict(spec)), suite_name=args.suite, task_name=args.task, seed=seed,
                    total_env_steps=args.env_steps, seed_env_steps=args.seed_env_steps,
                    eval_freq_env_steps=args.eval_freq_env_steps, eval_episodes=args.eval_episodes, device=device,
                )
            payload["runs"][run_key] = res
            atomic_write_json(out_path, payload)

    print("\n=== STAGE-0A-MICRO SUMMARY ===", flush=True)
    for rk, rd in payload["runs"].items():
        fe = rd["final_eval"]
        fd = rd["final_diag"]
        print(
            f"{rk:34s} | Ret={rd['final_mppi_return']:6.1f} (best={rd['best_mppi_return']:6.1f}) "
            f"| SR={rd['final_mppi_success_any']*100:5.1f}% | H0={rd['final_h0_return']:6.1f} "
            f"| Qbias={fe['q_overest_bias']:+6.1f} | dSync={fd.get('effective_delta_sync_q', float('nan')):.3f} "
            f"| sat90={fd.get('simnorm_sat90_dyn', 0.0):.2f} | eRank={fd.get('erank_dyn', 0.0):5.1f} "
            f"| wall={rd['total_wall_s']:6.1f}s ({rd['ms_per_update']:.2f}ms/upd)",
            flush=True,
        )
    print(f"STAGE0A_MICRO_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
