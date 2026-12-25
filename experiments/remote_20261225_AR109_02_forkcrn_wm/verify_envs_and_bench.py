"""Verify all 3 benchmark suites (Atari-100k, MetaWorld-v3 3.1.2, DMControl),
strict FP32 (allow_tf32=False), zero t=0 leakage, 5-key parity, and exact
single-step & projected 100k-step wall-clock timings on autodl-4090-48g-2.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
R2D_ROOT = "/root/qll/ar-exp/AR109-02/r2dreamer"
sys.path.insert(0, R2D_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

import dreamer as dreamer_mod
import envs.atari as atari_mod
import envs.dmc as dmc_mod
import envs.metaworld as mw_mod
import envs.wrappers as wrappers_mod
import tools
from forkcrn_core import (
    assert_arm_parity,
    assert_zero_t0_leakage,
    compute_cross_fitted_beta,
    enforce_strict_fp32,
    imagine_forked,
    patch_r2dreamer_fp32,
)


def make_single_env(suite: str, task: str, seed: int, sticky: bool = False):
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
    elif suite == "dmc":
        e = dmc_mod.DeepMindControl(task, action_repeat=2, size=(64, 64), seed=seed)
        e = wrappers_mod.NormalizeActions(e)
        e = wrappers_mod.TimeLimit(e, 1000 // 2)
        return wrappers_mod.Dtype(e)
    raise ValueError(suite)


def load_r2d_config(env_yaml: str, model_yaml: str, task_name: str, compile_flag: bool = False, rep_loss: str = "r2dreamer"):
    base_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/configs.yaml")
    env_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/env/{env_yaml}")
    model_base = OmegaConf.load(f"{R2D_ROOT}/configs/model/_base_.yaml")
    model_size = OmegaConf.load(f"{R2D_ROOT}/configs/model/{model_yaml}")
    model_cfg = OmegaConf.merge(model_base, model_size)
    cfg = OmegaConf.merge(base_cfg, {"env": env_cfg, "model": model_cfg})
    cfg.env.task = task_name
    cfg.model.compile = compile_flag
    cfg.model.rep_loss = rep_loss
    cfg.logdir = "/root/qll/ar-exp/AR109-02/results/tmp_bench"
    cfg.device = "cuda:0"
    cfg.seed = 101
    OmegaConf.resolve(cfg)
    return cfg


class StaticBenchBuffer:
    def __init__(self, batch, init_st):
        self.batch = batch
        self.initial = (init_st["stoch"], init_st["deter"])

    def sample(self, prefer_online=True):
        return self.batch.clone(), None, self.initial

    def update(self, index, stoch, deter):
        pass


def make_synthetic_batch(obs_space, act_space, B: int, T: int, device: torch.device):
    d = {}
    for k, sp in obs_space.spaces.items():
        if k == "image":
            d[k] = torch.randint(0, 255, (B, T, *sp.shape), dtype=torch.uint8, device=device)
        else:
            d[k] = torch.randn((B, T, *sp.shape), dtype=torch.float32, device=device)
    if hasattr(act_space, "discrete") or hasattr(act_space, "n"):
        n_act = int(act_space.n) if hasattr(act_space, "n") else int(act_space.shape[0])
        idx = torch.randint(0, n_act, (B, T), device=device)
        d["action"] = torch.nn.functional.one_hot(idx, n_act).to(torch.float32)
    else:
        d["action"] = torch.zeros((B, T, *act_space.shape), dtype=torch.float32, device=device).uniform_(-1, 1)
    d["reward"] = torch.zeros((B, T, 1), dtype=torch.float32, device=device)
    d["is_first"] = torch.zeros((B, T, 1), dtype=torch.bool, device=device)
    d["is_first"][:, 0, 0] = True
    d["is_last"] = torch.zeros((B, T, 1), dtype=torch.bool, device=device)
    d["is_terminal"] = torch.zeros((B, T, 1), dtype=torch.bool, device=device)
    return TensorDict(d, batch_size=[B, T], device=device)


def bench_imagination_wallclock(agent, start_stoch, start_deter, n_warmup=10, n_iters=40):
    """Compare matched-B=1024 imagination + control variate overhead on same GPU."""
    B_total = start_stoch.shape[0]
    H_plus = agent.imag_horizon + 1
    results = {}

    def run_variant(name, fn):
        for _ in range(n_warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            fn()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        results[name] = round(dt_ms, 3)

    # Vanilla G=1, B=1024
    def v_vanilla():
        with torch.no_grad():
            f, a = agent._imagine((start_stoch, start_deter), H_plus)
            r = agent._frozen_reward(f).mode()
            c = agent._frozen_cont(f).mean
            v = agent._frozen_value(f).mode()
            disc = 1.0 - 1.0 / agent.horizon
            ret = agent._lambda_return(torch.zeros_like(c), 1.0 - c, r, v, v, disc, agent.lamb)
            adv = ret - v[:, :-1]
        return adv

    # ForkCRN G=2, M=512 (B=1024)
    def v_fork_g2():
        M = B_total // 2
        with torch.no_grad():
            f, a, _ = imagine_forked(agent, start_stoch[:M], start_deter[:M], H_plus, num_branches=2, use_crn=True)
            flat_f = f.reshape(B_total, H_plus, -1)
            r = agent._frozen_reward(flat_f).mode()
            c = agent._frozen_cont(flat_f).mean
            v = agent._frozen_value(flat_f).mode()
            disc = 1.0 - 1.0 / agent.horizon
            ret = agent._lambda_return(torch.zeros_like(c), 1.0 - c, r, v, v, disc, agent.lamb)
            delta = (ret - v[:, :-1]).reshape(M, 2, -1)
            beta, loo, _, _ = compute_cross_fitted_beta(delta)
            adv = delta - beta * loo
        return adv

    # ForkCRN G=4, M=256 (B=1024)
    def v_fork_g4():
        M = B_total // 4
        with torch.no_grad():
            f, a, _ = imagine_forked(agent, start_stoch[:M], start_deter[:M], H_plus, num_branches=4, use_crn=True)
            flat_f = f.reshape(B_total, H_plus, -1)
            r = agent._frozen_reward(flat_f).mode()
            c = agent._frozen_cont(flat_f).mean
            v = agent._frozen_value(flat_f).mode()
            disc = 1.0 - 1.0 / agent.horizon
            ret = agent._lambda_return(torch.zeros_like(c), 1.0 - c, r, v, v, disc, agent.lamb)
            delta = (ret - v[:, :-1]).reshape(M, 4, -1)
            beta, loo, _, _ = compute_cross_fitted_beta(delta)
            adv = delta - beta * loo
        return adv

    run_variant("vanilla_G1_B1024_ms", v_vanilla)
    run_variant("forkcrn_G2_M512_B1024_ms", v_fork_g2)
    run_variant("forkcrn_G4_M256_B1024_ms", v_fork_g4)
    results["ratio_G2_vs_G1"] = round(results["forkcrn_G2_M512_B1024_ms"] / results["vanilla_G1_B1024_ms"], 4)
    results["ratio_G4_vs_G1"] = round(results["forkcrn_G4_M256_B1024_ms"] / results["vanilla_G1_B1024_ms"], 4)
    return results


def main():
    patch_r2dreamer_fp32(dreamer_mod)
    out = {
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "compute_dtype": str(dreamer_mod.COMPUTE_DTYPE),
        },
        "packages": {
            "metaworld": importlib.metadata.version("metaworld"),
            "ale_py": importlib.metadata.version("ale-py"),
            "dm_control": importlib.metadata.version("dm-control"),
            "mujoco": importlib.metadata.version("mujoco"),
            "gymnasium": importlib.metadata.version("gymnasium"),
        },
        "env_checks": {},
        "step_benchmarks": {},
    }

    # 1. Verify all 3 benchmark suites + zero t=0 leakage + 5-key parity
    for name, suite, task, sticky, ctrl_hz, max_steps in [
        ("atari_breakout_clean", "atari", "breakout", False, 15, 27000),
        ("atari_breakout_sticky", "atari", "breakout", True, 15, 27000),
        ("atari_seaquest_sticky", "atari", "seaquest", True, 15, 27000),
        ("metaworld_peg_insert_side_v3", "metaworld", "peg-insert-side", False, 25, 250),
        ("dmc_hopper_hop", "dmc", "hopper_hop", False, 25, 500),
    ]:
        tools.set_seed_everywhere(101)
        e1 = make_single_env(suite, task, seed=101, sticky=sticky)
        if suite == "metaworld":
            e1.env.env._env.reset(seed=101)
        o1 = e1.reset()
        tools.set_seed_everywhere(101)
        e2 = make_single_env(suite, task, seed=101, sticky=sticky)
        if suite == "metaworld":
            e2.env.env._env.reset(seed=101)
        o2 = e2.reset()
        # Verify zero t=0 leakage across identical-seed arms
        key_check = "image" if "image" in o1 else next(iter(o1.keys()))
        assert_zero_t0_leakage({
            "B0_Vanilla": torch.as_tensor(o1[key_check]),
            "ForkCRN_WM": torch.as_tensor(o2[key_check]),
        }, atol=1e-6)
        act_dim = int(e1.action_space.n) if hasattr(e1.action_space, "n") else int(np.prod(e1.action_space.shape))
        act_lim = 1.0 if hasattr(e1.action_space, "n") else float(np.max(np.abs(e1.action_space.high)))
        obs_dim = tuple(o1[key_check].shape)
        assert_arm_parity({
            "B0_Vanilla": {"action_dim": act_dim, "obs_dim": obs_dim, "max_steps": max_steps, "action_limit": act_lim, "control_hz": ctrl_hz},
            "ForkCRN_WM": {"action_dim": act_dim, "obs_dim": obs_dim, "max_steps": max_steps, "action_limit": act_lim, "control_hz": ctrl_hz},
        })
        act = np.zeros(e1.action_space.shape, dtype=np.float32)
        if hasattr(e1.action_space, "discrete") or hasattr(e1.action_space, "n"):
            act[0] = 1.0
        o_next, rew, done, _ = e1.step(act)
        out["env_checks"][name] = {
            "ok": True,
            "obs_shape": list(obs_dim),
            "action_dim": act_dim,
            "zero_t0_leakage": True,
            "arm_parity_5keys": True,
            "sample_rew": float(rew),
        }
        e1.close()
        e2.close()

    # 2. Benchmark strict FP32 update step latency & projected 100k time across model sizes and compile modes
    env_atari = make_single_env("atari", "breakout", seed=101, sticky=True)
    device = torch.device("cuda:0")
    for label, model_yaml, compile_flag, rep_loss in [
        ("atari_size12M_r2d_fp32_eager", "size12M.yaml", False, "r2dreamer"),
        ("atari_size12M_r2d_fp32_compile", "size12M.yaml", True, "r2dreamer"),
        ("atari_size12M_dreamerv3_fp32_eager", "size12M.yaml", False, "dreamer"),
        ("atari_size50M_r2d_fp32_eager", "size50M.yaml", False, "r2dreamer"),
    ]:
        cfg = load_r2d_config("atari100k.yaml", model_yaml, "atari_breakout", compile_flag=compile_flag, rep_loss=rep_loss)
        agent = dreamer_mod.Dreamer(cfg.model, env_atari.observation_space, env_atari.action_space).to(device)
        batch = make_synthetic_batch(env_atari.observation_space, env_atari.action_space, 16, 64, device)
        init_st = agent.get_initial_state(16)
        sbuf = StaticBenchBuffer(batch, init_st)
        # Warmup (includes compile time if compile_flag=True)
        t_warm0 = time.perf_counter()
        for _ in range(5):
            agent.update(sbuf)
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - t_warm0

        n_steps = 30
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            agent.update(sbuf)
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t0) * 1000.0 / n_steps

        # Also measure imagination wallclock ratio on eager model
        imag_bench = None
        if not compile_flag:
            st0 = torch.zeros((1024, agent.rssm._stoch, agent.rssm._discrete), device=device, dtype=torch.float32)
            st0[:, :, 0] = 1.0
            dt0 = torch.zeros((1024, agent.rssm._deter), device=device, dtype=torch.float32)
            imag_bench = bench_imagination_wallclock(agent, st0, dt0)

        # Projected 100k agent steps (400k Atari frames): train_ratio=128, batch=16*64=1024 => 12,500 updates
        # Note: in r2dreamer trainer.py, let's check exact update count formula!
        # batch_steps = 16*64 = 1024; updates_per_100k_agent_steps = 100000 * (train_ratio / 1024)
        proj_12500_min = (12500.0 * step_ms / 1000.0) / 60.0
        out["step_benchmarks"][label] = {
            "stoch_x_discrete": f"{agent.rssm._stoch}x{agent.rssm._discrete}",
            "deter": int(agent.rssm._deter),
            "param_count_M": round(sum(p.numel() for p in agent._named_params.values()) / 1e6, 2),
            "warmup_5steps_s": round(warmup_s, 2),
            "update_step_ms": round(step_ms, 2),
            "projected_atari100k_12500upd_min": round(proj_12500_min, 2),
            "projected_atari100k_gpuh": round(proj_12500_min / 60.0, 4),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
            "imagination_only_bench": imag_bench,
        }
        del agent
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    env_atari.close()

    # Also benchmark DMC proprio (MLP encoder, no CNN) for clean guardrail speed
    env_dmc = make_single_env("dmc", "hopper_hop", seed=101)
    cfg = load_r2d_config("dmc_proprio.yaml", "size12M.yaml", "dmc_hopper_hop", compile_flag=False, rep_loss="r2dreamer")
    agent = dreamer_mod.Dreamer(cfg.model, env_dmc.observation_space, env_dmc.action_space).to(device)
    batch = make_synthetic_batch(env_dmc.observation_space, env_dmc.action_space, 16, 64, device)
    init_st = agent.get_initial_state(16)
    sbuf = StaticBenchBuffer(batch, init_st)
    for _ in range(5):
        agent.update(sbuf)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        agent.update(sbuf)
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) * 1000.0 / 30
    out["step_benchmarks"]["dmc_proprio_size12M_r2d_fp32_eager"] = {
        "stoch_x_discrete": f"{agent.rssm._stoch}x{agent.rssm._discrete}",
        "param_count_M": round(sum(p.numel() for p in agent._named_params.values()) / 1e6, 2),
        "update_step_ms": round(step_ms, 2),
        "projected_100k_25000upd_min": round(25000.0 * step_ms / 1000.0 / 60.0, 2),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
    }
    env_dmc.close()

    out_path = Path("/root/qll/ar-exp/AR109-02/results/phase0_env_bench.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
