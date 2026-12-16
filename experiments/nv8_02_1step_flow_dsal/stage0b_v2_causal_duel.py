#!/usr/bin/env python3
"""
NV8-02 Stage-0b v2 Pure Causal Disentanglement Duel (Public 3D RoboMimic Square-PH & Can-PH)
=============================================================================================
基于 Stage-0b v1 实测惊人发现开展最严苛的单一变量因果拆解（杜绝把"仅喂入 a_s"误算作新机制）：
  - v1 实测：dsal_fixed=58%, MeanFlow+H=65%, ICLR'26 Oral MVP+DM1+H=67%,
    DSAL闭式目标+iid MeanFlow (ablation_as_cond_iid) = 73.0% (Can-PH 96.0% 追平16-step Oracle!),
    而旧版非稳态 OU 桥核 (a_s+eta_OU, 边界方差萎缩至0.10) 在 Square-PH 飙至 60.0% 却在 Can-PH 跌至 74.0%。
  - 本 v2 单一变量严格剥离 4 个公平 1-Step 钢人与完整机制（全部喂入同等 a_s 条件防 G8 信息不对称！）：
    1. steelman_as_cond_only     : MeanFlow + a_s 条件（仅喂前一动作，无 DSAL 闭式收缩扰动目标，iid 白噪声）
    2. steelman_mvp_as_cond      : ICLR'26 Oral MVP (IVC) + DM1 分散正则 + a_s 条件（满配公平顶会 SOTA！）
    3. ours_dsal_mf_iid          : DSAL 闭式物理收缩解析目标 a*(tau) + delta 扰动 + MeanFlow (iid 白噪声)
    4. ours_dsal_mf_statOU       : 完整 DS-FlowMap-v2 = DSAL 闭式收缩目标 + 稳态单位边缘方差物理 OU 相关核
                                   Cov(eta_i, eta_j) = exp(-k|tau_i - tau_j|)（每步边缘严格 N(0,1) 零支撑萎缩！）
  - 同步评估 d=1 (50ms) 与 d=2 (100ms) 双真实异步延迟档，严格 FP32 allow_tf32=False，同 RTX 5090 同 CRN 50 局。
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0b_dsflowmap_duel as base


def build_stationary_unit_ou_cholesky(horizon: int = 16, dt0: float = 0.05, decay_k: float = 6.0) -> torch.Tensor:
    """
    稳态单位边缘方差物理时间 OU 协方差核的精确解析 Cholesky 因子 L (H, H):
      Cov(eta(tau_i), eta(tau_j)) = exp(-k * |tau_i - tau_j|)
    性质：
      1) 任意单步边缘分布严格为标准 N(0, 1)（零支撑集萎缩，完美覆盖大加速转向）；
      2) 相邻物理步相关系数 rho = exp(-k * dt0) = exp(-0.3) ~= 0.741，大幅抑制高频时间白噪声与 JVP 导数方差；
      3) 对应一阶稳态物理 OU 过程 d(eta) = -k*eta*dtau + sqrt(2k)*dW，与 DSAL 收缩率 k 同源统一！
    """
    taus = np.arange(1, horizon + 1, dtype=np.float64) * float(dt0)
    K = np.exp(-float(decay_k) * np.abs(taus[:, None] - taus[None, :]))
    K = K + 1e-6 * np.eye(horizon, dtype=np.float64)
    L = np.linalg.cholesky(K)
    return torch.from_numpy(L.astype(np.float32))


class StationaryOUMeanFlowHead(base.MeanFlowUnifiedHead):
    """继承统一架构（完全同参数量 ~1.8M），仅重写 sample_source 为零均值单位边缘方差稳态 OU 核。"""

    def sample_source(
        self, B: int, device: torch.device, a_s: torch.Tensor | None, generator: torch.Generator | None
    ) -> torch.Tensor:
        xi = torch.randn((B, self.horizon, self.act_dim), device=device, dtype=torch.float32, generator=generator)
        if self.ou_L is None:
            return xi
        # 6-DoF 运动通道：零均值、严格单位边缘方差的物理时间相关 OU 过程；夹爪保持标准高斯
        eta6 = torch.einsum("ij,bjd->bid", self.ou_L, xi[:, :, :6])
        return torch.cat([eta6, xi[:, :, 6:7]], dim=-1)


def train_causal_models(
    task_name: str,
    hdf5_path: str,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    horizon: int = 16,
    obs_horizon: int = 2,
    dt0: float = 0.05,
    dsal_k: float = 6.0,
) -> dict[str, Any]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    demos, env_args = base.load_robomimic_demos(hdf5_path, max_demos=200)
    obs_cond, prev_act, chunks, masks, obs_norm = base.build_training_windows(
        demos, obs_horizon=obs_horizon, pred_horizon=horizon
    )
    N, obs_dim = obs_cond.shape
    act_dim = chunks.shape[-1]

    obs_t = torch.from_numpy(obs_cond).to(device=device, dtype=torch.float32)
    prev_t = torch.from_numpy(prev_act).to(device=device, dtype=torch.float32)
    chunk_t = torch.from_numpy(chunks).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(masks).to(device=device, dtype=torch.float32)
    grid_taus = (torch.arange(1, horizon + 1, device=device, dtype=torch.float32) * dt0).unsqueeze(0)
    decay_grid = torch.exp(-dsal_k * grid_taus).unsqueeze(-1)  # (1, H, 1)
    stat_ou_L = build_stationary_unit_ou_cholesky(horizon=horizon, dt0=dt0, decay_k=dsal_k)

    def _train_one(model: StationaryOUMeanFlowHead, kind: str) -> tuple[StationaryOUMeanFlowHead, dict[str, Any]]:
        t0 = time.time()
        model = model.to(device=device, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 5_000_000
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        g = torch.Generator(device=device)
        seed_map = {"as_cond_only": 101, "mvp_as_cond": 102, "dsal_mf_iid": 103, "dsal_mf_statOU": 104}
        g.manual_seed(seed + seed_map[kind])
        last_loss = 0.0

        for ep in range(epochs):
            perm = torch.randperm(N, generator=g, device=device)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                ob, pa, ch, mk = obs_t[idx], prev_t[idx], chunk_t[idx], mask_t[idx]
                B = ob.shape[0]
                opt.zero_grad(set_to_none=True)

                if kind in ("dsal_mf_iid", "dsal_mf_statOU"):
                    # DSAL 闭式物理收缩解析流形监督：扰动 a_s -> 闭式解析吸引轨线 a*(tau)
                    pert_mask = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    delta = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.12 * pert_mask
                    delta[:, 6] = 0.0
                    a_s_in = torch.clamp(pa + delta, -1.0, 1.0)
                    eff_delta = a_s_in - pa
                    x_data = ch.clone()
                    x_data[:, :, :6] = ch[:, :, :6] + decay_grid * eff_delta[:, :6].unsqueeze(1)
                else:
                    # 公平基线：直接喂入真实 a_s，监督原始 chunk（无 DSAL 物理收缩扰动）
                    a_s_in = pa
                    x_data = ch

                x_src = model.sample_source(B, device, a_s=a_s_in, generator=g)
                t1 = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                t2 = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                t_hi = torch.maximum(t1, t2)
                r_lo = torch.minimum(t1, t2)
                eq_mask = (torch.rand((B,), device=device, generator=g) < 0.5)
                r_in = torch.where(eq_mask, t_hi, r_lo)
                t_in = t_hi

                t3 = t_in.view(B, 1, 1)
                z_t = (1.0 - t3) * x_data + t3 * x_src
                v_t = x_src - x_data

                u_pred, feat = model.forward_with_feat(ob, z_t, r_in, t_in, a_s=a_s_in)

                def _u_fn(z_arg: torch.Tensor, r_arg: torch.Tensor, t_arg: torch.Tensor) -> torch.Tensor:
                    return model(ob, z_arg, r_arg, t_arg, a_s=a_s_in)

                with torch.no_grad():
                    _, dudt = torch.func.jvp(
                        _u_fn,
                        (z_t.detach(), r_in.detach(), t_in.detach()),
                        (v_t.detach(), torch.zeros_like(r_in), torch.ones_like(t_in)),
                    )
                u_tgt = (v_t - (t_in - r_in).view(B, 1, 1) * dudt).detach()
                diff_sq = ((u_pred - u_tgt) ** 2).mean(dim=-1)
                sample_err = (diff_sq * mk).sum(dim=-1) / mk.sum(dim=-1).clamp_min(1.0)
                w_adp = 1.0 / (sample_err.detach() + 1e-2).pow(0.5)
                loss = (w_adp * sample_err).mean()

                if kind == "mvp_as_cond":
                    u_inst = model(ob, z_t, t_in, t_in, a_s=a_s_in)
                    ivc_err = (((u_inst - v_t) ** 2).mean(dim=-1) * mk).sum() / mk.sum().clamp_min(1.0)
                    loss = loss + 0.5 * ivc_err + 0.05 * base.dispersive_reg_loss(feat)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()
            last_loss = ep_loss / max(1, n_b)
        return model.eval(), {"params": int(n_params), "train_sec": round(time.time() - t0, 2), "final_loss": round(last_loss, 6)}

    m_as, i_as = _train_one(StationaryOUMeanFlowHead(obs_dim, act_dim, horizon=horizon, cond_as=True, ou_cholesky=None), "as_cond_only")
    m_mvp, i_mvp = _train_one(StationaryOUMeanFlowHead(obs_dim, act_dim, horizon=horizon, cond_as=True, ou_cholesky=None), "mvp_as_cond")
    m_iid, i_iid = _train_one(StationaryOUMeanFlowHead(obs_dim, act_dim, horizon=horizon, cond_as=True, ou_cholesky=None), "dsal_mf_iid")
    m_ou, i_ou = _train_one(StationaryOUMeanFlowHead(obs_dim, act_dim, horizon=horizon, cond_as=True, ou_cholesky=stat_ou_L), "dsal_mf_statOU")

    def _bench(fn) -> float:
        for _ in range(30):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return round(1000.0 * (time.perf_counter() - t0) / 200, 4)

    ob1, pa1 = obs_t[:1], prev_t[:1]
    infos = {
        "steelman_as_cond_only": {**i_as, "latency_ms_gpu": _bench(lambda: m_as.sample_1step(ob1, a_s=pa1))},
        "steelman_mvp_as_cond": {**i_mvp, "latency_ms_gpu": _bench(lambda: m_mvp.sample_1step(ob1, a_s=pa1))},
        "ours_dsal_mf_iid": {**i_iid, "latency_ms_gpu": _bench(lambda: m_iid.sample_1step(ob1, a_s=pa1))},
        "ours_dsal_mf_statOU": {**i_ou, "latency_ms_gpu": _bench(lambda: m_ou.sample_1step(ob1, a_s=pa1))},
    }
    print(f"[TRAIN {task_name}] " + " | ".join(f"{k}:{v['final_loss']:.4f}({v['latency_ms_gpu']:.2f}ms)" for k, v in infos.items()), flush=True)

    return {
        "task": task_name,
        "env_args": env_args,
        "obs_norm": obs_norm.to_dict(),
        "obs_dim": int(obs_dim),
        "act_dim": int(act_dim),
        "horizon": int(horizon),
        "obs_horizon": int(obs_horizon),
        "dt0": float(dt0),
        "stat_ou_L_cpu": stat_ou_L.cpu(),
        "models_cpu": {
            "steelman_as_cond_only": {k: v.detach().cpu() for k, v in m_as.state_dict().items()},
            "steelman_mvp_as_cond": {k: v.detach().cpu() for k, v in m_mvp.state_dict().items()},
            "ours_dsal_mf_iid": {k: v.detach().cpu() for k, v in m_iid.state_dict().items()},
            "ours_dsal_mf_statOU": {k: v.detach().cpu() for k, v in m_ou.state_dict().items()},
        },
        "train_info": infos,
    }


_W: dict[str, Any] = {}


def _init_w(bundle: dict[str, Any]) -> None:
    import robosuite

    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    ea = bundle["env_args"]
    ek = dict(ea["env_kwargs"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = robosuite.make(ea["env_name"], **ek)

    od, ad, H = bundle["obs_dim"], bundle["act_dim"], bundle["horizon"]
    models = {}
    for k in ("steelman_as_cond_only", "steelman_mvp_as_cond", "ours_dsal_mf_iid", "ours_dsal_mf_statOU"):
        L = bundle["stat_ou_L_cpu"] if k == "ours_dsal_mf_statOU" else None
        m = StationaryOUMeanFlowHead(od, ad, horizon=H, cond_as=True, ou_cholesky=L)
        m.load_state_dict(bundle["models_cpu"][k])
        m.eval()
        models[k] = m

    _W.clear()
    _W.update({"env": env, "obs_norm": base.Normalizer.from_dict(bundle["obs_norm"]), "models": models, "obs_horizon": bundle["obs_horizon"], "dt0": bundle["dt0"]})


def _eval_ep(job: dict[str, Any]) -> dict[str, Any]:
    env = _W["env"]
    obs_norm = _W["obs_norm"]
    models = _W["models"]
    obs_horizon = _W["obs_horizon"]
    dt = _W["dt0"]

    arm = job["arm"]
    delay_steps = int(job["delay_steps"])
    replan_stride = int(job["replan_stride"])
    max_steps = int(job["max_steps"])
    ep_seed = int(job["ep_seed"])

    np.random.seed(ep_seed)
    env.reset()
    obs_raw = base.extract_env_obs(env._get_observations(force_update=True))
    t0_obs_check = obs_raw.copy() if job.get("return_t0_obs", False) else None

    obs_hist = [obs_norm.encode(obs_raw) for _ in range(obs_horizon)]
    obs_cond_ring = [np.concatenate(obs_hist, axis=0)]
    a_init = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    act_ring = [a_init.copy()]
    vel_ring = [np.zeros(7, dtype=np.float32)]

    gen = torch.Generator()
    gen.manual_seed(ep_seed + 999)

    model_key = "ours_dsal_mf_statOU" if arm.startswith("ours_dsal_mf_statOU") else arm
    use_hermite = not arm.endswith("_raw")

    def _query(obs_d: np.ndarray, a_obs: np.ndarray, a_now: np.ndarray, v_now: np.ndarray, is_sw: bool) -> np.ndarray:
        ch = models[model_key].sample_1step(
            torch.from_numpy(obs_d).unsqueeze(0),
            a_s=torch.from_numpy(a_obs).unsqueeze(0),
            generator=gen,
        )[0].numpy()
        if delay_steps > 0 and is_sw:
            ch = ch[delay_steps:]
        if use_hermite and is_sw:
            ch = base.apply_cubic_hermite_bridge(ch, a_now, v_now, dt=dt, bridge_steps=4)
        return ch

    cur_chunk = _query(obs_cond_ring[-1], act_ring[-1], act_ring[-1], vel_ring[-1], False)
    chunk_ptr = 0
    steps_since = 0
    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    for step in range(max_steps):
        sw = False
        if step > 0 and (steps_since >= replan_stride or chunk_ptr >= len(cur_chunk)):
            oi = max(0, len(obs_cond_ring) - 1 - delay_steps)
            ai = max(0, len(act_ring) - 1 - delay_steps)
            cur_chunk = _query(obs_cond_ring[oi], act_ring[ai], act_ring[-1], vel_ring[-1], True)
            chunk_ptr = 0
            steps_since = 0
            sw = True
        a = np.clip(cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].astype(np.float32), -1.0, 1.0)
        chunk_ptr += 1
        steps_since += 1
        obs_dict, _, _, _ = env.step(a)
        tau = np.asarray(env.sim.data.qfrc_actuator[:7], dtype=np.float64).copy()
        if prev_tau is not None:
            tau_rates.append(float(np.linalg.norm((tau - prev_tau) / dt)))
        prev_tau = tau
        v_now = (a - act_ring[-1]) / dt if step > 0 else np.zeros(7, dtype=np.float32)
        exec_acts.append(a.copy())
        b_flags.append(sw)
        act_ring.append(a.copy())
        vel_ring.append(v_now.copy())
        obs_hist = obs_hist[1:] + [obs_norm.encode(base.extract_env_obs(obs_dict))]
        obs_cond_ring.append(np.concatenate(obs_hist, axis=0))
        if env._check_success():
            success = True
            break

    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        mean_j = float(np.mean(jerk))
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else mean_j
    else:
        mean_j = b_j95 = 0.0
    tau_p99 = float(np.percentile(tau_rates, 99)) if tau_rates else 0.0

    res = {
        "ep_key": job["ep_key"],
        "task": job["task"],
        "train_seed": job["train_seed"],
        "init_state_idx": job["init_state_idx"],
        "arm": arm,
        "delay_steps": delay_steps,
        "success": bool(success),
        "steps": int(len(exec_acts)),
        "mean_jerk": round(mean_j, 2),
        "boundary_jerk_p95": round(b_j95, 2),
        "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs_check is not None:
        res["t0_obs"] = t0_obs_check.tolist()
    return res


def run_v2(args: argparse.Namespace) -> int:
    t0 = time.time()
    fp_info = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_files = {
        "square_ph": str(Path(args.data_dir) / "square_ph_low_dim_v141.hdf5"),
        "can_ph": str(Path(args.data_dir) / "can_ph_low_dim_v141.hdf5"),
    }
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    delays = [int(x) for x in args.delays.split(",") if x.strip()]
    arms = [
        "steelman_as_cond_only",
        "steelman_mvp_as_cond",
        "ours_dsal_mf_iid",
        "ours_dsal_mf_statOU_raw",
        "ours_dsal_mf_statOU",
    ]
    parity = th.assert_arm_parity(
        {a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms}
    )
    print("ARM_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_d: dict[str, dict[str, list[dict[str, Any]]]] = {f"d{d}_{d*50}ms": {a: [] for a in arms} for d in delays}
    train_meta: dict[str, Any] = {}
    t0_obs: dict[str, np.ndarray] = {}

    for task in tasks:
        bundle = train_causal_models(
            task_name=task,
            hdf5_path=task_files[task],
            device=device,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            seed=int(args.probe_seed),
        )
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_w, initargs=(bundle,)) as ex:
            for d in delays:
                dk = f"d{d}_{d*50}ms"
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "delay_steps": d, "replan_stride": int(args.replan_stride), "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_ep, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs[f"{dk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_d[dk][arm].extend(eps)
        print(f"[V2 EVAL DONE {task}] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_02_v2")
    print("ZERO_T0_LEAKAGE_OK:", t0_rec["max_abs_diff"], flush=True)

    summary, cold_water = {}, {}
    for dk, amap in res_by_d.items():
        stats = {}
        for arm, eps in amap.items():
            n = len(eps)
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            pt = {t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2) for t in tasks}
            stats[arm] = {
                "n": n, "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "per_task_sr_pct": pt,
                "mean_jerk": round(float(np.mean([e["mean_jerk"] for e in eps])), 2),
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }
        cw_ou = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("steelman_as_cond_only", "steelman_mvp_as_cond", "ours_dsal_mf_iid", "ours_dsal_mf_statOU")},
            ours_key="ours_dsal_mf_statOU",
            init_or_vanilla_keys=["steelman_as_cond_only"],
            tuned_baseline_keys=["steelman_mvp_as_cond", "ours_dsal_mf_iid"],
            veto1_keys=["steelman_as_cond_only"],
            cluster_key="task",
        )
        cw_iid = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("steelman_as_cond_only", "steelman_mvp_as_cond", "ours_dsal_mf_iid")},
            ours_key="ours_dsal_mf_iid",
            init_or_vanilla_keys=["steelman_as_cond_only"],
            tuned_baseline_keys=["steelman_mvp_as_cond"],
            veto1_keys=["steelman_as_cond_only"],
            cluster_key="task",
        )
        summary[dk] = {"arms": stats}
        cold_water[dk] = {"statOU_vs_all": cw_ou, "dsal_iid_vs_steelmen": cw_iid}
        print(f"\n=== V2 CAUSAL {dk} | statOU_delta={cw_ou['delta_net_pp']:+.2f}pp | dsal_iid_delta={cw_iid['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:25s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | meanJ={st['mean_jerk']:7.1f} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:7.1f}", flush=True)

    payload = {
        "schema_version": "4.2",
        "experiment": "nv8_02_stage0b_v2_causal_duel",
        "fp32_info": fp_info,
        "parity_receipt": parity,
        "t0_leakage_receipt": t0_rec,
        "tasks": tasks,
        "delays_steps": delays,
        "n_eval_per_task": int(args.n_eval),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "train_meta": train_meta,
        "summary_by_delay": summary,
        "cold_water_by_delay": cold_water,
        "episodes_by_delay": res_by_d,
    }
    out_json = out_dir / "stage0b_v2_causal_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_02_V2_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV8-02 Stage-0b v2 Pure Causal Disentanglement Duel")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_02")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--delays", default="1,2")
    ap.add_argument("--replan-stride", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_v2(args)


if __name__ == "__main__":
    sys.exit(main())
