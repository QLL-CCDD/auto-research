#!/usr/bin/env python3
"""
NV8-05 EXPLOSIVE_GAIN_HOLD Forensic Fair Duel (v3)
==================================================
Triggered automatically because v2 showed +28 to +47 pp gain and <20% baselines.
Forensic inspection identified two potential G8/G20 confounders in v2:
  1. `ablation_sa_dsal_1st` and `veto1c_static_linear_hermite` have a nonzero step
     correction at tau=0, yet v2 forced `use_as_anchor=True` (a_s + (tau/T)*r),
     forcing a 32x output amplification at step 0.
  2. `dsal_orig` used `act_sigma=0.25` (25% full-scale delta-action shock), which
     may have degraded DSAL compared to clean/mild perturbation (sigma=0.0 / 0.08).

This forensic duel eliminates BOTH confounders with 100% strict architectural parity:
  1. oracle_flow16_hermite          : 16-NFE Flow + Hermite (reused from v2 ckpt)
  2. dsal_clean_s0                  : Clean DSAL (act_sigma=0.0, anchored, faithful no-shock)
  3. dsal_tuned_s008                : Mild-perturb DSAL (act_sigma=0.08, anchored)
  4. veto1a_state_noise_unanchored  : Unanchored 1-step + rigid SE(3) state noise + Hermite
  5. veto1c_static_lin_unanchored   : Unanchored 1-step + uniform linear relabel + Hermite (NO 32x bug!)
  6. ablation_1st_unanchored        : Unanchored 1-step + 1st-order SE(3) contraction + Hermite (NO 32x bug!)
  7. ours_sa_dsal_2nd_unanchored    : Unanchored 1-step + 2nd-order critically-damped SE(3) tube (exact arch parity w/ 4,5,6!)
  8. ours_sa_dsal_2nd_anchored      : Anchored native SA-DSAL 2nd-order (reused from v2 ckpt, zero post-filter)
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_sa_dsal_duel as base


def train_forensic_arms(
    task: str,
    hdf5_path: str,
    v2_ckpt_path: Path,
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
    omega: float = 6.0,
    pos_sigma: float = 0.025,
    rot_sigma: float = 0.12,
    p_perturb: float = 0.60,
) -> dict[str, Any]:
    v2_bundle = torch.load(v2_ckpt_path, map_location="cpu", weights_only=False)
    demos, env_args = base.load_robomimic_demos(hdf5_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = base.calibrate_offline_se3_gains(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = base.build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt = 0.05

    t_raw = torch.from_numpy(raw_obs).to(device)
    t_prev = torch.from_numpy(prev_a).to(device)
    t_ch = torch.from_numpy(chunks).to(device)
    t_mk = torch.from_numpy(masks).to(device)
    g_p = torch.from_numpy(g_p_np).to(device)
    g_r = torch.from_numpy(g_r_np).to(device)
    norm_mean = torch.from_numpy(np.tile(obs_norm.mean, 2)).to(device)
    norm_std = torch.from_numpy(np.tile(obs_norm.std, 2)).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt

    def norm_obs(x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - norm_mean.unsqueeze(0)) / norm_std.unsqueeze(0)

    exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)
    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)
    k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    lin_mask = torch.zeros((1, H, 1), device=device, dtype=torch.float32)
    lin_mask[:, :8, :] = 1.0 / 8.0

    def _fit_one(mode: str, use_anchor: bool, seed_off: int) -> tuple[dict[str, torch.Tensor], float]:
        torch.manual_seed(seed + seed_off)
        model = base.ContinuousDSALHead(obs_dim, act_dim, H, 512, 3, use_as_anchor=use_anchor).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw = t_raw[idx]
                a_s = t_prev[idx].clone()
                y = t_ch[idx].clone()
                mk = t_mk[idx].clone()
                B = ob_raw.shape[0]

                gate = (torch.rand((B, 1), device=device) < p_perturb).float()
                dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate

                if mode == "dsal_clean_s0":
                    a_in = a_s
                    ob_in = norm_obs(ob_raw)
                    delta_a = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * delta_a.unsqueeze(1), -1.0, 1.0)

                elif mode == "dsal_tuned_s008":
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(ob_raw)
                    delta_a = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * delta_a.unsqueeze(1), -1.0, 1.0)

                elif mode == "veto1a_state_noise_unanchored":
                    a_in = a_s
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r))
                    y_tgt = y

                elif mode == "veto1c_static_lin_unanchored":
                    a_in = a_s
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r))
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * lin_mask, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * lin_mask, -1.0, 1.0)

                elif mode == "ablation_1st_unanchored":
                    a_in = a_s
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r))
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp, -1.0, 1.0)

                elif mode == "ours_sa_dsal_2nd_unanchored":
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.25, -0.625, 0.625) * gate
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
                    da_err = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)
                else:
                    raise ValueError(mode)

                taus_b = taus_grid.unsqueeze(0).expand(B, -1)
                pred = model.forward_taus(ob_in, a_in, taus_b, dt=dt)
                loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        ob1 = norm_obs(t_raw[:1])
        a1 = t_prev[:1]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_l = time.time()
        for _ in range(50):
            _ = model.sample_chunk(ob1, a1, dt=dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - t_l) / 50.0
        print(f"  [FORENSIC {task}] {mode:30s} (anchor={str(use_anchor):5s}) done in {time.time()-t_st:.1f}s | infer={ms:.2f}ms", flush=True)
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}, ms

    weights = {
        "oracle_flow16_hermite": v2_bundle["weights"]["oracle_flow16_hermite"],
        "ours_sa_dsal_2nd_anchored": v2_bundle["weights"]["ours_sa_dsal_2nd"],
    }
    infer_ms = {
        "oracle_flow16_hermite": v2_bundle["train_info"]["infer_ms"]["oracle_flow16_hermite"],
        "ours_sa_dsal_2nd_anchored": v2_bundle["train_info"]["infer_ms"]["ours_sa_dsal_2nd"],
    }
    anchor_map = {
        "dsal_clean_s0": True,
        "dsal_tuned_s008": True,
        "veto1a_state_noise_unanchored": False,
        "veto1c_static_lin_unanchored": False,
        "ablation_1st_unanchored": False,
        "ours_sa_dsal_2nd_unanchored": False,
        "ours_sa_dsal_2nd_anchored": True,
    }
    specs_train = [
        ("dsal_clean_s0", True, 1101),
        ("dsal_tuned_s008", True, 1201),
        ("veto1a_state_noise_unanchored", False, 1301),
        ("veto1c_static_lin_unanchored", False, 1401),
        ("ablation_1st_unanchored", False, 1501),
        ("ours_sa_dsal_2nd_unanchored", False, 1601),
    ]
    for mode, anc, off in specs_train:
        w, ms = _fit_one(mode, anc, off)
        weights[mode] = w
        infer_ms[mode] = round(ms, 3)

    return {
        "task": task,
        "env_args": env_args,
        "obs_norm": obs_norm.to_dict(),
        "weights": weights,
        "anchor_map": anchor_map,
        "train_info": {"demos": len(demos), "windows": N, "gain_meta": gain_meta, "infer_ms": infer_ms},
    }


_FW: dict[str, Any] = {}


def _init_fw(bundle: dict[str, Any]) -> None:
    global _FW
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)

    import robosuite as suite

    obs_norm = base.Normalizer.from_dict(bundle["obs_norm"])
    env_args = bundle["env_args"]
    env_name = env_args["env_name"]
    base_kw = deepcopy(env_args["env_kwargs"])
    base_kw["has_renderer"] = False
    base_kw["has_offscreen_renderer"] = False
    base_kw["use_camera_obs"] = False
    base_kw["hard_reset"] = False

    env_nom = suite.make(env_name, **deepcopy(base_kw))
    soft_kw = deepcopy(base_kw)
    if "controller_configs" in soft_kw and isinstance(soft_kw["controller_configs"], dict):
        soft_kw["controller_configs"]["kp"] = 80
    env_soft = suite.make(env_name, **soft_kw)

    models = {}
    mf = base.FlowMatchingChunkHead(46, 7, 16, 512, 3)
    mf.load_state_dict(bundle["weights"]["oracle_flow16_hermite"])
    mf.eval()
    models["oracle_flow16_hermite"] = mf

    for mode, anc in bundle["anchor_map"].items():
        m = base.ContinuousDSALHead(46, 7, 16, 512, 3, use_as_anchor=anc)
        m.load_state_dict(bundle["weights"][mode])
        m.eval()
        models[mode] = m

    _FW = {"env_nom": env_nom, "env_soft": env_soft, "obs_norm": obs_norm, "models": models}


def _eval_fep(job: dict[str, Any]) -> dict[str, Any]:
    arm = job["arm"]
    regime = job["regime"]
    delay_steps = int(job["delay_steps"])
    max_steps = int(job["max_steps"])
    init_idx = int(job["init_state_idx"])
    dt = 0.05
    action_stride = 4

    env = _FW["env_soft"] if regime == "R2_softkp_d1" else _FW["env_nom"]
    obs_norm = _FW["obs_norm"]
    model = _FW["models"][arm]

    np.random.seed(init_idx)
    obs_dict = env.reset()
    obs0_raw = base.extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None

    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    a_prev2 = a_prev.copy()

    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    disturb_schedule: dict[int, np.ndarray] = {}
    if regime == "R1_disturb_d2":
        for t_imp in (20, 55, 90):
            vec = disturb_rng.randn(6).astype(np.float32)
            vec[:3] = vec[:3] / (np.linalg.norm(vec[:3]) + 1e-8) * 0.70
            vec[3:6] = vec[3:6] / (np.linalg.norm(vec[3:6]) + 1e-8) * 0.45
            disturb_schedule[t_imp] = vec
            disturb_schedule[t_imp + 1] = vec

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)
    pending_obs = pending_as = pending_vs = None
    pending_ready_t = -1
    cur_chunk = None
    chunk_ptr = 0
    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    use_hermite = arm in (
        "oracle_flow16_hermite",
        "veto1a_state_noise_unanchored",
        "veto1c_static_lin_unanchored",
        "ablation_1st_unanchored",
    )

    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray, v_s_np: np.ndarray) -> np.ndarray:
        ob_t = torch.from_numpy(ob_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            if arm == "oracle_flow16_hermite":
                ch = model.sample(ob_t, n_steps=16, generator=gen)[0].numpy()
            else:
                ch = model.sample_chunk(ob_t, as_t, dt=dt)[0].numpy()
            if use_hermite:
                ch = base.hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]], axis=0), a_prev, np.zeros(7, dtype=np.float32))
    chunk_ptr = 0

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending_obs = np.concatenate([obs_hist[-2], obs_hist[-1]], axis=0)
            pending_as = a_prev.copy()
            pending_vs = (a_prev - a_prev2) / dt
            pending_ready_t = t + delay_steps

        switched = False
        if pending_ready_t == t and pending_obs is not None:
            new_chunk = _plan(pending_obs, pending_as, pending_vs)
            cur_chunk = new_chunk[min(delay_steps, len(new_chunk) - 1) :]
            chunk_ptr = 0
            pending_obs = None
            pending_ready_t = -1
            switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1
        if t in disturb_schedule:
            act[:6] = np.clip(act[:6] + disturb_schedule[t], -1.0, 1.0)

        obs_dict, reward, done, info = env.step(act)
        exec_acts.append(act.copy())
        b_flags.append(switched)

        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass

        a_prev2 = a_prev
        a_prev = act.copy()
        obs_hist.append(obs_norm.encode_np(base.extract_env_obs(obs_dict)))
        if len(obs_hist) > 4:
            obs_hist.pop(0)

        if env._check_success():
            success = True
            break
        if done:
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
        "ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"],
        "init_state_idx": init_idx, "arm": arm, "regime": regime, "delay_steps": delay_steps,
        "success": bool(success), "steps": int(len(exec_acts)),
        "mean_jerk": round(mean_j, 2), "boundary_jerk_p95": round(b_j95, 2), "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None:
        res["t0_obs"] = t0_obs.tolist()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--max-demos", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    task_files = {
        "square_ph": str(Path(args.data_dir) / "square_ph_low_dim_v141.hdf5"),
        "can_ph": str(Path(args.data_dir) / "can_ph_low_dim_v141.hdf5"),
    }
    arms = [
        "oracle_flow16_hermite",
        "dsal_clean_s0",
        "dsal_tuned_s008",
        "veto1a_state_noise_unanchored",
        "veto1c_static_lin_unanchored",
        "ablation_1st_unanchored",
        "ours_sa_dsal_2nd_unanchored",
        "ours_sa_dsal_2nd_anchored",
    ]
    regimes = [("R0_nom_d1", 1), ("R1_disturb_d2", 2), ("R2_softkp_d1", 1)]

    parity = th.assert_arm_parity({
        a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in arms
    })
    print("FORENSIC_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    train_meta, t0_obs = {}, {}

    for task in tasks:
        v2_ckpt = out_dir / f"ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{int(args.probe_seed)}.pt"
        f_ckpt = out_dir / f"forensic_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{int(args.probe_seed)}.pt"
        if f_ckpt.exists():
            bundle = torch.load(f_ckpt, map_location="cpu", weights_only=False)
        else:
            bundle = train_forensic_arms(task, task_files[task], v2_ckpt, device, int(args.max_demos), int(args.epochs), int(args.batch_size), int(args.probe_seed))
            torch.save(bundle, f_ckpt)
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_fw,
            initargs=(bundle,),
        ) as ex:
            for rk, d_steps in regimes:
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_fep, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_reg[rk][arm].extend(eps)
                    sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                    bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                    tp_t = float(np.mean([e["tau_rate_p99"] for e in eps]))
                    print(f"  [FORENSIC {task} {rk:13s}] {arm:30s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f} | tauP99={tp_t:6.1f}", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_forensic")
    print("FORENSIC_ZERO_T0_OK:", t0_rec["max_abs_diff"], flush=True)

    summary, cold_water = {}, {}
    for rk, _ in regimes:
        amap = res_by_reg[rk]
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
        cw_anc = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_clean_s0", "dsal_tuned_s008", "veto1a_state_noise_unanchored", "veto1c_static_lin_unanchored", "ablation_1st_unanchored", "ours_sa_dsal_2nd_anchored")},
            ours_key="ours_sa_dsal_2nd_anchored",
            init_or_vanilla_keys=["dsal_clean_s0", "dsal_tuned_s008"],
            tuned_baseline_keys=["ablation_1st_unanchored"],
            veto1_keys=["veto1a_state_noise_unanchored", "veto1c_static_lin_unanchored"],
            cluster_key="task",
        )
        cw_unanc = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_clean_s0", "dsal_tuned_s008", "veto1a_state_noise_unanchored", "veto1c_static_lin_unanchored", "ablation_1st_unanchored", "ours_sa_dsal_2nd_unanchored")},
            ours_key="ours_sa_dsal_2nd_unanchored",
            init_or_vanilla_keys=["dsal_clean_s0", "dsal_tuned_s008"],
            tuned_baseline_keys=["ablation_1st_unanchored"],
            veto1_keys=["veto1a_state_noise_unanchored", "veto1c_static_lin_unanchored"],
            cluster_key="task",
        )
        summary[rk] = {"arms": stats}
        cold_water[rk] = {"ours_anchored_vs_fair_all": cw_anc, "ours_unanchored_vs_fair_all": cw_unanc}
        print(f"\n=== FORENSIC FAIR {rk} | 2nd_anc_delta={cw_anc['delta_net_pp']:+.2f}pp (best={cw_anc['strongest_reference_key']}) | 2nd_unanc_delta={cw_unanc['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:31s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:6.1f}", flush=True)
        print(cw_anc["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_forensic_fair_v3",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "max_demos": int(args.max_demos), "regimes": [rk for rk, _ in regimes],
        "n_eval_per_task": int(args.n_eval), "total_elapsed_sec": round(time.time() - t0, 2),
        "train_meta": train_meta, "summary_by_regime": summary, "cold_water_by_regime": cold_water,
        "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "forensic_fair_v3_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_FORENSIC_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
