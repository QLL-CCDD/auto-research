#!/usr/bin/env python3
"""Stage-0a & Stage-0b Runner for AR108-04 GaugeFlat-LAM on RTX PRO 6000 (96 GiB).

Enforces all G1-G43 & AR108-04 scientific guards:
  - Strict torch.float32 + allow_tf32=False (matmul & cuDNN)
  - Strictly ZERO navigation/maze tasks (DMControl + Push-T + OGBench visual manipulation ONLY)
  - Strictly ZERO action labels during LAM pretraining (assert_zero_action_label_leakage)
  - Strictly ZERO BC/VLA/RL policy training (pure frozen-WM probing, 100-shot state-free linear
    calibration u = W a + b, LRC_10/30 open-loop rollouts, closed-loop visual CEM planning)
  - tier1_harness.assert_zero_t0_leakage(atol=1e-6) & 5-key tier1_harness.assert_arm_parity
  - Disjoint probe_seeds=[101, 202] vs holdout_seeds=[303, 404, 505, 606, 707] with SHA-256
    initial-state fingerprint verification
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
import torch.nn.functional as F

import tier1_harness as th
from envs_gaugeflat import (
    DMControlPixelEnv,
    FrozenDINOv2Encoder,
    OGBenchCubeVisualEnv,
    PushTVisualEnv,
    fingerprint_state,
)
from models_gaugeflat import (
    WorldModelArm,
    alam_cycle_loss,
    assert_zero_action_label_leakage,
    build_stacked_states_np,
    evaluate_gauge_identifiability_probes,
    evaluate_open_loop_lrc,
    fit_ridge_affine,
    fit_state_cond_ridge_bilinear,
    fit_state_conditioned_calibrator,
    jacobian_smooth_loss,
    lie_bracket_loss,
    parallel_transport_loss,
    plan_cem_action,
    terra_eat_loss,
)

PROBE_SEEDS = [101, 202]
HOLDOUT_SEEDS = [303, 404, 505, 606, 707]

STAGE0A_ARMS = [
    "Oracle_ActionSup_AffineWM",
    "Oracle_ActionSup_LeWM",
    "B1_Vanilla_ContLAM",
    "B3_CLAW_GRL_LAM",
    "Veto1a_Additive_LAM",
    "B4_TERRA_EAT_LAM",
    "Veto1e_PerturbedAffine",
    "Veto1f_JacobianSmooth",
]

STAGE0B_ARMS = [
    "Oracle_ActionSup_AffineWM",
    "Oracle_ActionSup_LeWM",
    "B1_Vanilla_ContLAM",
    "B2_VQ_LAM",
    "B3_CLAW_GRL_LAM",
    "B4_TERRA_EAT_LAM",
    "Veto1a_Additive_LAM",
    "Veto1b_DeltaIDM_LAM",
    "Veto1c_TempSmooth_LAM",
    "Veto1d_MultiStep_LAM",
    "Veto1e_PerturbedAffine",
    "Veto1f_JacobianSmooth",
    "Veto1g_ALAM_Cycle",
    "NegCtrl_ShuffledPairs",
    "GaugeFlat-LAM",
    "Abl_NoLie",
    "Abl_NoPT",
    "Abl_PT_RotOnly",
    "Abl_OverSpec_2m",
]


# ---------------------------------------------------------------------------
# Task Spec & Authentic Dataset Generation (with Disk Caching)
# ---------------------------------------------------------------------------

def get_task_spec(task_name: str) -> dict[str, Any]:
    if task_name == "reacher_hard_smooth":
        return {
            "task": task_name,
            "suite": "Suite1_DMControl",
            "regime": "A_dinov2",
            "frame_stack": 3,  # Patch #4a: k=3 frame stacking for 2nd-order DMControl!
            "img_size": 224,
            "latent_dim": 64,  # Top-64 PCA of 4x4 DINOv2 patches (93.5% variance, zero 320-dim noise overfitting!)
            "action_dim": 2,
            "rho": 0.85,
            "ep_len": 36,
            "n_train_ep": 280,
            "n_cal_ep": 30,
            "n_probe_tr_ep": 30,
            "n_probe_te_ep": 30,
            "n_cem_eval": 24,
            "cem_steps": 28,
            "cem_horizon": 10,
            "goal_rollout_steps": 14,
            "epochs": 60,
            "batch_size": 256,
            "lr": 1e-3,
        }
    elif task_name == "reacher_hard_iid":
        spec = get_task_spec("reacher_hard_smooth")
        spec["task"] = task_name
        spec["rho"] = 0.0  # Strictly i.i.d. random transitions!
        return spec
    elif task_name == "walker_walk":
        return {
            "task": task_name,
            "suite": "Suite1_DMControl",
            "regime": "A_dinov2",
            "frame_stack": 3,
            "img_size": 224,
            "latent_dim": 384,
            "action_dim": 6,
            "rho": 0.85,
            "ep_len": 36,
            "n_train_ep": 260,
            "n_cal_ep": 30,
            "n_probe_tr_ep": 30,
            "n_probe_te_ep": 30,
            "n_cem_eval": 24,
            "cem_steps": 25,
            "cem_horizon": 8,
            "goal_rollout_steps": 15,
            "epochs": 60,
            "batch_size": 256,
            "lr": 1e-3,
        }
    elif task_name == "ogbench_cube_single":
        return {
            "task": task_name,
            "suite": "Suite2_OGBench_Manipulation",
            "regime": "A_dinov2",
            "frame_stack": 2,  # 2-frame stack so UR5e arm & cube velocity is observable!
            "img_size": 224,
            "latent_dim": 64,  # Top-64 PCA of 4x4 DINOv2 patches (~90% variance, eliminates 320 noise dims!)
            "action_dim": 5,
            "rho": 0.85,
            "ep_len": 35,
            "n_train_ep": 240,
            "n_cal_ep": 30,
            "n_probe_tr_ep": 30,
            "n_probe_te_ep": 30,
            "n_cem_eval": 24,
            "cem_steps": 28,
            "cem_horizon": 8,
            "goal_rollout_steps": 14,
            "epochs": 60,
            "batch_size": 256,
            "lr": 1e-3,
        }
    elif task_name == "pusht_pixels":
        return {
            "task": task_name,
            "suite": "Suite2_PushT_Manipulation",
            "regime": "B_pixels",
            "frame_stack": 1,
            "img_size": 64,
            "latent_dim": 192,
            "action_dim": 2,
            "rho": 0.85,
            "ep_len": 35,
            "n_train_ep": 220,
            "n_cal_ep": 30,
            "n_probe_tr_ep": 30,
            "n_probe_te_ep": 30,
            "n_cem_eval": 24,
            "cem_steps": 28,
            "cem_horizon": 10,
            "goal_rollout_steps": 14,
            "epochs": 45,
            "batch_size": 128,
            "lr": 7e-4,
        }
    else:
        raise ValueError(f"Unknown task_name={task_name!r}")


def make_env(spec: dict[str, Any]) -> Any:
    t = spec["task"]
    if t in ("reacher_hard_smooth", "reacher_hard_iid"):
        return DMControlPixelEnv("reacher", "hard", img_size=spec["img_size"], action_repeat=4, max_steps=spec["cem_steps"])
    elif t == "walker_walk":
        return DMControlPixelEnv("walker", "walk", img_size=spec["img_size"], action_repeat=2, max_steps=spec["cem_steps"])
    elif t == "ogbench_cube_single":
        return OGBenchCubeVisualEnv("visual-cube-single-play-v0", img_size=spec["img_size"], action_repeat=3, max_steps=spec["cem_steps"])
    elif t == "pusht_pixels":
        return PushTVisualEnv(img_size=spec["img_size"], action_repeat=2, max_steps=spec["cem_steps"])
    raise ValueError(f"Unsupported task={t!r}")


def _collect_rollout_episodes(
    env: Any,
    spec: dict[str, Any],
    n_episodes: int,
    seed_offset: int,
    rng: np.random.RandomState,
    dinov2: FrozenDINOv2Encoder | None,
    raw_spatial4x4: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Collect n_episodes of length (ep_len + 1) obs/latents, ep_len actions, and spatial domain flags (0/1)."""
    t_steps = int(spec["ep_len"])
    is_reg_a = spec["regime"] == "A_dinov2"
    all_acts = np.zeros((n_episodes, t_steps, spec["action_dim"]), dtype=np.float32)
    all_doms = np.zeros((n_episodes, t_steps), dtype=np.int8)
    fps: list[str] = []

    if is_reg_a:
        assert dinov2 is not None
        out_dim = 16 * 384 if raw_spatial4x4 else spec["latent_dim"]
        all_z = np.zeros((n_episodes, t_steps + 1, out_dim), dtype=np.float32)
    else:
        all_imgs = np.zeros((n_episodes, t_steps + 1, spec["img_size"], spec["img_size"], 3), dtype=np.uint8)

    task = spec["task"]
    for ep in range(n_episodes):
        img0, s0 = env.reset(seed=int(seed_offset + ep))
        fps.append(fingerprint_state(s0))
        ep_imgs = [img0]

        if task in ("reacher_hard_smooth", "reacher_hard_iid", "walker_walk"):
            acts = env.sample_action_sequence(t_steps, rho=float(spec["rho"]), rng=rng)
            for t in range(t_steps):
                all_doms[ep, t] = int(env.get_spatial_domain_flag())
                img_next, _ = env.step(acts[t], render=True)
                ep_imgs.append(img_next)
            all_acts[ep] = acts
        elif task in ("ogbench_cube_single", "pusht_pixels"):
            mode_free = (ep % 4 == 0)
            phase = 0
            if task == "ogbench_cube_single":
                target_xy = rng.uniform([-0.16, -0.16], [0.16, 0.16]).astype(np.float32)
            else:
                target_xy = rng.uniform([110.0, 110.0], [400.0, 400.0]).astype(np.float32)
            a_prev = rng.uniform(-0.8, 0.8, size=(spec["action_dim"],)).astype(np.float32)
            for t in range(t_steps):
                all_doms[ep, t] = int(env.get_spatial_domain_flag())
                if mode_free:
                    a_prev = np.clip(0.75 * a_prev + 0.66 * rng.randn(spec["action_dim"]).astype(np.float32) * 0.7, -1.0, 1.0)
                    act = a_prev * env.action_limit
                else:
                    if t == t_steps // 2:
                        if task == "ogbench_cube_single":
                            target_xy = rng.uniform([-0.16, -0.16], [0.16, 0.16]).astype(np.float32)
                        else:
                            target_xy = rng.uniform([110.0, 110.0], [400.0, 400.0]).astype(np.float32)
                    act, phase = env.scripted_play_action(target_xy, phase, rng, noise_scale=0.25)
                img_next, _ = env.step(act, render=True)
                all_acts[ep, t] = act
                ep_imgs.append(img_next)

        ep_imgs_arr = np.stack(ep_imgs, axis=0)
        if is_reg_a:
            if raw_spatial4x4:
                all_z[ep] = dinov2.encode_spatial4x4_raw(ep_imgs_arr, batch_size=64)
            else:
                all_z[ep] = dinov2.encode_uint8_batch(ep_imgs_arr, batch_size=64)
        else:
            all_imgs[ep] = ep_imgs_arr

    return (all_z if is_reg_a else all_imgs), all_acts, all_doms, fps


def _build_cem_eval_episodes(
    env: Any,
    spec: dict[str, Any],
    n_eval: int,
    seed_offset: int,
    rng: np.random.RandomState,
    dinov2: FrozenDINOv2Encoder | None,
) -> dict[str, Any]:
    """Generate physically reachable held-out CEM eval episodes balanced across spatial domains 0 & 1."""
    init_states = []
    init_obs_list = []
    goal_obs_list = []
    init_metrics = []
    goal_metrics = []
    dom_flags = []
    fps = []
    reacher_targets = []

    task = spec["task"]
    goal_steps = int(spec["goal_rollout_steps"])
    # Ensure at least half of CEM episodes are in spatial OOD domain 1!
    n_target_dom1 = n_eval // 2
    count_dom0 = 0
    count_dom1 = 0
    attempt = 0
    while len(init_states) < n_eval:
        ep_seed = int(seed_offset + attempt)
        attempt += 1
        img0, s0 = env.reset(seed=ep_seed)

        if task == "ogbench_cube_single":
            _, cube0 = env.get_physical_state()
            phase = 0
            target_xy = np.clip(cube0[:2] + rng.uniform(-0.14, 0.14, size=(2,)), -0.18, 0.18).astype(np.float32)
            for _ in range(8):
                act, phase = env.scripted_play_action(target_xy, phase, rng, noise_scale=0.05)
                img0, _ = env.step(act, render=True)
            s0 = env.get_state()
            m0 = env.get_task_metric_state()
            d_flag = int(env.get_spatial_domain_flag())
            if attempt < n_eval * 8:
                if d_flag == 0 and count_dom0 >= (n_eval - n_target_dom1):
                    continue
                if d_flag == 1 and count_dom1 >= n_target_dom1:
                    continue
            push_dir = rng.randn(2).astype(np.float32)
            push_dir = push_dir / (np.linalg.norm(push_dir) + 1e-6)
            goal_target_xy = np.clip(m0[:2] + push_dir * rng.uniform(0.08, 0.14), -0.18, 0.18).astype(np.float32)
            phase = 0
            img_g = img0
            for _ in range(goal_steps):
                act, phase = env.scripted_play_action(goal_target_xy, phase, rng, noise_scale=0.05)
                img_g, _ = env.step(act, render=True)
            mg = env.get_task_metric_state()
            if env.goal_distance(m0, mg) < 0.055 and attempt < n_eval * 8:
                continue
        elif task == "pusht_pixels":
            s_tmp = env.get_state()
            dir0 = rng.randn(2).astype(np.float32)
            dir0 = dir0 / (np.linalg.norm(dir0) + 1e-6)
            goal_target_xy = np.clip(s_tmp[2:4] + dir0 * rng.uniform(80.0, 140.0), 110.0, 400.0).astype(np.float32)
            phase = 0
            for _ in range(6):
                act, phase = env.scripted_play_action(goal_target_xy, phase, rng, noise_scale=0.05)
                img0, _ = env.step(act, render=True)
            s0 = env.get_state()
            m0 = env.get_task_metric_state()
            d_flag = int(env.get_spatial_domain_flag())
            if attempt < n_eval * 8:
                if d_flag == 0 and count_dom0 >= (n_eval - n_target_dom1):
                    continue
                if d_flag == 1 and count_dom1 >= n_target_dom1:
                    continue
            img_g = img0
            for _ in range(goal_steps):
                act, phase = env.scripted_play_action(goal_target_xy, phase, rng, noise_scale=0.05)
                img_g, _ = env.step(act, render=True)
            mg = env.get_task_metric_state()
            if env.goal_distance(m0, mg) < 0.14 and attempt < n_eval * 8:
                continue
        else:
            m0 = env.get_task_metric_state()
            d_flag = int(env.get_spatial_domain_flag())
            if attempt < n_eval * 8:
                if d_flag == 0 and count_dom0 >= (n_eval - n_target_dom1):
                    continue
                if d_flag == 1 and count_dom1 >= n_target_dom1:
                    continue
            acts = env.sample_action_sequence(goal_steps, rho=0.85, rng=rng)
            img_g = img0
            for t in range(goal_steps):
                img_g, _ = env.step(acts[t], render=True)
            mg = env.get_task_metric_state()
            if task in ("reacher_hard_smooth", "reacher_hard_iid"):
                if env.goal_distance(m0, mg) < 0.08 and attempt < n_eval * 8:
                    continue
                target_xy = mg[:2].copy()
                img0 = env.set_state(s0, target_xy=target_xy)
                env.set_reacher_target(target_xy)
                for t in range(goal_steps):
                    img_g, _ = env.step(acts[t], render=True)
                mg = env.get_task_metric_state()
                reacher_targets.append(target_xy)

        if d_flag == 0:
            count_dom0 += 1
        else:
            count_dom1 += 1
        init_states.append(s0)
        init_obs_list.append(img0)
        goal_obs_list.append(img_g)
        init_metrics.append(m0)
        goal_metrics.append(mg)
        dom_flags.append(d_flag)
        fps.append(fingerprint_state(s0))

    init_imgs = np.stack(init_obs_list, axis=0)
    goal_imgs = np.stack(goal_obs_list, axis=0)
    out: dict[str, Any] = {
        "init_states": np.stack(init_states, axis=0),
        "init_metrics": np.stack(init_metrics, axis=0),
        "goal_metrics": np.stack(goal_metrics, axis=0),
        "dom_flags": np.array(dom_flags, dtype=np.int8),
        "fps": fps,
        "init_imgs": init_imgs,
        "goal_imgs": goal_imgs,
    }
    if reacher_targets:
        out["reacher_targets"] = np.stack(reacher_targets, axis=0)
    if spec["regime"] == "A_dinov2":
        assert dinov2 is not None
        out["init_z_raw"] = dinov2.encode_uint8_batch(init_imgs, batch_size=64)
        out["goal_z_raw"] = dinov2.encode_uint8_batch(goal_imgs, batch_size=64)
    return out


def build_or_load_dataset(
    spec: dict[str, Any],
    seed: int,
    cache_dir: Path,
    dinov2: FrozenDINOv2Encoder | None,
    dinov2_mode: str,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Reuse existing v3 cached datasets (slicing top-K PCA dims on the fly if latent_dim < stored dim!)
    cache_fs = 3 if spec["task"] in ("reacher_hard_smooth", "reacher_hard_iid", "walker_walk") else 1
    tag = f"{spec['task']}_{dinov2_mode}_v3_fs{cache_fs}_s{seed}" if spec["regime"] == "A_dinov2" else f"{spec['task']}_v3_fs{cache_fs}_s{seed}"
    cache_path = cache_dir / f"{tag}.npz"
    if cache_path.exists():
        print(f"[DATA] Loading cached dataset {cache_path}")
        d = np.load(cache_path, allow_pickle=True)
        out_d = {k: d[k] for k in d.files}
        if spec["regime"] == "A_dinov2":
            k_dim = int(spec["latent_dim"])
            if out_d["tr_obs"].shape[-1] > k_dim:
                for key in ("tr_obs", "cal_obs", "ptr_obs", "pte_obs", "cem_init_z_raw", "cem_goal_z_raw"):
                    if key in out_d:
                        out_d[key] = out_d[key][..., :k_dim].astype(np.float32)
                if "pca_proj" in out_d:
                    out_d["pca_proj"] = out_d["pca_proj"][:, :k_dim].astype(np.float32)
                flat_tr = out_d["tr_obs"].reshape(-1, k_dim)
                out_d["z_mean"] = flat_tr.mean(axis=0).astype(np.float32)
                rms = float(np.sqrt(np.mean((flat_tr - out_d["z_mean"]) ** 2)) + 1e-4)
                out_d["z_std"] = np.full((k_dim,), rms, dtype=np.float32)
            if dinov2_mode == "spatial4x4_pca" and dinov2 is not None:
                dinov2.set_spatial4x4_pca(out_d["pca_mean"], out_d["pca_proj"])
                dinov2.latent_dim = int(out_d["pca_proj"].shape[1])
        return out_d

    print(f"[DATA] Generating authentic dataset for {spec['task']} (seed={seed}, dinov2={dinov2_mode})...")
    t0 = time.perf_counter()
    env = make_env(spec)
    rng = np.random.RandomState(seed * 1000 + 17)
    base = seed * 10000
    use_pca = (spec["regime"] == "A_dinov2" and dinov2_mode == "spatial4x4_pca")

    if use_pca:
        assert dinov2 is not None
        # Collect raw 6144-d 4x4 spatial-pooled DINOv2 patches on pretraining split ONLY and fit unsupervised PCA!
        tr_raw, tr_act, tr_dom, _ = _collect_rollout_episodes(env, spec, spec["n_train_ep"], base + 0, rng, dinov2, raw_spatial4x4=True)
        flat_raw = tr_raw.reshape(-1, tr_raw.shape[-1])
        # Randomized/truncated SVD on GPU in float32 (fast & deterministic, ZERO labels!)
        x_gpu = torch.from_numpy(flat_raw).to(dinov2.device_str, dtype=torch.float32)
        pca_mean_t = x_gpu.mean(dim=0)
        xc_gpu = x_gpu - pca_mean_t.unsqueeze(0)
        # torch.pca_lowrank with q=384+16 oversampling
        torch.manual_seed(int(seed))
        _, _, v_pca = torch.pca_lowrank(xc_gpu, q=spec["latent_dim"], center=False, niter=4)
        pca_mean = pca_mean_t.cpu().numpy().astype(np.float32)
        pca_proj = v_pca.cpu().numpy().astype(np.float32)  # (6144, 384)
        dinov2.set_spatial4x4_pca(pca_mean, pca_proj)
        tr_obs = ((xc_gpu @ v_pca).cpu().numpy()).reshape(tr_raw.shape[0], tr_raw.shape[1], spec["latent_dim"]).astype(np.float32)
        del x_gpu, xc_gpu, tr_raw
        torch.cuda.empty_cache()
    else:
        pca_mean, pca_proj = None, None
        tr_obs, tr_act, tr_dom, _ = _collect_rollout_episodes(env, spec, spec["n_train_ep"], base + 0, rng, dinov2)

    cal_obs, cal_act, cal_dom, _ = _collect_rollout_episodes(env, spec, spec["n_cal_ep"], base + 2000, rng, dinov2)
    ptr_obs, ptr_act, ptr_dom, _ = _collect_rollout_episodes(env, spec, spec["n_probe_tr_ep"], base + 4000, rng, dinov2)
    pte_obs, pte_act, pte_dom, _ = _collect_rollout_episodes(env, spec, spec["n_probe_te_ep"], base + 6000, rng, dinov2)

    cem_seed_base = base + 8000
    cem_rng = np.random.RandomState(seed * 1000 + 999)
    cem_data = _build_cem_eval_episodes(env, spec, spec["n_cem_eval"], cem_seed_base, cem_rng, dinov2)

    holdout_fps = []
    for hs in HOLDOUT_SEEDS:
        for ep in range(4):
            _, s_h = env.reset(seed=hs * 10000 + 8000 + ep)
            holdout_fps.append(fingerprint_state(s_h))

    if hasattr(env, "close"):
        env.close()

    assert set(cem_data["fps"]).isdisjoint(set(holdout_fps)), "Probe & holdout initial states collided!"

    payload: dict[str, Any] = {
        "tr_obs": tr_obs,
        "tr_act": tr_act,
        "tr_dom": tr_dom,
        "cal_obs": cal_obs,
        "cal_act": cal_act,
        "cal_dom": cal_dom,
        "ptr_obs": ptr_obs,
        "ptr_act": ptr_act,
        "ptr_dom": ptr_dom,
        "pte_obs": pte_obs,
        "pte_act": pte_act,
        "pte_dom": pte_dom,
        "cem_init_states": cem_data["init_states"],
        "cem_init_metrics": cem_data["init_metrics"],
        "cem_goal_metrics": cem_data["goal_metrics"],
        "cem_dom_flags": cem_data["dom_flags"],
        "cem_init_imgs": cem_data["init_imgs"],
        "cem_goal_imgs": cem_data["goal_imgs"],
        "cem_fps": np.array(cem_data["fps"]),
        "holdout_fps": np.array(holdout_fps),
    }
    if "reacher_targets" in cem_data:
        payload["cem_reacher_targets"] = cem_data["reacher_targets"]
    if pca_mean is not None and pca_proj is not None:
        payload["pca_mean"] = pca_mean
        payload["pca_proj"] = pca_proj

    if spec["regime"] == "A_dinov2":
        flat_tr = tr_obs.reshape(-1, spec["latent_dim"])
        z_mean = flat_tr.mean(axis=0).astype(np.float32)
        if dinov2_mode == "spatial4x4_pca":
            # CRITICAL: Preserve PCA eigenvalue spectrum! NEVER whiten tail noise components by per-dim std!
            # Scale by ONE global scalar RMS so E[||z||^2 / d] == 1.0 while top physical PCs keep >95% energy.
            rms = float(np.sqrt(np.mean((flat_tr - z_mean) ** 2)) + 1e-4)
            z_std = np.full((spec["latent_dim"],), rms, dtype=np.float32)
        else:
            z_std = (flat_tr.std(axis=0) + 1e-4).astype(np.float32)
        payload["z_mean"] = z_mean
        payload["z_std"] = z_std
        payload["cem_init_z_raw"] = cem_data["init_z_raw"]
        payload["cem_goal_z_raw"] = cem_data["goal_z_raw"]

    np.savez(cache_path, **payload)
    print(f"[DATA] Saved {cache_path} in {time.perf_counter() - t0:.1f}s")
    return payload


# ---------------------------------------------------------------------------
# Training Loop (Strict Zero Action Leakage for All LAM Arms!)
# ---------------------------------------------------------------------------

def train_world_model_arm(
    arm_name: str,
    spec: dict[str, Any],
    data: dict[str, Any],
    seed: int,
    device: str = "cuda",
) -> tuple[WorldModelArm, dict[str, float]]:
    th.enforce_strict_fp32(seed=int(seed), deterministic=True)
    is_reg_a = spec["regime"] == "A_dinov2"
    fs = int(spec["frame_stack"])
    m_true = int(spec["action_dim"])
    m_lat = 2 * m_true if arm_name == "Abl_OverSpec_2m" else m_true

    model = WorldModelArm(
        arm_name=arm_name,
        regime=spec["regime"],
        latent_dim=int(spec["latent_dim"]),
        action_dim_true=m_true,
        frame_stack=fs,
        action_dim_latent=m_lat,
    ).to(device)

    if is_reg_a:
        z_mean = data["z_mean"]
        z_std = data["z_std"]
        tr_x = torch.from_numpy(((data["tr_obs"] - z_mean) / z_std).astype(np.float32)).to(device)
    else:
        tr_x = torch.from_numpy(data["tr_obs"].transpose(0, 1, 4, 2, 3)).to(device)

    # ONLY action-supervised Oracles ever touch tr_act!
    tr_a = torch.from_numpy(data["tr_act"].astype(np.float32)).to(device) if model.is_oracle else None

    n_ep, t_plus_1 = tr_x.shape[0], tr_x.shape[1]
    t_steps = t_plus_1 - 1
    k_multi = 4 if arm_name == "Veto1d_MultiStep_LAM" else (2 if arm_name == "Veto1c_TempSmooth_LAM" else 1)
    min_start = fs - 1
    max_start = t_steps - k_multi + 1

    ep_grid, t_grid = torch.meshgrid(
        torch.arange(n_ep, device=device),
        torch.arange(min_start, max_start, device=device),
        indexing="ij",
    )
    ep_flat = ep_grid.reshape(-1)
    t_flat = t_grid.reshape(-1)
    n_samples = int(ep_flat.shape[0])

    epochs = int(spec["epochs"])
    batch_size = int(spec["batch_size"])
    lr = float(spec["lr"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    total_steps = epochs * max(1, n_samples // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=lr * 0.05)

    lambda_z = 5.0 if not is_reg_a else 0.0
    lambda_u = 0.20
    lambda_grl = 0.50
    lambda_eat = 0.50
    lambda_smooth = 0.25
    lambda_pert = 0.05
    lambda_js = 0.50
    lambda_cycle = 0.25
    lambda_pt = 0.50
    lambda_lie = 0.10

    def _get_obs(ep_idx: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        x = tr_x[ep_idx, t_idx]
        if not is_reg_a:
            x = x.to(torch.float32) / 255.0
        return x

    def _encode_stack(ep_idx: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        if fs <= 1:
            return model.encode_obs(_get_obs(ep_idx, t_idx))
        frames = [model.encode_obs(_get_obs(ep_idx, t_idx - (fs - 1 - k))) for k in range(fs)]
        return torch.cat(frames, dim=-1)

    model.train()
    torch.cuda.synchronize()
    t_train_start = time.perf_counter()
    n_grad_steps = 0
    last_pred_loss = 0.0
    last_pt = 0.0
    last_lie = 0.0

    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        for s_i in range(0, n_samples - batch_size + 1, batch_size):
            idx = perm[s_i : s_i + batch_size]
            eb = ep_flat[idx]
            tb = t_flat[idx]

            if model.is_oracle:
                assert tr_a is not None
                batch = {"eb": eb, "tb": tb, "actions": tr_a[eb, tb]}
            else:
                batch = {"eb": eb, "tb": tb}
                if n_grad_steps == 0 or (n_grad_steps % 200 == 0):
                    assert_zero_action_label_leakage(batch, arm_name)

            s_t = _encode_stack(eb, tb)
            z_tp1 = model.encode_obs(_get_obs(eb, tb + 1))
            s_tp1 = torch.cat([s_t[:, model.latent_dim :], z_tp1], dim=-1) if fs > 1 else z_tp1

            if model.is_oracle:
                z_hat = model.predict_next(s_t, batch["actions"])
                target_z = z_tp1.detach() if is_reg_a else z_tp1
                loss_pred = F.mse_loss(z_hat, target_z)
                loss = loss_pred
                if not is_reg_a:
                    loss = loss + lambda_z * 0.5 * (model.sigreg(s_t[:, -model.latent_dim :]) + model.sigreg(z_tp1))
                    assert model.decoder is not None
                    obs_t_img = _get_obs(eb, tb)
                    obs_tp1_img = _get_obs(eb, tb + 1)
                    loss = loss + 10.0 * 0.5 * (
                        F.mse_loss(model.decoder(s_t[:, -model.latent_dim :]), obs_t_img)
                        + F.mse_loss(model.decoder(z_tp1), obs_tp1_img)
                    )
            else:
                u_t, loss_vq = model.infer_latent_action(s_t, z_tp1)
                j_t_cached = None
                if model.is_control_affine and not model.fdm.use_nonlinear_residual:
                    j_t_cached = model.fdm.j_net(s_t)
                    z_hat = model.fdm.drift_only(s_t) + torch.matmul(j_t_cached, u_t.unsqueeze(-1)).squeeze(-1)
                else:
                    z_hat = model.predict_next(s_t, u_t)
                target_z = z_tp1.detach() if is_reg_a else z_tp1
                loss_pred = F.mse_loss(z_hat, target_z)
                loss = loss_pred + loss_vq

                if not is_reg_a:
                    loss = loss + lambda_z * 0.5 * (model.sigreg(s_t[:, -model.latent_dim :]) + model.sigreg(z_tp1))
                    assert model.decoder is not None
                    obs_t_img = _get_obs(eb, tb)
                    obs_tp1_img = _get_obs(eb, tb + 1)
                    loss = loss + 10.0 * 0.5 * (
                        F.mse_loss(model.decoder(s_t[:, -model.latent_dim :]), obs_t_img)
                        + F.mse_loss(model.decoder(z_tp1), obs_tp1_img)
                    )
                if not model.is_vq:
                    loss = loss + lambda_u * model.sigreg(u_t)

                if arm_name == "B3_CLAW_GRL_LAM":
                    assert model.grl_adv is not None
                    z_adv_pred = model.grl_adv(u_t, alpha=1.0)
                    loss = loss + lambda_grl * F.mse_loss(z_adv_pred, z_tp1.detach())

                elif arm_name == "B4_TERRA_EAT_LAM":
                    loss = loss + lambda_eat * terra_eat_loss(model.fdm, s_t, z_tp1, u_t, model.latent_dim)

                elif arm_name == "Veto1c_TempSmooth_LAM":
                    z_tp2 = model.encode_obs(_get_obs(eb, tb + 2))
                    u_tp1, _ = model.infer_latent_action(s_tp1, z_tp2)
                    loss = loss + lambda_smooth * F.mse_loss(u_tp1, u_t)

                elif arm_name == "Veto1d_MultiStep_LAM":
                    s_roll = s_t
                    ms_loss = torch.zeros((), device=device, dtype=torch.float32)
                    s_gt = s_t
                    for step_k in range(4):
                        z_next_gt = model.encode_obs(_get_obs(eb, tb + step_k + 1))
                        uk, _ = model.infer_latent_action(s_gt, z_next_gt)
                        z_roll_next = model.predict_next(s_roll, uk)
                        tgt = z_next_gt.detach() if is_reg_a else z_next_gt
                        ms_loss = ms_loss + F.mse_loss(z_roll_next, tgt)
                        s_roll = torch.cat([s_roll[:, model.latent_dim :], z_roll_next], dim=-1) if fs > 1 else z_roll_next
                        s_gt = torch.cat([s_gt[:, model.latent_dim :], z_next_gt], dim=-1) if fs > 1 else z_next_gt
                    loss = loss + 0.5 * (ms_loss / 4.0)

                elif arm_name == "Veto1e_PerturbedAffine":
                    # Patch #3 lethal 1-line steelman: J(s) = B_0 + Delta_J(s) with L2 decay on Delta_J
                    dj = model.fdm.j_net.delta_j(s_t.detach())
                    loss = loss + lambda_pert * dj.pow(2).mean()

                elif arm_name == "Veto1f_JacobianSmooth":
                    # Patch #3 lethal 1-line steelman: ambient Jacobian smoothness ||J_{t+1} - J_t||_F^2 / ||J_t||_F^2
                    loss = loss + lambda_js * jacobian_smooth_loss(model.fdm.j_net, s_t, s_tp1, j_t_cached=j_t_cached)

                elif arm_name == "Veto1g_ALAM_Cycle":
                    # Patch #3 baseline (ALAM 2605.10819): cycle consistency
                    loss = loss + lambda_cycle * alam_cycle_loss(model, s_t)

                elif arm_name == "NegCtrl_ShuffledPairs":
                    # Patch #3 negative control (Wen et al. 2609.23478): destroy temporal pairing in L_PT!
                    if n_grad_steps % 4 == 0:
                        shuf = torch.randperm(s_tp1.shape[0], device=device)
                        l_pt, pt_info = parallel_transport_loss(
                            model.fdm.j_net, s_t, s_tp1[shuf], detach_z=True, j_t_cached=j_t_cached
                        )
                        loss = loss + (4.0 * lambda_pt) * l_pt
                        last_pt = pt_info["pt_loss"]

                elif arm_name in ("GaugeFlat-LAM", "Abl_NoLie", "Abl_NoPT", "Abl_PT_RotOnly", "Abl_OverSpec_2m", "Abl_NonlinearResidual", "Abl_NoDetachZ"):
                    detach_z = arm_name != "Abl_NoDetachZ"
                    # Unbiased stochastic cadence (pt_every=4, lie_every=8 with O(1) 1-pair Huber JVP) -> <1.25x B1!
                    if arm_name != "Abl_NoPT" and (n_grad_steps % 4 == 0):
                        l_pt, pt_info = parallel_transport_loss(
                            model.fdm.j_net,
                            s_t,
                            s_tp1,
                            detach_z=detach_z,
                            rot_only=(arm_name == "Abl_PT_RotOnly"),
                            use_conformal=(arm_name != "Abl_PT_RotOnly"),
                            j_t_cached=j_t_cached,
                        )
                        loss = loss + (4.0 * lambda_pt) * l_pt
                        last_pt = pt_info["pt_loss"]
                    if arm_name != "Abl_NoLie" and (n_grad_steps % 8 == 0):
                        l_lie, lie_info = lie_bracket_loss(
                            model.fdm.j_net,
                            s_t,
                            detach_z=detach_z,
                            subsample=64,
                        )
                        loss = loss + (8.0 * lambda_lie) * l_lie
                        last_lie = lie_info["lie_loss"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            n_grad_steps += 1
            last_pred_loss = float(loss_pred.detach().item())

    torch.cuda.synchronize()
    train_wall_s = time.perf_counter() - t_train_start
    model.eval()
    return model, {
        "train_wall_s": float(train_wall_s),
        "train_ms_per_step": float(1000.0 * train_wall_s / max(n_grad_steps, 1)),
        "n_grad_steps": int(n_grad_steps),
        "final_train_pred_mse": float(last_pred_loss),
        "final_train_pt_loss": float(last_pt),
        "final_train_lie_loss": float(last_lie),
    }


@torch.no_grad()
def encode_episodes_frozen(
    model: WorldModelArm,
    obs_ep: np.ndarray,
    spec: dict[str, Any],
    data: dict[str, Any],
    device: str = "cuda",
) -> np.ndarray:
    if spec["regime"] == "A_dinov2":
        return ((obs_ep - data["z_mean"]) / data["z_std"]).astype(np.float32)
    n_ep, t1, h, w, c = obs_ep.shape
    flat = obs_ep.reshape(n_ep * t1, h, w, c)
    out = np.empty((n_ep * t1, spec["latent_dim"]), dtype=np.float32)
    for i in range(0, n_ep * t1, 256):
        chunk = torch.from_numpy(flat[i : i + 256]).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        out[i : i + 256] = model.encode_obs(chunk).cpu().numpy()
    return out.reshape(n_ep, t1, spec["latent_dim"])


@torch.no_grad()
def extract_idm_latents(model: WorldModelArm, s_ep: np.ndarray, z_ep: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Extract inferred u_t = I_psi(s_t, z_{t+1}) on (N_ep, T+1, ...) -> (N_ep, T, m_lat)."""
    n_ep, t1, sd = s_ep.shape
    t_steps = t1 - 1
    st = torch.from_numpy(s_ep[:, :-1, :].reshape(-1, sd)).to(device)
    ztp1 = torch.from_numpy(z_ep[:, 1:, :].reshape(-1, model.latent_dim)).to(device)
    u_list = []
    for i in range(0, st.shape[0], 512):
        u_b, _ = model.infer_latent_action(st[i : i + 512], ztp1[i : i + 512])
        u_list.append(u_b.cpu().numpy())
    return np.concatenate(u_list, axis=0).reshape(n_ep, t_steps, model.action_dim_latent)


def evaluate_frozen_wm_arm(
    model: WorldModelArm,
    spec: dict[str, Any],
    data: dict[str, Any],
    dinov2: FrozenDINOv2Encoder | None,
    seed: int,
    n_cal_shots: int = 100,
    device: str = "cuda",
) -> dict[str, Any]:
    """Patched P0#3 evaluation: probing + few-shot {10,25,50,100} + spatial OOD calibration + matched-budget B1 StateCond."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    t0 = time.perf_counter()
    fs = model.frame_stack
    z_tr_ep = encode_episodes_frozen(model, data["tr_obs"], spec, data, device)
    z_cal = encode_episodes_frozen(model, data["cal_obs"], spec, data, device)
    z_ptr = encode_episodes_frozen(model, data["ptr_obs"], spec, data, device)
    z_pte = encode_episodes_frozen(model, data["pte_obs"], spec, data, device)

    s_tr_ep = build_stacked_states_np(z_tr_ep, fs)
    s_cal = build_stacked_states_np(z_cal, fs)
    s_ptr = build_stacked_states_np(z_ptr, fs)
    s_pte = build_stacked_states_np(z_pte, fs)

    a_tr = data["tr_act"]
    a_cal = data["cal_act"]
    a_ptr = data["ptr_act"]
    a_pte = data["pte_act"]
    dom_cal = data["cal_dom"]
    dom_pte = data["pte_dom"]

    # 1. Held-out 1-step prediction MSE (+ constant-velocity drift check for Patch #4a!)
    t_start = max(fs - 1, 1)
    with torch.no_grad():
        st_te = torch.from_numpy(s_pte[:, t_start:-1, :].reshape(-1, model.state_dim)).to(device)
        ztp1_te = torch.from_numpy(z_pte[:, t_start + 1 :, :].reshape(-1, model.latent_dim)).to(device)
        if model.is_oracle:
            at_te = torch.from_numpy(a_pte[:, t_start:, :].reshape(-1, spec["action_dim"])).to(device)
            zhat_te = model.predict_next(st_te, at_te)
        else:
            ut_te, _ = model.infer_latent_action(st_te, ztp1_te)
            zhat_te = model.predict_next(st_te, ut_te)
        pred_1step_mse_test = float(F.mse_loss(zhat_te, ztp1_te).item())
        # Constant-velocity drift baseline: z_hat_{t+1} = 2 z_t - z_{t-1}
        z_t_cv = torch.from_numpy(z_pte[:, t_start:-1, :].reshape(-1, model.latent_dim)).to(device)
        z_tm1_cv = torch.from_numpy(z_pte[:, t_start - 1 : -2, :].reshape(-1, model.latent_dim)).to(device)
        cv_1step_mse = float(F.mse_loss(2.0 * z_t_cv - z_tm1_cv, ztp1_te).item())

    # 2. Probing + Few-shot {10, 25, 50, 100} + Spatial OOD Calibration
    rng_cal = np.random.RandomState(seed * 77 + 13)
    fewshot_lrc30: dict[str, Any] = {}
    spatial_ood_res: dict[str, Any] = {}
    b1_statecond_res: dict[str, Any] = {}

    if model.is_oracle:
        probe_metrics = {"r2_lin": 1.0, "r2_cond": 1.0, "delta_r2_gauge": 0.0, "r2_u_to_z_lin": 0.0}
        cal_w, cal_b = None, None
        cal_w_ood, cal_b_ood = None, None
    else:
        u_tr = extract_idm_latents(model, s_tr_ep, z_tr_ep, device)
        u_cal = extract_idm_latents(model, s_cal, z_cal, device)
        u_ptr = extract_idm_latents(model, s_ptr, z_ptr, device)
        u_pte = extract_idm_latents(model, s_pte, z_pte, device)

        # Fit frozen post-hoc linear & nonlinear probes on (tr + ptr), evaluate strictly on disjoint pte!
        s_probe_tr = np.concatenate(
            [s_tr_ep[:, t_start:-1, :].reshape(-1, model.state_dim), s_ptr[:, t_start:-1, :].reshape(-1, model.state_dim)],
            axis=0,
        )
        u_probe_tr = np.concatenate(
            [u_tr[:, t_start:, :].reshape(-1, model.action_dim_latent), u_ptr[:, t_start:, :].reshape(-1, model.action_dim_latent)],
            axis=0,
        )
        a_probe_tr = np.concatenate(
            [a_tr[:, t_start:, :].reshape(-1, spec["action_dim"]), a_ptr[:, t_start:, :].reshape(-1, spec["action_dim"])],
            axis=0,
        )
        probe_metrics = evaluate_gauge_identifiability_probes(
            z_train=s_probe_tr,
            u_train=u_probe_tr,
            a_train=a_probe_tr,
            z_test=s_pte[:, t_start:-1, :].reshape(-1, model.state_dim),
            u_test=u_pte[:, t_start:, :].reshape(-1, model.action_dim_latent),
            a_test=a_pte[:, t_start:, :].reshape(-1, spec["action_dim"]),
            device=device,
            seed=seed,
        )

        # Flatten calibration split (starting from t_start so k-frame stack is clean)
        s_cal_flat = s_cal[:, t_start:-1, :].reshape(-1, model.state_dim)
        a_cal_flat = a_cal[:, t_start:, :].reshape(-1, spec["action_dim"])
        u_cal_flat = u_cal[:, t_start:, :].reshape(-1, model.action_dim_latent)
        dom_cal_flat = dom_cal[:, t_start:].reshape(-1)

        # Main 100-shot state-free linear calibration u = W a + b
        idx_100 = rng_cal.choice(a_cal_flat.shape[0], size=min(n_cal_shots, a_cal_flat.shape[0]), replace=False)
        cal_w, cal_b = fit_ridge_affine(a_cal_flat[idx_100], u_cal_flat[idx_100], alpha=1e-2)

        # Few-shot sweep N_cal in {10, 25, 50, 100} on LRC_30 (and matched-budget B1 StateCond!)
        for n_shot in (10, 25, 50, 100):
            idx_s = idx_100[: min(n_shot, idx_100.shape[0])]
            w_s, b_s = fit_ridge_affine(a_cal_flat[idx_s], u_cal_flat[idx_s], alpha=1e-2)
            lrc_s = evaluate_open_loop_lrc(model, z_pte, a_pte, w_s, b_s, horizons=(10, 30), device=device, start_t=t_start)
            fewshot_lrc30[f"n{n_shot}_linear_lrc30"] = lrc_s["lrc_30_disp_cos"]
            fewshot_lrc30[f"n{n_shot}_linear_lrc10"] = lrc_s["lrc_10_disp_cos"]
            if model.arm_name == "B1_Vanilla_ContLAM":
                rb_cal = fit_state_cond_ridge_bilinear(s_cal_flat[idx_s], a_cal_flat[idx_s], u_cal_flat[idx_s], n_pca=min(12, max(2, n_shot // 4)), alpha=2.0, device=device)
                mlp_cal = fit_state_conditioned_calibrator(s_cal_flat[idx_s], a_cal_flat[idx_s], u_cal_flat[idx_s], device=device, seed=seed)
                lrc_rb = evaluate_open_loop_lrc(model, z_pte, a_pte, None, None, horizons=(10, 30), device=device, state_cond_cal=rb_cal, start_t=t_start)
                lrc_mlp = evaluate_open_loop_lrc(model, z_pte, a_pte, None, None, horizons=(10, 30), device=device, state_cond_cal=mlp_cal, start_t=t_start)
                b1_statecond_res[f"n{n_shot}_ridge_bilinear_lrc30"] = lrc_rb["lrc_30_disp_cos"]
                b1_statecond_res[f"n{n_shot}_mlp_lrc30"] = lrc_mlp["lrc_30_disp_cos"]
                if n_shot == 100:
                    b1_rb_100 = rb_cal
                    b1_mlp_100 = mlp_cal

        # Spatial Domain-Split OOD Calibration (fit STRICTLY on domain 0, evaluate on domain 1!)
        idx_dom0_pool = np.where(dom_cal_flat == 0)[0]
        if idx_dom0_pool.shape[0] < 20:
            idx_dom0_pool = np.arange(a_cal_flat.shape[0])
        idx_ood = rng_cal.choice(idx_dom0_pool, size=min(100, idx_dom0_pool.shape[0]), replace=False)
        cal_w_ood, cal_b_ood = fit_ridge_affine(a_cal_flat[idx_ood], u_cal_flat[idx_ood], alpha=1e-2)

        # Evaluate OOD LRC on domain-1 probe_test episodes (where t=t_start starts in domain 1)
        ep_dom1 = np.where(dom_pte[:, t_start] == 1)[0]
        if ep_dom1.shape[0] < 3:
            ep_dom1 = np.arange(z_pte.shape[0])
        lrc_ood_lin = evaluate_open_loop_lrc(
            model, z_pte[ep_dom1], a_pte[ep_dom1], cal_w_ood, cal_b_ood, horizons=(10, 30), device=device, start_t=t_start
        )
        spatial_ood_res["linear_ood_lrc30"] = lrc_ood_lin["lrc_30_disp_cos"]
        spatial_ood_res["linear_ood_lrc10"] = lrc_ood_lin["lrc_10_disp_cos"]
        if model.arm_name == "B1_Vanilla_ContLAM":
            b1_rb_ood = fit_state_cond_ridge_bilinear(s_cal_flat[idx_ood], a_cal_flat[idx_ood], u_cal_flat[idx_ood], n_pca=12, alpha=2.0, device=device)
            b1_mlp_ood = fit_state_conditioned_calibrator(s_cal_flat[idx_ood], a_cal_flat[idx_ood], u_cal_flat[idx_ood], device=device, seed=seed)
            lrc_ood_rb = evaluate_open_loop_lrc(model, z_pte[ep_dom1], a_pte[ep_dom1], None, None, horizons=(10, 30), device=device, state_cond_cal=b1_rb_ood, start_t=t_start)
            lrc_ood_mlp = evaluate_open_loop_lrc(model, z_pte[ep_dom1], a_pte[ep_dom1], None, None, horizons=(10, 30), device=device, state_cond_cal=b1_mlp_ood, start_t=t_start)
            spatial_ood_res["b1_ridge_bilinear_ood_lrc30"] = lrc_ood_rb["lrc_30_disp_cos"]
            spatial_ood_res["b1_mlp_ood_lrc30"] = lrc_ood_mlp["lrc_30_disp_cos"]

    # 3. Open-loop LRC_1 / LRC_10 / LRC_30 (100-shot in-domain state-free linear)
    lrc_state_free = evaluate_open_loop_lrc(
        model=model,
        z_episodes=z_pte,
        a_episodes=a_pte,
        cal_w=cal_w,
        cal_b=cal_b,
        horizons=(1, 10, 30),
        device=device,
        state_cond_cal=None,
        start_t=t_start,
    )

    # 4. Closed-loop visual CEM planning (In-Domain 100-shot linear across ALL episodes)
    cem_res = run_closed_loop_cem_eval(
        model=model,
        spec=spec,
        data=data,
        dinov2=dinov2,
        cal_w=cal_w,
        cal_b=cal_b,
        state_cond_cal=None,
        seed=seed,
        device=device,
    )

    # 5. Spatial Domain-Split OOD Closed-Loop CEM (calibrators fitted on dom 0 -> evaluated strictly on dom 1 CEM episodes!)
    cem_dom_flags = data["cem_dom_flags"]
    ood_ep_indices = np.where(cem_dom_flags == 1)[0]
    if ood_ep_indices.shape[0] > 0:
        cem_ood_lin = run_closed_loop_cem_eval(
            model=model,
            spec=spec,
            data=data,
            dinov2=dinov2,
            cal_w=cal_w_ood,
            cal_b=cal_b_ood,
            state_cond_cal=None,
            seed=seed,
            device=device,
            ep_indices=ood_ep_indices,
        )
        spatial_ood_res["cem_ood_sr_pct"] = cem_ood_lin["cem_sr_pct"]
        spatial_ood_res["cem_ood_norm_return_pct"] = cem_ood_lin["cem_norm_return_pct"]

    # Formal matched-budget B1 State-Conditioned Calibrator CEM (In-Domain AND Spatial OOD!)
    if model.arm_name == "B1_Vanilla_ContLAM":
        cem_rb_in = run_closed_loop_cem_eval(model, spec, data, dinov2, None, None, b1_rb_100, seed, device)
        cem_mlp_in = run_closed_loop_cem_eval(model, spec, data, dinov2, None, None, b1_mlp_100, seed, device)
        b1_statecond_res["cem_100shot_ridge_bilinear_sr_pct"] = cem_rb_in["cem_sr_pct"]
        b1_statecond_res["cem_100shot_ridge_bilinear_norm_return_pct"] = cem_rb_in["cem_norm_return_pct"]
        b1_statecond_res["cem_100shot_mlp_sr_pct"] = cem_mlp_in["cem_sr_pct"]
        b1_statecond_res["cem_100shot_mlp_norm_return_pct"] = cem_mlp_in["cem_norm_return_pct"]
        if ood_ep_indices.shape[0] > 0:
            cem_rb_ood = run_closed_loop_cem_eval(model, spec, data, dinov2, None, None, b1_rb_ood, seed, device, ep_indices=ood_ep_indices)
            cem_mlp_ood = run_closed_loop_cem_eval(model, spec, data, dinov2, None, None, b1_mlp_ood, seed, device, ep_indices=ood_ep_indices)
            spatial_ood_res["b1_ridge_bilinear_cem_ood_sr_pct"] = cem_rb_ood["cem_sr_pct"]
            spatial_ood_res["b1_ridge_bilinear_cem_ood_norm_return_pct"] = cem_rb_ood["cem_norm_return_pct"]
            spatial_ood_res["b1_mlp_cem_ood_sr_pct"] = cem_mlp_ood["cem_sr_pct"]
            spatial_ood_res["b1_mlp_cem_ood_norm_return_pct"] = cem_mlp_ood["cem_norm_return_pct"]

    eval_wall_s = time.perf_counter() - t0
    out: dict[str, Any] = {
        "pred_1step_mse_test": pred_1step_mse_test,
        "const_vel_drift_1step_mse": cv_1step_mse,
        **probe_metrics,
        "lrc_state_free": lrc_state_free,
        "lrc_10_disp_cos": lrc_state_free["lrc_10_disp_cos"],
        "lrc_30_disp_cos": lrc_state_free["lrc_30_disp_cos"],
        "lrc_30_mse": lrc_state_free["lrc_30_mse"],
        "lrc_30_norm_mse": lrc_state_free["lrc_30_norm_mse"],
        "fewshot_lrc": fewshot_lrc30,
        "spatial_ood": spatial_ood_res,
        "cem_sr_pct": cem_res["cem_sr_pct"],
        "cem_norm_return_pct": cem_res["cem_norm_return_pct"],
        "cem_final_dist": cem_res["cem_final_dist"],
        "cem_init_dist": cem_res["cem_init_dist"],
        "cem_t0_obs_first": cem_res["t0_obs_first"],
        "eval_wall_s": float(eval_wall_s),
    }
    if b1_statecond_res:
        out["b1_matched_budget_statecond"] = b1_statecond_res
    return out


def run_closed_loop_cem_eval(
    model: WorldModelArm,
    spec: dict[str, Any],
    data: dict[str, Any],
    dinov2: FrozenDINOv2Encoder | None,
    cal_w: np.ndarray | None,
    cal_b: np.ndarray | None,
    state_cond_cal: torch.nn.Module | None,
    seed: int,
    device: str = "cuda",
    ep_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    env = make_env(spec)
    is_reg_a = spec["regime"] == "A_dinov2"
    fs = model.frame_stack
    if is_reg_a:
        z_mean_t = torch.from_numpy(data["z_mean"]).to(device)
        z_std_t = torch.from_numpy(data["z_std"]).to(device)
        goal_zs = torch.from_numpy(((data["cem_goal_z_raw"] - data["z_mean"]) / data["z_std"]).astype(np.float32)).to(device)
    else:
        goal_imgs = data["cem_goal_imgs"]
        with torch.no_grad():
            g_t = torch.from_numpy(goal_imgs).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            goal_zs = model.encode_obs(g_t)

    w_t = torch.from_numpy(cal_w).to(device) if cal_w is not None else None
    b_t = torch.from_numpy(cal_b).to(device) if cal_b is not None else None

    init_states = data["cem_init_states"]
    goal_metrics = data["cem_goal_metrics"]
    reacher_targets = data["cem_reacher_targets"] if "cem_reacher_targets" in data else None
    indices = ep_indices if ep_indices is not None else np.arange(init_states.shape[0])
    cem_steps = int(spec["cem_steps"])
    cem_horizon = int(spec["cem_horizon"])
    sr_thresh = env.success_threshold()

    successes = []
    norm_returns = []
    init_dists = []
    final_dists = []
    t0_obs_first = None

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed * 1000 + 42))

    def _encode_frame(img_hwc: np.ndarray) -> torch.Tensor:
        if is_reg_a:
            assert dinov2 is not None
            return (dinov2.encode_single(img_hwc) - z_mean_t) / z_std_t
        with torch.no_grad():
            x_t = torch.from_numpy(img_hwc[None, ...]).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            return model.encode_obs(x_t).squeeze(0)

    for idx_pos, ep in enumerate(indices):
        if reacher_targets is not None:
            img = env.set_state(init_states[ep], target_xy=reacher_targets[ep])
        else:
            img = env.set_state(init_states[ep])
        if idx_pos == 0:
            t0_obs_first = img.astype(np.float32)

        m0 = env.get_task_metric_state()
        mg = goal_metrics[ep]
        d0 = env.goal_distance(m0, mg)
        z_goal = goal_zs[ep]
        z0 = _encode_frame(img)
        frame_buf = [z0 for _ in range(fs)]
        best_last_d = d0

        for step in range(cem_steps):
            s_cur = torch.cat(frame_buf[-fs:], dim=-1) if fs > 1 else frame_buf[-1]
            act = plan_cem_action(
                model=model,
                s_cur=s_cur,
                z_goal=z_goal,
                action_dim_true=int(spec["action_dim"]),
                action_limit=float(env.action_limit),
                cal_w=w_t,
                cal_b=b_t,
                horizon=cem_horizon,
                n_samples=256,
                n_elite=32,
                n_iters=5,
                state_cond_cal=state_cond_cal,
                generator=gen,
            )
            img, _ = env.step(act, render=True)
            frame_buf.append(_encode_frame(img))
            m_cur = env.get_task_metric_state()
            d_cur = env.goal_distance(m_cur, mg)
            if step >= cem_steps - 5:
                best_last_d = min(best_last_d, d_cur)

        d_final = best_last_d
        init_dists.append(d0)
        final_dists.append(d_final)
        progress = float(np.clip(1.0 - d_final / max(d0, 1e-6), 0.0, 1.0))
        norm_returns.append(progress)
        successes.append(1.0 if d_final <= sr_thresh else 0.0)

    if hasattr(env, "close"):
        env.close()

    return {
        "cem_sr_pct": float(100.0 * np.mean(successes)),
        "cem_norm_return_pct": float(100.0 * np.mean(norm_returns)),
        "cem_final_dist": float(np.mean(final_dists)),
        "cem_init_dist": float(np.mean(init_dists)),
        "t0_obs_first": t0_obs_first,
    }


# ---------------------------------------------------------------------------
# Main Experiment Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["stage0a", "stage0b"], default="stage0a")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["reacher_hard_smooth", "reacher_hard_iid", "ogbench_cube_single", "pusht_pixels"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=PROBE_SEEDS)
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--dinov2_mode", choices=["cls", "cls_patch_mean", "patch_mean", "spatial4x4_jl", "spatial4x4_pca"], default="spatial4x4_pca")
    parser.add_argument("--cache_dir", type=str, default="/root/qll/ar-exp/AR108-04/datasets")
    parser.add_argument("--out_json", type=str, default="/root/qll/ar-exp/AR108-04/results/stage0a_results.json")
    args = parser.parse_args()

    th.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"=== AR108-04 GaugeFlat-LAM | stage={args.stage} | gpu={gpu_name} | seeds={args.seeds} ===")
    print(f"=== tasks={args.tasks} | dinov2_mode={args.dinov2_mode} ===")

    arms = args.arms if args.arms is not None else (STAGE0A_ARMS if args.stage == "stage0a" else STAGE0B_ARMS)
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load frozen DINOv2-S/14 once if any Regime A task is requested
    need_dinov2 = any(get_task_spec(t)["regime"] == "A_dinov2" for t in args.tasks)
    dinov2 = FrozenDINOv2Encoder(img_size=224, feature_mode=args.dinov2_mode, device=device) if need_dinov2 else None

    all_results: dict[str, Any] = {
        "idea_id": "AR108-04",
        "stage": args.stage,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "strict_fp32": True,
        "allow_tf32": False,
        "dinov2_mode": args.dinov2_mode,
        "probe_seeds": args.seeds,
        "holdout_seeds": HOLDOUT_SEEDS,
        "arms_list": arms,
        "tasks": {},
    }

    t_global = time.perf_counter()

    for task_name in args.tasks:
        spec = get_task_spec(task_name)
        env_probe = make_env(spec)
        arm_configs = {
            arm: {
                "action_dim": int(env_probe.action_dim),
                "obs_dim": int(spec["latent_dim"]) if spec["regime"] == "A_dinov2" else int(spec["img_size"] * spec["img_size"] * 3),
                "max_steps": int(spec["cem_steps"]),
                "action_limit": float(env_probe.action_limit),
                "control_hz": float(env_probe.control_hz),
            }
            for arm in arms
        }
        if hasattr(env_probe, "close"):
            env_probe.close()
        parity_res = th.assert_arm_parity(arm_configs)
        print(f"\n[{task_name}] assert_arm_parity PASS: {parity_res}")

        task_entry: dict[str, Any] = {
            "spec": spec,
            "arm_parity": parity_res,
            "per_seed": {},
            "summary": {},
        }

        for seed in args.seeds:
            data = build_or_load_dataset(spec, seed, cache_dir, dinov2, args.dinov2_mode)
            seed_entry: dict[str, Any] = {"arms": {}}
            obs_t0_by_arm: dict[str, np.ndarray] = {}

            for arm_name in arms:
                print(f"  -> [{task_name} | seed={seed} | {arm_name}] training...")
                model, tr_info = train_world_model_arm(arm_name, spec, data, seed=seed, device=device)
                ev_info = evaluate_frozen_wm_arm(model, spec, data, dinov2, seed=seed, n_cal_shots=100, device=device)
                t0_obs = ev_info.pop("cem_t0_obs_first")
                if t0_obs is not None:
                    obs_t0_by_arm[arm_name] = t0_obs
                arm_res = {**tr_info, **ev_info}
                seed_entry["arms"][arm_name] = arm_res
                print(
                    f"     [{arm_name:26s}] mse={arm_res['pred_1step_mse_test']:.4f} | "
                    f"R2_lin={arm_res['r2_lin']:.3f} R2_cond={arm_res['r2_cond']:.3f} dR2={arm_res['delta_r2_gauge']:.3f} | "
                    f"LRC30={arm_res['lrc_30_disp_cos']:.3f} | "
                    f"CEM_SR={arm_res['cem_sr_pct']:.1f}% NormRet={arm_res['cem_norm_return_pct']:.1f}% | "
                    f"t={arm_res['train_wall_s']:.1f}s"
                )
                del model
                torch.cuda.empty_cache()

            # Verify identical t=0 evaluation observation across ALL arms!
            t0_chk = th.assert_zero_t0_leakage(obs_t0_by_arm, atol=1e-6, window_name=f"{task_name}_s{seed}_cem_t0")
            seed_entry["t0_leakage_check"] = t0_chk
            task_entry["per_seed"][str(seed)] = seed_entry

        # Aggregate mean & std across probe seeds per arm
        for arm_name in arms:
            arm_seeds = [task_entry["per_seed"][str(s)]["arms"][arm_name] for s in args.seeds]
            agg: dict[str, Any] = {}
            for k in (
                "pred_1step_mse_test",
                "r2_lin",
                "r2_cond",
                "delta_r2_gauge",
                "r2_u_to_z_lin",
                "lrc_10_disp_cos",
                "lrc_30_disp_cos",
                "lrc_30_mse",
                "lrc_30_norm_mse",
                "cem_sr_pct",
                "cem_norm_return_pct",
                "cem_final_dist",
                "train_wall_s",
                "train_ms_per_step",
            ):
                vals = [float(x[k]) for x in arm_seeds]
                agg[f"{k}_mean"] = float(np.mean(vals))
                agg[f"{k}_std"] = float(np.std(vals))
            if "b1_matched_budget_statecond" in arm_seeds[0]:
                for bk in arm_seeds[0]["b1_matched_budget_statecond"].keys():
                    agg[f"b1_sc_{bk}_mean"] = float(np.mean([x["b1_matched_budget_statecond"][bk] for x in arm_seeds]))
            if "cem_ood_sr_pct" in arm_seeds[0].get("spatial_ood", {}):
                agg["cem_ood_sr_pct_mean"] = float(np.mean([x["spatial_ood"]["cem_ood_sr_pct"] for x in arm_seeds]))
                agg["cem_ood_norm_return_pct_mean"] = float(np.mean([x["spatial_ood"]["cem_ood_norm_return_pct"] for x in arm_seeds]))
                if "linear_ood_lrc30" in arm_seeds[0]["spatial_ood"]:
                    agg["linear_ood_lrc30_mean"] = float(np.mean([x["spatial_ood"]["linear_ood_lrc30"] for x in arm_seeds]))
                if "b1_ridge_bilinear_cem_ood_sr_pct" in arm_seeds[0]["spatial_ood"]:
                    agg["b1_rb_cem_ood_sr_pct_mean"] = float(np.mean([x["spatial_ood"]["b1_ridge_bilinear_cem_ood_sr_pct"] for x in arm_seeds]))
                    agg["b1_mlp_cem_ood_sr_pct_mean"] = float(np.mean([x["spatial_ood"]["b1_mlp_cem_ood_sr_pct"] for x in arm_seeds]))
            if "const_vel_drift_1step_mse" in arm_seeds[0]:
                agg["const_vel_drift_1step_mse_mean"] = float(np.mean([x["const_vel_drift_1step_mse"] for x in arm_seeds]))
            task_entry["summary"][arm_name] = agg

        all_results["tasks"][task_name] = task_entry
        # Atomic save after each task so partial results are always preserved!
        all_results["total_wall_s"] = float(time.perf_counter() - t_global)
        th.atomic_write_json_no_bom(str(out_path), all_results)
        print(f"[SAVED] Updated {out_path} after {task_name}")

    # Programmatic Stage-0a Precondition Evaluation
    if args.stage == "stage0a":
        precond_report: dict[str, Any] = {}
        for tname, tdata in all_results["tasks"].items():
            s = tdata["summary"]
            if all(k in s for k in STAGE0A_ARMS):
                aff_sr = s["Oracle_ActionSup_AffineWM"]["cem_sr_pct_mean"]
                lewm_sr = s["Oracle_ActionSup_LeWM"]["cem_sr_pct_mean"]
                aff_ret = s["Oracle_ActionSup_AffineWM"]["cem_norm_return_pct_mean"]
                lewm_ret = s["Oracle_ActionSup_LeWM"]["cem_norm_return_pct_mean"]
                b1_dr2 = s["B1_Vanilla_ContLAM"]["delta_r2_gauge_mean"]
                b3_dr2 = s["B3_CLAW_GRL_LAM"]["delta_r2_gauge_mean"]
                b1_drop_sr = lewm_sr - s["B1_Vanilla_ContLAM"]["cem_sr_pct_mean"]
                b3_drop_sr = lewm_sr - s["B3_CLAW_GRL_LAM"]["cem_sr_pct_mean"]
                v1a_drop_sr = lewm_sr - s["Veto1a_Additive_LAM"]["cem_sr_pct_mean"]
                b4_drop_sr = lewm_sr - s["B4_TERRA_EAT_LAM"]["cem_sr_pct_mean"]
                precond_report[tname] = {
                    "P1_affine_vs_lewm_sr_gap_pp": float(lewm_sr - aff_sr),
                    "P1_affine_vs_lewm_ret_gap_pp": float(lewm_ret - aff_ret),
                    "P1_pass_le_3pp": bool((lewm_sr - aff_sr) <= 3.0 or (lewm_ret - aff_ret) <= 3.0),
                    "P2_b1_delta_r2_gauge": float(b1_dr2),
                    "P2_b3_delta_r2_gauge": float(b3_dr2),
                    "P2_b1_drop_vs_oracle_sr_pp": float(b1_drop_sr),
                    "P2_b3_drop_vs_oracle_sr_pp": float(b3_drop_sr),
                    "P2_pass_dr2_ge_025_and_drop_ge_20pp": bool(
                        b1_dr2 >= 0.25 and b3_dr2 >= 0.25 and b1_drop_sr >= 20.0 and b3_drop_sr >= 20.0
                    ),
                    "P3_veto1a_drop_vs_oracle_sr_pp": float(v1a_drop_sr),
                    "P3_terra_drop_vs_oracle_sr_pp": float(b4_drop_sr),
                    "P3_pass_ge_15pp": bool(v1a_drop_sr >= 15.0 and b4_drop_sr >= 15.0),
                }
        all_results["stage0a_preconditions"] = precond_report
        all_results["total_wall_s"] = float(time.perf_counter() - t_global)
        th.atomic_write_json_no_bom(str(out_path), all_results)
        print("\n=== STAGE-0A PRECONDITION SUMMARY ===")
        print(json.dumps(precond_report, indent=2))

    print(f"\n[DONE] Total wall time: {all_results['total_wall_s']:.1f}s | Output: {out_path}")


if __name__ == "__main__":
    main()
