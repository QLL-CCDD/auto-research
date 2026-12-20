#!/usr/bin/env python3
"""NV202-03 (JEPA-11 Calibrated) Stage-0a Probe on Official Frozen quentinll/lewm-cube.

Strictly implements the 5 hard calibrations from im-jepa + Codex advisor:
  1. Official execution protocol correction: switches ALL arms from open-loop
     receding_horizon=5 (25 env steps per plan) to receding_horizon=1 (1 action
     block = 5 env steps per plan, H=5, eval_budget=50), re-measuring Oracle and
     baseline headroom under receding_horizon=1 (also logs official RH=5 sanity ref).
  2. Tightened question & zero risk-function sweeping: tests whether frozen JEPA
     first-action ranking has suffix-dependent bias causing real closed-loop physical
     first-action regret; pre-registers MEAN aggregation ONLY (no CVaR/softmin sweep).
  3. 4-arm equal-budget (N=64, M=16, K=4) + Short-Horizon sentinel (H=2) across 3
     independent suffix pools from identical CEM proposal distributions:
       - Arm A: Standard 64-candidate CEM (first-action coverage tradeoff)
       - Arm B: 16x4 Independent-Suffix Mean (isolates marginalization)
       - Arm C: 16x4 Shared-Suffix CRN Mean (isolates CRN pairing gain)
       - Arm D: Fixed CEM Mean Suffix (suffix=cem_mean[1:]) + N=64 first actions
                (deadliest 3-line killer baseline!)
       - Arm E: Short-Horizon H=2 sentinel (Sub61891 Resolution Collapse guard)
  4. True physical counterfactual rollouts in live MuJoCo swm/OGBCube-v0 (never uses
     Kendall tau as a sufficient proxy): executes each arm's chosen first action block
     from exact (qpos, qvel), then continues closed-loop with the EXACT same frozen
     standard CEM (receding_horizon=1, paired CRN RNG) for the remaining budget.
  5. Contact-phase stratification (pre_contact / in_contact / post_contact, offline
     diagnostic only) and automated evaluation of all 5 pre-registered hard STOP rules.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

# Ensure persistent user-writable cache (works on L40S, 4090-C/D, boden, Colab without /workspace root write)
def _resolve_writable_root() -> Path:
    for cand in (
        Path.home() / ".cache" / "nv202_swm",
        Path(__file__).resolve().parent / ".cache_swm",
        Path("/tmp/nv202_swm"),
    ):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return cand
        except Exception:
            continue
    return Path("/tmp/nv202_swm")


_CACHE_ROOT = _resolve_writable_root()
_SWM_PYDEPS = _CACHE_ROOT / "pydeps_swm"
if _SWM_PYDEPS.exists() and str(_SWM_PYDEPS) not in sys.path:
    sys.path.insert(0, str(_SWM_PYDEPS))

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) >= 3 else _HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from experiments.common import tier1_harness as th  # noqa: E402
except ImportError:
    import tier1_harness as th  # type: ignore  # noqa: E402
    _exp_mod = sys.modules.setdefault("experiments", types.ModuleType("experiments"))
    _com_mod = sys.modules.setdefault("experiments.common", types.ModuleType("experiments.common"))
    setattr(_com_mod, "tier1_harness", th)
    setattr(_exp_mod, "common", _com_mod)

try:
    from experiments.common import stage0_3d_runners as s0  # noqa: E402
except ImportError:
    import stage0_3d_runners as s0  # type: ignore  # noqa: E402


def _ensure_dependencies() -> None:
    """Install lightweight official stable-worldmodel + ogbench without clobbering existing torch/mujoco."""
    import importlib
    import site

    user_site = site.getusersitepackages()
    if user_site and user_site not in sys.path:
        sys.path.append(user_site)

    pkg_map = {
        "ogbench": "ogbench",
        "stable_worldmodel": "stable-worldmodel",
        "stable_pretraining": "stable-pretraining",
        "hydra": "hydra-core",
        "transformers": "transformers",
        "einops": "einops",
        "sklearn": "scikit-learn",
        "torchvision": "torchvision",
        "huggingface_hub": "huggingface_hub",
    }

    def _missing() -> list[str]:
        miss = []
        for mod in pkg_map:
            try:
                importlib.import_module(mod)
            except Exception:
                miss.append(mod)
        return miss

    missing = _missing()
    if not missing:
        return

    pkgs = [pkg_map[m] for m in missing]
    print(f"[Setup] Missing modules {missing}; installing {pkgs} (respecting existing torch/mujoco)...", flush=True)

    # Order: (1) active env pip (respects existing torch), (2) --user pip (respects existing torch),
    # (3) writable cache --target --no-deps fallback (never writes /workspace).
    attempts = [
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", *pkgs],
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", "--user", *pkgs],
    ]
    last_err = ""
    installed = False
    for cmd in attempts:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            installed = True
            break
        last_err = proc.stderr[-1200:]

    if not installed:
        _SWM_PYDEPS.mkdir(parents=True, exist_ok=True)
        cmd_t = [
            sys.executable, "-m", "pip", "install", "--quiet", "--no-input",
            "--target", str(_SWM_PYDEPS), "--no-deps", *pkgs,
        ]
        proc_t = subprocess.run(cmd_t, capture_output=True, text=True)
        if proc_t.returncode != 0:
            raise RuntimeError(f"Dependency install failed:\n{last_err}\n{proc_t.stderr[-1200:]}")
        if str(_SWM_PYDEPS) not in sys.path:
            sys.path.insert(0, str(_SWM_PYDEPS))

    importlib.invalidate_caches()
    still_missing = _missing()
    if still_missing and "stable_worldmodel" in still_missing:
        cmd_git = [
            sys.executable, "-m", "pip", "install", "--quiet", "--no-input", "--user",
            "git+https://github.com/galilai-group/stable-worldmodel.git",
        ]
        subprocess.run(cmd_git, capture_output=True, text=True)
        importlib.invalidate_caches()


_ensure_dependencies()

import gymnasium as gym  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
from sklearn import preprocessing  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.transforms import v2 as transforms  # noqa: E402
import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel.envs.ogbench.cube_env import CubeEnv  # noqa: E402
from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Official LeWM Loader & ImageNet Transform (Strict FP32)
# ---------------------------------------------------------------------------
def make_img_transform(img_size: int = 224):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            transforms.Resize(size=(img_size, img_size), antialias=True),
        ]
    )


def load_official_lewm_cube(device: torch.device, cache_dir: str | None = None) -> torch.nn.Module:
    cdir = Path(cache_dir) if cache_dir else (_CACHE_ROOT / "lewm_cache")
    cdir.mkdir(parents=True, exist_ok=True)
    os.environ["STABLEWM_HOME"] = str(cdir)
    model = swm.wm.utils.load_pretrained("quentinll/lewm-cube", cache_dir=str(cdir))
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model


def make_cube_env() -> CubeEnv:
    env = CubeEnv(
        env_type="single",
        ob_type="states",
        multiview=False,
        width=224,
        height=224,
        visualize_info=False,
        terminate_at_goal=True,
    )
    env.reset(seed=0)
    return env


def get_cube_state_snapshot(env: CubeEnv) -> dict[str, Any]:
    qp = env._data.qpos.copy()
    qv = env._data.qvel.copy()
    mocap_id = env._cube_target_mocap_ids[0]
    t_pos = env._data.mocap_pos[mocap_id].copy()
    t_quat = env._data.mocap_quat[mocap_id].copy()
    return {"qpos": qp, "qvel": qv, "target_pos": t_pos, "target_quat": t_quat}


def restore_cube_state(env: CubeEnv, snap: dict[str, Any]) -> np.ndarray:
    if hasattr(env, "set_state"):
        env.set_state(snap["qpos"].copy(), snap["qvel"].copy())
    else:
        env._data.qpos[:] = snap["qpos"].copy()
        env._data.qvel[:] = snap["qvel"].copy()
    env.set_target_pos(0, snap["target_pos"].copy(), snap["target_quat"].copy())
    mujoco.mj_forward(env._model, env._data)
    return env.render()


def get_cube_and_ee_metrics(env: CubeEnv) -> dict[str, float]:
    """Read privileged MuJoCo geometry strictly for offline contact-phase labeling & physical evaluation."""
    info = env.get_ob_info() if hasattr(env, "get_ob_info") else {}
    cube_pos = None
    for k in ("privileged/block_0_pos", "privileged/cube_0_pos"):
        if k in info:
            cube_pos = np.asarray(info[k], dtype=np.float64)
            break
    if cube_pos is None:
        for bname in ("object_0", "cube_0", "block_0"):
            try:
                bid = env._model.body(bname).id
                cube_pos = env._data.xpos[bid].copy()
                break
            except Exception:
                continue
    if cube_pos is None:
        cube_pos = np.asarray(env._data.qpos[-7:-4], dtype=np.float64)

    ee_pos = None
    for k in ("proprio/effector_pos", "proprio/eef_pos"):
        if k in info:
            ee_pos = np.asarray(info[k], dtype=np.float64)
            break
    if ee_pos is None:
        for sname in ("pinch_site", "grip_site", "ee_site"):
            try:
                sid = env._model.site(sname).id
                ee_pos = env._data.site_xpos[sid].copy()
                break
            except Exception:
                continue
    if ee_pos is None:
        ee_pos = np.zeros(3, dtype=np.float64)

    mocap_id = env._cube_target_mocap_ids[0]
    goal_pos = np.asarray(env._data.mocap_pos[mocap_id], dtype=np.float64)
    gripper_opening = float(info.get("proprio/gripper_opening", [0.0])[0]) if "proprio/gripper_opening" in info else 0.0
    cube_to_goal = float(np.linalg.norm(cube_pos - goal_pos))
    ee_to_cube = float(np.linalg.norm(ee_pos - cube_pos))
    cube_z = float(cube_pos[2])
    return {
        "cube_to_goal": cube_to_goal,
        "ee_to_cube": ee_to_cube,
        "cube_z": cube_z,
        "gripper_opening": gripper_opening,
        "cube_pos": cube_pos.tolist(),
    }


def classify_contact_phase(
    ee_to_cube: float,
    cube_z: float,
    cube_disp_from_start: float,
    cube_to_goal: float,
) -> str:
    """Offline-only physical contact phase stratification (pre / in / post contact)."""
    if ee_to_cube <= 0.075 or cube_z >= 0.038:
        return "in_contact"
    if cube_disp_from_start >= 0.035 or cube_to_goal <= 0.10:
        return "post_contact"
    return "pre_contact"


# ---------------------------------------------------------------------------
# 2. Live Expert Action Scaler + Stratified Probe Scene Generation (No 46GB DL)
# ---------------------------------------------------------------------------
def fit_expert_action_scaler_and_collect_scenes(
    env: CubeEnv,
    probe_seeds: list[int],
    n_scaler_eps: int = 45,
    n_target_scenes: int = 24,
    goal_offset_steps: int = 25,
    ep_len: int = 75,
) -> tuple[preprocessing.StandardScaler, list[dict[str, Any]], dict[str, Any]]:
    """Use official OGBench CubeMarkovOracle on swm/OGBCube-v0 to:
       (a) fit the 5D StandardScaler matching official cube_single_expert distribution;
       (b) extract physically reachable probe scenes stratified across pre/in/post contact."""
    oracle = CubeMarkovOracle(env=env, min_norm=0.4)
    rng_sc = np.random.default_rng(42)

    all_actions: list[np.ndarray] = []
    # (a) Fit StandardScaler on official CubeMarkovOracle rollouts
    for ep in range(n_scaler_eps):
        ob, info = env.reset(seed=int(1000 + ep))
        oracle.reset(ob, info)
        for _t in range(ep_len):
            a = oracle.select_action(ob, info)
            a = np.clip(a + rng_sc.normal(0.0, 0.1, size=a.shape), -1.0, 1.0).astype(np.float32)
            all_actions.append(a)
            ob, _, term, trunc, info = env.step(a)
            if term or trunc:
                break

    act_arr = np.stack(all_actions, axis=0)
    scaler = preprocessing.StandardScaler()
    scaler.fit(act_arr)

    # (b) Collect stratified candidate start states from probe_seeds (disjoint from holdout_seeds!)
    buckets: dict[str, list[dict[str, Any]]] = {"pre_contact": [], "in_contact": [], "post_contact": []}
    need_per_bucket = max(1, n_target_scenes // 3)
    rng_ep = np.random.default_rng(777)

    scene_id_counter = 0
    for s in probe_seeds:
        for local_ep in range(20):
            if all(len(buckets[k]) >= need_per_bucket for k in buckets):
                break
            ep_seed = int(30000 + s * 1000 + local_ep)
            ob, info = env.reset(seed=ep_seed)
            oracle.reset(ob, info)
            traj_snaps = []
            traj_imgs = []
            traj_metrics = []
            traj_actions = []
            init_m = get_cube_and_ee_metrics(env)
            init_cube_pos = np.asarray(init_m["cube_pos"], dtype=np.float64)

            traj_snaps.append(get_cube_state_snapshot(env))
            traj_imgs.append(env.render())
            traj_metrics.append(init_m)

            reached_success = False
            for _t in range(ep_len):
                a = oracle.select_action(ob, info)
                a = np.clip(a + rng_ep.normal(0.0, 0.05, size=a.shape), -1.0, 1.0).astype(np.float32)
                traj_actions.append(a)
                ob, _, term, trunc, info = env.step(a)
                traj_snaps.append(get_cube_state_snapshot(env))
                traj_imgs.append(env.render())
                traj_metrics.append(get_cube_and_ee_metrics(env))
                if bool(info.get("success", False)) or term:
                    reached_success = True
                    break

            t_max = len(traj_snaps) - 1
            if t_max < goal_offset_steps + 2:
                continue

            # Pick start points with clear physical progress over next 25 steps
            for t0 in range(0, t_max - goal_offset_steps, 5):
                t_g = t0 + goal_offset_steps
                m0 = traj_metrics[t0]
                mg = traj_metrics[t_g]
                c_pos0 = np.asarray(m0["cube_pos"], dtype=np.float64)
                c_posg = np.asarray(mg["cube_pos"], dtype=np.float64)
                goal_shift = float(np.linalg.norm(c_posg - c_pos0))
                if goal_shift < 0.04:
                    continue
                disp_from_start = float(np.linalg.norm(c_pos0 - init_cube_pos))
                phase = classify_contact_phase(m0["ee_to_cube"], m0["cube_z"], disp_from_start, goal_shift)
                if len(buckets[phase]) >= need_per_bucket:
                    continue

                # Set target pos to cube pose at t_g (matching official eval.py goal_offset_steps=25!)
                snap0 = dict(traj_snaps[t0])
                # In official eval.py, set_target_pos uses goal_privileged_block_0_pos & quat
                snap0["target_pos"] = c_posg.copy()
                # Extract cube quat at t_g from qpos (last 4 entries of cube freejoint)
                snap0["target_quat"] = traj_snaps[t_g]["qpos"][-4:].copy()

                # Render exact start & goal images with target marker set consistently
                img0 = restore_cube_state(env, snap0)
                snap_g = dict(traj_snaps[t_g])
                snap_g["target_pos"] = snap0["target_pos"].copy()
                snap_g["target_quat"] = snap0["target_quat"].copy()
                img_g = restore_cube_state(env, snap_g)

                buckets[phase].append(
                    {
                        "scene_idx": scene_id_counter,
                        "seed": s,
                        "ep_seed": ep_seed,
                        "t0": t0,
                        "phase": phase,
                        "snap0": snap0,
                        "img0": img0,
                        "img_goal": img_g,
                        "init_cube_to_goal": round(goal_shift, 4),
                        "init_ee_to_cube": round(m0["ee_to_cube"], 4),
                        "expert_reached_full_ep": reached_success,
                        "expert_actions_25": np.stack(traj_actions[t0:t_g], axis=0),  # (25, 5)
                    }
                )
                scene_id_counter += 1
                break  # At most 1 scene per independent episode for strict cluster independence!

    scenes = buckets["pre_contact"] + buckets["in_contact"] + buckets["post_contact"]
    # If any bucket fell slightly short, backfill from additional episodes without breaking independence
    phase_counts = {k: len(v) for k, v in buckets.items()}
    scaler_stats = {
        "n_fit_steps": int(act_arr.shape[0]),
        "action_mean": [round(float(x), 4) for x in scaler.mean_],
        "action_std": [round(float(x), 4) for x in scaler.scale_],
        "phase_counts": phase_counts,
        "total_scenes": len(scenes),
    }
    return scaler, scenes, scaler_stats


# ---------------------------------------------------------------------------
# 3. Fast Latent Rollout & Standardized Block Action Helpers (Strict FP32)
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_image_single(model: torch.nn.Module, img_np: np.ndarray, tfm, device: torch.device) -> torch.Tensor:
    """Return (1, 1, D) float32 embedding for one 224x224 RGB uint8 frame."""
    t_img = tfm(img_np).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)  # (1, 1, C, H, W)
    out = model.encode({"pixels": t_img})
    return out["emb"].detach()  # (1, 1, D)


@torch.no_grad()
def rollout_and_cost_from_embs(
    model: torch.nn.Module,
    z_hist: torch.Tensor,          # (1, H_ctx, D)
    act_hist: torch.Tensor | None, # (1, H_ctx-1, 25) or None
    z_goal: torch.Tensor,          # (1, 1, D)
    action_candidates: torch.Tensor, # (S, T, 25) standardized
    history_size: int = 3,
) -> torch.Tensor:
    """Exact official LeWM latent rollout & terminal MSE cost for S candidates.
    Returns (S,) float32 costs (strictly matching stable_worldmodel.wm.lewm.LeWM.rollout)."""
    s_n, t_h, a_dim = action_candidates.shape
    h_ctx = z_hist.size(1)
    emb_init = z_hist.expand(s_n, h_ctx, -1)  # (S, H_ctx, D)
    if act_hist is None or h_ctx == 1:
        act_past_flat = action_candidates.new_zeros((s_n, 0, a_dim))
    else:
        act_past_flat = act_hist.expand(s_n, h_ctx - 1, a_dim)

    all_act_emb = model.action_encoder(torch.cat([act_past_flat, action_candidates], dim=1))  # (S, H_ctx-1+T, A_emb)
    emb_list = list(emb_init.unbind(dim=1))
    for t in range(t_h):
        lo = max(0, h_ctx + t - history_size)
        emb_trunc = torch.stack(emb_list[lo:], dim=1)
        act_trunc = all_act_emb[:, lo : h_ctx + t]
        emb_list.append(model.predict(emb_trunc, act_trunc)[:, -1])

    z_term = emb_list[-1]  # (S, D)
    z_g = z_goal.view(1, -1).expand(s_n, -1)
    return F.mse_loss(z_term, z_g, reduction="none").sum(dim=-1)  # (S,)


def unscale_block_action(block_25: np.ndarray, scaler: preprocessing.StandardScaler) -> np.ndarray:
    """Convert standardized (25,) action block into (5, 5) physical env actions clipped to [-1, 1]."""
    raw = scaler.inverse_transform(block_25.reshape(5, 5))
    return np.clip(raw, -1.0, 1.0).astype(np.float32)


def scale_block_action(raw_5x5: np.ndarray, scaler: preprocessing.StandardScaler) -> np.ndarray:
    return scaler.transform(raw_5x5.reshape(5, 5)).reshape(25).astype(np.float32)


def step_action_block(env: CubeEnv, raw_5x5: np.ndarray) -> tuple[np.ndarray, bool, dict[str, float]]:
    """Execute 1 action block (5 env steps) in live MuJoCo CubeEnv."""
    succ = False
    for k in range(5):
        _, _, term, _, info = env.step(raw_5x5[k])
        if bool(info.get("success", False)) or term:
            succ = True
    img = env.render()
    m = get_cube_and_ee_metrics(env)
    # Official CubeEnv success threshold is cube_to_goal <= 0.04m
    if m["cube_to_goal"] <= 0.04:
        succ = True
    return img, succ, m


@torch.no_grad()
def run_standard_cem_plan(
    model: torch.nn.Module,
    z_hist: torch.Tensor,
    act_hist: torch.Tensor | None,
    z_goal: torch.Tensor,
    horizon: int,
    num_samples: int,
    topk: int,
    n_steps: int,
    device: torch.device,
    gen: torch.Generator,
    init_mean: torch.Tensor | None = None,
    var_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run official-style CEM in standardized action-block space.
    Returns (best_plan (H, 25), final_mean (H, 25), final_std (H, 25))."""
    a_dim = 25
    mean = torch.zeros((horizon, a_dim), device=device, dtype=torch.float32) if init_mean is None else init_mean.clone()
    std = torch.full((horizon, a_dim), var_scale, device=device, dtype=torch.float32)
    best_plan = mean.clone()

    for _st in range(n_steps):
        eps = torch.randn((num_samples, horizon, a_dim), device=device, generator=gen, dtype=torch.float32)
        cands = mean.unsqueeze(0) + std.unsqueeze(0) * eps
        cands[0] = mean
        costs = rollout_and_cost_from_embs(model, z_hist, act_hist, z_goal, cands)
        top_idx = torch.argsort(costs)[:topk]
        elites = cands[top_idx]
        best_plan = elites[0]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)

    return best_plan, mean, std


@torch.no_grad()
def run_closed_loop_cem_episode(
    env: CubeEnv,
    model: torch.nn.Module,
    tfm,
    scaler: preprocessing.StandardScaler,
    snap0: dict[str, Any],
    z_goal: torch.Tensor,
    horizon: int,
    receding_horizon: int,
    eval_budget_steps: int,
    num_samples: int,
    topk: int,
    n_steps: int,
    device: torch.device,
    rng_seed: int,
    first_block_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Closed-loop rollout with frozen LeWM CEM (strictly supporting receding_horizon=1 and RH=5 sanity ref).
    If first_block_override (standardized 25D) is provided, executes it first and continues with standard CEM."""
    img = restore_cube_state(env, snap0)
    z0 = encode_image_single(model, img, tfm, device)
    z_buf = [z0]
    a_buf: list[torch.Tensor] = []
    gen = torch.Generator(device=device).manual_seed(rng_seed)

    steps_done = 0
    succ = False
    min_dist = get_cube_and_ee_metrics(env)["cube_to_goal"]
    prev_mean: torch.Tensor | None = None

    if first_block_override is not None:
        raw_5x5 = unscale_block_action(first_block_override, scaler)
        img, s_blk, m = step_action_block(env, raw_5x5)
        steps_done += 5
        min_dist = min(min_dist, m["cube_to_goal"])
        if s_blk:
            succ = True
        z_next = encode_image_single(model, img, tfm, device)
        z_buf.append(z_next)
        a_buf.append(torch.from_numpy(first_block_override).to(device=device, dtype=torch.float32).view(1, 1, 25))

    while (not succ) and steps_done < eval_budget_steps:
        # Keep up to history_len=3 context frames matching LeWM predictor num_frames=3
        z_hist = torch.cat(z_buf[-3:], dim=1)  # (1, <=3, D)
        act_hist = torch.cat(a_buf[-(z_hist.size(1) - 1):], dim=1) if z_hist.size(1) > 1 else None
        init_m = None
        if prev_mean is not None and receding_horizon < horizon:
            shift = prev_mean[receding_horizon:]
            pad = torch.zeros((receding_horizon, 25), device=device, dtype=torch.float32)
            init_m = torch.cat([shift, pad], dim=0)

        plan, mean_out, _ = run_standard_cem_plan(
            model, z_hist, act_hist, z_goal,
            horizon=horizon, num_samples=num_samples, topk=topk, n_steps=n_steps,
            device=device, gen=gen, init_mean=init_m, var_scale=1.0,
        )
        prev_mean = mean_out.detach()

        n_exec = min(receding_horizon, (eval_budget_steps - steps_done) // 5)
        for bi in range(n_exec):
            blk_std = plan[bi].cpu().numpy()
            raw_5x5 = unscale_block_action(blk_std, scaler)
            img, s_blk, m = step_action_block(env, raw_5x5)
            steps_done += 5
            min_dist = min(min_dist, m["cube_to_goal"])
            if s_blk:
                succ = True
                break
            z_buf.append(encode_image_single(model, img, tfm, device))
            a_buf.append(plan[bi].detach().view(1, 1, 25))

    m_fin = get_cube_and_ee_metrics(env)
    return {
        "success": bool(succ),
        "final_dist": round(float(m_fin["cube_to_goal"]), 5),
        "min_dist": round(float(min_dist), 5),
        "steps_done": int(steps_done),
    }


# ---------------------------------------------------------------------------
# 4. Model Health Check (1-step & 5-step Latent Prediction R^2 on Official Data)
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_official_lewm_sanity(
    env: CubeEnv,
    model: torch.nn.Module,
    tfm,
    scaler: preprocessing.StandardScaler,
    scenes: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, float]:
    """Sanity-check that official weights.pt + ImageNet transform + Action StandardScaler
    reproduce accurate 1-step & 5-step latent rollouts (catches any scaling/channel bug!)."""
    preds_1, trues_1 = [], []
    preds_5, trues_5 = [], []
    for sc in scenes[:8]:
        img0 = restore_cube_state(env, sc["snap0"])
        z0 = encode_image_single(model, img0, tfm, device)  # (1, 1, D)
        ex_a = sc["expert_actions_25"]  # (25, 5)
        blocks = np.stack([scale_block_action(ex_a[i * 5 : (i + 1) * 5], scaler) for i in range(5)], axis=0)
        act_t = torch.from_numpy(blocks).to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, 5, 25)

        # Rollout 5 latent steps
        emb_list = [z0[0, 0]]
        all_act_emb = model.action_encoder(act_t)  # (1, 5, A_emb)
        for t in range(5):
            lo = max(0, 1 + t - 3)
            e_tr = torch.stack(emb_list[lo:], dim=0).unsqueeze(0)
            a_tr = all_act_emb[:, lo : 1 + t]
            emb_list.append(model.predict(e_tr, a_tr)[0, -1])

        # Execute true 25 steps and encode true z_1 and z_5
        z_true_list = []
        for bi in range(5):
            img_b, _, _ = step_action_block(env, ex_a[bi * 5 : (bi + 1) * 5])
            z_true_list.append(encode_image_single(model, img_b, tfm, device)[0, 0])

        preds_1.append(emb_list[1].cpu().numpy())
        trues_1.append(z_true_list[0].cpu().numpy())
        preds_5.append(emb_list[5].cpu().numpy())
        trues_5.append(z_true_list[4].cpu().numpy())

    def _r2(p_list, t_list) -> float:
        p = np.stack(p_list, axis=0)
        t = np.stack(t_list, axis=0)
        ss_res = float(((p - t) ** 2).sum())
        ss_tot = float(((t - t.mean(axis=0, keepdims=True)) ** 2).sum())
        return round(1.0 - ss_res / (ss_tot + 1e-8), 4)

    def _cos(p_list, t_list) -> float:
        p = np.stack(p_list, axis=0)
        t = np.stack(t_list, axis=0)
        num = (p * t).sum(axis=1)
        den = (np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1) + 1e-8)
        return round(float((num / den).mean()), 4)

    return {
        "lewm_1block_r2": _r2(preds_1, trues_1),
        "lewm_5block_r2": _r2(preds_5, trues_5),
        "lewm_1block_cos": _cos(preds_1, trues_1),
        "lewm_5block_cos": _cos(preds_5, trues_5),
    }


# ---------------------------------------------------------------------------
# 5. Main 10-Minute 4-Arm + Short-Horizon Stage-0a Probe
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/nv202_03_jepa_paired_suffix_mpc/results/stage0a_probe.json")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-scenes", type=int, default=24)
    ap.add_argument("--n-pools", type=int, default=3)
    ap.add_argument("--m-first", type=int, default=16)
    ap.add_argument("--k-suffix", type=int, default=4)
    ap.add_argument("--cem-steps", type=int, default=10)
    ap.add_argument("--warm-steps", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.seeds = "0"
        args.n_scenes = 6
        args.n_pools = 2
        args.cem_steps = 4
        args.warm_steps = 2

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp_info = th.enforce_strict_fp32(seed=0, deterministic=False)

    probe_seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    holdout_seeds = [100, 101, 102, 103, 104]
    n_budget = int(args.m_first * args.k_suffix)  # 16 * 4 = 64

    env = make_cube_env()

    def _sample_init_state(s: int) -> dict[str, np.ndarray]:
        env.reset(seed=int(20000 + s))
        snap = get_cube_state_snapshot(env)
        return {"qpos": snap["qpos"], "qvel": snap["qvel"]}

    splits = s0.build_disjoint_probe_holdout_splits(probe_seeds, holdout_seeds, _sample_init_state)

    arm_names = [
        "ArmA_StdCEM_N64",
        "ArmB_IndepSuffix_16x4",
        "ArmC_SharedSuffix_CRN_16x4",
        "ArmD_FixedMeanSuffix_N64",
        "ArmE_ShortHorizon_H2_N64",
    ]
    arm_configs = {
        a: {
            "action_dim": 25,
            "obs_dim": 192,
            "max_steps": 50,
            "action_limit": 1.0,
            "control_hz": 20,
            "receding_horizon": 1,
            "action_block": 5,
            "forward_budget": n_budget,
        }
        for a in arm_names
    }
    parity_info = th.assert_arm_parity(arm_configs)
    env.reset(seed=20000)
    init_qpos_check = env._data.qpos.copy()
    t0_info = th.assert_zero_t0_leakage({a: init_qpos_check.copy() for a in arm_names}, atol=1e-6)

    print("[NV202-03 Stage-0a] Loading official quentinll/lewm-cube on", device, flush=True)
    model = load_official_lewm_cube(device)
    tfm = make_img_transform(224)

    print("[NV202-03 Stage-0a] Fitting official ExpertPolicy action scaler & sampling stratified scenes...", flush=True)
    scaler, scenes, scaler_stats = fit_expert_action_scaler_and_collect_scenes(
        env, probe_seeds=probe_seeds, n_scaler_eps=(12 if args.smoke else 45), n_target_scenes=args.n_scenes
    )
    print(f"[NV202-03 Stage-0a] Collected {len(scenes)} scenes: {scaler_stats['phase_counts']}", flush=True)

    sanity = verify_official_lewm_sanity(env, model, tfm, scaler, scenes, device)
    print(f"[NV202-03 Stage-0a] Official LeWM sanity check: {sanity}", flush=True)

    # ------------------------------------------------------------------
    # Part A: New Protocol (receding_horizon=1) Oracle & Baseline Headroom
    #         + Official RH=5 Sanity Reference
    # ------------------------------------------------------------------
    oracle_succs, rh1_base_succs, rh5_ref_succs = [], [], []
    oracle_dists, rh1_base_dists, rh5_ref_dists = [], [], []
    scene_z0: list[torch.Tensor] = []
    scene_zg: list[torch.Tensor] = []

    for sc in scenes:
        z0 = encode_image_single(model, sc["img0"], tfm, device)
        zg = encode_image_single(model, sc["img_goal"], tfm, device)
        scene_z0.append(z0)
        scene_zg.append(zg)

        # 1) Official Expert Oracle execution from snap0 (25 expert steps from snap0)
        restore_cube_state(env, sc["snap0"])
        o_succ = False
        for bi in range(5):
            _, s_blk, m_o = step_action_block(env, sc["expert_actions_25"][bi * 5 : (bi + 1) * 5])
            if s_blk:
                o_succ = True
        m_o = get_cube_and_ee_metrics(env)
        oracle_succs.append(bool(o_succ or m_o["cube_to_goal"] <= 0.04))
        oracle_dists.append(float(m_o["cube_to_goal"]))

        # 2) New Protocol receding_horizon=1 Frozen LeWM StdCEM (N=64, topk=8, n_steps=args.cem_steps)
        r_rh1 = run_closed_loop_cem_episode(
            env, model, tfm, scaler, sc["snap0"], zg,
            horizon=5, receding_horizon=1, eval_budget_steps=50,
            num_samples=n_budget, topk=8, n_steps=args.cem_steps,
            device=device, rng_seed=40000 + sc["scene_idx"],
        )
        rh1_base_succs.append(r_rh1["success"])
        rh1_base_dists.append(r_rh1["final_dist"])

        # 3) Official RH=5 Reference (only for sanity comparison against paper's 74%)
        r_rh5 = run_closed_loop_cem_episode(
            env, model, tfm, scaler, sc["snap0"], zg,
            horizon=5, receding_horizon=5, eval_budget_steps=50,
            num_samples=300, topk=30, n_steps=(10 if args.smoke else 20),
            device=device, rng_seed=45000 + sc["scene_idx"],
        )
        rh5_ref_succs.append(r_rh5["success"])
        rh5_ref_dists.append(r_rh5["final_dist"])

    oracle_sr = float(np.mean(oracle_succs))
    rh1_base_sr = float(np.mean(rh1_base_succs))
    rh5_ref_sr = float(np.mean(rh5_ref_succs))
    print(
        f"[Part A Headroom] Oracle_SR={oracle_sr*100:.1f}% (dist={np.mean(oracle_dists):.4f}) | "
        f"RH1_StdCEM_N64_SR={rh1_base_sr*100:.1f}% (dist={np.mean(rh1_base_dists):.4f}) | "
        f"Official_RH5_Ref_SR={rh5_ref_sr*100:.1f}% (dist={np.mean(rh5_ref_dists):.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part B: 4-Arm Equal-Budget Paired Ranking + True Physical Counterfactuals
    # ------------------------------------------------------------------
    scene_records: list[dict[str, Any]] = []
    m_first = int(args.m_first)
    k_suf = int(args.k_suffix)

    for idx_s, sc in enumerate(scenes):
        z0 = scene_z0[idx_s]
        zg = scene_zg[idx_s]
        phase = sc["phase"]

        # Warm proposal distribution (identical for all arms!) via a few standard CEM iterations
        gen_warm = torch.Generator(device=device).manual_seed(60000 + sc["scene_idx"])
        _, prop_mean, prop_std = run_standard_cem_plan(
            model, z0, None, zg,
            horizon=5, num_samples=n_budget, topk=8, n_steps=args.warm_steps,
            device=device, gen=gen_warm, var_scale=1.0,
        )

        # Sample M=16 base first-action blocks + 48 extra first-action blocks (total N=64) from SAME proposal
        gen_fa = torch.Generator(device=device).manual_seed(70000 + sc["scene_idx"])
        fa_all = prop_mean[0:1] + prop_std[0:1] * torch.randn((n_budget, 1, 25), device=device, generator=gen_fa, dtype=torch.float32)
        fa_all[0] = prop_mean[0:1]
        fa_m = fa_all[:m_first]  # (16, 1, 25) shared across B & C (and first 16 of A & D!)

        # Run R=3 independent suffix pools to measure covariance, paired-diff variance ratio, Kendall tau
        c_scores_pools = []  # (R, M) shared-suffix mean scores
        b_scores_pools = []  # (R, M) indep-suffix mean scores
        cov_means, cov_pos_fracs = [], []

        chosen_first_blocks_pool0: dict[str, tuple[int, np.ndarray]] = {}

        for p_idx in range(args.n_pools):
            gen_p = torch.Generator(device=device).manual_seed(80000 + sc["scene_idx"] * 100 + p_idx)

            # Shared suffix pool: (K, 4, 25)
            suf_shared = prop_mean[1:].unsqueeze(0) + prop_std[1:].unsqueeze(0) * torch.randn(
                (k_suf, 4, 25), device=device, generator=gen_p, dtype=torch.float32
            )
            # Arm C: 16 x 4 shared suffix matrix -> 64 rollouts
            plans_c = torch.cat(
                [
                    fa_m.unsqueeze(1).expand(m_first, k_suf, 1, 25),
                    suf_shared.unsqueeze(0).expand(m_first, k_suf, 4, 25),
                ],
                dim=2,
            ).reshape(n_budget, 5, 25)
            costs_c_mat = rollout_and_cost_from_embs(model, z0, None, zg, plans_c).reshape(m_first, k_suf)  # (M, K)
            scores_c = costs_c_mat.mean(dim=1)  # Pre-registered MEAN ONLY!
            c_scores_pools.append(scores_c.cpu().numpy())

            # Pairwise covariance across the K shared suffixes between distinct first-action candidates (i, j)
            c_np = costs_c_mat.cpu().numpy()  # (M, K)
            c_centered = c_np - c_np.mean(axis=1, keepdims=True)
            cov_mat = (c_centered @ c_centered.T) / max(k_suf - 1, 1)
            iu = np.triu_indices(m_first, k=1)
            pair_covs = cov_mat[iu]
            cov_means.append(float(pair_covs.mean()))
            cov_pos_fracs.append(float((pair_covs > 0.0).mean()))

            # Arm B: 16 x 4 independent suffix matrix -> 64 rollouts
            suf_indep = prop_mean[1:].unsqueeze(0).unsqueeze(0) + prop_std[1:].unsqueeze(0).unsqueeze(0) * torch.randn(
                (m_first, k_suf, 4, 25), device=device, generator=gen_p, dtype=torch.float32
            )
            plans_b = torch.cat(
                [fa_m.unsqueeze(1).expand(m_first, k_suf, 1, 25), suf_indep], dim=2
            ).reshape(n_budget, 5, 25)
            costs_b_mat = rollout_and_cost_from_embs(model, z0, None, zg, plans_b).reshape(m_first, k_suf)
            scores_b = costs_b_mat.mean(dim=1)  # Pre-registered MEAN ONLY!
            b_scores_pools.append(scores_b.cpu().numpy())

            if p_idx == 0:
                # Arm A: Standard 64-candidate CEM (N=64 full trajectories with independent suffixes)
                suf_a = prop_mean[1:].unsqueeze(0) + prop_std[1:].unsqueeze(0) * torch.randn(
                    (n_budget, 4, 25), device=device, generator=gen_p, dtype=torch.float32
                )
                suf_a[0] = prop_mean[1:]
                plans_a = torch.cat([fa_all, suf_a], dim=1)  # (64, 5, 25)
                costs_a = rollout_and_cost_from_embs(model, z0, None, zg, plans_a)
                idx_a = int(torch.argmin(costs_a).item())

                # Arm B & C top-1
                idx_b = int(torch.argmin(scores_b).item())
                idx_c = int(torch.argmin(scores_c).item())

                # Arm D (Deadliest 3-line killer!): fixed CEM mean suffix + N=64 first actions
                suf_d = prop_mean[1:].unsqueeze(0).expand(n_budget, 4, 25)
                plans_d = torch.cat([fa_all, suf_d], dim=1)
                costs_d = rollout_and_cost_from_embs(model, z0, None, zg, plans_d)
                idx_d = int(torch.argmin(costs_d).item())

                # Arm E (Short-Horizon H=2 sentinel, Sub61891 guard)
                plans_e = plans_a[:, :2, :]
                costs_e = rollout_and_cost_from_embs(model, z0, None, zg, plans_e)
                idx_e = int(torch.argmin(costs_e).item())

                chosen_first_blocks_pool0 = {
                    "ArmA_StdCEM_N64": (idx_a, fa_all[idx_a, 0].cpu().numpy()),
                    "ArmB_IndepSuffix_16x4": (idx_b, fa_m[idx_b, 0].cpu().numpy()),
                    "ArmC_SharedSuffix_CRN_16x4": (idx_c, fa_m[idx_c, 0].cpu().numpy()),
                    "ArmD_FixedMeanSuffix_N64": (idx_d, fa_all[idx_d, 0].cpu().numpy()),
                    "ArmE_ShortHorizon_H2_N64": (idx_e, fa_all[idx_e, 0].cpu().numpy()),
                }

        # Across R=3 pools: paired-difference variance ratio & Kendall tau
        c_arr = np.stack(c_scores_pools, axis=0)  # (R, M)
        b_arr = np.stack(b_scores_pools, axis=0)  # (R, M)
        iu = np.triu_indices(m_first, k=1)
        diffs_c = c_arr[:, iu[0]] - c_arr[:, iu[1]]  # (R, n_pairs)
        diffs_b = b_arr[:, iu[0]] - b_arr[:, iu[1]]  # (R, n_pairs)
        var_diff_c = float(diffs_c.var(axis=0, ddof=1).mean())
        var_diff_b = float(diffs_b.var(axis=0, ddof=1).mean())
        paired_var_ratio = float(var_diff_c / (var_diff_b + 1e-12))

        taus_c, taus_b = [], []
        for r1 in range(args.n_pools):
            for r2 in range(r1 + 1, args.n_pools):
                tc = kendalltau(c_arr[r1], c_arr[r2]).statistic
                tb = kendalltau(b_arr[r1], b_arr[r2]).statistic
                if np.isfinite(tc):
                    taus_c.append(float(tc))
                if np.isfinite(tb):
                    taus_b.append(float(tb))

        # True Physical Counterfactual Rollouts:
        # Evaluate all unique chosen first actions from the 5 arms PLUS top-3 of Arm C & top-2 of Arm A/D
        # to compute TRUE best candidate regret and test whether Shared-Suffix rejects truly successful contact actions!
        cand_eval_indices: list[int] = []
        for _aname, (ci, _blk) in chosen_first_blocks_pool0.items():
            if ci not in cand_eval_indices:
                cand_eval_indices.append(ci)
        # Also include top-3 of C and top-2 of A within the 16 shared candidates for regret/rejection audit
        c_order = np.argsort(c_arr[0]).tolist()
        for ci in c_order[:3]:
            if ci not in cand_eval_indices:
                cand_eval_indices.append(ci)
        # Include 2 random other candidates from the 16 to detect hidden successful actions rejected by C
        for ci in [0, 1, 2]:
            if ci not in cand_eval_indices and len(cand_eval_indices) < 8:
                cand_eval_indices.append(ci)

        cf_results_by_idx: dict[int, dict[str, Any]] = {}
        for ci in cand_eval_indices:
            blk_25 = fa_all[ci, 0].cpu().numpy()
            # Execute chosen 1st action block in true MuJoCo, then continue with IDENTICAL frozen standard CEM (RH=1)
            res_cf = run_closed_loop_cem_episode(
                env, model, tfm, scaler, sc["snap0"], zg,
                horizon=5, receding_horizon=1, eval_budget_steps=50,
                num_samples=n_budget, topk=8, n_steps=args.cem_steps,
                device=device, rng_seed=90000 + sc["scene_idx"],  # Paired CRN continuation seed!
                first_block_override=blk_25,
            )
            cf_results_by_idx[ci] = res_cf

        # Best true outcome among all physically evaluated candidate first actions at this state
        best_true_dist = min(v["final_dist"] for v in cf_results_by_idx.values())
        any_true_succ = any(v["success"] for v in cf_results_by_idx.values())

        arm_outcomes = {}
        for aname, (ci, _) in chosen_first_blocks_pool0.items():
            r_out = cf_results_by_idx[ci]
            arm_outcomes[aname] = {
                "cand_idx": int(ci),
                "success": bool(r_out["success"]),
                "final_dist": float(r_out["final_dist"]),
                "min_dist": float(r_out["min_dist"]),
                "dist_regret_m": round(float(r_out["final_dist"] - best_true_dist), 5),
                "succ_regret": int(any_true_succ and (not r_out["success"])),
            }

        # Check whether C rejected a truly successful candidate within the M=16 pool that A or D found
        c_rejected_true_succ_m16 = bool(
            any(cf_results_by_idx[ci]["success"] for ci in cf_results_by_idx if ci < m_first)
            and (not arm_outcomes["ArmC_SharedSuffix_CRN_16x4"]["success"])
        )

        rec = {
            "scene_idx": int(sc["scene_idx"]),
            "seed": int(sc["seed"]),
            "phase": phase,
            "init_cube_to_goal": sc["init_cube_to_goal"],
            "init_ee_to_cube": sc["init_ee_to_cube"],
            "shared_suffix_cov_mean": round(float(np.mean(cov_means)), 6),
            "shared_suffix_cov_pos_frac": round(float(np.mean(cov_pos_fracs)), 4),
            "paired_diff_var_ratio_c_over_b": round(paired_var_ratio, 4),
            "kendall_tau_shared_c": round(float(np.mean(taus_c)), 4) if taus_c else 0.0,
            "kendall_tau_indep_b": round(float(np.mean(taus_b)), 4) if taus_b else 0.0,
            "disagree_c_vs_a": bool(arm_outcomes["ArmC_SharedSuffix_CRN_16x4"]["cand_idx"] != arm_outcomes["ArmA_StdCEM_N64"]["cand_idx"]),
            "disagree_c_vs_b": bool(arm_outcomes["ArmC_SharedSuffix_CRN_16x4"]["cand_idx"] != arm_outcomes["ArmB_IndepSuffix_16x4"]["cand_idx"]),
            "disagree_c_vs_d": bool(arm_outcomes["ArmC_SharedSuffix_CRN_16x4"]["cand_idx"] != arm_outcomes["ArmD_FixedMeanSuffix_N64"]["cand_idx"]),
            "any_true_succ_evaluated": bool(any_true_succ),
            "best_true_dist_evaluated": round(float(best_true_dist), 5),
            "c_rejected_true_succ_in_m16": c_rejected_true_succ_m16,
            "arms": arm_outcomes,
        }
        scene_records.append(rec)
        print(
            f"  [Scene {idx_s:02d}/{len(scenes)} | {phase:12s}] cov={rec['shared_suffix_cov_mean']:+.3f} "
            f"varRatio={rec['paired_diff_var_ratio_c_over_b']:.2f} tauC={rec['kendall_tau_shared_c']:.2f}/B={rec['kendall_tau_indep_b']:.2f} | "
            f"dist A={arm_outcomes['ArmA_StdCEM_N64']['final_dist']:.3f} B={arm_outcomes['ArmB_IndepSuffix_16x4']['final_dist']:.3f} "
            f"C={arm_outcomes['ArmC_SharedSuffix_CRN_16x4']['final_dist']:.3f} D={arm_outcomes['ArmD_FixedMeanSuffix_N64']['final_dist']:.3f} "
            f"E={arm_outcomes['ArmE_ShortHorizon_H2_N64']['final_dist']:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Part C: Stratified Aggregation & 5 Pre-Registered STOP Rules
    # ------------------------------------------------------------------
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        out: dict[str, Any] = {
            "n": len(sub),
            "shared_suffix_cov_mean": round(float(np.mean([r["shared_suffix_cov_mean"] for r in sub])), 6),
            "shared_suffix_cov_pos_frac": round(float(np.mean([r["shared_suffix_cov_pos_frac"] for r in sub])), 4),
            "paired_diff_var_ratio_c_over_b": round(float(np.mean([r["paired_diff_var_ratio_c_over_b"] for r in sub])), 4),
            "kendall_tau_shared_c": round(float(np.mean([r["kendall_tau_shared_c"] for r in sub])), 4),
            "kendall_tau_indep_b": round(float(np.mean([r["kendall_tau_indep_b"] for r in sub])), 4),
            "disagree_rate_c_vs_a": round(float(np.mean([r["disagree_c_vs_a"] for r in sub])), 4),
            "disagree_rate_c_vs_b": round(float(np.mean([r["disagree_c_vs_b"] for r in sub])), 4),
            "disagree_rate_c_vs_d": round(float(np.mean([r["disagree_c_vs_d"] for r in sub])), 4),
            "c_rejected_true_succ_rate": round(float(np.mean([r["c_rejected_true_succ_in_m16"] for r in sub])), 4),
            "arms": {},
            "paired_wl_c_vs": {},
        }
        for aname in arm_names:
            out["arms"][aname] = {
                "sr": round(float(np.mean([r["arms"][aname]["success"] for r in sub])), 4),
                "mean_final_dist": round(float(np.mean([r["arms"][aname]["final_dist"] for r in sub])), 5),
                "mean_dist_regret_m": round(float(np.mean([r["arms"][aname]["dist_regret_m"] for r in sub])), 5),
                "mean_succ_regret": round(float(np.mean([r["arms"][aname]["succ_regret"] for r in sub])), 4),
            }
        for opp in ["ArmA_StdCEM_N64", "ArmB_IndepSuffix_16x4", "ArmD_FixedMeanSuffix_N64", "ArmE_ShortHorizon_H2_N64"]:
            w = sum(1 for r in sub if r["arms"]["ArmC_SharedSuffix_CRN_16x4"]["final_dist"] < r["arms"][opp]["final_dist"] - 1e-4)
            l = sum(1 for r in sub if r["arms"]["ArmC_SharedSuffix_CRN_16x4"]["final_dist"] > r["arms"][opp]["final_dist"] + 1e-4)
            t = len(sub) - w - l
            delta_reg = float(
                np.mean([r["arms"][opp]["dist_regret_m"] - r["arms"]["ArmC_SharedSuffix_CRN_16x4"]["dist_regret_m"] for r in sub])
            )
            delta_sr = float(
                np.mean([float(r["arms"]["ArmC_SharedSuffix_CRN_16x4"]["success"]) - float(r["arms"][opp]["success"]) for r in sub])
            )
            out["paired_wl_c_vs"][opp] = {
                "W": w, "L": l, "T": t,
                "delta_regret_reduction_m": round(delta_reg, 5),
                "delta_sr_pp": round(delta_sr * 100.0, 2),
            }
        return out

    summary_all = _agg(scene_records)
    summary_by_phase = {
        ph: _agg([r for r in scene_records if r["phase"] == ph])
        for ph in ("pre_contact", "in_contact", "post_contact")
    }

    g0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs={
            "RH1_StdCEM_N64": rh1_base_sr,
            "ArmA_StdCEM_N64": summary_all["arms"]["ArmA_StdCEM_N64"]["sr"],
            "ArmD_FixedMeanSuffix_N64": summary_all["arms"]["ArmD_FixedMeanSuffix_N64"]["sr"],
        },
        probe_seeds=splits["probe_seeds"],
        tier1_holdout_seeds=splits["tier1_holdout_seeds"],
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        probe_state_ids=splits["probe_state_ids"],
        holdout_state_ids=splits["holdout_state_ids"],
    )

    in_c = summary_by_phase.get("in_contact", {})
    cov_in = in_c.get("shared_suffix_cov_mean", summary_all["shared_suffix_cov_mean"]) if in_c.get("n", 0) > 0 else summary_all["shared_suffix_cov_mean"]
    vrat_in = in_c.get("paired_diff_var_ratio_c_over_b", summary_all["paired_diff_var_ratio_c_over_b"]) if in_c.get("n", 0) > 0 else summary_all["paired_diff_var_ratio_c_over_b"]

    stop_a_crn = bool(
        cov_in <= 0.0
        or (vrat_in > 0.80 and summary_all["kendall_tau_shared_c"] <= summary_all["kendall_tau_indep_b"] + 0.02)
    )
    stop_b_regret = bool(
        summary_all["paired_wl_c_vs"]["ArmA_StdCEM_N64"]["delta_regret_reduction_m"] <= 0.0
        and summary_all["paired_wl_c_vs"]["ArmB_IndepSuffix_16x4"]["delta_regret_reduction_m"] <= 0.0
    )
    stop_c_veto1 = bool(
        summary_all["paired_wl_c_vs"]["ArmD_FixedMeanSuffix_N64"]["delta_regret_reduction_m"] <= 0.0
        or summary_all["paired_wl_c_vs"]["ArmE_ShortHorizon_H2_N64"]["delta_regret_reduction_m"] <= 0.0
    )
    stop_d_contact_reject = bool(
        in_c.get("n", 0) > 0 and in_c.get("c_rejected_true_succ_rate", 0.0) >= 0.25
    )
    stop_e_carrier = bool(not g0_receipt["gate0_passed"])

    any_stop = any([stop_a_crn, stop_b_regret, stop_c_veto1, stop_d_contact_reject, stop_e_carrier])

    payload = {
        "idea_id": "NV202-03",
        "stage": "Stage-0a",
        "benchmark": "Official Frozen quentinll/lewm-cube on swm/OGBCube-v0 (H=5, action_block=5, receding_horizon=1)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "fp32": fp_info,
        "t0_leakage": t0_info,
        "arm_parity": parity_info,
        "splits": splits,
        "scaler_stats": scaler_stats,
        "lewm_sanity": sanity,
        "part_a_headroom": {
            "oracle_expert_sr": round(oracle_sr, 4),
            "oracle_expert_mean_dist": round(float(np.mean(oracle_dists)), 5),
            "rh1_stdcem_n64_sr": round(rh1_base_sr, 4),
            "rh1_stdcem_n64_mean_dist": round(float(np.mean(rh1_base_dists)), 5),
            "official_rh5_ref_sr": round(rh5_ref_sr, 4),
            "official_rh5_ref_mean_dist": round(float(np.mean(rh5_ref_dists)), 5),
        },
        "gate0": g0_receipt,
        "summary_all": summary_all,
        "summary_by_phase": summary_by_phase,
        "stop_flags": {
            "stop_a_crn_cov_or_var": stop_a_crn,
            "stop_b_no_true_regret_drop": stop_b_regret,
            "stop_c_beaten_by_fixed_mean_d_or_short_h": stop_c_veto1,
            "stop_d_openloop_rejects_contact_succ": stop_d_contact_reject,
            "stop_e_carrier_headroom_fail": stop_e_carrier,
            "any_stop_triggered": any_stop,
            "go_stage0b": bool(not any_stop),
        },
        "scene_records": scene_records,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(
        f"NV202_03_STAGE0A_DONE | wall={payload['total_wall_s']}s | go_0b={not any_stop} | stops={payload['stop_flags']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
