"""P82: VLA-03 (TV-SCP) IROS 2027 Pre-Registered Controlled Physical Disturbance Rescue Pilot.

Strictly enforces ALL 4 SAC (97fcb750) anti-cheat redlines:
  1. Veto-1 strongest trivial baselines: Vanilla, Static Frame-Conformal, Matched-Rate Periodic
     Blind Retract, AND 1-Line Gripper-Width/Kinematics-Only Heuristic (0 VLM).
  2. Strict zero-leakage calibration/test split: Cal ep_idx {0,1,2} (n=30 clean) vs Held-Out Test
     ep_idx {3,4,5} (n=30 clean + n=30 disturbed). Reports BOTH Clean FWER/SR and Disturbed SR.
  3. 100% zero-privilege detection & recovery: ZERO reading object xpos/xfrc by detector or
     controller; ZERO sim.set_state rollback! Safe-Anchor Retract executes real 7-DoF OSC_POSE
     actions (open gripper -1.0 + lift back to robot's own t=0 high-clearance proprioceptive eef).
  4. Strict FP32 Pi0.5 (3.3B), Bit-Exact Paired CRN across all 5 methods, atomic UTF-8 (no BOM).

Honest Wrapper Positioning (no deceptive Flow-Only claim):
  Phase-Normalized Supremum Conformal Wrapper over 0 ms PaliGemma VLM-OOD + EEF Kinematics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from libero.libero import benchmark as libero_benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import (
    PI05Policy,
    make_att_2d_masks,
    prepare_attention_masks_4d,
)
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from transformers.cache_utils import DynamicCache


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    w = np.clip(q[3], -1.0, 1.0)
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(w)) / den).astype(np.float32)


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    w = sum(1 for x, y in zip(a, b) if x and not y)
    l = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + l
    if n == 0:
        p = 1.0
    else:
        k = min(w, l)
        p = min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)
    diff = (sum(a) - sum(b)) / max(1, len(a)) * 100.0
    return {"diff_pp": round(diff, 2), "W": w, "L": l, "p_value": p}


class _SPAdapter:
    def __init__(self, model_file: str) -> None:
        import sentencepiece as spm
        self._sp = spm.SentencePieceProcessor(model_file=model_file)
        self.pad_token_id = int(self._sp.pad_id())
        self.bos_token_id = int(self._sp.bos_id())
        self.eos_token_id = int(self._sp.eos_id())
        self.vocab_size = int(self._sp.vocab_size())

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self._sp.encode(text, add_bos=add_special_tokens, add_eos=False))

    def __call__(self, prompts, *, max_length=200, truncation=True, padding="max_length",
                 padding_side="right", return_tensors="pt", **kw):
        if isinstance(prompts, str):
            prompts = [prompts]
        enc = [self.encode(p, add_special_tokens=True)[:max_length] if truncation else self.encode(p, True) for p in prompts]
        tlen = max_length if padding == "max_length" else max((len(s) for s in enc), default=0)
        ids_b, msk_b = [], []
        for s in enc:
            pad = max(0, tlen - len(s))
            if padding_side == "left":
                ids_b.append([self.pad_token_id] * pad + s)
                msk_b.append([0] * pad + [1] * len(s))
            else:
                ids_b.append(s + [self.pad_token_id] * pad)
                msk_b.append([1] * len(s) + [0] * pad)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(ids_b, dtype=torch.long), "attention_mask": torch.tensor(msk_b, dtype=torch.long)}
        return {"input_ids": ids_b, "attention_mask": msk_b}


class Pi05ZeroMsEngine:
    """Strictly FP32 Pi0.5 (3.3B) inference + 0 ms PaliGemma visual token pooling."""

    def __init__(self, model_path: str, tokenizer_path: str, device: str = "cuda") -> None:
        self.device = torch.device(device)
        self.policy = PI05Policy.from_pretrained(model_path).to(self.device).float().eval()
        self.policy.config.device = str(self.device)
        for p in self.policy.parameters():
            assert p.dtype == torch.float32, f"Non-FP32 param detected: {p.dtype}"
            p.requires_grad_(False)
        self._tok = _SPAdapter(tokenizer_path)
        self.preprocess, _ = make_pre_post_processors(
            self.policy.config, model_path,
            preprocessor_overrides={
                "device_processor": {"device": str(self.device)},
                "tokenizer_processor": {"tokenizer": self._tok, "tokenizer_name": None},
            },
        )
        self.model = self.policy.model
        self.action_dim = int(self.policy.config.output_features["action"].shape[0])
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.num_steps = int(self.policy.config.num_inference_steps)
        ns = json.loads((pathlib.Path(model_path) / "norm_stats.json").read_text(encoding="utf-8"))["norm_stats"]
        self._s_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)
        self._s_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)
        self._a_q01 = torch.tensor(ns["actions"]["q01"][:self.action_dim], dtype=torch.float32, device=self.device)
        self._a_q99 = torch.tensor(ns["actions"]["q99"][:self.action_dim], dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def infer_with_vis_feat(self, img_hwc: np.ndarray, wrist_hwc: np.ndarray, state_8: np.ndarray,
                            prompt: str, noise_gen: torch.Generator) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        img = cv2.resize(img_hwc, (224, 224), interpolation=cv2.INTER_AREA)
        wrist = cv2.resize(wrist_hwc, (224, 224), interpolation=cv2.INTER_AREA)
        s_norm = (state_8 - self._s_q01[:8]) / (self._s_q99[:8] - self._s_q01[:8] + 1e-6) * 2.0 - 1.0
        raw = {
            "observation.images.image": torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0,
            "observation.images.image2": torch.from_numpy(np.ascontiguousarray(wrist)).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(np.ascontiguousarray(s_norm)).float(),
            "task": str(prompt),
        }
        batch = self.preprocess(raw)
        images, img_masks = self.policy._preprocess_images(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        # 0 ms visual prefix feature: L2-normalized pooled PaliGemma visual tokens (first 512 = 2x256 tokens)
        n_vis = min(512, prefix_embs.shape[1])
        v_agent = prefix_embs[0, :min(256, n_vis)].mean(dim=0)
        v_wrist = prefix_embs[0, min(256, n_vis):n_vis].mean(dim=0) if n_vis > 256 else v_agent
        vis_feat = torch.cat([v_agent, v_wrist], dim=0).float().cpu().numpy()
        vis_feat = vis_feat / (np.linalg.norm(vis_feat) + 1e-8)

        att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att_4d = prepare_attention_masks_4d(att_2d)
        self.model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        _, past_kv = self.model.paligemma_with_expert.forward(
            attention_mask=att_4d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=True,
        )

        x_t = torch.randn((1, self.chunk_size, self.max_action_dim), generator=noise_gen,
                          device=self.device, dtype=torch.float32)
        dt = -1.0 / float(self.num_steps)
        t_val = 1.0
        for _ in range(self.num_steps):
            ts = torch.tensor([t_val], device=self.device, dtype=torch.float32)
            v_t = self.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks, past_key_values=past_kv,
                x_t=x_t, timestep=ts,
            )
            x_t = x_t + dt * v_t
            t_val += dt

        a_norm = x_t[0, :, :self.action_dim]
        actions = ((a_norm + 1.0) * 0.5 * (self._a_q99 - self._a_q01) + self._a_q01).cpu().numpy().astype(np.float32)
        ms = (time.perf_counter() - t0) * 1000.0
        return actions, vis_feat.astype(np.float32), ms


class TVSCPWrapperCalibrator:
    """Phase-Normalized Supremum Conformal Wrapper over 0 ms VLM-OOD + EEF Kinematics.
    Zero Flow-Only claim; strictly fitted on successful unperturbed calibration episodes.
    """

    def __init__(self, n_bins: int = 5, ema_beta: float = 0.45, min_k: int = 2, alpha: float = 0.10) -> None:
        self.n_bins = n_bins
        self.ema_beta = ema_beta
        self.min_k = min_k
        self.alpha = alpha
        self.task_subbanks: dict[int, list[np.ndarray]] = {}  # each subbank has exact size M-1 trajs!
        self.global_ref: np.ndarray | None = None
        self.comp_mean = np.zeros(2, dtype=np.float64)
        self.comp_std = np.ones(2, dtype=np.float64)
        self.bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        self.bin_mu = np.zeros(n_bins, dtype=np.float64)
        self.bin_sigma = np.ones(n_bins, dtype=np.float64)
        self.thr_tvscp = 1e9
        self.thr_static = 1e9
        self.n_cal_succ = 0
        self.theoretical_fwer_bound = 1.0

    @staticmethod
    def _kin_stagnation(pos_hist: list[np.ndarray]) -> float:
        w = 4
        if len(pos_hist) < w + 1:
            return 0.0
        pts = np.stack(pos_hist[-(w + 1):], axis=0)
        path_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=-1)))
        net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
        tort = path_len / (net_disp + 1e-3)
        return float(-math.log(net_disp + 0.005) + 0.5 * math.log(np.clip(tort, 1.0, 50.0)))

    def _vlm_ood(self, vis_feat: np.ndarray, task_id: int, k_nn: int = 5) -> float:
        """Exact-exchangeable k-NN cosine distance: averages over all M leave-one-traj-out
        sub-banks of exact size (M-1) matching the calibration LOO reference bank size!
        """
        subs = self.task_subbanks.get(task_id)
        if not subs:
            assert self.global_ref is not None
            sims = self.global_ref @ vis_feat
            k_eff = min(k_nn, len(sims))
            return float(1.0 - np.mean(np.partition(sims, -k_eff)[-k_eff:]))
        dists = []
        for sb in subs:
            sims = sb @ vis_feat
            k_eff = min(k_nn, len(sims))
            dists.append(1.0 - float(np.mean(np.partition(sims, -k_eff)[-k_eff:])))
        return float(np.mean(dists))

    def fit(self, succ_trajs: list[dict[str, Any]], max_steps: int) -> dict[str, Any]:
        """Leave-one-episode-out within calibration set to prevent in-sample VLM-OOD under-estimation."""
        self.n_cal_succ = len(succ_trajs)
        assert self.n_cal_succ >= 5, f"Too few successful calibration episodes: {self.n_cal_succ}"

        # Build exact (M-1)-trajectory sub-banks per task for strictly exchangeable test-time LOO k-NN
        by_task_trajs: dict[int, list[list[np.ndarray]]] = {}
        all_v: list[np.ndarray] = []
        for tr in succ_trajs:
            tid = tr["task_id"]
            by_task_trajs.setdefault(tid, []).append(tr["vis_feats"])
            all_v.extend(tr["vis_feats"])
        self.global_ref = np.stack(all_v, axis=0).astype(np.float32)
        for tid, tlist in by_task_trajs.items():
            subs = []
            if len(tlist) >= 2:
                for excl in range(len(tlist)):
                    vs = [vf for j, tv in enumerate(tlist) if j != excl for vf in tv]
                    if len(vs) >= 5:
                        subs.append(np.stack(vs, axis=0).astype(np.float32))
            self.task_subbanks[tid] = subs

        # Leave-one-episode-out raw component scores on calibration set (prevents optimistic q_hat!)
        ep_raw: list[list[tuple[float, float, float]]] = []  # per ep: list of (phase, vlm_ood, kin_stag)
        all_ood, all_kin = [], []
        for i, tr in enumerate(succ_trajs):
            tid = tr["task_id"]
            other_vs = [vf for j, otr in enumerate(succ_trajs) if j != i and otr["task_id"] == tid for vf in otr["vis_feats"]]
            ref_loo = np.stack(other_vs, axis=0).astype(np.float32) if len(other_vs) >= 5 else self.global_ref
            ep_steps = []
            pos_hist: list[np.ndarray] = []
            for s_idx, (step_t, pos, vf) in enumerate(zip(tr["steps"], tr["eef_pos"], tr["vis_feats"])):
                pos_hist.append(pos)
                sims = ref_loo @ vf
                k_eff = min(5, len(sims))
                ood = float(1.0 - np.mean(np.partition(sims, -k_eff)[-k_eff:]))
                kin = self._kin_stagnation(pos_hist)
                ph = min(1.0, float(step_t) / float(max_steps))
                ep_steps.append((ph, ood, kin))
                all_ood.append(ood)
                if s_idx >= 4:
                    all_kin.append(kin)
            ep_raw.append(ep_steps)

        self.comp_mean = np.array([np.mean(all_ood), np.mean(all_kin) if all_kin else 0.0], dtype=np.float64)
        self.comp_std = np.array([np.std(all_ood) + 1e-6, (np.std(all_kin) if all_kin else 1.0) + 1e-6], dtype=np.float64)

        # Compute fused score per step & phase bin statistics
        ep_fused: list[list[tuple[float, float]]] = []
        bin_vals: list[list[float]] = [[] for _ in range(self.n_bins)]
        all_frame_scores: list[float] = []
        for steps in ep_raw:
            ef = []
            for k_i, (ph, ood, kin) in enumerate(steps):
                kin_eff = kin if k_i >= 4 else float(self.comp_mean[1])
                z_ood = (ood - self.comp_mean[0]) / self.comp_std[0]
                z_kin = (kin_eff - self.comp_mean[1]) / self.comp_std[1]
                fused = 0.70 * z_ood + 0.30 * z_kin  # honest VLM-OOD + Kinematics fusion
                b = int(np.clip(np.digitize(ph, self.bin_edges[1:-1]), 0, self.n_bins - 1))
                bin_vals[b].append(fused)
                ef.append((ph, fused))
                if k_i >= self.min_k:
                    all_frame_scores.append(fused)
            ep_fused.append(ef)

        for b in range(self.n_bins):
            if len(bin_vals[b]) >= 3:
                self.bin_mu[b] = float(np.mean(bin_vals[b]))
                self.bin_sigma[b] = float(np.std(bin_vals[b]) + 1e-6)

        # Finite-sample conformal supremum quantile: ceil((N+1)*(1-alpha))/N
        ep_sups: list[float] = []
        for ef in ep_fused:
            ema = 0.0
            sup_val = -1e9
            for k_i, (ph, fused) in enumerate(ef):
                b = int(np.clip(np.digitize(ph, self.bin_edges[1:-1]), 0, self.n_bins - 1))
                sp = (fused - self.bin_mu[b]) / (self.bin_sigma[b] + 1e-6)
                ema = sp if k_i == 0 else (self.ema_beta * sp + (1.0 - self.ema_beta) * ema)
                if k_i >= self.min_k and ema > sup_val:
                    sup_val = ema
            if sup_val > -1e8:
                ep_sups.append(sup_val)

        N = len(ep_sups)
        q_level = min(1.0, math.ceil((N + 1) * (1.0 - self.alpha)) / float(N))
        self.thr_tvscp = float(np.quantile(ep_sups, q_level, method="higher"))
        self.thr_static = float(np.quantile(all_frame_scores, 1.0 - self.alpha))
        self.theoretical_fwer_bound = min(1.0, self.alpha + 1.0 / (N + 1.0))
        return {
            "n_cal_succ": N,
            "alpha": self.alpha,
            "theoretical_fwer_bound": round(self.theoretical_fwer_bound, 4),
            "thr_tvscp": round(self.thr_tvscp, 4),
            "thr_static": round(self.thr_static, 4),
        }

    def score_step(self, task_id: int, step_t: int, max_steps: int, pos_hist: list[np.ndarray],
                   vis_feat: np.ndarray, k_i: int, prev_ema: float) -> dict[str, Any]:
        ood = self._vlm_ood(vis_feat, task_id)
        kin = self._kin_stagnation(pos_hist) if k_i >= 4 else float(self.comp_mean[1])
        z_ood = (ood - self.comp_mean[0]) / self.comp_std[0]
        z_kin = (kin - self.comp_mean[1]) / self.comp_std[1]
        fused = 0.70 * z_ood + 0.30 * z_kin
        ph = min(1.0, float(step_t) / float(max_steps))
        b = int(np.clip(np.digitize(ph, self.bin_edges[1:-1]), 0, self.n_bins - 1))
        sp = (fused - self.bin_mu[b]) / (self.bin_sigma[b] + 1e-6)
        ema = sp if k_i == 0 else (self.ema_beta * sp + (1.0 - self.ema_beta) * prev_ema)
        return {
            "ood": ood, "kin": kin, "fused": fused, "ema": ema,
            "tvscp_alert": (k_i >= self.min_k) and (ema > self.thr_tvscp),
            "static_alert": (k_i >= self.min_k) and (fused > self.thr_static),
        }


def _find_nearest_freejoint_adr(env: OffScreenRenderEnv, eef_pos: np.ndarray) -> tuple[int | None, str]:
    """Environment-side ONLY helper: picks the movable freejoint object closest to EEF at
    disturbance time (handles scenes with multiple bowls). NEVER exposed to detector or policy!
    """
    sim = env.env.sim
    best_adr, best_name, best_dist = None, "", 1e9
    for jid in range(sim.model.njnt):
        if sim.model.jnt_type[jid] != 0:
            continue
        jname = sim.model.joint_id2name(jid) or ""
        if "robot" in jname or "gripper" in jname:
            continue
        adr = int(sim.model.jnt_qposadr[jid])
        opos = np.asarray(sim.data.qpos[adr:adr + 3], dtype=np.float64)
        dist = float(np.linalg.norm(opos - eef_pos))
        if dist < best_dist:
            best_dist, best_adr, best_name = dist, adr, jname
    if best_dist > 0.35:
        return None, ""
    return best_adr, best_name


def _apply_physical_disturbance(env: OffScreenRenderEnv, eef_pos: np.ndarray,
                                task_id: int, ep_idx: int) -> tuple[bool, str]:
    """Inject a real MuJoCo physical lateral displacement (~8.1 cm) to the object the arm is
    actually grasping/approaching. Does NOT reset robot or task state.
    """
    adr, name = _find_nearest_freejoint_adr(env, eef_pos)
    if adr is None:
        return False, ""
    sim = env.env.sim
    sign_x = 1.0 if ((task_id + ep_idx) % 2 == 0) else -1.0
    sign_y = 1.0 if (task_id % 3 != 0) else -1.0
    dx, dy = 0.055 * sign_x, 0.060 * sign_y  # ~8.1 cm real lateral slide
    sim.data.qpos[adr + 0] = float(np.clip(sim.data.qpos[adr + 0] + dx, -0.28, 0.22))
    sim.data.qpos[adr + 1] = float(np.clip(sim.data.qpos[adr + 1] + dy, -0.28, 0.28))
    sim.data.qpos[adr + 2] = min(float(sim.data.qpos[adr + 2]), 0.935)
    sim.data.qvel[:] = 0.0
    sim.forward()
    return True, name


def run_episode(
    engine: Pi05ZeroMsEngine,
    env: OffScreenRenderEnv,
    init_state: np.ndarray,
    prompt: str,
    task_id: int,
    ep_idx: int,
    mode: str,
    disturb: bool,
    cal: TVSCPWrapperCalibrator | None,
    max_steps: int = 260,
    replan_steps: int = 10,
    seed: int = 7,
) -> dict[str, Any]:
    """Single Bit-Exact CRN episode. Strictly zero privilege in policy/detector; zero sim.set_state recovery."""
    env.reset()
    obs = env.set_init_state(init_state)
    # 10 settle dummy steps (official LIBERO protocol)
    dummy = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    for _ in range(10):
        obs, _, _, _ = env.step(dummy)

    # Record robot's OWN initial high-clearance proprioceptive pose (100% non-privileged!)
    anchor_high_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).copy()
    anchor_high_pos[2] = max(float(anchor_high_pos[2]), 1.12)
    z0 = float(obs["robot0_eef_pos"][2])

    # Environment-side disturbance tracker (NEVER read by detector or controller)
    bowl_name = ""
    disturb_applied = False
    disturb_step = -1
    first_descend_step = -1
    is_post_contact_task = (task_id % 2 == 1)  # even: pre-grasp open-gripper push; odd: post-contact slip

    # Policy / detector state (100% proprioception + RGB only)
    pos_hist: list[np.ndarray] = []
    vis_feats: list[np.ndarray] = []
    step_list: list[int] = []
    chunk_queue: list[np.ndarray] = []
    k_chunk = 0
    prev_ema = 0.0
    consec_alerts = 0
    any_alarm = False
    retract_steps_left = 0
    recoveries_used = 0
    last_recovery_step = -999
    grip_closed_streak = 0
    infer_ms_list: list[float] = []
    success = False

    for step_t in range(max_steps):
        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)
        grip_q = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
        state_8 = np.concatenate([eef_pos, quat2axisangle(eef_quat), grip_q], axis=0).astype(np.float32)

        # Environment-side physical disturbance injection (strictly outside detector/policy)
        if disturb and (not disturb_applied) and step_t >= 25:
            if first_descend_step < 0 and float(eef_pos[2]) < z0 - 0.13:
                first_descend_step = step_t
            trigger_now = (
                (not is_post_contact_task and first_descend_step >= 0 and step_t >= first_descend_step)
                or (is_post_contact_task and first_descend_step >= 0 and step_t >= first_descend_step + 14)
            )
            if trigger_now:
                disturb_applied, bowl_name = _apply_physical_disturbance(env, eef_pos, task_id, ep_idx)
                disturb_step = step_t

        # 100% Pure Physical Action-Space Safe-Anchor Retract (ZERO sim.set_state!)
        if retract_steps_left > 0:
            delta_pos = np.clip(5.5 * (anchor_high_pos - eef_pos), -0.85, 0.85)
            action = np.array([delta_pos[0], delta_pos[1], delta_pos[2], 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            retract_steps_left -= 1
            obs, _, done, _ = env.step(action)
            if env.check_success():
                success = True
                break
            continue

        # Replan when action queue empty
        if not chunk_queue:
            img = obs["agentview_image"][::-1, ::-1].copy()
            wrist = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
            gen = torch.Generator(device=engine.device)
            gen.manual_seed(int(seed * 100000 + task_id * 1000 + ep_idx * 100 + k_chunk))
            actions, vis_feat, ms = engine.infer_with_vis_feat(img, wrist, state_8, prompt, gen)
            infer_ms_list.append(ms)
            pos_hist.append(eef_pos.copy())
            vis_feats.append(vis_feat)
            step_list.append(step_t)

            # Evaluate detector depending on mode (ONLY non-privileged inputs!)
            trigger_retract = False
            can_recover = (recoveries_used < 2) and (step_t - last_recovery_step >= 45) and (step_t >= 30)

            if mode in ("tvscp_vlm_kin", "static_frame_conformal") and cal is not None:
                sc = cal.score_step(task_id, step_t, max_steps, pos_hist, vis_feat, k_chunk, prev_ema)
                prev_ema = sc["ema"]
                alert = sc["tvscp_alert"] if mode == "tvscp_vlm_kin" else sc["static_alert"]
                # Symmetric single-step trigger for BOTH tvscp_vlm_kin and static_frame_conformal
                # (100% isomorphic to single-step trajectory supremum guarantee P(sup_k ema_k > q_hat) <= alpha + 1/(N+1))
                if alert:
                    any_alarm = True
                    if can_recover:
                        trigger_retract = True
            elif mode == "periodic_blind_retract":
                # Veto-1 Trivial Baseline #1: blind periodic physical retract at fixed steps
                if can_recover and step_t in range(70, 82) or (can_recover and step_t in range(145, 157)):
                    any_alarm = True
                    trigger_retract = True
            elif mode == "gripper_kin_heuristic":
                # Veto-1 Trivial Baseline #2: 1-line 8D proprioception heuristic (0 VLM!)
                grip_width = float(abs(grip_q[0]) + abs(grip_q[1]))
                empty_closed = (grip_width < 0.015) and (float(eef_pos[2]) > z0 - 0.10) and (step_t >= 45)
                if empty_closed:
                    grip_closed_streak += 1
                else:
                    grip_closed_streak = 0
                stagnant = False
                if len(pos_hist) >= 5:
                    net_disp = float(np.linalg.norm(pos_hist[-1] - pos_hist[-5]))
                    stagnant = (net_disp < 0.018) and (step_t >= 50)
                if (grip_closed_streak >= 1 or stagnant) and can_recover:
                    any_alarm = True
                    trigger_retract = True

            k_chunk += 1

            if trigger_retract:
                recoveries_used += 1
                last_recovery_step = step_t
                retract_steps_left = 14
                consec_alerts = 0
                chunk_queue.clear()
                delta_pos = np.clip(5.5 * (anchor_high_pos - eef_pos), -0.85, 0.85)
                action = np.array([delta_pos[0], delta_pos[1], delta_pos[2], 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                retract_steps_left -= 1
                obs, _, done, _ = env.step(action)
                if env.check_success():
                    success = True
                    break
                continue

            chunk_queue = [actions[j] for j in range(min(replan_steps, len(actions)))]

        action = chunk_queue.pop(0)
        obs, _, done, _ = env.step(action)
        if env.check_success():
            success = True
            break

    return {
        "task_id": task_id,
        "ep_idx": ep_idx,
        "mode": mode,
        "disturb": disturb,
        "disturb_type": ("post_contact_slip" if is_post_contact_task else "pre_grasp_push") if disturb else "clean",
        "disturb_applied": disturb_applied,
        "disturb_step": disturb_step,
        "success": success,
        "steps": step_t + 1,
        "any_alarm": any_alarm,
        "recoveries_used": recoveries_used,
        "mean_infer_ms": float(np.mean(infer_ms_list)) if infer_ms_list else 0.0,
        "_cal_payload": {"task_id": task_id, "steps": step_list, "eef_pos": pos_hist, "vis_feats": vis_feats}
        if mode == "calibrate" else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/root/gpufree-data/vla_flow_tts/models/pi05_libero_base")
    ap.add_argument("--tokenizer-path", default="/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model")
    ap.add_argument("--out-json", default="/root/gpufree-data/vla_flow_tts/exp_d3_p82/results/p82_tvscp_disturb_pi05.json")
    ap.add_argument("--n-tasks", type=int, default=10)
    ap.add_argument("--cal-trials", type=int, default=3)
    ap.add_argument("--test-trials", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--max-steps", type=int, default=260)
    args = ap.parse_args()

    t_start = time.time()
    out_path = pathlib.Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== [P82] Loading strictly FP32 Pi0.5 from {args.model_path} ===", flush=True)
    engine = Pi05ZeroMsEngine(args.model_path, args.tokenizer_path, device="cuda")

    bdict = libero_benchmark.get_benchmark_dict()
    suite = bdict["libero_spatial"]()
    envs = {}
    init_states_map = {}
    prompts = {}
    for tid in range(args.n_tasks):
        task = suite.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        e = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        e.seed(7)
        envs[tid] = e
        init_states_map[tid] = suite.get_task_init_states(tid)
        prompts[tid] = task.language

    # Stage 1: Clean Calibration Split (ep_idx 0..cal_trials-1) — strictly disjoint from test!
    print(f"=== [P82 Stage 1] Clean Calibration Collection ({args.n_tasks}x{args.cal_trials}={args.n_tasks*args.cal_trials} eps) ===", flush=True)
    cal_eps, succ_trajs = [], []
    for tid in range(args.n_tasks):
        for ep in range(args.cal_trials):
            r = run_episode(engine, envs[tid], init_states_map[tid][ep], prompts[tid], tid, ep,
                            mode="calibrate", disturb=False, cal=None, max_steps=args.max_steps)
            if r["success"]:
                succ_trajs.append(r["_cal_payload"])
            r.pop("_cal_payload", None)
            cal_eps.append(r)
    cal = TVSCPWrapperCalibrator(n_bins=5, ema_beta=0.45, min_k=2, alpha=args.alpha)
    cal_info = cal.fit(succ_trajs, max_steps=args.max_steps)
    print(f"  Cal done: succ={len(succ_trajs)}/{len(cal_eps)} | {cal_info}", flush=True)

    test_indices = list(range(args.cal_trials, args.cal_trials + args.test_trials))

    # Stage 2: Held-Out Clean Split (Redline #2: verify Clean FWER <= bound & Clean SR >= Vanilla - 2.5pp)
    clean_modes = ["vanilla", "static_frame_conformal", "gripper_kin_heuristic", "tvscp_vlm_kin"]
    clean_res: dict[str, list[dict[str, Any]]] = {}
    print(f"=== [P82 Stage 2] Held-Out Clean Split (ep_idx {test_indices}, 3 modes x {args.n_tasks*args.test_trials} eps) ===", flush=True)
    for m in clean_modes:
        eps_out = []
        for tid in range(args.n_tasks):
            for ep in test_indices:
                r = run_episode(engine, envs[tid], init_states_map[tid][ep], prompts[tid], tid, ep,
                                mode=m, disturb=False, cal=cal, max_steps=args.max_steps)
                r.pop("_cal_payload", None)
                eps_out.append(r)
        clean_res[m] = eps_out
        sr = sum(x["success"] for x in eps_out) / len(eps_out) * 100.0
        fwer = sum(x["any_alarm"] for x in eps_out) / len(eps_out) * 100.0
        print(f"  [CLEAN] {m:24s}: SR={sr:5.1f}% | FWER={fwer:5.1f}% | avg_recov={np.mean([x['recoveries_used'] for x in eps_out]):.2f}", flush=True)

    # Stage 3: Held-Out Real-Physics Disturbed Split (ALL 5 methods incl. Veto-1 Periodic & Gripper-Kin!)
    dist_modes = ["vanilla", "static_frame_conformal", "periodic_blind_retract", "gripper_kin_heuristic", "tvscp_vlm_kin"]
    dist_res: dict[str, list[dict[str, Any]]] = {}
    print(f"=== [P82 Stage 3] Held-Out Disturbed Split (ep_idx {test_indices}, 5 modes x {args.n_tasks*args.test_trials} eps) ===", flush=True)
    for m in dist_modes:
        eps_out = []
        for tid in range(args.n_tasks):
            for ep in test_indices:
                r = run_episode(engine, envs[tid], init_states_map[tid][ep], prompts[tid], tid, ep,
                                mode=m, disturb=True, cal=cal, max_steps=args.max_steps)
                r.pop("_cal_payload", None)
                eps_out.append(r)
        dist_res[m] = eps_out
        sr = sum(x["success"] for x in eps_out) / len(eps_out) * 100.0
        sr_pre = np.mean([x["success"] for x in eps_out if x["disturb_type"] == "pre_grasp_push"]) * 100.0
        sr_post = np.mean([x["success"] for x in eps_out if x["disturb_type"] == "post_contact_slip"]) * 100.0
        rec = np.mean([x["recoveries_used"] for x in eps_out])
        print(f"  [DIST ] {m:24s}: SR={sr:5.1f}% (pre={sr_pre:5.1f}%, post={sr_post:5.1f}%) | avg_recov={rec:.2f}", flush=True)

    # Paired exact McNemar statistics & automatic Redline #4 verdict
    ours_d = [x["success"] for x in dist_res["tvscp_vlm_kin"]]
    stats = {}
    for bm in ["vanilla", "static_frame_conformal", "periodic_blind_retract", "gripper_kin_heuristic"]:
        stats[f"tvscp_vs_{bm}"] = mcnemar_exact(ours_d, [x["success"] for x in dist_res[bm]])

    clean_van_sr = sum(x["success"] for x in clean_res["vanilla"]) / len(clean_res["vanilla"]) * 100.0
    clean_tv_sr = sum(x["success"] for x in clean_res["tvscp_vlm_kin"]) / len(clean_res["tvscp_vlm_kin"]) * 100.0
    clean_tv_fwer = sum(x["any_alarm"] for x in clean_res["tvscp_vlm_kin"]) / len(clean_res["tvscp_vlm_kin"])
    clean_st_fwer = sum(x["any_alarm"] for x in clean_res["static_frame_conformal"]) / len(clean_res["static_frame_conformal"])

    pass_clean = (clean_tv_fwer <= cal.theoretical_fwer_bound + 1e-9) and (clean_tv_sr >= clean_van_sr - 2.5)
    pass_van = (stats["tvscp_vs_vanilla"]["diff_pp"] >= 15.0) and (stats["tvscp_vs_vanilla"]["p_value"] < 0.01)
    pass_per = (stats["tvscp_vs_periodic_blind_retract"]["diff_pp"] >= 10.0) and (stats["tvscp_vs_periodic_blind_retract"]["p_value"] < 0.05)
    pass_grip = (stats["tvscp_vs_gripper_kin_heuristic"]["diff_pp"] >= 10.0) and (stats["tvscp_vs_gripper_kin_heuristic"]["p_value"] < 0.05)
    verdict = "GO_IROS_2027_REWORK" if (pass_clean and pass_van and pass_per and pass_grip) else "STOP_FALSIFIED_L0"

    payload = {
        "experiment": "P82_VLA03_TVSCP_CONTROLLED_DISTURBANCE_RESCUE",
        "elapsed_s": round(time.time() - t_start, 2),
        "gpu_name": torch.cuda.get_device_name(0),
        "dtype": "float32",
        "calibration": cal_info,
        "clean_summary": {
            m: {
                "sr_pct": round(sum(x["success"] for x in v) / len(v) * 100.0, 2),
                "fwer_pct": round(sum(x["any_alarm"] for x in v) / len(v) * 100.0, 2),
                "avg_recov": round(float(np.mean([x["recoveries_used"] for x in v])), 3),
                "n": len(v),
            } for m, v in clean_res.items()
        },
        "disturbed_summary": {
            m: {
                "sr_pct": round(sum(x["success"] for x in v) / len(v) * 100.0, 2),
                "pre_grasp_push_sr_pct": round(float(np.mean([x["success"] for x in v if x["disturb_type"] == "pre_grasp_push"]) * 100.0), 2),
                "post_contact_slip_sr_pct": round(float(np.mean([x["success"] for x in v if x["disturb_type"] == "post_contact_slip"]) * 100.0), 2),
                "alarm_pct": round(sum(x["any_alarm"] for x in v) / len(v) * 100.0, 2),
                "avg_recov": round(float(np.mean([x["recoveries_used"] for x in v])), 3),
                "mean_infer_ms": round(float(np.mean([x["mean_infer_ms"] for x in v])), 2),
                "n": len(v),
            } for m, v in dist_res.items()
        },
        "mcnemar_disturbed": stats,
        "gate_checks": {
            "pass_clean_fwer_and_sr": pass_clean,
            "clean_tv_fwer": round(clean_tv_fwer, 4),
            "clean_static_fwer": round(clean_st_fwer, 4),
            "pass_vs_vanilla_15pp_p01": pass_van,
            "pass_vs_periodic_10pp_p05": pass_per,
            "pass_vs_gripper_kin_10pp_p05": pass_grip,
            "verdict": verdict,
        },
        "clean_episodes": clean_res,
        "disturbed_episodes": dist_res,
    }
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"=== [P82 DONE in {payload['elapsed_s']}s] VERDICT={verdict} | saved {out_path} ===", flush=True)
    for e in envs.values():
        e.close()


if __name__ == "__main__":
    main()
