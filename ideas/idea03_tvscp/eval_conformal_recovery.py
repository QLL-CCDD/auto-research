"""Online Closed-Loop Evaluation of Conformal-Recovery on LIBERO Suites.

Evaluates Paired Common Random Numbers (CRN) across:
  - vanilla              : standard SmolVLA (0 overhead)
  - always_bon           : Always-on KV-reuse Consensus Best-of-N (high compute baseline)
  - static_recovery      : Naive Frame-Conformal / Static threshold + Recovery (demonstrates false-trigger harm)
  - conformal_early_stop : TV-SCP early stopping only (saves steps, cannot recover failures)
  - conformal_bon        : TV-SCP triggered Consensus BoN only (ablation R1)
  - conformal_retract    : TV-SCP triggered Grasp-Aware Safe-Anchor Retract only (ablation R2)
  - conformal_recovery   : Full TV-SCP tiered zero-shot recovery (Level-1 Consensus BoN + Level-2 Safe-Anchor Retract + optional fail-safe abort)

Strictly uses calibration artifacts fit ONLY on calibration episodes (e.g. ep_idx < 5) and evaluates
on held-out episodes (e.g. ep_idx in [5, 14]), with exact bit-aligned episode RNG streams before first trigger.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import os
import pathlib
import sys
import time
from typing import Any, Literal

import numpy as np
import torch
import tyro

_VLA_CF_ROOT = pathlib.Path("/root/autodl-tmp/vla_shared/VLA-CF")
if str(_VLA_CF_ROOT) not in sys.path:
    sys.path.insert(0, str(_VLA_CF_ROOT))

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

from smolvla_probe import SmolVLAProbeEngine, quat2axisangle  # noqa: E402

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
MAX_STEPS_MAP = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


ModeType = Literal[
    "vanilla",
    "always_bon",
    "static_recovery",
    "conformal_early_stop",
    "conformal_bon",
    "conformal_retract",
    "conformal_recovery",
    "conformal_curv_bon",
    "conformal_twotier",
]


@dataclasses.dataclass
class Args:
    suite: str = "libero_10"
    mode: ModeType = "conformal_twotier"
    cal_json: str = ""
    alpha: float = 0.05
    prev_gamma: float = 0.30  # Preventive step-level curvature BoN gate quantile (top 30% ambiguous steps)
    retract_confirm_steps: int = 2  # Require sustained alert or explicit stagnation before physical retract in twotier
    start_ep_idx: int = 4
    num_trials: int = 4  # evaluates ep_idx in [start_ep_idx, start_ep_idx + num_trials)
    starting_task_id: int = 0
    max_tasks: int = 10
    replan_steps: int = 10
    env_resolution: int = 256
    num_steps_wait: int = 10
    seed: int = 7
    n_probe: int = 5
    bon_n: int = 8
    bon_selection: str = "medoid"
    bon_noise_scale: float = 1.0
    retract_steps: int = 10
    retract_z_lift: float = 0.08
    retract_gain: float = 6.5
    retract_action_clip: float = 0.50
    cooldown_chunks: int = 3
    max_recoveries: int = 3
    abort_after_max_recoveries: bool = False
    model_path: str = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    out_dir: str = "/root/autodl-tmp/vla_shared/exp_d3_conformal/results"
    tag: str = ""


class OnlineTVSCPDetector:
    """Streaming Time-Varying Sequential Conformal Detector loaded from held-out calibration artifact."""

    def __init__(self, cal_json_path: str, alpha: float = 0.10, use_frame_static: bool = False) -> None:
        with open(cal_json_path) as f:
            blob = json.load(f)
        self.meta = blob
        m = blob["model"]
        self.component_keys: list[str] = m["component_keys"]
        self.component_weights: list[float] = m["component_weights"]
        self.comp_mean: list[float] = m["comp_mean"]
        self.comp_std: list[float] = m["comp_std"]
        self.n_bins: int = int(m["n_bins"])
        self.bin_edges: list[float] = m["bin_edges"]
        self.bin_mu: list[float] = m["bin_mu"]
        self.bin_sigma: list[float] = m["bin_sigma"]
        self.ema_beta: float = float(m["ema_beta"])
        self.min_k: int = int(m["min_k"])
        self.use_frame_static = use_frame_static

        akey = f"{alpha:.2f}"
        if use_frame_static:
            self.threshold = float(m["frame_conformal_quantiles"][akey])
        else:
            self.threshold = float(m["tv_scp_quantiles"][akey])

        ref_npz = np.load(blob["ref_npz"])
        self.global_ref = ref_npz["global_ref"].astype(np.float32)
        self.task_refs: dict[int, np.ndarray] = {}
        for k in ref_npz.files:
            if k.startswith("task_") and k.endswith("_ref"):
                tid = int(k.split("_")[1])
                self.task_refs[tid] = ref_npz[k].astype(np.float32)

        self.prev_gate = blob.get("preventive_gate", None)
        self.reset()

    def reset(self) -> None:
        self.seq_stat = 0.0
        self.k = 0
        self.consec_alerts = 0
        self.pos_hist: list[np.ndarray] = []
        self.vis_hist: list[np.ndarray] = []

    def check_preventive_gate(self, signals: dict[str, float], gamma: float = 0.30) -> tuple[bool, float]:
        """0ms step-level conformal curvature+inter-chunk ambiguity gate for Preventive Consensus BoN."""
        if not self.prev_gate:
            return False, 0.0
        pg = self.prev_gate
        curv = float(signals.get("curv_pos_l2", 0.0))
        chunk = float(signals.get("chunk_pos_l2", 0.0))
        amb = (curv - pg["curv_med"]) / (pg["curv_std"] + 1e-6) + 0.5 * (chunk - pg["chunk_med"]) / (pg["chunk_std"] + 1e-6)
        gkey = f"{gamma:.2f}"
        thr = float(pg["quantiles"].get(gkey, list(pg["quantiles"].values())[0]))
        return (amb > thr), float(amb)

    def _vlm_ood(self, vis_feat: np.ndarray, task_id: int, k_nn: int = 5) -> float:
        q = vis_feat.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)
        ref = self.task_refs.get(task_id, self.global_ref)
        sims = ref @ q  # (N_ref,)
        k_eff = min(k_nn, len(sims))
        top_k = np.partition(sims, -k_eff)[-k_eff:]
        return float(1.0 - np.mean(top_k))

    def _stagnation(self) -> float:
        n = len(self.pos_hist)
        w = 5
        if n < w + 1:
            # Neutral during initial warm-up
            return self.comp_mean[self.component_keys.index("stagnation")] if "stagnation" in self.component_keys else 0.0
        pts = np.stack(self.pos_hist[-(w + 1) :], axis=0)
        path_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=-1)))
        net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
        tort = path_len / (net_disp + 1e-3)
        v_now, v_old = self.vis_hist[-1], self.vis_hist[-(w + 1)]
        cos_sim = float(np.dot(v_now, v_old) / (np.linalg.norm(v_now) * np.linalg.norm(v_old) + 1e-8))
        vis_d5 = 1.0 - cos_sim
        return float(-np.log(net_disp + 0.005) + 0.5 * np.log(np.clip(tort, 1.0, 50.0)) - 0.5 * np.log(vis_d5 + 0.001))

    def update(
        self,
        task_id: int,
        phase: float,
        eef_pos: np.ndarray,
        vis_feat: np.ndarray,
        signals: dict[str, float],
    ) -> dict[str, Any]:
        self.pos_hist.append(eef_pos.copy())
        self.vis_hist.append(vis_feat.copy())

        sig_vals = {
            "vel1_pos": float(signals.get("vel1_pos_std", 0.0)),
            "vel1_all": float(signals.get("vel1_all_std", 0.0)),
            "curv_pos": float(signals.get("curv_pos_l2", 0.0)),
            "curv_all": float(signals.get("curv_all_l2", 0.0)),
            "chunk_pos": float(signals.get("chunk_pos_l2", 0.0)),
            "chunk_all": float(signals.get("chunk_all_l2", 0.0)),
            "vlm_ood": self._vlm_ood(vis_feat, task_id),
            "stagnation": self._stagnation(),
        }

        fused = 0.0
        for key, w, mu, sd in zip(self.component_keys, self.component_weights, self.comp_mean, self.comp_std):
            fused += w * ((sig_vals[key] - mu) / (sd + 1e-6))

        bin_idx = int(np.clip(np.digitize(phase, self.bin_edges[1:-1]), 0, self.n_bins - 1))
        std_phase = (fused - self.bin_mu[bin_idx]) / (self.bin_sigma[bin_idx] + 1e-6)

        if self.k == 0:
            self.seq_stat = std_phase
        else:
            self.seq_stat = self.ema_beta * std_phase + (1.0 - self.ema_beta) * self.seq_stat

        score = fused if self.use_frame_static else self.seq_stat
        triggered = (self.k >= self.min_k) and (score > self.threshold)
        self.consec_alerts = (self.consec_alerts + 1) if triggered else 0
        stagnant_flag = False
        if "stagnation" in self.component_keys:
            si = self.component_keys.index("stagnation")
            stag_z = (sig_vals["stagnation"] - self.comp_mean[si]) / (self.comp_std[si] + 1e-6)
            stagnant_flag = stag_z > 1.2

        self.k += 1
        return {
            "score": float(score),
            "threshold": float(self.threshold),
            "triggered": bool(triggered),
            "consec_alerts": int(self.consec_alerts),
            "stagnant": bool(stagnant_flag),
            "fused": float(fused),
            "std_phase": float(std_phase),
            "seq_stat": float(self.seq_stat),
            "vlm_ood": sig_vals["vlm_ood"],
            "stagnation": sig_vals["stagnation"],
        }


def _make_env(task, resolution: int, seed: int):
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(seed)
    return env, task.language


def _compute_retract_action(
    eef_pos: np.ndarray,
    grip_qpos: np.ndarray,
    anchor_pos: np.ndarray | None,
    step_in_retract: int,
    total_retract_steps: int,
    z_lift: float,
    gain: float,
    clip_val: float,
    lateral_jitter: np.ndarray,
    last_grip_cmd: float,
    recovery_idx: int,
) -> tuple[np.ndarray, bool]:
    """Grasp-aware safe-anchor retract delta action (7-DoF LIBERO OSC_POSE action).
    NOTE: Thin objects in LIBERO (e.g. ceramic bowl rim ~4mm) yield grip_width ~0.0037-0.007m while held!
    Therefore we preserve closed grasp whenever fingers are closed (<0.065m) & policy commands close,
    ONLY opening the gripper to unstick if already in a repeated recovery (>=2) at low/tabletop z (<0.98)
    or if fingers are fully closed empty (<0.0025m).
    """
    grip_width = float(abs(grip_qpos[0]) + abs(grip_qpos[1]))
    fingers_closed = grip_width < 0.065
    # Decide whether to preserve grasp or open to re-grasp:
    # High lift (>=0.97m) strictly preserves closed grasp; low tabletop stall (<0.965m) opens to clear collision/pinch
    force_open = (grip_width < 0.0025) or (eef_pos[2] < 0.965 and recovery_idx >= 1) or (recovery_idx >= 2 and eef_pos[2] < 1.00)
    is_holding = fingers_closed and (last_grip_cmd > 0.0) and (not force_open)

    if anchor_pos is None:
        target = eef_pos.copy()
        target[2] = min(eef_pos[2] + z_lift, 1.25)
    else:
        target = anchor_pos.copy()
        # Lift gently above current height first, then move toward anchor + small symmetry-breaking jitter
        target[2] = max(target[2], eef_pos[2] + z_lift * (1.0 if step_in_retract < total_retract_steps // 2 else 0.5))
        if not is_holding:
            target[:2] = target[:2] + lateral_jitter

    delta_pos = np.clip((target - eef_pos) * gain, -clip_val, clip_val)
    act = np.zeros(7, dtype=np.float32)
    act[0:3] = delta_pos
    act[3:6] = 0.0
    # Gripper command: +1 closes, -1 opens in LIBERO
    act[6] = 1.0 if is_holding else -1.0
    return act, is_holding


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.suite}_{args.mode}_a{int(args.alpha*100):02d}_ep{args.start_ep_idx}n{args.num_trials}"

    need_detector = args.mode not in ("vanilla", "always_bon")
    detector = None
    if need_detector:
        if not args.cal_json:
            raise ValueError("--cal-json is required for conformal/static modes")
        detector = OnlineTVSCPDetector(
            cal_json_path=args.cal_json,
            alpha=args.alpha,
            use_frame_static=(args.mode == "static_recovery"),
        )
        logging.info(
            f"Loaded detector ({args.mode}, alpha={args.alpha:.2f}, thr={detector.threshold:.3f}) from {args.cal_json}"
        )

    engine = SmolVLAProbeEngine(model_path=args.model_path, device="cuda")
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.suite]()
    max_steps = MAX_STEPS_MAP[args.suite]
    num_tasks = min(task_suite.n_tasks, args.starting_task_id + args.max_tasks)

    t_start_all = time.monotonic()
    episodes_out: list[dict[str, Any]] = []
    per_task_out: list[dict[str, Any]] = []
    total_eps = 0
    total_succ = 0
    total_triggered_eps = 0
    total_recoveries = 0
    total_early_aborts = 0
    all_infer_ms: list[float] = []
    all_env_steps: list[int] = []

    for task_id in range(args.starting_task_id, num_tasks):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = _make_env(task, args.env_resolution, args.seed)
        end_ep = min(len(initial_states), args.start_ep_idx + args.num_trials)
        task_succ = 0
        task_eps = 0

        for ep_idx in range(args.start_ep_idx, end_ep):
            # Exact same per-(task_id, ep_idx) seed scheme as collect_trajectories.py for Paired CRN!
            ep_seed = args.seed * 10000 + task_id * 100 + ep_idx
            ep_rng = torch.Generator(device=engine.device)
            ep_rng.manual_seed(ep_seed)
            probe_rng = torch.Generator(device=engine.device)
            probe_rng.manual_seed(ep_seed + 777777)
            rec_rng = torch.Generator(device=engine.device)
            rec_rng.manual_seed(ep_seed + 999999)
            np_rec_rng = np.random.default_rng(ep_seed + 555555)

            if detector is not None:
                detector.reset()

            # Strictly seed env per episode BEFORE reset so Paired CRN has 0/N untriggered diffs regardless of start_ep_idx!
            env.seed(ep_seed)
            env.reset()
            obs = env.set_init_state(initial_states[ep_idx])
            action_plan: collections.deque = collections.deque()
            prev_chunk: np.ndarray | None = None

            safe_anchor_hist: collections.deque = collections.deque(maxlen=4)
            cooldown_left = 0
            n_recoveries = 0
            n_bon_calls = 0
            n_retract_calls = 0
            first_trigger_t: int | None = None
            early_aborted = False
            ep_infer_ms: list[float] = []

            t = 0
            done = False
            while t < max_steps + args.num_steps_wait:
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                if not action_plan:
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                    eef_aa = quat2axisangle(obs["robot0_eef_quat"])
                    grip_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                    state_8 = np.concatenate([eef_pos, eef_aa, grip_qpos], axis=0).astype(np.float32)
                    t_eff = t - args.num_steps_wait
                    phase = float(t_eff) / float(max_steps)

                    need_vel1 = bool(detector is not None and any(k.startswith("vel1") for k in detector.component_keys))
                    need_kv = args.mode in (
                        "always_bon",
                        "static_recovery",
                        "conformal_bon",
                        "conformal_recovery",
                        "conformal_curv_bon",
                        "conformal_twotier",
                    )

                    res = engine.infer_with_signals(
                        img_hwc=img,
                        wrist_hwc=wrist,
                        state_8=state_8,
                        prompt=str(task_description),
                        episode_rng=ep_rng,
                        probe_rng=probe_rng,
                        prev_chunk=prev_chunk,
                        replan_steps=args.replan_steps,
                        n_probe=args.n_probe if need_vel1 else 0,
                        compute_vel1_probe=need_vel1,
                        compute_ode_probe=False,
                        keep_kv=need_kv,
                    )
                    step_ms = res.timings_ms["total_ms"]
                    chosen_chunk = res.actions

                    if args.mode == "always_bon":
                        chosen_chunk, bon_ms, _ = engine.sample_recovery_bon(
                            kv_cache=res.kv_cache,
                            prefix_pad_masks=res.prefix_pad_masks,
                            main_actions_np=res.actions,
                            recovery_rng=rec_rng,
                            n_candidates=args.bon_n,
                            horizon=args.replan_steps,
                            selection=args.bon_selection,
                            prev_chunk=prev_chunk,
                            replan_steps=args.replan_steps,
                            noise_scale=args.bon_noise_scale,
                        )
                        step_ms += bon_ms
                        n_bon_calls += 1

                    elif detector is not None:
                        det = detector.update(
                            task_id=task_id,
                            phase=phase,
                            eef_pos=eef_pos,
                            vis_feat=res.vis_feat,
                            signals=res.signals,
                        )
                        # Maintain rolling buffer of low-risk anchor poses (~30 env steps back)
                        if (not det["triggered"]) and (not det["stagnant"]) and (
                            len(safe_anchor_hist) == 0 or det["score"] < 0.65 * det["threshold"]
                        ):
                            safe_anchor_hist.append(eef_pos.copy())

                        if cooldown_left > 0:
                            cooldown_left -= 1
                        elif args.mode == "conformal_curv_bon":
                            # Preventive Tier ONLY: 0ms Flow-Curvature + Inter-Chunk conformal risk gate -> KV-reuse Consensus BoN
                            prev_hit, _ = detector.check_preventive_gate(res.signals, gamma=args.prev_gamma)
                            if prev_hit:
                                if first_trigger_t is None:
                                    first_trigger_t = t_eff
                                chosen_chunk, bon_ms, _ = engine.sample_recovery_bon(
                                    kv_cache=res.kv_cache,
                                    prefix_pad_masks=res.prefix_pad_masks,
                                    main_actions_np=res.actions,
                                    recovery_rng=rec_rng,
                                    n_candidates=args.bon_n,
                                    horizon=args.replan_steps,
                                    selection=args.bon_selection,
                                    prev_chunk=prev_chunk,
                                    replan_steps=args.replan_steps,
                                    noise_scale=args.bon_noise_scale,
                                )
                                step_ms += bon_ms
                                n_bon_calls += 1
                        elif args.mode == "conformal_twotier":
                            # Two-Tier Unified Conformal-Recovery:
                            # Tier-2 Corrective (strict trajectory TV-SCP + sustained/stagnant guard) -> Safe-Anchor Retract + BoN re-entry
                            # Tier-1 Preventive (0ms step-level Flow-Curvature gate) -> non-intrusive KV-reuse Consensus BoN
                            need_corrective = (
                                det["triggered"]
                                and (det["stagnant"] or det["consec_alerts"] >= args.retract_confirm_steps)
                                and n_recoveries < args.max_recoveries
                            )
                            if need_corrective:
                                if first_trigger_t is None:
                                    first_trigger_t = t_eff
                                n_recoveries += 1
                                total_recoveries += 1
                                n_retract_calls += 1
                                cooldown_left = args.cooldown_chunks
                                jitter = np_rec_rng.uniform(-0.032, 0.032, size=2).astype(np.float32)
                                anchor_target = safe_anchor_hist[0] if len(safe_anchor_hist) > 0 else None
                                ep_infer_ms.append(step_ms)
                                all_infer_ms.append(step_ms)
                                for r_step in range(args.retract_steps):
                                    if t >= max_steps + args.num_steps_wait:
                                        break
                                    cur_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                                    cur_grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                                    r_act, _ = _compute_retract_action(
                                        eef_pos=cur_eef,
                                        grip_qpos=cur_grip,
                                        anchor_pos=anchor_target,
                                        step_in_retract=r_step,
                                        total_retract_steps=args.retract_steps,
                                        z_lift=args.retract_z_lift,
                                        gain=args.retract_gain,
                                        clip_val=args.retract_action_clip,
                                        lateral_jitter=jitter,
                                        last_grip_cmd=float(res.signals.get("act_grip_val", -1.0)),
                                        recovery_idx=n_recoveries,
                                    )
                                    obs, reward, done, info = env.step(r_act.tolist())
                                    t += 1
                                    if done or env.check_success():
                                        done = True
                                        break
                                prev_chunk = None
                                detector.seq_stat = min(detector.seq_stat, 0.5 * detector.threshold)
                                detector.consec_alerts = 0
                                if done:
                                    break
                                if t < max_steps + args.num_steps_wait:
                                    img2 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                    wrist2 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                    eef2 = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                                    aa2 = quat2axisangle(obs["robot0_eef_quat"])
                                    g2 = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                                    s2 = np.concatenate([eef2, aa2, g2], axis=0).astype(np.float32)
                                    res2 = engine.infer_with_signals(
                                        img_hwc=img2,
                                        wrist_hwc=wrist2,
                                        state_8=s2,
                                        prompt=str(task_description),
                                        episode_rng=rec_rng,
                                        probe_rng=probe_rng,
                                        prev_chunk=None,
                                        replan_steps=args.replan_steps,
                                        n_probe=0,
                                        compute_vel1_probe=False,
                                        compute_ode_probe=False,
                                        keep_kv=True,
                                    )
                                    chosen2, bon_ms2, _ = engine.sample_recovery_bon(
                                        kv_cache=res2.kv_cache,
                                        prefix_pad_masks=res2.prefix_pad_masks,
                                        main_actions_np=res2.actions,
                                        recovery_rng=rec_rng,
                                        n_candidates=args.bon_n,
                                        horizon=args.replan_steps,
                                        selection="medoid",
                                        replan_steps=args.replan_steps,
                                        noise_scale=args.bon_noise_scale,
                                    )
                                    n_bon_calls += 1
                                    ep_infer_ms.append(res2.timings_ms["total_ms"] + bon_ms2)
                                    all_infer_ms.append(res2.timings_ms["total_ms"] + bon_ms2)
                                    prev_chunk = chosen2.copy()
                                    action_plan.extend(chosen2[: args.replan_steps])
                                continue
                            else:
                                prev_hit, _ = detector.check_preventive_gate(res.signals, gamma=args.prev_gamma)
                                if prev_hit or det["triggered"]:
                                    if first_trigger_t is None and det["triggered"]:
                                        first_trigger_t = t_eff
                                    chosen_chunk, bon_ms, _ = engine.sample_recovery_bon(
                                        kv_cache=res.kv_cache,
                                        prefix_pad_masks=res.prefix_pad_masks,
                                        main_actions_np=res.actions,
                                        recovery_rng=rec_rng,
                                        n_candidates=args.bon_n,
                                        horizon=args.replan_steps,
                                        selection=args.bon_selection,
                                        prev_chunk=prev_chunk,
                                        replan_steps=args.replan_steps,
                                        noise_scale=args.bon_noise_scale,
                                    )
                                    step_ms += bon_ms
                                    n_bon_calls += 1
                        elif det["triggered"]:
                            if first_trigger_t is None:
                                first_trigger_t = t_eff

                            if args.mode == "conformal_early_stop":
                                early_aborted = True
                                ep_infer_ms.append(step_ms)
                                all_infer_ms.append(step_ms)
                                break

                            if n_recoveries >= args.max_recoveries:
                                if args.abort_after_max_recoveries:
                                    early_aborted = True
                                    ep_infer_ms.append(step_ms)
                                    all_infer_ms.append(step_ms)
                                    break
                            else:
                                n_recoveries += 1
                                total_recoveries += 1
                                cooldown_left = args.cooldown_chunks

                                # Decide recovery primitive by mode & severity
                                do_retract = False
                                do_bon = False
                                bon_sel = args.bon_selection
                                if args.mode == "conformal_bon":
                                    do_bon = True
                                elif args.mode == "conformal_retract":
                                    do_retract = True
                                elif args.mode in ("conformal_recovery", "static_recovery"):
                                    # Tiered: Level-1 Consensus BoN on first non-stagnant alert;
                                    # Level-2 Safe-Anchor Retract on stagnation or repeated alert!
                                    if det["stagnant"] or n_recoveries >= 2:
                                        do_retract = True
                                        do_bon = False  # BoN will run on re-entry chunk after retract
                                    else:
                                        do_bon = True
                                        bon_sel = "medoid"

                                if do_retract:
                                    n_retract_calls += 1
                                    # Small lateral symmetry-breaking offset (3 cm) when ungrasped
                                    jitter = np_rec_rng.uniform(-0.032, 0.032, size=2).astype(np.float32)
                                    anchor_target = safe_anchor_hist[0] if len(safe_anchor_hist) > 0 else None
                                    ep_infer_ms.append(step_ms)
                                    all_infer_ms.append(step_ms)
                                    for r_step in range(args.retract_steps):
                                        if t >= max_steps + args.num_steps_wait:
                                            break
                                        cur_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                                        cur_grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                                        r_act, _ = _compute_retract_action(
                                            eef_pos=cur_eef,
                                            grip_qpos=cur_grip,
                                            anchor_pos=anchor_target,
                                            step_in_retract=r_step,
                                            total_retract_steps=args.retract_steps,
                                            z_lift=args.retract_z_lift,
                                            gain=args.retract_gain,
                                            clip_val=args.retract_action_clip,
                                            lateral_jitter=jitter,
                                            last_grip_cmd=float(res.signals.get("act_grip_val", -1.0)),
                                            recovery_idx=n_recoveries,
                                        )
                                        obs, reward, done, info = env.step(r_act.tolist())
                                        t += 1
                                        if done or env.check_success():
                                            done = True
                                            break
                                    # Clear stale prev_chunk and reset EMA slightly so re-entry starts clean
                                    prev_chunk = None
                                    detector.seq_stat = min(detector.seq_stat, 0.5 * detector.threshold)
                                    if done:
                                        break
                                    # Immediately replan on next loop iteration (with BoN boost if conformal_recovery!)
                                    if args.mode in ("conformal_recovery", "static_recovery") and t < max_steps + args.num_steps_wait:
                                        img2 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                        wrist2 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                        eef2 = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                                        aa2 = quat2axisangle(obs["robot0_eef_quat"])
                                        g2 = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
                                        s2 = np.concatenate([eef2, aa2, g2], axis=0).astype(np.float32)
                                        res2 = engine.infer_with_signals(
                                            img_hwc=img2,
                                            wrist_hwc=wrist2,
                                            state_8=s2,
                                            prompt=str(task_description),
                                            episode_rng=rec_rng,  # fresh re-entry noise!
                                            probe_rng=probe_rng,
                                            prev_chunk=None,
                                            replan_steps=args.replan_steps,
                                            n_probe=0,
                                            compute_vel1_probe=False,
                                            compute_ode_probe=False,
                                            keep_kv=True,
                                        )
                                        chosen2, bon_ms2, _ = engine.sample_recovery_bon(
                                            kv_cache=res2.kv_cache,
                                            prefix_pad_masks=res2.prefix_pad_masks,
                                            main_actions_np=res2.actions,
                                            recovery_rng=rec_rng,
                                            n_candidates=args.bon_n,
                                            horizon=args.replan_steps,
                                            selection="medoid",
                                            replan_steps=args.replan_steps,
                                            noise_scale=args.bon_noise_scale,
                                        )
                                        n_bon_calls += 1
                                        ep_infer_ms.append(res2.timings_ms["total_ms"] + bon_ms2)
                                        all_infer_ms.append(res2.timings_ms["total_ms"] + bon_ms2)
                                        prev_chunk = chosen2.copy()
                                        action_plan.extend(chosen2[: args.replan_steps])
                                    continue

                                elif do_bon:
                                    chosen_chunk, bon_ms, _ = engine.sample_recovery_bon(
                                        kv_cache=res.kv_cache,
                                        prefix_pad_masks=res.prefix_pad_masks,
                                        main_actions_np=res.actions,
                                        recovery_rng=rec_rng,
                                        n_candidates=args.bon_n,
                                        horizon=args.replan_steps,
                                        selection=bon_sel,
                                        prev_chunk=prev_chunk,
                                        replan_steps=args.replan_steps,
                                        noise_scale=args.bon_noise_scale,
                                    )
                                    step_ms += bon_ms
                                    n_bon_calls += 1

                    ep_infer_ms.append(step_ms)
                    all_infer_ms.append(step_ms)
                    prev_chunk = chosen_chunk.copy()
                    action_plan.extend(chosen_chunk[: args.replan_steps])

                if not action_plan:
                    continue
                action = action_plan.popleft()
                obs, reward, done, info = env.step(action.tolist())
                if done or env.check_success():
                    done = True
                    break
                t += 1

            is_succ = bool(done)
            final_t = int(max(0, t - args.num_steps_wait))
            all_env_steps.append(final_t)
            total_eps += 1
            task_eps += 1
            if is_succ:
                total_succ += 1
                task_succ += 1
            if first_trigger_t is not None:
                total_triggered_eps += 1
            if early_aborted:
                total_early_aborts += 1

            episodes_out.append(
                {
                    "task_id": task_id,
                    "ep_idx": ep_idx,
                    "ep_seed": ep_seed,
                    "success": is_succ,
                    "final_t": final_t,
                    "max_steps": max_steps,
                    "triggered": first_trigger_t is not None,
                    "first_trigger_t": first_trigger_t,
                    "n_recoveries": n_recoveries,
                    "n_bon_calls": n_bon_calls,
                    "n_retract_calls": n_retract_calls,
                    "early_aborted": early_aborted,
                    "mean_infer_ms": float(np.mean(ep_infer_ms)) if ep_infer_ms else 0.0,
                }
            )

        try:
            env.close()
        except Exception:
            pass

        sr = task_succ / max(1, task_eps)
        per_task_out.append(
            {
                "task_id": task_id,
                "language": str(task_description),
                "trials": task_eps,
                "successes": task_succ,
                "success_rate": sr,
            }
        )
        logging.info(
            f"[{args.mode} | Task {task_id:02d}] SR={sr*100:5.1f}% ({task_succ}/{task_eps}) | "
            f"cum={total_succ}/{total_eps} ({total_succ/max(1,total_eps)*100:5.1f}%) | "
            f"trig_eps={total_triggered_eps}/{total_eps}"
        )

    elapsed_s = time.monotonic() - t_start_all
    summary = {
        "tag": tag,
        "suite": args.suite,
        "mode": args.mode,
        "alpha": args.alpha,
        "args": dataclasses.asdict(args),
        "total_episodes": total_eps,
        "total_successes": total_succ,
        "overall_success_rate": total_succ / max(1, total_eps),
        "triggered_episode_rate": total_triggered_eps / max(1, total_eps),
        "total_recoveries": total_recoveries,
        "total_early_aborts": total_early_aborts,
        "mean_env_steps": float(np.mean(all_env_steps)) if all_env_steps else 0.0,
        "mean_infer_ms": float(np.mean(all_infer_ms)) if all_infer_ms else 0.0,
        "p95_infer_ms": float(np.percentile(all_infer_ms, 95)) if all_infer_ms else 0.0,
        "elapsed_s": elapsed_s,
        "per_task": per_task_out,
        "episodes": episodes_out,
    }
    out_json = out_dir / f"{tag}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    logging.info("=" * 76)
    logging.info(
        f"[DONE {tag}] SR={total_succ}/{total_eps} ({summary['overall_success_rate']*100:.1f}%) | "
        f"TrigEps={summary['triggered_episode_rate']*100:.1f}% | Recov={total_recoveries} | "
        f"AvgSteps={summary['mean_env_steps']:.1f} | AvgInfer={summary['mean_infer_ms']:.1f}ms | elapsed={elapsed_s:.1f}s"
    )
    logging.info(f"Saved -> {out_json}")
    logging.info("=" * 76)


if __name__ == "__main__":
    main(tyro.cli(Args))
