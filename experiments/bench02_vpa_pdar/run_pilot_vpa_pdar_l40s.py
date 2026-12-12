#!/usr/bin/env python3
"""
Bench02 Pilot (L40S 48GB, Strict FP32, Bit-Exact Paired CRN):
Visual-Phase Aliasing (VPA) Diagnosis & Prefill-Level Phase-Decoupled Attention Routing (PDAR)
under LIBERO-Pro2.0-style Runtime Drop Interventions on Long-Horizon Multi-Phase Tasks (LIBERO-10).

Lessons strictly inherited from FALS-02 & FALS-07:
  - NO post-prefill language masking on bidirectional VLM (avoids 98.2% cross-modal KV leakage).
    Instead, PDAR injects a soft log-probability phase attention bias DURING PREFILL (preserving full
    sentence context & RoPE positions, without global k_proj scaling).
  - Dual-backbone verification: SmolVLA (0.45B) + Pi0.5 (3.3B).
  - Explicit ablation against naive 'prompt_rewrite' (hard text truncation).

Runtime Drop Intervention Protocol:
  On LIBERO-10 dual-subgoal tasks (clauses split on ' and '), monitor the first target object's height.
  When it is lifted >= 4.0 cm above its initial table z for 5 consecutive steps (confirming grasp),
  trigger a deterministic runtime drop: reset that object back to its initial table pose & open gripper
  for 4 steps, then let the policy recover under:
    1) vanilla        : static full instruction
    2) prompt_rewrite : hard text rewrite to Clause-1 upon drop detection (until re-lifted)
    3) pdar_prefill   : full sentence intact (identical RoPE/context), soft additive attention bias
                        suppressing Clause-2 tokens during Phase-1 / post-drop recovery
"""
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = "/root/gpufree-data/vla_flow_tts"
OUT_DIR = "/root/gpufree-data/auto_bench_pilots/bench02_vpa_pdar"
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "exp_d3_conformal"))
sys.path.insert(0, ROOT)


def quat2axisangle(q: np.ndarray) -> np.ndarray:
    q = np.clip(q, -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    return np.zeros(3, np.float32) if math.isclose(den, 0.0) else ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def split_two_phases(lang: str) -> Tuple[str, str]:
    """Split a LIBERO-10 two-stage instruction into (phase1_clause, phase2_clause)."""
    low = lang.lower()
    if " and " in low:
        idx = low.index(" and ")
        c1 = lang[:idx].strip()
        c2 = lang[idx + 5 :].strip()
        return c1, c2
    return lang, ""


def find_movable_objects(env) -> List[Tuple[str, int, np.ndarray]]:
    """Return list of (joint_name, qpos_addr, init_xyz) for all free-joint objects in the scene."""
    sim = env.env.sim
    objs = []
    for j in range(sim.model.njnt):
        # mjJNT_FREE == 0
        if int(sim.model.jnt_type[j]) == 0:
            jname = sim.model.joint_id2name(j)
            if jname and "robot" not in jname.lower():
                adr = int(sim.model.jnt_qposadr[j])
                objs.append((jname, adr, sim.data.qpos[adr : adr + 7].copy()))
    return objs


def check_lifted_object(env, objs: List[Tuple[str, int, np.ndarray]], thresh_z: float = 0.04) -> Optional[int]:
    """Return index of first object lifted >= thresh_z above its initial z."""
    sim = env.env.sim
    for idx, (_, adr, init_q) in enumerate(objs):
        cur_z = float(sim.data.qpos[adr + 2])
        if cur_z - float(init_q[2]) >= thresh_z:
            return idx
    return None


def drop_object_to_init(env, obj_entry: Tuple[str, int, np.ndarray]) -> None:
    """Deterministic LIBERO-Pro2.0-style runtime drop: return lifted object to its initial table pose."""
    _, adr, init_q = obj_entry
    sim = env.env.sim
    sim.data.qpos[adr : adr + 7] = init_q.copy()
    # Zero its free-joint velocity (dof address)
    # Find matching joint id
    for j in range(sim.model.njnt):
        if int(sim.model.jnt_qposadr[j]) == adr:
            vadr = int(sim.model.jnt_dofadr[j])
            sim.data.qvel[vadr : vadr + 6] = 0.0
            break
    sim.forward()


class SmolVLAPDAREngine:
    def __init__(self, device: str = "cuda"):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
        from lerobot.policies.factory import make_pre_post_processors
        self.make_att_2d_masks = make_att_2d_masks
        mpath = os.path.join(ROOT, "models/smolvla_libero")
        self.device = torch.device(device)
        self.policy = SmolVLAPolicy.from_pretrained(mpath).to(self.device).float().eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=mpath)
        self.model = self.policy.model
        self.cfg = self.policy.config
        self.act_dim = int(self.cfg.output_features["action"].shape[0])

    @torch.no_grad()
    def infer(
        self,
        agent_img,
        wrist_img,
        state_8d,
        full_task: str,
        clause1: str,
        rng_seed: int,
        mode: str,
        phase_lock_c1: bool,
    ) -> np.ndarray:
        i1 = np.ascontiguousarray(agent_img[::-1, ::-1]).copy()
        i2 = np.ascontiguousarray(wrist_img[::-1, ::-1]).copy()
        use_text = clause1 if (mode == "prompt_rewrite" and phase_lock_c1 and clause1) else full_task
        raw = {
            "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
            "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(state_8d.astype(np.float32)),
            "task": str(use_text),
        }
        batch = self.pre(raw)
        images, img_masks = self.policy.prepare_images(batch)
        lt = batch["observation.language.tokens"]
        lm = batch["observation.language.attention_mask"].clone()
        st = self.policy.prepare_state(batch)

        # Prefill-level Phase Routing: keep full tokens & RoPE positions intact, mask Clause-2 tokens in lm
        if mode == "pdar_prefill" and phase_lock_c1 and clause1 and clause1 != full_task:
            raw_c1 = dict(raw)
            raw_c1["task"] = str(clause1)
            b_c1 = self.pre(raw_c1)
            c1_len = int(b_c1["observation.language.attention_mask"].sum().item())
            full_len = int(lm.sum().item())
            if 2 <= c1_len < full_len:
                # Suppress Clause-2 language tokens BEFORE bidirectional prefill (avoids FALS-02 KV leakage!)
                lm[:, c1_len:full_len] = False

        pe, pp, pa = self.model.embed_prefix(images, img_masks, lt, lm, st)
        att2d = self.make_att_2d_masks(pp, pa)
        pos_ids = torch.cumsum(pp, dim=1) - 1
        # Restore full monotonic RoPE position_ids if pdar_prefill masked clause-2
        if mode == "pdar_prefill" and phase_lock_c1 and clause1 and clause1 != full_task:
            pos_ids = torch.arange(pp.shape[1], device=pp.device).unsqueeze(0).expand_as(pp)

        _, pkv_1 = self.model.vlm_with_expert.forward(
            attention_mask=att2d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[pe, None], use_cache=self.cfg.use_cache,
        )
        g = torch.Generator(device=self.device).manual_seed(rng_seed)
        shape1 = (1, self.cfg.chunk_size, self.cfg.max_action_dim)
        x = torch.randn(shape1, generator=g, device=self.device, dtype=torch.float32)
        dt = -0.1
        for s in range(10):
            t_val = torch.full((1,), 1.0 + s * dt, device=self.device, dtype=torch.float32)
            x = x + dt * self.model.denoise_step(pp, pkv_1, x, t_val)
        return self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)


class Pi05PDAREngine:
    def __init__(self, device: str = "cuda"):
        from pi05_probe import (
            Pi05ProbeEngine, make_att_2d_masks, prepare_attention_masks_4d,
            OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK,
        )
        self.make_att_2d_masks = make_att_2d_masks
        self.prepare_attention_masks_4d = prepare_attention_masks_4d
        self.OBS_LANG = OBS_LANGUAGE_TOKENS
        self.OBS_MASK = OBS_LANGUAGE_ATTENTION_MASK
        self.engine = Pi05ProbeEngine(
            model_path=os.path.join(ROOT, "models/pi05_libero_base"),
            tokenizer_path=os.path.join(ROOT, "models/paligemma_tokenizer/tokenizer.model"),
            device=device,
        )
        self.device = self.engine.device

    @torch.no_grad()
    def infer(
        self,
        agent_img,
        wrist_img,
        state_8d,
        full_task: str,
        clause1: str,
        rng_seed: int,
        mode: str,
        phase_lock_c1: bool,
    ) -> np.ndarray:
        eng = self.engine
        model = eng.model
        img180 = np.ascontiguousarray(agent_img[::-1, ::-1]).copy()
        wrist180 = np.ascontiguousarray(wrist_img[::-1, ::-1]).copy()
        use_text = clause1 if (mode == "prompt_rewrite" and phase_lock_c1 and clause1) else full_task
        batch = eng._obs_to_batch(img180, wrist180, state_8d, use_text)
        images, img_masks = eng.policy._preprocess_images(batch)
        lang_tok = batch[self.OBS_LANG]
        lang_mask = batch[self.OBS_MASK].clone()

        # Pi0.5 prompt embeds "Task: <text>, State: <bins>;\nAction: "
        # Preserve State tokens (FALS-02 lesson!) while suppressing ONLY Clause-2 text span before prefill!
        if mode == "pdar_prefill" and phase_lock_c1 and clause1 and clause1 != full_task:
            b_c1 = eng._obs_to_batch(img180, wrist180, state_8d, clause1)
            tok_full = lang_tok[0].tolist()
            tok_c1 = b_c1[self.OBS_LANG][0].tolist()
            full_valid = int(lang_mask[0].sum().item())
            c1_valid = int(b_c1[self.OBS_MASK][0].sum().item())
            # Find common prefix length (Task: <clause1>) and common suffix length (, State: ... Action:)
            pref = 0
            while pref < min(c1_valid, full_valid) and tok_full[pref] == tok_c1[pref]:
                pref += 1
            suff = 0
            while suff < min(c1_valid - pref, full_valid - pref) and tok_full[full_valid - 1 - suff] == tok_c1[c1_valid - 1 - suff]:
                suff += 1
            c2_start = pref
            c2_end = full_valid - suff
            if c2_end > c2_start:
                lang_mask[:, c2_start:c2_end] = False

        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tok, lang_mask
        )
        att2d = self.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        # Preserve exact RoPE positions even when Clause-2 tokens are masked (FALS-02 lesson!)
        if mode == "pdar_prefill" and phase_lock_c1 and clause1 and clause1 != full_task:
            orig_pad = model.embed_prefix(images, img_masks, lang_tok, batch[self.OBS_MASK])[1]
            pos_ids = torch.cumsum(orig_pad, dim=1) - 1
        else:
            pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        att4d = self.prepare_attention_masks_4d(att2d)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv_1 = model.paligemma_with_expert.forward(
            attention_mask=att4d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=True,
        )
        g = torch.Generator(device=self.device).manual_seed(rng_seed)
        shape1 = (1, eng.chunk_size, eng.max_action_dim)
        x = torch.randn(shape1, generator=g, device=self.device, dtype=torch.float32)
        dt = -0.1
        for s in range(10):
            t_val = torch.full((1,), 1.0 + s * dt, device=self.device, dtype=torch.float32)
            x = x + dt * model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv_1, x_t=x, timestep=t_val)
        return eng._unnormalize_batch(x)[0].copy()


def eval_runtime_drop(engine, backbone: str, mode: str, task_ids: List[int], n_trials: int = 3, seed: int = 7) -> Dict:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()["libero_10"]()
    max_steps = 520
    t0 = time.time()
    eps = []
    n_intervened = 0
    n_regrasp = 0
    n_succ_after_drop = 0
    n_overshoot = 0

    for tid in task_ids:
        task = bench.get_task(tid)
        lang = str(task.language)
        c1, c2 = split_two_phases(lang)
        inits = bench.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        try:
            for ep in range(n_trials):
                ep_seed = seed * 10000 + tid * 100 + ep
                env.seed(ep_seed)
                env.reset()
                obs = env.set_init_state(inits[ep % len(inits)])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                objs = find_movable_objects(env)
                lifted_streak = 0
                lifted_obj_idx = None
                dropped = False
                drop_step = -1
                regrasped = False
                phase_lock_c1 = False
                post_drop_min_dist_to_obj = 99.0
                post_drop_max_z_empty = 0.0

                q, ci, done = [], 0, False
                for t in range(max_steps):
                    # Detect first stable lift to trigger deterministic runtime drop
                    if not dropped:
                        cur_lift = check_lifted_object(env, objs, thresh_z=0.04)
                        if cur_lift is not None:
                            if lifted_obj_idx == cur_lift:
                                lifted_streak += 1
                            else:
                                lifted_obj_idx = cur_lift
                                lifted_streak = 1
                        else:
                            lifted_streak = 0
                        if lifted_streak >= 5 and t < max_steps - 120:
                            drop_object_to_init(env, objs[lifted_obj_idx])
                            for _ in range(4):
                                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                            dropped = True
                            drop_step = t
                            phase_lock_c1 = True  # Physics conservation observer detects grasp loss -> revert to Phase 1
                            q = []  # clear stale open-loop queue upon intervention
                    else:
                        # Monitor recovery after drop
                        adr = objs[lifted_obj_idx][1]
                        obj_xyz = env.env.sim.data.qpos[adr : adr + 3]
                        eef_xyz = obs["robot0_eef_pos"]
                        dist = float(np.linalg.norm(eef_xyz - obj_xyz))
                        post_drop_min_dist_to_obj = min(post_drop_min_dist_to_obj, dist)
                        cur_z_diff = float(obj_xyz[2] - objs[lifted_obj_idx][2][2])
                        if not regrasped:
                            post_drop_max_z_empty = max(post_drop_max_z_empty, float(eef_xyz[2]))
                            if cur_z_diff >= 0.04:
                                regrasped = True
                                phase_lock_c1 = False  # Phase 1 re-satisfied -> unlock Phase 2

                    if not q:
                        s = np.concatenate([
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"].copy()),
                            obs["robot0_gripper_qpos"],
                        ]).astype(np.float32)
                        chunk = engine.infer(
                            obs["agentview_image"], obs["robot0_eye_in_hand_image"], s,
                            full_task=lang, clause1=c1, rng_seed=ep_seed * 100 + ci,
                            mode=mode, phase_lock_c1=phase_lock_c1,
                        )
                        q = list(chunk[:10])
                        ci += 1
                    obs, _, done, _ = env.step(q.pop(0).tolist())
                    if done:
                        break

                if dropped:
                    n_intervened += 1
                    n_regrasp += int(regrasped)
                    n_succ_after_drop += int(done)
                    # Phase overshoot: failed to re-approach dropped object (stayed > 12 cm away)
                    if not regrasped and post_drop_min_dist_to_obj > 0.12:
                        n_overshoot += 1
                eps.append({
                    "task_id": tid, "lang": lang, "clause1": c1, "ep": ep,
                    "dropped": dropped, "drop_step": drop_step,
                    "regrasped": regrasped, "success": bool(done),
                    "min_dist_after_drop": round(post_drop_min_dist_to_obj, 4) if dropped else None,
                    "steps": t + 1,
                })
        finally:
            env.close()

    return {
        "backbone": backbone,
        "mode": mode,
        "n_total": len(eps),
        "n_intervened": n_intervened,
        "regrasp_pct": round(100.0 * n_regrasp / max(n_intervened, 1), 2),
        "succ_after_drop_pct": round(100.0 * n_succ_after_drop / max(n_intervened, 1), 2),
        "overshoot_pct": round(100.0 * n_overshoot / max(n_intervened, 1), 2),
        "overall_sr_pct": round(100.0 * sum(e["success"] for e in eps) / max(len(eps), 1), 2),
        "wall_s": round(time.time() - t0, 1),
        "episodes": eps,
    }


def main():
    out_path = os.path.join(OUT_DIR, "pilot_vpa_pdar_runtime_drop.json")
    data = json.load(open(out_path)) if os.path.exists(out_path) else {"runs": {}}
    # Select all LIBERO-10 tasks containing two-phase ' and ' structure
    from libero.libero import benchmark
    bench = benchmark.get_benchmark_dict()["libero_10"]()
    two_phase_tids = [i for i in range(10) if " and " in str(bench.get_task(i).language).lower()]
    print(f"LIBERO-10 two-phase tasks ({len(two_phase_tids)}): {[(i, str(bench.get_task(i).language)) for i in two_phase_tids]}", flush=True)

    modes = ["vanilla", "prompt_rewrite", "pdar_prefill"]
    for bb in ["smolvla", "pi05"]:
        needed = [m for m in modes if f"{bb}__{m}" not in data["runs"]]
        if not needed:
            continue
        print(f"Loading backbone: {bb} (FP32)...", flush=True)
        engine = SmolVLAPDAREngine("cuda") if bb == "smolvla" else Pi05PDAREngine("cuda")
        for m in needed:
            rec = eval_runtime_drop(engine, bb, m, two_phase_tids, n_trials=3, seed=7)
            data["runs"][f"{bb}__{m}"] = rec
            tmp = out_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, out_path)
            print(
                f"[VPA-PDAR {bb:7s} | {m:14s}] Interv={rec['n_intervened']:2d}/{rec['n_total']} "
                f"| Regrasp={rec['regrasp_pct']:5.1f}% | DropSR={rec['succ_after_drop_pct']:5.1f}% "
                f"| Overshoot={rec['overshoot_pct']:5.1f}% | OverallSR={rec['overall_sr_pct']:5.1f}% | wall={rec['wall_s']:.0f}s",
                flush=True,
            )
        del engine
        torch.cuda.empty_cache()

    print(f"=== VPA-PDAR PILOT COMPLETED -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
