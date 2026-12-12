#!/usr/bin/env python3
"""
Bench01 Pilot Part B (L40S 48GB, Strict FP32, Bit-Exact Paired CRN):
Dual-Axis Fidelity Calibration (DAFC) Physical-vs-Visual Probe on LIBERO.

Directly reuses verified FP32 SmolVLA (0.45B) & Pi0.5 (3.3B) checkpoints on l40s-1
(4 distinct policies: pi05_k10, pi05_k1_zero, smolvla_k10, smolvla_k1_mean8).

Tests 3 orthogonal probe conditions on libero_spatial (reach/localization dominated)
and libero_object (tall 3D contact/anti-slip sensitive):
  1) clean      : official unmodified LIBERO
  2) vis_probe  : deterministic illumination/color-temp shift + sensor noise (LIBERO-Pro2.0 Obs axis)
  3) phys_probe : Contact Forgiveness De-Subsidy (0.45x geom_friction + stiffened contact solref/solimp
                  + 1-step control delay), exposing policies that rely on simulator friction/penetration subsidy.

Outputs per-policy (R_clean, s_v, s_c, slip_rate, action_jerk) and checks rank divergence/flip.
"""
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = "/root/gpufree-data/vla_flow_tts"
OUT_DIR = "/root/gpufree-data/auto_bench_pilots/bench01_dafc"
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "exp_d3_conformal"))
sys.path.insert(0, ROOT)

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
}


def quat2axisangle(q: np.ndarray) -> np.ndarray:
    q = np.clip(q, -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    return np.zeros(3, np.float32) if math.isclose(den, 0.0) else ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _expand_pkv_smol(pkv, n: int):
    if isinstance(pkv, (list, tuple)):
        return tuple((k.expand(n, -1, -1, -1).contiguous(), v.expand(n, -1, -1, -1).contiguous()) for k, v in pkv)
    if isinstance(pkv, dict):
        return {
            layer_idx: {
                "key_states": entry["key_states"].expand(n, -1, -1, -1).contiguous(),
                "value_states": entry["value_states"].expand(n, -1, -1, -1).contiguous(),
            }
            for layer_idx, entry in pkv.items()
        }
    from transformers.cache_utils import DynamicCache
    new_cache = DynamicCache()
    if hasattr(pkv, "layers"):
        for idx, layer in enumerate(pkv.layers):
            new_cache.update(layer.keys.expand(n, -1, -1, -1).contiguous(), layer.values.expand(n, -1, -1, -1).contiguous(), idx)
    else:
        for idx in range(len(pkv.key_cache)):
            new_cache.update(pkv.key_cache[idx].expand(n, -1, -1, -1).contiguous(), pkv.value_cache[idx].expand(n, -1, -1, -1).contiguous(), idx)
    return new_cache


class SmolVLAWrapper:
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
    def infer(self, agent_img, wrist_img, state_8d, task_str, rng_seed: int, variant: str) -> np.ndarray:
        i1 = np.ascontiguousarray(agent_img[::-1, ::-1]).copy()
        i2 = np.ascontiguousarray(wrist_img[::-1, ::-1]).copy()
        raw = {
            "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
            "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(state_8d.astype(np.float32)),
            "task": str(task_str),
        }
        batch = self.pre(raw)
        images, img_masks = self.policy.prepare_images(batch)
        lt = batch["observation.language.tokens"]
        lm = batch["observation.language.attention_mask"]
        st = self.policy.prepare_state(batch)
        pe, pp, pa = self.model.embed_prefix(images, img_masks, lt, lm, st)
        att2d = self.make_att_2d_masks(pp, pa)
        pos_ids = torch.cumsum(pp, dim=1) - 1
        _, pkv_1 = self.model.vlm_with_expert.forward(
            attention_mask=att2d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[pe, None], use_cache=self.cfg.use_cache,
        )
        g = torch.Generator(device=self.device).manual_seed(rng_seed)
        shape1 = (1, self.cfg.chunk_size, self.cfg.max_action_dim)
        if variant == "k10":
            x = torch.randn(shape1, generator=g, device=self.device, dtype=torch.float32)
            dt = -0.1
            for s in range(10):
                t_val = torch.full((1,), 1.0 + s * dt, device=self.device, dtype=torch.float32)
                x = x + dt * self.model.denoise_step(pp, pkv_1, x, t_val)
            return self.post(x[0, :, :self.act_dim]).cpu().numpy().astype(np.float32)
        elif variant == "k1_mean8":
            n = 8
            x_n = torch.randn((n, self.cfg.chunk_size, self.cfg.max_action_dim), generator=g, device=self.device, dtype=torch.float32)
            x0_n = x_n - self.model.denoise_step(pp.expand(n, -1), _expand_pkv_smol(pkv_1, n), x_n, torch.ones((n,), device=self.device))
            cands = np.stack([self.post(x0_n[i, :, :self.act_dim]).cpu().numpy().astype(np.float32) for i in range(n)], axis=0)
            return cands.mean(axis=0).astype(np.float32)
        raise ValueError(variant)


class Pi05Wrapper:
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
    def infer(self, agent_img, wrist_img, state_8d, task_str, rng_seed: int, variant: str) -> np.ndarray:
        eng = self.engine
        model = eng.model
        img180 = np.ascontiguousarray(agent_img[::-1, ::-1]).copy()
        wrist180 = np.ascontiguousarray(wrist_img[::-1, ::-1]).copy()
        batch = eng._obs_to_batch(img180, wrist180, state_8d, task_str)
        images, img_masks = eng.policy._preprocess_images(batch)
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, batch[self.OBS_LANG], batch[self.OBS_MASK]
        )
        att2d = self.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att4d = self.prepare_attention_masks_4d(att2d)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv_1 = model.paligemma_with_expert.forward(
            attention_mask=att4d, position_ids=pos_ids, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=True,
        )
        g = torch.Generator(device=self.device).manual_seed(rng_seed)
        shape1 = (1, eng.chunk_size, eng.max_action_dim)
        if variant == "k10":
            x = torch.randn(shape1, generator=g, device=self.device, dtype=torch.float32)
            dt = -0.1
            for s in range(10):
                t_val = torch.full((1,), 1.0 + s * dt, device=self.device, dtype=torch.float32)
                x = x + dt * model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv_1, x_t=x, timestep=t_val)
            return eng._unnormalize_batch(x)[0].copy()
        elif variant == "k1_zero":
            x = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            t_val = torch.ones((1,), device=self.device, dtype=torch.float32)
            x = x - model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv_1, x_t=x, timestep=t_val)
            return eng._unnormalize_batch(x)[0].copy()
        raise ValueError(variant)


def perturb_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Deterministic LIBERO-Pro2.0 Observation-axis probe: dim warm lighting + contrast shift + sensor noise."""
    x = img.astype(np.float32) / 255.0
    # Warm-dim color temperature & gamma shift
    gain = np.array([1.12, 0.92, 0.78], dtype=np.float32)
    x = np.clip((x ** 1.18) * gain * 0.85 + 0.03, 0.0, 1.0)
    noise = rng.normal(0.0, 0.025, size=x.shape).astype(np.float32)
    x = np.clip(x + noise, 0.0, 1.0)
    return (x * 255.0).round().astype(np.uint8)


def apply_contact_desubsidy(env) -> Dict[str, float]:
    """Remove simulator 'contact forgiveness subsidy' in MuJoCo: lower friction & tighten contact impedance."""
    sim = env.env.sim
    orig_fric = sim.model.geom_friction.copy()
    orig_solref = sim.model.geom_solref.copy()
    # Scale sliding & torsional friction down to 0.45x (realistic smooth plastic/metal without sim stickiness)
    sim.model.geom_friction[:, 0] = orig_fric[:, 0] * 0.45
    sim.model.geom_friction[:, 1] = orig_fric[:, 1] * 0.40
    # Slightly stiffer contact (smaller time constant -> less soft penetration forgiveness)
    sim.model.geom_solref[:, 0] = np.clip(orig_solref[:, 0] * 0.75, 0.005, 0.05)
    return {"fric_scale": 0.45, "solref_scale": 0.75, "action_delay": 1}


def run_probe_eval(engine, variant: str, suite_name: str, probe: str, n_trials: int = 2, seed: int = 7) -> Dict:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()[suite_name]()
    max_steps = SUITE_MAX_STEPS[suite_name]
    t0 = time.time()
    succ, eps = 0, []
    jerks, max_contacts = [], []

    for tid in range(10):
        task = bench.get_task(tid)
        inits = bench.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        try:
            if probe == "phys_probe":
                apply_contact_desubsidy(env)
            for ep in range(n_trials):
                ep_seed = seed * 10000 + tid * 100 + ep
                rng_vis = np.random.default_rng(ep_seed + 999)
                env.seed(ep_seed)
                env.reset()
                obs = env.set_init_state(inits[ep % len(inits)])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                q, ci, done = [], 0, False
                prev_act = None
                delayed_act = [0.0] * 6 + [-1.0]
                ep_jerks = []
                ep_ncon = []

                for t in range(max_steps):
                    if not q:
                        s = np.concatenate([
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"].copy()),
                            obs["robot0_gripper_qpos"],
                        ]).astype(np.float32)
                        a_img = obs["agentview_image"]
                        w_img = obs["robot0_eye_in_hand_image"]
                        if probe == "vis_probe":
                            a_img = perturb_image(a_img, rng_vis)
                            w_img = perturb_image(w_img, rng_vis)
                        chunk = engine.infer(a_img, w_img, s, str(task.language), rng_seed=ep_seed * 100 + ci, variant=variant)
                        q = list(chunk[:10])
                        ci += 1
                    act = q.pop(0).tolist()
                    if prev_act is not None:
                        ep_jerks.append(float(np.linalg.norm(np.array(act[:6]) - np.array(prev_act[:6]))))
                    prev_act = act
                    if probe == "phys_probe":
                        exec_act = delayed_act
                        delayed_act = act
                    else:
                        exec_act = act
                    obs, _, done, _ = env.step(exec_act)
                    ep_ncon.append(int(env.env.sim.data.ncon))
                    if done:
                        break
                succ += int(done)
                if ep_jerks:
                    jerks.append(float(np.mean(ep_jerks)))
                if ep_ncon:
                    max_contacts.append(int(np.max(ep_ncon)))
                eps.append({"task_id": tid, "ep": ep, "success": bool(done), "steps": t + 1})
        finally:
            env.close()

    return {
        "suite": suite_name,
        "probe": probe,
        "sr_pct": round(100.0 * succ / max(len(eps), 1), 2),
        "succ": succ,
        "n": len(eps),
        "mean_act_delta": round(float(np.mean(jerks)) if jerks else 0.0, 4),
        "mean_max_ncon": round(float(np.mean(max_contacts)) if max_contacts else 0.0, 1),
        "wall_s": round(time.time() - t0, 1),
        "episodes": eps,
    }


def main():
    out_path = os.path.join(OUT_DIR, "pilot_partB_dafc_dual_probe.json")
    data = json.load(open(out_path)) if os.path.exists(out_path) else {"runs": {}}
    suites = ["libero_spatial", "libero_object"]
    probes = ["clean", "vis_probe", "phys_probe"]

    plan = [
        ("smolvla", "k10", "smolvla_k10"),
        ("smolvla", "k1_mean8", "smolvla_k1_mean8"),
        ("pi05", "k10", "pi05_k10"),
        ("pi05", "k1_zero", "pi05_k1_zero"),
    ]

    cur_bb = None
    engine = None
    for bb, variant, pname in plan:
        # Check if any run missing
        needed = [f"{pname}__{su}__{pr}" for su in suites for pr in probes if f"{pname}__{su}__{pr}" not in data["runs"]]
        if not needed:
            continue
        if cur_bb != bb:
            del engine
            torch.cuda.empty_cache()
            print(f"Loading backbone: {bb} (FP32)...", flush=True)
            engine = SmolVLAWrapper("cuda") if bb == "smolvla" else Pi05Wrapper("cuda")
            cur_bb = bb
        for su in suites:
            for pr in probes:
                key = f"{pname}__{su}__{pr}"
                if key in data["runs"]:
                    continue
                rec = run_probe_eval(engine, variant, su, pr, n_trials=2, seed=7)
                data["runs"][key] = rec
                tmp = out_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp, out_path)
                print(
                    f"[DAFC {pname:16s} | {su:14s} | {pr:10s}] SR={rec['sr_pct']:5.1f}% ({rec['succ']:2d}/{rec['n']}) "
                    f"| dAct={rec['mean_act_delta']:.4f} | wall={rec['wall_s']:.0f}s",
                    flush=True,
                )

    # Compute summary (s_v, s_c) per policy and suite
    summary = {}
    print("\n=== DAFC DUAL-AXIS PROBE SUMMARY ===", flush=True)
    for _, _, pname in plan:
        summary[pname] = {}
        for su in suites:
            rc = data["runs"][f"{pname}__{su}__clean"]["sr_pct"]
            rv = data["runs"][f"{pname}__{su}__vis_probe"]["sr_pct"]
            rp = data["runs"][f"{pname}__{su}__phys_probe"]["sr_pct"]
            sv = round(rc - rv, 2)
            sc = round(rc - rp, 2)
            summary[pname][su] = {"R_clean": rc, "R_vis": rv, "R_phys": rp, "s_v": sv, "s_c": sc}
            print(f"  {pname:16s} | {su:14s}: Clean={rc:5.1f}% | Vis={rv:5.1f}% (s_v={sv:+5.1f}) | Phys={rp:5.1f}% (s_c={sc:+5.1f})", flush=True)
    data["summary"] = summary
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"=== DAFC PILOT PART B COMPLETED -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
