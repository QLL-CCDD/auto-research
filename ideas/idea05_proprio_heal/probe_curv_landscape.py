#!/usr/bin/env python3
"""
Idea 5 Energy Landscape Probe (20-second diagnostic):
When RGB vision is CLEAN and proprioception has a true bias delta_true (e.g., +8cm X, -8cm Y),
does the flow-matching VLA's intrinsic 0ms curvature c_curv(I_clean, s_obs - delta_hat)
or 1-step multi-noise velocity dispersion achieve its minimum near delta_hat == delta_true?
"""
import json
import math
import os
import time
import numpy as np
import torch


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.clip(quat, -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((quat[:3] * 2.0 * math.acos(quat[3])) / den).astype(np.float32)


@torch.no_grad()
def main():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
    from lerobot.policies.factory import make_pre_post_processors
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    device = torch.device("cuda")
    model_path = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    policy = SmolVLAPolicy.from_pretrained(model_path).to(device).float().eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=model_path)
    model = policy.model
    cfg = policy.config
    act_dim = int(cfg.output_features["action"].shape[0])

    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    # Collect 5 clean initial frames from Tasks 0..4
    frames = []
    for tid in range(5):
        task = bench.get_task(tid)
        init_states = bench.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(70000 + tid * 100)
        env.reset()
        obs = env.set_init_state(init_states[0])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        s_true = np.concatenate([
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"].copy()),
            obs["robot0_gripper_qpos"],
        ]).astype(np.float32)
        frames.append((
            tid,
            str(task.language),
            np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy(),
            np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy(),
            s_true,
        ))
        env.close()

    # Probe 1D sweep along bias direction u = (+1, -1) from err = -12cm to +12cm
    # (err = 0 corresponds to true state; err = +8cm corresponds to pos_8cm corruption)
    errs_cm = [-12, -8, -4, -2, 0, 2, 4, 8, 12]
    results = []
    for err_cm in errs_cm:
        curvs, vstds, amags = [], [], []
        for tid, lang, img180, wrist180, s_true in frames:
            s_fed = s_true.copy()
            s_fed[0] += err_cm / 100.0
            s_fed[1] -= err_cm / 100.0
            raw = {
                "observation.images.image": torch.from_numpy(img180).permute(2, 0, 1).float() / 255.0,
                "observation.images.image2": torch.from_numpy(wrist180).permute(2, 0, 1).float() / 255.0,
                "observation.state": torch.from_numpy(s_fed),
                "task": lang,
            }
            batch = pre(raw)
            images, img_masks = policy.prepare_images(batch)
            state = policy.prepare_state(batch)
            lang_tokens = batch["observation.language.tokens"]
            lang_masks = batch["observation.language.attention_mask"]

            pe, ppm, pam = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
            att2d = make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, dim=1) - 1
            _, pkv = model.vlm_with_expert.forward(
                attention_mask=att2d, position_ids=pos, past_key_values=None,
                inputs_embeds=[pe, None], use_cache=cfg.use_cache,
            )

            # Main deterministic 10-step ODE + curvature
            g = torch.Generator(device=device).manual_seed(42 + tid)
            noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, device=device, dtype=torch.float32)
            x_t = noise.clone()
            dt = -1.0 / cfg.num_steps
            x0_first = None
            for step in range(cfg.num_steps):
                t_val = 1.0 + step * dt
                v_t = model.denoise_step(ppm, pkv, x_t, torch.full((1,), t_val, device=device, dtype=torch.float32))
                if step == 0:
                    x0_first = x_t - v_t
                x_t = x_t + dt * v_t
            ch = post(x_t[0, :, :act_dim]).cpu().numpy()
            x0e = post(x0_first[0, :, :act_dim]).cpu().numpy()
            curvs.append(float(np.mean(np.linalg.norm(x0e[:10, :3] - ch[:10, :3], axis=-1))))
            amags.append(float(np.mean(np.linalg.norm(ch[:10, :3], axis=-1))))

            # Also check 1-step multi-noise dispersion (8 draws reusing single-batch KV)
            g2 = torch.Generator(device=device).manual_seed(999 + tid)
            n8 = torch.randn((8, cfg.chunk_size, cfg.max_action_dim), generator=g2, device=device, dtype=torch.float32)
            t1 = torch.ones((1,), device=device, dtype=torch.float32)
            x0_list = []
            for bi in range(8):
                vb = model.denoise_step(ppm, pkv, n8[bi:bi+1], t1)
                x0_list.append((n8[bi:bi+1] - vb)[0, :10, :3])
            x0_8 = torch.stack(x0_list, dim=0)
            vstds.append(float(x0_8.std(dim=0).mean().item()))

        row = {
            "err_cm": err_cm,
            "mean_curv": round(float(np.mean(curvs)), 5),
            "mean_vel1_std": round(float(np.mean(vstds)), 5),
            "mean_act_mag": round(float(np.mean(amags)), 5),
        }
        results.append(row)
        print(f"err={err_cm:+3d}cm | curv={row['mean_curv']:.5f} | vel1_std={row['mean_vel1_std']:.5f} | act_mag={row['mean_act_mag']:.5f}")

    out_p = "/root/autodl-tmp/vla_shared/exp_d5_proprio/landscape_smolvla_xy.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
