#!/usr/bin/env python3
"""2-min diagnostic on saved smolvla_pit_spatial_t04.pt:
1) Verify forward_velocity (use_cache=False) vs denoise_step (use_cache=True) numerical parity.
2) Evaluate saved PIT ckpt on SEEN Tasks 0..4 (clean, pos_8cm, grip_closed) vs Vanilla.
3) Measure action-chunk L2 drift on SEEN (T0-4) vs UNSEEN (T5-9) clean observations.
"""
import copy, math, os, time
import numpy as np
import torch

def quat2axisangle(q):
    q = np.clip(q, -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    return np.zeros(3, np.float32) if math.isclose(den, 0.0) else ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)

def main():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
    from lerobot.policies.factory import make_pre_post_processors
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    device = torch.device("cuda")
    mpath = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    teacher = SmolVLAPolicy.from_pretrained(mpath).to(device).float().eval()
    pre, post = make_pre_post_processors(teacher.config, pretrained_path=mpath)
    act_dim = int(teacher.config.output_features["action"].shape[0])

    student = copy.deepcopy(teacher).to(device).float().eval()
    sd = torch.load("/root/autodl-tmp/vla_shared/exp_d5_proprio/smolvla_pit_spatial_t04.pt", map_location=device)
    missing, unexpected = student.load_state_dict(sd, strict=False)
    print(f"Loaded PIT delta ckpt: keys={len(sd)}, unexpected={len(unexpected)}", flush=True)

    # 1) Parity check: use_cache=False (forward_velocity) vs use_cache=True (denoise_step)
    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    task0 = bench.get_task(0)
    bddl0 = os.path.join(get_libero_path("bddl_files"), task0.problem_folder, task0.bddl_file)
    env0 = OffScreenRenderEnv(bddl_file_name=bddl0, camera_heights=256, camera_widths=256)
    env0.seed(70000); env0.reset()
    obs0 = env0.set_init_state(bench.get_task_init_states(0)[0])
    for _ in range(10):
        obs0, _, _, _ = env0.step([0.0]*6 + [-1.0])
    env0.close()

    s0 = np.concatenate([obs0["robot0_eef_pos"], quat2axisangle(obs0["robot0_eef_quat"].copy()), obs0["robot0_gripper_qpos"]]).astype(np.float32)
    i1 = np.ascontiguousarray(obs0["agentview_image"][::-1, ::-1]).copy()
    i2 = np.ascontiguousarray(obs0["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
    raw = {
        "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
        "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
        "observation.state": torch.from_numpy(s0),
        "task": str(task0.language),
    }
    b = pre(raw)
    imgs, imasks = teacher.prepare_images(b)
    lt, lm = b["observation.language.tokens"], b["observation.language.attention_mask"]
    st = teacher.prepare_state(b)
    with torch.no_grad():
        pe, pp, pa = teacher.model.embed_prefix(imgs, imasks, lt, lm, st)
        t_vec = torch.tensor([0.7], device=device, dtype=torch.float32)
        g = torch.Generator(device=device).manual_seed(123)
        xt = torch.randn((1, teacher.config.chunk_size, teacher.config.max_action_dim), generator=g, device=device, dtype=torch.float32)
        # Path A: use_cache=False (training path)
        se, sp, sa = teacher.model.embed_suffix(xt, t_vec)
        pm = torch.cat([pp, sp], dim=1); am = torch.cat([pa, sa], dim=1)
        (_, sout_a), _ = teacher.model.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(pm, am), position_ids=torch.cumsum(pm, dim=1) - 1,
            past_key_values=None, inputs_embeds=[pe, se], use_cache=False)
        va = teacher.model.action_out_proj(sout_a[:, -teacher.config.chunk_size:].float())
        # Path B: use_cache=True (inference path)
        _, pkv = teacher.model.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(pp, pa), position_ids=torch.cumsum(pp, dim=1) - 1,
            past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
        vb = teacher.model.denoise_step(pp, pkv, xt, t_vec)
        print(f"[PARITY CHECK] train(use_cache=False) vs infer(use_cache=True) max_diff={(va - vb).abs().max().item():.3e}", flush=True)

    # 2) Quick eval on SEEN Tasks 0..4 (2 eps/task = 10 eps) for clean, pos_8cm, grip_closed
    def eval_quick(pol, tids, mode):
        succ, n = 0, 0
        drifts = []
        for tid in tids:
            task = bench.get_task(tid)
            inits = bench.get_task_init_states(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            try:
                for ep in range(2):
                    ep_seed = 70000 + tid * 100 + ep
                    env.seed(ep_seed); env.reset()
                    obs = env.set_init_state(inits[ep % len(inits)])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0]*6 + [-1.0])
                    q, ci, done = [], 0, False
                    for t in range(240):
                        if not q:
                            s = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]]).astype(np.float32)
                            sf = s.copy()
                            if mode == "pos_8cm": sf[0] += 0.08; sf[1] -= 0.08
                            elif mode == "grip_closed": sf[6] = 0.0; sf[7] = 0.0
                            im1 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
                            im2 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
                            rw = {"observation.images.image": torch.from_numpy(im1).permute(2,0,1).float()/255.0,
                                  "observation.images.image2": torch.from_numpy(im2).permute(2,0,1).float()/255.0,
                                  "observation.state": torch.from_numpy(sf), "task": str(task.language)}
                            bb = pre(rw)
                            ims, imks = pol.prepare_images(bb)
                            with torch.no_grad():
                                gg = torch.Generator(device=device).manual_seed(ep_seed*100+ci)
                                nz = torch.randn((1, pol.config.chunk_size, pol.config.max_action_dim), generator=gg, device=device, dtype=torch.float32)
                                act = pol.model.sample_actions(ims, imks, bb["observation.language.tokens"], bb["observation.language.attention_mask"], pol.prepare_state(bb), noise=nz)
                                ch = post(act[0, :, :act_dim]).cpu().numpy()
                                if ci == 0 and pol is student and mode == "clean":
                                    gg2 = torch.Generator(device=device).manual_seed(ep_seed*100+ci)
                                    nz2 = torch.randn((1, pol.config.chunk_size, pol.config.max_action_dim), generator=gg2, device=device, dtype=torch.float32)
                                    act_t = teacher.model.sample_actions(ims, imks, bb["observation.language.tokens"], bb["observation.language.attention_mask"], teacher.prepare_state(bb), noise=nz2)
                                    ch_t = post(act_t[0, :, :act_dim]).cpu().numpy()
                                    drifts.append(float(np.linalg.norm(ch[:10, :6] - ch_t[:10, :6], axis=-1).mean()))
                            ci += 1; q = list(ch[:10])
                        obs, _, done, _ = env.step(q.pop(0).tolist())
                        if done: break
                    succ += int(done); n += 1
            finally:
                env.close()
        return round(100.0*succ/n, 1), succ, n, (round(float(np.mean(drifts)), 4) if drifts else None)

    for label, tids in (("SEEN T0-4", [0,1,2,3,4]), ("UNSEEN T5-9", [5,6,7,8,9])):
        for mode in ("clean", "pos_8cm", "grip_closed"):
            if label == "UNSEEN T5-9" and mode != "clean":
                continue
            st_sr = eval_quick(student, tids, mode)
            te_sr = eval_quick(teacher, tids, mode)
            print(f"[{label:11s} | {mode:11s}] Vanilla={te_sr[0]:5.1f}% ({te_sr[1]}/{te_sr[2]}) -> PIT={st_sr[0]:5.1f}% ({st_sr[1]}/{st_sr[2]}) | t0_drift={st_sr[3]}", flush=True)

if __name__ == "__main__":
    main()
