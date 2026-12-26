"""Addendum unit test for AR109-05 Part 0 Section 2:
Distinguishes:
  (A) Exact off-by-1 buffer alignment using stored collection-time (stoch, deter):
      asserts max |log_pi(data['action'][:, 1:] | get_feat(data['stoch'][:, :-1], data['deter'][:, :-1])) - data['log_prob_mu'][:, :-1]| < 1e-5
  (B) Stochastic-latent z_t resampling distortion when re-running rssm.observe on FROZEN weights
      (a genuine RSSM structural artifact where w_t != 1 even when pi == mu identically).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
R2D_ROOT = Path(os.environ.get("R2DREAMER_ROOT", "/root/qll/ar-exp/AR109-02/r2dreamer"))
sys.path.insert(0, str(R2D_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import buffer as buffer_mod
import dreamer as dreamer_mod
import tools

from dr_repval_core import act_with_logprob, compute_importance_weights, patch_r2dreamer_fp32
from run_part0_dr_repval_checks import load_r2d_config, make_env, obs_to_tensordict


def main():
    t0 = time.perf_counter()
    fp32_info = patch_r2dreamer_fp32(dreamer_mod)
    device = torch.device("cuda:0")
    seed = 101
    out = {}

    for suite, task, task_name in [
        ("atari", "seaquest", "atari_seaquest"),
        ("atari", "breakout", "atari_breakout"),
        ("crafter", "reward", "crafter_reward"),
    ]:
        tools.set_seed_everywhere(seed)
        cfg = load_r2d_config(suite, task_name, rep_loss="r2dreamer", seed=seed, buffer_max_size=10000)
        cfg.buffer.batch_size = 4
        cfg.buffer.batch_length = 32
        env, _ = make_env(suite, task, seed=seed)
        agent = dreamer_mod.Dreamer(cfg.model, env.observation_space, env.action_space).to(device)
        with torch.no_grad():
            agent.actor.last.weight.mul_(50.0)
            agent.actor.last.bias.copy_(torch.linspace(-1.5, 1.5, agent.actor.last.bias.numel(), device=device))
        agent.clone_and_freeze()
        agent.eval()
        buf = buffer_mod.Buffer(cfg.buffer)

        agent_state = agent.get_initial_state(1)
        obs = env.reset()
        reward = 0.0
        ep_id = torch.tensor([0], dtype=torch.int32, device=device)

        for k in range(420):
            td = obs_to_tensordict(obs, reward, device)
            act, agent_state, log_prob_mu, _ = act_with_logprob(agent, td, agent_state, eval=False)
            is_last_flag = bool(obs["is_last"]) or ((k > 0) and (k % 20 == 19))
            td_store = td.clone()
            td_store["is_last"] = torch.tensor([[is_last_flag]], dtype=torch.bool, device=device)
            td_store["action"] = act * (0.0 if is_last_flag else 1.0)
            td_store["log_prob_mu"] = log_prob_mu.unsqueeze(-1)
            td_store["collect_step"] = torch.tensor([[float(k)]], dtype=torch.float32, device=device)
            td_store["stoch"] = agent_state["stoch"]
            td_store["deter"] = agent_state["deter"]
            td_store["episode"] = ep_id
            buf.add_transition(td_store.detach().cpu())
            if is_last_flag:
                obs = env.reset()
                reward = 0.0
            else:
                obs, reward, _, _ = env.step(act[0].cpu().numpy())

        env_res = {}
        for batch_kind, prefer_online in [("online", True), ("replay", False)]:
            data, _, initial = buf.sample(prefer_online=prefer_online)
            p_data = agent.preprocess(data.clone())
            with torch.no_grad():
                # (A) Stored collection-time (stoch, deter) -> tests EXACT buffer off-by-1 alignment
                feat_stored = agent._frozen_rssm.get_feat(p_data["stoch"], p_data["deter"])
                actor_stored = agent._frozen_actor(feat_stored[:, :-1])
                iw_stored = compute_importance_weights(
                    actor_stored, p_data["action"][:, 1:], p_data["log_prob_mu"][:, :-1],
                    p_data["is_last"], p_data["is_first"], rho_bar=1.0, lamb=agent.lamb,
                )
                vm = iw_stored["valid_t"].squeeze(-1) > 0.5
                stored_err = float((iw_stored["log_pi"].squeeze(-1)[vm] - iw_stored["log_mu"].squeeze(-1)[vm]).abs().max().item())
                # Deliberate off-by-1 bug on stored feat
                wrong_act = p_data["action"][:, :-1]
                wvm = vm & (wrong_act.sum(dim=-1) > 0.5)
                wrong_lp = (wrong_act * actor_stored.logits.to(torch.float32)).sum(dim=-1)
                stored_offby1_bug_err = float((wrong_lp[wvm] - iw_stored["log_mu"].squeeze(-1)[wvm]).abs().max().item())

                # (B) Re-sampled posterior via rssm.observe on IDENTICAL frozen weights
                embed = agent._frozen_encoder(p_data)
                post_st, post_dt, _ = agent._frozen_rssm.observe(embed, p_data["action"], initial, p_data["is_first"])
                feat_resamp = agent._frozen_rssm.get_feat(post_st, post_dt)
                actor_resamp = agent._frozen_actor(feat_resamp[:, :-1])
                iw_resamp = compute_importance_weights(
                    actor_resamp, p_data["action"][:, 1:], p_data["log_prob_mu"][:, :-1],
                    p_data["is_last"], p_data["is_first"], rho_bar=1.0, lamb=agent.lamb,
                )
                resamp_err = float((iw_resamp["log_pi"].squeeze(-1)[vm] - iw_resamp["log_mu"].squeeze(-1)[vm]).abs().max().item())
                resamp_w = iw_resamp["w"].squeeze(-1)[vm]
                resamp_rho = iw_resamp["rho"].squeeze(-1)[vm]

                env_res[batch_kind] = {
                    "stored_latent_aligned_max_abs_logprob_err": stored_err,
                    "stored_latent_pass_lt_1e5": bool(stored_err < 1e-5),
                    "stored_latent_deliberate_offby1_bug_max_err": stored_offby1_bug_err,
                    "resampled_posterior_frozen_weights_max_abs_logprob_err": resamp_err,
                    "resampled_posterior_frozen_weights_w_min": float(resamp_w.min().item()),
                    "resampled_posterior_frozen_weights_w_max": float(resamp_w.max().item()),
                    "resampled_posterior_frozen_weights_rho_mean": float(resamp_rho.mean().item()),
                }
        out[task_name] = env_res
        env.close()

    pass_stored = all(b["stored_latent_pass_lt_1e5"] for e in out.values() for b in e.values())
    payload = {
        "meta": {
            "idea_id": "AR109-05",
            "stage": "part0_stored_latent_alignment_addendum",
            "probe_seed": seed,
            "gpu_name": torch.cuda.get_device_name(0),
            "fp32_policy": fp32_info,
            "wall_clock_s": float(time.perf_counter() - t0),
        },
        "per_env": out,
        "pass_stored_latent_alignment_lt_1e5": bool(pass_stored),
    }
    out_path = Path(sys.argv[1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
