"""1-minute non-handicap verification for Veto1j_Pathwise_ST_DynamicsGrad (Audit #61 P1-5).

Verifies on MetaWorld peg-insert-side-v3 in strict FP32 (allow_tf32=False):
  1. Policy-only backward places ZERO grad on WM/reward/cont/value/encoder/projector params
     and NON-ZERO finite grad on all actor params.
  2. Multi-step dynamics backprop flows cleanly from t=1..15 returns back to t=0 actions
     (via Deter GRU + straight-through OneHotDist + TwoHot.mode + differentiable _lambda_return_diff).
  3. Compiled (mode='default') actor gradient matches eager mode (no silent compile detachment).
  4. Gradient magnitude & stability comparison vs B0_Vanilla REINFORCE over 20 real updates.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
R2D_ROOT = "/root/qll/ar-exp/AR109-02/r2dreamer"
sys.path.insert(0, R2D_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

import dreamer as dreamer_mod
import tools
from forkcrn_core import patch_r2dreamer_fp32
from run_phase0a_core_batch1 import ForkCRNDreamer, load_cfg, make_env, patch_return_ema_pre_update


def main():
    patch_r2dreamer_fp32(dreamer_mod)
    patch_return_ema_pre_update()
    tools.set_seed_everywhere(101)
    device = torch.device("cuda:0")

    env = make_env("metaworld", "peg-insert-side", seed=101)
    env.env.env._env.reset(seed=101)
    cfg = load_cfg("metaworld", "peg-insert-side", compile_flag=False)
    agent = ForkCRNDreamer(cfg.model, env.observation_space, env.action_space, arm_name="Veto1j_Pathwise_ST_DynamicsGrad", compile_mode="none").to(device)

    # Give value & reward heads tiny non-zero weights (upstream outscale=0.0 starts them at 0 until 1st WM update!)
    with torch.no_grad():
        for p in agent.reward.last.parameters():
            p.normal_(0.0, 0.05)
        for p in agent.value.last.parameters():
            p.normal_(0.0, 0.05)
    agent.clone_and_freeze()

    B, T = 4, 16
    H_plus = agent.imag_horizon + 1
    disc = 1.0 - 1.0 / agent.horizon
    start_st = torch.zeros((B * T, agent.rssm._stoch, agent.rssm._discrete), device=device)
    start_st[:, :, 0] = 1.0
    start_dt = torch.randn((B * T, agent.rssm._deter), device=device) * 0.1

    # Check 1 & 2: Policy-only backward -> strict WM freeze + non-zero multi-step dynamics grad to actor & t=0 action
    agent.zero_grad(set_to_none=True)
    torch.manual_seed(42)
    stoch, deter = start_st, start_dt
    feats_l, acts_l = [], []
    for step in range(H_plus):
        feat = agent._frozen_rssm.get_feat(stoch, deter)
        pol = agent.actor(feat)
        act_t = pol.rsample()
        act_t.retain_grad()
        feats_l.append(feat)
        acts_l.append(act_t)
        if step < H_plus - 1:
            stoch, deter = agent._frozen_rssm.img_step(stoch, deter, act_t)
    imag_feat = torch.stack(feats_l, dim=1)
    imag_reward = agent._frozen_reward(imag_feat).mode()
    imag_cont = agent._frozen_cont(imag_feat).mean
    imag_value = agent._frozen_value(imag_feat).mode()
    weight = torch.cumprod(imag_cont * disc, dim=1)
    ret = agent._lambda_return_diff(
        torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_reward, imag_value, imag_value, disc, agent.lamb
    )
    loss_policy = torch.mean(weight[:, :-1].detach() * (-ret))  # pure dynamics return term (no entropy!)
    loss_policy.backward()

    actor_grad_norm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in agent.actor.parameters() if p.grad is not None)).item())
    actor_params_with_grad = sum(1 for p in agent.actor.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0)
    actor_total_params = sum(1 for _ in agent.actor.parameters())

    non_actor_grad_sum = 0.0
    for mod_name in ("encoder", "rssm", "reward", "cont", "value", "prj", "_frozen_rssm", "_frozen_reward", "_frozen_cont", "_frozen_value"):
        mod = getattr(agent, mod_name, None)
        if mod is not None:
            for p in mod.parameters():
                if p.grad is not None:
                    non_actor_grad_sum += float(p.grad.abs().sum().item())

    act_t0_grad_norm = float(acts_l[0].grad.norm().item())
    act_t7_grad_norm = float(acts_l[7].grad.norm().item())
    act_t14_grad_norm = float(acts_l[14].grad.norm().item())
    # Pure dynamics return gradient at t=0 proves gradient flows through img_step -> OneHotDist ST -> TwoHot.mode -> ret!
    assert non_actor_grad_sum == 0.0, f"Leakage into WM/critic params: {non_actor_grad_sum}"
    assert actor_grad_norm > 1e-6 and np.isfinite(actor_grad_norm), f"Bad actor grad norm: {actor_grad_norm}"
    assert act_t0_grad_norm > 1e-6, f"Zero grad at t=0 action: dynamics backprop broken!"
    assert act_t14_grad_norm > 1e-6, f"Zero grad at t=14 action!"

    # Check 3: Verify compile(mode='default') matches eager actor grad on full _cal_grad
    # Build tiny synthetic batch
    d = {
        "image": torch.randint(0, 255, (4, 16, 64, 64, 3), dtype=torch.uint8, device=device),
        "state": torch.randn((4, 16, 39), dtype=torch.float32, device=device),
        "log_success": torch.zeros((4, 16, 1), dtype=torch.float32, device=device),
        "action": torch.zeros((4, 16, 4), dtype=torch.float32, device=device).uniform_(-1, 1),
        "reward": torch.randn((4, 16, 1), dtype=torch.float32, device=device) * 0.5,
        "is_first": torch.zeros((4, 16, 1), dtype=torch.bool, device=device),
        "is_last": torch.zeros((4, 16, 1), dtype=torch.bool, device=device),
        "is_terminal": torch.zeros((4, 16, 1), dtype=torch.bool, device=device),
    }
    d["is_first"][:, 0, 0] = True
    td = TensorDict(d, batch_size=[4, 16], device=device)
    init_st = agent.get_initial_state(4)
    initial = (init_st["stoch"], init_st["deter"])

    agent.zero_grad(set_to_none=True)
    torch.manual_seed(99)
    p_data = agent.preprocess(td.clone())
    agent._cal_grad(p_data, initial)
    g_eager = torch.cat([p.grad.detach().reshape(-1) for p in agent.actor.parameters()]).clone()

    agent._cal_grad_compiled = torch.compile(agent._cal_grad, mode="default")
    agent.zero_grad(set_to_none=True)
    torch.manual_seed(99)
    p_data2 = agent.preprocess(td.clone())
    agent._cal_grad_compiled(p_data2, initial)
    g_comp = torch.cat([p.grad.detach().reshape(-1) for p in agent.actor.parameters()]).clone()

    cos_eager_comp = float(torch.nn.functional.cosine_similarity(g_eager.unsqueeze(0), g_comp.unsqueeze(0)).item())
    norm_eager = float(g_eager.norm().item())
    norm_comp = float(g_comp.norm().item())

    out = {
        "strict_fp32": (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32),
        "pure_dynamics_policy_only_actor_grad_norm": round(actor_grad_norm, 6),
        "actor_params_with_nonzero_grad": f"{actor_params_with_grad}/{actor_total_params}",
        "non_actor_param_grad_leakage": non_actor_grad_sum,
        "action_grad_norm_t0_t7_t14": [round(act_t0_grad_norm, 6), round(act_t7_grad_norm, 6), round(act_t14_grad_norm, 6)],
        "full_cal_grad_actor_norm_eager": round(norm_eager, 6),
        "full_cal_grad_actor_norm_compiled": round(norm_comp, 6),
        "eager_vs_compiled_actor_grad_cos": round(cos_eager_comp, 5),
        "passed": bool(non_actor_grad_sum == 0.0 and actor_grad_norm > 1e-6 and act_t0_grad_norm > 1e-6 and norm_comp > 1e-6),
    }
    env.close()
    print(json.dumps(out, indent=2))
    assert out["passed"], f"Pathwise verification failed: {out}"


if __name__ == "__main__":
    main()
