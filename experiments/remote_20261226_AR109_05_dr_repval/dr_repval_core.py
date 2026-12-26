"""Core DR-RepVal (AR109-05) utilities: Doubly-Robust Boot-Anchored V-Trace for
off-policy experience replay value learning in NM512/r2dreamer (DreamerV3 & R2-Dreamer).

Incorporates External Review #88 P0-1..P0-6 + P1 patches:
- Strict torch.float32 (COMPUTE_DTYPE = torch.float32, allow_tf32 = False)
- P0-2: Unbiased Stratified Top-K + 1 Tail Sample + action-independent fixed time stride
  (zero clipping bias in Theorem 1, exact Delta(s) invariance in Theorem 2, <=1.05x-1.08x FP32 wall-clock)
- P0-3: Strict episode-boundary mask valid_t = (1 - is_last[:, t]) * (1 - is_first[:, t+1])
  clearing rho_t, c_t, and delta_t to prevent trainer.py:L169 zero-action contamination;
  locked V_bar = _frozen_value (matching imag_value in dreamer.py:L498) with slow_value ablation switch
- P0-4: Complete non-strawman steelman suite (faithful 75%-recent arXiv:2611.19969,
  uniform 2611.19969 ablation, 2-line Veto1e_RecentOnly_RepVal, Veto1f_BootVTrace_Recent)
- P1: Soft deterministic prior expectation vs hard-mode one-hot switch for correlation audit
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tensordict import TensorDict

import distributions as dists
from tools import to_f32


# ---------------------------------------------------------------------------
# Strict FP32 & Engineering Assertions (G8 / G12)
# ---------------------------------------------------------------------------

def enforce_strict_fp32() -> Dict[str, Any]:
    """Enforce G12 strict FP32 policy (no TF32, no bf16/fp16)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    assert not torch.backends.cuda.matmul.allow_tf32, "matmul allow_tf32 must be False"
    assert not torch.backends.cudnn.allow_tf32, "cudnn allow_tf32 must be False"
    return {
        "dtype": "torch.float32",
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
    }


def patch_r2dreamer_fp32(dreamer_module) -> Dict[str, Any]:
    """Override NM512/r2dreamer COMPUTE_DTYPE from bfloat16 to float32."""
    info = enforce_strict_fp32()
    dreamer_module.COMPUTE_DTYPE = torch.float32
    assert dreamer_module.COMPUTE_DTYPE == torch.float32
    info["r2dreamer_compute_dtype"] = str(dreamer_module.COMPUTE_DTYPE)
    return info


def assert_zero_t0_leakage(obs_by_arm: Dict[str, np.ndarray], atol: float = 1e-6) -> float:
    """Assert all arms start from identical t=0 observations on the same seed."""
    keys = list(obs_by_arm.keys())
    assert len(keys) >= 2, "Need >=2 arms to verify zero t=0 leakage"
    ref = np.asarray(obs_by_arm[keys[0]], dtype=np.float64)
    max_diff = 0.0
    for k in keys[1:]:
        cur = np.asarray(obs_by_arm[k], dtype=np.float64)
        assert cur.shape == ref.shape, f"t=0 shape mismatch {k}: {cur.shape} vs {ref.shape}"
        diff = float(np.max(np.abs(cur - ref)))
        max_diff = max(max_diff, diff)
        assert diff <= atol, f"t=0 leakage between {keys[0]} and {k}: max_diff={diff} > {atol}"
    return max_diff


def assert_arm_parity(arm_configs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Assert 5-key environment & action parity across all compared arms (G8)."""
    required_keys = ("action_dim", "obs_dim", "max_steps", "action_limit", "control_hz")
    arms = list(arm_configs.keys())
    assert len(arms) >= 2, "Need >=2 arms for parity assertion"
    ref = arm_configs[arms[0]]
    for rk in required_keys:
        assert rk in ref, f"Missing required parity key '{rk}' in {arms[0]}"
    for arm in arms[1:]:
        cur = arm_configs[arm]
        for rk in required_keys:
            assert rk in cur, f"Missing required parity key '{rk}' in {arm}"
            assert cur[rk] == ref[rk], f"Parity mismatch on '{rk}': {arms[0]}={ref[rk]} vs {arm}={cur[rk]}"
    return {rk: ref[rk] for rk in required_keys}


# ---------------------------------------------------------------------------
# Behavior Log-Prob Recording at Collection Time
# ---------------------------------------------------------------------------

@torch.no_grad()
def act_with_logprob(agent, obs: TensorDict, state: TensorDict, eval: bool = False):
    """Exact NM512/r2dreamer Dreamer._act plus scalar behavior log_prob_mu and full mu_probs.

    Strictly matches dreamer.py:L231-248 under torch.float32.
    """
    torch.compiler.cudagraph_mark_step_begin()
    p_obs = agent.preprocess(obs.clone())
    embed = agent._frozen_encoder(p_obs)
    prev_stoch = state["stoch"]
    prev_deter = state["deter"]
    prev_action = state["prev_action"]
    stoch, deter, _ = agent._frozen_rssm.obs_step(
        prev_stoch, prev_deter, prev_action, embed, obs["is_first"]
    )
    feat = agent._frozen_rssm.get_feat(stoch, deter)
    action_dist = agent._frozen_actor(feat)
    action = action_dist.mode if eval else action_dist.rsample()
    log_prob = action_dist.log_prob(action).to(torch.float32)  # (B,)
    mu_probs = torch.softmax(action_dist.logits.to(torch.float32), dim=-1)  # (B, A)
    next_state = TensorDict(
        {"stoch": stoch, "deter": deter, "prev_action": action},
        batch_size=state.batch_size,
    )
    return action, next_state, log_prob, mu_probs


# ---------------------------------------------------------------------------
# Cached 1-Step Deterministic-Prior World-Model Advantage Control Variate
# ---------------------------------------------------------------------------

@torch.no_grad()
def _cached_deter_multi_action(
    deter_net,
    stoch: torch.Tensor,
    deter: torch.Tensor,
    action_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Evaluate Deter block-GRU for M discrete one-hot actions per state while caching x0, x1, and x2_table."""
    N, D = deter.shape
    device = deter.device
    dtype = deter.dtype
    act_dim = deter_net._dyn_in2[0].in_features
    blocks = deter_net.blocks

    stoch_flat = stoch.reshape(N, -1)
    x0 = deter_net._dyn_in0(deter)          # (N, U)
    x1 = deter_net._dyn_in1(stoch_flat)     # (N, U)
    x01 = torch.cat([x0, x1], dim=-1)       # (N, 2*U)
    deter_blk = deter_net.flat2group(deter) # (N, G, D/G)

    eye_a = torch.eye(act_dim, device=device, dtype=dtype)
    x2_table = deter_net._dyn_in2(eye_a)    # (A, U)

    if action_indices is None:
        M = act_dim
        x2 = x2_table.unsqueeze(0).expand(N, M, -1)
    else:
        M = action_indices.shape[1]
        x2 = x2_table[action_indices]       # (N, M, U)

    x01_exp = x01.unsqueeze(1).expand(N, M, -1)
    x_in = torch.cat([x01_exp, x2], dim=-1)
    x_in = x_in.unsqueeze(-2).expand(N, M, blocks, -1)
    deter_blk_exp = deter_blk.unsqueeze(1).expand(N, M, blocks, -1)

    x = torch.cat([deter_blk_exp, x_in], dim=-1).reshape(N * M, -1)
    x = deter_net._dyn_hid(x)
    x = deter_net._dyn_gru(x)

    gates = torch.chunk(deter_net.flat2group(x), 3, dim=-1)
    reset, cand, update = (deter_net.group2flat(g) for g in gates)
    reset = torch.sigmoid(reset)
    cand = torch.tanh(reset * cand)
    update = torch.sigmoid(update - 1.0)

    deter_exp = deter.unsqueeze(1).expand(N, M, D).reshape(N * M, D)
    next_deter = update * cand + (1.0 - update) * deter_exp
    return next_deter.reshape(N, M, D)


@torch.no_grad()
def _eval_qhat_from_next_deter(
    agent,
    next_deter: torch.Tensor,
    disc: float,
    value_head: str = "frozen_value",
    prior_mode: str = "soft",
) -> torch.Tensor:
    """Compute 1-step Q_hat(s, a) = r_hat + disc * c_hat * V_bar(s'_hat).

    Args:
        value_head: 'frozen_value' (locked default, matches dreamer.py:L498 imag_value)
                    or 'frozen_slow_value' (ablation)
        prior_mode: 'soft' (deterministic prior expectation E[p(z|h')])
                    or 'hard_mode' (deterministic one-hot argmax, P1 diagnostic)
    """
    N, M, D = next_deter.shape
    nd_flat = next_deter.reshape(N * M, D)
    prior_logit = agent._frozen_rssm._img_net(nd_flat)  # (N*M, S, K_cat)
    prior_logp = dists.unimix_logits(prior_logit, agent._frozen_rssm._unimix_ratio)
    if prior_mode == "soft":
        prior_z = torch.softmax(prior_logp, dim=-1)
    elif prior_mode == "hard_mode":
        idx = torch.argmax(prior_logp, dim=-1)
        prior_z = F.one_hot(idx, prior_logp.shape[-1]).to(torch.float32)
    else:
        raise ValueError(f"Unknown prior_mode: {prior_mode}")

    next_feat = agent._frozen_rssm.get_feat(prior_z, nd_flat)
    r_hat = agent._frozen_reward(next_feat).mode().squeeze(-1)
    c_hat = agent._frozen_cont(next_feat).mean.squeeze(-1)
    if value_head == "frozen_value":
        v_hat = agent._frozen_value(next_feat).mode().squeeze(-1)
    elif value_head == "frozen_slow_value":
        v_hat = agent._frozen_slow_value(next_feat).mode().squeeze(-1)
    else:
        raise ValueError(f"Unknown value_head: {value_head}")
    return (r_hat + disc * c_hat * v_hat).reshape(N, M)


@torch.no_grad()
def compute_onestep_wm_qhat_all_actions(
    agent,
    stoch: torch.Tensor,
    deter: torch.Tensor,
    disc: float,
    value_head: str = "frozen_value",
    prior_mode: str = "soft",
) -> torch.Tensor:
    """Evaluate 1-step Q_hat(s, a) for ALL discrete actions a in {0..|A|-1}.

    Args:
        stoch: (N, S, K_cat), deter: (N, D)
    Returns:
        q_all: (N, A) float32
    """
    next_deter = _cached_deter_multi_action(
        agent._frozen_rssm._deter_net, stoch, deter, action_indices=None
    )
    return _eval_qhat_from_next_deter(agent, next_deter, disc, value_head=value_head, prior_mode=prior_mode)


@torch.no_grad()
def compute_onestep_wm_advantage_cv(
    agent,
    post_stoch: torch.Tensor,
    post_deter: torch.Tensor,
    act_mu: torch.Tensor,
    pi_probs: torch.Tensor,
    disc: float,
    mode: str = "strat_topk_tail",
    topk: int = 2,
    cv_stride: int = 1,
    value_head: str = "frozen_value",
    prior_mode: str = "soft",
    imag_q1_step0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute 1-step world-model action-advantage control variate A_hat(s_t, a_t^mu).

    Modes:
        - 'exact_cached': all |A| actions (exact E_pi[A_hat] == 0)
        - 'strat_topk_tail' (P0-2 primary): Unbiased Stratified Top-K + 1 independent Tail Sample:
              V_strat = sum_{a in TopK} pi(a|s) Q_hat(s,a) + (1 - P_TopK) Q_hat(s, a_tail)
              A_strat(s, a_mu) = Q_hat(s, a_mu) - V_strat
          Exact zero bias in Theorem 1 (E_{a_tail}[A_strat] == A_hat for every action) and
          exact Delta(s) invariance in Theorem 2 (weights sum to 1 identically).
        - 'k1_reuse': 1-sample reuse ablation from step-1 of _imagine.

    Action-independent fixed time stride `cv_stride` (e.g. 2 => compute on t % 2 == 0,
    set 0 on odd t; NEVER gated on rho_t or a_mu!).
    """
    B, Tm1, A = act_mu.shape
    device = act_mu.device
    stride = max(int(cv_stride), 1)
    if stride > 1:
        t_idx = torch.arange(0, Tm1, stride, device=device)
        st_in = post_stoch[:, t_idx]
        dt_in = post_deter[:, t_idx]
        act_in = act_mu[:, t_idx]
        pi_in = pi_probs[:, t_idx]
        iq_in = imag_q1_step0[:, t_idx] if imag_q1_step0 is not None else None
        T_sub = int(t_idx.shape[0])
    else:
        t_idx = None
        st_in = post_stoch
        dt_in = post_deter
        act_in = act_mu
        pi_in = pi_probs
        iq_in = imag_q1_step0
        T_sub = Tm1

    N = B * T_sub
    stoch_flat = st_in.reshape(N, *st_in.shape[2:])
    deter_flat = dt_in.reshape(N, dt_in.shape[-1])
    pi_flat = pi_in.reshape(N, A)
    act_idx = torch.argmax(act_in.reshape(N, A), dim=-1)  # (N,)
    stats: Dict[str, float] = {"cv_stride": float(stride)}

    if mode == "exact_cached" or (mode == "strat_topk_tail" and (topk + 2 >= A)):
        q_all = compute_onestep_wm_qhat_all_actions(
            agent, stoch_flat, deter_flat, disc, value_head=value_head, prior_mode=prior_mode
        )  # (N, A)
        v_hat = (pi_flat * q_all).sum(dim=-1)
        q_mu = q_all.gather(1, act_idx.unsqueeze(1)).squeeze(1)
        adv_flat = q_mu - v_hat
        pi_mean_adv = (pi_flat * (q_all - v_hat.unsqueeze(-1))).sum(dim=-1).abs().max().item()
        stats["max_abs_Epi_Ahat"] = float(pi_mean_adv)
        stats["topk_mass_mean"] = 1.0
        stats["qhat_std"] = float(q_all.std().item())

    elif mode == "strat_topk_tail":
        K = min(int(topk), A - 1)
        topk_p, topk_idx = torch.topk(pi_flat, k=K, dim=-1)  # (N, K)
        # Residual tail probabilities over A \ S_K
        tail_p = pi_flat.clone()
        tail_p.scatter_(1, topk_idx, 0.0)
        p_tail = tail_p.sum(dim=-1, keepdim=True)  # (N, 1), equals 1 - sum(topk_p)
        # Safe normalization (if p_tail == 0, weight is 0 so dummy sample contributes 0)
        safe_tail_probs = torch.where(
            p_tail > 1e-12,
            tail_p / p_tail.clamp_min(1e-12),
            torch.full_like(tail_p, 1.0 / float(A)),
        )
        tail_idx = torch.multinomial(safe_tail_probs, num_samples=1)  # (N, 1), independent of act_idx!

        # Static shape (N, K + 2): [top_1..top_K, a_tail, a_mu]
        cand_idx = torch.cat([topk_idx, tail_idx, act_idx.unsqueeze(1)], dim=-1)
        next_deter = _cached_deter_multi_action(
            agent._frozen_rssm._deter_net, stoch_flat, deter_flat, action_indices=cand_idx
        )
        q_cand = _eval_qhat_from_next_deter(
            agent, next_deter, disc, value_head=value_head, prior_mode=prior_mode
        )  # (N, K + 2)
        q_topk = q_cand[:, :K]
        q_tail = q_cand[:, K]
        q_mu = q_cand[:, K + 1]
        v_strat = (topk_p * q_topk).sum(dim=-1) + p_tail.squeeze(-1) * q_tail
        adv_flat = q_mu - v_strat

        stats["topk_mass_mean"] = float(topk_p.sum(dim=-1).mean().item())
        stats["tail_mass_mean"] = float(p_tail.mean().item())
        stats["qhat_std"] = float(q_cand.std().item())

    elif mode == "k1_reuse":
        assert iq_in is not None, "k1_reuse requires imag_q1_step0"
        next_deter_mu = agent._frozen_rssm._deter_net(stoch_flat, deter_flat, act_in.reshape(N, A))
        next_stoch_mu, _ = agent._frozen_rssm.prior(next_deter_mu)
        next_feat_mu = agent._frozen_rssm.get_feat(next_stoch_mu, next_deter_mu)
        r_mu = agent._frozen_reward(next_feat_mu).mode().squeeze(-1)
        c_mu = agent._frozen_cont(next_feat_mu).mean.squeeze(-1)
        v_mu = (
            agent._frozen_value(next_feat_mu).mode().squeeze(-1)
            if value_head == "frozen_value"
            else agent._frozen_slow_value(next_feat_mu).mode().squeeze(-1)
        )
        q_mu = r_mu + disc * c_mu * v_mu
        adv_flat = q_mu - iq_in.reshape(N)
        stats["qhat_std"] = float(q_mu.std().item())

    else:
        raise ValueError(f"Unknown CV mode: {mode}")

    adv_sub = adv_flat.reshape(B, T_sub, 1)
    if stride > 1:
        adv_out = torch.zeros(B, Tm1, 1, device=device, dtype=torch.float32)
        adv_out[:, t_idx, :] = adv_sub
        return adv_out, stats
    return adv_sub, stats


# ---------------------------------------------------------------------------
# Replay Value Return & V-Trace / DR-RepVal Target Operators (P0-3 Hardened)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_importance_weights(
    actor_dist,
    act_mu: torch.Tensor,
    log_prob_mu: torch.Tensor,
    last: torch.Tensor,
    is_first: torch.Tensor,
    rho_bar: float = 1.0,
    lamb: float = 0.95,
) -> Dict[str, torch.Tensor]:
    """Compute exact aligned log_pi, importance ratio w_t, and P0-3 episode-boundary-safe rho_t, c_t.

    P0-3 Hardening (trainer.py:L169 zero-action contamination fix):
        valid_t = (1 - is_last[:, t]) * (1 - is_first[:, t+1])
        Clears rho_t, c_t, and delta_t on every episode boundary so zeroed actions never produce
        spurious log_prob(0)=0 / inflated w_t or cross-episode leakage.
    """
    if log_prob_mu.dim() == 3:
        log_mu = log_prob_mu.squeeze(-1)
    else:
        log_mu = log_prob_mu
    log_mu = to_f32(log_mu)

    not_last_t = (1.0 - to_f32(last[:, :-1])).squeeze(-1)          # (B, T-1)
    not_first_next = (1.0 - to_f32(is_first[:, 1:])).squeeze(-1)   # (B, T-1)
    valid_t = not_last_t * not_first_next                          # (B, T-1), P0-3 exact mask!
    non_last_next = (1.0 - to_f32(last[:, 1:])).squeeze(-1)        # (B, T-1)

    # Safe one-hot on episode boundaries where trainer.py:L169 zeroed act_mu
    dummy_oh = torch.zeros_like(act_mu)
    dummy_oh[..., 0] = 1.0
    is_valid_oh = (act_mu.sum(dim=-1, keepdim=True) > 0.5) & (valid_t.unsqueeze(-1) > 0.5)
    safe_act = torch.where(is_valid_oh, act_mu, dummy_oh)

    log_probs_all = actor_dist.logits.to(torch.float32)            # (B, T-1, A)
    pi_probs = torch.softmax(log_probs_all, dim=-1)                # (B, T-1, A)
    log_pi = (safe_act * log_probs_all).sum(dim=-1)                # (B, T-1)

    log_w = torch.clamp(log_pi - log_mu, min=-20.0, max=20.0)
    w_raw = torch.exp(log_w)
    w = w_raw * valid_t
    rho = torch.clamp(w_raw, max=float(rho_bar)) * valid_t
    c = (float(lamb) * torch.clamp(w_raw, max=1.0)) * valid_t * non_last_next

    return {
        "valid_t": valid_t.unsqueeze(-1),
        "non_last_next": non_last_next.unsqueeze(-1),
        "log_pi": log_pi.unsqueeze(-1),
        "log_mu": log_mu.unsqueeze(-1),
        "log_w": (log_w * valid_t).unsqueeze(-1),
        "w": w.unsqueeze(-1),
        "rho": rho.unsqueeze(-1),
        "c": c.unsqueeze(-1),
        "pi_probs": pi_probs,
        "safe_act": safe_act,
    }


@torch.no_grad()
def compute_vtrace_targets(
    last: torch.Tensor,
    term: torch.Tensor,
    reward: torch.Tensor,
    anchor: torch.Tensor,
    rho: torch.Tensor,
    c: torch.Tensor,
    disc: float,
    valid_t: Optional[torch.Tensor] = None,
    adv_cv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Backward V-Trace / DR-RepVal recursion anchored at `anchor` (B_t or V_t) with P0-3 boundary zeroing."""
    live = (1.0 - to_f32(term[:, 1:])) * float(disc)
    delta_base = to_f32(reward[:, 1:]) + live * anchor[:, 1:] - anchor[:, :-1]
    delta = delta_base if adv_cv is None else (delta_base - adv_cv)
    if valid_t is not None:
        delta = delta * valid_t

    Tm1 = live.shape[1]
    out = [anchor[:, -1]]
    for i in reversed(range(Tm1)):
        g_i = anchor[:, i] + rho[:, i] * delta[:, i] + live[:, i] * c[:, i] * (out[-1] - anchor[:, i + 1])
        out.append(g_i)
    targets = torch.stack(list(reversed(out))[:-1], dim=1)
    return targets, delta


# ---------------------------------------------------------------------------
# Configurable DR-RepVal / Veto-1 Arm Update for NM512/r2dreamer
# ---------------------------------------------------------------------------

VALID_ARMS = (
    "B0_Default_RepVal",
    "Veto1a_NoRepVal",
    "Veto1b_Plain_BootVTrace",
    "Veto1b2_2611.19969_Uniform",
    "Veto1b2_2611.19969_Recent75",
    "Veto1c_Recency_RepVal",
    "Veto1e_RecentOnly_RepVal",
    "Veto1f_BootVTrace_Recent",
    "DR_RepVal_ExactCached",
    "DR_RepVal_StratTopK2Tail",
    "DR_RepVal_StratTopK2Tail_S2",
    "DR_RepVal_K1Reuse",
)


def make_dr_repval_cal_grad(
    arm: str,
    rho_bar: float = 1.0,
    recency_tau_env_steps: float = 15000.0,
    recent_window_frac: float = 0.10,
    topk: int = 2,
    value_head: str = "frozen_value",
    repval_grad: bool = True,
    current_env_step_getter=None,
):
    """Return a drop-in replacement for Dreamer._cal_grad implementing any AR109-05 arm."""
    assert arm in VALID_ARMS, f"Unknown arm: {arm}"

    def _cal_grad_arm(self, data, initial):
        losses = {}
        metrics = {}
        B, T = data.shape

        embed = self.encoder(data)
        post_stoch, post_deter, post_logit = self.rssm.observe(
            embed, data["action"], initial, data["is_first"]
        )
        _, prior_logit = self.rssm.prior(post_deter)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        losses["dyn"] = torch.mean(dyn_loss)
        losses["rep"] = torch.mean(rep_loss)

        feat = self.rssm.get_feat(post_stoch, post_deter)
        if self.rep_loss == "dreamer":
            recon_losses = {
                key: torch.mean(-dist.log_prob(data[key]))
                for key, dist in self.decoder(post_stoch, post_deter).items()
            }
            losses.update(recon_losses)
        elif self.rep_loss == "r2dreamer":
            x1 = self.prj(feat[:, :].reshape(B * T, -1))
            x2 = embed.reshape(B * T, -1).detach()
            x1_norm = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
            x2_norm = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)
            c_mat = torch.mm(x1_norm.T, x2_norm) / (B * T)
            invariance_loss = (torch.diagonal(c_mat) - 1.0).pow(2).sum()
            off_diag_mask = ~torch.eye(x1.shape[-1], dtype=torch.bool, device=x1.device)
            redundancy_loss = c_mat[off_diag_mask].pow(2).sum()
            losses["barlow"] = invariance_loss + self.barlow_lambd * redundancy_loss
        else:
            raise NotImplementedError(f"Unsupported rep_loss: {self.rep_loss}")

        losses["rew"] = torch.mean(-self.reward(feat).log_prob(to_f32(data["reward"])))
        cont = 1.0 - to_f32(data["is_terminal"])
        losses["con"] = torch.mean(-self.cont(feat).log_prob(cont))

        start = (
            post_stoch.reshape(-1, *post_stoch.shape[2:]).detach(),
            post_deter.reshape(-1, *post_deter.shape[2:]).detach(),
        )
        imag_feat, imag_action = self._imagine(start, self.imag_horizon + 1)
        imag_feat, imag_action = imag_feat.detach(), imag_action.detach()

        imag_reward = self._frozen_reward(imag_feat).mode()
        imag_cont = self._frozen_cont(imag_feat).mean
        imag_value = self._frozen_value(imag_feat).mode()
        imag_slow_value = self._frozen_slow_value(imag_feat).mode()
        disc = 1.0 - 1.0 / self.horizon
        weight = torch.cumprod(imag_cont * disc, dim=1)
        last_im = torch.zeros_like(imag_cont)
        term_im = 1.0 - imag_cont
        ret_imag = self._lambda_return(
            last_im, term_im, imag_reward, imag_value, imag_value, disc, self.lamb
        )
        _, ret_scale = self.return_ema(ret_imag)
        adv = (ret_imag - imag_value[:, :-1]) / ret_scale

        policy = self.actor(imag_feat)
        logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
        entropy = policy.entropy()[:, :-1].unsqueeze(-1)
        losses["policy"] = torch.mean(
            weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy)
        )

        imag_value_dist = self.value(imag_feat)
        tar_padded = torch.cat([ret_imag, 0 * ret_imag[:, -1:]], 1)
        losses["value"] = torch.mean(
            weight[:, :-1].detach()
            * (
                -imag_value_dist.log_prob(tar_padded.detach())
                - imag_value_dist.log_prob(imag_slow_value.detach())
            )[:, :-1].unsqueeze(-1)
        )

        # === Replay-based value learning ===
        last = to_f32(data["is_last"])
        is_first = to_f32(data["is_first"])
        term = to_f32(data["is_terminal"])
        reward = to_f32(data["reward"])
        feat = self.rssm.get_feat(post_stoch, post_deter)
        boot = ret_imag[:, 0].reshape(B, T, 1).detach()
        value = self._frozen_value(feat).mode().detach()
        slow_value = self._frozen_slow_value(feat).mode().detach()
        rep_weight = 1.0 - last

        cur_step = (
            float(current_env_step_getter())
            if current_env_step_getter is not None
            else float(data["collect_step"].max().item())
        )

        if arm == "B0_Default_RepVal":
            ret_rep = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
        elif arm == "Veto1a_NoRepVal":
            ret_rep = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
            rep_weight = torch.zeros_like(rep_weight)
        elif arm == "Veto1c_Recency_RepVal":
            ret_rep = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
            age = torch.clamp(cur_step - to_f32(data["collect_step"]), min=0.0)
            rep_weight = rep_weight * torch.exp(-age / float(recency_tau_env_steps))
        elif arm == "Veto1e_RecentOnly_RepVal":
            ret_rep = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
            age = torch.clamp(cur_step - to_f32(data["collect_step"]), min=0.0)
            cutoff = max(float(recent_window_frac) * cur_step, 1.0)
            rep_weight = rep_weight * (age <= cutoff).to(torch.float32)
        else:
            with torch.no_grad():
                actor_dist_rep = self._frozen_actor(feat[:, :-1].detach())
                iw = compute_importance_weights(
                    actor_dist_rep,
                    data["action"][:, 1:],
                    data["log_prob_mu"][:, :-1],
                    last,
                    is_first,
                    rho_bar=rho_bar,
                    lamb=self.lamb,
                )
                if arm == "Veto1b_Plain_BootVTrace":
                    ret_rep, _ = compute_vtrace_targets(
                        last, term, reward, boot, iw["rho"], iw["c"], disc,
                        valid_t=iw["valid_t"], adv_cv=None,
                    )
                elif arm in ("Veto1b2_2611.19969_Uniform", "Veto1b2_2611.19969_Recent75"):
                    ret_rep, _ = compute_vtrace_targets(
                        last, term, reward, value, iw["rho"], iw["c"], disc,
                        valid_t=iw["valid_t"], adv_cv=None,
                    )
                elif arm == "Veto1f_BootVTrace_Recent":
                    ret_rep, _ = compute_vtrace_targets(
                        last, term, reward, boot, iw["rho"], iw["c"], disc,
                        valid_t=iw["valid_t"], adv_cv=None,
                    )
                    age = torch.clamp(cur_step - to_f32(data["collect_step"]), min=0.0)
                    cutoff = max(float(recent_window_frac) * cur_step, 1.0)
                    rep_weight = rep_weight * (age <= cutoff).to(torch.float32)
                elif arm in (
                    "DR_RepVal_ExactCached",
                    "DR_RepVal_StratTopK2Tail",
                    "DR_RepVal_StratTopK2Tail_S2",
                    "DR_RepVal_K1Reuse",
                ):
                    cv_cfg = {
                        "DR_RepVal_ExactCached": ("exact_cached", 1),
                        "DR_RepVal_StratTopK2Tail": ("strat_topk_tail", 1),
                        "DR_RepVal_StratTopK2Tail_S2": ("strat_topk_tail", 2),
                        "DR_RepVal_K1Reuse": ("k1_reuse", 1),
                    }[arm]
                    cv_mode, cv_stride = cv_cfg
                    imag_q1_step0 = None
                    if cv_mode == "k1_reuse":
                        q1_all = (imag_reward[:, 1] + disc * imag_cont[:, 1] * imag_value[:, 1]).reshape(B, T)
                        imag_q1_step0 = q1_all[:, :-1]
                    adv_cv, _ = compute_onestep_wm_advantage_cv(
                        self,
                        post_stoch[:, :-1].detach(),
                        post_deter[:, :-1].detach(),
                        iw["safe_act"],
                        iw["pi_probs"],
                        disc=disc,
                        mode=cv_mode,
                        topk=topk,
                        cv_stride=cv_stride,
                        value_head=value_head,
                        imag_q1_step0=imag_q1_step0,
                    )
                    ret_rep, _ = compute_vtrace_targets(
                        last, term, reward, boot, iw["rho"], iw["c"], disc,
                        valid_t=iw["valid_t"], adv_cv=adv_cv,
                    )
                else:
                    raise ValueError(arm)

        ret_padded = torch.cat([ret_rep, 0 * ret_rep[:, -1:]], 1)
        detach_repval = (not repval_grad) or arm in ("Veto1b2_2611.19969_Uniform", "Veto1b2_2611.19969_Recent75")
        repval_feat = feat.detach() if detach_repval else feat
        value_dist = self.value(repval_feat)
        losses["repval"] = torch.mean(
            rep_weight[:, :-1]
            * (
                -value_dist.log_prob(ret_padded.detach())
                - value_dist.log_prob(slow_value.detach())
            )[:, :-1].unsqueeze(-1)
        )

        total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
        total_loss.backward()

        metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
        metrics["opt/loss"] = total_loss
        return (post_stoch, post_deter), metrics

    return _cal_grad_arm
