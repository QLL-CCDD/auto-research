"""ValTrace: Value-Space Trace Gating for Off-Policy Multi-Step RL (Post-Review Surgical Revision).

Core reusable operator module for AR101-05 incorporating all 5 external-review P0/P1 fixes:
- Strict independent SAC action sampling: a_tilde_gate perp a_tilde_boot (eliminates double-negative covariance bias)
- Anti-sparse-reward adaptive bandwidth: tau_t = beta * max(EMA(RMS(delta^(1))), tau_min) (no (1-gamma)*Std(V) lockup)
- Head-to-head gate shapes for Stage-0a locking:
    * cauchy_2sided:    1 / (1 + (A_hat / tau)^2)          [w'(0)=0 smooth, 2-sided]
    * rational_2sided:  tau / (tau + |A_hat|)              [2-sided]
    * cauchy_1sided_neg: 1 / (1 + (max(0, -A_hat)/tau)^2)  [w'(0)=0 smooth, F_{t+k}-measurable, preserves A_hat>0]
    * rational_1sided_neg: tau / (tau + max(0, -A_hat))    [F_{t+k}-measurable, preserves A_hat>0]
- Mandatory 2026 steelmen:
    * hql_hard_1l: (A_hat >= 0).float()                    [1-line online HQL hard gate, arXiv:2611.10987]
    * hql_soft_1l: exp(clamp(A_hat / tau, max=0))          [1-line online HQL soft gate, arXiv:2611.10987]
    * sac_lambda_r_{05,07}: constant lambda with identical soft-entropy r_tilde & contiguous segments [arXiv:2611.05666]
    * lql_lbql_max: max(y_1, y_n)                          [LQL 2605.05812 / LBQL 2006.07442]
- Strictly non-negative importance-free C51 convex pushforward mixture (vs HQL Eq.6 signed control variate)
- HL-Gauss categorical drop-in & uniform-lookahead contiguous segment batching
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ValTraceBandwidth:
    """EMA tracker for anti-sparse-reward adaptive ValTrace bandwidth tau_t.

    tau_t = beta * max(EMA(RMS(delta^(1))), tau_min)
    Optional upper cap c_v * EMA(Std(V_bar)) (WITHOUT destructive (1-gamma) factor)
    is disabled by default (v_std_cap_mult=None) so sparse rewards never lock up tau_t -> 0.
    """

    def __init__(
        self,
        gamma: float = 0.99,
        beta: float = 1.0,
        tau_min: float = 1e-6,
        ema_decay: float = 0.99,
        v_std_cap_mult: Optional[float] = None,
    ) -> None:
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.tau_min = float(tau_min)
        self.ema_decay = float(ema_decay)
        self.v_std_cap_mult = v_std_cap_mult
        self.step: int = 0
        self.ema_td_rms: Optional[float] = None
        self.ema_v_std: Optional[float] = None

    def update(self, td1_err: torch.Tensor, v_bar: Optional[torch.Tensor] = None) -> float:
        with torch.no_grad():
            td_rms = float(torch.sqrt(torch.mean(td1_err.float() ** 2) + 1e-24).item())
            v_std = float(torch.std(v_bar.float(), unbiased=False).item()) if v_bar is not None else None
        if self.ema_td_rms is None:
            self.ema_td_rms = td_rms
            self.ema_v_std = v_std
        else:
            d = self.ema_decay
            self.ema_td_rms = d * self.ema_td_rms + (1.0 - d) * td_rms
            if v_std is not None and self.ema_v_std is not None:
                self.ema_v_std = d * self.ema_v_std + (1.0 - d) * v_std
        self.step += 1
        return self.tau()

    def tau(self) -> float:
        if self.ema_td_rms is None:
            return 1.0
        base = max(self.ema_td_rms, self.tau_min)
        if self.v_std_cap_mult is not None and self.ema_v_std is not None and self.ema_v_std > self.tau_min:
            base = min(base, self.v_std_cap_mult * self.ema_v_std)
        return float(self.beta * max(base, self.tau_min))

    def state_dict(self) -> dict[str, float | int | None]:
        return {
            "step": self.step,
            "ema_td_rms": self.ema_td_rms,
            "ema_v_std": self.ema_v_std,
            "tau": self.tau(),
        }


def compute_gate_weights(
    adv_hat: torch.Tensor,
    tau: float | torch.Tensor,
    prev_ep_done: torch.Tensor,
    gate_type: str = "cauchy_2sided",
) -> torch.Tensor:
    """Compute pre-transition F_{t+k}-measurable continuation gate weights w_k in [0, 1]."""
    tau_t = torch.as_tensor(tau, dtype=adv_hat.dtype, device=adv_hat.device).clamp_min(1e-12)
    abs_adv = adv_hat.abs()
    neg_adv = F.relu(-adv_hat)

    if gate_type in ("rational", "rational_2sided"):
        raw_w = tau_t / (tau_t + abs_adv)
    elif gate_type in ("cauchy", "cauchy_2sided"):
        ratio = abs_adv / tau_t
        raw_w = 1.0 / (1.0 + ratio * ratio)
    elif gate_type in ("gaussian", "gaussian_2sided"):
        ratio = abs_adv / tau_t
        raw_w = torch.exp(-(ratio * ratio).clamp_max(80.0))
    elif gate_type in ("rational_1sided_neg", "one_sided_pos_cut"):
        raw_w = tau_t / (tau_t + neg_adv)
    elif gate_type == "cauchy_1sided_neg":
        ratio = neg_adv / tau_t
        raw_w = 1.0 / (1.0 + ratio * ratio)
    elif gate_type == "hql_hard_1l":
        # 1-line online HQL hard advantage indicator (arXiv:2611.10987)
        raw_w = (adv_hat >= 0.0).to(dtype=adv_hat.dtype)
    elif gate_type == "hql_soft_1l":
        # 1-line online HQL soft exponential advantage gate (arXiv:2611.10987)
        raw_w = torch.exp((adv_hat / tau_t).clamp(min=-80.0, max=0.0))
    else:
        raise ValueError(f"Unknown gate_type: {gate_type}")

    cont_mask = (1.0 - prev_ep_done.to(dtype=adv_hat.dtype)).clamp(0.0, 1.0)
    return raw_w * cont_mask


def compute_simplex_horizon_weights(
    w: torch.Tensor,
    gamma: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute simplex horizon weights p_k (sum p_k = 1, p_k >= 0), survival W_k, and E_eff."""
    n_minus_1 = w.shape[-1]
    if n_minus_1 == 0:
        ones = torch.ones(w.shape[:-1] + (1,), dtype=w.dtype, device=w.device)
        return ones, w, ones.squeeze(-1)

    W = torch.cumprod(w, dim=-1)
    ones = torch.ones(w.shape[:-1] + (1,), dtype=w.dtype, device=w.device)
    W_prev = torch.cat([ones, W[..., :-1]], dim=-1)
    p = torch.cat([W_prev * (1.0 - w), W[..., -1:]], dim=-1)

    gammas = torch.pow(
        torch.tensor(gamma, dtype=w.dtype, device=w.device),
        torch.arange(1, n_minus_1 + 1, dtype=w.dtype, device=w.device),
    )
    e_eff = 1.0 + torch.sum(W * gammas, dim=-1)
    return p, W, e_eff


def valtrace_backward_recursion(
    r_0: torch.Tensor,
    d_0: torch.Tensor,
    r_tilde: torch.Tensor,
    d_mid: torch.Tensor,
    v_bar_next: torch.Tensor,
    w: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """O(n) vectorized ValTrace backward recursion."""
    n = v_bar_next.shape[-1]
    g_val = v_bar_next[..., n - 1]
    for k in range(n - 2, -1, -1):
        wk = w[..., k]
        g_val = (1.0 - wk) * v_bar_next[..., k] + wk * (
            r_tilde[..., k] + gamma * (1.0 - d_mid[..., k]) * g_val
        )
    return r_0 + gamma * (1.0 - d_0) * g_val


def valtrace_explicit_convex_target(
    r_0: torch.Tensor,
    d_0: torch.Tensor,
    r_tilde: torch.Tensor,
    d_mid: torch.Tensor,
    v_bar_next: torch.Tensor,
    w: torch.Tensor,
    gamma: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit convex mixture sum_{k=1}^n p_k y_t^(k) for mathematical verification."""
    n = v_bar_next.shape[-1]
    p, _, _ = compute_simplex_horizon_weights(w, gamma=gamma)
    yk_list = []
    cum_r = r_0
    cum_g = gamma * (1.0 - d_0)
    yk_list.append(cum_r + cum_g * v_bar_next[..., 0])
    for k in range(1, n):
        cum_r = cum_r + cum_g * r_tilde[..., k - 1]
        cum_g = cum_g * gamma * (1.0 - d_mid[..., k - 1])
        yk_list.append(cum_r + cum_g * v_bar_next[..., k])
    y_all = torch.stack(yk_list, dim=-1)
    return torch.sum(p * y_all, dim=-1), p


def c51_project_single(
    rewards: torch.Tensor,
    discounts: torch.Tensor,
    next_probs: torch.Tensor,
    support: torch.Tensor,
) -> torch.Tensor:
    """Standard Bellemare et al. C51 categorical projection onto `support`."""
    orig_shape = next_probs.shape
    num_atoms = support.shape[0]
    v_min = support[0]
    v_max = support[-1]
    delta_z = (v_max - v_min) / float(num_atoms - 1)

    r_flat = rewards.reshape(-1, 1)
    g_flat = discounts.reshape(-1, 1)
    p_flat = next_probs.reshape(-1, num_atoms)

    tz = (r_flat + g_flat * support.unsqueeze(0)).clamp(v_min, v_max)
    b = (tz - v_min) / delta_z
    l_idx = b.floor().long().clamp(0, num_atoms - 1)
    u_idx = b.ceil().long().clamp(0, num_atoms - 1)

    l_idx = torch.where((u_idx > 0) & (l_idx == u_idx), l_idx - 1, l_idx)
    u_idx = torch.where((l_idx < num_atoms - 1) & (l_idx == u_idx), u_idx + 1, u_idx)

    proj = torch.zeros_like(p_flat)
    proj.scatter_add_(1, l_idx, p_flat * (u_idx.to(p_flat.dtype) - b))
    proj.scatter_add_(1, u_idx, p_flat * (b - l_idx.to(p_flat.dtype)))
    proj = proj.clamp_min(0.0)
    proj = proj / proj.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return proj.reshape(orig_shape)


def valtrace_c51_convex_mixture(
    r_0: torch.Tensor,
    d_0: torch.Tensor,
    r_tilde: torch.Tensor,
    d_mid: torch.Tensor,
    next_probs: torch.Tensor,
    w: torch.Tensor,
    support: torch.Tensor,
    gamma: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly non-negative C51 convex pushforward mixture sum_{k=1}^n p_k Pi_C51(Z^(k))."""
    n = next_probs.shape[-2]
    p, _, _ = compute_simplex_horizon_weights(w, gamma=gamma)
    cum_r = r_0
    cum_g = gamma * (1.0 - d_0)
    mix = p[..., 0:1] * c51_project_single(cum_r, cum_g, next_probs[..., 0, :], support)
    for k in range(1, n):
        cum_r = cum_r + cum_g * r_tilde[..., k - 1]
        cum_g = cum_g * gamma * (1.0 - d_mid[..., k - 1])
        mix = mix + p[..., k : k + 1] * c51_project_single(
            cum_r, cum_g, next_probs[..., k, :], support
        )
    return mix, p


def hql_signed_control_variate_c51(
    r_0: torch.Tensor,
    d_0: torch.Tensor,
    r_tilde: torch.Tensor,
    d_mid: torch.Tensor,
    next_probs_pi: torch.Tensor,
    next_probs_hist: torch.Tensor,
    w: torch.Tensor,
    support: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """Direct distributional lift of signed control-variate recursion (HQL Eq.6 / Peng/Tang 2024):
    Z_k = Z_pi(s_{t+k}) + w_k * [ (r + gamma Z_{k+1}) - Z_hist(s_{t+k}, a_{t+k}) ]
    Demonstrates signed negative probability mass whenever Z_hist != Z_pi!
    """
    n = next_probs_pi.shape[-2]
    # Backward distributional recursion with signed -w_k * Z_hist term
    G_prob = next_probs_pi[..., n - 1, :]
    for k in range(n - 2, -1, -1):
        wk = w[..., k : k + 1]
        pushed = c51_project_single(r_tilde[..., k], gamma * (1.0 - d_mid[..., k]), G_prob, support)
        # Signed control variate: Z_pi + w_k * (pushed - Z_hist)
        G_prob = next_probs_pi[..., k, :] + wk * (pushed - next_probs_hist[..., k, :])
    return c51_project_single(r_0, gamma * (1.0 - d_0), G_prob, support)


def hl_gauss_probs(
    targets: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """HL-Gauss categorical target distribution (Farebrother et al. 2024)."""
    t = targets.unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((bin_edges - t) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-12)
    return probs / probs.sum(dim=-1, keepdim=True)


def extract_anchor_windows(
    seg_tensor: torch.Tensor,
    m: int,
    n: int,
) -> torch.Tensor:
    """Slice [M, m + n - 1, ...] contiguous segment into [M * m, n, ...] uniform-lookahead windows."""
    win = seg_tensor[:, : m + n - 1].unfold(dimension=1, size=n, step=1)
    if win.ndim > 3:
        perm = [0, 1, win.ndim - 1] + list(range(2, win.ndim - 1))
        win = win.permute(*perm)
    return win.reshape(seg_tensor.shape[0] * m, n, *seg_tensor.shape[2:])


@torch.jit.script
def _valtrace_segment_recursion_jit(
    r_seg: torch.Tensor,
    term_seg: torch.Tensor,
    ep_done_seg: torch.Tensor,
    v_bar_boot_next_seg: torch.Tensor,
    q_bar_hist_next_seg: torch.Tensor,
    q_bar_pi_gate_next_seg: torch.Tensor,
    r_mid_eff: torch.Tensor,
    tau: float,
    m: int,
    n: int,
    gamma: float,
    gate_mode: int,
) -> torch.Tensor:
    """Fused zero-copy O(n) ValTrace segment recursion in strict FP32.
    gate_mode: 0=rational_2sided, 1=cauchy_2sided, 2=cauchy_1sided_neg, 3=rational_1sided_neg.
    """
    tau_val = max(tau, 1e-12)
    adv = q_bar_hist_next_seg - q_bar_pi_gate_next_seg[:, : m + n - 2]
    if gate_mode == 0:
        raw_w = tau_val / (tau_val + adv.abs())
    elif gate_mode == 1:
        r = adv.abs() / tau_val
        raw_w = 1.0 / (1.0 + r * r)
    elif gate_mode == 2:
        r = torch.clamp(-adv, min=0.0) / tau_val
        raw_w = 1.0 / (1.0 + r * r)
    else:
        raw_w = tau_val / (tau_val + torch.clamp(-adv, min=0.0))

    w_seg = (1.0 - ep_done_seg[:, : m + n - 2]).clamp(0.0, 1.0) * raw_w
    G = v_bar_boot_next_seg[:, n - 1 : n - 1 + m]
    for k in range(n - 2, -1, -1):
        wk = w_seg[:, k : k + m]
        G = (1.0 - wk) * v_bar_boot_next_seg[:, k : k + m] + wk * (
            r_mid_eff[:, k : k + m] + gamma * (1.0 - term_seg[:, k + 1 : k + 1 + m]) * G
        )
    y = r_seg[:, :m] + gamma * (1.0 - term_seg[:, :m]) * G
    return y.reshape(-1)


def compute_valtrace_from_segments(
    r_seg: torch.Tensor,
    term_seg: torch.Tensor,
    ep_done_seg: torch.Tensor,
    v_bar_boot_next_seg: torch.Tensor,
    q_bar_hist_next_seg: torch.Tensor,
    q_bar_pi_gate_next_seg: torch.Tensor,
    ent_bonus_boot_next_seg: Optional[torch.Tensor],
    tau: float,
    m: int,
    n: int,
    gamma: float = 0.99,
    gate_type: str = "cauchy_2sided",
    return_diagnostics: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute ValTrace (or HQL-1L) targets from contiguous segments with strictly independent gate/boot samples.

    Args:
        v_bar_boot_next_seg: [M, L] V_bar(s_{t+k}) evaluated with independent bootstrap sample a_tilde_boot
        q_bar_hist_next_seg: [M, L-1] or [M, L] Q_bar(s_{t+k}, a_{t+k})
        q_bar_pi_gate_next_seg: [M, L-1] or [M, L] Q_bar(s_{t+k}, a_tilde_gate) (independent of a_tilde_boot!)
        ent_bonus_boot_next_seg: Optional [M, L] (-alpha * log pi(a_tilde_boot | s_{t+k})) for SAC
    """
    L = m + n - 1
    q_hist = q_bar_hist_next_seg[:, : L - 1] if n > 1 else q_bar_hist_next_seg[:, :0]
    q_gate = q_bar_pi_gate_next_seg[:, : L - 1] if n > 1 else q_bar_pi_gate_next_seg[:, :0]

    if n == 1:
        y = (r_seg[:, :m] + gamma * (1.0 - term_seg[:, :m]) * v_bar_boot_next_seg[:, :m]).reshape(-1)
        if not return_diagnostics:
            return {"target": y}
        ones = torch.ones((y.shape[0], 1), dtype=y.dtype, device=y.device)
        return {
            "target": y,
            "w": torch.empty((y.shape[0], 0), dtype=y.dtype, device=y.device),
            "p": ones,
            "e_eff": torch.ones_like(y),
            "td1_target": y,
        }

    if ent_bonus_boot_next_seg is not None:
        r_mid_eff = r_seg[:, 1:L] + ent_bonus_boot_next_seg[:, : L - 1]
    else:
        r_mid_eff = r_seg[:, 1:L]

    jit_modes = {
        "rational": 0,
        "rational_2sided": 0,
        "cauchy": 1,
        "cauchy_2sided": 1,
        "cauchy_1sided_neg": 2,
        "rational_1sided_neg": 3,
    }
    if gate_type in jit_modes and not return_diagnostics:
        y = _valtrace_segment_recursion_jit(
            r_seg=r_seg[:, :L],
            term_seg=term_seg[:, :L],
            ep_done_seg=ep_done_seg[:, :L],
            v_bar_boot_next_seg=v_bar_boot_next_seg[:, :L],
            q_bar_hist_next_seg=q_hist,
            q_bar_pi_gate_next_seg=q_gate,
            r_mid_eff=r_mid_eff,
            tau=float(tau),
            m=int(m),
            n=int(n),
            gamma=float(gamma),
            gate_mode=jit_modes[gate_type],
        )
        return {"target": y}

    adv_seg = q_hist - q_gate
    w_seg = compute_gate_weights(
        adv_seg, tau=tau, prev_ep_done=ep_done_seg[:, : L - 1], gate_type=gate_type
    )
    G = v_bar_boot_next_seg[:, n - 1 : n - 1 + m]
    for k in range(n - 2, -1, -1):
        wk = w_seg[:, k : k + m]
        G = (1.0 - wk) * v_bar_boot_next_seg[:, k : k + m] + wk * (
            r_mid_eff[:, k : k + m] + gamma * (1.0 - term_seg[:, k + 1 : k + 1 + m]) * G
        )
    y = (r_seg[:, :m] + gamma * (1.0 - term_seg[:, :m]) * G).reshape(-1)
    td1_target = (r_seg[:, :m] + gamma * (1.0 - term_seg[:, :m]) * v_bar_boot_next_seg[:, :m]).reshape(-1)
    w_win = extract_anchor_windows(
        torch.cat([w_seg, torch.zeros_like(w_seg[:, :1])], dim=1), m, n
    )[:, : n - 1]
    p, _, e_eff = compute_simplex_horizon_weights(w_win, gamma=gamma)
    return {
        "target": y,
        "w": w_win,
        "p": p,
        "e_eff": e_eff,
        "adv_hat": extract_anchor_windows(
            torch.cat([adv_seg, torch.zeros_like(adv_seg[:, :1])], dim=1), m, n
        )[:, : n - 1],
        "td1_target": td1_target,
    }


def compute_comparator_from_segments(
    arm: str,
    r_seg: torch.Tensor,
    term_seg: torch.Tensor,
    ep_done_seg: torch.Tensor,
    v_bar_next_seg: torch.Tensor,
    ent_bonus_next_seg: Optional[torch.Tensor],
    m: int,
    n: int,
    gamma: float = 0.99,
    act_dist_sq_next_seg: Optional[torch.Tensor] = None,
    age_next_seg: Optional[torch.Tensor] = None,
    log_rho_next_seg: Optional[torch.Tensor] = None,
    step_frac: float = 0.0,
    act_dist_beta: float = 1.0,
    age_tau: float = 5000.0,
    retrace_lambda: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute multi-step targets for all Stage-0a/0b non-advantage comparators on identical segments."""
    r_win = extract_anchor_windows(r_seg, m, n)
    term_win = extract_anchor_windows(term_seg, m, n)
    ep_done_win = extract_anchor_windows(ep_done_seg, m, n)
    v_next_win = extract_anchor_windows(v_bar_next_seg, m, n)

    r_0 = r_win[:, 0]
    d_0 = term_win[:, 0]
    td1_target = r_0 + gamma * (1.0 - d_0) * v_next_win[:, 0]

    if arm in ("1step", "chunk_1step", "iid_1step", "wide_h2048_1step"):
        w = torch.zeros((r_0.shape[0], max(n - 1, 0)), dtype=r_0.dtype, device=r_0.device)
        p, _, e_eff = compute_simplex_horizon_weights(w, gamma=gamma)
        return {"target": td1_target, "w": w, "p": p, "e_eff": e_eff, "td1_target": td1_target}

    r_mid = r_win[:, 1:]
    if ent_bonus_next_seg is not None:
        ent_win = extract_anchor_windows(ent_bonus_next_seg, m, n)[:, : n - 1]
        r_tilde = r_mid + ent_win
    else:
        r_tilde = r_mid
    d_mid = term_win[:, 1:]
    prev_ep_done = ep_done_win[:, : n - 1]
    cont = (1.0 - prev_ep_done).clamp(0.0, 1.0)

    if arm in ("raw_n5", "wide_h2048_raw_n5", "enq_n5"):
        w = cont
        y = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w, gamma)
    elif arm == "raw_n3":
        w = cont.clone()
        if n - 1 > 2:
            w[:, 2:] = 0.0
        y = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w, gamma)
    elif arm == "sac_lambda_r_05":
        # SAC-lambda-R (arXiv:2611.05666): constant lambda=0.5 with identical soft-entropy r_tilde
        w = 0.5 * cont
        y = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w, gamma)
    elif arm == "sac_lambda_r_07":
        # SAC-lambda-R (arXiv:2611.05666): constant lambda=0.7 with identical soft-entropy r_tilde
        w = 0.7 * cont
        y = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w, gamma)
    elif arm == "linear_n5_to_1":
        h_cont = float(n) - (float(n) - 1.0) * float(min(max(step_frac, 0.0), 1.0))
        w = torch.zeros_like(cont)
        for k in range(n - 1):
            wk_scalar = min(max(h_cont - float(k + 1), 0.0), 1.0)
            w[:, k] = cont[:, k] * wk_scalar
        y = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w, gamma)
    elif arm == "policy_age":
        assert age_next_seg is not None
        age_win = extract_anchor_windows(age_next_seg, m, n)[:, : n - 1]
        w = cont * torch.exp(-age_win.clamp_min(0.0) / max(age_tau, 1e-6))
        y = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w, gamma)
    elif arm == "action_distance":
        assert act_dist_sq_next_seg is not None
        dist_win = extract_anchor_windows(act_dist_sq_next_seg, m, n)[:, : n - 1]
        w = cont * torch.exp(-(act_dist_beta * dist_win).clamp_max(80.0))
        y = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w, gamma)
    elif arm == "pilar":
        w_raw = cont
        y_raw = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w_raw, gamma)
        y = 0.5 * td1_target + 0.5 * y_raw
        w = 0.5 * w_raw
    elif arm == "retrace":
        assert log_rho_next_seg is not None
        log_rho_win = extract_anchor_windows(log_rho_next_seg, m, n)[:, : n - 1]
        rho_clipped = torch.exp(log_rho_win.clamp(-80.0, 0.0))
        w = cont * (float(retrace_lambda) * rho_clipped)
        y = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w, gamma)
    elif arm in ("max_y1_yn", "lql_lbql_max"):
        # LQL (2605.05812) / LBQL (2006.07442): max(y^(1), y^(n)) lower-bound target
        w_raw = cont
        y_raw = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next_win, w_raw, gamma)
        y = torch.maximum(td1_target, y_raw)
        w = w_raw
    else:
        raise ValueError(f"Unknown comparator arm: {arm}")

    p, _, e_eff = compute_simplex_horizon_weights(w, gamma=gamma)
    return {"target": y, "w": w, "p": p, "e_eff": e_eff, "td1_target": td1_target}


def expectile_loss(pred: torch.Tensor, target: torch.Tensor, expectile: float = 0.7) -> torch.Tensor:
    """Asymmetric upper-expectile loss for ENQ (Ghanem & Ghogho, arXiv:2608.02034)."""
    diff = target - pred
    weight = torch.where(diff > 0.0, expectile, 1.0 - expectile)
    return torch.mean(weight * (diff ** 2))


class TwinCriticMLP(nn.Module):
    """Standard LayerNorm + Twin-Q Dense MLP critic (H=1024 base, H=1536/2048 wide)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 1024) -> None:
        super().__init__()
        in_dim = obs_dim + act_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q_min(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs, act)
        return torch.minimum(q1, q2)


class TwinC51CriticMLP(nn.Module):
    """Twin C51 Distributional Critic (FastTD3-style, num_atoms=51)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 1024,
        num_atoms: int = 51,
        v_min: float = -100.0,
        v_max: float = 100.0,
    ) -> None:
        super().__init__()
        in_dim = obs_dim + act_dim
        self.num_atoms = num_atoms
        self.register_buffer("support", torch.linspace(v_min, v_max, num_atoms, dtype=torch.float32))
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_atoms),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_atoms),
        )

    def forward_logits(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)

    def probs_and_min_q(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.forward_logits(obs, act)
        p1 = F.softmax(l1, dim=-1)
        p2 = F.softmax(l2, dim=-1)
        v1 = torch.sum(p1 * self.support, dim=-1)
        v2 = torch.sum(p2 * self.support, dim=-1)
        pick1 = (v1 <= v2).unsqueeze(-1)
        p_min = torch.where(pick1, p1, p2)
        q_min = torch.minimum(v1, v2)
        return p_min, q_min


class GaussianActorMLP(nn.Module):
    """Standard LayerNorm Gaussian actor for SAC wall-clock parity benchmarking."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(-5.0, 2.0)
        std = torch.exp(log_std)
        eps = torch.randn_like(mean)
        raw_a = mean + std * eps
        act = torch.tanh(raw_a)
        # Joint log-prob summed across action dims (never .mean!)
        log_prob = (
            -0.5 * (eps ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
            - torch.log((1.0 - act ** 2).clamp_min(1e-6))
        ).sum(dim=-1)
        return act, log_prob
