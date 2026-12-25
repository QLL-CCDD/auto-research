"""Core modules for AR101-04 (LapEq-AC v2) and ALL 15 Veto-1 / Oracle baselines.

Incorporates all 5 external review P0/P1 surgical patches:
- P0 #1: Exogenous pure-reward MC return G_t supervision for LapEqSensor (100% decoupled from
  S_bar, alpha, Q_target; eliminates exponential divergence feedback loop on high-DoF tasks);
  recency-window sensor sampling; unclipped wide HL-Gauss support; matched EMA tau_s = 0.005.
- P0 #2: Same-episode random state pairs (s_t, s_{t'}) for JS Laplacian (O(1) diameter,
  Fiedler lambda_2 = O(1), zero task_id, zero extra cost).
- P0 #3: Full deadly zero-task-id Veto-1 steelmen:
    * veto1h_symlog_q: 1-line symlog(Q) Actor + TwoHot-symlog Critic
    * veto1i_ep_traj_norm: 3-line Per-Episode Trajectory Return Norm (exact S(s')/S(s)=1, zero NN)
    * veto1j_state_alpha: 5-line State-Dependent alpha_omega(s) + symlog(Q) Actor
    * veto1f_smooth: Smooth grad_a Q / sqrt(||grad_a Q||^2 + c^2)
- Strict torch.float32 + allow_tf32 = False throughout.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_fp32() -> None:
    torch.set_default_dtype(torch.float32)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x).clamp(max=20.0))


class RunningObsNorm(nn.Module):
    """Online running mean/std observation normalizer (fp32)."""

    def __init__(self, obs_dim: int, clip: float = 10.0, eps: float = 1e-6):
        super().__init__()
        self.obs_dim = obs_dim
        self.clip = clip
        self.eps = eps
        self.register_buffer("mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(obs_dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = x.to(dtype=torch.float32)
        batch_count = x.shape[0]
        if batch_count == 0:
            return
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot_count).clamp(min=self.eps))
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps)
        return ((x - self.mean) / std).clamp(-self.clip, self.clip)


class UnitGradPerState(torch.autograd.Function):
    """Veto1f (raw): grad_a Q / (||grad_a Q||_2 + eps)."""

    @staticmethod
    def forward(ctx, a: torch.Tensor) -> torch.Tensor:
        return a

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        norm = grad_output.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return grad_output / norm


class SmoothGradNormPerState(torch.autograd.Function):
    """Veto1f-Smooth: grad_a Q / sqrt(||grad_a Q||_2^2 + c^2) (avoids convergence noise blow-up)."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, c: float = 1.0) -> torch.Tensor:
        ctx.c = float(c)
        return a

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        c2 = ctx.c * ctx.c
        denom = torch.sqrt(grad_output.pow(2).sum(dim=-1, keepdim=True) + c2)
        return grad_output / denom, None


class LapEqSensor(nn.Module):
    """Lightweight state-only Transition-Graph JS Laplacian TwoHot-symlog sensor.

    Trained strictly on exogenous pure-reward MC returns G_t with same-episode
    random state pairs (s_t, s_{t'}) for O(1) graph diameter (Fiedler lambda_2 = O(1)).
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int = 256,
        num_bins: int = 129,
        z_min: float = -16.0,
        z_max: float = 16.0,
        eps_s: float = 1e-3,
        q_low: float = 0.1,
        q_high: float = 0.9,
        tau_ema: float = 0.005,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_bins = num_bins
        self.z_min = z_min
        self.z_max = z_max
        self.dz = (z_max - z_min) / (num_bins - 1)
        self.eps_s = eps_s
        self.q_low = q_low
        self.q_high = q_high
        self.tau_ema = tau_ema

        z = torch.linspace(z_min, z_max, num_bins, dtype=torch.float32)
        edges = torch.linspace(
            z_min - 0.5 * self.dz, z_max + 0.5 * self.dz, num_bins + 1, dtype=torch.float32
        )
        self.register_buffer("z_grid", z)
        self.register_buffer("bin_edges", edges)

        self.net = self._build_mlp(obs_dim, hidden_dim, num_bins)
        self._init_cold_start(self.net, z)

        self.ema_net = copy.deepcopy(self.net)
        for p in self.ema_net.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _build_mlp(obs_dim: int, hidden_dim: int, num_bins: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_bins),
        )

    @staticmethod
    def _init_cold_start(net: nn.Sequential, z: torch.Tensor) -> None:
        last: nn.Linear = net[-1]  # type: ignore[assignment]
        nn.init.zeros_(last.weight)
        with torch.no_grad():
            last.bias.copy_(-0.5 * (z / 0.5) ** 2)

    def twohot_encode(self, y: torch.Tensor) -> torch.Tensor:
        z_y = symlog(y).clamp(self.z_min, self.z_max - 1e-6)
        pos = (z_y - self.z_min) / self.dz
        idx_low = pos.floor().long().clamp(0, self.num_bins - 2)
        idx_high = idx_low + 1
        w_high = (pos - idx_low.to(pos.dtype)).clamp(0.0, 1.0)
        w_low = 1.0 - w_high
        target = torch.zeros(y.shape[0], self.num_bins, device=y.device, dtype=torch.float32)
        target.scatter_add_(1, idx_low.unsqueeze(1), w_low.unsqueeze(1))
        target.scatter_add_(1, idx_high.unsqueeze(1), w_high.unsqueeze(1))
        return target

    def decode_from_logits(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-pass vectorized continuous piecewise-linear CDF inversion for q_0.1 and q_0.9."""
        probs = F.softmax(logits, dim=-1)
        cdf_right = torch.cumsum(probs, dim=-1)
        cdf_right = cdf_right / cdf_right[:, -1:].clamp(min=1e-8)

        # Compute both quantiles in one vectorized op (shape [B, 2])
        q_vals = logits.new_tensor([self.q_low, self.q_high])  # (2,)
        idx = (cdf_right.unsqueeze(-1) < q_vals).sum(dim=1).clamp(0, self.num_bins - 1)  # (B, 2)
        p_k = probs.gather(1, idx).clamp(min=1e-8)
        c_right = cdf_right.gather(1, idx)
        c_left = c_right - p_k
        frac = ((q_vals.unsqueeze(0) - c_left) / p_k).clamp(0.0, 1.0)
        z_q = self.bin_edges[idx] + frac * self.dz
        q_decoded = symexp(z_q)
        q_lo = q_decoded[:, 0]
        q_hi = q_decoded[:, 1]
        mu = 0.5 * (q_hi + q_lo)
        scale = (q_hi - q_lo).clamp(min=self.eps_s)
        return mu, scale

    @torch.no_grad()
    def decode_ema(self, obs_n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.decode_from_logits(self.ema_net(obs_n))

    @torch.no_grad()
    def decode_ema_pair(
        self, obs_n: torch.Tensor, next_obs_n: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused single forward pass for (s, s') to minimize CUDA kernel launches."""
        bs = obs_n.shape[0]
        cat_obs = torch.cat([obs_n, next_obs_n], dim=0)
        mu_all, s_all = self.decode_from_logits(self.ema_net(cat_obs))
        return mu_all[:bs], s_all[:bs], mu_all[bs:], s_all[bs:]

    def compute_loss(
        self,
        obs_n: torch.Tensor,
        partner_obs_n: torch.Tensor,
        exogenous_target: torch.Tensor,
        lambda_tr: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if lambda_tr > 0.0:
            bs = obs_n.shape[0]
            logits_both = self.net(torch.cat([obs_n, partner_obs_n], dim=0))
            log_both = F.log_softmax(logits_both, dim=-1)
            log_p, log_q = log_both[:bs], log_both[bs:]
            target_twohot = self.twohot_encode(exogenous_target.detach())
            ce_loss = -(target_twohot * log_p).sum(dim=-1).mean()
            p = log_p.exp()
            q = log_q.exp()
            m = (0.5 * (p + q)).clamp(min=1e-8)
            log_m = m.log()
            js_loss = 0.5 * (p * (log_p - log_m) + q * (log_q - log_m)).sum(dim=-1).mean()
            total_loss = ce_loss + lambda_tr * js_loss
            js_val = float(js_loss.detach().item())
        else:
            log_p = F.log_softmax(self.net(obs_n), dim=-1)
            target_twohot = self.twohot_encode(exogenous_target.detach())
            ce_loss = -(target_twohot * log_p).sum(dim=-1).mean()
            total_loss = ce_loss
            js_val = 0.0

        return total_loss, {
            "sensor_ce": float(ce_loss.detach().item()),
            "sensor_js": js_val,
        }

    @torch.no_grad()
    def sync_ema_hard(self) -> None:
        for p, p_ema in zip(self.net.parameters(), self.ema_net.parameters()):
            p_ema.data.copy_(p.data)

    @torch.no_grad()
    def ema_update(self, tau_override: Optional[float] = None) -> None:
        tau = self.tau_ema if tau_override is None else tau_override
        params = [p.data for p in self.net.parameters()]
        ema_params = [p.data for p in self.ema_net.parameters()]
        torch._foreach_lerp_(ema_params, params, tau)


class StateAlphaNet(nn.Module):
    """Veto1j: 5-line State-Dependent temperature alpha_omega(s) = softplus(g_omega(s)) + 1e-5."""

    def __init__(self, obs_dim: int, hidden_dim: int = 256, init_alpha: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        init_bias = math.log(math.expm1(max(init_alpha, 1e-4)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, init_bias)

    def forward(self, obs_n: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(obs_n).squeeze(-1)).clamp(min=1e-5, max=1e3)


class HLGaussCriticHead(nn.Module):
    """Categorical HL-Gauss critic head (51 bins, sigma = 0.75 * dz, wide dynamic support)."""

    def __init__(self, in_dim: int, num_bins: int = 51, v_min: float = -10.0, v_max: float = 10.0):
        super().__init__()
        self.num_bins = num_bins
        self.linear = nn.Linear(in_dim, num_bins)
        self.register_buffer("v_min", torch.tensor(float(v_min), dtype=torch.float32))
        self.register_buffer("v_max", torch.tensor(float(v_max), dtype=torch.float32))
        self.register_buffer("unit_centers", torch.linspace(0.0, 1.0, num_bins, dtype=torch.float32))
        self.register_buffer(
            "unit_edges",
            torch.linspace(
                -0.5 / (num_bins - 1),
                1.0 + 0.5 / (num_bins - 1),
                num_bins + 1,
                dtype=torch.float32,
            ),
        )

    @torch.no_grad()
    def update_support(self, y: torch.Tensor, tau: float = 0.01) -> None:
        lo = torch.quantile(y, 0.01)
        hi = torch.quantile(y, 0.99)
        span = (hi - lo).clamp(min=1.0)
        new_min = lo - 0.15 * span
        new_max = hi + 0.15 * span
        self.v_min.lerp_(new_min, tau)
        self.v_max.lerp_(new_max, tau)

    def centers(self) -> torch.Tensor:
        return self.v_min + self.unit_centers * (self.v_max - self.v_min)

    def expected_value(self, h: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.linear(h), dim=-1)
        return (probs * self.centers().unsqueeze(0)).sum(dim=-1)

    def hl_gauss_loss(self, h: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(self.linear(h), dim=-1)
        span = (self.v_max - self.v_min).clamp(min=1e-4)
        dz = span / (self.num_bins - 1)
        sigma = 0.75 * dz
        edges = self.v_min + self.unit_edges * span
        t = target.clamp(self.v_min.item(), self.v_max.item()).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - t) / (math.sqrt(2.0) * sigma)))
        probs_t = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=1e-8)
        probs_t = probs_t / probs_t.sum(dim=-1, keepdim=True)
        return -(probs_t * log_probs).sum(dim=-1).mean()


class TwoHotSymlogCriticHead(nn.Module):
    """DreamerV3-style TwoHot-symlog categorical critic head (unclipped across 10^6x scales)."""

    def __init__(self, in_dim: int, num_bins: int = 129, z_min: float = -16.0, z_max: float = 16.0):
        super().__init__()
        self.num_bins = num_bins
        self.z_min = z_min
        self.z_max = z_max
        self.dz = (z_max - z_min) / (num_bins - 1)
        self.linear = nn.Linear(in_dim, num_bins)
        z = torch.linspace(z_min, z_max, num_bins, dtype=torch.float32)
        self.register_buffer("z_grid", z)
        self.register_buffer("bin_vals", symexp(z))
        nn.init.zeros_(self.linear.weight)
        with torch.no_grad():
            self.linear.bias.copy_(-0.5 * (z / 0.5) ** 2)

    def expected_value(self, h: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.linear(h), dim=-1)
        return (probs * self.bin_vals.unsqueeze(0)).sum(dim=-1)

    def twohot_loss(self, h: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(self.linear(h), dim=-1)
        z_y = symlog(target).clamp(self.z_min, self.z_max - 1e-6)
        pos = (z_y - self.z_min) / self.dz
        idx_low = pos.floor().long().clamp(0, self.num_bins - 2)
        idx_high = idx_low + 1
        w_high = (pos - idx_low.to(pos.dtype)).clamp(0.0, 1.0)
        w_low = 1.0 - w_high
        t_dist = torch.zeros(target.shape[0], self.num_bins, device=target.device, dtype=torch.float32)
        t_dist.scatter_add_(1, idx_low.unsqueeze(1), w_low.unsqueeze(1))
        t_dist.scatter_add_(1, idx_high.unsqueeze(1), w_high.unsqueeze(1))
        return -(t_dist * log_probs).sum(dim=-1).mean()


class TwinCritic(nn.Module):
    """Twin Dense MLP Critic with LayerNorm + SiLU."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 1024, head_type: str = "scalar"):
        super().__init__()
        self.head_type = head_type
        self.enc1 = self._make_trunk(obs_dim + act_dim, hidden_dim)
        self.enc2 = self._make_trunk(obs_dim + act_dim, hidden_dim)
        if head_type == "scalar":
            self.head1 = nn.Linear(hidden_dim, 1)
            self.head2 = nn.Linear(hidden_dim, 1)
        elif head_type == "hl_gauss":
            self.head1 = HLGaussCriticHead(hidden_dim, num_bins=51, v_min=-10.0, v_max=10.0)
            self.head2 = HLGaussCriticHead(hidden_dim, num_bins=51, v_min=-10.0, v_max=10.0)
        elif head_type == "twohot_symlog":
            self.head1 = TwoHotSymlogCriticHead(hidden_dim)
            self.head2 = TwoHotSymlogCriticHead(hidden_dim)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    @staticmethod
    def _make_trunk(in_dim: int, hidden_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

    def forward_features(self, obs_n: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs_n, act], dim=-1)
        return self.enc1(x), self.enc2(x)

    def q_values(self, obs_n: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h1, h2 = self.forward_features(obs_n, act)
        if self.head_type == "scalar":
            return self.head1(h1).squeeze(-1), self.head2(h2).squeeze(-1)
        return self.head1.expected_value(h1), self.head2.expected_value(h2)

    def critic_loss(self, obs_n: torch.Tensor, act: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        h1, h2 = self.forward_features(obs_n, act)
        if self.head_type == "scalar":
            q1 = self.head1(h1).squeeze(-1)
            q2 = self.head2(h2).squeeze(-1)
            return F.mse_loss(q1, target) + F.mse_loss(q2, target)
        if self.head_type == "hl_gauss":
            return self.head1.hl_gauss_loss(h1, target) + self.head2.hl_gauss_loss(h2, target)
        return self.head1.twohot_loss(h1, target) + self.head2.twohot_loss(h2, target)


class SACActor(nn.Module):
    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 1024):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mean = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs_n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs_n)
        mu = self.mean(h)
        log_std = self.log_std(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mu, log_std

    def sample(self, obs_n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs_n)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        pre_tanh = mu + std * eps
        act = torch.tanh(pre_tanh)
        log_prob = (
            -0.5 * ((pre_tanh - mu) / std.clamp(min=1e-6)) ** 2
            - log_std
            - 0.5 * math.log(2.0 * math.pi)
        )
        log_prob = log_prob - torch.log((1.0 - act.pow(2)).clamp(min=1e-6))
        log_prob = log_prob.sum(dim=-1)
        det_act = torch.tanh(mu)
        return act, log_prob, det_act

    @torch.no_grad()
    def act_eval(self, obs_n: torch.Tensor) -> torch.Tensor:
        mu, _ = self.forward(obs_n)
        return torch.tanh(mu)


class TD3Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )

    def forward(self, obs_n: torch.Tensor) -> torch.Tensor:
        return self.net(obs_n)

    @torch.no_grad()
    def act_eval(self, obs_n: torch.Tensor) -> torch.Tensor:
        return self.net(obs_n)


@dataclass
class AgentConfig:
    algo: str = "sac"  # "sac" or "td3"
    arm: str = "lapeq_ac"
    obs_dim: int = 12
    act_dim: int = 6
    num_tasks: int = 6
    hidden_dim: int = 1024
    gamma: float = 0.95
    tau: float = 0.005
    lr_critic: float = 3e-4
    lr_actor: float = 3e-4
    lr_alpha: float = 3e-4
    lr_sensor: float = 1e-3
    lambda_tr: float = 1.0
    sensor_hidden: int = 256
    sensor_bins: int = 129
    sensor_recency_window: int = 50_000
    sensor_update_every: int = 4
    policy_delay: int = 2
    target_noise: float = 0.2
    noise_clip: float = 0.5
    expl_noise: float = 0.1
    init_alpha: float = 0.2
    smooth_grad_c: float = 1.0
    use_twohot_lapeq: bool = False


class EpisodicReplayBuffer:
    """Fast GPU-resident replay buffer storing complete-episode exogenous MC returns,
    per-episode quantile stats (for Veto1i), and same-episode index bounds (for O(1) JS pairs).
    """

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((capacity, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.done = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.task_id = torch.zeros(capacity, dtype=torch.long, device=device)
        # Exogenous episode-level tensors (zero task_id!)
        self.mc_ret = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.ep_mu = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.ep_S = torch.ones(capacity, dtype=torch.float32, device=device)
        self.ep_start = torch.zeros(capacity, dtype=torch.long, device=device)
        self.ep_len = torch.ones(capacity, dtype=torch.long, device=device)
        self.ptr = 0
        self.size = 0
        self.total_written = 0

    def add_episode(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
        task_id: int,
        gamma: float,
        eps_s: float = 1e-3,
    ) -> None:
        """Ingest one completed episode (length T) with exact MC returns G_t and per-episode (mu_tau, S_tau)."""
        T = obs.shape[0]
        if T == 0:
            return
        obs_d = obs.to(self.device, dtype=torch.float32)
        act_d = act.to(self.device, dtype=torch.float32)
        rew_d = rew.to(self.device, dtype=torch.float32)
        nobs_d = next_obs.to(self.device, dtype=torch.float32)
        done_d = done.to(self.device, dtype=torch.float32)

        # Compute exact discounted MC returns G_t = sum_{k=0}^{T-t-1} gamma^k r_{t+k}
        mc = torch.empty(T, dtype=torch.float32, device=self.device)
        running = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        for t in range(T - 1, -1, -1):
            running = rew_d[t] + gamma * (1.0 - done_d[t]) * running
            mc[t] = running

        # Veto1i per-episode trajectory return stats (zero task_id, zero NN, exact S(s')/S(s) == 1)
        q10 = torch.quantile(mc, 0.1)
        q90 = torch.quantile(mc, 0.9)
        mu_ep = 0.5 * (q90 + q10)
        s_ep = (q90 - q10).clamp(min=eps_s)

        start_ptr = self.ptr
        idx = (torch.arange(T, device=self.device) + start_ptr) % self.capacity
        self.obs[idx] = obs_d
        self.act[idx] = act_d
        self.rew[idx] = rew_d
        self.next_obs[idx] = nobs_d
        self.done[idx] = done_d
        self.task_id[idx] = int(task_id)
        self.mc_ret[idx] = mc
        self.ep_mu[idx] = mu_ep
        self.ep_S[idx] = s_ep
        self.ep_start[idx] = start_ptr
        self.ep_len[idx] = T

        self.ptr = (start_ptr + T) % self.capacity
        self.size = min(self.size + T, self.capacity)
        self.total_written += T

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self._gather(idx)

    def sample_recent(self, batch_size: int, window: int) -> Dict[str, torch.Tensor]:
        eff_win = min(self.size, max(window, batch_size))
        offsets = torch.randint(1, eff_win + 1, (batch_size,), device=self.device)
        idx = (self.ptr - offsets) % self.capacity
        return self._gather(idx)

    def _gather(self, idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        starts = self.ep_start[idx]
        lens = self.ep_len[idx]
        # Uniform random partner t' inside the EXACT SAME episode tau (O(1) diameter!)
        rand_off = (torch.rand(idx.shape[0], device=self.device) * lens.to(torch.float32)).long()
        rand_off = torch.minimum(rand_off, (lens - 1).clamp(min=0))
        partner_idx = (starts + rand_off) % self.capacity
        return {
            "obs": self.obs[idx],
            "act": self.act[idx],
            "rew": self.rew[idx],
            "next_obs": self.next_obs[idx],
            "done": self.done[idx],
            "task_id": self.task_id[idx],
            "mc_ret": self.mc_ret[idx],
            "ep_mu": self.ep_mu[idx],
            "ep_S": self.ep_S[idx],
            "partner_obs": self.obs[partner_idx],
        }


class UnifiedActorCritic(nn.Module):
    """Unified SAC / TD3 runner implementing ALL 15 arms (Veto1a..1j + LapEq-AC + Ablations + Oracle)."""

    def __init__(self, cfg: AgentConfig, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.total_updates = 0

        hidden = cfg.hidden_dim
        if cfg.arm == "veto1a_wide1536":
            hidden = 1536
        elif cfg.arm == "veto1a_wide2048":
            hidden = 2048

        head_type = "scalar"
        if cfg.arm in ("veto1d_dreamerv3_pct", "veto1h_symlog_q", "veto1j_state_alpha"):
            head_type = "twohot_symlog"
        elif cfg.arm == "veto1e_hlgauss_only":
            head_type = "hl_gauss"
        elif cfg.arm in ("lapeq_ac", "lapeq_ac_no_ent", "veto1g_pointwise_no_js") and cfg.use_twohot_lapeq:
            head_type = "twohot_symlog"

        self.obs_norm = RunningObsNorm(cfg.obs_dim).to(device)
        self.critic = TwinCritic(cfg.obs_dim, cfg.act_dim, hidden_dim=hidden, head_type=head_type).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.state_alpha_net: Optional[StateAlphaNet] = None
        if cfg.algo == "sac":
            self.actor = SACActor(cfg.obs_dim, cfg.act_dim, hidden_dim=hidden).to(device)
            self.actor_target = None
            self.target_entropy = -float(cfg.act_dim)
            if cfg.arm == "oracle_mt_popart":
                self.log_alpha = nn.Parameter(
                    torch.full((cfg.num_tasks,), math.log(cfg.init_alpha), dtype=torch.float32, device=device)
                )
                self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)
            elif cfg.arm == "veto1j_state_alpha":
                self.log_alpha = None
                self.state_alpha_net = StateAlphaNet(cfg.obs_dim, hidden_dim=256, init_alpha=cfg.init_alpha).to(device)
                self.alpha_opt = torch.optim.Adam(self.state_alpha_net.parameters(), lr=cfg.lr_alpha)
            else:
                self.log_alpha = nn.Parameter(
                    torch.tensor(math.log(cfg.init_alpha), dtype=torch.float32, device=device)
                )
                self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)
        elif cfg.algo == "td3":
            self.actor = TD3Actor(cfg.obs_dim, cfg.act_dim, hidden_dim=hidden).to(device)
            self.actor_target = copy.deepcopy(self.actor).to(device)
            for p in self.actor_target.parameters():
                p.requires_grad_(False)
            self.log_alpha = None
            self.alpha_opt = None
        else:
            raise ValueError(f"Unknown algo: {cfg.algo}")

        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)

        self.uses_sensor = cfg.arm in ("lapeq_ac", "lapeq_ac_no_ent", "veto1g_pointwise_no_js")
        if self.uses_sensor:
            self.sensor = LapEqSensor(
                obs_dim=cfg.obs_dim,
                hidden_dim=cfg.sensor_hidden,
                num_bins=cfg.sensor_bins,
                tau_ema=cfg.tau,  # Matched to tau_theta = 0.005 (P0 #1)
            ).to(device)
            self.sensor_opt = torch.optim.Adam(self.sensor.parameters(), lr=cfg.lr_sensor)
        else:
            self.sensor = None
            self.sensor_opt = None

        self.register_buffer("global_ret_var", torch.tensor(1.0, dtype=torch.float32, device=device))
        self.register_buffer("global_ret_mean", torch.tensor(0.0, dtype=torch.float32, device=device))
        self.register_buffer("global_pct_lo", torch.tensor(-1.0, dtype=torch.float32, device=device))
        self.register_buffer("global_pct_hi", torch.tensor(1.0, dtype=torch.float32, device=device))

        self.register_buffer("oracle_mu", torch.zeros(cfg.num_tasks, dtype=torch.float32, device=device))
        self.register_buffer("oracle_sigma", torch.ones(cfg.num_tasks, dtype=torch.float32, device=device))
        self.register_buffer("oracle_init", torch.zeros(cfg.num_tasks, dtype=torch.bool, device=device))

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor, evaluate: bool = False) -> torch.Tensor:
        obs_n = self.obs_norm(obs.to(self.device, dtype=torch.float32))
        if self.cfg.algo == "sac":
            if evaluate:
                return self.actor.act_eval(obs_n)
            act, _, _ = self.actor.sample(obs_n)
            return act
        act = self.actor.act_eval(obs_n)
        if not evaluate:
            act = (act + self.cfg.expl_noise * torch.randn_like(act)).clamp(-1.0, 1.0)
        return act

    def _get_alpha(
        self, obs_n: Optional[torch.Tensor] = None, task_id: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.cfg.arm == "veto1j_state_alpha":
            assert self.state_alpha_net is not None and obs_n is not None
            return self.state_alpha_net(obs_n)
        assert self.log_alpha is not None
        alpha = self.log_alpha.exp().clamp(1e-5, 1e4)
        if self.cfg.arm == "oracle_mt_popart":
            assert task_id is not None
            return alpha[task_id]
        return alpha

    def warmup_sensor(self, buf: EpisodicReplayBuffer, steps: int = 250, batch_size: int = 256) -> None:
        """Pre-train LapEqSensor purely on exogenous initial-episode MC returns G_t, then hard-sync EMA."""
        if not self.uses_sensor or self.sensor is None or self.sensor_opt is None:
            return
        lam = 0.0 if self.cfg.arm == "veto1g_pointwise_no_js" else self.cfg.lambda_tr
        for _ in range(steps):
            b = buf.sample(batch_size)
            obs_n = self.obs_norm(b["obs"])
            partner_n = self.obs_norm(b["partner_obs"])
            loss, _ = self.sensor.compute_loss(obs_n, partner_n, b["mc_ret"], lambda_tr=lam)
            self.sensor_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.sensor.parameters(), 10.0)
            self.sensor_opt.step()
        self.sensor.sync_ema_hard()

    def update(self, buf: EpisodicReplayBuffer, batch_size: int = 256) -> Dict[str, float]:
        self.total_updates += 1
        b = buf.sample(batch_size)
        obs_n = self.obs_norm(b["obs"])
        next_obs_n = self.obs_norm(b["next_obs"])
        act = b["act"]
        rew = b["rew"]
        not_done = 1.0 - b["done"]
        task_id = b["task_id"]
        arm = self.cfg.arm
        gamma = self.cfg.gamma

        # ------------------------------------------------------------------
        # 1. Decode scale stats (strictly detached)
        # ------------------------------------------------------------------
        if self.uses_sensor and self.sensor is not None:
            mu_s, S_s, mu_sp, S_sp = self.sensor.decode_ema_pair(obs_n, next_obs_n)
        elif arm == "veto1i_ep_traj_norm":
            # 3-line Per-Episode Trajectory Return Norm: exact S(s')/S(s) === 1.0000
            mu_s = b["ep_mu"]
            S_s = b["ep_S"].clamp(min=1e-3)
            mu_sp = mu_s
            S_sp = S_s
        elif arm == "oracle_mt_popart":
            mu_s = self.oracle_mu[task_id]
            S_s = self.oracle_sigma[task_id].clamp(min=1e-3)
            mu_sp = mu_s
            S_sp = S_s
        elif arm == "veto1b_simbav2_global":
            mu_s = torch.zeros_like(rew)
            S_s = torch.sqrt(self.global_ret_var).clamp(min=1e-3).expand_as(rew)
            mu_sp = mu_s
            S_sp = S_s
        else:
            mu_s = torch.zeros_like(rew)
            S_s = torch.ones_like(rew)
            mu_sp = mu_s
            S_sp = S_s

        # ------------------------------------------------------------------
        # 2. Bellman Target
        # ------------------------------------------------------------------
        with torch.no_grad():
            if self.cfg.algo == "sac":
                next_act, next_logp, _ = self.actor.sample(next_obs_n)
            else:
                assert self.actor_target is not None
                noise = (torch.randn_like(act) * self.cfg.target_noise).clamp(
                    -self.cfg.noise_clip, self.cfg.noise_clip
                )
                next_act = (self.actor_target(next_obs_n) + noise).clamp(-1.0, 1.0)
                next_logp = torch.zeros_like(rew)

            tq1_tilde, tq2_tilde = self.critic_target.q_values(next_obs_n, next_act)
            tq_tilde = torch.minimum(tq1_tilde, tq2_tilde)

            uses_normalized_q = self.uses_sensor or arm in (
                "veto1i_ep_traj_norm",
                "oracle_mt_popart",
                "veto1b_simbav2_global",
            )
            tq_raw = mu_sp + S_sp * tq_tilde if uses_normalized_q else tq_tilde

            if self.cfg.algo == "sac":
                alpha_next = self._get_alpha(
                    obs_n=next_obs_n if arm == "veto1j_state_alpha" else None,
                    task_id=task_id if arm == "oracle_mt_popart" else None,
                )
                if arm in ("lapeq_ac", "veto1g_pointwise_no_js", "veto1i_ep_traj_norm", "oracle_mt_popart", "veto1b_simbav2_global"):
                    ent_term = alpha_next * S_sp * next_logp
                else:
                    ent_term = alpha_next * next_logp
                y_raw = rew + gamma * not_done * (tq_raw - ent_term)
            else:
                y_raw = rew + gamma * not_done * tq_raw

            # Update non-sensor statistics
            if arm == "veto1b_simbav2_global":
                b_mean = b["mc_ret"].mean()
                b_var = b["mc_ret"].var(unbiased=False).clamp(min=1e-6)
                tau_g = 0.05 if self.total_updates <= 200 else 0.005
                self.global_ret_mean.lerp_(b_mean, tau_g)
                self.global_ret_var.lerp_(b_var, tau_g)
                S_s = torch.sqrt(self.global_ret_var).clamp(min=1e-3).expand_as(rew)
            elif arm == "veto1d_dreamerv3_pct":
                p05 = torch.quantile(y_raw, 0.05)
                p95 = torch.quantile(y_raw, 0.95)
                tau_g = 0.05 if self.total_updates <= 200 else 0.01
                self.global_pct_lo.lerp_(p05, tau_g)
                self.global_pct_hi.lerp_(p95, tau_g)
            elif arm == "veto1e_hlgauss_only":
                tau_g = 0.1 if self.total_updates <= 200 else 0.01
                self.critic.head1.update_support(y_raw, tau=tau_g)
                self.critic.head2.update_support(y_raw, tau=tau_g)
                self.critic_target.head1.v_min.copy_(self.critic.head1.v_min)
                self.critic_target.head1.v_max.copy_(self.critic.head1.v_max)
                self.critic_target.head2.v_min.copy_(self.critic.head2.v_min)
                self.critic_target.head2.v_max.copy_(self.critic.head2.v_max)
            elif arm == "oracle_mt_popart":
                tau_o = 0.05 if self.total_updates <= 200 else 0.005
                for k in range(self.cfg.num_tasks):
                    mk_mask = task_id == k
                    if mk_mask.sum() >= 2:
                        yk = b["mc_ret"][mk_mask]
                        mk = yk.mean()
                        sk = yk.std(unbiased=False).clamp(min=1e-3)
                        if not self.oracle_init[k]:
                            self.oracle_mu[k] = mk
                            self.oracle_sigma[k] = sk
                            self.oracle_init[k] = True
                        else:
                            self.oracle_mu[k].lerp_(mk, tau_o)
                            self.oracle_sigma[k].lerp_(sk, tau_o)
                mu_s = self.oracle_mu[task_id]
                S_s = self.oracle_sigma[task_id].clamp(min=1e-3)

            if uses_normalized_q:
                y_critic_target = ((y_raw - mu_s) / S_s).clamp(-100.0, 100.0)
            else:
                y_critic_target = y_raw

        # ------------------------------------------------------------------
        # 3. Sensor Update on Exogenous MC Returns G_t + Same-Episode Pairs (P0 #1 & #2)
        #    Amortized every sensor_update_every steps (with matched effective EMA tau)
        # ------------------------------------------------------------------
        metrics: Dict[str, float] = {}
        if (
            self.uses_sensor
            and self.sensor is not None
            and self.sensor_opt is not None
            and (self.total_updates % self.cfg.sensor_update_every == 0)
        ):
            sb = buf.sample_recent(batch_size, window=self.cfg.sensor_recency_window)
            s_obs_n = self.obs_norm(sb["obs"])
            s_partner_n = self.obs_norm(sb["partner_obs"])
            lam = 0.0 if arm == "veto1g_pointwise_no_js" else self.cfg.lambda_tr
            sensor_loss, s_info = self.sensor.compute_loss(
                s_obs_n, s_partner_n, sb["mc_ret"], lambda_tr=lam
            )
            self.sensor_opt.zero_grad(set_to_none=True)
            sensor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.sensor.parameters(), 10.0)
            self.sensor_opt.step()
            # Keep effective EMA rate matched to tau_theta per RL step
            eff_tau = 1.0 - (1.0 - self.cfg.tau) ** self.cfg.sensor_update_every
            self.sensor.ema_update(tau_override=eff_tau)
            metrics.update(s_info)

        # ------------------------------------------------------------------
        # 4. Critic Update
        # ------------------------------------------------------------------
        critic_loss = self.critic.critic_loss(obs_n, act, y_critic_target)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()
        metrics["critic_loss"] = float(critic_loss.detach().item())

        # ------------------------------------------------------------------
        # 5. Actor (+ Alpha for SAC) Update
        # ------------------------------------------------------------------
        do_actor = (self.cfg.algo == "sac") or (self.total_updates % self.cfg.policy_delay == 0)
        if do_actor:
            for p in self.critic.parameters():
                p.requires_grad_(False)

            if self.cfg.algo == "sac":
                pi_act, logp, _ = self.actor.sample(obs_n)
            else:
                pi_act = self.actor(obs_n)
                logp = torch.zeros_like(rew)

            if arm == "veto1f_grad_norm":
                act_for_q = UnitGradPerState.apply(pi_act)
            elif arm == "veto1f_smooth":
                act_for_q = SmoothGradNormPerState.apply(pi_act, self.cfg.smooth_grad_c)
            else:
                act_for_q = pi_act

            q1_pi, q2_pi = self.critic.q_values(obs_n, act_for_q)
            q_pi = torch.minimum(q1_pi, q2_pi) if self.cfg.algo == "sac" else q1_pi

            if arm in ("lapeq_ac", "veto1g_pointwise_no_js", "veto1i_ep_traj_norm", "oracle_mt_popart", "veto1b_simbav2_global"):
                if self.cfg.algo == "sac":
                    alpha_det = self._get_alpha(task_id=task_id if arm == "oracle_mt_popart" else None).detach()
                    actor_loss = (alpha_det * logp - q_pi).mean()
                else:
                    actor_loss = -q_pi.mean()
            elif arm == "lapeq_ac_no_ent":
                if self.cfg.algo == "sac":
                    alpha_det = self._get_alpha().detach()
                    actor_loss = ((alpha_det / S_s.clamp(min=1e-3)) * logp - q_pi).mean()
                else:
                    actor_loss = -q_pi.mean()
            elif arm in ("veto1h_symlog_q", "veto1j_state_alpha"):
                # 1-line symlog(Q) Actor (P0 #3)
                q_sym = symlog(q_pi)
                if self.cfg.algo == "sac":
                    alpha_det = self._get_alpha(
                        obs_n=obs_n if arm == "veto1j_state_alpha" else None
                    ).detach()
                    actor_loss = (alpha_det * logp - q_sym).mean()
                else:
                    actor_loss = -q_sym.mean()
            elif arm == "veto1c_td3bc_qnorm":
                denom = q_pi.detach().abs().mean().clamp(min=1e-3)
                if self.cfg.algo == "sac":
                    alpha_det = self._get_alpha().detach()
                    actor_loss = (alpha_det * logp - q_pi / denom).mean()
                else:
                    actor_loss = -(q_pi / denom).mean()
            elif arm == "veto1d_dreamerv3_pct":
                denom = (self.global_pct_hi - self.global_pct_lo).clamp(min=1e-3)
                if self.cfg.algo == "sac":
                    alpha_det = self._get_alpha().detach()
                    actor_loss = (alpha_det * logp - q_pi / denom).mean()
                else:
                    actor_loss = -(q_pi / denom).mean()
            else:
                if self.cfg.algo == "sac":
                    alpha_det = self._get_alpha().detach()
                    actor_loss = (alpha_det * logp - q_pi).mean()
                else:
                    actor_loss = -q_pi.mean()

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor_opt.step()

            for p in self.critic.parameters():
                p.requires_grad_(True)

            metrics["actor_loss"] = float(actor_loss.detach().item())

            if self.cfg.algo == "sac" and self.alpha_opt is not None:
                if arm == "oracle_mt_popart":
                    assert self.log_alpha is not None
                    alpha_loss = -(self.log_alpha[task_id] * (logp.detach() + self.target_entropy)).mean()
                elif arm == "veto1j_state_alpha":
                    assert self.state_alpha_net is not None
                    alpha_s = self.state_alpha_net(obs_n)
                    alpha_loss = -(alpha_s * (logp.detach() + self.target_entropy)).mean()
                else:
                    assert self.log_alpha is not None
                    alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
                self.alpha_opt.zero_grad(set_to_none=True)
                alpha_loss.backward()
                if arm == "veto1j_state_alpha" and self.state_alpha_net is not None:
                    torch.nn.utils.clip_grad_norm_(self.state_alpha_net.parameters(), 10.0)
                self.alpha_opt.step()

            with torch.no_grad():
                if self.actor_target is not None:
                    for p, pt in zip(self.actor.parameters(), self.actor_target.parameters()):
                        pt.data.lerp_(p.data, self.cfg.tau)

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.lerp_(p.data, self.cfg.tau)

        return metrics
