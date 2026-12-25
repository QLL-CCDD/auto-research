#!/usr/bin/env python3
"""
Core mathematical & neural primitives for AR101-08: Simplex-FB (Post-Review #44 Patched v2).

Incorporates ALL 5 P0/P1 surgical patches from independent red-team review #44:
  [P0-1] z-Conditional Antipodal Simplex Pessimism:
         L_OOD^pess = alpha_ood * D_KL(softmax(-beta * z) || F(s, a_ood, z))
         Replaces barycenter pullback to guarantee Q_{+z}(a_ood) < 0 AND Q_{-z}(a_ood) < 0
         simultaneously even in low-value states V*(s) < r_bar.
  [P0-2] Off-Diagonal Bregman-KL (Generalized I-Divergence) + Log-Space Linear EMA log(Z_bar_k):
         B_k(s^+) = exp(b_clip_k(s^+) - sg(log Z_bar_k)), b_clip = c * tanh(raw_b / c) (c in [8, 12]).
         Eliminates the batch-inclusive softmax B_k <= N cap and rare-state 1/N underestimate
         while preserving exact unbiased fixed point m* = (1-gamma)P/rho + gamma E[m_bar],
         strict blowup immunity (+E_rho[m] linear Bregman term), and O(N^2 d) single-SGEMM cost.
         Zero-shot inference uses M = 50,000-100,000 unlabeled states.
  [P1-3] NaN-free Hinge Bhattacharyya Prototype Diversity:
         U = exp(0.5 * log_softmax(b_logits, dim=0))^T (zero sqrt(0) NaN even at b=-105 in FP32)
         with hinge overlap penalty max(0, G_{kl} - tau_0)^2 (tau_0=0.25, weak lambda_div in [0.005, 0.05])
         preventing hard 1-hot K-means collapse (eff_proto_per_state >= 2.0).
  [P1-4] Official facebookresearch/controllable_agent preprocess=True two-stream ntanh architecture
         across ALL arms, plus 1-line Veto-1 steelmen: Pos-FB (softplus F, B + off-diag L2)
         and Huber/Symlog-L2 FB.
  [Strict FP32] allow_tf32=False everywhere.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 across CPU/CUDA (no TF32, no AMP)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def project_sphere(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Project vectors onto the radius-sqrt(d) hypersphere S^{d-1}."""
    d = z.shape[-1]
    norm = z.norm(dim=-1, keepdim=True).clamp_min(eps)
    return z * (math.sqrt(d) / norm)


def project_zero_mean_sphere(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Project vectors onto the zero-mean radius-sqrt(d) sphere S_0^{d-1}."""
    d = z.shape[-1]
    zc = z - z.mean(dim=-1, keepdim=True)
    norm = zc.norm(dim=-1, keepdim=True).clamp_min(eps)
    return zc * (math.sqrt(d) / norm)


def sample_zero_mean_sphere(batch_size: int, d: int, device: torch.device,
                            generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Sample isotropically from S_0^{d-1} = {z in R^d : 1^T z = 0, ||z||_2 = sqrt(d)}."""
    g = torch.randn((batch_size, d), device=device, dtype=torch.float32, generator=generator)
    return project_zero_mean_sphere(g)


def sample_sphere(batch_size: int, d: int, device: torch.device,
                  generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Sample isotropically from S^{d-1} = {z in R^d : ||z||_2 = sqrt(d)}."""
    g = torch.randn((batch_size, d), device=device, dtype=torch.float32, generator=generator)
    return project_sphere(g)


def soft_clip_logits(x: torch.Tensor, clip_val: float = 10.0) -> torch.Tensor:
    """Smooth logit bounding c * tanh(x / c) (c in [8, 12]) preventing FP32 exp overflow/underflow."""
    return clip_val * torch.tanh(x / clip_val)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm sign(x) * log(1 + |x|) for 1-line Symlog-L2 FB steelman."""
    return torch.sign(x) * torch.log1p(x.abs())


class SimbaV2Block(nn.Module):
    """Hyperspherical residual block (SimbaV2, ICML 2025) for EqualWC steelman."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.scale = nn.Parameter(torch.ones(dim) * 0.1)

    def _l2_norm(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1, eps=self.eps) * math.sqrt(x.shape[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = self.fc2(h)
        return self._l2_norm(x + self.scale * h)


def _orthogonal_init(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if m.bias is not None:
            m.bias.data.fill_(0.0)


def _build_mlp(in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 3,
               layernorm_first: bool = True, simba: bool = False) -> nn.Module:
    if simba:
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh()]
        for _ in range(max(1, num_layers - 1)):
            layers.append(SimbaV2Block(hidden_dim))
        layers.append(nn.Linear(hidden_dim, out_dim))
        net = nn.Sequential(*layers)
        net.apply(_orthogonal_init)
        return net

    layers = [nn.Linear(in_dim, hidden_dim)]
    if layernorm_first:
        layers.extend([nn.LayerNorm(hidden_dim), nn.Tanh()])
    else:
        layers.append(nn.ReLU())
    for _ in range(max(0, num_layers - 2)):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
    layers.append(nn.Linear(hidden_dim, out_dim))
    net = nn.Sequential(*layers)
    net.apply(_orthogonal_init)
    return net


class TwinForwardNet(nn.Module):
    """Official facebookresearch/controllable_agent preprocess=True two-stream ntanh forward encoder.

    Shared identically across ALL arms (FB, Pos-FB, Huber-FB, VC-FB, MC-FB, One-Step FB,
    Normalized-FB, Simplex-FB) for strict architectural parity.
    """

    def __init__(self, obs_dim: int, act_dim: int, z_dim: int,
                 hidden_dim: int = 1024, feature_dim: int = 512,
                 preprocess: bool = True, simba: bool = False) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.feature_dim = feature_dim
        self.preprocess = preprocess
        if preprocess:
            self.embed_sa_1 = nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, feature_dim), nn.ReLU(),
            )
            self.embed_sz_1 = nn.Sequential(
                nn.Linear(obs_dim + z_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, feature_dim), nn.ReLU(),
            )
            self.head_1 = _build_mlp(2 * feature_dim, hidden_dim, z_dim, num_layers=2,
                                     layernorm_first=False, simba=simba)

            self.embed_sa_2 = nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, feature_dim), nn.ReLU(),
            )
            self.embed_sz_2 = nn.Sequential(
                nn.Linear(obs_dim + z_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, feature_dim), nn.ReLU(),
            )
            self.head_2 = _build_mlp(2 * feature_dim, hidden_dim, z_dim, num_layers=2,
                                     layernorm_first=False, simba=simba)
            self.apply(_orthogonal_init)
        else:
            in_dim = obs_dim + act_dim + z_dim
            self.net_1 = _build_mlp(in_dim, hidden_dim, z_dim, num_layers=3, simba=simba)
            self.net_2 = _build_mlp(in_dim, hidden_dim, z_dim, num_layers=3, simba=simba)

    def forward(self, obs: torch.Tensor, act: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.preprocess:
            sa = torch.cat([obs, act], dim=-1)
            sz = torch.cat([obs, z], dim=-1)
            h1 = torch.cat([self.embed_sa_1(sa), self.embed_sz_1(sz)], dim=-1)
            h2 = torch.cat([self.embed_sa_2(sa), self.embed_sz_2(sz)], dim=-1)
            return self.head_1(h1), self.head_2(h2)
        x = torch.cat([obs, act, z], dim=-1)
        return self.net_1(x), self.net_2(x)


class BackwardNet(nn.Module):
    """Official FB backward encoder (3-layer ntanh MLP)."""

    def __init__(self, obs_dim: int, z_dim: int, hidden_dim: int = 512,
                 norm_l2: bool = False, simba: bool = False) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.norm_l2 = norm_l2
        self.net = _build_mlp(obs_dim, hidden_dim, z_dim, num_layers=3, simba=simba)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.net(obs)
        if self.norm_l2:
            out = project_sphere(out)
        return out


class TwoStreamActor(nn.Module):
    """Official controllable_agent preprocess=True deterministic tanh actor."""

    def __init__(self, obs_dim: int, z_dim: int, act_dim: int,
                 hidden_dim: int = 1024, feature_dim: int = 512,
                 preprocess: bool = True) -> None:
        super().__init__()
        self.preprocess = preprocess
        if preprocess:
            self.obs_net = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, feature_dim), nn.ReLU(),
            )
            self.obs_z_net = nn.Sequential(
                nn.Linear(obs_dim + z_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, feature_dim), nn.ReLU(),
            )
            self.policy = nn.Sequential(
                nn.Linear(2 * feature_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, act_dim),
            )
        else:
            self.policy = _build_mlp(obs_dim + z_dim, hidden_dim, act_dim, num_layers=3)
        self.apply(_orthogonal_init)

    def forward(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if self.preprocess:
            h = torch.cat([self.obs_net(obs), self.obs_z_net(torch.cat([obs, z], dim=-1))], dim=-1)
        else:
            h = torch.cat([obs, z], dim=-1)
        return torch.tanh(self.policy(h))


class LogZEMA(nn.Module):
    """Log-space unbiased linear EMA tracker for Z_k = E_rho[exp(b_k(s^+))].

    Updates Z_ema <- (1 - eta) * Z_ema + eta * mean_j exp(b_k(s'_j)) stably in log-space
    via torch.logaddexp, avoiding Jensen underestimation on rare peaked states.
    """

    def __init__(self, d: int, eta: float = 0.02) -> None:
        super().__init__()
        self.d = d
        self.eta = float(eta)
        self.register_buffer("log_z", torch.zeros(d, dtype=torch.float32))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, b_clip: torch.Tensor) -> torch.Tensor:
        """Update EMA with clipped logits [N, d] and return current log_Z [d]."""
        N = b_clip.shape[0]
        batch_log_z = torch.logsumexp(b_clip, dim=0) - math.log(N)
        step = int(self.steps.item())
        if step == 0:
            self.log_z.copy_(batch_log_z)
        else:
            # Fast early warmup 1/(step+1) transitioning cleanly to steady eta
            eff_eta = max(self.eta, 1.0 / float(step + 1))
            a = math.log(1.0 - eff_eta) + self.log_z
            b = math.log(eff_eta) + batch_log_z
            self.log_z.copy_(torch.logaddexp(a, b))
        self.steps.add_(1)
        return self.log_z


class SimplexFBMath:
    """Patched v2 mathematical operators for Simplex-FB."""

    @staticmethod
    def forward_simplex(f_logits: torch.Tensor, temp: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map forward logits [N, d] -> (F in Delta^{d-1}, log_F)."""
        scaled = f_logits / temp if temp != 1.0 else f_logits
        F_prob = F.softmax(scaled, dim=-1)
        log_F = F.log_softmax(scaled, dim=-1)
        return F_prob, log_F

    @staticmethod
    def backward_ema_basis(
        raw_b: torch.Tensor,
        log_z_ema: torch.Tensor,
        clip_val: float = 10.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Patched [P0-2] EMA-normalized basis densities B_k(s^+) = exp(b_clip_k - sg(log Z_bar_k)).

        Eliminates the batch-inclusive softmax B_k <= N cap and 1/N rare-state underestimate.
        Returns (B [N, d], log_B [N, d], b_clip [N, d]).
        """
        b_clip = soft_clip_logits(raw_b, clip_val=clip_val)
        log_B = b_clip - log_z_ema.detach().unsqueeze(0)
        B = torch.exp(log_B)
        return B, log_B, b_clip

    @staticmethod
    def backward_batch_basis(raw_b: torch.Tensor, clip_val: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batch-softmax basis P_k(j) = softmax_j(b_k(s'_j)), B = N * P (kept for Stage-0a ablation)."""
        b = soft_clip_logits(raw_b, clip_val=clip_val) if clip_val is not None else raw_b
        N = b.shape[0]
        P = F.softmax(b, dim=0)
        log_P = F.log_softmax(b, dim=0)
        B = float(N) * P
        return P, log_P, B

    @staticmethod
    def infer_z_from_rewards(
        raw_b_M: torch.Tensor,
        rewards_M: torch.Tensor,
        clip_val: Optional[float] = 10.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact O(1) closed-form zero-shot task inference on M unlabeled states (M=50k-100k recommended).

        Returns:
          z_raw: [d] = P_M^T r_M, so normalized value F^T z_raw in [min r, max r]
                 and discounted value Q_r = F^T z_raw / (1-gamma) in [min r, max r] / (1-gamma).
          z_sphere: [d] in S_0^{d-1}, strictly invariant to r -> alpha*r + c (alpha > 0).
        """
        r = rewards_M.reshape(-1)
        b = soft_clip_logits(raw_b_M, clip_val=clip_val) if clip_val is not None else raw_b_M
        P_M = F.softmax(b, dim=0)  # [M, d], each column sums to 1
        z_raw = torch.matmul(P_M.T, r)  # [d]
        r_centered = r - r.mean()
        z_sphere = project_zero_mean_sphere(torch.matmul(P_M.T, r_centered))
        return z_raw, z_sphere

    @staticmethod
    def bhattacharyya_diversity_loss(
        b_logits: torch.Tensor,
        tau_0: float = 0.25,
        log_B_ema: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Patched [P1-3] NaN-free hinge Bhattacharyya prototype diversity.

        When log_B_ema = b_clip - sg(log Z_bar) is provided (default for Simplex-FB), computes
        U = exp(0.5 * (log_B_ema - log N))^T so E[diag(U U^T)] = E_rho[B_k] = 1 AND rare-state
        prototypes absent from a batch (K=0) have U_{k,j} ~ 0 (ZERO false overlap penalty!).
        Otherwise falls back to batch-softmax U = exp(0.5 * log_softmax(b_logits, dim=0))^T.
        Both paths avoid torch.sqrt(0) completely (zero NaN even at b=-105 in FP32).
        Returns (loss, gram_matrix [d, d], eff_proto_per_state).
        """
        N = b_logits.shape[0]
        if log_B_ema is not None:
            log_P_eff = log_B_ema - math.log(N)
            U = torch.exp(0.5 * log_P_eff).T  # [d, N]
        else:
            log_P_eff = F.log_softmax(b_logits, dim=0)
            U = torch.exp(0.5 * log_P_eff).T  # [d, N], exact unit-norm rows
        G = torch.matmul(U, U.T)  # [d, d]
        d = G.shape[0]
        off_diag = ~torch.eye(d, dtype=torch.bool, device=G.device)
        loss = F.relu(G[off_diag] - tau_0).pow(2).mean()
        with torch.no_grad():
            # Effective prototypes per state computed via softmax across states then normalizing per state
            P_s = F.softmax(b_logits, dim=0) if log_B_ema is None else torch.exp(log_B_ema).clamp_min(1e-12)
            w = P_s / P_s.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            ent_s = -(w * torch.log(w.clamp_min(1e-12))).sum(dim=-1)
            eff_proto_per_state = float(torch.exp(ent_s).mean().item())
        return loss, G, eff_proto_per_state

    @staticmethod
    def ood_antipodal_pessimism_kl(
        f_ood_logits: torch.Tensor,
        z: torch.Tensor,
        beta: float = 1.5,
    ) -> torch.Tensor:
        """Patched [P0-1] z-conditional antipodal simplex pessimism.

        L_OOD^pess = D_KL(softmax(-beta * z) || F(s, a_ood, z)).
        Drives Q_{+z}(a_ood) < 0 AND Q_{-z}(a_ood) < 0 simultaneously on S_0^{d-1},
        staying safely pessimistic even in low-value states V*(s) < r_bar.
        """
        with torch.no_grad():
            p_pess = F.softmax(-beta * z, dim=-1)
            log_p_pess = F.log_softmax(-beta * z, dim=-1)
        log_F_ood = F.log_softmax(f_ood_logits, dim=-1)
        return (p_pess * (log_p_pess - log_F_ood)).sum(dim=-1).mean()

    @staticmethod
    def ood_simplex_cql_loss(f_ood_logits: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Simplex-CQL ablation: directly minimize Q_z(s, a_ood) = F(s, a_ood, z)^T z on Delta^{d-1}."""
        F_ood = F.softmax(f_ood_logits, dim=-1)
        return (F_ood * z).sum(dim=-1).mean()

    @staticmethod
    def ood_barycenter_kl(f_ood_logits: torch.Tensor) -> torch.Tensor:
        """Deprecated v1 barycenter pullback D_KL((1/d)1 || F) — kept ONLY for negative ablation."""
        d = f_ood_logits.shape[-1]
        log_F = F.log_softmax(f_ood_logits, dim=-1)
        return (-math.log(d) - log_F.mean(dim=-1)).mean()

    @staticmethod
    def bregman_kl_bellman_loss(
        F1: torch.Tensor,
        log_F1: torch.Tensor,
        F2: torch.Tensor,
        log_F2: torch.Tensor,
        B: torch.Tensor,
        log_B: torch.Tensor,
        target_F1: torch.Tensor,
        target_F2: torch.Tensor,
        target_B: torch.Tensor,
        gamma: float,
        eps: float = 1e-12,
    ) -> Dict[str, torch.Tensor]:
        """Patched [P0-2] Exact Off-Diagonal Bregman-KL (Generalized I-Divergence) Bellman Loss.

        L_Breg(m) = E_{j != i}[ m_{ij} - gamma * sg(m_bar_{ij}) * log(m_{ij}) ] - (1-gamma) * E_i[ log m_{ii} ].
        - Strictly unbiased fixed point m*(s,a,u) = (1-gamma) P(u|s,a)/rho(u) + gamma E[m_bar(s',a',u)]
        - Zero j=i self-inclusion bias and zero B_k <= N cap
        - Linear Bregman term +E_{j != i}[m_{ij}] enforces E_rho[m] = 1 and prevents B_k blowup exploit
        - Exact log-space diagonal via logsumexp(log_F + log_B)
        - Single [N, d] @ [d, N] SGEMM per head (exact O(N^2 d) parity with FB).
        """
        N = F1.shape[0]
        inv_off = 1.0 / float(N * (N - 1))
        off_w = 1.0 - torch.eye(N, dtype=torch.float32, device=F1.device)

        log_m1_diag = torch.logsumexp(log_F1 + log_B, dim=-1)
        log_m2_diag = torch.logsumexp(log_F2 + log_B, dim=-1)

        m1 = torch.matmul(F1, B.T)
        m2 = torch.matmul(F2, B.T)

        with torch.no_grad():
            tm1 = torch.matmul(target_F1, target_B.T)
            tm2 = torch.matmul(target_F2, target_B.T)
            tm_off_w = (0.5 * (tm1 + tm2)) * off_w

        m1_off_mean = (m1 * off_w).sum() * inv_off
        m2_off_mean = (m2 * off_w).sum() * inv_off

        loss_1 = (
            m1_off_mean
            - (1.0 - gamma) * log_m1_diag.mean()
            - gamma * (tm_off_w * torch.log(m1.clamp_min(eps))).sum() * inv_off
        )
        loss_2 = (
            m2_off_mean
            - (1.0 - gamma) * log_m2_diag.mean()
            - gamma * (tm_off_w * torch.log(m2.clamp_min(eps))).sum() * inv_off
        )
        loss = 0.5 * (loss_1 + loss_2)
        return {
            "loss": loss,
            "loss_1": loss_1,
            "loss_2": loss_2,
            "m1": m1,
            "m2": m2,
            "mean_m_off": 0.5 * (m1_off_mean + m2_off_mean),
            "mean_log_m_diag": 0.5 * (log_m1_diag.mean() + log_m2_diag.mean()),
        }

    @staticmethod
    def batch_softmax_kl_bellman_loss(
        F1: torch.Tensor,
        F2: torch.Tensor,
        P: torch.Tensor,
        target_F1: torch.Tensor,
        target_F2: torch.Tensor,
        target_P: torch.Tensor,
        gamma: float,
        eps: float = 1e-12,
    ) -> Dict[str, torch.Tensor]:
        """Batch-inclusive softmax KL loss (kept strictly for Stage-0a head-to-head vs Bregman-KL)."""
        N = F1.shape[0]
        eye = torch.eye(N, device=F1.device, dtype=torch.float32)
        with torch.no_grad():
            p_bar = 0.5 * (torch.matmul(target_F1, target_P.T) + torch.matmul(target_F2, target_P.T))
            q_target = (1.0 - gamma) * eye + gamma * p_bar
        p1 = torch.matmul(F1, P.T)
        p2 = torch.matmul(F2, P.T)
        ce1 = -(q_target * torch.log(p1.clamp_min(eps))).sum(dim=-1).mean()
        ce2 = -(q_target * torch.log(p2.clamp_min(eps))).sum(dim=-1).mean()
        return {"loss": 0.5 * (ce1 + ce2), "p1": p1, "p2": p2, "q_target": q_target}

    @staticmethod
    def simplex_entropy_ratio(F_simplex: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        """Mean normalized entropy H(F) / log(d) in [0, 1] to monitor softmax saturation."""
        d = F_simplex.shape[-1]
        ent = -(F_simplex * torch.log(F_simplex.clamp_min(eps))).sum(dim=-1)
        return (ent / math.log(d)).mean()
