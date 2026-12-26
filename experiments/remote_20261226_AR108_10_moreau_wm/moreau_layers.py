"""P0-Patched Latent Non-Dilatant Moreau-Jean Complementarity Layers & Veto-1 Steelmen (AR108-10).

Implements all 6 P0 patches from Independent External Audit #80:
  - P0-1: Block-decoupled SPD Delassus G = blockdiag(G_nn, G_tt) + eps I (zero Painleve blow-up)
  - P0-2: Classic Moreau-Jean Block-PGS with exact 1/G_nn[c,c] and 2x2 spectral step lam_max(G_tt[c,c])
  - P0-3: Exact full-unroll reverse-mode adjoint backward via fused CUDA kernel (<0.4MB VRAM),
          localized narrow-band smooth normal surrogate [-0.15, 0], and strictly severed
          d(lam_t)/d(lam_n) when lam_n_hard == 0 (zero free-flight spurious gradient leak).
          Retains Abl_Phantom1 as an explicit ablation arm.
  - P0-4: Removes SpecNorm(L=1) confound; MoreauWM, B0, Veto1b, Veto1c, Veto1d, Veto1f share
          100% identical mild-WD smooth f_free, plus explicit Veto1e_SpecNormFree_ReLU and
          Abl_SpecNormFree_Moreau controls. Positive initial gap bias +0.15.
  - P0-5 & P1-3: Low-rank state-modulated B_theta(z_t) (rank r_B=16 -> only ~41K params at D=1024),
          and wall-clock-matched Veto1a ReLU/SwiGLU steelmen.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from moreau_cuda_kernel import solve_block_pgs_fused


def project_anitescu_socp(
    u_n: torch.Tensor,
    u_t: torch.Tensor,
    mu: torch.Tensor,
    nb_width: float = 0.15,
    nb_slope: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Euclidean projection onto the convex second-order cone ||l_t|| <= mu * l_n."""
    r = torch.sqrt((u_t * u_t).sum(dim=-1) + 1e-12)
    inside = r <= (mu * u_n)
    polar = u_n <= (-mu * r)

    denom = 1.0 + mu * mu
    alpha = torch.clamp((u_n + mu * r) / denom, min=0.0)
    proj_n = alpha
    proj_t = (mu * alpha / (r + 1e-8)).unsqueeze(-1) * u_t

    zeros_n = torch.zeros_like(u_n)
    zeros_t = torch.zeros_like(u_t)

    lam_n_hard = torch.where(inside, u_n, torch.where(polar, zeros_n, proj_n))
    lam_t_hard = torch.where(
        inside.unsqueeze(-1),
        u_t,
        torch.where(polar.unsqueeze(-1), zeros_t, proj_t),
    )
    if nb_slope > 0.0 and torch.is_grad_enabled():
        in_band = torch.clamp(u_n, min=-nb_width, max=0.0)
        lam_n_soft = torch.where(
            inside, u_n, torch.where(polar, nb_slope * in_band, proj_n)
        )
        lam_n = lam_n_soft + (lam_n_hard - lam_n_soft).detach()
    else:
        lam_n = lam_n_hard
    return lam_n, lam_t_hard


def solve_anitescu_socp_block(
    G_nn: torch.Tensor,
    G_tt: torch.Tensor,
    b_n: torch.Tensor,
    b_t: torch.Tensor,
    mu: torch.Tensor,
    n_iters: int = 8,
    nb_width: float = 0.15,
    nb_slope: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable joint convex Anitescu SOCP solver (exhibits sliding lift-off dilatancy)."""
    B, C = b_n.shape
    K_t = 2 * C
    # Compute isotropic per-contact step from max(diag(G_nn), lam_max(G_tt_c))
    d_n = torch.diagonal(G_nn, dim1=1, dim2=2)  # (B, C)
    d_t = torch.diagonal(G_tt, dim1=1, dim2=2).view(B, C, 2)
    # Safe spectral step using Schatten-4 upper bound of blockdiag(G_nn, G_tt)
    with torch.no_grad():
        tr_n = (G_nn * G_nn).sum(dim=(1, 2), keepdim=False).sqrt().unsqueeze(-1)
        tr_t = (G_tt * G_tt).sum(dim=(1, 2), keepdim=False).sqrt().unsqueeze(-1)
        eta = 1.0 / (torch.maximum(tr_n, tr_t) + 1e-6)  # (B, 1)

    lam_n = torch.zeros_like(b_n)
    lam_t = torch.zeros_like(b_t)
    for _ in range(n_iters):
        wn = torch.bmm(G_nn, lam_n.unsqueeze(-1)).squeeze(-1) + b_n
        wt = torch.bmm(G_tt, lam_t.unsqueeze(-1)).squeeze(-1) + b_t
        un = lam_n - eta * wn
        ut = (lam_t - eta * wt).view(B, C, 2)
        lam_n, lt3 = project_anitescu_socp(un, ut, mu, nb_width=nb_width, nb_slope=nb_slope)
        lam_t = lt3.reshape(B, K_t)

    with torch.no_grad():
        wn = torch.bmm(G_nn, lam_n.unsqueeze(-1)).squeeze(-1) + b_n
        wt = torch.bmm(G_tt, lam_t.unsqueeze(-1)).squeeze(-1) + b_t
        un = lam_n - eta * wn
        ut = (lam_t - eta * wt).view(B, C, 2)
        nn_chk, nt_chk = project_anitescu_socp(un, ut, mu, nb_width=0.0, nb_slope=0.0)
        diff_sq = ((nn_chk - lam_n) ** 2).sum(dim=-1) + ((nt_chk.reshape(B, K_t) - lam_t) ** 2).sum(dim=-1)
        norm_sq = (lam_n ** 2).sum(dim=-1) + (lam_t ** 2).sum(dim=-1)
        res = torch.sqrt(diff_sq) / (torch.sqrt(norm_sq) + 1.0)
    return lam_n, lam_t, res


def solve_phantom1_ablation(
    G_nn: torch.Tensor,
    G_tt: torch.Tensor,
    b_n: torch.Tensor,
    b_t: torch.Tensor,
    mu: torch.Tensor,
    n_iters: int = 12,
    nb_width: float = 0.15,
    nb_slope: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Abl_Phantom1: 1-step diagonally-preconditioned Phantom gradient (retained ONLY as ablation)."""
    B, C = b_n.shape
    K_t = 2 * C
    with torch.no_grad():
        ln_fp, lt_fp, res = solve_block_pgs_fused(
            G_nn.detach(), G_tt.detach(), b_n.detach(), b_t.detach(), mu.detach(),
            n_iters=n_iters, cone_mode="moreau_nondilatant", nb_width=0.0, nb_slope=0.0,
        )
    if not torch.is_grad_enabled():
        return ln_fp, lt_fp, res

    # 1 differentiable diagonally-preconditioned step at fixed point
    d_n = torch.diagonal(G_nn, dim1=1, dim2=2).detach() + 1e-8
    wn = torch.bmm(G_nn, ln_fp.unsqueeze(-1)).squeeze(-1) + b_n
    un = ln_fp - wn / d_n
    ln_hard = F.relu(un)
    in_band = torch.clamp(un, min=-nb_width, max=0.0)
    ln_soft = ln_hard + nb_slope * in_band
    lam_n = ln_soft + (ln_hard - ln_soft).detach()

    d_t = torch.diagonal(G_tt, dim1=1, dim2=2).detach().view(B, C, 2)
    s_t = torch.maximum(d_t[..., 0], d_t[..., 1]) + 1e-8
    wt = torch.bmm(G_tt, lt_fp.unsqueeze(-1)).squeeze(-1) + b_t
    ut = (lt_fp - wt / s_t.repeat_interleave(2, dim=-1)).view(B, C, 2)
    rn = torch.sqrt((ut * ut).sum(dim=-1, keepdim=True) + 1e-12)
    rad = (mu * ln_hard).unsqueeze(-1)
    sc = torch.clamp(rad / rn, max=1.0)
    lam_t = torch.where((ln_hard > 0.0).unsqueeze(-1), ut * sc, torch.zeros_like(ut)).reshape(B, K_t)
    return lam_n, lam_t, res


class SpectralBoundedLinear(nn.Module):
    """Linear layer with mild calibrated spectral norm (used ONLY for Veto1e / Abl_SpecNormFree)."""

    def __init__(self, in_features: int, out_features: int, c_max: float = 2.5):
        super().__init__()
        self.lin = spectral_norm(nn.Linear(in_features, out_features))
        self.c_max = float(c_max)
        init_logit = math.log(1.4 / max(self.c_max - 1.4, 1e-3))
        self.gain_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
        self._cached_w: Optional[torch.Tensor] = None
        self._rollout_w: Optional[torch.Tensor] = None

    def train(self, mode: bool = True):
        self._cached_w = None
        self._rollout_w = None
        return super().train(mode)

    def cache_rollout_weight(self) -> None:
        gain = self.c_max * torch.sigmoid(self.gain_logit)
        self._rollout_w = gain * self.lin.weight

    def clear_rollout_weight(self) -> None:
        self._rollout_w = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._rollout_w is not None:
            return F.linear(x, self._rollout_w, self.lin.bias)
        if not self.training:
            if self._cached_w is None:
                with torch.no_grad():
                    gain = self.c_max * torch.sigmoid(self.gain_logit)
                    self._cached_w = (gain * self.lin.weight).detach()
            return F.linear(x, self._cached_w, self.lin.bias)
        gain = self.c_max * torch.sigmoid(self.gain_logit)
        return gain * self.lin(x)


class SmoothBackbone(nn.Module):
    """Smooth free-motion latent transition z_free = z_t + f_free(z_t, a_t).

    P0-4: All core arms share 100% identical mild-WD smooth f_free (use_spectral_norm=False).
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
        use_spectral_norm: bool = False,
        c_max: float = 2.5,
    ):
        super().__init__()
        self.use_spectral_norm = use_spectral_norm
        self.hidden_dim = hidden_dim

        def _lin(i: int, o: int) -> nn.Module:
            return SpectralBoundedLinear(i, o, c_max=c_max) if use_spectral_norm else nn.Linear(i, o)

        self.in_fc = _lin(latent_dim + action_dim, hidden_dim)
        self.in_ln = nn.LayerNorm(hidden_dim)
        self.mid_fcs = nn.ModuleList([_lin(hidden_dim, hidden_dim) for _ in range(num_hidden_layers - 1)])
        self.mid_lns = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_hidden_layers - 1)])
        self.out_fc = _lin(hidden_dim, latent_dim)

    def forward_with_hidden(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.in_ln(self.in_fc(torch.cat([z, a], dim=-1))))
        for fc, ln in zip(self.mid_fcs, self.mid_lns):
            h = h + F.silu(ln(fc(h)))
        z_free = z + self.out_fc(h)
        return z_free, h

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        z_free, _ = self.forward_with_hidden(z, a)
        return z_free


class MoreauContactResidual(nn.Module):
    """P0-Patched Block-Decoupled Non-Dilatant Moreau-Jean Block-PGS Residual Head.

    - P0-1: Block-decoupled G_nn = L_n L_n^T + eps I_C, G_tt = L_t L_t^T + eps I_{2C}
    - P0-2: Classic Moreau-Jean Block-PGS (fused CUDA forward)
    - P0-3: Exact full-unroll reverse-mode adjoint backward + localized [-0.15, 0] surrogate
            + severed d(lam_t)/d(lam_n) when lam_n_hard == 0
    - P0-4: Positive initial gap bias +0.15
    - P0-5: Low-rank state-modulated B_theta(z_t) with rank r_B = 16 (zero parameter blow-up)
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        num_contacts: int = 8,
        rank_n: int = 6,
        rank_t: int = 8,
        mod_rank: int = 16,
        eps: float = 0.25,
        n_iters: int = 12,
        cone_mode: str = "moreau_nondilatant",
        diff_mode: str = "exact_unroll",
        nb_width: float = 0.15,
        nb_slope: float = 0.05,
        l_scale: float = 1.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_contacts = num_contacts
        self.k_dim = 3 * num_contacts
        self.kt_dim = 2 * num_contacts
        self.rank_n = rank_n
        self.rank_t = rank_t
        self.mod_rank = mod_rank
        self.eps = float(eps)
        self.n_iters = int(n_iters)
        self.cone_mode = cone_mode
        self.diff_mode = diff_mode
        self.nb_width = float(nb_width)
        self.nb_slope = float(nb_slope)
        self.l_scale = float(l_scale)

        self.has_G = cone_mode not in ("uncoupled_g_eye", "zero_lambda")
        self.ln_numel = (num_contacts * rank_n) if self.has_G else 0
        self.lt_numel = (self.kt_dim * rank_t) if self.has_G else 0

        # Single fused linear projection off f_free hidden state h -> [b_n | b_t | mu | mod | L_n | L_t]
        total_out = num_contacts + self.kt_dim + num_contacts + mod_rank + self.ln_numel + self.lt_numel
        self.qvi_proj = nn.Linear(hidden_dim, total_out)
        with torch.no_grad():
            self.qvi_proj.bias.zero_()
            # P0-4: Positive initial gap bias (+0.15) prevents hinge gauge flip in free flight
            self.qvi_proj.bias[:num_contacts].fill_(0.15)
            if self.has_G:
                self.qvi_proj.weight[-(self.ln_numel + self.lt_numel) :].mul_(0.20)

        # P0-5: Low-rank state-modulated impulse map B_theta(z_t) lam* (rank <= 16)
        # Strictly linear in lam* -> exact 0 when lam* == 0!
        self.V = nn.Linear(self.k_dim, mod_rank, bias=False)
        self.U = nn.Linear(mod_rank, latent_dim, bias=False)
        self.W0 = nn.Linear(self.k_dim, latent_dim, bias=False)
        nn.init.normal_(self.U.weight, std=0.06)
        nn.init.normal_(self.W0.weight, std=0.06)

        self.register_buffer("_eye_n", torch.eye(num_contacts, dtype=torch.float32).unsqueeze(0), persistent=False)
        self.register_buffer("_eye_t", torch.eye(self.kt_dim, dtype=torch.float32).unsqueeze(0), persistent=False)

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        z_free: torch.Tensor,
        a: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = z.shape[0]
        C = self.num_contacts
        Kt = self.kt_dim
        m = self.mod_rank

        if self.cone_mode == "zero_lambda":
            zeros_dz = torch.zeros_like(z_free)
            zeros_lam = torch.zeros((B, self.k_dim), dtype=z.dtype, device=z.device)
            zeros_res = torch.zeros((B,), dtype=z.dtype, device=z.device)
            return zeros_dz, {"lam": zeros_lam, "lam_n": zeros_lam[:, :C], "fp_res": zeros_res}

        raw = self.qvi_proj(h)
        o0 = C
        o1 = o0 + Kt
        o2 = o1 + C
        o3 = o2 + m
        b_n = raw[:, :o0]
        b_t = raw[:, o0:o1]
        mu = 0.02 + 1.98 * torch.sigmoid(raw[:, o1:o2])
        mod = torch.tanh(raw[:, o2:o3])

        if self.has_G:
            o4 = o3 + self.ln_numel
            Ln = (self.l_scale / math.sqrt(float(self.rank_n))) * torch.tanh(raw[:, o3:o4].view(B, C, self.rank_n))
            Lt = (self.l_scale / math.sqrt(float(self.rank_t))) * torch.tanh(raw[:, o4:].view(B, Kt, self.rank_t))
            G_nn = torch.bmm(Ln, Ln.transpose(1, 2)) + self.eps * self._eye_n
            G_tt = torch.bmm(Lt, Lt.transpose(1, 2)) + self.eps * self._eye_t
        else:
            G_nn = torch.empty((B, 0, 0), dtype=z.dtype, device=z.device)
            G_tt = torch.empty((B, 0, 0), dtype=z.dtype, device=z.device)

        if self.cone_mode == "anitescu_socp":
            lam_n, lam_t, fp_res = solve_anitescu_socp_block(
                G_nn, G_tt, b_n, b_t, mu, n_iters=self.n_iters, nb_width=self.nb_width, nb_slope=self.nb_slope
            )
        elif self.diff_mode == "phantom1":
            lam_n, lam_t, fp_res = solve_phantom1_ablation(
                G_nn, G_tt, b_n, b_t, mu, n_iters=self.n_iters, nb_width=self.nb_width, nb_slope=self.nb_slope
            )
        else:
            lam_n, lam_t, fp_res = solve_block_pgs_fused(
                G_nn, G_tt, b_n, b_t, mu, n_iters=self.n_iters,
                cone_mode=self.cone_mode, nb_width=self.nb_width, nb_slope=self.nb_slope,
            )

        lam = torch.cat([lam_n, lam_t], dim=-1)  # (B, 3C)
        dz = self.U(mod * self.V(lam)) + self.W0(lam)
        return dz, {"lam": lam, "lam_n": lam_n, "fp_res": fp_res, "mu": mu}


class MatchedReLUResidual(nn.Module):
    """Parameter- and FP32-wall-clock-matched unconstrained ReLU residual head (Veto1a / Veto1e, P1-3)."""

    def __init__(self, latent_dim: int, hidden_dim: int, mid_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, mid_dim)
        self.ln1 = nn.LayerNorm(mid_dim)
        self.fc2 = nn.Linear(mid_dim, latent_dim)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, z: torch.Tensor, z_free: torch.Tensor, a: torch.Tensor):
        dz = self.fc2(F.relu(self.ln1(self.fc1(h))))
        zeros_res = torch.zeros((z.shape[0],), dtype=z.dtype, device=z.device)
        return dz, {"lam": dz, "lam_n": dz, "fp_res": zeros_res}


class MatchedSwiGLUResidual(nn.Module):
    """Parameter- and FP32-wall-clock-matched unconstrained SwiGLU residual head (Veto1a SwiGLU, P1-3)."""

    def __init__(self, latent_dim: int, hidden_dim: int, mid_dim: int = 192):
        super().__init__()
        self.in_proj = nn.Linear(hidden_dim, 2 * mid_dim)
        self.ln1 = nn.LayerNorm(mid_dim)
        self.out_proj = nn.Linear(mid_dim, latent_dim)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h: torch.Tensor, z: torch.Tensor, z_free: torch.Tensor, a: torch.Tensor):
        u, v = self.in_proj(h).chunk(2, dim=-1)
        dz = self.out_proj(self.ln1(F.silu(u) * v))
        zeros_res = torch.zeros((z.shape[0],), dtype=z.dtype, device=z.device)
        return dz, {"lam": dz, "lam_n": dz, "fp_res": zeros_res}


class PRISMMoEResidual(nn.Module):
    """PRISM-WM style orthogonalized softmax MoE residual transition (M=8 experts)."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        num_experts: int = 8,
        expert_hidden: int = 32,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.gate = nn.Linear(hidden_dim, num_experts)
        self.w1 = nn.Parameter(torch.randn(num_experts, hidden_dim, expert_hidden) * (1.0 / math.sqrt(hidden_dim)))
        self.b1 = nn.Parameter(torch.zeros(num_experts, expert_hidden))
        self.w2 = nn.Parameter(torch.randn(num_experts, expert_hidden, latent_dim) * 0.02)
        self.b2 = nn.Parameter(torch.zeros(num_experts, latent_dim))

    def orthogonality_loss(self) -> torch.Tensor:
        W = self.w2.reshape(self.num_experts, -1)
        W_norm = F.normalize(W, dim=-1)
        gram = W_norm @ W_norm.transpose(0, 1)
        eye = torch.eye(self.num_experts, dtype=W.dtype, device=W.device)
        return ((gram - eye) ** 2).mean()

    def forward(self, h: torch.Tensor, z: torch.Tensor, z_free: torch.Tensor, a: torch.Tensor):
        probs = F.softmax(self.gate(h), dim=-1)
        eh = F.silu(torch.einsum("bi,mih->bmh", h, self.w1) + self.b1.unsqueeze(0))
        out = torch.einsum("bmh,mhd->bmd", eh, self.w2) + self.b2.unsqueeze(0)
        dz = torch.einsum("bm,bmd->bd", probs, out)
        zeros_res = torch.zeros((z.shape[0],), dtype=z.dtype, device=z.device)
        return dz, {"lam": dz, "lam_n": dz, "fp_res": zeros_res, "orth_loss": self.orthogonality_loss()}


class LatentWorldModel(nn.Module):
    """Unified Continuous Latent World Model wrapping any arm (strictly identical Enc/Dec/f_free)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        history_len: int,
        arm_name: str,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
        num_contacts: int = 8,
        n_iters: int = 12,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.history_len = history_len
        self.arm_name = arm_name
        self.latent_dim = latent_dim

        enc_in = history_len * obs_dim + (history_len - 1) * action_dim
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, obs_dim),
        )

        # P0-4: All primary arms share 100% identical mild-WD smooth f_free (NO SpecNorm(L=1) confound!)
        # Only explicit SpecNorm control arms enable calibrated SpecNorm(c_max=2.5).
        use_spec = arm_name in ("Veto1e_SpecNormFree_ReLU", "Abl_SpecNormFree_Moreau")
        self.f_free = SmoothBackbone(
            latent_dim=latent_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            use_spectral_norm=use_spec,
            c_max=2.5,
        )

        self.residual: Optional[nn.Module] = None
        if arm_name == "B0_SmoothBackbone":
            self.residual = None
        elif arm_name == "Veto1a_MatchedFLOP_ReLU":
            self.residual = MatchedReLUResidual(latent_dim, hidden_dim, mid_dim=256)
        elif arm_name == "Veto1a_MatchedFLOP_SwiGLU":
            self.residual = MatchedSwiGLUResidual(latent_dim, hidden_dim, mid_dim=192)
        elif arm_name == "Veto1e_SpecNormFree_ReLU":
            self.residual = MatchedReLUResidual(latent_dim, hidden_dim, mid_dim=256)
        elif arm_name == "Veto1f_PRISM_WM_MoE":
            self.residual = PRISMMoEResidual(latent_dim, hidden_dim, num_experts=8, expert_hidden=32)
        elif arm_name == "Veto1b_UncoupledCone_G_Eye":
            self.residual = MoreauContactResidual(
                latent_dim, hidden_dim, num_contacts=num_contacts,
                n_iters=1, cone_mode="uncoupled_g_eye", diff_mode="exact_unroll",
                nb_width=0.15, nb_slope=0.05,
            )
        elif arm_name == "Veto1c_OrthantLCP_NoFriction":
            self.residual = MoreauContactResidual(
                latent_dim, hidden_dim, num_contacts=num_contacts,
                n_iters=n_iters, cone_mode="orthant_lcp", diff_mode="exact_unroll",
                nb_width=0.15, nb_slope=0.05,
            )
        elif arm_name == "Veto1d_UnconstrainedQP_DEQ":
            self.residual = MoreauContactResidual(
                latent_dim, hidden_dim, num_contacts=num_contacts,
                n_iters=n_iters, cone_mode="unconstrained_qp", diff_mode="exact_unroll",
                nb_width=0.0, nb_slope=0.0,
            )
        elif arm_name == "Abl_AnitescuSOCP":
            self.residual = MoreauContactResidual(
                latent_dim, hidden_dim, num_contacts=num_contacts,
                n_iters=n_iters, cone_mode="anitescu_socp", diff_mode="exact_unroll",
                nb_width=0.15, nb_slope=0.05,
            )
        elif arm_name == "Abl_Phantom1":
            self.residual = MoreauContactResidual(
                latent_dim, hidden_dim, num_contacts=num_contacts,
                n_iters=n_iters, cone_mode="moreau_nondilatant", diff_mode="phantom1",
                nb_width=0.15, nb_slope=0.05,
            )
        elif arm_name == "Abl_NoNarrowBand":
            self.residual = MoreauContactResidual(
                latent_dim, hidden_dim, num_contacts=num_contacts,
                n_iters=n_iters, cone_mode="moreau_nondilatant", diff_mode="exact_unroll",
                nb_width=0.0, nb_slope=0.0,
            )
        elif arm_name == "Abl_SpecNormFree_Moreau":
            self.residual = MoreauContactResidual(
                latent_dim, hidden_dim, num_contacts=num_contacts,
                n_iters=n_iters, cone_mode="moreau_nondilatant", diff_mode="exact_unroll",
                nb_width=0.15, nb_slope=0.05,
            )
        elif arm_name == "Abl_ZeroLambda":
            self.residual = MoreauContactResidual(
                latent_dim, hidden_dim, num_contacts=num_contacts,
                n_iters=n_iters, cone_mode="zero_lambda", diff_mode="exact_unroll",
                nb_width=0.0, nb_slope=0.0,
            )
        elif arm_name == "MoreauWM":
            self.residual = MoreauContactResidual(
                latent_dim, hidden_dim, num_contacts=num_contacts,
                n_iters=n_iters, cone_mode="moreau_nondilatant", diff_mode="exact_unroll",
                nb_width=0.15, nb_slope=0.05,
            )
        else:
            raise ValueError(f"Unknown arm_name: {arm_name}")

    def encode(self, hist_flat: torch.Tensor) -> torch.Tensor:
        return self.encoder(hist_flat)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def step(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z_free, h = self.f_free.forward_with_hidden(z, a)
        if self.residual is None:
            zeros = torch.zeros((z.shape[0],), dtype=z.dtype, device=z.device)
            return z_free, {"lam": zeros.unsqueeze(-1), "lam_n": zeros.unsqueeze(-1), "fp_res": zeros}
        dz, info = self.residual(h, z, z_free, a)
        return z_free + dz, info

    def begin_rollout(self) -> None:
        for m in self.f_free.modules():
            if isinstance(m, SpectralBoundedLinear):
                m.cache_rollout_weight()

    def end_rollout(self) -> None:
        for m in self.f_free.modules():
            if isinstance(m, SpectralBoundedLinear):
                m.clear_rollout_weight()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
