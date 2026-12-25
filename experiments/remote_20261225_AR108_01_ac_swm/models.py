"""Matched-backbone JEPA World Models for AR108-01 (AC-SWM).

All arms share the exact same GroupNorm ResNet visual encoder (NO BatchNorm, zero
cross-episode batch leakage) and matched MLP transition capacity in strict torch.float32.

Incorporates all external-review (strategy HOLD) P0 mathematical upgrades:
  - Ours_AC_SWM_InnovCov: 3-line single-Cholesky action-innovation covariance regularizer
    with stop-grad on predictor theta (F_theta receives ONLY prediction MSE), eliminating
    Sigma_err^{-1} blowup and O(1/sqrt(eps)) ego-arm variance monopoly over noisy cubes.
  - Ours_AC_SWM_CMIRatio: original multi-horizon Gaussian CMI log-det ratio (tested
    side-by-side to empirically test the O(1/sqrt(eps)) monopoly theorem).
  - Veto1_Hstep_IDM_Slow: H-step IDM (SMWM-H/ACDF) + Forward JEPA + Dirichlet slowness
    (zero log-det, zero G_psi).
  - Veto1_Hstep_ActInfoNCE_Slow: non-parametric H-step Action-Contrastive InfoNCE +
    Dirichlet slowness (replaces strawman unconditional-logdet NoCMI ablation).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call


CLEAN_GATE_ARMS = [
    "CTWM",
    "LeWM_SIGReg",
]

STAGE0A_ARMS = [
    "CTWM",
    "Veto1_TrajCentered_CTWM",
    "Veto1_CSP_CosAnneal",
    "AD_JEPA_Hstep",
    "Veto1_Hstep_IDM_Slow",
    "Veto1_Hstep_ActInfoNCE_Slow",
]

STAGE0B_ARMS = [
    "Ours_AC_SWM_InnovCov",
    "Ours_AC_SWM_CMIRatio",
    "Abl_SingleStep_InnovCov",
    "Abl_SingleStep_CMI",
]

ALL_ARMS = [
    "CTWM",
    "LeWM_SIGReg",
    "Veto1_TrajCentered_CTWM",
    "Veto1_CSP_CosAnneal",
    "AD_JEPA_Hstep",
    "Veto1_IDM_JEPA",
    "Veto1_Hstep_IDM_Slow",
    "Veto1_Hstep_ActInfoNCE_Slow",
    "Ours_AC_SWM_InnovCov",
    "Ours_AC_SWM_CMIRatio",
    "Abl_SingleStep_InnovCov",
    "Abl_SingleStep_CMI",
]


class ResBlockGN(nn.Module):
    def __init__(self, ch: int, groups: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(groups, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(groups, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class VisualEncoder(nn.Module):
    """~1.3M-param DrQ-v2/LeWM-style GroupNorm ConvNet encoder: (B, 3, 64, 64) -> (B, d)."""

    def __init__(self, latent_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),      # 32x32
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),     # 16x16
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),    # 8x8
            ResBlockGN(128, groups=8),
            nn.Conv2d(128, 192, kernel_size=4, stride=2, padding=1),   # 4x4
            ResBlockGN(192, groups=8),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192 * 4 * 4, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x * 2.0 - 1.0)
        return self.head(h)


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 384) -> None:
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = self.norm_out(h + self.block1(h))
        return self.out(F.silu(h))


class ActionPrior(nn.Module):
    """Lightweight state-conditioned Gaussian behavior prior q_omega(a | sg(z_{t-k:t}))."""

    def __init__(self, latent_dim: int, hist_len: int, action_dim: int, hidden_dim: int = 192) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim * hist_len, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim * 2),
        )

    def forward(self, ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.net(ctx)
        mu, log_std = out.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -3.0, 1.0)
        return mu, log_std

    def nll_loss(self, ctx: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        mu, log_std = self.forward(ctx)
        var = torch.exp(2.0 * log_std)
        return 0.5 * (((action - mu) ** 2) / var + 2.0 * log_std).mean()

    @torch.no_grad()
    def sample(self, ctx: torch.Tensor, num_samples: int, action_limit: float = 1.0) -> torch.Tensor:
        mu, log_std = self.forward(ctx)
        std = torch.exp(log_std)
        eps = torch.randn((num_samples,) + mu.shape, device=mu.device, dtype=mu.dtype)
        samples = mu.unsqueeze(0) + std.unsqueeze(0) * eps
        return torch.clamp(samples, -action_limit, action_limit)


def _cov_matrix(x: torch.Tensor) -> torch.Tensor:
    """Strictly FP32 symmetrized empirical covariance of (N, D)."""
    x = x - x.mean(dim=0, keepdim=True)
    n = max(1, x.shape[0] - 1)
    cov = (x.T @ x) / float(n)
    return 0.5 * (cov + cov.T)


def logdet_cov(x: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    """Compute log det(Cov(x) + eps * I) stably in strict FP32 via single Cholesky."""
    d = x.shape[-1]
    cov = _cov_matrix(x)
    eye = torch.eye(d, device=x.device, dtype=torch.float32)
    mat = cov + float(eps) * eye
    L = torch.linalg.cholesky(mat)
    return 2.0 * torch.log(torch.diagonal(L)).sum()


def vicreg_loss(z: torch.Tensor, target_std: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    z_c = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_c.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(target_std - std).mean()
    cov = _cov_matrix(z)
    d = z.shape[-1]
    off_diag = cov - torch.diag(torch.diagonal(cov))
    cov_loss = (off_diag ** 2).sum() / float(d)
    return var_loss, cov_loss


def sigreg_loss(z: torch.Tensor, num_slices: int = 32) -> torch.Tensor:
    d = z.shape[-1]
    proj = torch.randn((d, num_slices), device=z.device, dtype=torch.float32)
    proj = proj / (proj.norm(dim=0, keepdim=True) + 1e-8)
    s = z @ proj
    t_grid = torch.linspace(-2.5, 2.5, 17, device=z.device, dtype=torch.float32)
    angles = s.unsqueeze(-1) * t_grid.view(1, 1, -1)
    cf_real = torch.cos(angles).mean(dim=0)
    cf_imag = torch.sin(angles).mean(dim=0)
    target = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    weights = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    return (((cf_real - target) ** 2 + cf_imag ** 2) * weights).mean()


class WorldModelArm(nn.Module):
    """Unified matched-backbone wrapper implementing all Clean-Gate, Stage-0a, and Stage-0b arms."""

    def __init__(
        self,
        arm_name: str,
        action_dim: int,
        latent_dim: int = 64,
        hist_len: int = 3,
        horizons: Sequence[int] = (1, 4, 8),
        action_limit: float = 1.0,
        cmi_eps: float = 1e-2,
        num_center_samples: int = 4,
        center_mode: str = "prior",
    ) -> None:
        super().__init__()
        if arm_name not in ALL_ARMS:
            raise ValueError(f"Unknown arm_name: {arm_name}")
        self.arm_name = arm_name
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.hist_len = int(hist_len)
        self.horizons = tuple(sorted(int(h) for h in horizons))
        self.max_h = max(self.horizons)
        self.action_limit = float(action_limit)
        self.cmi_eps = float(cmi_eps)
        self.num_center_samples = int(num_center_samples)
        self.center_mode = center_mode

        self.uses_auto_baseline = arm_name in {
            "Veto1_CSP_CosAnneal",
            "AD_JEPA_Hstep",
            "Ours_AC_SWM_InnovCov",
            "Ours_AC_SWM_CMIRatio",
            "Abl_SingleStep_InnovCov",
            "Abl_SingleStep_CMI",
        }
        self.uses_action_centering = arm_name in {
            "AD_JEPA_Hstep",
            "Ours_AC_SWM_InnovCov",
            "Ours_AC_SWM_CMIRatio",
            "Abl_SingleStep_InnovCov",
            "Abl_SingleStep_CMI",
        }
        self.uses_1step_idm = arm_name == "Veto1_IDM_JEPA"
        self.uses_hstep_idm = arm_name == "Veto1_Hstep_IDM_Slow"

        self.encoder = VisualEncoder(latent_dim=self.latent_dim)
        self.predictor = ResidualMLP(
            in_dim=self.latent_dim * self.hist_len + self.action_dim,
            out_dim=self.latent_dim,
            hidden_dim=384,
        )
        if self.uses_auto_baseline:
            self.auto_predictor = ResidualMLP(
                in_dim=self.latent_dim * self.hist_len,
                out_dim=self.latent_dim,
                hidden_dim=384,
            )
            self.action_prior = ActionPrior(
                latent_dim=self.latent_dim,
                hist_len=self.hist_len,
                action_dim=self.action_dim,
            )
        else:
            self.auto_predictor = None
            self.action_prior = None

        if self.uses_1step_idm:
            self.idm_head = nn.Sequential(
                nn.Linear(self.latent_dim * 2, 256),
                nn.SiLU(),
                nn.Linear(256, self.action_dim),
            )
        elif self.uses_hstep_idm:
            # 3-line H-step IDM head: predicts a_t given (z_t, z_{t+h}, h_onehot)
            self.idm_head = nn.Sequential(
                nn.Linear(self.latent_dim * 2 + len(self.horizons), 256),
                nn.SiLU(),
                nn.Linear(256, self.action_dim),
            )
        else:
            self.idm_head = None

    def encode_seq(self, obs_seq: torch.Tensor) -> torch.Tensor:
        B, T = obs_seq.shape[:2]
        flat = obs_seq.reshape(B * T, *obs_seq.shape[2:])
        z = self.encoder(flat)
        return z.reshape(B, T, self.latent_dim)

    def _auto_step(self, hist_z: torch.Tensor, detached_params: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        B = hist_z.shape[0]
        ctx = hist_z.reshape(B, -1)
        if detached_params is not None:
            return hist_z[:, -1, :] + functional_call(self.auto_predictor, detached_params, (ctx,))
        return hist_z[:, -1, :] + self.auto_predictor(ctx)

    def _delta_centered(
        self,
        hist_z: torch.Tensor,
        action: torch.Tensor,
        detached_pred_params: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B = hist_z.shape[0]
        ctx = hist_z.reshape(B, -1)
        if detached_pred_params is not None:
            raw_delta = functional_call(self.predictor, detached_pred_params, (torch.cat([ctx, action], dim=-1),))
        else:
            raw_delta = self.predictor(torch.cat([ctx, action], dim=-1))

        M = self.num_center_samples
        if self.center_mode == "prior" and self.action_prior is not None:
            # Strictly state-conditioned action prior q_omega(a | sg(ctx)) -> preserves conditional zero-mean lemma
            a_samples = self.action_prior.sample(ctx.detach(), num_samples=M, action_limit=self.action_limit)
        else:
            idx = torch.randint(0, B, (M, B), device=action.device)
            a_samples = action[idx]

        ctx_rep = ctx.unsqueeze(0).expand(M, B, -1).reshape(M * B, -1)
        a_rep = a_samples.reshape(M * B, -1)
        inp_rep = torch.cat([ctx_rep, a_rep], dim=-1)
        if detached_pred_params is not None:
            mean_delta = functional_call(self.predictor, detached_pred_params, (inp_rep,)).reshape(M, B, -1).mean(dim=0)
        else:
            mean_delta = self.predictor(inp_rep).reshape(M, B, -1).mean(dim=0)
        return raw_delta - mean_delta

    def step_predict(
        self,
        hist_z: torch.Tensor,
        action: torch.Tensor,
        detach_auto: bool = True,
        detached_pred_params: Optional[Dict[str, torch.Tensor]] = None,
        detached_auto_params: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if self.uses_action_centering:
            auto_next = self._auto_step(hist_z, detached_params=detached_auto_params)
            if detach_auto:
                auto_next = auto_next.detach()
            delta = self._delta_centered(hist_z, action, detached_pred_params=detached_pred_params)
            return auto_next + delta
        else:
            B = hist_z.shape[0]
            ctx = hist_z.reshape(B, -1)
            inp = torch.cat([ctx, action], dim=-1)
            if detached_pred_params is not None:
                return hist_z[:, -1, :] + functional_call(self.predictor, detached_pred_params, (inp,))
            return hist_z[:, -1, :] + self.predictor(inp)

    def rollout_predict(
        self,
        init_hist_z: torch.Tensor,
        actions: torch.Tensor,
        detach_auto: bool = True,
        detach_theta: bool = False,
    ) -> torch.Tensor:
        """Autoregressive H-step rollout.

        When detach_theta=True, predictor & auto_predictor parameters are detached via
        functional_call so gradients flow ONLY into init_hist_z (encoder phi), NEVER into theta/psi.
        """
        pred_p = {n: p.detach() for n, p in self.predictor.named_parameters()} if detach_theta else None
        auto_p = (
            {n: p.detach() for n, p in self.auto_predictor.named_parameters()}
            if (detach_theta and self.auto_predictor is not None)
            else None
        )
        hist = init_hist_z
        preds = []
        H = actions.shape[1]
        for h in range(H):
            z_next = self.step_predict(
                hist,
                actions[:, h, :],
                detach_auto=detach_auto,
                detached_pred_params=pred_p,
                detached_auto_params=auto_p,
            )
            preds.append(z_next)
            hist = torch.cat([hist[:, 1:, :], z_next.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)

    def rollout_auto(self, init_hist_z: torch.Tensor, steps: int) -> torch.Tensor:
        hist = init_hist_z
        preds = []
        for _ in range(steps):
            z_next = self._auto_step(hist)
            preds.append(z_next)
            hist = torch.cat([hist[:, 1:, :], z_next.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)

    def main_parameters(self) -> List[nn.Parameter]:
        params = list(self.encoder.parameters()) + list(self.predictor.parameters())
        if self.idm_head is not None:
            params += list(self.idm_head.parameters())
        return params

    def aux_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        if self.auto_predictor is not None:
            params += list(self.auto_predictor.parameters())
        if self.action_prior is not None:
            params += list(self.action_prior.parameters())
        return params

    def compute_aux_loss(self, z_seq_detached: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        assert self.auto_predictor is not None
        k = self.hist_len
        init_hist = z_seq_detached[:, :k, :]
        targets = z_seq_detached[:, k : k + self.max_h, :]
        auto_preds = self.rollout_auto(init_hist, steps=self.max_h)

        h_weights = {h: 1.0 / len(self.horizons) for h in self.horizons}
        loss_auto = torch.tensor(0.0, device=z_seq_detached.device, dtype=torch.float32)
        for h in self.horizons:
            loss_auto = loss_auto + h_weights[h] * F.mse_loss(auto_preds[:, h - 1, :], targets[:, h - 1, :])

        B, T, D = z_seq_detached.shape
        if T > k:
            ctx_all = torch.cat([z_seq_detached[:, i : i + k, :] for i in range(T - k)], dim=0)
            tgt_all = torch.cat([z_seq_detached[:, i + k, :] for i in range(T - k)], dim=0)
            loss_auto = loss_auto + 0.5 * F.mse_loss(self._auto_step(ctx_all), tgt_all)

        loss_prior = torch.tensor(0.0, device=z_seq_detached.device, dtype=torch.float32)
        if self.action_prior is not None:
            ctx0 = init_hist.reshape(B, -1)
            loss_prior = self.action_prior.nll_loss(ctx0, actions[:, 0, :])
            if T > k + 1 and actions.shape[1] >= 2:
                ctx1 = z_seq_detached[:, 1 : k + 1, :].reshape(B, -1)
                loss_prior = 0.5 * (loss_prior + self.action_prior.nll_loss(ctx1, actions[:, 1, :]))

        return loss_auto + 0.5 * loss_prior

    def compute_main_loss(
        self,
        obs_seq: torch.Tensor,
        actions: torch.Tensor,
        step: int,
        total_steps: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        k = self.hist_len
        z_seq = self.encode_seq(obs_seq)  # (B, k + max_h, D)
        init_hist = z_seq[:, :k, :]
        targets = z_seq[:, k : k + self.max_h, :]
        B, T, D = z_seq.shape

        preds = self.rollout_predict(init_hist, actions[:, : self.max_h, :], detach_auto=True)
        h_weights = {h: 1.0 / len(self.horizons) for h in self.horizons}
        loss_pred = torch.tensor(0.0, device=z_seq.device, dtype=torch.float32)
        for h in self.horizons:
            loss_pred = loss_pred + h_weights[h] * F.mse_loss(preds[:, h - 1, :], targets[:, h - 1, :])

        dz = z_seq[:, 1:, :] - z_seq[:, :-1, :]
        loss_slow = (dz ** 2).mean()
        loss_norm = (z_seq ** 2).mean()
        z_flat = z_seq.reshape(B * T, D)
        warm = min(1.0, float(step + 1) / max(1.0, 0.05 * float(total_steps)))

        metrics: Dict[str, float] = {
            "loss_pred": float(loss_pred.item()),
            "loss_slow": float(loss_slow.item()),
            "z_std": float(z_flat.std(dim=0).mean().item()),
        }

        if self.arm_name == "CTWM":
            # Calibrated CTWM: slowness beta=0.05 (avoids over-damping fast ego dynamics), gamma=0.20
            beta, mu, gamma = 0.05 * warm, 0.01 * warm, 0.20
            ld_per_dim = logdet_cov(z_flat, eps=self.cmi_eps) / float(D)
            loss = loss_pred + beta * loss_slow + mu * loss_norm - 0.5 * gamma * ld_per_dim
            metrics["logdet_z"] = float(ld_per_dim.item())

        elif self.arm_name == "Veto1_TrajCentered_CTWM":
            # Steelman Veto-1 #1: within-trajectory mean centering before log-det (kills static bg without collapsing)
            beta, mu, gamma = 0.02 * warm, 0.01 * warm, 0.35
            z_traj_centered = (z_seq - z_seq.mean(dim=1, keepdim=True)).reshape(B * T, D)
            ld_per_dim = logdet_cov(z_traj_centered, eps=self.cmi_eps) / float(D)
            var_floor = 0.0
            if warm < 1.0:
                var_l, _ = vicreg_loss(z_flat, target_std=0.5)
                var_floor = (1.0 - warm) * 0.25 * var_l
            loss = loss_pred + beta * loss_slow + mu * loss_norm - 0.5 * gamma * ld_per_dim + var_floor
            metrics["logdet_centered"] = float(ld_per_dim.item())

        elif self.arm_name == "Veto1_CSP_CosAnneal":
            with torch.no_grad():
                g1 = self._auto_step(init_hist.detach())
            r1 = targets[:, 0, :] - g1
            progress = min(1.0, float(step) / max(1.0, float(total_steps)))
            cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
            gamma = 0.25 * cos_mult
            cov_r1 = _cov_matrix(r1)
            ld_r1 = logdet_cov(r1, eps=self.cmi_eps)
            loss_whiten = 0.5 * (torch.diagonal(cov_r1).sum() / float(D) - ld_r1 / float(D))
            var_floor = 0.0
            if warm < 1.0:
                var_l, _ = vicreg_loss(z_flat, target_std=0.5)
                var_floor = (1.0 - warm) * 0.25 * var_l
            loss = loss_pred + gamma * loss_whiten + 0.01 * warm * loss_norm + var_floor
            metrics["csp_cos_mult"] = float(cos_mult)
            metrics["logdet_r1"] = float((ld_r1 / float(D)).item())

        elif self.arm_name == "AD_JEPA_Hstep":
            var_l, cov_l = vicreg_loss(z_flat, target_std=1.0)
            cos_sim = F.cosine_similarity(preds[:, 0, :], targets[:, 0, :], dim=-1).mean()
            loss = loss_pred + 0.2 * (1.0 - cos_sim) + 1.0 * var_l + 0.04 * cov_l + 0.01 * loss_norm
            metrics["vicreg_var"] = float(var_l.item())

        elif self.arm_name == "Veto1_IDM_JEPA":
            assert self.idm_head is not None
            var_l, cov_l = vicreg_loss(z_flat, target_std=1.0)
            sig_l = sigreg_loss(z_flat, num_slices=32)
            a_hat = self.idm_head(torch.cat([z_seq[:, k - 1, :], z_seq[:, k, :]], dim=-1))
            loss_idm = F.mse_loss(a_hat, actions[:, 0, :])
            loss = loss_pred + 1.0 * loss_idm + 0.5 * var_l + 0.04 * cov_l + 0.25 * sig_l
            metrics["loss_idm"] = float(loss_idm.item())

        elif self.arm_name == "Veto1_Hstep_IDM_Slow":
            # Lethal Veto-1 #1 (external review): H-step IDM (SMWM-H/ACDF) + Forward JEPA + Dirichlet slowness
            assert self.idm_head is not None
            z_t = z_seq[:, k - 1, :]
            loss_idm = torch.tensor(0.0, device=z_seq.device, dtype=torch.float32)
            for idx_h, h in enumerate(self.horizons):
                h_oh = torch.zeros((B, len(self.horizons)), device=z_seq.device, dtype=torch.float32)
                h_oh[:, idx_h] = 1.0
                z_th = targets[:, h - 1, :]
                a_hat = self.idm_head(torch.cat([z_t, z_th, h_oh], dim=-1))
                loss_idm = loss_idm + (1.0 / len(self.horizons)) * F.mse_loss(a_hat, actions[:, 0, :])
            var_l, cov_l = vicreg_loss(z_flat, target_std=1.0)
            beta, mu = 0.05 * warm, 0.01 * warm
            loss = loss_pred + 1.5 * loss_idm + beta * loss_slow + mu * loss_norm + 0.5 * var_l + 0.04 * cov_l
            metrics["loss_hstep_idm"] = float(loss_idm.item())

        elif self.arm_name == "Veto1_Hstep_ActInfoNCE_Slow":
            # Steelman Lethal Veto-1 #2: non-parametric H-step Action-Contrastive InfoNCE + Dirichlet slowness
            # Uses cosine-similarity logits (tau=0.15) + VICReg var hinge so it NEVER collapses trivially!
            K_neg = 15
            tau = 0.15
            neg_idx = torch.randint(0, B, (K_neg, B), device=z_seq.device)
            self_idx = torch.arange(B, device=z_seq.device).unsqueeze(0)
            neg_idx = torch.where(neg_idx == self_idx, (neg_idx + 1) % B, neg_idx)
            neg_acts = actions[neg_idx]
            hist_rep = init_hist.unsqueeze(0).expand(K_neg, B, k, D).reshape(K_neg * B, k, D)
            neg_preds = self.rollout_predict(
                hist_rep, neg_acts.reshape(K_neg * B, self.max_h, self.action_dim), detach_auto=True
            ).reshape(K_neg, B, self.max_h, D)

            loss_nce = torch.tensor(0.0, device=z_seq.device, dtype=torch.float32)
            for h in self.horizons:
                tgt_n = F.normalize(targets[:, h - 1, :], dim=-1)                           # (B, D)
                pos_n = F.normalize(preds[:, h - 1, :], dim=-1)                             # (B, D)
                neg_n = F.normalize(neg_preds[:, :, h - 1, :], dim=-1)                      # (K_neg, B, D)
                pos_sim = (tgt_n * pos_n).sum(dim=-1, keepdim=True)                         # (B, 1)
                neg_sim = (tgt_n.unsqueeze(0) * neg_n).sum(dim=-1).T                        # (B, K_neg)
                logits = torch.cat([pos_sim, neg_sim], dim=-1) / tau
                labels = torch.zeros(B, device=z_seq.device, dtype=torch.long)
                loss_nce = loss_nce + (1.0 / len(self.horizons)) * F.cross_entropy(logits, labels)

            beta, mu = 0.05 * warm, 0.02 * warm
            var_l, _ = vicreg_loss(z_flat, target_std=0.8)
            loss = loss_pred + 0.35 * loss_nce + beta * loss_slow + mu * loss_norm + 0.35 * var_l
            metrics["loss_act_infonce"] = float(loss_nce.item())

        elif self.arm_name == "LeWM_SIGReg":
            sig_l = sigreg_loss(z_flat, num_slices=32)
            var_l, cov_l = vicreg_loss(z_flat, target_std=1.0)
            loss = loss_pred + 0.5 * sig_l + 0.5 * var_l + 0.04 * cov_l
            metrics["sigreg"] = float(sig_l.item())

        elif self.arm_name in {"Ours_AC_SWM_InnovCov", "Abl_SingleStep_InnovCov"}:
            # Straight-Through Action-Innovation Covariance (exact P0 rescue objective):
            #   u_h^ST = (z_{t+h} - sg(G_psi^(h))) - sg(z_{t+h} - F_theta^(h))
            # Forward value == exact innovation F_theta^(h) - G_psi^(h) (0 on all distractors).
            # Grad w.r.t. theta == 0 (F_theta trained purely by prediction MSE).
            # Grad w.r.t. phi == (Cov(u_h) + eps*I)^{-1} u_h (full 1st-order grad even on linear additive dynamics!).
            # Uses exact calibrated Clean-Gate v5 hyperparameters (alpha=0.25, eps=1e-2, beta=0.05, mu=0.03)
            # with a 15% cold-start warmup (var_floor strictly 0.0 for the remaining 85% of training).
            with torch.no_grad():
                auto_preds = self.rollout_auto(init_hist.detach(), steps=self.max_h)
            cmi_horizons = (1,) if self.arm_name == "Abl_SingleStep_InnovCov" else self.horizons
            innov_ld = torch.tensor(0.0, device=z_seq.device, dtype=torch.float32)
            for h in cmi_horizons:
                r_past = targets[:, h - 1, :] - auto_preds[:, h - 1, :]
                r_err_sg = (targets[:, h - 1, :] - preds[:, h - 1, :]).detach()
                u_h_st = r_past - r_err_sg
                innov_ld = innov_ld + (1.0 / len(cmi_horizons)) * (0.5 * logdet_cov(u_h_st, eps=self.cmi_eps) / float(D))

            warm_cmi = min(1.0, float(step + 1) / max(1.0, 0.15 * float(total_steps)))
            beta, mu, alpha = 0.05 * warm_cmi, 0.03 * warm_cmi, 0.25
            var_floor = 0.0
            if warm_cmi < 1.0:
                var_l, _ = vicreg_loss(z_flat, target_std=0.5)
                var_floor = (1.0 - warm_cmi) * 0.25 * var_l
            loss = loss_pred + beta * loss_slow + mu * loss_norm - alpha * innov_ld + var_floor
            metrics["innov_logdet_per_dim"] = float(innov_ld.item())

        elif self.arm_name in {"Ours_AC_SWM_CMIRatio", "Abl_SingleStep_CMI"}:
            with torch.no_grad():
                auto_preds = self.rollout_auto(init_hist.detach(), steps=self.max_h)

            cmi_horizons = (1,) if self.arm_name == "Abl_SingleStep_CMI" else self.horizons
            cmi_per_dim = torch.tensor(0.0, device=z_seq.device, dtype=torch.float32)
            for h in cmi_horizons:
                r_past = targets[:, h - 1, :] - auto_preds[:, h - 1, :]
                r_err = targets[:, h - 1, :] - preds[:, h - 1, :]
                ld_past = logdet_cov(r_past, eps=self.cmi_eps)
                ld_err = logdet_cov(r_err, eps=self.cmi_eps)
                cmi_per_dim = cmi_per_dim + (1.0 / len(cmi_horizons)) * (0.5 * (ld_past - ld_err) / float(D))

            warm_cmi = min(1.0, float(step + 1) / max(1.0, 0.15 * float(total_steps)))
            beta, mu, alpha = 0.05 * warm_cmi, 0.03 * warm_cmi, 0.25
            var_floor = 0.0
            if warm_cmi < 1.0:
                var_l, _ = vicreg_loss(z_flat, target_std=0.5)
                var_floor = (1.0 - warm_cmi) * 0.25 * var_l
            loss = loss_pred + beta * loss_slow + mu * loss_norm - alpha * cmi_per_dim + var_floor
            metrics["cmi_nats_per_dim"] = float(cmi_per_dim.item())

        else:
            raise ValueError(f"Unhandled arm: {self.arm_name}")

        metrics["loss_total"] = float(loss.item())
        return loss, metrics
