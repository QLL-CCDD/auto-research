"""Parameter-matched 2D Neural Operator models sharing an identical FNO-2D backbone.

Full 12-arm matrix for AR103-01 (with all pre-audit baselines & conditioning):
  1. fno2d            (FNO-2D 1-step with residual skip)
  2. fno2d_pf         (FNO-2D + Pushforward with residual skip)
  3. fno2d_bptt5      (FNO-2D + 5-step Unrolled BPTT with residual skip)
  4. sgno             (Diagonal SGNO, arXiv:2602.18801)
  5. ssp_normality    (Coupled Matrix-ETD + Euclidean Normality Penalty, arXiv:2605.10154)
  6. unconstrained    (Unconstrained Coupled Matrix-ETD)
  7. veto1a_euclid    (Veto-1A: Z-Scored Euclidean-Clamped Matrix-ETD, P_k = I)
  8. veto1b_gdiag     (Veto-1B: Learned Global-Diagonal Metric-ETD)
  9. veto1c_rot_sgno  (Veto-1C: Basis-Rotated SGNO, V_k^{-1} diag(e^{dt lambda}) V_k, zero matrix_exp)
 10. veto1d_gchol     (Veto-1D: Learned Global Full-Cholesky Metric-ETD)
 11. fmeno_static     (FME-NO Static per-k Cholesky Friedrichs Metric-ETD)
 12. fmeno_sc         (FME-NO State-Conditioned per-k Cholesky Friedrichs Metric-ETD)

Supports:
- Identical y-axis even-reflection mirror padding (DCT-II) for Neumann y-BCs (The Well)
- Identical scalar parameter conditioning (e.g. log10(t_cool) channel broadcast) across ALL arms
- Linear-vs-nonlinear branch energy contribution auditing (Auditor Check #5)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectral_etd import (
    ActiveSpectralGrid,
    BasisRotatedSGNOPropagator,
    DiagonalSGNOPropagator,
    FriedrichsMetricETDPropagator,
    UnconstrainedMatrixETDPropagator,
)


class SpectralConv2d(nn.Module):
    """Standard 2D FNO spectral convolution layer in strict FP32."""

    def __init__(self, in_ch: int, out_ch: int, modes_y: int, modes_x: int):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes_y = modes_y
        self.modes_x = modes_x
        scale = 1.0 / (in_ch * out_ch) ** 0.5
        self.w1_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_y, modes_x))
        self.w1_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_y, modes_x))
        self.w2_r = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_y, modes_x))
        self.w2_i = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_y, modes_x))

    def _compl_mul2d(self, x: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
        w = torch.complex(wr, wi)
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(b, self.out_ch, h, w // 2 + 1, dtype=torch.complex64, device=x.device)
        my = min(self.modes_y, h // 2)
        mx = min(self.modes_x, w // 2 + 1)
        out_ft[:, :, :my, :mx] = self._compl_mul2d(
            x_ft[:, :, :my, :mx], self.w1_r[:, :, :my, :mx], self.w1_i[:, :, :my, :mx]
        )
        out_ft[:, :, -my:, :mx] = self._compl_mul2d(
            x_ft[:, :, -my:, :mx], self.w2_r[:, :, :my, :mx], self.w2_i[:, :, :my, :mx]
        )
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class FNO2DBackbone(nn.Module):
    """4-layer FNO-2D nonlinear residual backbone with optional conditioning channels."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        width: int = 36,
        modes_y: int = 12,
        modes_x: int = 12,
        n_layers: int = 4,
        zero_init_out: bool = True,
    ):
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.spec_convs = nn.ModuleList(
            [SpectralConv2d(width, width, modes_y, modes_x) for _ in range(n_layers)]
        )
        self.pointwise = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)]
        )
        self.proj1 = nn.Conv2d(width, width, kernel_size=1)
        self.proj2 = nn.Conv2d(width, out_channels, kernel_size=1)
        if zero_init_out:
            nn.init.zeros_(self.proj2.weight)
            nn.init.zeros_(self.proj2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for idx, (sc, pw) in enumerate(zip(self.spec_convs, self.pointwise)):
            h = sc(h) + pw(h)
            if idx < len(self.spec_convs) - 1:
                h = F.gelu(h)
        h = F.gelu(self.proj1(h))
        return self.proj2(h)


class CoupledPDENeuralOperator(nn.Module):
    """Unified wrapper for all AR103-01 arms with mirror-y BC & uniform scalar conditioning."""

    def __init__(
        self,
        arm: str,
        channels: int,
        height: int,
        width: int,
        fno_width: int = 36,
        fno_modes_y: int = 12,
        fno_modes_x: int = 12,
        etd_modes_y: int = 12,
        etd_modes_x: int = 12,
        dt: float = 1.0,
        mirror_y: bool = False,
        cond_channels: int = 0,
        linear_only: bool = False,
        ssp_weight: float = 0.05,
        d_max: float = 3.5,
        rho: float = 0.6,
    ):
        super().__init__()
        self.arm = arm
        self.channels = channels
        self.cond_channels = cond_channels
        self.height = height
        self.width = width
        self.mirror_y = mirror_y
        self.linear_only = linear_only
        self.dt = float(dt)

        eff_h = 2 * height if mirror_y else height
        self.eff_h = eff_h
        self.grid = ActiveSpectralGrid(eff_h, width, etd_modes_y, etd_modes_x)

        self.is_etd = arm not in ("fno2d", "fno2d_pf", "fno2d_bptt5")
        if self.is_etd:
            if arm == "sgno":
                self.propagator = DiagonalSGNOPropagator(channels, self.grid, dt=dt)
            elif arm == "veto1c_rot_sgno":
                self.propagator = BasisRotatedSGNOPropagator(channels, self.grid, dt=dt, d_max=d_max)
            elif arm == "unconstrained":
                self.propagator = UnconstrainedMatrixETDPropagator(
                    channels, self.grid, dt=dt, normality_weight=0.0
                )
            elif arm == "ssp_normality":
                self.propagator = UnconstrainedMatrixETDPropagator(
                    channels, self.grid, dt=dt, normality_weight=ssp_weight
                )
            elif arm == "veto1a_euclid":
                self.propagator = FriedrichsMetricETDPropagator(
                    channels, self.grid, dt=dt, metric_mode="identity", d_max=d_max, rho=rho
                )
            elif arm == "veto1b_gdiag":
                self.propagator = FriedrichsMetricETDPropagator(
                    channels, self.grid, dt=dt, metric_mode="global_diag", d_max=d_max, rho=rho
                )
            elif arm == "veto1d_gchol":
                self.propagator = FriedrichsMetricETDPropagator(
                    channels, self.grid, dt=dt, metric_mode="global_cholesky", d_max=d_max, rho=rho
                )
            elif arm == "fmeno_static":
                self.propagator = FriedrichsMetricETDPropagator(
                    channels,
                    self.grid,
                    dt=dt,
                    metric_mode="per_k_cholesky",
                    state_conditioned=False,
                    d_max=d_max,
                    rho=rho,
                )
            elif arm == "fmeno_sc":
                self.propagator = FriedrichsMetricETDPropagator(
                    channels,
                    self.grid,
                    dt=dt,
                    metric_mode="per_k_cholesky",
                    state_conditioned=True,
                    d_max=d_max,
                    rho=rho,
                )
            else:
                raise ValueError(f"Unknown arm: {arm}")
        else:
            self.propagator = None

        if not linear_only:
            self.backbone = FNO2DBackbone(
                in_channels=channels + cond_channels,
                out_channels=channels,
                width=fno_width,
                modes_y=fno_modes_y,
                modes_x=fno_modes_x,
                n_layers=4,
                zero_init_out=self.is_etd,
            )
        else:
            self.backbone = None

        self._cached_ops = None
        self._cached_corners = None

    def clear_cache(self) -> None:
        self._cached_ops = None
        self._cached_corners = None

    def _pad_y(self, u: torch.Tensor) -> torch.Tensor:
        if not self.mirror_y:
            return u
        return torch.cat([u, torch.flip(u, dims=(-2,))], dim=-2)

    def _unpad_y(self, u: torch.Tensor) -> torch.Tensor:
        if not self.mirror_y:
            return u
        return u[..., : self.height, :]

    def _concat_cond(self, u_pad: torch.Tensor, cond: Optional[torch.Tensor]) -> torch.Tensor:
        if self.cond_channels <= 0:
            return u_pad
        assert cond is not None, "Model expects conditioning tensor!"
        # cond shape: (B, cond_channels) -> broadcast to (B, cond_channels, eff_h, W)
        c_map = cond.view(u_pad.shape[0], self.cond_channels, 1, 1).expand(
            u_pad.shape[0], self.cond_channels, u_pad.shape[-2], u_pad.shape[-1]
        )
        return torch.cat([u_pad, c_map], dim=1)

    def _get_ops_maybe_cached(
        self, u_pad: torch.Tensor, use_cache: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        is_sc = self.arm == "fmeno_sc"
        if use_cache and not is_sc and not self.training:
            if self._cached_ops is None:
                e_mat, p_mat = self.propagator.get_operators(None)
                hi_damp = F.softplus(self.propagator.raw_hi_damp)
                self._cached_ops = (e_mat, p_mat, hi_damp)
            return self._cached_ops
        e_mat, p_mat = self.propagator.get_operators(u_pad if is_sc else None)
        hi_damp = F.softplus(self.propagator.raw_hi_damp)
        return e_mat, p_mat, hi_damp

    def step(
        self,
        u: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        use_linear_only: bool = False,
        use_cache: bool = False,
    ) -> torch.Tensor:
        u_pad = self._pad_y(u)
        if not self.is_etd:
            delta = self.backbone(self._concat_cond(u_pad, cond))
            return self._unpad_y(u_pad + self.dt * delta)

        u_hat = torch.fft.rfft2(u_pad, norm="ortho")
        if self.linear_only or use_linear_only or self.backbone is None:
            n_hat = None
        else:
            n_pad = self.backbone(self._concat_cond(u_pad, cond))
            n_hat = torch.fft.rfft2(n_pad, norm="ortho")

        is_sc = self.arm == "fmeno_sc"
        if use_cache and not is_sc and not self.training:
            if self._cached_corners is None:
                e_mat, p_mat = self.propagator.get_operators(None)
                hi_damp = F.softplus(self.propagator.raw_hi_damp)
                self._cached_corners = self.grid.build_dense_corner_cache(e_mat, p_mat, hi_damp, self.dt)
            out_hat = self.grid.apply_cached_corners(u_hat, n_hat, self._cached_corners)
        else:
            e_mat, p_mat, hi_damp = self._get_ops_maybe_cached(u_pad, use_cache=False)
            out_hat = self.grid.apply_operators(u_hat, n_hat, e_mat, p_mat, hi_damp, self.dt)
        out_pad = torch.fft.irfft2(out_hat, s=(self.eff_h, self.width), norm="ortho")
        return self._unpad_y(out_pad)

    @torch.no_grad()
    def step_with_branch_norms(
        self,
        u: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        use_cache: bool = True,
    ) -> Tuple[torch.Tensor, float, float, float]:
        """Return (u_next, ||u_lin||, ||u_nl||, ||u_lin - u||) for Auditor Check #5."""
        u_pad = self._pad_y(u)
        if not self.is_etd:
            nl = self.dt * self.backbone(self._concat_cond(u_pad, cond))
            u_next = self._unpad_y(u_pad + nl)
            return (
                u_next,
                float(torch.linalg.vector_norm(u).item()),
                float(torch.linalg.vector_norm(self._unpad_y(nl)).item()),
                0.0,
            )

        u_hat = torch.fft.rfft2(u_pad, norm="ortho")
        n_hat = None if (self.linear_only or self.backbone is None) else torch.fft.rfft2(
            self.backbone(self._concat_cond(u_pad, cond)), norm="ortho"
        )
        e_mat, p_mat, hi_damp = self._get_ops_maybe_cached(u_pad, use_cache=use_cache)
        lin_hat, nl_hat = self.grid.apply_operators_split(u_hat, n_hat, e_mat, p_mat, hi_damp, self.dt)
        lin_phys = self._unpad_y(torch.fft.irfft2(lin_hat, s=(self.eff_h, self.width), norm="ortho"))
        if nl_hat is None:
            nl_phys = torch.zeros_like(lin_phys)
        else:
            nl_phys = self._unpad_y(torch.fft.irfft2(nl_hat, s=(self.eff_h, self.width), norm="ortho"))
        u_next = lin_phys + nl_phys
        return (
            u_next,
            float(torch.linalg.vector_norm(lin_phys).item()),
            float(torch.linalg.vector_norm(nl_phys).item()),
            float(torch.linalg.vector_norm(lin_phys - u).item()),
        )

    def forward(
        self,
        u: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        use_linear_only: bool = False,
    ) -> torch.Tensor:
        return self.step(u, cond=cond, use_linear_only=use_linear_only, use_cache=False)

    @torch.no_grad()
    def rollout(
        self,
        u0: torch.Tensor,
        steps: int,
        cond: Optional[torch.Tensor] = None,
        use_cache: bool = True,
        track_branch_ratio: bool = False,
    ):
        self.eval()
        self.clear_cache()
        preds = []
        lin_ratios = []
        delta_ratios = []
        u = u0
        for s in range(steps):
            if track_branch_ratio and (s < 10 or s % 10 == 0):
                u, n_lin, n_nl, n_ld = self.step_with_branch_norms(u, cond=cond, use_cache=use_cache)
                lin_ratios.append(n_lin / max(n_lin + n_nl, 1e-12))
                delta_ratios.append(n_ld / max(n_ld + n_nl, 1e-12))
            else:
                u = self.step(u, cond=cond, use_linear_only=False, use_cache=use_cache)
            preds.append(u)
        self.clear_cache()
        out = torch.stack(preds, dim=1)
        if track_branch_ratio:
            return out, {
                "linear_branch_energy_ratio": float(sum(lin_ratios) / max(len(lin_ratios), 1)),
                "linear_delta_energy_ratio": float(sum(delta_ratios) / max(len(delta_ratios), 1)),
            }
        return out

    def reg_loss(self) -> torch.Tensor:
        if self.propagator is None:
            return torch.zeros((), device=next(self.parameters()).device)
        return self.propagator.reg_loss()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def assert_param_parity(param_counts: Dict[str, int], ref_arm: str = "fno2d", tol: float = 0.025) -> Dict[str, float]:
    """Verify all compared arms match parameter count within +/- tol."""
    ref = param_counts[ref_arm]
    rel_diffs = {}
    for arm, cnt in param_counts.items():
        diff = abs(cnt - ref) / max(ref, 1)
        rel_diffs[arm] = round(diff, 5)
        if diff > tol:
            raise AssertionError(
                f"Parameter parity violated for {arm}: {cnt} vs {ref_arm}={ref} ({diff*100:.2f}% > {tol*100:.1f}%)"
            )
    return rel_diffs
