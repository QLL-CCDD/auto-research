"""Patched MG-CLA (P0-1 ~ P0-5) operators, K=8 local tangent bases, and PWM mt30_48M loader.

Strictly 100% first-order reverse-mode autograd (zero grad(jvp), zero 2nd-order AD).
Implements all 98th blind-audit P0 patches:
  - P0-1: Piecewise true non-expansive budget with explicit gamma-compensation and
          reward floor tau_r > 0 (eta_exp = 0 on exploding steps: only stabilizing
          negative-inner-product feedback accepted; never amplifies explosion).
          Mandatory alpha_trigger_rate / alpha_zero_rate / exploding_step_rate telemetry.
  - P0-2: Gate norms & inner products evaluated in exact SimNorm(8) softmax-VJP space
          J_softmax(p_t)^T v = p_t * (v - <p_t, v> 1_8), removing redundant Euclidean
          P_Delta on v_fb; plus lightweight K=8 K-means local transition-tangent bases.
  - P0-3: Adds Veto1j (same-WM short-horizon detach=True at H in {3, 5, 8}),
          Veto1i (2-line detach=False + per-latent-step norm clipping),
          and batch-level shared alpha_t^batch vs per-sample alpha_t^{*(b)}.
  - P0-5: Official imgeorgiev/pwm mt30_48M_4900000.pt (H=16, rho=0.99, task_dim=64,
          latent_dim=768, 4-layer encoder, almost_two_hot_inv, pwm.py:503 discount).
"""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mg_cla_core import DMCEnvWrapper, MT30_TASKS, NormedLinear, SimNorm, TDMPC2Policy, symexp


# ---------------------------------------------------------------------------
# 1. Exact SimNorm(8) Softmax-VJP & Patched First-Order SplitAdjointGate (P0-1 + P0-2)
# ---------------------------------------------------------------------------

def simnorm_vjp(p: torch.Tensor, v: torch.Tensor, simnorm_dim: int = 8) -> torch.Tensor:
    """Exact SimNorm(V) backward Jacobian-vector product: p * (v - <p, v> 1_V)."""
    shp = v.shape
    pb = p.view(*shp[:-1], -1, simnorm_dim)
    vb = v.view(*shp[:-1], -1, simnorm_dim)
    dot = (pb * vb).sum(dim=-1, keepdim=True)
    return (pb * (vb - dot)).view(*shp)


class SplitAdjointGatePatched(torch.autograd.Function):
    """Purely first-order reverse-mode Patched MG-CLA operator (P0-1 + P0-2 + P0-3).

    Forward returns zero-copy views (z_ol, z_fb) = (z.view_as(z), z.view_as(z)).
    Backward evaluates norms & inner products in exact SimNorm softmax-VJP space
    and enforces the piecewise true non-expansive budget with gamma-compensation.
    """

    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        U_r: Optional[torch.Tensor],
        U_r_T: Optional[torch.Tensor],
        U_local: Optional[torch.Tensor],
        cluster_ids: Optional[torch.Tensor],
        state_holder: dict[str, Any],
        kappa: float,
        tau_r: float,
        gamma: float,
        simnorm_dim: int,
        use_gate: bool,
        batch_alpha: bool,
        v1fz_c_med: float,
        done_mask: Optional[torch.Tensor],
        step_idx: int,
    ):
        ctx.save_for_backward(z.detach())
        ctx.U_r = U_r
        ctx.U_r_T = U_r_T
        ctx.U_local = U_local
        ctx.cluster_ids = cluster_ids
        ctx.state_holder = state_holder
        ctx.kappa = float(kappa)
        ctx.tau_r = float(tau_r)
        ctx.gamma = float(gamma)
        ctx.simnorm_dim = int(simnorm_dim)
        ctx.use_gate = bool(use_gate)
        ctx.batch_alpha = bool(batch_alpha)
        ctx.v1fz_c_med = float(v1fz_c_med)
        ctx.done_mask = done_mask
        ctx.step_idx = int(step_idx)
        return z.view_as(z), z.view_as(z)

    @staticmethod
    def backward(ctx, grad_ol: torch.Tensor, grad_fb: torch.Tensor):
        (p_t,) = ctx.saved_tensors
        simnorm_dim = ctx.simnorm_dim
        state_holder = ctx.state_holder

        # 1. Policy-feedback projection onto transition-tangent basis (global U_r or K=8 local)
        if ctx.U_local is not None and ctx.cluster_ids is not None:
            # U_local: (K, d_z, r), cluster_ids: (B,) -> U_b: (B, d_z, r)
            U_b = ctx.U_local[ctx.cluster_ids]
            coeff = torch.bmm(grad_fb.unsqueeze(1), U_b)  # (B, 1, r)
            v_fb_proj = torch.bmm(coeff, U_b.transpose(1, 2)).squeeze(1)
        elif ctx.U_r is not None:
            v_fb_proj = (grad_fb @ ctx.U_r) @ ctx.U_r_T
        else:
            v_fb_proj = grad_fb

        # 2. Exact SimNorm softmax-VJP metric space (P0-2: zero metric mismatch!)
        v_ol_vjp = simnorm_vjp(p_t, grad_ol, simnorm_dim)
        v_fb_vjp = simnorm_vjp(p_t, v_fb_proj, simnorm_dim)

        # 3. Piecewise true non-expansive budget with explicit gamma-compensation (P0-1)
        if ctx.use_gate:
            ol_sq = (v_ol_vjp * v_ol_vjp).sum(dim=-1)
            ol_norm = torch.sqrt(ol_sq.clamp_min(1e-30))
            prev_norm = state_holder.get("prev_norm", None)
            if prev_norm is None:
                prev_norm = torch.zeros_like(ol_norm)
            if ctx.done_mask is not None:
                prev_norm = prev_norm * (1.0 - ctx.done_mask.to(dtype=prev_norm.dtype, device=prev_norm.device))

            # Undiscounted ||lam_t|| <= kappa * ||lam_{t+1}|| + tau_r
            # => autograd ||g_t|| <= (kappa / gamma) * ||g_{t+1}|| + (gamma^t) * tau_r
            b_nonexp = (ctx.kappa / ctx.gamma) * prev_norm + (ctx.gamma ** ctx.step_idx) * ctx.tau_r
            is_exploding = ol_norm > b_nonexp
            budget = torch.maximum(ol_norm, b_nonexp)

            eps = 1e-30 if grad_ol.dtype == torch.float64 else 1e-24
            if ctx.batch_alpha:
                # Shared scalar alpha_t^batch across the batch (P0-3 ablation)
                a = (v_fb_vjp * v_fb_vjp).sum()
                b_q = 2.0 * (v_ol_vjp * v_fb_vjp).sum()
                c = (ol_sq.sum() - (budget * budget).sum()).clamp(max=0.0)
                if a <= eps:
                    alpha_scalar = torch.ones_like(a)
                elif (a + b_q + c) <= 0.0:
                    alpha_scalar = torch.ones_like(a)
                elif c >= -eps:
                    # Purely exploding batch budget: only accept negative inner product
                    alpha_scalar = torch.clamp(-b_q / (a + eps), min=0.0, max=1.0) if b_q < 0.0 else torch.zeros_like(a)
                else:
                    sqrt_disc = torch.sqrt((b_q * b_q - 4.0 * a * c).clamp_min(0.0))
                    alpha_scalar = ((-2.0 * c) / (b_q + sqrt_disc + eps)) if b_q >= 0.0 else ((-b_q + sqrt_disc) / (2.0 * a + eps))
                    alpha_scalar = torch.clamp(alpha_scalar, min=0.0, max=1.0)
                alpha = alpha_scalar.expand_as(ol_norm)
            else:
                a = (v_fb_vjp * v_fb_vjp).sum(dim=-1)
                b_q = 2.0 * (v_ol_vjp * v_fb_vjp).sum(dim=-1)
                c = (ol_sq - budget * budget).clamp(max=0.0)

                # Case 2 (is_exploding -> c == 0): only stabilizing feedback (b_q < 0) accepted!
                alpha_exp = torch.where(
                    (b_q < 0.0) & (a > eps),
                    torch.clamp(-b_q / (a + eps), min=0.0, max=1.0),
                    torch.zeros_like(a),
                )
                # Case 1 (non-exploding -> c < 0): exact cancellation-free quadratic root
                sqrt_disc = torch.sqrt((b_q * b_q - 4.0 * a * c).clamp_min(0.0))
                root_pos_b = (-2.0 * c) / (b_q + sqrt_disc + eps)
                root_neg_b = (-b_q + sqrt_disc) / (2.0 * a + eps)
                alpha_nonexp = torch.clamp(torch.where(b_q >= 0.0, root_pos_b, root_neg_b), min=0.0, max=1.0)
                alpha_nonexp = torch.where((a + b_q + c <= 0.0) | (a <= eps), torch.ones_like(a), alpha_nonexp)

                alpha = torch.where(is_exploding, alpha_exp, alpha_nonexp)
        else:
            is_exploding = torch.zeros(grad_ol.shape[:-1], dtype=torch.bool, device=grad_ol.device)
            alpha = torch.ones(grad_ol.shape[:-1], dtype=grad_ol.dtype, device=grad_ol.device)

        lam = grad_ol + alpha.unsqueeze(-1) * v_fb_proj
        lam_vjp = v_ol_vjp + alpha.unsqueeze(-1) * v_fb_vjp

        # Optional explicit separated arm: P0-1 + V1fz open-loop outlier median clipping
        if ctx.v1fz_c_med > 0.0:
            vjp_norms = torch.linalg.vector_norm(lam_vjp, dim=-1, keepdim=True)
            med = torch.median(vjp_norms)
            scale = torch.clamp((ctx.v1fz_c_med * med) / vjp_norms.clamp_min(1e-12), max=1.0)
            lam = lam * scale
            lam_vjp = lam_vjp * scale

        lam_vjp_norm = torch.linalg.vector_norm(lam_vjp, dim=-1)
        state_holder["prev_norm"] = lam_vjp_norm.detach()

        if state_holder.get("record_diag", False):
            state_holder.setdefault("backward_order", []).append(ctx.step_idx)
            v_fb_raw_vjp = simnorm_vjp(p_t, grad_fb, simnorm_dim)
            diag_U = ctx.U_r if ctx.U_r is not None else state_holder.get("diag_U_r", None)
            diag_U_T = ctx.U_r_T if ctx.U_r_T is not None else state_holder.get("diag_U_r_T", None)
            if ctx.U_local is not None and ctx.cluster_ids is not None:
                v_fb_diag_proj = v_fb_vjp
            elif diag_U is not None:
                v_fb_diag_proj = simnorm_vjp(p_t, (grad_fb @ diag_U) @ diag_U_T, simnorm_dim)
            else:
                v_fb_diag_proj = v_fb_raw_vjp
            raw_sq = (v_fb_raw_vjp * v_fb_raw_vjp).sum(dim=-1)
            perp_sq = ((v_fb_raw_vjp - v_fb_diag_proj) ** 2).sum(dim=-1)
            state_holder.setdefault("step_stats", []).append({
                "step": ctx.step_idx,
                "v_ol_vjp_norm_mean": float(torch.linalg.vector_norm(v_ol_vjp, dim=-1).mean().item()),
                "v_fb_vjp_norm_mean": float(torch.linalg.vector_norm(v_fb_raw_vjp, dim=-1).mean().item()),
                "lam_vjp_norm_mean": float(lam_vjp_norm.mean().item()),
                "alpha_mean": float(alpha.mean().item()),
                "alpha_min": float(alpha.min().item()),
                "alpha_trigger_rate": float((alpha < 0.999999).float().mean().item()),
                "alpha_zero_rate": float((alpha <= 1e-6).float().mean().item()),
                "exploding_step_rate": float(is_exploding.float().mean().item()),
                "v_fb_vjp_sq_sum": float(raw_sq.sum().item()),
                "v_perp_vjp_sq_sum": float(perp_sq.sum().item()),
            })

        return lam, None, None, None, None, None, None, None, None, None, None, None, None, None, None


def register_terminal_vjp_norm_hook(
    z_H: torch.Tensor,
    state_holder: dict[str, Any],
    simnorm_dim: int = 8,
) -> None:
    """Record ||J_softmax(p_H)^T lambda_H||_2 at terminal z_H without modifying grad."""
    p_H = z_H.detach()

    def _hook(grad: torch.Tensor) -> torch.Tensor:
        g_vjp = simnorm_vjp(p_H, grad.detach(), simnorm_dim)
        norm_H = torch.linalg.vector_norm(g_vjp, dim=-1)
        state_holder["prev_norm"] = norm_H
        if state_holder.get("record_diag", False):
            state_holder["lam_H_vjp_norm_mean"] = float(norm_H.mean().item())
        return grad

    z_H.register_hook(_hook)


# ---------------------------------------------------------------------------
# 2. Global SVD + Lightweight K=8 K-Means Local Transition-Tangent Bases (P0-2)
# ---------------------------------------------------------------------------

def fit_kmeans_local_bases(
    z_t: torch.Tensor,
    delta_z: torch.Tensor,
    rank: int,
    k_clusters: int = 8,
    n_iters: int = 25,
    simnorm_dim: int = 8,
    seed: int = 101,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Lightweight K-means clustering on z_t + per-cluster SVD of Delta z_t (zero 2nd-order AD)."""
    g = torch.Generator(device=z_t.device).manual_seed(seed)
    N, d_z = z_t.shape
    perm = torch.randperm(N, generator=g, device=z_t.device)[:k_clusters]
    centroids = z_t[perm].clone()  # (K, d_z)

    for _ in range(n_iters):
        dists = torch.cdist(z_t, centroids)  # (N, K)
        labels = dists.argmin(dim=-1)
        for k in range(k_clusters):
            mask = labels == k
            if mask.any():
                centroids[k] = z_t[mask].mean(dim=0)

    dists = torch.cdist(z_t, centroids)
    labels = dists.argmin(dim=-1)

    # Global fallback basis for tiny clusters
    _, _, Vh_g = torch.linalg.svd(delta_z.to(torch.float64), full_matrices=False)
    U_global = Vh_g[:rank].T.to(dtype=torch.float32, device=z_t.device)

    U_local_list = []
    cluster_sizes = []
    cluster_var95 = []
    for k in range(k_clusters):
        mask = labels == k
        cnt = int(mask.sum().item())
        cluster_sizes.append(cnt)
        if cnt >= max(rank + 4, 32):
            dz_k = delta_z[mask].to(torch.float64)
            _, S_k, Vh_k = torch.linalg.svd(dz_k, full_matrices=False)
            r_eff = min(rank, Vh_k.shape[0])
            U_k = Vh_k[:r_eff].T.to(dtype=torch.float32, device=z_t.device)
            if r_eff < rank:
                U_k = torch.cat([U_k, U_global[:, r_eff:rank]], dim=1)
                U_k, _ = torch.linalg.qr(U_k, mode="reduced")
            e_k = S_k * S_k
            v_exp = float((e_k[:r_eff].sum() / e_k.sum().clamp_min(1e-30)).item())
            cluster_var95.append(v_exp)
        else:
            U_k = U_global.clone()
            cluster_var95.append(float("nan"))
        U_local_list.append(U_k)

    U_local = torch.stack(U_local_list, dim=0).contiguous()  # (K, d_z, r)
    meta = {
        "k_clusters": k_clusters,
        "rank": rank,
        "cluster_sizes": cluster_sizes,
        "cluster_var_explained_at_rank": cluster_var95,
    }
    return centroids.contiguous(), U_local, meta


# ---------------------------------------------------------------------------
# 3. Official imgeorgiev/PWM mt30_48M_4900000.pt Loader (P0-5)
# ---------------------------------------------------------------------------

class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("omegaconf"):
            return type(name, (object,), {"__setstate__": lambda self, s: None})
        return super().find_class(module, name)


class _StubPickleModule:
    Unpickler = _StubUnpickler

    @staticmethod
    def load(f):
        return _StubUnpickler(f).load()


class PWM48MWorldModel(nn.Module):
    """Exact loader for official imgeorgiev/pwm mt30_48M_4900000.pt (H=16, rho=0.99).

    Supports arbitrary encoder depth (4 layers in 48M, 2 in 5M), task_dim=64,
    latent_dim=768, SimNorm(8), and BOTH almost_two_hot_inv (pwm.py:328) & two_hot_inv.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        enc_dims: list[int],
        mlp_dim: int,
        latent_dim: int,
        simnorm_dim: int = 8,
        num_bins: int = 101,
        vmin: float = -10.0,
        vmax: float = 10.0,
        num_q: int = 5,
        num_tasks: int = 30,
        task_dim: int = 64,
        use_almost_two_hot_reward: bool = True,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.simnorm_dim = simnorm_dim
        self.num_bins = num_bins
        self.vmin = vmin
        self.vmax = vmax
        self.num_q = num_q
        self.multitask = num_tasks > 0
        self.task_dim = task_dim
        self.use_almost_two_hot_reward = use_almost_two_hot_reward

        if self.multitask:
            self._task_emb = nn.Embedding(num_tasks, task_dim, max_norm=1)

        # Build exact encoder chain matching checkpoint layers
        enc_layers: list[nn.Module] = []
        in_d = obs_dim + task_dim
        for h_d in enc_dims:
            enc_layers.append(NormedLinear(in_d, h_d))
            in_d = h_d
        enc_layers.append(NormedLinear(in_d, latent_dim, act=SimNorm(simnorm_dim)))
        self._encoder = nn.Sequential(*enc_layers)

        self._dynamics = nn.Sequential(
            NormedLinear(latent_dim + action_dim + task_dim, mlp_dim),
            NormedLinear(mlp_dim, mlp_dim),
            NormedLinear(mlp_dim, latent_dim, act=SimNorm(simnorm_dim)),
        )
        self._reward = nn.Sequential(
            NormedLinear(latent_dim + action_dim + task_dim, mlp_dim),
            NormedLinear(mlp_dim, mlp_dim),
            nn.Linear(mlp_dim, num_bins),
        )
        self._pi_net = nn.Sequential(
            NormedLinear(latent_dim + task_dim, mlp_dim),
            NormedLinear(mlp_dim, mlp_dim),
            nn.Linear(mlp_dim, 2 * action_dim),
        )
        self._qs = nn.ModuleList([
            nn.Sequential(
                NormedLinear(latent_dim + action_dim + task_dim, mlp_dim),
                NormedLinear(mlp_dim, mlp_dim),
                nn.Linear(mlp_dim, num_bins),
            )
            for _ in range(num_q)
        ])
        self.register_buffer("dreg_bins", torch.linspace(vmin, vmax, num_bins, dtype=torch.float32))

    def _cat_task(self, x: torch.Tensor, task_id: Optional[int]) -> torch.Tensor:
        if not self.multitask:
            return x
        assert task_id is not None
        emb = self._task_emb.weight[int(task_id)].unsqueeze(0).expand(x.shape[0], -1)
        return torch.cat([x, emb], dim=-1)

    def encode(self, obs: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        return self._encoder(self._cat_task(obs, task_id))

    def next(self, z: torch.Tensor, a: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        zt = self._cat_task(z, task_id)
        return self._dynamics(torch.cat([zt, a], dim=-1))

    def two_hot_inv(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        val = (probs * self.dreg_bins.to(dtype=logits.dtype, device=logits.device)).sum(dim=-1)
        return symexp(val)

    def almost_two_hot_inv(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return (probs * self.dreg_bins.to(dtype=logits.dtype, device=logits.device)).sum(dim=-1)

    def reward_logits(self, z: torch.Tensor, a: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        zt = self._cat_task(z, task_id)
        return self._reward(torch.cat([zt, a], dim=-1))

    def reward(self, z: torch.Tensor, a: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        logits = self.reward_logits(z, a, task_id)
        return self.almost_two_hot_inv(logits) if self.use_almost_two_hot_reward else self.two_hot_inv(logits)

    def step(self, z: torch.Tensor, a: torch.Tensor, task_id: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.next(z, a, task_id), self.reward(z, a, task_id)

    def value_from_frozen_pi(
        self,
        z: torch.Tensor,
        frozen_pi: TDMPC2Policy,
        task_id: Optional[int] = None,
    ) -> torch.Tensor:
        zt = self._cat_task(z, task_id)
        a_bar = frozen_pi(zt)
        za = torch.cat([zt, a_bar], dim=-1)
        q_vals = torch.stack([self.two_hot_inv(q(za)) for q in self._qs], dim=0)
        return q_vals.mean(dim=0)

    def make_policy_copy(self, action_dim_active: Optional[int] = None) -> TDMPC2Policy:
        mask = None
        if self.multitask and action_dim_active is not None:
            mask = torch.zeros(self.action_dim, dtype=torch.float32)
            mask[:action_dim_active] = 1.0
        pol = TDMPC2Policy(
            in_dim=self.latent_dim + self.task_dim,
            mlp_dim=self._pi_net[0].out_features,
            action_dim=self.action_dim,
            action_mask=mask,
        )
        pol.net.load_state_dict(self._pi_net.state_dict())
        return pol

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: torch.device,
        use_almost_two_hot_reward: bool = True,
    ) -> "PWM48MWorldModel":
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except ModuleNotFoundError:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=_StubPickleModule)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck

        multitask = "_task_emb.weight" in sd
        num_tasks, task_dim = (int(sd["_task_emb.weight"].shape[0]), int(sd["_task_emb.weight"].shape[1])) if multitask else (0, 0)

        # Infer exact encoder layer count dynamically (4 layers for 48M, 2 layers for 5M)
        enc_indices = sorted(
            int(k.split(".")[2])
            for k in sd.keys()
            if k.startswith("_encoder.state.") and k.endswith(".weight") and ".ln." not in k
        )
        obs_dim = int(sd[f"_encoder.state.{enc_indices[0]}.weight"].shape[1]) - task_dim
        enc_dims = [int(sd[f"_encoder.state.{i}.weight"].shape[0]) for i in enc_indices[:-1]]
        latent_dim = int(sd[f"_encoder.state.{enc_indices[-1]}.weight"].shape[0])
        mlp_dim = int(sd["_dynamics.0.weight"].shape[0])
        action_dim = int(sd["_dynamics.0.weight"].shape[1]) - latent_dim - task_dim
        num_bins = int(sd["_reward.2.weight"].shape[0])
        num_q = int(sd["_Qs.params.0"].shape[0])

        wm = cls(
            obs_dim=obs_dim,
            action_dim=action_dim,
            enc_dims=enc_dims,
            mlp_dim=mlp_dim,
            latent_dim=latent_dim,
            simnorm_dim=8,
            num_bins=num_bins,
            vmin=-10.0,
            vmax=10.0,
            num_q=num_q,
            num_tasks=num_tasks,
            task_dim=task_dim,
            use_almost_two_hot_reward=use_almost_two_hot_reward,
        )

        with torch.no_grad():
            if multitask:
                wm._task_emb.weight.copy_(sd["_task_emb.weight"])
            for idx_pos, layer_idx in enumerate(enc_indices):
                wm._encoder[idx_pos].weight.copy_(sd[f"_encoder.state.{layer_idx}.weight"])
                wm._encoder[idx_pos].bias.copy_(sd[f"_encoder.state.{layer_idx}.bias"])
                wm._encoder[idx_pos].ln.weight.copy_(sd[f"_encoder.state.{layer_idx}.ln.weight"])
                wm._encoder[idx_pos].ln.bias.copy_(sd[f"_encoder.state.{layer_idx}.ln.bias"])
            for i in range(3):
                wm._dynamics[i].weight.copy_(sd[f"_dynamics.{i}.weight"])
                wm._dynamics[i].bias.copy_(sd[f"_dynamics.{i}.bias"])
                wm._dynamics[i].ln.weight.copy_(sd[f"_dynamics.{i}.ln.weight"])
                wm._dynamics[i].ln.bias.copy_(sd[f"_dynamics.{i}.ln.bias"])
            for i in range(2):
                wm._reward[i].weight.copy_(sd[f"_reward.{i}.weight"])
                wm._reward[i].bias.copy_(sd[f"_reward.{i}.bias"])
                wm._reward[i].ln.weight.copy_(sd[f"_reward.{i}.ln.weight"])
                wm._reward[i].ln.bias.copy_(sd[f"_reward.{i}.ln.bias"])
            wm._reward[2].weight.copy_(sd["_reward.2.weight"])
            wm._reward[2].bias.copy_(sd["_reward.2.bias"])
            for i in range(2):
                wm._pi_net[i].weight.copy_(sd[f"_pi.{i}.weight"])
                wm._pi_net[i].bias.copy_(sd[f"_pi.{i}.bias"])
                wm._pi_net[i].ln.weight.copy_(sd[f"_pi.{i}.ln.weight"])
                wm._pi_net[i].ln.bias.copy_(sd[f"_pi.{i}.ln.bias"])
            wm._pi_net[2].weight.copy_(sd["_pi.2.weight"])
            wm._pi_net[2].bias.copy_(sd["_pi.2.bias"])
            for q_idx in range(num_q):
                qnet = wm._qs[q_idx]
                qnet[0].weight.copy_(sd["_Qs.params.0"][q_idx])
                qnet[0].bias.copy_(sd["_Qs.params.1"][q_idx])
                qnet[0].ln.weight.copy_(sd["_Qs.params.2"][q_idx])
                qnet[0].ln.bias.copy_(sd["_Qs.params.3"][q_idx])
                qnet[1].weight.copy_(sd["_Qs.params.4"][q_idx])
                qnet[1].bias.copy_(sd["_Qs.params.5"][q_idx])
                qnet[1].ln.weight.copy_(sd["_Qs.params.6"][q_idx])
                qnet[1].ln.bias.copy_(sd["_Qs.params.7"][q_idx])
                qnet[2].weight.copy_(sd["_Qs.params.8"][q_idx])
                qnet[2].bias.copy_(sd["_Qs.params.9"][q_idx])

        wm.to(device=device, dtype=torch.float32)
        wm.eval()
        for p in wm.parameters():
            p.requires_grad_(False)
        return wm


# ---------------------------------------------------------------------------
# 4. Unified Patched Rollout Engine (P0-1, P0-2, P0-3, P0-5 pwm.py:503 discount)
# ---------------------------------------------------------------------------

def imagined_rollout_loss_patched(
    wm: PWM48MWorldModel,
    actor: TDMPC2Policy,
    frozen_pi: TDMPC2Policy,
    z0: torch.Tensor,
    horizon: int,
    gamma: float,
    arm: str,
    task_id: Optional[int] = None,
    U_r: Optional[torch.Tensor] = None,
    U_r_T: Optional[torch.Tensor] = None,
    centroids: Optional[torch.Tensor] = None,
    U_local: Optional[torch.Tensor] = None,
    arm_params: Optional[dict[str, Any]] = None,
    record_diag: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run H-step imagined rollout matching pwm.py:503 discount (gamma^{H+1} V(z_H))."""
    params = arm_params or {}
    rollout_H = int(params.get("horizon_override", horizon))
    B = z0.shape[0]
    device = z0.device
    dtype = z0.dtype

    state_holder: dict[str, Any] = {
        "record_diag": record_diag,
        "diag_U_r": U_r,
        "diag_U_r_T": U_r_T,
    }
    z = z0.detach().requires_grad_(True)
    total_return = torch.zeros(B, dtype=dtype, device=device)
    disc = 1.0

    z0_grad_box: dict[str, Any] = {}
    zH_grad_box: dict[str, Any] = {}
    p0_ref = z0.detach()
    if record_diag:
        def _z0_hook(g: torch.Tensor) -> torch.Tensor:
            gv = simnorm_vjp(p0_ref, g.detach(), wm.simnorm_dim)
            norms = torch.linalg.vector_norm(gv, dim=-1)
            z0_grad_box["lam_0_vjp_mean"] = float(norms.mean().item())
            z0_grad_box["lam_0_vjp_median"] = float(norms.median().item())
            z0_grad_box["lam_0_vjp_max"] = float(norms.max().item())
            z0_grad_box["lam_0_vjp_max_over_median"] = float(norms.max().item() / max(float(norms.median().item()), 1e-30))
            return g
        z.register_hook(_z0_hook)

    for t in range(rollout_H):
        if arm in ("B0_PWM_DetachTrue", "Veto1j_ShortH_DetachTrue"):
            z_ol, z_fb = z, z.detach()
        elif arm == "Veto1a_DetachFalse":
            z_ol, z_fb = z, z
        elif arm == "Veto1b_ScalarBlend":
            beta = float(params["beta"])
            z_ol = z
            z_fb = beta * z + (1.0 - beta) * z.detach()
        elif arm == "Veto1i_PerStepClip":
            # P0-3: 2-line detach=False + per-latent-step norm clipping
            max_n = float(params.get("max_norm", 1.0))
            if t > 0:
                def _make_clip_hook(mn: float):
                    def _hook(g: torch.Tensor) -> torch.Tensor:
                        norms = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
                        return g * torch.clamp(mn / norms.clamp_min(1e-12), max=1.0)
                    return _hook
                z.register_hook(_make_clip_hook(max_n))
            z_ol, z_fb = z, z
        elif arm == "Veto1f_z_NablaPO":
            c_med = float(params.get("c_med", 2.0))
            if t > 0:
                def _make_nabla_po_hook(cm: float):
                    def _hook(g: torch.Tensor) -> torch.Tensor:
                        norms = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
                        med = torch.median(norms)
                        return g * torch.clamp((cm * med) / norms.clamp_min(1e-12), max=1.0)
                    return _hook
                z.register_hook(_make_nabla_po_hook(c_med))
            z_ol, z_fb = z, z
        elif arm == "Veto1f_fb_GateNoUr_Patched":
            z_ol, z_fb = SplitAdjointGatePatched.apply(
                z, None, None, None, None, state_holder,
                float(params.get("kappa", 1.05)), float(params.get("tau_r", 0.05)),
                gamma, wm.simnorm_dim, True, False, 0.0, None, t,
            )
        elif arm == "Veto1f_UrOnly":
            z_ol, z_fb = SplitAdjointGatePatched.apply(
                z, U_r, U_r_T, None, None, state_holder,
                1.05, 0.05, gamma, wm.simnorm_dim, False, False, 0.0, None, t,
            )
        elif arm == "Veto1g_TrustRepeats":
            z_ol, z_fb = z, z
        elif arm == "Veto1h_ExpDecay":
            z_ol, z_fb = z, z
        elif arm == "MG_CLA_Patched":
            z_ol, z_fb = SplitAdjointGatePatched.apply(
                z, U_r, U_r_T, None, None, state_holder,
                float(params.get("kappa", 1.05)), float(params.get("tau_r", 0.05)),
                gamma, wm.simnorm_dim, True, False, 0.0, None, t,
            )
        elif arm == "MG_CLA_Patched_LocalK8":
            assert centroids is not None and U_local is not None
            with torch.no_grad():
                c_ids = torch.cdist(z.detach(), centroids).argmin(dim=-1)
            z_ol, z_fb = SplitAdjointGatePatched.apply(
                z, None, None, U_local, c_ids, state_holder,
                float(params.get("kappa", 1.05)), float(params.get("tau_r", 0.05)),
                gamma, wm.simnorm_dim, True, False, 0.0, None, t,
            )
        elif arm == "MG_CLA_Patched_BatchAlpha":
            z_ol, z_fb = SplitAdjointGatePatched.apply(
                z, U_r, U_r_T, None, None, state_holder,
                float(params.get("kappa", 1.05)), float(params.get("tau_r", 0.05)),
                gamma, wm.simnorm_dim, True, True, 0.0, None, t,
            )
        elif arm == "MG_CLA_Patched_Plus_V1fz":
            z_ol, z_fb = SplitAdjointGatePatched.apply(
                z, U_r, U_r_T, None, None, state_holder,
                float(params.get("kappa", 1.05)), float(params.get("tau_r", 0.05)),
                gamma, wm.simnorm_dim, True, False, float(params.get("c_med", 2.0)), None, t,
            )
        elif arm == "DIAG_DetachFalse_Split":
            z_ol, z_fb = SplitAdjointGatePatched.apply(
                z, None, None, None, None, state_holder,
                1.05, 0.05, gamma, wm.simnorm_dim, False, False, 0.0, None, t,
            )
        else:
            raise ValueError(f"Unknown arm: {arm}")

        a = actor(wm._cat_task(z_fb, task_id))

        if arm == "Veto1g_TrustRepeats":
            c_act = float(params.get("c_act", 10.0))
            def _make_twr_hook(ca: float):
                def _hook(g: torch.Tensor) -> torch.Tensor:
                    norms = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
                    med = torch.median(norms)
                    return g * torch.clamp((ca * med) / norms.clamp_min(1e-12), max=1.0)
                return _hook
            a.register_hook(_make_twr_hook(c_act))

        z_next, rew = wm.step(z_ol, a, task_id)
        total_return = total_return + disc * rew
        disc *= gamma

        if arm == "Veto1h_ExpDecay":
            alpha_d = float(params.get("alpha_d", 0.85))
            z = alpha_d * z_next + (1.0 - alpha_d) * z_next.detach()
        else:
            z = z_next

    if arm in (
        "MG_CLA_Patched", "MG_CLA_Patched_LocalK8", "MG_CLA_Patched_BatchAlpha",
        "MG_CLA_Patched_Plus_V1fz", "Veto1f_fb_GateNoUr_Patched", "Veto1f_UrOnly",
        "DIAG_DetachFalse_Split",
    ):
        register_terminal_vjp_norm_hook(z, state_holder, simnorm_dim=wm.simnorm_dim)
    if record_diag:
        pH_ref = z.detach()
        def _zH_hook(g: torch.Tensor) -> torch.Tensor:
            gv = simnorm_vjp(pH_ref, g.detach(), wm.simnorm_dim)
            zH_grad_box["lam_H_vjp_mean"] = float(torch.linalg.vector_norm(gv, dim=-1).mean().item())
            return g
        z.register_hook(_zH_hook)

    # pwm.py:503 exact terminal discount: self.gamma * (gamma^H) = gamma^{H+1}
    v_H = wm.value_from_frozen_pi(z, frozen_pi, task_id)
    total_return = total_return + (gamma * disc) * v_H
    loss = -total_return.mean()

    state_holder["z0_grad_box"] = z0_grad_box
    state_holder["zH_grad_box"] = zH_grad_box
    state_holder["mean_imagined_return"] = float(total_return.detach().mean().item())
    return loss, state_holder
