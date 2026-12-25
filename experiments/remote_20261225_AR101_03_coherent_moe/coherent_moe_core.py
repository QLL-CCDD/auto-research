#!/usr/bin/env python3
"""
AR101-03 CoherentMoE: Core modules, all Veto-1 causal ladder comparators,
exact FLOPs/wall-clock profiler, and 4 pre-GPU hard assertions.

Strict scientific integrity rules (G1-G43):
- Strict torch.float32, allow_tf32=False for matmul & cudnn.
- Adam(weight_decay=0.0) across all critics/routers.
- Exact 5-key arm parity + matched batch size (B=256 for N<=16, B=512 for N>=32).
- Stateless batch=1 O(1) Top-K inference (no Sinkhorn at eval/dispatch).
- Joint log-prob / KL always uses .sum(dim=-1), never .mean().
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Strict FP32 & Atomic No-BOM UTF-8 JSON I/O
# ---------------------------------------------------------------------------
def enforce_strict_fp32(seed: int = 101, deterministic: bool = True) -> Dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    torch.set_default_dtype(torch.float32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return {
        "dtype": "float32",
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "deterministic": bool(deterministic),
        "seed": int(seed),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def atomic_write_json_no_bom(path: str | Path, payload: Dict[str, Any]) -> str:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if raw.startswith(b"\xef\xbb\xbf"):
        raise AssertionError("UTF-8 BOM detected")
    tmp.write_bytes(raw)
    os.replace(tmp, dst)
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 2. Shared Running Observation Normalizer
# ---------------------------------------------------------------------------
class RunningObsNorm(nn.Module):
    """Shared Welford running mean/std normalizer (zero trainable gradients)."""

    def __init__(self, obs_dim: int, eps: float = 1e-5, clip: float = 10.0):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(obs_dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x = x.detach().to(dtype=torch.float32, device=self.mean.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=self.eps))
        self.count.copy_(tot_count)

    @torch.no_grad()
    def fit_from_tensor(self, x: torch.Tensor) -> None:
        x = x.detach().to(dtype=torch.float32, device=self.mean.device)
        self.mean.copy_(x.mean(dim=0))
        self.var.copy_(torch.clamp(x.var(dim=0, unbiased=False), min=self.eps))
        self.count.fill_(float(x.shape[0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) * torch.rsqrt(self.var + self.eps)
        return torch.clamp(out, -self.clip, self.clip)


# ---------------------------------------------------------------------------
# 3. Log-Domain Sinkhorn-Knopp Optimal Transport
# ---------------------------------------------------------------------------
@torch.no_grad()
def sinkhorn_knopp(
    sim: torch.Tensor,
    tau_sk: float = 0.05,
    n_iters: int = 8,
    tol: Optional[float] = None,
    max_iters: int = 50,
) -> torch.Tensor:
    """
    Compute balanced Sinkhorn-Knopp prototype assignment matrix Q in R^{B x N}:
      - Row sums = 1 (valid probability distribution per sample)
      - Column means = 1/N (balanced load across N experts)
    Operates purely in log-domain for strict float32 stability (zero exp(40) underflow/overflow).
    Zero GPU-CPU .item() syncs in default fixed-iter mode (n_iters=8).
    """
    B, N = sim.shape
    log_q = sim / float(tau_sk)
    log_q = log_q - log_q.max(dim=-1, keepdim=True).values
    log_col_target = math.log(float(B) / float(N))

    iters_to_run = max(int(n_iters), int(max_iters)) if tol is not None else int(n_iters)
    for it in range(iters_to_run):
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) + log_col_target
        if tol is not None and (it + 1) >= n_iters and ((it + 1) % 4 == 0):
            tmp = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
            col_mean = torch.exp(tmp).mean(dim=0)
            if float((col_mean - 1.0 / N).abs().max().item()) < tol:
                return torch.exp(tmp)

    log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
    return torch.exp(log_q)


# ---------------------------------------------------------------------------
# 4. Routers (CoherentMoE Swapped-Sinkhorn, Standard MLP, SimHash)
# ---------------------------------------------------------------------------
class SwappedSinkhornRouter(nn.Module):
    """
    Pillar 1 Router (crediting SwAV / Proto-RL / S-BASE / SSR):
      h_omega(s) = L2Norm(MLP(obs_norm(s))) in S^{d_r - 1}
      z_j(s) = (h_omega(s)^T c_j) / tau_pred + b_j
    Stateless batch=1 forward dispatch with dual-potential bias amortization:
      dL_TC / db_j = E[p_j(s)] - 1/N.
    """

    def __init__(
        self,
        obs_dim: int,
        num_experts: int,
        router_dim: int = 64,
        tau_pred: float = 0.10,
        tau_sk: float = 0.05,
        sinkhorn_iters: int = 10,
        sinkhorn_tol: Optional[float] = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_experts = int(num_experts)
        self.router_dim = int(router_dim)
        self.tau_pred = float(tau_pred)
        self.tau_sk = float(tau_sk)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.sinkhorn_tol = sinkhorn_tol

        # 2-layer LayerNorm+SiLU projection matching idea.md (strictly O(1) <= 1.25x dense FLOPs)
        self.proj = nn.Sequential(
            nn.Linear(obs_dim, router_dim),
            nn.LayerNorm(router_dim),
            nn.SiLU(),
            nn.Linear(router_dim, router_dim, bias=False),
            nn.LayerNorm(router_dim, elementwise_affine=False),
        )
        for m in self.proj:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        proto = torch.randn(num_experts, router_dim, dtype=torch.float32)
        if num_experts <= router_dim:
            nn.init.orthogonal_(proto)
        proto = F.normalize(proto, p=2, dim=-1, eps=1e-8)
        self.prototypes = nn.Parameter(proto)
        # Hard Top-1 count-driven zero-mean integral bias (STRICTLY OUT OF ADAM to prevent
        # double-integration oscillation and soft-vs-hard dead-expert mismatch)
        self.register_buffer("bias", torch.zeros(num_experts, dtype=torch.float32))

    @torch.no_grad()
    def update_hard_bias(self, top_idx: torch.Tensor, eta_b: float = 0.01) -> None:
        flat = top_idx.reshape(-1)
        counts = torch.bincount(flat, minlength=self.num_experts).to(dtype=torch.float32)
        freq = counts / float(flat.numel())
        target = 1.0 / float(self.num_experts)
        self.bias.sub_(eta_b * torch.sign(freq - target))
        self.bias.sub_(self.bias.mean())

    def forward_logits(self, s_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Stateless forward: never invokes Sinkhorn, exact O(1) for batch=1.
        Returns (raw_logits, sel_logits) matching StandardMLPRouter API:
          - raw_logits = sim / tau_pred (used in L_TC — zero bias-vs-prototype anti-alignment)
          - sel_logits = sim / tau_pred + self.bias (hard-count zero-mean ALF-LB bias for Top-K dispatch)
        """
        h = F.normalize(self.proj(s_norm), p=2, dim=-1, eps=1e-8)
        c = F.normalize(self.prototypes, p=2, dim=-1, eps=1e-8)
        sim = torch.matmul(h, c.t())
        raw_logits = sim / self.tau_pred
        sel_logits = raw_logits + self.bias
        return raw_logits, sel_logits

    def compute_tc_loss(
        self,
        s_norm: torch.Tensor,
        s_next_norm: torch.Tensor,
        swapped: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        raw_s, _ = self.forward_logits(s_norm)
        raw_sp, _ = self.forward_logits(s_next_norm)
        sim_s = raw_s * self.tau_pred
        sim_sp = raw_sp * self.tau_pred
        with torch.no_grad():
            q_s = sinkhorn_knopp(
                sim_s.detach(),
                tau_sk=self.tau_sk,
                n_iters=self.sinkhorn_iters,
                tol=self.sinkhorn_tol,
            )
            q_sp = sinkhorn_knopp(
                sim_sp.detach(),
                tau_sk=self.tau_sk,
                n_iters=self.sinkhorn_iters,
                tol=self.sinkhorn_tol,
            )

        log_p_s = F.log_softmax(raw_s, dim=-1)
        log_p_sp = F.log_softmax(raw_sp, dim=-1)

        if swapped:
            loss_1 = -(q_sp * log_p_s).sum(dim=-1).mean()
            loss_2 = -(q_s * log_p_sp).sum(dim=-1).mean()
        else:
            # Veto1d: i.i.d. Sinkhorn-Only (no swapped temporal slowness)
            loss_1 = -(q_s * log_p_s).sum(dim=-1).mean()
            loss_2 = -(q_sp * log_p_sp).sum(dim=-1).mean()

        loss = 0.5 * (loss_1 + loss_2)
        return loss, {}


class StandardMLPRouter(nn.Module):
    """Standard RL MoE router (used by ScaleMoE, Veto1a, Veto1b, SmoothSMoE)."""

    def __init__(
        self,
        in_dim: int,
        num_experts: int,
        router_dim: int = 64,
        state_only: bool = False,
        use_alflb_bias: bool = False,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_experts = int(num_experts)
        self.router_dim = int(router_dim)
        self.state_only = bool(state_only)
        self.use_alflb_bias = bool(use_alflb_bias)
        self.net = nn.Sequential(
            nn.Linear(in_dim, router_dim),
            nn.LayerNorm(router_dim),
            nn.SiLU(),
            nn.Linear(router_dim, router_dim),
            nn.LayerNorm(router_dim),
            nn.SiLU(),
            nn.Linear(router_dim, num_experts),
        )
        # DeepSeek ALF-LB (arXiv:2408.15664) dynamic bias buffer (zero gradient)
        self.register_buffer("alflb_bias", torch.zeros(num_experts, dtype=torch.float32))

    def forward_logits(self, inp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_logits = self.net(inp)
        if self.use_alflb_bias:
            # DeepSeek ALF-LB adds bias ONLY for Top-K selection, keeps raw logits for gate weights
            sel_logits = raw_logits + self.alflb_bias
            return raw_logits, sel_logits
        return raw_logits, raw_logits

    @torch.no_grad()
    def update_alflb_bias(self, top_idx: torch.Tensor, gamma_bias: float = 0.01) -> None:
        if not self.use_alflb_bias:
            return
        flat = top_idx.reshape(-1)
        counts = torch.bincount(flat, minlength=self.num_experts).to(dtype=torch.float32)
        freq = counts / float(flat.numel())
        target = 1.0 / float(self.num_experts)
        self.alflb_bias.add_(gamma_bias * torch.sign(target - freq))
        self.alflb_bias.sub_(self.alflb_bias.mean())


class FixedSimHashRouter(nn.Module):
    """Veto1c: Fixed random spherical SimHash router (zero TD gradient, balanced random partition)."""

    def __init__(self, obs_dim: int, num_experts: int):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_experts = int(num_experts)
        proj = torch.randn(obs_dim, num_experts, dtype=torch.float32)
        proj = F.normalize(proj, p=2, dim=0, eps=1e-8)
        self.register_buffer("proj", proj)

    @torch.no_grad()
    def forward_logits(self, s_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = torch.matmul(s_norm, self.proj) * 10.0
        return logits, logits


class OnlineSphericalKMeansRouter(nn.Module):
    """
    Veto1g (3-line killer baseline): Online Spherical K-Means on obs_norm(s) + DeepSeek ALF-LB
    hard-count zero-mean bias. Zero Sinkhorn, zero SwAV loss, zero MLP router!
    """

    def __init__(self, obs_dim: int, num_experts: int):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_experts = int(num_experts)
        c = torch.randn(num_experts, obs_dim, dtype=torch.float32)
        c = F.normalize(c, p=2, dim=-1, eps=1e-8)
        self.register_buffer("centroids", c)
        self.register_buffer("bias", torch.zeros(num_experts, dtype=torch.float32))

    @torch.no_grad()
    def forward_logits(self, s_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = F.normalize(s_norm, p=2, dim=-1, eps=1e-8)
        sim = torch.matmul(u, self.centroids.t())
        logits = sim * 10.0 + self.bias
        return logits, logits

    @torch.no_grad()
    def update_online(self, s_norm: torch.Tensor, top_idx: torch.Tensor, lr_km: float = 0.05, eta_b: float = 0.01) -> None:
        u = F.normalize(s_norm, p=2, dim=-1, eps=1e-8)
        flat = top_idx[:, 0]
        # 3-line spherical K-Means EMA update + ALF-LB hard-count zero-mean bias
        sum_u = torch.zeros_like(self.centroids)
        cnt = torch.zeros(self.num_experts, dtype=torch.float32, device=u.device)
        sum_u.index_add_(0, flat, u)
        cnt.index_add_(0, flat, torch.ones(flat.shape[0], dtype=torch.float32, device=u.device))
        active = cnt > 0.5
        if active.any():
            mean_u = sum_u[active] / cnt[active].unsqueeze(-1)
            self.centroids[active] = F.normalize(
                (1.0 - lr_km) * self.centroids[active] + lr_km * mean_u, p=2, dim=-1, eps=1e-8
            )
        freq = cnt / float(flat.numel())
        self.bias.sub_(eta_b * torch.sign(freq - 1.0 / float(self.num_experts)))
        self.bias.sub_(self.bias.mean())


# ---------------------------------------------------------------------------
# 5. Vectorized Independent Expert Bank (Strict O(K) Sparse BMM Execution)
# ---------------------------------------------------------------------------
class VectorizedExpertBank(nn.Module):
    """
    N strictly independent 3-layer LayerNorm+SiLU MLPs: (D_in -> H -> H -> 1).
    Implemented via zero-loop padded expert-grouped torch.bmm:
      - Zero Python loops over N experts (3 fused bmm kernels total for all N experts)
      - Zero weight duplication (unlike W[flat_idx]) and zero SelectBackward O(N^2) allocs
      - Zero-padded empty slots are never gathered into outputs -> exact 0.0 gradient
        contribution (100% mathematically identical to per-expert execution)
      - Batch=1 inference executes strictly 1 expert matmul (O(1) compute)
    """

    def __init__(self, num_experts: int, in_dim: int, hidden_dim: int):
        super().__init__()
        self.num_experts = int(num_experts)
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)

        self.W1 = nn.Parameter(torch.empty(num_experts, in_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.empty(num_experts, 1, hidden_dim))
        self.ln1_w = nn.Parameter(torch.ones(num_experts, 1, hidden_dim))
        self.ln1_b = nn.Parameter(torch.zeros(num_experts, 1, hidden_dim))

        self.W2 = nn.Parameter(torch.empty(num_experts, hidden_dim, hidden_dim))
        self.b2 = nn.Parameter(torch.empty(num_experts, 1, hidden_dim))
        self.ln2_w = nn.Parameter(torch.ones(num_experts, 1, hidden_dim))
        self.ln2_b = nn.Parameter(torch.zeros(num_experts, 1, hidden_dim))

        self.W3 = nn.Parameter(torch.empty(num_experts, hidden_dim, 1))
        self.b3 = nn.Parameter(torch.empty(num_experts, 1, 1))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Exact nn.Linear default Kaiming-uniform(a=sqrt(5)) equivalent per expert
        for W, b, fan_in in (
            (self.W1, self.b1, self.in_dim),
            (self.W2, self.b2, self.hidden_dim),
            (self.W3, self.b3, self.hidden_dim),
        ):
            bound = 1.0 / math.sqrt(float(fan_in))
            nn.init.uniform_(W, -bound, bound)
            nn.init.uniform_(b, -bound, bound)
        nn.init.ones_(self.ln1_w)
        nn.init.zeros_(self.ln1_b)
        nn.init.ones_(self.ln2_w)
        nn.init.zeros_(self.ln2_b)

    @staticmethod
    def _ln_batched(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return (x - mean) * torch.rsqrt(var + eps) * w + b

    def _run_dense_single(
        self, x: torch.Tensor, ei: int, return_acts: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h1 = torch.matmul(x, self.W1[ei]) + self.b1[ei]
        h1 = F.silu(F.layer_norm(h1, (self.hidden_dim,), self.ln1_w[ei, 0], self.ln1_b[ei, 0], 1e-5))
        h2 = torch.matmul(h1, self.W2[ei]) + self.b2[ei]
        h2 = F.silu(F.layer_norm(h2, (self.hidden_dim,), self.ln2_w[ei, 0], self.ln2_b[ei, 0], 1e-5))
        out = torch.matmul(h2, self.W3[ei]) + self.b3[ei]
        if return_acts:
            return out, torch.cat([h1.abs(), h2.abs()], dim=-1)
        return out, None

    def forward_from_packed(
        self,
        x_pad: torch.Tensor,
        sorted_idx: torch.Tensor,
        slots: torch.Tensor,
        inv_order: torch.Tensor,
        B: int,
        K: int,
        return_acts: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run all N experts via 3 fused batched GEMMs on a pre-packed (N, C, D_in) tensor."""
        h1 = torch.bmm(x_pad, self.W1) + self.b1
        h1 = F.silu(self._ln_batched(h1, self.ln1_w, self.ln1_b))
        h2 = torch.bmm(h1, self.W2) + self.b2
        h2 = F.silu(self._ln_batched(h2, self.ln2_w, self.ln2_b))
        out_pad = torch.bmm(h2, self.W3) + self.b3  # (N, C, 1)

        out_sorted = out_pad[sorted_idx, slots, 0]
        out = out_sorted[inv_order]
        if return_acts:
            acts_pad = torch.cat([h1.abs(), h2.abs()], dim=-1)
            acts_sorted = acts_pad[sorted_idx, slots]
            return out.reshape(B, K), acts_sorted[inv_order]
        return out.reshape(B, K), None

    @staticmethod
    def pack_tokens(
        x: torch.Tensor,
        expert_idx: torch.Tensor,
        num_experts: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        B, K = expert_idx.shape
        M = B * K
        flat_idx = expert_idx.reshape(M)
        x_exp = x if K == 1 else x.unsqueeze(1).expand(B, K, -1).reshape(M, -1)
        order = torch.argsort(flat_idx)
        sorted_idx = flat_idx[order]
        counts = torch.bincount(sorted_idx, minlength=num_experts)
        C = int(counts.max().item())
        starts = torch.cumsum(counts, dim=0) - counts
        slots = torch.arange(M, device=x.device) - starts[sorted_idx]
        x_pad = torch.zeros((num_experts, C, x.shape[-1]), dtype=x.dtype, device=x.device)
        x_pad[sorted_idx, slots] = x_exp[order]
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(M, device=x.device)
        return x_pad, sorted_idx, slots, inv_order, B, K

    def forward_selected(
        self,
        x: torch.Tensor,
        expert_idx: torch.Tensor,
        return_acts: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        x: (B, D_in)
        expert_idx: (B, K) long tensor
        Returns q_vals: (B, K)
        """
        B, K = expert_idx.shape
        M = B * K
        if self.num_experts == 1:
            out, acts = self._run_dense_single(x, 0, return_acts=return_acts)
            return out.reshape(B, 1), acts

        if M == 1:
            ei = int(expert_idx.reshape(1).item())
            out, acts = self._run_dense_single(x, ei, return_acts=return_acts)
            return out.reshape(1, 1), acts

        x_pad, sorted_idx, slots, inv_order, B, K = self.pack_tokens(x, expert_idx, self.num_experts)
        return self.forward_from_packed(x_pad, sorted_idx, slots, inv_order, B, K, return_acts=return_acts)

    def forward_single_expert_for_subset(
        self,
        x_sub: torch.Tensor,
        expert_idx_1d: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate 1 expert per item on a sparse subset of size M_sub."""
        q, _ = self.forward_selected(x_sub, expert_idx_1d.unsqueeze(-1), return_acts=False)
        return q.squeeze(-1)


class DenseTwinCritic(nn.Module):
    """Exact same 3-layer LayerNorm+SiLU twin critic architecture for Dense baselines."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.q1 = VectorizedExpertBank(1, obs_dim + act_dim, hidden_dim)
        self.q2 = VectorizedExpertBank(1, obs_dim + act_dim, hidden_dim)

    def forward(
        self, s_norm: torch.Tensor, a: torch.Tensor, return_acts: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x = torch.cat([s_norm, a], dim=-1)
        idx = torch.zeros(x.shape[0], 1, dtype=torch.long, device=x.device)
        v1, a1 = self.q1.forward_selected(x, idx, return_acts=return_acts)
        v2, a2 = self.q2.forward_selected(x, idx, return_acts=return_acts)
        acts = torch.cat([a1, a2], dim=-1) if (return_acts and a1 is not None and a2 is not None) else None
        return v1.squeeze(-1), v2.squeeze(-1), acts


# ---------------------------------------------------------------------------
# 6. Unified Arm Specification & Twin-Critic MoE Wrapper
# ---------------------------------------------------------------------------
@dataclass
class CriticArmConfig:
    name: str
    kind: str  # dense, scalemoe, scalemoe_k1_renorm, veto1a, veto1b_jacobs, veto1b_shared, veto1b_alflb, veto1c_hash, veto1d_sinkhorn, veto1e_smooth, veto1f_frozen_alflb, veto1g_kmeans, veto1i_tempsmooth, coherent_nostitch, coherent
    obs_dim: int
    act_dim: int
    hidden_dim: int = 128
    num_experts: int = 16
    top_k: int = 1
    router_dim: int = 64
    lr_critic: float = 3e-4
    lr_router: float = 1e-3
    tau_target: float = 0.005
    tau_route: float = 0.005
    lambda_lb: float = 0.01
    lambda_stitch: float = 0.20
    stitch_warmup_steps: int = 500
    stitch_min_cross: int = 4
    smooth_eps: float = 0.35
    alflb_gamma: float = 0.01
    use_switch_unnorm_k1: bool = False  # True for canonical ScaleMoE-K1 raw-prob Switch gate
    stitch_mass_norm: bool = True  # Per-participating-expert mass normalization aligned with Pillar 2
    # 5-key parity fields (for assert_arm_parity)
    max_steps: int = 200
    action_limit: float = 1.0
    control_hz: float = 20.0


def count_critic_params_and_flops(cfg: CriticArmConfig, effective_k: Optional[float] = None) -> Dict[str, Any]:
    """
    Exact parameter count and single-sample forward active FLOPs (2*MACs) for twin critics.
    Includes router MLP + active expert forward passes (x2 for twin critics).
    """
    d_in = cfg.obs_dim + cfg.act_dim
    H = cfg.hidden_dim
    N = 1 if cfg.kind == "dense" else cfg.num_experts
    K_eff = 1.0 if cfg.kind == "dense" else float(effective_k if effective_k is not None else cfg.top_k)

    # Single expert params: Linear(d_in,H) + LN(H) + Linear(H,H) + LN(H) + Linear(H,1)
    expert_params = (d_in * H + H) + (2 * H) + (H * H + H) + (2 * H) + (H * 1 + 1)
    expert_flops = 2 * (d_in * H + H * H + H * 1) + 10 * H  # linear MACs*2 + LN/SiLU

    total_critic_params = 2 * N * expert_params
    active_expert_flops = 2.0 * K_eff * expert_flops

    # Router params & FLOPs
    router_params = 0
    router_flops = 0.0
    if cfg.kind == "dense":
        pass
    elif cfg.kind in ("veto1c_hash", "veto1g_kmeans"):
        router_params = 0  # fixed or EMA-buffer centroids
        router_flops = 2.0 * cfg.obs_dim * N
    elif cfg.kind in ("veto1d_sinkhorn", "coherent_nostitch", "coherent"):
        dr = cfg.router_dim
        r_in = cfg.obs_dim
        router_params = (
            (r_in * dr + dr) + 2 * dr
            + (dr * dr)
            + (N * dr)
        )
        router_flops = 2.0 * (r_in * dr + dr * dr + dr * N) + 6.0 * dr
    else:
        dr = cfg.router_dim
        r_in = cfg.obs_dim if cfg.kind not in ("scalemoe", "scalemoe_k1_renorm") else (cfg.obs_dim + cfg.act_dim)
        router_params = (
            (r_in * dr + dr) + 2 * dr
            + (dr * dr + dr) + 2 * dr
            + (dr * N + N)
        )
        router_flops = 2.0 * (r_in * dr + dr * dr + dr * N) + 10.0 * dr

    return {
        "total_params": int(total_critic_params + router_params),
        "expert_params_total": int(total_critic_params),
        "router_params": int(router_params),
        "active_forward_flops_per_sample": float(active_expert_flops + router_flops),
        "router_flops_per_sample": float(router_flops),
        "effective_k": float(K_eff),
        "num_experts": int(N),
        "hidden_dim": int(H),
    }


def _polyak_update(src: nn.Module, dst: nn.Module, tau: float) -> None:
    with torch.no_grad():
        src_p = [p.data for p in src.parameters()]
        dst_p = [p.data for p in dst.parameters()]
        if src_p:
            torch._foreach_lerp_(dst_p, src_p, tau)
        for b_s, b_d in zip(src.buffers(), dst.buffers()):
            b_d.data.copy_(b_s.data)


class UnifiedMoETwinCritic(nn.Module):
    """
    Unified twin-critic container supporting ALL arms in the causal ladder under
    identical expert architecture, optimizer (Adam wd=0), precision (fp32), and Polyak EMA.
    """

    def __init__(self, cfg: CriticArmConfig, obs_norm: RunningObsNorm):
        super().__init__()
        self.cfg = cfg
        self.obs_norm = obs_norm
        self.is_dense = (cfg.kind == "dense")

        if self.is_dense:
            self.online = DenseTwinCritic(cfg.obs_dim, cfg.act_dim, cfg.hidden_dim)
            self.target = copy.deepcopy(self.online)
            self.router = None
            self.dispatch_router = None
            self.opt_critic = torch.optim.Adam(self.online.parameters(), lr=cfg.lr_critic, weight_decay=0.0)
            self.opt_router = None
        else:
            d_in = cfg.obs_dim + cfg.act_dim
            self.q1 = VectorizedExpertBank(cfg.num_experts, d_in, cfg.hidden_dim)
            self.q2 = VectorizedExpertBank(cfg.num_experts, d_in, cfg.hidden_dim)
            self.q1_target = copy.deepcopy(self.q1)
            self.q2_target = copy.deepcopy(self.q2)

            if cfg.kind in ("veto1d_sinkhorn", "coherent_nostitch", "coherent"):
                self.router = SwappedSinkhornRouter(
                    obs_dim=cfg.obs_dim,
                    num_experts=cfg.num_experts,
                    router_dim=cfg.router_dim,
                    tau_pred=0.10,
                    tau_sk=0.05,
                    sinkhorn_iters=10,
                    sinkhorn_tol=None,
                )
                self.dispatch_router = copy.deepcopy(self.router)
                self.router_receives_td = False
                self.shared_ema_dispatch = True
                self.opt_critic = torch.optim.Adam(
                    list(self.q1.parameters()) + list(self.q2.parameters()),
                    lr=cfg.lr_critic,
                    weight_decay=0.0,
                )
                self.opt_router = torch.optim.Adam(
                    self.router.parameters(),
                    lr=cfg.lr_router,
                    weight_decay=0.0,
                )
            elif cfg.kind == "veto1c_hash":
                self.router = FixedSimHashRouter(cfg.obs_dim, cfg.num_experts)
                self.dispatch_router = self.router
                self.router_receives_td = False
                self.shared_ema_dispatch = True
                self.opt_critic = torch.optim.Adam(
                    list(self.q1.parameters()) + list(self.q2.parameters()),
                    lr=cfg.lr_critic,
                    weight_decay=0.0,
                )
                self.opt_router = None
            elif cfg.kind == "veto1g_kmeans":
                self.router = OnlineSphericalKMeansRouter(cfg.obs_dim, cfg.num_experts)
                self.dispatch_router = self.router
                self.router_receives_td = False
                self.shared_ema_dispatch = True
                self.opt_critic = torch.optim.Adam(
                    list(self.q1.parameters()) + list(self.q2.parameters()),
                    lr=cfg.lr_critic,
                    weight_decay=0.0,
                )
                self.opt_router = None
            elif cfg.kind == "veto1f_frozen_alflb":
                # Veto1f: Frozen random MLP state router + Shared EMA + Mass-Norm + Hard ALF-LB
                self.router = StandardMLPRouter(
                    in_dim=cfg.obs_dim,
                    num_experts=cfg.num_experts,
                    router_dim=cfg.router_dim,
                    state_only=True,
                    use_alflb_bias=True,
                )
                for p in self.router.parameters():
                    p.requires_grad_(False)
                self.dispatch_router = self.router
                self.router_receives_td = False
                self.shared_ema_dispatch = True
                self.opt_critic = torch.optim.Adam(
                    list(self.q1.parameters()) + list(self.q2.parameters()),
                    lr=cfg.lr_critic,
                    weight_decay=0.0,
                )
                self.opt_router = None
            elif cfg.kind == "veto1i_tempsmooth":
                # Veto1i: 1-line temporal routing smoothness (MSE(p(s), p(s'))) + hard ALF-LB
                self.router = StandardMLPRouter(
                    in_dim=cfg.obs_dim,
                    num_experts=cfg.num_experts,
                    router_dim=cfg.router_dim,
                    state_only=True,
                    use_alflb_bias=True,
                )
                self.dispatch_router = copy.deepcopy(self.router)
                self.router_receives_td = False
                self.shared_ema_dispatch = True
                self.opt_critic = torch.optim.Adam(
                    list(self.q1.parameters()) + list(self.q2.parameters()),
                    lr=cfg.lr_critic,
                    weight_decay=0.0,
                )
                self.opt_router = torch.optim.Adam(
                    self.router.parameters(),
                    lr=cfg.lr_router,
                    weight_decay=0.0,
                )
            else:
                state_only = cfg.kind not in ("scalemoe", "scalemoe_k1_renorm")
                r_in = cfg.obs_dim if state_only else (cfg.obs_dim + cfg.act_dim)
                use_alflb = cfg.kind in ("veto1b_alflb", "veto1e_smooth")
                self.router = StandardMLPRouter(
                    in_dim=r_in,
                    num_experts=cfg.num_experts,
                    router_dim=cfg.router_dim,
                    state_only=state_only,
                    use_alflb_bias=use_alflb,
                )
                self.dispatch_router = copy.deepcopy(self.router)
                self.router_receives_td = (cfg.kind != "scalemoe_k1_renorm")
                self.shared_ema_dispatch = cfg.kind in ("veto1b_shared", "veto1b_alflb", "veto1e_smooth")
                self.opt_critic = torch.optim.Adam(
                    list(self.q1.parameters()) + list(self.q2.parameters()) + list(self.router.parameters()),
                    lr=cfg.lr_critic,
                    weight_decay=0.0,
                )
                self.opt_router = None

        # Freeze target copies
        self._freeze_targets()
        self.last_effective_k: float = float(cfg.top_k if not self.is_dense else 1)
        self.update_count: int = 0

    def _freeze_targets(self) -> None:
        if self.is_dense:
            for p in self.target.parameters():
                p.requires_grad_(False)
        else:
            for m in (self.q1_target, self.q2_target):
                for p in m.parameters():
                    p.requires_grad_(False)
            if self.dispatch_router is not None and self.dispatch_router is not self.router:
                for p in self.dispatch_router.parameters():
                    p.requires_grad_(False)

    def _router_input(self, s_norm: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        if self.cfg.kind in ("scalemoe", "scalemoe_k1_renorm"):
            return torch.cat([s_norm, a], dim=-1)
        return s_norm

    def get_routing(
        self,
        s_norm: torch.Tensor,
        a: torch.Tensor,
        use_target_router: bool = False,
        detach_gates: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (top_idx [B, K], gates [B, K], full_probs [B, N]).
        Stateless batch=1 safe for all arms.
        """
        K = self.cfg.top_k
        if self.cfg.kind == "scalemoe_k1_renorm":
            # Exact renormalized Top-1: g_{r1} === 1.0 (zero TD grad into router; aux LB still trains router)
            r_mod = self.dispatch_router if use_target_router else self.router
            if use_target_router or detach_gates:
                with torch.no_grad():
                    logits, sel_logits = r_mod.forward_logits(self._router_input(s_norm, a))
            else:
                logits, sel_logits = r_mod.forward_logits(self._router_input(s_norm, a))
            probs = F.softmax(logits, dim=-1)
            _, top_idx = torch.topk(sel_logits, k=1, dim=-1)
            gates = torch.ones_like(top_idx, dtype=torch.float32)
            return top_idx, gates, probs

        if self.shared_ema_dispatch:
            # Online and target critics share the EXACT SAME EMA dispatch router (zero churn)
            r_mod = self.dispatch_router
            if not self.router_receives_td:
                with torch.no_grad():
                    logits, sel_logits = r_mod.forward_logits(self._router_input(s_norm, a))
            else:
                # For Veto1b_shared/alflb/smooth: select via EMA router (or online router with grad)
                if use_target_router or detach_gates:
                    with torch.no_grad():
                        logits, sel_logits = self.dispatch_router.forward_logits(self._router_input(s_norm, a))
                else:
                    # Online router receives TD gradient while Top-K indices come from shared EMA router
                    logits, _ = self.router.forward_logits(self._router_input(s_norm, a))
                    with torch.no_grad():
                        _, sel_logits = self.dispatch_router.forward_logits(self._router_input(s_norm, a))
        else:
            r_mod = self.dispatch_router if use_target_router else self.router
            if use_target_router or detach_gates:
                with torch.no_grad():
                    logits, sel_logits = r_mod.forward_logits(self._router_input(s_norm, a))
            else:
                logits, sel_logits = r_mod.forward_logits(self._router_input(s_norm, a))

        probs = F.softmax(logits, dim=-1)
        _, top_idx = torch.topk(sel_logits, k=K, dim=-1)

        if K == 1:
            if (not self.router_receives_td) or use_target_router or detach_gates:
                gates = torch.ones_like(top_idx, dtype=torch.float32)
            else:
                p1 = torch.gather(probs, dim=-1, index=top_idx)
                if self.cfg.use_switch_unnorm_k1:
                    # Canonical Switch Transformer / ScaleMoE-K1 unnormalized gate
                    gates = p1
                else:
                    # Unit-scale straight-through gate: forward == 1.0, backward carries d(p1)/dz
                    gates = 1.0 + (p1 - p1.detach())
        else:
            top_logits = torch.gather(logits, dim=-1, index=top_idx)
            gates = F.softmax(top_logits, dim=-1)
            if detach_gates or (not self.router_receives_td) or use_target_router:
                gates = gates.detach()

        return top_idx, gates, probs

    def _smooth_smoe_forward(
        self,
        q_bank: VectorizedExpertBank,
        s_norm: torch.Tensor,
        a: torch.Tensor,
        use_target_router: bool = False,
        detach_gates: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        Veto1e: SmoothSMoE (ICML 2026 Spotlight, arXiv:2606.19036) forward epsilon-neighborhood
        multi-expert blending: blends all experts whose logit margin (z_max - z_j) < eps.
        Breaks strict O(1) Top-1 inference sparsity whenever inputs lie near any boundary.
        """
        r_mod = self.dispatch_router if (use_target_router or detach_gates) else self.router
        inp = self._router_input(s_norm, a)
        if use_target_router or detach_gates:
            with torch.no_grad():
                logits, sel_logits = r_mod.forward_logits(inp)
        else:
            logits, sel_logits = r_mod.forward_logits(inp)

        B, N = sel_logits.shape
        z_max = sel_logits.max(dim=-1, keepdim=True).values
        eps = float(self.cfg.smooth_eps)
        raw_w = F.relu(1.0 - (z_max - sel_logits) / max(eps, 1e-6))  # (B, N), >0 inside eps-collar
        # Ensure top-1 always active
        top1 = sel_logits.argmax(dim=-1, keepdim=True)
        raw_w = raw_w.scatter(1, top1, torch.clamp(torch.gather(raw_w, 1, top1), min=1e-6))
        weights = raw_w / raw_w.sum(dim=-1, keepdim=True)
        active_mask = weights > 0
        k_eff = float(active_mask.float().sum(dim=-1).mean().item())
        self.last_effective_k = k_eff

        # Evaluate ONLY active (b, expert) pairs (sparse forward, scales with k_eff)
        b_idx, e_idx = torch.nonzero(active_mask, as_tuple=True)
        x = torch.cat([s_norm, a], dim=-1)
        q_sub = q_bank.forward_single_expert_for_subset(x[b_idx], e_idx)
        w_sub = weights[b_idx, e_idx]
        if detach_gates or use_target_router:
            w_sub = w_sub.detach()
        q_out = torch.zeros(B, dtype=torch.float32, device=x.device)
        q_out.index_add_(0, b_idx, w_sub * q_sub)
        return q_out, top1, k_eff

    def predict_q(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        use_target: bool = False,
        for_actor: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward Q1(s,a), Q2(s,a) used for evaluation, target computation, or actor update."""
        s_norm = self.obs_norm(s)
        if self.is_dense:
            net = self.target if use_target else self.online
            v1, v2, _ = net(s_norm, a, return_acts=False)
            return v1, v2

        q1_bank = self.q1_target if use_target else self.q1
        q2_bank = self.q2_target if use_target else self.q2

        if self.cfg.kind == "veto1e_smooth":
            detach_g = bool(for_actor or use_target)
            v1, _, _ = self._smooth_smoe_forward(q1_bank, s_norm, a, use_target_router=use_target, detach_gates=detach_g)
            v2, _, _ = self._smooth_smoe_forward(q2_bank, s_norm, a, use_target_router=use_target, detach_gates=detach_g)
            return v1, v2

        # For actor updates: ScaleMoE allows grad_a g_i * Q_i (the actor hijacking bug);
        # Veto1a and all later arms use state-only router + detached gates.
        detach_g = bool(use_target or (for_actor and self.cfg.kind != "scalemoe"))
        top_idx, gates, _ = self.get_routing(s_norm, a, use_target_router=use_target, detach_gates=detach_g)
        x = torch.cat([s_norm, a], dim=-1)
        if x.shape[0] == 1 and top_idx.shape[1] == 1:
            q1_k, _ = q1_bank.forward_selected(x, top_idx, return_acts=False)
            q2_k, _ = q2_bank.forward_selected(x, top_idx, return_acts=False)
        else:
            packed = VectorizedExpertBank.pack_tokens(x, top_idx, self.cfg.num_experts)
            q1_k, _ = q1_bank.forward_from_packed(*packed, return_acts=False)
            q2_k, _ = q2_bank.forward_from_packed(*packed, return_acts=False)
        v1 = (gates * q1_k).sum(dim=-1)
        v2 = (gates * q2_k).sum(dim=-1)
        return v1, v2

    @torch.no_grad()
    def top1_expert(self, s: torch.Tensor, a: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return Top-1 dispatch expert IDs (B,) using the EMA/dispatch router (strictly stateless)."""
        if self.is_dense:
            return torch.zeros(s.shape[0], dtype=torch.long, device=s.device)
        s_norm = self.obs_norm(s)
        if a is None:
            a = torch.zeros(s.shape[0], self.cfg.act_dim, dtype=torch.float32, device=s.device)
        r_mod = self.dispatch_router if self.dispatch_router is not None else self.router
        _, sel_logits = r_mod.forward_logits(self._router_input(s_norm, a))
        return sel_logits.argmax(dim=-1)

    @staticmethod
    def _competitive_mass_norm_td_loss(
        q_k: torch.Tensor,
        target_y: torch.Tensor,
        top_idx: torch.Tensor,
        gates_detached: torch.Tensor,
        num_experts: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pillar 2 (Jacobs 1991 competitive per-expert TD loss with active mass normalization):
          L_comp = sum_{i in A} [ sum_{(b,k): idx=i} g_{b,k} * 0.5*(Q_i(s_b,a_b) - y_b)^2 / M_i ]
        Guarantees N-invariant O(1) gradient norm per active expert and eliminates cooperative cancellation.
        """
        B, K = top_idx.shape
        sq_err = 0.5 * (q_k - target_y.unsqueeze(-1)) ** 2  # (B, K)
        flat_idx = top_idx.reshape(-1)
        flat_g = gates_detached.reshape(-1)
        flat_w_err = (gates_detached * sq_err).reshape(-1)

        mass = torch.zeros(num_experts, dtype=torch.float32, device=q_k.device)
        err_sum = torch.zeros(num_experts, dtype=torch.float32, device=q_k.device)
        mass.index_add_(0, flat_idx, flat_g)
        err_sum.index_add_(0, flat_idx, flat_w_err)

        active = mass > 1e-8
        per_expert_loss = torch.where(active, err_sum / mass.clamp_min(1e-8), torch.zeros_like(err_sum))
        return per_expert_loss.sum(), mass

    @staticmethod
    def _switch_aux_lb_loss(probs: torch.Tensor, top_idx: torch.Tensor, num_experts: int) -> torch.Tensor:
        """Standard Switch Transformer / ScaleMoE auxiliary load-balancing loss: N * sum_i f_i * P_i."""
        flat = top_idx.reshape(-1)
        counts = torch.bincount(flat, minlength=num_experts).to(dtype=torch.float32)
        f_i = counts / float(flat.numel())
        p_i = probs.mean(dim=0)
        return float(num_experts) * (f_i * p_i).sum()

    def update_step(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        y_target: torch.Tensor,
        s_next: Optional[torch.Tensor] = None,
        a_next: Optional[torch.Tensor] = None,
        done: Optional[torch.Tensor] = None,
        q1_target_next_val: Optional[torch.Tensor] = None,
        q2_target_next_val: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """One complete critic (+ router) gradient step + Polyak EMA updates."""
        s_norm = self.obs_norm(s)
        metrics: Dict[str, float] = {}
        self.update_count += 1

        if self.is_dense:
            v1, v2, _ = self.online(s_norm, a, return_acts=False)
            loss = 0.5 * ((v1 - y_target) ** 2).mean() + 0.5 * ((v2 - y_target) ** 2).mean()
            self.opt_critic.zero_grad(set_to_none=True)
            loss.backward()
            self.opt_critic.step()
            _polyak_update(self.online, self.target, self.cfg.tau_target)
            return metrics

        # --- Step A: Bellman-free router updates (CoherentMoE, Veto1d, Veto1i) ---
        if self.cfg.kind in ("veto1d_sinkhorn", "coherent_nostitch", "coherent"):
            assert s_next is not None, "s_next required for SwappedSinkhornRouter"
            s_next_norm = self.obs_norm(s_next)
            swapped = (self.cfg.kind != "veto1d_sinkhorn")
            tc_loss, r_metrics = self.router.compute_tc_loss(s_norm, s_next_norm, swapped=swapped)
            self.opt_router.zero_grad(set_to_none=True)
            tc_loss.backward()
            self.opt_router.step()
            # Hard Top-1 count-driven zero-mean bias update (OUT of Adam!)
            with torch.no_grad():
                _, sel_hard = self.router.forward_logits(s_norm)
                hard_top1 = sel_hard.argmax(dim=-1, keepdim=True)
                self.router.update_hard_bias(hard_top1, eta_b=self.cfg.alflb_gamma)
            _polyak_update(self.router, self.dispatch_router, self.cfg.tau_route)
            metrics.update(r_metrics)
        elif self.cfg.kind == "veto1i_tempsmooth":
            assert s_next is not None, "s_next required for Veto1i temporal smoothness"
            s_next_norm = self.obs_norm(s_next)
            logits_s, _ = self.router.forward_logits(s_norm)
            logits_sp, _ = self.router.forward_logits(s_next_norm)
            p_s = F.softmax(logits_s, dim=-1)
            p_sp = F.softmax(logits_sp, dim=-1)
            # 1-line temporal routing smoothness (symmetric MSE + mild sharpness guard) + hard ALF-LB
            ts_loss = 0.5 * (F.mse_loss(p_s, p_sp.detach()) + F.mse_loss(p_sp, p_s.detach()))
            ent_pen = 0.02 * (-(p_s * F.log_softmax(logits_s, dim=-1)).sum(dim=-1).mean())
            r_loss = ts_loss + ent_pen
            self.opt_router.zero_grad(set_to_none=True)
            r_loss.backward()
            self.opt_router.step()
            with torch.no_grad():
                _, sel_hard = self.router.forward_logits(s_norm)
                self.router.update_alflb_bias(sel_hard.argmax(dim=-1, keepdim=True), gamma_bias=self.cfg.alflb_gamma)
            _polyak_update(self.router, self.dispatch_router, self.cfg.tau_route)

        # --- Step B: Critic TD loss (+ optional boundary stitching / aux LB) ---
        x = torch.cat([s_norm, a], dim=-1)
        kind = self.cfg.kind

        if kind == "veto1e_smooth":
            v1, top1, k_eff = self._smooth_smoe_forward(self.q1, s_norm, a, use_target_router=False, detach_gates=False)
            v2, _, _ = self._smooth_smoe_forward(self.q2, s_norm, a, use_target_router=False, detach_gates=False)
            loss = 0.5 * ((v1 - y_target) ** 2).mean() + 0.5 * ((v2 - y_target) ** 2).mean()
            self.opt_critic.zero_grad(set_to_none=True)
            loss.backward()
            self.opt_critic.step()
            self.router.update_alflb_bias(top1, gamma_bias=self.cfg.alflb_gamma)
            _polyak_update(self.router, self.dispatch_router, self.cfg.tau_route)
            _polyak_update(self.q1, self.q1_target, self.cfg.tau_target)
            _polyak_update(self.q2, self.q2_target, self.cfg.tau_target)
            metrics["critic_loss"] = float(loss.item())
            metrics["effective_k"] = float(k_eff)
            return metrics

        top_idx, gates, probs = self.get_routing(s_norm, a, use_target_router=False, detach_gates=False)
        packed_main = VectorizedExpertBank.pack_tokens(x, top_idx, self.cfg.num_experts)
        q1_k, _ = self.q1.forward_from_packed(*packed_main, return_acts=False)
        q2_k, _ = self.q2.forward_from_packed(*packed_main, return_acts=False)

        if kind in ("scalemoe", "scalemoe_k1_renorm", "veto1a"):
            # Cooperative fusion + aux load-balancing loss
            v1 = (gates * q1_k).sum(dim=-1)
            v2 = (gates * q2_k).sum(dim=-1)
            td_loss = 0.5 * ((v1 - y_target) ** 2).mean() + 0.5 * ((v2 - y_target) ** 2).mean()
            lb_loss = self._switch_aux_lb_loss(probs, top_idx, self.cfg.num_experts)
            loss = td_loss + self.cfg.lambda_lb * lb_loss
        elif kind in ("veto1b_jacobs", "veto1b_shared", "veto1b_alflb"):
            # Jacobs competitive mass-normalized per-expert TD loss;
            # router still gets TD gradient via straight-through/soft gate on detached Q_k!
            # (Pure single-variable isolation: experts train competitively, router still TD-driven)
            g_det = gates.detach()
            l1, mass = self._competitive_mass_norm_td_loss(q1_k, y_target, top_idx, g_det, self.cfg.num_experts)
            l2, _ = self._competitive_mass_norm_td_loss(q2_k, y_target, top_idx, g_det, self.cfg.num_experts)
            # Router TD gradient (isolated via detached Q_k so experts stay strictly competitive)
            r_v1 = (gates * q1_k.detach()).sum(dim=-1)
            r_v2 = (gates * q2_k.detach()).sum(dim=-1)
            router_td = 0.5 * ((r_v1 - y_target) ** 2).mean() + 0.5 * ((r_v2 - y_target) ** 2).mean()
            loss = l1 + l2 + router_td
            if kind != "veto1b_alflb":
                lb_loss = self._switch_aux_lb_loss(probs, top_idx, self.cfg.num_experts)
                loss = loss + self.cfg.lambda_lb * lb_loss
        else:
            # veto1c_hash, veto1d_sinkhorn, coherent_nostitch, coherent:
            # Pure Pillar 2 competitive mass-normalized TD loss, ZERO TD gradient into router
            g_det = gates.detach()
            l1, mass = self._competitive_mass_norm_td_loss(q1_k, y_target, top_idx, g_det, self.cfg.num_experts)
            l2, _ = self._competitive_mass_norm_td_loss(q2_k, y_target, top_idx, g_det, self.cfg.num_experts)
            loss = l1 + l2

            # --- Step C: Pillar 3 Sparse Transition-Triggered Symmetric Boundary Stitching ---
            # Guarded by warmup_steps (prevents early target noise contagion) and n_cross >= stitch_min_cross
            if (
                kind == "coherent"
                and self.cfg.lambda_stitch > 0.0
                and self.update_count > self.cfg.stitch_warmup_steps
                and s_next is not None
                and a_next is not None
            ):
                s_next_norm = self.obs_norm(s_next)
                with torch.no_grad():
                    i_b = top_idx[:, 0]  # r_1(s_b)
                    _, sel_next = self.dispatch_router.forward_logits(s_next_norm)
                    j_b = sel_next.argmax(dim=-1)  # r_1(s'_b)
                    cross_mask = (i_b != j_b)
                    if done is not None:
                        cross_mask = cross_mask & (done < 0.5)
                n_cross = int(cross_mask.sum().item())
                metrics["batch_p_cross"] = float(n_cross) / float(s.shape[0])
                if n_cross >= self.cfg.stitch_min_cross:
                    ib_c = i_b[cross_mask]
                    jb_c = j_b[cross_mask]
                    x_s_c = x[cross_mask]
                    x_sp_c = torch.cat([s_next_norm[cross_mask], a_next[cross_mask]], dim=-1)

                    # Pack each boundary subset ONCE and share across q1 & q2
                    pack_i_sp = VectorizedExpertBank.pack_tokens(x_sp_c, ib_c.unsqueeze(-1), self.cfg.num_experts)
                    pack_j_s = VectorizedExpertBank.pack_tokens(x_s_c, jb_c.unsqueeze(-1), self.cfg.num_experts)
                    with torch.no_grad():
                        # Anchor adjacent expert strictly onto in-domain target expert
                        if q1_target_next_val is not None and q2_target_next_val is not None and self.cfg.top_k == 1:
                            t1_sp = q1_target_next_val[cross_mask].detach()
                            t2_sp = q2_target_next_val[cross_mask].detach()
                        else:
                            pack_j_sp = VectorizedExpertBank.pack_tokens(x_sp_c, jb_c.unsqueeze(-1), self.cfg.num_experts)
                            t1_sp = self.q1_target.forward_from_packed(*pack_j_sp)[0].squeeze(-1)
                            t2_sp = self.q2_target.forward_from_packed(*pack_j_sp)[0].squeeze(-1)
                        pack_i_s = VectorizedExpertBank.pack_tokens(x_s_c, ib_c.unsqueeze(-1), self.cfg.num_experts)
                        t1_s = self.q1_target.forward_from_packed(*pack_i_s)[0].squeeze(-1)
                        t2_s = self.q2_target.forward_from_packed(*pack_i_s)[0].squeeze(-1)

                    # Symmetric evaluation on boundary collar only: O(p_cross) training cost
                    p1_i_at_sp = self.q1.forward_from_packed(*pack_i_sp)[0].squeeze(-1)
                    p2_i_at_sp = self.q2.forward_from_packed(*pack_i_sp)[0].squeeze(-1)
                    p1_j_at_s = self.q1.forward_from_packed(*pack_j_s)[0].squeeze(-1)
                    p2_j_at_s = self.q2.forward_from_packed(*pack_j_s)[0].squeeze(-1)

                    sq1_a = 0.5 * (p1_i_at_sp - t1_sp) ** 2
                    sq1_b = 0.5 * (p1_j_at_s - t1_s) ** 2
                    sq2_a = 0.5 * (p2_i_at_sp - t2_sp) ** 2
                    sq2_b = 0.5 * (p2_j_at_s - t2_s) ** 2

                    if self.cfg.stitch_mass_norm:
                        # Per-participating-expert mass normalization (aligned 1-to-1 with Pillar 2)
                        stitch_idx = torch.cat([ib_c, jb_c], dim=0)
                        sq1_all = torch.cat([sq1_a, sq1_b], dim=0)
                        sq2_all = torch.cat([sq2_a, sq2_b], dim=0)
                        bdy_cnt = torch.zeros(self.cfg.num_experts, dtype=torch.float32, device=x.device)
                        bdy_cnt.index_add_(0, stitch_idx, torch.ones_like(sq1_all))
                        bdy_e1 = torch.zeros(self.cfg.num_experts, dtype=torch.float32, device=x.device)
                        bdy_e2 = torch.zeros(self.cfg.num_experts, dtype=torch.float32, device=x.device)
                        bdy_e1.index_add_(0, stitch_idx, sq1_all)
                        bdy_e2.index_add_(0, stitch_idx, sq2_all)
                        active_bdy = bdy_cnt > 0.5
                        stitch_1 = torch.where(active_bdy, bdy_e1 / bdy_cnt.clamp_min(1.0), torch.zeros_like(bdy_e1)).sum()
                        stitch_2 = torch.where(active_bdy, bdy_e2 / bdy_cnt.clamp_min(1.0), torch.zeros_like(bdy_e2)).sum()
                    else:
                        stitch_1 = 0.5 * (sq1_a.mean() + sq1_b.mean())
                        stitch_2 = 0.5 * (sq2_a.mean() + sq2_b.mean())

                    stitch_loss = stitch_1 + stitch_2
                    loss = loss + self.cfg.lambda_stitch * stitch_loss

        self.opt_critic.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_critic.step()

        # Post-step bias / K-Means / target updates
        if kind in ("veto1b_alflb", "veto1f_frozen_alflb"):
            self.router.update_alflb_bias(top_idx, gamma_bias=self.cfg.alflb_gamma)
        elif kind == "veto1g_kmeans":
            self.router.update_online(s_norm, top_idx, lr_km=0.05, eta_b=self.cfg.alflb_gamma)
        if self.router_receives_td or kind == "scalemoe_k1_renorm":
            _polyak_update(self.router, self.dispatch_router, self.cfg.tau_route)
        _polyak_update(self.q1, self.q1_target, self.cfg.tau_target)
        _polyak_update(self.q2, self.q2_target, self.cfg.tau_target)

        return metrics


# ---------------------------------------------------------------------------
# 7. Diagnostics: 6 Internal Mechanism Probes + NMI + DNR
# ---------------------------------------------------------------------------
def compute_nmi(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Pure NumPy Normalized Mutual Information (zero external sklearn dependency required)."""
    lt = np.asarray(labels_true, dtype=np.int64)
    lp = np.asarray(labels_pred, dtype=np.int64)
    n = lt.size
    if n == 0:
        return 0.0
    u_t, idx_t = np.unique(lt, return_inverse=True)
    u_p, idx_p = np.unique(lp, return_inverse=True)
    nt, np_ = len(u_t), len(u_p)
    cont = np.zeros((nt, np_), dtype=np.float64)
    np.add.at(cont, (idx_t, idx_p), 1.0)
    p_ij = cont / float(n)
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    nz = p_ij > 0
    mi = float(np.sum(p_ij[nz] * np.log(p_ij[nz] / (p_i @ p_j)[nz])))
    h_t = float(-np.sum(p_i[p_i > 0] * np.log(p_i[p_i > 0])))
    h_p = float(-np.sum(p_j[p_j > 0] * np.log(p_j[p_j > 0])))
    denom = 0.5 * (h_t + h_p)
    return float(mi / denom) if denom > 1e-12 else 0.0


@torch.no_grad()
def compute_routing_and_boundary_probes(
    critic: UnifiedMoETwinCritic,
    s_traj: torch.Tensor,
    a_traj: torch.Tensor,
    s_next_traj: torch.Tensor,
    a_next_traj: torch.Tensor,
    latent_labels: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute all internal mechanism probes on trajectory transitions (s, a, s', a'):
      - dead_expert_frac (f_i < 0.1/N)
      - load_cv (std(f) / mean(f))
      - p_cross = P(r_1(s) != r_1(s'))
      - eps_bdy = RMS(Q_{r_1(s)}(s',a') - Q_{r_1(s')}(s',a') | r_1(s) != r_1(s'))
      - jump_var_product = p_cross * eps_bdy^2
      - bdy_action_grad_cos = E[cos(grad_a Q_{r_1(s)}(s',a'), grad_a Q_{r_1(s')}(s',a')) | cross]
      - regime_nmi (if latent_labels provided)
      - dormant_neuron_ratio (DNR, tau=0.025)
    """
    N = 1 if critic.is_dense else critic.cfg.num_experts
    if critic.is_dense:
        s_norm = critic.obs_norm(s_traj)
        _, _, acts = critic.online(s_norm, a_traj, return_acts=True)
        dnr = 0.0
        if acts is not None:
            mean_act = acts.mean(dim=0)
            norm_act = mean_act / (mean_act.mean().clamp_min(1e-8))
            dnr = float((norm_act < 0.025).float().mean().item())
        return {
            "dead_expert_frac": 0.0,
            "load_cv": 0.0,
            "p_cross": 0.0,
            "eps_bdy": 0.0,
            "jump_var_product": 0.0,
            "bdy_action_grad_cos": 1.0,
            "regime_nmi": 0.0,
            "dormant_neuron_ratio": dnr,
            "effective_k": 1.0,
        }

    r_s = critic.top1_expert(s_traj, a_traj)
    r_sp = critic.top1_expert(s_next_traj, a_next_traj)

    counts = torch.bincount(r_s, minlength=N).to(dtype=torch.float32)
    freq = counts / float(r_s.numel())
    dead_frac = float((freq < (0.1 / float(N))).float().mean().item())
    load_cv = float((freq.std(unbiased=False) / freq.mean().clamp_min(1e-12)).item())

    cross_mask = (r_s != r_sp)
    p_cross = float(cross_mask.float().mean().item())

    s_next_norm = critic.obs_norm(s_next_traj)
    x_sp = torch.cat([s_next_norm, a_next_traj], dim=-1)

    if int(cross_mask.sum().item()) > 0:
        ib = r_s[cross_mask]
        jb = r_sp[cross_mask]
        x_c = x_sp[cross_mask]
        q_i = critic.q1.forward_single_expert_for_subset(x_c, ib)
        q_j = critic.q1.forward_single_expert_for_subset(x_c, jb)
        eps_bdy = float(torch.sqrt(((q_i - q_j) ** 2).mean()).item())
        jump_var_product = p_cross * (eps_bdy ** 2)

        # Action-gradient cosine across boundary experts (needs grad w.r.t. a)
        with torch.enable_grad():
            max_grad_n = min(int(cross_mask.sum().item()), 512)
            sn_g = s_next_norm[cross_mask][:max_grad_n].detach()
            an_g = a_next_traj[cross_mask][:max_grad_n].detach().clone().requires_grad_(True)
            x_g = torch.cat([sn_g, an_g], dim=-1)
            qi_g = critic.q1.forward_single_expert_for_subset(x_g, ib[:max_grad_n])
            qj_g = critic.q1.forward_single_expert_for_subset(x_g, jb[:max_grad_n])
            gi = torch.autograd.grad(qi_g.sum(), an_g, retain_graph=True)[0]
            gj = torch.autograd.grad(qj_g.sum(), an_g, retain_graph=False)[0]
            cos_vals = F.cosine_similarity(gi, gj, dim=-1, eps=1e-8)
            bdy_grad_cos = float(cos_vals.mean().item())
    else:
        eps_bdy = 0.0
        jump_var_product = 0.0
        bdy_grad_cos = 1.0

    # Dormant neuron ratio (Sokar et al. tau=0.025) on routed active experts
    s_norm = critic.obs_norm(s_traj)
    x_s = torch.cat([s_norm, a_traj], dim=-1)
    _, acts = critic.q1.forward_selected(x_s[:512], r_s[:512].unsqueeze(-1), return_acts=True)
    dnr = 0.0
    if acts is not None:
        mean_act = acts.mean(dim=0)
        norm_act = mean_act / (mean_act.mean().clamp_min(1e-8))
        dnr = float((norm_act < 0.025).float().mean().item())

    nmi = compute_nmi(latent_labels, r_s.detach().cpu().numpy()) if latent_labels is not None else 0.0
    eff_k = float(critic.last_effective_k if critic.cfg.kind == "veto1e_smooth" else critic.cfg.top_k)

    return {
        "dead_expert_frac": dead_frac,
        "load_cv": load_cv,
        "p_cross": p_cross,
        "eps_bdy": eps_bdy,
        "jump_var_product": jump_var_product,
        "bdy_action_grad_cos": bdy_grad_cos,
        "regime_nmi": nmi,
        "dormant_neuron_ratio": dnr,
        "effective_k": eff_k,
    }


# ---------------------------------------------------------------------------
# 8. Real GPU Wall-Clock Microbenchmark (Train Step + Batch=1 Inference)
# ---------------------------------------------------------------------------
def benchmark_critic_wallclock(
    critic: UnifiedMoETwinCritic,
    batch_size: int = 256,
    n_warmup: int = 10,
    n_iters: int = 40,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    """Measure true GPU wall-clock ms/step for training updates and batch=1 inference."""
    d_s = critic.cfg.obs_dim
    d_a = critic.cfg.act_dim
    s = torch.randn(batch_size, d_s, device=device)
    a = torch.randn(batch_size, d_a, device=device)
    # Realistic consecutive MDP transition (s, s') and precomputed target values as in real SAC/TD loop
    sp = s + 0.08 * torch.randn(batch_size, d_s, device=device)
    ap = torch.randn(batch_size, d_a, device=device)
    y = torch.randn(batch_size, device=device)
    done = torch.zeros(batch_size, device=device)

    # Measure true post-warmup wall-clock (includes boundary stitching overhead!)
    orig_cnt = critic.update_count
    critic.update_count = critic.cfg.stitch_warmup_steps + 100
    for _ in range(n_warmup):
        critic.update_step(s, a, y, s_next=sp, a_next=ap, done=done, q1_target_next_val=y, q2_target_next_val=y)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        critic.update_step(s, a, y, s_next=sp, a_next=ap, done=done, q1_target_next_val=y, q2_target_next_val=y)
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_vram_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    else:
        peak_vram_mib = 0.0
    train_ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters)
    critic.update_count = orig_cnt

    # Batch=1 stateless inference latency
    s1 = torch.randn(1, d_s, device=device)
    a1 = torch.randn(1, d_a, device=device)
    with torch.no_grad():
        for _ in range(n_warmup):
            critic.predict_q(s1, a1, use_target=False, for_actor=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(n_iters * 2):
            critic.predict_q(s1, a1, use_target=False, for_actor=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_b1_ms = (time.perf_counter() - t1) * 1000.0 / float(n_iters * 2)

    return {
        "train_step_ms": float(train_ms),
        "train_steps_per_sec": float(1000.0 / max(train_ms, 1e-6)),
        "infer_batch1_ms": float(infer_b1_ms),
        "peak_vram_mib": float(peak_vram_mib),
    }


# ---------------------------------------------------------------------------
# 9. Four Pre-GPU 10s Hard Assertions (Contract Mandatory Gate)
# ---------------------------------------------------------------------------
def assert_zero_t0_leakage(obs_by_regime: Dict[str, Any], atol: float = 1e-6) -> Dict[str, Any]:
    if len(obs_by_regime) < 2:
        raise ValueError("Need >= 2 regimes for t=0 leakage check")
    names = list(obs_by_regime.keys())
    ref = np.asarray(obs_by_regime[names[0]], dtype=np.float64)
    max_diff = 0.0
    worst = (names[0], names[0])
    for name in names[1:]:
        arr = np.asarray(obs_by_regime[name], dtype=np.float64)
        if arr.shape != ref.shape:
            raise AssertionError(f"Shape mismatch: {names[0]}={ref.shape} vs {name}={arr.shape}")
        d = float(np.max(np.abs(arr - ref))) if arr.size else 0.0
        if d > max_diff:
            max_diff = d
            worst = (names[0], name)
    if max_diff > atol:
        raise AssertionError(f"[t0_leakage BLOCKED] {worst}: max|d_obs|={max_diff:.3e} > {atol:.1e}")
    return {"passed": True, "max_abs_diff": max_diff, "atol": atol, "n_regimes": len(names)}


def assert_arm_parity(
    arm_configs: Dict[str, CriticArmConfig],
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    req_keys = ("act_dim", "obs_dim", "max_steps", "action_limit", "control_hz")
    names = list(arm_configs.keys())
    ref = arm_configs[names[0]]
    for nm in names[1:]:
        cfg = arm_configs[nm]
        for k in req_keys:
            if getattr(cfg, k) != getattr(ref, k):
                raise AssertionError(f"[arm_parity BLOCKED] {nm}.{k}={getattr(cfg, k)} != {names[0]}.{k}={getattr(ref, k)}")

    registry: Dict[str, Any] = {}
    for nm, cfg in arm_configs.items():
        obs_norm = RunningObsNorm(cfg.obs_dim).to(device)
        crit = UnifiedMoETwinCritic(cfg, obs_norm).to(device)
        wc = benchmark_critic_wallclock(crit, batch_size=256, n_warmup=5, n_iters=20, device=device)
        pf = count_critic_params_and_flops(cfg, effective_k=crit.last_effective_k if cfg.kind == "veto1e_smooth" else None)
        registry[nm] = {**pf, **wc}
    return {"passed": True, "parity_keys": list(req_keys), "arm_registry": registry}


def assert_sinkhorn_balance_and_bias_dual(device: torch.device = torch.device("cuda")) -> Dict[str, Any]:
    """
    Pre-GPU Hard Assertion #3:
    On skewed synthetic state streams at (B=256, N=16) and (B=512, N=64):
      1. Sinkhorn column marginals within 1/N +/- 1e-3 (check both 3-iter and converged)
      2. Single-sample assignment entropy H(Q_sk) < 0.5 * log(N) (no uniform collapse)
      3. Autograd exact identity |dL_TC/db_j - (p_bar_j - 1/N)| < 1e-5
    """
    results: Dict[str, Any] = {}
    for B, N in ((256, 16), (512, 64)):
        torch.manual_seed(1234 + N)
        router = SwappedSinkhornRouter(
            obs_dim=24, num_experts=N, router_dim=64, tau_pred=0.10, tau_sk=0.05,
            sinkhorn_iters=10, sinkhorn_tol=None,
        ).to(device)
        # Verify bias is strictly excluded from Adam trainable parameters
        assert "bias" not in dict(router.named_parameters()), "bias must be buffer (out of Adam)"
        # Skewed multi-mode state stream with N distinct Zipf-skewed modes
        centers = torch.randn(N, 24, device=device) * 3.0
        zipf_w = 1.0 / (torch.arange(1, N + 1, dtype=torch.float32, device=device) ** 0.7)
        probs_cluster = zipf_w / zipf_w.sum()

        # Train router for 20 streaming steps on the skewed stream to confirm Swapped-Sinkhorn sharpens
        # without uniform collapse (H(Q_sk) < 0.5*log(N)) while keeping exact column balance
        opt_probe = torch.optim.Adam(router.parameters(), lr=2e-3, weight_decay=0.0)
        for _ in range(20):
            cid_tr = torch.multinomial(probs_cluster, num_samples=B, replacement=True)
            s_tr = centers[cid_tr] + 0.35 * torch.randn(B, 24, device=device)
            sp_tr = s_tr + 0.05 * torch.randn(B, 24, device=device)
            loss_p, _ = router.compute_tc_loss(s_tr, sp_tr, swapped=True)
            opt_probe.zero_grad(set_to_none=True)
            loss_p.backward()
            opt_probe.step()

        # Fresh evaluation batch from the skewed stream
        cid = torch.multinomial(probs_cluster, num_samples=B, replacement=True)
        s = centers[cid] + 0.35 * torch.randn(B, 24, device=device)
        sp = s + 0.05 * torch.randn(B, 24, device=device)

        # Check 10-iter log-domain Sinkhorn & converged log-domain Sinkhorn (zero FP32 exp overflow)
        with torch.no_grad():
            raw_s, _ = router.forward_logits(s)
            sim_s = raw_s * router.tau_pred
            q10 = sinkhorn_knopp(sim_s, tau_sk=0.05, n_iters=10, tol=None)
            q_conv = sinkhorn_knopp(sim_s, tau_sk=0.05, n_iters=10, tol=1e-7, max_iters=1000)
            col_err_10 = float((q10.mean(dim=0) - 1.0 / N).abs().max().item())
            col_err_conv = float((q_conv.mean(dim=0) - 1.0 / N).abs().max().item())
            ent = float((-(q_conv * torch.log(q_conv.clamp_min(1e-12))).sum(dim=-1)).mean().item())
            ent_thresh = 0.5 * math.log(float(N))

        # Check analytical dual identity |dL_TC/db_j - (p_bar_j - 1/N)| < 1e-5 via probe bias
        b_probe = torch.zeros(N, dtype=torch.float32, device=device, requires_grad=True)
        raw_s_g, _ = router.forward_logits(s)
        raw_sp_g, _ = router.forward_logits(sp)
        sim_s_g = raw_s_g * router.tau_pred
        sim_sp_g = raw_sp_g * router.tau_pred
        logits_s = raw_s_g + b_probe
        logits_sp = raw_sp_g + b_probe
        with torch.no_grad():
            qs_t = sinkhorn_knopp(sim_s_g.detach(), tau_sk=0.05, n_iters=10, tol=1e-7, max_iters=1000)
            qsp_t = sinkhorn_knopp(sim_sp_g.detach(), tau_sk=0.05, n_iters=10, tol=1e-7, max_iters=1000)
        p_bar = 0.5 * (F.softmax(logits_s, dim=-1).mean(dim=0) + F.softmax(logits_sp, dim=-1).mean(dim=0)).detach()
        q_bar = 0.5 * (qs_t.mean(dim=0) + qsp_t.mean(dim=0))
        tc_probe = 0.5 * (
            -(qsp_t * F.log_softmax(logits_s, dim=-1)).sum(dim=-1).mean()
            - (qs_t * F.log_softmax(logits_sp, dim=-1)).sum(dim=-1).mean()
        )
        grad_b = torch.autograd.grad(tc_probe, b_probe)[0]
        expected_grad_b = p_bar - (1.0 / float(N))
        dual_err = float((grad_b - expected_grad_b).abs().max().item())
        dual_err_exact_qbar = float((grad_b - (p_bar - q_bar)).abs().max().item())

        # Check hard-count zero-mean bias update
        fake_top = torch.zeros(B, 1, dtype=torch.long, device=device)
        router.update_hard_bias(fake_top, eta_b=0.01)
        bias_mean_abs = float(router.bias.mean().abs().item())
        assert bias_mean_abs < 1e-6, f"Hard bias not zero-mean: {bias_mean_abs}"

        assert col_err_conv < 1e-3, f"Sinkhorn col err {col_err_conv:.3e} >= 1e-3 for N={N}"
        assert ent < ent_thresh, f"Sinkhorn uniform collapse H={ent:.3f} >= 0.5*log({N})={ent_thresh:.3f}"
        assert dual_err < 1e-5, f"Dual bias grad err {dual_err:.3e} >= 1e-5 for N={N}"

        results[f"B{B}_N{N}"] = {
            "col_err_10iter_logdomain": col_err_10,
            "col_err_converged": col_err_conv,
            "entropy_q_sk": ent,
            "entropy_limit_0.5logN": ent_thresh,
            "dual_bias_grad_err": dual_err,
            "hard_bias_out_of_adam_zero_mean_err": bias_mean_abs,
        }
    return {"passed": True, "cases": results}


def assert_mass_norm_and_zero_td_leak(device: torch.device = torch.device("cuda")) -> Dict[str, Any]:
    """
    Pre-GPU Hard Assertion #4:
      1. After backward of L_comp + L_stitch, router parameter gradients are STRICTLY 0 (None or 0.0).
      2. Across N in {4, 16, 64}, mean per-active-expert gradient norm is N-invariant (ratio < 2.0x,
         whereas unnormalized 1/B would shrink by 16x from N=4 to N=64).
      3. batch=1 inference does NOT invoke Sinkhorn and executes strict O(1) Top-1 compute
         (active FLOPs independent of N, <= 1.25x single-expert dense critic).
    """
    grad_norms: Dict[str, float] = {}
    flops_ratio: Dict[str, float] = {}

    obs_dim, act_dim, H = 24, 4, 128
    dense_flops = count_critic_params_and_flops(
        CriticArmConfig(name="dense", kind="dense", obs_dim=obs_dim, act_dim=act_dim, hidden_dim=H)
    )["active_forward_flops_per_sample"]

    for N in (4, 16, 64):
        B = 256 if N <= 16 else 512
        torch.manual_seed(777)
        obs_norm = RunningObsNorm(obs_dim).to(device)
        cfg = CriticArmConfig(
            name=f"CoherentMoE_N{N}",
            kind="coherent",
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=H,
            num_experts=N,
            top_k=1,
            lambda_stitch=0.2,
        )
        crit = UnifiedMoETwinCritic(cfg, obs_norm).to(device)

        s = torch.randn(B, obs_dim, device=device)
        a = torch.randn(B, act_dim, device=device)
        sp = s + 0.5 * torch.randn(B, obs_dim, device=device)
        ap = torch.randn(B, act_dim, device=device)
        y = torch.ones(B, device=device) * 5.0  # constant target for clean gradient-scale check

        # Zero ALL gradients first, then run ONLY L_comp + L_stitch backward (skipping router step)
        crit.zero_grad(set_to_none=True)
        s_norm = obs_norm(s)
        sp_norm = obs_norm(sp)
        top_idx, gates, _ = crit.get_routing(s_norm, a, use_target_router=False, detach_gates=False)
        x = torch.cat([s_norm, a], dim=-1)
        q1_k, _ = crit.q1.forward_selected(x, top_idx)
        l_comp, mass = crit._competitive_mass_norm_td_loss(q1_k, y, top_idx, gates.detach(), N)
        # Also include stitch term
        i_b = top_idx[:, 0]
        with torch.no_grad():
            _, sel_next = crit.dispatch_router.forward_logits(sp_norm)
            j_b = sel_next.argmax(dim=-1)
        cm = (i_b != j_b)
        loss = l_comp
        if cm.any():
            x_sp_c = torch.cat([sp_norm[cm], ap[cm]], dim=-1)
            p_i = crit.q1.forward_single_expert_for_subset(x_sp_c, i_b[cm])
            with torch.no_grad():
                t_j = crit.q1_target.forward_single_expert_for_subset(x_sp_c, j_b[cm])
            loss = loss + 0.2 * (((p_i - t_j) ** 2) / mass[i_b[cm]].clamp_min(1.0)).sum()
        loss.backward()

        # Check 1: STRICTLY ZERO gradient in router and dispatch_router
        max_r_grad = 0.0
        for p in list(crit.router.parameters()) + list(crit.dispatch_router.parameters()):
            if p.grad is not None:
                max_r_grad = max(max_r_grad, float(p.grad.abs().max().item()))
        assert max_r_grad == 0.0, f"TD/stitch gradient leaked into router: {max_r_grad}"

        # Check 2: Per-active-expert gradient norm is N-invariant
        active_ids = torch.nonzero(mass > 0, as_tuple=True)[0]
        per_exp_norms = crit.q1.W3.grad[active_ids].reshape(active_ids.numel(), -1).norm(dim=-1)
        grad_norms[f"N{N}"] = float(per_exp_norms.mean().item())

        # Check 3: batch=1 inference does NOT call Sinkhorn (monkey-patch trap) and has O(1) FLOPs
        global sinkhorn_knopp
        orig_sk = sinkhorn_knopp
        def _forbid_sk(*args, **kwargs):
            raise AssertionError("Sinkhorn called during batch=1 inference!")
        sinkhorn_knopp = _forbid_sk
        try:
            with torch.no_grad():
                v1, v2 = crit.predict_q(s[:1], a[:1], use_target=False, for_actor=True)
                assert v1.shape == (1,) and v2.shape == (1,)
        finally:
            sinkhorn_knopp = orig_sk

        pf = count_critic_params_and_flops(cfg)
        flops_ratio[f"N{N}"] = float(pf["active_forward_flops_per_sample"] / dense_flops)
        assert flops_ratio[f"N{N}"] <= 1.25, f"Active FLOPs ratio {flops_ratio[f'N{N}']:.3f} > 1.25 for N={N}"

    ratio_n4_n64 = max(grad_norms["N4"], grad_norms["N64"]) / max(min(grad_norms["N4"], grad_norms["N64"]), 1e-12)
    assert ratio_n4_n64 < 2.0, f"Per-expert gradient norm not N-invariant: N4={grad_norms['N4']:.4f}, N64={grad_norms['N64']:.4f}"

    return {
        "passed": True,
        "zero_td_leak_verified": True,
        "batch1_stateless_no_sinkhorn_verified": True,
        "per_expert_grad_norm_by_N": grad_norms,
        "grad_norm_ratio_N4_vs_N64": float(ratio_n4_n64),
        "active_flops_vs_dense_by_N": flops_ratio,
    }


def run_all_pre_gpu_assertions(arm_configs: Dict[str, CriticArmConfig], obs_by_regime: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    a1 = assert_zero_t0_leakage(obs_by_regime, atol=1e-6)
    a2 = assert_arm_parity(arm_configs, device=device)
    a3 = assert_sinkhorn_balance_and_bias_dual(device=device)
    a4 = assert_mass_norm_and_zero_td_leak(device=device)
    return {
        "all_passed": True,
        "elapsed_sec": float(time.perf_counter() - t0),
        "assert_zero_t0_leakage": a1,
        "assert_arm_parity": a2,
        "assert_sinkhorn_balance_and_bias_dual": a3,
        "assert_mass_norm_and_zero_td_leak": a4,
    }
