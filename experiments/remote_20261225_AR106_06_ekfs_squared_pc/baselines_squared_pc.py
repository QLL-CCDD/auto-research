"""Confound-free Veto-1 Steelman Optimizers & Baselines for AR106-06.

All Euclidean squared-PC baselines share the EXACT same SquaredTreePC architecture,
parameter count, strict FP32 (allow_tf32=False), and identical Frobenius unit-sphere
retraction + tangent projection (eliminating any sphere-retraction confound).

Implements:
- SphereAdamW (Veto-1a): AdamW + warmup/cosine + tangent proj + sphere retraction
- SphereEmpSOAP (Veto-1c-1): Vyas et al. (ICLR 2025, 2409.11321) empirical Shampoo eigenbasis Adam + sphere retraction
- SphereEmpKFAC (Veto-1c-2): Martens & Grosse (ICML 2015, 1503.05671) empirical activation/grad covariance K-FAC + sphere retraction
- SphereMuon (Veto-1d): Newton-Schulz orthogonalized momentum + tangent proj + sphere retraction
- UnitaryLandingAdam (Veto-1e): Loconte et al. (ICLR 2026, 2512.17090) verbatim LandingStiefelAdam from APRIL-tools/squared-unitary-pcs
- Chow-Liu / HCLT variable ordering utility (for real UCI & Binarized MNIST datasets)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ekfs_pc_core import SquaredTreePC, _safe_eigh, align_eigenvector_signs


def compute_hclt_var_order(X_train: np.ndarray) -> List[int]:
    """Compute a Chow-Liu maximum spanning tree over binary variables using pairwise mutual information,
    then return a DFS/Euler-tour leaf ordering that places strongly correlated variables into adjacent
    sibling leaves of the binary tree (standard HCLT / vtree heuristic).
    """
    N, D = X_train.shape
    X = X_train.astype(np.float64)
    # Pairwise joint counts with Laplace smoothing
    p1 = (X.sum(axis=0) + 0.5) / (N + 1.0)  # (D,)
    p0 = 1.0 - p1
    p11 = (X.T @ X + 0.25) / (N + 1.0)  # (D, D)
    p10 = p1[:, None] - p11
    p01 = p1[None, :] - p11
    p00 = 1.0 - p11 - p10 - p01

    eps = 1e-12
    mi = (
        p11 * np.log(np.clip(p11, eps, None) / np.clip(p1[:, None] * p1[None, :], eps, None))
        + p10 * np.log(np.clip(p10, eps, None) / np.clip(p1[:, None] * p0[None, :], eps, None))
        + p01 * np.log(np.clip(p01, eps, None) / np.clip(p0[:, None] * p1[None, :], eps, None))
        + p00 * np.log(np.clip(p00, eps, None) / np.clip(p0[:, None] * p0[None, :], eps, None))
    )
    np.fill_diagonal(mi, -1.0)

    # Prim's algorithm for maximum spanning tree
    visited = [False] * D
    adj: List[List[int]] = [[] for _ in range(D)]
    visited[0] = True
    best_w = mi[0].copy()
    best_u = np.zeros(D, dtype=np.int64)
    for _ in range(D - 1):
        best_w_masked = np.where(visited, -1e9, best_w)
        v = int(np.argmax(best_w_masked))
        u = int(best_u[v])
        visited[v] = True
        adj[u].append(v)
        adj[v].append(u)
        upd = (~np.array(visited)) & (mi[v] > best_w)
        best_w[upd] = mi[v, upd]
        best_u[upd] = v

    # DFS preorder from highest-degree root
    root = int(np.argmax([len(nbrs) for nbrs in adj]))
    order: List[int] = []
    seen = [False] * D
    stack = [root]
    while stack:
        node = stack.pop()
        if seen[node]:
            continue
        seen[node] = True
        order.append(node)
        for nb in reversed(adj[node]):
            if not seen[nb]:
                stack.append(nb)
    assert len(order) == D
    return order


class SphereAdamWCosine:
    """Veto-1a: Sphere-Retracted AdamW with 10% linear warmup + cosine LR schedule + grad clipping."""

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.03,
        total_steps: int = 1000,
        warmup_frac: float = 0.10,
        grad_clip_norm: float = 1.0,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.model = model
        self.base_lr = lr
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(1, int(self.total_steps * warmup_frac))
        self.grad_clip_norm = grad_clip_norm
        self.step_count = 0
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    def _current_lr(self) -> float:
        s = self.step_count
        if s < self.warmup_steps:
            return self.base_lr * float(s + 1) / float(self.warmup_steps)
        progress = min(1.0, float(s - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps)))
        return self.base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    @torch.no_grad()
    def step(self) -> None:
        lr = self._current_lr()
        for pg in self.opt.param_groups:
            pg["lr"] = lr
        for p in self.model.all_weight_params():
            if p.grad is not None:
                w = p.data
                dot = (p.grad * w).flatten(1).sum(dim=1).view([-1] + [1] * (w.ndim - 1))
                p.grad.sub_(dot * w)
        if self.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.opt.step()
        self.model.project_sphere_()
        self.step_count += 1


class SphereEmpSOAPOptimizer:
    """Veto-1c-1: Empirical SOAP (Vyas et al., ICLR 2025, 2409.11321, Algorithm 1) + Sphere Retraction.

    Maintains Shampoo empirical gradient Kronecker statistics L = EMA(G G^T), R = EMA(G^T G),
    refreshes eigenbases every t_eig steps (with sign alignment), accumulates first-moment m1
    strictly in ORIGINAL coordinates (per Vyas et al. Alg. 1, avoiding stale-frame momentum
    mixing across eigenbasis rotations), rotates m1 into the current eigenbasis at step time,
    accumulates second-moment v2 in the rotated eigenbasis, and applies identical grad clipping,
    tangent projection, and Frobenius unit-sphere retraction.
    """

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        t_eig: int = 5,
        grad_clip_norm: float = 1.0,
    ) -> None:
        self.model = model
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.shampoo_beta = shampoo_beta
        self.eps = eps
        self.t_eig = t_eig
        self.grad_clip_norm = grad_clip_norm
        self.step_count = 0

        params = model.all_weight_params()
        self.L_ema: List[Optional[torch.Tensor]] = [None] * len(params)
        self.R_ema: List[Optional[torch.Tensor]] = [None] * len(params)
        self.Q_L: List[Optional[torch.Tensor]] = [None] * len(params)
        self.Q_R: List[Optional[torch.Tensor]] = [None] * len(params)
        self.m1: List[Optional[torch.Tensor]] = [None] * len(params)
        self.v2: List[Optional[torch.Tensor]] = [None] * len(params)

    @torch.no_grad()
    def _refresh_bases(self) -> None:
        # Stack all K x K matrices across levels for fast batched GPU eigh (fair parity with Exact-EKFS!)
        L = self.model.L
        kk_mats = []
        kk_meta = []
        for l in range(L):
            kk_mats.append(self.L_ema[l])
            kk_meta.append(("L", l, self.L_ema[l].shape[0]))  # type: ignore
        for l in range(1, L + 1):
            kk_mats.append(self.R_ema[l])
            kk_meta.append(("R", l, self.R_ema[l].shape[0]))  # type: ignore

        stacked = torch.cat(kk_mats, dim=0)  # type: ignore
        _, Qs_all = _safe_eigh(stacked)

        offset = 0
        for kind, l, cnt in kk_meta:
            Q_s = Qs_all[offset : offset + cnt]
            offset += cnt
            if kind == "L":
                self.Q_L[l] = align_eigenvector_signs(Q_s, self.Q_L[l])
            else:
                self.Q_R[l] = align_eigenvector_signs(Q_s, self.Q_R[l])

        # Small leaf R_ema[0] (D, V, V) and root L_ema[L] (1, M, M)
        _, Q_r0 = _safe_eigh(self.R_ema[0])  # type: ignore
        self.Q_R[0] = align_eigenvector_signs(Q_r0, self.Q_R[0])
        _, Q_lL = _safe_eigh(self.L_ema[L])  # type: ignore
        self.Q_L[L] = align_eigenvector_signs(Q_lL, self.Q_L[L])

    @torch.no_grad()
    def step(self) -> None:
        params = self.model.all_weight_params()
        # Tangent-project gradients first for manifold consistency, then clip identically to Sphere-AdamW
        for p in params:
            if p.grad is not None:
                w = p.data
                dot = (p.grad * w).flatten(1).sum(dim=1).view(-1, 1, 1)
                p.grad.sub_(dot * w)
        if self.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(params, self.grad_clip_norm)

        # Update empirical L = EMA(G G^T) and R = EMA(G^T G)
        for l, p in enumerate(params):
            g = p.grad
            if g is None:
                continue
            ggT = torch.bmm(g, g.transpose(1, 2))
            gTg = torch.bmm(g.transpose(1, 2), g)
            if self.L_ema[l] is None:
                self.L_ema[l] = ggT.clone()
                self.R_ema[l] = gTg.clone()
            else:
                self.L_ema[l].mul_(self.shampoo_beta).add_(ggT, alpha=1.0 - self.shampoo_beta)  # type: ignore
                self.R_ema[l].mul_(self.shampoo_beta).add_(gTg, alpha=1.0 - self.shampoo_beta)  # type: ignore

        if self.step_count % self.t_eig == 0 or self.Q_L[0] is None:
            self._refresh_bases()

        self.step_count += 1
        bc1 = 1.0 - self.beta1 ** self.step_count
        bc2 = 1.0 - self.beta2 ** self.step_count

        for l, p in enumerate(params):
            g = p.grad
            if g is None:
                continue
            Q_L, Q_R = self.Q_L[l], self.Q_R[l]
            # Vyas et al. ICLR 2025 Algorithm 1:
            # (1) Accumulate first moment m1 strictly in ORIGINAL coordinates
            if self.m1[l] is None:
                self.m1[l] = torch.zeros_like(g)
                self.v2[l] = torch.zeros_like(g)
            self.m1[l].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)  # type: ignore
            # (2) Rotate current grad and m1 into current Shampoo eigenbasis
            G_rot = torch.bmm(Q_L.transpose(1, 2), torch.bmm(g, Q_R))  # type: ignore
            M_rot = torch.bmm(Q_L.transpose(1, 2), torch.bmm(self.m1[l], Q_R))  # type: ignore
            # (3) Accumulate second moment v2 in rotated eigenbasis
            self.v2[l].mul_(self.beta2).addcmul_(G_rot, G_rot, value=1.0 - self.beta2)  # type: ignore

            step_rot = (M_rot / bc1) / ((self.v2[l] / bc2).sqrt() + self.eps)  # type: ignore
            d_l = torch.bmm(Q_L, torch.bmm(step_rot, Q_R.transpose(1, 2)))  # type: ignore
            w = p.data
            dot = (d_l * w).flatten(1).sum(dim=1).view(-1, 1, 1)
            d_l = d_l - dot * w
            p.data.add_(d_l, alpha=-self.lr)
            norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(norms.view(-1, 1, 1))


def _newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched 5-step Newton-Schulz orthogonalization (strict FP32) for Muon."""
    assert G.ndim == 3
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G
    transposed = False
    if X.shape[-2] > X.shape[-1]:
        X = X.transpose(-1, -2)
        transposed = True
    norm = X.flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1)
    X = X / norm
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-1, -2)
    return X


class SphereMuonOptimizer:
    """Veto-1d: Orthogonalized Momentum (Muon) + Identical Frobenius Sphere Retraction."""

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.05,
        momentum: float = 0.9,
        ns_steps: int = 5,
    ) -> None:
        self.model = model
        self.lr = lr
        self.momentum = momentum
        self.ns_steps = ns_steps
        self.buf: List[Optional[torch.Tensor]] = [None] * len(model.all_weight_params())

    @torch.no_grad()
    def step(self) -> None:
        for l, p in enumerate(self.model.all_weight_params()):
            g = p.grad
            if g is None:
                continue
            w = p.data
            dot = (g * w).flatten(1).sum(dim=1).view(-1, 1, 1)
            g = g - dot * w
            if self.buf[l] is None:
                self.buf[l] = g.clone()
            else:
                self.buf[l].mul_(self.momentum).add_(g)  # type: ignore
            # Nesterov lookahead
            m = g + self.momentum * self.buf[l]  # type: ignore
            # Scale by sqrt(max(r, c) / min(r, c)) or match unit Frobenius norm per node
            orth = _newton_schulz5(m, steps=self.ns_steps)
            # Tangent project & sphere retract
            dot_o = (orth * w).flatten(1).sum(dim=1).view(-1, 1, 1)
            orth = orth - dot_o * w
            p.data.add_(orth, alpha=-self.lr)
            norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(norms.view(-1, 1, 1))


class UnitaryLandingAdamOptimizer:
    """Veto-1e: Verbatim Loconte et al. (ICLR 2026, 2512.17090) Unitary Squared PC + LandingStiefelAdam.

    - Initializes all K x K internal sum matrices on the orthogonal manifold (W W^T = I_K).
    - Optimizes internal K x K layers with exact LandingStiefelAdam (Vector RAdam + relative gradient
      + normal landing term + safe step size from APRIL-tools/squared-unitary-pcs/src/optimization/landingadam.py).
    - Optimizes non-square leaf (K x V) and root (M x K) layers with AdamW (+ sphere retraction on root).
    """

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.03,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        lambda_regul: float = 1.0,
        safe_step: float = 0.5,
    ) -> None:
        self.model = model
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.lambda_regul = lambda_regul
        self.safe_step = safe_step
        self.step_count = 0

        # Support both SquaredTreePC (model.layers) and HCLTSquaredPC (model.level_W)
        self.stiefel_layers = list(getattr(model, "layers", getattr(model, "level_W", [])))

        # Project internal K x K layers onto exact orthogonal manifold O(K) at initialization
        with torch.no_grad():
            for W in self.stiefel_layers:
                Q, _ = torch.linalg.qr(W.data)
                W.data.copy_(Q)

        self.exp_avg: List[Optional[torch.Tensor]] = [None] * len(self.stiefel_layers)
        self.exp_avg_sq: List[Optional[torch.Tensor]] = [None] * len(self.stiefel_layers)
        self.non_stiefel_opt = torch.optim.AdamW([model.leaf_W, model.root_W], lr=lr, betas=betas, eps=eps)

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        beta1, beta2 = self.betas
        rho_inf = 1.0 / (1.0 - beta2) - 1.0
        bc1 = 1.0 - beta1 ** self.step_count
        bc2 = 1.0 - beta2 ** self.step_count
        bc2_sqrt = bc2 ** 0.5
        rho_t = rho_inf - 2.0 * self.step_count * (beta2 ** self.step_count) / bc2
        step_size = 1.0 / bc1

        # Keep non-stiefel AdamW LR synchronized with external cosine scheduler
        for pg in self.non_stiefel_opt.param_groups:
            pg["lr"] = self.lr

        # Exact LandingStiefelAdam update on each internal K x K layer
        for idx, W in enumerate(self.stiefel_layers):
            if W.grad is None:
                continue
            point = W.data.transpose(-1, -2)  # (N, K, K)
            grad = W.grad.transpose(-1, -2)

            if self.exp_avg[idx] is None:
                self.exp_avg[idx] = torch.zeros_like(grad)
                self.exp_avg_sq[idx] = torch.zeros(grad.shape[0], device=grad.device, dtype=grad.dtype)

            ea = self.exp_avg[idx]
            eas = self.exp_avg_sq[idx]
            ea.lerp_(grad, 1.0 - beta1)  # type: ignore
            eas.mul_(beta2).add_(torch.norm(grad, p=2, dim=(-1, -2)).pow(2), alpha=1.0 - beta2)  # type: ignore

            if rho_t > 5.0:
                denom = (eas.sqrt() / (bc2_sqrt * step_size)).add_(self.eps / step_size)  # type: ignore
                denom.mul_(math.sqrt((rho_t - 4.0) * (rho_t - 2.0) * rho_inf / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t)))
                denom = denom.view(-1, 1, 1)
            else:
                denom = 1.0 / step_size

            adam_grad = ea / denom  # type: ignore

            # _landing_direction
            K = point.shape[-1]
            eye = torch.eye(K, device=point.device, dtype=point.dtype).unsqueeze(0)
            XtX = torch.bmm(point.transpose(-1, -2), point)
            GtX = torch.bmm(adam_grad.transpose(-1, -2), point)
            distance = XtX - eye
            rel_grad = 0.5 * (torch.bmm(adam_grad, XtX) - torch.bmm(point, GtX))
            norm_dir = self.lambda_regul * torch.bmm(point, distance)
            d = torch.norm(distance, dim=(-1, -2), keepdim=True)

            # _safe_step_size
            g_norm = torch.linalg.norm(rel_grad + norm_dir, dim=(-1, -2), keepdim=True)
            beta_s = self.lambda_regul * d * (d - 1.0)
            alpha_s = g_norm ** 2
            max_step = (-beta_s + torch.sqrt((beta_s ** 2 + alpha_s * torch.relu(self.safe_step - d)).clamp_min(0.0))) / (alpha_s + 1e-8)
            eff_lr = torch.clamp(max_step, max=min(self.lr, 1.0 / (2.0 * self.lambda_regul)))

            new_point = point - eff_lr * (rel_grad + norm_dir)
            W.data.copy_(new_point.transpose(-1, -2))

        # Step leaf and root weights
        self.non_stiefel_opt.step()
        # Keep root unit norm (leaves unconstrained or unit-norm for stability)
        for p in [self.model.leaf_W, self.model.root_W]:
            norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(norms.view(-1, 1, 1))


class SphereEmpKFACOptimizer:
    """Veto-1c-2: Empirical K-FAC (Martens & Grosse, ICML 2015, 1503.05671) + Identical Sphere Retraction.

    Captures true minibatch empirical forward activations p_l(x_i) and minibatch backpropagated
    pre-activation gradients d(-log c^2)/du_l(x_i) (exact Martens & Grosse empirical K-FAC factors),
    computes EMA covariances A_hat_l, B_hat_l, solves damped Kronecker preconditioner via batched eigh,
    and applies identical KL trust-region + tangent projection + Frobenius sphere retraction.
    """

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.25,
        damping: float = 1e-2,
        kl_clip: float = 0.05,
        ema_beta: float = 0.95,
        t_eig: int = 5,
    ) -> None:
        self.model = model
        self.lr = lr
        self.damping = damping
        self.kl_clip = kl_clip
        self.ema_beta = ema_beta
        self.t_eig = t_eig
        self.step_count = 0

        n_l = model.L + 1
        self.A_ema: List[Optional[torch.Tensor]] = [None] * n_l
        self.B_ema: List[Optional[torch.Tensor]] = [None] * n_l
        self.Q_A: List[Optional[torch.Tensor]] = [None] * n_l
        self.lam_A: List[Optional[torch.Tensor]] = [None] * n_l
        self.Q_B: List[Optional[torch.Tensor]] = [None] * n_l
        self.lam_B: List[Optional[torch.Tensor]] = [None] * n_l

    def compute_grads_and_emp_factors(
        self,
        x: torch.Tensor,
        pole_eps_rel: float = 1e-12,
    ) -> float:
        """Forward/backward pass capturing empirical K-FAC (p_l, g_{u,l}) covariances + exact grad_log_Z.
        Supports both SquaredTreePC (balanced binary tree) and HCLTSquaredPC (true Chow-Liu HCLT).
        """
        model = self.model
        model.zero_grad(set_to_none=True)
        dtype = model.leaf_W.dtype
        eps_norm = 1e-10 if dtype == torch.float32 else 1e-300
        B = x.shape[0]

        if hasattr(model, "depth_nodes"):
            # True Chow-Liu HCLT (HCLTSquaredPC)
            x_long = x.long()
            e_all = model._eval_leaves(x)  # (B, D, K)
            e_all.retain_grad()
            p_acts: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
            u_pre_list: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
            if getattr(model, "leaf_type", "categorical") == "categorical":
                p_acts[0] = torch.nn.functional.one_hot(x_long, num_classes=model.V).to(dtype)
            else:
                diff = x.unsqueeze(-1) - model.rbf_centers.unsqueeze(0)
                sig = model.rbf_sigmas.view(1, model.D, 1)
                p_acts[0] = (1.0 / (math.sqrt(2.0 * math.pi) * sig)) * torch.exp(-0.5 * (diff / sig) ** 2)
            u_pre_list[0] = e_all

            s_leaf = e_all.detach().abs().amax(dim=-1).clamp_min(eps_norm)
            e_norm = e_all / s_leaf.unsqueeze(-1)
            m_leaf = torch.log(s_leaf)
            u_child: Optional[torch.Tensor] = None
            m_child: Optional[torch.Tensor] = None

            for d in range(model.H, -1, -1):
                nodes_d: torch.Tensor = getattr(model, f"nodes_d{d}")
                p_cur = e_norm[:, nodes_d, :]
                m_cur = m_leaf[:, nodes_d]
                if d < model.H and u_child is not None and m_child is not None:
                    for slot in range(model.max_arity_per_depth[d]):
                        p_idx = getattr(model, f"p_idx_d{d}_s{slot}")
                        c_idx = getattr(model, f"c_idx_d{d}_s{slot}")
                        p_prod = p_cur[:, p_idx, :] * u_child[:, c_idx, :]
                        m_sum = m_cur[:, p_idx] + m_child[:, c_idx]
                        s_p = p_prod.detach().abs().amax(dim=-1).clamp_min(eps_norm)
                        p_prod = p_prod / s_p.unsqueeze(-1)
                        m_sum = m_sum + torch.log(s_p)
                        p_cur = p_cur.index_copy(1, p_idx, p_prod)
                        m_cur = m_cur.index_copy(1, p_idx, m_sum)
                if d > 0:
                    p_acts[d] = p_cur.detach()
                    W_d = model.level_W[d - 1]
                    u_next = torch.bmm(p_cur.transpose(0, 1), W_d.transpose(1, 2)).transpose(0, 1)
                    u_next.retain_grad()
                    u_pre_list[d] = u_next
                    s_u = u_next.detach().abs().amax(dim=-1).clamp_min(eps_norm)
                    u_child = u_next / s_u.unsqueeze(-1)
                    m_child = m_cur + torch.log(s_u)
                else:
                    p_root = p_cur[:, 0, :].unsqueeze(1)
                    m_root = m_cur[:, 0]

            p_acts[model.L] = p_root.detach()
            c_tilde = torch.matmul(p_root[:, 0, :], model.root_W[0].transpose(0, 1))
            c_tilde_3d = c_tilde.unsqueeze(1)
            c_tilde_3d.retain_grad()
            u_pre_list[model.L] = c_tilde_3d
        else:
            # Balanced binary tree (SquaredTreePC)
            x_use = x[:, model.var_order] if model.var_order is not None else x
            x_long = x_use.long()
            E_t = model.leaf_W.transpose(1, 2)
            idx = x_long.transpose(0, 1).unsqueeze(-1).expand(model.D, B, model.K)
            u_active = torch.gather(E_t, 1, idx).transpose(0, 1)
            u_active.retain_grad()
            p_acts = [torch.nn.functional.one_hot(x_long, num_classes=model.V).to(dtype)]
            u_pre_list = [u_active]

            if model.pad_leaf_vec is not None:
                u = torch.cat([u_active, model.pad_leaf_vec.unsqueeze(0).expand(B, -1, -1)], dim=1)
            else:
                u = u_active

            s = u.detach().abs().amax(dim=-1).clamp_min(eps_norm)
            u = u / s.unsqueeze(-1)
            m = torch.log(s)

            for W in model.layers:
                p = u[:, 0::2, :] * u[:, 1::2, :]
                m_p = m[:, 0::2] + m[:, 1::2]
                p_acts.append(p.detach())
                u_pre = torch.bmm(p.transpose(0, 1), W.transpose(1, 2)).transpose(0, 1)
                u_pre.retain_grad()
                u_pre_list.append(u_pre)
                s = u_pre.detach().abs().amax(dim=-1).clamp_min(eps_norm)
                u = u_pre / s.unsqueeze(-1)
                m = m_p + torch.log(s)

            p_root = (u[:, 0, :] * u[:, 1, :]).unsqueeze(1)
            m_root = m[:, 0] + m[:, 1]
            p_acts.append(p_root.detach())
            c_tilde = torch.matmul(p_root[:, 0, :], model.root_W[0].transpose(0, 1))
            c_tilde_3d = c_tilde.unsqueeze(1)
            c_tilde_3d.retain_grad()
            u_pre_list.append(c_tilde_3d)

        c2_tilde = (c_tilde_3d[:, 0, :] ** 2).sum(dim=-1)
        with torch.no_grad():
            log_c2_est = 2.0 * m_root + torch.log(c2_tilde.clamp_min(eps_norm))
            log_med = torch.median(log_c2_est)
            rel_exp = (log_med - 2.0 * m_root + math.log(pole_eps_rel)).clamp(min=-80.0, max=80.0)
            eps_tilde = torch.exp(rel_exp)
        log_c2 = 2.0 * m_root + torch.log(c2_tilde + eps_tilde)
        data_loss = -log_c2.mean()
        data_loss.backward()

        # Accumulate empirical K-FAC covariances: B_hat = (1/B) sum p p^T, A_hat = (1/B) sum (g_u g_u^T)
        with torch.no_grad():
            for l in range(model.L + 1):
                p_l = p_acts[l]  # type: ignore
                g_u = u_pre_list[l].grad * float(B)  # type: ignore
                # Clip extreme per-sample score norms near zero-crossings to prevent FP32 overflow in A_cov
                g_norm = g_u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                g_u = g_u * torch.clamp(100.0 / g_norm, max=1.0)
                B_cov = torch.einsum("bni,bnj->nij", p_l, p_l) / float(B)
                A_cov = torch.einsum("bni,bnj->nij", g_u, g_u) / float(B)
                B_cov = 0.5 * (B_cov + B_cov.transpose(-1, -2))
                A_cov = 0.5 * (A_cov + A_cov.transpose(-1, -2))
                if self.A_ema[l] is None:
                    self.A_ema[l] = A_cov.clone()
                    self.B_ema[l] = B_cov.clone()
                else:
                    self.A_ema[l].mul_(self.ema_beta).add_(A_cov, alpha=1.0 - self.ema_beta)  # type: ignore
                    self.B_ema[l].mul_(self.ema_beta).add_(B_cov, alpha=1.0 - self.ema_beta)  # type: ignore

            gram_info = model.forward_gram_and_adjoints(use_autograd=False)
            for p, g_z in zip(model.all_weight_params(), gram_info["grad_log_Z"]):  # type: ignore
                if p.grad is None:
                    p.grad = g_z.clone()
                else:
                    p.grad.add_(g_z)
            nll_val = float((gram_info["log_Z"] + data_loss.detach()).item())  # type: ignore
        return nll_val

    @torch.no_grad()
    def _refresh_bases(self) -> None:
        L = self.model.L
        kk_mats = [self.A_ema[l] for l in range(L)] + [self.B_ema[l] for l in range(1, L + 1)]
        kk_meta = [("A", l, self.A_ema[l].shape[0]) for l in range(L)] + [  # type: ignore
            ("B", l, self.B_ema[l].shape[0]) for l in range(1, L + 1)  # type: ignore
        ]
        stacked = torch.cat(kk_mats, dim=0)  # type: ignore
        lams_all, Qs_all = _safe_eigh(stacked)
        lams_all = lams_all.clamp_min(0.0)
        off = 0
        for kind, l, cnt in kk_meta:
            ls, Qs = lams_all[off : off + cnt], Qs_all[off : off + cnt]
            off += cnt
            if kind == "A":
                self.lam_A[l], self.Q_A[l] = ls, Qs
            else:
                self.lam_B[l], self.Q_B[l] = ls, Qs
        self.lam_B[0], self.Q_B[0] = _safe_eigh(self.B_ema[0])  # type: ignore
        self.lam_B[0] = self.lam_B[0].clamp_min(0.0)
        self.lam_A[L], self.Q_A[L] = _safe_eigh(self.A_ema[L])  # type: ignore
        self.lam_A[L] = self.lam_A[L].clamp_min(0.0)

    @torch.no_grad()
    def step(self) -> float:
        if self.step_count % self.t_eig == 0 or self.Q_A[0] is None:
            self._refresh_bases()

        params = self.model.all_weight_params()
        directions: List[torch.Tensor] = []
        quad_form = 0.0
        for l, p in enumerate(params):
            g = p.grad
            if g is None:
                directions.append(torch.zeros_like(p))
                continue
            Q_A, Q_B = self.Q_A[l], self.Q_B[l]
            lam_A, lam_B = self.lam_A[l], self.lam_B[l]
            G_rot = torch.bmm(Q_A.transpose(1, 2), torch.bmm(g, Q_B))  # type: ignore
            eig_2d = lam_A.unsqueeze(-1) * lam_B.unsqueeze(-2)  # type: ignore
            mean_eig = eig_2d.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
            denom = torch.maximum(eig_2d + self.damping * mean_eig, 1e-30 * mean_eig)
            step_rot = G_rot / denom
            quad_form += float((G_rot * step_rot).sum().item())
            d_l = torch.bmm(Q_A, torch.bmm(step_rot, Q_B.transpose(1, 2)))  # type: ignore
            w = p.data
            dot = (d_l * w).flatten(1).sum(dim=1).view(-1, 1, 1)
            d_l = d_l - dot * w
            directions.append(d_l)

        if self.kl_clip > 0.0 and quad_form > 1e-30:
            eff_lr = min(self.lr, math.sqrt(2.0 * self.kl_clip / quad_form))
        else:
            eff_lr = self.lr
        for p, d_l in zip(params, directions):
            p.data.add_(d_l, alpha=-eff_lr)
            norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(norms.view(-1, 1, 1))
        self.step_count += 1
        return eff_lr

