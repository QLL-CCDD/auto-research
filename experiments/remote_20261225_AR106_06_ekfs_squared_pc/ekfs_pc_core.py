"""Core modules for AR106-06: Exact-EKFS / AGF-Adam for Squared Probabilistic Circuits.

Implements:
- SquaredTreePC (M=1 Squared PC and M>1 SoS-PC) with:
  * Signed-mantissa log-scale data forward pass (overflow/underflow-free FP32 up to D=1556, K=512)
  * Scale-invariant pole smoothing eps_pole = 1e-12 * median(c(x)^2)
  * Trace-1 normalized forward Gram pass (B_tilde_l, G_tilde_l, log_Z)
  * Exact O(1)-scale explicit top-down adjoint Gram recursion A_raw_l = d(log Z) / d(hat_G_l) = (exp(l_B)/Z) A_l
    so that (4/Z)(B_l kron A_l) = 4 (B_tilde_l kron A_raw_l) identically without floating-point exponent overflow!
- StructuredDAGSquaredPC (multi-partition additive structured DAG with r_l != 0 and exact Sherman-Morrison)
- ComplexSquaredTreePC (p = |c|^2 / Z, Hermitian Grams, exact Fubini-Study QFI >= classical Fisher)
- ContinuousBasisSquaredTreePC (L^2(R) basis leaves u_{0,d}(x_d) = E_d phi_d(x_d) with analytic G_d)
- TuckerSquaredTreePC (O(K^4) factored 3-mode contractions + O(K^3) factored eigendecomposition vs O(K^6) materialized)
- Optimizers: ExactEKFS (batched eigh & warm-started QR), TransportedAGFAdam, DiagAGFAdam, SphereAdamW.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def set_strict_fp32() -> None:
    """Enforce strict FP32 without TF32 (G12 scientific integrity guardrail)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class SquaredTreePC(nn.Module):
    """Balanced binary-tree Squared PC (M=1) or Sum-of-Squares PC (M>1).

    Supports arbitrary input dimension D by padding unused leaf slots to D_pad = next_pow2(D)
    with constant 1-valued unit-measure dummy leaves (so partition function Z and p(x) are exact).
    Alternatively, pass a custom variable permutation `var_order` (e.g., from Chow-Liu / HCLT BFS).

    Architecture (depth L = log2(D_pad)):
      - Leaf layer (level 0): E in R^{D_pad x K x V} (binary V=2).
        For padded leaves d >= D, fixed unit vector e_pad = [1, 0, ..., 0] with B_{0,d} = [[1]] (single state).
      - Internal layers l = 1..L-1: N_l = D_pad / 2^l nodes.
        Product: p_{l,j} = u_{l-1,2j} * u_{l-1,2j+1} in R^K (Hadamard / CP product).
        Sum:     u_{l,j} = W_{l,j} p_{l,j} in R^K, W_l in R^{N_l x K x K}.
      - Root layer l = L: 1 node, W_L in R^{M x K}, c(x) = W_L p_L(x) in R^M.
      - Density: p(x) = (sum_{m=1}^M c_m(x)^2) / Z.
    """

    def __init__(
        self,
        num_vars: int,
        num_channels: int = 32,
        num_components: int = 1,
        num_categories: int = 2,
        init_scale: float = 1.0,
        sphere_init: bool = True,
        init_mode: str = "gauss",
        var_order: Optional[List[int]] = None,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.D = int(num_vars)
        self.D_pad = _next_pow2(self.D)
        self.L = int(round(math.log2(self.D_pad)))
        self.K = int(num_channels)
        self.M = int(num_components)
        self.V = int(num_categories)
        self.init_mode = init_mode

        if var_order is not None:
            assert len(var_order) == self.D
            self.register_buffer("var_order", torch.tensor(var_order, dtype=torch.long, device=device))
        else:
            self.var_order = None

        def _init_tensor(shape: Tuple[int, ...]) -> torch.Tensor:
            if init_mode == "uniform":
                # APRIL-tools/sos-npcs official default positive Uniform(0, 1) initialization
                t = torch.rand(*shape, dtype=dtype, device=device) + 1e-3
            elif init_mode == "ortho" and len(shape) == 3 and shape[1] == shape[2]:
                # Exact orthogonal/Haar initialization for square K x K internal blocks
                raw = torch.randn(*shape, dtype=dtype, device=device)
                t, _ = torch.linalg.qr(raw)
            elif init_mode == "ortho":
                # Semi-orthogonal (rows or cols orthonormal) for rectangular leaf / root matrices
                raw = torch.randn(*shape, dtype=dtype, device=device)
                if shape[1] >= shape[2]:
                    t, _ = torch.linalg.qr(raw)
                else:
                    qt, _ = torch.linalg.qr(raw.transpose(1, 2))
                    t = qt.transpose(1, 2)
            else:
                t = torch.randn(*shape, dtype=dtype, device=device) * (init_scale / math.sqrt(shape[-1]))
            if sphere_init:
                t = t / t.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1)
            return t

        # Leaf weights E for active D variables: shape (D, K, V)
        self.leaf_W = nn.Parameter(_init_tensor((self.D, self.K, self.V)))

        # Fixed padded leaf dummy vector (constant 1 across K channels so Hadamard product is identity)
        if self.D_pad > self.D:
            pad_vec = torch.ones(self.D_pad - self.D, self.K, dtype=dtype, device=device)
            self.register_buffer("pad_leaf_vec", pad_vec)
        else:
            self.pad_leaf_vec = None

        # Internal sum layers W_l: shape (N_l, K, K) for l = 1..L-1
        self.layers = nn.ParameterList()
        n_nodes = self.D_pad // 2
        for _l in range(1, self.L):
            self.layers.append(nn.Parameter(_init_tensor((n_nodes, self.K, self.K))))
            n_nodes //= 2

        # Root layer W_L: shape (1, M, K)
        self.root_W = nn.Parameter(_init_tensor((1, self.M, self.K)))

    def all_weight_params(self) -> List[nn.Parameter]:
        """Return ordered list [leaf_W, W_1, ..., W_{L-1}, root_W]."""
        return [self.leaf_W] + list(self.layers) + [self.root_W]

    def project_sphere_(self) -> None:
        """In-place per-node Frobenius unit-sphere retraction on all r_l = 0 layers."""
        with torch.no_grad():
            for p in self.all_weight_params():
                norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
                p.data.div_(norms.view(-1, 1, 1))

    def forward_log_c2(
        self,
        x: torch.Tensor,
        pole_eps_rel: float = 1e-12,
        return_raw_c: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Signed-mantissa log-scale forward pass returning log(sum_m c_m(x)^2 + eps_pole).

        Args:
            x: integer tensor of shape (B, D) with values in {0, ..., V-1}.
            pole_eps_rel: scale-invariant pole smoothing factor relative to median(sum_m c_m(x)^2).
            return_raw_c: if True (only safe for small D!), also return exact c(x) of shape (B, M).

        Returns:
            log_c2: (B,) differentiable log(sum_m c_m(x)^2 + eps_pole)
            raw_c: (B, M) if return_raw_c else None
        """
        if self.var_order is not None:
            x = x[:, self.var_order]
        B = x.shape[0]
        x_long = x.long()

        # Gather leaf activations: leaf_W is (D, K, V) -> (B, D, K)
        # E_t: (D, V, K)
        E_t = self.leaf_W.transpose(1, 2)  # (D, V, K)
        idx = x_long.transpose(0, 1).unsqueeze(-1).expand(self.D, B, self.K)  # (D, B, K)
        u_active = torch.gather(E_t, 1, idx).transpose(0, 1)  # (B, D, K)

        if self.pad_leaf_vec is not None:
            u_pad = self.pad_leaf_vec.unsqueeze(0).expand(B, -1, -1)
            u = torch.cat([u_active, u_pad], dim=1)  # (B, D_pad, K)
        else:
            u = u_active

        # Normalize mantissa per (B, node) with detached scale so gradient of log|c| is EXACT
        eps_norm = 1e-10 if u.dtype == torch.float32 else 1e-300
        s = u.detach().abs().amax(dim=-1).clamp_min(eps_norm)  # (B, D_pad)
        u = u / s.unsqueeze(-1)
        m = torch.log(s)  # (B, D_pad)

        # Internal levels l = 1..L-1
        for W in self.layers:
            # Hadamard product of sibling pairs
            u_L = u[:, 0::2, :]
            u_R = u[:, 1::2, :]
            p = u_L * u_R  # (B, N_l, K)
            m_p = m[:, 0::2] + m[:, 1::2]  # (B, N_l)

            # Sum layer: W is (N_l, K, K) -> u_next[b, n, k] = sum_j W[n, k, j] * p[b, n, j]
            # Using einsum or batched matmul: p.transpose(0,1) is (N_l, B, K)
            u = torch.bmm(p.transpose(0, 1), W.transpose(1, 2)).transpose(0, 1)  # (B, N_l, K)

            s = u.detach().abs().amax(dim=-1).clamp_min(eps_norm)  # (B, N_l)
            u = u / s.unsqueeze(-1)
            m = m_p + torch.log(s)

        # Root level L: p_root is (B, 1, K)
        p_root = u[:, 0, :] * u[:, 1, :]  # (B, K)
        m_root = m[:, 0] + m[:, 1]  # (B,)
        c_tilde = torch.matmul(p_root, self.root_W[0].transpose(0, 1))  # (B, M)

        raw_c = None
        if return_raw_c:
            raw_c = c_tilde * torch.exp(m_root).unsqueeze(-1)

        c2_tilde = (c_tilde * c_tilde).sum(dim=-1)  # (B,)

        if pole_eps_rel > 0.0:
            # Scale-invariant pole smoothing: eps_pole = pole_eps_rel * median(c^2)
            # In mantissa space for each sample i:
            # c_i^2 + eps_pole = exp(2*m_i) * (c2_tilde_i + exp(log_med - 2*m_i + log(pole_eps_rel)))
            with torch.no_grad():
                log_c2_est = 2.0 * m_root + torch.log(c2_tilde.clamp_min(eps_norm))
                log_med = torch.median(log_c2_est)
                # Clamp exponent to avoid FP32 overflow/underflow in exp(...)
                rel_exp = (log_med - 2.0 * m_root + math.log(pole_eps_rel)).clamp(min=-80.0, max=80.0)
                eps_tilde = torch.exp(rel_exp)
            log_c2 = 2.0 * m_root + torch.log(c2_tilde + eps_tilde)
        else:
            log_c2 = 2.0 * m_root + torch.log(c2_tilde.clamp_min(eps_norm))

        return log_c2, raw_c

    def forward_gram_and_adjoints(
        self,
        use_autograd: bool = False,
    ) -> Dict[str, object]:
        """Trace-1 normalized forward Gram pass + exact O(1)-scale top-down adjoint Grams.

        Returns dict containing:
            - log_Z: scalar tensor (exact log partition function)
            - B_tilde: list of trace-1 normalized forward Grams [B_0, B_1, ..., B_L]
              where B_0 has shape (D, V, V) = (1/V) I_V, B_l has shape (N_l, K, K)
            - A_raw: list of O(1)-scale adjoint Grams [A_0, A_1, ..., A_L] where
              A_raw[l] = (exp(l_B[l]) / Z) * A_l, so that EXACTLY:
              (4 / Z) * (B_l kron A_l) == 4 * (B_tilde[l] kron A_raw[l])
            - grad_log_Z: list of exact d(log Z)/d(W_l) = 2 * A_raw[l] @ W_l @ B_tilde[l]
            - l_B: list of scalar log-scales of B_l (shape (N_l,))
        """
        dtype = self.leaf_W.dtype
        device = self.leaf_W.device
        eps_tr = 1e-30 if dtype == torch.float32 else 1e-300

        # Leaf layer forward Gram: B_{0,d} = I_V -> trace = V, B_tilde_0 = (1/V) I_V, l_B_0 = log(V)
        B_tilde_0 = torch.eye(self.V, dtype=dtype, device=device).unsqueeze(0).expand(self.D, -1, -1) / float(self.V)
        l_B_0 = torch.full((self.D,), math.log(float(self.V)), dtype=dtype, device=device)

        # hat_G_0 = E @ B_tilde_0 @ E^T = (1/V) E E^T, shape (D, K, K)
        hat_G_0_active = torch.bmm(self.leaf_W, torch.bmm(B_tilde_0, self.leaf_W.transpose(1, 2)))
        if use_autograd:
            hat_G_0_active.retain_grad()
        t_G_0_active = hat_G_0_active.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr)  # (D,)
        G_tilde_0_active = hat_G_0_active / t_G_0_active.view(-1, 1, 1)
        l_G_0_active = l_B_0 + torch.log(t_G_0_active)

        if self.pad_leaf_vec is not None:
            # Padded leaves have constant 1 vector: G_pad = ones(K, K), trace = K -> G_tilde = (1/K) ones(K,K), l_G = log(K)
            n_pad = self.D_pad - self.D
            G_tilde_pad = torch.full((n_pad, self.K, self.K), 1.0 / float(self.K), dtype=dtype, device=device)
            l_G_pad = torch.full((n_pad,), math.log(float(self.K)), dtype=dtype, device=device)
            G_tilde_cur = torch.cat([G_tilde_0_active, G_tilde_pad], dim=0)
            l_G_cur = torch.cat([l_G_0_active, l_G_pad], dim=0)
            t_G_0_full = torch.cat([t_G_0_active, torch.full((n_pad,), float(self.K), dtype=dtype, device=device)], dim=0)
        else:
            G_tilde_cur = G_tilde_0_active
            l_G_cur = l_G_0_active
            t_G_0_full = t_G_0_active

        B_tilde_list: List[torch.Tensor] = [B_tilde_0]
        l_B_list: List[torch.Tensor] = [l_B_0]
        G_tilde_list: List[torch.Tensor] = [G_tilde_cur]
        t_G_list: List[torch.Tensor] = [t_G_0_full]
        t_B_list: List[torch.Tensor] = []
        hat_G_list: List[torch.Tensor] = [hat_G_0_active]

        # Internal levels l = 1..L-1
        for W in self.layers:
            G_L = G_tilde_cur[0::2]
            G_R = G_tilde_cur[1::2]
            hat_B = G_L * G_R  # (N_l, K, K)
            t_B = torch.maximum(
                hat_B.diagonal(dim1=-2, dim2=-1).sum(dim=-1),
                hat_B.abs().amax(dim=(-2, -1)),
            ).clamp_min(eps_tr)  # (N_l,)
            B_tilde = hat_B / t_B.view(-1, 1, 1)
            l_B = l_G_cur[0::2] + l_G_cur[1::2] + torch.log(t_B)

            hat_G = torch.bmm(W, torch.bmm(B_tilde, W.transpose(1, 2)))
            if use_autograd:
                hat_G.retain_grad()
            t_G = torch.maximum(
                hat_G.diagonal(dim1=-2, dim2=-1).sum(dim=-1),
                hat_G.abs().amax(dim=(-2, -1)),
            ).clamp_min(eps_tr)
            G_tilde_cur = hat_G / t_G.view(-1, 1, 1)
            l_G_cur = l_B + torch.log(t_G)

            B_tilde_list.append(B_tilde)
            l_B_list.append(l_B)
            t_B_list.append(t_B)
            G_tilde_list.append(G_tilde_cur)
            t_G_list.append(t_G)
            hat_G_list.append(hat_G)

        # Root level L
        hat_B_root = G_tilde_cur[0:1] * G_tilde_cur[1:2]  # (1, K, K)
        t_B_root = hat_B_root.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr)  # (1,)
        B_tilde_root = hat_B_root / t_B_root.view(-1, 1, 1)
        l_B_root = l_G_cur[0:1] + l_G_cur[1:2] + torch.log(t_B_root)

        hat_G_root = torch.bmm(self.root_W, torch.bmm(B_tilde_root, self.root_W.transpose(1, 2)))  # (1, M, M)
        if use_autograd:
            hat_G_root.retain_grad()
        t_G_root = hat_G_root.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr)  # (1,)
        log_Z = (l_B_root + torch.log(t_G_root))[0]

        B_tilde_list.append(B_tilde_root)
        l_B_list.append(l_B_root)
        t_B_list.append(t_B_root)
        t_G_list.append(t_G_root)
        hat_G_list.append(hat_G_root)

        if use_autograd:
            grads = torch.autograd.grad(log_Z, hat_G_list, create_graph=False, retain_graph=True)
            A_raw_list = [0.5 * (g + g.transpose(-1, -2)) for g in grads]
            A_unit_list = []
            A_inner_list = []
            for a_r in A_raw_list:
                tr_a = a_r.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr)
                A_unit_list.append(a_r / tr_a.view(-1, 1, 1))
                A_inner_list.append(1.0 / tr_a)
        else:
            # Explicit top-down trace-1 normalized adjoint Gram recursion (overflow-proof in FP32 even at D=1556, K=256!)
            # Maintain unit-trace A_unit = A / Tr(A) during top-down propagation, and exact scalar
            # A_inner[l] = Tr(A_unit[l] @ hat_G[l]) so A_raw[l] = A_unit[l] / A_inner[l] (since Tr(A_raw @ hat_G) == 1).
            with torch.no_grad():
                A_unit_list = [None] * (self.L + 1)  # type: ignore
                A_inner_list = [None] * (self.L + 1)  # type: ignore

                def _record_unit_and_inner(level_idx: int, A_unit: torch.Tensor, hat_G: torch.Tensor) -> None:
                    inner = (A_unit * hat_G).sum(dim=(-2, -1)).clamp_min(eps_tr)
                    A_unit_list[level_idx] = A_unit
                    A_inner_list[level_idx] = inner

                # Root adjoint: A_raw[L] = I_M / t_G_root -> unit trace is (1/M) I_M
                A_unit_cur = torch.eye(self.M, dtype=dtype, device=device).unsqueeze(0) / float(self.M)
                _record_unit_and_inner(self.L, A_unit_cur, hat_G_root.detach())

                # Propagate from root down to L-1
                W_cur = self.root_W.detach()
                C = torch.bmm(W_cur.transpose(1, 2), torch.bmm(A_unit_cur, W_cur))  # (1, K, K)
                G_prev = G_tilde_list[self.L - 1].detach()
                A_prev = torch.empty_like(G_prev)
                A_prev[0::2] = C * G_prev[1::2]
                A_prev[1::2] = C * G_prev[0::2]
                A_prev = 0.5 * (A_prev + A_prev.transpose(-1, -2))
                # PSD Cauchy-Schwarz invariant: max(Tr(M), ||M||_inf) == Tr(M) for exact M>=0,
                # while strictly bounding |A_unit[i,j]| <= 1 in FP32 even under near-zero trace!
                tr_prev = torch.maximum(
                    A_prev.diagonal(dim1=-2, dim2=-1).sum(dim=-1),
                    A_prev.abs().amax(dim=(-2, -1)),
                ).clamp_min(eps_tr)
                A_unit_cur = A_prev / tr_prev.view(-1, 1, 1)

                # Propagate through internal levels l = L-1 down to 1
                for l in range(self.L - 1, 0, -1):
                    _record_unit_and_inner(l, A_unit_cur, hat_G_list[l].detach())
                    W_cur = self.layers[l - 1].detach()
                    C = torch.bmm(W_cur.transpose(1, 2), torch.bmm(A_unit_cur, W_cur))  # (N_l, K, K)
                    G_prev = G_tilde_list[l - 1].detach()
                    A_prev = torch.empty_like(G_prev)
                    A_prev[0::2] = C * G_prev[1::2]
                    A_prev[1::2] = C * G_prev[0::2]
                    A_prev = 0.5 * (A_prev + A_prev.transpose(-1, -2))
                    tr_prev = torch.maximum(
                        A_prev.diagonal(dim1=-2, dim2=-1).sum(dim=-1),
                        A_prev.abs().amax(dim=(-2, -1)),
                    ).clamp_min(eps_tr)
                    A_unit_cur = A_prev / tr_prev.view(-1, 1, 1)

                # Active leaves slice
                _record_unit_and_inner(0, A_unit_cur[: self.D], hat_G_0_active.detach())
                A_raw_list = [
                    A_unit_list[l] / A_inner_list[l].view(-1, 1, 1)  # type: ignore
                    for l in range(self.L + 1)
                ]

        # Exact analytic gradient numerator 2 * A_unit @ W @ B_tilde (division-free for ExactKFSCholesky!)
        with torch.no_grad():
            params = self.all_weight_params()
            grad_log_Z_num = [
                2.0 * torch.bmm(A_unit_list[l].detach(), torch.bmm(params[l].detach(), B_tilde_list[l].detach()))
                for l in range(self.L + 1)
            ]
            grad_log_Z = [
                grad_log_Z_num[l] / A_inner_list[l].detach().view(-1, 1, 1)
                for l in range(self.L + 1)
            ]

        with torch.no_grad():
            min_A_inner = float(min(float(s.min().item()) for s in A_inner_list))
            min_t_G = float(min(float(t.min().item()) for t in t_G_list))
            min_t_B = float(min(float(t.min().item()) for t in t_B_list)) if t_B_list else 1.0

        return {
            "log_Z": log_Z,
            "B_tilde": [b.detach() for b in B_tilde_list],
            "A_raw": [a.detach() for a in A_raw_list],
            "A_unit": [a.detach() for a in A_unit_list],
            "A_inner": [s.detach() for s in A_inner_list],
            "grad_log_Z": grad_log_Z,
            "grad_log_Z_num": grad_log_Z_num,
            "l_B": [lb.detach() for lb in l_B_list],
            "min_A_inner": min_A_inner,
            "min_t_G": min_t_G,
            "min_t_B": min_t_B,
        }

    def nll_loss(self, x: torch.Tensor, pole_eps_rel: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact batch mean NLL = log_Z - mean(log sum_m c_m(x)^2)."""
        log_c2, _ = self.forward_log_c2(x, pole_eps_rel=pole_eps_rel)
        gram_info = self.forward_gram_and_adjoints(use_autograd=False)
        # Note: forward_gram_and_adjoints computes log_Z differentiably through the forward Gram pass!
        log_Z = gram_info["log_Z"]
        nll = log_Z - log_c2.mean()
        return nll, gram_info  # type: ignore

    def fast_step_gradients(
        self,
        x: torch.Tensor,
        pole_eps_rel: float = 1e-12,
        precomputed_gram_info: Optional[Dict[str, object]] = None,
        add_grad_log_z: bool = True,
    ) -> Tuple[float, Dict[str, object]]:
        """Fast GPU training step: differentiates ONLY -mean(log_c2(x)) via autograd,
        then adds exact analytic grad_log_Z from the zero-autograd forward/backward Gram pass!

        When `add_grad_log_z=False` (used by Division-Free ExactKFSCholeskyOptimizer), leaves pure
        data_grad on p.grad so the optimizer forms `A_inner * g_data + 2 * A_unit @ W @ B_tilde`
        with ZERO division by A_inner (algebraically exact & immune to FP32 A_inner cancellation!).
        """
        self.zero_grad(set_to_none=True)
        log_c2, _ = self.forward_log_c2(x, pole_eps_rel=pole_eps_rel)
        data_loss = -log_c2.mean()
        data_loss.backward()

        with torch.no_grad():
            gram_info = (
                precomputed_gram_info
                if precomputed_gram_info is not None
                else self.forward_gram_and_adjoints(use_autograd=False)
            )
            if add_grad_log_z:
                grad_log_Z = gram_info["grad_log_Z"]
                for p, g_z in zip(self.all_weight_params(), grad_log_Z):  # type: ignore
                    if p.grad is None:
                        p.grad = g_z.clone()
                    else:
                        p.grad.add_(g_z)
            nll_val = float((gram_info["log_Z"] + data_loss.detach()).item())  # type: ignore
        return nll_val, gram_info

    @torch.no_grad()
    def exact_full_fisher_quadform(self, directions: List[torch.Tensor]) -> float:
        """1-pass exact linearized Gram JVP computing the FULL-MATRIX Fisher quadratic form
        (including ALL cross-layer off-diagonal couplings, zero MC, overflow/underflow-free FP32!):

            d^T I_full_joint d = (4 / Z) * sum_m int (delta c_m(x))^2 dmu - (delta Z / Z)^2
                               = 4 * Tr(H_tilde_root) - 4 * (Tr(C_tilde_root))^2

        Propagates trace-normalized (G, C, H) = (int u u^T, int u (du)^T, int (du)(du)^T) / Z_sub
        in a single forward pass (solving Review #51 P0-3: eliminates 10.6x-14.1x cross-layer
        block-diagonal KL underestimation and SoS-PC step overshoot).
        """
        dtype = self.leaf_W.dtype
        device = self.leaf_W.device
        eps_tr = 1e-30 if dtype == torch.float32 else 1e-300

        # Exact scale-invariant JVP: rescale directions by global Frobenius norm s so ||d_unit|| = 1
        # (prevents FP32 overflow in hat_H ~ dW^2 across 10+ layers; exact by quadratic homogeneity!)
        d_norm_sq = sum(float((d * d).sum().item()) for d in directions)
        if (not math.isfinite(d_norm_sq)) or d_norm_sq <= 1e-30:
            return 0.0
        d_scale = math.sqrt(d_norm_sq)
        dirs_u = [d / d_scale for d in directions]

        B0 = torch.eye(self.V, dtype=dtype, device=device).unsqueeze(0).expand(self.D, -1, -1) / float(self.V)
        E = self.leaf_W.detach()
        dE = dirs_u[0].detach()
        EB0 = torch.bmm(E, B0)
        dEB0 = torch.bmm(dE, B0)
        hat_G = torch.bmm(EB0, E.transpose(1, 2))
        hat_C = torch.bmm(EB0, dE.transpose(1, 2))
        hat_H = torch.bmm(dEB0, dE.transpose(1, 2))

        t_G = hat_G.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr).view(-1, 1, 1)
        G_cur = hat_G / t_G
        C_cur = hat_C / t_G
        H_cur = hat_H / t_G

        if self.pad_leaf_vec is not None:
            n_pad = self.D_pad - self.D
            G_pad = torch.full((n_pad, self.K, self.K), 1.0 / float(self.K), dtype=dtype, device=device)
            Z_pad = torch.zeros((n_pad, self.K, self.K), dtype=dtype, device=device)
            G_cur = torch.cat([G_cur, G_pad], dim=0)
            C_cur = torch.cat([C_cur, Z_pad], dim=0)
            H_cur = torch.cat([H_cur, Z_pad], dim=0)

        for idx, W_param in enumerate(self.layers):
            W = W_param.detach()
            dW = dirs_u[idx + 1].detach()

            GL, GR = G_cur[0::2], G_cur[1::2]
            CL, CR = C_cur[0::2], C_cur[1::2]
            HL, HR = H_cur[0::2], H_cur[1::2]

            hat_BG = GL * GR
            hat_BC = CL * GR + GL * CR
            hat_BH = HL * GR + GL * HR + CL * CR.transpose(1, 2) + CL.transpose(1, 2) * CR
            t_B = hat_BG.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr).view(-1, 1, 1)
            BG, BC, BH = hat_BG / t_B, hat_BC / t_B, hat_BH / t_B

            WBG = torch.bmm(W, BG)
            WBC = torch.bmm(W, BC)
            dWBG = torch.bmm(dW, BG)
            hat_G = torch.bmm(WBG, W.transpose(1, 2))
            hat_C = torch.bmm(WBG, dW.transpose(1, 2)) + torch.bmm(WBC, W.transpose(1, 2))
            t_cross = torch.bmm(dW, torch.bmm(BC, W.transpose(1, 2)))
            hat_H = (
                torch.bmm(dWBG, dW.transpose(1, 2))
                + t_cross
                + t_cross.transpose(1, 2)
                + torch.bmm(W, torch.bmm(BH, W.transpose(1, 2)))
            )
            t_G = hat_G.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr).view(-1, 1, 1)
            G_cur, C_cur, H_cur = hat_G / t_G, hat_C / t_G, hat_H / t_G

        # Root level
        GL, GR = G_cur[0:1], G_cur[1:2]
        CL, CR = C_cur[0:1], C_cur[1:2]
        HL, HR = H_cur[0:1], H_cur[1:2]
        hat_BG = GL * GR
        hat_BC = CL * GR + GL * CR
        hat_BH = HL * GR + GL * HR + CL * CR.transpose(1, 2) + CL.transpose(1, 2) * CR
        t_B = hat_BG.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr).view(-1, 1, 1)
        BG, BC, BH = hat_BG / t_B, hat_BC / t_B, hat_BH / t_B

        W = self.root_W.detach()
        dW = dirs_u[-1].detach()
        WBG = torch.bmm(W, BG)
        WBC = torch.bmm(W, BC)
        dWBG = torch.bmm(dW, BG)
        hat_G = torch.bmm(WBG, W.transpose(1, 2))
        hat_C = torch.bmm(WBG, dW.transpose(1, 2)) + torch.bmm(WBC, W.transpose(1, 2))
        t_cross = torch.bmm(dW, torch.bmm(BC, W.transpose(1, 2)))
        hat_H = (
            torch.bmm(dWBG, dW.transpose(1, 2))
            + t_cross
            + t_cross.transpose(1, 2)
            + torch.bmm(W, torch.bmm(BH, W.transpose(1, 2)))
        )
        t_G = hat_G.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps_tr)
        tr_C = (hat_C.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / t_G)[0]
        tr_H = (hat_H.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / t_G)[0]
        quad_u = 4.0 * tr_H - 4.0 * (tr_C * tr_C)
        val_u = float(quad_u.item())
        if not math.isfinite(val_u):
            return float("nan")
        return max(0.0, val_u) * (d_scale * d_scale)


class StructuredDAGSquaredPC(nn.Module):
    """Multi-partition additive structured-decomposable DAG Squared PC (r_l != 0).

    c(x) = c^(1)(x) + c^(2)(x) where both branches share the exact same vtree (structured-decomposable),
    so the joint partition function Z = int (c^(1) + c^(2))^2 dmu is exact in polynomial time via
    block Gram propagation on the concatenated vector [u^(1)_l; u^(2)_l] of width 2K.

    For any layer W^(1)_l inside branch 1, c(x) = <a^(1)_l, W^(1)_l p^(1)_l> + r^(1)_l(x) with r^(1)_l = c^(2)(x) != 0!
    """

    def __init__(self, num_vars: int = 8, num_channels: int = 4, dtype: torch.dtype = torch.float64, device=None):
        super().__init__()
        self.D = num_vars
        self.K = num_channels
        self.L = int(round(math.log2(self.D)))
        assert (1 << self.L) == self.D
        self.b1 = SquaredTreePC(num_vars, num_channels, 1, 2, sphere_init=False, dtype=dtype, device=device)
        self.b2 = SquaredTreePC(num_vars, num_channels, 1, 2, sphere_init=False, dtype=dtype, device=device)

    def forward_c(self, x: torch.Tensor) -> torch.Tensor:
        _, c1 = self.b1.forward_log_c2(x, pole_eps_rel=0.0, return_raw_c=True)
        _, c2 = self.b2.forward_log_c2(x, pole_eps_rel=0.0, return_raw_c=True)
        return (c1 + c2).squeeze(-1)  # (B,)

    def compute_Z_and_branch1_grams(self) -> Dict[str, object]:
        """Exact polynomial-time block-Gram propagation for c(x) = c^(1)(x) + c^(2)(x).

        At each node, propagate the 2K x 2K joint Gram G_joint = [[G_11, G_12], [G_21, G_22]].
        Differentiate Z w.r.t. G_11 (the self-Gram of branch 1) to get exact A^(1)_l!
        """
        dtype = self.b1.leaf_W.dtype
        device = self.b1.leaf_W.device
        K = self.K

        # Leaf level: E_joint = [E1; E2] of shape (D, 2K, 2), B_0 = I_2
        B0 = torch.eye(2, dtype=dtype, device=device).unsqueeze(0).expand(self.D, -1, -1)
        E1 = self.b1.leaf_W
        E2 = self.b2.leaf_W
        G11 = torch.bmm(E1, E1.transpose(1, 2))
        G12 = torch.bmm(E1, E2.transpose(1, 2))
        G22 = torch.bmm(E2, E2.transpose(1, 2))

        B1_list = [B0]
        G11_list = [G11]

        G_top = torch.cat([G11, G12], dim=-1)
        G_bot = torch.cat([G12.transpose(1, 2), G22], dim=-1)
        G_cur = torch.cat([G_top, G_bot], dim=-2)  # (D, 2K, 2K)

        for l in range(len(self.b1.layers)):
            # Product on branch 1 & branch 2 separately, including cross terms:
            # p_joint = [u1_L * u1_R ; u2_L * u2_R] -> B_joint = G_L * G_R (exact elementwise on 2K x 2K!)
            B_joint = G_cur[0::2] * G_cur[1::2]  # (N_l, 2K, 2K)
            B11 = B_joint[:, :K, :K]
            B12 = B_joint[:, :K, K:]
            B22 = B_joint[:, K:, K:]
            B1_list.append(B11)

            W1 = self.b1.layers[l]
            W2 = self.b2.layers[l]
            G11 = torch.bmm(W1, torch.bmm(B11, W1.transpose(1, 2)))
            G12 = torch.bmm(W1, torch.bmm(B12, W2.transpose(1, 2)))
            G22 = torch.bmm(W2, torch.bmm(B22, W2.transpose(1, 2)))
            G11_list.append(G11)

            G_top = torch.cat([G11, G12], dim=-1)
            G_bot = torch.cat([G12.transpose(1, 2), G22], dim=-1)
            G_cur = torch.cat([G_top, G_bot], dim=-2)

        # Root level
        B_joint_root = G_cur[0:1] * G_cur[1:2]  # (1, 2K, 2K)
        B11_r = B_joint_root[:, :K, :K]
        B12_r = B_joint_root[:, :K, K:]
        B22_r = B_joint_root[:, K:, K:]
        B1_list.append(B11_r)

        W1_r = self.b1.root_W  # (1, 1, K)
        W2_r = self.b2.root_W  # (1, 1, K)
        G11_r = torch.bmm(W1_r, torch.bmm(B11_r, W1_r.transpose(1, 2)))
        G12_r = torch.bmm(W1_r, torch.bmm(B12_r, W2_r.transpose(1, 2)))
        G22_r = torch.bmm(W2_r, torch.bmm(B22_r, W2_r.transpose(1, 2)))
        G11_list.append(G11_r)

        # Z = int (c1 + c2)^2 = G11_r + 2 G12_r + G22_r
        Z = (G11_r + 2.0 * G12_r + G22_r).squeeze()

        # Differentiate Z w.r.t. G11_list -> EXACT A^(1)_l (NOTE: factor is 1.0, NOT 0.5!)
        A1_grads = torch.autograd.grad(Z, G11_list, retain_graph=True)
        A1_list = [0.5 * (g + g.transpose(-1, -2)) for g in A1_grads]
        v1_grads = torch.autograd.grad(Z, self.b1.all_weight_params(), retain_graph=False)
        v1_list = [g / Z.detach() for g in v1_grads]

        return {
            "Z": Z.detach(),
            "B1": [b.detach() for b in B1_list],
            "A1": [a.detach() for a in A1_list],
            "v1": [v.detach() for v in v1_list],
        }


class ComplexSquaredTreePC(nn.Module):
    """Complex Squared PC p(x) = |c(x)|^2 / Z with real/imag parameters (U_l, V_l)."""

    def __init__(self, num_vars: int = 8, num_channels: int = 3, dtype: torch.dtype = torch.float64, device=None):
        super().__init__()
        self.D = num_vars
        self.K = num_channels
        self.L = int(round(math.log2(self.D)))
        assert (1 << self.L) == self.D
        self.leaf_U = nn.Parameter(torch.randn(self.D, self.K, 2, dtype=dtype, device=device) * 0.5)
        self.leaf_V = nn.Parameter(torch.randn(self.D, self.K, 2, dtype=dtype, device=device) * 0.5)
        self.U_layers = nn.ParameterList()
        self.V_layers = nn.ParameterList()
        n_nodes = self.D // 2
        for _ in range(1, self.L):
            s = 0.5 / math.sqrt(self.K)
            self.U_layers.append(nn.Parameter(torch.randn(n_nodes, self.K, self.K, dtype=dtype, device=device) * s))
            self.V_layers.append(nn.Parameter(torch.randn(n_nodes, self.K, self.K, dtype=dtype, device=device) * s))
            n_nodes //= 2
        self.root_U = nn.Parameter(torch.randn(1, 1, self.K, dtype=dtype, device=device) * (0.5 / math.sqrt(self.K)))
        self.root_V = nn.Parameter(torch.randn(1, 1, self.K, dtype=dtype, device=device) * (0.5 / math.sqrt(self.K)))

    def forward_c(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x_long = x.long()
        E = torch.complex(self.leaf_U, self.leaf_V).transpose(1, 2)  # (D, 2, K)
        idx = x_long.transpose(0, 1).unsqueeze(-1).expand(self.D, B, self.K)
        u = torch.gather(E, 1, idx).transpose(0, 1)  # (B, D, K)
        for U, V in zip(self.U_layers, self.V_layers):
            W = torch.complex(U, V)
            p = u[:, 0::2, :] * u[:, 1::2, :]
            u = torch.bmm(p.transpose(0, 1), W.transpose(1, 2)).transpose(0, 1)
        p_root = u[:, 0, :] * u[:, 1, :]
        W_root = torch.complex(self.root_U, self.root_V)[0]
        return torch.matmul(p_root, W_root.transpose(0, 1)).squeeze(-1)  # (B,) complex

    def forward_hermitian_grams(self) -> Dict[str, object]:
        """Compute Hermitian Grams B_l = int p p^H, G_l = W B_l W^H, and A_l = int a a^H via explicit recursion."""
        cdtype = torch.complex128 if self.leaf_U.dtype == torch.float64 else torch.complex64
        device = self.leaf_U.device

        B0 = torch.eye(2, dtype=cdtype, device=device).unsqueeze(0).expand(self.D, -1, -1)
        E = torch.complex(self.leaf_U, self.leaf_V)
        G_cur = torch.bmm(E, E.conj().transpose(1, 2))  # (D, K, K) Hermitian PSD

        B_list = [B0]
        G_list = [G_cur]
        W_list = [E]
        for U, V in zip(self.U_layers, self.V_layers):
            W = torch.complex(U, V)
            B_l = G_cur[0::2] * G_cur[1::2]  # elementwise product of Hermitian PSDs is Hermitian PSD
            G_cur = torch.bmm(W, torch.bmm(B_l, W.conj().transpose(1, 2)))
            B_list.append(B_l)
            G_list.append(G_cur)
            W_list.append(W)

        W_root = torch.complex(self.root_U, self.root_V)
        B_root = G_cur[0:1] * G_cur[1:2]
        G_root = torch.bmm(W_root, torch.bmm(B_root, W_root.conj().transpose(1, 2)))
        Z = G_root.squeeze().real
        B_list.append(B_root)
        W_list.append(W_root)

        # Explicit top-down Hermitian adjoint Gram A_l = int a_l a_l^H
        # Note: if c(x) = a^T u (WITHOUT conjugation on a!), then |c|^2 = (a^T u)(u^H a^*) = Tr( (a^* a^T) (u u^H) ) = Tr( A^T G )!
        # Wait: let's track A_conj = int a^* a^T = A^T directly so Z = Tr(A_conj G) = sum_{ij} (A_conj)_{ij} G_{ji}!
        # For u = W p: c = a^T W p = (W^T a)^T p -> a_p = W^T a -> a_p^* a_p^T = W^H (a^* a^T) W!
        # For p = u_L * u_R: a_{u_L} = a_p * u_R -> a_{u_L}^* a_{u_L}^T = (a_p^* a_p^T) * (u_R^* u_R^T) = C * G_R^* = C * G_R^T!
        A_conj_list = [None] * (self.L + 1)
        A_cur = torch.ones(1, 1, 1, dtype=cdtype, device=device)  # root: a = 1
        A_conj_list[self.L] = A_cur
        for l in range(self.L, 0, -1):
            W = W_list[l]
            C = torch.bmm(W.conj().transpose(1, 2), torch.bmm(A_cur, W))  # W^H A_conj W
            G_prev = G_list[l - 1]
            A_prev = torch.empty_like(G_prev)
            A_prev[0::2] = C * G_prev[1::2].conj()
            A_prev[1::2] = C * G_prev[0::2].conj()
            A_cur = A_prev
            A_conj_list[l - 1] = A_cur

        # A_l = int a_l a_l^H = A_conj_l.conj() = A_conj_l.T
        A_list = [a.conj() for a in A_conj_list]
        return {"Z": Z, "B": B_list, "A": A_list, "A_conj": A_conj_list, "W": W_list}


class ContinuousBasisSquaredTreePC(nn.Module):
    """Continuous L^2([-1, 1]^D) Squared PC with linear basis expansion leaves u_{0,d}(x_d) = E_d phi(x_d)."""

    def __init__(
        self,
        num_vars: int = 4,
        num_channels: int = 4,
        num_basis: int = 4,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        super().__init__()
        self.D = num_vars
        self.K = num_channels
        self.P = num_basis
        self.L = int(round(math.log2(self.D)))
        assert (1 << self.L) == self.D

        # Non-orthonormal monomial basis phi(x) = [1, x, x^2, ..., x^{P-1}] on [-1, 1]
        # Analytic base-measure Gram G_d[i, j] = int_{-1}^1 x^{i+j} dx = 2/(i+j+1) if i+j even else 0
        G_base = torch.zeros(self.P, self.P, dtype=dtype, device=device)
        for i in range(self.P):
            for j in range(self.P):
                if (i + j) % 2 == 0:
                    G_base[i, j] = 2.0 / float(i + j + 1)
        self.register_buffer("G_base", G_base)

        self.leaf_E = nn.Parameter(torch.randn(self.D, self.K, self.P, dtype=dtype, device=device) * 0.5)
        self.layers = nn.ParameterList()
        n_nodes = self.D // 2
        for _ in range(1, self.L):
            self.layers.append(nn.Parameter(torch.randn(n_nodes, self.K, self.K, dtype=dtype, device=device) * 0.5))
            n_nodes //= 2
        self.root_W = nn.Parameter(torch.randn(1, 1, self.K, dtype=dtype, device=device) * 0.5)

    def eval_basis(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D) -> phi: (B, D, P)
        powers = [torch.ones_like(x)]
        for p in range(1, self.P):
            powers.append(powers[-1] * x)
        return torch.stack(powers, dim=-1)

    def forward_c(self, x: torch.Tensor) -> torch.Tensor:
        phi = self.eval_basis(x)  # (B, D, P)
        u = torch.einsum("dkp,bdp->bdk", self.leaf_E, phi)
        for W in self.layers:
            p = u[:, 0::2, :] * u[:, 1::2, :]
            u = torch.bmm(p.transpose(0, 1), W.transpose(1, 2)).transpose(0, 1)
        p_root = u[:, 0, :] * u[:, 1, :]
        return torch.matmul(p_root, self.root_W[0].transpose(0, 1)).squeeze(-1)

    def forward_grams(self) -> Dict[str, object]:
        G0_base = self.G_base.unsqueeze(0).expand(self.D, -1, -1)
        G_cur = torch.bmm(self.leaf_E, torch.bmm(G0_base, self.leaf_E.transpose(1, 2)))
        G_list = [G_cur]
        B_list = [G0_base]
        for W in self.layers:
            B_l = G_cur[0::2] * G_cur[1::2]
            G_cur = torch.bmm(W, torch.bmm(B_l, W.transpose(1, 2)))
            B_list.append(B_l)
            G_list.append(G_cur)
        B_root = G_cur[0:1] * G_cur[1:2]
        G_root = torch.bmm(self.root_W, torch.bmm(B_root, self.root_W.transpose(1, 2)))
        Z = G_root.squeeze()
        B_list.append(B_root)
        G_list.append(G_root)

        A_grads = torch.autograd.grad(Z, G_list, retain_graph=True)
        A_list = [0.5 * (g + g.transpose(-1, -2)) for g in A_grads]
        params = [self.leaf_E] + list(self.layers) + [self.root_W]
        v_list = [g / Z.detach() for g in torch.autograd.grad(Z, params, retain_graph=False)]
        return {"Z": Z.detach(), "B": [b.detach() for b in B_list], "A": [a.detach() for a in A_list], "v": [v.detach() for v in v_list]}


def tucker_forward_gram_factored(W: torch.Tensor, B_L: torch.Tensor, B_R: torch.Tensor) -> torch.Tensor:
    """Exact Tucker output Gram G = W (B_L kron B_R) W^T in O(K^4) FLOPs and O(K^3) memory.

    Args:
        W: (N, K, K, K) tensor (out_k, left_k, right_k)
        B_L, B_R: (N, K, K) symmetric PSD child Grams
    Returns:
        G: (N, K, K) symmetric PSD output Gram
    """
    # Step 1: T1[n, o, c, b] = sum_a W[n, o, a, b] * B_L[n, a, c]  -> O(N K^4)
    T1 = torch.einsum("noab,nac->nocb", W, B_L)
    # Step 2: T2[n, o, c, d] = sum_b T1[n, o, c, b] * B_R[n, b, d] -> O(N K^4)
    T2 = torch.einsum("nocb,nbd->nocd", T1, B_R)
    # Step 3: G[n, o, p] = sum_{c,d} T2[n, o, c, d] * W[n, p, c, d] -> O(N K^4)
    G = torch.einsum("nocd,npcd->nop", T2, W)
    return G


def tucker_ekfs_precondition_factored(
    G_W: torch.Tensor,
    A_raw: torch.Tensor,
    B_L: torch.Tensor,
    B_R: torch.Tensor,
    damping: float = 1e-4,
) -> torch.Tensor:
    """Exact Tucker Kronecker-Fisher solve (4 (B_L kron B_R kron A_raw) + lam I)^{-1} G_W
    in O(K^3) eigendecomposition + O(K^4) 3-mode tensor rotations, NEVER materializing K^2 x K^2!
    """
    # O(K^3) batched eigendecompositions of the three K x K factors
    lam_A, Q_A = torch.linalg.eigh(A_raw)
    lam_L, Q_L = torch.linalg.eigh(B_L)
    lam_R, Q_R = torch.linalg.eigh(B_R)
    lam_A = lam_A.clamp_min(0.0)
    lam_L = lam_L.clamp_min(0.0)
    lam_R = lam_R.clamp_min(0.0)

    # Rotate G_W (N, K, K, K) into eigenbasis via 3 sequential O(K^4) contractions
    T = torch.einsum("nai,nabc->nibc", Q_A, G_W)
    T = torch.einsum("nbj,nibc->nijc", Q_L, T)
    T = torch.einsum("nck,nijc->nijk", Q_R, T)

    # Exact 3-way Kronecker eigenvalues: 4 * lam_A[i] * lam_L[j] * lam_R[k]
    eig_3d = 4.0 * lam_A[:, :, None, None] * lam_L[:, None, :, None] * lam_R[:, None, None, :]
    tr_F = eig_3d.mean(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-30)
    denom = torch.maximum(eig_3d + damping * tr_F, 1e-30 * tr_F)
    T = T / denom

    # Rotate back via 3 sequential O(K^4) contractions
    T = torch.einsum("nai,nijk->najk", Q_A, T)
    T = torch.einsum("nbj,najk->nabk", Q_L, T)
    out = torch.einsum("nck,nabk->nabc", Q_R, T)
    return out


def tucker_ekfs_precondition_materialized(
    G_W: torch.Tensor,
    A_raw: torch.Tensor,
    B_L: torch.Tensor,
    B_R: torch.Tensor,
    damping: float = 1e-4,
) -> torch.Tensor:
    """Reference naive materialized O(K^6) Tucker Fisher solver for exactness & memory/speed comparison."""
    N, K, _, _ = G_W.shape
    out = torch.empty_like(G_W)
    for n in range(N):
        B_full = torch.kron(B_L[n], B_R[n])  # (K^2, K^2) -> O(K^4) memory!
        lam_A, Q_A = torch.linalg.eigh(A_raw[n])
        lam_B, Q_B = torch.linalg.eigh(B_full)  # O(K^6) FLOPs!
        lam_A = lam_A.clamp_min(0.0)
        lam_B = lam_B.clamp_min(0.0)
        G_mat = G_W[n].reshape(K, K * K)
        T = Q_A.T @ G_mat @ Q_B
        eig_2d = 4.0 * lam_A[:, None] * lam_B[None, :]
        tr_F = eig_2d.mean().clamp_min(1e-30)
        denom = torch.maximum(eig_2d + damping * tr_F, 1e-30 * tr_F)
        step = Q_A @ (T / denom) @ Q_B.T
        out[n] = step.reshape(K, K, K)
    return out


def warm_qr_eig(M: torch.Tensor, Q_prev: Optional[torch.Tensor], n_iters: int = 2) -> Tuple[torch.Tensor, torch.Tensor]:
    """Warm-started orthogonal / Rayleigh-Ritz subspace iteration for batched symmetric PSD matrices.

    Given M of shape (N, K, K) and warm-start orthonormal Q_prev of shape (N, K, K):
    1. Perform n_iters of batched QR power iteration with shift for conditioning:
       Y = M @ Q; Q, _ = torch.linalg.qr(Y) (or Rayleigh-Ritz projection).
    Note: for full K x K eigenspaces, exact Rayleigh-Ritz on Q_prev is just `Q_prev.T @ M @ Q_prev`
    which is nearly diagonal when M changes smoothly — 1 Jacobi/eigh or 2 QR iterations track rotations
    while preserving column sign alignment!
    Here we do sign-aligned QR iteration + Rayleigh-Ritz eigenvalues diag(Q^T M Q), AND optionally
    compare directly against batched `torch.linalg.eigh`.
    """
    if Q_prev is None:
        lam, Q = torch.linalg.eigh(M)
        return lam.clamp_min(0.0), Q

    # Add small diagonal shift so small eigenvalues don't cause rank-deficient QR
    K = M.shape[-1]
    tr = M.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-30)
    shift = (1e-6 / K) * tr
    M_s = M + shift * torch.eye(K, dtype=M.dtype, device=M.device).unsqueeze(0)

    Q = Q_prev
    for _ in range(n_iters):
        Y = torch.bmm(M_s, Q)
        Q_new, R = torch.linalg.qr(Y)
        # Enforce positive diagonal of R to prevent arbitrary column sign flips!
        signs = torch.sign(R.diagonal(dim1=-2, dim2=-1))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        Q = Q_new * signs.unsqueeze(-2)

    # Rayleigh quotients: diag(Q^T M Q)
    MQ = torch.bmm(M, Q)
    lam = (Q * MQ).sum(dim=-2).clamp_min(0.0)
    return lam, Q


def _safe_eigh(M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convergence-safe batched GPU eigh (avoids cuSOLVER syevjBatched error code 1 on degenerate PSD matrices)."""
    M = 0.5 * (M + M.transpose(-1, -2))
    K = M.shape[-1]
    eye = torch.eye(K, dtype=M.dtype, device=M.device).unsqueeze(0)
    # Tiny deterministic symmetry-preserving jitter breaks exact 0-eigenvalue degeneracy for syevjBatched
    tr = M.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12).view(-1, 1, 1)
    for jit in (1e-6, 1e-4, 1e-2):
        try:
            lams, Qs = torch.linalg.eigh(M + (jit / float(K)) * tr * eye)
            if torch.isfinite(lams).all() and torch.isfinite(Qs).all():
                return lams.clamp_min(0.0), Qs
        except RuntimeError:
            continue
    # Ultimate fallback: identity basis with diagonal eigenvalues
    diag = M.diagonal(dim1=-2, dim2=-1).clamp_min(0.0)
    return diag, eye.expand(M.shape[0], -1, -1).clone()


def align_eigenvector_signs(Q_new: torch.Tensor, Q_old: Optional[torch.Tensor]) -> torch.Tensor:
    """Deterministic sign alignment of batched eigenvectors against previous basis."""
    if Q_old is None:
        return Q_new
    dots = (Q_new * Q_old).sum(dim=-2, keepdim=True)
    signs = torch.where(dots < 0, -torch.ones_like(dots), torch.ones_like(dots))
    return Q_new * signs


class ExactEKFSOptimizer:
    """Gauge-Equivariant Exact-EKFS Optimizer for SquaredTreePC (r_l = 0 layers).

    Supports:
      - `eig_mode="eigh"` (batched torch.linalg.eigh stacked across all KxK layers!)
      - `eig_mode="qr"` (warm-started QR subspace iteration)
      - Refresh interval T_eig in {1, 5, 10, 25}
      - Relative damping max(4 * lam_A * lam_B + damping * mean_eig, 1e-30 * mean_eig)
      - Exact KL trust-region step scaling: delta = min(lr, sqrt(2 * kl_max / (g^T F^{-1} g)))
      - Tangent projection + Frobenius unit-sphere retraction.
    """

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.25,
        damping: float = 1e-3,
        kl_clip: float = 0.05,
        t_eig: int = 1,
        eig_mode: str = "eigh",
        qr_iters: int = 2,
        momentum: float = 0.0,
        use_jvp_tr: bool = True,
    ) -> None:
        self.model = model
        self.lr = lr
        self.damping = damping
        self.kl_clip = kl_clip
        self.t_eig = t_eig
        self.eig_mode = eig_mode
        self.qr_iters = qr_iters
        self.momentum = momentum
        self.use_jvp_tr = use_jvp_tr
        self.step_count = 0

        # Cached eigenbases per parameter group
        self.Q_A: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.lam_A: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.Q_B: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.lam_B: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.vel: List[Optional[torch.Tensor]] = [None] * (model.L + 1)

    @torch.no_grad()
    def _refresh_eigenbases(self, A_raw: List[torch.Tensor], B_tilde: List[torch.Tensor]) -> None:
        """Stack all identical-shape K x K Grams into ONE batched GPU eigh/QR call!"""
        L = self.model.L
        K = self.model.K

        # Collect all K x K matrices across levels:
        # A_raw[0..L-1] all have shape (N_l, K, K)
        # B_tilde[1..L] all have shape (N_l, K, K)
        kk_mats = []
        kk_prev = []
        kk_meta = []  # (kind, level_idx, count)
        for l in range(L):
            kk_mats.append(A_raw[l])
            kk_prev.append(self.Q_A[l])
            kk_meta.append(("A", l, A_raw[l].shape[0]))
        for l in range(1, L + 1):
            kk_mats.append(B_tilde[l])
            kk_prev.append(self.Q_B[l])
            kk_meta.append(("B", l, B_tilde[l].shape[0]))

        stacked = torch.cat(kk_mats, dim=0)  # (N_total, K, K)
        if self.eig_mode == "qr" and all(p is not None for p in kk_prev):
            stacked_prev = torch.cat(kk_prev, dim=0)  # type: ignore
            lams_all, Qs_all = warm_qr_eig(stacked, stacked_prev, n_iters=self.qr_iters)
        else:
            lams_all, Qs_all = _safe_eigh(stacked)

        offset = 0
        for kind, l, cnt in kk_meta:
            lam_slice = lams_all[offset : offset + cnt]
            Q_slice = Qs_all[offset : offset + cnt]
            offset += cnt
            if kind == "A":
                Q_slice = align_eigenvector_signs(Q_slice, self.Q_A[l])
                self.lam_A[l] = lam_slice
                self.Q_A[l] = Q_slice
            else:
                Q_slice = align_eigenvector_signs(Q_slice, self.Q_B[l])
                self.lam_B[l] = lam_slice
                self.Q_B[l] = Q_slice

        # Special small shapes: B_tilde[0] is (D, V, V) = (1/V) I_V -> trivial identity eigenbasis!
        dtype, device = A_raw[0].dtype, A_raw[0].device
        if self.Q_B[0] is None:
            self.Q_B[0] = torch.eye(self.model.V, dtype=dtype, device=device).unsqueeze(0).expand(self.model.D, -1, -1)
            self.lam_B[0] = torch.full((self.model.D, self.model.V), 1.0 / float(self.model.V), dtype=dtype, device=device)

        # Root A_raw[L] is (1, M, M) = (1/t_G_root) I_M -> trivial identity eigenbasis!
        M = self.model.M
        self.Q_A[L] = torch.eye(M, dtype=dtype, device=device).unsqueeze(0)
        self.lam_A[L] = A_raw[L].diagonal(dim1=-2, dim2=-1).clamp_min(0.0)

    @torch.no_grad()
    def step(self, gram_info: Dict[str, object]) -> float:
        A_unit: List[torch.Tensor] = gram_info["A_unit"]  # type: ignore
        A_inner: List[torch.Tensor] = gram_info["A_inner"]  # type: ignore
        B_tilde: List[torch.Tensor] = gram_info["B_tilde"]  # type: ignore

        if self.step_count % self.t_eig == 0 or self.Q_A[0] is None:
            self._refresh_eigenbases(A_unit, B_tilde)

        params = self.model.all_weight_params()
        directions: List[torch.Tensor] = []
        quad_form = 0.0

        for l, p in enumerate(params):
            g = p.grad
            if g is None:
                directions.append(torch.zeros_like(p))
                continue
            # Pre-preconditioning gradient EMA (Martens & Grosse stochastic NGD): reduces minibatch
            # Fisher-norm variance P/B by ~20x before applying exact full-matrix JVP KL trust region!
            if self.momentum > 0.0:
                if self.vel[l] is None:
                    self.vel[l] = g.clone()
                else:
                    self.vel[l].mul_(self.momentum).add_(g, alpha=1.0 - self.momentum)  # type: ignore
                g_use = self.vel[l] / (1.0 - self.momentum ** (self.step_count + 1))  # type: ignore
            else:
                g_use = g

            Q_A = self.Q_A[l]
            Q_B = self.Q_B[l]
            lam_A = self.lam_A[l]
            lam_B = self.lam_B[l]
            inner_l = A_inner[l].view(-1, 1, 1)

            # Rotate smoothed gradient into Kronecker eigenbasis (using unit-trace A_unit -> overflow-proof!)
            G_rot = torch.bmm(Q_A.transpose(1, 2), torch.bmm(g_use, Q_B))  # type: ignore
            eig_2d = 4.0 * lam_A.unsqueeze(-1) * lam_B.unsqueeze(-2)  # type: ignore
            mean_eig = eig_2d.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
            denom = torch.maximum(eig_2d + self.damping * mean_eig, 1e-30 * mean_eig)

            step_rot = (G_rot * inner_l) / denom
            # Exact KL quadratic form contribution: <G_rot, step_rot>
            quad_form += float((G_rot * step_rot).sum().item())

            d_l = torch.bmm(Q_A, torch.bmm(step_rot, Q_B.transpose(1, 2)))  # type: ignore
            # Tangent projection onto Frobenius sphere: d <- d - <d, W> W
            w = p.data
            dot = (d_l * w).flatten(1).sum(dim=1).view(-1, 1, 1)
            d_l = d_l - dot * w
            directions.append(d_l)

        # Exact KL trust-region scaling: 0.5 * eff_lr^2 * quad_form <= kl_clip
        # Review #51 P0-3: use exact 1-pass full-matrix linearized Gram JVP d^T I_full d!
        if self.kl_clip > 0.0:
            q_eff = self.model.exact_full_fisher_quadform(directions) if self.use_jvp_tr else quad_form
            if q_eff > 1e-30:
                eff_lr = min(self.lr, math.sqrt(2.0 * self.kl_clip / q_eff))
            else:
                eff_lr = self.lr
        else:
            eff_lr = self.lr

        for p, d_l in zip(params, directions):
            p.data.add_(d_l, alpha=-eff_lr)
            norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(norms.view(-1, 1, 1))

        self.step_count += 1
        return eff_lr


class TransportedAGFAdamOptimizer:
    """Adaptive First/Second Moments in the Exact Kronecker-Fisher Eigenbasis
    with Explicit Orthogonal Basis Transport R_A = Q_{A,new}^T Q_{A,old}, R_B = Q_{B,new}^T Q_{B,old}
    and Fisher-whitened norm clipping + Frobenius sphere retraction.
    """

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.03,
        betas: Tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        damping: float = 1e-3,
        t_eig: int = 5,
        use_transport: bool = True,
        grad_clip_norm: float = 5.0,
    ) -> None:
        self.model = model
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.damping = damping
        self.t_eig = t_eig
        self.use_transport = use_transport
        self.grad_clip_norm = grad_clip_norm
        self.step_count = 0

        self.Q_A: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.lam_A: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.Q_B: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.lam_B: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.m1: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.v2: List[Optional[torch.Tensor]] = [None] * (model.L + 1)

    @torch.no_grad()
    def _refresh_and_transport(self, A_raw: List[torch.Tensor], B_tilde: List[torch.Tensor]) -> None:
        L = self.model.L
        kk_mats = [A_raw[l] for l in range(L)] + [B_tilde[l] for l in range(1, L + 1)]
        kk_meta = [("A", l, A_raw[l].shape[0]) for l in range(L)] + [
            ("B", l, B_tilde[l].shape[0]) for l in range(1, L + 1)
        ]
        stacked = torch.cat(kk_mats, dim=0)
        lams_all, Qs_all = _safe_eigh(stacked)

        new_QA: List[Optional[torch.Tensor]] = [None] * (L + 1)
        new_lamA: List[Optional[torch.Tensor]] = [None] * (L + 1)
        new_QB: List[Optional[torch.Tensor]] = [None] * (L + 1)
        new_lamB: List[Optional[torch.Tensor]] = [None] * (L + 1)

        offset = 0
        for kind, l, cnt in kk_meta:
            lam_s = lams_all[offset : offset + cnt]
            Q_s = Qs_all[offset : offset + cnt]
            offset += cnt
            if kind == "A":
                Q_s = align_eigenvector_signs(Q_s, self.Q_A[l])
                new_lamA[l] = lam_s
                new_QA[l] = Q_s
            else:
                Q_s = align_eigenvector_signs(Q_s, self.Q_B[l])
                new_lamB[l] = lam_s
                new_QB[l] = Q_s

        dtype, device = A_raw[0].dtype, A_raw[0].device
        new_QB[0] = torch.eye(self.model.V, dtype=dtype, device=device).unsqueeze(0).expand(self.model.D, -1, -1)
        new_lamB[0] = torch.full((self.model.D, self.model.V), 1.0 / float(self.model.V), dtype=dtype, device=device)
        M = self.model.M
        new_QA[L] = torch.eye(M, dtype=dtype, device=device).unsqueeze(0)
        new_lamA[L] = A_raw[L].diagonal(dim1=-2, dim2=-1).clamp_min(0.0)

        # Explicit orthogonal basis transport of first moment m1 (and rotational transport of v2)
        if self.use_transport:
            for l in range(L + 1):
                if self.m1[l] is not None and self.Q_A[l] is not None and self.Q_B[l] is not None:
                    R_A = torch.bmm(new_QA[l].transpose(1, 2), self.Q_A[l])  # type: ignore
                    R_B = torch.bmm(new_QB[l].transpose(1, 2), self.Q_B[l])  # type: ignore
                    self.m1[l] = torch.bmm(R_A, torch.bmm(self.m1[l], R_B.transpose(1, 2)))  # type: ignore
                    # Exact variance transport under orthogonal change of basis (diagonal of rotated diag):
                    # diag( (R_A kron R_B) diag(v2) (R_A kron R_B)^T ) = (R_A^2) @ v2 @ (R_B^2)^T
                    self.v2[l] = torch.bmm(R_A * R_A, torch.bmm(self.v2[l], (R_B * R_B).transpose(1, 2))).clamp_min(0.0)  # type: ignore

        self.Q_A = new_QA
        self.lam_A = new_lamA
        self.Q_B = new_QB
        self.lam_B = new_lamB

    @torch.no_grad()
    def step(self, gram_info: Dict[str, object]) -> None:
        A_unit: List[torch.Tensor] = gram_info["A_unit"]  # type: ignore
        A_inner: List[torch.Tensor] = gram_info["A_inner"]  # type: ignore
        B_tilde: List[torch.Tensor] = gram_info["B_tilde"]  # type: ignore

        if self.step_count % self.t_eig == 0 or self.Q_A[0] is None:
            self._refresh_and_transport(A_unit, B_tilde)

        self.step_count += 1
        bc1 = 1.0 - self.beta1 ** self.step_count
        bc2 = 1.0 - self.beta2 ** self.step_count

        params = self.model.all_weight_params()
        for l, p in enumerate(params):
            g = p.grad
            if g is None:
                continue
            Q_A, Q_B = self.Q_A[l], self.Q_B[l]
            lam_A, lam_B = self.lam_A[l], self.lam_B[l]
            sqrt_inner = torch.sqrt(A_inner[l].clamp_min(1e-30)).view(-1, 1, 1)

            G_rot = torch.bmm(Q_A.transpose(1, 2), torch.bmm(g, Q_B))  # type: ignore

            # Exact-Fisher SOAP (Transported AGF-Adam): run Adam directly in the exact Kronecker-Fisher
            # eigenbasis (Q_A, Q_B) with orthogonal transport R_A, R_B — NO double inv_sqrt_F scaling
            # (Adam's own 1/sqrt(v2) adapts per-eigendirection step size without null-space blowup!).
            if self.grad_clip_norm > 0.0:
                gnorm = G_rot.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
                G_rot = G_rot * (self.grad_clip_norm / gnorm).clamp_max(1.0)

            if self.m1[l] is None:
                self.m1[l] = torch.zeros_like(G_rot)
                self.v2[l] = torch.zeros_like(G_rot)
            self.m1[l].mul_(self.beta1).add_(G_rot, alpha=1.0 - self.beta1)  # type: ignore
            self.v2[l].mul_(self.beta2).addcmul_(G_rot, G_rot, value=1.0 - self.beta2)  # type: ignore

            m_hat = self.m1[l] / bc1  # type: ignore
            v_hat = self.v2[l] / bc2  # type: ignore
            step_rot = m_hat / (v_hat.sqrt() + self.eps)
            d_l = torch.bmm(Q_A, torch.bmm(step_rot, Q_B.transpose(1, 2)))  # type: ignore

            w = p.data
            dot = (d_l * w).flatten(1).sum(dim=1).view(-1, 1, 1)
            d_l = d_l - dot * w
            p.data.add_(d_l, alpha=-self.lr)
            norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(norms.view(-1, 1, 1))


def _chol_solve_fast(L: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Fast cuBLAS-batched (L L^T)^{-1} B via two solve_triangular calls (avoids serial cuSOLVER cholesky_solve!)."""
    y = torch.linalg.solve_triangular(L, B, upper=False)
    return torch.linalg.solve_triangular(L.transpose(-1, -2), y, upper=True)


class ExactKFSCholeskyOptimizer:
    """Zero-eigh Batched-Cholesky Exact Kronecker-Fisher NGD (Exact-KFS-Cholesky).

    Avoids the cuSOLVER K>=64 serial eigh cliff (273x-688x faster than GPU eigh at K=64..256!)
    by using Martens-Grosse optimal factored Tikhonov damping:
        lam_A = sqrt(damping * mean_eig_F) * sqrt(tr(A) / tr(B))
        lam_B = sqrt(damping * mean_eig_F) * sqrt(tr(B) / tr(A))
    and solving (A_raw + lam_A I)^{-1} G (B_tilde + lam_B I)^{-1} via a SINGLE batched
    torch.linalg.cholesky + solve_triangular across all K x K layers simultaneously!

    Supports exact KL trust-region scaling, tangent projection, Frobenius sphere retraction,
    and optional refresh cadence t_chol >= 1 (default t_chol=1: fresh exact curvature EVERY step!).
    """

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.25,
        damping: float = 1e-3,
        kl_clip: float = 0.05,
        t_chol: int = 1,
        momentum: float = 0.0,
        use_jvp_tr: bool = True,
        lm_adaptive: bool = True,
        a_inner_floor: float = 1e-12,
        t_g_floor: float = 1e-14,
        max_logz_jump: float = 25.0,
        lm_inc: float = 3.0,
        lm_dec: float = 0.95,
        max_damping: float = 1.0,
        max_lm_retries: int = 6,
        weight_decay: float = 0.0,
        fp32_kron_floor: bool = True,
    ) -> None:
        self.model = model
        self.lr = lr
        self.damping = damping
        self.cur_damping = damping
        self.kl_clip = kl_clip
        self.t_chol = t_chol
        self.momentum = momentum
        self.use_jvp_tr = use_jvp_tr
        self.lm_adaptive = lm_adaptive
        self.a_inner_floor = a_inner_floor
        self.t_g_floor = t_g_floor
        self.max_logz_jump = max_logz_jump
        self.lm_inc = lm_inc
        self.lm_dec = lm_dec
        self.max_damping = max_damping
        self.max_lm_retries = max_lm_retries
        self.weight_decay = weight_decay
        self.fp32_kron_floor = fp32_kron_floor
        self.step_count = 0
        self.lm_rejects = 0
        self.lm_skips = 0
        self.rej_counts: Dict[str, int] = {"grad": 0, "dir": 0, "quad": 0, "logz": 0, "minA": 0, "minT": 0}
        self.cached_gram_info: Optional[Dict[str, object]] = None
        self._backup_params: Optional[List[torch.Tensor]] = None

        self.L_A: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.L_B: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.vel: List[Optional[torch.Tensor]] = [None] * (model.L + 1)

    @torch.no_grad()
    def _refresh_cholesky(
        self,
        A_raw: List[torch.Tensor],
        B_tilde: List[torch.Tensor],
        damping_override: Optional[float] = None,
    ) -> None:
        L = self.model.L
        K = self.model.K
        dtype, device = A_raw[0].dtype, A_raw[0].device
        eye_K = torch.eye(K, dtype=dtype, device=device).unsqueeze(0)

        # Compute optimal factored damping per layer:
        # For F = 4 (B kron A), mean_eig = 4 * (tr(A)/r) * (tr(B)/c).
        # Target (A + lam_A I) kron (B + lam_B I) matches isotropic damping ~ damping * (tr(A)/r)*(tr(B)/c)
        # Optimal Martens-Grosse split: lam_A = sqrt(damping) * (tr(A)/r), lam_B = sqrt(damping) * (tr(B)/c)!
        # Check: lam_A * lam_B = damping * (tr(A)/r) * (tr(B)/c), scale-equivariant and always strictly SPD!
        eff_damping = self.cur_damping if damping_override is None else damping_override
        sqrt_d = math.sqrt(max(eff_damping, 1e-12))
        # First-principles IEEE-754 FP32 Kronecker condition-number squaring floor:
        # Since kappa((A+lam_A I) kron (B+lam_B I)) = O(K^2 / damping) crosses 1/eps_fp32 at K=256,
        # enforcing lam >= gamma_fp32 * Tr(M) with gamma_fp32 = 2.5 * sqrt(K * eps_fp32) caps
        # kappa_eff <= 1 / (6.25 * K * eps_fp32) << 1/eps_fp32 for all K (0 in FP64).
        gamma_fp32 = (
            3.5 * math.sqrt(float(K) * 1.1920929e-7)
            if (self.fp32_kron_floor and dtype == torch.float32)
            else 0.0
        )
        rel_floor = max(sqrt_d / float(K), gamma_fp32)
        kk_mats = []
        kk_meta = []

        for l in range(L):
            A_l = A_raw[l]
            trA_full = A_l.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30)
            lam_A = (rel_floor * trA_full).clamp_min(1e-12).view(-1, 1, 1)
            kk_mats.append(A_l + lam_A * eye_K)
            kk_meta.append(("A", l, A_l.shape[0]))

        for l in range(1, L + 1):
            B_l = B_tilde[l]
            trB_full = B_l.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30)
            lam_B = (rel_floor * trB_full).clamp_min(1e-12).view(-1, 1, 1)
            kk_mats.append(B_l + lam_B * eye_K)
            kk_meta.append(("B", l, B_l.shape[0]))

        stacked = torch.cat(kk_mats, dim=0)
        # cholesky_ex never throws; escalating full-trace jitter + diagonal fallback guarantees 100% finite SPD L_all even at K=256!
        L_all, info = torch.linalg.cholesky_ex(stacked)
        bad = (info != 0) | (~torch.isfinite(L_all).flatten(1).all(dim=1))
        if bad.any():
            for j_scale in (0.05, 0.25, 1.0, 5.0):
                if not bad.any():
                    break
                tr_full = stacked[bad].diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
                stacked_fix = stacked[bad] + (j_scale * tr_full).view(-1, 1, 1) * eye_K
                L_fix, info_fix = torch.linalg.cholesky_ex(stacked_fix)
                L_all[bad] = L_fix
                info[bad] = info_fix
                bad = (info != 0) | (~torch.isfinite(L_all).flatten(1).all(dim=1))
            if bad.any():
                diag_d = stacked[bad].diagonal(dim1=-2, dim2=-1).clamp_min(1e-6)
                L_all[bad] = torch.diag_embed(torch.sqrt(diag_d))

        off = 0
        for kind, l, cnt in kk_meta:
            L_s = L_all[off : off + cnt]
            off += cnt
            if kind == "A":
                self.L_A[l] = L_s
            else:
                self.L_B[l] = L_s

        # Leaf B_tilde[0]: general SPD (D, V, V) — works for both categorical (1/V I_V) and continuous L^2 basis Grams!
        B0 = B_tilde[0]
        V = B0.shape[-1]
        eye_V = torch.eye(V, dtype=dtype, device=device).unsqueeze(0)
        trB0 = B0.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30) / float(V)
        lam_B0 = (sqrt_d * trB0).clamp_min(1e-12).view(-1, 1, 1)
        L_B0, info_b0 = torch.linalg.cholesky_ex(B0 + lam_B0 * eye_V)
        bad0 = (info_b0 != 0) | (~torch.isfinite(L_B0).flatten(1).all(dim=1))
        if bad0.any():
            for j_scale in (0.05, 0.25, 1.0):
                if not bad0.any():
                    break
                tr_full0 = B0[bad0].diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
                L_fix0, info_fix0 = torch.linalg.cholesky_ex(B0[bad0] + (j_scale * tr_full0).view(-1, 1, 1) * eye_V)
                L_B0[bad0] = L_fix0
                info_b0[bad0] = info_fix0
                bad0 = (info_b0 != 0) | (~torch.isfinite(L_B0).flatten(1).all(dim=1))
            if bad0.any():
                L_B0[bad0] = torch.diag_embed(torch.sqrt(B0[bad0].diagonal(dim1=-2, dim2=-1).clamp_min(1e-6)))
        self.L_B[0] = L_B0

        # Root A_raw[L] = (1/t_G) I_M -> diagonal Cholesky (always finite & strictly positive!)
        M = self.model.M
        eye_M = torch.eye(M, dtype=dtype, device=device).unsqueeze(0)
        A_r = torch.nan_to_num(A_raw[L], nan=1.0, posinf=1e6, neginf=0.0)
        trA_r = A_r.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12) / float(M)
        if M == 1:
            self.L_A[L] = torch.sqrt((A_r.clamp_min(0.0) + (sqrt_d * trA_r).clamp_min(1e-12).view(-1, 1, 1)))
        else:
            L_r, info_r = torch.linalg.cholesky_ex(A_r + (sqrt_d * trA_r).clamp_min(1e-12).view(-1, 1, 1) * eye_M)
            if (info_r != 0).any():
                L_r = torch.sqrt(trA_r.clamp_min(1e-12)).view(-1, 1, 1) * eye_M
            self.L_A[L] = L_r

    @torch.no_grad()
    def step(self, gram_info: Dict[str, object], data_grad_only: bool = False) -> float:
        A_unit: List[torch.Tensor] = gram_info["A_unit"]  # type: ignore
        A_inner: List[torch.Tensor] = gram_info["A_inner"]  # type: ignore
        B_tilde: List[torch.Tensor] = gram_info["B_tilde"]  # type: ignore
        grad_log_Z_num: Optional[List[torch.Tensor]] = gram_info.get("grad_log_Z_num")  # type: ignore
        old_log_Z = float(gram_info["log_Z"].item())  # type: ignore
        old_min_A_inner = float(gram_info.get("min_A_inner", 1.0))  # type: ignore

        params = self.model.all_weight_params()
        if self.lm_adaptive:
            if self._backup_params is None:
                self._backup_params = [p.data.clone() for p in params]
            else:
                for bp, p in zip(self._backup_params, params):
                    bp.copy_(p.data)

        # Division-free mode eliminates A_inner division completely, so A_inner -> 0 on dead border
        # pixels is numerically harmless; only enforce hard A_inner floor when dividing by A_inner.
        use_div_free = data_grad_only and (grad_log_Z_num is not None)
        eff_a_floor = 0.0 if use_div_free else max(1e-15, min(self.a_inner_floor, 0.1 * max(old_min_A_inner, 1e-12)))
        max_attempts = (self.max_lm_retries + 1) if self.lm_adaptive else 1

        for attempt in range(max_attempts):
            if attempt > 0 or self.step_count % self.t_chol == 0 or self.L_A[0] is None:
                self._refresh_cholesky(A_unit, B_tilde, damping_override=self.cur_damping)

            directions: List[torch.Tensor] = []
            quad_form = 0.0
            dir_finite = True
            fail_kind = ""

            for l, p in enumerate(params):
                g = p.grad
                if g is None:
                    directions.append(torch.zeros_like(p))
                    continue
                if not torch.isfinite(g).all():
                    dir_finite = False
                    fail_kind = "grad"
                    break

                LA = self.L_A[l]
                LB = self.L_B[l]
                inner_l = A_inner[l].view(-1, 1, 1)

                if use_div_free:
                    # Exact Division-Free Trace-1 Natural Gradient:
                    # d_l = (1/4) (A_unit + lam_A I)^{-1} (A_inner * g_data + 2 A_unit W B_tilde) (B_tilde + lam_B I)^{-1}
                    g_scaled = inner_l * g + grad_log_Z_num[l]  # type: ignore
                    tmp = _chol_solve_fast(LA, g_scaled)  # type: ignore
                    d_l = 0.25 * _chol_solve_fast(LB, tmp.transpose(-1, -2)).transpose(-1, -2)  # type: ignore
                    # Optional isotropic shrinkage toward uniform/non-degenerate sphere (matches AdamW weight_decay / PyJuice pseudocount)
                    if self.weight_decay > 0.0:
                        d_l = d_l + self.weight_decay * (p.data - p.data.mean(dim=(-2, -1), keepdim=True))
                    g_tot_est = g + grad_log_Z_num[l] / inner_l.clamp_min(1e-7)  # type: ignore
                    quad_form += float((g_tot_est * d_l).sum().clamp_min(0.0).item())
                else:
                    if self.momentum > 0.0 and attempt == 0:
                        if self.vel[l] is None:
                            self.vel[l] = g.clone()
                        else:
                            self.vel[l].mul_(self.momentum).add_(g, alpha=1.0 - self.momentum)  # type: ignore
                        g_use = self.vel[l] / (1.0 - self.momentum ** (self.step_count + 1))  # type: ignore
                    elif self.momentum > 0.0 and self.vel[l] is not None:
                        g_use = self.vel[l] / (1.0 - self.momentum ** (self.step_count + 1))  # type: ignore
                    else:
                        g_use = g

                    tmp = _chol_solve_fast(LA, g_use)  # type: ignore
                    d_l = (0.25 * inner_l) * _chol_solve_fast(LB, tmp.transpose(-1, -2)).transpose(-1, -2)  # type: ignore
                    quad_form += float((g_use * d_l).sum().clamp_min(0.0).item())

                if not torch.isfinite(d_l).all():
                    dir_finite = False
                    fail_kind = "dir"
                    break

                # Tangent projection onto Frobenius sphere
                w = p.data
                dot = (d_l * w).flatten(1).sum(dim=1).view(-1, 1, 1)
                d_l = d_l - dot * w
                directions.append(d_l)

            if not dir_finite:
                self.lm_rejects += 1
                self.rej_counts[fail_kind or "dir"] += 1
                self.cur_damping = min(self.max_damping, max(self.cur_damping * self.lm_inc, 1e-4))
                continue

            trial_kl = self.kl_clip * (0.25 ** attempt)
            if self.kl_clip > 0.0:
                q_eff = self.model.exact_full_fisher_quadform(directions) if self.use_jvp_tr else quad_form
                # If deep FP32 JVP overflows (e.g. L=10, K=256), fall back to conservative Cauchy-Schwarz upper bound (L+1)*quad_form
                if (not math.isfinite(q_eff)) or (q_eff <= 1e-30):
                    if math.isfinite(quad_form) and quad_form > 1e-30:
                        q_eff = float(self.model.L + 1) * quad_form
                    else:
                        self.lm_rejects += 1
                        self.rej_counts["quad"] += 1
                        self.cur_damping = min(self.max_damping, max(self.cur_damping * self.lm_inc, 1e-4))
                        continue
                eff_lr = min(self.lr * (0.5 ** attempt), math.sqrt(2.0 * trial_kl / q_eff))
            else:
                eff_lr = self.lr * (0.5 ** attempt)

            for p, d_l in zip(params, directions):
                p.data.add_(d_l, alpha=-eff_lr)
                norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
                p.data.div_(norms.view(-1, 1, 1))

            if not self.lm_adaptive:
                self.step_count += 1
                return eff_lr

            # Verify trial point via exact Gram pass (zero wasted compute: cached for next step on accept!)
            gram_new = self.model.forward_gram_and_adjoints(use_autograd=False)
            new_log_Z = float(gram_new["log_Z"].item())  # type: ignore
            new_min_A = float(gram_new["min_A_inner"])  # type: ignore
            new_min_tG = float(gram_new["min_t_G"])  # type: ignore
            new_min_tB = float(gram_new["min_t_B"])  # type: ignore
            # Relative floor prevents deadlock if a sparse pixel legitimately has small t_G/t_B/A_inner
            old_min_tG = float(gram_info.get("min_t_G", 1.0))  # type: ignore
            old_min_tB = float(gram_info.get("min_t_B", 1.0))  # type: ignore
            eff_tG_floor = max(1e-24, min(self.t_g_floor, 0.1 * old_min_tG))
            eff_tB_floor = max(1e-24, min(self.t_g_floor, 0.1 * old_min_tB))
            eff_max_logz_jump = max(self.max_logz_jump, 0.5 * float(self.model.D))
            ok_lz = math.isfinite(new_log_Z) and (abs(new_log_Z - old_log_Z) <= eff_max_logz_jump)
            ok_minA = math.isfinite(new_min_A) and (new_min_A >= eff_a_floor)
            ok_minT = (
                (math.isfinite(new_min_tG) and math.isfinite(new_min_tB) and (new_min_tG > 1e-18) and (new_min_tB > 1e-18))
                if use_div_free
                else ((new_min_tG >= eff_tG_floor) and (new_min_tB >= eff_tB_floor))
            )
            step_ok = ok_lz and ok_minA and ok_minT
            if step_ok:
                self.cached_gram_info = gram_new
                self.cur_damping = max(self.damping, self.cur_damping * self.lm_dec)
                self.step_count += 1
                return eff_lr

            # Rollback trial weights & escalate LM damping
            for p, bp in zip(params, self._backup_params):  # type: ignore
                p.data.copy_(bp)
            self.lm_rejects += 1
            if not ok_lz:
                self.rej_counts["logz"] += 1
            elif not ok_minA:
                self.rej_counts["minA"] += 1
            else:
                self.rej_counts["minT"] += 1
            self.cur_damping = min(self.max_damping, max(self.cur_damping * self.lm_inc, 1e-4))

        # All LM retries rejected: safely stay at previous weights
        self.cached_gram_info = gram_info
        self.lm_skips += 1
        self.step_count += 1
        return 0.0


class CholeskyAGFAdamOptimizer:
    """Zero-eigh Canonical Cholesky-Whitened AGF-Adam.

    Uses unique positive-diagonal Cholesky factors L_A, L_B to perform exact isometric
    Fisher whitening g_white = (1/2) L_A^{-1} g L_B^{-T} with ZERO eigh sign-flip or
    degenerate-subspace discontinuities, runs Fisher-clipped Adam in the whitened metric,
    and maps back via d = (1/2) L_A^{-T} step_white L_B^{-1} + sphere retraction.
    """

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.03,
        betas: Tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        damping: float = 1e-3,
        t_chol: int = 1,
        grad_clip_norm: float = 5.0,
        kl_clip: float = 0.05,
        use_jvp_tr: bool = True,
    ) -> None:
        self.model = model
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.damping = damping
        self.t_chol = t_chol
        self.grad_clip_norm = grad_clip_norm
        self.kl_clip = kl_clip
        self.use_jvp_tr = use_jvp_tr
        self.step_count = 0

        self._chol_helper = ExactKFSCholeskyOptimizer(model, damping=damping, t_chol=t_chol)
        self.m1: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.v2: List[Optional[torch.Tensor]] = [None] * (model.L + 1)

    @torch.no_grad()
    def step(self, gram_info: Dict[str, object]) -> None:
        A_unit: List[torch.Tensor] = gram_info["A_unit"]  # type: ignore
        A_inner: List[torch.Tensor] = gram_info["A_inner"]  # type: ignore
        B_tilde: List[torch.Tensor] = gram_info["B_tilde"]  # type: ignore

        if self.step_count % self.t_chol == 0 or self._chol_helper.L_A[0] is None:
            self._chol_helper._refresh_cholesky(A_unit, B_tilde)

        self.step_count += 1
        bc1 = 1.0 - self.beta1 ** self.step_count
        bc2 = 1.0 - self.beta2 ** self.step_count

        params = self.model.all_weight_params()
        directions: List[torch.Tensor] = []

        for l, p in enumerate(params):
            g = p.grad
            if g is None:
                directions.append(torch.zeros_like(p))
                continue
            LA = self._chol_helper.L_A[l]
            LB = self._chol_helper.L_B[l]
            sqrt_inner = torch.sqrt(A_inner[l].clamp_min(1e-30)).view(-1, 1, 1)

            # Exact Fisher whitening: g_white = 0.5 * sqrt(inner) * L_A_unit^{-1} g L_B^{-T}
            tmp = torch.linalg.solve_triangular(LA, g, upper=False)  # type: ignore
            g_white = (0.5 * sqrt_inner) * torch.linalg.solve_triangular(LB, tmp.transpose(-1, -2), upper=False).transpose(-1, -2)  # type: ignore

            if self.grad_clip_norm > 0.0:
                gnorm = g_white.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
                g_white = g_white * (self.grad_clip_norm / gnorm).clamp_max(1.0)

            if self.m1[l] is None:
                self.m1[l] = torch.zeros_like(g_white)
                self.v2[l] = torch.zeros_like(g_white)
            self.m1[l].mul_(self.beta1).add_(g_white, alpha=1.0 - self.beta1)  # type: ignore
            self.v2[l].mul_(self.beta2).addcmul_(g_white, g_white, value=1.0 - self.beta2)  # type: ignore

            step_white = (self.m1[l] / bc1) / ((self.v2[l] / bc2).sqrt() + self.eps)  # type: ignore

            # Map back to parameter space: d_l = 0.5 * sqrt(inner) * L_A_unit^{-T} step_white L_B^{-1}
            tmp2 = torch.linalg.solve_triangular(LA.transpose(-1, -2), step_white, upper=True)  # type: ignore
            d_l = (0.5 * sqrt_inner) * torch.linalg.solve_triangular(LB.transpose(-1, -2), tmp2.transpose(-1, -2), upper=True).transpose(-1, -2)  # type: ignore

            w = p.data
            dot = (d_l * w).flatten(1).sum(dim=1).view(-1, 1, 1)
            d_l = d_l - dot * w
            directions.append(d_l)

        eff_lr = self.lr
        if self.kl_clip > 0.0 and self.use_jvp_tr:
            q_eff = self.model.exact_full_fisher_quadform(directions)
            if q_eff > 1e-30:
                eff_lr = min(self.lr, math.sqrt(2.0 * self.kl_clip / q_eff))

        for p, d_l in zip(params, directions):
            p.data.add_(d_l, alpha=-eff_lr)
            norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(norms.view(-1, 1, 1))


class DiagAGFAdamOptimizer:
    """Zero-eigh O(K^2) Exact Diagonal Fisher Preconditioner + Adam + Frobenius Sphere Retraction."""

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.03,
        betas: Tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        damping: float = 1e-3,
        grad_clip_norm: float = 5.0,
    ) -> None:
        self.model = model
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.damping = damping
        self.grad_clip_norm = grad_clip_norm
        self.step_count = 0
        self.m1: List[Optional[torch.Tensor]] = [None] * (model.L + 1)
        self.v2: List[Optional[torch.Tensor]] = [None] * (model.L + 1)

    @torch.no_grad()
    def step(self, gram_info: Dict[str, object]) -> None:
        A_unit: List[torch.Tensor] = gram_info["A_unit"]  # type: ignore
        A_inner: List[torch.Tensor] = gram_info["A_inner"]  # type: ignore
        B_tilde: List[torch.Tensor] = gram_info["B_tilde"]  # type: ignore
        self.step_count += 1
        bc1 = 1.0 - self.beta1 ** self.step_count
        bc2 = 1.0 - self.beta2 ** self.step_count

        for l, p in enumerate(self.model.all_weight_params()):
            g = p.grad
            if g is None:
                continue
            dA = A_unit[l].diagonal(dim1=-2, dim2=-1).clamp_min(0.0)
            dB = B_tilde[l].diagonal(dim1=-2, dim2=-1).clamp_min(0.0)
            sqrt_inner = torch.sqrt(A_inner[l].clamp_min(1e-30)).view(-1, 1, 1)
            diag_F = 4.0 * dA.unsqueeze(-1) * dB.unsqueeze(-2)
            mean_F = diag_F.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
            inv_sqrt_F = sqrt_inner * torch.rsqrt(torch.maximum(diag_F + self.damping * mean_F, 1e-30 * mean_F))

            # Exact diagonal Fisher preconditioner (replaces noisy empirical v2 in Adam with exact deterministic diag(F)!):
            # step = (m1 / bc1) / sqrt(diag_F + damping * mean_F)
            if self.m1[l] is None:
                self.m1[l] = torch.zeros_like(g)
            self.m1[l].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)  # type: ignore
            m_hat = self.m1[l] / bc1  # type: ignore
            d_l = m_hat * inv_sqrt_F
            if self.grad_clip_norm > 0.0:
                dnorm = d_l.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
                d_l = d_l * (self.grad_clip_norm / dnorm).clamp_max(1.0)
            w = p.data
            dot = (d_l * w).flatten(1).sum(dim=1).view(-1, 1, 1)
            d_l = d_l - dot * w
            p.data.add_(d_l, alpha=-self.lr)
            norms = p.data.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.data.div_(norms.view(-1, 1, 1))


class SphereAdamWOptimizer:
    """Confound-free Sphere-Retracted AdamW baseline (Veto-1a)."""

    def __init__(
        self,
        model: SquaredTreePC,
        lr: float = 0.03,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.model = model
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    @torch.no_grad()
    def step(self) -> None:
        # Tangent-project gradient onto Frobenius sphere before AdamW step
        for p in self.model.all_weight_params():
            if p.grad is not None:
                w = p.data
                dot = (p.grad * w).flatten(1).sum(dim=1).view(-1, 1, 1)
                p.grad.sub_(dot * w)
        self.opt.step()
        self.model.project_sphere_()
