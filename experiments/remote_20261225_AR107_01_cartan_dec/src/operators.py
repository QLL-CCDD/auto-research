"""Cartan-DEC and matched-parameter baseline neural PDE operators (strict FP32)."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_strict_fp32() -> None:
    """Enforce global G12 strict FP32 (no TF32, no bf16/fp16)."""
    torch.set_default_dtype(torch.float32)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def scatter_add_2d(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = src.new_zeros((dim_size, src.shape[1]))
    out.index_add_(0, index, src)
    return out


def scatter_add_1d(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = src.new_zeros((dim_size,))
    out.index_add_(0, index, src)
    return out


def apply_hodge_diffusion(
    x: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    h1: torch.Tensor,
) -> torch.Tensor:
    """Exact sparse d_0^T diag(h1) d_0 x in O(|E|*C). Strictly symmetric PSD for h1 >= 0."""
    diff = x[edge_dst] - x[edge_src]
    weighted = h1.unsqueeze(-1) * diff
    out = x.new_zeros(x.shape)
    out.index_add_(0, edge_dst, weighted)
    out.index_add_(0, edge_src, -weighted)
    return out


def apply_skew_advection(
    x: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    phi: torch.Tensor,
) -> torch.Tensor:
    """Exact sparse A_skew(phi) x = 0.5*(d_0^T diag(phi) |d_0| - |d_0|^T diag(phi) d_0) x.

    For edge e=(i->j): contributes -phi_e * x_j to row i, and +phi_e * x_i to row j.
    Guarantees <u, A_skew(phi) u> == 0 identically for all u, phi.
    """
    p = phi.unsqueeze(-1)
    out = x.new_zeros(x.shape)
    out.index_add_(0, edge_src, -p * x[edge_dst])
    out.index_add_(0, edge_dst, p * x[edge_src])
    return out


def apply_d1_transpose(
    psi: torch.Tensor,
    d1_rows: torch.Tensor,
    d1_cols: torch.Tensor,
    d1_vals: torch.Tensor,
    n_e: int,
) -> torch.Tensor:
    """Compute 1-cochain phi_curl = d_1^T psi (exact divergence-free: d_0^T d_1^T psi == 0)."""
    contrib = psi[d1_rows] * d1_vals
    return scatter_add_1d(contrib, d1_cols, n_e)


def apply_d1(
    phi: torch.Tensor,
    d1_rows: torch.Tensor,
    d1_cols: torch.Tensor,
    d1_vals: torch.Tensor,
    n_f: int,
) -> torch.Tensor:
    """Compute 2-cochain curl = d_1 phi (invariant under edge flips S_1)."""
    contrib = phi[d1_cols] * d1_vals
    return scatter_add_1d(contrib, d1_rows, n_f)


def whitney_reconstruct_torch(
    v_e: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_unit: torch.Tensor,
    whitney_pinv: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct SO(2)-equivariant vertex velocity from 1-cochain v_e.

    Under edge flip e -> -e: v_e -> -v_e and edge_unit -> -edge_unit, product invariant!
    """
    n_v = whitney_pinv.shape[0]
    rhs = v_e.new_zeros((n_v, 2))
    vec_contrib = v_e.unsqueeze(-1) * edge_unit
    rhs.index_add_(0, edge_src, vec_contrib)
    rhs.index_add_(0, edge_dst, vec_contrib)
    return torch.einsum("nij,nj->ni", whitney_pinv, rhs)


class CartanDECLayer(nn.Module):
    """Single Cartan-DEC layer with S1/S2-equivariant 2-cochain psi and D_theta^{-1} M_theta W_spd.

    Strictly nested with RHMP when mode='rhmp' or force_zero_phi=True.
    Supported modes:
      - 'cartan_dec': full S1/S2-equivariant Hodge curl d1^T psi + gamma*phi_harm + skew + upwind
      - 'rhmp': pure symmetric Hodge diffusion (phi=0)
      - 'fixed_bc_upwind': RHMP + Fixed-BC-Upwind (psi=0, phi = gamma*phi_harm)
      - 'coordfree_upwind_fvm_gnn': 1-line antisymmetric edge flux upwind FVM-GNN (zero d1^T psi)
      - 'no_upwind': Hodge curl + skew advection without upwind stabilization (alpha=0)
      - 'upwind_only': Hodge curl + flow-aligned SPD upwind without skew advection
    """

    def __init__(
        self,
        hidden_dim: int,
        edge_feat_dim: int,
        face_feat_dim: int,
        mode: str = "cartan_dec",
    ) -> None:
        super().__init__()
        valid = ("cartan_dec", "rhmp", "fixed_bc_upwind", "coordfree_upwind_fvm_gnn", "no_upwind", "upwind_only")
        assert mode in valid, f"Unknown mode: {mode}"
        self.mode = mode
        self.hidden_dim = hidden_dim

        # SPD channel mixing W_spd = L @ L^T / (||L||_F^2 / C + 1) >= 0 (strictly accretive)
        init_l = torch.eye(hidden_dim) * 0.7 + 0.05 * torch.randn(hidden_dim, hidden_dim)
        self.w_spd_l = nn.Parameter(init_l)
        self.raw_dt = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5 in (0, 1)

        self.norm = nn.LayerNorm(hidden_dim)
        self.op_norm = nn.LayerNorm(hidden_dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Fused orientation-invariant edge trunk (S1, S2 invariant) -> fast <=1.25x RHMP wall-clock
        edge_in = 2 * hidden_dim + edge_feat_dim
        if mode == "rhmp":
            self.h1_mlp = nn.Sequential(
                nn.Linear(edge_in, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
        else:
            self.curl_rank = 8
            out_ch = 2 if mode in ("fixed_bc_upwind", "coordfree_upwind_fvm_gnn") else (3 + self.curl_rank)
            self.edge_trunk = nn.Sequential(
                nn.Linear(edge_in, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, out_ch),
            )
            self.gamma_harm = nn.Parameter(torch.tensor(1.0))
            if mode == "coordfree_upwind_fvm_gnn":
                # Unconstrained 1-line antisymmetric edge flux (zero d1^T psi)
                self.edge_flux_mlp = nn.Sequential(
                    nn.Linear(2 * hidden_dim + edge_feat_dim + 1, hidden_dim // 2),
                    nn.SiLU(),
                    nn.Linear(hidden_dim // 2, 1),
                )
            elif mode != "fixed_bc_upwind":
                # P0 Patch #1: Exact S1 & S2 dual-equivariant bounded 2-cochain psi:
                # psi = beta_curl * tanh(h_theta(inv_face) * (d1(g_theta(inv_edge) . d0(X W_g)) + d1(r_theta * phi_harm)))
                # Odd tanh preserves exact S2 equivariance while eliminating cubic blowup!
                self.w_g_proj = nn.Linear(hidden_dim, self.curl_rank, bias=False)
                self.h_face_mlp = nn.Sequential(
                    nn.Linear(hidden_dim + face_feat_dim, hidden_dim // 2),
                    nn.SiLU(),
                    nn.Linear(hidden_dim // 2, 1),
                )
                self.beta_curl = nn.Parameter(torch.tensor(0.2))

    def spd_matrix(self) -> torch.Tensor:
        """Return bounded symmetric PSD matrix W_spd >= 0 with mean eigenvalue < 1."""
        denom = (self.w_spd_l.pow(2).sum() / self.hidden_dim) + 1.0
        return (self.w_spd_l @ self.w_spd_l.t()) / denom

    def compute_edge_operators(
        self,
        x: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Return (h1, phi, alpha, psi) on edges/faces."""
        es, ed = batch["edge_src"], batch["edge_dst"]
        xn = self.op_norm(x)
        e_sym = torch.cat([xn[es] + xn[ed], (xn[es] - xn[ed]).abs(), batch["edge_feat"]], dim=-1)

        n_e = es.shape[0]
        if self.mode == "rhmp":
            h1 = F.softplus(self.h1_mlp(e_sym)).squeeze(-1) + 1e-4
            zeros = x.new_zeros((n_e,))
            return h1, zeros, zeros, None

        e_out = self.edge_trunk(e_sym)
        h1 = F.softplus(e_out[:, 0]) + 1e-4
        if self.mode == "no_upwind":
            alpha = x.new_zeros((n_e,))
        else:
            alpha = torch.sigmoid(e_out[:, 1])

        if self.mode == "fixed_bc_upwind":
            phi = self.gamma_harm * batch["phi_harm"]
            return h1, phi, alpha, None

        if self.mode == "coordfree_upwind_fvm_gnn":
            phi_h = batch["phi_harm"].unsqueeze(-1)
            f_ij = self.edge_flux_mlp(torch.cat([xn[es], xn[ed], batch["edge_feat"], phi_h], dim=-1))
            f_ji = self.edge_flux_mlp(torch.cat([xn[ed], xn[es], batch["edge_feat"], -phi_h], dim=-1))
            phi = torch.tanh(0.5 * (f_ij - f_ji).squeeze(-1)) * 2.0 + self.gamma_harm * batch["phi_harm"]
            return h1, phi, alpha, None

        # Exact S1/S2 dual-equivariant bounded 2-cochain psi -> exact divergence-free d1^T psi
        n_f = batch["face_feat"].shape[0]
        r_w = torch.tanh(e_out[:, 2])
        g_w = torch.tanh(e_out[:, 3 : 3 + self.curl_rank])
        xg = self.w_g_proj(xn)
        d0_xg = xg[ed] - xg[es]
        omega_1 = (g_w * d0_xg).sum(dim=-1) / math.sqrt(self.curl_rank) + r_w * batch["phi_harm"]
        curl_omega = apply_d1(omega_1, batch["d1_rows"], batch["d1_cols"], batch["d1_vals"], n_f)
        x_face = scatter_add_2d(xn[batch["fv_v"]], batch["fv_f"], n_f) / batch["face_deg"].unsqueeze(-1)
        h_f = torch.tanh(self.h_face_mlp(torch.cat([x_face, batch["face_feat"]], dim=-1)).squeeze(-1))
        # Odd tanh preserves exact S2 equivariance while guaranteeing |psi| <= |beta_curl|
        psi = self.beta_curl * torch.tanh(h_f * curl_omega)
        phi_curl = apply_d1_transpose(
            psi, batch["d1_rows"], batch["d1_cols"], batch["d1_vals"], n_e
        )
        phi = phi_curl + self.gamma_harm * batch["phi_harm"]
        return h1, phi, alpha, psi

    def forward(
        self,
        x: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        force_zero_phi: bool = False,
        n_substeps: int = 1,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        es, ed = batch["edge_src"], batch["edge_dst"]
        n_v = x.shape[0]
        # Compute stationary layer operator (H1, phi, alpha, D_theta) once per layer
        # and iterate n_substeps accretive pseudo-time relaxation sweeps (cuts wall-clock to <=1.3x RHMP).
        h1, phi, alpha, psi = self.compute_edge_operators(x, batch)
        if force_zero_phi:
            phi = torch.zeros_like(phi)

        if self.mode == "rhmp" or force_zero_phi:
            sym_w = h1
            use_skew = False
        else:
            sym_w = h1 + 0.5 * alpha * phi.abs()
            use_skew = self.mode != "upwind_only"

        d_diag = x.new_zeros((n_v,))
        d_diag.index_add_(0, es, sym_w)
        d_diag.index_add_(0, ed, sym_w)
        d_diag = d_diag + 1e-4
        inv_d = (1.0 / d_diag).unsqueeze(-1)

        w_spd = self.spd_matrix()
        dt = torch.sigmoid(self.raw_dt)

        for _ in range(n_substeps):
            m_x = apply_hodge_diffusion(x, es, ed, sym_w)
            if use_skew:
                m_x = m_x - 0.5 * apply_skew_advection(x, es, ed, phi)
            x_pde = x - dt * (m_x @ w_spd) * inv_d
            x = x_pde + self.node_mlp(self.norm(x_pde))

        aux = {"h1": h1, "phi": phi, "alpha": alpha, "d_diag": d_diag, "w_spd": w_spd}
        if psi is not None:
            aux["psi"] = psi
        return x, aux


class CochainPDESolver(nn.Module):
    """Unified DEC solver supporting Cartan-DEC, RHMP, and Veto-1b ablations."""

    def __init__(
        self,
        node_in_dim: int,
        edge_feat_dim: int,
        face_feat_dim: int,
        hidden_dim: int = 80,
        n_layers: int = 6,
        out_scalar_dim: int = 1,
        predict_velocity: bool = False,
        mode: str = "cartan_dec",
        n_substeps: int = 1,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.predict_velocity = predict_velocity
        self.out_scalar_dim = out_scalar_dim
        self.n_substeps = n_substeps
        self.encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [
                CartanDECLayer(hidden_dim, edge_feat_dim, face_feat_dim, mode=mode)
                for _ in range(n_layers)
            ]
        )
        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_scalar_dim),
        )
        if predict_velocity:
            # P0 Patch #1 + #3: S1/S2-equivariant bounded 1-cochain velocity + unit-edge Whitney LSQ
            self.vel_norm = nn.LayerNorm(hidden_dim)
            self.vel_q_head = nn.Linear(hidden_dim, 1)
            self.vel_curl_rank = 8
            self.vel_w_g = nn.Linear(hidden_dim, self.vel_curl_rank, bias=False)
            self.vel_edge_trunk = nn.Sequential(
                nn.Linear(2 * hidden_dim + edge_feat_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 2 + self.vel_curl_rank),
            )
            self.vel_h_face = nn.Sequential(
                nn.Linear(hidden_dim + face_feat_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.vel_curl_scale = nn.Parameter(torch.tensor(0.5))
            self.vel_harm_scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        force_zero_phi: bool = False,
        return_aux: bool = False,
    ):
        x = self.encoder(batch["node_feat"])
        aux_last = {}
        for layer in self.layers:
            x, aux_last = layer(x, batch, force_zero_phi=force_zero_phi, n_substeps=self.n_substeps)

        scalars = self.scalar_head(x)
        if not self.predict_velocity:
            return (scalars, aux_last) if return_aux else scalars

        es, ed = batch["edge_src"], batch["edge_dst"]
        n_e = es.shape[0]
        n_f = batch["face_feat"].shape[0]
        xn = self.vel_norm(x)
        q_v = self.vel_q_head(xn).squeeze(-1)
        d0_q = q_v[ed] - q_v[es]
        e_sym = torch.cat([xn[es] + xn[ed], (xn[es] - xn[ed]).abs(), batch["edge_feat"]], dim=-1)
        ve_out = self.vel_edge_trunk(e_sym)
        mod_h = ve_out[:, 0]
        r_vel = torch.tanh(ve_out[:, 1])
        g_vel = torch.tanh(ve_out[:, 2 : 2 + self.vel_curl_rank])
        xg = self.vel_w_g(xn)
        vel_omega = (g_vel * (xg[ed] - xg[es])).sum(dim=-1) / math.sqrt(self.vel_curl_rank) + r_vel * batch["phi_harm"]
        vel_curl = apply_d1(vel_omega, batch["d1_rows"], batch["d1_cols"], batch["d1_vals"], n_f)
        x_face = scatter_add_2d(xn[batch["fv_v"]], batch["fv_f"], n_f) / batch["face_deg"].unsqueeze(-1)
        h_f = torch.tanh(self.vel_h_face(torch.cat([x_face, batch["face_feat"]], dim=-1)).squeeze(-1))
        psi_v = self.vel_curl_scale * torch.tanh(h_f * vel_curl)
        curl_psi = apply_d1_transpose(
            psi_v, batch["d1_rows"], batch["d1_cols"], batch["d1_vals"], n_e
        )
        u_scale = batch.get("u_inf_mag", x.new_ones(()))
        v_e = d0_q + curl_psi + (self.vel_harm_scale + mod_h) * batch["phi_harm"] * u_scale
        vel = whitney_reconstruct_torch(
            v_e, es, ed, batch["edge_unit"], batch["whitney_pinv"]
        )
        out = torch.cat([vel, scalars], dim=-1)
        return (out, aux_last) if return_aux else out


class CoordFreeAsymGNN(nn.Module):
    """Veto-1a: Unconstrained asymmetric edge-MLP GNN with identical coordinate-free inputs."""

    def __init__(
        self,
        node_in_dim: int,
        edge_feat_dim: int,
        face_feat_dim: int,
        hidden_dim: int = 80,
        n_layers: int = 6,
        out_scalar_dim: int = 1,
        predict_velocity: bool = False,
        n_substeps: int = 1,
    ) -> None:
        super().__init__()
        self.predict_velocity = predict_velocity
        self.n_substeps = n_substeps
        self.encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.msg_mlps = nn.ModuleList()
        self.upd_mlps = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.msg_mlps.append(
                nn.Sequential(
                    nn.Linear(3 * hidden_dim + edge_feat_dim + 1, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            )
            self.upd_mlps.append(nn.Linear(2 * hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_scalar_dim),
        )
        if predict_velocity:
            self.vel_q_head = nn.Linear(hidden_dim, 1)
            self.vel_edge_asym = nn.Sequential(
                nn.Linear(2 * hidden_dim + edge_feat_dim + 1, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.vel_harm_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, batch: Dict[str, torch.Tensor]):
        x = self.encoder(batch["node_feat"])
        es, ed = batch["edge_src"], batch["edge_dst"]
        ef = batch["edge_feat"]
        phi_h = batch["phi_harm"].unsqueeze(-1)
        inv_deg = batch["inv_deg"].unsqueeze(-1)
        n_v = x.shape[0]

        for msg_mlp, upd_mlp, norm in zip(self.msg_mlps, self.upd_mlps, self.norms):
            for _ in range(self.n_substeps):
                # Directed half-edges (i->j with +phi_h) and (j->i with -phi_h): edge-flip invariant!
                m_ij = msg_mlp(torch.cat([x[es], x[ed], x[ed] - x[es], ef, phi_h], dim=-1))
                m_ji = msg_mlp(torch.cat([x[ed], x[es], x[es] - x[ed], ef, -phi_h], dim=-1))
                agg = x.new_zeros((n_v, x.shape[1]))
                agg.index_add_(0, ed, m_ij)
                agg.index_add_(0, es, m_ji)
                agg = inv_deg * agg
                x = x + F.silu(norm(upd_mlp(torch.cat([x, agg], dim=-1))))

        scalars = self.scalar_head(x)
        if not self.predict_velocity:
            return scalars

        q_v = self.vel_q_head(x).squeeze(-1)
        d0_q = q_v[ed] - q_v[es]
        a_ij = self.vel_edge_asym(torch.cat([x[es], x[ed], ef, phi_h], dim=-1))
        a_ji = self.vel_edge_asym(torch.cat([x[ed], x[es], ef, -phi_h], dim=-1))
        u_scale = batch.get("u_inf_mag", x.new_ones(()))
        v_e = d0_q + 0.5 * (a_ij - a_ji).squeeze(-1) + self.vel_harm_scale * batch["phi_harm"] * u_scale
        vel = whitney_reconstruct_torch(
            v_e, es, ed, batch["edge_unit"], batch["whitney_pinv"]
        )
        return torch.cat([vel, scalars], dim=-1)


class GraFINSStyleGNN(nn.Module):
    """GraFINS-style global-freestream coordinate-free baseline (OpenReview:Td87itrJu6).

    Uses boundary-referenced features aligned to single global freestream vector d_inflow
    plus multiscale anchor distances; rotates predicted freestream-frame velocity back to lab frame.
    """

    def __init__(
        self,
        grafins_node_dim: int,
        edge_feat_dim: int,
        hidden_dim: int = 80,
        n_layers: int = 6,
        out_scalar_dim: int = 1,
        predict_velocity: bool = False,
        n_substeps: int = 1,
    ) -> None:
        super().__init__()
        self.predict_velocity = predict_velocity
        self.n_substeps = n_substeps
        self.encoder = nn.Sequential(
            nn.Linear(grafins_node_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.msg_mlps = nn.ModuleList()
        self.upd_mlps = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.msg_mlps.append(
                nn.Sequential(
                    nn.Linear(3 * hidden_dim + edge_feat_dim + 2, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            )
            self.upd_mlps.append(nn.Linear(2 * hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))
        out_dim = out_scalar_dim + (2 if predict_velocity else 0)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, batch: Dict[str, torch.Tensor]):
        x = self.encoder(batch["grafins_node_feat"])
        es, ed = batch["edge_src"], batch["edge_dst"]
        ef = batch["edge_feat"]
        # Global freestream projections of edge vector (dx.d_inflow, dx.d_perp)
        eg = batch["grafins_edge_proj"]
        inv_deg = batch["inv_deg"].unsqueeze(-1)
        n_v = x.shape[0]

        for msg_mlp, upd_mlp, norm in zip(self.msg_mlps, self.upd_mlps, self.norms):
            for _ in range(self.n_substeps):
                m_ij = msg_mlp(torch.cat([x[es], x[ed], x[ed] - x[es], ef, eg], dim=-1))
                m_ji = msg_mlp(torch.cat([x[ed], x[es], x[es] - x[ed], ef, -eg], dim=-1))
                agg = x.new_zeros((n_v, x.shape[1]))
                agg.index_add_(0, ed, m_ij)
                agg.index_add_(0, es, m_ji)
                agg = inv_deg * agg
                x = x + F.silu(norm(upd_mlp(torch.cat([x, agg], dim=-1))))

        raw = self.head(x)
        if not self.predict_velocity:
            return raw
        # Rotate (u_parallel, u_perp) from global freestream frame back to lab frame
        u_par = raw[:, 0:1]
        u_perp = raw[:, 1:2]
        d_in = batch["d_inflow"]  # (2,)
        d_perp = torch.stack([-d_in[1], d_in[0]])
        vel = u_par * d_in.unsqueeze(0) + u_perp * d_perp.unsqueeze(0)
        return torch.cat([vel, raw[:, 2:]], dim=-1)


class PhysicsAttentionBlock(nn.Module):
    """Transolver (ICML 2024) Physics-Attention block with M slices, O(N*M*C)."""

    def __init__(self, dim: int, n_heads: int = 4, n_slices: int = 32) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_slices = n_slices
        self.norm1 = nn.LayerNorm(dim)
        self.in_proj_x = nn.Linear(dim, dim)
        self.in_proj_fx = nn.Linear(dim, dim)
        self.slice_proj = nn.Linear(self.head_dim, n_slices)
        self.temp = nn.Parameter(torch.ones(1, n_heads, 1, 1) * 0.5)
        self.qkv = nn.Linear(self.head_dim, 3 * self.head_dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C)
        n, c = x.shape
        h = self.norm1(x)
        hx = self.in_proj_x(h).view(n, self.n_heads, self.head_dim)
        fx = self.in_proj_fx(h).view(n, self.n_heads, self.head_dim)
        temp = torch.clamp(self.temp, min=0.1, max=5.0)
        # slice_w: (N, H, M)
        logits = self.slice_proj(hx) / temp.squeeze(0).transpose(0, 1)
        w = F.softmax(logits, dim=-1)
        # Slice tokens: (H, M, D); w has shape (N, H, M) -> w.sum(dim=0) is (H, M)
        w_sum = w.sum(dim=0).unsqueeze(-1) + 1e-5  # (H, M, 1)
        tokens = torch.einsum("nhm,nhd->hmd", w, fx) / w_sum
        qkv = self.qkv(tokens).chunk(3, dim=-1)
        q, k, v = qkv
        attn = F.softmax(torch.einsum("hmd,hnd->hmn", q, k) / math.sqrt(self.head_dim), dim=-1)
        out_tokens = torch.einsum("hmn,hnd->hmd", attn, v)
        # Deslice: (N, H, D)
        desliced = torch.einsum("nhm,hmd->nhd", w, out_tokens).reshape(n, c)
        x = x + self.out_proj(desliced)
        x = x + self.ffn(self.norm2(x))
        return x


class TransolverModel(nn.Module):
    """Coordinate-based Transolver baseline (+RotAug or 2-line Freestream-Canonicalized)."""

    def __init__(
        self,
        coord_in_dim: int,
        hidden_dim: int = 80,
        n_layers: int = 5,
        n_heads: int = 4,
        n_slices: int = 32,
        out_dim: int = 4,
        canonicalize_freestream: bool = False,
        predict_velocity: bool = True,
    ) -> None:
        super().__init__()
        self.canonicalize_freestream = canonicalize_freestream
        self.predict_velocity = predict_velocity
        self.encoder = nn.Sequential(
            nn.Linear(coord_in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [PhysicsAttentionBlock(hidden_dim, n_heads=n_heads, n_slices=n_slices) for _ in range(n_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        key = "canon_coord_node_feat" if self.canonicalize_freestream else "coord_node_feat"
        x = self.encoder(batch[key])
        for blk in self.blocks:
            x = blk(x)
        raw = self.head(x)
        if self.canonicalize_freestream and self.predict_velocity:
            d_in = batch["d_inflow"]
            d_perp = torch.stack([-d_in[1], d_in[0]])
            vel = raw[:, 0:1] * d_in.unsqueeze(0) + raw[:, 1:2] * d_perp.unsqueeze(0)
            return torch.cat([vel, raw[:, 2:]], dim=-1)
        return raw


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TwoLevelCochainSolver(nn.Module):
    """Approved Branch #1: 2-Level Coarse-Fine Cochain Hierarchy (shared across all DEC arms).

    Fine (2 layers) -> Restrict to ~180-node Coarse DEC complex (4 layers, global wake reach)
    -> Prolong residual to Fine (2 layers) -> S1/S2-equivariant Whitney 1-cochain readout.
    Strictly preserves all P1-P4 algebraic invariants and exact phi=0 -> 2-Level RHMP degeneration.
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_feat_dim: int,
        face_feat_dim: int,
        hidden_dim: int = 64,
        out_scalar_dim: int = 2,
        predict_velocity: bool = True,
        mode: str = "cartan_dec",
        n_substeps: int = 2,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.predict_velocity = predict_velocity
        self.n_substeps = n_substeps
        self.encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fine_down = nn.ModuleList(
            [CartanDECLayer(hidden_dim, edge_feat_dim, face_feat_dim, mode=mode) for _ in range(2)]
        )
        self.coarse_proj = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.coarse_layers = nn.ModuleList(
            [CartanDECLayer(hidden_dim, edge_feat_dim, face_feat_dim, mode=mode) for _ in range(4)]
        )
        self.prolong_proj = nn.Linear(hidden_dim, hidden_dim)
        self.fine_up = nn.ModuleList(
            [CartanDECLayer(hidden_dim, edge_feat_dim, face_feat_dim, mode=mode) for _ in range(2)]
        )
        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_scalar_dim),
        )
        if predict_velocity:
            self.vel_norm = nn.LayerNorm(hidden_dim)
            self.vel_q_head = nn.Linear(hidden_dim, 1)
            self.vel_curl_rank = 8
            self.vel_w_g = nn.Linear(hidden_dim, self.vel_curl_rank, bias=False)
            self.vel_edge_trunk = nn.Sequential(
                nn.Linear(2 * hidden_dim + edge_feat_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 2 + self.vel_curl_rank),
            )
            self.vel_h_face = nn.Sequential(
                nn.Linear(hidden_dim + face_feat_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.vel_curl_scale = nn.Parameter(torch.tensor(0.5))
            self.vel_harm_scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        force_zero_phi: bool = False,
        return_aux: bool = False,
    ):
        x = self.encoder(batch["node_feat"])
        aux_last = {}
        for layer in self.fine_down:
            x, aux_last = layer(x, batch, force_zero_phi=force_zero_phi, n_substeps=self.n_substeps)

        # Restrict fine features onto coarse DEC complex via cluster mean pooling
        cid = batch["c_cluster_id"]
        n_c = batch["c_node_feat"].shape[0]
        x_c_pool = scatter_add_2d(x, cid, n_c) / batch["c_cluster_cnt"].unsqueeze(-1)
        x_c = x_c_pool + self.coarse_proj(torch.cat([x_c_pool, batch["c_node_feat"]], dim=-1))

        c_batch = {
            "edge_src": batch["c_edge_src"],
            "edge_dst": batch["c_edge_dst"],
            "edge_feat": batch["c_edge_feat"],
            "face_feat": batch["c_face_feat"],
            "phi_harm": batch["c_phi_harm"],
            "d1_rows": batch["c_d1_rows"],
            "d1_cols": batch["c_d1_cols"],
            "d1_vals": batch["c_d1_vals"],
            "fv_f": batch["c_fv_f"],
            "fv_v": batch["c_fv_v"],
            "face_deg": batch["c_face_deg"],
        }
        for layer in self.coarse_layers:
            x_c, _ = layer(x_c, c_batch, force_zero_phi=force_zero_phi, n_substeps=self.n_substeps)

        # Prolong coarse update back to fine nodes and refine
        x = x + self.prolong_proj(x_c[cid])
        for layer in self.fine_up:
            x, aux_last = layer(x, batch, force_zero_phi=force_zero_phi, n_substeps=self.n_substeps)

        scalars = self.scalar_head(x)
        if not self.predict_velocity:
            return (scalars, aux_last) if return_aux else scalars

        es, ed = batch["edge_src"], batch["edge_dst"]
        n_e = es.shape[0]
        n_f = batch["face_feat"].shape[0]
        xn = self.vel_norm(x)
        q_v = self.vel_q_head(xn).squeeze(-1)
        d0_q = q_v[ed] - q_v[es]
        e_sym = torch.cat([xn[es] + xn[ed], (xn[es] - xn[ed]).abs(), batch["edge_feat"]], dim=-1)
        ve_out = self.vel_edge_trunk(e_sym)
        mod_h = ve_out[:, 0]
        r_vel = torch.tanh(ve_out[:, 1])
        g_vel = torch.tanh(ve_out[:, 2 : 2 + self.vel_curl_rank])
        xg = self.vel_w_g(xn)
        vel_omega = (g_vel * (xg[ed] - xg[es])).sum(dim=-1) / math.sqrt(self.vel_curl_rank) + r_vel * batch["phi_harm"]
        vel_curl = apply_d1(vel_omega, batch["d1_rows"], batch["d1_cols"], batch["d1_vals"], n_f)
        x_face = scatter_add_2d(xn[batch["fv_v"]], batch["fv_f"], n_f) / batch["face_deg"].unsqueeze(-1)
        h_f = torch.tanh(self.vel_h_face(torch.cat([x_face, batch["face_feat"]], dim=-1)).squeeze(-1))
        psi_v = self.vel_curl_scale * torch.tanh(h_f * vel_curl)
        curl_psi = apply_d1_transpose(
            psi_v, batch["d1_rows"], batch["d1_cols"], batch["d1_vals"], n_e
        )
        u_scale = batch.get("u_inf_mag", x.new_ones(()))
        v_e = d0_q + curl_psi + (self.vel_harm_scale + mod_h) * batch["phi_harm"] * u_scale
        vel = whitney_reconstruct_torch(
            v_e, es, ed, batch["edge_unit"], batch["whitney_pinv"]
        )
        out = torch.cat([vel, scalars], dim=-1)
        return (out, aux_last) if return_aux else out


class TwoLevelAsymGNN(nn.Module):
    """2-Level Coarse-Fine Veto-1a CoordFree-AsymGNN (strict hierarchy parity with 2-Level Cartan-DEC)."""

    def __init__(
        self,
        node_in_dim: int,
        edge_feat_dim: int,
        hidden_dim: int = 64,
        out_scalar_dim: int = 2,
        predict_velocity: bool = True,
        n_substeps: int = 2,
    ) -> None:
        super().__init__()
        self.predict_velocity = predict_velocity
        self.n_substeps = n_substeps
        self.encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.coarse_proj = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.prolong_proj = nn.Linear(hidden_dim, hidden_dim)
        self.fine_down_msg, self.fine_down_upd, self.fine_down_norm = self._make_blocks(2, hidden_dim, edge_feat_dim)
        self.coarse_msg, self.coarse_upd, self.coarse_norm = self._make_blocks(4, hidden_dim, edge_feat_dim)
        self.fine_up_msg, self.fine_up_upd, self.fine_up_norm = self._make_blocks(2, hidden_dim, edge_feat_dim)
        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_scalar_dim),
        )
        if predict_velocity:
            self.vel_q_head = nn.Linear(hidden_dim, 1)
            self.vel_edge_asym = nn.Sequential(
                nn.Linear(2 * hidden_dim + edge_feat_dim + 1, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.vel_harm_scale = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _make_blocks(n: int, h: int, ef: int):
        msgs, upds, norms = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(n):
            msgs.append(nn.Sequential(nn.Linear(3 * h + ef + 1, h), nn.SiLU(), nn.Linear(h, h)))
            upds.append(nn.Linear(2 * h, h))
            norms.append(nn.LayerNorm(h))
        return msgs, upds, norms

    def _run_blocks(self, x, msgs, upds, norms, es, ed, ef, phi_h, inv_deg):
        n_v = x.shape[0]
        ph = phi_h.unsqueeze(-1)
        idg = inv_deg.unsqueeze(-1)
        for msg_mlp, upd_mlp, norm in zip(msgs, upds, norms):
            for _ in range(self.n_substeps):
                m_ij = msg_mlp(torch.cat([x[es], x[ed], x[ed] - x[es], ef, ph], dim=-1))
                m_ji = msg_mlp(torch.cat([x[ed], x[es], x[es] - x[ed], ef, -ph], dim=-1))
                agg = x.new_zeros((n_v, x.shape[1]))
                agg.index_add_(0, ed, m_ij)
                agg.index_add_(0, es, m_ji)
                x = x + F.silu(norm(upd_mlp(torch.cat([x, idg * agg], dim=-1))))
        return x

    def forward(self, batch: Dict[str, torch.Tensor]):
        x = self.encoder(batch["node_feat"])
        es, ed, ef, ph, idg = batch["edge_src"], batch["edge_dst"], batch["edge_feat"], batch["phi_harm"], batch["inv_deg"]
        x = self._run_blocks(x, self.fine_down_msg, self.fine_down_upd, self.fine_down_norm, es, ed, ef, ph, idg)

        cid = batch["c_cluster_id"]
        n_c = batch["c_node_feat"].shape[0]
        x_c_pool = scatter_add_2d(x, cid, n_c) / batch["c_cluster_cnt"].unsqueeze(-1)
        x_c = x_c_pool + self.coarse_proj(torch.cat([x_c_pool, batch["c_node_feat"]], dim=-1))
        x_c = self._run_blocks(
            x_c, self.coarse_msg, self.coarse_upd, self.coarse_norm,
            batch["c_edge_src"], batch["c_edge_dst"], batch["c_edge_feat"], batch["c_phi_harm"], batch["c_inv_deg"],
        )
        x = x + self.prolong_proj(x_c[cid])
        x = self._run_blocks(x, self.fine_up_msg, self.fine_up_upd, self.fine_up_norm, es, ed, ef, ph, idg)

        scalars = self.scalar_head(x)
        if not self.predict_velocity:
            return scalars
        q_v = self.vel_q_head(x).squeeze(-1)
        d0_q = q_v[ed] - q_v[es]
        a_ij = self.vel_edge_asym(torch.cat([x[es], x[ed], ef, ph.unsqueeze(-1)], dim=-1))
        a_ji = self.vel_edge_asym(torch.cat([x[ed], x[es], ef, -ph.unsqueeze(-1)], dim=-1))
        u_scale = batch.get("u_inf_mag", x.new_ones(()))
        v_e = d0_q + 0.5 * (a_ij - a_ji).squeeze(-1) + self.vel_harm_scale * ph * u_scale
        vel = whitney_reconstruct_torch(v_e, es, ed, batch["edge_unit"], batch["whitney_pinv"])
        return torch.cat([vel, scalars], dim=-1)


def match_hidden_dim(
    builder,
    target_params: int,
    candidates=range(32, 160, 2),
    max_rel_diff: float = 0.05,
) -> nn.Module:
    """Pick hidden_dim matching target_params within +/-5% for strict parameter parity."""
    best_m = None
    best_diff = float("inf")
    for h in candidates:
        m = builder(h)
        p = count_params(m)
        diff = abs(p - target_params)
        if diff < best_diff:
            best_diff = diff
            best_m = m
    assert best_m is not None
    rel = abs(count_params(best_m) - target_params) / max(target_params, 1)
    if rel > max_rel_diff:
        raise ValueError(
            f"Parameter parity failed: got {count_params(best_m)} vs target {target_params} (rel={rel:.4f})"
        )
    return best_m

