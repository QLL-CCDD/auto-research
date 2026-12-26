"""Deterministic Non-Spatial Benchmark Generators for AR102-09 FactoredNash-GPU (Native FP64).

Incorporates Review #86 P0-1, P0-2, P0-3, P0-4 upgrades:
  - P0-1: Adds multiscale_act1_dom1e6 & multiscale_unprunable_1e5 to degenerate stage-game stress.
  - P0-2: Distinguishes Regime A (ordinary slow-mixing MG) vs Regime B (strongly mixed-strategy
    coupled slow-mixing MG, e.g. Blotto/MTD/cyclic interaction) to map the exact Plain-Factored-HK
    vs FactoredNash-GPU phase boundary honestly.
  - P0-3: Replaces contradictory additive decomposition with Low-Interaction-Rank CP Bilinear
    factorization Phi_k(s,a,b) = sum_{l=1}^p U_{s,a,l} * W_{s,b,l,k} (p in [2,8]), preserving
    exact row-stochasticity AND genuine non-additive (a,b) interaction (ANOVA L1 verified > 0).
  - P0-4: Adds scale-invariance stress (1e4*Phi, 1e-4*Psi) and KL sparse-support / large-radius
    lambda->0+ boundary stress.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class FactoredMarkovGame:
    """Factored two-player zero-sum Markov game.

    Supports two exact transition representations:
      1. Dense Phi: (S, A, B, r)
      2. Low-Interaction-Rank CP Bilinear (P0-3):
         Phi_U (S, A, p) in Delta_p, Phi_W (S, B, p, r) in Delta_r,
         with Phi_k(s, a, b) = sum_{l=1}^p Phi_U[s, a, l] * Phi_W[s, b, l, k].
         Strictly nonnegative, exact row-stochastic (sum_k Phi_k = 1), genuine rank-p (a,b) interaction!
    """

    name: str
    S: int
    A: int
    B: int
    r: int
    gamma: float
    R: torch.Tensor  # (S, A, B) float64
    Psi: torch.Tensor  # (S, r) float64
    Phi: torch.Tensor | None = None  # (S, A, B, r) if dense
    Phi_U: torch.Tensor | None = None  # (S, A, p) if CP bilinear
    Phi_W: torch.Tensor | None = None  # (S, B, p, r) if CP bilinear
    cp_rank: int = 0
    phi_inf_norm: float = 1.0  # max_{s,a,b} sum_k |Phi_k(s,a,b)| for scale-invariant stopping (P0-4)
    meta: dict[str, Any] | None = None

    @property
    def is_cp_bilinear(self) -> bool:
        return self.cp_rank > 0 and self.Phi_U is not None and self.Phi_W is not None

    def synthesize_payoffs(self, w: torch.Tensor) -> torch.Tensor:
        """Compute M(w) = R + gamma * (Phi @ w) of shape (S, A, B) without materializing (S,A,B,r)."""
        if self.is_cp_bilinear:
            assert self.Phi_U is not None and self.Phi_W is not None
            # zW: (S, B, p) = Phi_W @ w
            zW = torch.matmul(self.Phi_W, w)  # (S, B, p)
            # (S, A, p) @ (S, p, B) -> (S, A, B)
            pw = torch.bmm(self.Phi_U, zW.transpose(1, 2))
            return self.R + self.gamma * pw
        assert self.Phi is not None
        return self.R + self.gamma * torch.matmul(self.Phi, w)

    def expected_phi(self, pi: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """Compute Phi_{pi, mu} of shape (S, r) without materializing (S,A,B,r)."""
        if self.is_cp_bilinear:
            assert self.Phi_U is not None and self.Phi_W is not None
            # u_bar: (S, p) = sum_a pi_{s,a} Phi_U_{s,a,p}
            u_bar = torch.einsum("sa,sap->sp", pi, self.Phi_U)
            # W_bar: (S, p, r) = sum_b mu_{s,b} Phi_W_{s,b,p,r}
            W_bar = torch.einsum("sb,sbpr->spr", mu, self.Phi_W)
            return torch.einsum("sp,spr->sr", u_bar, W_bar)
        assert self.Phi is not None
        tmp = torch.einsum("sa,sabr->sbr", pi, self.Phi)
        return torch.einsum("sb,sbr->sr", mu, tmp)

    def expected_reward(self, pi: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """Compute r_{pi, mu}(s) = pi_s^T R_s mu_s of shape (S,)."""
        Rmu = torch.bmm(self.R, mu.unsqueeze(-1)).squeeze(-1)
        return (pi * Rmu).sum(dim=1)

    def p1_fixed_min_mdp(self, pi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fix Player 1 policy pi (S, A), returning (R_pi (S, B), Phi_pi (S, B, r))."""
        R_pi = torch.bmm(pi.unsqueeze(1), self.R).squeeze(1)
        if self.is_cp_bilinear:
            assert self.Phi_U is not None and self.Phi_W is not None
            u_bar = torch.einsum("sa,sap->sp", pi, self.Phi_U)  # (S, p)
            Phi_pi = torch.einsum("sp,sbpr->sbr", u_bar, self.Phi_W)
        else:
            assert self.Phi is not None
            Phi_pi = torch.einsum("sa,sabr->sbr", pi, self.Phi)
        return R_pi, Phi_pi

    def to_cpu_copy(self) -> FactoredMarkovGame:
        """Return a CPU FP64 copy of the game for fair same-algorithm 32-core CPU benchmarking (P0-5)."""
        return FactoredMarkovGame(
            name=self.name,
            S=self.S,
            A=self.A,
            B=self.B,
            r=self.r,
            gamma=self.gamma,
            R=self.R.detach().cpu(),
            Psi=self.Psi.detach().cpu(),
            Phi=self.Phi.detach().cpu() if self.Phi is not None else None,
            Phi_U=self.Phi_U.detach().cpu() if self.Phi_U is not None else None,
            Phi_W=self.Phi_W.detach().cpu() if self.Phi_W is not None else None,
            cp_rank=self.cp_rank,
            phi_inf_norm=self.phi_inf_norm,
            meta=self.meta,
        )


def rescale_factored_mg(game: FactoredMarkovGame, alpha: float = 1e4) -> FactoredMarkovGame:
    """Create mathematically identical game with (alpha * Phi, (1/alpha) * Psi) to test P0-4 scale invariance."""
    return FactoredMarkovGame(
        name=f"{game.name}_rescaled_{alpha:.0e}",
        S=game.S,
        A=game.A,
        B=game.B,
        r=game.r,
        gamma=game.gamma,
        R=game.R,
        Psi=game.Psi / alpha,
        Phi=(game.Phi * alpha) if game.Phi is not None else None,
        Phi_U=(game.Phi_U * alpha) if game.Phi_U is not None else None,
        Phi_W=game.Phi_W,
        cp_rank=game.cp_rank,
        phi_inf_norm=game.phi_inf_norm * abs(alpha),
        meta={"rescaled_alpha": alpha},
    )


def compute_cp_anova_nonadditivity(game: FactoredMarkovGame, n_states: int = 32) -> float:
    """Measure mean L1 non-additive (a,b) interaction residual of CP bilinear Phi over first n_states.

    An additive Raghavan-1985 kernel phi(s,a,b)=phi_A(s,a)+phi_B(s,b) has ANOVA residual == 0.0.
    A genuine CP bilinear kernel has strictly positive ANOVA residual.
    """
    assert game.is_cp_bilinear and game.Phi_U is not None and game.Phi_W is not None
    ns = min(n_states, game.S)
    U = game.Phi_U[:ns]  # (ns, A, p)
    W = game.Phi_W[:ns]  # (ns, B, p, r)
    # Reconstruct Phi_slice (ns, A, B, r) on small slice
    Phi_s = torch.einsum("sap,sbpr->sabr", U, W)
    # Best unconstrained additive fit: row_mean + col_mean - grand_mean
    row_m = Phi_s.mean(dim=2, keepdim=True)
    col_m = Phi_s.mean(dim=1, keepdim=True)
    grand_m = Phi_s.mean(dim=(1, 2), keepdim=True)
    resid = (Phi_s - (row_m + col_m - grand_m)).abs().sum(dim=3)  # L1 over factor dim r
    return float(resid.mean().item())


@dataclass
class FactoredRMDP:
    """Coupled non-rectangular r-rectangular Robust MDP (Phi >= 0, Q_bar in Delta_S^r)."""

    name: str
    S: int
    A: int
    r: int
    gamma: float
    ball_type: str  # "tv", "kl", "l2"
    radius: float
    R: torch.Tensor  # (S, A) float64
    Phi: torch.Tensor  # (S, A, r) float64 nonnegative, rows sum to 1
    Q_bar: torch.Tensor  # (r, S) float64 nominal factor distributions, rows sum to 1
    meta: dict[str, Any] | None = None


def make_degenerate_stage_games(device: torch.device) -> tuple[torch.Tensor, list[str]]:
    """Construct degenerate, multi-scale (P0-1 multiscale_act1_dom1e6), and extreme-span 16x16 games."""
    rng = np.random.default_rng(20261226)
    games = []
    labels = []

    games.append(np.full((16, 16), 3.1415926535, dtype=np.float64))
    labels.append("constant_span0")

    games.append(np.zeros((16, 16), dtype=np.float64))
    labels.append("all_zeros")

    g = rng.standard_normal((16, 16))
    g[:, 1:9] = g[:, 0:1]
    games.append(g)
    labels.append("8_identical_cols")

    g = rng.standard_normal((16, 16))
    g[1:9, :] = g[0:1, :]
    games.append(g)
    labels.append("8_identical_rows")

    g = rng.standard_normal((16, 16))
    g[0:6, :] = g[0:1, :]
    g[:, 0:6] = g[:, 0:1]
    games.append(g)
    labels.append("dup_rows_and_cols")

    u = rng.standard_normal((16, 1))
    v = rng.standard_normal((1, 16))
    games.append(u @ v)
    labels.append("rank1")

    g = rng.standard_normal((16, 16))
    g[3, :] = 10.0
    g[:, 7] = -10.0
    g[3, 7] = 0.0
    games.append(g)
    labels.append("pure_saddle_dominant")

    # P0-1 exact Review #86 counterexample: active 4x4 subgame O(1) + dominated rows/cols +/-1e6
    g = np.zeros((16, 16), dtype=np.float64)
    g[:4, :4] = rng.uniform(-1.0, 1.0, size=(4, 4))
    g[4:, :4] = -1e6 + rng.uniform(-10.0, 10.0, size=(12, 4))  # strictly dominated rows
    g[:4, 4:] = +1e6 + rng.uniform(-10.0, 10.0, size=(4, 12))  # strictly dominated cols
    g[4:, 4:] = rng.uniform(-1e6, 1e6, size=(12, 12))          # chaotic dominated corner (needs 2-pass!)
    games.append(g)
    labels.append("multiscale_act1_dom1e6")

    # P0-1 secondary counterexample: two-pass needed (dominated row looks high only on dominated col)
    g = np.zeros((16, 16), dtype=np.float64)
    g[:6, :6] = rng.uniform(-1.0, 1.0, size=(6, 6))
    g[:6, 6:] = +5e5
    g[6:, :6] = -5e5
    g[6:, 6:] = +1e6  # row 6..15 looks huge on col 6..15 until col 6..15 is pruned in pass 1!
    games.append(g)
    labels.append("multiscale_2pass_dom1e6")

    # Residual unprunable multi-scale (mixed strategy spans O(1) and O(1e5))
    g = rng.uniform(-1.0, 1.0, size=(16, 16))
    g[0, 0] = 1e5
    g[1, 0] = -1e5
    g[0, 1] = -1e5
    g[1, 1] = 1e5
    games.append(g)
    labels.append("multiscale_unprunable_1e5")

    g = rng.uniform(-1e5, 1e5, size=(16, 16))
    games.append(g)
    labels.append("large_span_1e5")

    g = 1000.0 + rng.uniform(0.0, 1e-7, size=(16, 16))
    games.append(g)
    labels.append("tiny_span_1e-7")

    g = (rng.random((16, 16)) < 0.2).astype(np.float64)
    games.append(g)
    labels.append("binary_sparse")

    h = rng.standard_normal((16, 16))
    games.append(h - h.T)
    labels.append("skew_symmetric")

    g = np.zeros((16, 16), dtype=np.float64)
    rps = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float64)
    for k in range(5):
        g[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] = rps * (k + 1)
    games.append(g)
    labels.append("block_rps_degenerate")

    M = torch.tensor(np.stack(games, axis=0), dtype=torch.float64, device=device)
    return M, labels


def _build_metastable_psi(S: int, r: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    cluster = (torch.arange(S, dtype=torch.long) * r) // S
    Psi = torch.empty((S, r), dtype=torch.float64).uniform_(0.0, 1.0, generator=gen)
    Psi *= 0.01 / float(S)
    for k in range(r):
        mask_k = cluster == k
        cnt_k = int(mask_k.sum().item())
        w_k = torch.empty((cnt_k,), dtype=torch.float64).uniform_(0.5, 1.5, generator=gen)
        w_k /= w_k.sum()
        Psi[mask_k, k] += 0.99 * w_k
    Psi /= Psi.sum(dim=0, keepdim=True)
    return Psi, cluster


def make_slow_mixing_factored_mg(
    S: int,
    A: int,
    B: int,
    r: int,
    gamma: float,
    device: torch.device,
    seed: int = 101,
    cp_rank: int = 0,
    p_stay: float = 0.985,
    degenerate_frac: float = 0.0,
    name: str | None = None,
) -> FactoredMarkovGame:
    """Regime A: Ordinary slow-mixing metastable factored zero-sum MG (dense Phi or CP bilinear rank p)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    Psi, cluster = _build_metastable_psi(S, r, gen)

    R = torch.empty((S, A, B), dtype=torch.float64).normal_(0.0, 1.0, generator=gen)
    cluster_bias = torch.linspace(-2.0, 2.0, r, dtype=torch.float64)[cluster]
    R += cluster_bias[:, None, None]

    if degenerate_frac > 0.0:
        n_deg = int(S * degenerate_frac)
        deg_idx = torch.randperm(S, generator=gen)[:n_deg]
        half = n_deg // 2
        R[deg_idx[:half], :, 1 : min(B, 5)] = R[deg_idx[:half], :, 0:1]
        R[deg_idx[half:], 1 : min(A, 5), :] = R[deg_idx[half:], 0:1, :]

    c_prev = (cluster - 1) % r
    c_next = (cluster + 1) % r
    c_jump = (cluster + 2) % r

    if cp_rank > 0:
        # P0-3: Low-Interaction-Rank CP Bilinear Factorization:
        # Phi_k(s,a,b) = sum_{l=1}^p Phi_U[s,a,l] * Phi_W[s,b,l,k]
        p = cp_rank
        # Sharp action-to-channel routing U (S, A, p) so (a,b) interaction is strong & non-additive!
        U_logits = torch.empty((S, A, p), dtype=torch.float64).normal_(0.0, 2.5, generator=gen)
        Phi_U = torch.softmax(U_logits, dim=2)

        Phi_W = torch.empty((S, B, p, r), dtype=torch.float64).uniform_(0.0, 1.0, generator=gen)
        Phi_W *= 0.002 / float(r)
        # Each interaction channel l has distinct transition dynamics depending on b!
        stay = torch.empty((S, B, p), dtype=torch.float64).uniform_(p_stay - 0.015, min(0.995, p_stay + 0.008), generator=gen)
        drift = 1.0 - stay
        # Different channels push toward different neighbor clusters (c_next, c_prev, c_jump, c_jump2)
        offsets = [1, -1, 2, -2, 3, -3, 4, -4]
        for l in range(p):
            c_t1 = (cluster + offsets[l % len(offsets)]) % r
            c_t2 = (cluster + offsets[(l + 1) % len(offsets)]) % r
            w1 = torch.empty((S, B), dtype=torch.float64).uniform_(0.1, 0.9, generator=gen)
            Phi_W[:, :, l, :].scatter_add_(2, cluster[:, None, None].expand(S, B, 1), stay[:, :, l : l + 1])
            Phi_W[:, :, l, :].scatter_add_(2, c_t1[:, None, None].expand(S, B, 1), (drift[:, :, l] * w1).unsqueeze(-1))
            Phi_W[:, :, l, :].scatter_add_(2, c_t2[:, None, None].expand(S, B, 1), (drift[:, :, l] * (1.0 - w1)).unsqueeze(-1))
        Phi_W /= Phi_W.sum(dim=3, keepdim=True)

        return FactoredMarkovGame(
            name=name or f"slow_mg_cp{p}_S{S}_A{A}_B{B}_r{r}_g{gamma}",
            S=S,
            A=A,
            B=B,
            r=r,
            gamma=gamma,
            R=R.to(device),
            Psi=Psi.to(device),
            Phi_U=Phi_U.to(device),
            Phi_W=Phi_W.to(device),
            cp_rank=p,
            phi_inf_norm=1.0,
            meta={"regime": "A_ordinary_slow_cp", "cp_rank": p, "p_stay": p_stay, "seed": seed},
        )

    # Dense Phi (S, A, B, r)
    Phi = torch.empty((S, A, B, r), dtype=torch.float64).uniform_(0.0, 1.0, generator=gen)
    Phi *= 0.002 / float(r)
    stay = torch.empty((S, A, B), dtype=torch.float64).uniform_(p_stay - 0.012, min(0.995, p_stay + 0.008), generator=gen)
    drift = 1.0 - stay
    w1 = torch.empty((S, A, B), dtype=torch.float64).uniform_(0.15, 0.85, generator=gen)
    Phi.scatter_add_(3, cluster[:, None, None, None].expand(S, A, B, 1), stay.unsqueeze(-1))
    Phi.scatter_add_(3, c_next[:, None, None, None].expand(S, A, B, 1), (drift * w1).unsqueeze(-1))
    Phi.scatter_add_(3, c_prev[:, None, None, None].expand(S, A, B, 1), (drift * (1.0 - w1) * 0.7).unsqueeze(-1))
    Phi.scatter_add_(3, c_jump[:, None, None, None].expand(S, A, B, 1), (drift * (1.0 - w1) * 0.3).unsqueeze(-1))
    Phi /= Phi.sum(dim=3, keepdim=True)

    return FactoredMarkovGame(
        name=name or f"slow_mg_dense_S{S}_A{A}_B{B}_r{r}_g{gamma}",
        S=S,
        A=A,
        B=B,
        r=r,
        gamma=gamma,
        R=R.to(device),
        Psi=Psi.to(device),
        Phi=Phi.to(device),
        cp_rank=0,
        phi_inf_norm=1.0,
        meta={"regime": "A_ordinary_slow_dense", "p_stay": p_stay, "degenerate_frac": degenerate_frac, "seed": seed},
    )


def make_strongly_coupled_mixed_mg(
    S: int,
    A: int,
    B: int,
    r: int,
    gamma: float,
    device: torch.device,
    seed: int = 202,
    cp_rank: int = 0,
    name: str | None = None,
) -> FactoredMarkovGame:
    """Regime B (P0-2 Phase-Boundary Test): Strongly Mixed-Strategy Coupled Slow-Mixing MG.

    Models adversarial Moving Target Defense / Colonel Blotto / cyclic competitive resource games:
      - Stage rewards have anti-symmetric / matching-pennies cyclic structure (forcing genuine mixed
        Nash equilibria with large support, NOT pure saddle points);
      - Transition probabilities across slow-mixing clusters depend strongly on whether defender a
        matches/counters attacker b (strong bilinear (a,b) strategic transition coupling!):
        when a == b (mod m) defender holds cluster / pushes attacker back; when a != b attacker
        breaches to a worse cluster!
      - In this regime, one-sided Hoffman-Karp policy updates move linearly around the coupled mixed
        saddle (many outer steps), while simultaneous Woodbury-Danskin Newton differentiates through
        the coupled mixed Nash equilibrium and converges quadratically!
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    Psi, cluster = _build_metastable_psi(S, r, gen)

    # Skew-symmetric + cyclic Blotto/MTD payoff matrix (guarantees genuine mixed equilibria!)
    H_rand = torch.empty((S, A, B), dtype=torch.float64).normal_(0.0, 0.8, generator=gen)
    if A == B:
        R = 0.5 * (H_rand - H_rand.transpose(1, 2))
    else:
        R = H_rand
    # Add diagonal/circulant defense-vs-attack match bonus
    a_idx = torch.arange(A)[:, None]
    b_idx = torch.arange(B)[None, :]
    match_mask = ((a_idx - b_idx) % min(A, B) == 0).to(torch.float64)
    counter_mask = ((a_idx - b_idx) % min(A, B) == 1).to(torch.float64)
    breach_mask = ((b_idx - a_idx) % min(A, B) == 1).to(torch.float64)
    R += 1.5 * match_mask[None, :, :] + 0.8 * counter_mask[None, :, :] - 1.2 * breach_mask[None, :, :]
    # Moderate cluster-level strategic value gradient
    cluster_val = torch.linspace(-1.5, 1.5, r, dtype=torch.float64)[cluster]
    R += 0.25 * cluster_val[:, None, None]

    c_up = (cluster + 1) % r
    c_dn = (cluster - 1) % r
    c_far = (cluster + r // 2) % r

    if cp_rank > 0:
        p = cp_rank
        # Defender chooses channel a mod p; attacker counters/breaches on channel b mod p!
        Phi_U = torch.full((S, A, p), 0.05 / max(p - 1, 1), dtype=torch.float64)
        for a in range(A):
            Phi_U[:, a, a % p] = 0.95
        Phi_U /= Phi_U.sum(dim=2, keepdim=True)

        Phi_W = torch.empty((S, B, p, r), dtype=torch.float64).uniform_(0.0, 1.0, generator=gen)
        Phi_W *= 0.002 / float(r)
        for b in range(B):
            for l in range(p):
                if (b % p) == l:
                    # Matched defense/attack: stay in current cluster or move favorably (c_up)
                    Phi_W[:, b, l, :].scatter_add_(1, cluster[:, None], torch.full((S, 1), 0.72, dtype=torch.float64))
                    Phi_W[:, b, l, :].scatter_add_(1, c_up[:, None], torch.full((S, 1), 0.25, dtype=torch.float64))
                    Phi_W[:, b, l, :].scatter_add_(1, c_dn[:, None], torch.full((S, 1), 0.03, dtype=torch.float64))
                elif ((b + 1) % p) == l:
                    # Attacker partial breach: move to c_dn
                    Phi_W[:, b, l, :].scatter_add_(1, cluster[:, None], torch.full((S, 1), 0.65, dtype=torch.float64))
                    Phi_W[:, b, l, :].scatter_add_(1, c_dn[:, None], torch.full((S, 1), 0.30, dtype=torch.float64))
                    Phi_W[:, b, l, :].scatter_add_(1, c_far[:, None], torch.full((S, 1), 0.05, dtype=torch.float64))
                else:
                    # Deep shift across coupled clusters
                    Phi_W[:, b, l, :].scatter_add_(1, cluster[:, None], torch.full((S, 1), 0.80, dtype=torch.float64))
                    Phi_W[:, b, l, :].scatter_add_(1, c_far[:, None], torch.full((S, 1), 0.15, dtype=torch.float64))
                    Phi_W[:, b, l, :].scatter_add_(1, c_up[:, None], torch.full((S, 1), 0.05, dtype=torch.float64))
        Phi_W /= Phi_W.sum(dim=3, keepdim=True)
        return FactoredMarkovGame(
            name=name or f"coupled_mixed_cp{p}_S{S}_A{A}_B{B}_r{r}_g{gamma}",
            S=S,
            A=A,
            B=B,
            r=r,
            gamma=gamma,
            R=R.to(device),
            Psi=Psi.to(device),
            Phi_U=Phi_U.to(device),
            Phi_W=Phi_W.to(device),
            cp_rank=p,
            phi_inf_norm=1.0,
            meta={"regime": "B_strongly_coupled_mixed_cp", "cp_rank": p, "seed": seed},
        )

    # Dense strongly coupled mixed-equilibrium transitions
    Phi = torch.empty((S, A, B, r), dtype=torch.float64).uniform_(0.0, 1.0, generator=gen)
    Phi *= 0.002 / float(r)
    # Match (a == b) -> strong shift toward favorable c_up; breach -> shift toward c_dn / c_far
    p_stay_m = 0.72 + 0.10 * torch.empty((S, A, B), dtype=torch.float64).uniform_(0.0, 1.0, generator=gen)
    p_up = (1.0 - p_stay_m) * (0.85 * match_mask[None, :, :] + 0.65 * counter_mask[None, :, :] + 0.15 * (1.0 - match_mask - counter_mask)[None, :, :])
    p_dn = (1.0 - p_stay_m) * (0.10 * match_mask[None, :, :] + 0.75 * breach_mask[None, :, :] + 0.35 * (1.0 - match_mask - breach_mask)[None, :, :])
    p_far = (1.0 - p_stay_m - p_up - p_dn).clamp(min=0.01)

    Phi.scatter_add_(3, cluster[:, None, None, None].expand(S, A, B, 1), p_stay_m.unsqueeze(-1))
    Phi.scatter_add_(3, c_up[:, None, None, None].expand(S, A, B, 1), p_up.unsqueeze(-1))
    Phi.scatter_add_(3, c_dn[:, None, None, None].expand(S, A, B, 1), p_dn.unsqueeze(-1))
    Phi.scatter_add_(3, c_far[:, None, None, None].expand(S, A, B, 1), p_far.unsqueeze(-1))
    Phi /= Phi.sum(dim=3, keepdim=True)

    return FactoredMarkovGame(
        name=name or f"coupled_mixed_dense_S{S}_A{A}_B{B}_r{r}_g{gamma}",
        S=S,
        A=A,
        B=B,
        r=r,
        gamma=gamma,
        R=R.to(device),
        Psi=Psi.to(device),
        Phi=Phi.to(device),
        cp_rank=0,
        phi_inf_norm=1.0,
        meta={"regime": "B_strongly_coupled_mixed_dense", "seed": seed},
    )


def make_rapid_mixing_garnet_mg(
    S: int, A: int, B: int, r: int, gamma: float, device: torch.device, seed: int = 101
) -> FactoredMarkovGame:
    """Rapid-mixing dense Garnet MG (honest Where-It-Fails crossover where AA-m is competitive)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    Psi = torch.empty((S, r), dtype=torch.float64).exponential_(1.0, generator=gen)
    Psi /= Psi.sum(dim=0, keepdim=True)
    Phi = torch.empty((S, A, B, r), dtype=torch.float64).exponential_(1.0, generator=gen)
    Phi /= Phi.sum(dim=3, keepdim=True)
    R = torch.empty((S, A, B), dtype=torch.float64).normal_(0.0, 1.0, generator=gen)
    return FactoredMarkovGame(
        name=f"rapid_garnet_mg_S{S}_A{A}_B{B}_r{r}_g{gamma}",
        S=S, A=A, B=B, r=r, gamma=gamma,
        R=R.to(device), Psi=Psi.to(device), Phi=Phi.to(device),
        cp_rank=0, phi_inf_norm=1.0,
        meta={"regime": "rapid_mixing_honest_crossover", "seed": seed},
    )


def make_filar_tolwinski_cycling_mg(
    device: torch.device, gamma: float = 0.99, seed: int = 0
) -> FactoredMarkovGame:
    """Construct genuine Filar-Tolwinski / naive-simultaneous-PI cycling stress Markov games."""
    if seed == 0:
        # Classic Condon/Filar-Tolwinski 2-state cycling game
        R = torch.tensor([[[0.0, 2.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 2.0]]], dtype=torch.float64)
        Phi = torch.tensor(
            [
                [[[0.95, 0.05], [0.05, 0.95]], [[0.10, 0.90], [0.90, 0.10]]],
                [[[0.10, 0.90], [0.90, 0.10]], [[0.95, 0.05], [0.05, 0.95]]],
            ],
            dtype=torch.float64,
        )
        Psi = torch.eye(2, dtype=torch.float64)
        return FactoredMarkovGame(
            name=f"filar_tolwinski_canonical_g{gamma}",
            S=2, A=2, B=2, r=2, gamma=gamma,
            R=R.to(device), Psi=Psi.to(device), Phi=Phi.to(device),
            cp_rank=0, phi_inf_norm=1.0,
            meta={"type": "filar_tolwinski_canonical", "seed": seed},
        )
    if seed == 1:
        # Exact 2-state deterministic-switch cycling counterexample (Polatschek-Avi-Itzhak / Filar-Tolwinski)
        R = torch.tensor([[[0.0, 3.0], [2.0, -1.0]], [[-1.0, 2.0], [3.0, 0.0]]], dtype=torch.float64)
        Phi = torch.tensor(
            [
                [[[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]],
                [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]],
            ],
            dtype=torch.float64,
        )
        Psi = torch.eye(2, dtype=torch.float64)
        return FactoredMarkovGame(
            name=f"filar_tolwinski_det_switch_g{gamma}",
            S=2, A=2, B=2, r=2, gamma=gamma,
            R=R.to(device), Psi=Psi.to(device), Phi=Phi.to(device),
            cp_rank=0, phi_inf_norm=1.0,
            meta={"type": "filar_tolwinski_det_switch", "seed": seed},
        )

    gen = torch.Generator(device="cpu")
    gen.manual_seed(7000 + seed)
    S, A, B, r = 32, 4, 4, 16
    R = torch.randint(-2, 3, (S, A, B), generator=gen).to(torch.float64)
    Phi = torch.softmax(torch.empty((S, A, B, r), dtype=torch.float64).normal_(0.0, 4.0, generator=gen), dim=3)
    Psi = torch.softmax(torch.empty((S, r), dtype=torch.float64).normal_(0.0, 3.0, generator=gen), dim=0)
    return FactoredMarkovGame(
        name=f"filar_tolwinski_stress_s{seed}_g{gamma}",
        S=S, A=A, B=B, r=r, gamma=gamma,
        R=R.to(device), Psi=Psi.to(device), Phi=Phi.to(device),
        cp_rank=0, phi_inf_norm=1.0,
        meta={"type": "filar_tolwinski_stress", "seed": seed},
    )


def make_slow_mixing_rmdp(
    S: int,
    A: int,
    r: int,
    gamma: float,
    ball_type: str,
    radius: float,
    device: torch.device,
    seed: int = 101,
    p_stay: float = 0.985,
    sparse_qbar: bool = False,
) -> FactoredRMDP:
    """Generate a slow-mixing coupled non-rectangular r-rectangular Robust MDP.

    If sparse_qbar=True (P0-4 KL boundary stress), each factor q_bar_k has exact zero entries
    outside its cluster neighborhood, testing sparse support masking & large-radius lambda->0+.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    cluster = (torch.arange(S, dtype=torch.long) * r) // S
    c_prev = (cluster - 1) % r
    c_next = (cluster + 1) % r
    c_jump = (cluster + 2) % r

    if sparse_qbar:
        Q_bar = torch.zeros((r, S), dtype=torch.float64)
        for k in range(r):
            mask_k = (cluster == k) | (cluster == ((k + 1) % r))
            cnt_k = int(mask_k.sum().item())
            w_k = torch.empty((cnt_k,), dtype=torch.float64).uniform_(0.5, 1.5, generator=gen)
            Q_bar[k, mask_k] = w_k / w_k.sum()
    else:
        Q_bar = torch.empty((r, S), dtype=torch.float64).uniform_(0.0, 1.0, generator=gen)
        Q_bar *= 0.01 / float(S)
        for k in range(r):
            mask_k = cluster == k
            cnt_k = int(mask_k.sum().item())
            w_k = torch.empty((cnt_k,), dtype=torch.float64).uniform_(0.5, 1.5, generator=gen)
            w_k /= w_k.sum()
            Q_bar[k, mask_k] += 0.99 * w_k
        Q_bar /= Q_bar.sum(dim=1, keepdim=True)

    Phi = torch.empty((S, A, r), dtype=torch.float64).uniform_(0.0, 1.0, generator=gen)
    Phi *= 0.002 / float(r)
    stay = torch.empty((S, A), dtype=torch.float64).uniform_(p_stay - 0.012, min(0.995, p_stay + 0.008), generator=gen)
    drift = 1.0 - stay
    w1 = torch.empty((S, A), dtype=torch.float64).uniform_(0.15, 0.85, generator=gen)
    Phi.scatter_add_(2, cluster[:, None, None].expand(S, A, 1), stay.unsqueeze(-1))
    Phi.scatter_add_(2, c_next[:, None, None].expand(S, A, 1), (drift * w1).unsqueeze(-1))
    Phi.scatter_add_(2, c_prev[:, None, None].expand(S, A, 1), (drift * (1.0 - w1) * 0.7).unsqueeze(-1))
    Phi.scatter_add_(2, c_jump[:, None, None].expand(S, A, 1), (drift * (1.0 - w1) * 0.3).unsqueeze(-1))
    Phi /= Phi.sum(dim=2, keepdim=True)

    R = torch.empty((S, A), dtype=torch.float64).normal_(0.0, 1.0, generator=gen)
    cluster_bias = torch.linspace(-2.0, 2.0, r, dtype=torch.float64)[cluster]
    R += cluster_bias[:, None]

    return FactoredRMDP(
        name=f"slow_rmdp_{ball_type}_S{S}_A{A}_r{r}_g{gamma}{'_sparse' if sparse_qbar else ''}",
        S=S, A=A, r=r, gamma=gamma, ball_type=ball_type, radius=radius,
        R=R.to(device), Phi=Phi.to(device), Q_bar=Q_bar.to(device),
        meta={"p_stay": p_stay, "sparse_qbar": sparse_qbar, "seed": seed},
    )
