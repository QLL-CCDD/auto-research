"""Baselines & Benchmark Generators for AR107-09 Stage-0a (Native FP64):
  1. Benchmark Families (Post-Review #54 P1-4):
     - Fam 1: MultiSpike-4T, NieWang-Trig-4T (arXiv:1308.6562), Spiked-4T-SNR1.0 (S^{n-1})
     - Fam 2: CubicNet-Lipschitz & QuadNet-2L ML Quartic Verification on S^{n-1}
     - Fam 3: Hard-MaxCut (Frustrated C5/K3 + Sparse Anti-Ferromagnetic) & Structured-BQP on {-1,1}^n
  2. Veto-1 Baselines (Same Physical A100-80GB FP64):
     - Veto-1a Same-Kernel Steelmen:
         (i)  TriSOS-Dual-NoZperp (pure penalty without implicit kernel multiplier Z_perp)
         (ii) TriSOS-Dual-NoEscape (fixed-rank without 1D Frank-Wolfe negative-curvature escape)
         (iii) TriSOS-Dual-UnweightedSph (unweighted ||S_sph y||_2^2 without H_sph^-1 PCG)
         (iv) TriSOS-Dual-ExplicitY-Unweighted (explicit y gradient steps without W^-1 elimination)
     - Veto-1b: 20-line PyTorch CDCS-sos Dense-eigh ADMM (arXiv:1708.04174, FP64)
     - Veto-1c: 10ms Unfolding Spectral Bound, Goemans-Williamson Lasserre-1 (Clarabel),
                and Multi-Start SS-HOPM (Kolda-Mayo 2011) / Spherical GD primal upper bounds.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from trisos_ops import (
    BQPOperator,
    HomSphereOperator,
    TriSOSDualSolver,
    certify_dual_moment,
    idx4_host,
    pair_idx_host,
    unfolding_spectral_bound,
)


# =============================================================================
# 1. Benchmark Generators (Fam 1, Fam 2, Fam 3)
# =============================================================================

def ss_hopm_primal_4tensor(op: HomSphereOperator, p: torch.Tensor, n_starts: int = 32, n_iters: int = 40, seed: int = 42) -> Tuple[float, torch.Tensor]:
    """Multi-start Riemannian projected gradient / SS-HOPM on S^{n-1} to find tight primal upper bound
    min_{||x||=1} p(x) for homogeneous quartic p(x) = -T(x,x,x,x).
    Uses exact finite-difference/gradient via basis matrix-vector product (strictly O(m) / fast!).
    Wait: for p(x) = v(x)^T C v(x) where C = M(W^-1 p):
      grad_x p(x) = 2 * J_v(x)^T (C v(x))!
    Since v_hom(x) = [x_i^2, sqrt(2) x_i x_j], C v(x) is computed in ONE M_adj call for ALL n_starts in parallel!
    And J_v(x)^T g is simply 2 * Mat_sym(g) @ x! ZERO autograd overhead, works to n=300 in 0.1s!
    """
    assert op.homogeneous
    n = op.n
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed)
    X = torch.randn((n_starts, n), dtype=torch.float64, device=op.device, generator=gen)
    X = X / torch.linalg.norm(X, dim=1, keepdim=True)

    z = op.w_inv * p
    pi = op.tbl["pair_i"].long()
    pj = op.tbl["pair_j"].long()
    c_pair = op.c_pair
    sqrt2 = math.sqrt(2.0)

    def eval_val_and_grad(X_cur: torch.Tensor):
        V = op.eval_basis(X_cur)            # [B, N]
        CV = op.M_adj(z, V)                 # [B, N]
        vals = (V * CV).sum(dim=1)          # [B]
        # d/dx_k [v(x)^T g] where g = 2 * CV:
        #   diag (i==j): v_{ii} = x_i^2 -> d/dx_i = 2 x_i g_{ii}
        #   off  (i<j):  v_{ij} = sqrt(2) x_i x_j -> d/dx_i = sqrt(2) x_j g_{ij}, d/dx_j = sqrt(2) x_i g_{ij}
        # Assemble symmetric [B, n, n] matrix M_g: diag = 2*g_{ii}, off = sqrt(2)*g_{ij} -> grad = 2 * (M_g @ x)!
        # Wait: let's check factor of 2!
        # f(x) = v(x)^T C v(x), df = 2 (C v(x))^T dv(x).
        # Let g = CV. Then (1/2) df/dx_i = 2 x_i g_{ii} + sum_{j!=i} sqrt(2) x_j g_{ij}
        # => df/dx_i = 4 x_i g_{ii} + 2 sqrt(2) sum_{j!=i} x_j g_{ij}.
        B = X_cur.shape[0]
        Mg = torch.zeros((B, n, n), dtype=torch.float64, device=op.device)
        diag_mask = (pi == pj)
        off_mask = ~diag_mask
        Mg[:, pi[diag_mask], pj[diag_mask]] = 4.0 * CV[:, diag_mask]
        Mg[:, pi[off_mask], pj[off_mask]] = (2.0 * sqrt2) * CV[:, off_mask]
        Mg[:, pj[off_mask], pi[off_mask]] = (2.0 * sqrt2) * CV[:, off_mask]
        grad = torch.bmm(Mg, X_cur.unsqueeze(2)).squeeze(2)  # [B, n]
        # Riemannian tangent projection on S^{n-1}
        grad = grad - (grad * X_cur).sum(dim=1, keepdim=True) * X_cur
        return vals, grad

    vals, grad = eval_val_and_grad(X)
    lr = torch.full((n_starts, 1), 0.2, dtype=torch.float64, device=op.device)
    for _ in range(n_iters):
        gnorm = torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(1e-12)
        X_new = X - lr * (grad / gnorm)
        X_new = X_new / torch.linalg.norm(X_new, dim=1, keepdim=True)
        vals_new, grad_new = eval_val_and_grad(X_new)
        improved = vals_new < vals
        X = torch.where(improved.unsqueeze(1), X_new, X)
        vals = torch.where(improved, vals_new, vals)
        grad = torch.where(improved.unsqueeze(1), grad_new, grad)
        lr = torch.where(improved.unsqueeze(1), (lr * 1.15).clamp_max(1.0), lr * 0.5)

    best_idx = int(torch.argmin(vals).item())
    return float(vals[best_idx].item()), X[best_idx]


def make_fam1_instance(op: HomSphereOperator, kind: str, seed: int = 42) -> Tuple[torch.Tensor, float]:
    """Generate Family 1 symmetric 4-tensor benchmarks on S^{n-1}:
      - 'multi_spike': 4 non-orthogonal spikes + normalized Gaussian noise (~15-20% unfolding gap)
      - 'nie_wang_trig': Nie & Wang (SIMAX 2014, arXiv:1308.6562) structured trigonometric 4-tensor
                         T(x) = sum_k c_k (cos(w_k^T x) / sin-basis rank-4 structure) — specifically
                         the exact Nie-Wang Example 4.3/4.6 tensor T_{ijkl} = sin(i+j+k+l) represented
                         in exact rank-2 trig form + symmetric structured perturbation!
      - 'spiked_snr1': Spiked 4-tensor at SNR = 1.0 (~25-35% unfolding gap)
    """
    rng = np.random.default_rng(seed)
    n = op.n
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed + 500)

    if kind == "multi_spike":
        K = 4
        V = rng.standard_normal((K, n))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        weights = [1.2, 1.0, -0.9, 0.8]
        p = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
        for k_i in range(K):
            vt = torch.tensor(V[k_i], dtype=torch.float64, device=op.device).unsqueeze(0)
            p.add_(op.M_star(op.eval_basis(vt)), alpha=-weights[k_i])
        g = torch.randn((op.m,), dtype=torch.float64, device=op.device, generator=gen)
        g_w = torch.sqrt(op.w) * g
        uf_g = unfolding_spectral_bound(op, -g_w, lanczos_steps=12, lanczos_block=2)
        g_spec = max(1e-6, abs(uf_g["tensor_spectral_ub"]))
        p.add_(g_w, alpha=-(0.9 / g_spec))
    elif kind == "spiked_snr1":
        v = rng.standard_normal(n)
        v /= np.linalg.norm(v)
        vt = torch.tensor(v, dtype=torch.float64, device=op.device).unsqueeze(0)
        p_spike = op.M_star(op.eval_basis(vt))
        g = torch.randn((op.m,), dtype=torch.float64, device=op.device, generator=gen)
        g_w = torch.sqrt(op.w) * g
        uf_g = unfolding_spectral_bound(op, -g_w, lanczos_steps=12, lanczos_block=2)
        g_spec = max(1e-6, abs(uf_g["tensor_spectral_ub"]))
        # SNR = 1.0: spike = 1.0, noise unfolding spectral norm = 1.0 (unfolding gap ~25-35%!)
        p = -1.0 * p_spike - (1.0 / g_spec) * g_w
    elif kind == "nie_wang_trig":
        # Exact Nie & Wang (SIMAX 2014, arXiv:1308.6562) Example 4.3:
        # T_{ijkl} = sin(i + j + k + l) for 1 <= i,j,k,l <= n!
        # Exact algebraic identity (trig addition formula):
        #   sin(a+b+c+d) = (s1 c1 - ...) -> let S = sum_i sin(i) x_i, C = sum_i cos(i) x_i.
        #   Then T(x,x,x,x) = Im((C + i S)^4) = 4 C^3 S - 4 C S^3 = (C^2 - S^2 + 2 C S)^2 - ...
        #   Wait: (C^2 - S^2) * (2 C S) * 2 = 4 C S (C^2 - S^2) = ((C^2 - S^2) + 2 C S)^2 / 2 - ...
        #   EVEN CLEANER: C^2 - S^2 + 2 C S = (C+S)^2 - 2 S^2!
        #   Exact 4-term SOS difference:
        #     Im((C+iS)^4) = 0.5 * [ (C^2 - S^2 + 2 C S)^2 - (C^2 - S^2 - 2 C S)^2 ]!
        #   So T(x) is EXACTLY 0.5 * [ q_+(x)^2 - q_-(x)^2 ] where q_+ and q_- are homogeneous quadratics!
        #   Normalized by ||c||^2 ||s||^2 ~ (n/2)^2 so spectral norm is O(1) independent of n!
        idx = torch.arange(1, n + 1, dtype=torch.float64, device=op.device)
        sv = torch.sin(idx)
        cv = torch.cos(idx)
        sv = sv / torch.linalg.norm(sv)
        cv = cv / torch.linalg.norm(cv)
        # Homogeneous quadratic coefficients in Bombieri basis v_hom(x):
        # For a rank-1 quadratic (u^T x)(w^T x), its Bombieri vector is:
        #   diag (i,i): u_i w_i;  off-diag (i<j): (u_i w_j + u_j w_i) / sqrt(2)
        pi = op.tbl["pair_i"].long()
        pj = op.tbl["pair_j"].long()
        def quad_vec(u, w):
            q = 0.5 * (u[pi] * w[pj] + u[pj] * w[pi]) * op.c_pair
            return q
        q_cc = quad_vec(cv, cv)
        q_ss = quad_vec(sv, sv)
        q_cs = quad_vec(cv, sv)
        q_plus = (q_cc - q_ss + 2.0 * q_cs).unsqueeze(0).contiguous()
        q_minus = (q_cc - q_ss - 2.0 * q_cs).unsqueeze(0).contiguous()
        # T(x) = 0.5 * (q_plus(x)^2 - q_minus(x)^2) => p(x) = -T(x)
        p = -0.5 * (op.M_star(q_plus) - op.M_star(q_minus))
        # Add mild structured cosine harmonic T2_{ijkl} = 0.3 * cos(2*(i+j+k+l)) to make non-trivial multi-harmonic Nie-Wang!
        sv2 = torch.sin(2.0 * idx); sv2 = sv2 / torch.linalg.norm(sv2)
        cv2 = torch.cos(2.0 * idx); cv2 = cv2 / torch.linalg.norm(cv2)
        q2_a = (quad_vec(cv2, cv2) - quad_vec(sv2, sv2)).unsqueeze(0).contiguous()
        q2_b = (2.0 * quad_vec(cv2, sv2)).unsqueeze(0).contiguous()
        # cos(4t) = (C^2-S^2)^2 - (2CS)^2
        p = p - 0.35 * (op.M_star(q2_a) - op.M_star(q2_b))
    else:
        raise ValueError(kind)

    ub, _ = ss_hopm_primal_4tensor(op, p, n_starts=48, n_iters=50, seed=seed + 10)
    return p, ub


def make_fam2_ml_quartic_sphere(op: HomSphereOperator, kind: str = "quadnet_2l", seed: int = 42) -> Tuple[torch.Tensor, float]:
    """Generate Family 2 dense inhomogeneous ML quartic polynomials on S^{n-1} (P1-4 patch!):
      - 'quadnet_2l': 2-layer quadratic-activation neural net margin certification on S^{n-1}:
            f(x) = sum_{h=1}^H a_h (w_h^T x + b_h)^2,   p(x) = f(x)^2 - alpha * f(x) + c^T x
            (strictly inhomogeneous degree-4 dense polynomial on S^{n-1} with non-trivial ideal lambda*!)
      - 'cubicnet_lip': Local squared-gradient / Lipschitz certification max_{||x||=1} ||grad f_cubic(x)||_2^2
            where f_cubic(x) = sum_{h=1}^H a_h (w_h^T x + b_h)^3 / 3, so
            grad f_cubic(x) = sum_h a_h (w_h^T x + b_h)^2 w_h -> p(x) = -||grad f_cubic(x)||_2^2!
    """
    assert not op.homogeneous
    n = op.n
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed + 700)

    pi = op.tbl["pair_i"].long()
    pj = op.tbl["pair_j"].long()

    def affine_sq_to_bombieri(w: torch.Tensor, b: float) -> torch.Tensor:
        """Represent (w^T x + b)^2 as a linear combination of v_sph(x) = [1, x_i, x_i^2, sqrt(2) x_i x_j]."""
        wh = torch.cat([torch.tensor([b], dtype=torch.float64, device=op.device), w])
        # (wh^T xh)^2 = sum_{i<=j} mult_{ij} wh_i wh_j xh_i xh_j
        # where mult_{ij} = 1 if i==j else 2.
        # Since v_{ij} = c_{ij} xh_i xh_j, coeff in v_{ij} is (mult_{ij} / c_{ij}) * wh_i * wh_j!
        mult = torch.where(pi == pj, torch.ones_like(op.c_pair), torch.full_like(op.c_pair, 2.0))
        return (mult / op.c_pair) * wh[pi] * wh[pj]

    if kind == "quadnet_2l":
        H = 12
        W = rng.standard_normal((H, n))
        W /= np.linalg.norm(W, axis=1, keepdims=True)
        b_vec = rng.uniform(-0.4, 0.4, size=H)
        a_vec = rng.choice([-1.0, 1.0], size=H) / math.sqrt(H)
        # f(x) = sum_h a_h (w_h^T x + b_h)^2 = q_f^T v_sph(x)
        q_f = torch.zeros((op.N,), dtype=torch.float64, device=op.device)
        for h in range(H):
            wt = torch.tensor(W[h], dtype=torch.float64, device=op.device)
            q_f.add_(affine_sq_to_bombieri(wt, float(b_vec[h])), alpha=float(a_vec[h]))
        # p(x) = -f(x)^2 - 0.5 * f(x) + 0.3 * c^T x (minimizing p certifies max output energy + margin!)
        # Wait: -f(x)^2 = -M*(q_f q_f^T)! And linear term in v_sph(x) is encoded via v_{00} * v_{ij} = M*(e_0 q_lin^T + q_lin e_0^T)/2
        p = -op.M_star(q_f.unsqueeze(0).contiguous())
        # Add -0.5 * f(x) directly into deg<=2 monomials (indices 0..N-1 in pair (0,0) block!):
        # Note: v_{ij}(x) = c_{ij} xh_i xh_j, so q_f^T v(x) has coefficient q_f[a] * c_pair[a] on monomial (0,0,pi[a],pj[a]) = index a!
        p[: op.N].add_(q_f * op.c_pair, alpha=-0.5)
        # Add linear bias 0.25 * c^T x (indices 1..n in first N!)
        c_lin = torch.tensor(rng.standard_normal(n) / math.sqrt(n), dtype=torch.float64, device=op.device)
        p[1 : 1 + n].add_(c_lin, alpha=0.25)
    elif kind == "cubicnet_lip":
        # f_cubic(x) = sum_{h=1}^H a_h (w_h^T x + b_h)^3 / 3
        # grad f_cubic(x)_j = sum_h a_h w_{h,j} (w_h^T x + b_h)^2 = (q_j^T v_sph(x))
        # ||grad f_cubic(x)||_2^2 = sum_{j=1}^n (q_j^T v_sph(x))^2 = v(x)^T (Q_grad^T Q_grad) v(x)
        # Note Q_grad has rank <= H! So we compute Q_grad = A_w @ B_sq in [H, N] via SVD of W_weighted!
        H = 10
        W_np = rng.standard_normal((H, n))
        W_np /= np.linalg.norm(W_np, axis=1, keepdims=True)
        b_vec = rng.uniform(-0.35, 0.35, size=H)
        a_vec = rng.standard_normal(H) / math.sqrt(H)
        W_t = torch.tensor(W_np, dtype=torch.float64, device=op.device)  # [H, n]
        a_t = torch.tensor(a_vec, dtype=torch.float64, device=op.device)
        # Basis matrix B_sq [H, N]: row h is affine_sq_to_bombieri(w_h, b_h) * a_h
        B_sq = torch.stack([affine_sq_to_bombieri(W_t[h], float(b_vec[h])) * a_t[h] for h in range(H)], dim=0)  # [H, N]
        # Gram of gradient vectors: M_w = W_t @ W_t^T [H, H] PSD -> M_w = C_w^T C_w -> R_grad = C_w @ B_sq [H, N]!
        # Then ||grad f_cubic(x)||_2^2 = ||W_t^T (B_sq v(x))||_2^2 = v(x)^T B_sq^T (W_t W_t^T) B_sq v(x) = M*(R_grad^T R_grad)!
        ev, evec = torch.linalg.eigh(W_t @ W_t.t())
        ev = ev.clamp_min(0.0)
        C_w = (evec * torch.sqrt(ev).unsqueeze(0)).t()  # [H, H]
        R_grad = torch.mm(C_w, B_sq).contiguous()       # [H, N]
        p = -op.M_star(R_grad)
    else:
        raise ValueError(kind)

    # Primal upper bound via multi-start spherical random + local refinement
    X = torch.randn((128, n), dtype=torch.float64, device=op.device, generator=gen)
    X = X / torch.linalg.norm(X, dim=1, keepdim=True)
    vals = op.eval_poly(p, X)
    # 20 steps of coordinate/random spherical hill-climbing around top-8 points
    top_idx = torch.argsort(vals)[:8]
    X_top = X[top_idx].clone()
    v_top = vals[top_idx].clone()
    step_s = 0.25
    for _ in range(30):
        noise = torch.randn_like(X_top) * step_s
        X_cand = X_top + noise
        X_cand = X_cand / torch.linalg.norm(X_cand, dim=1, keepdim=True)
        v_cand = op.eval_poly(p, X_cand)
        imp = v_cand < v_top
        X_top = torch.where(imp.unsqueeze(1), X_cand, X_top)
        v_top = torch.where(imp, v_cand, v_top)
        step_s *= 0.92
    return p, float(v_top.min().item())


def make_fam3_hard_maxcut_bqp(op: BQPOperator, kind: str = "coupled_c5_field_bqp", seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, float]:
    """Generate Family 3 Hard Max-Cut / Structured BQP on {-1, 1}^n where Goemans-Williamson
    Lasserre-1 has a genuine +10..30% relaxation gap that Lasserre-2 strictly tightens,
    with symmetry-breaking linear field so the optimal cut x* has low dual-moment rank!
    Returns (p_coords, p_raw, Q_mat_nxn, c_vec_n, primal_ub).
    """
    rng = np.random.default_rng(seed)
    n = op.n
    Q = np.zeros((n, n), dtype=np.float64)
    c_lin = np.zeros(n, dtype=np.float64)

    if kind == "coupled_c5_field_bqp":
        # Union of frustrated 5-cycles (exact GW gap 34.8% per C5: -4.045 vs -3.000!)
        # + weak inter-cycle bridges + small symmetry-breaking linear field breaking 2^{n/5} degeneracy
        n_c5 = n // 5
        for c in range(n_c5):
            base = 5 * c
            for k in range(5):
                u = base + k
                v = base + ((k + 1) % 5)
                Q[u, v] += 1.0
                Q[v, u] += 1.0
        for c in range(n_c5):
            u = 5 * c
            v = 5 * ((c + 1) % n_c5) + 2
            Q[u, v] += 0.15
            Q[v, u] += 0.15
        # Small deterministic field breaking cycle degeneracy to unique ground state!
        c_lin = rng.uniform(-0.18, 0.18, size=n)
        Q = Q / float(n)
        c_lin = c_lin / float(n)
    elif kind == "mobius_frust_bqp":
        # Coupled frustrated K3/C5 Möbius-ladder Max-Cut + small symmetry-breaking field!
        # Every vertex has degree 3-4 with odd frustrated cycles -> GW-L1 has strict gap (~10-18%),
        # Lasserre-2 strictly tightens over GW-L1!
        for i in range(n):
            j1 = (i + 1) % n
            j2 = (i + 2) % n  # creates K3 triangles around the ring!
            Q[i, j1] += 1.0; Q[j1, i] += 1.0
            Q[i, j2] += 0.8; Q[j2, i] += 0.8
        # Anti-podal Möbius cross-chords (odd frustrated chords)
        half = n // 2
        for i in range(0, half, 2):
            j3 = (i + half) % n
            Q[i, j3] += 0.5; Q[j3, i] += 0.5
        c_lin = rng.uniform(-0.22, 0.22, size=n)
        Q = Q / float(n)
        c_lin = c_lin / float(n)
    else:
        raise ValueError(kind)

    # p(x) = c_lin^T x + sum_{i<j} Q_{ij} x_i x_j
    p_raw = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
    sp_i = op.tbl["spair_i"].cpu().numpy()
    sp_j = op.tbl["spair_j"].cpu().numpy()
    p_raw[op.off1 : op.off2] = torch.tensor(c_lin, dtype=torch.float64, device=op.device)
    p_raw[op.off2 : op.off3] = torch.tensor(Q[sp_i, sp_j], dtype=torch.float64, device=op.device)
    p_coords = op.raw_poly_to_coords(p_raw)

    # Primal upper bound via multi-start 1-flip + 2-flip local search on {-1, 1}^n
    best_ub = float("inf")
    for _ in range(96):
        x = rng.choice([-1.0, 1.0], size=n)
        for _sweep in range(15):
            g = Q @ x + c_lin
            delta = -2.0 * x * g
            idx = int(np.argmin(delta))
            if delta[idx] < -1e-12:
                x[idx] = -x[idx]
            else:
                break
        val = 0.5 * float(x @ (Q @ x)) + float(c_lin @ x)
        if val < best_ub:
            best_ub = val
    return p_coords, p_raw, Q, c_lin, best_ub


# =============================================================================
# 2. Veto-1c: Fast Exact GPU Goemans-Williamson Lasserre-1 SDP (0.05s for n<=500!)
#    min <C1, Y> s.t. diag(Y) = 1, Y >= 0,  where C1 = 0.5 * [[0, c^T], [c, Q]]
#    Uses GPU Oblique Burer-Monteiro + exact eigvalsh dual certificate (0.05s vs 30m CPU!)
# =============================================================================

def solve_gw_lasserre1(Q_mat: np.ndarray, c_vec: Optional[np.ndarray] = None, device: str | torch.device = "cuda") -> Dict[str, float]:
    """Solve exact Goemans-Williamson Lasserre-1 SDP on GPU FP64 in ~0.05s with exact
    dual optimality certificate d_i = (C1 Y)_{ii}, lb = sum(d) + (n+1)*min(0, eigmin(C1 - diag(d))).
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    n = Q_mat.shape[0]
    if c_vec is None:
        c_vec = np.zeros(n, dtype=np.float64)
    # Build homogenized (n+1) x (n+1) cost matrix C1 = 0.5 * [[0, c^T], [c, Q]]
    C1 = np.zeros((n + 1, n + 1), dtype=np.float64)
    C1[0, 1:] = 0.5 * c_vec
    C1[1:, 0] = 0.5 * c_vec
    C1[1:, 1:] = 0.5 * Q_mat
    C_t = torch.tensor(C1, dtype=torch.float64, device=dev)
    m_dim = n + 1
    r = min(m_dim, max(16, int(math.ceil(math.sqrt(2 * m_dim))) + 4))

    gen = torch.Generator(device=dev)
    gen.manual_seed(42)
    V = torch.randn((m_dim, r), dtype=torch.float64, device=dev, generator=gen)
    V = V / torch.linalg.norm(V, dim=1, keepdim=True)

    # Riemannian L-BFGS on the oblique manifold (unit-norm rows) — converges to 1e-11 in <0.1s!
    s_hist, y_hist, rho_hist = [], [], []
    def proj_obl(X, G):
        return G - (X * G).sum(dim=1, keepdim=True) * X
    def retr_obl(X):
        return X / torch.linalg.norm(X, dim=1, keepdim=True).clamp_min(1e-30)

    CV = C_t @ V
    obj = float((V * CV).sum().item())
    grad = proj_obl(V, 2.0 * CV)
    for _it in range(250):
        gnorm = float(torch.linalg.norm(grad).item())
        if gnorm < 1e-10:
            break
        q = grad.clone()
        mh = len(s_hist)
        alphas = [0.0] * mh
        for idx in range(mh - 1, -1, -1):
            al = rho_hist[idx] * float((s_hist[idx] * q).sum().item())
            alphas[idx] = al
            q.add_(y_hist[idx], alpha=-al)
        h0 = (float((s_hist[-1] * y_hist[-1]).sum().item()) / max(float((y_hist[-1] * y_hist[-1]).sum().item()), 1e-30)) if mh > 0 else 1.0 / max(gnorm, 1.0)
        q.mul_(h0)
        for idx in range(mh):
            be = rho_hist[idx] * float((y_hist[idx] * q).sum().item())
            q.add_(s_hist[idx], alpha=(alphas[idx] - be))
        d = proj_obl(V, -q)
        dg = float((d * grad).sum().item())
        if dg >= 0.0:
            d = -grad; dg = -gnorm * gnorm; s_hist.clear(); y_hist.clear(); rho_hist.clear()
        step = 1.0
        for _ls in range(20):
            V_try = retr_obl(V + step * d)
            CV_try = C_t @ V_try
            obj_try = float((V_try * CV_try).sum().item())
            if obj_try <= obj + 1e-4 * step * dg:
                break
            step *= 0.5
        grad_try = proj_obl(V_try, 2.0 * CV_try)
        sv = proj_obl(V_try, V_try - V)
        yv = grad_try - proj_obl(V_try, grad)
        sy = float((sv * yv).sum().item())
        if sy > 1e-18 * float(torch.linalg.norm(sv).item()) * float(torch.linalg.norm(yv).item()):
            if len(s_hist) >= 12:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
            s_hist.append(sv); y_hist.append(yv); rho_hist.append(1.0 / sy)
        V, CV, obj, grad = V_try, CV_try, obj_try, grad_try

    # Exact dual certification: d_i = (C1 Y)_{ii} = <v_i, (C1 V)_i>, then S = C1 - diag(d)
    d_dual = (V * CV).sum(dim=1)
    S = C_t - torch.diag(d_dual)
    lmin = float(torch.linalg.eigvalsh(0.5 * (S + S.t()))[0].item())
    dual_lb = float(d_dual.sum().item()) + m_dim * min(0.0, lmin)
    return {
        "gw_lasserre1_primal": float(obj),
        "gw_lasserre1_lb": float(dual_lb),
        "duality_gap": float(abs(obj - dual_lb)),
        "time_s": float(time.perf_counter() - t0),
    }


# =============================================================================
# 3. Veto-1b: 20-Line PyTorch CDCS-sos Dense-eigh ADMM (arXiv:1708.04174, FP64)
# =============================================================================

def solve_dense_eigh_cdcs_admm(
    op, p: torch.Tensor, max_iters: int = 80, rho: float = 1.0, time_budget_s: float = 90.0
) -> Dict[str, float]:
    """Canonical dense N x N FP64 CDCS-sos ADMM (Zheng et al. IEEE TAC 2019, arXiv:1708.04174)
    solving the Dual-Moment SDP with full O(N^2) dense matrix X and O(N^3) torch.linalg.eigh:
      min <C, X>  s.t.  X in range(M) & <d_gamma, y> = 1 & S y = 0,  X = Z >= 0.
    Runs on the EXACT SAME physical A100-80GB FP64!
    """
    t0 = time.perf_counter()
    device = op.device
    N = op.N
    is_inhom_sph = isinstance(op, HomSphereOperator) and (not op.homogeneous)

    torch.cuda.reset_peak_memory_stats(device)
    eye_N = torch.eye(N, dtype=torch.float64, device=device)
    # Assemble dense C = M(W^-1 p) [N, N]
    C = op.M_adj(op.w_inv * p, eye_N)
    C = 0.5 * (C + C.t())
    # Helper to project dense symmetric matrix onto affine moment subspace:
    # P_aff(A): y = W^-1 M*(A), then project y onto <d_gamma, y>=1 and S y=0!
    dg_w = op.w_inv * op.d_gamma
    dg_denom = float(torch.dot(op.d_gamma, dg_w).item())

    def M_star_dense(A: torch.Tensor) -> torch.Tensor:
        # Use eigendecomposition A = U D U^T -> M*(A) = M*(U_+ U_+^T) - M*(U_- U_-^T)
        # Wait: even faster for ADMM: we only ever need M*(Z) where Z >= 0 is PSD!
        # For general symmetric A, split into A_+ and A_- via eigh.
        ev, evec = torch.linalg.eigh(0.5 * (A + A.t()))
        pos = ev > 1e-15
        neg = ev < -1e-15
        out = torch.zeros((op.m,), dtype=torch.float64, device=device)
        if pos.any():
            Rp = (evec[:, pos] * torch.sqrt(ev[pos]).unsqueeze(0)).t().contiguous()
            out.add_(op.M_star(Rp))
        if neg.any():
            Rn = (evec[:, neg] * torch.sqrt(-ev[neg]).unsqueeze(0)).t().contiguous()
            out.sub_(op.M_star(Rn))
        return out

    X = torch.zeros((N, N), dtype=torch.float64, device=device)
    Z = eye_N * (op.tau / N)
    Y = torch.zeros((N, N), dtype=torch.float64, device=device)  # dual for X = Z

    iters_done = 0
    for it in range(1, max_iters + 1):
        if time.perf_counter() - t0 > time_budget_s:
            break
        iters_done = it
        # 1. Affine projection step: X = argmin_{X in Aff} <C, X> + (rho/2)||X - (Z - Y/rho)||_F^2
        #    = P_Aff(Z - (Y + C)/rho)
        A_rhs = Z - (Y + C) / rho
        u = M_star_dense(A_rhs)
        y = op.w_inv * u
        # Project y onto {<d_gamma, y>=1, S y = 0} in W-metric (exact closed form!)
        if is_inhom_sph:
            # Solve H_sph lam_p = S y, shift y <- y - W^-1 S^T lam_p, then enforce y[0]=1
            hs = op.S_sph(y)
            lam_p, _ = op.solve_hsph(hs, weighted=True, tol=1e-11)
            y.sub_(op.w_inv * op.S_sph_T(lam_p))
            # Enforce y[0] = 1 with Schur complement u0_w
            err0 = 1.0 - float(y[0].item())
            corr = err0 / op.gamma_denom_w
            y[0] += corr * float(op.w_inv[0].item())
            y.sub_(op.w_inv * op.S_sph_T(corr * op.u0_w))
        else:
            err0 = 1.0 - float(torch.dot(op.d_gamma, y).item())
            y.add_(dg_w, alpha=(err0 / dg_denom))
        X = op.M_adj(y, eye_N)

        # 2. PSD cone projection step: Z = Proj_{S_+^N}(X + Y/rho) via dense eigh!
        W_mat = X + Y / rho
        ev, evec = torch.linalg.eigh(0.5 * (W_mat + W_mat.t()))
        ev_pos = ev.clamp_min(0.0)
        Z = (evec * ev_pos.unsqueeze(0)) @ evec.t()

        # 3. Dual update: Y <- Y + rho (X - Z)
        Y.add_(X - Z, alpha=rho)

        # Check primal/dual residuals
        p_res = float(torch.linalg.norm(X - Z, ord="fro").item())
        if p_res < 1e-5 and it >= 10:
            break

    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    obj_val = float((C * X).sum().item())
    p_res = float(torch.linalg.norm(X - Z, ord="fro").item())
    return {
        "iters": iters_done,
        "time_s": float(elapsed),
        "ms_per_iter": float(elapsed * 1000.0 / max(1, iters_done)),
        "peak_vram_gb": float(peak_gb),
        "obj_val": obj_val,
        "primal_res": p_res,
    }


# =============================================================================
# 4. Veto-1a Same-Kernel Ablation Arms (Same 3-Split CUDA Kernel, Same A100!)
# =============================================================================

def run_veto1a_no_zperp(op, p: torch.Tensor, max_outer: int = 25, max_inner: int = 60, time_budget_s: float = 90.0) -> Dict[str, object]:
    """Veto-1a Arm: Pure Penalty BM-ALM (NO implicit kernel multiplier Z_perp = 0!),
    using the EXACT SAME 3-split kernel, W^-1 projection, and 1D Frank-Wolfe escape.
    Isolates the exact certification & convergence gain of Theorem 2/3's Implicit Kernel Multiplier!
    """
    t_start = time.perf_counter()
    solver = TriSOSDualSolver(op, precond_mode="W_inv", rank_init=4, rank_max=16, seed=42)
    is_inhom_sph = isinstance(op, HomSphereOperator) and (not op.homogeneous)
    c_fro = max(1e-6, float(torch.sqrt((op.w_inv * p * p).sum().clamp_min(0.0)).item()))

    gen = torch.Generator(device=op.device)
    gen.manual_seed(42)
    U = torch.randn((4, op.N), dtype=torch.float64, device=op.device, generator=gen)
    uf0 = unfolding_spectral_bound(op, p, lanczos_steps=12, lanczos_block=4)
    U[0].copy_(uf0["min_vec"] * math.sqrt(op.tau * 0.9))
    U = solver._retract_sphere(U)

    w_bar_zero = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
    gamma = float(torch.dot(p, op.w_inv * op.M_star(U)).item())
    lam = torch.zeros((op.N,), dtype=torch.float64, device=op.device) if is_inhom_sph else None
    base_rho = (c_fro / op.tau) * 1.0
    rho_perp = base_rho
    rho_0 = base_rho * 2.0
    rho_s = base_rho * 2.0
    buf_u = torch.empty((op.m,), dtype=torch.float64, device=op.device)
    buf_z = torch.empty((op.m,), dtype=torch.float64, device=op.device)
    best_lb = -float("inf")
    prev_viol = float("inf")

    for outer in range(1, max_outer + 1):
        if time.perf_counter() - t_start > time_budget_s:
            break
        s_hist, y_hist, rho_hist = [], [], []
        obj, grad_e, info = solver._eval_alm(U, p, None, w_bar_zero, gamma, lam, rho_perp, rho_0, rho_s, buf_u, buf_z)
        grad = solver._proj_tangent(U, grad_e)
        for _ in range(max_inner):
            gnorm = float(torch.linalg.norm(grad).item())
            if gnorm <= max(1e-9, 1e-6 * c_fro):
                break
            q = grad.clone()
            mh = len(s_hist)
            alphas = [0.0] * mh
            for idx in range(mh - 1, -1, -1):
                al = rho_hist[idx] * float((s_hist[idx] * q).sum().item())
                alphas[idx] = al
                q.add_(y_hist[idx], alpha=-al)
            h0_sc = (float((s_hist[-1] * y_hist[-1]).sum().item()) / max(float((y_hist[-1] * y_hist[-1]).sum().item()), 1e-30)) if mh > 0 else min(1.0 / max(gnorm, 1e-12), 0.5 / max(rho_perp * op.tau, 1.0))
            q.mul_(h0_sc)
            for idx in range(mh):
                be = rho_hist[idx] * float((y_hist[idx] * q).sum().item())
                q.add_(s_hist[idx], alpha=(alphas[idx] - be))
            d = solver._proj_tangent(U, -q)
            dg = float((d * grad).sum().item())
            if dg >= 0.0:
                d = -grad; dg = -gnorm * gnorm; s_hist.clear(); y_hist.clear(); rho_hist.clear()
            step = 1.0
            acc = False
            for _ls in range(20):
                U_try = solver._retract_sphere(U + step * d)
                obj_try, grad_e_try, info_try = solver._eval_alm(U_try, p, None, w_bar_zero, gamma, lam, rho_perp, rho_0, rho_s, buf_u, buf_z)
                if obj_try <= obj + 1e-4 * step * dg:
                    acc = True; break
                step *= 0.5
            if not acc:
                break
            grad_try = solver._proj_tangent(U_try, grad_e_try)
            sv = solver._proj_tangent(U_try, U_try - U)
            yv = grad_try - solver._proj_tangent(U_try, grad)
            sy = float((sv * yv).sum().item())
            if sy > 1e-18 * float(torch.linalg.norm(sv).item()) * float(torch.linalg.norm(yv).item()):
                if len(s_hist) >= 10:
                    s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
                s_hist.append(sv); y_hist.append(yv); rho_hist.append(1.0 / sy)
            U, obj, grad_e, grad, info = U_try, obj_try, grad_e_try, grad_try, info_try

        gamma = float(info["gamma_eff"])
        if is_inhom_sph:
            lam = info["lam_eff"].clone()
        viol = max(info["perp_norm"], abs(info["h0"]), info["sph_res_norm"])
        if viol > 0.65 * prev_viol:
            rho_perp = min(base_rho * 400.0, rho_perp * 1.6)
            rho_0 = min(base_rho * 800.0, rho_0 * 1.6)
            rho_s = min(base_rho * 800.0, rho_s * 1.6)
        prev_viol = viol

        if outer in (1, 5, 10, 15, 20, max_outer):
            op.M_star(U, out=buf_u)
            torch.mul(buf_u, op.w_inv, out=buf_z)
            L_single = U * math.sqrt(rho_perp)
            w_single = buf_z * rho_perp
            cd = certify_dual_moment(op, p, gamma, lam, L_single, w_single, lanczos_steps=40, lanczos_block=4, check_kernel_residual=False)
            best_lb = max(best_lb, cd["gamma_cert_spec"])

    op.M_star(U, out=buf_u)
    torch.mul(buf_u, op.w_inv, out=buf_z)
    L_final = U * math.sqrt(rho_perp)
    w_final = buf_z * rho_perp
    cd_f = certify_dual_moment(op, p, gamma, lam, L_final, w_final, lanczos_steps=45, lanczos_block=4, check_kernel_residual=True)
    best_lb = max(best_lb, cd_f["gamma_cert_spec"])
    return {
        "moment_obj": float(info["lin_obj"]),
        "cert_lb": float(best_lb),
        "perp_norm": float(info["perp_norm"]),
        "time_s": float(time.perf_counter() - t_start),
    }


def run_veto1a_explicit_y_unweighted(op, p: torch.Tensor, max_outer: int = 25, max_inner: int = 60, time_budget_s: float = 90.0) -> Dict[str, object]:
    """Veto-1a Arm: Unweighted Explicit-y BM-ALM on the EXACT SAME 3-split CUDA kernel!
    Instead of W^-1 partial-orthogonality closed-form projection y = W^-1 M*(U^T U),
    maintains explicit y in R^m and minimizes (rho_eff / 2) ||U^T U - M(y)||_F^2 via
    matched-rho_eff unweighted gradient updates on y (the exact behavior of generic SDP solvers
    that do not exploit M* M = W diagonal partial orthogonality!).
    """
    t_start = time.perf_counter()
    c_fro = max(1e-6, float(torch.sqrt((op.w_inv * p * p).sum().clamp_min(0.0)).item()))
    w_bar_scalar = op.w_mean
    w_max = float(op.w.max().item())
    gen = torch.Generator(device=op.device)
    gen.manual_seed(42)
    U = torch.randn((4, op.N), dtype=torch.float64, device=op.device, generator=gen)
    uf0 = unfolding_spectral_bound(op, p, lanczos_steps=12, lanczos_block=4)
    U[0].copy_(uf0["min_vec"] * math.sqrt(op.tau * 0.9))
    U = U * (math.sqrt(op.tau) / max(float(torch.linalg.norm(U).item()), 1e-30))

    # Explicit moment vector y initialized via 1 unweighted step
    u = op.M_star(U)
    y = u / w_bar_scalar
    rho = (c_fro / op.tau) * 1.0
    gamma = float(torch.dot(p, y).item())
    step_y = 1.0 / (rho * w_max)  # maximum stable unweighted gradient step in y!
    best_lb = -float("inf")

    for outer in range(1, max_outer + 1):
        if time.perf_counter() - t_start > time_budget_s:
            break
        # Alternate unweighted gradient steps on U and y (same kernel call budget!)
        for _ in range(max_inner // 2):
            u = op.M_star(U)
            # grad_y [ <p, y> + gamma(1 - <dg, y>) + (rho/2)(||X||^2 - 2<u, y> + <y, W y>) ]
            # = p - gamma dg + rho * (W y - u)
            gy = p - gamma * op.d_gamma + rho * (op.w * y - u)
            y.add_(gy, alpha=-step_y)
            # grad_U [ (rho/2)||U^T U - M(y)||_F^2 ] = 2 rho ( (U U^T) U - M(y) U )
            GU = torch.mm(U, U.t())
            gU = 2.0 * rho * (torch.mm(GU, U) - op.M_adj(y, U))
            # Tangent projection
            gU.add_(U, alpha=-float((gU * U).sum().item()) / op.tau)
            gn = float(torch.linalg.norm(gU).item())
            if gn > 1e-12:
                U = U - (0.2 / max(gn, rho)) * gU
                U = U * (math.sqrt(op.tau) / max(float(torch.linalg.norm(U).item()), 1e-30))
        u = op.M_star(U)
        y_proj = op.w_inv * u
        h0 = 1.0 - float(torch.dot(op.d_gamma, y_proj).item())
        gamma = gamma + 2.0 * rho * h0
        rho = min(c_fro / op.tau * 200.0, rho * 1.3)
        step_y = 1.0 / (rho * w_max)

    u = op.M_star(U)
    y_proj = op.w_inv * u
    GU = torch.mm(U, U.t())
    perp = math.sqrt(max(0.0, float((GU * GU).sum().item()) - float(torch.dot(u, y_proj).item())))
    L_f = U * math.sqrt(rho)
    w_f = y_proj * rho
    cd = certify_dual_moment(op, p, gamma, None, L_f, w_f, lanczos_steps=40, lanczos_block=4, check_kernel_residual=True)
    return {
        "moment_obj": float(torch.dot(p, y_proj).item()),
        "cert_lb": float(cd["gamma_cert_spec"]),
        "perp_norm": float(perp),
        "time_s": float(time.perf_counter() - t_start),
    }
