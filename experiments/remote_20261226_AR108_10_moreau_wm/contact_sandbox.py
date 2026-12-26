"""Exact Double-Precision Moreau-Jean Multi-Body Coupled Contact Sandbox (P0-2 & P0-6).

Provides:
  1. Exact 4-Block & 6-Block Wall-Push Chain Delassus QVI Generator (P0-2 solver benchmark)
  2. CoupledChainWall2D: 4 unequal-mass rigid blocks pushed into oblique frictional walls
     (high multi-contact simultaneity >30% where off-diagonal Delassus G_nn/G_tt is essential)
  3. StickSlipCorner3D + FreeFlightSmooth3D (G27 guardrail, Anitescu sliding dilatancy drift,
     unsupervised contact AUROC, and blind unseen low-friction OOD generalization)

Strictly float64 solver -> float32 observations, zero t=0 friction leakage.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


def build_nblock_wall_chain_qvi(
    n_blocks: int = 4,
    mu: float = 0.6,
    masses: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Build exact physical block-decoupled Delassus matrices (G_nn, G_tt, b_n, b_t)
    for an N-block rigid chain pushed into a rigid wall with oblique tangential load.

    Contacts c = 0..N-2 are inter-block (c, c+1); contact c = N-1 is block N-1 vs rigid wall.
    Exact normal Delassus is tridiagonal SPD:
      G_nn[c, c] = 1/m_c + 1/m_{c+1} (for c < N-1),  G_nn[N-1, N-1] = 1/m_{N-1}
      G_nn[c, c+1] = G_nn[c+1, c] = -1/m_{c+1}
    Exact tangential Delassus is identical tridiagonal SPD on each of the 2 tangent axes
    (with slight oblique anisotropy so 2x2 spectral block step is non-trivial).
    """
    if masses is None:
        base = [1.0, 1.4, 0.9, 1.2, 0.8, 1.3]
        masses = np.array([base[i % len(base)] for i in range(n_blocks)], dtype=np.float64)
    inv_m = 1.0 / masses
    C = n_blocks

    G_nn = np.zeros((C, C), dtype=np.float64)
    for c in range(C - 1):
        G_nn[c, c] = inv_m[c] + inv_m[c + 1]
        G_nn[c, c + 1] = -inv_m[c + 1]
        G_nn[c + 1, c] = -inv_m[c + 1]
    G_nn[C - 1, C - 1] = inv_m[C - 1]

    # Tangential 2D coupled Delassus (2C x 2C) with slight oblique shear anisotropy
    G_tt = np.zeros((2 * C, 2 * C), dtype=np.float64)
    for i in range(C):
        for j in range(C):
            g = G_nn[i, j]
            G_tt[2 * i, 2 * j] = g
            G_tt[2 * i + 1, 2 * j + 1] = 1.15 * g
            if i == j:
                G_tt[2 * i, 2 * j + 1] = 0.12 * g
                G_tt[2 * i + 1, 2 * j] = 0.12 * g

    # Block 0 pushed strongly into the chain (v_free_n0 = +3.0 -> b_n[0] = -3.0) with oblique shear
    b_n = np.zeros((C,), dtype=np.float64)
    b_n[0] = -3.0
    for c in range(1, C):
        b_n[c] = -0.25 * (C - c) / float(C)

    b_t = np.zeros((2 * C,), dtype=np.float64)
    for c in range(C):
        b_t[2 * c] = -2.2 + 0.3 * c
        b_t[2 * c + 1] = 0.9 * ((-1.0) ** c)

    mu_vec = np.full((C,), float(mu), dtype=np.float64)

    # Exact float64 machine-precision reference solution via 2000-sweep Block-PGS
    lam_n = np.zeros((C,), dtype=np.float64)
    for _ in range(2000):
        max_d = 0.0
        for c in range(C):
            w = b_n[c] + float(np.dot(G_nn[c], lam_n))
            nxt = max(0.0, lam_n[c] - w / G_nn[c, c])
            max_d = max(max_d, abs(nxt - lam_n[c]))
            lam_n[c] = nxt
        if max_d < 1e-13:
            break

    lam_t = np.zeros((2 * C,), dtype=np.float64)
    s_steps = np.zeros((C,), dtype=np.float64)
    for c in range(C):
        p, q = 2 * c, 2 * c + 1
        a, d, e = G_tt[p, p], G_tt[q, q], G_tt[p, q]
        s_steps[c] = 0.5 * (a + d + math.hypot(a - d, 2.0 * e))
    for _ in range(2000):
        max_d = 0.0
        for c in range(C):
            p, q = 2 * c, 2 * c + 1
            wp = b_t[p] + float(np.dot(G_tt[p], lam_t))
            wq = b_t[q] + float(np.dot(G_tt[q], lam_t))
            up = lam_t[p] - wp / s_steps[c]
            uq = lam_t[q] - wq / s_steps[c]
            rad = mu_vec[c] * lam_n[c]
            rn = math.hypot(up, uq)
            if lam_n[c] <= 0.0:
                np_, nq_ = 0.0, 0.0
            elif rn > rad and rn > 1e-14:
                np_, nq_ = up * (rad / rn), uq * (rad / rn)
            else:
                np_, nq_ = up, uq
            max_d = max(max_d, abs(np_ - lam_t[p]), abs(nq_ - lam_t[q]))
            lam_t[p], lam_t[q] = np_, nq_
        if max_d < 1e-13:
            break

    return {
        "G_nn": G_nn.astype(np.float32),
        "G_tt": G_tt.astype(np.float32),
        "b_n": b_n.astype(np.float32),
        "b_t": b_t.astype(np.float32),
        "mu": mu_vec.astype(np.float32),
        "lam_n_exact": lam_n.astype(np.float32),
        "lam_t_exact": lam_t.astype(np.float32),
    }


def _solve_pgs_moreau_2d(
    J_n: np.ndarray,
    J_t: np.ndarray,
    M_inv: np.ndarray,
    v_free: np.ndarray,
    mu_vec: np.ndarray,
    restitution: float = 0.0,
    v_prev: np.ndarray | None = None,
    max_iters: int = 200,
    tol: float = 1e-11,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact non-dilatant Moreau-Jean PGS solver for 2D contacts."""
    m = J_n.shape[0]
    if m == 0:
        return v_free.copy(), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    Jn_Minv = J_n * M_inv[None, :]
    Jt_Minv = J_t * M_inv[None, :]
    d_n = np.sum(Jn_Minv * J_n, axis=1) + 1e-12
    d_t = np.sum(Jt_Minv * J_t, axis=1) + 1e-12

    b_n = np.zeros(m, dtype=np.float64)
    if restitution > 0.0 and v_prev is not None:
        vn_prev = J_n @ v_prev
        b_n = np.where(vn_prev < -0.1, restitution * vn_prev, 0.0)

    v = v_free.copy()
    lam_n = np.zeros(m, dtype=np.float64)
    lam_t = np.zeros(m, dtype=np.float64)

    for _ in range(max_iters):
        max_delta = 0.0
        for c in range(m):
            vn = float(np.dot(J_n[c], v)) + b_n[c]
            old_n = lam_n[c]
            new_n = max(0.0, old_n - vn / d_n[c])
            dn = new_n - old_n
            if dn != 0.0:
                lam_n[c] = new_n
                v += Jn_Minv[c] * dn
                if abs(dn) > max_delta:
                    max_delta = abs(dn)

            vt = float(np.dot(J_t[c], v))
            old_t = lam_t[c]
            bound = mu_vec[c] * lam_n[c]
            new_t = min(bound, max(-bound, old_t - vt / d_t[c]))
            dt_imp = new_t - old_t
            if dt_imp != 0.0:
                lam_t[c] = new_t
                v += Jt_Minv[c] * dt_imp
                if abs(dt_imp) > max_delta:
                    max_delta = abs(dt_imp)
        if max_delta < tol:
            break

    return v, lam_n, lam_t


class CoupledChainWall2D:
    """4 unequal-mass rigid blocks pushed into a walled frictional arena (P0-2 coupled chain).

    State s_t in R^16: [x0,y0, x1,y1, x2,y2, x3,y3, vx0,vy0, vx1,vy1, vx2,vy2, vx3,vy3].
    Action a_t in [-1, 1]^2: 2D pusher force on Block 0.
    Produces high simultaneous multi-contact density (>30% frames with >=2 coupled contacts).
    """

    obs_dim = 16
    action_dim = 2
    action_limit = 1.0
    control_hz = 20.0
    dt = 0.05

    def __init__(self):
        self.n_bodies = 4
        self.masses = np.array([1.0, 1.5, 1.2, 0.8], dtype=np.float64)
        self.M_inv = np.repeat(1.0 / self.masses, 2)  # (8,)
        self.radius = 0.22
        self.wx = 1.35
        self.wy = 0.65
        self.f_max = 26.0
        self.gravity = 4.0
        self.drag = 0.06
        self.restitution = 0.10

    def sample_init_state(self, rng: np.random.Generator) -> np.ndarray:
        """Sample 4-block chain strictly independent of mu (zero t=0 leakage)."""
        # Compact chain near right wall so pusher compresses all 4 blocks into simultaneous wall contact
        x3 = self.wx - self.radius - rng.uniform(0.01, 0.14)
        x2 = x3 - 2.0 * self.radius - rng.uniform(0.01, 0.12)
        x1 = x2 - 2.0 * self.radius - rng.uniform(0.01, 0.12)
        x0 = x1 - 2.0 * self.radius - rng.uniform(0.02, 0.18)

        y0 = rng.uniform(-0.28, 0.28)
        y1 = np.clip(y0 + rng.uniform(-0.18, 0.18), -0.38, 0.38)
        y2 = np.clip(y1 + rng.uniform(-0.18, 0.18), -0.38, 0.38)
        y3 = np.clip(y2 + rng.uniform(-0.18, 0.18), -0.38, 0.38)

        vx0 = rng.uniform(0.2, 1.8)
        vy0 = rng.uniform(-0.8, 0.8)
        vx1 = rng.uniform(-0.2, 0.4)
        vy1 = rng.uniform(-0.3, 0.3)
        vx2 = rng.uniform(-0.2, 0.3)
        vy2 = rng.uniform(-0.3, 0.3)
        vx3 = rng.uniform(-0.1, 0.2)
        vy3 = rng.uniform(-0.2, 0.2)
        return np.array(
            [x0, y0, x1, y1, x2, y2, x3, y3, vx0, vy0, vx1, vy1, vx2, vy2, vx3, vy3],
            dtype=np.float64,
        )

    def step(self, state: np.ndarray, action: np.ndarray, mu: float) -> Tuple[np.ndarray, Dict[str, float]]:
        q = state[:8].copy()
        v = state[8:].copy()
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        f_ext = np.zeros(8, dtype=np.float64)
        f_ext[0] = self.f_max * a[0]
        f_ext[1] = self.f_max * a[1]
        v_free = v + self.dt * (self.M_inv * f_ext - self.drag * v)
        q_pred = q + self.dt * v_free

        J_n_rows: List[np.ndarray] = []
        J_t_rows: List[np.ndarray] = []
        mu_rows: List[float] = []

        # 1. All 6 pairwise inter-body unilateral + Coulomb contacts
        for i in range(self.n_bodies):
            for j in range(i + 1, self.n_bodies):
                pi = q_pred[2 * i : 2 * i + 2]
                pj = q_pred[2 * j : 2 * j + 2]
                diff = pj - pi
                dist = float(math.hypot(diff[0], diff[1]))
                if dist - 2.0 * self.radius <= 0.015:
                    nx, ny = (1.0, 0.0) if dist < 1e-8 else (diff[0] / dist, diff[1] / dist)
                    tx, ty = -ny, nx
                    jn = np.zeros(8, dtype=np.float64)
                    jt = np.zeros(8, dtype=np.float64)
                    jn[2 * i], jn[2 * i + 1] = -nx, -ny
                    jn[2 * j], jn[2 * j + 1] = nx, ny
                    jt[2 * i], jt[2 * i + 1] = -tx, -ty
                    jt[2 * j], jt[2 * j + 1] = tx, ty
                    J_n_rows.append(jn)
                    J_t_rows.append(jt)
                    mu_rows.append(mu)

        # 2. Bounding walls unilateral + Coulomb contacts
        for i in range(self.n_bodies):
            px, py = q_pred[2 * i], q_pred[2 * i + 1]
            if (self.wx - self.radius) - px <= 0.01:
                jn = np.zeros(8, dtype=np.float64); jt = np.zeros(8, dtype=np.float64)
                jn[2 * i] = -1.0; jt[2 * i + 1] = 1.0
                J_n_rows.append(jn); J_t_rows.append(jt); mu_rows.append(mu)
            if px - (-self.wx + self.radius) <= 0.01:
                jn = np.zeros(8, dtype=np.float64); jt = np.zeros(8, dtype=np.float64)
                jn[2 * i] = 1.0; jt[2 * i + 1] = 1.0
                J_n_rows.append(jn); J_t_rows.append(jt); mu_rows.append(mu)
            if (self.wy - self.radius) - py <= 0.01:
                jn = np.zeros(8, dtype=np.float64); jt = np.zeros(8, dtype=np.float64)
                jn[2 * i + 1] = -1.0; jt[2 * i] = 1.0
                J_n_rows.append(jn); J_t_rows.append(jt); mu_rows.append(mu)
            if py - (-self.wy + self.radius) <= 0.01:
                jn = np.zeros(8, dtype=np.float64); jt = np.zeros(8, dtype=np.float64)
                jn[2 * i + 1] = 1.0; jt[2 * i] = 1.0
                J_n_rows.append(jn); J_t_rows.append(jt); mu_rows.append(mu)

        if J_n_rows:
            v_after_contact, lam_n, lam_t = _solve_pgs_moreau_2d(
                np.stack(J_n_rows, axis=0),
                np.stack(J_t_rows, axis=0),
                self.M_inv,
                v_free,
                np.asarray(mu_rows, dtype=np.float64),
                restitution=self.restitution,
                v_prev=v,
            )
        else:
            v_after_contact = v_free.copy()
            lam_n = np.zeros(0, dtype=np.float64)
            lam_t = np.zeros(0, dtype=np.float64)

        # 3. Floor Coulomb stick-slip friction
        floor_imp_sq = 0.0
        v_next = v_after_contact.copy()
        for i in range(self.n_bodies):
            vi = v_next[2 * i : 2 * i + 2]
            speed = float(math.hypot(vi[0], vi[1]))
            max_dv = mu * self.gravity * self.dt
            dv = -vi if speed <= max_dv else -(max_dv / speed) * vi
            v_next[2 * i : 2 * i + 2] = vi + dv
            floor_imp_sq += float(np.dot(dv, dv)) * (self.masses[i] ** 2)

        q_next = q + self.dt * v_next
        for i in range(self.n_bodies):
            q_next[2 * i] = np.clip(q_next[2 * i], -self.wx + self.radius, self.wx - self.radius)
            q_next[2 * i + 1] = np.clip(q_next[2 * i + 1], -self.wy + self.radius, self.wy - self.radius)

        contact_imp_norm = float(math.sqrt(float(np.sum(lam_n ** 2) + np.sum(lam_t ** 2))))
        active_unilateral = int(np.sum(lam_n > 1e-4))
        next_state = np.concatenate([q_next, v_next], axis=0)
        info = {
            "unilateral_imp_norm": contact_imp_norm,
            "total_imp_norm": float(math.sqrt(contact_imp_norm ** 2 + floor_imp_sq)),
            "active_unilateral": float(active_unilateral),
            "dv_imp_norm": float(np.linalg.norm(v_next - v_free)),
            "is_contact": 1.0 if contact_imp_norm > 1e-3 else 0.0,
            "is_multicontact": 1.0 if active_unilateral >= 2 else 0.0,
        }
        return next_state, info


class StickSlipCorner3D:
    """3D rigid block with free-flight arcs, floor stick-slip, and 2 orthogonal corner walls."""

    obs_dim = 6
    action_dim = 3
    action_limit = 1.0
    control_hz = 20.0
    dt = 0.05

    def __init__(self):
        self.mass = 1.0
        self.radius = 0.20
        self.wall_x = 1.05
        self.wall_y = 1.05
        self.gravity = 9.81
        self.drag = 0.12
        self.f_max = np.array([14.0, 14.0, 15.0], dtype=np.float64)

    def sample_init_state(self, rng: np.random.Generator, free_flight_only: bool = False) -> np.ndarray:
        if free_flight_only:
            return np.array([
                rng.uniform(-0.8, 0.2), rng.uniform(-0.8, 0.2), rng.uniform(3.0, 4.5),
                rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(0.5, 2.0),
            ], dtype=np.float64)
        return np.array([
            rng.uniform(-0.4, 0.6), rng.uniform(-0.4, 0.6), rng.uniform(0.22, 1.35),
            rng.uniform(-1.0, 2.2), rng.uniform(-1.0, 2.2), rng.uniform(-1.5, 1.8),
        ], dtype=np.float64)

    def step(self, state: np.ndarray, action: np.ndarray, mu: float) -> Tuple[np.ndarray, Dict[str, float]]:
        q = state[:3].copy()
        v = state[3:].copy()
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        acc_free = (self.f_max * a) / self.mass - self.drag * v
        acc_free[2] -= self.gravity
        v_free = v + self.dt * acc_free
        q_pred = q + self.dt * v_free

        contacts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if q_pred[2] <= self.radius + 1e-4:
            contacts.append((np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])))
        if q_pred[0] >= self.wall_x - self.radius - 1e-4:
            contacts.append((np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])))
        if q_pred[1] >= self.wall_y - self.radius - 1e-4:
            contacts.append((np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])))

        v_next = v_free.copy()
        m = len(contacts)
        lam_n = np.zeros(m, dtype=np.float64)
        lam_t = np.zeros((m, 2), dtype=np.float64)
        if m > 0:
            for _ in range(200):
                max_delta = 0.0
                for c, (n_hat, t1, t2) in enumerate(contacts):
                    vn = float(np.dot(n_hat, v_next))
                    old_n = lam_n[c]
                    new_n = max(0.0, old_n - vn * self.mass)
                    dn = new_n - old_n
                    if dn != 0.0:
                        lam_n[c] = new_n
                        v_next += (dn / self.mass) * n_hat
                        max_delta = max(max_delta, abs(dn))

                    vt1 = float(np.dot(t1, v_next))
                    vt2 = float(np.dot(t2, v_next))
                    cand = lam_t[c] - self.mass * np.array([vt1, vt2], dtype=np.float64)
                    bound = mu * lam_n[c]
                    cnorm = float(math.hypot(cand[0], cand[1]))
                    if bound <= 0.0:
                        new_t = np.zeros(2, dtype=np.float64)
                    elif cnorm > bound and cnorm > 1e-12:
                        new_t = cand * (bound / cnorm)
                    else:
                        new_t = cand
                    dt_vec = new_t - lam_t[c]
                    if abs(dt_vec[0]) > 0.0 or abs(dt_vec[1]) > 0.0:
                        lam_t[c] = new_t
                        v_next += (dt_vec[0] / self.mass) * t1 + (dt_vec[1] / self.mass) * t2
                        max_delta = max(max_delta, float(math.hypot(dt_vec[0], dt_vec[1])))
                if max_delta < 1e-11:
                    break

        q_next = q + self.dt * v_next
        q_next[2] = max(q_next[2], self.radius)
        q_next[0] = min(q_next[0], self.wall_x - self.radius)
        q_next[1] = min(q_next[1], self.wall_y - self.radius)

        imp_norm = float(math.sqrt(float(np.sum(lam_n ** 2) + np.sum(lam_t ** 2))))
        active_cnt = int(np.sum(lam_n > 1e-4))
        floor_active = (m > 0 and contacts[0][0][2] > 0.5 and lam_n[0] > 1e-4)
        horiz_speed = float(math.hypot(v_next[0], v_next[1]))
        pure_sliding = bool(floor_active and active_cnt == 1 and abs(v_next[2]) < 1e-4 and horiz_speed > 0.15)
        next_state = np.concatenate([q_next, v_next], axis=0)
        return next_state, {
            "total_imp_norm": imp_norm,
            "active_unilateral": float(active_cnt),
            "dv_imp_norm": float(np.linalg.norm(v_next - v_free)),
            "is_contact": 1.0 if imp_norm > 1e-3 else 0.0,
            "is_multicontact": 1.0 if active_cnt >= 2 else 0.0,
            "is_pure_sliding": 1.0 if pure_sliding else 0.0,
            "is_free_flight": 1.0 if imp_norm <= 1e-6 else 0.0,
        }


def generate_dataset(
    env_name: str,
    n_episodes: int,
    ep_len: int,
    mu_list: List[float],
    seed: int,
    history_len: int = 4,
    free_flight_only: bool = False,
) -> Dict[str, np.ndarray]:
    """Generate float32 trajectories + post-hoc evaluation metadata (never used in training)."""
    rng = np.random.default_rng(seed)
    env = CoupledChainWall2D() if env_name == "coupled_chain_2d" else StickSlipCorner3D()

    states = np.zeros((n_episodes, ep_len + 1, env.obs_dim), dtype=np.float32)
    actions = np.zeros((n_episodes, ep_len, env.action_dim), dtype=np.float32)
    mus = np.zeros((n_episodes,), dtype=np.float32)
    is_contact = np.zeros((n_episodes, ep_len), dtype=np.float32)
    is_multicontact = np.zeros((n_episodes, ep_len), dtype=np.float32)
    is_pure_sliding = np.zeros((n_episodes, ep_len), dtype=np.float32)
    is_free_flight = np.zeros((n_episodes, ep_len), dtype=np.float32)
    dv_imp_norm = np.zeros((n_episodes, ep_len), dtype=np.float32)

    for ep in range(n_episodes):
        mu = float(mu_list[ep % len(mu_list)])
        mus[ep] = mu
        s = env.sample_init_state(rng, free_flight_only=free_flight_only) if env_name == "stick_slip_3d" else env.sample_init_state(rng)
        states[ep, 0] = s.astype(np.float32)

        act_bias = rng.uniform(-0.8, 0.9, size=(env.action_dim,))
        if env_name == "coupled_chain_2d":
            act_bias[0] = rng.uniform(0.45, 1.0)
        elif env_name == "stick_slip_3d" and free_flight_only:
            act_bias[2] = rng.uniform(0.65, 0.95)

        prev_a = act_bias.copy()
        for t in range(ep_len):
            if t % 8 == 0:
                act_bias = rng.uniform(-0.9, 0.95, size=(env.action_dim,))
                if env_name == "coupled_chain_2d":
                    act_bias[0] = rng.uniform(0.25, 1.0) if (t % 16 == 0) else rng.uniform(-0.7, 0.9)
                elif env_name == "stick_slip_3d" and free_flight_only:
                    act_bias[2] = 0.85 if s[2] < 3.2 else 0.55
            a = np.clip(0.7 * prev_a + 0.3 * act_bias + rng.normal(0.0, 0.25, size=(env.action_dim,)), -1.0, 1.0)
            if env_name == "stick_slip_3d" and free_flight_only:
                if s[2] < 2.2:
                    a[2] = 1.0
                if s[0] > 0.45:
                    a[0] = -0.8
                if s[1] > 0.45:
                    a[1] = -0.8
            prev_a = a
            s_next, info = env.step(s, a, mu)
            actions[ep, t] = a.astype(np.float32)
            states[ep, t + 1] = s_next.astype(np.float32)
            is_contact[ep, t] = info["is_contact"]
            is_multicontact[ep, t] = info["is_multicontact"]
            is_pure_sliding[ep, t] = info.get("is_pure_sliding", 0.0)
            is_free_flight[ep, t] = info.get("is_free_flight", 1.0 - info["is_contact"])
            dv_imp_norm[ep, t] = info["dv_imp_norm"]
            s = s_next

    hist_dim = history_len * env.obs_dim + (history_len - 1) * env.action_dim
    histories = np.zeros((n_episodes, ep_len + 1, hist_dim), dtype=np.float32)
    for t in range(ep_len + 1):
        s_chunks = [states[:, max(0, t - (history_len - 1 - k)), :] for k in range(history_len)]
        a_chunks = []
        for k in range(history_len - 1):
            a_idx = t - (history_len - 1 - k)
            a_chunks.append(np.zeros((n_episodes, env.action_dim), dtype=np.float32) if a_idx < 0 else actions[:, a_idx, :])
        histories[:, t, :] = np.concatenate(s_chunks + a_chunks, axis=-1)

    return {
        "states": states,
        "actions": actions,
        "histories": histories,
        "mus": mus,
        "is_contact": is_contact,
        "is_multicontact": is_multicontact,
        "is_pure_sliding": is_pure_sliding,
        "is_free_flight": is_free_flight,
        "dv_imp_norm": dv_imp_norm,
    }
