"""Ground-truth physical simulators for AR103-07 (TB-Shoot).

Strict anti-mirage rules:
- ZERO synthetic linear embeddings (W @ x).
- ZERO maze / map navigation tasks.
- Pure PyTorch strict FP32 / FP64 support for exact FP32-vs-FP64 invariance audits.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch


# =============================================================================
# P1: 1D Chaotic Kuramoto-Sivashinsky (KS) Jet Control (N=128, L=32*pi, d_a=16)
# =============================================================================

class KuramotoSivashinskySim:
    """1D periodic Kuramoto-Sivashinsky PDE integrated with ETDRK4 (Cox & Matthews 2002).

    u_t + u * u_x + u_xx + u_xxxx = sum_{j=1}^{d_a} a_j * g_j(x)
    Domain: x in [0, L), L = 32 * pi, N = 128 grid points.
    """

    def __init__(
        self,
        N: int = 128,
        L: float = 32.0 * math.pi,
        d_a: int = 16,
        dt_sub: float = 0.05,
        n_sub: int = 5,
        act_scale: float = 0.6,
        act_width: float = 2.0,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        self.N = N
        self.L = L
        self.d_a = d_a
        self.dt_sub = dt_sub
        self.n_sub = n_sub
        self.dt = dt_sub * n_sub
        self.act_scale = act_scale
        self.device = torch.device(device)
        self.dtype = dtype

        # Compute ETDRK4 coefficients in FP64 for exactness, then cast to target dtype
        x = torch.linspace(0.0, L, N + 1, dtype=torch.float64, device=self.device)[:-1]
        self.x = x.to(dtype)

        # Wavenumbers for rfft: k = 2*pi*m / L, m = 0..N//2
        m = torch.arange(0, N // 2 + 1, dtype=torch.float64, device=self.device)
        k = (2.0 * math.pi / L) * m
        # Linear operator L_op = k^2 - k^4
        L_op = k**2 - k**4

        # 2/3 dealiasing mask
        dealias = torch.ones_like(k, dtype=torch.float64)
        dealias[m > (N // 3)] = 0.0

        h = dt_sub
        E = torch.exp(h * L_op)
        E2 = torch.exp(0.5 * h * L_op)

        # Contour integral with M=32 points on unit circle in complex plane
        M = 32
        r = torch.exp(1j * math.pi * (torch.arange(1, M + 1, dtype=torch.float64, device=self.device) - 0.5) / M)
        LR = h * L_op[:, None] + r[None, :]  # (N//2+1, M)
        Q = h * torch.real(torch.mean((torch.exp(LR / 2.0) - 1.0) / LR, dim=1))
        f1 = h * torch.real(torch.mean((-4.0 - LR + torch.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / (LR**3), dim=1))
        f2 = h * torch.real(torch.mean((2.0 + LR + torch.exp(LR) * (-2.0 + LR)) / (LR**3), dim=1))
        f3 = h * torch.real(torch.mean((-4.0 - 3.0 * LR - LR**2 + torch.exp(LR) * (4.0 - LR)) / (LR**3), dim=1))

        self.k = k.to(dtype)
        self.dealias = dealias.to(dtype)
        self.E = E.to(dtype)
        self.E2 = E2.to(dtype)
        self.Q = Q.to(dtype)
        self.f1 = f1.to(dtype)
        self.f2 = f2.to(dtype)
        self.f3 = f3.to(dtype)

        # Localized periodic Gaussian jet actuators: shape (d_a, N)
        centers = torch.linspace(0.0, L, d_a + 1, dtype=torch.float64, device=self.device)[:-1]
        dx = x[None, :] - centers[:, None]
        dx = dx - L * torch.round(dx / L)
        B_jets = torch.exp(-0.5 * (dx / act_width) ** 2)
        # Normalize each jet to peak 1.0 and scale
        B_jets = B_jets / (B_jets.max(dim=-1, keepdim=True).values + 1e-12) * act_scale
        self.B_jets = B_jets.to(dtype)  # (d_a, N)

    def _nonlinear(self, v: torch.Tensor, f_hat: torch.Tensor) -> torch.Tensor:
        """Compute Fourier transform of -0.5 * d/dx(u^2) + f_ctrl."""
        u = torch.fft.irfft(v, n=self.N, dim=-1)
        u2_hat = torch.fft.rfft(u * u, dim=-1) * self.dealias
        nl = -0.5j * self.k * u2_hat + f_hat
        return nl * self.dealias

    def step(self, u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Advance batch of KS states u (..., N) with actions a (..., d_a) clipped to [-1, 1]."""
        a_clipped = torch.clamp(a, -1.0, 1.0)
        f_phys = torch.matmul(a_clipped, self.B_jets)  # (..., N)
        f_hat = torch.fft.rfft(f_phys, dim=-1) * self.dealias

        v = torch.fft.rfft(u, dim=-1) * self.dealias
        for _ in range(self.n_sub):
            Nv = self._nonlinear(v, f_hat)
            a_rk = self.E2 * v + self.Q * Nv
            Na = self._nonlinear(a_rk, f_hat)
            b_rk = self.E2 * v + self.Q * Na
            Nb = self._nonlinear(b_rk, f_hat)
            c_rk = self.E2 * a_rk + self.Q * (2.0 * Nb - Nv)
            Nc = self._nonlinear(c_rk, f_hat)
            v = self.E * v + self.f1 * Nv + 2.0 * self.f2 * (Na + Nb) + self.f3 * Nc
            v = v * self.dealias

        u_next = torch.fft.irfft(v, n=self.N, dim=-1)
        # Keep finite in case of extreme unphysical actions (rare, clipped to [-10, 10])
        return torch.clamp(u_next, -10.0, 10.0)

    def rollout(self, u0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Roll out actions (..., H, d_a) from u0 (..., N). Returns states (..., H+1, N)."""
        H = actions.shape[-2]
        states = [u0]
        u = u0
        for t in range(H):
            u = self.step(u, actions[..., t, :])
            states.append(u)
        return torch.stack(states, dim=-2)

    @torch.no_grad()
    def sample_attractor_states(self, n_states: int, seed: int = 0, burn_in: int = 200) -> torch.Tensor:
        """Generate genuinely chaotic KS states on the attractor."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        # Random multi-mode smooth initial conditions
        u = torch.zeros((n_states, self.N), device=self.device, dtype=self.dtype)
        for freq in [1, 2, 3, 4, 5, 6]:
            amp = torch.randn((n_states, 1), generator=g, device=self.device, dtype=self.dtype) * (0.4 / freq)
            phase = torch.rand((n_states, 1), generator=g, device=self.device, dtype=self.dtype) * (2.0 * math.pi)
            u = u + amp * torch.cos(freq * (2.0 * math.pi / self.L) * self.x[None, :] + phase)
        zero_a = torch.zeros((n_states, self.d_a), device=self.device, dtype=self.dtype)
        for _ in range(burn_in):
            u = self.step(u, zero_a)
        return u

    @torch.no_grad()
    def collect_dataset(
        self,
        n_traj: int = 320,
        traj_len: int = 60,
        seed: int = 42,
    ) -> Dict[str, torch.Tensor]:
        """Collect diverse trajectories (smooth exploratory + active multi-frequency + zero-control)."""
        u = self.sample_attractor_states(n_traj, seed=seed, burn_in=150)
        g = torch.Generator(device=self.device).manual_seed(seed + 1000)

        # Mix of smooth temporal-correlated forcing and random jets
        actions = torch.zeros((n_traj, traj_len, self.d_a), device=self.device, dtype=self.dtype)
        # Smooth AR(1) actions with varying scales (0.0 to 1.0)
        scales = torch.rand((n_traj, 1, 1), generator=g, device=self.device, dtype=self.dtype)
        # 15% near-unforced trajectories to cover natural chaotic attractor
        scales = torch.where(scales < 0.15, torch.zeros_like(scales), scales)
        a_prev = torch.zeros((n_traj, self.d_a), device=self.device, dtype=self.dtype)
        for t in range(traj_len):
            noise = torch.randn((n_traj, self.d_a), generator=g, device=self.device, dtype=self.dtype)
            a_prev = 0.75 * a_prev + 0.66 * noise
            actions[:, t, :] = torch.clamp(a_prev * scales[:, 0, :], -1.0, 1.0)

        states = self.rollout(u, actions)  # (n_traj, traj_len+1, N)
        return {"obs": states, "states": states, "actions": actions}


# =============================================================================
# C1: Underactuated Double-Pendulum / Acrobot Swing-Up + Visual Renderer
# =============================================================================

class AcrobotVisualSim:
    """Underactuated Acrobot (2-link pendulum, torque only at elbow joint, d_a=1 or weak shoulder d_a=2).

    State: q = [theta1, theta2, dtheta1, dtheta2] in R^4.
    theta1 = 0 is straight down, theta1 = pi, theta2 = 0 is straight up (goal).
    Visual observation: 32x32 2-channel anti-aliased link image (current frame + prev frame) -> R^(2x32x32).
    """

    def __init__(
        self,
        d_a: int = 1,
        dt: float = 0.05,
        n_sub: int = 4,
        max_torque: float = 3.5,
        img_size: int = 32,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        assert d_a in (1, 2)
        self.d_a = d_a
        self.dt = dt
        self.n_sub = n_sub
        self.dt_sub = dt / n_sub
        self.max_torque = max_torque
        self.img_size = img_size
        self.device = torch.device(device)
        self.dtype = dtype

        # Standard Acrobot physical parameters (Spong 1995 / Sutton & Barto)
        self.m1 = 1.0
        self.m2 = 1.0
        self.l1 = 1.0
        self.l2 = 1.0
        self.lc1 = 0.5
        self.lc2 = 0.5
        self.I1 = 1.0 / 3.0
        self.I2 = 1.0 / 3.0
        self.g = 9.81
        self.damping = 0.05

        # Precompute 2D image grid in [-2.3, 2.3]^2 for fast differentiable/vectorized GPU rendering
        coords = torch.linspace(-2.3, 2.3, img_size, device=self.device, dtype=self.dtype)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        # y points UP in physics, so flip gy for visual coordinates
        self.grid_x = gx.reshape(1, img_size, img_size)
        self.grid_y = (-gy).reshape(1, img_size, img_size)

    def _dynamics(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Continuous-time Acrobot ODE: state (..., 4), action (..., d_a)."""
        th1 = state[..., 0]
        th2 = state[..., 1]
        d1 = state[..., 2]
        d2 = state[..., 3]

        a = torch.clamp(action, -1.0, 1.0)
        if self.d_a == 1:
            tau1 = torch.zeros_like(th1)
            tau2 = a[..., 0] * self.max_torque
        else:
            # Weak shoulder + main elbow (still strongly underactuated / non-minimum-phase)
            tau1 = a[..., 0] * (0.25 * self.max_torque)
            tau2 = a[..., 1] * self.max_torque

        c2 = torch.cos(th2)
        s2 = torch.sin(th2)

        # Mass matrix M(q)
        m11 = self.I1 + self.I2 + self.m2 * (self.l1**2 + 2.0 * self.l1 * self.lc2 * c2)
        m22 = torch.full_like(m11, self.I2)
        m12 = self.I2 + self.m2 * self.l1 * self.lc2 * c2

        # Coriolis / centrifugal terms
        h = -self.m2 * self.l1 * self.lc2 * s2
        c1_term = h * (2.0 * d1 * d2 + d2**2)
        c2_term = -h * (d1**2)

        # Gravity terms (theta1=0 is straight down: potential V = -m1*g*lc1*cos(th1) - m2*g*(l1*cos(th1)+lc2*cos(th1+th2)))
        phi2 = self.m2 * self.lc2 * self.g * torch.sin(th1 + th2)
        phi1 = (self.m1 * self.lc1 + self.m2 * self.l1) * self.g * torch.sin(th1) + phi2

        rhs1 = tau1 - c1_term - phi1 - self.damping * d1
        rhs2 = tau2 - c2_term - phi2 - self.damping * d2

        det = m11 * m22 - m12 * m12
        dd1 = (m22 * rhs1 - m12 * rhs2) / det
        dd2 = (-m12 * rhs1 + m11 * rhs2) / det

        return torch.stack([d1, d2, dd1, dd2], dim=-1)

    def step(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """RK4 integration over n_sub substeps."""
        s = state
        h = self.dt_sub
        for _ in range(self.n_sub):
            k1 = self._dynamics(s, action)
            k2 = self._dynamics(s + 0.5 * h * k1, action)
            k3 = self._dynamics(s + 0.5 * h * k2, action)
            k4 = self._dynamics(s + h * k3, action)
            s = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # Wrap angles to [-pi, pi] and clip extreme velocities
        th1 = torch.atan2(torch.sin(s[..., 0]), torch.cos(s[..., 0]))
        th2 = torch.atan2(torch.sin(s[..., 1]), torch.cos(s[..., 1]))
        d1 = torch.clamp(s[..., 2], -12.0, 12.0)
        d2 = torch.clamp(s[..., 3], -12.0, 12.0)
        return torch.stack([th1, th2, d1, d2], dim=-1)

    def rollout(self, s0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Roll out actions (..., H, d_a) from s0 (..., 4). Returns states (..., H+1, 4)."""
        H = actions.shape[-2]
        states = [s0]
        s = s0
        for t in range(H):
            s = self.step(s, actions[..., t, :])
            states.append(s)
        return torch.stack(states, dim=-2)

    @staticmethod
    def _dist_sq_point_to_segment(
        px: torch.Tensor,
        py: torch.Tensor,
        ax: torch.Tensor,
        ay: torch.Tensor,
        bx: torch.Tensor,
        by: torch.Tensor,
    ) -> torch.Tensor:
        abx = bx - ax
        aby = by - ay
        apx = px - ax
        apy = py - ay
        ab_len_sq = abx * abx + aby * aby + 1e-8
        t = torch.clamp((apx * abx + apy * aby) / ab_len_sq, 0.0, 1.0)
        cx = ax + t * abx
        cy = ay + t * aby
        return (px - cx) ** 2 + (py - cy) ** 2

    def render_single_frame(self, states: torch.Tensor) -> torch.Tensor:
        """Render batch of states (..., 4) as (..., H_img, W_img) anti-aliased link images."""
        orig_shape = states.shape[:-1]
        flat = states.reshape(-1, 4)
        th1 = flat[:, 0:1, None]  # (B, 1, 1)
        th2 = flat[:, 1:2, None]

        # Physics coords: origin (0,0), theta1=0 is straight down (0, -l1)
        x0 = torch.zeros_like(th1)
        y0 = torch.zeros_like(th1)
        x1 = self.l1 * torch.sin(th1)
        y1 = -self.l1 * torch.cos(th1)
        x2 = x1 + self.l2 * torch.sin(th1 + th2)
        y2 = y1 - self.l2 * torch.cos(th1 + th2)

        px = self.grid_x
        py = self.grid_y

        d1_sq = self._dist_sq_point_to_segment(px, py, x0, y0, x1, y1)
        d2_sq = self._dist_sq_point_to_segment(px, py, x1, y1, x2, y2)
        tip_sq = (px - x2) ** 2 + (py - y2) ** 2

        sigma_link = 0.13
        sigma_tip = 0.20
        img = (
            0.75 * torch.exp(-d1_sq / (2.0 * sigma_link**2))
            + 0.85 * torch.exp(-d2_sq / (2.0 * sigma_link**2))
            + 0.60 * torch.exp(-tip_sq / (2.0 * sigma_tip**2))
        )
        img = torch.clamp(img, 0.0, 1.5)
        return img.reshape(*orig_shape, self.img_size, self.img_size)

    def render_obs(self, states: torch.Tensor) -> torch.Tensor:
        """Render 2-channel observation: [current frame, finite-diff past frame] -> (..., 2, H_img, W_img).

        This encodes BOTH configuration and angular velocity purely visually (standard DINO-WM/LeWM frame stack)
        without leaking privileged state vectors.
        """
        img_cur = self.render_single_frame(states)
        # Reconstruct approximate previous configuration via backward Euler step of dt
        prev_state = states.clone()
        prev_state[..., 0] = states[..., 0] - self.dt * states[..., 2]
        prev_state[..., 1] = states[..., 1] - self.dt * states[..., 3]
        img_prev = self.render_single_frame(prev_state)
        return torch.stack([img_cur, img_prev], dim=-3)

    def tip_height(self, states: torch.Tensor) -> torch.Tensor:
        """Height of end-effector in [-2, +2]. Upright goal is +2.0."""
        th1 = states[..., 0]
        th2 = states[..., 1]
        return -self.l1 * torch.cos(th1) - self.l2 * torch.cos(th1 + th2)

    def physical_cost(self, states: torch.Tensor, goal_state: torch.Tensor) -> torch.Tensor:
        """True physical goal-reaching cost on Acrobot states (..., 4)."""
        # Geodesic angular error + velocity error + tip height penalty
        dth1 = 1.0 - torch.cos(states[..., 0] - goal_state[..., 0])
        dth2 = 1.0 - torch.cos(states[..., 1] - goal_state[..., 1])
        dv1 = 0.08 * (states[..., 2] - goal_state[..., 2]) ** 2
        dv2 = 0.08 * (states[..., 3] - goal_state[..., 3]) ** 2
        return dth1 + dth2 + dv1 + dv2

    @torch.no_grad()
    def collect_dataset(
        self,
        n_traj: int = 360,
        traj_len: int = 60,
        seed: int = 42,
    ) -> Dict[str, torch.Tensor]:
        """Collect rich trajectories covering swing-up, high-energy orbits, and near-upright stabilization."""
        g = torch.Generator(device=self.device).manual_seed(seed)

        # Diverse initial states across full [ -pi, pi ]^2 x [-4, 4]^2 + 30% near bottom + 20% near upright
        n_full = int(0.5 * n_traj)
        n_bot = int(0.3 * n_traj)
        n_top = n_traj - n_full - n_bot

        s_full = torch.cat([
            (torch.rand((n_full, 2), generator=g, device=self.device, dtype=self.dtype) * 2.0 - 1.0) * math.pi,
            (torch.rand((n_full, 2), generator=g, device=self.device, dtype=self.dtype) * 2.0 - 1.0) * 4.0,
        ], dim=-1)
        s_bot = torch.cat([
            torch.randn((n_bot, 2), generator=g, device=self.device, dtype=self.dtype) * 0.4,
            torch.randn((n_bot, 2), generator=g, device=self.device, dtype=self.dtype) * 0.5,
        ], dim=-1)
        s_top = torch.cat([
            torch.tensor([[math.pi, 0.0]], device=self.device, dtype=self.dtype)
            + torch.randn((n_top, 2), generator=g, device=self.device, dtype=self.dtype) * 0.4,
            torch.randn((n_top, 2), generator=g, device=self.device, dtype=self.dtype) * 1.0,
        ], dim=-1)
        s0 = torch.cat([s_full, s_bot, s_top], dim=0)

        # Diverse smooth & bang-bang exploratory torque sequences
        actions = torch.zeros((n_traj, traj_len, self.d_a), device=self.device, dtype=self.dtype)
        a_prev = torch.zeros((n_traj, self.d_a), device=self.device, dtype=self.dtype)
        for t in range(traj_len):
            noise = torch.randn((n_traj, self.d_a), generator=g, device=self.device, dtype=self.dtype)
            a_prev = 0.80 * a_prev + 0.60 * noise
            actions[:, t, :] = torch.clamp(a_prev, -1.0, 1.0)

        states = self.rollout(s0, actions)  # (n_traj, traj_len+1, 4)
        obs = self.render_obs(states)  # (n_traj, traj_len+1, 2, 32, 32)
        return {"obs": obs, "states": states, "actions": actions}
