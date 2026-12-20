"""NV103-02 (Complex/Riesz-BBL) Core PDE Solvers, Complex Analytic Bicoherence,
Veto-1 Loss Suite, and Translation-Equivariant FNO-1D Backbone.

Physics & math guarantees:
  1. High-order 64-bit pseudospectral ETD-RK4 (Kassam & Trefethen 2005) with
     2/3 Orszag dealiasing for 1D Kuramoto-Sivashinsky (KS) and 1D viscous Burgers.
  2. Single-sided analytic bandpass fields:
       z_b(x) = IFFT( I_{k in B_b, k > 0} u_hat(k) ) in C^N
     yielding complex normalized bicoherence T_tilde_{a,b,c}(u) in C that is
     strictly shift-invariant, zero-alias for k_max <= N//3, and retains BOTH
     Re(B) (symmetric skewness/kurtosis locking) and Im(B) (antisymmetric shock
     steepening & nonlinear energy cascade).
  3. Complete Veto-1 strong comparison loss suite (all matched to O(delta)
     first-order relative scale alongside rel-L2 to avoid scale starvation):
       - pf_l2:          Pushforward + relative L2
       - pf_h1:          Pushforward + MNO H1 Sobolev (spectral derivative)
       - pf_bsp:         Pushforward + Binned Spectral Power (2502.00472)
       - pf_ffl:         Pushforward + Focal Frequency / Complex Amp+Phase (2012.12821)
       - pf_skew:        Pushforward + 3-line Multi-scale Spatial Skewness/Kurtosis
       - pf_real_bbl:    Ablation: Real-Only bandpass triple product (drops Im(B))
       - pf_complex_bbl: Ours: Complex Analytic Banded Bicoherence Loss (C-BBL)
  4. Zero inference overhead: all arms share the identical FNO-1D residual
     architecture with identical parameter count and identical inference forward path.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - allow 0-GPU NumPy self-checks locally
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


# Default 6 logarithmic positive-wavenumber bands for N=128 (k_cut = N // 3 = 42).
# Strictly inside the 2/3 Orszag dealiased active range [1, 42] so:
#   (i) ground-truth trajectories have non-zero physical energy in active bands,
#  (ii) max(k1 + k2) = 84 and |k1 + k2 - k3| <= 83 < N = 128 => zero circular aliasing!
DEFAULT_BANDS_N128: tuple[tuple[int, int], ...] = (
    (1, 2),
    (3, 5),
    (6, 9),
    (10, 16),
    (17, 26),
    (27, 42),
)


def make_log_bands(n_grid: int) -> list[tuple[int, int]]:
    """Return non-overlapping positive-wavenumber bands strictly within [1, N//3]."""
    if n_grid == 128:
        return list(DEFAULT_BANDS_N128)
    k_cut = max(6, n_grid // 3)
    edges = np.unique(np.round(np.geomspace(1, k_cut + 1, num=7)).astype(int))
    bands: list[tuple[int, int]] = []
    lo = 1
    for hi_excl in edges[1:]:
        hi = min(k_cut, max(lo, int(hi_excl) - 1))
        if lo <= hi:
            bands.append((lo, hi))
            lo = hi + 1
    if lo <= k_cut:
        bands.append((lo, k_cut))
    return bands


def enumerate_closed_triads(bands: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """Enumerate all symmetry-reduced (a <= b) closed wavenumber triads (a, b, c)
    where [lo_a + lo_b, hi_a + hi_b] intersects [lo_c, hi_c]."""
    triads: list[tuple[int, int, int]] = []
    m = len(bands)
    for a in range(m):
        lo_a, hi_a = bands[a]
        for b in range(a, m):
            lo_b, hi_b = bands[b]
            s_lo, s_hi = lo_a + lo_b, hi_a + hi_b
            for c in range(m):
                lo_c, hi_c = bands[c]
                if max(s_lo, lo_c) <= min(s_hi, hi_c):
                    triads.append((a, b, c))
    return triads


def fingerprint_array(arr: np.ndarray) -> str:
    """Deterministic 24-hex SHA-256 fingerprint of a float64-quantized array."""
    a64 = np.ascontiguousarray(np.round(np.asarray(arr, dtype=np.float64), decimals=10))
    return hashlib.sha256(a64.tobytes()).hexdigest()[:24]


# ---------------------------------------------------------------------------
# High-order 64-bit Pseudospectral ETD-RK4 Solvers (NumPy, deterministic)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PDEConfig:
    name: str
    n_grid: int
    domain_length: float
    dt_sim: float
    dt_out: float
    burn_in_time: float
    n_steps_train: int
    n_steps_eval: int
    viscosity: float = 0.0  # used for Burgers
    n_grid_sim: int = 0     # if > n_grid, integrate at n_grid_sim and low-pass project k <= n_grid//3


KS_DEFAULT_CFG = PDEConfig(
    name="ks_1d",
    n_grid=128,
    domain_length=64.0,
    dt_sim=0.05,
    dt_out=0.50,
    burn_in_time=60.0,
    n_steps_train=50,
    n_steps_eval=80,
    viscosity=0.0,
    n_grid_sim=128,
)

# P0-2 verified: Burgers nu=0.015 integrated at N_sim=256, dt_sim=0.002 and projected
# to k <= 42 achieves 0.010% L2 and 0.0185% bicoherence error vs N=512, dt=0.001.
BURGERS_DEFAULT_CFG = PDEConfig(
    name="burgers_1d",
    n_grid=128,
    domain_length=2.0 * math.pi,
    dt_sim=0.002,
    dt_out=0.05,
    burn_in_time=0.0,
    n_steps_train=32,
    n_steps_eval=40,
    viscosity=0.015,
    n_grid_sim=256,
)


def _etdrk4_coeffs(lin_op: np.ndarray, h: float, n_contour: int = 32):
    """Kassam & Trefethen (2005) contour-integral ETD-RK4 coefficients in float64."""
    E = np.exp(h * lin_op)
    E2 = np.exp(0.5 * h * lin_op)
    r = np.exp(1j * np.pi * (np.arange(1, n_contour + 1) - 0.5) / n_contour)
    LR = h * lin_op[:, None] + r[None, :]
    Q = h * np.real(np.mean((np.exp(0.5 * LR) - 1.0) / LR, axis=1))
    f1 = h * np.real(np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / (LR**3), axis=1))
    f2 = h * np.real(np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / (LR**3), axis=1))
    f3 = h * np.real(np.mean((-4.0 - 3.0 * LR - LR**2 + np.exp(LR) * (4.0 - LR)) / (LR**3), axis=1))
    return E, E2, Q, f1, f2, f3


def generate_pde_trajectories_np(
    cfg: PDEConfig,
    n_traj: int,
    seed: int,
    n_steps: int,
) -> tuple[np.ndarray, list[str]]:
    """Generate exact 64-bit ETD-RK4 trajectories of shape [n_traj, n_steps+1, N_out] (float32).

    If cfg.n_grid_sim > cfg.n_grid, integrates on the fine grid n_grid_sim and
    low-pass projects modes k <= n_grid//3 onto n_grid (P0-2 convergence guarantee).
    Also returns per-trajectory SHA-256 fingerprints of the t=0 initial field.
    """
    rng = np.random.default_rng(int(seed))
    N_out = cfg.n_grid
    N = cfg.n_grid_sim if cfg.n_grid_sim > N_out else N_out
    L = cfg.domain_length
    x = np.linspace(0.0, L, N, endpoint=False, dtype=np.float64)

    # Initial conditions (strictly zero-mean smooth random Fourier superpositions)
    u0 = np.zeros((n_traj, N), dtype=np.float64)
    if cfg.name == "ks_1d":
        n_modes = 6
        for m in range(1, n_modes + 1):
            amp = rng.uniform(0.3, 1.0, size=(n_traj, 1)) / math.sqrt(n_modes)
            phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_traj, 1))
            u0 += amp * np.sin(2.0 * np.pi * m * x[None, :] / L + phase)
    elif cfg.name == "burgers_1d":
        n_modes = 5
        amps = []
        for m in range(1, n_modes + 1):
            amp = rng.normal(0.0, 1.0 / (m**0.85), size=(n_traj, 1))
            phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_traj, 1))
            u0 += amp * np.sin(2.0 * np.pi * m * x[None, :] / L + phase)
            amps.append(amp)
        # Exact continuous L2 RMS normalization independent of grid resolution
        amp_mat = np.concatenate(amps, axis=1)
        rms = np.sqrt(0.5 * np.sum(amp_mat**2, axis=1, keepdims=True)) + 1e-12
        u0 = u0 / rms
    else:
        raise ValueError(f"Unknown PDE config name: {cfg.name}")

    # Spectral wavenumbers for rfft on simulation grid N
    m_idx = np.arange(0, N // 2 + 1, dtype=np.float64)
    k = 2.0 * np.pi * m_idx / L
    dealias = (m_idx <= (N // 3)).astype(np.float64)
    dealias[0] = 0.0  # conservation of mean for flux-form -(u^2)_x / 2

    if cfg.name == "ks_1d":
        lin_op = k**2 - k**4
    elif cfg.name == "burgers_1d":
        lin_op = -cfg.viscosity * (k**2)
    else:
        raise ValueError(f"Unknown PDE config name: {cfg.name}")

    substeps = int(round(cfg.dt_out / cfg.dt_sim))
    if not math.isclose(substeps * cfg.dt_sim, cfg.dt_out, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(f"dt_out={cfg.dt_out} must be an integer multiple of dt_sim={cfg.dt_sim}")
    burn_steps = int(round(cfg.burn_in_time / cfg.dt_sim))

    E, E2, Q, f1, f2, f3 = _etdrk4_coeffs(lin_op, cfg.dt_sim)
    g_mul = -0.5j * k * dealias  # nonlinear multiplier for -(1/2)(u^2)_x

    def nonlin(v_hat: np.ndarray) -> np.ndarray:
        u_phys = np.fft.irfft(v_hat, n=N, axis=-1)
        return g_mul[None, :] * np.fft.rfft(u_phys * u_phys, axis=-1)

    v = np.fft.rfft(u0, axis=-1)
    v *= (m_idx <= (N // 3))[None, :]

    def step_once(vh: np.ndarray) -> np.ndarray:
        Nv = nonlin(vh)
        a = E2[None, :] * vh + Q[None, :] * Nv
        Na = nonlin(a)
        b = E2[None, :] * vh + Q[None, :] * Na
        Nb = nonlin(b)
        c = E2[None, :] * a + Q[None, :] * (2.0 * Nb - Nv)
        Nc = nonlin(c)
        return E[None, :] * vh + f1[None, :] * Nv + 2.0 * f2[None, :] * (Na + Nb) + f3[None, :] * Nc

    def to_out_grid(vh: np.ndarray) -> np.ndarray:
        if N == N_out:
            return np.fft.irfft(vh, n=N_out, axis=-1)
        k_cut = N_out // 3
        vh_out = np.zeros((vh.shape[0], N_out // 2 + 1), dtype=np.complex128)
        vh_out[:, : k_cut + 1] = (vh[:, : k_cut + 1] / float(N)) * float(N_out)
        return np.fft.irfft(vh_out, n=N_out, axis=-1)

    for _ in range(burn_steps):
        v = step_once(v)

    traj = np.empty((n_traj, n_steps + 1, N_out), dtype=np.float64)
    traj[:, 0, :] = to_out_grid(v)
    for t in range(1, n_steps + 1):
        for _ in range(substeps):
            v = step_once(v)
        traj[:, t, :] = to_out_grid(v)

    if not np.all(np.isfinite(traj)):
        raise RuntimeError(f"Non-finite values in ETD-RK4 solver for {cfg.name}")

    fps = [fingerprint_array(traj[i, 0, :]) for i in range(n_traj)]
    return traj.astype(np.float32), fps


# ---------------------------------------------------------------------------
# NumPy Complex Analytic Bicoherence & Real-Cancellation Theorem Verifier
# ---------------------------------------------------------------------------

def compute_complex_and_real_bicoherence_np(
    u: np.ndarray,
    bands: list[tuple[int, int]] | None = None,
    eps: float = 1e-6,
    ensemble: bool = False,
) -> dict[str, Any]:
    """Compute both Complex Analytic Bicoherence T_tilde in C and Real-Only
    bandpass triple product R_tilde in R on 1D fields u of shape [..., N]."""
    u64 = np.asarray(u, dtype=np.float64)
    N = u64.shape[-1]
    u_flat = u64.reshape(-1, N)
    B_batch = u_flat.shape[0]
    if bands is None:
        bands = make_log_bands(N)
    triads = enumerate_closed_triads(bands)
    M = len(bands)

    u_hat = np.fft.rfft(u_flat, axis=-1) / float(N)  # [B, N//2+1]
    # Single-sided analytic bandpass fields z_b(x) via full N-point IFFT with k>0 only
    z_bands = np.zeros((B_batch, M, N), dtype=np.complex128)
    u_real_bands = np.zeros((B_batch, M, N), dtype=np.float64)
    band_power = np.zeros((B_batch, M), dtype=np.float64)
    for b_idx, (lo, hi) in enumerate(bands):
        spec_full = np.zeros((B_batch, N), dtype=np.complex128)
        spec_full[:, lo : hi + 1] = u_hat[:, lo : hi + 1]
        # Multiply by N to cancel NumPy ifft's 1/N factor so z_b(x) = sum_{k in B_b} u_hat(k) e^{i 2pi kx/N}
        zb = np.fft.ifft(spec_full, axis=-1) * float(N)
        z_bands[:, b_idx, :] = zb
        u_real_bands[:, b_idx, :] = 2.0 * np.real(zb)
        band_power[:, b_idx] = np.sum(np.abs(u_hat[:, lo : hi + 1]) ** 2, axis=-1)

    n_tri = len(triads)
    idx_a = np.array([t[0] for t in triads], dtype=np.int64)
    idx_b = np.array([t[1] for t in triads], dtype=np.int64)
    idx_c = np.array([t[2] for t in triads], dtype=np.int64)

    zab = z_bands[:, idx_a, :] * z_bands[:, idx_b, :]  # [B, T, N]
    zc = z_bands[:, idx_c, :]
    num_c = np.mean(zab * np.conj(zc), axis=-1)  # [B, T] complex
    e_ab_c = np.mean(np.abs(zab) ** 2, axis=-1)
    e_c_c = np.mean(np.abs(zc) ** 2, axis=-1)

    rab = u_real_bands[:, idx_a, :] * u_real_bands[:, idx_b, :]
    rc = u_real_bands[:, idx_c, :]
    num_r = np.mean(rab * rc, axis=-1)  # [B, T] real
    e_ab_r = np.mean(rab**2, axis=-1)
    e_c_r = np.mean(rc**2, axis=-1)

    if ensemble:
        num_c_agg = np.mean(num_c, axis=0)
        prod_e_c = np.maximum(np.mean(e_ab_c, axis=0) * np.mean(e_c_c, axis=0), 0.0)
        denom_c = np.sqrt(prod_e_c + eps**2)
        T_complex = num_c_agg / denom_c

        num_r_agg = np.mean(num_r, axis=0)
        prod_e_r = np.maximum(np.mean(e_ab_r, axis=0) * np.mean(e_c_r, axis=0), 0.0)
        denom_r = np.sqrt(prod_e_r + eps**2)
        R_real = num_r_agg / denom_r
        # P0-1: zero artificial floor on gating energy
        triad_energy = np.sqrt(prod_e_c)
    else:
        prod_e_c = np.maximum(e_ab_c * e_c_c, 0.0)
        denom_c = np.sqrt(prod_e_c + eps**2)
        T_complex = num_c / denom_c
        prod_e_r = np.maximum(e_ab_r * e_c_r, 0.0)
        denom_r = np.sqrt(prod_e_r + eps**2)
        R_real = num_r / denom_r
        # P0-1: zero artificial floor on gating energy
        triad_energy = np.sqrt(prod_e_c)

    return {
        "T_complex": T_complex,
        "R_real": R_real,
        "band_power": band_power,
        "triad_energy": triad_energy,
        "bands": bands,
        "triads": triads,
    }


def compute_triad_gate_weights_np(
    triad_energy: np.ndarray,
    gate_tau: float = 1e-3,
    zero_tol: float = 1e-15,
) -> tuple[np.ndarray, np.ndarray]:
    """P0-1 floor-free target-energy gate weights in NumPy.
    Zero-energy triads receive strictly 0.0 weight; all-zero samples receive sample_active=False."""
    e = np.maximum(np.asarray(triad_energy, dtype=np.float64), 0.0)
    squeeze = (e.ndim == 1)
    if squeeze:
        e = e[None, :]
    e_scale = np.mean(e, axis=-1, keepdims=True)
    active = (e_scale[:, 0] > zero_tol)
    e_norm = np.where(e_scale > zero_tol, e / np.maximum(e_scale, zero_tol), 0.0)
    # Zero energy => e_norm=0 => w_raw=0 strictly (zero artificial floor!)
    w_raw = np.where(e > zero_tol, e_norm / (e_norm + gate_tau), 0.0)
    w_sum = np.sum(w_raw, axis=-1, keepdims=True)
    w = np.where(w_sum > 0.0, w_raw / np.maximum(w_sum, 1e-30), 0.0)
    w = w * active[:, None].astype(np.float64)
    if squeeze:
        return w[0], active[0]
    return w, active


def verify_analytic_bicoherence_theorems_np(
    burgers_traj: np.ndarray,
    ks_traj: np.ndarray,
) -> dict[str, Any]:
    """Empirical & exact mathematical verification of:
      (1) Strict spatial translation invariance of Complex-BBL (max |Delta T| < 1e-6);
      (2) Real-Only bandpass triple product cancellation of Im(B) on antisymmetric sawtooth;
      (3) P0-1 floor-free gating counterexample u(x) = 2 cos(2x): zero-energy triads get 0.0 weight;
      (4) Burgers shock & KS attractor imaginary bicoherence energy fraction (noting u->-u(-x) symmetry).
    """
    N = burgers_traj.shape[-1]
    bands = make_log_bands(N)
    # (1) Shift invariance on Burgers shock snapshot (t=20)
    snap = burgers_traj[:16, min(20, burgers_traj.shape[1] - 1), :]
    snap_shifted = np.roll(snap, shift=17, axis=-1)
    res0 = compute_complex_and_real_bicoherence_np(snap, bands=bands)
    res1 = compute_complex_and_real_bicoherence_np(snap_shifted, bands=bands)
    shift_err = float(np.max(np.abs(res0["T_complex"] - res1["T_complex"])))

    # (2) Exact antisymmetric sawtooth / shock wave: u(x) = sum_{k=1}^{24} (1/k) sin(k x)
    x = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    sawtooth = np.zeros((1, N), dtype=np.float64)
    for k_mode in range(1, 25):
        sawtooth[0] += (1.0 / k_mode) * np.sin(k_mode * x)
    saw_res = compute_complex_and_real_bicoherence_np(sawtooth, bands=bands)
    saw_re_norm = float(np.linalg.norm(np.real(saw_res["T_complex"])))
    saw_im_norm = float(np.linalg.norm(np.imag(saw_res["T_complex"])))
    saw_real_only_norm = float(np.linalg.norm(saw_res["R_real"]))

    # (3) P0-1 exact counterexample u(x) = 2 cos(2x): only band 0 ([1,2]) has energy,
    # so ONLY triad (0,0,0) has prod_e > 0 while the other 31 triads have prod_e = 0
    # and MUST receive strictly 0.0 weight (previously stole 49% weight via 1e-12 floor!).
    # Plus an all-zero-energy sample u(x) = cos(50x) (outside [1,42]) must disable aux loss.
    u_cos2 = (2.0 * np.cos(2.0 * x))[None, :]
    r_cos2 = compute_complex_and_real_bicoherence_np(u_cos2, bands=bands)
    w_cos2, act_cos2 = compute_triad_gate_weights_np(r_cos2["triad_energy"], gate_tau=1e-3)
    zero_mask_cos2 = r_cos2["triad_energy"][0] <= 1e-12
    zero_triad_weight_sum = float(np.sum(w_cos2[0, zero_mask_cos2]))
    nonzero_triads_count = int(np.sum(w_cos2[0] > 1e-12))

    u_allzero = np.zeros((1, N), dtype=np.float64)
    r_zero = compute_complex_and_real_bicoherence_np(u_allzero, bands=bands)
    w_zero, act_zero = compute_triad_gate_weights_np(r_zero["triad_energy"], gate_tau=1e-3)
    allzero_disabled = bool((not bool(act_zero[0])) and float(np.sum(w_zero)) == 0.0)

    p01_gate_ok = bool(
        allzero_disabled
        and bool(act_cos2[0])
        and int(np.sum(zero_mask_cos2)) == 31
        and zero_triad_weight_sum < 1e-12
        and nonzero_triads_count == 1
    )

    # (4) Real-world Burgers developed shocks (t=10..30) and KS attractor (t=20..60)
    b_mid = burgers_traj[:, 10:min(30, burgers_traj.shape[1]), :].reshape(-1, N)
    b_mid_n = b_mid / (np.std(b_mid) + 1e-12)
    b_res_ens = compute_complex_and_real_bicoherence_np(b_mid_n, bands=bands, eps=1e-5, ensemble=True)
    b_res_snap = compute_complex_and_real_bicoherence_np(b_mid_n, bands=bands, eps=1e-5, ensemble=False)
    b_ens_im_frac = float(np.sum(np.imag(b_res_ens["T_complex"]) ** 2) / (np.sum(np.abs(b_res_ens["T_complex"]) ** 2) + 1e-12))
    b_snap_im_frac = float(np.sum(np.imag(b_res_snap["T_complex"]) ** 2) / (np.sum(np.abs(b_res_snap["T_complex"]) ** 2) + 1e-12))

    k_mid = ks_traj[:, 20:min(60, ks_traj.shape[1]), :].reshape(-1, N)
    k_mid_n = k_mid / (np.std(k_mid) + 1e-12)
    k_res_ens = compute_complex_and_real_bicoherence_np(k_mid_n, bands=bands, eps=1e-5, ensemble=True)
    k_res_snap = compute_complex_and_real_bicoherence_np(k_mid_n, bands=bands, eps=1e-5, ensemble=False)
    k_ens_im_frac = float(np.sum(np.imag(k_res_ens["T_complex"]) ** 2) / (np.sum(np.abs(k_res_ens["T_complex"]) ** 2) + 1e-12))
    k_snap_im_frac = float(np.sum(np.imag(k_res_snap["T_complex"]) ** 2) / (np.sum(np.abs(k_res_snap["T_complex"]) ** 2) + 1e-12))

    # (5) Spectral tail check at 2/3 dealiasing boundary
    def tail_energy_ratio(traj_arr: np.ndarray) -> float:
        spec = np.mean(np.abs(np.fft.rfft(traj_arr.reshape(-1, N), axis=-1)) ** 2, axis=0)
        tot = float(np.sum(spec[1 : N // 3 + 1]) + 1e-24)
        tail = float(np.sum(spec[max(1, N // 3 - 3) : N // 3 + 1]))
        return tail / tot

    return {
        "shift_invariance_max_abs_err": shift_err,
        "shift_invariance_ok": bool(shift_err < 1e-6),
        "pure_sawtooth_complex_re_norm": saw_re_norm,
        "pure_sawtooth_complex_im_norm": saw_im_norm,
        "pure_sawtooth_real_only_norm": saw_real_only_norm,
        "real_only_blind_to_pure_shock_verified": bool(saw_im_norm > 1.0 and saw_real_only_norm < 1e-10),
        "p01_allzero_aux_disabled": allzero_disabled,
        "p01_cos2_zero_triads_weight_sum": zero_triad_weight_sum,
        "p01_cos2_active_triad_count": nonzero_triads_count,
        "p01_floor_free_gate_verified": p01_gate_ok,
        "burgers_shock_ens_imag_bicoherence_frac": b_ens_im_frac,
        "burgers_shock_snap_imag_bicoherence_frac": b_snap_im_frac,
        "ks_attractor_ens_imag_bicoherence_frac": k_ens_im_frac,
        "ks_attractor_snap_imag_bicoherence_frac": k_snap_im_frac,
        "burgers_solver_tail_energy_ratio": tail_energy_ratio(burgers_traj),
        "ks_solver_tail_energy_ratio": tail_energy_ratio(ks_traj),
        "n_bands": len(bands),
        "n_closed_triads": len(enumerate_closed_triads(bands)),
    }


# ---------------------------------------------------------------------------
# PyTorch Differentiable Losses & Translation-Equivariant FNO-1D Backbone
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    class BandedBicoherenceModule(nn.Module):
        """O(BN log N) differentiable Complex Analytic Bicoherence (C-BBL) and
        Real-Only Bicoherence ablation, sharing identical bands & closed triads."""

        def __init__(
            self,
            n_grid: int,
            bands: list[tuple[int, int]] | None = None,
            eps: float = 1e-5,
            gate_tau: float = 1e-3,
        ):
            super().__init__()
            self.n_grid = int(n_grid)
            self.bands = list(bands) if bands is not None else make_log_bands(n_grid)
            self.triads = enumerate_closed_triads(self.bands)
            self.eps = float(eps)
            self.gate_tau = float(gate_tau)

            n_bands = len(self.bands)
            n_rfft = n_grid // 2 + 1
            mask = torch.zeros(n_bands, n_rfft, dtype=torch.float32)
            band_counts = torch.zeros(n_bands, dtype=torch.float32)
            for b_idx, (lo, hi) in enumerate(self.bands):
                mask[b_idx, lo : hi + 1] = 1.0
                band_counts[b_idx] = float(hi - lo + 1)
            self.register_buffer("band_mask", mask)  # [M, N//2+1]
            self.register_buffer("band_counts", band_counts)  # [M]
            self.register_buffer("idx_a", torch.tensor([t[0] for t in self.triads], dtype=torch.long))
            self.register_buffer("idx_b", torch.tensor([t[1] for t in self.triads], dtype=torch.long))
            self.register_buffer("idx_c", torch.tensor([t[2] for t in self.triads], dtype=torch.long))

        def compute_gate_weights(
            self,
            prod_e_true: torch.Tensor,
            zero_tol: float = 1e-12,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """P0-1 unified floor-free target-energy gate weights (identical in train & eval).

            - Gating energy uses prod_e_true.detach().clamp_min(0).sqrt() (ZERO artificial floor!).
            - Zero-energy triads receive strictly 0.0 weight.
            - All-zero samples receive sample_active=False (aux loss disabled on that sample).
            """
            e_true = prod_e_true.detach().clamp_min(0.0).sqrt()  # [B, T]
            e_scale = e_true.mean(dim=-1, keepdim=True)  # [B, 1]
            sample_active = e_scale.squeeze(-1) > zero_tol  # [B]
            e_norm = torch.where(
                e_scale > zero_tol,
                e_true / e_scale.clamp_min(zero_tol),
                torch.zeros_like(e_true),
            )
            w_raw = torch.where(
                e_true > zero_tol,
                e_norm / (e_norm + self.gate_tau),
                torch.zeros_like(e_true),
            )
            w_sum = w_raw.sum(dim=-1, keepdim=True)
            w = torch.where(
                w_sum > 0.0,
                w_raw / w_sum.clamp_min(1e-12),
                torch.zeros_like(w_raw),
            )
            w = w * sample_active.unsqueeze(-1).to(w.dtype)
            return w, sample_active

        @staticmethod
        def gate_weight_diagnostics(
            w: torch.Tensor,
            e_true: torch.Tensor,
            sample_active: torch.Tensor,
        ) -> dict[str, float]:
            """Report effective triad count, max weight, weak-energy weight share, active sample frac."""
            with torch.no_grad():
                act_frac = float(sample_active.float().mean().item())
                if not bool(sample_active.any().item()):
                    return {
                        "active_sample_frac": 0.0,
                        "eff_triads_inv_hhi": 0.0,
                        "triads_above_1e3": 0.0,
                        "max_weight_mean": 0.0,
                        "weak_energy_weight_share": 0.0,
                    }
                wa = w[sample_active]
                ea = e_true[sample_active]
                eff_hhi = (1.0 / (wa * wa).sum(dim=-1).clamp_min(1e-12)).mean().item()
                n_active = (wa > 1e-3).float().sum(dim=-1).mean().item()
                max_w = wa.amax(dim=-1).mean().item()
                e_mean = ea.mean(dim=-1, keepdim=True).clamp_min(1e-12)
                weak_mask = (ea < 0.01 * e_mean).to(wa.dtype)
                weak_share = (wa * weak_mask).sum(dim=-1).mean().item()
                return {
                    "active_sample_frac": round(act_frac, 5),
                    "eff_triads_inv_hhi": round(float(eff_hhi), 3),
                    "triads_above_1e3": round(float(n_active), 3),
                    "max_weight_mean": round(float(max_w), 5),
                    "weak_energy_weight_share": round(float(weak_share), 5),
                }

        def analytic_bandpass(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Compute single-sided analytic bandpass fields z_b(x) [B, M, N] complex64
            and band power P_b [B, M] float32 in one batched FFT/IFFT."""
            N = self.n_grid
            u_hat = torch.fft.rfft(u, dim=-1) / float(N)  # [B, N//2+1] complex64
            u_band_pos = u_hat.unsqueeze(1) * self.band_mask.unsqueeze(0)  # [B, M, N//2+1]
            band_power = (u_band_pos.real**2 + u_band_pos.imag**2).sum(dim=-1)  # [B, M]

            B, M, _ = u_band_pos.shape
            spec_full = torch.zeros((B, M, N), dtype=u_band_pos.dtype, device=u.device)
            spec_full[:, :, : N // 2] = u_band_pos[:, :, : N // 2]
            spec_full[:, :, 0] = 0.0
            z_bands = torch.fft.ifft(spec_full, dim=-1) * float(N)  # [B, M, N] complex64
            return z_bands, band_power

        def complex_bicoherence(
            self, u: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Return (T_tilde [B, T] complex64, prod_e [B, T] float32, band_power [B, M])."""
            z_bands, band_power = self.analytic_bandpass(u)
            zab = z_bands[:, self.idx_a, :] * z_bands[:, self.idx_b, :]  # [B, T, N]
            zc = z_bands[:, self.idx_c, :]
            num = (zab * torch.conj(zc)).mean(dim=-1)  # [B, T] complex64
            e_ab = (zab.real**2 + zab.imag**2).mean(dim=-1)
            e_c = (zc.real**2 + zc.imag**2).mean(dim=-1)
            prod_e = (e_ab * e_c).clamp_min(0.0)
            denom = torch.sqrt(prod_e + self.eps * self.eps)
            T_tilde = num / denom
            return T_tilde, prod_e, band_power

        def real_only_bicoherence(
            self, u: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Ablation: real bandpass spatial triple product (drops Im(B))."""
            z_bands, _ = self.analytic_bandpass(u)
            u_real = 2.0 * z_bands.real  # [B, M, N] float32
            rab = u_real[:, self.idx_a, :] * u_real[:, self.idx_b, :]
            rc = u_real[:, self.idx_c, :]
            num = (rab * rc).mean(dim=-1)
            e_ab = (rab * rab).mean(dim=-1)
            e_c = (rc * rc).mean(dim=-1)
            prod_e = (e_ab * e_c).clamp_min(0.0)
            R_tilde = num / torch.sqrt(prod_e + self.eps * self.eps)
            return R_tilde, prod_e

        def _masked_rms(self, sq_err: torch.Tensor, w: torch.Tensor, sample_active: torch.Tensor) -> torch.Tensor:
            if not bool(sample_active.any().item()):
                return sq_err.sum() * 0.0
            weighted_mse = (w * sq_err).sum(dim=-1)  # [B]
            per_sample = torch.where(
                sample_active,
                torch.sqrt(weighted_mse + 1e-12),
                torch.zeros_like(weighted_mse),
            )
            return per_sample.sum() / sample_active.float().sum().clamp_min(1.0)

        def loss_complex_bbl(self, u_pred: torch.Tensor, u_true: torch.Tensor, mode: str = "complex") -> torch.Tensor:
            """Floor-free target-gated complex normalized bicoherence RMS loss.
            mode in {'complex', 're_only', 'im_only'} shares the IDENTICAL complex denominator & gate."""
            T_pred, _, _ = self.complex_bicoherence(u_pred)
            with torch.no_grad():
                T_true, prod_e_true, _ = self.complex_bicoherence(u_true)
                w, sample_active = self.compute_gate_weights(prod_e_true)
            diff = T_pred - T_true
            if mode == "complex":
                sq_err = diff.real**2 + diff.imag**2
            elif mode == "re_only":
                sq_err = diff.real**2
            elif mode == "im_only":
                sq_err = diff.imag**2
            else:
                raise ValueError(f"Unknown complex_bbl mode: {mode}")
            return self._masked_rms(sq_err, w, sample_active)

        def loss_real_only_bbl(self, u_pred: torch.Tensor, u_true: torch.Tensor) -> torch.Tensor:
            """Ablation: Real-Only bandpass triple product RMS loss (same floor-free gate & triads)."""
            R_pred, _ = self.real_only_bicoherence(u_pred)
            with torch.no_grad():
                R_true, prod_e_true = self.real_only_bicoherence(u_true)
                w, sample_active = self.compute_gate_weights(prod_e_true)
            sq_err = (R_pred - R_true) ** 2
            return self._masked_rms(sq_err, w, sample_active)

        def loss_bsp_eq7(self, u_pred: torch.Tensor, u_true: torch.Tensor, bsp_eps: float = 1e-5) -> torch.Tensor:
            """P0-3: Exact Binned Spectral Power (BSP, arXiv:2502.00472) Eq. 7:
            mean_b (1 - (E_b(u_pred) + eps) / (E_b(u_true) + eps))^2 on bin-averaged energies."""
            N = self.n_grid
            up_hat = torch.fft.rfft(u_pred, dim=-1) / float(N)
            ut_hat = torch.fft.rfft(u_true, dim=-1) / float(N)
            ep = ((up_hat.real**2 + up_hat.imag**2).unsqueeze(1) * self.band_mask.unsqueeze(0)).sum(dim=-1) / self.band_counts.unsqueeze(0)
            et = ((ut_hat.real**2 + ut_hat.imag**2).unsqueeze(1) * self.band_mask.unsqueeze(0)).sum(dim=-1) / self.band_counts.unsqueeze(0)
            rel_ratio = (ep + bsp_eps) / (et + bsp_eps)
            return ((1.0 - rel_ratio) ** 2).mean(dim=-1).mean()

        def loss_log_power_rms(self, u_pred: torch.Tensor, u_true: torch.Tensor, log_eps: float = 1e-6) -> torch.Tensor:
            """Diagnostic variant (renamed from old loss_bsp): log binned power RMS."""
            N = self.n_grid
            up_hat = torch.fft.rfft(u_pred, dim=-1) / float(N)
            ut_hat = torch.fft.rfft(u_true, dim=-1) / float(N)
            pp = ((up_hat.real**2 + up_hat.imag**2).unsqueeze(1) * self.band_mask.unsqueeze(0)).sum(dim=-1)
            pt = ((ut_hat.real**2 + ut_hat.imag**2).unsqueeze(1) * self.band_mask.unsqueeze(0)).sum(dim=-1)
            diff = torch.log(pp + log_eps) - torch.log(pt + log_eps)
            return torch.sqrt((diff * diff).mean(dim=-1) + 1e-12).mean()


    class PDELossSuite(nn.Module):
        """Unified loss module hosting Stage-0a & Stage-0b Veto-1 comparison arms."""

        ALL_ARMS: tuple[str, ...] = (
            "pf_l2",
            "pf_h1",
            "pf_bsp",
            "pf_log_power_rms",
            "pf_ffl",
            "pf_amp_phase",
            "pf_skew",
            "pf_s3",
            "pf_real_bbl",
            "pf_complex_bbl_re_only",
            "pf_complex_bbl_im_only",
            "pf_complex_bbl",
        )

        def __init__(
            self,
            n_grid: int,
            domain_length: float,
            arm_name: str,
            aux_weight: float = 0.10,
            bbl_eps: float = 1e-5,
            bsp_eps: float = 1e-5,
        ):
            super().__init__()
            if arm_name not in self.ALL_ARMS and arm_name != "oracle_unrolled_bptt":
                raise ValueError(f"Unsupported arm_name: {arm_name}")
            self.arm_name = arm_name
            self.n_grid = int(n_grid)
            self.domain_length = float(domain_length)
            self.aux_weight = float(aux_weight)
            self.bsp_eps = float(bsp_eps)
            self.bbl = BandedBicoherenceModule(n_grid=n_grid, eps=bbl_eps)

            m_idx = torch.arange(0, n_grid // 2 + 1, dtype=torch.float32)
            k = 2.0 * math.pi * m_idx / float(domain_length)
            self.register_buffer("k_vec", k)
            active = ((m_idx >= 1) & (m_idx <= n_grid // 3)).float()
            self.register_buffer("active_mask", active)

        @staticmethod
        def rel_l2(u_pred: torch.Tensor, u_true: torch.Tensor) -> torch.Tensor:
            num = torch.linalg.vector_norm(u_pred - u_true, dim=-1)
            den = torch.linalg.vector_norm(u_true, dim=-1).clamp_min(1e-6)
            return (num / den).mean()

        def loss_h1_sobolev(self, u_pred: torch.Tensor, u_true: torch.Tensor) -> torch.Tensor:
            """MNO (2106.06898) spectral H1 derivative relative L2 loss."""
            up_hat = torch.fft.rfft(u_pred, dim=-1)
            ut_hat = torch.fft.rfft(u_true, dim=-1)
            ik = 1j * self.k_vec.unsqueeze(0)
            dup = ik * up_hat
            dut = ik * ut_hat
            diff = dup - dut
            num = torch.sqrt((diff.real**2 + diff.imag**2).sum(dim=-1) + 1e-12)
            den = torch.sqrt((dut.real**2 + dut.imag**2).sum(dim=-1) + 1e-12).clamp_min(1e-6)
            return (num / den).mean()

        def loss_ffl(self, u_pred: torch.Tensor, u_true: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
            """Focal Frequency Loss (ICCV 2021, 2012.12821): dynamic per-mode complex amp+phase weighting."""
            N = self.n_grid
            up_hat = torch.fft.rfft(u_pred, dim=-1) / float(N)
            ut_hat = torch.fft.rfft(u_true, dim=-1) / float(N)
            diff = up_hat - ut_hat
            dist_sq = (diff.real**2 + diff.imag**2) * self.active_mask.unsqueeze(0)
            with torch.no_grad():
                w = torch.sqrt(dist_sq + 1e-12).pow(alpha)
                w = w / (w.amax(dim=-1, keepdim=True).clamp_min(1e-8))
                w = w * self.active_mask.unsqueeze(0)
            weighted = (w * dist_sq).sum(dim=-1)
            ref = ((ut_hat.real**2 + ut_hat.imag**2) * self.active_mask.unsqueeze(0)).sum(dim=-1).clamp_min(1e-8)
            return torch.sqrt(weighted / ref + 1e-12).mean()

        def loss_amp_phase(self, u_pred: torch.Tensor, u_true: torch.Tensor) -> torch.Tensor:
            """Independent per-mode amplitude + cosine phase loss (arXiv:2412.02924 / 2511.08753)."""
            N = self.n_grid
            up_hat = torch.fft.rfft(u_pred, dim=-1) / float(N)
            ut_hat = torch.fft.rfft(u_true, dim=-1) / float(N)
            ap = torch.sqrt(up_hat.real**2 + up_hat.imag**2 + 1e-12)
            at = torch.sqrt(ut_hat.real**2 + ut_hat.imag**2 + 1e-12)
            m = self.active_mask.unsqueeze(0)
            amp_err = torch.sqrt((((ap - at) ** 2) * m).sum(dim=-1) / ((at**2 * m).sum(dim=-1).clamp_min(1e-8)) + 1e-12)
            cos_sim = (up_hat.real * ut_hat.real + up_hat.imag * ut_hat.imag) / (ap * at + 1e-12)
            w_p = (at**2) * m
            w_p = w_p / w_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            phase_err = torch.sqrt((w_p * (1.0 - cos_sim).clamp_min(0.0)).sum(dim=-1) + 1e-12)
            return (amp_err + phase_err).mean()

        def loss_spatial_skew_kurt(self, u_pred: torch.Tensor, u_true: torch.Tensor) -> torch.Tensor:
            """3-line Veto-1 trivial baseline: spatial & gradient standardized skewness + kurtosis."""
            def stats(u: torch.Tensor) -> torch.Tensor:
                u0 = u - u.mean(dim=-1, keepdim=True)
                sd = torch.sqrt((u0 * u0).mean(dim=-1, keepdim=True) + 1e-6)
                z = u0 / sd
                skew = (z**3).mean(dim=-1)
                kurt = (z**4).mean(dim=-1) / 3.0
                du = torch.roll(u, shifts=-1, dims=-1) - u
                du0 = du - du.mean(dim=-1, keepdim=True)
                dsd = torch.sqrt((du0 * du0).mean(dim=-1, keepdim=True) + 1e-6)
                dz = du0 / dsd
                dskew = (dz**3).mean(dim=-1)
                dkurt = (dz**4).mean(dim=-1) / 3.0
                return torch.stack([skew, kurt, dskew, dkurt], dim=-1)

            sp = stats(u_pred)
            st = stats(u_true)
            return torch.sqrt(((sp - st) ** 2).mean(dim=-1) + 1e-12).mean()

        def loss_multiscale_s3(
            self,
            u_pred: torch.Tensor,
            u_true: torch.Tensor,
            lags: tuple[int, ...] = (1, 2, 4, 8, 16),
        ) -> torch.Tensor:
            """P1 lethal physical Veto-1: multi-scale 3rd-order structure function
            S3(r) = <[u(x+r) - u(x)]^3>_x normalized by S2(r)^{3/2} across r in {1,2,4,8,16}."""
            def s3_vec(u: torch.Tensor) -> torch.Tensor:
                vals = []
                for r in lags:
                    du = torch.roll(u, shifts=-r, dims=-1) - u
                    s2 = (du * du).mean(dim=-1)
                    s3 = (du * du * du).mean(dim=-1)
                    vals.append(s3 / (torch.pow(s2 + 1e-6, 1.5)))
                return torch.stack(vals, dim=-1)

            vp = s3_vec(u_pred)
            vt = s3_vec(u_true)
            return torch.sqrt(((vp - vt) ** 2).mean(dim=-1) + 1e-12).mean()

        def forward(
            self, u_pred: torch.Tensor, u_true: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Returns (total_loss, l2_loss, aux_loss)."""
            l2 = self.rel_l2(u_pred, u_true)
            if self.arm_name in ("pf_l2", "oracle_unrolled_bptt"):
                aux = torch.zeros_like(l2)
                return l2, l2, aux
            if self.arm_name == "pf_h1":
                aux = self.loss_h1_sobolev(u_pred, u_true)
            elif self.arm_name == "pf_bsp":
                aux = self.bbl.loss_bsp_eq7(u_pred, u_true, bsp_eps=self.bsp_eps)
            elif self.arm_name == "pf_log_power_rms":
                aux = self.bbl.loss_log_power_rms(u_pred, u_true)
            elif self.arm_name == "pf_ffl":
                aux = self.loss_ffl(u_pred, u_true)
            elif self.arm_name == "pf_amp_phase":
                aux = self.loss_amp_phase(u_pred, u_true)
            elif self.arm_name == "pf_skew":
                aux = self.loss_spatial_skew_kurt(u_pred, u_true)
            elif self.arm_name == "pf_s3":
                aux = self.loss_multiscale_s3(u_pred, u_true)
            elif self.arm_name == "pf_real_bbl":
                aux = self.bbl.loss_real_only_bbl(u_pred, u_true)
            elif self.arm_name == "pf_complex_bbl_re_only":
                aux = self.bbl.loss_complex_bbl(u_pred, u_true, mode="re_only")
            elif self.arm_name == "pf_complex_bbl_im_only":
                aux = self.bbl.loss_complex_bbl(u_pred, u_true, mode="im_only")
            elif self.arm_name == "pf_complex_bbl":
                aux = self.bbl.loss_complex_bbl(u_pred, u_true, mode="complex")
            else:
                raise ValueError(f"Unknown arm_name: {self.arm_name}")
            return l2 + self.aux_weight * aux, l2, aux


    class SpectralConv1d(nn.Module):
        """Standard 1D Fourier layer (Li et al., ICLR 2021) in strict FP32."""

        def __init__(self, in_channels: int, out_channels: int, modes: int):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.modes = modes
            scale = 1.0 / math.sqrt(in_channels * out_channels)
            # Store real & imag as real FP32 parameters for maximum optimizer/determinism compatibility
            self.weight_re = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))
            self.weight_im = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, C, N] float32
            B, _, N = x.shape
            x_ft = torch.fft.rfft(x, dim=-1)  # [B, C, N//2+1]
            m = min(self.modes, x_ft.shape[-1])
            xr = x_ft[:, :, :m].real
            xi = x_ft[:, :, :m].imag
            wr = self.weight_re[:, :, :m]
            wi = self.weight_im[:, :, :m]
            out_r = torch.einsum("bcm,com->bom", xr, wr) - torch.einsum("bcm,com->bom", xi, wi)
            out_i = torch.einsum("bcm,com->bom", xr, wi) + torch.einsum("bcm,com->bom", xi, wr)
            out_ft = torch.zeros((B, self.out_channels, N // 2 + 1), dtype=x_ft.dtype, device=x.device)
            out_ft[:, :, :m] = torch.complex(out_r, out_i)
            return torch.fft.irfft(out_ft, n=N, dim=-1)


    class FNO1dResidual(nn.Module):
        """Strictly translation-equivariant residual FNO-1D (zero non-periodic coord leakage).

        Shared identically across ALL comparison arms (zero extra parameters for BBL).
        """

        def __init__(self, width: int = 48, modes: int = 43, n_layers: int = 4):
            super().__init__()
            self.width = int(width)
            self.modes = int(modes)
            self.n_layers = int(n_layers)
            self.lift = nn.Conv1d(1, width, kernel_size=1)
            self.spec_convs = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
            self.point_convs = nn.ModuleList([nn.Conv1d(width, width, kernel_size=1) for _ in range(n_layers)])
            self.proj1 = nn.Conv1d(width, width, kernel_size=1)
            self.proj2 = nn.Conv1d(width, 1, kernel_size=1)
            # Small init on final projection for smooth residual startup
            nn.init.zeros_(self.proj2.bias)
            nn.init.normal_(self.proj2.weight, mean=0.0, std=0.02)

        def forward(self, u: torch.Tensor) -> torch.Tensor:
            # u: [B, N] -> u_next: [B, N]
            h = self.lift(u.unsqueeze(1))
            for sc, pc in zip(self.spec_convs, self.point_convs):
                h = F.gelu(sc(h) + pc(h))
            du = self.proj2(F.gelu(self.proj1(h))).squeeze(1)
            return u + du
