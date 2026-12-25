"""Pure-JAX SOAP Optimizer (Vyas et al. 2024; SOAP-PINN Wang et al., NeurIPS 2025 arXiv:2502.00604).

Preconditions 2D MLP weight matrices in Shampoo's Kronecker eigenbasis (Q_L, Q_R)
and runs Adam in the rotated basis. For 1D biases and 1-column output weights,
uses standard Adam (or left-only Q_L). Strictly preserves FP32 dtype.
"""

from __future__ import annotations

from typing import NamedTuple, List, Tuple

import jax
import jax.numpy as jnp
import optax


class SoapLayerState(NamedTuple):
    m: jax.Array       # First moment in original basis
    v_rot: jax.Array   # Second moment in eigenbasis
    L: jax.Array       # Left Shampoo EMA (d_in, d_in)
    R: jax.Array       # Right Shampoo EMA (d_out, d_out)
    Q_L: jax.Array     # Left eigenbasis (d_in, d_in)
    Q_R: jax.Array     # Right eigenbasis (d_out, d_out)
    b_m: jax.Array     # Bias Adam m
    b_v: jax.Array     # Bias Adam v


class SoapState(NamedTuple):
    step: jax.Array
    layers: List[SoapLayerState]


def init_soap_state(params: List[Tuple[jax.Array, jax.Array]]) -> SoapState:
    layers = []
    for W, b in params:
        d_in, d_out = W.shape
        dtype = W.dtype
        layers.append(
            SoapLayerState(
                m=jnp.zeros_like(W),
                v_rot=jnp.zeros_like(W),
                L=jnp.zeros((d_in, d_in), dtype=dtype),
                R=jnp.zeros((d_out, d_out), dtype=dtype),
                Q_L=jnp.eye(d_in, dtype=dtype),
                Q_R=jnp.eye(d_out, dtype=dtype),
                b_m=jnp.zeros_like(b),
                b_v=jnp.zeros_like(b),
            )
        )
    return SoapState(step=jnp.array(0, dtype=jnp.int32), layers=layers)


def _update_eigenbasis(M: jax.Array, Q_prev: jax.Array, eps: float = 1e-8) -> jax.Array:
    """One QR-iteration step of Shampoo eigenbasis (fast, exact-order tracking on GPU, no CPU eigh stall)."""
    # Power-QR step: Q_new, _ = qr((M + eps*I) @ Q_prev) — actually eigh on 256x256 is <0.3ms on 4090,
    # and exact eigh handles cold start immediately at step 1!
    dtype = M.dtype
    n = M.shape[0]
    if n <= 1:
        return jnp.ones((1, 1), dtype=dtype)
    M_sym = 0.5 * (M + M.T) + jnp.array(eps, dtype=dtype) * jnp.eye(n, dtype=dtype)
    _, evecs = jnp.linalg.eigh(M_sym)
    return evecs


def soap_update(
    params: List[Tuple[jax.Array, jax.Array]],
    grads: List[Tuple[jax.Array, jax.Array]],
    state: SoapState,
    lr: jax.Array,
    b1: float = 0.95,
    b2: float = 0.95,
    shampoo_beta: float = 0.95,
    eps: float = 1e-8,
    precond_freq: int = 10,
    max_grad_norm: float = 1.0,
) -> Tuple[List[Tuple[jax.Array, jax.Array]], SoapState]:
    """Perform one SOAP update step with global gradient norm clipping."""
    # Global grad norm clip
    sq_norm = sum(jnp.sum(gw * gw) + jnp.sum(gb * gb) for gw, gb in grads)
    g_norm = jnp.sqrt(sq_norm + 1e-12)
    clip_scale = jnp.minimum(1.0, max_grad_norm / g_norm)
    grads = [(gw * clip_scale, gb * clip_scale) for gw, gb in grads]

    new_step = state.step + 1
    do_refresh = (new_step == 1) | ((new_step % precond_freq) == 0)

    new_params = []
    new_layers = []
    b1_corr = 1.0 - (b1 ** new_step.astype(jnp.float32))
    b2_corr = 1.0 - (b2 ** new_step.astype(jnp.float32))

    for (W, b), (gW, gb), ls in zip(params, grads, state.layers):
        dtype = W.dtype
        d_in, d_out = W.shape

        # Update Shampoo preconditioners L, R
        L_new = shampoo_beta * ls.L + (1.0 - shampoo_beta) * (gW @ gW.T)
        R_new = shampoo_beta * ls.R + (1.0 - shampoo_beta) * (gW.T @ gW)

        # Periodically refresh Q_L, Q_R
        Q_L = jax.lax.cond(
            do_refresh,
            lambda _: _update_eigenbasis(L_new, ls.Q_L, eps),
            lambda _: ls.Q_L,
            operand=None,
        )
        if d_out > 1:
            Q_R = jax.lax.cond(
                do_refresh,
                lambda _: _update_eigenbasis(R_new, ls.Q_R, eps),
                lambda _: ls.Q_R,
                operand=None,
            )
        else:
            Q_R = ls.Q_R

        # Project gradient into eigenbasis
        g_rot = Q_L.T @ gW @ Q_R
        # Momentum in original basis (smooth across eigenbasis rotations per Vyas et al. 2024!)
        m_new = b1 * ls.m + (1.0 - b1) * gW
        m_rot = Q_L.T @ m_new @ Q_R
        # Second moment in eigenbasis
        v_rot_new = b2 * ls.v_rot + (1.0 - b2) * (g_rot * g_rot)

        # Bias-corrected Adam update in rotated eigenbasis, rotated back
        step_rot = (m_rot / b1_corr) / (jnp.sqrt(v_rot_new / b2_corr) + jnp.array(eps, dtype=dtype))
        step_W = Q_L @ step_rot @ Q_R.T
        W_new = W - lr * step_W

        # Standard Adam for 1D bias
        bm_new = b1 * ls.b_m + (1.0 - b1) * gb
        bv_new = b2 * ls.b_v + (1.0 - b2) * (gb * gb)
        b_new = b - lr * (bm_new / b1_corr) / (jnp.sqrt(bv_new / b2_corr) + jnp.array(eps, dtype=dtype))

        new_params.append((W_new, b_new))
        new_layers.append(
            SoapLayerState(
                m=m_new,
                v_rot=v_rot_new,
                L=L_new,
                R=R_new,
                Q_L=Q_L,
                Q_R=Q_R,
                b_m=bm_new,
                b_v=bv_new,
            )
        )

    return new_params, SoapState(step=new_step, layers=new_layers)
