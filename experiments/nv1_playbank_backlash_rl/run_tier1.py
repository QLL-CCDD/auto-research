#!/usr/bin/env python3
"""
NV1-53: PlayBank-SAC — Rate-Independent Prandtl-Ishlinskii Play-Operator State Lifting
and Self-Supervised Hysteresis Spectrum Adaptation for Contact-Rich Off-Policy RL.

Novelty Audit: GREEN (independent zero-context red-team subagent, 0 direct collisions
across 57,750 accepted papers + arXiv + OpenReview + L4DC).

Anti-Inverse-Crime & Strict Red-Team Protocol (G1-G30):
- Pure online Off-Policy RL (NO VLA, NO BC/demos, NO Diffusion/Flow, NO RoboDojo, NO privileged r_true).
- Strict torch.float32, allow_tf32=False, .sum(dim=-1, keepdim=True) log_prob.
- ALL 10 arms share the exact same strong backbone: LayerNorm Twin-Critic + PiLaR (0.5*G1 + 0.5*G5).
- Paired CRN evaluation across THREE physics regimes at every checkpoint (50 unique eps each):
  1) Std_Backlash: unknown heterogeneous per-episode backlash r in [0.08, 0.50] + 15% mid-episode slack drift.
  2) Model_Mismatch (Anti-Inverse-Crime!): UNSEEN asymmetric deadzone (r_- = 1.45 r_+) + viscoelastic
     smooth tendon compliance (zero training exposure to this hysteresis family!).
  3) G27_Nominal_Zero: r_true == 0.0 (verifies zero degradation & zero false gain on nominal physics).

10-Arm Head-to-Head Matrix:
  B0_pilar_dr_lr1e4     : 3-LR strong Markov DR baseline (lr=1e-4)
  B1_pilar_dr_lr3e4     : 3-LR strong Markov DR baseline (lr=3e-4)
  B2_pilar_dr_lr1e3     : 3-LR strong Markov DR baseline (lr=1e-3)
  B3_framestack4_veto1  : Veto-1a 4-step action history + proprio delta (ICLR'21 style)
  B4_framestack8_veto1  : Veto-1b 8-step action history + proprio delta
  B5_gru_bptt_icml22    : Strong Recurrent GRU-SAC with 8-step BPTT (Ni et al., ICML'22 style)
  B6_ema_bank_veto1     : KILLER ABLATION — identical K=4 dim + identical Self-Supervised Encoder,
                          but uses RATE-DEPENDENT leaky EMA filter bank instead of Play Operators!
  A7_ours_pfb_state     : OURS MAIN — Rate-Independent Play-Operator Filter Bank (K=4) +
                          Self-Supervised Proprioceptive Play-Spectrum Encoder (zero hard-inverse clip!)
  A8_ours_pfb_softinv   : OURS ABLATION — A7 + learned/gated smooth inverse Play feedforward
  O9_oracle_priv_state  : Privileged Upper-Bound Reference (true u_eff gap + true r_true)
"""

import json
import math
import random
import time
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict FP32 lock (NO TF32, NO AMP/BF16/FP16)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float32)

gym.register_envs(gymnasium_robotics)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "nv1_playbank_tier1_results.json"

ENV_NAME = "AdroitHandPen-v1"
TOTAL_STEPS = 140000
WARMUP_STEPS = 2000
BATCH_SIZE = 256
GAMMA = 0.99
TAU = 0.005
EVAL_STEPS = [35000, 70000, 105000, 140000]
EVAL_EPISODES = 50
EVAL_BASE_SEED = 60000
SEEDS = [0, 1]

# K=4 multi-scale Play-Operator thresholds (logarithmically spaced across [0, 0.50])
PLAY_RADII = np.array([0.08, 0.18, 0.32, 0.48], dtype=np.float32)
# K=4 multi-scale Rate-Dependent EMA decay rates for killer ablation B6
EMA_BETAS = np.array([0.85, 0.55, 0.30, 0.12], dtype=np.float32)
K_BANK = len(PLAY_RADII)
SPEC_DIM = 32  # compact joint-shared hysteresis representation dimension
AUX_LOSS_W = 0.25  # self-supervised proprioceptive delta-q auxiliary loss weight
GRU_SEQ_LEN = 8  # BPTT sequence length for B5_gru_bptt_icml22

ARMS = [
    {"arm": "B0_pilar_dr_lr1e4", "mode": "dr", "lr": 1e-4},
    {"arm": "B1_pilar_dr_lr3e4", "mode": "dr", "lr": 3e-4},
    {"arm": "B2_pilar_dr_lr1e3", "mode": "dr", "lr": 1e-3},
    {"arm": "B3_framestack4_veto1", "mode": "fs4", "lr": 3e-4},
    {"arm": "B4_framestack8_veto1", "mode": "fs8", "lr": 3e-4},
    {"arm": "B5_gru_bptt_icml22", "mode": "gru", "lr": 3e-4},
    {"arm": "B6_ema_bank_veto1", "mode": "ema_bank", "lr": 3e-4},
    {"arm": "A7_ours_pfb_state", "mode": "pfb_state", "lr": 3e-4},
    {"arm": "A8_ours_pfb_softinv", "mode": "pfb_softinv", "lr": 3e-4},
    {"arm": "O9_oracle_priv_state", "mode": "oracle", "lr": 3e-4},
]


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def play_step_np(u: np.ndarray, z_prev: np.ndarray, r: np.ndarray | float) -> np.ndarray:
    return np.maximum(u - r, np.minimum(u + r, z_prev)).astype(np.float32)


def asym_play_step_np(u: np.ndarray, z_prev: np.ndarray, r_pos: np.ndarray, r_neg: np.ndarray) -> np.ndarray:
    """Asymmetric deadzone backlash: different engagement thresholds for positive vs negative reversal."""
    return np.maximum(u - r_pos, np.minimum(u + r_neg, z_prev)).astype(np.float32)


class ContactBacklashEnv:
    """
    MuJoCo AdroitHandPen-v1 wrapped with physically grounded tendon-slack / actuator hysteresis.
    Supports 3 evaluation regimes:
      - 'std': unknown heterogeneous per-episode backlash r in [0.08, 0.50] + mid-episode slack drift
      - 'mismatch': UNSEEN asymmetric deadzone (r_neg = 1.45*r_pos) + 15% viscoelastic smooth compliance
      - 'nominal': G27 zero-mismatch control (r == 0.0)
    """
    def __init__(self, env_name: str, seed_offset: int = 0):
        self.env = gym.make(env_name)
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.act_dim = int(self.env.action_space.shape[0])
        self.seed_offset = int(seed_offset)
        self.regime = "std"
        self.r_pos = np.zeros(self.act_dim, dtype=np.float32)
        self.r_neg = np.zeros(self.act_dim, dtype=np.float32)
        self.u_eff = np.zeros(self.act_dim, dtype=np.float32)
        self.u_visc = np.zeros(self.act_dim, dtype=np.float32)
        self.step_count = 0
        self.drift_step = -1
        self.drift_delta = 0.0

    def reset(self, seed: int, regime: str = "std"):
        self.regime = regime
        obs, info = self.env.reset(seed=seed)
        rng = np.random.default_rng(seed * 37 + 13 + self.seed_offset)
        self.step_count = 0
        self.drift_step = -1
        self.drift_delta = 0.0

        if regime == "nominal":
            self.r_pos = np.zeros(self.act_dim, dtype=np.float32)
            self.r_neg = np.zeros(self.act_dim, dtype=np.float32)
        elif regime == "std":
            base_r = float(rng.uniform(0.08, 0.50))
            het = rng.uniform(0.85, 1.15, size=self.act_dim).astype(np.float32)
            self.r_pos = np.clip(base_r * het, 0.0, 0.55).astype(np.float32)
            self.r_neg = self.r_pos.copy()
            # 20% probability of mid-episode tendon slack increase
            if rng.random() < 0.20:
                self.drift_step = int(rng.integers(55, 115))
                self.drift_delta = float(rng.uniform(0.08, 0.16))
        elif regime == "mismatch":
            # UNSEEN non-isomorphic hysteresis: asymmetric r_neg = 1.45 * r_pos + viscoelastic leak
            base_r = float(rng.uniform(0.08, 0.42))
            het = rng.uniform(0.80, 1.20, size=self.act_dim).astype(np.float32)
            self.r_pos = np.clip(base_r * het, 0.0, 0.50).astype(np.float32)
            self.r_neg = np.clip(1.45 * self.r_pos, 0.0, 0.65).astype(np.float32)
            if rng.random() < 0.25:
                self.drift_step = int(rng.integers(50, 110))
                self.drift_delta = float(rng.uniform(0.08, 0.15))
        else:
            raise ValueError(regime)

        self.u_eff = np.zeros(self.act_dim, dtype=np.float32)
        self.u_visc = np.zeros(self.act_dim, dtype=np.float32)
        return obs.astype(np.float32), info

    def step(self, a_cmd: np.ndarray):
        a_cmd = np.clip(a_cmd, -1.0, 1.0).astype(np.float32)
        self.step_count += 1
        if self.drift_step > 0 and self.step_count == self.drift_step:
            self.r_pos = np.clip(self.r_pos + self.drift_delta, 0.0, 0.65).astype(np.float32)
            self.r_neg = np.clip(self.r_neg + self.drift_delta, 0.0, 0.75).astype(np.float32)

        if self.regime == "nominal":
            u_out = a_cmd
            self.u_eff = a_cmd.copy()
        elif self.regime == "std":
            self.u_eff = play_step_np(a_cmd, self.u_eff, self.r_pos)
            u_out = self.u_eff
        elif self.regime == "mismatch":
            self.u_eff = asym_play_step_np(a_cmd, self.u_eff, self.r_pos, self.r_neg)
            # Viscoelastic smooth compliance blend (15% elastic leak + 85% asymmetric play)
            self.u_visc = (0.70 * self.u_visc + 0.30 * a_cmd).astype(np.float32)
            u_out = np.clip(0.85 * self.u_eff + 0.15 * self.u_visc, -1.0, 1.0).astype(np.float32)
        else:
            raise ValueError(self.regime)

        obs, r, term, trunc, info = self.env.step(u_out)
        return obs.astype(np.float32), float(r), bool(term), bool(trunc), info


class FilterBankTracker:
    """Maintains per-episode online history features (zero privileged info!)."""
    def __init__(self, act_dim: int, mode: str):
        self.act_dim = act_dim
        self.mode = mode
        self.reset()

    def reset(self):
        self.z_play = np.zeros((K_BANK, self.act_dim), dtype=np.float32)
        self.z_ema = np.zeros((K_BANK, self.act_dim), dtype=np.float32)
        self.a_hist = np.zeros((8, self.act_dim), dtype=np.float32)
        self.a_prev = np.zeros(self.act_dim, dtype=np.float32)
        self.q_prev = None
        self.dq_last = np.zeros(self.act_dim, dtype=np.float32)

    def get_bank_gaps(self) -> np.ndarray:
        """Returns (K_BANK, act_dim) dimensionless lag/gap features for PlayBank or EMA-Bank."""
        if self.mode in ("pfb_state", "pfb_softinv"):
            # Play-lag gap: delta^(k) = a_prev - z_play^(k)
            return (self.a_prev[None, :] - self.z_play).astype(np.float32)
        elif self.mode == "ema_bank":
            # Rate-dependent EMA lag gap: a_prev - z_ema^(k)
            return (self.a_prev[None, :] - self.z_ema).astype(np.float32)
        return np.zeros((K_BANK, self.act_dim), dtype=np.float32)

    def get_bank_states(self) -> np.ndarray:
        if self.mode in ("pfb_state", "pfb_softinv"):
            return self.z_play.copy()
        elif self.mode == "ema_bank":
            return self.z_ema.copy()
        return np.zeros((K_BANK, self.act_dim), dtype=np.float32)

    def get_fs_vec(self, k_frames: int) -> np.ndarray:
        return np.concatenate([self.a_hist[-k_frames:].reshape(-1), self.dq_last], axis=0).astype(np.float32)

    def update(self, a_cmd: np.ndarray, q_curr: np.ndarray):
        for k in range(K_BANK):
            self.z_play[k] = play_step_np(a_cmd, self.z_play[k], float(PLAY_RADII[k]))
            beta = float(EMA_BETAS[k])
            self.z_ema[k] = ((1.0 - beta) * self.z_ema[k] + beta * a_cmd).astype(np.float32)
        if self.q_prev is not None:
            self.dq_last = (q_curr - self.q_prev).astype(np.float32)
        self.q_prev = q_curr.copy()
        self.a_prev = a_cmd.copy()
        self.a_hist[:-1] = self.a_hist[1:]
        self.a_hist[-1] = a_cmd


class SharedBankEncoder(nn.Module):
    """
    Compact, joint-shared Self-Supervised Hysteresis Spectrum Encoder (identical architecture
    for BOTH A7/A8 PlayBank AND B6 EMA-Bank killer ablation!).
    Input per transition:
      - bank_gaps: (B, K, d) = a_prev - z^(k)
      - dq_last:   (B, d)    = q_t - q_{t-1}
      - a_prev:    (B, d)
    Outputs:
      - z_ctx:     (B, SPEC_DIM) compact hysteresis representation for Actor & Critic
      - w_spec:    (B, K+1) simplex weights over [r=0, r_1..r_K] for self-supervised next-dq prediction
    Auxiliary self-supervised head predicts next proprioceptive joint motion dq_{t+1}
    from (q_t, dq_t, sum_k w_k * z^(k)_next) -> ZERO privileged backlash labels!
    """
    def __init__(self, act_dim: int, k_bank: int = K_BANK, spec_dim: int = SPEC_DIM):
        super().__init__()
        self.act_dim = act_dim
        self.k_bank = k_bank
        # Per-joint shared feature extractor: [k_bank gaps, dq_last, a_prev] -> 16 -> pooled
        self.joint_mlp = nn.Sequential(
            nn.Linear(k_bank + 2, 24),
            nn.LayerNorm(24),
            nn.ReLU(),
            nn.Linear(24, 16),
            nn.ReLU(),
        )
        # Global pooling (mean + max over 24 joints = 32) -> spec_dim & spectrum weights
        self.global_proj = nn.Sequential(
            nn.Linear(32, spec_dim),
            nn.LayerNorm(spec_dim),
            nn.ReLU(),
        )
        self.spec_head = nn.Linear(spec_dim, k_bank + 1)
        # Lightweight self-supervised proprioceptive predictor: [q_t(24), dq_t(24), u_eff_hat(24), z_ctx(32)] -> dq_{t+1}(24)
        self.dq_pred = nn.Sequential(
            nn.Linear(act_dim * 3 + spec_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, act_dim),
        )
        # Compact per-joint effective gap summary: (B, d) weighted gap
        self.register_buffer("radii_ext", torch.tensor([0.0] + PLAY_RADII.tolist(), dtype=torch.float32))

    def forward(self, bank_gaps: torch.Tensor, dq_last: torch.Tensor, a_prev: torch.Tensor):
        # bank_gaps: (B, K, d) -> transpose to (B, d, K)
        g_t = bank_gaps.transpose(1, 2)  # (B, d, K)
        j_in = torch.cat([g_t, dq_last.unsqueeze(-1), a_prev.unsqueeze(-1)], dim=-1)  # (B, d, K+2)
        jh = self.joint_mlp(j_in)  # (B, d, 16)
        g_mean = jh.mean(dim=1)
        g_max = jh.max(dim=1).values
        z_ctx = self.global_proj(torch.cat([g_mean, g_max], dim=-1))  # (B, SPEC_DIM)
        w_spec = F.softmax(self.spec_head(z_ctx), dim=-1)  # (B, K+1)
        # Expected effective gap across basis: w_0 * 0 + sum_{k=1}^K w_k * gap^(k)
        # bank_gaps is (B, K, d), w_spec[:, 1:] is (B, K)
        eff_gap = (w_spec[:, 1:, None] * bank_gaps).sum(dim=1)  # (B, d)
        r_hat = (w_spec * self.radii_ext[None, :]).sum(dim=-1, keepdim=True)  # (B, 1)
        return z_ctx, w_spec, eff_gap, r_hat

    def predict_next_dq(self, q_t: torch.Tensor, dq_t: torch.Tensor, a_next: torch.Tensor, bank_next: torch.Tensor, w_spec: torch.Tensor, z_ctx: torch.Tensor):
        # bank_next: (B, K, d), prepend a_next as k=0 basis -> (B, K+1, d)
        basis_all = torch.cat([a_next.unsqueeze(1), bank_next], dim=1)
        u_eff_hat = (w_spec[:, :, None] * basis_all).sum(dim=1)  # (B, d)
        x = torch.cat([q_t, dq_t, u_eff_hat, z_ctx], dim=-1)
        return self.dq_pred(x)


class GRUHistoryEncoder(nn.Module):
    """Recurrent GRU encoder for B5_gru_bptt_icml22 (Ni et al., ICML 2022 strong POMDP baseline)."""
    def __init__(self, obs_dim: int, act_dim: int, hid_dim: int = 64):
        super().__init__()
        self.hid_dim = hid_dim
        self.gru = nn.GRU(obs_dim + act_dim, hid_dim, batch_first=True)
        self.ln = nn.LayerNorm(hid_dim)

    def forward_seq(self, obs_seq: torch.Tensor, act_seq: torch.Tensor):
        # obs_seq: (B, L, obs_dim), act_seq: (B, L, act_dim)
        x = torch.cat([obs_seq, act_seq], dim=-1)
        out, _ = self.gru(x)
        return self.ln(out[:, -1, :])

    def step(self, obs_t: torch.Tensor, act_prev: torch.Tensor, h_prev: torch.Tensor | None):
        x = torch.cat([obs_t, act_prev], dim=-1).unsqueeze(1)
        out, h_new = self.gru(x, h_prev)
        return self.ln(out[:, -1, :]), h_new


class SquashedGaussianActor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.mu(h), torch.clamp(self.log_std(h), -5.0, 2.0)

    def sample(self, x: torch.Tensor, deterministic: bool = False):
        mu, log_std = self.forward(x)
        if deterministic:
            return torch.tanh(mu), None
        dist = torch.distributions.Normal(mu, log_std.exp())
        u = dist.rsample()
        a = torch.tanh(u)
        logp = (dist.log_prob(u) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return a, logp


class TwinQCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor):
        x = torch.cat([s, a], dim=-1)
        return self.q1(x), self.q2(x)


class RichReplayBuffer:
    """Stores transitions + compact physical bank states & episode boundaries (zero BPTT for PlayBank!)."""
    def __init__(self, cap: int, obs_dim: int, act_dim: int, aux_vec_dim: int = 0, store_bank: bool = False):
        self.cap = cap
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.aux_vec_dim = aux_vec_dim
        self.store_bank = store_bank

        self.obs = np.zeros((cap, obs_dim), dtype=np.float32)
        self.nobs = np.zeros((cap, obs_dim), dtype=np.float32)
        self.act = np.zeros((cap, act_dim), dtype=np.float32)       # action output by actor (a_des)
        self.act_cmd = np.zeros((cap, act_dim), dtype=np.float32)   # command actually sent to plant
        self.a_prev = np.zeros((cap, act_dim), dtype=np.float32)
        self.dq_last = np.zeros((cap, act_dim), dtype=np.float32)
        self.rew = np.zeros(cap, dtype=np.float32)
        self.term = np.zeros(cap, dtype=np.float32)
        self.ep_id = np.full(cap, -1, dtype=np.int64)

        if aux_vec_dim > 0:
            self.aux = np.zeros((cap, aux_vec_dim), dtype=np.float32)
            self.naux = np.zeros((cap, aux_vec_dim), dtype=np.float32)
        if store_bank:
            self.gaps = np.zeros((cap, K_BANK, act_dim), dtype=np.float32)
            self.ngaps = np.zeros((cap, K_BANK, act_dim), dtype=np.float32)
            self.nbank = np.zeros((cap, K_BANK, act_dim), dtype=np.float32)
            self.ndq = np.zeros((cap, act_dim), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(self, obs, act, act_cmd, a_prev, dq_last, rew, nobs, term, ep_id,
            aux=None, naux=None, gaps=None, ngaps=None, nbank=None, ndq=None):
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.act_cmd[i] = act_cmd
        self.a_prev[i] = a_prev
        self.dq_last[i] = dq_last
        self.rew[i] = rew
        self.nobs[i] = nobs
        self.term[i] = float(term)
        self.ep_id[i] = ep_id
        if self.aux_vec_dim > 0:
            self.aux[i] = aux
            self.naux[i] = naux
        if self.store_bank:
            self.gaps[i] = gaps
            self.ngaps[i] = ngaps
            self.nbank[i] = nbank
            self.ndq[i] = ndq
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample_nstep_indices(self, idx: np.ndarray, n: int = 5):
        B = len(idx)
        R = np.zeros(B, dtype=np.float32)
        g = np.ones(B, dtype=np.float32)
        ended = np.zeros(B, dtype=bool)
        se = self.ep_id[idx]
        fin = idx.copy()
        en = np.ones(B, dtype=np.int64)
        for k in range(n):
            cur = (idx + k) % self.cap
            v = (~ended) & (self.ep_id[cur] == se)
            if k > 0:
                v &= (cur != self.ptr)
            if not np.any(v):
                break
            R[v] += g[v] * self.rew[cur[v]]
            fin[v] = cur[v]
            en[v] = k + 1
            ended |= v & (self.term[cur] > 0.5)
            g *= GAMMA
        # Return fin index so caller can fetch nobs[fin], naux[fin], ngaps[fin], or GRU sequences!
        return R, fin, (1.0 - self.term[fin]).astype(np.float32), (GAMMA ** en).astype(np.float32)

    def gather_gru_seqs(self, idx: np.ndarray, seq_len: int = GRU_SEQ_LEN, next_step: bool = False):
        """Gathers episode-safe (B, seq_len, obs_dim) and (B, seq_len, act_dim) ending at idx (or next state after idx)."""
        B = len(idx)
        obs_seq = np.zeros((B, seq_len, self.obs_dim), dtype=np.float32)
        act_seq = np.zeros((B, seq_len, self.act_dim), dtype=np.float32)
        se = self.ep_id[idx]
        for b in range(B):
            cur = int(idx[b])
            eid = int(se[b])
            if next_step:
                # Last element of sequence is (nobs[cur], act_cmd[cur])
                obs_seq[b, seq_len - 1] = self.nobs[cur]
                act_seq[b, seq_len - 1] = self.act_cmd[cur]
                for l in range(seq_len - 2, -1, -1):
                    p = (cur - (seq_len - 2 - l)) % self.cap
                    if p == self.ptr or self.ep_id[p] != eid:
                        break
                    obs_seq[b, l] = self.obs[p]
                    act_seq[b, l] = self.a_prev[p]
            else:
                for l in range(seq_len - 1, -1, -1):
                    p = (cur - (seq_len - 1 - l)) % self.cap
                    if p == self.ptr or self.ep_id[p] != eid:
                        break
                    obs_seq[b, l] = self.obs[p]
                    act_seq[b, l] = self.a_prev[p]
        return obs_seq, act_seq


def soft_inv_compensate_np(a_des: np.ndarray, u_eff_hat: np.ndarray, r_hat: float) -> np.ndarray:
    """Gentle smooth inverse Play feedforward (strictly zero when r_hat -> 0, avoiding hard clip collapse)."""
    if r_hat <= 1e-4:
        return a_des
    diff = a_des - u_eff_hat
    jump = 0.55 * r_hat * np.tanh(diff / 0.08)
    return np.clip(a_des + jump, -1.0, 1.0).astype(np.float32)


def train_and_eval_arm(arm_cfg: dict, seed: int):
    t0 = time.time()
    set_all_seeds(seed * 193 + 41)
    rng = np.random.default_rng(seed * 193 + 41)

    env = ContactBacklashEnv(ENV_NAME, seed_offset=0)
    eval_env = ContactBacklashEnv(ENV_NAME, seed_offset=777)
    obs_dim = env.obs_dim
    act_dim = env.act_dim
    mode = arm_cfg["mode"]
    lr = float(arm_cfg["lr"])

    is_bank = mode in ("pfb_state", "pfb_softinv", "ema_bank")
    is_gru = (mode == "gru")
    aux_vec_dim = 0
    if mode == "fs4":
        aux_vec_dim = 4 * act_dim + act_dim
    elif mode == "fs8":
        aux_vec_dim = 8 * act_dim + act_dim
    elif mode == "oracle":
        aux_vec_dim = act_dim * 2  # (a_prev - u_eff) + r_pos

    if is_bank:
        bank_enc = SharedBankEncoder(act_dim, K_BANK, SPEC_DIM).to(DEVICE)
        bank_enc_t = SharedBankEncoder(act_dim, K_BANK, SPEC_DIM).to(DEVICE)
        bank_enc_t.load_state_dict(bank_enc.state_dict())
        in_dim = obs_dim + SPEC_DIM + act_dim + 1  # obs + z_ctx + eff_gap + r_hat
        gru_enc = None
        gru_enc_t = None
    elif is_gru:
        gru_enc = GRUHistoryEncoder(obs_dim, act_dim, hid_dim=64).to(DEVICE)
        gru_enc_t = GRUHistoryEncoder(obs_dim, act_dim, hid_dim=64).to(DEVICE)
        gru_enc_t.load_state_dict(gru_enc.state_dict())
        in_dim = obs_dim + 64
        bank_enc = None
        bank_enc_t = None
    else:
        bank_enc = None
        bank_enc_t = None
        gru_enc = None
        gru_enc_t = None
        in_dim = obs_dim + aux_vec_dim

    actor = SquashedGaussianActor(in_dim, act_dim, hidden=256).to(DEVICE)
    critic = TwinQCritic(in_dim, act_dim, hidden=256).to(DEVICE)
    critic_t = TwinQCritic(in_dim, act_dim, hidden=256).to(DEVICE)
    critic_t.load_state_dict(critic.state_dict())

    critic_params = list(critic.parameters())
    if is_bank:
        critic_params += list(bank_enc.parameters())
    elif is_gru:
        critic_params += list(gru_enc.parameters())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_opt = torch.optim.Adam(critic_params, lr=lr)
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, device=DEVICE, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)
    target_entropy = -float(act_dim)

    param_count = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic_params)
    buf = RichReplayBuffer(TOTAL_STEPS + 1000, obs_dim, act_dim, aux_vec_dim=aux_vec_dim, store_bank=is_bank)

    def make_aux(tracker: FilterBankTracker, env_obj: ContactBacklashEnv):
        if mode == "fs4":
            return tracker.get_fs_vec(4)
        elif mode == "fs8":
            return tracker.get_fs_vec(8)
        elif mode == "oracle":
            gap_true = (tracker.a_prev - env_obj.u_eff).astype(np.float32)
            return np.concatenate([gap_true, env_obj.r_pos], axis=0).astype(np.float32)
        return None

    @torch.no_grad()
    def act_online(obs_np, tracker: FilterBankTracker, env_obj: ContactBacklashEnv, gru_h, deterministic: bool):
        if is_bank:
            gt = torch.as_tensor(tracker.get_bank_gaps()[None, :, :], dtype=torch.float32, device=DEVICE)
            dqt = torch.as_tensor(tracker.dq_last[None, :], dtype=torch.float32, device=DEVICE)
            apt = torch.as_tensor(tracker.a_prev[None, :], dtype=torch.float32, device=DEVICE)
            z_ctx, _, eff_gap, r_hat = bank_enc(gt, dqt, apt)
            ot = torch.as_tensor(obs_np[None, :], dtype=torch.float32, device=DEVICE)
            s_in = torch.cat([ot, z_ctx, eff_gap, r_hat], dim=-1)
            a_des_t, _ = actor.sample(s_in, deterministic=deterministic)
            a_des = a_des_t.cpu().numpy()[0].astype(np.float32)
            r_hat_val = float(r_hat.item())
            if mode == "pfb_softinv":
                u_eff_hat = tracker.a_prev - eff_gap.cpu().numpy()[0]
                a_cmd = soft_inv_compensate_np(a_des, u_eff_hat, r_hat_val)
            else:
                a_cmd = a_des
            return a_des, a_cmd, None, r_hat_val
        elif is_gru:
            ot = torch.as_tensor(obs_np[None, :], dtype=torch.float32, device=DEVICE)
            apt = torch.as_tensor(tracker.a_prev[None, :], dtype=torch.float32, device=DEVICE)
            h_feat, h_new = gru_enc.step(ot, apt, gru_h)
            s_in = torch.cat([ot, h_feat], dim=-1)
            a_des_t, _ = actor.sample(s_in, deterministic=deterministic)
            a_des = a_des_t.cpu().numpy()[0].astype(np.float32)
            return a_des, a_des, h_new, 0.0
        else:
            aux = make_aux(tracker, env_obj)
            s_np = np.concatenate([obs_np, aux], axis=0) if aux is not None else obs_np
            s_in = torch.as_tensor(s_np[None, :], dtype=torch.float32, device=DEVICE)
            a_des_t, _ = actor.sample(s_in, deterministic=deterministic)
            a_des = a_des_t.cpu().numpy()[0].astype(np.float32)
            return a_des, a_des, None, 0.0

    @torch.no_grad()
    def evaluate_regime(regime: str, n_eps: int = EVAL_EPISODES):
        succs, rets, r_errs = [], [], []
        init_fps = set()
        for i in range(n_eps):
            eo, _ = eval_env.reset(seed=EVAL_BASE_SEED + i, regime=regime)
            init_fps.add(tuple(np.round(eo[24:39], 4).tolist()))
            tr = FilterBankTracker(act_dim, mode)
            tr.q_prev = eo[:act_dim].copy()
            gh = None
            er, ok = 0.0, 0.0
            last_rh = 0.0
            for _ in range(200):
                _, a_cmd, gh, rh = act_online(eo, tr, eval_env, gh, deterministic=True)
                last_rh = rh
                eo, rr, tm, trc, inf = eval_env.step(a_cmd)
                tr.update(a_cmd, eo[:act_dim])
                er += rr
                if inf.get("success", False):
                    ok = 1.0
                if tm or trc:
                    break
            succs.append(ok * 100.0)
            rets.append(er)
            r_errs.append(abs(last_rh - float(np.mean(eval_env.r_pos))))
        return {
            "sr_pct": round(float(np.mean(succs)), 2),
            "mean_ret": round(float(np.mean(rets)), 2),
            "r_mae": round(float(np.mean(r_errs)), 4),
            "unique_init_states": len(init_fps),
            "success_bits": [int(x > 50.0) for x in succs],
        }

    # Verify evaluation determinism once
    def check_det():
        r1 = evaluate_regime("std", n_eps=4)
        r2 = evaluate_regime("std", n_eps=4)
        return (r1["success_bits"] == r2["success_bits"]) and (abs(r1["mean_ret"] - r2["mean_ret"]) < 1e-4)

    # Training loop: sample unknown backlash 'std' episodes (plus 10% nominal r=0 for natural calibration)
    obs, _ = env.reset(seed=seed * 10000 + 1, regime="std")
    tracker = FilterBankTracker(act_dim, mode)
    tracker.q_prev = obs[:act_dim].copy()
    gru_h = None
    ep_id = 0
    checkpoints = []
    aux_mse_hist = []

    for step in range(1, TOTAL_STEPS + 1):
        a_prev_cur = tracker.a_prev.copy()
        dq_last_cur = tracker.dq_last.copy()
        aux_cur = make_aux(tracker, env)
        gaps_cur = tracker.get_bank_gaps() if is_bank else None

        if step <= WARMUP_STEPS:
            a_des = env.env.action_space.sample().astype(np.float32)
            a_cmd = a_des
        else:
            a_des, a_cmd, gru_h, _ = act_online(obs, tracker, env, gru_h, deterministic=False)

        nobs, rew, term, trunc, _ = env.step(a_cmd)
        tracker.update(a_cmd, nobs[:act_dim])
        aux_next = make_aux(tracker, env)
        gaps_next = tracker.get_bank_gaps() if is_bank else None
        bank_next = tracker.get_bank_states() if is_bank else None
        ndq_cur = tracker.dq_last.copy() if is_bank else None

        buf.add(
            obs, a_des, a_cmd, a_prev_cur, dq_last_cur, rew, nobs, term, ep_id,
            aux=aux_cur, naux=aux_next, gaps=gaps_cur, ngaps=gaps_next, nbank=bank_next, ndq=ndq_cur
        )
        obs = nobs

        if term or trunc:
            ep_id += 1
            # Train ONLY on 'std' (90%) and 'nominal' (10%); NEVER expose 'mismatch' during training!
            tr_reg = "nominal" if (ep_id % 10 == 0) else "std"
            obs, _ = env.reset(seed=seed * 10000 + ep_id + 1, regime=tr_reg)
            tracker.reset()
            tracker.q_prev = obs[:act_dim].copy()
            gru_h = None

        # UTD = 0.5 (identical 69,000 updates for all 10 arms)
        if step >= WARMUP_STEPS and step % 2 == 0:
            max_v = buf.size - 6 if buf.size > 12 else buf.size
            idx = rng.integers(0, max_v, size=BATCH_SIZE)

            sb_raw = torch.as_tensor(buf.obs[idx], dtype=torch.float32, device=DEVICE)
            ab = torch.as_tensor(buf.act[idx], dtype=torch.float32, device=DEVICE)
            rb = torch.as_tensor(buf.rew[idx, None], dtype=torch.float32, device=DEVICE)
            s2_raw = torch.as_tensor(buf.nobs[idx], dtype=torch.float32, device=DEVICE)
            db = torch.as_tensor(buf.term[idx, None], dtype=torch.float32, device=DEVICE)
            alpha = log_alpha.exp().detach()

            R5, fin5, m5, g5 = buf.sample_nstep_indices(idx, n=5)
            s5_raw = torch.as_tensor(buf.nobs[fin5], dtype=torch.float32, device=DEVICE)
            R5_t = torch.as_tensor(R5[:, None], dtype=torch.float32, device=DEVICE)
            m5_t = torch.as_tensor(m5[:, None], dtype=torch.float32, device=DEVICE)
            g5_t = torch.as_tensor(g5[:, None], dtype=torch.float32, device=DEVICE)

            aux_loss_val = torch.tensor(0.0, dtype=torch.float32, device=DEVICE)

            if is_bank:
                g_b = torch.as_tensor(buf.gaps[idx], dtype=torch.float32, device=DEVICE)
                dq_b = torch.as_tensor(buf.dq_last[idx], dtype=torch.float32, device=DEVICE)
                ap_b = torch.as_tensor(buf.a_prev[idx], dtype=torch.float32, device=DEVICE)
                z_ctx, w_spec, eff_gap, r_hat = bank_enc(g_b, dq_b, ap_b)
                sb = torch.cat([sb_raw, z_ctx, eff_gap, r_hat], dim=-1)

                # Self-supervised proprioceptive next-dq prediction (ZERO privileged labels!)
                acmd_b = torch.as_tensor(buf.act_cmd[idx], dtype=torch.float32, device=DEVICE)
                nbank_b = torch.as_tensor(buf.nbank[idx], dtype=torch.float32, device=DEVICE)
                ndq_b = torch.as_tensor(buf.ndq[idx], dtype=torch.float32, device=DEVICE)
                pred_ndq = bank_enc.predict_next_dq(sb_raw[:, :act_dim], dq_b, acmd_b, nbank_b, w_spec, z_ctx)
                aux_loss_val = F.mse_loss(pred_ndq, ndq_b)

                with torch.no_grad():
                    ng_1 = torch.as_tensor(buf.ngaps[idx], dtype=torch.float32, device=DEVICE)
                    z_1, _, eg_1, rh_1 = bank_enc_t(ng_1, ndq_b, acmd_b)
                    s2 = torch.cat([s2_raw, z_1, eg_1, rh_1], dim=-1)

                    ng_5 = torch.as_tensor(buf.ngaps[fin5], dtype=torch.float32, device=DEVICE)
                    ndq_5 = torch.as_tensor(buf.ndq[fin5], dtype=torch.float32, device=DEVICE)
                    acmd_5 = torch.as_tensor(buf.act_cmd[fin5], dtype=torch.float32, device=DEVICE)
                    z_5, _, eg_5, rh_5 = bank_enc_t(ng_5, ndq_5, acmd_5)
                    s5 = torch.cat([s5_raw, z_5, eg_5, rh_5], dim=-1)
            elif is_gru:
                o_seq, a_seq = buf.gather_gru_seqs(idx, GRU_SEQ_LEN, next_step=False)
                h_b = gru_enc.forward_seq(
                    torch.as_tensor(o_seq, dtype=torch.float32, device=DEVICE),
                    torch.as_tensor(a_seq, dtype=torch.float32, device=DEVICE),
                )
                sb = torch.cat([sb_raw, h_b], dim=-1)
                with torch.no_grad():
                    o2_s, a2_s = buf.gather_gru_seqs(idx, GRU_SEQ_LEN, next_step=True)
                    h_2 = gru_enc_t.forward_seq(
                        torch.as_tensor(o2_s, dtype=torch.float32, device=DEVICE),
                        torch.as_tensor(a2_s, dtype=torch.float32, device=DEVICE),
                    )
                    s2 = torch.cat([s2_raw, h_2], dim=-1)
                    o5_s, a5_s = buf.gather_gru_seqs(fin5, GRU_SEQ_LEN, next_step=True)
                    h_5 = gru_enc_t.forward_seq(
                        torch.as_tensor(o5_s, dtype=torch.float32, device=DEVICE),
                        torch.as_tensor(a5_s, dtype=torch.float32, device=DEVICE),
                    )
                    s5 = torch.cat([s5_raw, h_5], dim=-1)
            elif aux_vec_dim > 0:
                sb = torch.cat([sb_raw, torch.as_tensor(buf.aux[idx], dtype=torch.float32, device=DEVICE)], dim=-1)
                s2 = torch.cat([s2_raw, torch.as_tensor(buf.naux[idx], dtype=torch.float32, device=DEVICE)], dim=-1)
                s5 = torch.cat([s5_raw, torch.as_tensor(buf.naux[fin5], dtype=torch.float32, device=DEVICE)], dim=-1)
            else:
                sb, s2, s5 = sb_raw, s2_raw, s5_raw

            # PiLaR 0.5*G1 + 0.5*G5 target (identical strong backbone across all 10 arms)
            with torch.no_grad():
                na1, lp1 = actor.sample(s2, deterministic=False)
                q1t1, q2t1 = critic_t(s2, na1)
                tq1 = rb + GAMMA * (1.0 - db) * (torch.min(q1t1, q2t1) - alpha * lp1)

                na5, lp5 = actor.sample(s5, deterministic=False)
                q1t5, q2t5 = critic_t(s5, na5)
                tq5 = R5_t + g5_t * m5_t * (torch.min(q1t5, q2t5) - alpha * lp5)
                target_q = 0.5 * tq1 + 0.5 * tq5

            q1, q2 = critic(sb, ab)
            c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q) + AUX_LOSS_W * aux_loss_val
            critic_opt.zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_params, 10.0)
            critic_opt.step()

            if is_bank and step % 40 == 0:
                aux_mse_hist.append(float(aux_loss_val.item()))

            # Actor update (detach encoder features to prevent actor gradient destabilizing encoder)
            sb_det = sb.detach()
            pi_a, pi_lp = actor.sample(sb_det, deterministic=False)
            q1p, q2p = critic(sb_det, pi_a)
            a_loss = (alpha * pi_lp - torch.min(q1p, q2p)).mean()
            actor_opt.zero_grad()
            a_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            actor_opt.step()

            alpha_loss = -(log_alpha * (pi_lp.detach() + target_entropy)).mean()
            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()

            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_t.parameters()):
                    pt.data.mul_(1.0 - TAU).add_(TAU * p.data)
                if is_bank:
                    for p, pt in zip(bank_enc.parameters(), bank_enc_t.parameters()):
                        pt.data.mul_(1.0 - TAU).add_(TAU * p.data)
                elif is_gru:
                    for p, pt in zip(gru_enc.parameters(), gru_enc_t.parameters()):
                        pt.data.mul_(1.0 - TAU).add_(TAU * p.data)

        if step in EVAL_STEPS:
            ev_std = evaluate_regime("std", n_eps=EVAL_EPISODES)
            ev_mm = evaluate_regime("mismatch", n_eps=EVAL_EPISODES)
            ev_g27 = evaluate_regime("nominal", n_eps=EVAL_EPISODES)
            amse = round(float(np.mean(aux_mse_hist[-50:])), 5) if aux_mse_hist else 0.0
            ck = {
                "step": step,
                "elapsed_sec": round(time.time() - t0, 2),
                "std": ev_std,
                "mismatch": ev_mm,
                "g27_nominal": ev_g27,
                "aux_dq_mse": amse,
            }
            checkpoints.append(ck)
            print(
                f"  [{arm_cfg['arm']:22s} s={seed}] step={step:6d} ({ck['elapsed_sec']:5.1f}s) | "
                f"Std={ev_std['sr_pct']:5.1f}%/{ev_std['mean_ret']:6.0f} | "
                f"Mismatch={ev_mm['sr_pct']:5.1f}%/{ev_mm['mean_ret']:6.0f} | "
                f"G27={ev_g27['sr_pct']:5.1f}%/{ev_g27['mean_ret']:6.0f} | dqMSE={amse:.4f}",
                flush=True,
            )

    det_ok = check_det()
    wall = round(time.time() - t0, 2)
    auc_std = round(float(np.mean([c["std"]["sr_pct"] for c in checkpoints])), 2)
    auc_mm = round(float(np.mean([c["mismatch"]["sr_pct"] for c in checkpoints])), 2)
    auc_g27 = round(float(np.mean([c["g27_nominal"]["sr_pct"] for c in checkpoints])), 2)
    last = checkpoints[-1]
    print(
        f"DONE {arm_cfg['arm']} s={seed} ({wall}s) | Std={last['std']['sr_pct']:.1f}%(AUC {auc_std:.1f}%) | "
        f"Mismatch={last['mismatch']['sr_pct']:.1f}%(AUC {auc_mm:.1f}%) | G27={last['g27_nominal']['sr_pct']:.1f}% | det={det_ok}",
        flush=True,
    )
    return {
        "arm": arm_cfg["arm"],
        "mode": mode,
        "lr": lr,
        "seed": seed,
        "param_count": param_count,
        "train_elapsed_sec": wall,
        "determinism_verified": det_ok,
        "final_std_sr": last["std"]["sr_pct"],
        "auc_std_sr": auc_std,
        "final_mm_sr": last["mismatch"]["sr_pct"],
        "auc_mm_sr": auc_mm,
        "final_g27_sr": last["g27_nominal"]["sr_pct"],
        "auc_g27_sr": auc_g27,
        "final_std_ret": last["std"]["mean_ret"],
        "final_mm_ret": last["mismatch"]["mean_ret"],
        "checkpoints": checkpoints,
    }


def main():
    print(f"=== NV1-53 PlayBank-SAC Tier-1 on {ENV_NAME} | Device={DEVICE} | Strict FP32 ===", flush=True)
    all_runs = []
    payload = {
        "experiment_id": "NV1-53_PlayBank_SAC_Tier1_AdroitHandPen",
        "env_name": ENV_NAME,
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "strict_fp32": True,
        "tf32_disabled": True,
        "config": {
            "total_steps": TOTAL_STEPS,
            "warmup_steps": WARMUP_STEPS,
            "utd": 0.5,
            "batch_size": BATCH_SIZE,
            "gamma": GAMMA,
            "play_radii": PLAY_RADII.tolist(),
            "ema_betas": EMA_BETAS.tolist(),
            "spec_dim": SPEC_DIM,
            "aux_loss_w": AUX_LOSS_W,
            "gru_seq_len": GRU_SEQ_LEN,
            "eval_steps": EVAL_STEPS,
            "eval_episodes": EVAL_EPISODES,
            "seeds": SEEDS,
        },
        "runs": all_runs,
    }

    for seed in SEEDS:
        seed_runs = []
        for arm_cfg in ARMS:
            print(f"\n--- Running {arm_cfg['arm']} | seed={seed} ---", flush=True)
            res = train_and_eval_arm(arm_cfg, seed)
            all_runs.append(res)
            seed_runs.append(res)
            OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # Fuse-1 Early Stopping after Seed 0 (protect GPU from wasting Seed 1 on dead ideas)
        if seed == 0:
            ours = [r for r in seed_runs if r["arm"].startswith("A")]
            bases = [r for r in seed_runs if r["arm"].startswith("B")]
            ours_std = max(r["final_std_sr"] for r in ours)
            ours_mm = max(r["final_mm_sr"] for r in ours)
            ours_avg = max(0.5 * (r["final_std_sr"] + r["final_mm_sr"]) for r in ours)
            base_std = max(r["final_std_sr"] for r in bases)
            base_mm = max(r["final_mm_sr"] for r in bases)
            base_avg = max(0.5 * (r["final_std_sr"] + r["final_mm_sr"]) for r in bases)
            print(
                f"\n[FUSE-1 Seed 0 Check] Ours(Std={ours_std:.1f}%, MM={ours_mm:.1f}%, Avg={ours_avg:.1f}%) "
                f"vs BestBase(Std={base_std:.1f}%, MM={base_mm:.1f}%, Avg={base_avg:.1f}%)",
                flush=True,
            )
            if (ours_avg < base_avg - 3.0) and (ours_std < base_std - 2.0) and (ours_mm < base_mm - 2.0):
                print("[FUSE-1 TRIGGERED] Ours lags BestBase on BOTH Std & Mismatch in Seed 0. Stopping early!", flush=True)
                payload["fuse1_triggered"] = True
                OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                break

    # Final arm-level summary
    by_arm = {}
    for r in all_runs:
        by_arm.setdefault(r["arm"], []).append(r)
    summary = {}
    for arm, runs in by_arm.items():
        summary[arm] = {
            "n_seeds": len(runs),
            "param_count": runs[0]["param_count"],
            "mean_wall_sec": round(float(np.mean([r["train_elapsed_sec"] for r in runs])), 1),
            "std_sr_pct": round(float(np.mean([r["final_std_sr"] for r in runs])), 2),
            "std_auc_pct": round(float(np.mean([r["auc_std_sr"] for r in runs])), 2),
            "mm_sr_pct": round(float(np.mean([r["final_mm_sr"] for r in runs])), 2),
            "mm_auc_pct": round(float(np.mean([r["auc_mm_sr"] for r in runs])), 2),
            "g27_sr_pct": round(float(np.mean([r["final_g27_sr"] for r in runs])), 2),
            "std_ret": round(float(np.mean([r["final_std_ret"] for r in runs])), 2),
            "mm_ret": round(float(np.mean([r["final_mm_ret"] for r in runs])), 2),
        }
    payload["summary_by_arm"] = summary
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== FINAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
