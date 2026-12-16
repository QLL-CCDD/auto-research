"""
Auto-Research v4.2 Stage-0a + Stage-0b Closed-Loop Probe (NV5-06):
"First-Law Integral Calorimetry + Stance-Gated Electro-Thermal Decoupling (IET-SGET)
 under Hidden Internal Thermal-Conductance Degradation & Irreversible Magnetic Derating"

Physical realism upgraded directly against dual-searcher OpenReview critiques:
  - Unknown per-actuator VSI inverter dead-time voltage bias v_dead_j ~ U[0.06, 0.14]
  - Velocity-dependent back-EMF permanent-magnet flux thermal drift noise
  - Hidden internal winding-to-case thermal conductance fault (R_wc 4.0-6.5x, C_w 0.62-0.78x)
  - Anti-correlated case-temperature deception: faulty joints read COOLER on housing NTC T_c!
  - Strict ZERO t=0 leakage: T_w(0) = T_c(0) = 25C, zero current/voltage residual at t=0.
  - Strict physical task success: upright (not fell), zero irreversible actuator derating
    (n_derated == 0), and high-dynamic sprint completion dx >= 8.5m within 300 steps (15s).

5 strictly-matched FP32 arms on 3D MuJoCo Ant-v5 (probe_seed=777, disjoint from [101,201,301]):
  1. Oracle_Privileged_PPO          : True [T_w, R_wc, derated] (upper bound)
  2. History_GRU_PPO                : Standard sensors [raw_obs, T_c, I_m, v_res] -> GRU-PPO
  3. Steelman_NominalThermalObs_MLP : Nominal 2-node Luenberger observer (2605.27046/Song'26 paradigm)
  4. Ablation_Ungated_Elec_MLP      : Ablation removing stance low-vel gating & cold-start VSI calibration
  5. Ours_IET_SGET_MLP              : First-law integral calorimetry + stance-gated differential
                                      electrical resistance fusion -> [Tw_fused, Rwc_hat, margin] -> MLP
"""
import argparse
import math
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

import tier1_harness as th

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float32)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. Realistic Electro-Thermal-Magnetic Ant-v5 + 3 Online Observers
# ==============================================================================
class IETSGETThermalAntEnv:
    def __init__(self, seed: int = 0):
        self.env = gym.make("Ant-v5")
        self.uw = self.env.unwrapped
        self.model = self.uw.model
        self.data = self.uw.data
        self.rng = np.random.default_rng(seed)

        self.obs_dim_raw = int(self.env.observation_space.shape[0])
        self.act_dim = int(self.env.action_space.shape[0])  # 8 joints
        # Base sensor obs = raw MuJoCo obs + [T_case_norm(8), I_meas(8), v_res(8)]
        self.obs_dim_base = self.obs_dim_raw + 3 * self.act_dim
        self.max_steps = 300
        self.dt_ctrl = float(self.model.opt.timestep * self.uw.frame_skip)
        self.control_hz = int(round(1.0 / self.dt_ctrl))

        # Calibrated physical constants
        self.T_amb = 25.0
        self.T_crit = 110.0
        self.alpha_cu = 0.00393
        self.beta_mag = 0.0018
        self.C_w_nom = 1.35
        self.C_c_nom = 4.80
        self.R_wc_nom = 1.00
        self.R_ca_nom = 1.40
        self.P_scale = 24.0
        self.derated_ceiling = 0.18

        self.x_goal = 8.5
        self.max_tilt = 0.78

        self._init_state_vars()

    def _init_state_vars(self):
        n = self.act_dim
        self.T_w = np.full(n, self.T_amb, dtype=np.float64)
        self.T_c = np.full(n, self.T_amb, dtype=np.float64)
        self.R_wc = np.full(n, self.R_wc_nom, dtype=np.float64)
        self.R_ca = np.full(n, self.R_ca_nom, dtype=np.float64)
        self.C_w = np.full(n, self.C_w_nom, dtype=np.float64)
        self.v_dead_true = np.full(n, 0.10, dtype=np.float64)
        self.derated = np.zeros(n, dtype=np.float64)

        # Strictly zero/ambient sensor state at t=0
        self.last_I_meas = np.zeros(n, dtype=np.float64)
        self.last_v_res = np.zeros(n, dtype=np.float64)

        # (A) Steelman: Nominal 2-node Luenberger thermal observer
        self.nom_Tw_hat = np.full(n, self.T_amb, dtype=np.float64)
        self.nom_Tc_hat = np.full(n, self.T_amb, dtype=np.float64)

        # (B) Ablation: Ungated raw voltage/current ratio (no stance gate, no VSI dead-time cal)
        self.ung_rho = np.ones(n, dtype=np.float64)
        self.ung_Tw_hat = np.full(n, self.T_amb, dtype=np.float64)
        self.ung_int_dT = np.zeros(n, dtype=np.float64)
        self.ung_Q_ca = np.zeros(n, dtype=np.float64)
        self.ung_Rwc_hat = np.full(n, self.R_wc_nom, dtype=np.float64)

        # (C) Ours: IET-SGET (First-Law Integral Calorimetry + Stance-Gated Resistance Fusion)
        self.sget_vdead_sum = np.zeros(n, dtype=np.float64)
        self.sget_vdead_w = np.full(n, 1e-3, dtype=np.float64)
        self.sget_rho_num = np.full(n, 0.5, dtype=np.float64)
        self.sget_rho_den = np.full(n, 0.5, dtype=np.float64)
        self.sget_Q_in = np.zeros(n, dtype=np.float64)
        self.sget_Q_ca = np.zeros(n, dtype=np.float64)
        self.sget_int_dT = np.zeros(n, dtype=np.float64)
        self.sget_Tw_hat = np.full(n, self.T_amb, dtype=np.float64)
        self.sget_Rwc_hat = np.full(n, self.R_wc_nom, dtype=np.float64)

        self.step_count = 0
        self.fell = False
        self.start_x = 0.0
        self.n_derated_events = 0

    def _get_roll_pitch(self):
        qw, qx, qy, qz = [float(v) for v in self.data.qpos[3:7]]
        sinr = 2.0 * (qw * qx + qy * qz)
        cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll = math.atan2(sinr, cosr)
        sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
        pitch = math.asin(sinp)
        return roll, pitch

    def _build_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        t_case_norm = (self.T_c - self.T_amb) / 85.0
        i_norm = self.last_I_meas / 2.0
        v_norm = self.last_v_res / 2.0
        return np.concatenate([raw_obs, t_case_norm, i_norm, v_norm]).astype(np.float32)

    def _get_aux_dict(self) -> dict:
        # All aux vectors are 24D for strict architecture/capacity parity across Oracle/Steelman/Ablation/Ours!
        priv = np.concatenate([
            (self.T_w - self.T_amb) / 85.0,
            (self.R_wc - self.R_wc_nom) / 4.0,
            np.clip((self.T_crit - self.T_w) / 85.0, -1.0, 1.5),
        ]).astype(np.float32)

        nom = np.concatenate([
            (self.nom_Tw_hat - self.T_amb) / 85.0,
            np.zeros(self.act_dim, dtype=np.float64),  # assumes nominal R_wc
            np.clip((self.T_crit - self.nom_Tw_hat) / 85.0, -1.0, 1.5),
        ]).astype(np.float32)

        ung = np.concatenate([
            (self.ung_Tw_hat - self.T_amb) / 85.0,
            (self.ung_Rwc_hat - self.R_wc_nom) / 4.0,
            np.clip((self.T_crit - self.ung_Tw_hat) / 85.0, -1.0, 1.5),
        ]).astype(np.float32)

        sget = np.concatenate([
            (self.sget_Tw_hat - self.T_amb) / 85.0,
            (self.sget_Rwc_hat - self.R_wc_nom) / 4.0,
            np.clip((self.T_crit - self.sget_Tw_hat) / 85.0, -1.0, 1.5),
        ]).astype(np.float32)

        return {"oracle_mlp": priv, "steelman_nom": nom, "ablation_ungated": ung, "ours_ietsget": sget}

    def reset(self, spec: dict = None, env_seed: int = None):
        self._init_state_vars()
        s_arg = int(env_seed) if env_seed is not None else int(self.rng.integers(0, 10_000_000))
        raw_obs, _ = self.env.reset(seed=s_arg)
        self.start_x = float(self.data.qpos[0])

        if spec is None:
            self.v_dead_true = self.rng.uniform(0.06, 0.14, size=self.act_dim)
            u = self.rng.random()
            if u >= 0.20:
                n_fault = 2 if u < 0.60 else 3
                if n_fault == 2 and self.rng.random() < 0.55:
                    leg = int(self.rng.integers(0, 4))
                    f_idx = [2 * leg, 2 * leg + 1]
                else:
                    f_idx = self.rng.choice(self.act_dim, size=n_fault, replace=False).tolist()
                for j in f_idx:
                    self.R_wc[j] = self.R_wc_nom * float(self.rng.uniform(3.8, 6.2))
                    self.R_ca[j] = self.R_ca_nom * float(self.rng.uniform(1.6, 2.5))
                    self.C_w[j] = self.C_w_nom * float(self.rng.uniform(0.62, 0.80))
        else:
            if "v_dead" in spec:
                self.v_dead_true = np.asarray(spec["v_dead"], dtype=np.float64).copy()
            else:
                self.v_dead_true = np.full(self.act_dim, 0.10, dtype=np.float64)
            for j, mult in spec.get("r_wc_mults", {}).items():
                jj = int(j)
                self.R_wc[jj] = self.R_wc_nom * float(mult)
                self.R_ca[jj] = self.R_ca_nom * float(spec.get("r_ca_mult", 2.0))
                self.C_w[jj] = self.C_w_nom * float(spec.get("c_w_mult", 0.70))

        return self._build_obs(raw_obs), self._get_aux_dict()

    def step(self, action: np.ndarray):
        act_cmd = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        k_t = np.maximum(0.72, 1.0 - self.beta_mag * (self.T_w - self.T_amb))
        ceil = np.where(self.derated > 0.5, self.derated_ceiling, k_t)
        act_eff = np.clip(act_cmd, -ceil, ceil)

        raw_obs, rew, term, trunc, _ = self.env.step(act_eff.astype(np.float32))
        self.step_count += 1

        # 5-substep electro-thermal-magnetic ODE
        n_sub = 5
        dt_sub = self.dt_ctrl / n_sub
        qvel_j = self.data.qvel[6:6 + self.act_dim].copy()
        for _ in range(n_sub):
            k_t_s = np.maximum(0.72, 1.0 - self.beta_mag * (self.T_w - self.T_amb))
            rho_R = 1.0 + self.alpha_cu * (self.T_w - self.T_amb)
            I_cur = (np.abs(act_eff) / k_t_s) * (1.0 + 0.35 * (act_eff ** 2))
            P_loss = self.P_scale * (I_cur ** 2) * rho_R
            q_wc = (self.T_w - self.T_c) / self.R_wc
            q_ca = (self.T_c - self.T_amb) / self.R_ca
            self.T_w = np.clip(self.T_w + dt_sub * (P_loss - q_wc) / self.C_w, 15.0, 260.0)
            self.T_c = np.clip(self.T_c + dt_sub * (q_wc - q_ca) / self.C_c_nom, 15.0, 200.0)

        newly_derated = (self.T_w >= self.T_crit) & (self.derated < 0.5)
        if np.any(newly_derated):
            self.n_derated_events += int(np.sum(newly_derated))
            self.derated[newly_derated] = 1.0

        # Realistic telemetry WITH unknown per-motor VSI dead-time bias + back-EMF flux thermal drift!
        rho_now = 1.0 + self.alpha_cu * (self.T_w - self.T_amb)
        k_t_now = np.maximum(0.72, 1.0 - self.beta_mag * (self.T_w - self.T_amb))
        I_true = (np.abs(act_eff) / k_t_now) * (1.0 + 0.35 * (act_eff ** 2))
        I_m = np.clip(I_true + self.rng.normal(0.0, 0.03, size=self.act_dim), 0.01, 4.0)
        emf_drift = 0.0015 * (self.T_w - self.T_amb) * np.abs(qvel_j) * self.rng.choice([-1.0, 1.0], size=self.act_dim)
        v_res = I_true * rho_now + self.v_dead_true + emf_drift + self.rng.normal(0.0, 0.08 + 0.06 * np.abs(qvel_j))
        self.last_I_meas = I_m
        self.last_v_res = v_res

        # --- Observer A: Steelman Nominal 2-Node Luenberger ---
        for _ in range(n_sub):
            rh = 1.0 + self.alpha_cu * (self.nom_Tw_hat - self.T_amb)
            ph = self.P_scale * (I_m ** 2) * rh
            qwc_h = (self.nom_Tw_hat - self.nom_Tc_hat) / self.R_wc_nom
            qca_h = (self.nom_Tc_hat - self.T_amb) / self.R_ca_nom
            e_tc = self.T_c - self.nom_Tc_hat
            self.nom_Tw_hat += dt_sub * ((ph - qwc_h) / self.C_w_nom + 0.35 * e_tc)
            self.nom_Tc_hat += dt_sub * ((qwc_h - qca_h) / self.C_c_nom + 0.80 * e_tc)
        self.nom_Tw_hat = np.clip(self.nom_Tw_hat, 15.0, 220.0)
        self.nom_Tc_hat = np.clip(self.nom_Tc_hat, 15.0, 180.0)

        # --- Observer B: Ablation (Ungated Raw Voltage Ratio + no cold-start dead-time cal) ---
        self.ung_rho = 0.90 * self.ung_rho + 0.10 * np.clip(v_res / np.maximum(I_m, 0.15), 0.85, 2.2)
        self.ung_Tw_hat = np.clip(self.T_amb + (self.ung_rho - 1.0) / self.alpha_cu, 15.0, 260.0)
        self.ung_Q_ca += self.dt_ctrl * (self.T_c - self.T_amb) / self.R_ca_nom
        ung_Q_esc = self.C_c_nom * (self.T_c - self.T_amb) + self.ung_Q_ca
        self.ung_int_dT += self.dt_ctrl * np.maximum(self.ung_Tw_hat - self.T_c, 0.0)
        self.ung_Rwc_hat = np.clip((self.ung_int_dT + 2.0 * self.R_wc_nom) / (np.maximum(ung_Q_esc, 0.0) + 2.0), 0.5, 10.0)

        # --- Observer C: Ours IET-SGET (First-Law Integral Calorimetry + Stance-Gated Elec Fusion) ---
        w_gate = (1.0 / (1.0 + np.exp(-(I_m - 0.50) / 0.10))) * np.exp(-0.55 * np.abs(qvel_j))
        if self.step_count <= 15:
            # Cold-start ambient dead-time calibration (rho_R ~ 1.0 near t=0)
            self.sget_vdead_sum += w_gate * (v_res - I_m)
            self.sget_vdead_w += w_gate
        v_dead_hat = np.clip(self.sget_vdead_sum / self.sget_vdead_w, 0.0, 0.25)

        lam = 0.92
        self.sget_rho_num = lam * self.sget_rho_num + w_gate * I_m * (v_res - v_dead_hat)
        self.sget_rho_den = lam * self.sget_rho_den + w_gate * (I_m ** 2)
        rho_elec = np.clip(self.sget_rho_num / np.maximum(self.sget_rho_den, 1e-4), 0.95, 2.2)
        Tw_elec = self.T_amb + (rho_elec - 1.0) / self.alpha_cu

        P_in_hat = self.P_scale * (I_m ** 2) * rho_elec
        self.sget_Q_in += self.dt_ctrl * P_in_hat
        self.sget_Q_ca += self.dt_ctrl * (self.T_c - self.T_amb) / self.R_ca_nom
        Q_escaped = self.C_c_nom * (self.T_c - self.T_amb) + self.sget_Q_ca
        Q_trapped = np.maximum(self.sget_Q_in - Q_escaped, 0.0)
        Tw_cal = self.T_amb + Q_trapped / self.C_w_nom

        self.sget_Tw_hat = np.clip(0.55 * Tw_cal + 0.45 * Tw_elec, 15.0, 260.0)
        self.sget_int_dT += self.dt_ctrl * np.maximum(self.sget_Tw_hat - self.T_c, 0.0)
        self.sget_Rwc_hat = np.clip((self.sget_int_dT + 2.0 * self.R_wc_nom) / (np.maximum(Q_escaped, 0.0) + 2.0), 0.5, 10.0)

        roll, pitch = self._get_roll_pitch()
        tilt = max(abs(roll), abs(pitch))
        z = float(self.data.qpos[2])
        dx = float(self.data.qpos[0]) - self.start_x
        knee_viol = z < 0.38

        fell_now = bool(term) or (tilt > self.max_tilt)
        if fell_now:
            self.fell = True

        # Anti-suicide reward balance: falling early (-15.0) is strictly worse than thermal derating (-3.0)
        derate_pen = 3.0 * float(np.sum(newly_derated))
        fall_pen = 15.0 if fell_now else 0.0
        shaped_rew = float(rew) + 0.5 - derate_pen - fall_pen - (0.8 if knee_viol else 0.0) - 0.25 * max(0.0, tilt - 0.35)

        done = fell_now or bool(trunc) or (self.step_count >= self.max_steps)
        success = (
            (not self.fell)
            and (self.step_count >= self.max_steps)
            and (dx >= self.x_goal)
            and (self.n_derated_events == 0)
        )
        info = {
            "success": success,
            "dx": dx,
            "fell": self.fell,
            "n_derated": self.n_derated_events,
            "max_Tw": float(np.max(self.T_w)),
            "max_Tc": float(np.max(self.T_c)),
        }
        return self._build_obs(raw_obs), self._get_aux_dict(), shaped_rew, done, info

    def close(self):
        self.env.close()


# ==============================================================================
# 2. Clean FP32 RunningNorm + MLP / GRU PPO (Identical Hyperparameters)
# ==============================================================================
class RunningNorm:
    def __init__(self, dim: int):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        bm = x.mean(axis=0)
        bv = x.var(axis=0)
        bc = x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        new_m = self.mean + delta * bc / tot
        M2 = self.var * self.count + bv * bc + (delta ** 2) * self.count * bc / tot
        self.mean = new_m
        self.var = M2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / (np.sqrt(self.var) + 1e-6), -10.0, 10.0).astype(np.float32)


def ortho_init(layer, std=math.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class MLPActorCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.actor = nn.Sequential(
            ortho_init(nn.Linear(in_dim, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.critic = nn.Sequential(
            ortho_init(nn.Linear(in_dim, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.4))

    def get_action_and_value(self, x, action=None):
        mu = self.actor(x)
        std = torch.clamp(self.log_std, -2.5, 0.5).exp().expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x).squeeze(-1), mu


class GRUActorCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 192):
        super().__init__()
        self.hidden = hidden
        self.enc = nn.Sequential(ortho_init(nn.Linear(in_dim, hidden)), nn.Tanh())
        self.gru = nn.GRU(hidden, hidden, batch_first=False)
        for name, p in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.constant_(p, 0.0)
        self.actor_head = nn.Sequential(
            ortho_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.critic_head = nn.Sequential(
            ortho_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.4))

    def step_single(self, x, h):
        e = self.enc(x).unsqueeze(0)
        out, h_new = self.gru(e, h)
        z = out.squeeze(0)
        mu = self.actor_head(z)
        std = torch.clamp(self.log_std, -2.5, 0.5).exp().expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        a = dist.sample()
        return a, dist.log_prob(a).sum(-1), self.critic_head(z).squeeze(-1), mu, h_new

    def eval_sequences(self, x_seq, done_seq, h0, act_seq):
        T, N, _ = x_seq.shape
        e_seq = self.enc(x_seq)
        h = h0
        zs = []
        for t in range(T):
            if t > 0:
                h = h * (1.0 - done_seq[t - 1]).view(1, N, 1)
            out, h = self.gru(e_seq[t:t + 1], h)
            zs.append(out.squeeze(0))
        z_seq = torch.stack(zs, dim=0)
        mu = self.actor_head(z_seq)
        std = torch.clamp(self.log_std, -2.5, 0.5).exp().expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        return dist.log_prob(act_seq).sum(-1), dist.entropy().sum(-1), self.critic_head(z_seq).squeeze(-1)


def make_feat(o, aux: dict, arm_mode: str):
    if arm_mode in aux:
        return np.concatenate([o, aux[arm_mode]])
    return o


def train_ppo_arm(arm_mode: str, total_steps: int, seed: int, device: torch.device,
                  lr: float = 3e-4, n_envs: int = 16, rollout_len: int = 128):
    set_seed(seed)
    envs = [IETSGETThermalAntEnv(seed=seed + 100 * i) for i in range(n_envs)]
    obs_dim = envs[0].obs_dim_base
    act_dim = envs[0].act_dim
    use_gru = (arm_mode == "gru_history")
    extra_dim = 0 if use_gru else 24
    in_dim = obs_dim + extra_dim

    norm = RunningNorm(in_dim)
    model = (GRUActorCritic(in_dim, act_dim) if use_gru else MLPActorCritic(in_dim, act_dim)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    obs_cur = np.zeros((n_envs, in_dim), dtype=np.float32)
    for i, e in enumerate(envs):
        o, aux = e.reset()
        obs_cur[i] = make_feat(o, aux, arm_mode)
    norm.update(obs_cur)

    h_cur = torch.zeros((1, n_envs, model.hidden), device=device) if use_gru else None
    n_updates = max(1, total_steps // (n_envs * rollout_len))

    for upd in range(1, n_updates + 1):
        frac = 1.0 - (upd - 1) / max(n_updates, 1)
        for pg in opt.param_groups:
            pg["lr"] = max(lr * frac, 1e-5)

        obs_buf = np.zeros((rollout_len, n_envs, in_dim), dtype=np.float32)
        act_buf = np.zeros((rollout_len, n_envs, act_dim), dtype=np.float32)
        logp_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        rew_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        done_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        val_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        h_init = h_cur.detach().clone() if use_gru else None

        for t in range(rollout_len):
            on = norm.normalize(obs_cur)
            obs_buf[t] = on
            xt = torch.as_tensor(on, device=device)
            with torch.no_grad():
                if use_gru:
                    a_t, lp_t, v_t, _, h_cur = model.step_single(xt, h_cur)
                else:
                    a_t, lp_t, _, v_t, _ = model.get_action_and_value(xt)
            a_np = a_t.cpu().numpy()
            act_buf[t] = a_np
            logp_buf[t] = lp_t.cpu().numpy()
            val_buf[t] = v_t.cpu().numpy()

            next_obs = np.zeros((n_envs, in_dim), dtype=np.float32)
            for i, e in enumerate(envs):
                o, aux, r, d, _ = e.step(a_np[i])
                rew_buf[t, i] = r
                done_buf[t, i] = float(d)
                if d:
                    o, aux = e.reset()
                    if use_gru:
                        h_cur[:, i, :] = 0.0
                next_obs[i] = make_feat(o, aux, arm_mode)
            norm.update(next_obs)
            obs_cur = next_obs

        with torch.no_grad():
            xt_last = torch.as_tensor(norm.normalize(obs_cur), device=device)
            if use_gru:
                _, _, next_v, _, _ = model.step_single(xt_last, h_cur)
            else:
                _, _, _, next_v, _ = model.get_action_and_value(xt_last)
            next_v_np = next_v.cpu().numpy()

        adv_buf = np.zeros_like(rew_buf)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(rollout_len)):
            nv = next_v_np if t == rollout_len - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + 0.99 * nv * nonterm - val_buf[t]
            last_gae = delta + 0.99 * 0.95 * nonterm * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_buf

        obs_t = torch.as_tensor(obs_buf, device=device)
        act_t = torch.as_tensor(act_buf, device=device)
        old_lp_t = torch.as_tensor(logp_buf, device=device)
        adv_t = torch.as_tensor(adv_buf, device=device)
        ret_t = torch.as_tensor(ret_buf, device=device)
        done_t = torch.as_tensor(done_buf, device=device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        if use_gru:
            for _ep in range(5):
                perm_e = torch.randperm(n_envs, device=device)
                early_stop = False
                for st in range(0, n_envs, 4):
                    ei = perm_e[st:st + 4]
                    lp, ent, v = model.eval_sequences(obs_t[:, ei], done_t[:, ei], h_init[:, ei], act_t[:, ei])
                    logratio = lp - old_lp_t[:, ei]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        if _ep > 0 and ((ratio - 1.0) - logratio).mean().item() > 0.03:
                            early_stop = True
                            break
                    a_mb = adv_t[:, ei]
                    pg_loss = torch.max(-a_mb * ratio, -a_mb * torch.clamp(ratio, 0.8, 1.2)).mean()
                    v_loss = 0.5 * ((v - ret_t[:, ei]) ** 2).mean()
                    loss = pg_loss + 0.5 * v_loss - 0.005 * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                if early_stop:
                    break
        else:
            B = rollout_len * n_envs
            obs_f = obs_t.reshape(B, in_dim)
            act_f = act_t.reshape(B, act_dim)
            old_lp_f = old_lp_t.reshape(B)
            adv_f = adv_t.reshape(B)
            ret_f = ret_t.reshape(B)
            for _ep in range(6):
                perm = torch.randperm(B, device=device)
                early_stop = False
                for st in range(0, B, 256):
                    mb = perm[st:st + 256]
                    _, lp, ent, v, _ = model.get_action_and_value(obs_f[mb], act_f[mb])
                    logratio = lp - old_lp_f[mb]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        if _ep > 0 and ((ratio - 1.0) - logratio).mean().item() > 0.03:
                            early_stop = True
                            break
                    pg_loss = torch.max(-adv_f[mb] * ratio, -adv_f[mb] * torch.clamp(ratio, 0.8, 1.2)).mean()
                    v_loss = 0.5 * ((v - ret_f[mb]) ** 2).mean()
                    loss = pg_loss + 0.5 * v_loss - 0.005 * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                if early_stop:
                    break

    for e in envs:
        e.close()
    return model, norm


@torch.no_grad()
def eval_arm(arm_mode: str, model, norm: RunningNorm, specs: list, device: torch.device):
    env = IETSGETThermalAntEnv(seed=9999)
    use_gru = (arm_mode == "gru_history")
    succs, dxs, fells, derated_any, max_tws, max_tcs = [], [], [], [], [], []
    for sp in specs:
        o, aux = env.reset(spec=sp, env_seed=sp["env_seed"])
        h = torch.zeros((1, 1, model.hidden), device=device) if use_gru else None
        info = {}
        for _ in range(env.max_steps):
            x = make_feat(o, aux, arm_mode)
            xn = torch.as_tensor(norm.normalize(x), device=device).unsqueeze(0)
            if use_gru:
                _, _, _, mu, h = model.step_single(xn, h)
            else:
                _, _, _, _, mu = model.get_action_and_value(xn)
            o, aux, _, d, info = env.step(mu.squeeze(0).cpu().numpy())
            if d:
                break
        succs.append(int(info["success"]))
        dxs.append(float(info["dx"]))
        fells.append(int(info["fell"]))
        derated_any.append(int(info["n_derated"] > 0))
        max_tws.append(float(info["max_Tw"]))
        max_tcs.append(float(info["max_Tc"]))
    env.close()
    return {
        "sr": float(np.mean(succs)),
        "sr_pct": round(100.0 * float(np.mean(succs)), 2),
        "mean_dx": round(float(np.mean(dxs)), 2),
        "fall_pct": round(100.0 * float(np.mean(fells)), 2),
        "derate_pct": round(100.0 * float(np.mean(derated_any)), 2),
        "mean_max_Tw": round(float(np.mean(max_tws)), 1),
        "mean_max_Tc": round(float(np.mean(max_tcs)), 1),
    }


def make_eval_specs(n_eval: int, seed: int, regime: str):
    rng = np.random.default_rng(seed)
    specs = []
    for i in range(n_eval):
        v_dead = rng.uniform(0.06, 0.14, size=8).tolist()
        if regime == "g27_clean_nominal":
            specs.append({"env_seed": seed + i * 31, "r_wc_mults": {}, "v_dead": v_dead})
        elif regime == "thermal_id_2joint":
            leg = int(i % 4)
            f_idx = [2 * leg, 2 * leg + 1] if (i % 2 == 0) else rng.choice(8, size=2, replace=False).tolist()
            mults = {int(j): float(rng.uniform(4.2, 6.0)) for j in f_idx}
            specs.append({"env_seed": seed + i * 31, "r_wc_mults": mults, "r_ca_mult": 2.0, "c_w_mult": 0.70, "v_dead": v_dead})
        else:  # thermal_ood_3joint_severe
            f_idx = rng.choice(8, size=3, replace=False).tolist()
            mults = {int(j): float(rng.uniform(5.0, 7.5)) for j in f_idx}
            specs.append({"env_seed": seed + i * 31, "r_wc_mults": mults, "r_ca_mult": 2.4, "c_w_mult": 0.65, "v_dead": v_dead})
    assert len(set(s["env_seed"] for s in specs)) == n_eval
    return specs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=750_000)
    parser.add_argument("--fast3", action="store_true", help="Run 3 core MLP arms only (Oracle, Ours_IET_SGET, Steelman_NominalThermalObs)")
    parser.add_argument("--out", type=str, default="stage0b_ietsget_probe.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    probe_seed = 777
    total_steps = 8192 if args.smoke else args.steps
    n_eval = 4 if args.smoke else 48

    e_chk = IETSGETThermalAntEnv(seed=probe_seed)
    o0, a0 = e_chk.reset(spec={"env_seed": 42, "r_wc_mults": {}}, env_seed=42)
    o1, a1 = e_chk.reset(spec={"env_seed": 42, "r_wc_mults": {0: 6.0, 1: 6.0, 4: 6.5}}, env_seed=42)
    t0_chk = th.assert_zero_t0_leakage({"clean_obs": o0, "severe_obs": o1}, atol=1e-6)
    t0_sget = th.assert_zero_t0_leakage({
        "clean_sget": np.concatenate([o0, a0["ours_ietsget"]]),
        "severe_sget": np.concatenate([o1, a1["ours_ietsget"]]),
    }, atol=1e-6)
    assert t0_sget["zero_t0_leakage_verified"]
    parity_chk = th.assert_arm_parity({
        "Steelman_NominalThermalObs_MLP": {"action_dim": e_chk.act_dim, "obs_dim": e_chk.obs_dim_base + 24, "max_steps": e_chk.max_steps, "action_limit": 1.0, "control_hz": e_chk.control_hz},
        "Ablation_Ungated_Elec_MLP": {"action_dim": e_chk.act_dim, "obs_dim": e_chk.obs_dim_base + 24, "max_steps": e_chk.max_steps, "action_limit": 1.0, "control_hz": e_chk.control_hz},
        "Ours_IET_SGET_MLP": {"action_dim": e_chk.act_dim, "obs_dim": e_chk.obs_dim_base + 24, "max_steps": e_chk.max_steps, "action_limit": 1.0, "control_hz": e_chk.control_hz},
    })
    e_chk.close()
    print(f"[PRE-CHECK OK] zero_t0_leakage={t0_chk['zero_t0_leakage_verified']} | arm_parity={parity_chk['arm_parity_verified']}", flush=True)

    eval_sets = {
        rg: make_eval_specs(n_eval, probe_seed + 6000 + idx * 1000, rg)
        for idx, rg in enumerate(["g27_clean_nominal", "thermal_id_2joint", "thermal_ood_3joint_severe"])
    }

    arms = [
        ("Oracle_Privileged_PPO", "oracle_mlp"),
        ("Ours_IET_SGET_MLP", "ours_ietsget"),
        ("Steelman_NominalThermalObs_MLP", "steelman_nom"),
    ]
    if not args.fast3:
        arms.extend([
            ("Ablation_Ungated_Elec_MLP", "ablation_ungated"),
            ("History_GRU_PPO", "gru_history"),
        ])
    res = {}
    for aname, amode in arms:
        ta = time.time()
        pol, norm = train_ppo_arm(amode, total_steps=total_steps, seed=probe_seed, device=device)
        res[aname] = {}
        parts = []
        for rg in ["g27_clean_nominal", "thermal_id_2joint", "thermal_ood_3joint_severe"]:
            r = eval_arm(amode, pol, norm, eval_sets[rg], device)
            res[aname][rg] = r
            parts.append(f"{rg[:11]}={r['sr_pct']:5.1f}%(dx={r['mean_dx']:.1f},der={r['derate_pct']:.0f}%,fall={r['fall_pct']:.0f}%,Tw={r['mean_max_Tw']:.0f}C)")
        print(f"  {aname:30s} | {' | '.join(parts)} | {time.time()-ta:.1f}s", flush=True)

    gates = {}
    for rg in ["thermal_id_2joint", "thermal_ood_3joint_severe"]:
        base_dict = {
            k: res[k][rg]["sr"]
            for k in ["History_GRU_PPO", "Steelman_NominalThermalObs_MLP", "Ablation_Ungated_Elec_MLP"]
            if k in res
        }
        g = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=res["Oracle_Privileged_PPO"][rg]["sr"],
            baseline_srs=base_dict,
            probe_seeds=[probe_seed],
            tier1_holdout_seeds=[101, 201, 301],
            min_solvable_sr=0.60,
            min_headroom_sr=0.15,
        )
        ours_sr = res["Ours_IET_SGET_MLP"][rg]["sr"]
        best_base = g["best_baseline_sr"]
        g["ours_sr"] = round(ours_sr, 4)
        g["ours_net_gain_vs_best_base"] = round(ours_sr - best_base, 4)
        if "Ablation_Ungated_Elec_MLP" in res:
            g["ours_gain_vs_ablation"] = round(ours_sr - res["Ablation_Ungated_Elec_MLP"][rg]["sr"], 4)
        else:
            g["ours_gain_vs_ablation"] = None
        gates[rg] = g
        print(
            f"  [GATE {rg:25s}] oracle={g['oracle_or_nominal_sr']:.3f} | ours={ours_sr:.3f} | "
            f"best_base={best_base:.3f}({g['best_baseline_name']}) | "
            f"ours_net={g['ours_net_gain_vs_best_base']:+.3f} | vs_ablation={g['ours_gain_vs_ablation']}",
            flush=True,
        )

    out = {
        "experiment": "NV5-06 Stage-0a+0b IET-SGET Closed-Loop Probe (Ant-v5, VSI Dead-Time + EMF Drift)",
        "protocol": {"probe_seed": probe_seed, "total_steps": total_steps, "n_eval": n_eval, "x_goal": 8.5, "dtype": "torch.float32", "allow_tf32": False, "smoke": args.smoke},
        "arms": res,
        "gates": gates,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(p, out)
    print(f"\n[SAVED] {p} | elapsed={out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
