#!/usr/bin/env python3
"""
NV2-05 Stage-0b Single-Seed Duel (Ours vs 1 Core Ablation, Strict Zero-Privilege, FP32)
Core Mechanism: Survival-Gated Contrastive Belief Probing with Closed-Form Hazard Tilting (SGCB-PPO)
  1) Shared GRU belief representation trained jointly with zero-privilege auxiliary heads:
       - Absorbing Hazard Head p_abs(z_t, a_t) trained purely on natural early non-success termination
         y_abs = I[done and r==0 and t < H] (100% zero-privilege).
       - K=3 Forward Physics Ensemble f_k(z_t, a_t) -> [max_fx, max_dx, log_K, unlocked] on surviving steps
         (forces GRU hidden state z_t to preserve cross-latch relative compliance memory!).
  2) Closed-Form Absorbing-Hazard Exponential Tilting (exact unbiased PPO log_prob):
       logits_tilted[k] = logits[k] - kappa * sg[p_abs(z_t, onehot(k), mu_t)]
     plus differentiable continuous hazard barrier loss on mu_t.
  3) Episodic Non-Repeatable Survival-Gated Info Gain (zero survival-hacking constant):
       r_info = beta * I[survive] * I[first_visit_in_stage] * (1 - sg[p_abs])^2 * clip(epi_var + 0.3, 0, 1)
  4) Core Ablation (`ablation_no_survival_barrier`, Xie et al. ICML 2024 style):
       Identical architecture, GRU physics prediction aux loss, beta, LR, seed; ONLY removes
       absorbing hazard head, closed-form tilting (kappa=0), barrier loss (lambda=0), and survival gate.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import tier1_harness as th
from stage0a_3d_panda_interlock_probe import (
    PandaInterlockLockboxEnv,
    REGIME_NAMES,
    VecLockboxPanda,
    pack_hybrid_action,
)


class SGCBActorCritic(nn.Module):
    """Recurrent Hybrid Actor-Critic with integrated zero-privilege hazard & forward physics heads."""
    def __init__(self, in_dim: int, hid: int = 128, phys_dim: int = 4, n_ens: int = 3):
        super().__init__()
        self.hid = hid
        self.use_gru = True
        self.enc = nn.Sequential(nn.Linear(in_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        self.gru = nn.GRU(hid, hid, batch_first=False)
        self.latch_logits = nn.Linear(hid, 4)
        self.cont_mu = nn.Linear(hid, 2)
        self.cont_log_std = nn.Parameter(torch.full((2,), -0.35))
        self.v = nn.Sequential(nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))

        # Zero-privilege self-supervised heads (act_enc_dim = 4 one-hot + 2 cont = 6)
        self.hazard = nn.Sequential(nn.Linear(hid + 6, 64), nn.Tanh(), nn.Linear(64, 1))
        self.ens = nn.ModuleList([
            nn.Sequential(nn.Linear(hid + 6, 64), nn.Tanh(), nn.Linear(64, phys_dim))
            for _ in range(n_ens)
        ])

    def _hazard_all_latches(self, z: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        """Evaluate p_abs(z, k, cont) for all 4 latches simultaneously. Shape: (..., 4)."""
        orig_shape = z.shape[:-1]
        z_flat = z.reshape(-1, self.hid)
        c_flat = cont.reshape(-1, 2)
        N = z_flat.shape[0]
        eye4 = torch.eye(4, device=z.device, dtype=z.dtype).unsqueeze(0).expand(N, 4, 4)
        z_exp = z_flat.unsqueeze(1).expand(N, 4, self.hid)
        c_exp = c_flat.unsqueeze(1).expand(N, 4, 2)
        inp = torch.cat([z_exp, eye4, c_exp], dim=-1)  # (N, 4, hid+6)
        p = torch.sigmoid(self.hazard(inp).squeeze(-1))  # (N, 4)
        return p.reshape(*orig_shape, 4)

    def hazard_logits(self, z: torch.Tensor, idx: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(idx.long(), num_classes=4).float()
        return self.hazard(torch.cat([z, oh, cont], dim=-1)).squeeze(-1)

    def forward_ens(self, z: torch.Tensor, idx: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(idx.long(), num_classes=4).float()
        inp = torch.cat([z, oh, cont], dim=-1)
        return torch.stack([net(inp) for net in self.ens], dim=0)

    def step_single(self, x: torch.Tensor, h: torch.Tensor, kappa: float = 0.0):
        e = self.enc(x)
        out, h_new = self.gru(e.unsqueeze(0), h)
        z = out.squeeze(0)
        raw_logits = self.latch_logits(z)
        mu = torch.tanh(self.cont_mu(z))
        std = torch.exp(self.cont_log_std.clamp(-2.5, 0.2)).expand_as(mu)
        val = self.v(z).squeeze(-1)
        if kappa > 0.0:
            with torch.no_grad():
                p_all = self._hazard_all_latches(z, mu)
            logits = raw_logits - kappa * p_all
        else:
            logits = raw_logits
        return logits, mu, std, val, z, h_new

    def eval_seq(self, x_seq: torch.Tensor, kappa: float = 0.0):
        T, B, D = x_seq.shape
        e = self.enc(x_seq.reshape(T * B, D)).reshape(T, B, self.hid)
        z = self.gru(e)[0]
        raw_logits = self.latch_logits(z)
        mu = torch.tanh(self.cont_mu(z))
        std = torch.exp(self.cont_log_std.clamp(-2.5, 0.2)).expand_as(mu)
        val = self.v(z).squeeze(-1)
        if kappa > 0.0:
            p_all_det = self._hazard_all_latches(z.detach(), mu.detach()).detach()
            logits = raw_logits - kappa * p_all_det
        else:
            logits = raw_logits
        return logits, mu, std, val, z


def eval_sgcb(vec: VecLockboxPanda, eval_seeds: list[int], eval_regimes: list[int],
              policy: SGCBActorCritic, kappa: float, device: str = "cuda"):
    n_ev = len(eval_seeds)
    B = vec.n_workers
    records = []
    for start in range(0, n_ev, B):
        bs = eval_seeds[start:start + B]
        br = eval_regimes[start:start + B]
        pad = B - len(bs)
        if pad > 0:
            bs = bs + [eval_seeds[-1]] * pad
            br = br + [eval_regimes[-1]] * pad
        obs, _, _ = vec.reset_batch(bs, br)
        active = np.ones(B, dtype=bool)
        if pad > 0:
            active[B - pad:] = False
        h = torch.zeros(1, B, policy.hid, device=device)
        final_inf = [{"success": False, "jammed": False, "stage": 0, "regime_id": br[i]} for i in range(B)]
        for _ in range(PandaInterlockLockboxEnv.MAX_STEPS):
            if not active.any():
                break
            with torch.no_grad():
                logits, mu, _, _, _, h = policy.step_single(torch.from_numpy(obs).to(device), h, kappa=kappa)
                idx = logits.argmax(dim=-1).cpu().numpy()
                act = pack_hybrid_action(idx, mu.cpu().numpy())
            obs, _, _, done, infos = vec.step_batch(act, active)
            for i in range(B):
                if active[i] and done[i]:
                    final_inf[i] = infos[i]
                    active[i] = False
        for i in range(B - pad):
            records.append(final_inf[i])
    sr = float(np.mean([r["success"] for r in records]))
    jr = float(np.mean([r["jammed"] for r in records]))
    s1 = float(np.mean([r["stage"] >= 1 for r in records]))
    per_reg = {rname: round(float(np.mean([r["success"] for r in records if r["regime_id"] == rid])), 4) for rid, rname in enumerate(REGIME_NAMES)}
    return {"sr": round(sr, 4), "jam_rate": round(jr, 4), "stage1_rate": round(s1, 4), "per_regime_sr": per_reg}


def train_sgcb(
    vec: VecLockboxPanda,
    name: str,
    lr: float,
    use_survival_barrier: bool,
    info_beta: float,
    kappa_max: float,
    lambda_bar: float,
    n_updates: int,
    seed: int,
    eval_seeds: list[int],
    eval_regimes: list[int],
    device: str = "cuda",
):
    t0 = time.time()
    th.enforce_strict_fp32(seed)
    in_dim = PandaInterlockLockboxEnv.OBS_DIM
    policy = SGCBActorCritic(in_dim, hid=128, phys_dim=4, n_ens=3).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    B = vec.n_workers
    T = PandaInterlockLockboxEnv.MAX_STEPS
    curve = []

    for upd in range(n_updates):
        # Ramp tilting kappa smoothly after hazard head warms up for 15 updates
        kappa = (kappa_max * min(1.0, max(0.0, (upd - 12) / 30.0))) if use_survival_barrier else 0.0

        ep_seeds = [seed * 100000 + upd * B + i for i in range(B)]
        ep_regs = [(upd * B + i) % 4 for i in range(B)]
        obs, _, _ = vec.reset_batch(ep_seeds, ep_regs)
        active = np.ones(B, dtype=bool)
        h = torch.zeros(1, B, policy.hid, device=device)

        # Pure zero-privilege episodic stage-visit tracker (derived strictly from obs[4:8] & chosen latch)
        visited = np.zeros((B, 4), dtype=bool)
        prev_opened_cnt = np.zeros(B, dtype=np.int32)

        xs = np.zeros((T, B, in_dim), dtype=np.float32)
        next_phys = np.zeros((T, B, 4), dtype=np.float32)
        idxs = np.zeros((T, B), dtype=np.int64)
        conts = np.zeros((T, B, 2), dtype=np.float32)
        lps = np.zeros((T, B), dtype=np.float32)
        vals = np.zeros((T, B), dtype=np.float32)
        rews = np.zeros((T, B), dtype=np.float32)
        dones = np.ones((T, B), dtype=np.float32)
        masks = np.zeros((T, B), dtype=np.float32)
        y_abs = np.zeros((T, B), dtype=np.float32)
        first_visit = np.zeros((T, B), dtype=np.float32)
        ep_succ = np.zeros(B, dtype=bool)

        for t in range(T):
            if not active.any():
                break
            xs[t] = obs
            masks[t] = active.astype(np.float32)
            with torch.no_grad():
                logits, mu, std, v, _, h = policy.step_single(torch.from_numpy(obs).to(device), h, kappa=kappa)
                cat_d = torch.distributions.Categorical(logits=logits)
                norm_d = torch.distributions.Normal(mu, std)
                idx_t = cat_d.sample()
                cont_t = norm_d.sample().clamp(-1.0, 1.0)
                lp_t = cat_d.log_prob(idx_t) + norm_d.log_prob(cont_t).sum(dim=-1)  # G20 STRICT joint .sum()
            idx_np = idx_t.cpu().numpy()
            cont_np = cont_t.cpu().numpy()
            idxs[t] = idx_np
            conts[t] = cont_np
            lps[t] = lp_t.cpu().numpy()
            vals[t] = v.cpu().numpy()

            a_np = pack_hybrid_action(idx_np, cont_np)
            next_obs, _, r, d, infos = vec.step_batch(a_np, active)
            next_phys[t] = next_obs[:, 12:16]
            rews[t] = r
            dones[t] = d.astype(np.float32)
            for i in range(B):
                if active[i]:
                    k_i = int(idx_np[i])
                    if not visited[i, k_i]:
                        first_visit[t, i] = 1.0
                        visited[i, k_i] = True
                    opened_cnt = int((next_obs[i, 4:8] > 0.5).sum())
                    if opened_cnt > prev_opened_cnt[i]:
                        prev_opened_cnt[i] = opened_cnt
                        visited[i, :] = False  # new interlock stage -> reset episodic visit table
                    if d[i] and (r[i] < 0.5) and (t < T - 1):
                        y_abs[t, i] = 1.0
                    if d[i]:
                        ep_succ[i] = infos[i]["success"]
                        active[i] = False
            obs = next_obs

        curve.append(float(ep_succ.mean()))

        x_seq_t = torch.from_numpy(xs).to(device)
        idx_seq_t = torch.from_numpy(idxs).to(device)
        cont_seq_t = torch.from_numpy(conts).to(device)
        old_lp_t = torch.from_numpy(lps).to(device)
        m_t = torch.from_numpy(masks).to(device)
        m_sum = m_t.sum().clamp(min=1.0)
        y_abs_t = torch.from_numpy(y_abs).to(device)
        phys_tgt_t = torch.from_numpy(next_phys).to(device)
        fv_t = torch.from_numpy(first_visit).to(device)

        # Compute intrinsic exploration reward BEFORE parameter update (zero hindsight leak)
        with torch.no_grad():
            _, _, _, _, z_pre = policy.eval_seq(x_seq_t, kappa=kappa)
            p_abs_pre = torch.sigmoid(policy.hazard_logits(z_pre, idx_seq_t, cont_seq_t))
            ens_pre = policy.forward_ens(z_pre, idx_seq_t, cont_seq_t)
            epi_var = ens_pre.var(dim=0, unbiased=False).mean(dim=-1).clamp(0.0, 0.7)
            survive_flag = 1.0 - y_abs_t
            if use_survival_barrier:
                # Non-repeatable survival-gated info gain (zero survival-hacking!)
                gate = survive_flag * fv_t * ((1.0 - p_abs_pre) ** 2)
                r_int = info_beta * gate * (0.30 + epi_var)
            else:
                # Ablation (Xie et al. ICML 2024 style): unconstrained epistemic info gain
                r_int = info_beta * (0.30 + epi_var)
            anneal = max(0.05, 1.0 - 0.95 * (upd / max(1, n_updates - 1)))
            r_int_np = (anneal * r_int * m_t).cpu().numpy()

        total_rews = rews + r_int_np
        advs = np.zeros((T, B), dtype=np.float32)
        rets = np.zeros((T, B), dtype=np.float32)
        gae = np.zeros(B, dtype=np.float32)
        next_v = np.zeros(B, dtype=np.float32)
        for t in reversed(range(T)):
            nt = 1.0 - dones[t]
            delta = total_rews[t] + 0.99 * next_v * nt - vals[t]
            gae = (delta + 0.99 * 0.95 * nt * gae) * masks[t]
            advs[t] = gae
            rets[t] = gae + vals[t]
            next_v = vals[t]

        adv_t = torch.from_numpy(advs).to(device)
        adv_mean = (adv_t * m_t).sum() / m_sum
        adv_std = torch.sqrt(((adv_t - adv_mean) ** 2 * m_t).sum() / m_sum + 1e-8)
        adv_t = (adv_t - adv_mean) / (adv_std + 1e-8)
        ret_t = torch.from_numpy(rets).to(device)

        surv_mask = m_t * (1.0 - y_abs_t)
        surv_sum = surv_mask.sum().clamp(min=1.0)

        for _ in range(4):
            logits, mu, std, v_pred, z_seq = policy.eval_seq(x_seq_t, kappa=kappa)
            cat_d = torch.distributions.Categorical(logits=logits)
            norm_d = torch.distributions.Normal(mu, std)
            new_lp = cat_d.log_prob(idx_seq_t) + norm_d.log_prob(cont_seq_t).sum(dim=-1)
            ent = cat_d.entropy() + norm_d.entropy().sum(dim=-1)
            approx_kl = ((old_lp_t - new_lp) * m_t).sum() / m_sum
            if approx_kl.item() > 0.04:
                break
            ratio = torch.exp((new_lp - old_lp_t).clamp(-5.0, 5.0))
            loss_pi = -(torch.min(ratio * adv_t, torch.clamp(ratio, 0.8, 1.2) * adv_t) * m_t).sum() / m_sum
            loss_v = 0.5 * (((v_pred - ret_t) ** 2) * m_t).sum() / m_sum

            # Joint GRU representation aux loss: forward physics prediction (shared across Ours & Ablation!)
            preds = policy.forward_ens(z_seq, idx_seq_t, cont_seq_t)
            loss_phys = (((preds - phys_tgt_t.unsqueeze(0)) ** 2).mean(dim=-1) * surv_mask.unsqueeze(0)).sum() / (3.0 * surv_sum)

            loss_haz = torch.tensor(0.0, device=device)
            loss_bar = torch.tensor(0.0, device=device)
            if use_survival_barrier:
                haz_logits = policy.hazard_logits(z_seq, idx_seq_t, cont_seq_t)
                loss_haz = (F.binary_cross_entropy_with_logits(haz_logits, y_abs_t, reduction="none") * m_t).sum() / m_sum
                if upd >= 15:
                    # Differentiable absorbing-hazard barrier on continuous action mean mu (frozen hazard params)
                    for p in policy.hazard.parameters():
                        p.requires_grad_(False)
                    probs_k = F.softmax(logits.detach(), dim=-1)  # (T, B, 4)
                    p_all_mu = policy._hazard_all_latches(z_seq.detach(), mu)  # grad flows to mu only!
                    exp_haz = (probs_k * p_all_mu).sum(dim=-1)
                    loss_bar = (exp_haz * m_t).sum() / m_sum
                    for p in policy.hazard.parameters():
                        p.requires_grad_(True)

            loss = loss_pi + 0.5 * loss_v - 0.005 * (ent * m_t).sum() / m_sum + 0.25 * loss_phys + 0.35 * loss_haz + lambda_bar * loss_bar
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()

        if (upd + 1) % max(1, n_updates // 4) == 0 or upd == n_updates - 1:
            print(f"  [{name:30s}] upd {upd+1:3d}/{n_updates} | tr_last15={np.mean(curve[-15:])*100:5.1f}% | wall={time.time()-t0:5.1f}s", flush=True)

    eval_kappa = kappa_max if use_survival_barrier else 0.0
    ev = eval_sgcb(vec, eval_seeds, eval_regimes, policy=policy, kappa=eval_kappa, device=device)
    ev["train_last15_sr"] = round(float(np.mean(curve[-15:])), 4)
    ev["wall_s"] = round(time.time() - t0, 1)
    print(f"==> [{name:30s}] EVAL SR={ev['sr']*100:5.1f}% | jam={ev['jam_rate']*100:4.1f}% | s1={ev['stage1_rate']*100:4.1f}% | reg={ev['per_regime_sr']}", flush=True)
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_updates", type=int, default=200)
    ap.add_argument("--n_workers", type=int, default=24)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--beta", type=float, default=0.06)
    ap.add_argument("--kappa", type=float, default=4.0)
    ap.add_argument("--lambda_bar", type=float, default=0.12)
    ap.add_argument("--out_json", type=str, default="results/stage0b_nv2_05_sgcb_duel.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(777)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    arm_cfgs = {
        a: {"action_dim": 3, "obs_dim": 16, "max_steps": 9, "action_limit": 1.0, "control_hz": 20}
        for a in ["ours_sgcb_ppo", "ablation_no_survival_barrier"]
    }
    parity = th.assert_arm_parity(arm_cfgs)

    eval_seeds = [777000 + i for i in range(args.n_eval)]
    eval_regimes = [i % 4 for i in range(args.n_eval)]
    vec = VecLockboxPanda(args.n_workers)
    results = {}
    try:
        results["ours_sgcb_ppo"] = train_sgcb(
            vec, "ours_sgcb_ppo", args.lr, True, args.beta, args.kappa, args.lambda_bar,
            args.n_updates, 777, eval_seeds, eval_regimes, device,
        )
        results["ablation_no_survival_barrier"] = train_sgcb(
            vec, "ablation_no_survival_barrier", args.lr, False, args.beta, 0.0, 0.0,
            args.n_updates, 777, eval_seeds, eval_regimes, device,
        )
    finally:
        vec.close()

    delta_vs_ablation_pp = round((results["ours_sgcb_ppo"]["sr"] - results["ablation_no_survival_barrier"]["sr"]) * 100.0, 2)
    payload = {
        "probe_name": "NV2_05_Stage0b_SGCB_SingleSeedDuel",
        "fp32_info": fp_info,
        "arm_parity": parity,
        "arms": results,
        "delta_ours_vs_ablation_pp": delta_vs_ablation_pp,
        "total_wall_s": round(time.time() - t0, 1),
    }
    sha = th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n=== STAGE-0B DUEL DONE | Ours={results['ours_sgcb_ppo']['sr']*100:.1f}% vs Ablation={results['ablation_no_survival_barrier']['sr']*100:.1f}% (Δ={delta_vs_ablation_pp:+.1f}pp) | sha={sha[:16]} ===", flush=True)


if __name__ == "__main__":
    main()
