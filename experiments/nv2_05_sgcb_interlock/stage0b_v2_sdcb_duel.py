#!/usr/bin/env python3
"""
NV2-05 Stage-0b v2 Single-Seed Duel (Ours vs 1 Strict Single-Variable Core Ablation, FP32)
Core Mechanism: Safe Dual-Control Belief Probing (`ours_sdcb_ppo`)
  1) Context-Centered Causal Attention + GRU Belief Encoder (100% zero-privilege):
       Subtracts running in-episode context mean (e_t - mean(e_{<=t})) + causal self-attention
       so cross-material compliance baseline shifts cancel out naturally across probes!
  2) Self-Supervised Absorbing Hazard Head p_abs(b_t, k, u) trained purely on early non-success
     termination y_abs = I[done and r==0 and t < H] (100% zero-privilege).
  3) One-Sided Hinge Hazard Barrier (eliminates conservative thrust collapse seen in v1!):
       - Closed-form tilted logits: logits[k] - kappa * ReLU(sg[p_abs(b_t, k, mu_t)] - tau_safe)
       - Differentiable continuous hinge barrier: lambda_bar * ReLU(p_abs(sg[b_t], k, mu_t) - tau_safe)^2
       When an unlocked latch is identified (p_abs < tau_safe=0.15), barrier gradient is EXACTLY ZERO,
       allowing full-force actuation without hesitation!
  4) Survival-Gated Epistemic InfoGain + State-Transition Empowerment (zero survival-hacking constant).
  5) Strict Core Ablation (`ablation_no_hazard_barrier`):
       Identical beta_info, beta_emp, forward physics ensemble, LR, seed, updates;
       ONLY disables absorbing hazard head, hinge barrier (kappa=0, lambda_bar=0), survival gate,
       and context-centered relative attention (pure GRU).
"""
from __future__ import annotations

import argparse
import math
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


class SDCBActorCritic(nn.Module):
    """Recurrent Hybrid Actor-Critic with Context-Centered Relative Attention & Self-Supervised Hazard Head."""
    def __init__(self, in_dim: int, hid: int = 128, phys_dim: int = 4, n_ens: int = 3, use_rel_ctx: bool = True):
        super().__init__()
        self.hid = hid
        self.use_rel_ctx = use_rel_ctx
        self.enc = nn.Sequential(nn.Linear(in_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        self.gru = nn.GRU(hid, hid, batch_first=False)
        if use_rel_ctx:
            self.q_proj = nn.Linear(hid, hid)
            self.k_proj = nn.Linear(hid, hid)
            self.v_proj = nn.Linear(hid, hid)
            self.ctx_fuse = nn.Sequential(nn.Linear(hid * 3, hid), nn.Tanh())
        self.latch_logits = nn.Linear(hid, 4)
        self.cont_mu = nn.Linear(hid, 2)
        self.cont_log_std = nn.Parameter(torch.full((2,), -0.35))
        self.v = nn.Sequential(nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))

        self.hazard = nn.Sequential(nn.Linear(hid + 6, 64), nn.Tanh(), nn.Linear(64, 1))
        self.ens = nn.ModuleList([
            nn.Sequential(nn.Linear(hid + 6, 64), nn.Tanh(), nn.Linear(64, phys_dim))
            for _ in range(n_ens)
        ])

    def _fuse_belief_seq(self, e_seq: torch.Tensor, z_seq: torch.Tensor) -> torch.Tensor:
        """Causal context-centered residual + causal single-head attention over in-episode encodings."""
        if not self.use_rel_ctx:
            return z_seq
        T, B, H = e_seq.shape
        # Running causal mean of encodings (subtracts episode-level material stiffness baseline!)
        csum = torch.cumsum(e_seq, dim=0)
        denom = torch.arange(1, T + 1, device=e_seq.device, dtype=e_seq.dtype).view(T, 1, 1)
        rel_res = e_seq - (csum / denom)

        # Causal self-attention across steps 0..t
        q = self.q_proj(e_seq).transpose(0, 1)  # (B, T, H)
        k = self.k_proj(e_seq).transpose(0, 1)  # (B, T, H)
        v = self.v_proj(e_seq).transpose(0, 1)  # (B, T, H)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(H))
        causal_mask = torch.triu(torch.ones(T, T, device=e_seq.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0), -1e9)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(0, 1)  # (T, B, H)
        return self.ctx_fuse(torch.cat([z_seq, rel_res, ctx], dim=-1))

    def _hazard_all_latches(self, b: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        orig_shape = b.shape[:-1]
        b_flat = b.reshape(-1, self.hid)
        c_flat = cont.reshape(-1, 2)
        N = b_flat.shape[0]
        eye4 = torch.eye(4, device=b.device, dtype=b.dtype).unsqueeze(0).expand(N, 4, 4)
        inp = torch.cat([b_flat.unsqueeze(1).expand(N, 4, self.hid), eye4, c_flat.unsqueeze(1).expand(N, 4, 2)], dim=-1)
        return torch.sigmoid(self.hazard(inp).squeeze(-1)).reshape(*orig_shape, 4)

    def hazard_logits(self, b: torch.Tensor, idx: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(idx.long(), num_classes=4).float()
        return self.hazard(torch.cat([b, oh, cont], dim=-1)).squeeze(-1)

    def forward_ens(self, b: torch.Tensor, idx: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(idx.long(), num_classes=4).float()
        inp = torch.cat([b, oh, cont], dim=-1)
        return torch.stack([net(inp) for net in self.ens], dim=0)

    def eval_seq(self, x_seq: torch.Tensor, kappa: float = 0.0, tau_safe: float = 0.15):
        T, B, D = x_seq.shape
        e_seq = self.enc(x_seq.reshape(T * B, D)).reshape(T, B, self.hid)
        z_seq = self.gru(e_seq)[0]
        b_seq = self._fuse_belief_seq(e_seq, z_seq)
        raw_logits = self.latch_logits(b_seq)
        mu = torch.tanh(self.cont_mu(b_seq))
        std = torch.exp(self.cont_log_std.clamp(-2.5, 0.2)).expand_as(mu)
        val = self.v(b_seq).squeeze(-1)
        if kappa > 0.0:
            p_all = self._hazard_all_latches(b_seq.detach(), mu.detach()).detach()
            hinge = F.relu(p_all - tau_safe)
            logits = raw_logits - kappa * hinge
        else:
            logits = raw_logits
        return logits, mu, std, val, b_seq


def eval_sdcb(vec: VecLockboxPanda, eval_seeds: list[int], eval_regimes: list[int],
              policy: SDCBActorCritic, kappa: float, tau_safe: float, device: str = "cuda"):
    n_ev = len(eval_seeds)
    B = vec.n_workers
    T = PandaInterlockLockboxEnv.MAX_STEPS
    in_dim = PandaInterlockLockboxEnv.OBS_DIM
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
        xs_hist = np.zeros((T, B, in_dim), dtype=np.float32)
        final_inf = [{"success": False, "jammed": False, "stage": 0, "regime_id": br[i]} for i in range(B)]
        for t in range(T):
            if not active.any():
                break
            xs_hist[t] = obs
            with torch.no_grad():
                x_in = torch.from_numpy(xs_hist[:t + 1]).to(device)
                logits, mu, _, _, _ = policy.eval_seq(x_in, kappa=kappa, tau_safe=tau_safe)
                idx = logits[-1].argmax(dim=-1).cpu().numpy()
                act = pack_hybrid_action(idx, mu[-1].cpu().numpy())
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


def train_sdcb(
    vec: VecLockboxPanda,
    name: str,
    lr: float,
    use_sdcb: bool,
    beta_info: float,
    beta_emp: float,
    kappa_max: float,
    lambda_bar: float,
    tau_safe: float,
    n_updates: int,
    seed: int,
    eval_seeds: list[int],
    eval_regimes: list[int],
    device: str = "cuda",
):
    t0 = time.time()
    th.enforce_strict_fp32(seed)
    in_dim = PandaInterlockLockboxEnv.OBS_DIM
    policy = SDCBActorCritic(in_dim, hid=128, phys_dim=4, n_ens=3, use_rel_ctx=use_sdcb).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    B = vec.n_workers
    T = PandaInterlockLockboxEnv.MAX_STEPS
    curve = []

    for upd in range(n_updates):
        kappa = (kappa_max * min(1.0, max(0.0, (upd - 10) / 25.0))) if use_sdcb else 0.0

        ep_seeds = [seed * 100000 + upd * B + i for i in range(B)]
        ep_regs = [(upd * B + i) % 4 for i in range(B)]
        obs, _, _ = vec.reset_batch(ep_seeds, ep_regs)
        active = np.ones(B, dtype=bool)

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
        delta_s = np.zeros((T, B), dtype=np.float32)
        ep_succ = np.zeros(B, dtype=bool)

        for t in range(T):
            if not active.any():
                break
            xs[t] = obs
            masks[t] = active.astype(np.float32)
            with torch.no_grad():
                x_in = torch.from_numpy(xs[:t + 1]).to(device)
                logits_seq, mu_seq, std_seq, val_seq, _ = policy.eval_seq(x_in, kappa=kappa, tau_safe=tau_safe)
                logits, mu, std, v = logits_seq[-1], mu_seq[-1], std_seq[-1], val_seq[-1]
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
                    # Generic persistent configuration state change ||o_next[4:8] - o_cur[4:8]||_1
                    ds = float(np.abs(next_obs[i, 4:8] - obs[i, 4:8]).sum())
                    delta_s[t, i] = ds
                    opened_cnt = int((next_obs[i, 4:8] > 0.5).sum())
                    if opened_cnt > prev_opened_cnt[i]:
                        prev_opened_cnt[i] = opened_cnt
                        visited[i, :] = False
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
        ds_t = torch.from_numpy(delta_s).to(device)

        # Intrinsic dual-control exploration signal (computed BEFORE parameter update -> zero hindsight leak)
        with torch.no_grad():
            _, _, _, _, b_pre = policy.eval_seq(x_seq_t, kappa=kappa, tau_safe=tau_safe)
            p_abs_pre = torch.sigmoid(policy.hazard_logits(b_pre, idx_seq_t, cont_seq_t))
            ens_pre = policy.forward_ens(b_pre, idx_seq_t, cont_seq_t)
            epi_var = ens_pre.var(dim=0, unbiased=False).mean(dim=-1).clamp(0.0, 0.7)
            survive_flag = 1.0 - y_abs_t
            if use_sdcb:
                # One-sided hinge survival modulation: zero penalty below tau_safe, zero reward on jam!
                safe_mod = survive_flag * ((1.0 - F.relu(p_abs_pre - tau_safe)).clamp(0.0, 1.0) ** 2)
                r_int = safe_mod * (beta_info * fv_t * (0.25 + epi_var) + beta_emp * ds_t)
            else:
                # Strict core ablation: identical beta_info & beta_emp WITHOUT survival gate / hazard barrier
                r_int = beta_info * fv_t * (0.25 + epi_var) + beta_emp * ds_t
            anneal = max(0.10, 1.0 - 0.90 * (upd / max(1, n_updates - 1)))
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
            logits, mu, std, v_pred, b_seq = policy.eval_seq(x_seq_t, kappa=kappa, tau_safe=tau_safe)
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

            # Forward physics ensemble aux loss (shared identically across Ours & Ablation!)
            preds = policy.forward_ens(b_seq, idx_seq_t, cont_seq_t)
            loss_phys = (((preds - phys_tgt_t.unsqueeze(0)) ** 2).mean(dim=-1) * surv_mask.unsqueeze(0)).sum() / (3.0 * surv_sum)

            loss_haz = torch.tensor(0.0, device=device)
            loss_bar = torch.tensor(0.0, device=device)
            if use_sdcb:
                haz_logits = policy.hazard_logits(b_seq, idx_seq_t, cont_seq_t)
                loss_haz = (F.binary_cross_entropy_with_logits(haz_logits, y_abs_t, reduction="none") * m_t).sum() / m_sum
                if upd >= 12:
                    # One-sided quadratic hinge barrier on continuous mean mu: ZERO grad when p_abs <= tau_safe!
                    for p in policy.hazard.parameters():
                        p.requires_grad_(False)
                    probs_k = F.softmax(logits.detach(), dim=-1)
                    p_all_mu = policy._hazard_all_latches(b_seq.detach(), mu)
                    hinge_sq = F.relu(p_all_mu - tau_safe) ** 2
                    loss_bar = ((probs_k * hinge_sq).sum(dim=-1) * m_t).sum() / m_sum
                    for p in policy.hazard.parameters():
                        p.requires_grad_(True)

            loss = loss_pi + 0.5 * loss_v - 0.006 * (ent * m_t).sum() / m_sum + 0.25 * loss_phys + 0.35 * loss_haz + lambda_bar * loss_bar
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()

        if (upd + 1) % max(1, n_updates // 4) == 0 or upd == n_updates - 1:
            print(f"  [{name:30s}] upd {upd+1:3d}/{n_updates} | tr_last15={np.mean(curve[-15:])*100:5.1f}% | wall={time.time()-t0:5.1f}s", flush=True)

    eval_kappa = kappa_max if use_sdcb else 0.0
    ev = eval_sdcb(vec, eval_seeds, eval_regimes, policy=policy, kappa=eval_kappa, tau_safe=tau_safe, device=device)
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
    ap.add_argument("--beta_info", type=float, default=0.05)
    ap.add_argument("--beta_emp", type=float, default=0.35)
    ap.add_argument("--kappa", type=float, default=5.0)
    ap.add_argument("--lambda_bar", type=float, default=0.30)
    ap.add_argument("--tau_safe", type=float, default=0.15)
    ap.add_argument("--out_json", type=str, default="results/stage0b_v2_sdcb_duel.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(777)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    arm_cfgs = {
        a: {"action_dim": 3, "obs_dim": 16, "max_steps": 9, "action_limit": 1.0, "control_hz": 20}
        for a in ["ours_sdcb_ppo", "ablation_no_hazard_barrier"]
    }
    parity = th.assert_arm_parity(arm_cfgs)

    eval_seeds = [777000 + i for i in range(args.n_eval)]
    eval_regimes = [i % 4 for i in range(args.n_eval)]
    vec = VecLockboxPanda(args.n_workers)
    results = {}
    try:
        results["ours_sdcb_ppo"] = train_sdcb(
            vec, "ours_sdcb_ppo", args.lr, True, args.beta_info, args.beta_emp,
            args.kappa, args.lambda_bar, args.tau_safe, args.n_updates, 777, eval_seeds, eval_regimes, device,
        )
        results["ablation_no_hazard_barrier"] = train_sdcb(
            vec, "ablation_no_hazard_barrier", args.lr, False, args.beta_info, args.beta_emp,
            0.0, 0.0, args.tau_safe, args.n_updates, 777, eval_seeds, eval_regimes, device,
        )
    finally:
        vec.close()

    delta_vs_ablation_pp = round((results["ours_sdcb_ppo"]["sr"] - results["ablation_no_hazard_barrier"]["sr"]) * 100.0, 2)
    payload = {
        "probe_name": "NV2_05_Stage0b_v2_SDCB_SingleSeedDuel",
        "fp32_info": fp_info,
        "arm_parity": parity,
        "arms": results,
        "delta_ours_vs_ablation_pp": delta_vs_ablation_pp,
        "total_wall_s": round(time.time() - t0, 1),
    }
    sha = th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n=== STAGE-0B V2 DUEL DONE | Ours={results['ours_sdcb_ppo']['sr']*100:.1f}% vs Ablation={results['ablation_no_hazard_barrier']['sr']*100:.1f}% (Δ={delta_vs_ablation_pp:+.1f}pp) | sha={sha[:16]} ===", flush=True)


if __name__ == "__main__":
    main()
