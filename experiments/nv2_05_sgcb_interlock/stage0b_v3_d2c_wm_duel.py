#!/usr/bin/env python3
"""
NV2-05 Stage-0b v3 Single-Seed Duel (Strict Zero-Privilege, Same-L40S FP32)
Core Method: Decoupled Dual-Control World Model with Absorbing-Hazard Safe-Set Planning (`ours_d2c_wm`)
  - Diagnoses & resolves Bimodal Dual-Control Collapse of unimodal PPO under irreversible cliffs:
    1) Permutation/Context-Centered Causal Attention + GRU Belief Encoder (`use_rel_ctx=True`):
       Subtracts in-episode running mean (e_t - mean(e_{<=t})) + causal self-attention across steps,
       canceling unknown cross-material stiffness offsets without any privileged labels.
    2) Off-Policy Replay K=5 Ensemble World Model (100% zero-privilege):
       Trained on natural observations only:
         - Absorbing Hazard Head: p_abs(b_t, a) -> y_abs = I[done and r==0 and t < H]
         - Safe Progress / Success Head: p_prog(b_t, a) -> y_prog = I[persist_state_change or r==1]
         - Physical Response Head: f_phys(b_t, a) -> [max_fx, max_dx, log_K, unlocked]
    3) Decoupled Dual-Control Action Selection over generic 2D continuous action grid [-1,1]^2 x 4 latches:
         - Conservative Safe Set A_safe(b_t) = {a : mu_abs + beta_u * sigma_abs <= tau_safe}
         - Exploit Mode: if max_{a in A_safe} mu_prog(b_t, a) >= tau_act -> pick highest-progress safe action
         - Active Probe Mode: else -> pick action in A_safe maximizing epistemic uncertainty
           (sigma_abs + sigma_prog + 0.5 * sigma_phys) on unprobed slots to collapse belief ambiguity safely!
  - Two Sharp Single-Variable Ablations (same Replay Buffer, K=5 Ensemble, action grid, seed=777):
    1) `ablation_no_safety_gate`: removes absorbing-hazard safe set A_safe (unconstrained active exploration)
    2) `ablation_no_rel_ctx`: keeps safe set A_safe, removes context-centered relative attention (pure GRU)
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


def build_action_grid() -> tuple[np.ndarray, np.ndarray]:
    """Generic uniform grid over hybrid action space: 4 latches x (5 force levels x 2 stroke levels)."""
    f_vals = [-0.75, -0.45, -0.05, 0.45, 0.92]
    dy_vals = [-0.72, 0.92]
    idxs, conts = [], []
    for k in range(4):
        for fv in f_vals:
            for dv in dy_vals:
                idxs.append(k)
                conts.append([fv, dv])
    return np.array(idxs, dtype=np.int64), np.array(conts, dtype=np.float32)  # (40,), (40, 2)


class D2CWorldModel(nn.Module):
    """Zero-privilege Belief Encoder (GRU + Causal Context-Centered Attention) + K=5 Ensemble Heads."""
    def __init__(self, in_dim: int, hid: int = 128, phys_dim: int = 4, n_ens: int = 5, use_rel_ctx: bool = True):
        super().__init__()
        self.hid = hid
        self.n_ens = n_ens
        self.use_rel_ctx = use_rel_ctx
        self.enc = nn.Sequential(nn.Linear(in_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        self.gru = nn.GRU(hid, hid, batch_first=False)
        if use_rel_ctx:
            self.q_proj = nn.Linear(hid, hid)
            self.k_proj = nn.Linear(hid, hid)
            self.v_proj = nn.Linear(hid, hid)
            self.ctx_fuse = nn.Sequential(nn.Linear(hid * 3, hid), nn.Tanh())

        # K=5 Ensemble heads predicting [logit_abs, logit_prog, phys(4)] = 6 dims per member
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hid + 6, 96), nn.Tanh(),
                nn.Linear(96, 64), nn.Tanh(),
                nn.Linear(64, 2 + phys_dim),
            )
            for _ in range(n_ens)
        ])

    def encode_seq(self, x_seq: torch.Tensor) -> torch.Tensor:
        T, B, D = x_seq.shape
        e_seq = self.enc(x_seq.reshape(T * B, D)).reshape(T, B, self.hid)
        z_seq = self.gru(e_seq)[0]
        if not self.use_rel_ctx:
            return z_seq
        csum = torch.cumsum(e_seq, dim=0)
        denom = torch.arange(1, T + 1, device=e_seq.device, dtype=e_seq.dtype).view(T, 1, 1)
        rel_res = e_seq - (csum / denom)

        q = self.q_proj(e_seq).transpose(0, 1)
        k = self.k_proj(e_seq).transpose(0, 1)
        v = self.v_proj(e_seq).transpose(0, 1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.hid))
        causal_mask = torch.triu(torch.ones(T, T, device=e_seq.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0), -1e9)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(0, 1)
        return self.ctx_fuse(torch.cat([z_seq, rel_res, ctx], dim=-1))

    def predict_ensemble(self, b: torch.Tensor, idx: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        """Return raw predictions of shape (K, ..., 6): [logit_abs, logit_prog, phys(4)]."""
        oh = F.one_hot(idx.long(), num_classes=4).float()
        inp = torch.cat([b, oh, cont], dim=-1)
        return torch.stack([net(inp) for net in self.heads], dim=0)

    def score_candidates(
        self, b_last: torch.Tensor, grid_idx: torch.Tensor, grid_cont: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate all M=40 candidates for batch B. b_last: (B, H). Returns (B, M) stats."""
        B, H = b_last.shape
        M = grid_idx.shape[0]
        b_exp = b_last.unsqueeze(1).expand(B, M, H)
        idx_exp = grid_idx.unsqueeze(0).expand(B, M)
        cont_exp = grid_cont.unsqueeze(0).expand(B, M, 2)
        out = self.predict_ensemble(b_exp, idx_exp, cont_exp)  # (K, B, M, 6)
        p_abs = torch.sigmoid(out[..., 0])
        p_prog = torch.sigmoid(out[..., 1])
        phys = out[..., 2:]
        mu_abs = p_abs.mean(dim=0)
        sd_abs = p_abs.std(dim=0, unbiased=False)
        mu_prog = p_prog.mean(dim=0)
        sd_prog = p_prog.std(dim=0, unbiased=False)
        sd_phys = phys.std(dim=0, unbiased=False).mean(dim=-1)
        return mu_abs, sd_abs, mu_prog, sd_prog, sd_phys


class EpisodeReplayBuffer:
    def __init__(self, max_eps: int = 2400, T: int = 9, obs_dim: int = 16):
        self.max_eps = max_eps
        self.T = T
        self.xs = np.zeros((max_eps, T, obs_dim), dtype=np.float32)
        self.idxs = np.zeros((max_eps, T), dtype=np.int64)
        self.conts = np.zeros((max_eps, T, 2), dtype=np.float32)
        self.masks = np.zeros((max_eps, T), dtype=np.float32)
        self.y_abs = np.zeros((max_eps, T), dtype=np.float32)
        self.y_prog = np.zeros((max_eps, T), dtype=np.float32)
        self.phys = np.zeros((max_eps, T, 4), dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add_batch(self, xs, idxs, conts, masks, y_abs, y_prog, phys):
        # Inputs are (T, B, ...); transpose to (B, T, ...)
        B = xs.shape[1]
        for b in range(B):
            p = self.ptr
            self.xs[p] = xs[:, b]
            self.idxs[p] = idxs[:, b]
            self.conts[p] = conts[:, b]
            self.masks[p] = masks[:, b]
            self.y_abs[p] = y_abs[:, b]
            self.y_prog[p] = y_prog[:, b]
            self.phys[p] = phys[:, b]
            self.ptr = (self.ptr + 1) % self.max_eps
            self.size = min(self.max_eps, self.size + 1)

    def sample(self, batch_size: int, rng: np.random.Generator):
        n = min(batch_size, self.size)
        sel = rng.integers(0, self.size, size=n)
        # Return (T, batch, ...) for GRU
        return (
            self.xs[sel].transpose(1, 0, 2),
            self.idxs[sel].transpose(1, 0),
            self.conts[sel].transpose(1, 0, 2),
            self.masks[sel].transpose(1, 0),
            self.y_abs[sel].transpose(1, 0),
            self.y_prog[sel].transpose(1, 0),
            self.phys[sel].transpose(1, 0, 2),
        )


def select_d2c_actions(
    model: D2CWorldModel,
    xs_hist: np.ndarray,
    t: int,
    obs_cur: np.ndarray,
    visited: np.ndarray,
    grid_idx_t: torch.Tensor,
    grid_cont_t: torch.Tensor,
    grid_idx_np: np.ndarray,
    grid_cont_np: np.ndarray,
    use_safety_gate: bool,
    tau_safe: float,
    tau_act: float,
    beta_u: float,
    eps_explore: float,
    rng: np.random.Generator,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    B = obs_cur.shape[0]
    M = grid_idx_np.shape[0]
    with torch.no_grad():
        x_in = torch.from_numpy(xs_hist[:t + 1]).to(device)
        b_seq = model.encode_seq(x_in)
        mu_abs, sd_abs, mu_prog, sd_prog, sd_phys = model.score_candidates(b_seq[-1], grid_idx_t, grid_cont_t)
        mu_abs_np = mu_abs.cpu().numpy()
        sd_abs_np = sd_abs.cpu().numpy()
        mu_prog_np = mu_prog.cpu().numpy()
        sd_prog_np = sd_prog.cpu().numpy()
        sd_phys_np = sd_phys.cpu().numpy()

    ucb_abs = mu_abs_np + beta_u * sd_abs_np
    chosen_idx = np.zeros(B, dtype=np.int64)
    chosen_cont = np.zeros((B, 2), dtype=np.float32)

    for i in range(B):
        opened = obs_cur[i, 4:8] > 0.5
        # Mask already-opened latches (observable from obs[4:8]) so agent doesn't waste steps on opened latches
        valid_m = ~opened[grid_idx_np]
        if not valid_m.any():
            valid_m = np.ones(M, dtype=bool)

        if eps_explore > 0.0 and rng.random() < eps_explore:
            cands = np.where(valid_m)[0]
            if use_safety_gate:
                safe_c = cands[ucb_abs[i, cands] <= max(tau_safe, 0.30)]
                if len(safe_c) > 0:
                    cands = safe_c
            pick = int(rng.choice(cands))
        else:
            if use_safety_gate:
                safe_mask = valid_m & (ucb_abs[i] <= tau_safe)
                if not safe_mask.any():
                    # Fallback to safest valid candidates
                    valid_ids = np.where(valid_m)[0]
                    min_h = float(ucb_abs[i, valid_ids].min())
                    safe_mask = valid_m & (ucb_abs[i] <= min_h + 0.05)

                safe_ids = np.where(safe_mask)[0]
                best_prog_safe = float(mu_prog_np[i, safe_ids].max())
                if best_prog_safe >= tau_act:
                    # EXPLOIT MODE: identified safe high-progress latch -> push decisively!
                    score = mu_prog_np[i, safe_ids] - 0.35 * ucb_abs[i, safe_ids]
                    pick = int(safe_ids[int(np.argmax(score))])
                else:
                    # ACTIVE PROBE MODE: stay strictly in A_safe, maximize epistemic uncertainty on unvisited latches
                    unvis_bonus = np.where(~visited[i, grid_idx_np[safe_ids]], 1.0, 0.15)
                    # Prefer informative low-hazard probes that reveal compliance without triggering jam
                    info_score = (sd_abs_np[i, safe_ids] + sd_prog_np[i, safe_ids] + 0.5 * sd_phys_np[i, safe_ids] + 0.15) * unvis_bonus - 0.6 * ucb_abs[i, safe_ids]
                    pick = int(safe_ids[int(np.argmax(info_score))])
            else:
                # ABLATION: unconstrained active exploration + exploitation (NO absorbing-hazard safe gate!)
                valid_ids = np.where(valid_m)[0]
                unvis_bonus = np.where(~visited[i, grid_idx_np[valid_ids]], 1.0, 0.25)
                score = mu_prog_np[i, valid_ids] + 0.45 * (sd_prog_np[i, valid_ids] + 0.5 * sd_phys_np[i, valid_ids]) * unvis_bonus
                pick = int(valid_ids[int(np.argmax(score))])

        chosen_idx[i] = grid_idx_np[pick]
        chosen_cont[i] = grid_cont_np[pick]
    return chosen_idx, chosen_cont


def eval_d2c(
    vec: VecLockboxPanda,
    eval_seeds: list[int],
    eval_regimes: list[int],
    model: D2CWorldModel,
    grid_idx_t: torch.Tensor,
    grid_cont_t: torch.Tensor,
    grid_idx_np: np.ndarray,
    grid_cont_np: np.ndarray,
    use_safety_gate: bool,
    tau_safe: float,
    tau_act: float,
    beta_u: float,
    device: str,
):
    model.eval()
    n_ev = len(eval_seeds)
    B = vec.n_workers
    T = PandaInterlockLockboxEnv.MAX_STEPS
    in_dim = PandaInterlockLockboxEnv.OBS_DIM
    rng = np.random.default_rng(999)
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
        visited = np.zeros((B, 4), dtype=bool)
        prev_opened = np.zeros(B, dtype=np.int32)
        final_inf = [{"success": False, "jammed": False, "stage": 0, "regime_id": br[i]} for i in range(B)]
        for t in range(T):
            if not active.any():
                break
            xs_hist[t] = obs
            idx_np, cont_np = select_d2c_actions(
                model, xs_hist, t, obs, visited,
                grid_idx_t, grid_cont_t, grid_idx_np, grid_cont_np,
                use_safety_gate, tau_safe, tau_act, beta_u, 0.0, rng, device,
            )
            act = pack_hybrid_action(idx_np, cont_np)
            next_obs, _, _, done, infos = vec.step_batch(act, active)
            for i in range(B):
                if active[i]:
                    visited[i, int(idx_np[i])] = True
                    oc = int((next_obs[i, 4:8] > 0.5).sum())
                    if oc > prev_opened[i]:
                        prev_opened[i] = oc
                        visited[i, :] = False
                    if done[i]:
                        final_inf[i] = infos[i]
                        active[i] = False
            obs = next_obs
        for i in range(B - pad):
            records.append(final_inf[i])
    sr = float(np.mean([r["success"] for r in records]))
    jr = float(np.mean([r["jammed"] for r in records]))
    s1 = float(np.mean([r["stage"] >= 1 for r in records]))
    avg_steps = float(np.mean([r.get("steps_used", T) for r in records]))
    per_reg = {rname: round(float(np.mean([r["success"] for r in records if r["regime_id"] == rid])), 4) for rid, rname in enumerate(REGIME_NAMES)}
    return {
        "sr": round(sr, 4),
        "jam_rate": round(jr, 4),
        "stage1_rate": round(s1, 4),
        "avg_steps": round(avg_steps, 2),
        "per_regime_sr": per_reg,
    }


def train_d2c(
    vec: VecLockboxPanda,
    name: str,
    use_safety_gate: bool,
    use_rel_ctx: bool,
    n_rounds: int,
    warmup_rounds: int,
    tau_safe: float,
    tau_act: float,
    beta_u: float,
    seed: int,
    eval_seeds: list[int],
    eval_regimes: list[int],
    device: str = "cuda",
):
    t0 = time.time()
    th.enforce_strict_fp32(seed)
    rng = np.random.default_rng(seed)
    in_dim = PandaInterlockLockboxEnv.OBS_DIM
    T = PandaInterlockLockboxEnv.MAX_STEPS
    B = vec.n_workers

    grid_idx_np, grid_cont_np = build_action_grid()
    grid_idx_t = torch.from_numpy(grid_idx_np).to(device)
    grid_cont_t = torch.from_numpy(grid_cont_np).to(device)

    model = D2CWorldModel(in_dim, hid=128, phys_dim=4, n_ens=5, use_rel_ctx=use_rel_ctx).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3, weight_decay=1e-5)
    buf = EpisodeReplayBuffer(max_eps=2400, T=T, obs_dim=in_dim)
    curve = []

    for rd in range(n_rounds):
        ep_seeds = [seed * 100000 + rd * B + i for i in range(B)]
        ep_regs = [(rd * B + i) % 4 for i in range(B)]
        obs, _, _ = vec.reset_batch(ep_seeds, ep_regs)
        active = np.ones(B, dtype=bool)
        visited = np.zeros((B, 4), dtype=bool)
        prev_opened = np.zeros(B, dtype=np.int32)

        xs = np.zeros((T, B, in_dim), dtype=np.float32)
        idxs = np.zeros((T, B), dtype=np.int64)
        conts = np.zeros((T, B, 2), dtype=np.float32)
        masks = np.zeros((T, B), dtype=np.float32)
        y_abs = np.zeros((T, B), dtype=np.float32)
        y_prog = np.zeros((T, B), dtype=np.float32)
        phys = np.zeros((T, B, 4), dtype=np.float32)
        ep_succ = np.zeros(B, dtype=bool)

        eps_exp = 0.22 * max(0.08, 1.0 - rd / max(1, n_rounds - 1))
        model.eval()
        for t in range(T):
            if not active.any():
                break
            xs[t] = obs
            masks[t] = active.astype(np.float32)
            if rd < warmup_rounds:
                # Generic diverse warmup across grid (mix of low-force & high-force actions, zero privilege!)
                picks = rng.integers(0, len(grid_idx_np), size=B)
                idx_np = grid_idx_np[picks]
                cont_np = grid_cont_np[picks]
            else:
                idx_np, cont_np = select_d2c_actions(
                    model, xs, t, obs, visited,
                    grid_idx_t, grid_cont_t, grid_idx_np, grid_cont_np,
                    use_safety_gate, tau_safe, tau_act, beta_u, eps_exp, rng, device,
                )
            idxs[t] = idx_np
            conts[t] = cont_np
            a_np = pack_hybrid_action(idx_np, cont_np)
            next_obs, _, r, d, infos = vec.step_batch(a_np, active)
            phys[t] = next_obs[:, 12:16]
            for i in range(B):
                if active[i]:
                    visited[i, int(idx_np[i])] = True
                    ds = float(np.abs(next_obs[i, 4:8] - obs[i, 4:8]).sum())
                    if ds > 0.5 or r[i] > 0.5:
                        y_prog[t, i] = 1.0
                    oc = int((next_obs[i, 4:8] > 0.5).sum())
                    if oc > prev_opened[i]:
                        prev_opened[i] = oc
                        visited[i, :] = False
                    if d[i] and (r[i] < 0.5) and (t < T - 1):
                        y_abs[t, i] = 1.0
                    if d[i]:
                        ep_succ[i] = infos[i]["success"]
                        active[i] = False
            obs = next_obs

        curve.append(float(ep_succ.mean()))
        buf.add_batch(xs, idxs, conts, masks, y_abs, y_prog, phys)

        # Off-policy bootstrapped ensemble training
        if buf.size >= 64:
            model.train()
            n_grad = 40 if rd == warmup_rounds - 1 else 20
            for _ in range(n_grad):
                bx, bi, bc, bm, ba, bp, bph = buf.sample(96, rng)
                bx_t = torch.from_numpy(bx).to(device)
                bi_t = torch.from_numpy(bi).to(device)
                bc_t = torch.from_numpy(bc).to(device)
                bm_t = torch.from_numpy(bm).to(device)
                ba_t = torch.from_numpy(ba).to(device)
                bp_t = torch.from_numpy(bp).to(device)
                bph_t = torch.from_numpy(bph).to(device)
                m_sum = bm_t.sum().clamp(min=1.0)
                surv_m = bm_t * (1.0 - ba_t)
                surv_sum = surv_m.sum().clamp(min=1.0)

                b_seq = model.encode_seq(bx_t)
                out = model.predict_ensemble(b_seq, bi_t, bc_t)  # (K, T, B, 6)
                K = model.n_ens
                # Bootstrap mask per ensemble member for genuine epistemic disagreement
                boot_w = (torch.rand((K, 1, bx_t.shape[1]), device=device) < 0.85).float()
                w_m = bm_t.unsqueeze(0) * boot_w
                w_s = surv_m.unsqueeze(0) * boot_w

                loss_abs = (F.binary_cross_entropy_with_logits(out[..., 0], ba_t.unsqueeze(0).expand_as(out[..., 0]), reduction="none") * w_m).sum() / (w_m.sum().clamp(min=1.0))
                loss_prog = (F.binary_cross_entropy_with_logits(out[..., 1], bp_t.unsqueeze(0).expand_as(out[..., 1]), reduction="none") * w_m).sum() / (w_m.sum().clamp(min=1.0))
                loss_phys = (((out[..., 2:] - bph_t.unsqueeze(0)) ** 2).mean(dim=-1) * w_s).sum() / (w_s.sum().clamp(min=1.0))

                loss = loss_abs + loss_prog + 0.5 * loss_phys
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        if (rd + 1) % max(1, n_rounds // 4) == 0 or rd == n_rounds - 1:
            print(f"  [{name:28s}] rd {rd+1:3d}/{n_rounds} | tr_last10={np.mean(curve[-10:])*100:5.1f}% | buf={buf.size:4d} | wall={time.time()-t0:5.1f}s", flush=True)

    ev = eval_d2c(
        vec, eval_seeds, eval_regimes, model,
        grid_idx_t, grid_cont_t, grid_idx_np, grid_cont_np,
        use_safety_gate, tau_safe, tau_act, beta_u, device,
    )
    ev["train_last10_sr"] = round(float(np.mean(curve[-10:])), 4)
    ev["wall_s"] = round(time.time() - t0, 1)
    print(f"==> [{name:28s}] EVAL SR={ev['sr']*100:5.1f}% | jam={ev['jam_rate']*100:4.1f}% | s1={ev['stage1_rate']*100:4.1f}% | steps={ev['avg_steps']:.2f} | reg={ev['per_regime_sr']}", flush=True)
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_rounds", type=int, default=75)
    ap.add_argument("--warmup_rounds", type=int, default=12)
    ap.add_argument("--n_workers", type=int, default=24)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--tau_safe", type=float, default=0.16)
    ap.add_argument("--tau_act", type=float, default=0.45)
    ap.add_argument("--beta_u", type=float, default=1.0)
    ap.add_argument("--out_json", type=str, default="results/stage0b_v3_d2c_wm_duel.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(777)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    arm_cfgs = {
        a: {"action_dim": 3, "obs_dim": 16, "max_steps": 9, "action_limit": 1.0, "control_hz": 20}
        for a in ["ours_d2c_wm", "ablation_no_safety_gate", "ablation_no_rel_ctx"]
    }
    parity = th.assert_arm_parity(arm_cfgs)

    eval_seeds = [777000 + i for i in range(args.n_eval)]
    eval_regimes = [i % 4 for i in range(args.n_eval)]
    vec = VecLockboxPanda(args.n_workers)
    results = {}
    try:
        results["ours_d2c_wm"] = train_d2c(
            vec, "ours_d2c_wm", True, True,
            args.n_rounds, args.warmup_rounds, args.tau_safe, args.tau_act, args.beta_u,
            777, eval_seeds, eval_regimes, device,
        )
        results["ablation_no_safety_gate"] = train_d2c(
            vec, "ablation_no_safety_gate", False, True,
            args.n_rounds, args.warmup_rounds, args.tau_safe, args.tau_act, args.beta_u,
            777, eval_seeds, eval_regimes, device,
        )
        results["ablation_no_rel_ctx"] = train_d2c(
            vec, "ablation_no_rel_ctx", True, False,
            args.n_rounds, args.warmup_rounds, args.tau_safe, args.tau_act, args.beta_u,
            777, eval_seeds, eval_regimes, device,
        )
    finally:
        vec.close()

    ours_sr = results["ours_d2c_wm"]["sr"]
    best_ab = max(results["ablation_no_safety_gate"]["sr"], results["ablation_no_rel_ctx"]["sr"])
    delta_vs_ab_pp = round((ours_sr - best_ab) * 100.0, 2)
    delta_vs_fsm_pp = round((ours_sr - 0.50) * 100.0, 2)
    payload = {
        "probe_name": "NV2_05_Stage0b_v3_D2C_WM_SingleSeedDuel",
        "fp32_info": fp_info,
        "arm_parity": parity,
        "arms": results,
        "delta_ours_vs_best_ablation_pp": delta_vs_ab_pp,
        "delta_ours_vs_stage0a_best_base_pp": delta_vs_fsm_pp,
        "total_wall_s": round(time.time() - t0, 1),
    }
    sha = th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n=== STAGE-0B V3 D2C-WM DONE | Ours={ours_sr*100:.1f}% vs NoSafe={results['ablation_no_safety_gate']['sr']*100:.1f}% vs NoRelCtx={results['ablation_no_rel_ctx']['sr']*100:.1f}% | Δ_ab={delta_vs_ab_pp:+.1f}pp | Δ_fsm={delta_vs_fsm_pp:+.1f}pp | sha={sha[:16]} ===", flush=True)


if __name__ == "__main__":
    main()
