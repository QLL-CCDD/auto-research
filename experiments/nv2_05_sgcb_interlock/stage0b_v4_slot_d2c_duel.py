#!/usr/bin/env python3
"""
NV2-05 Stage-0b v4 Single-Seed Duel (Strict Zero-Privilege, FP32)
Core Method: Slot-Equivariant Decoupled Dual-Control World Model (`ours_slot_d2c`)
  Resolves BOTH Bimodal Action-Mode Collapse AND Cross-Material Compliance Aliasing:
  1) Zero-Privilege Per-Slot Interaction Memory M_t in R^{4 x 8} (derived strictly from obs & act):
       [visited_in_stage, opened, last_f_norm, last_dy_norm, max_fx/15, max_dx*25, log_K/3, last_unlocked]
  2) Permutation-Equivariant Cross-Slot Contrastive Belief Encoder (`use_rel_slot=True`):
       For each slot k: b_{t,k} = MLP([e_k, e_k - mean_{j in visited}(e_j), max_{j in visited}(e_j)])
       Cancels unknown cross-material baseline stiffness offsets end-to-end with zero privilege!
  3) Off-Policy Replay K=5 Bootstrapped Ensemble predicting [p_abs(b_{t,k}, u), p_prog(b_{t,k}, u), phys(4)]
     from natural observations ONLY (y_abs = I[done & r==0 & t<H], y_prog = I[persist_state_change | r==1]).
  4) Calibrated Safe-Set Dual-Control Selection over generic 40-action hybrid grid:
       - Exploit Mode: if any unopened slot has mu_abs <= tau_safe & mu_prog >= tau_act (or all unopened
         slots already probed in stage), execute highest safe progress score (mu_prog - 1.5*mu_abs).
       - Safe Active Probe Mode: else among unprobed unopened slots, pick lowest-hazard informative action
         maximizing (sd_prog + 0.5*sd_phys + 0.15) - 3.5*(mu_abs + 0.5*sd_abs).
  - Two Razor-Sharp Single-Variable Ablations (100% identical warmup, Replay Buffer, K=5 Ensemble, seed=777):
      1) `ablation_no_safety_gate` (`use_safety_gate=False, use_rel_slot=True`)
      2) `ablation_no_rel_slot`    (`use_safety_gate=True,  use_rel_slot=False`)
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
    return np.array(idxs, dtype=np.int64), np.array(conts, dtype=np.float32)


class SlotBeliefWorldModel(nn.Module):
    """Permutation-Equivariant Cross-Slot Contrastive Belief Encoder + K=5 Bootstrapped Ensemble."""
    SLOT_DIM = 8

    def __init__(self, hid: int = 96, phys_dim: int = 4, n_ens: int = 5, use_rel_slot: bool = True):
        super().__init__()
        self.hid = hid
        self.n_ens = n_ens
        self.use_rel_slot = use_rel_slot
        self.slot_enc = nn.Sequential(
            nn.Linear(self.SLOT_DIM, hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.Tanh(),
        )
        fuse_in = hid * 3 if use_rel_slot else hid
        self.slot_fuse = nn.Sequential(nn.Linear(fuse_in, hid), nn.Tanh())

        # K=5 Ensemble heads taking (b_{t,k}, cont_u(2)) -> [logit_abs, logit_prog, phys(4)]
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hid + 2, 96), nn.Tanh(),
                nn.Linear(96, 64), nn.Tanh(),
                nn.Linear(64, 2 + phys_dim),
            )
            for _ in range(n_ens)
        ])

    def encode_slots(self, slot_mem: torch.Tensor) -> torch.Tensor:
        """
        slot_mem: (..., 4, 8), where channel 0 is visited_in_stage in {0, 1}.
        Returns permutation-equivariant slot beliefs: (..., 4, hid).
        """
        e = self.slot_enc(slot_mem)  # (..., 4, H)
        if not self.use_rel_slot:
            return self.slot_fuse(e)
        vis = slot_mem[..., 0:1]  # (..., 4, 1)
        vis_cnt = vis.sum(dim=-2, keepdim=True).clamp(min=1.0)
        mean_vis = (e * vis).sum(dim=-2, keepdim=True) / vis_cnt  # (..., 1, H)
        rel_diff = (e - mean_vis) * vis  # exact zero for unvisited slots; cross-slot contrast for visited slots!
        # Masked max over visited slots (gives global context of visited range)
        neg_inf = torch.full_like(e, -1e4)
        e_masked = torch.where(vis > 0.5, e, neg_inf)
        max_vis = e_masked.max(dim=-2, keepdim=True).values
        max_vis = torch.where(vis.sum(dim=-2, keepdim=True) > 0.5, max_vis, torch.zeros_like(max_vis))
        max_exp = max_vis.expand_as(e)
        return self.slot_fuse(torch.cat([e, rel_diff, max_exp], dim=-1))

    def predict_slots(self, slot_mem: torch.Tensor, idx: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        """
        slot_mem: (N, 4, 8), idx: (N,) in 0..3, cont: (N, 2).
        Returns (K, N, 6): [logit_abs, logit_prog, phys(4)].
        """
        b_all = self.encode_slots(slot_mem)  # (N, 4, H)
        gather_idx = idx.long().view(-1, 1, 1).expand(-1, 1, self.hid)
        b_sel = b_all.gather(dim=1, index=gather_idx).squeeze(1)  # (N, H)
        inp = torch.cat([b_sel, cont], dim=-1)
        return torch.stack([net(inp) for net in self.heads], dim=0)

    def score_grid(self, slot_mem: torch.Tensor, grid_idx: torch.Tensor, grid_cont: torch.Tensor):
        """Evaluate all M=40 grid candidates for batch B. slot_mem: (B, 4, 8)."""
        B = slot_mem.shape[0]
        M = grid_idx.shape[0]
        b_all = self.encode_slots(slot_mem)  # (B, 4, H)
        # Index b_all along slot dim using grid_idx (M,) -> (B, M, H)
        b_cand = b_all[:, grid_idx, :]
        c_cand = grid_cont.unsqueeze(0).expand(B, M, 2)
        inp = torch.cat([b_cand, c_cand], dim=-1)  # (B, M, H+2)
        out = torch.stack([net(inp) for net in self.heads], dim=0)  # (K, B, M, 6)
        p_abs = torch.sigmoid(out[..., 0])
        p_prog = torch.sigmoid(out[..., 1])
        phys = out[..., 2:]
        return (
            p_abs.mean(dim=0),
            p_abs.std(dim=0, unbiased=False),
            p_prog.mean(dim=0),
            p_prog.std(dim=0, unbiased=False),
            phys.std(dim=0, unbiased=False).mean(dim=-1),
        )


class TransitionReplayBuffer:
    """Stores zero-privilege (slot_mem_t, idx_t, cont_t, y_abs, y_prog, next_phys) transitions."""
    def __init__(self, max_size: int = 20000):
        self.max_size = max_size
        self.mem = np.zeros((max_size, 4, 8), dtype=np.float32)
        self.idx = np.zeros((max_size,), dtype=np.int64)
        self.cont = np.zeros((max_size, 2), dtype=np.float32)
        self.y_abs = np.zeros((max_size,), dtype=np.float32)
        self.y_prog = np.zeros((max_size,), dtype=np.float32)
        self.phys = np.zeros((max_size, 4), dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add(self, mem_b, idx_b, cont_b, y_abs_b, y_prog_b, phys_b):
        p = self.ptr
        self.mem[p] = mem_b
        self.idx[p] = idx_b
        self.cont[p] = cont_b
        self.y_abs[p] = y_abs_b
        self.y_prog[p] = y_prog_b
        self.phys[p] = phys_b
        self.ptr = (p + 1) % self.max_size
        self.size = min(self.max_size, self.size + 1)

    def sample(self, batch_size: int, rng: np.random.Generator):
        sel = rng.integers(0, self.size, size=min(batch_size, self.size))
        return self.mem[sel], self.idx[sel], self.cont[sel], self.y_abs[sel], self.y_prog[sel], self.phys[sel]


def update_slot_memory(slot_mem: np.ndarray, prev_opened: np.ndarray, idx_np: np.ndarray, cont_np: np.ndarray, next_obs: np.ndarray, active: np.ndarray):
    """Update zero-privilege per-slot memory strictly from (act, next_obs)."""
    B = slot_mem.shape[0]
    for i in range(B):
        if not active[i]:
            continue
        opened_vec = (next_obs[i, 4:8] > 0.5).astype(np.float32)
        opened_cnt = int(opened_vec.sum())
        if opened_cnt > prev_opened[i]:
            # New stage unlocked -> clear visited_in_stage flags & stale pre-stage probe responses
            prev_opened[i] = opened_cnt
            slot_mem[i, :, :] = 0.0
            slot_mem[i, :, 1] = opened_vec
        else:
            k = int(idx_np[i])
            slot_mem[i, :, 1] = opened_vec
            slot_mem[i, k, 0] = 1.0                 # visited_in_stage
            slot_mem[i, k, 2] = float(cont_np[i, 0])  # last f_norm
            slot_mem[i, k, 3] = float(cont_np[i, 1])  # last dy_norm
            slot_mem[i, k, 4] = float(next_obs[i, 12])  # max_fx/15
            slot_mem[i, k, 5] = float(next_obs[i, 13])  # max_dx*25
            slot_mem[i, k, 6] = float(next_obs[i, 14])  # log_K/3
            slot_mem[i, k, 7] = float(next_obs[i, 15])  # unlocked_now


def select_slot_d2c_actions(
    model: SlotBeliefWorldModel,
    slot_mem: np.ndarray,
    grid_idx_t: torch.Tensor,
    grid_cont_t: torch.Tensor,
    grid_idx_np: np.ndarray,
    grid_cont_np: np.ndarray,
    use_safety_gate: bool,
    tau_safe: float,
    tau_act: float,
    eps_explore: float,
    rng: np.random.Generator,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    B = slot_mem.shape[0]
    M = grid_idx_np.shape[0]
    with torch.no_grad():
        mem_t = torch.from_numpy(slot_mem).to(device)
        mu_abs, sd_abs, mu_prog, sd_prog, sd_phys = model.score_grid(mem_t, grid_idx_t, grid_cont_t)
        mu_abs_np = mu_abs.cpu().numpy()
        sd_abs_np = sd_abs.cpu().numpy()
        mu_prog_np = mu_prog.cpu().numpy()
        sd_prog_np = sd_prog.cpu().numpy()
        sd_phys_np = sd_phys.cpu().numpy()

    chosen_idx = np.zeros(B, dtype=np.int64)
    chosen_cont = np.zeros((B, 2), dtype=np.float32)

    for i in range(B):
        opened = slot_mem[i, :, 1] > 0.5
        visited = slot_mem[i, :, 0] > 0.5
        valid_m = ~opened[grid_idx_np]
        if not valid_m.any():
            valid_m = np.ones(M, dtype=bool)
        valid_ids = np.where(valid_m)[0]

        if eps_explore > 0.0 and rng.random() < eps_explore:
            pick = int(rng.choice(valid_ids))
        elif use_safety_gate:
            unopened_unvisited = (~opened) & (~visited)
            # Check if we have a high-confidence safe exploit action (using calibrated mean mu_abs!)
            safe_exploit = valid_m & (mu_abs_np[i] <= tau_safe) & (mu_prog_np[i] >= tau_act)
            if safe_exploit.any():
                se_ids = np.where(safe_exploit)[0]
                score = mu_prog_np[i, se_ids] - 1.5 * mu_abs_np[i, se_ids]
                pick = int(se_ids[int(np.argmax(score))])
            elif not unopened_unvisited.any():
                # All remaining unopened slots have been probed in this stage -> commit to safest/highest-progress!
                score = mu_prog_np[i, valid_ids] - 2.0 * mu_abs_np[i, valid_ids]
                pick = int(valid_ids[int(np.argmax(score))])
            else:
                # Safe Active Probing: pick an unprobed unopened slot with lowest hazard & highest epistemic value
                probe_mask = valid_m & (~visited[grid_idx_np])
                p_ids = np.where(probe_mask)[0]
                info_val = sd_prog_np[i, p_ids] + 0.5 * sd_phys_np[i, p_ids] + 0.15
                haz_pen = mu_abs_np[i, p_ids] + 0.5 * sd_abs_np[i, p_ids]
                score = info_val - 4.0 * haz_pen
                pick = int(p_ids[int(np.argmax(score))])
        else:
            # ABLATION: No absorbing-hazard safety gate -> greedy progress + epistemic bonus
            unvis_w = np.where(~visited[grid_idx_np[valid_ids]], 1.0, 0.2)
            score = mu_prog_np[i, valid_ids] + 0.35 * (sd_prog_np[i, valid_ids] + 0.5 * sd_phys_np[i, valid_ids]) * unvis_w
            pick = int(valid_ids[int(np.argmax(score))])

        chosen_idx[i] = grid_idx_np[pick]
        chosen_cont[i] = grid_cont_np[pick]
    return chosen_idx, chosen_cont


def eval_slot_d2c(
    vec: VecLockboxPanda,
    eval_seeds: list[int],
    eval_regimes: list[int],
    model: SlotBeliefWorldModel,
    grid_idx_t: torch.Tensor,
    grid_cont_t: torch.Tensor,
    grid_idx_np: np.ndarray,
    grid_cont_np: np.ndarray,
    use_safety_gate: bool,
    tau_safe: float,
    tau_act: float,
    device: str,
):
    model.eval()
    n_ev = len(eval_seeds)
    B = vec.n_workers
    T = PandaInterlockLockboxEnv.MAX_STEPS
    rng = np.random.default_rng(999)
    records = []
    for start in range(0, n_ev, B):
        bs = eval_seeds[start:start + B]
        br = eval_regimes[start:start + B]
        pad = B - len(bs)
        if pad > 0:
            bs = bs + [eval_seeds[-1]] * pad
            br = br + [eval_regimes[-1]] * pad
        vec.reset_batch(bs, br)
        active = np.ones(B, dtype=bool)
        if pad > 0:
            active[B - pad:] = False
        slot_mem = np.zeros((B, 4, 8), dtype=np.float32)
        prev_opened = np.zeros(B, dtype=np.int32)
        final_inf = [{"success": False, "jammed": False, "stage": 0, "regime_id": br[i]} for i in range(B)]
        for _ in range(T):
            if not active.any():
                break
            idx_np, cont_np = select_slot_d2c_actions(
                model, slot_mem, grid_idx_t, grid_cont_t, grid_idx_np, grid_cont_np,
                use_safety_gate, tau_safe, tau_act, 0.0, rng, device,
            )
            act = pack_hybrid_action(idx_np, cont_np)
            next_obs, _, _, done, infos = vec.step_batch(act, active)
            update_slot_memory(slot_mem, prev_opened, idx_np, cont_np, next_obs, active)
            for i in range(B):
                if active[i] and done[i]:
                    final_inf[i] = infos[i]
                    active[i] = False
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


def train_slot_d2c(
    vec: VecLockboxPanda,
    name: str,
    use_safety_gate: bool,
    use_rel_slot: bool,
    n_rounds: int,
    warmup_rounds: int,
    tau_safe: float,
    tau_act: float,
    seed: int,
    eval_seeds: list[int],
    eval_regimes: list[int],
    device: str = "cuda",
):
    t0 = time.time()
    th.enforce_strict_fp32(seed)
    rng = np.random.default_rng(seed)
    T = PandaInterlockLockboxEnv.MAX_STEPS
    B = vec.n_workers

    grid_idx_np, grid_cont_np = build_action_grid()
    grid_idx_t = torch.from_numpy(grid_idx_np).to(device)
    grid_cont_t = torch.from_numpy(grid_cont_np).to(device)

    model = SlotBeliefWorldModel(hid=96, phys_dim=4, n_ens=5, use_rel_slot=use_rel_slot).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    buf = TransitionReplayBuffer(max_size=24000)
    curve = []

    for rd in range(n_rounds):
        ep_seeds = [seed * 100000 + rd * B + i for i in range(B)]
        ep_regs = [(rd * B + i) % 4 for i in range(B)]
        obs, _, _ = vec.reset_batch(ep_seeds, ep_regs)
        active = np.ones(B, dtype=bool)
        slot_mem = np.zeros((B, 4, 8), dtype=np.float32)
        prev_opened = np.zeros(B, dtype=np.int32)
        ep_succ = np.zeros(B, dtype=bool)
        # Random warmup phase length per env (0..3 random low-force actions then random action) -> unbiased diverse transitions!
        warm_probe_k = rng.integers(0, 4, size=B)
        eps_exp = 0.20 * max(0.05, 1.0 - (rd - warmup_rounds) / max(1, n_rounds - warmup_rounds))

        model.eval()
        for t in range(T):
            if not active.any():
                break
            mem_before = slot_mem.copy()
            if rd < warmup_rounds:
                idx_np = np.zeros(B, dtype=np.int64)
                cont_np = np.zeros((B, 2), dtype=np.float32)
                for i in range(B):
                    opened = slot_mem[i, :, 1] > 0.5
                    visited = slot_mem[i, :, 0] > 0.5
                    unopened = np.where(~opened)[0]
                    if len(unopened) == 0:
                        unopened = np.arange(4)
                    if t < warm_probe_k[i]:
                        # Random unvisited low-force sample from grid (f_vals[:2])
                        unvis = np.where((~opened) & (~visited))[0]
                        k_pick = int(rng.choice(unvis if len(unvis) > 0 else unopened))
                        cands = np.where((grid_idx_np == k_pick) & (grid_cont_np[:, 0] <= -0.40))[0]
                        p = int(rng.choice(cands))
                    else:
                        # Uniform random action across unopened slots (covers high-force & low-force naturally!)
                        k_pick = int(rng.choice(unopened))
                        cands = np.where(grid_idx_np == k_pick)[0]
                        p = int(rng.choice(cands))
                    idx_np[i] = grid_idx_np[p]
                    cont_np[i] = grid_cont_np[p]
            else:
                idx_np, cont_np = select_slot_d2c_actions(
                    model, slot_mem, grid_idx_t, grid_cont_t, grid_idx_np, grid_cont_np,
                    use_safety_gate, tau_safe, tau_act, eps_exp, rng, device,
                )

            a_np = pack_hybrid_action(idx_np, cont_np)
            next_obs, _, r, d, infos = vec.step_batch(a_np, active)

            for i in range(B):
                if active[i]:
                    ds = float(np.abs(next_obs[i, 4:8] - obs[i, 4:8]).sum())
                    y_prog = 1.0 if (ds > 0.5 or r[i] > 0.5) else 0.0
                    y_abs = 1.0 if (d[i] and r[i] < 0.5 and t < T - 1) else 0.0
                    buf.add(mem_before[i], int(idx_np[i]), cont_np[i], y_abs, y_prog, next_obs[i, 12:16])

            update_slot_memory(slot_mem, prev_opened, idx_np, cont_np, next_obs, active)
            for i in range(B):
                if active[i] and d[i]:
                    ep_succ[i] = infos[i]["success"]
                    active[i] = False
            obs = next_obs

        curve.append(float(ep_succ.mean()))

        if buf.size >= 256:
            model.train()
            n_grad = 120 if rd == warmup_rounds - 1 else 35
            for _ in range(n_grad):
                bm, bi, bc, ba, bp, bph = buf.sample(256, rng)
                bm_t = torch.from_numpy(bm).to(device)
                bi_t = torch.from_numpy(bi).to(device)
                bc_t = torch.from_numpy(bc).to(device)
                ba_t = torch.from_numpy(ba).to(device)
                bp_t = torch.from_numpy(bp).to(device)
                bph_t = torch.from_numpy(bph).to(device)

                out = model.predict_slots(bm_t, bi_t, bc_t)  # (K, N, 6)
                K, N = out.shape[0], out.shape[1]
                boot_w = (torch.rand((K, N), device=device) < 0.85).float()
                surv_w = boot_w * (1.0 - ba_t).unsqueeze(0)

                loss_abs = (F.binary_cross_entropy_with_logits(out[..., 0], ba_t.unsqueeze(0).expand(K, N), reduction="none") * boot_w).sum() / boot_w.sum().clamp(min=1.0)
                loss_prog = (F.binary_cross_entropy_with_logits(out[..., 1], bp_t.unsqueeze(0).expand(K, N), reduction="none") * boot_w).sum() / boot_w.sum().clamp(min=1.0)
                loss_phys = (((out[..., 2:] - bph_t.unsqueeze(0)) ** 2).mean(dim=-1) * surv_w).sum() / surv_w.sum().clamp(min=1.0)

                loss = loss_abs + loss_prog + 0.5 * loss_phys
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        if (rd + 1) % max(1, n_rounds // 4) == 0 or rd == n_rounds - 1:
            print(f"  [{name:28s}] rd {rd+1:3d}/{n_rounds} | tr_last10={np.mean(curve[-10:])*100:5.1f}% | trans={buf.size:5d} | wall={time.time()-t0:5.1f}s", flush=True)

    ev = eval_slot_d2c(
        vec, eval_seeds, eval_regimes, model,
        grid_idx_t, grid_cont_t, grid_idx_np, grid_cont_np,
        use_safety_gate, tau_safe, tau_act, device,
    )
    ev["train_last10_sr"] = round(float(np.mean(curve[-10:])), 4)
    ev["wall_s"] = round(time.time() - t0, 1)
    print(f"==> [{name:28s}] EVAL SR={ev['sr']*100:5.1f}% | jam={ev['jam_rate']*100:4.1f}% | s1={ev['stage1_rate']*100:4.1f}% | steps={ev['avg_steps']:.2f} | reg={ev['per_regime_sr']}", flush=True)
    return ev


class SlotPPO40(nn.Module):
    """Same Slot-Equivariant Belief Encoder + same 40-action discrete grid, trained via standard On-Policy PPO."""
    def __init__(self, hid: int = 96, n_act: int = 40):
        super().__init__()
        self.enc = SlotBeliefWorldModel(hid=hid, phys_dim=4, n_ens=1, use_rel_slot=True)
        self.pi = nn.Sequential(nn.Linear(hid * 4, 128), nn.Tanh(), nn.Linear(128, n_act))
        self.v = nn.Sequential(nn.Linear(hid * 4, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, slot_mem: torch.Tensor):
        b = self.enc.encode_slots(slot_mem).reshape(slot_mem.shape[0], -1)
        return self.pi(b), self.v(b).squeeze(-1)


def train_slot_ppo_40(
    vec: VecLockboxPanda,
    n_updates: int,
    seed: int,
    eval_seeds: list[int],
    eval_regimes: list[int],
    device: str = "cuda",
):
    """Fair red-team steelman: identical Slot-Equivariant relative belief + identical 40-action grid, On-Policy PPO."""
    t0 = time.time()
    th.enforce_strict_fp32(seed)
    grid_idx_np, grid_cont_np = build_action_grid()
    B, T = vec.n_workers, PandaInterlockLockboxEnv.MAX_STEPS
    pol = SlotPPO40(hid=96, n_act=len(grid_idx_np)).to(device)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-3)
    curve = []

    for upd in range(n_updates):
        ep_seeds = [seed * 100000 + upd * B + i for i in range(B)]
        ep_regs = [(upd * B + i) % 4 for i in range(B)]
        vec.reset_batch(ep_seeds, ep_regs)
        active = np.ones(B, dtype=bool)
        slot_mem = np.zeros((B, 4, 8), dtype=np.float32)
        prev_opened = np.zeros(B, dtype=np.int32)

        mems = np.zeros((T, B, 4, 8), dtype=np.float32)
        picks = np.zeros((T, B), dtype=np.int64)
        lps = np.zeros((T, B), dtype=np.float32)
        vals = np.zeros((T, B), dtype=np.float32)
        rews = np.zeros((T, B), dtype=np.float32)
        dones = np.ones((T, B), dtype=np.float32)
        masks = np.zeros((T, B), dtype=np.float32)
        ep_succ = np.zeros(B, dtype=bool)

        for t in range(T):
            if not active.any():
                break
            mems[t] = slot_mem
            masks[t] = active.astype(np.float32)
            with torch.no_grad():
                logits, v = pol(torch.from_numpy(slot_mem).to(device))
                # Mask already opened latches identically to D2C
                opened = slot_mem[:, :, 1] > 0.5
                valid = ~opened[:, grid_idx_np]
                valid_t = torch.from_numpy(valid).to(device)
                logits = logits.masked_fill(~valid_t, -1e9)
                d_cat = torch.distributions.Categorical(logits=logits)
                p_t = d_cat.sample()
                lp_t = d_cat.log_prob(p_t)
            p_np = p_t.cpu().numpy()
            picks[t], lps[t], vals[t] = p_np, lp_t.cpu().numpy(), v.cpu().numpy()
            idx_np, cont_np = grid_idx_np[p_np], grid_cont_np[p_np]
            next_obs, _, r, d, infos = vec.step_batch(pack_hybrid_action(idx_np, cont_np), active)
            rews[t], dones[t] = r, d.astype(np.float32)
            update_slot_memory(slot_mem, prev_opened, idx_np, cont_np, next_obs, active)
            for i in range(B):
                if active[i] and d[i]:
                    ep_succ[i] = infos[i]["success"]
                    active[i] = False
        curve.append(float(ep_succ.mean()))

        advs, rets = np.zeros((T, B), dtype=np.float32), np.zeros((T, B), dtype=np.float32)
        gae, next_v = np.zeros(B, dtype=np.float32), np.zeros(B, dtype=np.float32)
        for t in reversed(range(T)):
            nt = 1.0 - dones[t]
            delta = rews[t] + 0.99 * next_v * nt - vals[t]
            gae = (delta + 0.99 * 0.95 * nt * gae) * masks[t]
            advs[t], rets[t], next_v = gae, gae + vals[t], vals[t]

        m_t = torch.from_numpy(masks).to(device).reshape(-1)
        m_sum = m_t.sum().clamp(min=1.0)
        adv_t = torch.from_numpy(advs).to(device).reshape(-1)
        adv_mean = (adv_t * m_t).sum() / m_sum
        adv_std = torch.sqrt(((adv_t - adv_mean) ** 2 * m_t).sum() / m_sum + 1e-8)
        adv_t = (adv_t - adv_mean) / (adv_std + 1e-8)

        mem_flat = torch.from_numpy(mems).to(device).reshape(T * B, 4, 8)
        pick_flat = torch.from_numpy(picks).to(device).reshape(-1)
        old_lp_flat = torch.from_numpy(lps).to(device).reshape(-1)
        ret_flat = torch.from_numpy(rets).to(device).reshape(-1)
        opened_flat = mem_flat[:, :, 1] > 0.5
        valid_flat = ~opened_flat[:, torch.from_numpy(grid_idx_np).to(device)]

        for _ in range(4):
            logits, v_pred = pol(mem_flat)
            logits = logits.masked_fill(~valid_flat, -1e9)
            d_cat = torch.distributions.Categorical(logits=logits)
            new_lp = d_cat.log_prob(pick_flat)
            ent = d_cat.entropy()
            approx_kl = ((old_lp_flat - new_lp) * m_t).sum() / m_sum
            if approx_kl.item() > 0.04:
                break
            ratio = torch.exp((new_lp - old_lp_flat).clamp(-5.0, 5.0))
            loss_pi = -(torch.min(ratio * adv_t, torch.clamp(ratio, 0.8, 1.2) * adv_t) * m_t).sum() / m_sum
            loss_v = 0.5 * (((v_pred - ret_flat) ** 2) * m_t).sum() / m_sum
            loss = loss_pi + 0.5 * loss_v - 0.01 * (ent * m_t).sum() / m_sum
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
            opt.step()

    # Deterministic eval
    records = []
    for start in range(0, len(eval_seeds), B):
        bs, br = eval_seeds[start:start + B], eval_regimes[start:start + B]
        pad = B - len(bs)
        if pad > 0:
            bs = bs + [eval_seeds[-1]] * pad
            br = br + [eval_regimes[-1]] * pad
        vec.reset_batch(bs, br)
        active = np.ones(B, dtype=bool)
        if pad > 0:
            active[B - pad:] = False
        slot_mem = np.zeros((B, 4, 8), dtype=np.float32)
        prev_opened = np.zeros(B, dtype=np.int32)
        final_inf = [{"success": False, "jammed": False, "stage": 0, "regime_id": br[i]} for i in range(B)]
        for _ in range(T):
            if not active.any():
                break
            with torch.no_grad():
                logits, _ = pol(torch.from_numpy(slot_mem).to(device))
                valid = ~(slot_mem[:, :, 1] > 0.5)[:, grid_idx_np]
                logits = logits.masked_fill(~torch.from_numpy(valid).to(device), -1e9)
                p_np = logits.argmax(dim=-1).cpu().numpy()
            idx_np, cont_np = grid_idx_np[p_np], grid_cont_np[p_np]
            next_obs, _, _, done, infos = vec.step_batch(pack_hybrid_action(idx_np, cont_np), active)
            update_slot_memory(slot_mem, prev_opened, idx_np, cont_np, next_obs, active)
            for i in range(B):
                if active[i] and done[i]:
                    final_inf[i] = infos[i]
                    active[i] = False
        for i in range(B - pad):
            records.append(final_inf[i])
    sr = float(np.mean([r["success"] for r in records]))
    jr = float(np.mean([r["jammed"] for r in records]))
    s1 = float(np.mean([r["stage"] >= 1 for r in records]))
    avg_steps = float(np.mean([r.get("steps_used", T) for r in records]))
    per_reg = {rname: round(float(np.mean([r["success"] for r in records if r["regime_id"] == rid])), 4) for rid, rname in enumerate(REGIME_NAMES)}
    ev = {"sr": round(sr, 4), "jam_rate": round(jr, 4), "stage1_rate": round(s1, 4), "avg_steps": round(avg_steps, 2), "per_regime_sr": per_reg, "train_last10_sr": round(float(np.mean(curve[-10:])), 4), "wall_s": round(time.time() - t0, 1)}
    print(f"==> [{'steelman_slot_ppo_40act':28s}] EVAL SR={ev['sr']*100:5.1f}% | jam={ev['jam_rate']*100:4.1f}% | s1={ev['stage1_rate']*100:4.1f}% | steps={ev['avg_steps']:.2f} | reg={ev['per_regime_sr']}", flush=True)
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_rounds", type=int, default=75)
    ap.add_argument("--warmup_rounds", type=int, default=14)
    ap.add_argument("--n_workers", type=int, default=20)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--tau_safe", type=float, default=0.22)
    ap.add_argument("--tau_act", type=float, default=0.40)
    ap.add_argument("--include_slot_ppo", action="store_true")
    ap.add_argument("--out_json", type=str, default="results/stage0b_v4_slot_d2c_duel.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(777)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    arms_list = ["ours_slot_d2c", "ablation_no_safety_gate", "ablation_no_rel_slot"]
    if args.include_slot_ppo:
        arms_list.append("steelman_slot_ppo_40act")
    arm_cfgs = {
        a: {"action_dim": 3, "obs_dim": 16, "max_steps": 9, "action_limit": 1.0, "control_hz": 20}
        for a in arms_list
    }
    parity = th.assert_arm_parity(arm_cfgs)

    eval_seeds = [777000 + i for i in range(args.n_eval)]
    eval_regimes = [i % 4 for i in range(args.n_eval)]
    vec = VecLockboxPanda(args.n_workers)
    results = {}
    try:
        results["ours_slot_d2c"] = train_slot_d2c(
            vec, "ours_slot_d2c", True, True,
            args.n_rounds, args.warmup_rounds, args.tau_safe, args.tau_act,
            777, eval_seeds, eval_regimes, device,
        )
        results["ablation_no_safety_gate"] = train_slot_d2c(
            vec, "ablation_no_safety_gate", False, True,
            args.n_rounds, args.warmup_rounds, args.tau_safe, args.tau_act,
            777, eval_seeds, eval_regimes, device,
        )
        results["ablation_no_rel_slot"] = train_slot_d2c(
            vec, "ablation_no_rel_slot", True, False,
            args.n_rounds, args.warmup_rounds, args.tau_safe, args.tau_act,
            777, eval_seeds, eval_regimes, device,
        )
        if args.include_slot_ppo:
            results["steelman_slot_ppo_40act"] = train_slot_ppo_40(
                vec, args.n_rounds * 2, 777, eval_seeds, eval_regimes, device,
            )
    finally:
        vec.close()

    ours_sr = results["ours_slot_d2c"]["sr"]
    best_ab = max(results["ablation_no_safety_gate"]["sr"], results["ablation_no_rel_slot"]["sr"])
    delta_vs_ab_pp = round((ours_sr - best_ab) * 100.0, 2)
    delta_vs_fsm_pp = round((ours_sr - 0.50) * 100.0, 2)
    payload = {
        "probe_name": "NV2_05_Stage0b_v4_Slot_D2C_SingleSeedDuel",
        "fp32_info": fp_info,
        "arm_parity": parity,
        "arms": results,
        "delta_ours_vs_best_ablation_pp": delta_vs_ab_pp,
        "delta_ours_vs_stage0a_best_base_pp": delta_vs_fsm_pp,
        "total_wall_s": round(time.time() - t0, 1),
    }
    sha = th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n=== STAGE-0B V4 SLOT-D2C DONE | Ours={ours_sr*100:.1f}% vs NoSafe={results['ablation_no_safety_gate']['sr']*100:.1f}% vs NoRelSlot={results['ablation_no_rel_slot']['sr']*100:.1f}% | Δ_ab={delta_vs_ab_pp:+.1f}pp | Δ_fsm={delta_vs_fsm_pp:+.1f}pp | sha={sha[:16]} ===", flush=True)


if __name__ == "__main__":
    main()
