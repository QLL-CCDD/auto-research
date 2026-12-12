"""WILD-06 ICML 2027 Pilot: Workspace-as-RAM (Externalizing Policy Memory to Physical Space).

Tests the contrarian hypothesis:
  On long-horizon visually indistinguishable sequential assembly (N identical parts,
  each requiring a 1-shot inspection/tightening operation that leaves no visual change
  if kept in place), neural internal memory (Sliding-Window, GRU, Full Causal Attention)
  suffers from O(T) memory growth, OOD length collapse (N=8, 12), and catastrophic
  failure under mid-episode context interruptions.
  In contrast, a 0-history O(1)-VRAM stateless policy that uses a minimal physical
  workspace write-action (sliding completed parts across a partition / shifting a
  physical workspace cursor) trades a small physical step overhead for O(1) memory,
  near-perfect OOD horizon scaling, and 100% immunity to internal-memory resets.

Strict FP32, Paired CRN seeds, honest execution-step overhead & anti-artifact sweep
over N in {2, 4, 6, 8, 12} + mid-episode interruption test.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TaskCfg:
    max_parts: int = 12
    # Fixed geometric slots for parts in the input zone (x in [-0.45, -0.05])
    # and optional completed zone (x in [0.10, 0.50]).
    # Task constraint: all N parts must be stamped/tightened ONCE (no duplicates
    # allowed, or >1 duplicate causes over-torque failure!).
    # Final placement anywhere inside the legal tabletop [-0.55, 0.55] x [-0.45, 0.45]
    # satisfies the original task boundary constraint.
    obs_noise: float = 0.008
    max_overtorque: int = 0  # strict: touching an already-processed part fails!
    # Action space: discrete over (0..max_parts-1: process part i,
    # max_parts..2*max_parts-1: process part i AND slide it +0.55 in x to done-zone,
    # 2*max_parts: STOP/FINISH)
    # Wait: to prevent any "cheating" via slot index memorization, part slots are
    # randomly permuted in the observation vector at every step (permutation-equivariant
    # visual detections, like real camera object detections with no persistent track IDs!).


class IndistinguishableAssemblyEnv:
    """N visually identical parts with randomized detection order at every frame.

    Why randomized detection order?
    In real robotics with RGB cameras, N identical screws/blocks have NO guaranteed
    persistent index ID across frames; the policy only sees their 2D poses (x, y)
    plus end-effector pose (ee_x, ee_y).
    If processed parts stay in place, the observation is 100% Markov-indistinguishable!
    If the policy writes state into the workspace (sliding each processed part into
    the right-hand 'done' region x > 0.05), the physical world itself becomes an
    O(1)-VRAM, interruption-proof external RAM!
    """

    def __init__(self, cfg: TaskCfg):
        self.cfg = cfg

    def sample_initial_positions(self, n_parts: int, rng: np.random.Generator) -> np.ndarray:
        """Sample N non-overlapping part positions in input tray x in [-0.45, -0.08], y in [-0.38, 0.38]."""
        pts = np.zeros((self.cfg.max_parts, 2), dtype=np.float32)
        valid = np.zeros((self.cfg.max_parts,), dtype=np.float32)
        chosen = []
        for i in range(n_parts):
            for _ in range(200):
                cand = np.array([rng.uniform(-0.45, -0.08), rng.uniform(-0.36, 0.36)], dtype=np.float32)
                if all(np.linalg.norm(cand - c) > 0.075 for c in chosen):
                    chosen.append(cand)
                    break
            else:
                # fallback grid jitter
                gx = -0.44 + (i % 3) * 0.14 + rng.uniform(-0.02, 0.02)
                gy = -0.34 + (i // 3) * 0.17 + rng.uniform(-0.02, 0.02)
                chosen.append(np.array([gx, gy], dtype=np.float32))
            pts[i] = chosen[-1]
            valid[i] = 1.0
        return pts, valid

    def make_episode(self, n_parts: int, rng: np.random.Generator) -> dict:
        pts, valid = self.sample_initial_positions(n_parts, rng)
        return {
            "n_parts": n_parts,
            "pts": pts.copy(),
            "valid": valid.copy(),
            "done_flags": np.zeros((self.cfg.max_parts,), dtype=np.int32),
            "ee": np.array([0.0, 0.0], dtype=np.float32),
            "steps": 0,
            "phys_time": 0.0,
            "overtorques": 0,
            "finished": False,
            "success": False,
        }

    def get_frame_obs(self, st: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Returns (obs_feat [max_parts, 4], perm_idx [max_parts]).

        Each row corresponds to a detected part slot in RANDOMIZED frame order:
        [x_noisy, y_noisy, valid, dist_to_ee].
        Notice: `done_flags` is NEVER exposed! Processed and unprocessed parts look
        100% identical unless their (x, y) position changed!
        """
        M = self.cfg.max_parts
        n = st["n_parts"]
        # Random permutation of active parts every frame (no persistent detector track ID)
        perm_active = rng.permutation(n)
        perm = np.arange(M, dtype=np.int64)
        perm[:n] = perm_active

        obs = np.zeros((M, 4), dtype=np.float32)
        for slot_i in range(n):
            real_id = perm[slot_i]
            pos = st["pts"][real_id] + rng.normal(0.0, self.cfg.obs_noise, size=2).astype(np.float32)
            dist = float(np.linalg.norm(pos - st["ee"]))
            obs[slot_i] = [pos[0], pos[1], 1.0, dist]
        return obs, perm

    def step(self, st: dict, action_slot: int, write_slide: bool, perm: np.ndarray, rng: np.random.Generator) -> dict:
        """Execute one step.

        action_slot == max_parts -> STOP/DECLARE DONE.
        Otherwise operate on detected object at `action_slot` -> real_id = perm[action_slot].
        If `write_slide=True`, after operating, physically slide part across x-boundary
        to x_new = +0.18 + (-x_old - 0.08)*0.75 (costs +0.35 physical time overhead!).
        """
        M = self.cfg.max_parts
        st["steps"] += 1
        if action_slot >= M or st["valid"][perm[action_slot]] < 0.5:
            # STOP action
            st["finished"] = True
            n = st["n_parts"]
            all_done = bool(np.all(st["done_flags"][:n] == 1))
            no_dup = (st["overtorques"] <= self.cfg.max_overtorque)
            st["success"] = all_done and no_dup
            return st

        real_id = int(perm[action_slot])
        target_pos = st["pts"][real_id].copy()
        travel = float(np.linalg.norm(target_pos - st["ee"]))
        st["phys_time"] += 0.5 + travel  # base stamp + travel time
        st["ee"] = target_pos

        if st["done_flags"][real_id] >= 1:
            st["overtorques"] += 1
        st["done_flags"][real_id] += 1

        if write_slide:
            # Workspace-as-RAM physical write: slide part to right-side completed zone
            # Honest physical cost: extra 0.35s slide + slight placement noise
            old_x, old_y = st["pts"][real_id]
            new_x = float(np.clip(0.14 + abs(old_x) * 0.72 + rng.normal(0, 0.008), 0.10, 0.50))
            new_y = float(np.clip(old_y + rng.normal(0, 0.008), -0.40, 0.40))
            st["pts"][real_id] = [new_x, new_y]
            st["ee"] = np.array([new_x, new_y], dtype=np.float32)
            st["phys_time"] += 0.35

        return st


# ---------------------------------------------------------------------------
# Expert Trajectories (Standard In-Place vs Workspace-as-RAM)
# ---------------------------------------------------------------------------
def collect_dataset(env: IndistinguishableAssemblyEnv, n_list: list[int], eps_per_n: int,
                    use_workspace_ram: bool, rng: np.random.Generator) -> list[dict]:
    """Collect clean expert trajectories.

    In-place expert: processes parts sorted by (y, x) ascending, never moves them.
    Workspace-as-RAM expert: picks any part in input zone (x < 0.0), processes AND slides
    it to done zone (x > 0.05); once no parts remain with x < 0.0, issues STOP.
    """
    M = env.cfg.max_parts
    trajs = []
    for n in n_list:
        for _ in range(eps_per_n):
            st = env.make_episode(n, rng)
            frames_obs = []
            frames_ee = []
            frames_act = []
            # In-place expert chooses deterministic canonical spatial sweep order (top-to-bottom, left-to-right)
            # so internal memory models (GRU / Transformer) have a learnable systematic trajectory!
            order = sorted(range(n), key=lambda i: (round(float(st["pts"][i, 1]), 2), float(st["pts"][i, 0])))
            for step_idx in range(n + 1):
                obs, perm = env.get_frame_obs(st, rng)
                frames_obs.append(obs)
                frames_ee.append(st["ee"].copy())
                if step_idx == n:
                    act = M  # STOP
                    frames_act.append(act)
                    env.step(st, act, False, perm, rng)
                else:
                    if use_workspace_ram:
                        # Pick unprocessed part with smallest y among input-zone parts
                        cand_slots = [s for s in range(n) if obs[s, 0] < 0.0]
                        if not cand_slots:
                            act = M
                        else:
                            act = min(cand_slots, key=lambda s: (obs[s, 1], obs[s, 0]))
                        frames_act.append(act)
                        env.step(st, act, True, perm, rng)
                    else:
                        real_target = order[step_idx]
                        slot_target = int(np.where(perm[:n] == real_target)[0][0])
                        frames_act.append(slot_target)
                        env.step(st, slot_target, False, perm, rng)
            assert st["success"], "Expert must succeed 100%"
            trajs.append({
                "n": n,
                "obs": np.stack(frames_obs, axis=0),  # [T, M, 4]
                "ee": np.stack(frames_ee, axis=0),    # [T, 2]
                "act": np.array(frames_act, dtype=np.int64),  # [T]
            })
    return trajs


# ---------------------------------------------------------------------------
# Permutation-Equivariant Policy Architectures (All Fair Capacity, Strict FP32)
# ---------------------------------------------------------------------------
class PartEncoder(nn.Module):
    """Encodes per-part visual features + pooled global context."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.part_mlp = nn.Sequential(
            nn.Linear(6, d), nn.GELU(),
            nn.Linear(d, d), nn.GELU(),
        )
        self.ctx_proj = nn.Linear(d, d)

    def forward(self, obs: torch.Tensor, ee: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # obs: [..., M, 4], ee: [..., 2]
        M = obs.shape[-2]
        ee_exp = ee.unsqueeze(-2).expand(*obs.shape[:-2], M, 2)
        h = self.part_mlp(torch.cat([obs, ee_exp], dim=-1))  # [..., M, d]
        mask = obs[..., 2:3]  # valid flag
        pooled = (h * mask).sum(dim=-2) / (mask.sum(dim=-2).clamp(min=1.0))  # [..., d]
        return h, self.ctx_proj(pooled)


class StatelessPointerPolicy(nn.Module):
    """0-History O(1)-VRAM pointer network (used for both Stateless Markov & Workspace-as-RAM)."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.enc = PartEncoder(d)
        self.score_part = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))
        self.score_stop = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward_seq(self, obs: torch.Tensor, ee: torch.Tensor) -> torch.Tensor:
        # obs: [B, T, M, 4], ee: [B, T, 2] -> logits [B, T, M+1]
        h, g = self.enc(obs, ee)
        M = h.shape[-2]
        g_exp = g.unsqueeze(-2).expand_as(h)
        p_logits = self.score_part(torch.cat([h, g_exp], dim=-1)).squeeze(-1)  # [B, T, M]
        # Mask invalid slots
        valid = obs[..., 2] > 0.5
        p_logits = p_logits.masked_fill(~valid, -1e9)
        s_logit = self.score_stop(g)  # [B, T, 1]
        return torch.cat([p_logits, s_logit], dim=-1)


class GRUMemoryPolicy(nn.Module):
    """Internal recurrent memory policy (O(1) state vector, fixed bottleneck capacity)."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.enc = PartEncoder(d)
        self.gru = nn.GRU(d + 2, d, num_layers=2, batch_first=True)
        self.score_part = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))
        self.score_stop = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))

    def forward_seq(self, obs: torch.Tensor, ee: torch.Tensor,
                    reset_step: int | None = None) -> torch.Tensor:
        h, g = self.enc(obs, ee)  # [B, T, M, d], [B, T, d]
        B, T, M, d = h.shape
        gru_in = torch.cat([g, ee], dim=-1)
        if reset_step is None or reset_step >= T:
            mem, _ = self.gru(gru_in)
        else:
            # Simulate mid-episode internal memory wipe!
            mem1, _ = self.gru(gru_in[:, :reset_step])
            mem2, _ = self.gru(gru_in[:, reset_step:])
            mem = torch.cat([mem1, mem2], dim=1)
        mem_exp = mem.unsqueeze(-2).expand_as(h)
        p_logits = self.score_part(torch.cat([h, mem_exp], dim=-1)).squeeze(-1)
        valid = obs[..., 2] > 0.5
        p_logits = p_logits.masked_fill(~valid, -1e9)
        s_logit = self.score_stop(torch.cat([g, mem], dim=-1))
        return torch.cat([p_logits, s_logit], dim=-1)


class CausalTransformerMemoryPolicy(nn.Module):
    """Internal Transformer KV-cache policy (supports sliding window K or full history)."""

    def __init__(self, d: int = 128, nhead: int = 4, num_layers: int = 2, window_k: int | None = None):
        super().__init__()
        self.window_k = window_k
        self.enc = PartEncoder(d)
        self.in_proj = nn.Linear(d + 2, d)
        self.pos_emb = nn.Embedding(64, d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=d * 2, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.score_part = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))
        self.score_stop = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))

    def _build_mask(self, T: int, device: torch.device, reset_step: int | None = None) -> torch.Tensor:
        # True = masked out
        i = torch.arange(T, device=device).unsqueeze(1)
        j = torch.arange(T, device=device).unsqueeze(0)
        mask = j > i  # causal
        if self.window_k is not None:
            mask = mask | ((i - j) >= self.window_k)
        if reset_step is not None:
            # Steps >= reset_step cannot attend to steps < reset_step (context wipe)
            mask = mask | ((i >= reset_step) & (j < reset_step))
        return mask

    def forward_seq(self, obs: torch.Tensor, ee: torch.Tensor,
                    reset_step: int | None = None) -> torch.Tensor:
        h, g = self.enc(obs, ee)
        B, T, M, d = h.shape
        pos_ids = torch.arange(T, device=obs.device).clamp(max=63)
        x = self.in_proj(torch.cat([g, ee], dim=-1)) + self.pos_emb(pos_ids).unsqueeze(0)
        mask = self._build_mask(T, obs.device, reset_step=reset_step)
        mem = self.tr(x, mask=mask)
        mem_exp = mem.unsqueeze(-2).expand_as(h)
        p_logits = self.score_part(torch.cat([h, mem_exp], dim=-1)).squeeze(-1)
        valid = obs[..., 2] > 0.5
        p_logits = p_logits.masked_fill(~valid, -1e9)
        s_logit = self.score_stop(torch.cat([g, mem], dim=-1))
        return torch.cat([p_logits, s_logit], dim=-1)


def pad_batch(trajs: list[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(trajs)
    Tmax = max(t["obs"].shape[0] for t in trajs)
    M = trajs[0]["obs"].shape[1]
    obs = np.zeros((B, Tmax, M, 4), dtype=np.float32)
    ee = np.zeros((B, Tmax, 2), dtype=np.float32)
    act = np.full((B, Tmax), -100, dtype=np.int64)
    tmask = np.zeros((B, Tmax), dtype=np.float32)
    for bi, tr in enumerate(trajs):
        T = tr["obs"].shape[0]
        obs[bi, :T] = tr["obs"]
        ee[bi, :T] = tr["ee"]
        act[bi, :T] = tr["act"]
        tmask[bi, :T] = 1.0
    return (
        torch.from_numpy(obs).to(device),
        torch.from_numpy(ee).to(device),
        torch.from_numpy(act).to(device),
        torch.from_numpy(tmask).to(device),
    )


def train_model(model: nn.Module, trajs: list[dict], device: torch.device, epochs: int = 35, bs: int = 64) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = len(trajs)
    model.train()
    for _ in range(epochs):
        perm = np.random.permutation(N)
        for i in range(0, N, bs):
            batch = [trajs[j] for j in perm[i : i + bs]]
            obs, ee, act, _ = pad_batch(batch, device)
            logits = model.forward_seq(obs, ee)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), act.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()


@torch.no_grad()
def eval_policy(
    model: nn.Module,
    env: IndistinguishableAssemblyEnv,
    n_parts: int,
    eval_eps: int,
    use_workspace_ram: bool,
    seed: int,
    device: torch.device,
    interrupt_mid: bool = False,
) -> dict:
    """Closed-loop evaluation with Paired CRN initial placements."""
    rng = np.random.default_rng(seed)
    M = env.cfg.max_parts
    max_steps = n_parts + 4
    successes = 0
    phys_times = []
    overtorques = []
    reset_step = (n_parts // 2) if interrupt_mid else None

    for _ in range(eval_eps):
        st = env.make_episode(n_parts, rng)
        hist_obs = []
        hist_ee = []
        for t in range(max_steps):
            obs, perm = env.get_frame_obs(st, rng)
            hist_obs.append(obs)
            hist_ee.append(st["ee"].copy())
            obs_t = torch.from_numpy(np.stack(hist_obs, axis=0)[None]).to(device)
            ee_t = torch.from_numpy(np.stack(hist_ee, axis=0)[None]).to(device)
            if isinstance(model, StatelessPointerPolicy):
                logits = model.forward_seq(obs_t[:, -1:], ee_t[:, -1:])[0, -1]
            else:
                logits = model.forward_seq(obs_t, ee_t, reset_step=reset_step)[0, -1]
            act = int(torch.argmax(logits).item())
            env.step(st, act, use_workspace_ram, perm, rng)
            if st["finished"]:
                break
        if st["success"]:
            successes += 1
        phys_times.append(st["phys_time"])
        overtorques.append(st["overtorques"])

    return {
        "sr": round(successes / eval_eps, 4),
        "mean_phys_time": round(float(np.mean(phys_times)), 3),
        "mean_overtorque": round(float(np.mean(overtorques)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--demos_per_n", type=int, default=300)
    ap.add_argument("--eval_eps", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WILD-06 Workspace-as-RAM Pilot] device={device}", flush=True)

    env = IndistinguishableAssemblyEnv(TaskCfg())
    train_ns = [2, 4, 6]
    eval_ns = [2, 4, 6, 8, 12]  # 8 and 12 are OOD horizon length extrapolation!
    methods = [
        ("stateless_markov", False, lambda: StatelessPointerPolicy(d=128)),
        ("sliding_win_k4", False, lambda: CausalTransformerMemoryPolicy(d=128, window_k=4)),
        ("gru_internal_mem", False, lambda: GRUMemoryPolicy(d=128)),
        ("full_attn_kv_mem", False, lambda: CausalTransformerMemoryPolicy(d=128, window_k=None)),
        ("workspace_as_ram_ours", True, lambda: StatelessPointerPolicy(d=128)),
    ]

    raw_clean = {str(n): {m[0]: [] for m in methods} for n in eval_ns}
    raw_time = {str(n): {m[0]: [] for m in methods} for n in eval_ns}
    raw_interrupt = {str(n): {m[0]: [] for m in methods} for n in [4, 6, 8]}

    for s in range(args.seeds):
        torch.manual_seed(200 + s * 31)
        np.random.seed(200 + s * 31)
        rng_in = np.random.default_rng(200 + s * 31)
        rng_ram = np.random.default_rng(200 + s * 31)  # paired initial placements!

        ds_inplace = collect_dataset(env, train_ns, args.demos_per_n, False, rng_in)
        ds_ram = collect_dataset(env, train_ns, args.demos_per_n, True, rng_ram)

        for name, use_ram, ctor in methods:
            model = ctor().to(device)
            ds = ds_ram if use_ram else ds_inplace
            train_model(model, ds, device, epochs=args.epochs)

            for n in eval_ns:
                res = eval_policy(
                    model, env, n, args.eval_eps, use_ram,
                    seed=9000 + s * 97 + n * 13, device=device, interrupt_mid=False
                )
                raw_clean[str(n)][name].append(res["sr"])
                raw_time[str(n)][name].append(res["mean_phys_time"])

            for n in [4, 6, 8]:
                res_int = eval_policy(
                    model, env, n, args.eval_eps, use_ram,
                    seed=19000 + s * 97 + n * 13, device=device, interrupt_mid=True
                )
                raw_interrupt[str(n)][name].append(res_int["sr"])

        print(f"  [seed {s+1}/{args.seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    # Aggregate stats
    summary_clean = {}
    for nk, mdict in raw_clean.items():
        summary_clean[nk] = {}
        for mn, vals in mdict.items():
            summary_clean[nk][mn] = {
                "sr_mean": round(float(np.mean(vals)), 4),
                "sr_std": round(float(np.std(vals)), 4),
                "time_mean": round(float(np.mean(raw_time[nk][mn])), 3),
            }

    summary_int = {}
    for nk, mdict in raw_interrupt.items():
        summary_int[nk] = {
            mn: {"sr_mean": round(float(np.mean(vals)), 4), "sr_std": round(float(np.std(vals)), 4)}
            for mn, vals in mdict.items()
        }

    # Theoretical/actual inference state memory per step
    state_mem = {
        "stateless_markov": "O(1) · 0 B history",
        "sliding_win_k4": "O(K=4) · fixed 4-frame KV",
        "gru_internal_mem": "O(1) · 2x128 FP32 hidden (1 KB)",
        "full_attn_kv_mem": "O(T) · grows linearly with horizon T",
        "workspace_as_ram_ours": "O(1) · 0 B history (state stored in physical workspace)",
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    elapsed = round(time.time() - t0, 1)
    payload = {
        "idea": "WILD-06",
        "title": "Workspace-as-RAM: Externalizing Long-Horizon Policy Memory to Physical Space",
        "device": str(device),
        "elapsed_s": elapsed,
        "train_ns": train_ns,
        "eval_ns": eval_ns,
        "seeds": args.seeds,
        "eval_eps": args.eval_eps,
        "state_mem": state_mem,
        "clean": summary_clean,
        "interrupted": summary_int,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean Chinese summary.md
    lines = [
        "# WILD-06 先导 Pilot 报告：桌面即显存（Workspace-as-RAM：零长上下文的物理外部记忆）",
        "",
        f"- **设备与耗时**：`{device}` · 总耗时 `{elapsed}s` · 训练长度 `N ∈ {{2, 4, 6}}` → 测试覆盖内分布 `{2,4,6}` + **外推超长程 OOD `N ∈ {{8, 12}}`** · `{args.seeds}` seeds × `{args.eval_eps}` Paired CRN eps",
        "- **严格设定**：视觉外观 100% 不可区分 + 每帧检测框随机打乱无持久 Track ID；重复加工即过扭失败；严格 FP32；诚实记录物理移位带来的执行耗时增量。",
        "",
        "## 一、长程扩展曲线（内分布 `N=2,4,6` + OOD 超长程 `N=8,12`）",
        "",
        "| 零件数 `N` | `stateless_markov` (0历史无外存) | `sliding_win_k4` (滑窗K=4) | `gru_internal_mem` (GRU隐状态) | `full_attn_kv_mem` (全历史Attn) | **`workspace_as_ram (Ours, 0历史)`** | 物理时间代价 (`Ours / FullAttn`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n in eval_ns:
        r = summary_clean[str(n)]
        tag = " (OOD)" if n > 6 else ""
        t_ours = r["workspace_as_ram_ours"]["time_mean"]
        t_base = max(r["full_attn_kv_mem"]["time_mean"], 1e-6)
        ratio = (t_ours - t_base) / t_base * 100.0
        lines.append(
            f"| `N={n}{tag}` | {r['stateless_markov']['sr_mean']*100:.1f}% | {r['sliding_win_k4']['sr_mean']*100:.1f}% "
            f"| {r['gru_internal_mem']['sr_mean']*100:.1f}% | {r['full_attn_kv_mem']['sr_mean']*100:.1f}% "
            f"| **{r['workspace_as_ram_ours']['sr_mean']*100:.1f}±{r['workspace_as_ram_ours']['sr_std']*100:.1f}%** "
            f"| `+{ratio:.1f}%` ({t_ours:.2f}s vs {t_base:.2f}s) |"
        )

    lines += [
        "",
        "## 二、中途上下文清空 / 记忆中断抗毁测试（模拟人类暂停或相机重启，步骤 `N/2` 清空内部隐状态）",
        "",
        "| 零件数 `N` | `sliding_win_k4` | `gru_internal_mem` | `full_attn_kv_mem` | **`workspace_as_ram (Ours)`** |",
        "|---|---:|---:|---:|---:|",
    ]
    for n in [4, 6, 8]:
        r = summary_int[str(n)]
        lines.append(
            f"| `N={n}` (中途清零) | {r['sliding_win_k4']['sr_mean']*100:.1f}% | {r['gru_internal_mem']['sr_mean']*100:.1f}% "
            f"| {r['full_attn_kv_mem']['sr_mean']*100:.1f}% "
            f"| **{r['workspace_as_ram_ours']['sr_mean']*100:.1f}±{r['workspace_as_ram_ours']['sr_std']*100:.1f}%** |"
        )

    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[WILD-06 Pilot] DONE in {elapsed}s -> {out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
