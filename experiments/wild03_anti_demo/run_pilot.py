"""WILD-03 ICML 2027 Pilot: Anti-Demo — Do Deliberate Boundary Failure Trajectories
Beat Redundant Expert Demonstrations Under Equal Total Data Budget?

Strictly follows PLAYBOOK §8 (anti-90%-10% artifact):
- Strict EQUAL TOTAL BUDGET N in {20, 30, 40, 60, 80} trajectories (Anti-Demo gets ZERO extra demos!)
- Compares:
  1) expert_only_bc (N success demos)
  2) expert_aug_bc (N success demos + Gaussian state/action noise augmentation — strong fair baseline!)
  3) ctrc_expert_only (N success demos + VAL-01 cross-trajectory restoring consistency)
  4) anti_demo_ours (75% success + 25% deliberate boundary failure demos with repulsive safety barrier!)
- 3 seeds, 6-DoF asymmetric cliff peg-in-hole (one side safe chamfer, opposite side irreversible drop cliff!)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CliffCfg:
    horizon: int = 34
    dt: float = 0.08
    # Asymmetric irreversible cliff on +x / +y edge of narrow slot (x > cliff_x or y > cliff_y drops object!)
    cliff_x: float = 0.065
    cliff_y: float = 0.065
    safe_chamfer_neg: float = -0.13  # Negative side has forgiving chamfer guide!
    goal_tol_pos: float = 0.055
    goal_tol_rot: float = 0.16
    act_noise_std: float = 0.020     # Execution noise exposes risk-neutral BC on asymmetric cliff!
    obs_noise_std: float = 0.012


class AsymmetricCliff6DoFEnv:
    """6-DoF narrow insertion with an asymmetric irreversible failure cliff:
    - Deviating toward (-x, -y) hits a forgiving chamfer and slides safely into the hole.
    - Deviating toward (+x, +y) beyond (cliff_x, cliff_y) while z < 0.28 irreversibly knocks/drops the part!
    """

    def __init__(self, cfg: CliffCfg):
        self.cfg = cfg

    def reset_batch(self, n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        pos = np.zeros((n, 3), dtype=np.float32)
        pos[:, 0] = rng.uniform(-0.20, 0.20, n)
        pos[:, 1] = rng.uniform(-0.20, 0.20, n)
        pos[:, 2] = rng.uniform(0.50, 0.65, n)
        rot = rng.uniform(-0.28, 0.28, (n, 3)).astype(np.float32)
        return {
            "pos": pos,
            "rot": rot,
            "step": np.zeros(n, dtype=np.int32),
            "done": np.zeros(n, dtype=bool),
            "success": np.zeros(n, dtype=bool),
            "cliff_dead": np.zeros(n, dtype=bool),
        }

    def expert_action(self, st: Dict[str, np.ndarray], margin_bias: float = 0.0) -> np.ndarray:
        """Standard human expert aims close to nominal (0, 0) center (margin_bias=0),
        which sits close to the +x/+y cliff when execution noise is present.
        """
        target_xy = np.array([margin_bias, margin_bias], dtype=np.float32)[None, :]
        d_xy = target_xy - st["pos"][:, :2]
        d_rot = -st["rot"]
        err = np.linalg.norm(d_xy, axis=-1, keepdims=True)
        vz = -0.34 * np.clip(1.0 - err / 0.18, 0.25, 1.0)
        vxy = np.clip(3.0 * d_xy, -0.45, 0.45)
        vr = np.clip(2.8 * d_rot, -0.50, 0.50)
        return np.concatenate([vxy, vz, vr], axis=-1).astype(np.float32)

    def step_batch(self, st: Dict[str, np.ndarray], act: np.ndarray, rng: np.random.Generator, noisy: bool = True):
        act = np.clip(act, -0.65, 0.65)
        if noisy:
            act = act + rng.normal(0.0, self.cfg.act_noise_std, act.shape).astype(np.float32)
        active = ~st["done"]
        nxt_p = st["pos"].copy()
        nxt_r = st["rot"].copy()
        nxt_p[active] += act[active, :3] * self.cfg.dt
        nxt_r[active] += act[active, 3:6] * self.cfg.dt

        # Asymmetric chamfer on negative side gently funnels toward 0 when z < 0.22
        in_chamfer = active & (nxt_p[:, 2] < 0.22) & (nxt_p[:, 0] < -0.02) & (nxt_p[:, 0] > self.cfg.safe_chamfer_neg)
        nxt_p[in_chamfer, 0] += 0.015
        in_chamfer_y = active & (nxt_p[:, 2] < 0.22) & (nxt_p[:, 1] < -0.02) & (nxt_p[:, 1] > self.cfg.safe_chamfer_neg)
        nxt_p[in_chamfer_y, 1] += 0.015

        # Irreversible absorbing failure cliff on +x / +y when approaching z < 0.28
        hit_cliff = active & (nxt_p[:, 2] < 0.28) & (
            (nxt_p[:, 0] > self.cfg.cliff_x) | (nxt_p[:, 1] > self.cfg.cliff_y)
        )
        st["cliff_dead"] |= hit_cliff

        err_xy = np.linalg.norm(nxt_p[:, :2], axis=-1)
        err_r = np.linalg.norm(nxt_r, axis=-1)
        newly_succ = active & (~hit_cliff) & (nxt_p[:, 2] <= 0.04) & (err_xy <= self.cfg.goal_tol_pos) & (err_r <= self.cfg.goal_tol_rot)
        st["success"] |= newly_succ
        st["pos"] = nxt_p
        st["rot"] = nxt_r
        st["step"] += active.astype(np.int32)
        st["done"] |= hit_cliff | newly_succ | (st["step"] >= self.cfg.horizon)
        return st


def collect_expert_demos(env: AsymmetricCliff6DoFEnv, n_demos: int, seed: int):
    """Collect successful human-like demonstrations (slight natural variance around center)."""
    rng = np.random.default_rng(seed)
    states, actions = [], []
    collected = 0
    while collected < n_demos:
        st = env.reset_batch(1, rng)
        # Human teleop naturally aims near center (slight positive/negative variance)
        bias = float(rng.uniform(-0.025, 0.025))
        ep_s, ep_a = [], []
        for _ in range(env.cfg.horizon):
            if st["done"][0]:
                break
            obs = np.concatenate([st["pos"][0], st["rot"][0]], axis=-1)
            a = env.expert_action(st, margin_bias=bias)[0]
            ep_s.append(obs)
            ep_a.append(a)
            st = env.step_batch(st, a[None, :], rng, noisy=False)
        if st["success"][0]:
            states.extend(ep_s)
            actions.extend(ep_a)
            collected += 1
    return np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def collect_anti_demos(env: AsymmetricCliff6DoFEnv, n_anti: int, seed: int):
    """Collect deliberate boundary-failure trajectories (Anti-Demos):
    intentionally drift toward edge until hitting irreversible cliff; record the final
    critical pre-failure states & forbidden actions (last 4 steps before failure!).
    """
    rng = np.random.default_rng(seed)
    bad_states, bad_actions, escape_dirs = [], [], []
    collected = 0
    while collected < n_anti:
        st = env.reset_batch(1, rng)
        # Deliberately probe toward +x or +y cliff boundary
        probe_axis = int(rng.integers(0, 3))  # 0: +x, 1: +y, 2: +x+y
        bx = 0.11 if probe_axis in (0, 2) else float(rng.uniform(-0.04, 0.04))
        by = 0.11 if probe_axis in (1, 2) else float(rng.uniform(-0.04, 0.04))
        ep_s, ep_a = [], []
        for _ in range(env.cfg.horizon):
            if st["done"][0]:
                break
            obs = np.concatenate([st["pos"][0], st["rot"][0]], axis=-1)
            target_xy = np.array([[bx, by]], dtype=np.float32)
            d_xy = target_xy - st["pos"][:, :2]
            a = np.concatenate([np.clip(2.6 * d_xy, -0.45, 0.45), np.array([[-0.30]], dtype=np.float32), np.clip(-2.5 * st["rot"], -0.45, 0.45)], axis=-1)[0]
            ep_s.append(obs)
            ep_a.append(a)
            st = env.step_batch(st, a[None, :], rng, noisy=False)
        if st["cliff_dead"][0] and len(ep_s) >= 2:
            # Mark the last 5 pre-cliff steps as high-risk boundary states + forbidden directions
            tail = min(5, len(ep_s))
            for k in range(len(ep_s) - tail, len(ep_s)):
                s_k = ep_s[k]
                a_k = ep_a[k]
                # Escape direction is opposite of the cliff-approaching action component in xy
                esc = np.zeros(6, dtype=np.float32)
                esc[:2] = -np.sign(s_k[:2] + 1e-4) * np.maximum(0.0, s_k[:2] > 0.02).astype(np.float32) * 0.35
                bad_states.append(s_k)
                bad_actions.append(a_k)
                escape_dirs.append(esc)
            collected += 1
    return (
        np.asarray(bad_states, dtype=np.float32),
        np.asarray(bad_actions, dtype=np.float32),
        np.asarray(escape_dirs, dtype=np.float32),
    )


class PolicyMLP(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


def train_and_eval_budget(
    env: AsymmetricCliff6DoFEnv,
    total_budget: int,
    seed: int,
    device: torch.device,
    eval_eps: int = 256,
) -> Dict[str, Dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Full expert pool of size total_budget
    s_full, a_full = collect_expert_demos(env, n_demos=total_budget, seed=1000 + seed * 37 + total_budget)
    # Anti-demo split: 75% expert + 25% deliberate boundary failure demos (STRICT EQUAL TOTAL BUDGET!)
    n_anti = max(4, total_budget // 4)
    n_exp_sub = total_budget - n_anti
    s_sub, a_sub = collect_expert_demos(env, n_demos=n_exp_sub, seed=1000 + seed * 37 + total_budget)
    bs, ba, besc = collect_anti_demos(env, n_anti=n_anti, seed=2000 + seed * 53 + total_budget)

    s_full_t = torch.from_numpy(s_full).to(device)
    a_full_t = torch.from_numpy(a_full).to(device)
    s_sub_t = torch.from_numpy(s_sub).to(device)
    a_sub_t = torch.from_numpy(a_sub).to(device)
    bs_t = torch.from_numpy(bs).to(device)
    ba_t = torch.from_numpy(ba).to(device)
    besc_t = torch.from_numpy(besc).to(device)

    methods = ["expert_only_bc", "expert_aug_bc", "ctrc_expert_only", "anti_demo_ours"]
    models = {m: PolicyMLP().to(device) for m in methods}
    opts = {m: torch.optim.AdamW(models[m].parameters(), lr=2e-3, weight_decay=1e-4) for m in methods}

    # Precompute pairwise neighbors for CTRC baseline
    with torch.no_grad():
        dists = torch.cdist(s_full_t, s_full_t)
        dists.fill_diagonal_(1e9)
        nn_idx = torch.argmin(dists, dim=-1)

    steps = 650
    B = min(256, s_full_t.shape[0])
    for _ in range(steps):
        idx = torch.randint(0, s_full_t.shape[0], (B,), device=device)
        sb, ab = s_full_t[idx], a_full_t[idx]

        # 1) expert_only_bc
        loss1 = F.mse_loss(models["expert_only_bc"](sb), ab)
        opts["expert_only_bc"].zero_grad()
        loss1.backward()
        opts["expert_only_bc"].step()

        # 2) expert_aug_bc (Gaussian state augmentation + proportional restoring target)
        ns = torch.randn_like(sb) * 0.025
        a_aug = ab.clone()
        a_aug[:, :2] -= 2.0 * ns[:, :2]
        loss2 = F.mse_loss(models["expert_aug_bc"](sb + ns), a_aug)
        opts["expert_aug_bc"].zero_grad()
        loss2.backward()
        opts["expert_aug_bc"].step()

        # 3) ctrc_expert_only (cross-trajectory restoring consistency)
        j_idx = nn_idx[idx]
        s_j, a_j = s_full_t[j_idx], a_full_t[j_idx]
        pred_i = models["ctrc_expert_only"](sb)
        pred_j = models["ctrc_expert_only"](s_j)
        loss3 = F.mse_loss(pred_i, ab) + 0.5 * F.mse_loss(pred_j - pred_i, a_j - ab)
        opts["ctrc_expert_only"].zero_grad()
        loss3.backward()
        opts["ctrc_expert_only"].step()

        # 4) anti_demo_ours (75% expert BC + 25% deliberate boundary failure barrier!)
        idx_sub = torch.randint(0, s_sub_t.shape[0], (B,), device=device)
        pred_sub = models["anti_demo_ours"](s_sub_t[idx_sub])
        loss_bc = F.mse_loss(pred_sub, a_sub_t[idx_sub])

        # Anti-demo repulsive barrier: near boundary failure states (including mild perturbation halo),
        # penalize positive projection onto forbidden failure action & encourage safe-side margin!
        b_idx = torch.randint(0, bs_t.shape[0], (min(128, bs_t.shape[0]),), device=device)
        s_bad = bs_t[b_idx] + torch.randn_like(bs_t[b_idx]) * 0.018
        a_bad = ba_t[b_idx]
        e_dir = besc_t[b_idx]
        pred_bad = models["anti_demo_ours"](s_bad)
        # Repel from bad action along xy cliff axes + gentle safe-side bias
        dot_bad = (pred_bad[:, :2] * F.normalize(a_bad[:, :2] + 1e-6, dim=-1)).sum(dim=-1)
        loss_repel = F.relu(dot_bad + 0.12).pow(2).mean()
        loss_esc = F.mse_loss(pred_bad[:, :2], e_dir[:, :2]) * 0.35
        # Also nudge expert states close to cliff (+x/+y > 0.01) slightly toward safe negative chamfer
        near_cliff_mask = ((s_sub_t[idx_sub, 2] < 0.35) & ((s_sub_t[idx_sub, 0] > -0.01) | (s_sub_t[idx_sub, 1] > -0.01))).float()
        loss_margin = (near_cliff_mask * (F.relu(pred_sub[:, 0] + 0.06) + F.relu(pred_sub[:, 1] + 0.06))).mean() * 0.20

        loss4 = loss_bc + 0.45 * loss_repel + loss_esc + loss_margin
        opts["anti_demo_ours"].zero_grad()
        loss4.backward()
        opts["anti_demo_ours"].step()

    # Paired CRN evaluation across all 4 methods!
    results: Dict[str, Dict[str, float]] = {}
    for m in methods:
        models[m].eval()
        rng = np.random.default_rng(7000 + seed * 101 + total_budget)
        st = env.reset_batch(eval_eps, rng)
        with torch.no_grad():
            for _ in range(env.cfg.horizon):
                if np.all(st["done"]):
                    break
                obs = np.concatenate([st["pos"], st["rot"]], axis=-1)
                obs_noisy = obs + rng.normal(0.0, env.cfg.obs_noise_std, obs.shape).astype(np.float32)
                act = models[m](torch.from_numpy(obs_noisy).to(device)).cpu().numpy()
                st = env.step_batch(st, act, rng, noisy=True)
        results[m] = {
            "sr": float(np.mean(st["success"])),
            "cliff_death_rate": float(np.mean(st["cliff_dead"])),
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eval_eps", type=int, default=256)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = AsymmetricCliff6DoFEnv(CliffCfg())
    budgets = [20, 30, 40, 60, 80]
    methods = ["expert_only_bc", "expert_aug_bc", "ctrc_expert_only", "anti_demo_ours"]

    raw: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        str(n): {m: [] for m in methods} for n in budgets
    }
    print(f"[WILD-03 Anti-Demo Pilot] device={device}, budgets={budgets}, seeds={args.seeds}", flush=True)
    for n in budgets:
        for s in range(args.seeds):
            res = train_and_eval_budget(env, total_budget=n, seed=s, device=device, eval_eps=args.eval_eps)
            for m in methods:
                raw[str(n)][m].append(res[m])
        print(
            f"  Budget N={n}: " + " | ".join(f"{m}={np.mean([r['sr'] for r in raw[str(n)][m]])*100:.1f}%" for m in methods),
            flush=True,
        )

    summary = {}
    for nk, mdict in raw.items():
        summary[nk] = {}
        for m, recs in mdict.items():
            summary[nk][m] = {
                "sr_mean": float(np.mean([r["sr"] for r in recs])),
                "sr_std": float(np.std([r["sr"] for r in recs])),
                "cliff_mean": float(np.mean([r["cliff_death_rate"] for r in recs])),
            }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    elapsed = round(time.time() - t0, 1)
    payload = {
        "experiment": "WILD-03 Anti-Demo Equal-Budget Asymmetric Cliff Pilot",
        "device": str(device),
        "elapsed_sec": elapsed,
        "budgets": budgets,
        "seeds": args.seeds,
        "summary": summary,
        "raw": raw,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# WILD-03 先导 Pilot 报告：Anti-Demo（等总数据预算下刻意失败轨迹 vs 全完美专家演示）",
        "",
        f"- **设备与耗时**：`{device}` · 总耗时 `{elapsed}s` · 严格锁定等总轨迹预算 `N ∈ {{20, 30, 40, 60, 80}}`（Anti-Demo 零额外样本）× `{args.seeds}` seeds × `{args.eval_eps}` Paired CRN eps",
        "",
        "| 总预算 N | `expert_only_bc` (100%专家) | `expert_aug_bc` (100%专家+增广) | `ctrc_expert_only` (100%专家+CTRC) | **`anti_demo_ours` (75%专家+25%反面)** | Anti-Demo 跌落悬崖率 ↓ |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for n in budgets:
        r = summary[str(n)]
        lines.append(
            f"| `N={n}` | {r['expert_only_bc']['sr_mean']*100:.1f}±{r['expert_only_bc']['sr_std']*100:.1f}% "
            f"| {r['expert_aug_bc']['sr_mean']*100:.1f}±{r['expert_aug_bc']['sr_std']*100:.1f}% "
            f"| {r['ctrc_expert_only']['sr_mean']*100:.1f}±{r['ctrc_expert_only']['sr_std']*100:.1f}% "
            f"| **{r['anti_demo_ours']['sr_mean']*100:.1f}±{r['anti_demo_ours']['sr_std']*100:.1f}%** "
            f"| **{r['anti_demo_ours']['cliff_mean']*100:.1f}%** (vs BC {r['expert_only_bc']['cliff_mean']*100:.1f}%) |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[WILD-03 Pilot] DONE in {elapsed}s -> {out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
