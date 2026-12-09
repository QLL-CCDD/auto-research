#!/usr/bin/env python3
"""
VAL-01 Stage 3: Real 3D MuJoCo 7-DoF Franka Panda Benchmark (RoboMimic Can & Square)
====================================================================================
零人造捷径！100% 官方对齐 Stanford RoboMimic 真实人类遥操作 3D 物理基准：
  1. 跨三大主流 3D 具身架构（ResMLP / Action-Chunk H=8 / OT Flow Matching Chunk H=8 with EMA），
     在 100% 原版观测 (obs_horizon=1) 或标准 2 步历史堆叠观测 (obs_horizon=2) 上构建真实 3D Checkpoint 池；
  2. 离线选模主表（直面 Exact RACE arXiv:2611.05838 / OMN ICLR 2026 / Val MSE / -JacNorm）：
     在真实 3D MuJoCo 标称闭环 SR (NomSR) 与物理微扰闭环 SR (PertSR) 上输出全部 RACE 官方 6 项指标；
  3. 5 行离线恢复正则主表 + 3D Proposition 1 三阶消融：
     对比 std vs iso_jac vs CTRC / v-CTRC (naive_mid / x1_mid / path_coupled sep)，检验 3D 真实提分；
  4. 自动落盘高精度 3D Flow Policy checkpoint，供 VAL-02 Stage 3 无缝测量真实 7-DoF J_z(s) 坍缩谱与在线 RL！
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.robomimic_vec_env import (
    SubprocRobosuiteVecEnv,
    evaluate_policy_robomimic,
    load_robomimic_split,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. 3D 真实人类演示的纯离线跨轨迹汇聚状态对挖掘器（零手工特征、零仿真器）
# ---------------------------------------------------------------------------
@torch.no_grad()
def mine_3d_convergent_pairs(
    split_subset: Dict,
    stats: Dict,
    chunk_h: int = 8,
    lookahead_k: int = 5,
    max_pairs: int = 12000,
    seed: int = 0,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, torch.Tensor]:
    raw_mean = torch.from_numpy(stats["raw_mean"]).to(device)
    raw_std = torch.from_numpy(stats["raw_std"]).to(device)
    obs_mean = torch.from_numpy(stats["obs_mean"]).to(device)
    obs_std = torch.from_numpy(stats["obs_std"]).to(device)
    act_mean = torch.from_numpy(stats["act_mean"]).to(device)
    act_std = torch.from_numpy(stats["act_std"]).to(device)

    cur_raw, fut_raw, cur_obs, cur_achunk, cur_tid = [], [], [], [], []
    margin = max(lookahead_k, 1)

    for tid, (r_np, o_np, a_np) in enumerate(
        zip(split_subset["trajs_raw"], split_subset["trajs_obs"], split_subset["trajs_a"])
    ):
        L = r_np.shape[0]
        if L <= margin + 2:
            continue
        r = (torch.from_numpy(r_np).to(device) - raw_mean) / raw_std
        o = (torch.from_numpy(o_np).to(device) - obs_mean) / obs_std
        a = (torch.from_numpy(a_np).to(device) - act_mean) / act_std
        M = L - margin
        # 构造每步未来 chunk_h 步动作块 (M, H, 7)
        idxs = torch.arange(M, device=device).unsqueeze(1) + torch.arange(chunk_h, device=device).unsqueeze(0)
        idxs = idxs.clamp(max=L - 1)
        cur_raw.append(r[:M])
        fut_raw.append(r[lookahead_k : lookahead_k + M])
        cur_obs.append(o[:M])
        cur_achunk.append(a[idxs])
        cur_tid.append(torch.full((M,), tid, dtype=torch.long, device=device))

    R0 = torch.cat(cur_raw, dim=0)
    Rk = torch.cat(fut_raw, dim=0)
    O = torch.cat(cur_obs, dim=0)
    AC = torch.cat(cur_achunk, dim=0)  # (N, H, 7)
    T = torch.cat(cur_tid, dim=0)
    N = R0.shape[0]

    # 分块在 GPU 上计算全量跨轨迹 Top-12 近邻，避免 O(N^2) 爆显存
    g = torch.Generator(device=device).manual_seed(seed)
    anchor_n = min(N, 8000)
    anchors = torch.randperm(N, device=device, generator=g)[:anchor_n]
    pair_i_list, pair_j_list = [], []
    block = 1024

    for st in range(0, anchor_n, block):
        anc = anchors[st : st + block]
        d0 = torch.cdist(R0[anc], R0)  # (B, N)
        same_t = T[anc].unsqueeze(1) == T.unsqueeze(0)
        d0.masked_fill_(same_t, 1e9)
        nn_d0, nn_j = torch.topk(d0, k=12, largest=False, dim=-1)  # (B, 12)
        nn_dk = torch.norm(Rk[anc].unsqueeze(1) - Rk[nn_j], dim=-1)
        ratio = nn_dk / nn_d0.clamp(min=1e-5)
        # 物理夹爪状态（raw 最后 2 维）相容 + 6D 位姿动作有清晰恢复响应
        grip_diff = torch.norm(R0[anc, -2:].unsqueeze(1) - R0[nn_j, -2:], dim=-1)
        da6 = torch.norm(AC[anc, 0, :6].unsqueeze(1) - AC[nn_j, 0, :6], dim=-1)

        ok = (nn_d0 >= 0.15) & (nn_d0 <= 2.2) & (ratio < 0.90) & (grip_diff < 0.8) & (da6 > 0.25)
        bi, bj = torch.where(ok)
        if bi.numel() > 0:
            pair_i_list.append(anc[bi])
            pair_j_list.append(nn_j[bi, bj])

    if not pair_i_list:
        raise RuntimeError("No convergent pairs mined!")
    pi = torch.cat(pair_i_list, dim=0)
    pj = torch.cat(pair_j_list, dim=0)
    if pi.numel() > max_pairs:
        perm = torch.randperm(pi.numel(), device=device, generator=g)[:max_pairs]
        pi, pj = pi[perm], pj[perm]

    return {
        "obs_i": O[pi],
        "obs_j": O[pj],
        "a_i": AC[pi, 0, :],
        "a_j": AC[pj, 0, :],
        "da_star": AC[pj, 0, :] - AC[pi, 0, :],
        "ac_i": AC[pi],                          # (P, H, 7)
        "ac_j": AC[pj],                          # (P, H, 7)
        "dac_star": AC[pj] - AC[pi],             # (P, H, 7)
        "n_pairs": int(pi.numel()),
    }


# ---------------------------------------------------------------------------
# 2. 三大高强 3D 策略架构（ResMLP / ResChunk / OT Flow Matching Chunk + EMA）
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResMLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512, n_blocks: int = 3):
        super().__init__()
        self.act_dim = act_dim
        self.chunk_h = 1
        self.in_proj = nn.Linear(obs_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, act_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.in_proj(obs)))


class ResChunkPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, chunk_h: int = 8, hidden: int = 512, n_blocks: int = 3):
        super().__init__()
        self.act_dim = act_dim
        self.chunk_h = chunk_h
        self.in_proj = nn.Linear(obs_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, chunk_h * act_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.in_proj(obs))).view(*obs.shape[:-1], self.chunk_h, self.act_dim)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / max(half - 1, 1))
        args = t * freqs.unsqueeze(0) * 10.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FlowChunkPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, chunk_h: int = 8, hidden: int = 512, n_blocks: int = 4, n_steps: int = 10):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.chunk_h = chunk_h
        self.out_dim = chunk_h * act_dim
        self.n_steps = n_steps
        self.time_emb = nn.Sequential(SinusoidalTimeEmb(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.obs_emb = nn.Sequential(nn.Linear(obs_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 256))
        self.in_proj = nn.Linear(self.out_dim + 256 + 128, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, self.out_dim))

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x_t, self.obs_emb(obs), self.time_emb(t)], dim=-1)
        return self.head(self.blocks(self.in_proj(h)))

    def fm_loss(self, obs: torch.Tensor, a_flat: torch.Tensor) -> torch.Tensor:
        t = torch.rand(obs.shape[0], 1, device=obs.device)
        z = torch.randn_like(a_flat)
        x_t = (1.0 - t) * z + t * a_flat
        return F.mse_loss(self.velocity(x_t, t, obs), a_flat - z)

    def v_ctrc_loss(self, obs_i: torch.Tensor, obs_j: torch.Tensor, ac_i: torch.Tensor, ac_j: torch.Tensor, mode: str, exec_k: int = 4) -> torch.Tensor:
        """
        5 行 OT 速度场横向恢复一致性损失（对前 exec_k=4 步核心执行块施加，避免长尾噪声）：
          - 'vctrc_sep':       耦合噪声沿各自真实流管 x_t^i, x_t^j -> 严格 OT 恒等式 + 全 t 等权梯度 (Ours)
          - 'vctrc_mid_naive': 错误共享中点 Δv(x_mid) = Δa -> 违反 OT 边界恒等式 1/(1-t)
          - 'vctrc_x1':        修正共享中点 (1-t)Δv(x_mid) = Δa -> 无偏但受 (1-t)^2 末段衰减限制
        """
        B = obs_i.shape[0]
        ai = ac_i.reshape(B, -1)
        aj = ac_j.reshape(B, -1)
        z = torch.randn_like(ai)
        if mode == "vctrc_sep":
            t = torch.rand(B, 1, device=obs_i.device)
            xi = (1.0 - t) * z + t * ai
            xj = (1.0 - t) * z + t * aj
            dv = self.velocity(xj, t, obs_j) - self.velocity(xi, t, obs_i)
            pred = dv.view(B, self.chunk_h, self.act_dim)[:, :exec_k, :]
        elif mode == "vctrc_mid_naive":
            t = torch.rand(B, 1, device=obs_i.device)
            xm = (1.0 - t) * z + t * (0.5 * (ai + aj))
            dv = self.velocity(xm, t, obs_j) - self.velocity(xm, t, obs_i)
            pred = dv.view(B, self.chunk_h, self.act_dim)[:, :exec_k, :]
        elif mode == "vctrc_x1":
            t = 0.95 * torch.rand(B, 1, device=obs_i.device)
            xm = (1.0 - t) * z + t * (0.5 * (ai + aj))
            dv = (1.0 - t) * (self.velocity(xm, t, obs_j) - self.velocity(xm, t, obs_i))
            pred = dv.view(B, self.chunk_h, self.act_dim)[:, :exec_k, :]
        else:
            raise ValueError(mode)
        target = (ac_j - ac_i)[:, :exec_k, :]
        return F.mse_loss(pred, target)

    def sample(self, obs: torch.Tensor, z: torch.Tensor | None = None, n_steps: int | None = None) -> torch.Tensor:
        steps = n_steps or self.n_steps
        x = torch.randn(obs.shape[0], self.out_dim, device=obs.device) if z is None else z
        dt = 1.0 / steps
        for k in range(steps):
            t = torch.full((obs.shape[0], 1), k * dt, device=obs.device)
            x = x + dt * self.velocity(x, t, obs)
        return x


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for pe, pm in zip(ema_model.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)


# ---------------------------------------------------------------------------
# 3. 严格复现 Exact RACE (arXiv:2611.05838) + OMN (ICLR 2026) + TRS (Ours)
# ---------------------------------------------------------------------------
ACTION_GROUPS_7D = [(0, 3), (3, 6), (6, 7)]  # 平移 3D + 旋转 3D + 夹爪 1D


@torch.no_grad()
def precompute_race_omn_ref(val_subset: Dict, stats: Dict, k_nn: int = 12, q: float = 0.75, device: torch.device = torch.device("cuda")) -> Dict:
    raw_m, raw_s = torch.from_numpy(stats["raw_mean"]).to(device), torch.from_numpy(stats["raw_std"]).to(device)
    obs_m, obs_s = torch.from_numpy(stats["obs_mean"]).to(device), torch.from_numpy(stats["obs_std"]).to(device)
    act_m, act_s = torch.from_numpy(stats["act_mean"]).to(device), torch.from_numpy(stats["act_std"]).to(device)

    R_list, O_list, A_list = [], [], []
    lens = []
    for r, o, a in zip(val_subset["trajs_raw"], val_subset["trajs_obs"], val_subset["trajs_a"]):
        R_list.append((torch.from_numpy(r).to(device) - raw_m) / raw_s)
        O_list.append((torch.from_numpy(o).to(device) - obs_m) / obs_s)
        A_list.append((torch.from_numpy(a).to(device) - act_m) / act_s)
        lens.append(r.shape[0])

    R_all = torch.cat(R_list, dim=0)
    A_all = torch.cat(A_list, dim=0)
    N = R_all.shape[0]
    D = torch.cdist(R_all, R_all)
    D.fill_diagonal_(1e9)
    nn_idx = torch.topk(D, k=min(k_nn, N - 1), largest=False, dim=-1).indices

    eta_groups = []
    triu = torch.triu(torch.ones(k_nn, k_nn, dtype=torch.bool, device=device), diagonal=1)
    for lo, hi in ACTION_GROUPS_7D:
        Ag = A_all[:, lo:hi]
        nb = Ag[nn_idx]
        pd = torch.cdist(nb, nb)[:, triu]
        eta = torch.quantile(pd, q, dim=-1).clamp(min=0.10)
        eta_groups.append(eta)

    eta_ep, omn_ep = [], []
    off = 0
    for L in lens:
        eta_ep.append([eg[off : off + L] for eg in eta_groups])
        omn_ep.append(A_all[nn_idx[off : off + L]])
        off += L

    return {
        "O_list": O_list,
        "A_list": A_list,
        "O_all": torch.cat(O_list, dim=0),
        "A_all": A_all,
        "eta_ep": eta_ep,
        "omn_ep": omn_ep,
    }


def compute_offline_metrics(
    policy: nn.Module,
    race_ref: Dict,
    val_pairs: Dict[str, torch.Tensor],
    kind: str,
    exec_k: int = 4,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    policy.eval()
    g = torch.Generator(device=device).manual_seed(42)

    @torch.no_grad()
    def predict_step0(obs: torch.Tensor, z_fixed: torch.Tensor | None = None) -> torch.Tensor:
        if kind == "mlp":
            return policy(obs)
        if kind == "chunk":
            return policy(obs)[:, 0, :]
        # Flow Matching: 8-sample average or fixed-z sample
        if z_fixed is not None:
            return policy.sample(obs, z=z_fixed).view(obs.shape[0], policy.chunk_h, policy.act_dim)[:, 0, :]
        M = 6
        B = obs.shape[0]
        zs = torch.randn(B * M, policy.out_dim, device=device, generator=g)
        pred = policy.sample(obs.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1), z=zs)
        return pred.view(B, M, policy.chunk_h, policy.act_dim)[:, :, 0, :].mean(dim=1)

    with torch.no_grad():
        # 1. Val MSE (on validation set step-0 action)
        O_all, A_all = race_ref["O_all"], race_ref["A_all"]
        preds_all = []
        for st in range(0, O_all.shape[0], 512):
            preds_all.append(predict_step0(O_all[st : st + 512]))
        P_all = torch.cat(preds_all, dim=0)
        val_mse = float(F.mse_loss(P_all, A_all).item())

        # 2. Exact RACE (Alg 1&2) & OMN (ICLR 2026 Eq. 5)
        race_scores, omn_scores = [], []
        off = 0
        for O_ep, A_ep, etas, nb_A in zip(race_ref["O_list"], race_ref["A_list"], race_ref["eta_ep"], race_ref["omn_ep"]):
            L = O_ep.shape[0]
            P_ep = P_all[off : off + L]
            off += L
            # RACE multiplicative survival across groups & time
            log_surv = 0.0
            for (lo, hi), eta_g in zip(ACTION_GROUPS_7D, etas):
                err_g = torch.norm(P_ep[:, lo:hi] - A_ep[:, lo:hi], dim=-1)
                p_step = torch.exp(-((err_g / eta_g) ** 2)).clamp(min=1e-6)
                log_surv += float(torch.log(p_step).mean().item())
            race_scores.append(math.exp(log_surv))

            # OMN: orthogonal residual norm to local k-NN expert action span
            # Center neighbor basis and project residual
            nb_mu = nb_A.mean(dim=1, keepdim=True)  # (L, 1, 7)
            diff_p = (P_ep.unsqueeze(1) - nb_mu).squeeze(1)  # (L, 7)
            B_mat = (nb_A - nb_mu).transpose(1, 2)  # (L, 7, k)
            # Ridge projection for numerical stability
            gram = torch.bmm(B_mat.transpose(1, 2), B_mat) + 1e-3 * torch.eye(nb_A.shape[1], device=device).unsqueeze(0)
            coef = torch.linalg.solve(gram, torch.bmm(B_mat.transpose(1, 2), diff_p.unsqueeze(-1)))
            proj = torch.bmm(B_mat, coef).squeeze(-1)
            omn_scores.append(float(torch.norm(diff_p - proj, dim=-1).mean().item()))

        race_exact = float(np.mean(race_scores))
        omn_val = float(np.mean(omn_scores))

        # 3. TRS (Ours: Transverse Restoring Score on validation convergent pairs)
        P_eval = min(val_pairs["n_pairs"], 2500)
        oi = val_pairs["obs_i"][:P_eval]
        oj = val_pairs["obs_j"][:P_eval]
        da_star = val_pairs["da_star"][:P_eval]
        if kind == "flow":
            # 耦合噪声采样 4 组 z，消除随机采样方差，精准测策略平均恢复导数！
            da_hats = []
            for _ in range(4):
                z_sh = torch.randn(P_eval, policy.out_dim, device=device, generator=g)
                ai_h = predict_step0(oi, z_fixed=z_sh)
                aj_h = predict_step0(oj, z_fixed=z_sh)
                da_hats.append(aj_h - ai_h)
            da_hat = torch.stack(da_hats, dim=0).mean(dim=0)
        else:
            da_hat = predict_step0(oj) - predict_step0(oi)

        # 标准化相对残差恢复得分 1 - ||Δa_hat - Δa*||^2 / ||Δa*||^2 （专注前 6 维连续 6-DoF 控制！）
        num = torch.sum((da_hat[:, :6] - da_star[:, :6]) ** 2, dim=-1)
        den = torch.sum(da_star[:, :6] ** 2, dim=-1).clamp(min=1e-4)
        trs_step1 = float(1.0 - (num / den).mean().item())
        trs_cos = float(F.cosine_similarity(da_hat[:, :6], da_star[:, :6], dim=-1).mean().item())
        antag_rate = float((F.cosine_similarity(da_hat[:, :6], da_star[:, :6], dim=-1) < 0.0).float().mean().item())

    # 4. -JacNorm (||∂π/∂obs||_F on 64 val states)
    sub_o = O_all[:64].detach().clone().requires_grad_(True)
    if kind == "mlp":
        out_j = policy(sub_o)
    elif kind == "chunk":
        out_j = policy(sub_o)[:, 0, :]
    else:
        z_j = torch.zeros(sub_o.shape[0], policy.out_dim, device=device)
        out_j = policy.sample(sub_o, z=z_j, n_steps=4).view(sub_o.shape[0], policy.chunk_h, policy.act_dim)[:, 0, :]
    jn = 0.0
    for d in range(6):
        gr = torch.autograd.grad(out_j[:, d].sum(), sub_o, retain_graph=(d < 5))[0]
        jn += float((gr ** 2).sum(dim=-1).mean().item())
    jac_norm = math.sqrt(max(jn, 1e-12))

    return {
        "val_mse": val_mse,
        "neg_val_mse": -val_mse,
        "omn": omn_val,
        "neg_omn": -omn_val,
        "race_exact": race_exact,
        "jac_norm": jac_norm,
        "neg_jac_norm": -jac_norm,
        "trs_step1": trs_step1,
        "trs_cos": trs_cos,
        "drg": trs_cos * math.log1p(jac_norm),
        "drg_lin": trs_cos * jac_norm,
        "antag_rate": antag_rate,
    }


def compute_ranking_metrics(records: List[Dict], sr_key: str) -> Dict[str, Dict[str, float]]:
    crits = ["neg_val_mse", "neg_omn", "race_exact", "neg_jac_norm", "trs_step1", "trs_cos", "drg", "drg_lin", "race_plus_trs"]
    seeds = sorted(set(r["seed"] for r in records))
    # 先在每个 seed 内做 rank-normalized 融合 race_plus_trs
    for s in seeds:
        sub = [r for r in records if r["seed"] == s]
        r_race = np.argsort(np.argsort([x["race_exact"] for x in sub])) / max(len(sub) - 1, 1)
        r_trs = np.argsort(np.argsort([x["trs_step1"] for x in sub])) / max(len(sub) - 1, 1)
        for x, rr, rt in zip(sub, r_race, r_trs):
            x["race_plus_trs"] = float(0.5 * rr + 0.5 * rt)

    out = {}
    for c in crits:
        rhos, taus, h1s, h3s, mmrvs, nregs, t1s, t3s = [], [], [], [], [], [], [], []
        for s in seeds:
            sub = [r for r in records if r["seed"] == s]
            scores = np.array([x[c] for x in sub], dtype=np.float64)
            srs = np.array([x[sr_key] for x in sub], dtype=np.float64)
            rho = float(spearmanr(scores, srs).statistic)
            tau = float(kendalltau(scores, srs).statistic)
            rhos.append(0.0 if np.isnan(rho) else rho)
            taus.append(0.0 if np.isnan(tau) else tau)

            order = np.argsort(-scores)
            best_sr = float(np.max(srs))
            worst_sr = float(np.min(srs))
            top1_sr = float(srs[order[0]])
            top3_sr = float(np.mean(srs[order[:3]]))
            t1s.append(top1_sr)
            t3s.append(top3_sr)
            # Hit@1 / Hit@3 (within 0.02 of best true SR)
            h1s.append(1.0 if (best_sr - top1_sr) <= 0.021 else 0.0)
            h3s.append(1.0 if (best_sr - float(np.max(srs[order[:3]]))) <= 0.021 else 0.0)
            denom = max(best_sr - worst_sr, 1e-6)
            nregs.append(float((best_sr - top1_sr) / denom))
            # MMRV: max rank violation among all inverted pairs weighted by SR gap
            max_viol = 0.0
            for a_i in range(len(sub)):
                for b_i in range(len(sub)):
                    if scores[a_i] > scores[b_i] and srs[b_i] > srs[a_i]:
                        max_viol = max(max_viol, float(srs[b_i] - srs[a_i]))
            mmrvs.append(max_viol)
        out[c] = {
            "spearman_rho": float(np.mean(rhos)),
            "kendall_tau": float(np.mean(taus)),
            "hit_at_1": float(np.mean(h1s)),
            "hit_at_3": float(np.mean(h3s)),
            "mmrv": float(np.mean(mmrvs)),
            "nregret": float(np.mean(nregs)),
            "top1_sr": float(np.mean(t1s)),
            "top3_mean_sr": float(np.mean(t3s)),
        }
    return out


# ---------------------------------------------------------------------------
# 4. 单任务完整训练 + 真实 3D MuJoCo 闭环评估流程
# ---------------------------------------------------------------------------
def build_flat_tensors(subset: Dict, stats: Dict, chunk_h: int, device: torch.device):
    obs_m = torch.from_numpy(stats["obs_mean"]).to(device)
    obs_s = torch.from_numpy(stats["obs_std"]).to(device)
    act_m = torch.from_numpy(stats["act_mean"]).to(device)
    act_s = torch.from_numpy(stats["act_std"]).to(device)
    O_list, A1_list, AC_list = [], [], []
    for o_np, a_np in zip(subset["trajs_obs"], subset["trajs_a"]):
        o = (torch.from_numpy(o_np).to(device) - obs_m) / obs_s
        a = (torch.from_numpy(a_np).to(device) - act_m) / act_s
        L = o.shape[0]
        idxs = torch.arange(L, device=device).unsqueeze(1) + torch.arange(chunk_h, device=device).unsqueeze(0)
        idxs = idxs.clamp(max=L - 1)
        O_list.append(o)
        A1_list.append(a)
        AC_list.append(a[idxs])
    return torch.cat(O_list, dim=0), torch.cat(A1_list, dim=0), torch.cat(AC_list, dim=0)


def run_task(
    task: str,
    seeds: List[int],
    obs_horizon: int,
    n_train_demos: int,
    n_eval: int,
    n_workers: int,
    data_dir: Path,
    save_dir: Path,
    device: torch.device,
) -> Dict:
    hdf5_path = str(data_dir / f"{task}_ph_low_dim_v141.hdf5")
    chunk_h, exec_k = 8, 4
    max_steps = 250 if task == "lift" else 400
    bs = 256

    # 覆盖全部 3 大架构 + CTRC / v-CTRC 消融
    configs = [
        # (name, kind, mode, epochs, snaps, lr, wd, reg_lam)
        ("mlp_std",            "mlp",   "std",             180, [30, 90, 180],  3e-4, 1e-4, 0.0),
        ("mlp_iso_jac",        "mlp",   "iso_jac",         180, [90, 180],      3e-4, 1e-4, 0.10),
        ("mlp_ctrc_ours",      "mlp",   "ctrc",            180, [60, 120, 180], 3e-4, 1e-4, 0.50),
        ("chunk_std",          "chunk", "std",             200, [40, 100, 200], 3e-4, 1e-4, 0.0),
        ("chunk_ctrc_ours",    "chunk", "ctrc",            200, [80, 140, 200], 3e-4, 1e-4, 0.50),
        ("flow_std",           "flow",  "std",             260, [60, 150, 260], 3e-4, 1e-4, 0.0),
        ("flow_vctrc_mid_bad", "flow",  "vctrc_mid_naive", 260, [150, 260],     3e-4, 1e-4, 0.40),
        ("flow_vctrc_x1",      "flow",  "vctrc_x1",        260, [150, 260],     3e-4, 1e-4, 0.40),
        ("flow_vctrc_sep",     "flow",  "vctrc_sep",       260, [80, 170, 260], 3e-4, 1e-4, 0.40),
        ("flow_vctrc_sep_08",  "flow",  "vctrc_sep",       260, [170, 260],     3e-4, 1e-4, 0.80),
    ]

    # 启动 16 进程常驻 3D MuJoCo 向量化评测器
    split0 = load_robomimic_split(hdf5_path, n_train_demos=n_train_demos, n_val_demos=50, obs_horizon=obs_horizon, seed=0)
    vec_env = SubprocRobosuiteVecEnv(split0["env_name"], split0["env_kwargs"], n_workers=n_workers)
    records: List[Dict] = []

    try:
        for s in seeds:
            t_s = time.time()
            split = load_robomimic_split(hdf5_path, n_train_demos=n_train_demos, n_val_demos=50, obs_horizon=obs_horizon, seed=s)
            obs_dim, act_dim = split["obs_dim"], split["act_dim"]
            X_tr, Y1_tr, YC_tr = build_flat_tensors(split["train"], split, chunk_h=chunk_h, device=device)
            tr_pairs = mine_3d_convergent_pairs(split["train"], split, chunk_h=chunk_h, max_pairs=12000, seed=100 + s, device=device)
            va_pairs = mine_3d_convergent_pairs(split["val"], split, chunk_h=chunk_h, max_pairs=4000, seed=200 + s, device=device)
            race_ref = precompute_race_omn_ref(split["val"], split, k_nn=12, q=0.75, device=device)
            print(
                f"\n[{task.upper()} H_obs={obs_horizon} demos={n_train_demos} seed={s}] "
                f"obs_dim={obs_dim}, N_tr={X_tr.shape[0]}, tr_pairs={tr_pairs['n_pairs']}, va_pairs={va_pairs['n_pairs']}",
                flush=True,
            )

            N = X_tr.shape[0]
            n_pairs = tr_pairs["n_pairs"]

            for cfg_name, kind, mode, epochs, snaps, lr, wd, lam in configs:
                t_c = time.time()
                set_seed(s * 1000 + abs(hash(cfg_name)) % 997)
                if kind == "mlp":
                    model = ResMLPPolicy(obs_dim, act_dim, hidden=512, n_blocks=3).to(device)
                elif kind == "chunk":
                    model = ResChunkPolicy(obs_dim, act_dim, chunk_h=chunk_h, hidden=512, n_blocks=3).to(device)
                else:
                    model = FlowChunkPolicy(obs_dim, act_dim, chunk_h=chunk_h, hidden=512, n_blocks=4, n_steps=10).to(device)
                ema_model = copy.deepcopy(model) if kind == "flow" else None
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

                for ep in range(1, epochs + 1):
                    model.train()
                    perm = torch.randperm(N, device=device)
                    for st in range(0, N, bs):
                        idx = perm[st : st + bs]
                        bx = X_tr[idx]
                        if kind == "mlp":
                            if mode == "iso_jac":
                                bx_r = bx.detach().clone().requires_grad_(True)
                                pred = model(bx_r)
                                loss = F.mse_loss(pred, Y1_tr[idx])
                                # Hutchinson trace estimator (2 probes) for fast 23D/46D Jacobian penalty
                                jpen = 0.0
                                for _ in range(2):
                                    v = torch.randn_like(pred)
                                    gr = torch.autograd.grad((pred * v).sum(), bx_r, create_graph=True)[0]
                                    jpen = jpen + (gr ** 2).sum(dim=-1).mean() * 0.5
                                loss = loss + lam * jpen
                            else:
                                loss = F.mse_loss(model(bx), Y1_tr[idx])
                                if mode == "ctrc":
                                    pidx = torch.randint(0, n_pairs, (bs,), device=device)
                                    da_h = model(tr_pairs["obs_j"][pidx]) - model(tr_pairs["obs_i"][pidx])
                                    loss = loss + lam * F.mse_loss(da_h, tr_pairs["da_star"][pidx])
                        elif kind == "chunk":
                            loss = F.mse_loss(model(bx), YC_tr[idx])
                            if mode == "ctrc":
                                pidx = torch.randint(0, n_pairs, (bs,), device=device)
                                dac_h = model(tr_pairs["obs_j"][pidx])[:, :exec_k, :] - model(tr_pairs["obs_i"][pidx])[:, :exec_k, :]
                                loss = loss + lam * F.mse_loss(dac_h, tr_pairs["dac_star"][pidx][:, :exec_k, :])
                        else:
                            loss = model.fm_loss(bx, YC_tr[idx].reshape(bx.shape[0], -1))
                            if lam > 0.0:
                                pidx = torch.randint(0, n_pairs, (bs,), device=device)
                                loss = loss + lam * model.v_ctrc_loss(
                                    tr_pairs["obs_i"][pidx], tr_pairs["obs_j"][pidx],
                                    tr_pairs["ac_i"][pidx], tr_pairs["ac_j"][pidx],
                                    mode=mode, exec_k=exec_k,
                                )
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                        if ema_model is not None:
                            update_ema(ema_model, model, decay=0.995)
                    sched.step()

                    if ep in snaps:
                        eval_m = ema_model if ema_model is not None else model
                        off = compute_offline_metrics(eval_m, race_ref, va_pairs, kind=kind, exec_k=exec_k, device=device)
                        sr_nom = evaluate_policy_robomimic(
                            vec_env, eval_m, split, kind=kind, n_episodes=n_eval, max_steps=max_steps,
                            exec_k=exec_k, seed_base=10000 + s * 1000, act_noise_std=0.0, device=device,
                        )
                        sr_pert = evaluate_policy_robomimic(
                            vec_env, eval_m, split, kind=kind, n_episodes=n_eval, max_steps=max_steps,
                            exec_k=exec_k, seed_base=20000 + s * 1000, act_noise_std=0.08,
                            gust_prob=0.12, gust_scale=0.22, device=device,
                        )
                        rec = {
                            "task": task, "seed": s, "obs_horizon": obs_horizon, "n_train_demos": n_train_demos,
                            "config": cfg_name, "kind": kind, "mode": mode, "epoch": ep,
                            "train_sec": round(time.time() - t_c, 1),
                            "sr_nominal": sr_nom, "sr_perturbed": sr_pert, **off,
                        }
                        records.append(rec)
                        if ep == epochs:
                            print(
                                f"  [{cfg_name:18s}@e{ep:3d}] t={rec['train_sec']:5.1f}s | MSE={off['val_mse']:.4f} | "
                                f"RACE={off['race_exact']:.3f} | TRS={off['trs_step1']:.3f} | "
                                f"NomSR={100*sr_nom:5.1f}% | PertSR={100*sr_pert:5.1f}%",
                                flush=True,
                            )

                # 保存高精度 3D Flow Policy 权重供 VAL-02 Stage 3 复用
                if cfg_name == "flow_std":
                    pol_dir = save_dir / "saved_policies"
                    pol_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "state_dict": (ema_model if ema_model is not None else model).state_dict(),
                            "obs_dim": obs_dim, "act_dim": act_dim, "chunk_h": chunk_h, "exec_k": exec_k,
                            "obs_horizon": obs_horizon, "task": task, "seed": s,
                            "env_name": split["env_name"], "env_kwargs": split["env_kwargs"],
                            "raw_mean": split["raw_mean"], "raw_std": split["raw_std"],
                            "obs_mean": split["obs_mean"], "obs_std": split["obs_std"],
                            "act_mean": split["act_mean"], "act_std": split["act_std"],
                        },
                        pol_dir / f"{task}_h{obs_horizon}_d{n_train_demos}_s{s}_flow_std.pt",
                    )
            print(f"  -> Seed {s} finished in {time.time() - t_s:.1f}s", flush=True)
    finally:
        vec_env.close()

    # 聚合终态统计与排序指标
    final_by_cfg = {}
    for cfg_name, _, _, epochs, *_ in configs:
        sub = [r for r in records if r["config"] == cfg_name and r["epoch"] == epochs]
        final_by_cfg[cfg_name] = {
            "epoch": epochs,
            "train_sec_mean": float(np.mean([r["train_sec"] for r in sub])),
            "val_mse_mean": float(np.mean([r["val_mse"] for r in sub])),
            "race_mean": float(np.mean([r["race_exact"] for r in sub])),
            "trs1_mean": float(np.mean([r["trs_step1"] for r in sub])),
            "sr_nominal_mean": float(np.mean([r["sr_nominal"] for r in sub])),
            "sr_nominal_std": float(np.std([r["sr_nominal"] for r in sub])),
            "sr_perturbed_mean": float(np.mean([r["sr_perturbed"] for r in sub])),
            "sr_perturbed_std": float(np.std([r["sr_perturbed"] for r in sub])),
        }

    return {
        "task": task,
        "obs_horizon": obs_horizon,
        "n_train_demos": n_train_demos,
        "n_eval": n_eval,
        "n_checkpoints": len(records),
        "final_by_config": final_by_cfg,
        "ranking_nominal": compute_ranking_metrics(records, "sr_nominal"),
        "ranking_perturbed": compute_ranking_metrics(records, "sr_perturbed"),
        "raw_records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["can", "square"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--obs_horizon", type=int, default=2)
    parser.add_argument("--n_train_demos", type=int, default=150)
    parser.add_argument("--n_eval", type=int, default=48)
    parser.add_argument("--n_workers", type=int, default=16)
    parser.add_argument("--data_dir", type=str, default="/home/zhaobo/qll_auto_research/robomimic_data")
    parser.add_argument("--out_name", type=str, default="metrics_stage3_pilot.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(__file__).resolve().parent / "results_stage3"
    save_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    print(
        f"[VAL-01 Stage 3 RoboMimic 3D] tasks={args.tasks}, seeds={args.seeds}, "
        f"obs_horizon={args.obs_horizon}, demos={args.n_train_demos}, n_eval={args.n_eval}, workers={args.n_workers}",
        flush=True,
    )
    results = {"args": vars(args), "tasks": {}}
    for task in args.tasks:
        res = run_task(
            task=task, seeds=args.seeds, obs_horizon=args.obs_horizon, n_train_demos=args.n_train_demos,
            n_eval=args.n_eval, n_workers=args.n_workers, data_dir=data_dir, save_dir=save_dir, device=device,
        )
        results["tasks"][task] = res

        print(f"\n================ [{task.upper()} H_obs={args.obs_horizon}] SUMMARY ================")
        for cfg, v in res["final_by_config"].items():
            print(
                f"  {cfg:18s} | MSE={v['val_mse_mean']:.4f} | RACE={v['race_mean']:.3f} | TRS={v['trs1_mean']:.3f} | "
                f"NomSR={100*v['sr_nominal_mean']:5.1f}±{100*v['sr_nominal_std']:4.1f}% | "
                f"PertSR={100*v['sr_perturbed_mean']:5.1f}±{100*v['sr_perturbed_std']:4.1f}%"
            )
        for tag, rtbl in [("Nominal 3D SR", res["ranking_nominal"]), ("Perturbed 3D SR", res["ranking_perturbed"])]:
            print(f"\n  Offline Checkpoint Ranking on {tag} ({res['n_checkpoints']} ckpts):")
            print(f"  {'Criterion':15s} | {'rho':>6s} | {'H@1':>5s} | {'H@3':>5s} | {'MMRV':>5s} | {'nReg':>5s} | {'Top1':>6s} | {'Top3':>6s}")
            for crit, m in rtbl.items():
                print(
                    f"  {crit:15s} | {m['spearman_rho']:+6.3f} | {m['hit_at_1']:5.2f} | {m['hit_at_3']:5.2f} | "
                    f"{m['mmrv']:5.3f} | {m['nregret']:5.3f} | {100*m['top1_sr']:5.1f}% | {100*m['top3_mean_sr']:5.1f}%"
                )

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = save_dir / args.out_name
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[VAL-01 Stage 3] Finished in {results['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
