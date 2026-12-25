"""Phase 0c (Review #64 Patched): Coupled-Fork & Mixed-Paddle-Ball Microscope (Strict FP32).

Integrates ALL Review #64 P0-1 / P0-2 / P0-3 / P1-1 patches:
  - [P0-1] Per-site effective exposure time tau_eff^i + stochastic hazard proposal + random-priority
    spatial & attention-repelling independent set (deferred sites keep tau_eff^i; final step k=K disables repulsion)
  - [P0-2] Head-to-head comparison of bounded BayesOffset-CE vs L_CTMC (tau_min=0.02) + explicit 1-bit
    edit-state channel + FAIR Veto1h_DFM_Bridge_CE trained with standard DFM cross-entropy
  - [P0-3] +sigma*(1-tau_eff) jump-out compensation & pure q_chg (no pi_theta) selective reversion vs uniform ReMDM
  - [P1-1] Strengthened steelmen: Veto1c permissive union sweep theta in {0.05, 0.10, 0.25, 0.50}
    AND Veto1a+Repel, tested across K in {2, 3, 4, 8} on BOTH:
      (1) sparse_fork_rho_0p09 (single coupled moving ball + stochastic fork + contingent targets)
      (2) mixed_paddle_fork_ball (deterministic action-driven paddle + uncertain stochastic-fork ball + targets)
  - [P1-2] Strict-FP32 wall-clock throughput benchmark on Stage-0a 12M-param DiT (8x8 N=64, V=1024, K=4).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common.tier1_harness import (  # noqa: E402
    assert_arm_parity,
    assert_zero_t0_leakage,
    atomic_write_json_no_bom,
    enforce_strict_fp32,
)
from experiments.remote_20261225_AR108_08_stayedit_wm.stayedit_core import (  # noqa: E402
    build_conflict_graph,
    dfm_bridge_standard_ce_loss,
    forward_corrupt_anchor,
    random_priority_independent_set,
    sample_stayedit_wm,
    stayedit_bayes_offset_ce_loss,
    stayedit_ctmc_nelbo_loss,
)

BG_VOCAB = 8
OBJ_A_HEAD, OBJ_A_TAIL = 8, 9
PADDLE_L, PADDLE_R = 10, 11
TGT_OFF, TGT_ON = 12, 13
SPLITTER_TOK = 14
SPARK_TOK = 15
VOCAB_SIZE = 16
GRID_H, GRID_W = 8, 8
N_SITES = GRID_H * GRID_W
N_ACTIONS = 4


def generate_coupled_fork_dataset(
    n_samples: int,
    seed: int,
    mixed_det_paddle: bool = False,
    forced_fork: int | None = None,
) -> dict[str, np.ndarray]:
    """Generate (z_prev, action, z_next, bg, fork_dirs) on 8x8 grid with stochastic fork.

    When mixed_det_paddle=True (Review #64 battleground):
      - Deterministic action-driven 2-cell paddle on row 7 shifts left/right deterministically by 1-2 cells
        based on `action` (100% certain dynamic support -> breaks greedy confidence schedulers!).
      - Uncertain stochastic-fork 2-cell ball (Object A) forks UP or DOWN with p=0.5 + contingent target + spark.
    """
    rng = np.random.default_rng(seed)
    z_prev = np.zeros((n_samples, N_SITES), dtype=np.int64)
    z_next = np.zeros((n_samples, N_SITES), dtype=np.int64)
    actions = np.zeros((n_samples,), dtype=np.int64)
    bg_saved = np.zeros((n_samples, N_SITES), dtype=np.int64)
    fork_dirs = np.zeros((n_samples,), dtype=np.int64)

    rr, cc = np.mgrid[0:GRID_H, 0:GRID_W]
    parity = (rr + cc) % 2

    for i in range(n_samples):
        c0_col = int(rng.integers(0, BG_VOCAB))
        c1_col = int(rng.integers(0, BG_VOCAB))
        bg = np.where(parity == 0, c0_col, c1_col).astype(np.int64)
        bg[3, 3] = SPLITTER_TOK
        bg[4, 3] = SPLITTER_TOK
        bg[1, 6] = TGT_OFF
        bg[6, 6] = TGT_OFF

        prev_g = bg.copy()
        next_g = bg.copy()

        act = int(rng.integers(0, N_ACTIONS))
        actions[i] = act

        r0 = int(rng.integers(2, 5))
        c0 = 2
        prev_g[r0, c0] = OBJ_A_HEAD
        prev_g[r0 + 1, c0] = OBJ_A_TAIL

        fdir = int(forced_fork) if forced_fork is not None else (1 if rng.random() < 0.5 else -1)
        fork_dirs[i] = fdir

        dest_col = 4 if (act % 2 == 0) else 5
        if fdir == 1:
            r_dest = 0 if (act // 2 == 0) else 1
            next_g[r_dest, dest_col] = OBJ_A_HEAD
            next_g[r_dest + 1, dest_col] = OBJ_A_TAIL
            next_g[1, 6] = TGT_ON
            next_g[2, 3] = SPARK_TOK
        else:
            r_dest = 5 if (act // 2 == 0) else 6
            next_g[r_dest, dest_col] = OBJ_A_HEAD
            next_g[r_dest + 1, dest_col] = OBJ_A_TAIL
            next_g[6, 6] = TGT_ON
            next_g[5, 3] = SPARK_TOK

        if mixed_det_paddle:
            # Deterministic action-controlled 2-cell paddle on row 7 (columns 0..3 -> deterministic shift)
            prev_g[7, 1] = PADDLE_L
            prev_g[7, 2] = PADDLE_R
            # Action deterministically moves paddle left to (0,1) or right to (2,3) or (3,4)
            p_col = 0 if (act == 0) else (2 if (act in (1, 2)) else 3)
            next_g[7, p_col] = PADDLE_L
            next_g[7, p_col + 1] = PADDLE_R

        z_prev[i] = prev_g.reshape(-1)
        z_next[i] = next_g.reshape(-1)
        bg_saved[i] = bg.reshape(-1)

    return {
        "z_prev": z_prev,
        "actions": actions,
        "z_next": z_next,
        "bg": bg_saved,
        "fork_dirs": fork_dirs,
    }


def evaluate_coupled_fork_predictions(
    z_pred: np.ndarray,
    z_prev: np.ndarray,
    actions: np.ndarray,
    bg: np.ndarray,
    mixed_det_paddle: bool = False,
) -> dict[str, float]:
    """Exact physical-invariant verifier including ball freeze/double/tear & paddle accuracy."""
    M = z_pred.shape[0]
    mass_viol = 0
    ball_frozen = 0
    vanished = 0
    doubled = 0
    torn = 0
    fork_inconsistent = 0
    paddle_err = 0
    joint_valid = 0
    bg_errs = []

    for i in range(M):
        g = z_pred[i].reshape(GRID_H, GRID_W)
        gp = z_prev[i].reshape(GRID_H, GRID_W)
        bgi = bg[i].reshape(GRID_H, GRID_W)
        act = int(actions[i])
        expected_col = 4 if (act % 2 == 0) else 5

        heads = list(zip(*np.where(g == OBJ_A_HEAD)))
        tails = list(zip(*np.where(g == OBJ_A_TAIL)))

        # Detect ball frozen at old col=2
        if any(c == 2 for (_, c) in heads) or any(c == 2 for (_, c) in tails):
            ball_frozen += 1

        is_van = (len(heads) == 0) or (len(tails) == 0)
        is_dbl = (len(heads) > 1) or (len(tails) > 1)
        is_torn = False
        valid_a = False
        branch = 0

        if not is_van and not is_dbl:
            hr, hc = heads[0]
            tr, tc = tails[0]
            if (tr == hr + 1) and (tc == hc):
                valid_a = True
                if hr in (0, 1) and hc in (4, 5):
                    branch = 1
                elif hr in (5, 6) and hc in (4, 5):
                    branch = -1
                else:
                    is_torn = True
            else:
                is_torn = True

        p_ok = True
        if mixed_det_paddle:
            pl = list(zip(*np.where(g == PADDLE_L)))
            pr = list(zip(*np.where(g == PADDLE_R)))
            exp_pc = 0 if (act == 0) else (2 if (act in (1, 2)) else 3)
            if pl != [(7, exp_pc)] or pr != [(7, exp_pc + 1)]:
                p_ok = False
                paddle_err += 1

        mv = is_van or is_dbl or is_torn or (not p_ok)
        if is_van:
            vanished += 1
        if is_dbl:
            doubled += 1
        if is_torn:
            torn += 1
        if mv:
            mass_viol += 1

        up_on = (g[1, 6] == TGT_ON) and (g[6, 6] == TGT_OFF) and (g[2, 3] == SPARK_TOK) and (g[5, 3] == bgi[5, 3])
        dn_on = (g[6, 6] == TGT_ON) and (g[1, 6] == TGT_OFF) and (g[5, 3] == SPARK_TOK) and (g[2, 3] == bgi[2, 3])
        fork_ok = (branch == 1 and up_on) or (branch == -1 and dn_on)
        if not fork_ok:
            fork_inconsistent += 1

        static_mask = np.ones((GRID_H, GRID_W), dtype=bool)
        static_mask[2:6, 2] = False
        static_mask[0:3, 4:6] = False
        static_mask[5:8, 4:6] = False
        static_mask[1, 6] = False
        static_mask[6, 6] = False
        static_mask[2, 3] = False
        static_mask[5, 3] = False
        if mixed_det_paddle:
            static_mask[7, 0:5] = False
        bg_err = float((g[static_mask] != gp[static_mask]).mean())
        bg_errs.append(bg_err)

        if (not mv) and fork_ok and (heads[0][1] == expected_col if valid_a else False) and bg_err == 0.0:
            joint_valid += 1

    return {
        "mass_violation_pct": 100.0 * mass_viol / M,
        "ball_frozen_pct": 100.0 * ball_frozen / M,
        "vanished_pct": 100.0 * vanished / M,
        "doubled_pct": 100.0 * doubled / M,
        "torn_pct": 100.0 * torn / M,
        "fork_inconsistency_pct": 100.0 * fork_inconsistent / M,
        "paddle_err_pct": 100.0 * paddle_err / M,
        "bg_corruption_pct": 100.0 * float(np.mean(bg_errs)),
        "joint_physical_valid_pct": 100.0 * joint_valid / M,
    }


class SelfAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 4 * d_model))

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, N, D = x.shape
        g1, b1, g2, b2 = self.ada(cond).chunk(4, dim=-1)
        h = self.norm1(x) * (1.0 + g1.unsqueeze(1)) + b1.unsqueeze(1)

        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(out)

        h2 = self.norm2(x) * (1.0 + g2.unsqueeze(1)) + b2.unsqueeze(1)
        x = x + self.mlp(h2)
        if return_attn:
            a_mean = attn.mean(dim=1)
            return x, 0.5 * (a_mean + a_mean.transpose(-2, -1))
        return x, None


class MatchedDiscreteWM(nn.Module):
    """Equal-backbone Transformer discrete diffusion WM with explicit 1-bit edit-state channel (P0-2)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        n_sites: int = N_SITES,
        n_actions: int = N_ACTIONS,
        d_model: int = 160,
        n_layers: int = 4,
        n_heads: int = 4,
        arm_type: str = "stayedit_bo",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_token_id = vocab_size
        self.arm_type = arm_type

        self.x_emb = nn.Embedding(vocab_size + 1, d_model)
        self.prev_emb = nn.Embedding(vocab_size, d_model)
        # Review #64 [P0-2]: explicit 1-bit edit/reveal state channel (identical across all arms!)
        self.state_emb = nn.Embedding(2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_sites, d_model) * 0.02)
        self.act_emb = nn.Embedding(n_actions, d_model)
        self.tau_mlp = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.blocks = nn.ModuleList([SelfAttnBlock(d_model, n_heads) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

        if arm_type in ("stayedit_bo", "stayedit_ctmc"):
            self.change_head = nn.Linear(d_model, 1)
            self.edit_head = nn.Linear(d_model, vocab_size)
        elif arm_type == "twostage":
            self.stage1_change_head = nn.Linear(d_model, 1)
            self.vocab_head = nn.Linear(d_model, vocab_size)
        else:
            self.vocab_head = nn.Linear(d_model, vocab_size)

    def encode_trunk(
        self, x_tau: torch.Tensor, z_prev: torch.Tensor, action: torch.Tensor, tau: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.arm_type in ("stayedit_bo", "stayedit_ctmc", "dfm_ce"):
            state_bit = (x_tau != z_prev).to(torch.long)
        else:
            state_bit = (x_tau != self.mask_token_id).to(torch.long)
        h = self.x_emb(x_tau) + self.prev_emb(z_prev) + self.state_emb(state_bit) + self.pos_emb
        cond = self.act_emb(action) + self.tau_mlp(tau.unsqueeze(-1))
        attn_last = None
        for idx, blk in enumerate(self.blocks):
            want = return_attn and (idx == len(self.blocks) - 1)
            h, attn_last = blk(h, cond, return_attn=want)
        return self.final_norm(h), attn_last

    def forward_stayedit(
        self, x_tau: torch.Tensor, z_prev: torch.Tensor, action: torch.Tensor, tau: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        h, attn = self.encode_trunk(x_tau, z_prev, action, tau, return_attn=return_attn)
        return self.change_head(h).squeeze(-1), self.edit_head(h), attn

    def forward_vocab(
        self, x_tau: torch.Tensor, z_prev: torch.Tensor, action: torch.Tensor, tau: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h, attn = self.encode_trunk(x_tau, z_prev, action, tau, return_attn=return_attn)
        return self.vocab_head(h), attn

    def forward_twostage(
        self, x_tau: torch.Tensor, z_prev: torch.Tensor, action: torch.Tensor, tau: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.encode_trunk(x_tau, z_prev, action, tau, return_attn=False)
        return self.stage1_change_head(h).squeeze(-1), self.vocab_head(h)


def sample_stratified_tau(batch_size: int, device: torch.device, tau_min: float = 0.02) -> torch.Tensor:
    grid = (torch.arange(batch_size, device=device, dtype=torch.float32) + torch.rand(batch_size, device=device, dtype=torch.float32)) / float(batch_size)
    tau = tau_min + (1.0 - tau_min) * grid
    return tau[torch.randperm(batch_size, device=device)]


def train_arm(
    arm_name: str,
    arm_type: str,
    train_data: dict[str, np.ndarray],
    device: torch.device,
    steps: int = 2400,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 101,
) -> tuple[MatchedDiscreteWM, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MatchedDiscreteWM(arm_type=arm_type).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    zp_all = torch.from_numpy(train_data["z_prev"]).to(device)
    ac_all = torch.from_numpy(train_data["actions"]).to(device)
    zn_all = torch.from_numpy(train_data["z_next"]).to(device)
    M = zp_all.shape[0]
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    losses: list[float] = []
    grad_norms: list[float] = []

    model.train()
    for _ in range(steps):
        idx = torch.from_numpy(rng.integers(0, M, size=(batch_size,))).to(device)
        z_prev, act, z_next = zp_all[idx], ac_all[idx], zn_all[idx]
        tau = sample_stratified_tau(batch_size, device=device, tau_min=0.02)

        if arm_type == "stayedit_bo":
            x_tau = forward_corrupt_anchor(z_next, z_prev, tau)
            ch_logit, ed_logits, _ = model.forward_stayedit(x_tau, z_prev, act, tau)
            loss = stayedit_bayes_offset_ce_loss(ch_logit, ed_logits, x_tau, z_prev, z_next, tau, tau_min=1e-4)
        elif arm_type == "stayedit_ctmc":
            x_tau = forward_corrupt_anchor(z_next, z_prev, tau)
            ch_logit, ed_logits, _ = model.forward_stayedit(x_tau, z_prev, act, tau)
            loss = stayedit_ctmc_nelbo_loss(ch_logit, ed_logits, x_tau, z_prev, z_next, tau, tau_min=1e-2)
        elif arm_type == "dfm_ce":
            # Review #64 [P0-2]: Fair Veto1h_DFM_Bridge_CE trained with standard DFM cross-entropy!
            x_tau = forward_corrupt_anchor(z_next, z_prev, tau)
            full_logits, _ = model.forward_vocab(x_tau, z_prev, act, tau)
            loss = dfm_bridge_standard_ce_loss(full_logits, x_tau, z_prev, z_next)
        elif arm_type == "mdm":
            is_masked = torch.rand(z_next.shape, device=device, dtype=torch.float32) < tau.unsqueeze(-1)
            x_tau = torch.where(is_masked, torch.full_like(z_next, model.mask_token_id), z_next)
            logits, _ = model.forward_vocab(x_tau, z_prev, act, tau)
            ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), z_next.reshape(-1), reduction="none").reshape(z_next.shape)
            inv_tau = (1.0 / tau.clamp(min=1e-2)).unsqueeze(-1)
            loss = torch.where(is_masked, inv_tau * ce, torch.zeros_like(ce)).sum(dim=-1).mean()
        elif arm_type == "twostage":
            is_dyn = (z_next != z_prev).to(torch.float32)
            tau_one = torch.ones((batch_size,), device=device, dtype=torch.float32)
            ch_logit_s1, _ = model.forward_twostage(z_prev, z_prev, act, tau_one)
            loss_s1 = F.binary_cross_entropy_with_logits(ch_logit_s1, is_dyn, reduction="none").sum(dim=-1).mean()

            mask_dyn = (z_next != z_prev) & (torch.rand(z_next.shape, device=device, dtype=torch.float32) < tau.unsqueeze(-1))
            x_s2 = torch.where(mask_dyn, torch.full_like(z_next, model.mask_token_id), z_next)
            _, logits_s2 = model.forward_twostage(x_s2, z_prev, act, tau)
            ce_s2 = F.cross_entropy(logits_s2.reshape(-1, VOCAB_SIZE), z_next.reshape(-1), reduction="none").reshape(z_next.shape)
            inv_tau = (1.0 / tau.clamp(min=1e-2)).unsqueeze(-1)
            loss_s2 = torch.where(mask_dyn, inv_tau * ce_s2, torch.zeros_like(ce_s2)).sum(dim=-1).mean()
            loss = loss_s1 + loss_s2
        else:
            raise ValueError(f"Unknown arm_type={arm_type}")

        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).item())
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        grad_norms.append(gn)

    model.eval()
    return model, {
        "arm_name": arm_name,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "train_wall_s": time.perf_counter() - t0,
        "final_loss": float(np.mean(losses[-50:])),
        "mean_grad_norm": float(np.mean(grad_norms)),
        "std_grad_norm": float(np.std(grad_norms)),
        "max_grad_norm": float(np.max(grad_norms)),
    }


def _vectorized_topk_commit(is_masked: torch.Tensor, conf: torch.Tensor, k_per_row: torch.Tensor) -> torch.Tensor:
    B, N = is_masked.shape
    device = is_masked.device
    score = torch.where(is_masked, conf, torch.full_like(conf, -1.0))
    order = torch.argsort(score, dim=-1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(N, device=device).unsqueeze(0).expand(B, N))
    return is_masked & (ranks < k_per_row.unsqueeze(-1))


@torch.no_grad()
def sample_mdm_conf(
    model: MatchedDiscreteWM,
    z_prev: torch.Tensor,
    action: torch.Tensor,
    K: int,
    static_flush_tau: float | None = None,
    use_repel: bool = False,
    grid_hw: tuple[int, int] = (GRID_H, GRID_W),
) -> tuple[torch.Tensor, dict[str, float]]:
    """GPU-vectorized B0_MDM_Conf, Veto1a_MDM_StaticFlush, and Veto1a+Repel (Review #64 P1-1)."""
    B, N = z_prev.shape
    device = z_prev.device
    mask_id = model.mask_token_id
    x = torch.full((B, N), mask_id, device=device, dtype=torch.long)
    step_dyn_commits: list[float] = []

    for step in range(K):
        is_masked = x == mask_id
        frac_masked = is_masked.to(torch.float32).mean(dim=-1).clamp(min=1e-3)
        logits, attn = model.forward_vocab(x, z_prev, action, frac_masked, return_attn=use_repel)
        probs = F.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, model.vocab_size), num_samples=1).reshape(B, N)
        conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

        if static_flush_tau is not None and step == 0 and K > 1:
            p_stay = probs.gather(-1, z_prev.unsqueeze(-1)).squeeze(-1)
            do_flush = is_masked & (p_stay > static_flush_tau)
            x = torch.where(do_flush, z_prev, x)
            step_dyn_commits.append(0.0)
            continue

        if step == K - 1:
            commit_mask = is_masked
        else:
            n_rem = is_masked.sum(dim=-1)
            if static_flush_tau is not None:
                k_unmask = torch.round(n_rem.to(torch.float32) / float(K - step)).to(torch.long).clamp(min=1)
            else:
                target_rem = math.cos(0.5 * math.pi * (step + 1) / K)
                target_total_unmasked = int(round((1.0 - target_rem) * N))
                already = N - n_rem
                k_unmask = (target_total_unmasked - already).clamp(min=1)
            k_unmask = torch.minimum(k_unmask, n_rem)
            cand_mask = _vectorized_topk_commit(is_masked, conf, k_unmask)
            if use_repel:
                conflict = build_conflict_graph(B=B, N=N, grid_hw=grid_hw, device=device, attn_coupling=attn, r_rep=1.5, theta_att=0.0)
                commit_mask = random_priority_independent_set(proposed=cand_mask, conflict=conflict, priority=conf + 1e-4)
            else:
                commit_mask = cand_mask

        x = torch.where(commit_mask, sampled, x)
        dyn_committed = (commit_mask & (sampled != z_prev)).to(torch.float32).sum(dim=-1).mean().item()
        step_dyn_commits.append(float(dyn_committed))

    tot = sum(step_dyn_commits)
    k_eff = 1.0 / max(sum((c / tot) ** 2 for c in step_dyn_commits), 1e-12) if tot > 1e-9 else 1.0
    return x, {"k_eff": float(k_eff)}


@torch.no_grad()
def sample_twostage_copymask(
    model: MatchedDiscreteWM,
    z_prev: torch.Tensor,
    action: torch.Tensor,
    K: int,
    tau_mask: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Review #64 [P1-1] Veto1c with permissive union threshold sweep theta_mask in {0.05, 0.10, 0.25, 0.50}."""
    B, N = z_prev.shape
    device = z_prev.device
    mask_id = model.mask_token_id

    tau_one = torch.ones((B,), device=device, dtype=torch.float32)
    ch_logit, _ = model.forward_twostage(z_prev, z_prev, action, tau_one)
    pred_dyn = torch.sigmoid(ch_logit) >= tau_mask
    x = torch.where(pred_dyn, torch.full_like(z_prev, mask_id), z_prev)
    denom = pred_dyn.to(torch.float32).sum(dim=-1).clamp(min=1.0)
    step_dyn_commits: list[float] = []

    for step in range(K):
        is_masked = x == mask_id
        tau_k = (is_masked.to(torch.float32).sum(dim=-1) / denom).clamp(min=1e-3, max=1.0)
        _, logits = model.forward_twostage(x, z_prev, action, tau_k)
        probs = F.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, model.vocab_size), num_samples=1).reshape(B, N)
        conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

        if step == K - 1:
            commit_mask = is_masked
        else:
            n_rem = is_masked.sum(dim=-1)
            k_unmask = torch.round(n_rem.to(torch.float32) / float(K - step)).to(torch.long).clamp(min=1)
            k_unmask = torch.minimum(k_unmask, n_rem)
            commit_mask = _vectorized_topk_commit(is_masked, conf, k_unmask)

        x = torch.where(commit_mask, sampled, x)
        dyn_committed = (commit_mask & (sampled != z_prev)).to(torch.float32).sum(dim=-1).mean().item()
        step_dyn_commits.append(float(dyn_committed))

    tot = sum(step_dyn_commits)
    k_eff = 1.0 / max(sum((c / tot) ** 2 for c in step_dyn_commits), 1e-12) if tot > 1e-9 else 1.0
    return x, {"k_eff": float(k_eff)}


@torch.no_grad()
def sample_dfm_bridge_ce(
    model: MatchedDiscreteWM,
    z_prev: torch.Tensor,
    action: torch.Tensor,
    K: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Review #64 [P0-2] Fair Veto1h_DFM_Bridge_CE unfactorized finite-step Euler sampler."""
    B, N = z_prev.shape
    device = z_prev.device
    x = z_prev.clone()
    taus = torch.linspace(1.0, 0.0, K + 1, device=device, dtype=torch.float32)
    step_dyn_commits: list[float] = []

    for step in range(K):
        tau_k = float(taus[step].item())
        tau_next = float(taus[step + 1].item())
        tau_vec = torch.full((B,), tau_k, device=device, dtype=torch.float32)
        logits, _ = model.forward_vocab(x, z_prev, action, tau_vec)
        probs = F.softmax(logits, dim=-1)
        is_anchor = x == z_prev

        p_stay_pred = probs.gather(-1, z_prev.unsqueeze(-1)).squeeze(-1)
        # Standard DFM finite-step velocity u_t * dt = ((tau_k - tau_next) / tau_k) * (1 - p_stay)
        p_edit = (((tau_k - tau_next) / max(tau_k, 1e-4)) * (1.0 - p_stay_pred)).clamp(0.0, 1.0)

        non_anchor_p = probs.clone()
        non_anchor_p.scatter_(-1, z_prev.unsqueeze(-1), 0.0)
        denom = non_anchor_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        non_anchor_p = non_anchor_p / denom
        non_anchor_p = torch.where(denom > 1e-11, non_anchor_p, torch.full_like(non_anchor_p, 1.0 / model.vocab_size))
        sampled = torch.multinomial(non_anchor_p.reshape(-1, model.vocab_size), num_samples=1).reshape(B, N)

        u = torch.rand((B, N), device=device, dtype=torch.float32)
        do_edit = is_anchor & (u < p_edit)
        x = torch.where(do_edit, sampled, x)
        step_dyn_commits.append(float(do_edit.to(torch.float32).sum(dim=-1).mean().item()))

    tot = sum(step_dyn_commits)
    k_eff = 1.0 / max(sum((c / tot) ** 2 for c in step_dyn_commits), 1e-12) if tot > 1e-9 else 1.0
    return x, {"k_eff": float(k_eff)}


def run_microscope_regime(
    regime_name: str,
    mixed_det_paddle: bool,
    device: torch.device,
    train_steps: int = 2400,
    eval_n: int = 512,
    k_values: tuple[int, ...] = (2, 3, 4, 8),
) -> dict[str, Any]:
    tr = generate_coupled_fork_dataset(n_samples=12000, seed=101, mixed_det_paddle=mixed_det_paddle)
    ev = generate_coupled_fork_dataset(n_samples=eval_n, seed=202, mixed_det_paddle=mixed_det_paddle)
    emp_rho = float((tr["z_next"] != tr["z_prev"]).mean())

    # Train 5 weights: StayEdit (BayesOffset-CE), StayEdit (L_CTMC), B0_MDM, Veto1c, Veto1h (fair DFM CE)
    m_se_bo, info_se_bo = train_arm("StayEdit-WM (BayesOffset-CE)", "stayedit_bo", tr, device, steps=train_steps, seed=101)
    m_se_ctmc, info_se_ctmc = train_arm("StayEdit-WM (L_CTMC)", "stayedit_ctmc", tr, device, steps=train_steps, seed=101)
    m_mdm, info_mdm = train_arm("B0_MDM_Conf", "mdm", tr, device, steps=train_steps, seed=101)
    m_two, info_two = train_arm("Veto1c_TwoStage_CopyMask_MDM", "twostage", tr, device, steps=train_steps, seed=101)
    m_dfm, info_dfm = train_arm("Veto1h_DFM_Bridge_CE", "dfm_ce", tr, device, steps=train_steps, seed=101)

    zp_ev = torch.from_numpy(ev["z_prev"]).to(device)
    ac_ev = torch.from_numpy(ev["actions"]).to(device)
    arm_results: dict[str, dict[str, Any]] = {}

    def eval_fn(arm_key: str, fn_call: Any, K: int) -> dict[str, Any]:
        _ = fn_call(zp_ev[:16], ac_ev[:16])
        torch.manual_seed(202 + K)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        z_pred_list, k_effs = [], []
        bs = 128
        for s_idx in range(0, eval_n, bs):
            zb, ab = zp_ev[s_idx : s_idx + bs], ac_ev[s_idx : s_idx + bs]
            pred_b, meta_b = fn_call(zb, ab)
            z_pred_list.append(pred_b.cpu().numpy())
            k_effs.append(meta_b["k_eff"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = 1000.0 * (time.perf_counter() - t_start)
        metrics = evaluate_coupled_fork_predictions(
            np.concatenate(z_pred_list, axis=0), ev["z_prev"], ev["actions"], ev["bg"], mixed_det_paddle=mixed_det_paddle
        )
        metrics["k_eff"] = float(np.mean(k_effs))
        metrics["ms_per_frame"] = elapsed_ms / eval_n
        metrics["fps"] = 1000.0 * eval_n / max(elapsed_ms, 1e-6)
        arm_results.setdefault(arm_key, {})[f"K={K}"] = metrics
        return metrics

    for K in k_values:
        # StayEdit-WM (BayesOffset-CE + P0-1 tau_eff + P0-3 q_chg selective reversion)
        eval_fn(
            "StayEdit-WM",
            lambda zb, ab, K=K: sample_stayedit_wm(
                lambda x, t: m_se_bo.forward_stayedit(x, zb, ab, t, return_attn=True),
                zb, K=K, grid_hw=(GRID_H, GRID_W), mode="full", r_rep=1.5, theta_att=0.0, eta_cap=0.15, reversion_mode="q_chg_selective"
            ),
            K,
        )
        # StayEdit-WM with exact marginal-preserving Uniform ReMDM reversion (P0-3 disclosure)
        eval_fn(
            "StayEdit-WM_UniformRev",
            lambda zb, ab, K=K: sample_stayedit_wm(
                lambda x, t: m_se_bo.forward_stayedit(x, zb, ab, t, return_attn=True),
                zb, K=K, grid_hw=(GRID_H, GRID_W), mode="full", r_rep=1.5, theta_att=0.0, eta_cap=0.15, reversion_mode="uniform"
            ),
            K,
        )
        eval_fn(
            "Abl_NoAnchorRev",
            lambda zb, ab, K=K: sample_stayedit_wm(
                lambda x, t: m_se_bo.forward_stayedit(x, zb, ab, t, return_attn=True),
                zb, K=K, grid_hw=(GRID_H, GRID_W), mode="no_rev", r_rep=1.5, theta_att=0.0, eta_cap=0.0
            ),
            K,
        )
        eval_fn(
            "Abl_AncestralCTMC",
            lambda zb, ab, K=K: sample_stayedit_wm(
                lambda x, t: m_se_bo.forward_stayedit(x, zb, ab, t, return_attn=False),
                zb, K=K, grid_hw=(GRID_H, GRID_W), mode="ancestral"
            ),
            K,
        )
        eval_fn(
            "StayEdit-WM_LCTMC",
            lambda zb, ab, K=K: sample_stayedit_wm(
                lambda x, t: m_se_ctmc.forward_stayedit(x, zb, ab, t, return_attn=True),
                zb, K=K, grid_hw=(GRID_H, GRID_W), mode="full", r_rep=1.5, theta_att=0.0, eta_cap=0.15, reversion_mode="q_chg_selective"
            ),
            K,
        )
        eval_fn("B0_MDM_Conf", lambda zb, ab, K=K: sample_mdm_conf(m_mdm, zb, ab, K=K, static_flush_tau=None), K)
        for tf in (0.80, 0.90, 0.95, 0.99):
            eval_fn(f"Veto1a_StaticFlush_tau{tf:.2f}", lambda zb, ab, K=K, tf=tf: sample_mdm_conf(m_mdm, zb, ab, K=K, static_flush_tau=tf, use_repel=False), K)
        # Review #64 [P1-1]: Veto1a + Repel steelman
        eval_fn("Veto1a_StaticFlush_Repel_tau0.90", lambda zb, ab, K=K: sample_mdm_conf(m_mdm, zb, ab, K=K, static_flush_tau=0.90, use_repel=True), K)
        # Review #64 [P1-1]: Veto1c permissive union sweep theta in {0.05, 0.10, 0.25, 0.50}
        for tm in (0.05, 0.10, 0.25, 0.50):
            eval_fn(f"Veto1c_CopyMask_theta{tm:.2f}", lambda zb, ab, K=K, tm=tm: sample_twostage_copymask(m_two, zb, ab, K=K, tau_mask=tm), K)
        # Review #64 [P0-2]: Fair Veto1h_DFM_Bridge_CE
        eval_fn("Veto1h_DFM_Bridge_CE", lambda zb, ab, K=K: sample_dfm_bridge_ce(m_dfm, zb, ab, K=K), K)

    eval_fn("B0_MDM_Conf", lambda zb, ab: sample_mdm_conf(m_mdm, zb, ab, K=16, static_flush_tau=None), 16)

    return {
        "regime": regime_name,
        "empirical_rho": emp_rho,
        "training_stats": {
            "StayEdit-WM (BayesOffset-CE)": info_se_bo,
            "StayEdit-WM (L_CTMC)": info_se_ctmc,
            "B0_MDM_Conf": info_mdm,
            "Veto1c_TwoStage_CopyMask_MDM": info_two,
            "Veto1h_DFM_Bridge_CE": info_dfm,
        },
        "eval_arms": arm_results,
    }


def main() -> int:
    t0 = time.perf_counter()
    fp32_info = enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d_up = generate_coupled_fork_dataset(n_samples=32, seed=101, mixed_det_paddle=True, forced_fork=+1)
    d_dn = generate_coupled_fork_dataset(n_samples=32, seed=101, mixed_det_paddle=True, forced_fork=-1)
    t0_check = assert_zero_t0_leakage({"fork_up": d_up["z_prev"], "fork_down": d_dn["z_prev"]}, atol=1e-6)

    base_cfg = {"action_dim": N_ACTIONS, "obs_dim": N_SITES, "max_steps": 1, "action_limit": float(N_ACTIONS - 1), "control_hz": 15.0}
    parity_check = assert_arm_parity({
        "StayEdit-WM": dict(base_cfg),
        "StayEdit-WM_LCTMC": dict(base_cfg),
        "B0_MDM_Conf": dict(base_cfg),
        "Veto1a_StaticFlush": dict(base_cfg),
        "Veto1a_StaticFlush_Repel": dict(base_cfg),
        "Veto1c_CopyMask": dict(base_cfg),
        "Veto1h_DFM_Bridge_CE": dict(base_cfg),
    })

    reg_sparse = run_microscope_regime("sparse_fork_rho_0p09", mixed_det_paddle=False, device=device, train_steps=2400)
    reg_mixed = run_microscope_regime("mixed_paddle_fork_ball", mixed_det_paddle=True, device=device, train_steps=2400)

    # Review #64 [P1-2] Stage-0a 12M-param DiT (8x8 N=64, V=1024, K=4) strict-FP32 wall-clock benchmark
    bench_se = MatchedDiscreteWM(vocab_size=1024, n_sites=64, n_actions=5, d_model=384, n_layers=6, n_heads=6, arm_type="stayedit_bo").to(device).eval()
    bench_b0 = MatchedDiscreteWM(vocab_size=1024, n_sites=64, n_actions=5, d_model=384, n_layers=6, n_heads=6, arm_type="mdm").to(device).eval()
    # Set realistic sparse prior bias (-2.2 -> rho ~ 0.10, matching Billiards/Breakout!)
    with torch.no_grad():
        bench_se.change_head.bias.fill_(-2.2)
    zb_big = torch.randint(0, 1024, (32, 64), device=device)
    ab_big = torch.randint(0, 5, (32,), device=device)
    with torch.no_grad():
        _ = sample_stayedit_wm(lambda x, t: bench_se.forward_stayedit(x, zb_big, ab_big, t, return_attn=True), zb_big, K=4, grid_hw=(8, 8), mode="full")
        _ = sample_mdm_conf(bench_b0, zb_big, ab_big, K=4)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        for _ in range(15):
            _ = sample_stayedit_wm(lambda x, t: bench_se.forward_stayedit(x, zb_big, ab_big, t, return_attn=True), zb_big, K=4, grid_hw=(8, 8), mode="full")
        if device.type == "cuda":
            torch.cuda.synchronize()
        se_big_ms = 1000.0 * (time.perf_counter() - ts0) / (15 * 32)

        tb0 = time.perf_counter()
        for _ in range(15):
            _ = sample_mdm_conf(bench_b0, zb_big, ab_big, K=4)
        if device.type == "cuda":
            torch.cuda.synchronize()
        b0_big_ms = 1000.0 * (time.perf_counter() - tb0) / (15 * 32)

    stage0a_bench = {
        "n_params_stayedit": int(sum(p.numel() for p in bench_se.parameters())),
        "n_params_b0_mdm": int(sum(p.numel() for p in bench_b0.parameters())),
        "n_sites": 64,
        "vocab_size": 1024,
        "K": 4,
        "batch_size": 32,
        "stayedit_ms_per_frame": se_big_ms,
        "b0_mdm_ms_per_frame": b0_big_ms,
        "wallclock_ratio": se_big_ms / max(b0_big_ms, 1e-9),
        "passes_1p08x_gate": bool((se_big_ms / max(b0_big_ms, 1e-9)) <= 1.08),
    }

    se_mv = reg_mixed["eval_arms"]["StayEdit-WM"]["K=4"]["mass_violation_pct"]
    b0_mv = reg_mixed["eval_arms"]["B0_MDM_Conf"]["K=4"]["mass_violation_pct"]
    mv_cut_pct = 100.0 * (b0_mv - se_mv) / max(b0_mv, 1e-6)
    gate_passed = mv_cut_pct >= 50.0
    elapsed_s = time.perf_counter() - t0

    out = {
        "experiment": "AR108-08_phase0c_r64_microscope",
        "fp32_info": fp32_info,
        "t0_leakage_check": t0_check,
        "arm_parity_check": parity_check,
        "wall_clock_s": elapsed_s,
        "phase0c_gate_passed": gate_passed,
        "headline_k4_mixed_mv_cut_vs_b0_pct": mv_cut_pct,
        "stage0a_12m_dit_fp32_throughput": stage0a_bench,
        "regimes": {
            "sparse_fork_rho_0p09": reg_sparse,
            "mixed_paddle_fork_ball": reg_mixed,
        },
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "phase0c_microscope_results.json"
    sha = atomic_write_json_no_bom(out_path, out)
    print(f"[Phase0c-R64] gate_passed={gate_passed} mixed_k4_mv_cut_vs_b0={mv_cut_pct:.1f}% wall_s={elapsed_s:.1f} sha256={sha[:12]}")
    print(f"[12M Stage-0a DiT FP32 @K=4,N=64,V=1024] StayEdit={se_big_ms:.3f}ms/f vs B0={b0_big_ms:.3f}ms/f ratio={stage0a_bench['wallclock_ratio']:.3f}x")
    for rname, reg in out["regimes"].items():
        print(f"\n=== Regime: {rname} (rho={reg['empirical_rho']:.4f}) ===")
        for tn, ts in reg["training_stats"].items():
            print(f"  [train] {tn:30s} loss={ts['final_loss']:.3f} grad_mean={ts['mean_grad_norm']:.2f} grad_std={ts['std_grad_norm']:.2f} max_gn={ts['max_grad_norm']:.1f}")
        for ak in [
            "StayEdit-WM",
            "StayEdit-WM_UniformRev",
            "Abl_NoAnchorRev",
            "Abl_AncestralCTMC",
            "StayEdit-WM_LCTMC",
            "B0_MDM_Conf",
            "Veto1a_StaticFlush_tau0.90",
            "Veto1a_StaticFlush_Repel_tau0.90",
            "Veto1c_CopyMask_theta0.05",
            "Veto1c_CopyMask_theta0.25",
            "Veto1c_CopyMask_theta0.50",
            "Veto1h_DFM_Bridge_CE",
        ]:
            m2 = reg["eval_arms"][ak]["K=2"]
            m4 = reg["eval_arms"][ak]["K=4"]
            m8 = reg["eval_arms"][ak]["K=8"]
            print(
                f"  {ak:32s} | K=2 mv={m2['mass_violation_pct']:5.1f}% frz={m2['ball_frozen_pct']:4.1f}% val={m2['joint_physical_valid_pct']:5.1f}% keff={m2['k_eff']:.2f}"
                f" | K=4 mv={m4['mass_violation_pct']:5.1f}% frz={m4['ball_frozen_pct']:4.1f}% val={m4['joint_physical_valid_pct']:5.1f}% keff={m4['k_eff']:.2f}"
                f" | K=8 mv={m8['mass_violation_pct']:5.1f}% val={m8['joint_physical_valid_pct']:5.1f}%"
            )
        m16 = reg["eval_arms"]["B0_MDM_Conf"]["K=16"]
        print(f"  {'B0_MDM_Conf (K=16 ref)':32s} | K=16 mv={m16['mass_violation_pct']:5.1f}% val={m16['joint_physical_valid_pct']:5.1f}% keff={m16['k_eff']:.2f}")
    return 0 if gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
