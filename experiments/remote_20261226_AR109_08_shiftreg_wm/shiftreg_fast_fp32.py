"""Full-step CUDA-Graph-compatible strict-FP32 ShiftReg-WM for Gate 0.3 HalfCheetah-v4.

Key engineering upgrades over shiftreg_p0_core.py (100% mathematically equivalent):
  1. Static-tensor _cal_grad_static(...) with ZERO NumPy, ZERO .item(), ZERO .cpu(),
     ZERO data-dependent branches so torch.compile(mode="reduce-overhead") captures
     a single strict-FP32 CUDA graph (allow_tf32=False, cudnn.allow_tf32=False, no bf16).
  2. Vectorized _foreach LaProp optimizer (mathematically identical to r2dreamer/optim/laprop.py,
     eliminating ~12 ms/step Python parameter-loop overhead).
  3. Rolling 64-step chunk ReplayBuffer with 25% recent-chunk sampling (OnlineQueue parity
     for non-terminating continuous tasks like HalfCheetah-v4).
  4. All 4 arms symmetric: Steelman1_B0_JointCritic_Repval, Veto1d_TwoTrack_OpenLoop,
     Steelman2_Latent_Action_Queue, ShiftReg_ExpectedPrior_1Lane (all aligned repval=0.3).
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from shiftreg_p0_core import (
    BatchFIFODelayedMujocoEnv,
    build_r2dreamer_config,
    compute_fifo_stationary_probs,
    load_r2dreamer_strict_fp32,
    rao_blackwell_belief_summary,
    rssm_expected_prior_step,
    sample_fifo_monotonic_arrival_ages,
)


class FastForeachLaProp(Optimizer):
    """Vectorized torch._foreach LaProp mathematically equivalent to r2dreamer/optim/laprop.py."""

    def __init__(self, params, lr: float = 1e-4, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-20):
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            params_with_grad, grads, exp_avgs, exp_avg_sqs = [], [], [], []
            step_val = None
            for p in group["params"]:
                if p.grad is None:
                    continue
                params_with_grad.append(p)
                grads.append(p.grad)
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                step_val = st["step"]
                exp_avgs.append(st["exp_avg"])
                exp_avg_sqs.append(st["exp_avg_sq"])

            if not params_with_grad:
                continue
            bc1 = 1.0 - (beta1 ** step_val)
            bc2 = 1.0 - (beta2 ** step_val)

            # exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - beta2)
            # denom = sqrt(exp_avg_sq / bc2) + eps
            denom = torch._foreach_div(exp_avg_sqs, bc2)
            torch._foreach_sqrt_(denom)
            torch._foreach_add_(denom, eps)
            # normalized grad = grad / denom
            norm_grads = torch._foreach_div(grads, denom)
            # exp_avg = beta1 * exp_avg + (1 - beta1) * norm_grads
            torch._foreach_mul_(exp_avgs, beta1)
            torch._foreach_add_(exp_avgs, norm_grads, alpha=1.0 - beta1)
            # p -= (lr / bc1) * exp_avg
            torch._foreach_add_(params_with_grad, exp_avgs, alpha=-(lr / bc1))
        return loss


class RollingChunkReplayBuffer:
    """Fast GPU-ready rolling sequence replay buffer for non-terminating & terminating tasks.

    Stores fixed-length contiguous trajectory chunks (e.g. chunk_len=64) flushed continuously
    every 64 env steps so HalfCheetah-v4 (which never terminates early) feeds fresh data
    into training every 1,024 env steps instead of waiting 16,000 steps!
    Mixes recent chunks (online_frac=0.25) with uniform historical replay.
    """

    def __init__(self, obs_dim: int, act_dim: int, max_chunks: int = 8000, seed: int = 101):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.max_chunks = int(max_chunks)
        self.rng = np.random.default_rng(seed)
        self.chunks: list[dict[str, np.ndarray]] = []
        self.total_steps = 0

    def add_chunk(
        self,
        obs_list: list[np.ndarray],
        prev_act_list: list[np.ndarray],
        rew_list: list[float],
        is_first_list: list[bool],
        is_last_list: list[bool],
        is_term_list: list[bool],
    ) -> None:
        if len(obs_list) < 2:
            return
        ch = {
            "state": np.asarray(obs_list, dtype=np.float32),
            "action": np.asarray(prev_act_list, dtype=np.float32),
            "reward": np.asarray(rew_list, dtype=np.float32)[:, None],
            "is_first": np.asarray(is_first_list, dtype=np.bool_),
            "is_last": np.asarray(is_last_list, dtype=np.bool_),
            "is_terminal": np.asarray(is_term_list, dtype=np.bool_),
        }
        self.chunks.append(ch)
        self.total_steps += len(obs_list)
        while len(self.chunks) > self.max_chunks:
            old = self.chunks.pop(0)
            self.total_steps -= len(old["state"])

    def sample_sequences(
        self, batch_size: int, seq_len: int, device: torch.device, recent_frac: float = 0.25
    ) -> dict[str, torch.Tensor]:
        n_ch = len(self.chunks)
        assert n_ch > 0
        out_state = np.zeros((batch_size, seq_len, self.obs_dim), dtype=np.float32)
        out_action = np.zeros((batch_size, seq_len, self.act_dim), dtype=np.float32)
        out_reward = np.zeros((batch_size, seq_len, 1), dtype=np.float32)
        out_first = np.zeros((batch_size, seq_len), dtype=np.bool_)
        out_last = np.zeros((batch_size, seq_len), dtype=np.bool_)
        out_term = np.zeros((batch_size, seq_len), dtype=np.bool_)

        n_recent = int(batch_size * recent_frac)
        recent_lo = max(0, n_ch - max(32, n_ch // 8))

        for b in range(batch_size):
            filled = 0
            idx = int(self.rng.integers(recent_lo, n_ch)) if b < n_recent else int(self.rng.integers(0, n_ch))
            ch = self.chunks[idx]
            clen = len(ch["state"])
            start = int(self.rng.integers(0, clen - seq_len + 1)) if clen >= seq_len else 0
            while filled < seq_len:
                take = min(seq_len - filled, clen - start)
                sl = slice(filled, filled + take)
                csl = slice(start, start + take)
                out_state[b, sl] = ch["state"][csl]
                out_action[b, sl] = ch["action"][csl]
                out_reward[b, sl] = ch["reward"][csl]
                out_first[b, sl] = ch["is_first"][csl]
                out_last[b, sl] = ch["is_last"][csl]
                out_term[b, sl] = ch["is_terminal"][csl]
                filled += take
                if filled < seq_len:
                    idx = int(self.rng.integers(0, n_ch))
                    ch = self.chunks[idx]
                    clen = len(ch["state"])
                    start = 0

        return {
            "state": torch.as_tensor(out_state, dtype=torch.float32, device=device),
            "action": torch.as_tensor(out_action, dtype=torch.float32, device=device),
            "reward": torch.as_tensor(out_reward, dtype=torch.float32, device=device),
            "is_first": torch.as_tensor(out_first, dtype=torch.bool, device=device),
            "is_last": torch.as_tensor(out_last, dtype=torch.bool, device=device),
            "is_terminal": torch.as_tensor(out_term, dtype=torch.bool, device=device),
        }


class StaticActionQueueGRU(nn.Module):
    """100% branchless CUDA-graph-compatible 128-dim Action-Queue GRU for Steelman-2."""

    def __init__(self, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru = nn.GRU(input_size=act_dim + 1, hidden_size=hidden_dim, num_layers=1, batch_first=True)

    def forward(self, act_seq: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # act_seq: (B, L, A), valid_mask: (B, L) float in {0, 1}
        B, L, _ = act_seq.shape
        m = valid_mask.unsqueeze(-1).to(act_seq.dtype)
        out, _ = self.gru(torch.cat([act_seq * m, m], dim=-1))  # (B, L, H)
        lengths = valid_mask.long().sum(dim=1)  # (B,)
        idx = torch.clamp(lengths - 1, min=0).view(B, 1, 1).expand(B, 1, self.hidden_dim)
        gathered = torch.gather(out, 1, idx).squeeze(1)
        has_any = (lengths > 0).to(act_seq.dtype).unsqueeze(-1)
        return gathered * has_any


class FastStrictFP32ShiftRegAgent(nn.Module):
    """Full-step torch.compile(mode='reduce-overhead') strict-FP32 delayed RSSM agent.

    Supports all 4 Gate 0.3 arms symmetrically (all aligned repval=0.3, verbatim REINFORCE + LaProp):
      - Steelman1_B0_JointCritic_Repval
      - Veto1d_TwoTrack_OpenLoop
      - Steelman2_Latent_Action_Queue
      - ShiftReg_ExpectedPrior_1Lane
    """

    VALID_MODES = (
        "Steelman1_B0_JointCritic_Repval",
        "Veto1d_TwoTrack_OpenLoop",
        "Steelman2_Latent_Action_Queue",
        "ShiftReg_ExpectedPrior_1Lane",
    )

    def __init__(
        self,
        mode: str,
        obs_dim: int,
        act_dim: int,
        r2_mods: dict[str, Any],
        d_max: int = 5,
        batch_size: int = 16,
        seq_len: int = 32,
        k_starts: int = 16,
        deter: int = 512,
        hidden: int = 256,
        units: int = 256,
        stoch: int = 32,
        discrete: int = 16,
        imag_horizon: int = 15,
        rep_loss: str = "dreamer",
        lr: float = 1e-4,
        warmup: int = 200,
        compile_mode: str = "reduce-overhead",
        device: str = "cuda:0",
        seed: int = 101,
    ):
        super().__init__()
        assert mode in self.VALID_MODES, f"Unknown mode: {mode}"
        self.mode = mode
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.d_max = int(d_max)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.k_starts = min(int(k_starts), max(1, self.seq_len - self.d_max))
        self.t_start_suffix = self.seq_len - self.k_starts
        self.N_roots = self.batch_size * self.k_starts
        self.imag_horizon = int(imag_horizon)
        self.H_tot = self.imag_horizon + 1
        self.device = torch.device(device)
        self.r2 = r2_mods
        self.r2_dists = r2_mods["distributions"]
        self.rep_loss = str(rep_loss)
        self.np_rng = np.random.default_rng(seed + 7919)
        self.stationary_d_probs = compute_fifo_stationary_probs(self.d_max)

        cfg = build_r2dreamer_config(
            device=device,
            deter=deter,
            hidden=hidden,
            units=units,
            stoch=stoch,
            discrete=discrete,
            imag_horizon=imag_horizon,
            lr=lr,
            warmup=warmup,
            rep_loss=rep_loss,
        )
        self.cfg = cfg
        self.act_entropy = float(cfg.act_entropy)
        self.kl_free = float(cfg.kl_free)
        self.horizon = int(cfg.horizon)
        self.disc = 1.0 - 1.0 / float(self.horizon)
        self.lamb = float(cfg.lamb)
        self.barlow_lambd = float(cfg.r2dreamer.lambd)
        self.slow_target_update = int(cfg.slow_target_update)
        self.slow_target_fraction = float(cfg.slow_target_fraction)
        self._loss_scales = dict(cfg.loss_scales)  # repval=0.3 aligned across ALL 4 arms!

        networks = r2_mods["networks"]
        rssm_mod = r2_mods["rssm"]
        optim_mod = r2_mods["optim"]

        self.return_ema = networks.ReturnEMA(device=self.device)
        shapes = {"state": (self.obs_dim,)}
        self.encoder = networks.MultiEncoder(cfg.encoder, shapes)
        self.embed_size = self.encoder.out_dim
        self.rssm = rssm_mod.RSSM(cfg.rssm, self.embed_size, self.act_dim)
        self.feat_size = self.rssm.feat_size
        self.flat_stoch = self.rssm.flat_stoch

        modules: dict[str, nn.Module] = {"rssm": self.rssm, "encoder": self.encoder}
        if self.rep_loss == "dreamer":
            self.decoder = networks.MultiDecoder(cfg.decoder, self.rssm._deter, self.flat_stoch, shapes)
            modules["decoder"] = self.decoder
        else:
            self.prj = networks.Projector(self.feat_size, self.embed_size)
            modules["projector"] = self.prj

        self.reward = networks.MLPHead(cfg.reward, self.feat_size)
        self.cont = networks.MLPHead(cfg.cont, self.feat_size)
        modules["reward"] = self.reward
        modules["cont"] = self.cont

        if mode in ("Veto1d_TwoTrack_OpenLoop", "ShiftReg_ExpectedPrior_1Lane"):
            self.actor_inp_dim = self.feat_size + self.flat_stoch + 1
            self.critic_inp_dim = self.feat_size + self.actor_inp_dim
        elif mode == "Steelman2_Latent_Action_Queue":
            self.aq_gru = StaticActionQueueGRU(act_dim=self.act_dim, hidden_dim=128)
            modules["aq_gru"] = self.aq_gru
            self.actor_inp_dim = self.feat_size + 128 + 1
            self.critic_inp_dim = self.feat_size + self.actor_inp_dim
        else:  # Steelman1_B0_JointCritic_Repval
            self.actor_inp_dim = self.feat_size
            self.critic_inp_dim = 2 * self.feat_size

        actor_cfg = copy.deepcopy(cfg.actor)
        actor_cfg.shape = (self.act_dim,)
        critic_cfg = copy.deepcopy(cfg.critic)
        self.actor = networks.MLPHead(actor_cfg, self.actor_inp_dim)
        self.value = networks.MLPHead(critic_cfg, self.critic_inp_dim)
        modules["actor"] = self.actor
        modules["value"] = self.value

        self._slow_value = copy.deepcopy(self.value)
        for p in self._slow_value.parameters():
            p.requires_grad_(False)
        self._slow_value_updates = 0

        self._named_params = OrderedDict()
        for mname, mod in modules.items():
            for pname, p in mod.named_parameters():
                self._named_params[f"{mname}.{pname}"] = p

        # Pre-registered static index buffers (ZERO dynamic allocation inside CUDA graph!)
        B, T, K_st, N = self.batch_size, self.seq_len, self.k_starts, self.N_roots
        suffix_t = torch.arange(self.t_start_suffix, T, dtype=torch.long)
        self.register_buffer("_suffix_t", suffix_t)
        self.register_buffer("_b_idx", torch.arange(B, dtype=torch.long)[:, None].expand(B, K_st).reshape(-1))
        self.register_buffer("_t_idx", suffix_t[None, :].expand(B, K_st).reshape(-1))
        self.register_buffer("_bb", torch.arange(B, dtype=torch.long)[:, None].expand(B, K_st))
        self.register_buffer("_tt", suffix_t[None, :].expand(B, K_st))
        self.register_buffer("_n_ar", torch.arange(N, dtype=torch.long))
        self.register_buffer("_k_grid", torch.arange(self.d_max, dtype=torch.long).view(1, self.d_max))
        self.register_buffer("_off_mask", ~torch.eye(self.embed_size, dtype=torch.bool))

        self._clip_grad_agc = optim_mod.clip_grad_agc_
        self._optimizer = FastForeachLaProp(
            self._named_params.values(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps
        )
        self._scheduler = LambdaLR(
            self._optimizer,
            lr_lambda=lambda step: min(1.0, (step + 1) / cfg.warmup) if cfg.warmup else 1.0,
        )
        self.to(self.device)
        self.train()

        # Compile the entire _cal_grad_static function with strict-FP32 CUDA graphs!
        self.compile_mode = str(compile_mode)
        if self.compile_mode and self.compile_mode != "none":
            self._cal_grad_fn = torch.compile(self._cal_grad_static, mode=self.compile_mode)
        else:
            self._cal_grad_fn = self._cal_grad_static

        # Batched deployment state (used strictly uncompiled for inference & eval)
        self._dep_stoch: torch.Tensor | None = None
        self._dep_deter: torch.Tensor | None = None
        self._dep_last_tau: list[int] = []
        self._dep_act_hist: list[list[np.ndarray]] = []

    def _update_slow_target(self) -> None:
        if self._slow_value_updates % self.slow_target_update == 0:
            with torch.no_grad():
                mix = self.slow_target_fraction
                v_params = list(self.value.parameters())
                s_params = list(self._slow_value.parameters())
                torch._foreach_mul_(s_params, 1.0 - mix)
                torch._foreach_add_(s_params, v_params, alpha=mix)
        self._slow_value_updates += 1

    def reset_deployment_batch(self, num_envs: int) -> None:
        s, d = self.rssm.initial(num_envs)
        self._dep_stoch = s
        self._dep_deter = d
        self._dep_last_tau = [-1] * num_envs
        self._dep_act_hist = [[] for _ in range(num_envs)]

    def reset_deployment_env(self, idx: int) -> None:
        assert self._dep_stoch is not None and self._dep_deter is not None
        self._dep_stoch[idx].zero_()
        self._dep_deter[idx].zero_()
        self._dep_last_tau[idx] = -1
        self._dep_act_hist[idx] = []

    @torch.no_grad()
    def act_delayed_batch(
        self,
        packets: list[dict[str, Any]],
        eval_mode: bool = False,
        return_diagnostics: bool = False,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Strictly causal delayed deployment inference (handles arbitrary OOS delays d=8,10!)."""
        E = len(packets)
        if self._dep_stoch is None or self._dep_stoch.shape[0] != E:
            self.reset_deployment_batch(E)

        pending_queues = []
        max_new = 0
        for i, pkt in enumerate(packets):
            if pkt["step_t"] == 0:
                self.reset_deployment_env(i)
            q = [(tau, obs) for tau, obs in pkt["newly_arrived"] if tau > self._dep_last_tau[i]]
            pending_queues.append(q)
            if len(q) > max_new:
                max_new = len(q)

        for q_step in range(max_new):
            active_idx = [i for i in range(E) if q_step < len(pending_queues[i])]
            if not active_idx:
                break
            obs_t = torch.as_tensor(
                np.stack([pending_queues[i][q_step][1] for i in active_idx], axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            embed = self.encoder({"state": obs_t})
            prev_acts, is_firsts = [], []
            for i in active_idx:
                tau = pending_queues[i][q_step][0]
                if tau == 0:
                    prev_acts.append(np.zeros((self.act_dim,), dtype=np.float32))
                    is_firsts.append(True)
                else:
                    prev_acts.append(self._dep_act_hist[i][tau - 1])
                    is_firsts.append(False)
                self._dep_last_tau[i] = tau
            pa_t = torch.as_tensor(np.stack(prev_acts, axis=0), dtype=torch.float32, device=self.device)
            if_t = torch.as_tensor(is_firsts, dtype=torch.bool, device=self.device)
            idx_t = torch.as_tensor(active_idx, dtype=torch.long, device=self.device)
            ns, nd, _ = self.rssm.obs_step(self._dep_stoch[idx_t], self._dep_deter[idx_t], pa_t, embed, if_t)
            self._dep_stoch[idx_t] = ns
            self._dep_deter[idx_t] = nd

        d_effs = np.array([pkt["d_eff"] for pkt in packets], dtype=np.int64)
        max_d_cur = int(d_effs.max()) if E > 0 else 0
        d_eff_t = torch.as_tensor(d_effs, dtype=torch.long, device=self.device)

        if self.mode == "Steelman2_Latent_Action_Queue":
            anchor_feat = self.rssm.get_feat(self._dep_stoch, self._dep_deter)
            L_seq = max(max_d_cur, 1)
            aq_arr = np.zeros((E, L_seq, self.act_dim), dtype=np.float32)
            am_arr = np.zeros((E, L_seq), dtype=np.float32)
            for i, pkt in enumerate(packets):
                for k, a_k in enumerate(pkt["act_queue"]):
                    aq_arr[i, k] = a_k
                    am_arr[i, k] = 1.0
            gru_emb = self.aq_gru(
                torch.as_tensor(aq_arr, dtype=torch.float32, device=self.device),
                torch.as_tensor(am_arr, dtype=torch.float32, device=self.device),
            )
            d_feat = (torch.log1p(d_eff_t.to(torch.float32)) / math.log1p(10.0)).unsqueeze(-1)
            actor_in = torch.cat([anchor_feat, gru_emb, d_feat], dim=-1)
            mu_bel = anchor_feat
        elif self.mode in ("Veto1d_TwoTrack_OpenLoop", "ShiftReg_ExpectedPrior_1Lane"):
            cur_p = self._dep_stoch.clone()
            cur_d = self._dep_deter.clone()
            for step_m in range(max_d_cur):
                active = [i for i in range(E) if step_m < d_effs[i]]
                if not active:
                    break
                idx_t = torch.as_tensor(active, dtype=torch.long, device=self.device)
                a_m = torch.as_tensor(
                    np.stack([packets[i]["act_queue"][step_m] for i in active], axis=0),
                    dtype=torch.float32,
                    device=self.device,
                )
                np_s, np_d = rssm_expected_prior_step(self.rssm, self.r2_dists, cur_p[idx_t], cur_d[idx_t], a_m)
                cur_p[idx_t] = np_s
                cur_d[idx_t] = np_d
            actor_in, mu_bel, _ = rao_blackwell_belief_summary(cur_p, cur_d, d_eff_t)
        else:  # Steelman1_B0_JointCritic_Repval
            cur_s = self._dep_stoch.clone()
            cur_d = self._dep_deter.clone()
            for step_m in range(max_d_cur):
                active = [i for i in range(E) if step_m < d_effs[i]]
                if not active:
                    break
                idx_t = torch.as_tensor(active, dtype=torch.long, device=self.device)
                a_m = torch.as_tensor(
                    np.stack([packets[i]["act_queue"][step_m] for i in active], axis=0),
                    dtype=torch.float32,
                    device=self.device,
                )
                ns, nd = self.rssm.img_step(cur_s[idx_t], cur_d[idx_t], a_m)
                cur_s[idx_t] = ns
                cur_d[idx_t] = nd
            actor_in = self.rssm.get_feat(cur_s, cur_d)
            mu_bel = actor_in

        dist = self.actor(actor_in)
        act_t = torch.clamp(dist.mode if eval_mode else dist.rsample(), -1.0, 1.0)
        acts_np = act_t.detach().cpu().numpy().astype(np.float32)
        for i in range(E):
            self._dep_act_hist[i].append(acts_np[i].copy())

        diags: list[dict[str, Any]] = []
        if return_diagnostics:
            v_est = self.value(torch.cat([mu_bel, actor_in], dim=-1)).mode()[:, 0]
            v_np = v_est.detach().cpu().numpy()
            mu_np = mu_bel.detach().cpu().numpy()
            for i in range(E):
                diags.append({"value_est": float(v_np[i]), "belief_mu": mu_np[i], "d_eff": int(d_effs[i])})
        return acts_np, diags

    @torch.no_grad()
    def _single_pass_shift_lanes_static(
        self, post_stoch: torch.Tensor, post_deter: torch.Tensor, action: torch.Tensor, use_expected_prior: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, S, C = post_stoch.shape
        D = post_deter.shape[-1]
        lanes_s = [post_stoch]
        lanes_d = [post_deter]
        act_shift = action[:, 1:].reshape(B * (T - 1), self.act_dim)
        for m in range(1, self.d_max + 1):
            ps = lanes_s[m - 1][:, :-1].reshape(B * (T - 1), S, C)
            pd = lanes_d[m - 1][:, :-1].reshape(B * (T - 1), D)
            if use_expected_prior:
                ns, nd = rssm_expected_prior_step(self.rssm, self.r2_dists, ps, pd, act_shift)
            else:
                ns, nd = self.rssm.img_step(ps, pd, act_shift)
            lanes_s.append(torch.cat([post_stoch[:, 0:1], ns.reshape(B, T - 1, S, C)], dim=1))
            lanes_d.append(torch.cat([post_deter[:, 0:1], nd.reshape(B, T - 1, D)], dim=1))
        return torch.stack(lanes_s, dim=2), torch.stack(lanes_d, dim=2)

    @torch.no_grad()
    def _lambda_return_static(
        self,
        last: torch.Tensor,
        term: torch.Tensor,
        reward: torch.Tensor,
        boot: torch.Tensor,
    ) -> torch.Tensor:
        live = (1.0 - term.to(torch.float32))[:, 1:] * self.disc
        cont = (1.0 - last.to(torch.float32))[:, 1:] * self.lamb
        interm = reward[:, 1:] + (1.0 - cont) * live * boot[:, 1:]
        out = [boot[:, -1]]
        L = live.shape[1]
        for i in range(L - 1, -1, -1):
            out.append(interm[:, i] + live[:, i] * cont[:, i] * out[-1])
        return torch.stack(list(reversed(out))[:-1], dim=1)

    def _cal_grad_static(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        is_first: torch.Tensor,
        is_last: torch.Tensor,
        is_terminal: torch.Tensor,
        d0_raw: torch.Tensor,
        d_chain_raw: torch.Tensor,
        d_rep_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """100% static-shape strict-FP32 forward + backward pass (CUDA-graph capturable)."""
        B, T = self.batch_size, self.seq_len
        K_st, N, H_tot = self.k_starts, self.N_roots, self.H_tot
        S_dim, C_dim, D_dim = self.rssm._stoch, self.rssm._discrete, self.rssm._deter
        to_f32 = self.r2["tools"].to_f32

        # === 1. World Model ===
        initial = self.rssm.initial(B)
        embed = self.encoder({"state": state})
        post_stoch, post_deter, post_logit = self.rssm.observe(embed, action, initial, is_first)
        _, prior_logit = self.rssm.prior(post_deter)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        feat = self.rssm.get_feat(post_stoch, post_deter)

        l_dyn = torch.mean(dyn_loss)
        l_rep = torch.mean(rep_loss)
        l_rew = torch.mean(-self.reward(feat).log_prob(to_f32(reward)))
        l_con = torch.mean(-self.cont(feat).log_prob(1.0 - to_f32(is_terminal).unsqueeze(-1)))
        if self.rep_loss == "dreamer":
            l_rep_aux = torch.mean(-self.decoder(post_stoch, post_deter)["state"].log_prob(state))
            aux_scale = self._loss_scales["recon"]
        else:
            x1 = self.prj(feat.reshape(B * T, -1))
            x2 = embed.reshape(B * T, -1).detach()
            x1_n = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
            x2_n = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)
            c_mat = torch.mm(x1_n.T, x2_n) / float(B * T)
            l_rep_aux = (torch.diagonal(c_mat) - 1.0).pow(2).sum() + self.barlow_lambd * c_mat[self._off_mask].pow(2).sum()
            aux_scale = self._loss_scales["barlow"]

        # === 2. Safe Episode-Age Clamping & Single-Pass Shared Shift Lanes ===
        post_stoch_det = post_stoch.detach()
        post_deter_det = post_deter.detach()
        post_feat_det = feat.detach()

        with torch.no_grad():
            sf_list = [torch.zeros((B,), dtype=torch.long, device=self.device)]
            for t in range(1, T):
                sf_list.append(torch.where(is_first[:, t], torch.zeros_like(sf_list[-1]), sf_list[-1] + 1))
            sf = torch.stack(sf_list, dim=1)  # (B, T)

            sf_roots = sf[self._b_idx, self._t_idx]
            d0_t = torch.minimum(d0_raw, sf_roots)
            # Clamp d_chain[:, h] <= sf_roots + h so episode boundary is never crossed
            h_offs = torch.arange(H_tot, dtype=torch.long, device=self.device).view(1, H_tot)
            d_chain = torch.minimum(d_chain_raw, torch.clamp(sf_roots.unsqueeze(1) + h_offs, max=self.d_max))
            d_chain[:, 0] = d0_t
            d_rep = torch.minimum(d_rep_raw, sf[:, self.t_start_suffix :])

            if self.mode in ("ShiftReg_ExpectedPrior_1Lane", "Veto1d_TwoTrack_OpenLoop"):
                lanes_s, lanes_d = self._single_pass_shift_lanes_static(
                    post_stoch_det, post_deter_det, action, use_expected_prior=True
                )
            elif self.mode == "Steelman1_B0_JointCritic_Repval":
                lanes_s, lanes_d = self._single_pass_shift_lanes_static(
                    post_stoch_det, post_deter_det, action, use_expected_prior=False
                )
            else:
                lanes_s, lanes_d = None, None

            # === 3. Imagination Rollout (100% static shapes, no_grad on dynamics) ===
            if self.mode == "Steelman1_B0_JointCritic_Repval":
                cur_s = lanes_s[self._b_idx, self._t_idx, d0_t]
                cur_d = lanes_d[self._b_idx, self._t_idx, d0_t]
                plant_list, act_in_list, act_list = [], [], []
                for _ in range(H_tot):
                    f_h = self.rssm.get_feat(cur_s, cur_d)
                    act_h = self.actor(f_h).rsample()
                    plant_list.append(f_h)
                    act_in_list.append(f_h)
                    act_list.append(act_h)
                    cur_s, cur_d = self.rssm.img_step(cur_s, cur_d, act_h)
                plant_feats = torch.stack(plant_list, dim=1)
                actor_ins = torch.stack(act_in_list, dim=1)
                critic_ins = torch.cat([plant_feats, actor_ins], dim=-1)
                imag_actions = torch.stack(act_list, dim=1)

            elif self.mode == "Veto1d_TwoTrack_OpenLoop":
                p_s = post_stoch_det[self._b_idx, self._t_idx]
                p_d = post_deter_det[self._b_idx, self._t_idx]
                b_p = lanes_s[self._b_idx, self._t_idx, d0_t]
                b_d = lanes_d[self._b_idx, self._t_idx, d0_t]
                plant_list, act_in_list, act_list = [], [], []
                for h in range(H_tot):
                    f_plant = self.rssm.get_feat(p_s, p_d)
                    d_ol = torch.clamp(d0_t + h, max=self.d_max + self.imag_horizon)
                    phi_rb, _, _ = rao_blackwell_belief_summary(b_p, b_d, d_ol)
                    act_h = self.actor(phi_rb).rsample()
                    plant_list.append(f_plant)
                    act_in_list.append(phi_rb)
                    act_list.append(act_h)
                    p_s, p_d = self.rssm.img_step(p_s, p_d, act_h)
                    b_p, b_d = rssm_expected_prior_step(self.rssm, self.r2_dists, b_p, b_d, act_h)
                plant_feats = torch.stack(plant_list, dim=1)
                actor_ins = torch.stack(act_in_list, dim=1)
                critic_ins = torch.cat([plant_feats, actor_ins], dim=-1)
                imag_actions = torch.stack(act_list, dim=1)

            elif self.mode == "Steelman2_Latent_Action_Queue":
                p_s = post_stoch_det[self._b_idx, self._t_idx]
                p_d = post_deter_det[self._b_idx, self._t_idx]
                ring_f_list = [post_feat_det[self._b_idx, torch.clamp(self._t_idx - m, min=0)] for m in range(self.d_max + 1)]
                ring_feat = torch.stack(ring_f_list, dim=1)  # (N, D_max+1, F)
                ring_a_list = [action[self._b_idx, torch.clamp(self._t_idx - m, min=0)] for m in range(self.d_max)]
                ring_act = torch.stack(ring_a_list, dim=1)  # (N, D_max, A)

                plant_list, act_in_list, act_list = [], [], []
                aq_seq_list, aq_mask_list, anchor_list = [], [], []
                for h in range(H_tot):
                    f_plant = self.rssm.get_feat(p_s, p_d)
                    ring_feat_cur = torch.cat([f_plant.unsqueeze(1), ring_feat[:, 1:]], dim=1)
                    d_h = d_chain[:, h]  # (N,)
                    anchor_f = ring_feat_cur[self._n_ar, d_h]  # (N, F)
                    # Branchless chronological action-queue gather (100% CUDA-graph compatible!)
                    valid_m = (self._k_grid < d_h.unsqueeze(1)).to(torch.float32)  # (N, D_max)
                    r_idx = torch.clamp(d_h.unsqueeze(1) - 1 - self._k_grid, min=0, max=self.d_max - 1)
                    aq_seq = torch.gather(
                        ring_act, 1, r_idx.unsqueeze(-1).expand(N, self.d_max, self.act_dim)
                    ) * valid_m.unsqueeze(-1)
                    gru_emb = self.aq_gru(aq_seq, valid_m)
                    d_feat = (torch.log1p(d_h.to(torch.float32)) / math.log1p(10.0)).unsqueeze(-1)
                    phi_aq = torch.cat([anchor_f, gru_emb, d_feat], dim=-1)
                    act_h = self.actor(phi_aq).rsample()

                    plant_list.append(f_plant)
                    act_in_list.append(phi_aq)
                    act_list.append(act_h)
                    aq_seq_list.append(aq_seq)
                    aq_mask_list.append(valid_m)
                    anchor_list.append(anchor_f)

                    p_s, p_d = self.rssm.img_step(p_s, p_d, act_h)
                    ring_feat = torch.cat([f_plant.unsqueeze(1), ring_feat_cur[:, :-1]], dim=1)
                    ring_act = torch.cat([act_h.unsqueeze(1), ring_act[:, :-1]], dim=1)

                plant_feats = torch.stack(plant_list, dim=1)
                actor_ins = torch.stack(act_in_list, dim=1)
                critic_ins = torch.cat([plant_feats, actor_ins], dim=-1)
                imag_actions = torch.stack(act_list, dim=1)
                imag_aq_seq = torch.stack(aq_seq_list, dim=1)
                imag_aq_mask = torch.stack(aq_mask_list, dim=1)
                imag_anchor_f = torch.stack(anchor_list, dim=1)

            else:  # ShiftReg_ExpectedPrior_1Lane (P0-2 Primary Method)
                p_s = post_stoch_det[self._b_idx, self._t_idx]
                p_d = post_deter_det[self._b_idx, self._t_idx]
                reg_p = lanes_s[self._b_idx, self._t_idx, 1:]
                reg_d = lanes_d[self._b_idx, self._t_idx, 1:]
                plant_list, act_in_list, act_list = [], [], []
                n_streams = 1 + self.d_max
                for h in range(H_tot):
                    f_plant = self.rssm.get_feat(p_s, p_d)
                    all_p = torch.cat([p_s.unsqueeze(1), reg_p], dim=1)
                    all_d = torch.cat([p_d.unsqueeze(1), reg_d], dim=1)
                    d_h = d_chain[:, h]
                    phi_rb, _, _ = rao_blackwell_belief_summary(all_p[self._n_ar, d_h], all_d[self._n_ar, d_h], d_h)
                    act_h = self.actor(phi_rb).rsample()
                    plant_list.append(f_plant)
                    act_in_list.append(phi_rb)
                    act_list.append(act_h)

                    src_reg_p = torch.cat([p_s.unsqueeze(1), reg_p[:, :-1]], dim=1)
                    src_reg_d = torch.cat([p_d.unsqueeze(1), reg_d[:, :-1]], dim=1)
                    in_s = torch.cat([p_s.unsqueeze(1), src_reg_p], dim=1).reshape(N * n_streams, S_dim, C_dim)
                    in_d = torch.cat([p_d.unsqueeze(1), src_reg_d], dim=1).reshape(N * n_streams, D_dim)
                    in_a = act_h.unsqueeze(1).expand(N, n_streams, self.act_dim).reshape(N * n_streams, self.act_dim)

                    nxt_d_all = self.rssm._deter_net(in_s, in_d, in_a)
                    nxt_logit_all = self.rssm._img_net(nxt_d_all).reshape(N, n_streams, S_dim, C_dim)
                    nxt_d_all = nxt_d_all.reshape(N, n_streams, D_dim)
                    p_s = self.rssm.get_dist(nxt_logit_all[:, 0]).rsample()
                    p_d = nxt_d_all[:, 0]
                    reg_p = torch.exp(self.r2_dists.unimix_logits(nxt_logit_all[:, 1:], self.rssm._unimix_ratio))
                    reg_d = nxt_d_all[:, 1:]

                plant_feats = torch.stack(plant_list, dim=1)
                actor_ins = torch.stack(act_in_list, dim=1)
                critic_ins = torch.cat([plant_feats, actor_ins], dim=-1)
                imag_actions = torch.stack(act_list, dim=1)

            # Imagined returns on Track-1 plant
            imag_reward = self.reward(plant_feats).mode()
            imag_cont = self.cont(plant_feats).mean
            imag_value = self.value(critic_ins).mode()
            imag_slow_value = self._slow_value(critic_ins).mode()
            weight = torch.cumprod(imag_cont * self.disc, dim=1)
            ret = self._lambda_return_static(torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_reward, imag_value)
            _, ret_scale = self.return_ema(ret)
            adv = (ret - imag_value[:, :-1]) / ret_scale

        # === 4. Actor & Critic Losses ===
        if self.mode == "Steelman2_Latent_Action_Queue":
            gru_live = self.aq_gru(
                imag_aq_seq.reshape(N * H_tot, self.d_max, self.act_dim),
                imag_aq_mask.reshape(N * H_tot, self.d_max),
            ).reshape(N, H_tot, 128)
            d_feat_live = (torch.log1p(d_chain.to(torch.float32)) / math.log1p(10.0)).unsqueeze(-1)
            actor_in_live = torch.cat([imag_anchor_f.detach(), gru_live, d_feat_live], dim=-1)
            critic_in_live = torch.cat([plant_feats.detach(), actor_in_live], dim=-1)
        else:
            actor_in_live = actor_ins.detach()
            critic_in_live = critic_ins.detach()

        policy_dist = self.actor(actor_in_live)
        logpi = policy_dist.log_prob(imag_actions.detach())[:, :-1].unsqueeze(-1)
        entropy = policy_dist.entropy()[:, :-1].unsqueeze(-1)
        l_policy = torch.mean(weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy))

        imag_val_dist = self.value(critic_in_live)
        tar_padded = torch.cat([ret, torch.zeros_like(ret[:, -1:])], dim=1)
        l_value = torch.mean(
            weight[:, :-1].detach()
            * (-imag_val_dist.log_prob(tar_padded.detach()) - imag_val_dist.log_prob(imag_slow_value.detach()))[:, :-1].unsqueeze(-1)
        )

        # === 5. Restored Replay Value Loss (repval=0.3 aligned across ALL 4 arms) ===
        rep_last = to_f32(is_last[:, self.t_start_suffix :]).unsqueeze(-1)
        rep_term = to_f32(is_terminal[:, self.t_start_suffix :]).unsqueeze(-1)
        rep_rew = to_f32(reward[:, self.t_start_suffix :])
        rep_feat_suf = feat[:, self.t_start_suffix :]
        boot_suf = ret[:, 0].reshape(B, K_st, 1)

        with torch.no_grad():
            if self.mode in ("ShiftReg_ExpectedPrior_1Lane", "Veto1d_TwoTrack_OpenLoop"):
                rep_phi, _, _ = rao_blackwell_belief_summary(
                    lanes_s[self._bb, self._tt, d_rep], lanes_d[self._bb, self._tt, d_rep], d_rep
                )
            elif self.mode == "Steelman2_Latent_Action_Queue":
                anc_f = post_feat_det[self._bb, torch.clamp(self._tt - d_rep, min=0)]
                # Branchless gather of chronological replay actions for repval
                k_g = self._k_grid.view(1, 1, self.d_max)
                vm_r = (k_g < d_rep.unsqueeze(-1)).to(torch.float32)  # (B, K_st, D_max)
                ta_r = torch.clamp(self._tt.unsqueeze(-1) - d_rep.unsqueeze(-1) + 1 + k_g, min=0, max=T - 1)
                aq_r = action[self._bb.unsqueeze(-1), ta_r] * vm_r.unsqueeze(-1)
                g_rep = self.aq_gru(
                    aq_r.reshape(B * K_st, self.d_max, self.act_dim), vm_r.reshape(B * K_st, self.d_max)
                ).reshape(B, K_st, 128)
                df_rep = (torch.log1p(d_rep.to(torch.float32)) / math.log1p(10.0)).unsqueeze(-1)
                rep_phi = torch.cat([anc_f, g_rep, df_rep], dim=-1)
            else:  # Steelman1_B0_JointCritic_Repval
                rep_phi = self.rssm.get_feat(lanes_s[self._bb, self._tt, d_rep], lanes_d[self._bb, self._tt, d_rep])

            rep_in_det = torch.cat([rep_feat_suf.detach(), rep_phi], dim=-1)
            rep_slow = self._slow_value(rep_in_det).mode()
            rep_ret = self._lambda_return_static(rep_last, rep_term, rep_rew, boot_suf)
            rep_ret_padded = torch.cat([rep_ret, torch.zeros_like(rep_ret[:, -1:])], dim=1)

        rep_val_dist = self.value(torch.cat([rep_feat_suf, rep_phi.detach()], dim=-1))
        rep_w = 1.0 - rep_last
        l_repval = torch.mean(
            rep_w[:, :-1]
            * (-rep_val_dist.log_prob(rep_ret_padded.detach()) - rep_val_dist.log_prob(rep_slow.detach()))[:, :-1].unsqueeze(-1)
        )

        total_loss = (
            l_dyn * self._loss_scales["dyn"]
            + l_rep * self._loss_scales["rep"]
            + l_rep_aux * aux_scale
            + l_rew * self._loss_scales["rew"]
            + l_con * self._loss_scales["con"]
            + l_policy * self._loss_scales["policy"]
            + l_value * self._loss_scales["value"]
            + l_repval * self._loss_scales["repval"]
        )
        total_loss.backward()
        return total_loss.detach(), l_value.detach(), l_policy.detach()

    def update(self, data: dict[str, torch.Tensor]) -> dict[str, float]:
        """One strict-FP32 gradient update with full-step compiled CUDA graph."""
        self._update_slow_target()

        # Pre-sample FIFO arrival chains on CPU outside the compiled graph (0.1 ms)
        d0_np = self.np_rng.choice(self.d_max + 1, size=self.N_roots, p=self.stationary_d_probs)
        d_chain_np = sample_fifo_monotonic_arrival_ages(
            self.N_roots, self.H_tot, self.d_max, self.np_rng, init_ages=d0_np
        )
        d_rep_np = sample_fifo_monotonic_arrival_ages(
            self.batch_size, self.k_starts, self.d_max, self.np_rng, init_ages=None
        )
        d0_t = torch.as_tensor(d0_np, dtype=torch.long, device=self.device)
        d_chain_t = torch.as_tensor(d_chain_np, dtype=torch.long, device=self.device)
        d_rep_t = torch.as_tensor(d_rep_np, dtype=torch.long, device=self.device)

        torch.compiler.cudagraph_mark_step_begin()
        self._optimizer.zero_grad(set_to_none=True)
        tot_l, val_l, pol_l = self._cal_grad_fn(
            data["state"],
            data["action"],
            data["reward"],
            data["is_first"],
            data["is_last"],
            data["is_terminal"],
            d0_t,
            d_chain_t,
            d_rep_t,
        )

        grads = [p.grad for p in self._named_params.values() if p.grad is not None]
        n_bad = int((~torch.isfinite(torch.stack(torch._foreach_norm(grads)))).sum()) if grads else 0
        if n_bad == 0:
            self._clip_grad_agc(self._named_params.values(), float(self.cfg.agc), float(self.cfg.pmin), foreach=True)
            self._optimizer.step()
            self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)

        return {
            "loss_total": float(tot_l.item()),
            "loss_value": float(val_l.item()),
            "loss_policy": float(pol_l.item()),
            "nonfinite_grads": n_bad,
        }
