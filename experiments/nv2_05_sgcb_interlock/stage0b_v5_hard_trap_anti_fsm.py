#!/usr/bin/env python3
"""
NV2-05 Hard Unsaturated 3D Companion Suite (G25 Guard + Anti-Relative-FSM Stress Test, FP32)
Adds three realistic physical complexities to 3D 7-DoF Franka Panda Hidden Interlock Lockbox:
  1) Compliant-Bumper Dead-End Trap: the decoy latch has the SAME low initial stiffness as an
     unlocked latch (K_unlocked) but hits an internal rigid mechanical stop at 4.5mm with shear-pin
     jam limit F_jam -> fools hand-crafted `min(K_eff)` relative-stiffness FSMs!
  2) Realistic proprioceptive/tactile sensor noise (12% multiplicative noise on measured F, dx).
  3) Tight horizon budget H = 7 steps (exhaustive 4+1+3+1=9 step scanning times out; forces
     learned early-stop exploitation as soon as posterior safety & progress confidence is met!).
Zero changes to our core algorithm (`SlotBeliefWorldModel` + `train_slot_d2c` imported unchanged!).
Benchmarks ALL 6 arms on the same physical GPU:
  - veto1_rel_stiffness_fsm (strongest hand-crafted cross-latch relative min(K) early-stop FSM!)
  - veto1_fixed_thresh_fsm
  - steelman_slot_ppo_40act (same SlotBelief + same 40-action grid, On-Policy PPO)
  - ablation_no_safety_gate
  - ablation_no_rel_slot
  - ours_slot_d2c (unchanged zero-privilege Slot-D2C!)
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np
import torch

import tier1_harness as th
import stage0a_3d_panda_interlock_probe as s0a
import stage0b_v4_slot_d2c_duel as s0b


class HardTrapLockboxEnv(s0a.PandaInterlockLockboxEnv):
    """3D Panda Interlock Lockbox with Compliant-Bumper Trap, 12% Sensor Noise, and Tight H=7 Budget."""
    MAX_STEPS = 7

    def __init__(self, noise_std: float = 0.12):
        self._noise_std = float(noise_std)
        self._noise_rng = np.random.default_rng(0)
        self._bumper_trap_idx = 3
        super().__init__()

    def _apply_latch_physics(self, active_latch: int, in_friction_zone: list[bool]):
        m = self.sim.model._model
        for k in range(4):
            jid = self._latch_jids[k]
            dadr = self._latch_dadr[k]
            if self._opened[k]:
                m.jnt_range[jid] = np.array([0.042, 0.055])
                m.jnt_stiffness[jid] = 200.0
                m.dof_frictionloss[dadr] = 25.0
                m.dof_damping[dadr] = 30.0
            elif k == active_latch:
                m.jnt_range[jid] = np.array([0.0, 0.055])
                if not in_friction_zone[k]:
                    m.jnt_stiffness[jid] = self._latent["k_unlocked"]
                    m.dof_frictionloss[dadr] = 0.6
                    m.dof_damping[dadr] = 10.0
                else:
                    m.jnt_stiffness[jid] = 30.0
                    m.dof_frictionloss[dadr] = self._latent["f_act"]
                    m.dof_damping[dadr] = 14.0
            elif k == self._bumper_trap_idx:
                # Compliant-Bumper Dead-End Trap: SAME soft initial stiffness K_unlocked,
                # but hits rigid mechanical shear-pin stop at 3.8mm!
                m.jnt_range[jid] = np.array([0.0, 0.0038])
                m.jnt_stiffness[jid] = self._latent["k_unlocked"] * 0.85
                m.dof_frictionloss[dadr] = 0.4
                m.dof_damping[dadr] = 10.0
            else:
                m.jnt_range[jid] = np.array([0.0, 0.008])
                m.jnt_stiffness[jid] = self._latent["k_locked"]
                m.dof_frictionloss[dadr] = 0.6
                m.dof_damping[dadr] = 22.0

    def reset_with_spec(self, ep_seed: int, fixed_regime: int | None = None):
        self._noise_rng = np.random.default_rng(ep_seed + 99991)
        obs0, priv, lat = super().reset_with_spec(ep_seed, fixed_regime)
        # Designate one of the two non-chain latches as the Compliant-Bumper Dead-End Trap
        non_chain = [k for k in range(4) if k not in lat["chain"]]
        self._bumper_trap_idx = int(non_chain[0])
        self._apply_latch_physics(lat["chain"][0], [False] * 4)
        mujoco.mj_forward(self.sim.model._model, self.sim.data._data)
        return obs0, priv, {**lat, "bumper_trap": self._bumper_trap_idx}

    def step_macro(self, act_3d: np.ndarray):
        obs_vec, priv, rew, done, info = super().step_macro(act_3d)
        # Inject realistic 12% multiplicative tactile/displacement measurement noise
        if self._noise_std > 0.0:
            n_f = float(np.clip(1.0 + self._noise_rng.normal(0.0, self._noise_std), 0.65, 1.35))
            n_x = float(np.clip(1.0 + self._noise_rng.normal(0.0, self._noise_std), 0.65, 1.35))
            fx = max(0.0, float(obs_vec[12]) * 15.0 * n_f)
            dx = max(0.0, float(obs_vec[13]) / 25.0 * n_x)
            k_noisy = fx / max(dx * 1000.0, 0.25)
            obs_vec[12] = fx / 15.0
            obs_vec[13] = dx * 25.0
            obs_vec[14] = math.log(max(k_noisy, 0.05)) / 3.0
        return obs_vec, priv, rew, done, info


def _hard_worker_loop(conn):
    env = HardTrapLockboxEnv(noise_std=0.12)
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            ep_seed, fixed_regime = payload
            conn.send(env.reset_with_spec(ep_seed, fixed_regime))
        elif cmd == "step":
            conn.send(env.step_macro(payload))
        elif cmd == "close":
            env.close()
            conn.close()
            break


class VecHardTrapPanda(s0a.VecLockboxPanda):
    def __init__(self, n_workers: int):
        self.n_workers = n_workers
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(n_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_hard_worker_loop, args=(child,), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)


class RelativeStiffnessFSM:
    """
    Strongest hand-crafted cross-latch relative stiffness FSM for tight H=7 budget:
    - Stage 0 (4 unopened): safely probes up to 3 latches at 5.0N (or stops early if K < 0.45 * K_max_seen),
      then pushes the latch with minimum measured K_eff at 15.5N!
    - Stage 1 (3 unopened): safely probes up to 2 latches at 5.0N, then pushes minimum K_eff at 15.5N!
    - Naturally vulnerable to the Compliant-Bumper Trap (which has low K_eff but hits rigid stop at 3.8mm)
      and 12% tactile noise under tight H=7 steps!
    """
    def __init__(self, B: int):
        self.B = B
        self.k_mem = [{} for _ in range(B)]
        self.prev_opened = np.zeros(B, dtype=np.int32)
        self.last_latch = np.zeros(B, dtype=np.int32)
        self.last_mode = ["probe"] * B

    def act(self, obs: np.ndarray) -> np.ndarray:
        acts = np.zeros((self.B, 3), dtype=np.float32)
        for i in range(self.B):
            opened = obs[i, 4:8] > 0.5
            oc = int(opened.sum())
            if obs[i, 0] > 0.0:
                if oc > self.prev_opened[i]:
                    self.prev_opened[i] = oc
                    self.k_mem[i].clear()
                elif self.last_mode[i] == "probe":
                    self.k_mem[i][int(self.last_latch[i])] = math.exp(float(obs[i, 14]) * 3.0)

            unopened = [k for k in range(4) if not opened[k]]
            unprobed = [k for k in unopened if k not in self.k_mem[i]]
            max_probes = 3 if oc == 0 else 2

            # Early stop if we already probed >=2 and found a clearly softer latch (< 0.45x max seen)
            ks = list(self.k_mem[i].values())
            early_ready = (len(ks) >= 2 and min(ks) < 0.45 * max(ks))
            if (len(self.k_mem[i]) >= max_probes or len(unprobed) == 0 or early_ready) and len(self.k_mem[i]) > 0:
                # Commit push to minimum K_eff latch!
                best_k = min(self.k_mem[i], key=lambda k: self.k_mem[i][k])
                self.last_latch[i] = best_k
                self.last_mode[i] = "push"
                f_cmd, dy_cmd = 15.5, 0.050
            else:
                pick_k = unprobed[0] if unprobed else unopened[0]
                self.last_latch[i] = pick_k
                self.last_mode[i] = "probe"
                f_cmd, dy_cmd = 5.0, 0.012

            acts[i, 0] = -0.75 + 0.5 * float(self.last_latch[i])
            acts[i, 1] = np.clip((f_cmd - 2.6) / 14.0 * 2.0 - 1.0, -1.0, 1.0)
            acts[i, 2] = np.clip((dy_cmd - 0.006) / 0.046 * 2.0 - 1.0, -1.0, 1.0)
        return acts


def eval_rel_fsm(vec: VecHardTrapPanda, eval_seeds: list[int], eval_regimes: list[int]):
    B = vec.n_workers
    records = []
    for start in range(0, len(eval_seeds), B):
        bs, br = eval_seeds[start:start + B], eval_regimes[start:start + B]
        pad = B - len(bs)
        if pad > 0:
            bs = bs + [eval_seeds[-1]] * pad
            br = br + [eval_regimes[-1]] * pad
        obs, _, _ = vec.reset_batch(bs, br)
        active = np.ones(B, dtype=bool)
        if pad > 0:
            active[B - pad:] = False
        sm = RelativeStiffnessFSM(B)
        final_inf = [{"success": False, "jammed": False, "stage": 0, "regime_id": br[i]} for i in range(B)]
        for _ in range(HardTrapLockboxEnv.MAX_STEPS):
            if not active.any():
                break
            act = sm.act(obs)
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
    avg_steps = float(np.mean([r.get("steps_used", HardTrapLockboxEnv.MAX_STEPS) for r in records]))
    per_reg = {rname: round(float(np.mean([r["success"] for r in records if r["regime_id"] == rid])), 4) for rid, rname in enumerate(s0a.REGIME_NAMES)}
    return {"sr": round(sr, 4), "jam_rate": round(jr, 4), "stage1_rate": round(s1, 4), "avg_steps": round(avg_steps, 2), "per_regime_sr": per_reg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_rounds", type=int, default=80)
    ap.add_argument("--warmup_rounds", type=int, default=14)
    ap.add_argument("--n_workers", type=int, default=24)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--out_json", type=str, default="results/stage0b_v5_hard_trap_anti_fsm.json")
    args = ap.parse_args()

    # Patch MAX_STEPS globally for imported train loops so everything uses H=7 strictly!
    s0a.PandaInterlockLockboxEnv.MAX_STEPS = 7

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(777)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    chk = HardTrapLockboxEnv(noise_std=0.12)
    obs_by_reg = {rname: chk.reset_with_spec(55555, rid)[0] for rid, rname in enumerate(s0a.REGIME_NAMES)}
    chk.close()
    t0_leak = th.assert_zero_t0_leakage(obs_by_reg, atol=1e-6, window_name="t=0_hard_trap_lockbox")
    print(f"[Precheck 1/2] Zero t=0 leakage PASS: max|diff|={t0_leak['max_abs_diff']:.3e}", flush=True)

    arms_list = [
        "veto1_rel_stiffness_fsm", "veto1_fixed_thresh_fsm",
        "steelman_slot_ppo_40act", "ablation_no_safety_gate",
        "ablation_no_rel_slot", "ours_slot_d2c",
    ]
    parity = th.assert_arm_parity({
        a: {"action_dim": 3, "obs_dim": 16, "max_steps": 7, "action_limit": 1.0, "control_hz": 20}
        for a in arms_list
    })

    eval_seeds = [777000 + i for i in range(args.n_eval)]
    eval_regimes = [i % 4 for i in range(args.n_eval)]
    vec = VecHardTrapPanda(args.n_workers)
    results = {}
    try:
        results["veto1_rel_stiffness_fsm"] = eval_rel_fsm(vec, eval_seeds, eval_regimes)
        ev = results["veto1_rel_stiffness_fsm"]
        print(f"==> [{'veto1_rel_stiffness_fsm':28s}] EVAL SR={ev['sr']*100:5.1f}% | jam={ev['jam_rate']*100:4.1f}% | s1={ev['stage1_rate']*100:4.1f}% | steps={ev['avg_steps']:.2f} | reg={ev['per_regime_sr']}", flush=True)

        results["veto1_fixed_thresh_fsm"] = s0a.eval_arm(vec, eval_seeds, eval_regimes, steelman="fixed_thresh", device=device)
        ev2 = results["veto1_fixed_thresh_fsm"]
        print(f"==> [{'veto1_fixed_thresh_fsm':28s}] EVAL SR={ev2['sr']*100:5.1f}% | jam={ev2['jam_rate']*100:4.1f}% | s1={ev2['stage1_rate']*100:4.1f}% | reg={ev2['per_regime_sr']}", flush=True)

        results["ours_slot_d2c"] = s0b.train_slot_d2c(
            vec, "ours_slot_d2c", True, True,
            args.n_rounds, args.warmup_rounds, 0.22, 0.40,
            777, eval_seeds, eval_regimes, device,
        )
        results["ablation_no_safety_gate"] = s0b.train_slot_d2c(
            vec, "ablation_no_safety_gate", False, True,
            args.n_rounds, args.warmup_rounds, 0.22, 0.40,
            777, eval_seeds, eval_regimes, device,
        )
        results["ablation_no_rel_slot"] = s0b.train_slot_d2c(
            vec, "ablation_no_rel_slot", True, False,
            args.n_rounds, args.warmup_rounds, 0.22, 0.40,
            777, eval_seeds, eval_regimes, device,
        )
        results["steelman_slot_ppo_40act"] = s0b.train_slot_ppo_40(
            vec, args.n_rounds * 2, 777, eval_seeds, eval_regimes, device,
        )
    finally:
        vec.close()

    ours_sr = results["ours_slot_d2c"]["sr"]
    best_ref_k = max([k for k in results if k != "ours_slot_d2c"], key=lambda k: results[k]["sr"])
    best_ref_sr = results[best_ref_k]["sr"]
    delta_net_pp = round((ours_sr - best_ref_sr) * 100.0, 2)
    payload = {
        "probe_name": "NV2_05_HardTrap_Noisy_H7_AntiRelFSM_Suite",
        "fp32_info": fp_info,
        "t0_leakage": t0_leak,
        "arm_parity": parity,
        "arms": results,
        "strongest_reference_key": best_ref_k,
        "delta_net_pp": delta_net_pp,
        "total_wall_s": round(time.time() - t0, 1),
    }
    sha = th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n=== HARD TRAP ANTI-FSM SUITE DONE | Ours={ours_sr*100:.1f}% vs BestRef({best_ref_k})={best_ref_sr*100:.1f}% (Δ_net={delta_net_pp:+.1f}pp) | sha={sha[:16]} ===", flush=True)


if __name__ == "__main__":
    main()
