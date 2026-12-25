#!/usr/bin/env python3
"""Quick 90-second calibration probe for authentic converged Gaussian BC & 5-comp MDN-GMM priors."""
import json
import time
import numpy as np
import torch
from bp_q2rl_metaworld import (
    MetaWorldSparseEnv,
    GaussianBCPrior,
    MDNGMMPrior,
    eval_prior_batch,
)
try:
    from experiments.common import tier1_harness
except ImportError:
    import tier1_harness


def eval_both(prior, envs, max_steps, device, seed, k_bok=8):
    prior.eval()
    tasks = list(range(50))
    n_par = len(envs)
    out = {}
    for mode in ("sampled", "argmax", "bok8"):
        succs = np.zeros(50, dtype=np.float32)
        with torch.no_grad():
            for start in range(0, 50, n_par):
                bt = tasks[start : start + n_par]
                m = len(bt)
                obs_b = np.stack([envs[i].reset_task(bt[i], ep_seed=800000 + seed * 1000 + bt[i]) for i in range(m)], axis=0)
                active = [True] * m
                for _ in range(max_steps):
                    if not any(active):
                        break
                    idx = [i for i in range(m) if active[i]]
                    s_t = torch.tensor(obs_b[idx], dtype=torch.float32, device=device)
                    if mode == "sampled":
                        a_s, _, _ = prior.sample_and_stats(s_t, k_samples=1, argmax=False)
                        acts = a_s[:, 0, :].cpu().numpy()
                    elif mode == "argmax":
                        a_s, _, _ = prior.sample_and_stats(s_t, k_samples=1, argmax=True)
                        acts = a_s[:, 0, :].cpu().numpy()
                    else:
                        a_s, u0, _ = prior.sample_and_stats(s_t, k_samples=k_bok, argmax=False)
                        best_k = torch.argmax(u0, dim=1)
                        acts = a_s[torch.arange(len(idx), device=device), best_k].cpu().numpy()
                    for k_i, ei in enumerate(idx):
                        o_n, _, term, trunc, info = envs[ei].step(acts[k_i])
                        obs_b[ei] = o_n
                        if term or trunc:
                            active[ei] = False
                            if info["success"]:
                                succs[start + ei] = 1.0
        out[mode] = round(float(np.mean(succs)), 4)
    return out


def main():
    tier1_harness.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {}

    for task in ("pick-place", "peg-insert-side"):
        demo_env = MetaWorldSparseEnv(task, task_seed=3101, max_steps=150)
        eval_envs = [MetaWorldSparseEnv(task, task_seed=10107, max_steps=150) for _ in range(10)]
        init_obs = np.stack([demo_env.reset_task(ti, ep_seed=10100 + ti) for ti in range(50)], axis=0)
        cand_axes = [4, 5, 36, 37]
        ax = cand_axes[int(np.argmax([np.std(init_obs[:, a]) for a in cand_axes]))]
        order = np.argsort(init_obs[:, ax])
        # Corner/narrow-support demos from one end of workspace (no outcome sorting!)
        report[task] = {"primary_axis": int(ax), "gaussian": {}, "gmm": {}}

        for n_demos in (8, 12):
            rng = np.random.default_rng(7101)
            obs_l, act_l = [], []
            pool = [int(order[i]) for i in range(max(n_demos, 14))]
            for ep_i in range(n_demos):
                ti = pool[ep_i % len(pool)]
                o = demo_env.reset_task(ti, ep_seed=101000 + ep_i)
                for _ in range(150):
                    a = np.asarray(demo_env.scripted_policy.get_action(o), dtype=np.float32)
                    a = np.clip(a + rng.normal(0.0, 0.02, size=a.shape).astype(np.float32), -1.0, 1.0)
                    obs_l.append(o.copy())
                    act_l.append(a.copy())
                    o, _, term, trunc, _ = demo_env.step(a)
                    if term or trunc:
                        break
            X_o = torch.tensor(np.asarray(obs_l, dtype=np.float32), dtype=torch.float32, device=device)
            X_a = torch.tensor(np.asarray(act_l, dtype=np.float32), dtype=torch.float32, device=device)
            p = GaussianBCPrior(demo_env.obs_dim, demo_env.action_dim, hidden=256).to(device)
            p.set_obs_norm(X_o.mean(0), X_o.std(0))
            opt = torch.optim.Adam(p.parameters(), lr=1e-3, weight_decay=1e-4)
            for _ in range(2500):
                idx = torch.randint(0, X_o.shape[0], (min(128, X_o.shape[0]),), device=device)
                loss = p.nll_loss(X_o[idx], X_a[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            res = eval_both(p, eval_envs, 150, device, 101)
            res["n_trans"] = int(X_o.shape[0])
            res["final_nll"] = round(float(loss.item()), 3)
            report[task]["gaussian"][f"n{n_demos}"] = res
            print(f"[{task}|Gauss|n={n_demos}] {res}", flush=True)

        # 5-comp MDN-GMM (50% real expert on lower space + 50% suboptimal noisy on ALL tasks -> true multimodal!)
        rng = np.random.default_rng(7101)
        obs_l, act_l = [], []
        for ep_i in range(16):
            ti = int(order[ep_i % 20])
            o = demo_env.reset_task(ti, ep_seed=101000 + ep_i)
            for _ in range(150):
                a = np.asarray(demo_env.scripted_policy.get_action(o), dtype=np.float32)
                a = np.clip(a + rng.normal(0.0, 0.02, size=a.shape).astype(np.float32), -1.0, 1.0)
                obs_l.append(o.copy()); act_l.append(a.copy())
                o, _, term, trunc, _ = demo_env.step(a)
                if term or trunc:
                    break
        for ep_i in range(16):
            ti = int(order[(ep_i * 3) % 50])
            o = demo_env.reset_task(ti, ep_seed=102000 + ep_i)
            drift = rng.normal(0.0, 0.45, size=(4,)).astype(np.float32)
            for _ in range(150):
                a = np.asarray(demo_env.scripted_policy.get_action(o), dtype=np.float32)
                a_sub = np.clip(0.4 * a + drift + rng.normal(0.0, 0.2, size=a.shape).astype(np.float32), -1.0, 1.0)
                obs_l.append(o.copy()); act_l.append(a_sub.copy())
                o, _, term, trunc, _ = demo_env.step(a_sub)
                if term or trunc:
                    break
        X_o = torch.tensor(np.asarray(obs_l, dtype=np.float32), dtype=torch.float32, device=device)
        X_a = torch.tensor(np.asarray(act_l, dtype=np.float32), dtype=torch.float32, device=device)
        gmm = MDNGMMPrior(demo_env.obs_dim, demo_env.action_dim, n_components=5, hidden=256, n_strat_m=32).to(device)
        gmm.set_obs_norm(X_o.mean(0), X_o.std(0))
        opt = torch.optim.Adam(gmm.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(3000):
            idx = torch.randint(0, X_o.shape[0], (min(128, X_o.shape[0]),), device=device)
            loss = gmm.nll_loss(X_o[idx], X_a[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        res = eval_both(gmm, eval_envs, 150, device, 101)
        res["n_trans"] = int(X_o.shape[0])
        res["final_nll"] = round(float(loss.item()), 3)
        report[task]["gmm"]["mix16_16"] = res
        print(f"[{task}|GMM|16+16] {res}", flush=True)

        demo_env.close()
        for e in eval_envs:
            e.close()

    with open("prior_calib_v1.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("DONE prior_calib_v1.json")


if __name__ == "__main__":
    main()
