"""45-second Forensic Diagnostic on Fair Veto1h_DFM_Bridge_CE vs StayEdit-WM (Review #64).

Checks two hypotheses before submitting any STOP/PIVOT proposal to the Idea Director:
  H1 (Pillar 1): If StayEdit-WM uses V-way `logits[z_t] -= log(tau)` (eliminating optimization lag of
      separate change_head) vs plain Veto1h_DFM_Bridge_CE (standard DFM CE, Gat et al. 2024),
      is there ANY statistically meaningful gain at fast K in {2, 3, 4, 8} (tau_k >= 0.125)?
  H2 (Pillar 2 + Pillar 3): Even on top of the best Veto1h_DFM_Bridge_CE weights, does adding
      (a) P0-1 repulsion, (b) uncertainty-gated repulsion (only repelling sites with 0.1 < q_chg < 0.9
      so deterministic paddles are NOT repelled!), or (c) P0-3 anchor reversion beat plain ancestral
      DFM sampling (`Veto1h_DFM_Bridge_CE`) by the pre-registered >= 40% mass-violation cut?
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common.tier1_harness import (  # noqa: E402
    atomic_write_json_no_bom,
    enforce_strict_fp32,
)
from experiments.remote_20261225_AR108_08_stayedit_wm.phase0_microscope import (  # noqa: E402
    GRID_H,
    GRID_W,
    VOCAB_SIZE,
    MatchedDiscreteWM,
    evaluate_coupled_fork_predictions,
    generate_coupled_fork_dataset,
    sample_dfm_bridge_ce,
    sample_stratified_tau,
)
from experiments.remote_20261225_AR108_08_stayedit_wm.stayedit_core import (  # noqa: E402
    build_conflict_graph,
    dfm_bridge_standard_ce_loss,
    forward_corrupt_anchor,
    random_priority_independent_set,
)


def train_vway_offset_vs_dfm_ce(
    train_data: dict[str, np.ndarray],
    device: torch.device,
    use_bayes_offset: bool,
    steps: int = 2400,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 101,
) -> tuple[MatchedDiscreteWM, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MatchedDiscreteWM(arm_type="dfm_ce").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    zp_all = torch.from_numpy(train_data["z_prev"]).to(device)
    ac_all = torch.from_numpy(train_data["actions"]).to(device)
    zn_all = torch.from_numpy(train_data["z_next"]).to(device)
    M = zp_all.shape[0]
    rng = np.random.default_rng(seed)

    losses: list[float] = []
    model.train()
    for _ in range(steps):
        idx = torch.from_numpy(rng.integers(0, M, size=(batch_size,))).to(device)
        z_prev, act, z_next = zp_all[idx], ac_all[idx], zn_all[idx]
        tau = sample_stratified_tau(batch_size, device=device, tau_min=0.02)
        x_tau = forward_corrupt_anchor(z_next, z_prev, tau)
        logits, _ = model.forward_vocab(x_tau, z_prev, act, tau)
        if use_bayes_offset:
            # Review #64 [P0-2] exact V-way anchor offset: logits[z_t] -= log(tau)
            log_tau = torch.log(tau.clamp(min=1e-4)).unsqueeze(-1)
            anchor_oh = F.one_hot(z_prev, num_classes=VOCAB_SIZE).to(torch.float32)
            logits = logits - anchor_oh * log_tau.unsqueeze(-1)
        loss = dfm_bridge_standard_ce_loss(logits, x_tau, z_prev, z_next)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    model.eval()
    return model, {"final_loss": float(np.mean(losses[-50:]))}


@torch.no_grad()
def sample_dfm_with_optional_repel(
    model: MatchedDiscreteWM,
    z_prev: torch.Tensor,
    action: torch.Tensor,
    K: int,
    use_bayes_offset: bool = False,
    repel_mode: str = "none",  # "none" | "all_proposed" | "uncertain_only"
) -> torch.Tensor:
    B, N = z_prev.shape
    device = z_prev.device
    x = z_prev.clone()
    tau_eff = torch.ones((B, N), device=device, dtype=torch.float32)
    taus = torch.linspace(1.0, 0.0, K + 1, device=device, dtype=torch.float32)

    for step in range(K):
        tau_k = float(taus[step].item())
        tau_next = float(taus[step + 1].item())
        tau_vec = torch.full((B,), tau_k, device=device, dtype=torch.float32)
        logits, attn = model.forward_vocab(x, z_prev, action, tau_vec, return_attn=(repel_mode != "none"))
        if use_bayes_offset:
            anchor_oh = F.one_hot(z_prev, num_classes=VOCAB_SIZE).to(torch.float32)
            logits_eff = logits - anchor_oh * torch.log(tau_eff.clamp(min=1e-6)).unsqueeze(-1)
        else:
            logits_eff = logits

        probs = F.softmax(logits_eff, dim=-1)
        is_anchor = x == z_prev
        p_stay = probs.gather(-1, z_prev.unsqueeze(-1)).squeeze(-1)
        q_chg = (1.0 - p_stay).clamp(0.0, 1.0)
        p_edit = (((tau_eff - tau_next).clamp(min=0.0) / tau_eff.clamp(min=1e-6)) * q_chg).clamp(0.0, 1.0)

        non_anchor_p = probs.clone()
        non_anchor_p.scatter_(-1, z_prev.unsqueeze(-1), 0.0)
        denom = non_anchor_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        non_anchor_p = non_anchor_p / denom
        non_anchor_p = torch.where(denom > 1e-11, non_anchor_p, torch.full_like(non_anchor_p, 1.0 / VOCAB_SIZE))
        sampled = torch.multinomial(non_anchor_p.reshape(-1, VOCAB_SIZE), num_samples=1).reshape(B, N)

        proposed = is_anchor & (torch.rand((B, N), device=device) < p_edit)
        if repel_mode != "none" and step < K - 1:
            conflict = build_conflict_graph(B=B, N=N, grid_hw=(GRID_H, GRID_W), device=device, attn_coupling=attn, r_rep=1.5, theta_att=0.0)
            if repel_mode == "uncertain_only":
                # Deterministic sites (q_chg >= 0.90) pass immediately without repulsion; only uncertain sites repel!
                det_prop = proposed & (q_chg >= 0.90)
                unc_prop = proposed & (q_chg < 0.90)
                unc_acc = random_priority_independent_set(proposed=unc_prop, conflict=conflict)
                accepted = det_prop | unc_acc
            else:
                accepted = random_priority_independent_set(proposed=proposed, conflict=conflict)
        else:
            accepted = proposed

        x = torch.where(accepted, sampled, x)
        advance = is_anchor & (~proposed)
        tau_eff = torch.where(advance, torch.minimum(tau_eff, torch.full_like(tau_eff, tau_next)), tau_eff)

    return x


def main() -> int:
    t0 = time.perf_counter()
    fp32_info = enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results: dict[str, Any] = {}
    for rname, mixed in [("sparse_fork_rho_0p09", False), ("mixed_paddle_fork_ball", True)]:
        tr = generate_coupled_fork_dataset(n_samples=12000, seed=101, mixed_det_paddle=mixed)
        ev = generate_coupled_fork_dataset(n_samples=512, seed=202, mixed_det_paddle=mixed)
        zp_ev = torch.from_numpy(ev["z_prev"]).to(device)
        ac_ev = torch.from_numpy(ev["actions"]).to(device)

        m_dfm, info_dfm = train_vway_offset_vs_dfm_ce(tr, device, use_bayes_offset=False, steps=2400, seed=101)
        m_off, info_off = train_vway_offset_vs_dfm_ce(tr, device, use_bayes_offset=True, steps=2400, seed=101)

        arms_out: dict[str, Any] = {}
        configs = [
            ("Veto1h_DFM_Bridge_CE (ancestral)", m_dfm, False, "none"),
            ("Veto1h_DFM_CE + P01_Repel_All", m_dfm, False, "all_proposed"),
            ("Veto1h_DFM_CE + P01_Repel_UncOnly", m_dfm, False, "uncertain_only"),
            ("StayEdit_VwayOffset (ancestral)", m_off, True, "none"),
            ("StayEdit_VwayOffset + P01_Repel_All", m_off, True, "all_proposed"),
            ("StayEdit_VwayOffset + P01_Repel_UncOnly", m_off, True, "uncertain_only"),
        ]
        print(f"\n=== {rname} | loss DFM_CE={info_dfm['final_loss']:.3f} vs VwayOffset={info_off['final_loss']:.3f} ===")
        for name, mod, use_off, rmode in configs:
            arms_out[name] = {}
            line_parts = []
            for K in (2, 4, 8):
                torch.manual_seed(202 + K)
                preds = []
                for s_idx in range(0, 512, 128):
                    p = sample_dfm_with_optional_repel(mod, zp_ev[s_idx:s_idx+128], ac_ev[s_idx:s_idx+128], K=K, use_bayes_offset=use_off, repel_mode=rmode)
                    preds.append(p.cpu().numpy())
                m = evaluate_coupled_fork_predictions(np.concatenate(preds, axis=0), ev["z_prev"], ev["actions"], ev["bg"], mixed_det_paddle=mixed)
                arms_out[name][f"K={K}"] = m
                line_parts.append(f"K={K}: mv={m['mass_violation_pct']:4.1f}% val={m['joint_physical_valid_pct']:4.1f}%")
            print(f"  {name:40s} | " + " | ".join(line_parts))

        results[rname] = {"loss_dfm_ce": info_dfm["final_loss"], "loss_vway_offset": info_off["final_loss"], "arms": arms_out}

    out = {"experiment": "AR108-08_veto1h_forensic_diagnostic", "fp32_info": fp32_info, "wall_clock_s": time.perf_counter() - t0, "regimes": results}
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "phase0_veto1h_diagnostic.json"
    sha = atomic_write_json_no_bom(out_path, out)
    print(f"\n[Diagnostic Done] wall_s={out['wall_clock_s']:.1f} sha256={sha[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
