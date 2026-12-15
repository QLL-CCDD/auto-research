"""Retrospective illustration. Raw rows are policies, columns are shared seeds."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau

LAB = Path(__file__).resolve().parents[3] / "experiments/bench04_wm_evaluator_audit"
ARMS = ("exact_phys_matched", "naive_forgiving_sim", "micropert_obs_only",
        "micropert_act", "micropert_obs_act")
RANK_MIN = .70
BIAS_MAX = .05


def summarize(y, f, select, score):
    y0, f0 = y[:, select].mean(1), f[:, select].mean(1)
    y1, f1 = y[:, score].mean(1), f[:, score].mean(1)
    # Absolute mean signed error estimates bias of the uniform policy mixture,
    # not mean absolute error across policies. Average over tied proxy winners.
    tau = kendalltau(y0, f0).statistic
    winners = f0 == f0.max()
    regret = y1.max() - y1[winners].mean()
    return tau, (f0-y0).mean(), (f1-y1).mean(), regret


def main():
    tasks = json.loads((LAB / "results/position_gateP2_confounder_free_ppi.json")
                       .read_text(encoding="utf-8"))["tasks"]
    print("Retrospective only. All decisions use unrounded numbers.")
    for fold, (select, score) in enumerate(((slice(0, 64), slice(64, 128)),
                                              (slice(64, 128), slice(0, 64)))):
        print("fold", fold, "task arm tau_select bias_select_pp bias_score_pp regret_score_pp")
        rows = []
        for task, td in tasks.items():
            names = td["policy_names"]
            y = np.asarray([td["raw_binary_trials_real"][p] for p in names])
            for arm in ARMS + ("real_target_twin",):
                table = td["raw_binary_trials_proxy_paired"][arm]
                f = np.asarray([table[p] for p in names])
                assert y.shape == f.shape == (24, 128)
                tau, b0, b1, regret = summarize(y, f, select, score)
                print(task, arm, f"{tau:.4f} {100*b0:+.3f} {100*b1:+.3f} {100*regret:.3f}")
                if arm in ARMS:
                    rows.append((tau, b0, b1))
        assert len(rows) == 15
        tau, b0, b1 = np.array(rows).T
        within = np.abs(b1) <= BIAS_MAX
        rank = tau >= RANK_MIN
        bias = np.abs(b0) <= BIAS_MAX
        print("15 main arms only. Test within tolerance:", int(within.sum()))
        for name, keep in (("rank", rank), ("bias", bias), ("both", rank & bias)):
            print(name, "kept", int(keep.sum()), "outside", int((keep & ~within).sum()),
                  "deferred_within", int((~keep & within).sum()))


if __name__ == "__main__":
    main()
