# `AR105-11` (`DualTree-GPU`) — Pause & Archival Snapshot (2026-12-26 07:40 UTC)

**Status**: Gate 1 Round 2 **`PASS`** (frozen Stage-0a + Rework commit `51336aedc6ff3054de7a11bb67bd6212d5d8ae01`); Tier-2 / Confirm cleanly paused per Lei Qian's 07:37 UTC pause directive.  
**Branch / PR**: `QLL-CCDD/auto-research` branch `remote-exp/AR105-11` (Draft PR `#152`, `[WIP / 完善中，暂勿合并或拆分]`).

---

## 1. Immutable Historical Evidence (0-Byte Frozen, Untouched)
All 4 historical JSONs + `novelty_audit_log.json` remain 100% unmodified:
- `part0_dualtree_checks.json` (`009fcb43249a0948ce90c88fb14be3e3f6df6eae26a7b82ef228d8b5234ac616`)
- `stage0a_dualtree_results.json` (`f7bd12707c39276ad01f54f769bc0fb234c60d9ca8d1d406741bfc61586def18`)
- `stage0a_a100_fp64_parity.json` (`b874cda62775584607ca557c03517ccac31d6af98317341753690b21f3b5df38`)
- `stage0a_gate1_rework.json` (`18259c06f509f175fa7375d90c87912e2cd07cb2af8c7a4eb11a4dc5168d598c`)
- `novelty_audit_log.json` (21 live-verified arXiv IDs, `ZERO_2612_OK`)

---

## 2. Tier-2 / Confirm Progress Completed & Saved on GitHub
1. **B1 — Manifest Cleanliness (DONE)**:
   - Updated `audit_manifest.json` Headline #1 `explosive_gain_checklist_note` clause `(7)` from legacy `14.3%` to the un-nerfed `NaiveBnB-GPU` Gate-1 Rework result (`86.95%` overall / `13.0%` on `spambase_lgb_T200`, `9.01×` gmean E2E speedup / `27.70×` strong-coupling, `131.3×` node reduction).
2. **B3 — Self-Contained Formal Proofs (DONE)**:
   - Added `THEORY_PROOFS.md`: complete formal proofs of **Theorem 1** (Exact Compact Local-Bin Dual Equivalence $\epsilon_{\mathrm{res}} \equiv 0$ & Polyhedral Dominance over Kantchelian/Mišić base LP) and **Theorem 2** (IEEE-754 Hardware Directed Outward-Rounding `__dadd_ru` Soundness with `--fmad=false` and non-incremental reduction).
3. **B2 — Core Extensions & All 4 Tier-2 Experiment Drivers Ready (CODE COMPLETE)**:
   - `dualtree_core.py`: added `extract_xgboost_multiclass_trees`, `extract_lightgbm_multiclass_trees`, `build_multiclass_margin_ensemble`, `extract_sklearn_rf_ensemble`, and `build_twin_fairness_ensemble`.
   - `run_tier2_5seed_confirm.py`: 4 core strong-coupling regimes × 5 disjoint held-out slices & seeds `[101..105]` (`2,000` queries) + `N=1` Wilcoxon.
   - `run_tier2_multiclass_vision.py`: `MNIST-10` & `Fashion-MNIST-10` 10-class `XGBoost`/`LightGBM` (`T=200..300`) pairwise + full all-9-rival-class certification.
   - `run_tier2_scaling_and_rf.py`: `HIGGS` (`T=300..500, d=6..8`, `W>=2`) + held-out `scikit-learn RandomForestClassifier` (`d=8, W>=2`).
   - `run_tier2_downstream_adult.py`: `UCI Adult` exact `OCEAN`-style actionable counterfactual recourse (`HiGHS` MILP cross-check) + `SensPB`-style `2T` twin-tree fairness sensitivity.
4. **Partial Live Run Observation Before Pause (`run_tier2_5seed_confirm.py`, paused cleanly at ~21.6 min / `0.36 GPUh`, no partial JSON committed)**:
   - Completed `spambase_xgb_T200_d6_eps0p05` across all 5 disjoint held-out slices (`seeds 101..105`, `500` queries): `DualTree-GPU 100/100` on 5/5 slices (`1.09–2.52s`) vs un-nerfed `NaiveBnB-GPU 47–71%` (`30.1s`, `145×–220×` more nodes), `HiGHS-16proc 3–6%` (`27.6–30.4s`), `Veritas-16proc 0%` (`19.8–21.4s`); `N=1 (n=15)` `DT 100% (0.134s)` vs `Naive 100% (0.463s, p=2.14e-4)` vs `HiGHS-1t 0% (5.26s, p=3.05e-5)`.
   - Completed 4/5 slices of `spambase_lgb_T200_d6_eps0p05`: `DT 100/100, 100/100, 100/100, 99/100` vs `Naive 0–9%` (`30.1s`), `HiGHS 0–1%` (`30.9s`), `Veritas 0%`; `N=1 (n=15)` `DT 100% (0.324s)` vs `Naive 13% (5.02s, p=3.05e-5)` vs `HiGHS 0% (5.42s, p=3.05e-5)`.
   - *(Note: on resume, run `run_tier2_5seed_confirm.py` cleanly on an uncontended GPU to produce the complete `tier2_5seed_confirm.json`.)*

---

## 3. Remote Weight & Disk Inventory (`autodl-pro6000-1`)
- **Trained Model Weights / Checkpoints Requiring Hugging Face Upload**: **NONE (`0` files)**. All `XGBoost` / `LightGBM` / `RandomForest` tree ensembles in `AR105-11` are trained deterministically in memory in a few seconds from public datasets and are not persisted as large model checkpoints.
- **Remote Persistent Directories Retained for Fast Resume** (cleaned redundant raw caches):
  - `/root/qll/ar-exp/AR105-11/` (`544 MiB` total including `.venv/`; `~20 MiB` excluding `.venv/`: `src/`, `results/`, `logs/`, `data/`, `third_party/treeVerification`, `a2r_overlay/`).
  - `/root/autodl-tmp/ar105_data/` (`~53 MiB` total: pre-converted clean public datasets `mnist.npz` 11M, `fmnist.npz` 30M, balanced `higgs.npz` 8M, `adult.csv` 4M; redundant raw `MNIST/`, `openml/`, `adult.data` caches deleted).
- **GPU Process Verification**: Confirmed **`0` running or queued `AR105-11` processes** on `autodl-pro6000-1` (PIDs `259094`/`259107` cleanly terminated, GPU queue slot released) and `0` on all other hosts.

---

## 4. Exact Resume Checklist (When Pipeline Unpauses)
1. Run `run_tier2_5seed_confirm.py`, `run_tier2_downstream_adult.py`, `run_tier2_multiclass_vision.py`, and `run_tier2_scaling_and_rf.py` sequentially via `a2r` per-GPU queue on `autodl-pro6000-1` (`~1.1–1.4 GPUh` total, well within the `3.50 GPUh` Tier-2 cap).
2. Generate `fig_data/*.csv` (5 core paper CSVs directly from raw JSONs), write `TIER2_CONFIRM_REPORT.md`, update `audit_manifest.json`, and pass `g2 audit_preflight.py --strict --stage confirm` (`0 ERROR`) for Gate 2 `PASS`.
