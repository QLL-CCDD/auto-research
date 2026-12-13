# BENCH-04: Visual Fidelity Does Not Certify Policy Evaluators (ICML 2027 Position Track)

0-GPU forensic meta-audit of **16 embodied world-model evaluators and benchmarks (2025.02--2026.11)**, two closed-form statistical bounds, the open-source five-gate `WM-EvalCard` certification toolkit, and a controlled 5-seed causal stress test in real **MuJoCo 3.5.0** rigid-body contact physics.

- **Zero overlap with `BENCH-01`** (which audited 8 traditional physics-simulator suites; `BENCH-04` audits 16 generative world-model evaluators & MLLM physics judges).
- **Zero use of `RoboDojo`**, **0-GPU reproducible**, **100% programmatic extraction from official arXiv `.tex` sources**.

## One-Command Full Reproduction

```bash
# 1. Re-run 16-paper source-level .tex forensic audit (<15s CPU)
python run_gateB_16paper_audit.py

# 2. Run WM-EvalCard 5-gate certification on all 16 suites & verify Propositions 1-2
python run_evalcard_and_theory.py
python -m wm_evalcard results/wm_evalcard_manifest_16suites.json

# 3. Run 5-seed MuJoCo 3.5.0 neural world-model controlled causal stress test
python run_mujoco_wm_stress_test.py

# 4. Regenerate all 4 ICML 2027 vector PDF figures & red-team audit main.tex numbers
python manuscript_icml2027_position/build_figures.py
python verify_manuscript_numbers.py
```

## Directory Layout
- `data/*_tex/` & `data/arxiv_api_verified*.xml`: Official downloaded arXiv `.tex` archives and arXiv API verification records for all 16 suites.
- `wm_evalcard/`: Open-source Python package & CLI implementing the five-gate `WM-EvalCard` certification standard.
- `results/`: Deterministic JSON outputs (`gateB_16paper_audit.json`, `wm_evalcard_16suites.json`, `theory_bounds.json`, `mujoco_causal_stress_5seed.json`) and markdown summaries.
- `manuscript_icml2027_position/`: Complete 8-page ICML 2027 Position Paper LaTeX source, vector figures, BibTeX, and compiled `main.pdf`.
