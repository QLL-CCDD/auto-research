# EdgeCROWN-GPU Manuscript Numerical Traceability

- Checked table cells (single-rounding vs. raw frozen JSON): **1048**
- Mismatches / hygiene errors: **0**
- PDF page audit: **Total=14p | MainBody=8.00p | Impact Statement on p9=True**
- Frozen artifacts verified (read-only): `results/tier2_confirm_results.json`, `results/part0_gate_results.json`, `results/part0_p0_audit.json`, `results/part0b_v2_multibucket_ablation.json`, `results/part0b_ironlaw1_opt.json`.
- Unbiased speedup policy: all ratios verified as per-seed `gmean(r_i)` and/or `RoM = mean(b)/mean(e)` (zero arithmetic-mean-of-ratios leakage).
