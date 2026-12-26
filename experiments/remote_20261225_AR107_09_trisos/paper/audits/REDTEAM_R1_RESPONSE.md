# AR107-09 (`TriSOS-Dual`) — Independent 2-Way Red-Team Round 1 Revision Log

- **Parent Manuscript Commit (Round 0)**: `04593aa1e8eae87505a79f689c68591281182be3`
- **Locked Gate 2 Evidence Commit**: `fdc7a166fa92ca48c1bbff6ab53fe8d8a765158c` (experimental commit `ab94624513957ae5c2ab5867c4c448a33c66e39f`)
- **Audit Scope**: Zero-GPU surgical revision closing **all 8 P0 hard blockers** and **all 6 P1 polish items** from independent 2-Way Red-Team Round 1 (`Way 1` math/table/citation audit + `Way 2` ICML 2027 AC/constitutional/150-DPI visual audit).
- **Immutable Evidence Guarantee**: Zero edits to any frozen `results/*.json`, `fig_data/*.csv`, `checks.json`, `audit_manifest.json`, or experimental `.py`/`.cu` files. Only `paper/**` and the authorized `stage: "freeze"` entry in `novelty_audit_log.json` are updated.

---

## Part I — Closure of All 8 `P0` Hard Blockers

### `P0-1`: Real-MNIST `PolyMLP` Activation Formula (Cubic vs. Quadratic)
- **Locations**: `paper/main.tex:305` (§4.3) and `paper/main.tex:581` (Appendix D).
- **Before**: Incorrectly wrote quadratic activation $M(x) = \sum_{h=1}^H \alpha_h (w_h^\top x + b_h)^2 + d_0$, whose gradient norm squared $-\|\nabla_x M(x)\|_2^2$ would only have degree 2.
- **After**: Corrected both §4.3 and Appendix D to the true cubic polynomial activation matching `tier2_block3_real_ml_and_lanczos.py:113,149` and `tier2_block4_fairness_patch.py:409,444`:
  $$M(x) = d_0 + \sum_{h=1}^H \alpha_h\,\sigma(w_h^\top x + b_h), \quad \sigma(z) = z + 0.15 z^2 + 0.10 z^3 \;\; (H=n),$$
  noting that $\sigma'(z)$ is quadratic so $p(x) = -\|\nabla_x M(x)\|_2^2$ is a genuine dense inhomogeneous degree-4 polynomial, and explicitly noting the $20{,}000$-sample training subset (evaluated on the full $10{,}000$-sample test set).
- **Verification**: Cross-checked verbatim against `tier2_block3_real_ml_and_lanczos.py:113-155`.

### `P0-2`: Table F.1 (`tab:app_bqp`) Consistent 3-Seed Means (`G13/G41-3`)
- **Locations**: `paper/main.tex:689-708`, `paper/verify_manuscript_numbers.py:401-435`, and regenerated `paper/NUMBERS_TRACEABILITY.md`.
- **Before**: The 8 `(3-seed)` rows of Table F.1 read `fig5_bqp_honest_failure_boundary.csv`, which mixed `per_seed[0]` (`seed=101`) for `GW-L1 LB / TriSOS LB / Primal UB` with 3-seed means for `Duality Gap / GW Closed`, creating sign contradictions on `Petersen n=120` (`-1.7257 vs -1.7261` with `+2.5%`) and `Petersen n=200` (`-1.7245 vs -1.7235` with `-0.8%`).
- **After**: Left all frozen CSV/JSON/script files untouched; recomputed all 8 `(3-seed)` rows directly from `results/stage0b_baselines_and_3seed.json :: part2_3seed_main_table.fam3` (mean over `per_seed` for `gw_lasserre1_lb`, `cert_lb`, `primal_ub` and `summary` for `duality_gap_mean`, `gw_gap_closed_pct_mean`):
  - `Blown-C5` (`n=60/120/200/250`): `-1.8813/-1.7283/-1.4720`, `-1.8907/-1.7308/-1.4808`, `-1.8983/-1.7712/-1.4857`, `-1.8909/-1.7900/-1.4771`;
  - `Petersen` (`n=60/120/200/250`): `-1.7053/-1.7380/-1.5668`, `-1.7218/-1.7186/-1.5862` (`+2.5%`, consistent), `-1.7225/-1.7236/-1.5874` (`-0.8%`, consistent), `-1.7276/-1.7338/-1.5911`.
- **Verification**: `paper/verify_manuscript_numbers.py` now validates all 8 `(3-seed)` rows directly against `stage0b_baselines_and_3seed.json :: part2_3seed_main_table.fam3` with `0` single-rounding mismatches (`592/592` total cells passed).

### `P0-3`: Proposition 3 Krylov Ritz Condition & Eq. (9)/(11) Unification
- **Locations**: `paper/main.tex:189-203` (§3.4 Prop. 3 & Eq. (11)) and `paper/main.tex:425-439` (Appendix A.4 proof).
- **Before**: Claimed non-orthogonality of the extremal eigenspace to the Krylov subspace was sufficient for $\lambda_{\min}(Q_{\mathrm{cert}}) \ge \hat{\lambda}_{\min} - r_{\mathrm{Ritz}}$ (which has a counterexample at small Krylov steps) and wrote $\min(0, \hat{\lambda}_{\min})$ in Eq. (11) while code uses $\hat{\lambda}_{\min}$.
- **After**: Restated Proposition 3 and Appendix A.4 accurately under the *a posteriori* extremal-convergence condition that no unresolved eigenvalue of $Q_{\mathrm{cert}}$ lies below $\hat{\lambda}_{\min} - r_{\mathrm{Ritz}}$, where the symmetric residual theorem yields $\lambda_{\min}(Q_{\mathrm{cert}}) \ge \hat{\lambda}_{\min} - r_{\mathrm{Ritz}}$; unified Eq. (11) and Appendix A.4 with `trisos_ops.py:1473-1478` as $\gamma_{\mathrm{cert}} = \gamma + \tau(\hat{\lambda}_{\min} - r_{\mathrm{Ritz}}) - \delta_{\mathrm{fp64}}$ (justified because $\|v(\tilde{x})\|_2^2 = \tau$ holds identically on $\mathbb{S}^{n-1}$ regardless of the sign of $\lambda_{\min}(Q_{\mathrm{cert}})$).
- **Verification**: Cross-checked against `trisos_ops.py:1473-1478` and Appendix A.1 trace lemma.

### `P0-4`: First-Hand External Literature Accuracy (`G38`)
- **Locations**: `paper/main.tex:96` (§2 Related Work), `paper/main.tex:224` (§4.1), `paper/main.tex:289` (Table 2), and `paper/main.tex:504` (Table C.1).
- **Before**: Bundled CPU solvers (`HALLaR`, `Brosch et al.`), GPU general solvers (`cuHALLaR`, `cuLoRADS`, `ALORA`, `CARDAL`), spectral filtering (`Sun et al.`), and domain-specific quantum SOS (`Bao et al.`) into a single GPU-CSR bucket; did not distinguish `ManiSDP`'s spherical quartics ($n=60$, $\approx 109$~s) vs. 2nd-order BQP ($n=120$, $\approx 8.5$~h); cited `Nie & Wang (2014)` as `Ex. 4.3` instead of `Ex. 3.10`.
- **After**:
  - Cleanly separated CPU Riemannian polynomial-SDP solvers (`ManiSDP`, `ManiDSDP`, `STRIDE`, `RiNNAL-POP`), CPU general sparse solvers (`SpecBM`, `USBS`, `HALLaR`, `Brosch et al.`), GPU general low-rank solvers (`cuHALLaR` explicitly noting SDPA sparse + HSLR/matrix-free operators such as FFTs; `cuLoRADS`; `ALORA`; `CARDAL`, clarifying that under standard-form dense quartic polynomial SDP input they require explicit constraint tables), GPU dense spectral filtering (`Sun et al.`), and domain-specific spin-free electronic-Hamiltonian SOS (`Bao et al.`).
  - Specified `ManiSDP` published CPU benchmarks accurately: spherical quartics up to $n=60$ ($\approx 109$~s) and second-order BQP up to $n=120$ ($\approx 8.5$~h).
  - Corrected Table 2 `Nie & Wang (2014)` reference from `Ex. 4.3` to **`Ex. 3.10`**.
- **Verification**: Verified against `arXiv:2303.01722`, `arXiv:1308.6562`, `arXiv:2505.13719`, and `arXiv:2507.20386` (CrossRef DOI `10.1080/10556788.2026.2683647`).

### `P0-5`: Matrix Transpose Dimensions ($r \times N$), Explicit Dual Variables, and CUDA 6-Region Two-Pass Adjoint
- **Locations**: `paper/main.tex:86, 156, 160-167, 173, 186, 421`.
- **Before**: Several equations wrote $N \times r$ products ($\Mop(z) U^\top$, $L_k^\top(L_k U^\top)$, $(U^\top U)U^\top$) despite defining $U \in \mathbb{R}^{r \times N}, L_k \in \mathbb{R}^{R_k \times N}$; left $\tilde{\lambda}$ undefined and used $+\rho_0 r_0 e_0$; described the two-pass adjoint as splitting $a=b$ vs. $a<b$.
- **After**:
  - Unified every gradient/operator expression to exact $r \times N$ (and $b \times N$) dimensions matching `trisos_ops.py:1621-1634` & `1450-1454`: $G(U) = 2\bigl(U\Mop(z_{\mathrm{tot}}) + (U L_k^\top) L_k + \rho_\perp (U U^\top) U\bigr)$, $G_{\Mop} = U\Mop(z) \in \mathbb{R}^{r \times N}$, $\nabla_U \langle Z_\perp^{(k)}, U^\top U \rangle = 2 U Z_\perp^{(k)} = 2(U L_k^\top)L_k - 2 U\Mop(\bar{w}_k)$, and $V Q_{\mathrm{cert}} = V\Mop(z_{\mathrm{cert}}) + (V L_k^\top) L_k$ for $V \in \mathbb{R}^{b \times N}$.
  - Explicitly defined $r_0(U) = 1 - \langle d_\gamma, y(U)\rangle$, $\gamma_{\mathrm{eff}} = \gamma + \rho_0 r_0(U)$, $\tilde{\lambda} = \lambda - \rho_s H_{\mathrm{sph}}^{-1} r_s(U)$, and $z_{\mathrm{tot}} = W^{-1}(p - \gamma_{\mathrm{eff}} d_\gamma - S_{\mathrm{sph}}^\top \tilde{\lambda}) - \bar{w}_k - \rho_\perp y(U)$.
  - Corrected §3.3 CUDA adjoint description to match `trisos_kernels.cu:169-370`: six-region two-pass gather separating **Pass 1 (Regions 3, 5, 6 with $v > q$, pair-parallel across 4-warp blocks)** and **Pass 2 (Regions 1, 2, 4 with $u \le v \le q$, horizontal-tile-parallel over 32-column tiles of $q$ for coalesced inner reads)**.
- **Verification**: Line-by-line verified against `trisos_ops.py:1575-1645` and `trisos_kernels.cu:169-370`.

### `P0-6`: Soundness Assertion Tolerance (`+1e-6`) vs. Empirical Margin (`+1e-11`)
- **Locations**: `paper/main.tex:219` (§4).
- **Before**: Stated "Every run checks soundness $\gamma_{\mathrm{cert}} \le \hat{p}_{\mathrm{UB}} + 10^{-11}$".
- **After**: Stated accurately: "Every run programmatically asserts soundness at tolerance $+10^{-6}$ ($\gamma_{\mathrm{cert}} \le \hat{p}_{\mathrm{UB}} + 10^{-6}$), and across all measured runs every certificate empirically satisfies $\gamma_{\mathrm{cert}} \le \hat{p}_{\mathrm{UB}} + 10^{-11}$ with zero violations."
- **Verification**: Verified against `tier2_block*.py` assertion logic and all 12 frozen JSONs.

### `P0-7`: 150/300-DPI Visual Collisions & Figure Caption Spacing (`G26 / G41`)
- **Locations**: `paper/build_figures.py:123, 151, 176-202, 230-285, 306` and `paper/main.tex:75, 209, 333`.
- **Before**: Fig. 1(b) green `SCS timeout` arrow crossed the `$n \le 150$: L2-resident CSR faster` text box; Fig. 2(a) had `3.09x`/`2.50x` grazing tall blue bars, `2.50x`/`2.41x` crowded, and `y=1.0` cutting `0.97x`/`0.89x`; Fig. 1(a) hardcoded `cdcs_300_oom = 91.1`; Fig. 2(b) omitted `n=120` dotted line from legend; Fig. 1–3 captions used tight `\vspace{-1.1em}`.
- **After**:
  - Fig. 1(a): Dynamically reads `dense_cdcs_with_eigh_gb` from `stage0b_baselines_and_3seed.json`; positioned `Ledger: 59.7 GiB (build 54.5)` cleanly in open white space at `(156, 51.0)` clear of both `24 GiB workstation`, `80 GiB`, and dashed curves.
  - Fig. 1(b): Placed gray `$n \le 150$` box high at `y=325` and `SCS timeout (inaccurate)` below at `(168, 128)` so the green arrow passes completely underneath with zero crossing.
  - Fig. 2(a): Widened group/bar spacing (`x = np.arange(3) * 1.38`, `step=0.255`, `w=0.22`), left-aligned `3.09x`/`2.50x` clear of blue bars, elevated `2.50x` with crisp leader tick above `2.41x`, right-aligned `1.85x` clear of cyan bar, and placed `0.97x`/`0.89x` cleanly above `y=1.0` (`y=1.15`).
  - Fig. 2(b): Added explicit `TriSOS-Dual (n=120, r_X <= 4)` dotted-line legend entry.
  - Relaxed all three figure captions from `\vspace{-1.1em}` to `\vspace{-0.4em}` while keeping the main body strictly $\le 8$ pages (`Impact Statement` on Page 8).
- **Verification**: All 3 figures passed `tier1_harness.check_matplotlib_legend_occlusion` (`0` occluded points) and were manually inspected at 300 DPI and inside 150-DPI rendered PDF pages (`P02`, `P05`, `P08`).

### `P0-8`: Freeze-Stage Novelty Audit Refresh (`G40`)
- **Locations**: `novelty_audit_log.json:242-480`.
- **Before**: Only held the initial `stage: "ideation"` entry (referencing early `"Primal-SOS BM-ALM"` / `"deterministic Bombieri certification"` framing), causing `ERROR [G40]` on strict preflight.
- **After**: Appended an authorized `"stage": "freeze"` entry (`date: "2026-12-26"`, `verdict: "YELLOW"`, `openreview_attribution_clean: true`, 2 freeze searchers with 20 queries, all 15 verified hits updated to accurate Dual-Moment `TriSOS-Dual` / implicit kernel multiplier / *a posteriori* Block-Lanczos `delta_boundary`, `0` RED, `0` `arXiv:2612.*`).
- **Verification**: `python3 -X utf8 scripts/audit_preflight.py --strict --stage confirm experiments/remote_20261225_AR107_09_trisos` passes with **`0 ERROR / 0 WARN` (exit 0)**.

---

## Part II — Closure of All 6 `P1` Polish Items

1. **`P1-1` (PDF `/Title`, `Overfull \vbox`, Hyperref Anchor)**: Fixed `\icmltitle{...for\texorpdfstring{\\}{ }Dense...}` (`main.tex:37`), adjusted `\vskip 0.22in` (`main.tex:48`), and added `hyperfootnotes=false` (`main.tex:11`). Verified via `pdfinfo`: exact `/Title` contains `for Dense`, **`0` `Overfull \hbox`**, **`0` `Overfull \vbox`**, **`0` hyperref warnings**, **`0` BibTeX warnings**.
2. **`P1-2` ($S_{\mathrm{sph}}$ Row Count & Sign Convention)**: Unified `main.tex:126, 168, 427` to $N = \binom{n+2}{2}$ equalities (including $\beta=0$) and sign convention $(\|x\|_2^2 - 1)q(x)$ matching `trisos_ops.py:331-336`.
3. **`P1-3` (Appendix D Generators & Algorithm 1)**: Updated `Fam1 MultiSpike` (`main.tex:578`: 4 spikes `[1.2, 1.0, -0.9, 0.8]` negated + `0.9/g_spec` $\sqrt{W}$-weighted noise), `Fam2 WideQuadNet` (`main.tex:580`: $\diag(s)Q_{\mathrm{orth}}$, top-2 `-1.15, -0.85`, bulk $\pm 0.50/\sqrt{n}$), Algorithm 1 line 9 (`main.tex:455`: $-\epsilon_{\mathrm{gap}}\max(1, \|W^{-1/2}p\|_2)/\tau$), and line 15 (`main.tex:461`: linking solver $55$-step final check to `r2_s50` sensitivity grid).
4. **`P1-4` (Unanchored Inline Numbers, Table C.2 Formula, & Table D.1 Scope/Completeness)**: Removed unanchored $\kappa_{\mathrm{jac}}\approx 1.95$ / `~12 SpMV` / `<0.5%` in favor of the JSON-anchored $2.41{\times}$ ablation (`main.tex:86, 168`); specified Table C.2 dual-format CSC overhead as $\mathrm{nnz}_{\mathrm{tri}} \cdot 12 / 2^{30} = 11.39$~GiB values+row indices ($15.19$~GiB with `col_ptr`) (`main.tex:515`); clarified Table D.1 `eff_dim` logging scope, Clarabel `n=20` `193.1 s` total wall time under `60 s` solver limit + CVXPY modeling, and added the remaining 2 `phase0_v3_fast_check.json` sphere records (`Fam1 Spiked-LowSNR n=15`, `Fam2 Inhom-Sphere n=12`) plus caption disclosure of `Fam3 BQP n=12` (`main.tex:589-605`).
5. **`P1-5` (Appendix C Container Audit Table)**: Added concise programmatic Container Audit Table C.1 (`tab:app_audit`, `main.tex:494-508`) directly from `tier2_block1_external_e2e.json :: b1b_third_party_solver_audit`.
6. **`P1-6` (Layout, Metrics Conventions, & BibTeX Bracing)**:
   - Eliminated Page 16 orphan: entire manuscript now cleanly packs into **15 balanced pages** (Pages 1–8 main body + Impact Statement on Page 8; Pages 8–10 References; Pages 11–15 Appendix A–F);
   - Fixed Page 3 Eq. (3)/(4) equation-number wrapping (`main.tex:114-125`);
   - Fixed Appendix B float ordering so `Algorithm 1` renders cleanly on Page 12 strictly before `Table B.1` on Page 13 (`main.tex:443-464`);
   - Explicitly stated `mean ± sample std (ddof=1)` in §4 (`main.tex:219`) and Tables 2–3 captions (`main.tex:268, 309`);
   - Added `VRAM (GiB)` column header to Tables 2 & 3 (`main.tex:274, 315`);
   - Added footnote `$^\ddagger$` on Table 2 `Fam2 WideQuadNet n=200` `97.28%` referencing Table D.2 (`main.tex:285, 294`);
   - Braced proper nouns in `paper/references.bib` (`{Burer-Monteiro}`, `{Riemannian}`, `{Lagrangian}`, `{Hamiltonian}`, `{Lipschitz}`, `{Sherrington-Kirkpatrick Hamiltonian}`) and added CrossRef-verified OMS 2026 volume/issue/pages (`41(3):754--796`, DOI `10.1080/10556788.2026.2683647`) for `brosch2025augmented`.

---

## Part III — Final Automated & Visual Verification Summary

- **LaTeX Compilation (`compile.sh`, 4× `pdflatex` + `bibtex`)**: `15` pages (`Impact Statement` & `References` start on Page 8), `0` errors, **`0` `Overfull \hbox`**, **`0` `Overfull \vbox`**, **`0` BibTeX warnings**, **`0` hyperref warnings**, exact `/Title` (`for Dense`).
- **Numerical Traceability (`paper/verify_manuscript_numbers.py`)**: **`14/14` tables** (`Tables 1–3`, `B.1`, `C.1–C.4`, `D.1–D.2`, `E.1–E.2`, `F.1–F.2`), **`592/592` numeric cells** single-rounding verified (`0` mismatches), `0` forbidden PDF strings, `0` `arXiv:2612.*` citations.
- **Strict Preflight (`audit_preflight.py --strict --stage confirm`)**: **`0 ERROR / 0 WARN` (exit 0)**.
- **150/300-DPI Visual Inspection**: Inspected all 3 rebuilt 300-DPI figures and rendered 150-DPI pages `P01–P08` and `P12–P15`, confirming zero collisions, zero wrapped equation numbers, proper float order, and zero orphan pages.
