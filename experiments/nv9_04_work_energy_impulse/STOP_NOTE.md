# NV9-04 Stop Note (`L0_FALSIFIED` — `VETO1_TRIVIAL_BEATEN`)

## 1. Idea Summary
- **ID**: `NV9-04` (`WE-Impulse`: Work-Energy Dimensionless Impulse Factorization for Underactuated Ballistic Sliding)
- **Public 3D Benchmark**: `Gymnasium-Robotics FetchSlide-v4` (`MuJoCo 3.3.2`, `max_steps=100`, noisy puck position `sigma=1mm`, single GPU `Colab Tesla T4`, strict `torch.float32`, `allow_tf32=False`).
- **Evaluation Scale**: `n=60` paired CRN episodes per regime across 5 regimes (`id_eval`, `ood_low_mu`, `ood_high_mu`, `ood_mass`, `ood_joint` = `300 episodes/arm`, `240` pooled OOD episodes/arm).

## 2. Empirical Results & Forensic Autopsy

### A. System Identification & Physical Mechanism Diagnostics (`400` ID rollouts, `345` valid, `ProbeOOW = 0.0%`)
- **`corr(mass, Pi_trans) = -0.033`**: Because `FetchSlide-v4` drives the end-effector via a MuJoCo mocap position servo (effectively infinite robot inertia `m_eff -> inf`), impact velocity transfer ratio `Pi_trans = v_puck / v_ee` shows **zero correlation with puck mass** across `[1.2, 2.8] kg`.
- **`a_f_hat median relative error = 23.7%`**: Under realistic `1 mm` visual tracking noise over a short `~0.24 s` free-slide probe window, quadratic second-derivative estimation of deceleration `a_f` suffers `23.7%` median relative error, flooring final stopping error at `13–30 cm` vs the `5 cm` goal tolerance.

### B. Paired 5-Arm Results (`Pooled OOD n=240` & `ID n=60`)
| Arm | `ID (n=60)` | `OOD_LowMu` | `OOD_HighMu` | `OOD_Mass` | `OOD_Joint` | **`Pooled OOD (n=240)`** |
|---|---:|---:|---:|---:|---:|---:|
| `veto1_analytical_sysid` (textbook `1.0 * sqrt(2 a_f d)`) | `5.0%` | `3.3%` | `16.7%` | `11.7%` | `16.7%` | **`12.1%`** (`MedErr 19.9cm`) |
| **`veto1_scalar_calib_sysid`** (10-line const `kappa*=0.916`) | `10.0%` | `1.7%` | `16.7%` | **`21.7%`** | `15.0%` | **`13.8%`** (`MedErr 18.8cm`) |
| `veto2_additive_residual` (TossingBot additive) | `8.3%` | `1.7%` | `11.7%` | `10.0%` | `8.3%` | `7.9%` (`MedErr 19.8cm`) |
| `veto3_blackbox_sysid_mlp` (Poke-and-Strike style) | `11.7%` | `1.7%` | `8.3%` | `10.0%` | `6.7%` | `6.7%` (`MedErr 18.7cm`) |
| `ours_we_dimless_impulse` (Buckingham-Pi multiplicative) | `6.7%` | `3.3%` | `11.7%` | `3.3%` | `8.3%` | **`6.7%`** (`MedErr 20.6cm`) |

- **Gate-0 Verdict**: `FAIL_FLOOR_DEADZONE` across all 5 regimes (`ours = 6.7%` vs `veto1_scalar_calib_sysid = 13.8%`, `-7.1 pp`).

## 3. Structural Lesson (Permanent Tombstone)
- Once free-slide deceleration `a_f` is estimated, the remaining FetchSlide dynamics collapse nearly to a single scalar constant (`kappa* = 0.916`) dominated by `23.7%` second-derivative observation noise. All three neural arms (`additive`, `blackbox`, `multiplicative`) strictly underperform the 10-line constant-scalar analytical Veto-1 (`13.8%`) and 0-parameter textbook formula (`12.1%`) on OOD extrapolation due to fitting estimation noise.

## 4. Artifacts Preserved
- `experiments/nv9_04_work_energy_impulse/stage0a_fetchslide_probe.py`
- `experiments/nv9_04_work_energy_impulse/results/stage0a_results.json`
- `experiments/nv9_04_work_energy_impulse/results/stage0a.log`
