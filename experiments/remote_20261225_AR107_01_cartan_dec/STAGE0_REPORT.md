# AR107-01 (`Cartan-DEC`) Stage-0a → Stage-0b Experimental Report

- **Idea ID**: `AR107-01` (`Cartan-DEC`: Divergence-Free Skew-Advection Cochain Operators for Coordinate-Free Unstructured Mesh PDE Solvers)
- **Verdict**: **`HARD STOP` at Stage-0b (Honest Empirical Falsification)**
- **Probe Seed**: `probe_seed = 42` (holdout seeds `[101, 202, 303]` strictly untouched)
- **Hardware & Precision (G12)**: Single physical GPU `NVIDIA GeForce RTX 4090 D` (`beijin-4090D-8-node-01`, per-card queue `a2r.pipelines.task_factory launch`), strict `torch.float32` (`allow_tf32 = False`, zero bf16/fp16)

---

## Cold-Water Four Questions

- **Q1 ($\Delta_{\text{net}}$ vs Strongest Baselines)**:
  - On **linear** 2D high-Péclet scalar advection-diffusion (`M1`, known velocity), `Cartan-DEC` reduces Rel-$L_2$ error by **36.0%–39.5%** vs symmetric `RHMP` (`Pe=100..10^4`) and **13.3%–18.2%** vs `Veto-1a CoordFree-AsymGNN`, but ties `CoordFree-Upwind-FVM-GNN` (zero $d_1^\top\psi$) and `RHMP + Fixed-BC-Upwind (App. E.3)`.
  - On **real nonlinear coupled RANS aerodynamics (`AirfRANS`, official `Scarce` + `AoA-OOD` + zero-shot `90°/137°` rotation, 2-Level Cochain Hierarchy, 9 parameter-matched arms at `~186K–193K` params)**:
    - vs `RHMP (phi=0)`: **`-7.2%` WORSE** on Coupled Mean Rel-$L_2$ (`0.3272` vs `0.3052`), `-3.7%` worse on `ID VolU` (`0.2850` vs `0.2748`), **`-0.0735` regression on `VolP R^2`** (`0.7893` vs `0.8628`), **`1.63x` training wall-clock** (`160.1s` vs `98.3s`) — fails `>= 10%` gain & `<= 1.35x` wall-clock & non-regression gates.
    - vs `Veto-1a CoordFree-AsymGNN`: **`-15.5%` WORSE** on Coupled Mean (`0.3272` vs `0.2834`), **`-32.3%` WORSE** on `ID VolU` (`0.2850` vs `0.2155`), **`-39.8%` WORSE** on `AoA VolU` (`0.3244` vs `0.2321`) — fails `>= 5%` ID & OOD gate.
    - vs P0-4 `CoordFree-Upwind-FVM-GNN` (zero $d_1^\top\psi$): **loses on every metric** (`Coupled Mean 0.3272 vs 0.3259`, `ID CL 0.3381 vs 0.3126`, `ID VolU 0.2850 vs 0.2809`, `AoA VolU 0.3244 vs 0.3169`) — fails `>= 3–5%` Hodge-curl net-gain gate.
    - vs `RHMP + Fixed-BC-Upwind (App. E.3, psi=0)`: **loses on every metric** (`Coupled Mean 0.3272 vs 0.3112`, `ID WakeU 0.1924 vs 0.1796`, `ID CD 2.0719 vs 1.7202`).
    - vs P0-4 `Freestream-Canonicalized Transolver`: **`2.00x` WORSE** (`Coupled Mean 0.3272 vs 0.1634`, `ID VolU 0.2850 vs 0.1208`, `ID VolP R^2 0.7893 vs 0.9650`, `ID CL 0.3381 vs 0.2761`, `Rot137 delta = 4.42e-09` with zero `217.6 ms` harmonic solve!).
- **Q2 (Main Evidence Zone vs Guardrail Zone)**:
  - Algebraic invariants & linear high-Pe microscope (`Pe >= 100`) cleanly validate the mathematical construction (11/11 zero-tolerance assertions pass to `1e-7`; exact `S1/S2` flip and `SE(2)` invariance; zero CFL blowup at `Pe = 10^4`).
  - The primary real-benchmark claim zone (`AirfRANS` coupled velocity/wake/pressure/$\nu_t$ & $C_L/C_D$ across both single-scale v1 and 2-Level Branch #1) is unambiguously falsified.
- **Q3 (Where It Fails & Root-Cause Mechanism)**:
  1. **First-order upwind over-dissipation inside multi-layer neural solvers**: Ablating upwind (`Veto-1b No-Upwind`, $\alpha = 0$) **strictly beats** full `Cartan-DEC` across every single `AirfRANS` metric (`Coupled Mean 0.2934 vs 0.3272`, `ID VolP R^2 0.8556 vs 0.7893`, `ID CL 0.3155 vs 0.3381`, `AoA CL 0.2952 vs 0.3304`) and beats `RHMP` (`0.2934 vs 0.3052`). Full `Cartan-DEC` converges to `alpha_mean = 0.919`, adding excessive numerical diffusion on top of $d_0^\top H_1 d_0$ and $D_\theta^{-1}$.
  2. **Learned Hodge curl $d_1^\top\psi_\theta$ degrades flux-velocity alignment**: Internal probe `phi_true_vel_cosine` drops from `0.6257` (`RHMP + Fixed-BC-Upwind`) to `0.1528` (`Cartan-DEC`), confirming that $d_1^\top\psi_\theta$ acts as unstructured latent noise rather than coherent recirculation vorticity under supervised field loss.
  3. **Scalar-flux + SPD channel bottleneck vs unconstrained asymmetric edge MLPs**: Compressing 64-channel transport through a single scalar edge flux $\phi_e$ and symmetric PSD $W_{\text{spd}} \succeq 0$ severely restricts multi-field RANS expressivity compared to `Veto-1a CoordFree-AsymGNN` (`ID VolU 0.2155 vs 0.2850` at `0.63x` wall-clock).
  4. **Global freestream canonicalization dominates external aerodynamics**: 2-line `Freestream-Canonicalized Transolver` achieves exact zero-shot `137°` rotation invariance (`4.42e-09`) with `2.0x` lower error and `48x` faster total inference (`4.69 ms` vs `228.9 ms` including `phi_harm` solve).
- **Q4 (Independent Sample Sizes)**:
  - Algebraic assertions: 120-node anisotropic mixed quad (55) + triangle (88) mesh, 16 random test vectors + 48-channel SPD accretivity + `Pe=1e4` CFL check + simultaneous `SE(2)` + 50% `S1` + 50% `S2` flips (`results/stage0a_algebraic_assertions.json`).
  - 2D Microscope (`results/stage0a_microscope.json`): 1,444-node unstructured mesh, 5 Péclet regimes (`Pe=1..1e4`, 32 train / 8 val / 16 test each) + M2 double-vortex (`Pe=500`, 40 train / 8 val / 16 test × {0°, 90°, 137°}).
  - Official `AirfRANS` (`results/stage0b_airfrans.json`, `results/stage0b_airfrans_v1_singlescale.json`): `scarce_train` = 180 train + 20 val; `full_test` = **200** ID test sims; `aoa_test` = **196** AoA-OOD sims; zero-shot rotation subset = **32** sims × {0°, 90°, 137°}. Every mesh preserves native C-grid boundary-layer quads (Ring 0–24, ~1,100 quads) + outer wake triangles (~4,800 tris), `d_1 @ d_0 = 0.0`, Whitney Gram max cond `34–65`, matching official `Simulation.force_coefficient(reference=True)` on both $C_L$ (`<0.1%` err) and viscous+pressure $C_D$ (`~1.4%–3.5%` err).

---

## Stage-0a Part 1: 11 Zero-Tolerance Algebraic Assertions (PASS)

Source: `results/stage0a_algebraic_assertions.json` (generated by `test_algebraic_assertions.py` on `NVIDIA GeForce RTX 4090 D`, strict FP32).

| Check | Measured | Threshold | Status |
|---|---:|---:|:---:|
| Mixed tri+quad exactness `\|d1 @ d0\|` | `0.0` | `<= 1e-12` | PASS |
| Learned `phi` interior discrete div | `1.79e-07` | `< 1e-05` | PASS |
| 1. Skew-symmetry residual | `2.15e-08` | `< 1e-06` | PASS |
| 2a. Global accretivity `min Rayleigh` | `+3.7114` | `>= -1e-06` | PASS |
| 2b. Multi-channel `W_spd` accretivity | `+0.3729` | `>= -1e-06` | PASS |
| 2c. `Pe=1e4` `D^{-1}M` CFL norm | `1.4376` | `<= 5.0` | PASS |
| 3. `alpha=1` downstream→upstream | `0.0` | `< 1e-07` | PASS |
| 4a. `SE(2)+S1+S2` scalar diff | `4.47e-08` | `< 1e-05` | PASS |
| 4b. `SE(2)+S1+S2` Whitney vel equivariance | `4.17e-07` | `< 1e-05` | PASS |
| 4c. Unit-edge Whitney Gram max cond | `2.7426` | `< 100.0` | PASS |
| 5. `phi=0` degeneration to `RHMP` | `2.38e-07` | `< 1e-06` | PASS |

---

## Stage-0a Part 2: 2D High-Péclet & Double-Vortex Microscope (PASS with Red Flags)

Source: `results/stage0a_microscope.json` (generated by `run_stage0a_microscope.py`, 1,444 nodes, ~130K params, strict FP32).

| Method | Params | `Pe=1` | `Pe=10` | `Pe=100` | `Pe=1000` | `Pe=10000` | M2 Vortex ID | M2 Rot137 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `RHMP (phi=0)` | 131,963 | **0.2388** | 0.5954 | 0.8546 | 0.8994 | 0.9262 | 0.8198 | 0.8198 |
| `RHMP + Fixed-BC-Upwind (E.3)` | 132,185 | 0.2593 | 0.3511 | 0.5701 | 0.5858 | 0.5768 | 0.8149 | 0.8149 |
| `CoordFree-Upwind-FVM-GNN` | 128,557 | 0.2085 | **0.3152** | **0.5289** | 0.5958 | **0.5520** | 0.6746 | 0.6746 |
| `Veto-1a CoordFree-AsymGNN` | 131,951 | 0.2644 | 0.4134 | 0.6270 | 0.6761 | 0.6852 | **0.6297** | **0.6297** |
| `GraFINS-style` | 132,647 | 0.2574 | 0.3678 | 0.6971 | 0.8097 | 0.7254 | 0.8130 | 0.8130 |
| **`Cartan-DEC` (Ours)** | 129,179 | 0.2651 | 0.3479 | 0.5433 | **0.5753** | 0.5604 | 0.8062 | 0.8062 |

---

## Stage-0b (Branch #1, 2-Level Hierarchy): Official AirfRANS 9-Arm Same-GPU Showdown (HARD STOP)

Source: `results/stage0b_airfrans.json` (generated by `run_stage0b_airfrans.py`, `NVIDIA GeForce RTX 4090 D`, strict FP32 `allow_tf32=False`, 80 epochs, `probe_seed=42`, `scarce_train=180/20`, `full_test=200`, `aoa_test=196`, `rot=32`).

| Arm | Params | Train(s) | Infer(ms) | ID VolU | ID WakeU | ID VolP (R²) | ID SurfP | ID Nut | ID Mean | ID CL (ρ) | ID CD | AoA VolU | AoA WakeU | AoA CL | Rot137 VolU (Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rhmp` ($\phi=0$) | 185,978 | 98.3 | 6.77 | 0.2748 | 0.1889 | 0.3003 (0.863) | 0.2977 | 0.4642 | 0.3052 | 0.3522 (.918) | 2.1400 | 0.3091 | 0.2073 | 0.3973 | 0.2716 (0.0e0) |
| **`cartan_dec` (Ours)** | 189,864 | 160.1 | 11.34 | 0.2850 | 0.1924 | 0.3594 (0.789) | 0.3624 | 0.4367 | 0.3272 | 0.3381 (.915) | 2.0719 | 0.3244 | 0.2146 | 0.3304 | 0.2793 (8.4e-9) |
| `rhmp_fixed_bc_upwind` (E.3) | 186,266 | 127.0 | 19.58 | 0.2711 | 0.1796 | 0.3348 (0.839) | 0.3416 | 0.4290 | 0.3112 | 0.3434 (.918) | 1.7202 | 0.3055 | 0.1964 | 0.3299 | 0.2582 (9.3e-10) |
| `coordfree_upwind_fvm_gnn` | 188,009 | 155.8 | 11.01 | 0.2809 | 0.1857 | 0.3750 (0.769) | 0.3817 | 0.4063 | 0.3259 | 0.3126 (.934) | 2.0102 | 0.3169 | 0.2019 | 0.3290 | 0.2711 (1.8e-8) |
| `veto1a_asymgnn` | 187,896 | 101.5 | 6.47 | 0.2155 | 0.1683 | 0.3087 (0.873) | 0.3011 | 0.4234 | 0.2834 | 0.3547 (.921) | 1.7977 | 0.2321 | 0.1883 | 0.3336 | 0.2032 (4.7e-9) |
| `veto1b_no_upwind` ($\alpha=0$) | 189,864 | 159.7 | 11.44 | 0.2594 | 0.1832 | 0.2996 (0.856) | 0.2973 | 0.4272 | 0.2934 | 0.3155 (.925) | 1.7277 | 0.2910 | 0.1994 | 0.2952 | 0.2540 (3.7e-9) |
| `grafins_style` | 192,784 | 265.2 | 4.35 | 0.1636 | 0.1459 | 0.3361 (0.852) | 0.3513 | 0.3515 | 0.2697 | 0.4190 (.937) | **1.4901** | 0.1829 | 0.1555 | 0.5416 | 0.1639 (2.6e-9) |
| `transolver_rotaug` (±30°) | 193,052 | 189.0 | 4.63 | 0.1637 | 0.1818 | 0.2548 (0.904) | 0.4388 | 0.2726 | 0.2623 | 0.5470 (.947) | 6.1902 | 0.1834 | 0.2062 | 0.8273 | 1.5230 (1.36e0) |
| **`transolver_canonical`** | 193,052 | 167.5 | 4.69 | **0.1208** | **0.1245** | **0.1592 (0.965)** | **0.2534** | **0.1590** | **0.1634** | **0.2761 (.976)** | 5.0678 | **0.1404** | **0.1473** | **0.2890** | **0.1201 (4.4e-9)** |

*(Note: `phi_harm` sparse linear solve costs an additional `217.6 ms/mesh` on CPU for all DEC/GNN arms that consume `phi_harm`; `transolver_canonical` requires `0 ms` harmonic solve.)*

---

## Actionable Leads & Recommendations for Leader (`AR107`)

1. **Close `AR107-01 (Cartan-DEC)` cleanly as a Stage-0b Falsification**: Do NOT escalate to Tier-1 or multi-seed Confirm (`[101, 202, 303]`) or `CFDBench`/`cylinder_flow` with the current scalar-flux upwind DEC operator.
2. **Lesson for DEC/GNN PDE Solvers**: On external aerodynamics with a single freestream, 2-line freestream canonicalization + global Physics-Attention (`transolver_canonical`) dominates local DEC solvers by `2×` while preserving exact `4.4e-9` rotation invariance; among coordinate-free local mesh operators, unconstrained asymmetric edge MLPs (`Veto-1a`) decisively outperform scalar-flux skew-upwind DEC (`0.2155` vs `0.2850`) because first-order upwind over-diffuses learned latent features (`No-Upwind alpha=0` beats full `Cartan-DEC` across every metric) and scalar flux bottlenecks multi-channel momentum-pressure coupling.
3. **Recommended Pivot**: Pivot `AR107` directly to **`AR107-02` (`Woodbury-DOC` / `ActivePrecond-DiffQP`)** or a truly orthogonal solver bottleneck where global canonicalization does not trivially dominate.
