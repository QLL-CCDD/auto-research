# AR106-06 (`Exact-KFS-Cholesky / Exact-EKFS`) Pause Snapshot (2026-12-26 07:41 UTC)

- **Reason**: Emergency pipeline pause requested by Qian Lei (`07:37 UTC`) and relayed by leader.
- **Branch / PR**: `remote-exp/AR106-06` (Draft PR `#120`; kept Draft, `main` & `MASTER_IDEA_LEDGER.md` untouched, **all 15 historical Stage-0a/0b `results/*.json` strictly zero-byte untouched**).
- **Stage-0c Rework Compute Spent Before Pause**: **`1.775 GPUh`** (`<= 2.00 GPUh` hard ceiling; `0.225 GPUh` unspent):
  - `A1` initial (`beijin8n1-gpu0`): `0.552 GPUh`
  - `A2+A3a` initial (`beijin8n1-gpu7`): `0.556 GPUh`
  - `F2` (`beijin8n1-gpu7`): `0.250 GPUh`
  - `F1` (`beijin8n1-gpu0`): `0.250 GPUh`
  - `F2b` (`beijin8n1-gpu7`): `0.167 GPUh`
  - `F3` (`beijin8n1-gpu2`): cancelled cleanly in queue (`0.000 GPUh`)
- **Zero Leftover GPU / Background Processes Confirmed**: `beijin-4090D-8-node-01` verified `ZERO_LEFTOVER_PROCESSES` via `ps -eo pid,args | grep AR106-06`.

---

## 1. Completed Stage-0c Gate 1 R1 Rework Results (Saved in NEW `results/stage0c_*.json`)

### A3a — Strictly Parameter-Matched `PyJuice_Cat2` (`100% DONE`, 6/6 Deep UCI, `n_params(PyJuice) > n_params(Exact-KFS)`)
Evidence: `results/stage0c_step1_a2_a3a_baselines.json` (`pyjuice 2.7.1`, proper binary `Categorical(num_cats=2)`, 3 seeds `[101,102,103]`, 35 ep, RTX 4090 D strict FP32):

| Dataset | `Exact-KFS` (`K=32`, `n_params`) | `PyJuice_Cat2_K32` (`n_params`) | `PyJuice_Cat2_ParamMatched` (`K`, `n_params`) | `Exact-KFS` vs Param-Matched `PyJuice` |
|---|---:|---:|---:|---:|
| **`plants`** | **`13.1129 ± 0.2762`** (`74,080`) | `13.8710 ± 0.0463` (`54,624`) | `13.8405 ± 0.0156` (`K=40`, `82,424`) | **`-0.7276 nats`** |
| **`baudio`** | **`39.9595 ± 0.0535`** (`107,808`) | `40.7866 ± 0.0149` (`67,872`) | `40.7838 ± 0.0076` (`K=44`, `123,084`) | **`-0.8243 nats`** |
| **`jester`** | **`52.5526 ± 0.0098`** (`107,808`) | `52.7414 ± 0.0059` (`60,704`) | `52.7372 ± 0.0046` (`K=46`, `119,282`) | **`-0.1846 nats`** |
| **`bnetflix`** | **`56.3978 ± 0.0428`** (`107,808`) | `57.5904 ± 0.0098` (`61,728`) | `57.6354 ± 0.0185` (`K=46`, `121,398`) | **`-1.2376 nats`** |
| **`dna`** | **`79.7345 ± 0.0441`** (`194,848`) | `79.8735 ± 0.0107` (`129,312`) | `79.9366 ± 0.0148` (`K=40`, `196,904`) | **`-0.2021 nats`** |
| **`accidents`** | `27.4283 ± 0.3090` (`119,776`) | `27.1180 ± 0.0283` (`55,264`) | **`27.0597 ± 0.0193`** (`K=52`, `135,996`) | `+0.3686 nats` |

**Takeaway**: **5/6 deep wins fully survive strict `n_params(PyJuice) > n_params(Exact-KFS)` matching** (`+40%..+100%` more PyJuice params shift PyJuice by only `0.00–0.05 nats`).

### A1 — Interior-Point Lower-LR De-Truncation (`2/5 DONE`: `baudio`, `digits_dequant_d64`; `3/5 PENDING`)
Evidence: `results/stage0c_step1_a1_detrunc.json` (auto-probed down to `5e-5` for AdamW and `3e-4` for Diag-AGF, 3 seeds):
- **`baudio` True HCLT (`K=32, 35 ep`)**:
  - `Uniform_Exact_KFS_Cholesky` (`lr=0.25`): **`39.9595 ± 0.0535`** (`97.2s`) — **#1 OVERALL**
  - `Uniform_Diag_AGF_Adam` (de-truncated interior `lr=1e-3`): `41.9491 ± 0.1096` (`74.0s`; improved from `47.07`) -> `Exact-KFS` still leads **`-1.99 nats`**
  - `Uniform_Sphere_AdamW` (de-truncated interior `lr=1e-4`): `42.3231 ± 0.2473` (`70.8s`; improved from `43.96`) -> `Exact-KFS` still leads **`-2.36 nats`**
  - `Ortho_Sphere_AdamW` (de-truncated interior `lr=2e-4`): `43.5603 ± 0.0571` (`70.9s`) -> `Exact-KFS` still leads **`-3.60 nats`**
- **`digits_dequant_d64` Continuous $L^2$-RBF HCLT (`K=32, 30 ep`)**:
  - `Uniform_Exact_KFS_Cholesky` (`lr=0.5`): **`48.8947 ± 0.0651`** (`33.7s`) — **#1 OVERALL**
  - `Uniform_Sphere_AdamW` (verified interior `lr=1e-3`): `55.0296 ± 0.7944` (`22.0s`) -> `Exact-KFS` leads **`-6.13 nats`**
  - `Uniform_Diag_AGF_Adam` (`lr=3e-3`): `61.6614 ± 0.0963` (`22.2s`)
  - `Ortho_Sphere_AdamW` (`lr=1e-3`): `62.3574 ± 0.5158` (`22.5s`)
- **Pending (ready to resume via `stage0c_final_f3.py`)**: `tucker_plants_k16`, `step1b_mnist_k64` (12 ep, 3 seeds), `mnist14_cont_d196` (20 ep, 3 seeds).

### A2 — Fixed `EmpSOAP` (Vyas et al. ICLR 2025 Alg. 1) + Full Veto-1 + Official `libcirkit 0.3.1` (`PARTIAL DONE`)
Evidence: `baselines_squared_pc.py` (fixed `SphereEmpSOAPOptimizer` original-coord `m1` + `HCLTSquaredPC` support for `SphereEmpKFAC` & `UnitaryLandingAdam`) & `results/stage0c_step1_a2_a3a_baselines.json`:
- **`plants` (`100% DONE`, all 6 A2 arms + Stage-0b AdamW + A3a Param-Matched PyJuice)**:
  1. **`Uniform_Exact_KFS_Cholesky`**: **`13.1129 ± 0.2762`** (`74,080`, `60.4s`) — **#1 OVERALL**
  2. `Uniform_Sphere_Muon` (`lr=1e-3`): `13.3444 ± 0.1181` (`74,080`, `51.1s`)
  3. `Uniform_Sphere_EmpSOAP_Fixed` (`lr=3e-4`): `13.6109 ± 0.0581` (`74,080`, `48.7s`; fixed from broken `15.3320`)
  4. `PyJuice_Cat2_ParamMatched` (`K=40`): `13.8405 ± 0.0156` (`82,424`, `6.35s` pure)
  5. `Uniform_Sphere_AdamW`: `14.1953 ± 0.0169` (`74,080`)
  6. **Official `Cirkit_031_SquaredHCLT_AdamW`** (`lr=1e-2`): `14.2781 ± 0.0728` (`123,232` params, `48.1s`)
  7. `Unitary_LandingAdam` (ICLR 2026, `lr=3e-3`): `15.4585 ± 0.2045` (`74,080`, `46.7s`)
  8. `Uniform_Sphere_EmpKFAC` (`lr=0.15`): `21.1226 ± 0.8073` (`74,080`, `50.8s`)
- **`baudio` (EmpSOAP_Fixed & Muon DONE)**:
  - `Uniform_Sphere_EmpSOAP_Fixed` (`lr=1e-3`): `43.9797 ± 0.2204` (`76.9s`) — `Exact-KFS (39.9595)` leads **`-4.02 nats`**
  - `Uniform_Sphere_Muon` (`lr=3e-3`): `44.2892 ± 0.1318` (`82.2s`) — `Exact-KFS (39.9595)` leads **`-4.33 nats`**
- **`dna` (EmpSOAP_Fixed & Muon DONE)**:
  - **`Uniform_Sphere_EmpSOAP_Fixed` (`lr=1e-3`)**: **`79.6563 ± 0.0468`** (`56.9s`) — edges `Exact-KFS (79.7345)` by `-0.078 nats` (honestly recorded!).
  - `Uniform_Sphere_Muon` (`lr=3e-3`): `80.3577 ± 0.0334` (`61.2s`).
- **Pending (ready to resume)**: 2nd `libcirkit 0.3.1` dataset (`dna`), `accidents` Veto-1, `baudio`/`dna` `EmpKFAC` & `Landing`.

### Step 2 (`A3b` & `A4`) — Ready to Resume Immediately
- `stage0c_step2_a3b_ext_uci_and_accidents.py` and `stage0c_final_f3.py` are written and syntax-checked (covering `accidents` mechanistic root-cause diagnostic + extended UCI `pumsb_star, tretail, kosarek, msweb`).
- A4 updates (`audit_manifest.json` paired `baseline_sr` + `cold_water_four_questions`, `STAGE0_EXPERIMENT_LOG.md` exact FP64 tolerances, `scope.json` sync) deferred until final post-pause resume so `audit_manifest.json` remains 100% `0 ERROR / 0 WARN` aligned with locked `stage0b_summary.json` during pause.

---

## 2. Remote Disk & Model Weight / Checkpoint Inventory
- **Host**: `beijin-4090D-8-node-01` (`/home/dengke/qll/ar-exp/AR106-06`, total `437 MiB`):
  - Contains ONLY isolated pip packages (`pydeps/`), public UCI/MNIST datasets (`data/Density-Estimation-Datasets`), Python scripts, logs, and JSONs (all Stage-0a/0b/0c raw JSONs are already pushed to GitHub).
  - **Model weights / checkpoints (`.pt` / `.pth` / `.ckpt` / `.safetensors` / `.bin`)**: **NONE (0 files)** (only `pydeps/a1_coverage.pth`, a Python `coverage` package path config file). **No Hugging Face weight upload is needed.**
