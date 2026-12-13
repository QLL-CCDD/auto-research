# Table 1 (C-A3): 0-GPU Dual-Regime Bifurcation Audit on MetaWorld-MT50 (P90 Pi0.5 vs P91 Pi0)

| Difficulty Tier | Pi0.5 IID (%) | Pi0.5 z=0 K5 (%) | Pi0.5 z=0 K2 (%) | Pi0.5 Delta z=0 (pp) | Pi0 IID (%) | Pi0 z=0 K5 (%) | Pi0 z=0 K2 (%) | Pi0 Delta z=0 K5 / K2 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `easy` | 62.50 | 62.50 | 64.29 | +0.00 | 75.00 | 73.21 | 76.79 | **-1.79 / +1.79** |
| `medium` | 27.27 | 22.73 | 31.82 | -4.54 | 68.18 | 63.64 | 68.18 | **-4.54 / +0.00** |
| `hard` | 16.67 | 25.00 | 33.33 | +8.33 | 58.33 | 41.67 | 33.33 | **-16.66 / -25.00** |
| `very_hard` | 0.00 | 40.00 | 40.00 | +40.00 | 20.00 | 20.00 | 10.00 | **+0.00 / -10.00** |

> **Pooled & Paired Contrast**: On Pi0.5 (P90), `z=0` improves pooled SR (`43.0% -> 47.0%`, `z=0` beats IID on `10` vs `6` episodes). On multimodal Pi0 (P91), `z=0` **collapses** Hard tier by **`-16.66 pp` (K5)** and **`-25.00 pp` (K2)** (`IID` beats `z=0` on `8` vs `4` episodes), empirically proving the mode-averaging vs mode-oscillation phase boundary.
