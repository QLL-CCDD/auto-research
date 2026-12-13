# Table 1 (C-A2): 0-GPU LIBERO Free-Space Call Slack & Frequency-Latency Degradation (3.3B Pi0.5 FP32)

| Suite | Freq | Episodes | Vanilla SR (%) | Mean Steps | Mean Calls | Mean Delay (ticks) | Est. Gripper Flips | Calls / Gripper Flip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10hz | 30 | 86.67 | 157.1 | 16.10 | 3.00 | 3.21 | **5.01x** |
| `libero_spatial` | 20hz | 30 | 63.33 | 209.5 | 21.30 | 6.00 | 5.57 | **3.83x** |
| `libero_object` | 10hz | 30 | 93.33 | 171.2 | 17.43 | 3.01 | 3.03 | **5.75x** |
| `libero_object` | 20hz | 30 | 50.00 | 250.0 | 25.27 | 6.02 | 7.22 | **3.50x** |
| `libero_goal` | 10hz | 30 | 86.67 | 163.3 | 16.70 | 3.01 | 1.70 | **9.82x** |
| `libero_goal` | 20hz | 30 | 63.33 | 201.8 | 20.43 | 6.00 | 3.97 | **5.15x** |
| `libero_10` | 10hz | 30 | 76.67 | 366.0 | 36.90 | 3.00 | 5.68 | **6.50x** |
| `libero_10` | 20hz | 30 | 53.33 | 448.0 | 45.10 | 6.00 | 10.04 | **4.49x** |

> **Pooled 4-Suite Summary**: 10Hz Vanilla SR = **85.84%** (21.78 calls, **6.77 calls/flip**) -> 20Hz Vanilla SR = **57.50%** (28.02 calls, **4.24 calls/flip**; drop = **-28.34 pp**).
