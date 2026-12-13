# Table 2: Closed-Loop 3D Best-of-N Continuation-Noise Decomposition (MetaWorld-MT50 & LIBERO, Strict FP32)

| Benchmark / Backbone | Fork t* | States (n) | Vanilla N=1 | Naive Oracle N=8 | Identical-Clone N=8 (Fake) | CRN-Locked N=8 | Det-Cont N=8 | Medoid-CRN | Delta_obs | Delta_clone | Delta_CRN | rho_mirage | Clone vs Van p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MT50 (PI0) | replan=0 (t*=0) | 32 | 53.1% | 71.9% | **68.8%** | 56.2% | 62.5% | 50.0% | +18.8 | **+15.6** | +3.1 | **83.3%** | 0.0625 |
| MT50 (PI0) | replan=4 (t*=20) | 16 | 68.8% | 81.2% | **81.2%** | 75.0% | 75.0% | 68.8% | +12.5 | **+12.5** | +6.2 | **50.0%** | 0.5 |
| MT50 (PI05) | replan=0 (t*=0) | 32 | 43.8% | 84.4% | **81.2%** | 59.4% | 75.0% | 37.5% | +40.6 | **+37.5** | +15.6 | **61.5%** | 0.000488 |
| MT50 (PI05) | replan=4 (t*=20) | 16 | 56.2% | 68.8% | **62.5%** | 75.0% | 62.5% | 50.0% | +12.5 | **+6.2** | +18.8 | **-50.0%** | 1 |
