# STOP_NOTE — NV5-08 (`RH-GASP`)

- **Final Level**: `L0_FALSIFIED`
- **Verdict Source**: Independent Early Forensic Auditor (`00773743-61af-49e6-9369-02d3f1c9f587`) — `[VERDICT: MIRAGE_DETECTED]`
- **Date**: 2026-12-15

## Root Causes (Forensic Confirmed)
1. **Unstable non-Gramian baselines (`G8/G20`)**: Both `Veto1_WristAdmittance` (`L578`) and `Steelman_Taki2026_AugEKF` (`L590`) omitted proportional swing angle feedback $+k_\theta \theta$ and exhibited strictly positive Routh-Hurwitz right-half-plane eigenvalues (`+0.3974`, `+0.0545`).
2. **Defeated from below by 1-line zero-ID LQR (`Veto-1`)**: A constant-gain 4-state LQR at fixed $L_{\text{nom}}=0.35\,\text{m}$ with zero frequency identification ties Clean (`70.3%` vs `71.9%`) and beats `Ours` on Mid-Gust (`75.0%` vs `60.9%`) and Relaxed (`98.4%` vs `73.4%`).
3. **Defeated from above by 112s `GC_RMA_GRU` & `Ablation_EKF_ID` (`G4/G30`)**: Distilled `GC_RMA_GRU` beat `Ours` on 10/10 regimes (`+11~+29 pp`); `Ablation_EKF_ID` achieved lower `wn_mape` (`3.5–4.6%` vs `6.1–7.8%`) and beat `Ours` on Relaxed (`95.3%` vs `80.7%`) and high noise (`>=1.0 N`).
4. **Evaluation & timing defects**: Fixed `t=0.95s` gust missed the `t<=0.85s` ID window by `0.10s`; `get_true_swing_3d` ignored `payload_2` secondary slosh angle; `delay_00ms` equaled `delay_10ms` due to buffer off-by-one.
5. **Operator novelty gap (`G14/G36`)**: Missed classical Fliess & Sira-Ramírez (2003) Algebraic Identification and Shinbrot Modulating Function Method; 4 DOI hits lacked G36 verification.

## Lessons Logged for Future Lanes
- Every analytical/control baseline MUST undergo eigenvalue stability verification before running.
- Never claim `explosive_gain_cleared=true` prior to independent second-agent review.
- Always include a properly tuned constant-gain 4-state LQR `Veto-1` baseline on suspended/underactuated dynamics.
