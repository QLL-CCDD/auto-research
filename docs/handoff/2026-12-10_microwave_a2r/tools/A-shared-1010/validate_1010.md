# Gate 1 & Gate 2 Validation Report — `cooperative/open_microwave_door`

- **Verdict**: `PASS` · elapsed `878.75 s`
- **Frozen Hash**: `3e81a72e2a438131` · **Physics**: `bimanual_d7` (`6f0c75414151a339`)

## Gate Summary

| Check | Status | Key Metric |
|---|---|---|
| Authoring (A1–A8, B1–B5) | PASS | 0 errors |
| Preflight (32 envs) | PASS | footprint=True, neg_ctrl=True, T8(<0.30rad)=0 |
| Nominal Home (64 envs) | PASS | 64/64 (100.0%), vetoes=0 |
| Wide Fan Home (3×128) | PASS | feas=100.0%, SR=95.6%, T12 p95=27.0s, vetoes=0 |
| Coverage vs reference (report only) | INFO | declared=1.1% of 0.8183 m², success/all proposals=367/384 (95.6%), est. effective=1.0% |
| Random Baseline | PASS | SR=0.0% |
| 3-Camera Expert Videos | REVIEW | 0 MP4s, min_rgb_std=0.0 |

## Coverage vs Reference Region

Reference region: union of both arms' forward annuli (r 0.15–0.60 m about each base, x ≥ 0).

- Declared placement region (scene_se2): **1.1%** of the reference area
- Clamps not written in the spec (sampler defaults applied): none
- Expert success over ALL proposals: 367/384 = **95.6%** (over feasible only: 95.6%)
- Rejected before rollout: expert keyframe chain 0, base keepout 0, held-object init 0
- Estimated effective coverage (declared × success/all): **1.0%**
