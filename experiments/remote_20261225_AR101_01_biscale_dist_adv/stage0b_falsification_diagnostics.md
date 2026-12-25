# AR101-01 (BS-DAC) Stage-0a & Stage-0b Honest Falsification Diagnostic Record

- **Hardware**: NVIDIA GeForce RTX 4090 D (`boden-4090d-8cards-0`, strictly `torch.float32`, `allow_tf32=False` for matmul & cuDNN).
- **Pre-flight Hard Assertions**:
  - `assert_mean_preservation` (5-point Gauss-Hermite boundary-contracted symlog support, `u_max=3.5`): `max_abs_error_float64 = 1.07e-14 << 1e-5`, `max_abs_error_float32 = 5.72e-6`.
  - `assert_arm_parity` & `assert_zero_t0_leakage`: Passed across all Stage-0a and Stage-0b slices.
  - Isolated single-process wall-clock ratio on `humanoid-walk (ar=1, g=0.995)`: `Ours-BS-DAC-UniformMicro = 1.074x`, `Ours-BS-DAC-Symlog = 1.112x` (both `<= 1.25x` guardrail; faster than / comparable to equal-param `Global-HLG-3C-ParamMatched = 1.082x`).

## 1. Stage-0a: Continuous-Time Discretized Analytical LQR Microscope (`PASSED`)
- Raw JSON: `stage0a_lqr_microscope.json` (7 arms x 5 dt in `{0.1, 0.05, 0.01, 0.005, 0.002}` x 2 seeds `[101, 202]`, 70 runs).
- Fitted log-log slope of `rho_AV` vs `dt`: **`2.033`** (confirms exact $O(\delta t^2) = O((1-\gamma)^2)$ collapse).
- High-discount action-gradient cosine `cos(grad_a Q_hat, grad_a Q*)`:
  - `dt=0.005 (gamma=0.9950)`: `Global-HLG-B101 = 0.414` (`-0.517` vs `dt=0.1`), `Veto1a-HLG-B501 = 0.317`, `Veto1a-TwoHot-B501 = 0.239`, `DySEL-HLG = 0.305`, `Veto1b-Scalar-DAU = 0.753` vs **`Ours-BS-DAC-Symlog = 0.827`** (`+0.413` over best single-support, `+0.074` over `Scalar-DAU`) and **`Ours-BS-DAC-UniformMicro = 0.823`**.
  - `dt=0.002 (gamma=0.9980)`: `Global-HLG-B101 = 0.358` (`-0.573` vs `dt=0.1`), `Veto1a-HLG-B501 = 0.326`, `Veto1a-TwoHot-B501 = 0.153`, `DySEL-HLG = 0.158`, `Veto1b-Scalar-DAU = 0.713` vs **`Ours-BS-DAC-Symlog = 0.741`** (`+0.383` over best single-support, `+0.028` over `Scalar-DAU`) and **`Ours-BS-DAC-UniformMicro = 0.741`**.

## 2. Stage-0b: DMControl Hard Online SAC (`FALSIFIED / STOP-LOSS`)
- Raw JSON: `stage0b_dmc_results.json` (v4 shift-invariant gamma-contractive DAU Bellman diagnostic, 100k env steps, UTD=2, running obs_norm + return-std scaling, seed=101, `humanoid-walk g=0.99 ar=2` and `dog-trot g=0.995 ar=1`).
- Three progressive Bellman formulations were tested and diagnosed:
  1. **v2 (Soft-Bellman entropy-centered `y_A` with `alpha*H/(1-gamma)` + `y_V = V_bar + (1-gamma)*A_bar`)**: Unscaled `alpha=0.2` produced `alpha*H/(1-gamma) = +283..+720` at step 1, saturating `BS-DAC` at `+32.12` (`ret=1.4`, `cos12=0.009`) and exploding `Scalar-DAU` to `mc_mae=100k..285k`, while `Global-HLG-3C` reached `244.3` and `Global-HLG-2C` reached `196.1` at 100k on `humanoid-walk`.
  2. **v3 (Pure-reward Bellman, zero entropy term in critic, stable softplus tanh log-prob, `init_alpha=0.01`)**: Removing `alpha*H` entirely STILL caused `Scalar-DAU` to explode (`mc_mae=22,447` on `dog-trot` at 50k) and `BS-DAC` to pin against `v_max=+10.0` (`ret=1.0`, `cos12=0.078`), proving `y_V = 1.0*V_bar(s) + (1-gamma)*A_bar(s, a_tilde)` is non-contractive under off-policy actor exploitation.
  3. **v4 (Shift-invariant gamma-contractive DAU Bellman `y_V = r_bar + gamma*V_bar(s') + (1-gamma)*(A_bar(s,a_tilde) - A_bar(s,a))`, recorded in `stage0b_dmc_results.json`)**:
     - Eliminated early value explosion (`mc_mae` dropped from `681 -> 9.7` at 25k for `Scalar-DAU` and `4.7` for `BS-DAC`).
     - Yet across 25k -> 100k steps on BOTH tasks, ALL four `1/(1-gamma)` decoupled advantage critics STILL failed to learn and collapsed to orthogonal twin-critic action gradients (`cos12 ~= 0.00`):
       - `humanoid-walk (g=0.99, ar=2)` at 100k: `Global-HLG-2C = 175.0 (cos12=0.517, mc_mae=8.5)` vs `Ours-BS-DAC-Symlog = 1.3 (cos12=0.017)`, `Ours-BS-DAC-UniformMicro = 1.4 (cos12=-0.033)`, `Veto1b-Scalar-DAU-MSE = 1.1 (cos12=-0.075, mc_mae=851.5)`, `Veto1b-Scalar-DAU-Huber = 1.2 (cos12=-0.025, mc_mae=429.3)`.
       - `dog-trot (g=0.995, ar=1)` at 100k: `Global-HLG-2C = 62.3 (cos12=0.145, mc_mae=18.2)` vs `Ours-BS-DAC-Symlog = 10.9 (cos12=-0.002)`, `Ours-BS-DAC-UniformMicro = 12.3 (cos12=0.027)`, `Veto1b-Scalar-DAU-MSE = 8.0 (cos12=-0.011, mc_mae=4060.3)`, `Veto1b-Scalar-DAU-Huber = 6.6 (cos12=-0.064, mc_mae=3067.8)`.

## 3. Root-Cause Scientific Conclusion
In online high-DoF neural RL, macro state-value estimation error $\epsilon_V(s) = V_{\bar\psi}(s) - V^\pi(s)$ is non-stationary across the shifting policy and replay buffer. Dividing the TD residual by $(1-\gamma)$ in $\hat{y}_A = (\bar{r} + \gamma V_{\bar\psi}(s') - V_{\bar\psi}(s))/(1-\gamma)$ amplifies state-value approximation noise $(\gamma \epsilon_V(s') - \epsilon_V(s))$ by $100\times\text{–}200\times$, overwhelming the $O(1)$ action-advantage signal and driving independent twin advantage heads to fit orthogonal noise directions (`cos12 ~= 0.00`). Unlike Stage-0a LQR (fixed policy evaluation on smooth quadratic $V^*$), this $O((1-\gamma)^{-1})$ V-error amplification breaks decoupled `1/(1-gamma)` advantage targets (both scalar DAU and distributional BS-DAC) in online continuous control, triggering the Stage-0b stop-loss cleanly.
