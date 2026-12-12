# W2-07 (RL-ANATOMY) Formal Theoretical Proofs & Mechanistic Derivations

> **Status**: Working theoretical companion for ICML 2027 Manuscript `W2-07` ("The 0.02% Observation-Blind Flow-Time Subspace of Online VLA-RL").
> All architecture equations match verbatim `lerobot/policies/pi05/modeling_pi05.py` and `transformers/models/gemma/modeling_gemma.py` (`PiGemmaRMSNorm`, `PiGemmaModel`).

---

## 1. Exact Architecture & Active Degree-of-Freedom Accounting (Proposition 1)

Consider a flow-matching Vision-Language-Action (VLA) model $v_\theta(x_t, o, t)$ whose VLM backbone (vision tower + language model) is frozen ($\Delta \theta_{\text{VLM}} = 0$, verified across 129/129 VLM tensors with $\max|\Delta \theta_{\text{VLM}}| = 0.0$) and whose $L$-layer action expert ($L = 18$, hidden width $d = 1024$) is conditioned on scalar flow time $t \in (0, 1]$ through $2L + 1 = 37$ adaptive RMSNorm (`adaRMS`) blocks:

1. **Time Encoder (`time_mlp`)**:
   $$\phi(t) = \mathrm{SiLU}\!\left(W_{\text{out}}\,\mathrm{SiLU}\!\left(W_{\text{in}}\,\psi_{\sin}(t) + b_{\text{in}}\right) + b_{\text{out}}\right) \in \mathbb{R}^{d}, \qquad d = 1024.$$
2. **Layer-wise `adaRMS` Projection ($j \in \{1, \dots, 37\}$)**:
   $$T_j(t) = W_j \phi(t) + b_j = \big[s_j(t),\; \beta_j(t),\; g_j(t)\big] \in \mathbb{R}^{3d}, \qquad s_j, \beta_j, g_j \in \mathbb{R}^{d},$$
   corresponding to `scale` $[0:d]$, `shift` $[d:2d]$, and `gate` $[2d:3d]$ (`scale, shift, gate = modulation.chunk(3, dim=-1)` in `PiGemmaRMSNorm.forward`).
3. **Transformer Residual Update ($\ell \in \{0, \dots, L-1\}$)**:
   Let $h \in \mathbb{R}^{H \times d}$ denote the $H$-token action-chunk hidden states entering block $\ell$:
   $$\tilde{h}_1 = \mathrm{RMSNorm}(h) \odot (1 + s_{2\ell}(t)) + \beta_{2\ell}(t), \qquad h' = h + g_{2\ell}(t) \odot \mathrm{Attn}_\ell(\tilde{h}_1; K_{\text{VLM}}(o), V_{\text{VLM}}(o)),$$
   $$\tilde{h}_2 = \mathrm{RMSNorm}(h') \odot (1 + s_{2\ell+1}(t)) + \beta_{2\ell+1}(t), \qquad h_{\ell+1} = h' + g_{2\ell+1}(t) \odot \mathrm{MLP}_\ell(\tilde{h}_2).$$
   Finally, after layer $L-1$, `gemma_expert.model.norm` ($j = 37$) applies:
   $$h_{\text{out}} = \mathrm{RMSNorm}(h_L) \odot (1 + s_{37}(t)) + \beta_{37}(t),$$
   and **discards** $g_{37}(t)$ (`hidden_states, _ = self.norm(hidden_states, adarms_cond)`).

### Proposition 1 (Exact Active Parameter Count)
The full `TimeMod` weight block (`time_mlp` + 37 `adaRMS.dense` layers) contains:
$$P_{\text{TimeMod}} = \underbrace{2(d^2 + d)}_{\text{time\_mlp}: 2,099,200} + \underbrace{37(3d^2 + 3d)}_{\text{37 adaRMS.dense}: 116,505,600} = 118,604,800 \text{ parameters } (3.27\% \text{ of } 3.62\text{B}).$$
Yet on any fixed $K$-step Euler / Flow-SDE denoising schedule $\mathcal{T}_K = \{t_0, \dots, t_{K-1}\}$ (e.g., $K = 5$ on MetaWorld/ManiSkill/CALVIN, $K = 10$ on LIBERO/RoboTwin), the total number of **causally active scalars** entering the action-expert computation graph is strictly:
$$D_{\text{active}} = 36 \cdot (3d) + 1 \cdot (2d) = 112,640 \text{ per step}, \qquad P_{\text{T-Table}}(K) = K \cdot D_{\text{active}}.$$
For $K = 5$, $P_{\text{T-Table}}(5) = 563,200$ active floats (**$0.01555\%$** of the $3.622\text{B}$ model; full unmasked tensor $5 \times 37 \times 3072 = 568,320 = 0.01569\%$, $2.168\text{ MiB}$ in FP32) — a **$210.6\times$ parameter compression** relative to `TimeMod` and **$6,431\times$** relative to the full VLA.

---

## 2. Theorem 1 (Finite-Grid Observation-Blind Functional Isomorphism)

**Theorem 1.** *Fix any frozen SFT base model $\theta_{\text{sft}}$ and any deterministic $K$-step flow-matching / Flow-SDE / Flow-Noise time grid $\mathcal{T}_K = \{t_0, \dots, t_{K-1}\}$. Let $\theta_{\text{rl}} = \theta_{\text{sft}} + \Delta\theta_{\text{TM}}$ be any policy obtained by modifying **only** the `TimeMod` parameters (`time_mlp` and the $2L+1$ `adaRMS.dense` layers) while keeping all VLM, attention, MLP, and action-projection parameters frozen. Define the observation-independent lookup table $\Delta T \in \mathbb{R}^{K \times D_{\text{active}}}$ by*
$$\Delta T[k, j] \triangleq T_j^{\text{rl}}(t_k) - T_j^{\text{sft}}(t_k), \qquad k \in \{0, \dots, K-1\},\; j \in \{1, \dots, 37\}.$$
*Then:*
1. *(Exact Bit-Level Functional Equivalence)* For **every** observation $o$ (arbitrary images, language prompts, robot proprioception), **every** latent noise sample $x_0 \in \mathbb{R}^{H \times d_a}$, and **every** Flow-SDE / Flow-Noise stochastic perturbation sequence $\{\epsilon_k\}_{k=0}^{K-1}$, injecting $\Delta T[k]$ additively onto the SFT `adaRMS` outputs at denoising step $k$ yields the **exact same vector field and action trajectory**:
   $$v_{\theta_{\text{sft}} + \Delta\theta_{\text{TM}}}(x_{t_k}, o, t_k) \equiv v_{\theta_{\text{sft}};\,\Delta T}(x_{t_k}, o, t_k) \qquad \forall (x_{t_k}, o, k).$$
2. *(Universal Low-Rank Weight Bound)* Moreover, even in weight space (`adaRMS.dense` matrices $W_j \in \mathbb{R}^{3d \times d}$), any SGD / AdamW / PPO update trained exclusively on grid $\mathcal{T}_K$ has per-step weight gradient
   $$\nabla_{W_j} \mathcal{L} = \sum_{k=0}^{K-1} \left(\frac{\partial \mathcal{L}}{\partial T_j(t_k)}\right) \phi(t_k)^\top \in \mathrm{span}\{\phi(t_0), \dots, \phi(t_{K-1})\},$$
   whose **exact row-space rank is at most $K$** ($\mathrm{rank}(\nabla_{W_j} \mathcal{L}) \le K$, e.g., $K = 5$ out of $d = 1024$). With a mildly drifting `time_mlp` ($\phi^{\text{rl}}(t_k) \ne \phi^{\text{sft}}(t_k)$), the cumulative update remains bounded near $\mathcal{O}(K)$ (empirically $r_{90} \in [4.4, 6.7]$ across 7/8 `Pi0.5` runs!).

*Proof.*
(1) In the computational graph of `Pi0.5`, the parameters of `time_mlp` and `adaRMS.dense` enter the action expert **solely** through the tuple of tensors $\{T_j(t_k)\}_{j=1}^{37}$ evaluated at $t_k \in \mathcal{T}_K$, which has zero syntactic dependency on $(o, x_{t_k}, \epsilon_k)$. By substitution $T_j^{\text{rl}}(t_k) = T_j^{\text{sft}}(t_k) + \Delta T[k, j]$, every downstream tensor operation receives identically equal inputs (up to floating-point order of addition, verified empirically as $\max|\Delta v| < 10^{-5}$ in `P92A`).
(2) For each step $k$, $\phi(t_k) \in \mathbb{R}^d$ is identical across all $B$ batch elements, all $H$ action-chunk tokens, and all environments. Summing the outer-product gradients over the batch yields $\sum_{b=1}^B g_{b,k} \phi(t_k)^\top = \left(\sum_{b=1}^B g_{b,k}\right) \phi(t_k)^\top$, a **rank-1 matrix per denoising step $k$**, so the sum over $K$ steps has rank $\le K$. $\square$

---

## 3. Theorem 2 (Observation-Blind Ballistic Drift vs. Observation-Conditioned Diffusive Drift)

Why does **94.23%** of online VLA-RL update energy collapse into `TimeMod` on `Pi0.5` (with $10\times$–$11.7\times$ larger relative weight movement than `Attn+MLP` and **$>20,000\times$ random lock-in onto $\mathrm{span}(T_{\text{sft}})$**), whereas `Pi0` (without `adaRMS`) routes **84.43%** of its RL update into `Attn+MLP` ($r_{90} = 604$–$650$)?

### Mechanism A: Gradient Signal-to-Noise Ratio (SNR) Gap under AdamW
Consider online multi-task RL optimization (PPO / GRPO / FlowSDE / FlowNoise) with AdamW step size $\eta$ over $M$ updates across a diverse task/state distribution $\mathcal{D}$ (e.g., 50 MetaWorld tasks or 130 LIBERO tasks). Let $g_m \in \mathbb{R}^p$ be the stochastic minibatch gradient of a parameter block at update $m$, with mean $\mu = \mathbb{E}_{\mathcal{D}}[g]$ and variance $\sigma^2 = \mathrm{Var}_{\mathcal{D}}(g)$ per coordinate.

Under sign-normalized adaptive updates (AdamW with $\beta_1, \beta_2$ and small $\epsilon$), the expected drift per step along coordinate $i$ satisfies:
$$\mathbb{E}[\Delta \theta_i^{(m)}] \approx -\eta\,\mathrm{erf}\!\left(\frac{\mu_i}{\sqrt{2}\,\sigma_i}\right) \approx \begin{cases} -\eta\,\mathrm{sign}(\mu_i) & \text{if } |\mu_i|/\sigma_i \gg 1 \text{ (Ballistic regime: } \|\Delta \theta_M\| = \Theta(M\eta)\text{)}, \\ -\eta\sqrt{\tfrac{2}{\pi}}\frac{\mu_i}{\sigma_i} & \text{if } |\mu_i|/\sigma_i \ll 1 \text{ (Diffusive regime: } \|\Delta \theta_M\| = \Theta(\sqrt{M}\eta)\text{)}. \end{cases}$$

- **In `Pi0.5` (`adaRMS` Broadcast Highway)**:
  Every `adaRMS` gate $g_{2\ell+1}(t_k)$ multiplies the entire $H$-token residual output $\mathrm{MLP}_\ell(\tilde{h}_2)$ across **all $B$ trajectories and all $H$ chunk tokens** using the **exact same input vector $\phi(t_k)$**:
  $$\frac{\partial \mathcal{L}}{\partial g_j(t_k)} = \frac{1}{B} \sum_{b=1}^B A_b \sum_{h=1}^H \left(\frac{\partial \log \pi_b}{\partial h_{\text{res}, b, h}} \odot \mathcal{F}_j(\tilde{h}_{b, h})\right).$$
  Whenever online RL rewards a **global flow-velocity modulation** (e.g., sharper denoising gain at early $t=1.0, 0.8$ or damped terminal velocity at $t=0.2$ to reduce overshoot/jitter across tasks), the inner product $\langle \partial \log \pi_b / \partial v_b, \mathcal{F}_j \rangle$ shares a **consistent sign across all observations, tasks, and chunk tokens**. Hence `adaRMS.dense` sits in the **high-SNR ballistic regime**, accumulating $\|\Delta W_{\text{TM}}\| = \Theta(M\eta)$ while simultaneously solving the bulk of the advantage signal — **shielding `Attn+MLP`** from needing large updates (explaining why `Pi0.5 Attn+MLP` relative movement drops $3.7\times$ below `Pi0 Attn+MLP`: $0.0023$ vs $0.0085$ on MetaWorld!).
- **In `Attn+MLP`**:
  Each linear projection $W_{\text{attn}}$ / $W_{\text{mlp}}$ receives observation- and state-dependent activations $h(o, x_t)$ whose directions rotate across tasks, camera views, and objects. Therefore $\mathrm{Var}_{\mathcal{D}}(\nabla_{W_{\text{AM}}} \mathcal{L})$ is large relative to $|\mu|$, keeping `Attn+MLP` in the **low-SNR diffusive regime** ($\|\Delta W_{\text{AM}}\| \propto \sqrt{M}\eta$).
- **In `Pi0` (No `adaRMS`, Input-Only Concatenation `action_time_mlp`)**:
  Time is concatenated with noisy action tokens **only once before Layer 0** (`action_time_mlp_in`: $3.15\text{M}$ params vs $118.6\text{M}$ across 37 depth-cascaded `adaRMS` layers in `Pi0.5`). There is **no observation-blind multiplicative bypass** in Layers $0 \dots 17$. Consequently, RL cannot modulate deep residual gains ($L_{12..17}$) through an observation-blind shortcut; the policy gradient must flow through observation-conditioned `Attn+MLP` weights (`84.43%` energy, $r_{90} = 604$–$650$, $3.7\times$ higher relative `Attn+MLP` shift).

### Mechanism B: Why Multiplicative `gate+scale` Dominates `shift` (~98% vs ~2%) & Locks onto $\mathrm{span}(T_{\text{sft}})$ at $>20,000\times$ Random
1. **Why `gate` ($\approx 70\%$) + `scale` ($\approx 28\%$) $\gg$ `shift` ($\approx 2\%$)**:
   In `PiGemmaRMSNorm`, the additive `shift` $\beta_j(t)$ injects a **constant, observation-blind offset** across all action tokens, which cannot scale proportionally to the state-dependent residual direction $\mathcal{F}_j(\tilde{h}(o, x_t))$. By contrast, `gate` $g_j(t)$ and `scale` $s_j(t)$ **multiplicatively amplify or damp the existing SFT observation-conditioned features** $\mathcal{F}_j(\tilde{h}(o, x_t))$! Thus multiplicative `adaRMS` modulation preserves SFT's visual-semantic grounding while retuning the **effective step size / sharpness / damping** of the flow vector field along $t \in [0, 1]$.
2. **Why `post_attn_layernorm` ($\approx 74\%$) $>$ `input_layernorm` ($\approx 25\%$) and `layers 12–17` ($\approx 50\%$+) $>$ `layers 0–5` ($\approx 17\%$–$19\%$)**:
   Because `gemma_expert` computes joint attention with frozen VLM KV-caches, early layers align visual-action cross-attention (`input_layernorm`), whereas deeper MLP residual blocks (`layers 12–17`, `post_attn_layernorm`) directly shape the output velocity magnitude before `action_out_proj`. Backpropagating a velocity-gain reward from $v_\theta$ gives the largest coherent Jacobian directly at deep MLP gates!
3. **Why $\Delta T$ Locks onto $\mathrm{span}(T_{\text{sft}}[0 \dots K-1])$ and Fails Under $1.5\times$ Extrapolation**:
   Across all 8/8 `Pi0.5` runs spanning 5 benchmarks, `diag5` ($K=5$ per-step scalar rescalings $\alpha_k T_{\text{sft}}[k]$, random expectation $1/112,640 = 0.0008878\%$) captures a mean of **$88.20\%$** of $\Delta T$ energy (**$99,349\times$ random enrichment**), and `span25` ($K^2=25$ scalars, random expectation $5/112,640 = 0.004439\%$) captures **$91.51\%$** (**$20,615\times$ random**). Two distinct physical mechanisms can project onto $\mathrm{span}(T_{\text{sft}})$: (i) **schedule gain recalibration** along the pretrained SFT modulation basis, and (ii) **regularization / weight-decay shrinkage** along large-norm SFT activations ($\|T_{\text{sft}}\|_2 \approx 508$). Consequently, we do **not** assume *a priori* from activation energy alone that `span25` carries 100% of closed-loop RL gain; `P92A` directly adjudicates `span25` ($97.3\%$ energy) vs. `orth_residual` ($2.7\%$ energy) in closed-loop rollouts, while full `T-Table` ($563.2\text{K}$ active DoF, Theorem 1) losslessly retains **both**.
   - *Remark (Algebraic Transitivity of Cross-Benchmark Collinearity)*: All 5 benchmark SFT checkpoints descend from the shared OpenPI `pi05_base`, yielding pairwise $\cos(T_{\text{sft}}^{(A)}, T_{\text{sft}}^{(B)}) \in [0.9856, 0.9941]$ in $\mathbb{R}^{563,200}$. When each benchmark's RL update concentrates $88\%$–$97\%$ of its energy along its own $T_{\text{sft}}(t_k)$ (e.g., dominated at $t=1.0$ by $\alpha_0 = -0.491$ on LIBERO PPO, $+0.496$ on ManiSkill FlowSDE, $+0.121$ on RoboTwin PPO), algebraic transitivity directly induces cross-robot collinearity $|\cos(\Delta T^{(A)}, \Delta T^{(B)})| \in [0.79, 0.95]$ with sign $\mathrm{sign}(\alpha_0^{(A)}\alpha_0^{(B)})$ — confirming shared-basis schedule gain recalibration rather than a spurious independent coincidence.
   - *Multiplicative Cascade Instability*: Because the $L=18$ blocks apply gates multiplicatively in cascade ($\prod_{\ell=0}^{17} (I + \mathrm{diag}(g_\ell) J_\ell)$), the effective policy gain is **exponentially sensitive** to uniform scaling $\alpha \Delta T$: at $\alpha = 1.0$, the policy sits on a tuned ridge (`71%–74%`), whereas $\alpha = 1.5$ triggers a **multiplicative cascade instability** (`sde_timemod_r8_extrap15 = 20.0%`, $-23\text{ pp}$ below SFT, $p = 2.94 \times 10^{-4}$), unlike additive/linear `Attn+MLP` (`58.0%` at $1.5\times$, $p = 0.688$).

---

## 4. Actionable Implication: Single-GPU Exact `T-Table Flow-RL` (`0.0156%` Active Parameters)

Theorem 1 immediately transforms a diagnostic mystery into an **exact, single-GPU, zero-backbone-drift online RL algorithm** (`P92B`):
- Freeze 100% of the $3.62\text{B}$ SFT VLA (`requires_grad=False`, `backbone_max_abs_diff == 0.0`, zero optimizer states for the backbone!).
- Parameterize the entire online RL update as a zero-initialized lookup table $\Delta T \in \mathbb{R}^{K \times D_{\text{active}}}$ ($563,200$ active floats = $2.15\text{ MiB}$, AdamW optimizer states $< 7\text{ MiB}$ vs $> 43\text{ GB}$ for full-model PPO/FlowSDE!).
- Because $\Delta T$ is an **exact superset** of all possible `TimeMod` weight updates on grid $\mathcal{T}_K$ (Theorem 1), single-GPU `T-Table Flow-RL` incurs **zero approximation error** relative to optimizing all $118.6\text{M}$ `TimeMod` weights, eliminates multi-node FSDP/ZeRO overhead, supports instant **2.2 MB task/regime hot-swapping**, and naturally guards against catastrophic forgetting of SFT visual-language grounding!
