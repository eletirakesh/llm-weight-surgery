# Moonshot Paradigms Draft: 5–10× Effective Intelligence Breakthroughs on 4 GB VRAM

> **Owner**: `@theorist` | **Target Models**: `Qwen2.5-0.5B-Instruct` (`models/base`) & `Qwen2.5-1.5B-Instruct` (`models/base_1.5b`)
> **Hardware Envelope**: 1× NVIDIA RTX 3050 Laptop GPU (4.0 GiB VRAM, Ampere `sm_86`, native `bfloat16`), Peak VRAM $\le 3.6\text{ GB}$ ($\le 3.35\text{ GiB}$ conservative target), Host RAM $\le 8.0\text{ GB}$
> **Status**: Draft v2 (grounded in `models/base/config.json`, `models/base_1.5b/config.json`, `research_log.md`, `tracks/qwen1_5b/research_log.md`, `diagnostics/baseline_probe.json`, `diagnostics/baseline_dev_traces.json`, `diagnostics/best_dev_traces.json`, `diagnostics/blueprint_0p5b_base.json`, `diagnostics/blueprint_1p5b.json`, and `@scout`'s Phase 1 autopsy `#8` / `diagnostics/phase1_autopsy.md`).

---

## 0. Architectural Anchor & Empirical Diagnosis of the ~1.5–2.5× Static Plateau

### 0.1 Exact Model Dimensions & VRAM Headroom
| Property | `Qwen2.5-0.5B-Instruct` (`models/base`) | `Qwen2.5-1.5B-Instruct` (`models/base_1.5b`) |
| --- | --- | --- |
| Layers $L$ | `24` | `28` |
| Hidden size $H$ | `896` | `1536` |
| MLP intermediate $I$ (`silu` SwiGLU) | `4864` (`5.43× H`) | `8960` (`5.83× H`) |
| Query heads $n_h$ / Head dim $d_h$ | `14` / `64` | `12` / `128` |
| KV heads $n_{kv}$ (GQA factor) | `2` (`7×` GQA, $d_{kv}=128$) | `2` (`6×` GQA, $d_{kv}=256$) |
| Vocab size $V$ (tied embeddings) | `151,936` | `151,936` |
| Exact Parameter Count | `494,032,768` (`136.13M` embed + `24 × 14.91M`) | `1,543,714,304` (`233.37M` embed + `28 × 46.80M`) |
| `bfloat16` Weight Footprint | `0.9202 GiB` (`0.988 GB`) | `2.8754 GiB` (`3.087 GB`) |
| KV Cache / Token (`bf16`) | `12 KiB/tok` (`48 MiB` @ 4k) | `28 KiB/tok` (`112 MiB` @ 4k) |
| Free VRAM inside `3.6 GB` (`3.353 GiB`) | `~2.43 GiB` (`~2.61 GB`) | `~0.48 GiB` (`~0.51 GB`) |

**Critical Systems Constraint for 1.5B**: Full `bf16` weights on `1.5B` already consume `3.087 GB` (`2.875 GiB`), leaving only `~510 MB` (`0.48 GiB`) for KV cache, activations, and state. As proven in `@scout`'s autopsy (`#8`, `diagnostics/phase1_autopsy.md`), duplicating layers on disk (`exp19/20`, pushing weights to `~3.31 GB`) or storing fp32 Adam / a second reference model on GPU violates the `3.6 GB` ceiling. Therefore, any training/adaptation on `1.5B` **must** either (a) hold the frozen base in 4-bit NF4 (`~0.85 GiB`) / CPU-offloaded optimizer during adapter training and merge/evaluate in `bf16`, or (b) run strictly zero-extra-weight-copy tying / forward-only subspace evolution (`<= 350 MB` overhead) on top of resident `bf16` weights.

### 0.2 Why 94 Static Perturbations (0.5B) and 20 (1.5B) Plateaued
Synthesizing `research_log.md`, `tracks/qwen1_5b/research_log.md`, and `@scout`'s autopsy (`#8` / `diagnostics/phase1_autopsy.md`):
1. **Static Trust-Region Ceiling (`val_state = 0/4` everywhere)**: Across `94` runs (`34` transforms) on `0.5B`, max `Val` plateaued at `5/16` (`31.25%`, `2.5×`, `exp73`), and across `20` runs (`10` transforms) on `1.5B`, max `Val` plateaued at `8/16` (`50.0%`, `1.6×`, `exp18`). Crucially, **`val_state = 0/4` in every single promoted checkpoint on both models**. Surviving edits shifted weights by `||ΔW||/||W|| ~ 0.01–0.05` (larger edits spiked PPL `28.01–104.94`), merely reweighting existing readout logits rather than creating new circuits. Moreover, `rosetta_bridge_report.json` shows `1.5B->0.5B` centered Ridge $R^2 = 0.3524$, CCA mean $= 0.5442$, late `cos(M_du) = 0.1727` (`0.061 @ L20`), and `cos(M_ov) = 0.0264`, proving linear OT cannot transfer nonlinear reasoning circuits.
2. **2-Head KV Interference, Rank Collapse & Sink Dumping**: Both `0.5B` and `1.5B` funnel all attention values through `n_kv = 2` heads (`k_proj` effective rank drops to `63.6/128` on `0.5B`; `o_proj` `eff_rank_ratio` drops to `0.317` at L16), while `baseline_probe.json` shows `attn_mean_sink0` dumps **46–61%** of attention mass onto token 0 across layers `9–21` (`L9=0.610`, `L11=0.603`, `L17=0.546`). Append-only KV attention has no in-place erase/overwrite slot, causing catastrophic variable aliasing/swaps.
3. **Premature Attractor Collapse & Fixed Serial Depth**: In `best_dev_traces.json`, models jump to wrong answers in `5–21` tokens (`dev_state_1`: `"#### a=10, b=14\n\nExplanation:..."`; `dev_math_4`: `11–12` tok). Forward probes (`#8`) show `0.5B` `logit_lens_top1_prob` spikes to `0.57 @ L11` and `0.69 @ L23` with `mlp_kurtosis = 289.6 @ L21` (`435.9` in `exp73`) and `113×` `residual_last_norm` surge (`0.58 -> 65.5 @ L23`, `299.15` post-L23); `1.5B` `logit_lens_entropy` collapses monotonically from `8.18 @ L16` to `1.42 @ L26`. Open-loop layer duplication (`exp05/10/11/16`, `exp19/20`) caused distribution drift without contraction or adaptive depth.
4. **Autoregressive Causal Irreversibility & Subword/Length Traps**: Greedy left-to-right decoding cannot propagate backward constraints (`dev_inst_4` 6-word fixed start/end, `dev_inst_6` global `no 'e'`, `dev_logic_3/4` coupled constraints), BPE merges obscure character structure (`dev_inst_2`), and verbose derivations hit `MAX_NEW_TOKENS_DEV = 128` truncation (`1/24` on `0.5B`, `3/24` on `1.5B`).

### 0.3 Orthogonality Matrix Across the 4 Moonshots
Each paradigm attacks a **disjoint computational axis** and removes a **distinct theoretical bottleneck**:

| Track | Paradigm Name | Computational Axis | Fundamental Bottleneck Removed | Scaling-Law Slope Shift |
| --- | --- | --- | --- | --- |
| **A** | **DeltaFlow** (Gated Delta-Rule Fast-Weight Associative Memory) | **Sequence / Memory Axis** ($t$) | Append-only, non-erasable 2-KV-head attention & register overwrite interference | Exponential decay $(1-\epsilon)^d \to O(1)$ flat fidelity up to $O(d_f)$ mutable variables |
| **B** | **EqLoop** (Contractive Equilibrium & Adaptive Latent Recurrent Depth) | **Layer / Depth Axis** ($k$) | Fixed shallow serial depth ($L=24/28$) & $\text{TC}^0$ single-pass ceiling | Fixed $D=L \to$ adaptive $D_{\text{eff}}(x)=L_{\text{pre}}+K(x)m+L_{\text{post}}$ ($5\text{–}10\times$ serial depth per param) |
| **C** | **VeriSynth-NS** (Subspace LoRA-GRPO + Spectral Nullspace Consolidation) | **Optimization / Policy Axis** ($\theta$) | Missing outcome-verified algorithmic circuits & SFT imitation traps | MLE imitation $\to$ outcome-verified CoT search + fluency-nullspace circuit grafting |
| **D** | **ThermoDiff** (Thermodynamic Masked-Diffusion & Energy-Guided Bidirectional Refinement) | **Generation / Topology Axis** ($Y$) | 1D causal left-to-right irreversibility & inability to satisfy global coupled constraints | One-shot causal commitment $\to$ parallel 2D Boltzmann-Gibbs relaxation across full solution canvas |

---

## 1. Moonshot A — `DeltaFlow`: Gated Delta-Rule Fast-Weight Associative Memory ($W \to W + \Delta W_{\text{fast}}(x_{\le t})$)

### (i) Exact Bottleneck Removed
**Passive, append-only working memory bottleneck over `n_kv = 2` GQA streams.**
In standard causal attention, variable states (`a=4, b=7`, cup permutations `1=Red, 2=Blue, 3=Green`, robot coordinates `(0,0) North`) are never overwritten in memory; every mutation appends new tokens to the KV cache while stale bindings remain readable. Across $n_{kv}=2$ value streams (heavily polluted by `40–61%` token-0 attention sink mass in L9–L21), softmax dot-product interference causes variable swaps and value bleed (`dev_state_1`: got `a=7, b=14` for `a=14, b=7`; `dev_state_5`: got `1=Green, 2=Red, 3=Blue`).

### (ii) First-Principles 5–10× Scaling-Law Argument
In an append-only KV cache with finite head capacity, binding $V$ variables over $d$ mutations incurs cumulative retrieval collision error $\epsilon(t)$ per step, giving multi-step state fidelity $\text{Acc}(d) \propto (1 - \epsilon)^d$ (exponential collapse past $d \approx 2\text{–}4$).
By augmenting selected layers with an **online writable fast-weight matrix** $M_t \in \mathbb{R}^{d_f \times d_f}$ updated via the **Householder-Gated Delta Rule** (equivalent to 1 step of online test-time gradient descent on associative key-value MSE $\frac{1}{2}\|M \hat{k}_t - v_t\|_2^2$), writing $(k_t, v_t)$ **explicitly projects out** the stale association along $\hat{k}_t \hat{k}_t^\top$ before writing $v_t$. Up to $O(d_f)$ quasi-orthogonal keys ($d_f=64$ or $128$), retrieval interference stays $O(1)$ regardless of sequence length $T$ or mutation depth $d$. This turns the depth-accuracy curve on `deep_state` and `algo_trace` from exponential decay into flat $O(1)$ register tracking through $d=16\text{–}20$, delivering a $5\text{–}10\times$ effective intelligence jump on stateful execution without increasing parameter scale.

### (iii) Core Mathematical Mechanism & Equations
Graft a parallel **Gated Delta-Rule Fast-Weight Module** alongside mid-to-late Transformer blocks $l \in \mathcal{L}_{\text{mem}}$ (e.g., 12 layers: L10–L21 on 0.5B; L12–L25 on 1.5B), partitioned into $G = 2$ associative memory heads of dimension $d_f = 64$ (matching $n_{kv}=2$).

For pre-normalized hidden state $\tilde{h}_t = \text{RMSNorm}(h_t) \in \mathbb{R}^H$, compute fast queries, unit-normalized keys, and values per head $g \in \{1, \dots, G\}$:
$$q_t^{(g)} = \text{SiLU}(W_{q,g}^{\text{fast}} \tilde{h}_t) \in \mathbb{R}^{d_f}, \qquad \hat{k}_t^{(g)} = \frac{\text{SiLU}(W_{k,g}^{\text{fast}} \tilde{h}_t)}{\|\text{SiLU}(W_{k,g}^{\text{fast}} \tilde{h}_t)\|_2 + \varepsilon} \in \mathbb{R}^{d_f}, \qquad v_t^{(g)} = W_{v,g}^{\text{fast}} \tilde{h}_t \in \mathbb{R}^{d_f}$$
Compute scalar retention decay $\lambda_t^{(g)} \in (0, 1)$ and delta-write step $\beta_t^{(g)} \in (0, 2)$:
$$\lambda_t^{(g)} = \sigma\!\left((w_{\lambda,g})^\top \tilde{h}_t + b_\lambda\right), \qquad \beta_t^{(g)} = 2\,\sigma\!\left((w_{\beta,g})^\top \tilde{h}_t + b_\beta\right)$$
Update the dynamic fast-weight matrix $M_t^{(l,g)} \in \mathbb{R}^{d_f \times d_f}$ ($M_0 = 0$) online at every token $t$:
$$M_t^{(l,g)} = \lambda_t^{(l,g)} M_{t-1}^{(l,g)} \left(I_{d_f} - \beta_t^{(l,g)} \hat{k}_t^{(g)} (\hat{k}_t^{(g)})^\top\right) + \beta_t^{(l,g)} v_t^{(g)} (\hat{k}_t^{(g)})^\top$$
Read out the associative state and inject via a zero-initialized residual projection:
$$y_t^{(l,g)} = \text{RMSNorm}_{\text{fast}}\!\left(M_t^{(l,g)} q_t^{(g)}\right), \qquad h_t^{\text{out}} = h_t + \text{Attn}_l(h_t) + \gamma_l \odot \left(W_{\text{out},l}^{\text{fast}} \left[y_t^{(l,1)} \mathbin{\Vert} \dots \mathbin{\Vert} y_t^{(l,G)}\right]\right)$$

- **`bfloat16` Spectral Stability Proof**: Since $\|\hat{k}_t\|_2 = 1$, the symmetric Householder-like erasure matrix $E_t = I - \beta_t \hat{k}_t \hat{k}_t^\top$ has $d_f - 1$ eigenvalues equal to $1$ and one eigenvalue equal to $1 - \beta_t \in (-1, 1)$ whenever $\beta_t \in (0, 2)$. Hence $\|E_t\|_2 = \max(1, |1-\beta_t|) \le 1$, and $\|\lambda_t E_t\|_2 \le \lambda_t < 1$. By triangle inequality, $\|M_t\|_F \le \lambda_t \|M_{t-1}\|_F + \beta_t \|v_t\|_2$, guaranteeing unconditional boundedness in `bfloat16` over arbitrary sequence lengths $T$ (with $M_t$ optionally stored in `fp32` at $<0.4\text{ MB}$ total!).
- **Zero-Init / $\le 5\%$ PPL Guarantee**: Initialize $W_{\text{out},l}^{\text{fast}} = 0$ and $\gamma_l = 0$. At step 0, $h_t^{\text{out}} \equiv h_t + \text{Attn}_l(h_t)$ identically ($\Delta\text{PPL} = 0.00\%$). Train only the fast-weight adapters (`q,k,v,out,gates`, $\sim 5.5\text{M}$ params on 0.5B; $\sim 9.4\text{M}$ on 1.5B) using **chunkwise parallel WY-formulation** (chunk size $C=64$) on procedural multi-step state-tracking traces mixed with `CALIBRATION_PARAGRAPHS`-style fluency KL regularization ($\mathcal{L}_{\text{KL}} \le 0.05$).

### (iv) Why It Fits $\le 3.6\text{ GB}$ VRAM (0.5B & 1.5B)
- **Fast-Weight State $M_t$**: `12 layers × 2 heads × 64 × 64 × 2 B (bf16)` = **`0.188 MB`** (or `0.375 MB` in `fp32`). Negligible!
- **Adapter Parameter Count**: Per layer for $G=2, d_f=64 \implies d_{\text{fast}} = 128$: $4 \times (H \times 128) \approx 0.459\text{M}$ (0.5B) or $0.786\text{M}$ (1.5B). Across 12 layers: **`5.51M` params (`10.5 MB` bf16) on 0.5B**; **`9.44M` params (`18.0 MB` bf16) on 1.5B**.
- **Peak Training VRAM**:
  - **0.5B**: `bf16` frozen base (`0.920 GiB`) + fast-weight adapters & fp32 AdamW states (`0.082 GiB`) + chunked ($C=64$) activation-checkpointed forward/backward (`~0.38 GiB`) = **`1.38 GiB` (`1.48 GB`)** $\ll 3.6\text{ GB}$.
  - **1.5B**: Frozen base in 4-bit NF4 (`~0.85 GiB`) during adapter training + `bf16` adapters & fp32 AdamW (`0.14 GiB`) + checkpointed chunk activations (`~0.50 GiB`) = **`1.49 GiB` (`1.60 GB`)**. During `bf16` inference/evaluation: `bf16` base (`2.875 GiB`) + fast adapters (`0.018 GiB`) + $M_t$ (`0.0004 GiB`) + KV/acts (`0.09 GiB`) = **`2.98 GiB` (`3.20 GB`) < `3.6 GB`**.
- **Host RAM**: $\le 3.8\text{ GB}$ peak (single shard streaming / NF4 load).

### (v) Falsification Hypothesis
Train `DeltaFlow` adapters on synthetic variable-tracking trajectories (`d in [3, 10]`, strictly disjoint from `val`/`ood` seeds) for $\le 20\text{ min}$. Moonshot A is **falsified** if:
1. Held-out `deep_state` / `algo_trace` accuracy at depths $d \in [8, 16]$ improves by $< 3\times$ over base (or calibration PPL degrades $> 5\%$), **OR**
2. An ablation setting the erasure term $(I - \beta_t \hat{k}_t \hat{k}_t^\top) \to I$ (pure additive Hebbian memory) achieves statistically identical accuracy at $d \ge 8$, disproving that active delta-rule overwrite drives the gain.

---

## 2. Moonshot B — `EqLoop`: Contractive Equilibrium & Adaptive Latent Recurrent Thinking ($D_{\text{eff}} = K(x) \cdot L$)

### (i) Exact Bottleneck Removed
**Fixed, shallow serial circuit depth ($L = 24$ or $28$ layers) and $\text{TC}^0$ single-pass expressivity ceiling.**
A standard Transformer executes exactly $L$ sequential nonlinear transformations per generated token. In `best_dev_traces.json`, the model repeatedly guesses answers immediately (`#### a=10, b=14`, `#### 72`, `#### 3`) before multi-step constraints can propagate through enough sequential layers. Earlier zero-SGD layer duplication attempts (`exp05`, `exp16`, `exp19`) merely expanded `24->28` or `28->30` layers open-loop with heuristic attenuation (`0.25x`), lacking input injection, fixed-point contraction, or learned recurrent updates.

### (ii) First-Principles 5–10× Scaling-Law Argument
Bounded-depth fixed-precision Transformers belong to $\text{TC}^0$ and hit a hard theoretical wall on inherently serial tasks (iterated state transitions, constraint propagation, multi-hop deductive chains of depth $d > c \cdot L$).
By folding a middle Transformer sub-block $\mathcal{F}_{\text{core}}$ of $m$ layers ($m=6$ for 0.5B, $m=8$ for 1.5B) into an **input-injected contractive fixed-point dynamical system** iterated $K(x) \in [1, 16]$ times per token, effective serial depth becomes:
$$D_{\text{eff}}(x) = L_{\text{pre}} + K(x) \cdot m + L_{\text{post}}$$
At $K=16$, `0.5B` reaches **$D_{\text{eff}} = 114$ layers** (`4.75×` depth) and `1.5B` reaches **$D_{\text{eff}} = 148$ layers** (`5.29×` depth) **with zero parameter duplication**. Because serial logic/constraint propagation errors decay geometrically as $\gamma^K$ with contraction rate $\gamma < 1$ toward the fixed point $z^\star = \mathcal{T}(z^\star; h_{\text{in}})$, test-time latent iterations $K$ substitute directly for physical parameter depth — breaking the depth-2 reasoning wall into a depth-10–20 horizon.

### (iii) Core Mathematical Mechanism & Equations
Partition the model into Prelude $\mathcal{P}$ (layers $0 \dots a-1$), Recurrent Core $\mathcal{F}_{\text{core}}$ (layers $a \dots b-1$, $m = b-a$), and Coda $\mathcal{C}$ (layers $b \dots L-1$). E.g., `0.5B`: $a=9, b=15$ ($m=6$); `1.5B`: $a=10, b=18$ ($m=8$).

Given prelude output $h_{\text{in}} = \mathcal{P}(x) \in \mathbb{R}^{T \times H}$, initialize $z^{(0)} = h_{\text{in}}$ and iterate $k = 0, \dots, K-1$:
1. **Spectral-Bounded Input Injection** (prevents representation washout across $K$ loops):
   $$u^{(k)} = \text{RMSNorm}\!\left(z^{(k)} + \eta_{\text{inj}} \tanh\!\left(W_{\text{inj}} h_{\text{in}}\right)\right), \qquad W_{\text{inj}} = B_{\text{inj}} A_{\text{inj}} \in \mathbb{R}^{H \times H}\; (\text{rank } r=32)$$
2. **Weight-Tied Core Pass with Last-Pass KV Caching**:
   $$\tilde{z}^{(k+1)} = \mathcal{F}_{\text{core}}\!\left(u^{(k)};\, \text{KV}_{\text{core}}^{(\le t-1)} \oplus \text{KV}_t^{(k)}\right)$$
   During decoding at token $t$, loops $k < K-1$ attend to the frozen past KV cache $\text{KV}_{\text{core}}^{(\le t-1)}$ and only evaluate temporary $(k_t^{(k)}, v_t^{(k)})$; **only the converged final step $k=K-1$ commits $(k_t^{(K)}, v_t^{(K)})$ into the persistent KV cache**. Thus KV memory is invariant to $K$.
3. **Contractive Damped Fixed-Point Update**:
   $$\alpha_k = \sigma\!\left(w_\alpha^\top \text{RMSNorm}(z^{(k)}) + b_\alpha\right) \in (0, 1)$$
   $$z^{(k+1)} = (1 - \alpha_k) z^{(k)} + \alpha_k \left(z^{(k)} + \mathcal{R}_\phi\!\left(\tilde{z}^{(k+1)} - z^{(k)}\right)\right)$$
   where $\mathcal{R}_\phi(\delta) = s \cdot \delta + B_{\mathcal{R}} A_{\mathcal{R}} \delta$ is constrained via per-step spectral-norm clamping $\|J_{\mathcal{T}}\|_2 < \gamma_{\max} \approx 0.92$ (enforced on $s, B_{\mathcal{R}}, A_{\mathcal{R}}$) to ensure **Banach contraction** and prevent `bf16` divergence.
4. **Adaptive Halting Criterion**: Stop early when relative residual $r_k = \frac{\|\tilde{z}^{(k+1)} - z^{(k)}\|_2}{\|z^{(k)}\|_2 + \varepsilon} < \epsilon_{\text{halt}}$ (or $k = K_{\max}$).
5. **$O(1)$-Memory 1-Step Phantom Gradient (Jacobian-Free Backprop)**:
   During calibration/training, run $K-1$ iterations inside `torch.no_grad()` (stochastic $K \sim \text{Uniform}[2, 12]$) to reach $z^{(K-1)}$, then differentiate **only through the final 1–2 recurrent steps** $z^{(K)} = \mathcal{T}_\theta(z^{(K-1)}; h_{\text{in}})$ (updating $W_{\text{inj}}, \mathcal{R}_\phi, w_\alpha$, and rank-16 LoRA on $\mathcal{F}_{\text{core}}$).

- **Zero-Init / $\le 5\%$ PPL Guarantee**: Initialize $\eta_{\text{inj}} = 0$, $\mathcal{R}_\phi = I$, $b_\alpha = +4.0$ ($\alpha_0 \approx 0.98$), and core LoRA $B=0$. With $K=1$ halting threshold tuned so calibration prose exits at $K=1$, the transformation reduces to the exact unlooped base forward pass ($\Delta\text{PPL} \le 1\%$).

### (iv) Why It Fits $\le 3.6\text{ GB}$ VRAM (0.5B & 1.5B)
- **Weight-Tying = `0 MB` Base Weight Duplication**: Reuses existing mid-layers in place.
- **KV Cache Overhead = `0 MB` Extra**: Last-pass KV caching uses the exact same KV buffer size as $K=1$.
- **Trainable Parameters**: Input-injection ($r=32$), residual stabilizer ($r=32$), ponder gate, and core LoRA ($r=16$ on $m$ layers) total **`~2.4M` params (`4.6 MB`) on 0.5B** and **`~5.1M` params (`9.7 MB`) on 1.5B**.
- **Peak Training VRAM (1-Step Phantom Gradient)**: Only 1 core pass sits in the autograd graph!
  - **0.5B**: `bf16` base (`0.920 GiB`) + adapters & AdamW (`0.04 GiB`) + 1-pass checkpointed core acts (`~0.32 GiB`) = **`1.28 GiB` (`1.37 GB`)**.
  - **1.5B**: NF4 frozen base (`~0.85 GiB`) + `bf16` adapters & AdamW (`0.08 GiB`) + 1-pass checkpointed core acts (`~0.48 GiB`) = **`1.41 GiB` (`1.51 GB`)**. Inference in `bf16`: `2.875 GiB` base + `0.01 GiB` adapters + `0.09 GiB` KV/acts = **`2.98 GiB` (`3.20 GB`) < `3.6 GB`**.

### (v) Falsification Hypothesis
Evaluate `EqLoop` across $K_{\max} \in \{1, 2, 4, 8, 12, 16\}$ on depth-stratified `symbolic_logic` and `deep_state` (especially constrained-CoT / immediate-answer regimes). Moonshot B is **falsified** if:
1. Increasing $K_{\max}$ from $1 \to 12$ fails to raise Max Reliably Solved Depth Horizon by $\ge +4$ steps (or fails to lift accuracy at $d \ge 8$ by $\ge 2.5\times$), **OR**
2. Latent residuals $r_k = \|\tilde{z}^{(k+1)} - z^{(k)}\|_2 / \|z^{(k)}\|_2$ fail to contract monotonically with $k$ (diverging or oscillating), proving fixed-point equilibrium is not achieved in `bfloat16`.

---

## 3. Moonshot C — `VeriSynth-NS`: Subspace Verifier RLVR (LoRA-GRPO) + Spectral Fluency-Nullspace Consolidation

### (i) Exact Bottleneck Removed
**Absence of outcome-verified algorithmic search/execution circuits & MLE/SFT reflexive traps.**
Zero-SGD perturbations cannot synthesize *new* discrete algorithms (systematic constraint elimination, scratchpad state simulation, self-checking before emitting `####`, negative-constraint suppression like `no 'e'`). Pretraining/SFT optimizes next-token MLE on human prose, trapping small models in System-1 shortcutting (`dev_inst_1` markdown fences, `dev_math_2/5` single-line hallucinated numbers). Meanwhile, naive RLVR (PPO/GRPO) requires actor + critic + reference + AdamW states ($\approx 18\text{–}24\text{ GB}$ on 1.5B), completely exceeding 4 GB VRAM.

### (ii) First-Principles 5–10× Scaling-Law Argument
RLVR breaks the fixed-parameter MLE scaling law by shifting optimization from **token imitation** to **outcome-verified search policy discovery** (the DeepSeek-R1 test-time compute scaling law: accuracy scales with RLVR search iterations and structured CoT depth rather than parameter count alone).
However, unconstrained RL on 0.5B–1.5B models catastrophically destroys language priors (PPL explosion). By pairing **memory-free-reference LoRA-GRPO** with **Spectral Fluency-Nullspace Consolidation** (projecting the learned RLVR circuit delta orthogonal to the top-$k$ calibration covariance subspace), newly discovered algorithmic circuits are permanently consolidated into the weights while keeping calibration PPL strictly within $\le +5\%$.

### (iii) Core Mathematical Mechanism & Equations
1. **Procedural Verifiable Worlds & Anti-Shortcut Reward**:
   Sample fresh tasks $x$ from programmatic generators (`deep_state`, `symbolic_logic`, `algo_trace`, `strict_instruction` — strictly using dev/training seed partitions) with exact deterministic reward:
   $$R(x, y) = R_{\text{correct}}(x, y) + 0.15\, R_{\text{format}}(x, y) - 0.25\,\mathbb{I}[\text{premature }\texttt{####}\text{ before reasoning}]$$
2. **Critic-Free, Zero-Extra-Model-Ref LoRA-GRPO**:
   Attach rank-$r=16$ LoRA adapters $\Delta W_l = \frac{\alpha}{r} B_l A_l$ to mid-to-late attention (`q,k,v,o`) and MLP (`gate,up,down`) layers. For each prompt $x$, generate $G = 8$ rollouts $\{y^{(i)}\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$ sequentially (`batch=1` to cap KV/logit RAM) and compute group-normalized advantage (eliminating the critic network):
   $$\hat{A}_i = \frac{R(x, y^{(i)}) - \mu_R}{\sigma_R + \varepsilon}$$
   Crucially, obtain $\log \pi_{\text{ref}}(y_t^{(i)} \mid x, y_{<t}^{(i)})$ **with zero extra model VRAM** by calling `disable_adapter()` on the exact same frozen base weights! Update $\theta = \{A_l, B_l\}$ via gradient accumulation over $i=1 \dots G$ using **sequence-chunked log-softmax** ($T_c = 64$ tokens per chunk so full $[T, 151936]$ logits never reside in VRAM):
   $$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^G \frac{1}{|y^{(i)}|} \sum_{t=1}^{|y^{(i)}|} \min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta_{\text{KL}}\,\hat{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$
   where $\hat{D}_{\text{KL}}$ uses Schulman's unbiased non-negative estimator $\frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1$.
3. **Spectral Fluency-Nullspace Consolidation**:
   Compute empirical input-activation covariance $C_l = \mathbb{E}_{x \sim \mathcal{D}_{\text{cal}}}[h_l(x) h_l(x)^\top] \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$ over calibration prose, and extract top-$k$ eigenvectors $U_{l,k}$ capturing $\ge 90\%$ of calibration energy ($k \approx 64$). Before merging $\Delta W_l = \frac{\alpha}{r} B_l A_l$ into static weights $W_l^{(0)}$, project onto the right nullspace $P_\perp^{(l)} = I - U_{l,k} U_{l,k}^\top$:
   $$\Delta W_l^{\text{cons}} = \Delta W_l P_\perp^{(l)}, \qquad W_l^{\text{merged}} = W_l^{(0)} + \Delta W_l^{\text{cons}}$$
   By construction, expected perturbation on calibration prose is bounded by the tail spectrum $\sigma_{k+1}(C_l)\|\Delta W_l\|_F^2$, preserving fluency ($\Delta\text{PPL} \le 5\%$) while locking in out-of-distribution reasoning circuits! (Enables iterative discover $\to$ consolidate $\to$ re-LoRA curriculum cycles.)

- **`bfloat16` Stability**: Clipped importance ratios $\rho_{i,t} \in [0.8, 1.2]$ + gradient norm clipping (`<= 1.0`) + `fp32` AdamW master weights for the tiny LoRA tensors (`< 10M` params) prevent `bf16` gradient underflow.

### (iv) Why It Fits $\le 3.6\text{ GB}$ VRAM (0.5B & 1.5B)
- **Zero Critic + Zero Second Reference Model**: Saves $2\times$ full model weights (`~2 GB` on 0.5B, `~6 GB` on 1.5B).
- **Chunked Log-Softmax ($T_c = 64$, $V = 151936$)**: Caps logit + log-prob backward buffer at $64 \times 151936 \times 2\text{ B} \approx 19.4\text{ MB}$ instead of `>155 MB` per sequence!
- **Peak Training VRAM**:
  - **0.5B**: `bf16` base (`0.920 GiB`) + rank-16 LoRA (`4.4M` params = `8.4 MB`) + fp32 AdamW (`50 MB`) + `batch=1` checkpointed rollout (`~0.35 GiB`) = **`1.33 GiB` (`1.43 GB`)**.
  - **1.5B (Primary NF4/CPU-Offload Path)**: Frozen base in 4-bit NF4 (`~0.85 GiB`) + rank-16 LoRA (`9.2M` params = `17.6 MB`) + fp32 AdamW (`105 MB`) + `batch=1` checkpointed rollout with chunked logit loss (`~0.42 GiB`) = **`1.39 GiB` (`1.49 GB`)**. (After CPU shard-streamed nullspace consolidation into `bf16`, inference takes **`2.95 GiB` (`3.17 GB`) < `3.6 GB`**.)
  - **1.5B (Zero-Backward Fallback: Forward-Only Subspace GRPO-ES / MeZO)**: Perturb rank-`r` LoRA weights directly in pure `bf16` via antithetic Rademacher seeds $\theta \pm \mu z_i$ (`0` backward graph, `0` Adam states in VRAM) using group advantages $\hat{A}_i$: peak VRAM = inference **`~2.98 GiB` (`3.20 GB`) < `3.6 GB`**.

### (v) Falsification Hypothesis
Run 300 LoRA-GRPO steps ($\le 20\text{ min}$ on 0.5B) on procedural training seeds (`deep_state` + `algo_trace`, depths $d \in [3, 8]$), consolidate via $P_\perp$, and evaluate on held-out `val` and unseen-symbol `ood` depths $d \in [8, 16]$. Moonshot C is **falsified** if:
1. Consolidated `val`/`ood` accuracy fails to achieve $\ge 3\times$ gain over base (indicating prompt-template overfitting rather than algorithmic circuit acquisition), **OR**
2. Nullspace projection $P_\perp$ erases $>50\%$ of the pre-consolidation RLVR accuracy gain while unconstrained merge exceeds $+5\%$ PPL (showing reasoning circuits and calibration fluency cannot be subspace-separated).

---

## 4. Moonshot D (Wildcard) — `ThermoDiff`: Thermodynamic Masked-Diffusion & Energy-Guided Bidirectional Trajectory Refinement

### (i) Exact Bottleneck Removed
**1D Left-to-Right Causal Irreversibility & Absence of Global Constraint Coupling.**
Standard autoregressive decoding $p(y_{1:T} \mid x) = \prod_{t=1}^T p(y_t \mid x, y_{<t})$ enforces a strict causal light-cone: token $y_t$ is emitted **blind** to downstream boundary conditions and global invariants at $y_{>t}$, and once sampled, it **cannot be revised**. This directly causes catastrophic failures on coupled constraint tasks:
- `dev_inst_4` (exact 6 words with $w_1=\text{Green}$ and $w_6=\text{quietly.}$): greedy emission generates `"The green car..."` and runs to 8 words.
- `dev_inst_6` (2 lines, no `'e'` anywhere): causal priors emit `"Hello"` / `"test"` and cannot backtrack.
- `dev_logic_3/4` & `dev_math_4`: simultaneous multi-variable constraints require bidirectional mutual propagation, not irreversible 1-pass left-to-right commitment.

### (ii) First-Principles 5–10× Scaling-Law Argument
Solving an $N$-variable coupled constraint satisfaction problem (CSP) or inverse-conditioned planning problem in one left-to-right pass requires amortizing an exponentially hard global search ($O(|\mathcal{V}|^d)$) into the very first token distribution.
By lifting generation from a **1D causal Markov chain** into a **2D Thermodynamic Discrete Masked-Diffusion / Boltzmann-Gibbs Relaxation System** over a full response canvas $Y^{(s)} \in (\mathcal{V} \cup \{\texttt{[MASK]}\})^T$, every position $t \in [1, T]$ receives **bidirectional context from both $Y_{<t}^{(s)}$ and $Y_{>t}^{(s)}$**. Across $S$ annealed denoising sweeps, the trajectory behaves like a coupled **Potts spin-glass relaxing down a free-energy landscape**: downstream boundary conditions and constraint checks propagate backward in parallel to flip inconsistent upstream steps. This converts exponential one-shot greedy failure on coupled CSPs, `arc_rule_induction`, and constrained synthesis into polynomial-time iterative relaxation ($5\text{–}10\times$ gain on global-constraint reasoning at fixed parameter count).

### (iii) Core Mathematical Mechanism & Equations
1. **Causal-to-Bidirectional Attention Annealing & Absorbing Masked-Diffusion Lift**:
   Preserve the pretrained Qwen2.5 backbone and attach a lightweight rank-16 **Bidirectional Denoising LoRA** (`q,k,v,o,gate,up,down`), introducing an annealed attention mask bias on the response span $Y_{1:T}$ (prompt $x$ remains causal; response tokens attend to all response tokens with mask bias $M_{ij}(\alpha_{\text{bi}}) = (1 - \alpha_{\text{bi}}) \cdot (-\infty)\,\mathbb{I}[j > i]$ ramped from $\alpha_{\text{bi}} = 0 \to 1$, preserving RoPE geometry as in DiffuLLaMA/Dream).
   Train with the **Rao-Blackwellized Continuous-Time Absorbing Masked Diffusion Loss (MDLM)**: sample masking level $t \sim \mathcal{U}(0, 1)$, mask each response token independently with probability $t$ to obtain $Y_t$, and minimize:
   $$\mathcal{L}_{\text{MDLM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0,1),\, Y_0,\, Y_t}\!\left[\frac{1}{t}\sum_{i : Y_{t,i} = \texttt{[MASK]}} -\log p_\theta\!\left(y_{0,i} \mid x, Y_t\right)\right]$$
2. **Thermodynamic Free-Energy Remasking & Boltzmann Annealing Inference**:
   Initialize canvas $Y^{(0)} = [\texttt{[MASK]}]^T$ (or an initial fast causal draft $Y^{\text{draft}}$ for warm-start refinement). Define the local token energy at position $i$ under bidirectional field $Y^{(s)}$:
   $$E_i\!\left(Y^{(s)}; x\right) = -\log p_\theta\!\left(Y_i^{(s)} \mid x, Y^{(s)}_{\setminus i}\right) + \lambda_{\text{inv}}\,\psi_{\text{viol}}(i; x, Y^{(s)})$$
   where $\psi_{\text{viol}}$ optionally penalizes local invariant mismatches (or forward-vs-bidirectional logit KL divergence). Over sweeps $s = 1, \dots, S$ ($S \in [8, 16]$):
   - **Parallel Marginal Evaluation**: Compute $p_\theta(\cdot \mid x, Y^{(s)})$ across all $T$ positions in **1 single bidirectional forward pass**.
   - **Energy-Guided Boltzmann Remasking**: Remask the fraction $\rho_s = \cos^2\!\left(\frac{\pi s}{2S}\right)$ of positions with **highest local energy $E_i$** (lowest mutual consistency with the rest of the canvas), while resampling masked positions at annealed inverse temperature $\beta_s = \beta_0 + (\beta_{\max} - \beta_0)\frac{s}{S}$:
     $$p_{\beta_s}(v \mid x, Y_{\text{remasked}}^{(s)}) \propto p_\theta(v \mid x, Y_{\text{remasked}}^{(s)})^{\beta_s}$$
   - **Self-Consistency Convergence**: Terminate when $Y^{(s)} = Y^{(s-1)}$ or $s = S$.

- **Why Completely Orthogonal to A, B, and C**:
  - Unlike **A** (token-by-token fast-weight matrix $M_t$), D keeps weights static during inference and passes bidirectional information across the *entire solution canvas* $Y_{1:T}$.
  - Unlike **B** (looping hidden activations at a single token position), D iterates in *parallel global sequence/token-manifold space*, allowing token $T$ to directly rewrite token $3$.
  - Unlike **C** (outcome RLVR policy gradient on causal rollouts), D alters the *probabilistic factorization* from 1D causal autoregressive to 2D bidirectional Boltzmann-Gibbs denoising.
- **Zero-Init / $\le 5\%$ PPL Guarantee**: Standard causal mode runs with the Bidirectional Denoising LoRA disabled ($\Delta\text{PPL} \equiv 0.00\%$); even under bidirectional prefix-LM evaluation, progressive $\alpha_{\text{bi}}: 0 \to 1$ annealing + 10% causal replay maintains $\Delta\text{PPL} \le 3\%$.

### (iv) Why It Fits $\le 3.6\text{ GB}$ VRAM (0.5B & 1.5B)
- **No RL Rollouts, No Critic, No Ref Model, No KV-Cache Explosion**: Canvas length is fixed $T \le 192\text{–}256$, and bidirectional sweeps do not grow a multi-turn KV cache.
- **Training VRAM**:
  - **0.5B**: `bf16` base (`0.920 GiB`) + rank-16 LoRA (`4.4M` params = `8.4 MB`) + AdamW (`50 MB`) + checkpointed $T=256$ masked-CE forward/backward (`~0.24 GiB`) = **`1.22 GiB` (`1.31 GB`)**.
  - **1.5B**: NF4 frozen base (`~0.85 GiB`) + rank-16 LoRA (`9.2M` params = `17.6 MB`) + AdamW (`105 MB`) + checkpointed $T=256$ acts (`~0.35 GiB`) = **`1.32 GiB` (`1.42 GB`)**.
- **Inference VRAM (`bf16`)**:
  - **0.5B**: `0.920 GiB` + `0.01 GiB` + `0.12 GiB` = **`1.05 GiB` (`1.13 GB`)**.
  - **1.5B**: `2.875 GiB` base + `0.018 GiB` LoRA + `0.18 GiB` parallel canvas activations (chunked output projection) = **`3.07 GiB` (`3.30 GB`) < `3.6 GB`**.

### (v) Falsification Hypothesis
Compare 1-sweep causal/greedy decoding ($S=1$) against $S \in \{4, 8, 12, 16\}$ bidirectional Boltzmann-Gibbs denoising sweeps on coupled-constraint tasks (`symbolic_logic`, `arc_rule_induction`, and global-constraint `instruction` problems). Moonshot D is **falsified** if:
1. Multi-sweep bidirectional refinement ($S=12$) fails to achieve $\ge 3\times$ accuracy over $S=1$ on coupled-constraint benchmarks, **OR**
2. Masking future context $Y_{>t}$ during inference yields identical accuracy to exposing $Y_{>t}$, proving the model fails to exploit bidirectional future-to-past constraint propagation.
