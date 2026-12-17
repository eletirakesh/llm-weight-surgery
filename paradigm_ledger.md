# Paradigm Ledger: 5–10× Intelligence Breakthrough Architecture & Systems Specification

> **Owner**: `@architect` (Mathematical Formalizer & Systems Architect)  
> **Inputs Synthesized**: `diagnostics/phase1_autopsy.md` (`#8`), `discoveries/moonshot_theories_draft.md` (`#9`), `models/base/config.json`, `models/base_1.5b/config.json`, `models/base/*.safetensors`, `models/base_1.5b/*.safetensors`, and installed `.venv` runtime inspection (`torch 2.14.1+cu126`, `transformers 5.27.1`, `safetensors 0.8.0`; **no `bitsandbytes`, `peft`, or `accelerate`**).  
> **Hardware Envelope (Hard Limits)**: 1× NVIDIA RTX 3050 Laptop GPU (`4096 MiB = 4.000 GiB` VRAM, Ampere `sm_86`, native `bfloat16`; `~3.65–3.72 GiB` free after Windows WDDM), Peak PyTorch VRAM **strictly `<= 3.6 GiB`** (`<= 3.353 GiB` / `3.60 GB` conservative target with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), Host RAM **`<= 8.0 GiB`**, New Disk Artifacts **`<= 25 GB`**, Single-GPU Lock (`diagnostics/.gpu.lock`), Thermal Watchdog (`>= 80 °C` pause until `<= 70 °C`), Burst Duration **`<= 25 min`**.  
> **Fluency Gate**: Calibration PPL regression **`<= +5.0%`** (`ppl <= 1.05 * baseline_ppl`) on `CALIBRATION_PARAGRAPHS`.

---

## 0. Architect's Audit & Redesign of `@theorist`'s Draft (`discoveries/moonshot_theories_draft.md`)

All four Moonshots (`DeltaFlow`, `EqLoop`, `VeriSynth-NS`, `ThermoDiff`) pass the **Anti-Incrementalism Law**: each removes a distinct structural bottleneck (mutable state capacity, fixed serial depth, missing outcome-verified circuits, and 1D causal irreversibility) with zero overlap across axes. However, five critical systems and mathematical bugs in the draft are **rejected and redesigned** below:

1. **Missing-Dependency Redesign (`bitsandbytes` NF4 & `peft` are NOT installed in `.venv`)**:
   - *Draft flaw*: Assumed `4-bit NF4` (`~0.85 GiB` for 1.5B) and `peft`'s `disable_adapter()`. Neither `bitsandbytes`, `peft`, nor `accelerate` is installed in `D:\AIModelTestin_code\.venv`. Moreover, NF4 does **not** quantize tied embeddings/LM-head (`233.37M` params = `445.1 MiB` in `bf16`), so even a 4-bit 1.5B base occupies `1,109.2 MiB` (`1.083 GiB`), not `0.85 GiB`.
   - *Redesign*: (a) Replace `peft` with a **zero-dependency pure-PyTorch `LoRALinear` wrapper** (~25 LOC, boolean `adapter_enabled` toggle for zero-VRAM reference logprobs). (b) For `1.5B` adapter training, formalize **two pure-PyTorch paths**:
     - **Path 1 (Exact `bf16` + CPU-Offloaded AdamW + Per-Layer Gradient Checkpointing + $T_c=32$ Chunked Loss)**: `3,119 MiB` (`3.05 GiB` / `3.27 GB`) peak VRAM — zero quantization error.
     - **Path 2 (Pure-PyTorch `uint8`-Packed `int4` Frozen Base, `group_size=64`)**: `1,109.2 MiB` (`1.083 GiB`) frozen base when long sequences ($T > 512$) or extra activation headroom are required, followed by exact `bf16` merge/eval (`2.8754 GiB` base).
2. **`NaN` Bug in Moonshot D (`ThermoDiff`) Attention Annealing**:
   - *Draft flaw*: $M_{ij}(\alpha_{\text{bi}}) = (1 - \alpha_{\text{bi}}) \cdot (-\infty)\,\mathbb{I}[j > i]$ evaluates to `-\infty` for every $\alpha_{\text{bi}} < 1$ and **`0.0 * (-inf) = NaN`** at $\alpha_{\text{bi}} = 1$ in IEEE-754 `bfloat16`/`float32`.
   - *Redesign*: Replace with smooth finite log-bias $M_{ij}(\alpha_{\text{bi}}) = \log\!\big(\alpha_{\text{bi}} + e^{-\kappa}(1 - \alpha_{\text{bi}})\big)\,\mathbb{I}[j > i]$ ($\kappa = 20.0$), which smoothly interpolates from $-20.0$ (causal) to exact $0.0$ (bidirectional) with zero `NaN`s, plus allocate `[MASK]` to unused embedding row `id = 151665` (`vocab_size = 151,936`, tokenizer active IDs `0..151664`) so `lm_head` shape stays invariant (`0` added embedding parameters).
3. **Invalid Global Banach Contraction Claim in Moonshot B (`EqLoop`)**:
   - *Draft flaw*: Claimed $\|J_{\mathcal{T}}\|_2 < 0.92$ over the full recurrent core $\mathcal{F}_{\text{core}}$ solely by spectral-clamping the lightweight residual head $\mathcal{R}_\phi$. A 6- or 8-layer frozen Qwen2.5 block contains SwiGLU MLPs and pre-RMSNorm layers whose Lipschitz constant is $\gg 1$.
   - *Redesign*: Formalize **Krasnoselskii–Mann damped iteration** $z^{(k+1)} = (1 - \alpha_k) z^{(k)} + \alpha_k \big(z^{(k)} + \mathcal{R}_\phi(\tilde{z}^{(k+1)} - z^{(k)})\big)$ with RMSNorm compact-ball confinement (Brouwer fixed-point existence), spectral-clamped update perturbation $\|\mathcal{R}_\phi\|_2 \le \gamma_{\max} = 0.92$, small zero-init step embeddings $e_k$ (`K_max * H`), and empirical contraction monitoring $r_k < r_{k-1}$.
4. **`bfloat16` Accumulator Stagnation in Moonshot A (`DeltaFlow`)**:
   - *Draft flaw*: Left `fp32` fast-weight state $M_t$ optional. With 7-bit `bf16` mantissa ($\epsilon_{\text{mach}} \approx 2^{-7} \approx 7.8\times 10^{-3}$), retention $\lambda_t \approx 0.99$ stalls small updates across $T \ge 128$ tokens.
   - *Redesign*: Mandate **`fp32` state $M_t$** (`12 layers * 2 heads * 64 * 64 * 4 B = 393,216 B = 0.375 MiB`), casting $M_t q_t$ back to `bf16` after readout.
5. **1.5B GRPO Rollout Throughput vs. 20-Min Fast-Fail Budget in Moonshot C (`VeriSynth-NS`)**:
   - *Draft flaw*: Running $G=8$ sequential rollouts per prompt on `1.5B` takes `~40–60 s/prompt`, allowing only `~20` optimizer steps in 20 minutes.
   - *Redesign*: Mandate **0.5B-first Fast-Fail Proxy** (`<= 18 min` for 250–300 GRPO steps with $G=6, T_{\max}=160$) before promoting the consolidated circuit recipe to `1.5B` (or using `1.5B` pure-`bf16` forward-only `MeZO / GRPO-ES` + CPU-offloaded `LoRA-GRPO`).

---

## 1. Executive Ledger Table

| Track ID | Paradigm Name | Bottleneck Removed | 5–10× Scaling Argument | Peak VRAM (`0.5B`) | Peak VRAM (`1.5B`) | Fast-Fail Proxy Spec (`<= 20 min`) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Track A** | **DeltaFlow** (Gated Householder Delta-Rule Fast-Weight Memory) | Append-only, non-erasable `n_kv=2` attention & variable-overwrite/swap aliasing (`val_state=0/4`) | Replaces exponential $(1-\epsilon)^d$ retrieval collision decay with active Householder key-erasure $(I-\beta_t\hat{k}_t\hat{k}_t^\top)$, giving $O(1)$ register fidelity up to $O(d_f)$ variables across $d=3..20$. | **Train:** `1.38 GiB` (`1.49 GB`)<br>**Eval:** `0.95 GiB` (`1.02 GB`) | **Train (Pure `bf16`+CPU Adam):** `3.05 GiB` (`3.27 GB`)<br>**Train (`int4` base):** `1.58 GiB` (`1.70 GB`)<br>**Eval (`bf16`):** `2.96 GiB` (`3.18 GB`) | `0.5B`, 12 layers (`L10–L21`), $G=2, d_f=64$, chunk $C=32$, train 400 steps on disjoint procedural `deep_state` ($d \in [3,10]$) + `CALIBRATION_PARAGRAPHS` KL (`<= 18 min`). | `KILLED_PHASE2B` (`0/72 val`, direct-answer) |
| **Track B** | **EqLoop** (Input-Injected Krasnoselskii–Mann Latent Recurrent Depth) | Fixed serial layer depth ($L=24/28$) & $\text{TC}^0$ single-pass attractor collapse (`5–21` tok premature guesses) | Multiplies effective serial depth $D_{\text{eff}}(x)=L_{\text{pre}}+K(x)m+L_{\text{post}}$ up to `114` (`0.5B`) / `148` (`1.5B`) layers with `0 B` base weight duplication; error decays geometrically with $K$ iterations. | **Train:** `1.29 GiB` (`1.38 GB`)<br>**Eval:** `0.94 GiB` (`1.01 GB`) | **Train (Pure `bf16`+CPU Adam):** `3.04 GiB` (`3.26 GB`)<br>**Train (`int4` base):** `1.53 GiB` (`1.64 GB`)<br>**Eval (`bf16`):** `2.96 GiB` (`3.17 GB`) | `0.5B`, $m=6$ (`L9–L14`), $K_{\text{train}} \sim \mathcal{U}[2,10]$, 1-step phantom grad, 350 steps on `symbolic_logic` + `deep_state` ($d \in [3,10]$), sweep $K_{\max}\in\{1,2,4,8,12,16\}$ (`<= 18 min`). | `KILLED_PHASE2B` (`2/37 @ K=12`, `2x K=1`) |
| **Track C** | **VeriSynth-NS** (Chunked LoRA-GRPO + Factored Nullspace Consolidation) | Absence of outcome-verified algorithmic search/execution circuits & MLE reflexive shortcutting | Shifts optimization from token MLE imitation to outcome-verified CoT policy search (DeepSeek-R1 test-time curve) while projecting $\Delta A_l P_\perp$ orthogonal to calibration fluency. | **Train:** `1.37 GiB` (`1.47 GB`)<br>**Eval (merged):** `0.92 GiB` (`0.99 GB`) | **Train (Pure `bf16`+CPU Adam):** `3.06 GiB` (`3.28 GB`)<br>**Train (`MeZO/GRPO-ES` `bf16`):** `2.98 GiB` (`3.20 GB`)<br>**Eval (`bf16`):** `2.88 GiB` (`3.09 GB`) | `0.5B`, rank-16 LoRA (`L12–L23`), $G=6$ rollouts, $T_c=32$ chunked log-softmax, 250 GRPO steps on disjoint `deep_state`+`algo_trace` ($d \in [3,8]$) + factored $P_\perp$ merge (`<= 20 min`). | `KILLED_PHASE2B` (`1/72 val`, `pass@6=0`) |
| **Track D** | **ThermoDiff** (Smoothly-Annealed Masked Diffusion + Boltzmann Energy Remasking) | 1D causal left-to-right irreversibility & blindness to downstream/global constraints (`dev_inst_4,6`, CSPs) | Lifts decoding from 1D causal Markov chain to 2D bidirectional Potts/Boltzmann relaxation over full canvas $Y^{(s)}_{1:T}$, propagating future constraints backward in $S=8..16$ parallel sweeps. | **Train:** `1.27 GiB` (`1.36 GB`)<br>**Eval:** `1.04 GiB` (`1.12 GB`) | **Train (Pure `bf16`+CPU Adam):** `3.05 GiB` (`3.27 GB`)<br>**Train (`int4` base):** `1.44 GiB` (`1.55 GB`)<br>**Eval (`bf16`):** `3.01 GiB` (`3.23 GB`) | `0.5B`, rank-16 Bi-LoRA, $T \le 192$, $\alpha_{\text{bi}}:0\to 1$ ($\kappa=20$), MDLM loss, 400 steps on `symbolic_logic`+`arc_rule_induction`+constrained `inst`, compare $S=1$ vs $S=12$ (`<= 18 min`). | `KILLED_PHASE2B` (`PERMANENT KILL`, `+0 pts`) |

---

## 2. Exact Mathematical Formalization, Stability Bounds & `<= 5%` PPL Guarantees

Let $L, H, I, n_q, n_{kv}, d_h, d_{kv}, V$ denote model dimensions from `config.json`:
- **`Qwen2.5-0.5B-Instruct`**: $L=24, H=896, I=4864, n_q=14, n_{kv}=2, d_h=64, d_{kv}=128, V=151936$.
- **`Qwen2.5-1.5B-Instruct`**: $L=28, H=1536, I=8960, n_q=12, n_{kv}=2, d_h=128, d_{kv}=256, V=151936$.

---

### 2.1 Track A — `DeltaFlow` (Gated Householder Delta-Rule Fast-Weight Memory)

**Architecture & Dimensions**: Attach a parallel fast-weight memory branch to $L_{\text{mem}} = 12$ mid-to-late layers ($\mathcal{L}_{\text{mem}} = \{10,\dots,21\}$ on `0.5B`; $\{12,\dots,23\}$ on `1.5B`), with $G = 2$ associative heads of state dimension $d_f = 64$ ($d_{\text{fast}} = G d_f = 128$).

For layer $l \in \mathcal{L}_{\text{mem}}$ and pre-normalized input $\tilde{h}_t = \text{RMSNorm}(h_t) \in \mathbb{R}^H$ at token $t \in \{1,\dots,T\}$:
$$q_t^{(g)} = \text{SiLU}(W_{q,g}^{\text{fast}} \tilde{h}_t) \in \mathbb{R}^{d_f}, \qquad \hat{k}_t^{(g)} = \frac{\text{SiLU}(W_{k,g}^{\text{fast}} \tilde{h}_t)}{\|\text{SiLU}(W_{k,g}^{\text{fast}} \tilde{h}_t)\|_2 + \varepsilon} \in \mathbb{R}^{d_f}, \qquad v_t^{(g)} = W_{v,g}^{\text{fast}} \tilde{h}_t \in \mathbb{R}^{d_f}$$
where $W_{q,g}^{\text{fast}}, W_{k,g}^{\text{fast}}, W_{v,g}^{\text{fast}} \in \mathbb{R}^{d_f \times H}$ and $\varepsilon = 10^{-6}$. Scalar retention $\lambda_t^{(g)} \in (0, 1)$ and Householder step $\beta_t^{(g)} \in (0, 2)$:
$$\lambda_t^{(g)} = \sigma\!\left((w_{\lambda,g})^\top \tilde{h}_t + b_\lambda\right), \qquad \beta_t^{(g)} = 2\,\sigma\!\left((w_{\beta,g})^\top \tilde{h}_t + b_\beta\right), \qquad w_{\lambda,g}, w_{\beta,g} \in \mathbb{R}^H$$
**Online Update Law** (initialized at $M_0^{(l,g)} = 0 \in \mathbb{R}^{d_f \times d_f}$, accumulated in **`fp32`**):
$$M_t^{(l,g)} = \lambda_t^{(l,g)}\, M_{t-1}^{(l,g)}\!\left(I_{d_f} - \beta_t^{(l,g)} \hat{k}_t^{(g)} (\hat{k}_t^{(g)})^\top\right) + \beta_t^{(l,g)} v_t^{(g)} (\hat{k}_t^{(g)})^\top$$
**Chunkwise Parallel Training Formulation (Chunk Size $C = 32$)**: Within chunk $[c, c+C)$, compute cumulative scalar log-decays $\Lambda_{i \to j} = \prod_{s=i+1}^j \lambda_s$ and the $C \times C$ WY triangular inverse $T_c = (I_C + \text{strict\_tril}(\Gamma \odot (\hat{K}_c \hat{K}_c^\top)))^{-1}$ ($\Gamma_{i,j} = \beta_i \Lambda_{j \to i}$) in `fp32` ($C=32 \implies 4\text{ KiB}$ per head), avoiding Python token loops during training.

**Readout & Residual Injection** (cast back to `bf16`):
$$y_t^{(l,g)} = \text{RMSNorm}_{\text{fast}}\!\left(\text{bf16}\!\left(M_t^{(l,g)} \text{fp32}(q_t^{(g)})\right)\right), \qquad h_t^{\text{out}} = h_t + \text{Attn}_l(h_t) + \gamma_l \odot \left(W_{\text{out},l}^{\text{fast}} [y_t^{(l,1)} \mathbin{\Vert} y_t^{(l,2)}]\right)$$
where $W_{\text{out},l}^{\text{fast}} \in \mathbb{R}^{H \times 128}$ and $\gamma_l \in \mathbb{R}^H$.

**Spectral-Radius / Frobenius Contraction Proof (`bfloat16` + `fp32` state)**:
Let $E_t = I_{d_f} - \beta_t \hat{k}_t \hat{k}_t^\top$. Since $\|\hat{k}_t\|_2 = 1$ (up to $\varepsilon=10^{-6}$), $E_t$ is symmetric with $(d_f - 1)$ eigenvalues equal to $1$ and one eigenvalue equal to $(1 - \beta_t)$. For $\beta_t \in (0, 2)$, $|1 - \beta_t| < 1 \implies E_t^2 \preceq I_{d_f}$. Thus:
$$\|M_{t-1} E_t\|_F^2 = \text{tr}(M_{t-1}^\top M_{t-1} E_t^2) \le \|M_{t-1}\|_F^2 \implies \|M_t\|_F \le \lambda_t \|M_{t-1}\|_F + \beta_t \|v_t\|_2$$
With $\lambda_t \le \lambda_{\max} < 1$, $\|M_t\|_F$ is unconditionally bounded for arbitrary sequence length $T$ by $\sup_t \frac{\beta_t \|v_t\|_2}{1 - \lambda_{\max}}$. Maintaining $M_t$ in `fp32` (`0.375 MiB` total) eliminates `bf16` 7-bit mantissa underflow when $\lambda_t > 0.98$.

**Zero-Init / `<= 5%` PPL Guarantee**: Initialize $W_{\text{out},l}^{\text{fast}} = 0$ and $\gamma_l = 0$ ($b_\lambda = +3.0 \implies \lambda_0 \approx 0.95$, $b_\beta = 0.0 \implies \beta_0 = 1.0$). At step $0$, $h_t^{\text{out}} \equiv h_t + \text{Attn}_l(h_t)$ identically ($\Delta\text{PPL} = 0.00\%$). During adapter training, enforce calibration KL regularization $\lambda_{\text{KL}}\, D_{\text{KL}}(\pi_\theta \| \pi_{\text{base}})$ on `CALIBRATION_PARAGRAPHS` and hard-gate PPL $\le 1.05 \times \text{PPL}_{\text{base}}$.

---

### 2.2 Track B — `EqLoop` (Input-Injected Krasnoselskii–Mann Latent Recurrent Depth)

**Architecture & Dimensions**: Partition the $L$ layers into Prelude $\mathcal{P}$ ($0 \dots a-1$), Weight-Tied Core $\mathcal{F}_{\text{core}}$ ($a \dots b-1$, $m = b - a$), and Coda $\mathcal{C}$ ($b \dots L-1$):
- `0.5B`: $a=9, b=15 \implies m=6$ (`L_pre=9, L_post=9`; at $K=16$, $D_{\text{eff}} = 9 + 16\cdot 6 + 9 = 114$ layers, $4.75\times$).
- `1.5B`: $a=10, b=18 \implies m=8$ (`L_pre=10, L_post=10`; at $K=16$, $D_{\text{eff}} = 10 + 16\cdot 8 + 10 = 148$ layers, $5.29\times$).

Given $h_{\text{in}} = \mathcal{P}(x) \in \mathbb{R}^{T \times H}$, set $z^{(0)} = h_{\text{in}}$ and iterate $k = 0, \dots, K-1$ ($K \le K_{\max} = 16$):
1. **Bounded Input Injection & Step Conditioning**:
   $$u^{(k)} = \text{RMSNorm}\!\left(z^{(k)} + \eta_{\text{inj}}\,\tanh\!\left(B_{\text{inj}} A_{\text{inj}} h_{\text{in}}\right) + e_k\right)$$
   where $B_{\text{inj}} \in \mathbb{R}^{H \times r_{\text{inj}}}, A_{\text{inj}} \in \mathbb{R}^{r_{\text{inj}} \times H}$ ($r_{\text{inj}} = 32$), $\eta_{\text{inj}} \in \mathbb{R}$ scalar, and $e_k \in \mathbb{R}^H$ is row $k$ of step table $E \in \mathbb{R}^{K_{\max} \times H}$.
2. **Weight-Tied Core Pass with Last-Pass KV Caching**:
   $$\tilde{z}^{(k+1)} = \mathcal{F}_{\text{core}}^{(\text{LoRA})}\!\left(u^{(k)};\, \text{KV}_{\text{core}}^{(\le t-1)} \oplus \text{KV}_t^{(k)}\right)$$
   where $\mathcal{F}_{\text{core}}^{(\text{LoRA})}$ adds rank-$r=16$ LoRA to `q,k,v,o,gate,up,down` inside the $m$ shared layers. During decoding at token $t$, iterations $k < K-1$ use ephemeral $\text{KV}_t^{(k)}$; **only the final step $k = K-1$ writes $(k_t^{(K)}, v_t^{(K)})$ into the persistent KV cache** (exact $0\text{ B}$ KV growth vs. $K=1$).
3. **Damped Krasnoselskii–Mann Fixed-Point Update**:
   $$\alpha_k = \alpha_{\max}\,\sigma\!\left(w_\alpha^\top \text{RMSNorm}(z^{(k)}) + b_\alpha\right) \in (0, \alpha_{\max}), \qquad \mathcal{R}_\phi(\delta) = s\,\delta + B_{\mathcal{R}} A_{\mathcal{R}}\,\delta$$
   $$z^{(k+1)} = z^{(k)} + \alpha_k\,\mathcal{R}_\phi\!\left(\tilde{z}^{(k+1)} - z^{(k)}\right)$$
   with spectral constraint $\|\mathcal{R}_\phi\|_2 \le \gamma_{\max} = 0.92$ enforced via power-iteration / spectral clamping on $(s, B_{\mathcal{R}} A_{\mathcal{R}})$ ($r_{\text{inj}}=32$) and damping cap $\alpha_{\max} = 0.85$.
4. **Adaptive Halting**: Halt at first $k \ge 1$ where relative residual $r_k = \frac{\|\tilde{z}^{(k+1)} - z^{(k)}\|_2}{\|z^{(k)}\|_2 + \varepsilon} < \epsilon_{\text{halt}}$ (or $k = K_{\max}$).
5. **$O(1)$-Memory 1-Step Phantom Gradient**: During training, sample $K \sim \text{Uniform}[2, 10]$, run steps $0 \dots K-2$ inside `torch.no_grad()`, and differentiate **only through step $K-1$** (`1` core pass in autograd graph with per-layer gradient checkpointing).

**Stability & Fixed-Point Analysis in `bfloat16`**:
Because $u^{(k)}$ passes through $\text{RMSNorm}$ (mapping $\mathbb{R}^H$ onto the sphere of radius $\sqrt{H}$), the core input lives on a compact manifold, ensuring fixed-point existence via Brouwer's theorem. Clamping $\|\mathcal{R}_\phi\|_2 \le 0.92$ prevents singular-value amplification in the residual difference $\tilde{z}^{(k+1)} - z^{(k)}$, while Krasnoselskii–Mann damping $\alpha_k \in (0, 0.85)$ suppresses period-2 oscillations in `bf16` (monitored directly via $r_k < r_{k-1}$).

**Zero-Init / `<= 5%` PPL Guarantee**: Initialize $\eta_{\text{inj}} = 0$, $E = 0$, core LoRA $B_l = 0$, $s = 1.0, B_{\mathcal{R}} = 0$, and $b_\alpha = +4.0$ ($\alpha_0 \approx \alpha_{\max}$ or set $K=1$ via $s=1, \alpha_0 = 1$ at init? **Explicit precision fix**: set $\alpha_{\text{init}} = 1.0$ when $k=0$ or bypass damping for $K=1$, i.e., `if K == 1: z = tilde_z^(1)` when `r_0 < eps_halt` or $\eta_{\text{inj}}=0$). Setting $K_{\min}=1$ with an entropy/uncertainty gate (`halt at K=1 if H_logit < tau_prose`) guarantees exact base equivalence ($\Delta\text{PPL} = 0.00\%$) on fluent calibration prose!

---

### 2.3 Track C — `VeriSynth-NS` (Chunked LoRA-GRPO + Factored Nullspace Consolidation)

**Architecture & Dimensions**: Attach pure-PyTorch `LoRALinear` adapters ($r = 16$, scaling $\alpha / r = 2.0$, dropout $0$) on `q,k,v,o,gate,up,down` across the upper half of the network ($L_{\text{lora}} = 12$, `L12–L23` on `0.5B`; $L_{\text{lora}} = 14$, `L14–L27` on `1.5B`).
- `0.5B` trainable params: `4,399,104` (`8.39 MiB` bf16).
- `1.5B` trainable params: `9,232,384` (`17.61 MiB` bf16).

1. **Verifiable Procedural Worlds & Anti-Shortcut Reward**:
   Sample $x$ from disjoint training seeds of `deep_state`, `algo_trace`, `symbolic_logic`, and `strict_instruction`:
   $$R(x, y) = \mathbb{I}[\text{verified}(x, y)] + 0.15\,R_{\text{format}}(y) - 0.25\,\mathbb{I}[\text{premature }\texttt{####}\text{ tokens} < 12]$$
2. **Zero-Extra-Model-Ref LoRA-GRPO with Sequence-Chunked Log-Softmax**:
   For each prompt $x$, sample $G = 6$ (0.5B) or $G = 4$ (1.5B) rollouts $\{y^{(i)}\}_{i=1}^G$ sequentially (`batch=1`), compute group advantage $\hat{A}_i = \frac{R_i - \mu_R}{\sigma_R + 10^{-6}}$, and evaluate reference log-probs $\log \pi_{\text{ref}}(y_t^{(i)} \mid x, y_{<t}^{(i)})$ with **`adapter_enabled = False`** (`0 B` duplicate model).
   To prevent $[T, 151936]$ logit OOM, compute LM-head projections + log-softmax in **chunks of $T_c = 32$ tokens** (`32 * 151936 * 2 B = 9.28 MiB` `bf16` logits; `18.55 MiB` `fp32` log-softmax):
   $$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^G \frac{1}{|y^{(i)}|}\sum_{t=1}^{|y^{(i)}|} \min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta_{\text{KL}}\,\hat{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$
   with $\epsilon = 0.2$, $\beta_{\text{KL}} = 0.04$, and Schulman's unbiased non-negative KL $\hat{D}_{\text{KL}} = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$.
3. **1.5B Zero-Backward Fallback (`MeZO / GRPO-ES`)**:
   Evaluate antithetic Rademacher perturbations $\theta \pm \mu z_m$ ($z_m \in \{\pm 1\}^P$ regenerated from uint64 seed, `0` stored perturbation tensor, `0` backward graph) against deterministic reward $R(x, y)$ + calibration KL: $\hat{g}_m = \frac{R(\theta+\mu z_m) - R(\theta-\mu z_m)}{2\mu} z_m$.
4. **Factored Spectral Fluency-Nullspace Consolidation ($A_l P_\perp$)**:
   Over `CALIBRATION_PARAGRAPHS`, accumulate layer input second-moment $C_l = \mathbb{E}[h_l h_l^\top] \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$ on CPU (`max d_in = 8960 -> 321 MB fp32` streamed 1 layer at a time, `0 B` VRAM) and extract top-$k$ calibration eigenvectors $U_{l,k} \in \mathbb{R}^{d_{\text{in}} \times k}$ capturing $\ge 90\%$ trace energy ($k \approx 64$).
   Instead of forming $d_{\text{in}} \times d_{\text{in}}$ $P_\perp$, project the **rank-$r$ right factor $A_l \in \mathbb{R}^{r \times d_{\text{in}}}$** directly:
   $$A_l^{\text{cons}} = A_l - (A_l U_{l,k}) U_{l,k}^\top, \qquad W_l^{\text{merged}} = W_l^{(0)} + \frac{\alpha}{r} B_l A_l^{\text{cons}}$$
   Since $\Delta W_l^{\text{cons}} U_{l,k} = 0$, the expected squared activation shift on calibration prose is bounded by:
   $$\mathbb{E}_{\text{cal}}\!\left[\|\Delta W_l^{\text{cons}} h_l\|_2^2\right] = \text{tr}\!\left(\Delta W_l^{\text{cons}} C_l (\Delta W_l^{\text{cons}})^\top\right) \le \sigma_{k+1}(C_l)\,\|\Delta W_l^{\text{cons}}\|_F^2$$

**`bfloat16` Stability & Zero-Init / `<= 5%` PPL Guarantee**:
Initialize LoRA $B_l = 0 \implies \Delta W_l = 0$ ($\Delta\text{PPL} = 0.00\%$). Maintain `fp32` AdamW master/momentum/variance for the $\le 9.23\text{M}$ LoRA parameters (offloaded to CPU on 1.5B), clip grad norms at `1.0`, clip $\rho_{i,t} \in [0.8, 1.2]$, and enforce post-consolidation PPL $\le 1.05 \times \text{PPL}_{\text{base}}$.

---

### 2.4 Track D — `ThermoDiff` (Smoothly-Annealed Masked Diffusion + Boltzmann Energy Remasking)

**Architecture & Dimensions**: Keep the Qwen2.5 backbone frozen and attach a rank-$r=16$ **Bidirectional Denoising LoRA** (`q,k,v,o,gate,up,down` on `L12–L23` for `0.5B` = `4.40M` params; `L14–L27` for `1.5B` = `9.23M` params). Allocate `[MASK]` to unused embedding row `id_mask = 151665` (already inside `V = 151,936`, initialized to $\bar{e}_{\text{vocab}}$ — **0 new embedding params**).

1. **Smooth Causal-to-Bidirectional Attention Annealing (NaN-Free)**:
   For prompt span $x$ (`0..T_p-1`) and response canvas $Y$ (`T_p..T_p+T-1`), prompt tokens remain strictly causal; response tokens receive annealed upper-triangular bias ($\kappa = 20.0$, $\alpha_{\text{bi}} \in [0, 1]$ ramped over training):
   $$M_{ij}(\alpha_{\text{bi}}) = \begin{cases} -\infty, & i < T_p \text{ and } j > i \quad (\text{causal prompt}) \\ \log\!\big(\alpha_{\text{bi}} + e^{-\kappa}(1 - \alpha_{\text{bi}})\big), & i, j \ge T_p \text{ and } j > i \quad (\text{smooth } -20.0 \to 0.0) \\ 0.0, & \text{otherwise} \end{cases}$$
   Because $\alpha_{\text{bi}} + e^{-20}(1 - \alpha_{\text{bi}}) \ge 2.06 \times 10^{-9} > 0$, $M_{ij}$ is strictly finite for all $\alpha_{\text{bi}} \in [0, 1]$ and exact $0.0$ at $\alpha_{\text{bi}} = 1$, preventing `0 * (-inf) = NaN` in `bfloat16`.
2. **Absorbing Masked-Diffusion Objective (MDLM, Chunked $T_c=32$ Cross-Entropy)**:
   Sample masking ratio $\tau \sim \mathcal{U}(0.05, 1.0)$, mask each response token independently with probability $\tau$ to form $Y_\tau$, and clamp the inverse-time weight at $w(\tau) = \min(1/\tau, 10.0)$ for `bf16` variance stability:
   $$\mathcal{L}_{\text{MDLM}}(\theta) = \mathbb{E}_{\tau,\, Y_0,\, Y_\tau}\!\left[w(\tau) \sum_{i : Y_{\tau,i} = \texttt{[MASK]}} -\log p_\theta\!\left(y_{0,i} \mid x, Y_\tau\right)\right]$$
   Restrict softmax output target mask to active token IDs `0..151664` (`logit[151665] = -1e4`) so `[MASK]` is never sampled.
3. **Thermodynamic Boltzmann-Gibbs Energy Remasking ($S \in [8, 16]$ Parallel Sweeps)**:
   Start from $Y^{(0)} = [\texttt{[MASK]}]^T$ (or a fast greedy causal draft $Y^{\text{draft}}$). At sweep $s = 1 \dots S$, evaluate all $T$ positions in **1 single bidirectional forward pass**, compute local token free-energy under the full canvas:
   $$E_i(Y^{(s)}; x) = -\log p_\theta\!\left(Y_i^{(s)} \mid x, Y^{(s)}_{\setminus i}\right) + \lambda_{\text{inv}}\,\psi_{\text{viol}}(i; x, Y^{(s)})$$
   remask the top $\rho_s = \cos^2\!\left(\frac{\pi s}{2S}\right)$ fraction of positions with highest energy $E_i$, and resample masked slots from annealed Boltzmann distribution $p_{\beta_s}(v \mid \cdot) \propto p_\theta(v \mid \cdot)^{\beta_s}$ with $\beta_s = 1.0 + (\beta_{\max} - 1.0)\frac{s}{S}$ ($\beta_{\max} = 4.0$). Stop early if $Y^{(s)} = Y^{(s-1)}$.

**`bfloat16` Stability & Zero-Init / `<= 5%` PPL Guarantee**:
Weight clamping $w(\tau) \le 10.0$ prevents gradient spikes as $\tau \to 0$. Causal fluency is preserved at **`0.00%` PPL regression** whenever `Bi-LoRA` is toggled off (`adapter_enabled = False`) for standard autoregressive prose, AND under causal replay (15% causal NTP batches during training), even active-adapter causal PPL remains $\le 1.05 \times \text{PPL}_{\text{base}}$.

---

## 3. Exact Byte-Level VRAM & Host RAM Breakdown (`0.5B` and `1.5B`)

All conversions use exact binary units: **$1\text{ MiB} = 1024^2\text{ B}$**, **$1\text{ GiB} = 1024^3\text{ B}$**, **$1\text{ GB} = 10^9\text{ B}$** (`3.60 GB = 3.353 GiB = 3,433.2 MiB`; `3.60 GiB = 3,686.4 MiB = 3.865 GB`).

### 3.1 Verified Base Model Footprints (from `config.json` & `.safetensors` on disk)

| Component | `Qwen2.5-0.5B-Instruct` | `Qwen2.5-1.5B-Instruct` |
| --- | --- | --- |
| Tied Embedding + LM Head ($V \cdot H$) | `136,134,656` (`259.66 MiB` bf16) | `233,373,696` (`445.13 MiB` bf16) |
| Linear Attention + MLP ($L \cdot (2H^2 + 2Hd_{kv} + 3HI)$) | `357,826,560` (`682.50 MiB` bf16) | `1,310,195,712` (`2,499.00 MiB` bf16) |
| Biases + RMSNorms | `71,552` (`0.14 MiB` bf16) | `144,896` (`0.28 MiB` bf16) |
| **Total `bf16` Weights** | **`494,032,768` = `942.29 MiB` (`0.9202 GiB` / `0.9881 GB`)** | **`1,543,714,304` = `2,944.40 MiB` (`2.8754 GiB` / `3.0874 GB`)** |
| **Disk `.safetensors` Size** | `988,097,824 B` (`942.32 MiB`) | `3,087,466,904 B` (`2,944.44 MiB`) |
| **Pure-PyTorch `uint8`-Packed `int4` Base (`g=64`)** | `441.08 MiB` (`0.4307 GiB`) | `1,109.20 MiB` (`1.0832 GiB` = `445.40` embed/norm + `624.75` int4 + `39.05` scales) |
| **KV Cache (`bf16`) per Token / @512 / @2048** | `12.0 KiB/tok` / `6.00 MiB` / `24.00 MiB` | `28.0 KiB/tok` / `14.00 MiB` / `56.00 MiB` |

### 3.2 Per-Paradigm Training & Evaluation Memory Budgets (`batch_size = 1`, `T = 256` train / `T <= 512` eval)

Every `1.5B` **training** budget uses **CPU-offloaded `fp32` AdamW** (optimizer states reside in Host RAM, step updates copy only `10–18 MiB` `bf16` adapter weights back to GPU), **per-layer gradient checkpointing** (saving only $28 \times 256 \times 1536 \times 2\text{ B} = 21.0\text{ MiB}$ boundary residuals), and **$T_c = 32$ chunked LM-head + log-softmax** (`9.28 MiB` `bf16` logits + `18.55 MiB` `fp32` log-softmax = `27.83 MiB`).

| Track | Mode / Precision | Base Weights (VRAM) | Adapters + Grads (VRAM) | State / KV / Checkpointed Acts + Chunked Loss (VRAM) | CUDA Runtime Buffer (VRAM) | **Peak VRAM Total** (vs `3.353 GiB` / `3.6 GB`) | **Host RAM Peak** (vs `8.0 GiB`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **A: DeltaFlow** | `0.5B` Train (`bf16` + GPU Adam) | `942.3 MiB` | `10.6 + 10.6 + 63.6 = 84.8 MiB` | `0.38 MiB` `fp32` $M_t$ + `330 MiB` acts/chunked-CE | `~60 MiB` | **`1,417 MiB` = `1.38 GiB` (`1.49 GB`)** ✅ | `~2.1 GiB` ✅ |
| **A: DeltaFlow** | `1.5B` Train (`bf16` + CPU Adam) | `2,944.4 MiB` | `18.2 + 18.2 = 36.4 MiB` | `0.38 MiB` `fp32` $M_t$ + `21.0` bnd + `33.0` 1L-recomp + `27.8` loss = `82.2 MiB` | `~60 MiB` | **`3,123 MiB` = `3.05 GiB` (`3.27 GB`)** ✅ | `~4.4 GiB` (`109 MiB` Adam + shard load) ✅ |
| **A: DeltaFlow** | `1.5B` Train (`int4` base alt.) | `1,109.2 MiB` | `18.2 + 18.2 + 109.1 = 145.5 MiB` | `0.38 MiB` $M_t$ + `26.3` 1-linear dequant + `280` acts = `306.7 MiB` | `~60 MiB` | **`1,621 MiB` = `1.58 GiB` (`1.70 GB`)** ✅ | `~4.3 GiB` ✅ |
| **A: DeltaFlow** | `1.5B` Eval (`bf16`) | `2,944.4 MiB` | `18.2 MiB` | `0.38 MiB` $M_t$ + `14.0` KV@512 + `18.0` acts = `32.4 MiB` | `~40 MiB` | **`3,035 MiB` = `2.96 GiB` (`3.18 GB`)** ✅ | `~3.8 GiB` ✅ |
| **B: EqLoop** | `0.5B` Train (`bf16` + GPU Adam) | `942.3 MiB` | `4.4 + 4.4 + 26.7 = 35.5 MiB` | `280 MiB` 1-step phantom acts/chunked-CE | `~60 MiB` | **`1,318 MiB` = `1.29 GiB` (`1.38 GB`)** ✅ | `~2.0 GiB` ✅ |
| **B: EqLoop** | `1.5B` Train (`bf16` + CPU Adam) | `2,944.4 MiB` | `10.5 + 10.5 = 21.0 MiB` | `21.0` bnd + `30.0` 1L-recomp + `27.8` loss + `6.0` loop buf = `84.8 MiB` | `~60 MiB` | **`3,110 MiB` = `3.04 GiB` (`3.26 GB`)** ✅ | `~4.2 GiB` (`63 MiB` Adam) ✅ |
| **B: EqLoop** | `1.5B` Eval (`bf16`, $K\le 16$) | `2,944.4 MiB` | `10.5 MiB` | `14.0` Last-Pass KV@512 + `18.0` loop act = `32.0 MiB` | `~40 MiB` | **`3,027 MiB` = `2.96 GiB` (`3.17 GB`)** ✅ | `~3.8 GiB` ✅ |
| **C: VeriSynth-NS** | `0.5B` GRPO (`bf16` + GPU Adam) | `942.3 MiB` | `8.4 + 8.4 + 50.3 = 67.1 MiB` | `6.0` KV + `295` checkpointed acts + `27.8` $T_c=32$ loss = `328.8 MiB` | `~60 MiB` | **`1,398 MiB` = `1.37 GiB` (`1.47 GB`)** ✅ | `~2.2 GiB` ✅ |
| **C: VeriSynth-NS** | `1.5B` GRPO (`bf16` + CPU Adam) | `2,944.4 MiB` | `17.6 + 17.6 = 35.2 MiB` | `14.0` KV + `21.0` bnd + `30.0` 1L + `27.8` loss = `92.8 MiB` | `~60 MiB` | **`3,132 MiB` = `3.06 GiB` (`3.28 GB`)** ✅ | `~4.8 GiB` (`106 MiB` Adam + `321 MiB` $C_l$) ✅ |
| **C: VeriSynth-NS** | `1.5B` MeZO/GRPO-ES (`bf16` fwd) | `2,944.4 MiB` | `17.6 MiB` (`0` grad) | `14.0` KV + `24.0` fwd acts + `9.3` $T_c=32$ logits = `47.3 MiB` | `~40 MiB` | **`3,049 MiB` = `2.98 GiB` (`3.20 GB`)** ✅ | `~4.1 GiB` ✅ |
| **D: ThermoDiff** | `0.5B` Train (`bf16` + GPU Adam) | `942.3 MiB` | `8.4 + 8.4 + 50.3 = 67.1 MiB` | `200 MiB` acts ($T=192$) + `27.8` $T_c=32$ MDLM CE = `227.8 MiB` | `~60 MiB` | **`1,297 MiB` = `1.27 GiB` (`1.36 GB`)** ✅ | `~2.0 GiB` ✅ |
| **D: ThermoDiff** | `1.5B` Train (`bf16` + CPU Adam) | `2,944.4 MiB` | `17.6 + 17.6 = 35.2 MiB` | `21.0` bnd + `30.0` 1L + `27.8` loss + `1.0` bi-mask = `79.8 MiB` | `~60 MiB` | **`3,119 MiB` = `3.05 GiB` (`3.27 GB`)** ✅ | `~4.3 GiB` (`106 MiB` Adam) ✅ |
| **D: ThermoDiff** | `1.5B` Eval ($S=12$ sweeps, `bf16`) | `2,944.4 MiB` | `17.6 MiB` | `0` KV + `45.0` bidirectional acts + `37.1` chunked logits = `82.1 MiB` | `~40 MiB` | **`3,084 MiB` = `3.01 GiB` (`3.23 GB`)** ✅ | `~3.8 GiB` ✅ |

> **Streaming & Host RAM Guard (`<= 8.0 GiB`)**: Load `1.5B` shards sequentially with `low_cpu_mem_usage=True` (via `safetensors.torch.load_file` directly onto target `bfloat16` tensors without duplicating an `fp32` state dict in RAM) and call `gc.collect()` before training. Peak Host RAM remains `~3.8–4.8 GiB` (`<= 8.0 GiB` enforced by `diagnostics/gpu_guard.py:assert_ram_under(8.0)`).

---

## 4. Fast-Fail Proxy Experiment Plan (`<= 20 min` GPU Budget per Track)

All proxy runs MUST wrap execution with `diagnostics/gpu_guard.py`: `SingleGPULock()`, `configure_cuda_memory()`, `ThermalWatchdog(max_temp_c=80, resume_temp_c=70)`, `assert_vram_under(3.6)`, `assert_ram_under(8.0)`, and `BurstTimer(max_minutes=20.0)`. All training/calibration samples MUST use `dev` or strictly disjoint training seeds — **never** `val` or `ood` seeds from `diagnostics/hard_5x_suite.py`.

| Track | Fast-Fail Proxy Setup (`0.5B` First, `<= 20 min`) | Baseline Reference & Kill Threshold (Hard Stop) | Advance Slope Criterion (Promote to Full `0.5B` + `1.5B` Scale) |
| --- | --- | --- | --- |
| **Track A (`DeltaFlow`)** | Train `DeltaFlow` adapters (`L10–L21`, $G=2, d_f=64$, `fp32` $M_t$, $C=32$) for **400 steps** (`~12–16 min`) on 80% `deep_state` ($d \in [3, 10]$) + 20% `CALIBRATION_PARAGRAPHS` KL. Evaluate on held-out `val` `deep_state` & `algo_trace` ($d \in [3, 16]$) + ablation $\beta_t \equiv 0$ / $(I - \beta_t \hat{k}\hat{k}^\top) \to I$ (pure Hebbian). | **KILL if:** `val` `deep_state`/`algo_trace` at $d \ge 8$ improves `< 3.0x` over base **OR** calibration PPL `> 1.05 * base_ppl` **OR** pure-Hebbian ablation matches delta-rule accuracy within 5% (no overwrite advantage). | **ADVANCE if:** `deep_state` + `algo_trace` at $d \in [8, 16]$ jumps **`>= 4.0x`** over base (`val_state` from `0%` toward `>= 40–60%`), delta-rule beats Hebbian ablation by `>= +15 pts` at $d \ge 12$, and PPL `<= 1.05x`. |
| **Track B (`EqLoop`)** | Train `EqLoop` (`L9–L14`, $m=6$, $K_{\text{train}} \sim \mathcal{U}[2,10]$, 1-step phantom grad) for **350 steps** (`~14–18 min`) on `symbolic_logic` + `deep_state` ($d \in [3, 10]$) + `K=1` prose KL. Sweep test-time $K_{\max} \in \{1, 2, 4, 8, 12, 16\}$. | **KILL if:** Increasing $K_{\max}$ from $1 \to 12$ lifts Max Reliably Solved Depth Horizon by `< +3` steps (or $d \ge 8$ accuracy `< 2.5x` over $K=1$) **OR** relative residual $r_k$ fails to contract ($r_k \ge r_{k-1}$ across $k > 2$) **OR** `K=1` PPL `> 1.05x`. | **ADVANCE if:** $K_{\max}=12$ adds **`>= +4` depth steps** over $K=1$ (`>= 3.0x` accuracy at $d \ge 8$), monotonic residual contraction $r_k \downarrow$ holds on $\ge 85\%$ of prompts, and prose PPL `<= 1.03x`. |
| **Track C (`VeriSynth-NS`)** | Run **250 LoRA-GRPO steps** (`L12–L23`, $r=16$, $G=6$ rollouts, $T_{\max}=160$, $T_c=32$ chunked loss, `~16–20 min`) on `deep_state` + `algo_trace` ($d \in [3, 8]$), then run CPU-streamed $A_l P_\perp$ consolidation ($k=64$). Evaluate consolidated `bf16` model on `val` & unseen-vocab `ood`. | **KILL if:** Pre-consolidation `val` reward plateaus `< 2.5x` base **OR** $P_\perp$ consolidation loses `> 50%` of RLVR gain while unprojected merge breaks `> 1.05x` PPL **OR** `ood` fails `< 2.5x` (template overfit). | **ADVANCE if:** Consolidated `val` and `ood` both reach **`>= 3.5x`** base accuracy with **`<= 1.05x` calibration PPL**, unlocking iterative discover $\to P_\perp$ consolidate $\to$ re-LoRA rounds and `1.5B` scaling. |
| **Track D (`ThermoDiff`)** | Train Bi-LoRA (`L12–L23`, $r=16$, $\alpha_{\text{bi}}:0\to 1$ over 200 steps, 400 steps total, $T \le 192$, $w(\tau) \le 10$, 15% causal replay, `~13–17 min`) on `symbolic_logic` + `arc_rule_induction` + coupled constraints. Compare $S=1$ causal vs $S=12$ Boltzmann sweeps + ablation masking $Y_{>t}$. | **KILL if:** $S=12$ bidirectional refinement achieves `< 3.0x` accuracy over $S=1$ on coupled-constraint tasks **OR** future-masked ablation matches $S=12$ (no bidirectional propagation) **OR** causal PPL `> 1.05x`. | **ADVANCE if:** $S=12$ achieves **`>= 4.0x`** accuracy over $S=1$ with **`>= +15 pts`** edge over future-masked ablation and causal PPL `<= 1.05x`, proving true 2D constraint relaxation. |

---

## 5. Verification & Integration Checklist for Phase 2 Readiness

- [x] Hardware safety module `diagnostics/gpu_guard.py` implemented and verified via `--self-test` (`SingleGPULock`, `ThermalWatchdog(80, 70)`, `expandable_segments:True`, `assert_vram_under(3.6)`, `assert_ram_under(8.0)`, `BurstTimer(25.0)`).
- [x] Exact parameter & byte-level footprints audited against `models/base/config.json`, `models/base_1.5b/config.json`, disk `.safetensors`, and installed `.venv` packages.
- [x] Every paradigm verified free of `NaN` traps, `bf16` stagnation bugs, missing third-party packages (`bitsandbytes`/`peft`), and `> 3.6 GB` VRAM / `> 8.0 GB` RAM violations.
- [x] `benchmark.py` untouched.

---

## 6. Phase 2A Calibration Baselines & Phase 2B Fast-Fail Proxy Results (`0.5B`)

### 6.1 Recalibrated Phase 2A Baselines (`diagnostics/hard_5x_suite.py`, `216` items across `dev`/`val`/`ood`)

| Model | Report File | Scope | Accuracy | Depth Horizon (`>=50%`) | `depth_auc` | Calib PPL | Peak PyTorch VRAM (`alloc` / `reserved`) | Peak `nvidia-smi` | Max Temp | Elapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen2.5-0.5B-Instruct` | `diagnostics/hard5x_base_0p5b.json` | `all` (`216`) | `0/216` (`0.00%`; `dev/val/ood=0/72`) | `0` | `0.0` | `20.321109` | `1.2256` / `1.2559 GiB` | `1.5234 GiB` | `61.0 C` | `477.89s` (`8.0m`) |
| `Qwen2.5-1.5B-Instruct` | `diagnostics/hard5x_base_1p5b_val.json` | `val` (`72`) | `2/72` (`2.78%`; `d=1: 1/3`, `d=2: 1/12`, `d>=3: 0/57`) | `0` | `0.2499` | `13.034295` | `3.1808` / `3.2227 GiB` | `3.5010 GiB` | `65.0 C` | `455.84s` (`7.6m`) |

> **1.5B Hardware Note**: `1.5B` `bf16` evaluation reached `3.5010 GiB` (`3.759 GB`) in `nvidia-smi`, leaving `< 200 MiB` WDDM margin. Any Phase 3+ `1.5B` training must use CPU-offloaded AdamW + `int4` base (`~1.58 GiB`) or forward-only `MeZO` (`~2.98 GiB`).

### 6.2 Phase 2B `0.5B` Fast-Fail Proxy Scorecard (vs `#56` Gates: `val >= 15.0%`, `PPL <= 21.3372`)

All 4 tracks were CPU-verified (`--cpu-smoke-test`) before execution (`Track A` also fixed a step-0 `(0,0)` double-zero saddle in `gamma=0, w_out=0` -> `gamma=1.0, w_out=0` prior to its clean re-run).

| Track | Report File | Training Setup | Key `val` / `ood` Metrics | Calibration PPL (`<= 21.3372`) | Hardware (`VRAM` / `smi` / `Temp` / `Time`) | Phase 2B Verdict & Caveats |
| --- | --- | --- | --- | --- | --- | --- |
| **Track A (`DeltaFlow`)** | `diagnostics/proxy_results/track_a_proxy.json` | `400` steps, direct `"#### <ans>"` on `deep_state+algo_trace` ($d\in[3,10]$), `final_loss=0.5742` | `val=0/72 (0.00%)` [`deep_state=0/20`, `algo_trace=0/17`, `d>=8=0/22`]; `depth=0` | `20.520509` (`1.0098x`, `+0.98%`) ✅ | `1.7926` / `1.8574 GiB`, `smi=2.1523 GiB`, `59.0 C`, `5.82m` | **KILL** (`0% < 15%`). Direct-answer supervision without CoT could not bridge `d>=2` compositional state tracking. |
| **Track B (`EqLoop`)** | `diagnostics/proxy_results/track_b_proxy.json` | `350` steps, $K_{\text{train}}\sim\mathcal{U}[2,10]$, 1-step JFB phantom grad, `ce_last20=0.4395` | `val(sym+state, 37)`: `K=1: 1/37 (2.70%)` $\to$ `K=8/12: 2/37 (5.41%, 2.0x)` [`d=3` unlocked, `d>=8=0%`]; `monotonic_frac=0.9958`, `contraction=0.1495`, `||R||_2=0.885` | `20.627242` (`1.0151x`, `+1.51%`) ✅ | `1.5410 GiB`, `smi=1.9014 GiB`, `63.0 C`, `13.11m` | **KILL** (`5.41% < 15%`, `delta_depth=0`). *Positive mechanistic signal:* latent equilibrium contraction worked cleanly and doubled `K=1` accuracy (`2.70% -> 5.41%`). |
| **Track C (`VeriSynth-NS`)** | `diagnostics/proxy_results/track_c_proxy.json` | `94` GRPO steps ($G=6$) + CPU $A_l P_\perp$ SVD (`max_ortho=8.26e-7`, `mean_k=112.1`) | `val=1/72 (1.39%)` [`sym=1/17`], `ood=0/72 (0.00%)`, `depth=0`, `depth_auc=0.0833` | `20.293045` (`0.9986x`, `-0.14%`) ✅ | `1.3339` / `1.3926 GiB`, `smi=1.6787 GiB`, `55.0 C`, `29.26m` | **KILL** (`1.39% < 15%`). `A_l P_\perp` preserved fluency, but `0%` zero-shot `pass@6` left `std(R)=0` (`loss=0`) after format reward saturated (`0.15`). *Burst caveat:* `29.26m > 25m` during post-train CPU SVD + 144-item eval. |
| **Track D (`ThermoDiff`)** | `diagnostics/proxy_results/track_d_proxy.json` | `400` MDLM steps ($\alpha_{\text{bi}}:0\to 1$ in 200), $0.25\times$ causal CE replay, `mdlm_loss=2.4667` | `val(sym+arc, 35)`: `S=1: 2/35 (5.71%)` vs `S=12: 1/35 (2.86%, 0.50x)` vs `--ablate-future-mask: 1/35 (2.86%, +0.0 pts)`; full `val/ood=1/72 (1.39%)` | `3.038302` (`0.1495x`; `off=20.321109`) ⚠️ | `1.5469 GiB`, `smi=1.8652 GiB`, `66.0 C`, `5.25m` | **KILL** (`0.50x < 3.0x`, `+0.0 pts` future-mask delta). *PPL caveat:* causal CE replay memorized the 7 `CALIBRATION_PARAGRAPHS` (must use KL-only replay). |

### 6.3 Phase 2B Autopsy & Phase 3 Architectural Redesign Options

1. **Why Direct-Answer Supervision & Zero-Shot RLVR Stalled (`0%–5.4%`)**:
   - **Tracks A & B** trained on `"#### <expected>"` with zero intermediate steps, asking a single forward pass to compress $d=2..20$ sequential transitions into one output boundary. Track B (`EqLoop`) proved contractive latent iteration works cleanly in `bf16` (`99.58%` monotonic contraction, `2.0x` over `K=1`), but cannot substitute for unrolled multi-step scratchpads on 400 direct-answer steps.
   - **Track C (`VeriSynth-NS`)** proved $A_l P_\perp$ consolidation preserves fluency (`-0.14%` PPL, `< 1e-6` orthogonal residual), **but** hit the **cold-start RLVR reward desert**: when base `0.5B` has `pass@6 = 0%` on `deep_state`/`algo_trace`, GRPO gets zero positive reward variance (`std_r = 0`) once `####` formatting saturates.
   - **Track D (`ThermoDiff`)** showed zero bidirectional advantage (`+0.0 pts` vs future mask) and causal CE memorization of calibration prose.
2. **Highest-Leverage Pivot for Phase 3 (Awaiting Coordinator/User Direction)**:
   - **Programmatic CoT Trace Synthesis (`d=1..20`) + Warm-Start SFT**: Every procedural generator in `hard_5x_suite.py` (`_gen_deep_state_*`, `_gen_symbolic_*`, `_gen_algo_*`) knows the exact step-by-step execution trace. Teaching a compact scratchpad format via SFT on disjoint `train` seeds (`>= 10_000_000`) lifts `pass@6` from `0%` into the learnable RLVR zone (`> 10–30%`), unlocking **Track C (`VeriSynth-NS` + $A_l P_\perp$)** and **Track B (`EqLoop` + CoT)** — OR jumping directly to **`1.5B` (`2.78%` non-zero `pass@1`)** with CPU-offloaded `LoRA` / `int4` warm-start + GRPO!


---

## 7. Cloud Swarm Status: Phase 0–2 (2026-12-15)

> Full resume details are in [`discoveries/CLOUD_SWARM_HANDOFF_LOG.md`](discoveries/CLOUD_SWARM_HANDOFF_LOG.md).

- **Phase 0 (DONE):** Kaggle `2× Tesla T4` (29.12 GB, fp16, sdpa), with Qwen2.5 weights mounted offline from Kaggle Models. `hard_5x_suite` proxy (25 items) took 57.161 s, accuracy 0/25, PPL 20.182664.
- **Phase 1 (DONE):** ADVANCE VeriSynth-R1, EqDelta-TTT (decoupled), SympSoliton. KILL NeuroLDPC-3F, SuperOpt-HyperGene, TropiPC-Graft. Details in `discoveries/phase1_skeptic_rubric.md`.
- **Phase 2 code (DONE, CPU-verified):** `paradigms/phase2_{common,verisynth_r1,eqdelta_ttt,sympsoliton}.py` and `cloud/run_dual_t4.py`.
- **Phase 2 Run A v1 & v2 (COMPLETE — FAIL/REVISE):** Kaggle kernel `aimodeltestin-p2-verisynth`:
  - v1 (`2438.65s`, emulated `bf16` on T4, broken traces, `max_seq_len=384`): `VeriSynth-R1` `val=3/72 (4.17%)`, `ood=2/72 (2.78%)`, `PPL=20.3365 (+0.08%)`, `GRPO pass_rate=0.94%`; `SFT-Only d<=5` `val=2/72 (2.78%)`, `ood=0/72 (0.00%)`.
  - v2 (`1397.32s`, native `fp16` + batched SFT/GRPO — SFT 3.4× faster `175.96s`, before `max_seq_len=768` & trace fixes): `VeriSynth-R1` `val=1/72 (1.39%)`, `ood=0/72 (0.00%)`, `PPL=20.1904 (-0.64%)`, `GRPO pass_rate=1.02%`; `SFT-Only d<=5` `val=2/72 (2.78%)`, `ood=1/72 (1.39%)`.
- **Phase 2 Run B v1–v3 (`aimodeltestin-p2-eqdelta-symp`, `0.5B`):**
  - v1 & v2 crashed (`62.3s` missing `--model-dir` in `run_dual_t4.py`; `32.2s` `SympSoliton` `geqrf_cuda` `Half` QR init & `EqLoop` `transformers` `create_causal_mask` signature mismatch — both fixed & smoke-tested).
  - v3 GPU 1 (`SympSoliton`, `1670.2s` = `27.8m`, `191.7s` train + `1440.6s` uncached eval): `val=1/72 (1.39%)` [`deep_state d=2: 1/3`], `ood=0/72 (0.00%)`, `d>=8=0%`, `PPL=20.464682 (+0.71%)` -> **KILL** (frozen backbone + `d_s=64` sidecar could not learn multi-step execution despite `0.26` CE).
  - v3 GPU 0 (`EqDelta-TTT` `k_eval=8`, `use_cache=False`): `240` unbatched steps finished in `1219.4s` (`ce=0.2192, kl=0.0046`), uncached eval hung `>71m` -> superseded after landing `use_cache=True` (`DynamicCache` + `DeltaFlow` `defer_commit`/`commit_pending_state` + `SympSoliton` `(q_hist, p_hist)` cache), batched `EqDelta` (`s_ttt=0`), and `max_seq_len=768`.
- **Phase 2 Run B Diag v4 (COMPLETE — FAIL/REVISE):** `aimodeltestin-p2-eqdelta-symp` v4 (`1579.73s = 26.3m`, outputs in `cloud/dist/kaggle_p2_run_b_diag_v4/outputs/`):
  - GPU 0 (`EqDelta-TTT` `0.5B` batched + `use_cache=True` + `k_prefill=1, k_eval=6`): train `565.2s` (`mean_ce=0.3886`), eval `977.5s` (`val=0/72 (0.00%)`, `ood=0/72 (0.00%)`, `d>=8=0%`, `PPL=20.198002 (-0.61%)`) -> **FAIL / REVISE**.
  - GPU 1 (`VeriSynth-R1` `0.5B` fixed `768`-tok traces): SFT `158.8s` (`mean_ce=0.2572`), GRPO `1155.3s` (`pass_rate=1.72%`, `nonzero_std=39/80`), eval `145.97s` (`val=1/72 (1.39%)`, `ood=0/72 (0.00%)`, `d>=8=0%`, `PPL=20.193492 (-0.63%)`) -> **FAIL / REVISE**. `run_15b` preset staged for next session.

---

## 8. Waves 1–8 Breakthrough Resolution & Final Recipe (`Qwen2.5-3B-Instruct`, Modal L4 `bf16`, 2026-12-16/17)

> Full wave-by-wave records are in [`discoveries/WAVES_1_TO_5B_CHECKPOINT_LOG.md`](discoveries/WAVES_1_TO_5B_CHECKPOINT_LOG.md) and the complete synthesis is in [`discoveries/BREAKTHROUGH_REPORT.md`](discoveries/BREAKTHROUGH_REPORT.md).

1. **Root Causes of Phase 1–2 `0.5B` Failure Resolved (Waves 1–3):**
   - Replaced post-hoc `dual_gram_project_and_merge` (`P_perp`, which erased `47%–63.5%` of reasoning energy) with **in-loop `CachedCalibrationKL`** (`kl_w = 0.05–0.12`, pre-LoRA hidden-state distillation over `CALIBRATION_PARAGRAPHS`, preserving `CalR <= 1.000`, `HOR <= 1.009`).
   - Replaced `0.5B` capacity starvation and multi-hop fused traces with **1-hop atomic micro-op decomposition** + **checkpointed state snapshots** + **all-layer LoRA (`r=32, alpha=64`)** on `Qwen2.5-1.5B/3B-Instruct`.
   - **`W3-C` (`3B`, `deep_state`)** cleared all Single-Atom Gates (`d<=5: 97.2%`, `d=8: 83.3%`, `d=16: 54.2%`, `d=20: 50.0%`, `Faith=95.8%`, `CalR=0.9946`).
2. **4-Family Unified Compounding, Root-Cause Autopsies & Native Math Distillation (Waves 4–8):**
   - **Wave 5A–6B (`w6b_final_3b`):** Alphabetical `D0:` CSP + 1-hop `neg_chain_eval` + signed `Ex1+Ex2` ARC diffs lifted `hard_5x val` to `38.9%` (`benchmark.py = 67.5%`, `ARC-C = 76.0%`), exposing HF `<<calc>>` tag leaks on `GSM8K` (`65/67` failures) and an ARC parity-lock bug.
   - **Wave 7 (`w7_weighted_3b`):** Stripping `<<...>>` tags + `CachedMathKL` (`kl_math_w=0.15`) + decoupled `_gen_arc_v4` lifted `hard_5x val` to `40.3%` (`arc_rule` `3×` to `16.7%`, `ARC-C = 77.0%`, `GSM8K = 72.0%` with `0` `<<calc>>` drift).
   - **Wave 8 (`w8_algo_3b` + `w8_rebal_native_3b`):**
     - `paradigms/wave8_atoms.py` (`_gen_algo_v5`, named 1-hop branch/mod grounding + prime moduli `5, 19`) jumped isolated `algo_trace` to **`64.7% val`** (`91.7%` on `d<=12`) and **`38.9% ood`**.
     - `paradigms/wave8_cert.py` (`W8-Rebal-NativeMath`: `5 arc / 4 algo / 3 sym / 2 deep / 2 gsm8k_train` + `144/160` base-distilled native `gsm8k_train` CoTs + `CachedMathKL(32, kl_math_w=0.22)`) achieved **new all-time peaks**:
       - **`hard_5x_suite val`:** **`51.4%` (`37/72`, `36.7×` over `1.4%` base)** (`deep_state 75.0%`, `algo_trace 58.8%`, `symbolic_logic 52.9%`, `arc_rule 16.7%`, `d>=8: 43.3%`).
       - **`hard_5x_suite ood`:** **`38.9%` (`28/72`, `27.8×` over `1.4%` base)** (`symbolic_logic 64.7%`, `deep_state 45.0%`, `algo_trace 44.4%`, `d>=8: 35.0%`).
       - **`GSM8K`:** **`78.0%` (`156/200`)** (`+12.0 pts` over `HumanMath`), **`ARC-C`:** `60.5%`, **`benchmark.py`:** `52.5%` (`val: 62.5%`), **`CalR / HOR`:** `0.9983 / 1.0037` (`PASS`).
   - Protected hashes verified untouched throughout: `benchmark.py` (`7f38c069...`) and `diagnostics/hard_5x_suite.py` (`207801f1...`).
3. **Wave 8 Follow-Ups (`0.5B`, `kl=0.14`, `@512` Diag) & Wave 9 `ARC GRPO` (2026-12-17, `$0.64` Modal credit left):**
   - **`0.5B` scaling (`w8_05b_native`):** Wave 8 lifted `Qwen2.5-0.5B-Instruct` from `0.0%–2.8%` (Phase 2) to **`30.6% val` (`22/72`) / `11.1% ood` (`8/72`) / `27.5% benchmark.py` / `31.5% GSM8K` / `33.5% ARC-C`** (`CalR=1.0016, HOR=1.0280`), confirming recipe transfer while showing `3B` capacity drives OOD depth and native math distillation (`31/240` vs `144/160` verified CoTs).
   - **`kl=0.14` polish (`w8_rebal_native_kl14_3b`):** Lowering `kl_math_w` to `0.14` (`16` entries, after adding retry/cache resilience to `_fetch_hf_rows` in `paradigms/wave4_full_suite.py`) set an all-time best **`70.0%` (`28/40`) on `benchmark.py`**, **`64.7%` `algo_trace val`**, **`66.5%` `ARC-C`**, and **`78.0%` `GSM8K`** (`48.6% val / 29.2% ood`, `CalR=0.9949 / HOR=1.0052`).
   - **Untruncated `@512` diagnostic (`w8_diag_native_3b_512`):** Re-evaluating `w8_rebal_native_3b_adapter` at `max_new_tokens=512` recovered `+5 val / +6 ood / +4 GSM8K` with `0` regressions — lifting `hard_5x_suite` to **`58.3% val` (`41.7×` base, `d>=8: 60.0%`) / `47.2% ood` (`33.7×` base, `d>=8: 50.0%`)**, **`algo_trace` to `82.4% val / 77.8% ood` (`100%` at `d=16`)**, and **`GSM8K` to `80.0%` (`160/200`)**.
   - **Wave 9 `ARC GRPO` (`paradigms/wave9_arc_grpo.py`, `w9_arc_grpo_3b`, `100` steps):** Warm-started from `w8_rebal_native_3b_adapter`, lifted **`symbolic_logic ood` to `70.6%`**, `GSM8K` to `79.5%`, `ARC-C` to `62.0%`, and held `51.4% val @320` (`56.9% @512`, `CalR=0.9986 / HOR=0.9987`), while exposing reward sparsity on `arc_rule_induction` (`77.5%` = `155/200` zero-variance prompts at `6.0%` rollout pass rate), establishing that inductive search requires a new paradigm beyond sparse outcome GRPO.
