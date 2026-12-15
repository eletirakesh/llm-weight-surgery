# Phase 1 Mathematical Formalization & Cloud Systems Specification

> **Owner:** `@mathematician`  
> **Ground Truth Inherited:** `discoveries/CLOUD_SWARM_BREAKTHROUGH_PROMPT.md`, `paradigm_ledger.md`, `diagnostics/phase1_autopsy.md`, `discoveries/PHASE3_RESUME_PROMPT.md`, `paradigms/common.py`.  
> **Scope:** Exact tensor operators, `bf16`/`fp32` numerical stability proofs, fluency-preservation bounds ($\le +5\%$ calibration PPL), and byte-level `16–30 GB` cloud GPU VRAM/FLOP budgets.

---

## Part I (Stage A): Foundational Proofs & Cloud Hardware Budgets

### 1. Fast Dual-Gram Fluency-Nullspace Consolidation ($A_l P_\perp$)

#### 1.1 Exact Dual-Gram Derivation
Let $X_l \in \mathbb{R}^{N_{\text{cal}} \times d_{\text{in}}}$ be the matrix of calibration token activations (row $n$ is $h_{l,n}^\top$) collected over `CALIBRATION_PARAGRAPHS` at layer $l$'s linear input. Let the thin SVD of $X_l$ be:
$$X_l = U_{\text{left}} \Sigma U_{\text{right}}^\top, \qquad U_{\text{left}} \in \mathbb{R}^{N_{\text{cal}} \times r_X}, \quad \Sigma = \text{diag}(\sigma_1, \dots, \sigma_{r_X}), \quad U_{\text{right}} \in \mathbb{R}^{d_{\text{in}} \times r_X}$$
where $r_X \le \min(N_{\text{cal}}, d_{\text{in}})$ and $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_{r_X} > 0$.

- **Primal approach (bottleneck):** Forms $C_l = \frac{1}{N_{\text{cal}}} X_l^\top X_l \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$ and runs `eigh`, costing $O(N_{\text{cal}} d_{\text{in}}^2 + d_{\text{in}}^3)$ time and $4 d_{\text{in}}^2$ bytes (`321 MiB` for `1.5B` $I=8960$; `1.44 GiB` for `7B` $I=18944$).
- **Dual-Gram approach:** Form the $N_{\text{cal}} \times N_{\text{cal}}$ Gram matrix in **`fp32`**:
  $$G_l = X_l X_l^\top = U_{\text{left}} \Sigma^2 U_{\text{left}}^\top \in \mathbb{R}^{N_{\text{cal}} \times N_{\text{cal}}}$$
  1. Compute symmetric eigendecomposition $G_l = V_l \Lambda_l V_l^\top$ (`torch.linalg.eigh` in `fp32`, sorted descending $\lambda_1 \ge \dots \ge \lambda_{N_{\text{cal}}}$).
  2. Choose minimal rank $k \le N_{\text{cal}}$ capturing target calibration energy $\tau_{\text{cal}} \in [0.90, 0.99]$:
     $$k = \min\!\left\{m : \sum_{j=1}^m \max(\lambda_j, 0) \ge \tau_{\text{cal}} \sum_{j=1}^{N_{\text{cal}}} \max(\lambda_j, 0)\right\}, \qquad \lambda_j > \lambda_{\min}$$
  3. Recover the top-$k$ right singular vectors (identical to top-$k$ eigenvectors of $X_l^\top X_l$):
     $$U_{l,k} = X_l^\top V_{l,k} \Sigma_k^{-1} \in \mathbb{R}^{d_{\text{in}} \times k}, \qquad \Sigma_k = \text{diag}\!\left(\sqrt{\lambda_1}, \dots, \sqrt{\lambda_k}\right)$$
  4. Apply one-step thin QR re-orthogonalization:
     $$U_{l,k}, \_ = \text{qr}(U_{l,k})$$
  5. Project the rank-$r$ LoRA right factor $A_l \in \mathbb{R}^{r \times d_{\text{in}}}$ (or full $\Delta W_l$):
     $$A_l^{\text{cons}} = A_l - (A_l U_{l,k}) U_{l,k}^\top, \qquad \Delta W_l^{\text{cons}} = \frac{\alpha}{r} B_l A_l^{\text{cons}}$$

**Complexity Comparison:** For $N_{\text{cal}} \in [512, 896]$ and $d_{\text{in}} \in [896, 18944]$:
- Time: $O(N_{\text{cal}}^2 d_{\text{in}} + N_{\text{cal}}^3)$ vs. $O(d_{\text{in}}^3)$ — a **100×–500× speedup** (`< 1 s` total across all adapters on GPU/CPU vs. minutes/hours).
- Memory: $4 N_{\text{cal}}^2$ bytes (`1.0–3.1 MiB` in `fp32`) vs. `321 MiB–1.44 GiB`.

#### 1.2 Numerical Conditioning Proof (`fp32` vs. `bf16`)
1. **Squaring Condition Number:** Forming $G_l = X_l X_l^\top$ squares the singular-value condition number: $\kappa(G_l) = \kappa(X_l)^2$.
   - In `bf16` ($\epsilon_{\text{bf16}} = 2^{-7} \approx 7.81 \times 10^{-3}$), singular values with $\sigma_j / \sigma_1 < \sqrt{\epsilon_{\text{bf16}}} \approx 8.84 \times 10^{-2}$ are lost to rounding in $G_l$.
   - In **`fp32`** ($\epsilon_{\text{fp32}} = 2^{-23} \approx 1.19 \times 10^{-7}$), singular values down to $\sigma_j / \sigma_1 \approx 3.45 \times 10^{-4}$ remain well-conditioned. Since the energy cutoff $\tau_{\text{cal}} \le 0.99$ only retains modes with $\lambda_j / \lambda_1 \gg 10^{-4}$, `fp32` Dual-Gram is exact for all retained modes.
2. **Division Guard & QR Orthogonality:** Clamping $\lambda_{\min} = \max(10^{-10} \lambda_1, 10^{-12})$ prevents division by near-zero singular values in $\Sigma_k^{-1}$. Without QR, $U_{l,k}^\top U_{l,k} = I_k + E$ with $\|E\|_F = O(\epsilon_{\text{fp32}} \kappa_k(X_l))$. Thin QR restores $\|U_{l,k}^\top U_{l,k} - I_k\|_F \le O(k\,\epsilon_{\text{fp32}}) \sim 10^{-6}$.
3. **Exact Orthogonal Residual & Fluency Activation Bound:**
   $$\|A_l^{\text{cons}} U_{l,k}\|_F = \|A_l U_{l,k}(I_k - U_{l,k}^\top U_{l,k})\|_F \le \|A_l\|_F \|I_k - U_{l,k}^\top U_{l,k}\|_F \le O(10^{-6}) \|A_l\|_F$$
   (matching the measured `8.26e-7` residual in `VeriSynth-NS`). Furthermore, because $P_\perp = I_{d_{\text{in}}} - U_{l,k} U_{l,k}^\top$ annihilates the top-$k$ calibration directions, the expected squared activation perturbation on calibration prose satisfies:
   $$\mathbb{E}_{\text{cal}}\!\left[\|\Delta W_l^{\text{cons}} h_l\|_2^2\right] = \frac{1}{N_{\text{cal}}} \|\Delta W_l^{\text{cons}} X_l^\top\|_F^2 = \frac{1}{N_{\text{cal}}} \text{tr}\!\left(\Delta W_l^{\text{cons}} X_l^\top P_\perp X_l (\Delta W_l^{\text{cons}})^\top\right) \le \frac{\lambda_{k+1}}{N_{\text{cal}}} \|\Delta W_l^{\text{cons}}\|_F^2$$
   And since $\lambda_{k+1} \le \frac{1}{k+1}\sum_{j=k+1}^{N_{\text{cal}}} \lambda_j \le \frac{1 - \tau_{\text{cal}}}{k+1} \text{tr}(G_l)$, the calibration activation energy shift is suppressed by a factor of at least $\frac{1 - \tau_{\text{cal}}}{k+1}$ relative to an unprojected update of equal Frobenius norm.

---

### 2. Cloud GPU (`16–30 GB` VRAM) Byte-Level Memory & Throughput Budgets

#### 2.1 Verified Model Architecture & Weight Footprints
All binary sizes use $1\text{ MiB} = 1024^2\text{ B}$, $1\text{ GiB} = 1024^3\text{ B}$:

| Model | $L$ | $H$ | $I$ | $n_q / n_{kv}$ | $d_h$ | $V$ | Tied? | Total Params | `bf16`/`fp16` Weights | `int4` (`g=64`) Base | KV / tok (`bf16`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen2.5-0.5B-Instruct` | 24 | 896 | 4864 | 14 / 2 | 64 | 151,936 | Yes | `494,032,768` | `942.29 MiB` (`0.920 GiB`) | `441.08 MiB` (`0.431 GiB`) | `12.0 KiB` |
| `Qwen2.5-1.5B-Instruct` | 28 | 1536 | 8960 | 12 / 2 | 128 | 151,936 | Yes | `1,543,714,304` | `2,944.40 MiB` (`2.875 GiB`) | `1,109.20 MiB` (`1.083 GiB`) | `28.0 KiB` |
| `Qwen2.5-3B-Instruct` | 36 | 2048 | 11008 | 16 / 2 | 128 | 151,936 | Yes | `3,085,938,688` | `5,885.96 MiB` (`5.748 GiB`) | `1,929.74 MiB` (`1.885 GiB`) | `36.0 KiB` |
| `Qwen2.5-7B-Instruct` | 28 | 3584 | 18944 | 28 / 4 | 128 | 152,064 | No | `7,615,616,512` | `14,525.63 MiB` (`14.185 GiB`) | `5,385.00 MiB` (`5.259 GiB`) | `56.0 KiB` |

#### 2.2 Batched Rollout ($G = 8..16$) + Chunked Log-Softmax ($T_c = 32$) Cloud Budgets
With `T = 384` max sequence length (prompt + compact trace), rank-$r=16$ LoRA on upper 50% of layers (`q,k,v,o,gate,up,down`), `fp32` AdamW on GPU (or CPU-offloaded for 7B on 16 GB), per-layer gradient checkpointing, and $T_c = 32$ chunked LM-head (`32 * V * 4 B = 18.55 MiB` `fp32` logits/logprobs per micro-batch item):

- **LoRA Parameter Counts & GPU AdamW Overhead (`fp32` master + `m` + `v` + `bf16` weight + grad = `16 B/param`):**
  - `0.5B` (12L, $r=16$): `4.40M` params $\implies$ `67.1 MiB` total.
  - `1.5B` (14L, $r=16$): `9.23M` params $\implies$ `140.9 MiB` total.
  - `3B` (18L, $r=16$): `14.78M` params $\implies$ `225.5 MiB` total.
  - `7B` (14L, $r=16$): `20.19M` params $\implies$ `308.1 MiB` total (`77.0 MiB` if AdamW offloaded to CPU).

- **KV Cache for Batched GRPO Rollouts ($B_{\text{gen}} = G \in \{8, 16\}$, $T = 384$):**
  - `0.5B`: $G=16 \implies 16 \cdot 384 \cdot 12\text{ KiB} = 72.0\text{ MiB}$.
  - `1.5B`: $G=16 \implies 16 \cdot 384 \cdot 28\text{ KiB} = 168.0\text{ MiB}$.
  - `3B`: $G=16 \implies 16 \cdot 384 \cdot 36\text{ KiB} = 216.0\text{ MiB}$.
  - `7B`: $G=8 \implies 8 \cdot 384 \cdot 56\text{ KiB} = 168.0\text{ MiB}$ ($G=16 \implies 336.0\text{ MiB}$).

- **Peak Training & Inference VRAM Matrix (with `micro_batch = 4` backward + gradient checkpointing + $T_c=32$ chunked log-softmax):**

| Model | Base (`bf16`/`fp16`) | LoRA + GPU AdamW | Batched KV ($G=8..16$) | Checkpointed Acts (`mb=4, T=384`) + $T_c=32$ Loss | CUDA Buffer | **Peak VRAM (`bf16`/`fp16`)** | **16 GB Tier (T4/P100)** | **24–30 GB Tier (L4/A10G/2xT4)** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`0.5B`** | `0.92 GiB` | `0.07 GiB` | `0.07 GiB` ($G=16$) | `0.62 GiB` | `0.25 GiB` | **`1.93 GiB`** (`2.07 GB`) | ✅ `G=16, mb=8` (`~2.7 GiB`) | ✅ `G=16, mb=16` (`~3.9 GiB`) |
| **`1.5B`** | `2.88 GiB` | `0.14 GiB` | `0.16 GiB` ($G=16$) | `1.15 GiB` | `0.35 GiB` | **`4.68 GiB`** (`5.03 GB`) | ✅ `G=16, mb=4..8` (`~5.8 GiB`) | ✅ `G=16, mb=16` (`~8.1 GiB`) |
| **`3B`** | `5.75 GiB` | `0.22 GiB` | `0.21 GiB` ($G=16$) | `1.85 GiB` | `0.45 GiB` | **`8.48 GiB`** (`9.11 GB`) | ✅ `G=16, mb=4` (`~8.5 GiB`) | ✅ `G=16, mb=8` (`~10.4 GiB`) |
| **`7B`** | `14.19 GiB` | `0.30 GiB` | `0.16 GiB` ($G=8$) | `2.30 GiB` (`mb=2`) | `0.55 GiB` | **`17.50 GiB`** (`18.79 GB`) | ⚠️ Needs `int4` base (`~7.9 GiB`) | ✅ `L4/A10G (24 GB)`: `G=8, mb=2` (`17.5 GiB`) |

> **T4 / P100 `fp16` vs. `bf16` Note:** NVIDIA T4 (`sm_75`, Turing) and P100 (`sm_60`, Pascal) lack native hardware `bf16` tensor cores (`L4`/`A10G` `sm_89`/`sm_86` have native `bf16`). On T4/P100, run frozen base forward/backward in `fp16` with `fp32` LoRA master weights & `fp32` accumulations (`M_t`, `G_l`, `logsumexp`, AdamW) and **no GradScaler needed** when only LoRA parameters are trained in `fp32` or `fp16` with `grad_clip=1.0` (or `GradScaler` if LoRA weights are `fp16`).

---

## Part II (Stage B): Formalization of `@polymath` Proposals

> **Audit Summary:** All 6 paradigms in `discoveries/phase1_polymath_proposals.md` are formalized below with exact tensor equations, step-0 `0.00%` PPL guarantees, `bf16`/`fp32` stability proofs, explicit ablation definitions, and cloud `16–30 GB` budgets. **Four mathematical bugs/ill-posed operators were detected and repaired** (in `EqDelta-TTT`, `NeuroLDPC-3F`, `SympSoliton`, `SuperOpt-HyperGene`, and `TropiPC-Graft`); none required full rejection after repair, though `NeuroLDPC-3F` and `TropiPC-Graft` carry higher implementation risk due to multi-component coupling.

---

### 3. Paradigm 1: `VeriSynth-R1` (Cloud Wake-Sleep RLVR + Dual-Gram $A_l P_\perp$)

#### 3.1 Exact Tensor Forward, Backward & Update Equations
1. **Stage 1 (Shallow Trace-Primed SFT + Calibration KL, $d \le 5$):**
   Attach rank-$r=16$ `LoRALinear` ($\alpha/r = 2.0$, $B_l = 0$ init, $A_l \sim \text{Kaiming}$) on `q,k,v,o,gate,up,down` across upper 50% layers ($\mathcal{L}_{\text{lora}} = \{12\dots 23\}$ on `0.5B`, `4,399,104` params; $\{14\dots 27\}$ on `1.5B`, `9,232,384` params). Over disjoint `train` seeds ($d \in [1, 5]$):
   $$\mathcal{L}_{\text{prime}}(\theta) = \mathcal{L}_{\text{CE}}^{\text{chunked}}(x, \tau_{\le 5}; \theta) + \lambda_{\text{KL}}\, D_{\text{KL}}^{\text{chunked}}\!\left(\pi_{\text{base}}(\cdot \mid c_{\text{cal}}) \,\|\, \pi_\theta(\cdot \mid c_{\text{cal}})\right)$$
   where $\mathcal{L}_{\text{CE}}^{\text{chunked}}$ and $D_{\text{KL}}^{\text{chunked}}$ use $T_c = 32$ `fp32` chunked log-softmax (`paradigms/common.py`) and `adapter_enabled=False` for $\pi_{\text{base}}$.
2. **Stage 2 (Curriculum Batched GRPO, $G = 12$, $d \in [2, 16]$):**
   For prompt batch size $B_p = 4$ ($B_p G = 48$ parallel rollouts, $T_{\max} = 320$), compute verifier reward:
   $$R_i = \mathbb{I}[\text{verified}(x, y_i)] + 0.10\,R_{\text{fmt}}(y_i) - 0.001\max(0, |y_i| - L_{\text{budget}}(d)) - 0.30\,\mathbb{I}[\text{toks\_before\_}\texttt{####} < 2d]$$
   Group advantage $\hat{A}_i = \frac{R_i - \mu_R}{\sigma_R + 10^{-6}}$. With $\ell_{i,t}(\theta) = \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})$ computed in `fp32` via `chunked_token_logprobs`:
   $$\rho_{i,t} = \exp\!\left(\text{clamp}\!\left(\ell_{i,t}(\theta) - \ell_{i,t}(\theta_{\text{old}}),\, -20.0,\, 20.0\right)\right)$$
   $$\hat{D}_{\text{KL}, i,t} = \exp\!\left(\text{clamp}(\Delta_{i,t}, -20, 20)\right) - \Delta_{i,t} - 1 \ge 0, \qquad \Delta_{i,t} = \ell_{i,t}(\text{base}) - \ell_{i,t}(\theta)$$
   $$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{B_p G}\sum_{i=1}^{B_p G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 0.8, 1.2)\hat{A}_i\right) - \beta_{\text{KL}} \hat{D}_{\text{KL}, i,t} - \lambda_{\text{cal}} D_{\text{KL}}^{\text{cal}}(\theta)$$
3. **Stage 3 (Fast Dual-Gram $A_l P_\perp$ Sleep Merge):**
   Using Part I §1 ($N_{\text{cal}} = 512$, `fp32` $G_l = X_l X_l^\top$, $\tau_{\text{cal}} = 0.95$):
   $$A_l^{\text{cons}} = A_l - (A_l U_{l,k}) U_{l,k}^\top, \qquad W_l \leftarrow W_l + \frac{\alpha}{r} B_l A_l^{\text{cons}}, \qquad B_l \leftarrow 0$$

#### 3.2 Stability, Zero-Init & Ablation Specs
- **Step-0 PPL:** $B_l = 0 \implies \Delta W_l = 0 \implies \Delta\text{PPL}_0 = 0.00\%$ identically.
- **`bf16`/`fp32` Stability:** Clamping log-ratios to $[-20, 20]$ in `fp32` prevents `exp()` overflow; $\sigma_R = 0$ yields $\hat{A}_i = 0$ (no `0/0` NaN); Dual-Gram in `fp32` + QR guarantees $\|A_l^{\text{cons}} U_{l,k}\|_F \le O(10^{-6}) \|A_l\|_F$.
- **Mandatory Ablations:**
  1. `SFT-Only (Equal-FLOP)`: Same LoRA architecture trained for `350` SFT+KL steps on $d \in [1, 5]$ (matching total forward+backward FLOPs of `150` SFT + `200` GRPO steps).
  2. `No-P_perp Merge`: Merge $W_l \leftarrow W_l + \frac{\alpha}{r} B_l A_l$ directly without projecting $A_l P_\perp$ (verifying fluency preservation).
- **Cloud Budget (`0.5B` / `1.5B`):** `4.40M` / `9.23M` params; `~2.4 GiB` / `~6.2 GiB` peak VRAM ($B_p=4, G=12$); `~12 min` (`0.5B`) / `~22 min` (`1.5B`) on T4/L4.

---

### 4. Paradigm 2: `EqDelta-TTT` (Trace-Primed `DeltaFlow` + `EqLoop` + `FOMAML TTT-FastLoRA`)

#### 4.1 Exact Tensor Equations & Mathematical Repairs
1. **`fp32` Householder `DeltaFlow` ($\mathcal{L}_{\text{mem}} = \{10\dots 21\}$ on `0.5B`, $G=2, d_f=64$):**
   $$M_t^{(l,g)} = \lambda_t^{(l,g)} M_{t-1}^{(l,g)}\!\left(I_{d_f} - \beta_t^{(l,g)} \hat{k}_t^{(g)} (\hat{k}_t^{(g)})^\top\right) + \beta_t^{(l,g)} v_t^{(g)} (\hat{k}_t^{(g)})^\top \quad (\text{in }\texttt{fp32})$$
   $$h_t^{\text{out}} = h_t + \text{Attn}_l(h_t) + \gamma_l \odot \!\left(W_{\text{out},l}^{\text{fast}} \big[y_t^{(l,1)} \mathbin{\Vert} y_t^{(l,2)}\big]\right)$$
   Init: $W_{\text{out},l}^{\text{fast}} = 0$, $\gamma_l = 1.0$ (avoids `(0,0)` saddle). Boundedness: $\|I - \beta_t \hat{k}_t \hat{k}_t^\top\|_2 \le 1$ for $\beta_t \in (0, 2) \implies \|M_t\|_F \le \frac{\sup_t \beta_t \|v_t\|_2}{1 - \lambda_{\max}}$.
2. **`EqLoop` ($\mathcal{F}_{\text{core}}$: `L9–L14` on `0.5B`, $m=6$; `L10–L17` on `1.5B`, $m=8$):**
   $$u^{(k)} = \text{RMSNorm}\!\left(z^{(k)} + \eta_{\text{inj}}\tanh(B_{\text{inj}} A_{\text{inj}} h_{\text{in}}) + e_k\right)$$
   $$z^{(k+1)} = z^{(k)} + \alpha_k \mathcal{R}_\phi\!\left(\mathcal{F}_{\text{core}}^{(\text{LoRA})}(u^{(k)}) - z^{(k)}\right), \qquad \|\mathcal{R}_\phi\|_2 \le 0.92, \quad \alpha_k \in (0, 0.85)$$
   - **REPAIR (`K=1` PPL Guarantee):** For calibration prose (or when entropy $H_{\text{logit}} < \tau_{\text{prose}}$ at $k=0$), halt at $K=1$ and **bypass damping**: $z^{(1)} = \tilde{z}^{(1)} = \mathcal{F}_{\text{core}}^{(\text{LoRA})}(u^{(0)})$. With $\eta_{\text{inj}} = 0, E = 0, B_l = 0$, $z^{(1)} \equiv \mathcal{F}_{\text{core}}(h_{\text{in}})$ ($\Delta\text{PPL}_0 = 0.00\%$).
3. **`FOMAML TTT-FastLoRA` (REPAIRED Inner LR & Context Loss):**
   - **REPAIR:** `@polymath`'s unconstrained $\eta_l$ can turn negative in `bf16` and applying NTP to arbitrary prompts degrades calibration PPL. Parameterize $\eta_l = \text{clamp}(\text{softplus}(\tilde{\eta}_l), 0.0, 10^{-2})$ on a dedicated rank-8 `TTT-LoRA` ($B_{\text{ttt},0} = 0$). Define $\mathcal{L}_{\text{ctx}}(x; \theta)$ strictly on detected in-context demonstration output spans (e.g., `arc_rule_induction` 4 examples); when no demonstration spans exist (including calibration prose), $S_{\text{ttt}} = 0 \implies \Delta\text{PPL}_0 = 0.00\%$.
   - Inner update ($s = 1 \dots S_{\text{ttt}} = 3$, `fp32` accumulator): $\theta^{(s)} = \theta^{(s-1)} - \eta_l \odot \nabla_\theta \mathcal{L}_{\text{ctx}}(x; \theta^{(s-1)})$.
   - Outer FOMAML update: $\nabla_{\theta_0} \mathcal{L}_{\text{trace}}(x; \theta^{(S_{\text{ttt}})}) \approx \nabla_\theta \mathcal{L}_{\text{trace}}(x; \theta)\big|_{\theta=\theta^{(S_{\text{ttt}})}}$ (1st-order, zero Hessian-vector product) + 1-step JFB phantom gradient on `EqLoop` ($K_{\text{train}} \sim \mathcal{U}[2, 10]$).

#### 4.2 Mandatory Ablations & Cloud Budget
- **Ablations:** (1) `SFT-Only` (equal FLOPs, $M_t \equiv 0, K=1, S_{\text{ttt}}=0$); (2) `Pure-Hebbian` ($\beta_t \equiv 0$ in `DeltaFlow`); (3) `$K=1$ vs $K=12$` eval sweep; (4) `TTT-Off` ($S_{\text{ttt}}=0$ on `arc_rule_induction`).
- **Cloud Budget (`0.5B`):** `~8.9M` trainable params (`DeltaFlow` `5.5M` + `EqLoop` `2.2M` + `TTT-LoRA` `1.2M`); `~2.8 GiB` peak VRAM ($B=4, C=32$); `~16–18 min` on T4/L4.

---

### 5. Paradigm 3: `NeuroLDPC-3F` (3-Factor Eligibility Traces + LDPC Syndrome Subcircuits)

#### 5.1 Mathematical Audit & Mandatory Repairs
> **Two Ill-Posed Operators Repaired:**
> 1. **Dead Invariant Gradient (`W_inv`):** In `@polymath`'s draft, $h' = h - \eta_{\text{syn}} C_{\text{syn}} \nabla_s \mathcal{E}_{\text{syn}}$ differentiates w.r.t. $s_t$, which has **zero dependence** on $\|W_{\text{inv}} h - b_{\text{inv}}\|_2^2$, rendering $W_{\text{inv}}$ inactive. Also, $C_{\text{syn}} = 0$ + unknown $\eta_{\text{syn}}$ risks a double-zero saddle.
> 2. **1.4 GB Full-Rank Trace & Undefined $\delta y_{l,t}$:** Maintaining $E_l \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ for all 84 linears consumes `1.4 GB` (`0.5B`), and $\delta y_{l,t}$ is undefined without a backward pass.

**Repaired Tensor Formulation:**
1. **Closed-Form LDPC Syndrome & Invariant Corrector ($l \in \{14, 17, 20, 23\}$ on `0.5B`):**
   Let $\tilde{h}_t^{(l)} = \text{RMSNorm}(h_t^{(l)})$, $s_t^{(l)} = \tanh(\tau_{\text{syn}} H_{\text{syn}}^{(l)} \tilde{h}_t^{(l)}) \in (-1, 1)^{m_p}$ ($m_p=64$), and $r_{\text{inv}}^{(l)} = W_{\text{inv}}^{(l)} \tilde{h}_t^{(l)} - b_{\text{inv}}^{(l)} \in \mathbb{R}^{m_{\text{inv}}}$ ($m_{\text{inv}}=32$).
   Closed-form gradients (no `autograd.grad` in `forward()`):
   $$g_{\text{bin}}(s) = 2 s \odot (1 - s^2) \odot (1 - 3 s^2), \qquad \mathcal{E}_{\text{syn}} = \|s \odot (1-s^2)\|_2^2 + \|r_{\text{inv}}^{(l)}\|_2^2$$
   $$h_t^{(l)\,\prime} = h_t^{(l)} - \eta_{\text{syn}}\,\mathbb{I}[\mathcal{E}_{\text{syn}} > \tau_{\text{err}}]\,\Big(C_{\text{syn}}^{(l)} g_{\text{bin}}(s_t^{(l)}) + C_{\text{inv}}^{(l)} r_{\text{inv}}^{(l)}\Big)$$
   Init: $C_{\text{syn}}^{(l)} = 0, C_{\text{inv}}^{(l)} = 0$ with fixed $\eta_{\text{syn}} = 0.1$ ($\Delta\text{PPL}_0 = 0.00\%$), and train $H_{\text{syn}}^{(l)}, W_{\text{inv}}^{(l)}, b_{\text{inv}}^{(l)}$ via auxiliary supervised loss $\mathcal{L}_{\text{inv}} = \|r_{\text{inv}}^{(l)}\|_2^2$ on trace/constraint states so they never stall at step 0.
2. **Low-Rank Node-Perturbation 3-Factor Eligibility Trace (`4.40M` params = `16.8 MiB` `fp32`):**
   During rollout generation, inject small exploratory Rademacher/Gaussian perturbations $\xi_{l,t} \sim \mathcal{N}(0, \sigma_\xi^2 I_r)$ ($\sigma_\xi = 10^{-2}$) into the rank-$r=16$ LoRA bottleneck $z_{l,t} = A_l x_{l,t} + \xi_{l,t}$:
   $$E_{B,l}(t) = \gamma_e E_{B,l}(t-1) + (1 - \gamma_e)\,\Big(\Delta y_{l,t} \xi_{l,t}^\top - (\|\Delta y_{l,t}\|_2^2) B_l\Big) \in \mathbb{R}^{d_{\text{out}} \times r}$$
   $$E_{A,l}(t) = \gamma_e E_{A,l}(t-1) + (1 - \gamma_e)\,\Big(\xi_{l,t} x_{l,t}^\top - (\|\xi_{l,t}\|_2^2) A_l\Big) \in \mathbb{R}^{r \times d_{\text{in}}}$$
   At episode end, modulate by $\delta_R = \hat{A}_i - \lambda_e \bar{\mathcal{E}}_{\text{syn}}$ and project $E_{A,l}$ through Dual-Gram $P_\perp$:
   $$\Delta B_l = \eta_{\text{3F}} \delta_R E_{B,l}(T), \qquad \Delta A_l = \eta_{\text{3F}} \delta_R \big(E_{A,l}(T) - (E_{A,l}(T) U_{l,k}) U_{l,k}^\top\big)$$

- **Mandatory Ablations:** (1) `SFT-Only` (equal FLOPs); (2) `Syndrome-Off` ($C_{\text{syn}} = C_{\text{inv}} \equiv 0$); (3) `Standard GRPO` (no 3F trace).
- **Cloud Budget (`0.5B`):** `~5.1M` params; `~1.8 GiB` peak VRAM (zero rollout BPTT graph!); `~15 min` on T4/P100.

---

### 6. Paradigm 4: `SympSoliton` (Symplectic Phase-Space Memory + Modern Hopfield Readout)

#### 6.1 Exact Tensor Equations & Mandatory Repairs
> **Two Mathematical/Systems Bugs Repaired:**
> 1. **Autograd-in-Forward `autograd.grad`:** Calling `autograd.grad` inside `forward()` across $L-6$ layers breaks `torch.no_grad()` eval and `torch.compile`.
> 2. **Static $(K_{\text{mem}}, V_{\text{mem}})$:** Static parameters cannot store per-prompt dynamic variable bindings (`val_state=0/4`).

**Repaired Tensor Formulation ($d_s = 64$, layers $l \in \{4\dots L-2\}$):**
1. **Closed-Form 2nd-Order Symplectic Leapfrog Integrator:**
   Initialize $(q_t^{(4)}, p_t^{(4)}) = P_{\text{symp}} \text{RMSNorm}(h_t^{(4)}) \in \mathbb{R}^{d_s} \times \mathbb{R}^{d_s}$. Define separable Hamiltonian $H_l(q, p) = V_{\theta,l}(q) + T_{\theta,l}(p)$ with analytical gradients:
   $$f_l(q) = \nabla_q V_{\theta,l}(q) = W_{V,l}^\top \tanh(W_{V,l} q) + \mu_q q, \qquad g_l(p) = \nabla_p T_{\theta,l}(p) = W_{T,l}^\top \tanh(W_{T,l} p) + \mu_p p$$
   Leapfrog step ($\epsilon = 0.25$):
   $$p_t^{(l+1/2)} = p_t^{(l)} - \frac{\epsilon}{2} f_l(q_t^{(l)}), \qquad q_t^{(l+1)} = q_t^{(l)} + \epsilon g_l(p_t^{(l+1/2)}), \qquad p_t^{(l+1)} = p_t^{(l+1/2)} - \frac{\epsilon}{2} f_l(q_t^{(l+1)})$$
   **Liouville Volume-Preservation Proof:** Each sub-step is a triangular shear map with Jacobian $\begin{pmatrix} I & 0 \\ -\frac{\epsilon}{2} \nabla^2 V & I \end{pmatrix}$ or $\begin{pmatrix} I & \epsilon \nabla^2 T \\ 0 & I \end{pmatrix}$, whose determinant is **identically $1.0$** regardless of $W_{V,l}, W_{T,l}$ or `bf16` rounding. Thus phase-space volume is strictly conserved and `L23` norm explosion is prevented.
2. **Causal Dynamic Modern Hopfield Readout (`fp32` Log-Sum-Exp Stabilized):**
   Form causal per-sequence keys/values from past tokens $s \le t$ in the symplectic subspace: $K_{1:t} = [q_1^{(l+1)}, \dots, q_t^{(l+1)}] \in \mathbb{R}^{t \times d_s}$, $V_{1:t} = [p_1^{(l+1)}, \dots, p_t^{(l+1)}] \in \mathbb{R}^{t \times d_s}$, with $\beta_{\text{hop}} = \text{clamp}(\exp(\gamma_{\text{hop}}), 1.0, 32.0)$:
   $$\xi_t^{(l+1)} = \text{softmax}_{\text{fp32}}\!\left(\beta_{\text{hop}}\, \frac{q_t^{(l+1)} K_{1:t}^\top}{\sqrt{d_s}}\right) V_{1:t}, \qquad h_t^{(l+1)} = h_t^{(l)} + W_{\text{symp\_out}}^{(l)} \big[\xi_t^{(l+1)} \mathbin{\Vert} p_t^{(l+1)}\big]$$
   Init: $W_{\text{symp\_out}}^{(l)} = 0 \implies \Delta\text{PPL}_0 = 0.00\%$.

- **Mandatory Ablations:** (1) `SFT-Only` (equal FLOPs); (2) `Non-Symplectic MLP` (unconstrained residual MLP of equal param count); (3) `Soft Hopfield` ($\beta_{\text{hop}} \equiv 1.0$ fixed).
- **Cloud Budget (`0.5B`):** `~3.8M` params (`20 * (2*64^2 + 896*128)`); `~2.3 GiB` peak VRAM; `~15 min` on T4/P100.

---

### 7. Paradigm 5: `SuperOpt-HyperGene` (MCTS Neural Superoptimization + Morphogenetic Hyper-Genome)

#### 7.1 Exact Tensor Equations & Mathematical Repairs
> **Double-Zero Saddle Repaired:** Initializing both $B_l^{(m)} = 0$ and $g_{l,m}(s_x) = 0$ creates a `(0,0)` saddle where $\nabla_{B_l} \Delta W_l = \nabla_{g_{l,m}} \Delta W_l = 0$.

1. **Phase A (Cloud MCTS + Progressive Internalization):**
   On disjoint `train` seeds ($d \in [2, 12]$), run $b=4$, $32$-rollout MCTS to find minimal-token verified traces $\tau^*$. Train with progressive compression loss ($25\% \to 50\% \to 75\%$ redundant-token drop) + calibration KL.
2. **Phase B (Morphogenetic Hyper-Genome $G_\psi(s_x)$, REPAIRED):**
   Pool prompt structural signature at $L_{\text{mid}}$ (`L8` on `0.5B`, `L10` on `1.5B`):
   $$s_x = \frac{1}{T_p} \sum_{t=1}^{T_p} \text{RMSNorm}(h_t^{(L_{\text{mid}})}) \in \mathbb{R}^H$$
   With $K_{\text{basis}} = 4$ rank-$r=16$ LoRA bases $(B_l^{(m)}, A_l^{(m)})$ (`B_l^(m) = 0` init, `A_l^(m) ~ Kaiming`), define:
   $$\pi(s_x) = \text{softmax}(W_{\text{route}} s_x) \in \Delta^{K_{\text{basis}}-1}, \qquad g_{l,m}(s_x) = \mathbf{1}_r + \tanh\!\left(\text{MLP}_\psi^{(l,m)}(s_x)\right) \in (0, 2)^r$$
   $$\Delta W_l(x) = \frac{\alpha}{r} \sum_{m=1}^{K_{\text{basis}}} \pi_m(s_x)\, B_l^{(m)} \text{diag}\!\big(g_{l,m}(s_x)\big) A_l^{(m)}$$
   **Step-0 PPL & Non-Zero Gradient Proof:** Zero-initialize the final linear layer of $\text{MLP}_\psi$ so $g_{l,m}(s_x) \equiv \mathbf{1}_r$ at step 0, while $B_l^{(m)} = 0$. Then $\Delta W_l(x) \equiv 0$ ($\Delta\text{PPL}_0 = 0.00\%$), AND $\nabla_{B_l^{(m)}} \Delta W_l \propto \pi_m(s_x) \mathbf{1}_r^\top A_l^{(m)} \ne 0$ immediately!

- **Mandatory Ablations:** (1) `SFT-Only` (equal FLOPs, static rank-16 LoRA, no MCTS); (2) `Static Mean-Gate` ($\pi_m(s_x) \equiv \frac{1}{4}$, $g_{l,m} \equiv \mathbf{1}_r$).
- **Cloud Budget (`0.5B`):** `~17.6M` LoRA basis params ($4 \times 4.4\text{M}$) + `~2.5M` $G_\psi$ = `20.1M` params (`~322 MiB` GPU AdamW); `~4.8 GiB` peak VRAM; `~5 min` MCTS + `~14 min` train on L4/2×T4.

---

### 8. Paradigm 6: `TropiPC-Graft` (Tropical SwiGLU Surgery + Causal-Traced Grafting + Predictive Coding)

#### 8.1 Mathematical Audit & Mandatory Repairs
> **Two Mathematical Bugs Repaired:**
> 1. **Singularity & Inactive-Neuron Collapse in $\mathcal{L}_{\text{trop}}$:** $\exp(-|\text{Gate}_\beta(x)_j|/\tau)$ is non-differentiable at $0$ and pushes *inactive* neurons ($z_j < 0, \text{SiLU}(z_j) \approx 0$) away from $0$, destroying SwiGLU sparsity.
> 2. **Autograd-in-Forward in Predictive Coding Loop:** Replaced with closed-form linear predictor gradient (no `autograd.grad` in `forward()`).

**Repaired Tensor Formulation:**
1. **Smooth Binary-Gate Tropical Regularizer ($\beta_{\text{trop}}: 1.0 \to 4.0$):**
   $$p_{l,j}(x) = \sigma\!\left(\beta_{\text{trop}} (W_{\text{gate},l} x)_j\right), \qquad \text{Gate}_\beta(x) = p_l(x) \odot (W_{\text{gate},l} x)$$
   $$\mathcal{L}_{\text{trop}} = \lambda_{\text{trop}} \mathbb{E}\!\left[\sum_{l,j} 4\, p_{l,j}(x)\big(1 - p_{l,j}(x)\big)\right]$$
   $C^\infty$ smooth, bounded in $[0, 1]$, zero for both crisp-off ($p_{l,j} \to 0$) and crisp-on ($p_{l,j} \to 1$), peaking at the ambiguous $0$-hyperplane ($p_{l,j} = 0.5$).
2. **Causal-Traced Functional Grafting (`1.5B -> 0.5B`):**
   Using top-25% causal-traced layers $\mathcal{L}_{\text{causal}}$ from RL-trained `1.5B`, learn linear projections $P_l \in \mathbb{R}^{H_S \times H_T}$ jointly with `0.5B` LoRA via:
   $$\mathcal{L}_{\text{graft}} = \sum_{l \in \mathcal{L}_{\text{causal}}} \left(1 - \cos\!\left(\tilde{h}_l^{(S)},\, P_l h_l^{(T)}\right)\right) + \mathcal{L}_{\text{KL}}^{\text{chunked}}\!\left(\pi_T \,\|\, \pi_S\right)$$
   followed by Dual-Gram $A_l P_\perp$ consolidation.
3. **Closed-Form Predictive-Coding Loop (`L20 <-> L23`, $T_{\text{pc}} = 3$):**
   With $g_{\text{pred}}(h_{23}) = W_{\text{pc}} \text{RMSNorm}(h_{23})$ and fixed $\eta_{\text{pc}} = 0.1$, compute $e_{\text{pc}}^{(t)} = W_{\text{pc}} \text{RMSNorm}(h_{23}^{(t)}) - h_{20}$ and update via zero-init $C_{\text{pc}} \in \mathbb{R}^{H \times H}$ ($C_{\text{pc}} = 0$ at step 0 $\implies \Delta\text{PPL}_0 = 0.00\%$):
   $$h_{23}^{(t+1)} = h_{23}^{(t)} - \eta_{\text{pc}} C_{\text{pc}} W_{\text{pc}}^\top e_{\text{pc}}^{(t)}$$
   Train $W_{\text{pc}}$ with direct auxiliary MSE $\mathcal{L}_{\text{pc\_aux}} = \|W_{\text{pc}} \text{RMSNorm}(h_{23}^{(0)}) - h_{20}\|_2^2$ so $W_{\text{pc}}$ learns immediately even while $C_{\text{pc}} = 0$.

- **Mandatory Ablations:** (1) `SFT-Only` on `0.5B` (equal FLOPs); (2) `Linear OT/CCA Graft` (`rosetta` baseline); (3) `PC-Loop Off` ($T_{\text{pc}} = 0$).
- **Cloud Budget (`1.5B` teacher + `0.5B` student on `24 GB` L4/A10G):** `1.5B` eval (`2.88 GiB`) + `0.5B` train (`1.93 GiB`) + `P_l` (`4.2M` params) $\approx$ `5.5 GiB` peak VRAM; `~18 min` total.

