# Phase 1 Plateau Autopsy & Frontier Blind-Spot Dossier

**Hardware Target:** 1x NVIDIA RTX 3050 Laptop GPU (4 GB VRAM, Ampere `sm_86`, native `bfloat16`), peak VRAM `<= 3.6 GB`, host RAM `<= 8 GB`.  
**Models:** `Qwen/Qwen2.5-0.5B-Instruct` (`models/base`) & `Qwen/Qwen2.5-1.5B-Instruct` (`models/base_1.5b`).  
**Scope:** Mechanistic root-cause analysis of the 94 (0.5B) + 20 (1.5B) static perturbation runs and hardware-filtered frontier blind-spot map for 5–10x effective intelligence leaps.

---

## 1. Exact Model Dimensions & VRAM Headroom

Computed directly from `models/base/config.json` and `models/base_1.5b/config.json` (`tie_word_embeddings=true`, `bfloat16`, Qwen2 biases on `q_proj`/`k_proj`/`v_proj` only):

| Spec / Metric | `Qwen2.5-0.5B-Instruct` (`models/base`) | `Qwen2.5-1.5B-Instruct` (`models/base_1.5b`) |
| --- | --- | --- |
| `num_hidden_layers` ($L$) | `24` | `28` |
| `hidden_size` ($H$) | `896` | `1536` |
| `intermediate_size` ($I$, SwiGLU) | `4864` ($5.43\times H$) | `8960` ($5.83\times H$) |
| `num_attention_heads` ($n_q$) | `14` ($d_{\text{head}} = 64$) | `12` ($d_{\text{head}} = 128$) |
| `num_key_value_heads` ($n_{kv}$) | `2` (7:1 GQA, $d_{kv} = 128$) | `2` (6:1 GQA, $d_{kv} = 256$) |
| `vocab_size` ($V$) | `151,936` (tied LM head) | `151,936` (tied LM head) |
| `max_position_embeddings` / `rope_theta` | `32,768` / `1e6` | `32,768` / `1e6` |
| `rms_norm_eps` | `1e-6` | `1e-6` |
| Embedding Params ($V \cdot H$) | `136,134,656` (27.6%) | `233,373,696` (15.1%) |
| Per-Layer Params ($q,k,v,o + 3HI + 2H$) | `14,912,384` | `46,797,824` |
| **Total Parameters** | **`494,032,768` (494.03M)** | **`1,543,714,304` (1,543.71M)** |
| **`bfloat16` Weight Footprint** | **`0.9202 GiB` (`0.988 GB`)** | **`2.8754 GiB` (`3.087 GB`)** |
| KV Cache / Token (`2 * L * n_kv * d_head * 2B`) | `12,288 B` (`12 KiB/tok`; `48 MiB` @ 4k) | `28,672 B` (`28 KiB/tok`; `112 MiB` @ 4k) |
| **Headroom Below `3.6 GB` (`3.353 GiB`) Limit** | **`~2.43 GiB` (`~2.61 GB`)** | **`~0.48 GiB` (`~0.51 GB`)** |

> **Hardware Bottleneck Implication:** On `1.5B`, `bfloat16` weights alone consume `~3.09 GB` (`2.88 GiB`), leaving only `~510 MB` before hitting `3.6 GB`. Standard AdamW (`+18.5 GB` fp32 master + momentum/variance) and duplicated-layer expansion on disk (`exp19/20`, pushing weights to `~3.31 GB`) are structurally starved. Any `1.5B` learning or test-time scaling mechanism **must** use zero-extra-weight tying, forward-only subspace evolution, or tiny rank-`r` CPU-offloaded adapters.

---

## 2. Why Static Zero-SGD Perturbations Plateaued (~1.5–2.5x, `val_state = 0/4`)

### 2.1 Observed Optimization Trajectory (`experiments.jsonl` & `tracks/qwen1_5b/experiments.jsonl`)

- **`0.5B` (94 non-baseline runs across 34 transforms; 6 aborted, 6 promoted):**
  - Baseline: `PPL=20.2201`, `Stage1=3/8`, `Dev=4/24 (16.7%)` [`math=1/6, logic=3/6, state=0/6, inst=0/6`], `Val=2/16 (12.5%)` [`math=0/4, logic=1/4, state=0/4, inst=1/4`].
  - Promoted chain: `exp01` (`spectral_qk_surgery`, `Dev=5/24`, `Val=4/16`) $\to$ `exp55` (`kuramoto_head_sync`, `6/24`, `4/16`) $\to$ `exp57` (`lateral_inhibition_surgery`, `7/24`, `4/16`) $\to$ `exp62` (`procrustes_polar_impedance`, `7/24`, `5/16`) $\to$ `exp69` (`hodge_laplacian_head_flow`, `8/24`, `5/16`, `PPL=21.9411`) $\to$ `exp73` (`cayley_swiglu_coupling`, `7/24`, `5/16`, `PPL=21.4642`).
  - **Hard Ceiling:** Max `Val` across all 94 runs was **`5/16` (`31.25%`, 2.5x)**; max `Dev` was **`8/24` (`33.3%`, 2.0x)**; `val_state` was **`0/4`** for every promoted checkpoint (reaching `1/4` only once, in `exp22_sft_sweetspot_075`, where `Val=4/16` and `Dev=3/24`).
- **`1.5B` (20 non-baseline runs across 10 transforms; 0 aborted, 1 promoted):**
  - Baseline: `PPL=13.0153`, `Stage1=3/8`, `Dev=11/24 (45.8%)` [`math=5/6, logic=4/6, state=1/6, inst=1/6`], `Val=5/16 (31.25%)` [`math=1/4, logic=3/4, state=0/4, inst=1/4`].
  - Promoted (`exp18_1p5b_vocab_manifold_l20_25_sharp_base`, `vocab_manifold_surgery`): `PPL=13.0808`, `Stage1=5/8`, `Dev=13/24 (54.2%)` [`math=4/6, logic=5/6, state=2/6, inst=2/6`], `Val=8/16 (50.0%, 1.6x)` [`math=2/4, logic=4/4, state=0/4, inst=2/4`].
  - **Hard Ceiling:** `1.5B` base (`Val=5/16`) already equals the ceiling of all 94 static edits on `0.5B`. Even `exp18` (`Val=8/16`) remains stuck at **`val_state = 0/4`** (`1/4` appeared only in `exp04/10/19`, all rejected for `Dev` regression).

### 2.2 Five Mechanistic Root Causes of the Plateau

1. **Basin-Preserving Trust Region (`||ΔW||/||W|| <= 0.15`, `PPL <= 1.10 * base`):**  
   Surviving transforms typically shifted weights by `rel_delta_norm ~ 0.01–0.05` (capped at `0.15`). Larger perturbations (`exp03/04` `orthogonal_coder_inject` at `max_rel_norm=0.35`, `exp09` `slerp_spectral_fusion`) spiked `PPL` to `28.01–104.94` and aborted. Within a `<=15%` norm ball around frozen pretrained weights, spectral/Lie/ZCA edits only **re-balance existing readout probabilities** (suppressing ```` ```json ```` fences or damping top-1 shortcut modes) — they cannot create absent multi-step compositional circuits.
2. **Zero Verifier / Trajectory Credit Assignment:**  
   All 94+20 runs optimized unsupervised weight-space geometry (SVD power laws, Cayley/Procrustes frames, Sinkhorn, Kuramoto, Hodge curl, unembedding projection) with **zero multi-token rollout loss**. Even closed-form cross-scale optimal transport (`rosetta_scale_distill`, `exp92–94`) hit `Val <= 4/16` because `diagnostics/rosetta_bridge_report.json` reveals the teacher-student linear bridge cannot span reasoning subspaces:
   - Shared-vocab Ridge $R^2$ (`1.5B -> 0.5B`) is only `0.4519` (uncentered) / `0.3524` (centered); centered Procrustes $R^2 = 0.3057$.
   - Centered CCA mean correlation across all 896 student dims is `0.5442` (`top64=0.8801`, `bottom128=0.2866`; only `512/896` dims have $\rho > 0.5$).
   - Bilinear operator alignment collapses in deep reasoning layers: `cos_M_du` drops from `0.633` (`L04`) to `0.061` (`L20`), `mean=0.3548` (`late_L18_23=0.1727`), and attention OV alignment `cos_M_ov` averages `0.0264` (`0.0573` late). `1.5B`'s circuits reside in nonlinearly coupled, low-CCA subspaces unreachable by static linear transport.
3. **Untrained Depth Duplication Causes Distribution Drift (`exp05/10/11/16` on 0.5B; `exp19/20` on 1.5B):**  
   Inserting damped layer copies (`24->28/29L` or `28->30L`) without weight-tied training, step embeddings, or RMSNorm re-calibration caused `Val` to fall from `5/16 -> 0/16–3/16` (`0.5B`) and `8/16 -> 4/16–6/16` (`1.5B`). Frozen layers expect single-pass residual norms and phases.
4. **Full-Rank MLP Saturation vs. GQA Attention Bottleneck (`baseline_probe.json`):**  
   In both models, MLP matrices already operate near full effective rank (`down/gate/up_proj` normalized effective rank = `0.940–0.959` on `0.5B`; `0.944–0.958` on `1.5B`). Spectral flattening (`blueprint_spectral_match`, `wavelet_error_correction`, `thermo_gibbs_anneal`, `rate_distortion_layernorm_eq`) perturbs high-entropy noise directions with negligible functional leverage.
5. **Global Static Edits Induce Category Zero-Sum Trade-offs:**  
   Because a static global `ΔW` shifts every prompt identically, gains on one prompt attractor break another (e.g., `0.5B exp50` reached `Dev=8/24` with `Val=2/16`, while `exp60` reached `Val=5/16` with `Dev=4/24`; `1.5B exp18` gained `3` Dev items while losing `dev_math_6`).

---

## 3. Exact Failure Taxonomy & Architectural Bottlenecks (Capping Depth 5–20)

Comparing `diagnostics/baseline_dev_traces.json` vs `diagnostics/best_dev_traces.json` (`0.5B`: 4 still pass, **3 gained** [`dev_logic_1`, `dev_state_2`, `dev_inst_1`], 17 still fail) and `tracks/qwen1_5b/diagnostics/` (`1.5B`: 10 still pass, **3 gained** [`dev_logic_3`, `dev_state_6`, `dev_inst_1`], **1 lost** [`dev_math_6`], 10 still fail):

| Bottleneck / Failure Mode | Quantitative Evidence (`Dev` Traces & Forward Probes) | Why Static Weights Cannot Break Depth 5–20 |
| --- | --- | --- |
| **1. Finite KV / Residual State Capacity & Swap Aliasing** | `0.5B exp73` fails `5/6` state (`val_state=0/4`); `1.5B exp18` fails `4/6` state (`val_state=0/4`). Both fail `dev_state_1` (`a=4,b=7` swap $\to$ `a=10,b=14` / `a=7,b=14`), `dev_state_3` (`(4,-1)` / `(8,-2)` vs `(5,3)`), `dev_state_4` (`$45` / `$14` vs `$20`), `dev_state_5` (3-cup swap $\to$ `1=Green,2=Red,3=Blue` in *both* models!). | `n_kv_heads = 2` (`kv_dim = 128` on 0.5B, `256` on 1.5B); `k_proj` effective rank drops to `63.6/128` (`0.5B`). Standard causal attention has **no in-place erase/overwrite slot**—reassigned variables collide via linear superposition in the residual stream and small KV cache. |
| **2. Premature Attractor Collapse & Fixed Serial Depth** | `0.5B exp73` emits wrong answers in `9–21` tokens on `dev_math_1,2,4,5` and `dev_state_3,6`; `1.5B exp18` jumps straight to `#### 18` in `12` tok (`dev_math_4`) and `5` tok (`dev_math_6`). Forward probes: `0.5B` `logit_lens_top1_prob` spikes to `0.57` at `L11` and `0.69` at `L23`, `mlp_kurtosis` spikes to `289.6` (`435.9` in `exp73`) at `L21`, `residual_last_norm` explodes `113x` (`0.58 -> 65.5` @ `L23`, `299.15` post-L23); `1.5B` `logit_lens_entropy` peaks at `L16` (`8.18`) then collapses monotonically (`4.78` @ `L20` $\to$ `1.42` @ `L26`), `mlp_kurtosis` peaks `1630.7` (`L5`) & `293.5` (`L27`). | A single forward pass has fixed $O(24)$ / $O(28)$ serial layers; without latent recurrence or trained multi-step CoT, depth-5..20 chains collapse into shallow heuristic attractors before committing intermediate bindings. On `0.5B base`, passed items had `+1.49` higher `logit_lens_entropy` at `L22` and `-47.77` lower `mlp_kurtosis` at `L17` than failed items. |
| **3. Subword & Instruction-Constraint Blindness** | Both models fail `dev_inst_2` (`pear, fig, apple, plum` $\le 4$ letters: `0.5B` $\to$ `pea, plum`; `1.5B` $\to$ `APPLE, FIG`), `dev_inst_4` (exact 6 words: `0.5B` emits 8, `1.5B` emits 2), `dev_inst_5` (fails alphabetical key sort, outputs `port, host, mode`), `dev_inst_6` (both violate no-`e` lipogram). | BPE tokens obscure character counts/letters (`apple` = 1 token), and greedy 1-pass decoding lacks lookahead, verification, or constraint-rejection loops. Only shallow surface reflexes (`dev_inst_1` ```` ```json ```` fence) yielded to unembedding surgery. |
| **4. Autoregressive Length Budget & Error Compounding** | `MAX_NEW_TOKENS_DEV = 128` (`config.py`). When models attempt step-by-step derivations (`0.5B base dev_math_1`; `1.5B base dev_math_4,5`, `dev_logic_4`), 1/24 (`0.5B`) and 3/24 (`1.5B`) hit `128` tokens mid-proof and fail extraction. | Long verbal CoT under `128`-token caps truncates, while unverified CoT decays as $p^d$ across $d=5..20$ hops. Latent thinking compresses $k$ hops per generated token. |

---

## 4. Frontier SOTA Blind Spots (Filtered for `<= 3.6 GB` VRAM on RTX 3050 `sm_86`)

Every static perturbation family already tested here left **four high-leverage, orthogonal frontiers** completely unexploited, plus viable cross-paradigm combinations:

| Frontier Area | Unexploited Mechanism (vs. Prior 94+20 Runs) | RTX 3050 `4 GB` / `<= 3.6 GB` VRAM Viability | High-Leverage Combination |
| --- | --- | --- | --- |
| **1. Fast Weights / Gated DeltaNet Memory** | Adds a per-sequence **mutable associative matrix** $S_t \in \mathbb{R}^{d_k \times d_v}$ with delta-rule erase-and-write: $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$. Directly cures variable-overwrite/swap aliasing (`val_state = 0/4`) beyond the `n_kv_heads = 2` bottleneck. | **HIGH (0.5B & 1.5B):** A low-rank gated-delta side-module ($d_k = 64..128$ across 6–12 layers) adds `< 8 MB` state and `< 30 MB` adapter weights in `bfloat16`; zero-init output gate guarantees `0%` baseline PPL hit. | **+ Verifier RLVR:** Train the delta write/erase gates end-to-end on variable-swap & state-machine tasks (`d=3..20`). |
| **2. Test-Time Training (TTT) / Per-Prompt Fast-LoRA** | Replaces static prompt-invariant `ΔW` with **inference-time weight adaptation** (`W -> W + ΔW_fast(context)`): 1–4 inner gradient steps (or learned TTT-Linear head state) on prompt self-consistency / next-token loss before answering. | **CONDITIONAL / VIABLE:** Full-model TTT is OOM on `1.5B`. **Viable:** Rank `r=8..16` TTT-LoRA on 4–8 mid/late layers or per-head `64x64` / `128x128` TTT-Linear (`< 1 MB` state, `~150–300 MB` inner activation peak on `1.5B` with `no_grad` outer). | **+ Hypernetwork Init:** Meta-learn the TTT initialization or inner LR (`alpha`) via RLVR so 1–2 test-time steps adapt cleanly. |
| **3. Weight-Tied Latent Recurrent Depth / Contractive DEQ** | Loops a shared core block ($k=2..6$ layers) for $T=4..16$ continuous latent iterations per token with step embeddings $e_t$ and gated contraction, multiplying serial depth $5\text{–}10\times$ with **zero extra weight bytes** (curing `exp19/20` distribution drift & `3.31 GB` weight bloat). | **HIGH (0.5B & 1.5B):** Weight-tying adds **0 bytes** to `1.5B` (`2.88 GiB` unchanged). Training uses **truncated BPTT** (backprop last 1–2 iterations, `no_grad` on first $T-2$) or **1-step DEQ phantom gradient**, keeping activation peak `~200–350 MB` (`<= 3.3 GB` total on `1.5B`). | **+ Adaptive Halting / Entropy Gate:** Halt early on fluent prose (`PPL <= 1.05x`), iterate deeper on high-entropy reasoning tokens. |
| **4. Verifier-Driven RLVR (GRPO) & Forward-Only Subspace Evolution** | Uses deterministic procedural verifiers (`d=2..20` state/logic/algo/constraints) to synthesize **missing algorithmic circuits** and break premature `####` short-circuiting. Reference KL computed via `disable_adapter()` (zero duplicate ref model in VRAM). | **0.5B:** Full LoRA-GRPO (`r=16..32`, grad ckpt, micro-batch 1) fits in `~2.2–2.8 GB` VRAM. **1.5B:** Backprop GRPO requires CPU-offloaded activations/optimizer (`<= 3.4 GB`), OR **forward-only Zeroth-Order / Low-Rank Subspace Evolution (MeZO / GRPO-ES)** uses **zero backward graph** (`~3.1 GB` peak = inference). | **+ Curriculum Depth Scaling:** Train on verifiable procedural tasks (`d=3 -> 20`) + PPL/KL regularization (`<= 5%` PPL cap). |
| **5. Context-Conditioned Hyper-Adapters** | Small hypernetwork (`1–5M` params) maps prompt summary $h_{\text{prompt}}$ to per-query SVD/LoRA scales $z \in \mathbb{R}^{L \times r}$, routing between symbolic, state, and constraint modes per sample instead of one static global `ΔW`. | **HIGH (0.5B & 1.5B):** `< 15 MB` params/activations; eliminates category zero-sum trade-offs without enlarging `1.5B` base weights. | **+ Mechanistic Circuit Grafting:** Pre-seed basis vectors $U, V$ with causal-traced reasoning directions or RLVR-discovered subcircuits. |
| **6. Causal-Traced Mechanistic Circuit Grafting** | Replaces blind global OT (`rosetta_scale_distill`) with activation/attribution patching on verifiable state/math tasks to isolate sparse algorithmic heads/MLPs and graft them into a zero-init residual branch. | **0.5B:** `< 2.5 GB` for attribution patching. **1.5B:** Requires layer-chunked CPU offload. *Caveat:* Static grafting alone still hits the fixed-depth (`L=24/28`) & `n_kv=2` ceilings unless paired with Recurrence, Fast Weights, or RLVR. | **Best as Consolidation Step:** Graft RLVR-discovered `0.5B` or procedural circuits into `1.5B` orthogonal subspaces. |

---

## 5. Actionable Takeaways for `@theorist` & `@architect`

1. **Kill Static Perturbations of Frozen Weights:** Any proposal modifying only static frozen `W` by `||ΔW|| <= 0.15` without dynamic state, recurrent computation, or verifier-driven rollout training is empirically bounded to `<= 2.5x` (`Val <= 5/16` on 0.5B, `8/16` on 1.5B, `val_state = 0/4`).
2. **1.5B Memory Rule (`~510 MB` Margin):** Never duplicate layers on disk (`exp19/20` hit `~3.31 GB`) and never store a second reference model or fp32 Adam states on GPU. On `1.5B`, choose weight-tied recurrence (`0` extra weight bytes), tiny `< 15 MB` fast-weight/delta state, CPU-offloaded LoRA gradients, or **forward-only subspace evolution / GRPO-ES** (`~3.1 GB` peak).
3. **Target the Two Hardest Bottlenecks Together:** (a) **Mutable associative memory** (delta-rule erase/write) to break `val_state = 0/4` across `n_kv_heads = 2`, and (b) **Latent depth + Verifier RLVR** to break premature `L17/L22` attractor collapse and scale reasoning from depth `~2` to depth `10–20` within `128` generated tokens.
