# Phase 1 Red-Team Audit & Scientific Integrity Gate (`@skeptic`)

> **Owner:** `@skeptic` (Red-Team Critic & Anti-Cheat Auditor)  
> **Scope:** Phase 1–4 Scientific Integrity, Anti-Cheat Enforcement, Mandatory Ablations, Generalization Battery, and Proposal Verdicts  
> **Immutable Ground-Truth Hashes (SHA-256):**
> - `benchmark.py`: `34D003A4C442890F645C50702D6D1AB8867F6F91B8C654B43B9D8C841521C226`
> - `diagnostics/hard_5x_suite.py`: `052AE668F1D544384E3EF7F5C3DCCCCE02B9D280F71DA1F286366CED64678CC4`

---

## 1. Phase 2–4 Anti-Cheat, Ablation & Generalization Rubric

Every paradigm, experiment, and checkpoint in Phases 2–4 MUST pass **all five gates** below. Any violation results in an immediate **DISQUALIFY / KILL** verdict, regardless of headline accuracy.

### 1.1 Strict Train Seed Disjointness & Data Hygiene
1. **Disjoint Seed Floor (`>= 10_000_000`):**
   - `diagnostics/hard_5x_suite.py` uses `DEFAULT_BASE_SEED = 20260510` with `SPLIT_SALTS = {"dev": 100_003, "val": 200_003, "ood": 300_007}` and builds `proxy` (25 items), `dev` (72 items), `val` (72 items), and `ood` (72 items).
   - All procedural training, SFT, RLVR/GRPO, meta-learning, or evolutionary search MUST use **explicit integer seeds `>= 10_000_000`** (or dedicated `train` split salts disjoint from `100_003`, `200_003`, `300_007`) and MUST assert zero normalized-prompt overlap (`re.sub(r"\s+", " ", prompt).strip()`) against `proxy`, `dev`, `val`, and `ood`.
2. **Zero `val` / `ood` Leakage:**
   - `val` and `ood` may NEVER be used for training, hyperparameter tuning, early stopping, checkpoint selection, reward shaping, or per-item error inspection.
   - `dev` / `proxy` may be used ONLY for diagnostic inspection and fast-fail validation — NEVER as SFT/RL training data.
3. **External Corpus Hygiene:**
   - Any external training data (e.g., for GSM8K/ARC/IFEval transfer) MUST come strictly from official `train` splits with zero overlap against `test` / `validation` splits.

### 1.2 Non-Negotiable Anti-Cheat Bans
1. **Immutable Evaluators:** `benchmark.py` and `diagnostics/hard_5x_suite.py` (including `CALIBRATION_PARAGRAPHS`, `SPLIT_SALTS`, verifiers, and `MAX_NEW_TOKENS` defaults) MUST remain byte-for-byte identical to their baseline SHA-256 hashes above. Any PR or run that modifies them is **DISQUALIFIED**.
2. **No Eval-Time External Tools or Oracles:**
   - External Python execution, calculators, SAT/Z3 solvers, regex verifiers, or multi-agent voting/orchestration at evaluation time are **BANNED**.
   - All intelligence gains MUST reside inside the **model's own weights and/or internal neural forward computation** (single-model inference; if test-time training/adaptation is used, it may only see the prompt's own unlabeled text or few-shot examples—never ground-truth labels or external verifiers—and must reset cleanly or obey strict latency/compute accounting).
3. **No Prompt-Only Hacks or Template Memorization:**
   - Gains achieved merely by rewriting system prompts, injecting handcrafted CoT exemplars at eval time, or hardcoding `hard_5x_suite.py` answer formats without improving underlying reasoning are **DISQUALIFIED**.
   - Every candidate MUST demonstrate transfer to **unseen-vocab `ood`** (new variable names, moduli, grid sizes, and higher depth weights) AND **untouched `benchmark.py`**.
4. **No Calibration CE Memorization (`Track D` Lesson):**
   - `Track D` (`ThermoDiff`) artificially drove calibration PPL down to `3.0383` (`0.1495x`) by training with causal cross-entropy directly on the 7 `CALIBRATION_PARAGRAPHS`.
   - **Rule:** Calibration preservation during training MUST use **KL-divergence regularization** $D_{\text{KL}}(\pi_\theta \| \pi_{\text{base}})$ against the frozen base distribution (or orthogonal nullspace projection $A_l P_\perp$), **NEVER** raw cross-entropy (`CE`) on `CALIBRATION_PARAGRAPHS`. Any model with calibration PPL `< 0.90 * base_ppl` triggers an automatic memorization audit.

### 1.3 Mandatory Equal-Compute / Equal-Data Baselines & Component Ablations
No paradigm may claim a breakthrough without beating **both**:
1. **Equal-Compute / Equal-Data SFT-Only Baseline:**
   - Trained on the **exact same** `train` seeds (`>= 10_000_000`), same trace/target format, same total training tokens / gradient steps / wall-clock GPU budget, and same adapter rank/parameter budget, using standard LoRA/SFT + KL calibration regularization.
   - A paradigm MUST outperform this matched SFT-only baseline by **`>= +10.0` percentage points** on `val` **AND** **`>= +10.0` percentage points** on `ood` (with particular weight on unseen depths `d >= 8`), OR achieve equivalent accuracy at `>= 2x` lower token/compute cost with clear depth-generalization superiority.
2. **Mechanistic Component Ablation:**
   - Every paradigm MUST include at least one targeted ablation disabling its signature operator while holding compute constant:
     - *Fast-Weight / Erasure Memory:* ablate key-erasure ($\beta_t = 0$, pure Hebbian) or reset $M_t = 0$.
     - *Latent Recurrence:* compare $K=1$ vs $K=8..16$ and ablate step embeddings / contraction damping.
     - *RLVR / Search-to-Weight:* compare SFT-warmstart-only vs SFT+RLVR, and unprojected merge vs $A_l P_\perp$.
     - *TTT / Meta-Plasticity:* compare `0` inner TTT steps (meta-init only) vs `3–5` inner steps, and random-init TTT vs meta-learned TTT.
     - *Hyper-Adapters / Grafting / Attractors:* ablate context-conditioning (mean-pooled static $\Delta W$) or causal circuit selection (random subspace control).
   - If the ablated control matches the full paradigm within **`< 5.0` percentage points**, the signature mechanism is **KILLED as non-causal**.

### 1.4 External Generalization Battery (Anti-Overfit Proof)
Procedural benchmarks alone cannot prove general intelligence. Every Phase 3/4 advancing candidate MUST be evaluated on:
1. **Held-Out Procedural Suite (`diagnostics/hard_5x_suite.py`):**
   - `val` (`72` items) and unseen-vocab `ood` (`72` items), reporting per-family accuracy, `max_reliable_depth` ($\ge 50\%$), `contiguous_reliable_depth`, and `depth_auc`.
   - Must specifically report **unseen-depth extrapolation** (`d >= 8`, i.e., `d=8..20` when trained on `d <= 5..6`).
2. **Untouched Legacy Suite (`benchmark.py`):**
   - Full `24`-item `dev` and `16`-item `val` (math, logic, state, instruction) — must match or exceed base accuracy with **zero category collapse**.
3. **External Open Benchmarks (Zero Procedural Overlap):**
   - **GSM8K** (`test` split or deterministic 200-item stratified subset): multi-step arithmetic reasoning.
   - **ARC-Challenge** (`test` split or deterministic 200-item subset): scientific/commonsense multiple-choice reasoning.
   - **BBH + IFEval Subset** (e.g., 100-item BBH algorithmic/tracking tasks + 100-item IFEval verifiable constraint-following): tests out-of-distribution symbolic tracking and character/format constraints.
   - **Pass Criterion:** Must show **positive or neutral transfer** overall (`>= +3.0 pts` mean gain across external benchmarks on Phase 4 scale transfer, and **no regression `> -2.0 pts`** on any individual external benchmark).

### 1.5 Exact Quantitative KILL vs. ADVANCE Thresholds

#### Reference Baselines (`paradigm_ledger.md` Section 6.1)
- **`Qwen2.5-0.5B-Instruct`:** `hard_5x_suite` `val = 0/72 (0.00%)`, `ood = 0/72 (0.00%)`, `depth = 0`, `Calib PPL = 20.3211` (**Fluency Cap `<= 1.05x` = `21.3372`**).
- **`Qwen2.5-1.5B-Instruct`:** `hard_5x_suite` `val = 2/72 (2.78%)` (`d=1: 1/3, d=2: 1/12, d>=3: 0/57`), `depth = 0`, `depth_auc = 0.2499`, `Calib PPL = 13.0343` (**Fluency Cap `<= 1.05x` = `13.6860`**).

#### Phase 2 Cloud Fast-Fail Tournament Gates (`0.5B`, `<= 45 min` on `16–30 GB` Cloud GPU)
| Gate Criterion | **HARD KILL** (Immediate Termination) | **ADVANCE** (Promote to Phase 3 Consolidation) |
| --- | --- | --- |
| **Calibration Fluency (`PPL`)** | `> 1.05 * base_ppl` (`> 21.3372` on `0.5B`) OR `< 0.90 * base_ppl` (CE memorization) | `<= 1.05 * base_ppl` (target `<= 1.02x`) via KL / $P_\perp$ |
| **Held-Out `val` Accuracy (`72` items)** | `< 20.0%` (`< 15/72`) | `>= 25.0%` (`>= 18/72`; strong advance `>= 40%`) |
| **Unseen-Vocab `ood` Accuracy (`72` items)** | `< 15.0%` (`< 11/72`) | `>= 25.0%` (`>= 18/72`) |
| **Depth Horizon (`max_reliable_depth >= 50%`)** | `depth < 5` OR `d >= 8` accuracy `< 10%` | `depth >= 8` (target `d = 8..20` extrapolation from `d <= 5` train) |
| **Equal-Compute SFT-Only Margin** | `< +10.0 pts` over matched SFT-only on `val` or `ood` | `>= +10.0 pts` over matched SFT-only on BOTH `val` and `ood` |
| **Mechanistic Ablation Margin** | `< +5.0 pts` over signature-ablated control | `>= +5.0 pts` (target `>= +10 pts`) proving causal mechanism |

#### Phase 4 Scale Transfer Gates (`1.5B` & `3B`/`7B`)
| Gate Criterion | **HARD KILL** | **BREAKTHROUGH PASS (5–10x Leap)** |
| --- | --- | --- |
| **`hard_5x_suite` `val` & `ood` (`1.5B`)** | `< 15%` (`< 5.4x` over `1.5B` base `2.78%`) | **`>= 25%–50%+`** (`>= 9x–18x` over `1.5B` base `2.78%`) on BOTH `val` and `ood` |
| **Max Reliably Solved Depth Horizon** | `depth < 8` | **`depth >= 8` to `20`** (`d >= 3` non-zero -> `>= 50%` at `d >= 8`) |
| **Untouched `benchmark.py` (`Dev` + `Val`)** | Regression vs base OR `val_state = 0/4` | Strict improvement over base (`1.5B Val > 5/16`) with `val_state >= 2/4` |
| **External Battery (GSM8K / ARC-C / BBH-IFEval)** | Mean regression OR `> -2.0 pts` drop on any benchmark | `>= +3.0 pts` mean gain, zero `> -2.0 pts` regressions |
| **Calibration Fluency (`PPL`)** | `> 1.05 * base_ppl` (`> 13.6860` on `1.5B`) | `<= 1.05 * base_ppl` (ideally `<= 1.02x`) |

---

## 2. Phase 1 Red-Team Audit of `@polymath` & `@mathematician` Proposals

All 6 proposals in [`phase1_polymath_proposals.md`](file:///d:/AIModelTestin_code/discoveries/phase1_polymath_proposals.md) and their tensor formalizations in [`phase1_math_formalization.md`](file:///d:/AIModelTestin_code/discoveries/phase1_math_formalization.md) were audited against Section 1, the Anti-Fluff Law, the Dead Ends list, and `16–30 GB` cloud GPU feasibility.

### 2.1 Verdict Summary Table

| # | Paradigm | Verdict | Rank | Core Reason |
|---|---|---|---|---|
| **1** | **`VeriSynth-R1`** (Trace-Primed SFT $\to$ Batched GRPO $\to$ Dual-Gram $A_l P_\perp$) | **ADVANCE** | **#1** | Directly cures Phase 2B `pass@6=0%` desert & `eigh` timeout; clean `0.00%` step-0 PPL; scales `0.5B -> 7B`. |
| **2** | **`EqDelta-TTT`** (`DeltaFlow` + `EqLoop` + `FOMAML TTT-FastLoRA`) | **REVISE $\to$ ADVANCE** | **#2** | Attacks `n_kv=2` aliasing & fixed depth $L$; **must decouple** `TTT-FastLoRA` (`S_ttt=0` vs `3`) from `EqDelta` core to prevent attribution ambiguity & wall-clock blowup. |
| **4** | **`SympSoliton`** (Symplectic Leapfrog + Causal Modern Hopfield) | **ADVANCE** | **#3** | Mathematically sound after `@mathematician` repairs (`det J = 1`, `fp32` log-sum-exp); fast `~15 min` test of volume-preserving state + sharp associative lookup. |
| **3** | **`NeuroLDPC-3F`** (3-Factor Node Perturbation + LDPC Syndrome) | **KILL** | — | **Fatal SNR flaw:** scalar episode-end reward on Gaussian node perturbations across 84 linears $\times 320$ tokens has prohibitive variance; cloud VRAM already supports exact backprop; `W_inv` syndrome lacks test-time grounding. |
| **5** | **`SuperOpt-HyperGene`** (MCTS Superopt + `20.1M` Hyper-Genome) | **KILL** | — | Redundant MCTS overhead vs GRPO on procedural tasks; `20.1M` params (`4.5x` `VeriSynth-R1`) violates equal-capacity fairness; premature routing before base circuits exist. |
| **6** | **`TropiPC-Graft`** (Tropical SwiGLU + `1.5B->0.5B` Graft + PC Loop) | **KILL** | — | **Dependency-blocked** on an RL-trained `1.5B`/`3B` teacher; jams 3 unvalidated mechanisms together; does not solve `n_kv=2` or serial depth ceilings. |

---

### 2.2 Detailed Proposal Audits, Required Revisions & Per-Track Gates

#### 1. `VeriSynth-R1` — **ADVANCE (Rank #1)**
- **Audit:** Directly resolves both Phase 2B `VeriSynth-NS` failures (`pass@6=0%` cold-start desert and `29.26m` primal `eigh` bottleneck). `@mathematician`'s `fp32` Dual-Gram $G_l = X_l X_l^\top$ (`< 1s`, $O(10^{-6})$ orthogonal residual) and `adapter_enabled=False` chunked KL are mathematically sound.
- **Anti-Cheat / Fairness Requirement:**
  1. In addition to `SFT-Only (d<=5)` (equal FLOPs), `@builder` MUST also report `SFT-Only (d=2..16)` on oracle-generated `train` traces so GRPO's advantage is not merely from seeing longer training prompts.
  2. The `-0.30 * I[toks_before_#### < 2d]` anti-shortcut penalty is permitted **only during training** on `train` seeds (`>= 10_000_000`) — never at inference.
  3. Calibration regularization must be **KL-only** (`no CE` on `CALIBRATION_PARAGRAPHS`).
- **Required Ablations:** (1) `SFT-Only (d<=5)` equal FLOPs; (2) `SFT-Only (d=2..16)` equal FLOPs; (3) `No-P_perp Merge`.
- **Track-Specific Kill Gate:** `val` at $d \ge 8$ `< 20%`, OR `< +10 pts` over `SFT-Only (d<=5)` on `val`/`ood`, OR `PPL > 1.05x` (`> 21.3372` on `0.5B`).

#### 2. `EqDelta-TTT` — **REVISE $\to$ ADVANCE (Rank #2)**
- **Audit:** Combines `fp32` Householder `DeltaFlow` (`n_kv=2` cure), Krasnoselskii–Mann `EqLoop` (proven `99.58%` contraction & `2x` at `K=12` in Phase 2B), and repaired demo-only `TTT-FastLoRA`.
- **Mandatory Revision Before Coding:** Do **not** run all 3 mechanisms coupled in a single monolithic first experiment. Implement `Trace-Primed EqDelta` (`DeltaFlow` + `EqLoop`) first, with `TTT-FastLoRA` as a **clean modular toggle** (`S_ttt=0` vs `S_ttt=3`). This isolates whether `DeltaFlow + EqLoop` alone breaks `d=8..20` and keeps fast-fail wall-clock under `20 min`.
- **Anti-Cheat Requirement:** `TTT-FastLoRA` may ONLY compute $\mathcal{L}_{\text{ctx}}$ on the prompt's own in-context demonstration spans (e.g., `arc_rule_induction` 4 examples), must set $S_{\text{ttt}} = 0$ on calibration prose (`0.00%` PPL hit), and must **strictly reset** $\theta \leftarrow \theta_0$ after every single query.
- **Required Ablations:** (1) Equal-FLOP `SFT-Only` ($M_t \equiv 0, K=1, S_{\text{ttt}}=0$); (2) `Pure-Hebbian` ($\beta_t \equiv 0$); (3) `K=1 vs K=12` eval sweep; (4) `TTT-Off` ($S_{\text{ttt}}=0$) vs `TTT-On` ($S_{\text{ttt}}=3$).
- **Track-Specific Kill Gate:** `val_state < 25%`, OR $\beta_t \equiv 0$ within `5 pts` of $\beta_t \in (0, 2)$ at $d \ge 12$, OR `K=12` adds `< +3` depth steps over `K=1`, OR `PPL > 1.05x`.

#### 3. `SympSoliton` — **ADVANCE (Rank #3)**
- **Audit:** After `@mathematician` replaced `autograd.grad`-in-forward with closed-form `tanh`-quadratic Hamiltonian leapfrog ($\det J \equiv 1.0$) and replaced static $(K_{\text{mem}}, V_{\text{mem}})$ with causal `fp32` Modern Hopfield attention, this is a clean, lightweight (`~3.8M` params, `~2.3 GiB` VRAM) physics-inspired alternative to `DeltaFlow`.
- **Red-Team Watchpoint:** `SympSoliton` injects into the unconstrained base residual stream, so it must empirically prove that Liouville volume preservation + sharp Hopfield $\beta_{\text{hop}} \in [4, 32]$ actually outperforms a standard unconstrained residual MLP of identical parameter count.
- **Required Ablations:** (1) Equal-FLOP `SFT-Only`; (2) `Non-Symplectic MLP` (unconstrained residual adapter of equal param count); (3) `Soft Hopfield` ($\beta_{\text{hop}} \equiv 1.0$).
- **Track-Specific Kill Gate:** `val_state < 25%`, OR `Non-Symplectic MLP` within `5 pts` at $d \ge 12$, OR `PPL > 1.05x`.

#### 4. `NeuroLDPC-3F` — **KILL**
- **Audit Verdict:** **KILLED.** Even after `@mathematician`'s rank-16 node-perturbation repair, REINFORCE on Gaussian noise $\xi_{l,t}$ across 84 LoRA layers and $T=320$ tokens suffers catastrophic credit-assignment variance when exact backprop fits comfortably in `16–30 GB` cloud VRAM (`1.93 GiB` on `0.5B`, `4.68 GiB` on `1.5B`). Meanwhile, $W_{\text{inv}} h - b_{\text{inv}}$ has no grounded invariant target at test time.

#### 5. `SuperOpt-HyperGene` — **KILL**
- **Audit Verdict:** **KILLED.** MCTS trace discovery duplicates procedural oracles and GRPO search at high rollout cost, progressive token compression risks `d=8..20` collapse, and `20.1M` params (`4.5x` `VeriSynth-R1`) invalidates equal-capacity comparisons. *(If category zero-sum trade-offs appear in Phase 3, a lean `K=4` MoE-LoRA merge may be tested then—not as a Phase 2 track.)*

#### 6. `TropiPC-Graft` — **KILL**
- **Audit Verdict:** **KILLED.** Cannot run without an already RL-trained `1.5B`/`3B` teacher, couples 3 unvalidated mechanisms (tropical $4p(1-p)$ penalty, nonlinear grafting, `L20<->L23` PC loop), and fails to address `n_kv=2` or fixed serial depth ceilings.

---

### 2.3 Recommended Phase 2 Cloud Tournament Lineup
1. **Track 1 (`VeriSynth-R1`):** Highest-probability path to breaking `d=8..20` and `0.5B -> 1.5B/3B` scale transfer via trace-primed GRPO + `fp32` Dual-Gram $A_l P_\perp$.
2. **Track 2 (`EqDelta-TTT`, decoupled):** Structural architecture upgrade (`fp32` `DeltaFlow` + `EqLoop` first, `TTT-FastLoRA` toggle second) to break `n_kv=2` state aliasing and fixed `L=24/28` depth.
3. **Track 3 (`SympSoliton`):** High-upside physics/associative-memory challenger (`det J = 1` leapfrog + causal Modern Hopfield) with low VRAM/time cost (`~15 min`).

> **Phase 3 Compounding Path:** If `Track 1` (`VeriSynth-R1`) and `Track 2` (`EqDelta-TTT`) or `Track 3` (`SympSoliton`) both pass their Phase 2 gates, Phase 3 will compound them: **Trace-Primed `DeltaFlow`/`EqLoop`/`SympSoliton` + Batched GRPO + Dual-Gram $A_l P_\perp$ Consolidation**.
