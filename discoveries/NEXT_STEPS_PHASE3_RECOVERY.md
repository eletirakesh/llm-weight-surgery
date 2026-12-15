# Phase 2 Autopsy & Phase 3 Recovery Plan

> **Date:** 2026-12-15  
> **Branch / Checkpoint:** `wip-cloud-phase2-checkpoint` (`7cb06f3`)  
> **Reference Handoff:** [CLOUD_SWARM_HANDOFF_LOG.md](file:///d:/AIModelTestin_code/discoveries/CLOUD_SWARM_HANDOFF_LOG.md)

## Status Snapshot

All three `Qwen2.5-0.5B-Instruct` Phase 2 tracks stalled at **0%–4.2%** on `hard_5x_suite.py`:

| Track | `val` Accuracy | `ood` Accuracy | `d >= 8` | Calib PPL vs Base | Verdict |
| --- | --- | --- | --- | --- | --- |
| `EqDelta-TTT` (v4 cached) | `0/72` (`0.00%`) | `0/72` (`0.00%`) | `0%` | `20.1980` (`-0.61%`) | `FAIL / REVISE` |
| `SympSoliton` (v3) | `1/72` (`1.39%`) | `0/72` (`0.00%`) | `0%` | `20.4647` (`+0.71%`) | `KILLED` |
| `VeriSynth-R1` (v1 / v2 / v4) | `1.39%–4.17%` | `0.00%–2.78%` | `0%` | `20.19–20.34` (`-0.64%..+0.08%`) | `FAIL / REVISE` |
| `SFT-Only d<=5` (v1 / v2) | `2/72` (`2.78%`) | `0.00%–1.39%` | `0%` | `20.21–20.26` (`-0.57%..-0.29%`) | Baseline Floor Too Low |

This is a clean engineering + negative-result checkpoint (reproducible 2× T4 runners, verified $O(1)$ cached decoding, Dual-Gram $A_l P_\perp$ `< 3e-7` orthogonal residual, and elimination of 0.5B frozen-backbone sidecars). However, the 0%–4.2% ceiling is **not** simply a 0.5B capacity limit—five concrete bugs and design flaws are actively suppressing learning and evaluation.

---

## 1. Five Verified Root Causes (Code, Logs & Live Probes)

### 1.1 `EqDelta-TTT` Train/Eval Mismatch & Left-Padding State Corruption
1. **Prefill vs. decode regime mismatch:** During training ([phase2_eqdelta_ttt.py](file:///d:/AIModelTestin_code/paradigms/phase2_eqdelta_ttt.py#L354-L405)), `k_train = randint(2, 10)` runs the **entire sequence** (prompt + trace) through Krasnoselskii–Mann (KM) damping. At evaluation ([phase2_eqdelta_ttt.py](file:///d:/AIModelTestin_code/paradigms/phase2_eqdelta_ttt.py#L460)), `k_prefill=1, k_eval=6` triggers the `k_target == 1` bypass in [track_b_eqloop.py](file:///d:/AIModelTestin_code/paradigms/track_b_eqloop.py#L506-L543), skipping KM damping on the prompt and committing undamped `K=1` KV states—then decode iterations run damped `K=6` against mismatched `K=1` prompt KVs.
2. **Left-padding corrupts `DeltaFlow` state $M_t$:** Batched evaluation uses `tokenizer.padding_side = "left"` with `eval_batch_size=8` ([phase2_common.py](file:///d:/AIModelTestin_code/paradigms/phase2_common.py#L1040)), but `DeltaFlowAttnWrapper.forward` ([track_a_deltaflow.py](file:///d:/AIModelTestin_code/paradigms/track_a_deltaflow.py#L307-L315)) never receives `attention_mask`. Leading pad tokens write garbage into fast-weight state $M_t$ before prompt token 0 (whereas training used right-padding).

### 1.2 Dual-Gram `A_l P_perp` (`tau_cal = 0.95`) Wipes Out 45%–67% of Reasoning Activations
Because `CALIBRATION_PARAGRAPHS` ([benchmark.py](file:///d:/AIModelTestin_code/benchmark.py#L48-L120)) includes math prose, formal logic, and Python code (`def binary_search`), its top-95% subspace (`mean_rank_k = 177.3`, up to `k = 203–216` on `d_in = 896`, `k = 364` on `d_in = 4864`) overlaps heavily with reasoning activations.

Direct probe on `models/base` (`L12–L13`) measuring reasoning activation energy surviving $P_\perp$:

| Projection (`L12–L13`) | `d_in` | `k` (`tau_cal=0.95`) | Reasoning Energy Surviving $P_\perp$ | Wiped Out |
| --- | --- | --- | --- | --- |
| `self_attn.{q,k,v}_proj` | `896` | `177–203` | `33.2%–37.0%` | **`63.0%–66.8%`** |
| `self_attn.o_proj` | `896` | `114–127` | `41.3%–50.2%` | **`49.8%–58.7%`** |
| `mlp.{gate,up}_proj` | `896` | `210–216` | `54.1%–54.9%` | **`45.1%–45.9%`** |
| `mlp.down_proj` | `4864` | `364` | `82.8%–83.5%` | `16.5%–17.2%` |

Stage 3 projects unconstrained LoRA weights post-hoc even though KL-only regularization already kept calibration PPL below baseline (`-0.63%`), and `no_p_perp` has not yet been evaluated.

### 1.3 Severe SFT Under-Training & Non-Computable / Stub Oracle Traces
1. **Tiny per-subtype sample count:** `240 × 4 = 960` SFT items split across 10 distinct algorithmic subtypes yields only **80 examples per subtype** (`registers`, `stack_ops`, `fsm`, `loop_branch_acc`, `array_cursor_trace`, `dual_mode_loop`), `100` for `csp_order`, `120` each for `grid_arc`/`seq_arc`, and `140` for `neg_chain_eval`. Mean relative weight delta in [verisynth_r1_ckpt](file:///d:/AIModelTestin_code/cloud/dist/kaggle_p2_run_a/outputs/verisynth_r1_ckpt/model.safetensors) is only **`1.46%`** (`0.0146`).
2. **Stub and lossy traces in [phase2_common.py](file:///d:/AIModelTestin_code/paradigms/phase2_common.py):**
   - `symbolic_logic/csp_order`: **100/100 (100%)** are non-deductive stubs (`Clues: ... \n Assign: <answer>`, [phase2_common.py](file:///d:/AIModelTestin_code/paradigms/phase2_common.py#L406-L409)).
   - `arc_rule_induction`: **90/240 (37.5%)** — every item with `d >= 4` — are zero-step stubs (`_find_arc_pipeline` hard-caps at `depth <= 3`, [phase2_common.py](file:///d:/AIModelTestin_code/paradigms/phase2_common.py#L420)).
   - `deep_state/stack_ops`: prints only `top=..., len=..., acc=...` ([phase2_common.py](file:///d:/AIModelTestin_code/paradigms/phase2_common.py#L304)), dropping the rest of the stack needed for later `POP_ADD`/`ROT2`.
   - `algo_trace` / `registers` / `neg_chain_eval`: omit branch condition checks and arithmetic expansions, so `CE = 0.19` reflects boilerplate accuracy while computed values remain near-random.
3. **Decoded `dev` failures on `verisynth_r1_ckpt`:**
   - `deep_state/registers (d=2)`: confused `a` and `b` (`#### a=2, b=2` vs `a=2, b=0`).
   - `algo_trace/loop_branch_acc (d=2)`: copied initial state verbatim (`x=4, y=5, acc=6`).
   - `arc_rule_induction/seq_arc (d=1)`: emitted stub text and guessed.
4. **Upper-half-only LoRA (`L12–L23`, `r=16`):** Freezing `L0–L11` ([phase2_verisynth_r1.py](file:///d:/AIModelTestin_code/paradigms/phase2_verisynth_r1.py#L256)) locks early induction heads and variable-binding circuits.

### 1.4 GRPO Reward Desert & Misaligned Reference Policy
- In Kaggle v4 ([aimodeltestin-p2-eqdelta-symp.log](file:///d:/AIModelTestin_code/cloud/dist/kaggle_p2_run_b_diag_v4/aimodeltestin-p2-eqdelta-symp.log#L32-L46)), 80 GRPO steps consumed `1155.3s` (`77%` of total runtime) with `pass_rate = 0.000` at every 10-step checkpoint (`mean_pass_rate = 1.72%`). The `39/80` nonzero-std prompts came mostly from format/length/shortcut penalties while `mean_grpo_kl` climbed to `0.54`.
- `lp_ref` uses `disable_lora_context(adapters)` ([phase2_verisynth_r1.py](file:///d:/AIModelTestin_code/paradigms/phase2_verisynth_r1.py#L392-L394)), pulling RL back toward the **0%-accuracy base model** instead of the Stage-1 SFT policy.
- Depth curriculum jumped blindly to `d=(4,12)` and `d=(6,16)` ([phase2_verisynth_r1.py](file:///d:/AIModelTestin_code/paradigms/phase2_verisynth_r1.py#L334)) when `d=2` pass rate was `< 2%`.

### 1.5 Missing Working Baseline Floor & Decoded Failure Telemetry
Base `0.5B` scores `0/216` (`0.00%`) and `1.5B` scores `2/72` (`2.78%`). Testing complex mechanisms on top of a 0% floor without sample `dev` decode logging makes implementation bugs indistinguishable from architectural limits.

---

## 2. Prioritized Phase 3 Recovery Plan (`Floor → Fix → Mechanism`)

> [!IMPORTANT]
> Follow this order strictly. Do **not** launch RLVR or exotic architectural sidecars until **Milestone 1** establishes a verified `d <= 5` SFT floor (`>= 50%–70%` on `dev`).

### Milestone 1: Working `1.5B` SFT Floor (`d <= 5` Gate `>= 50%–70%` on `dev`)
1. **Scale base & adapter coverage:** Move primary runner to `Qwen2.5-1.5B-Instruct` (`fp16` on `2× T4`), attach LoRA (`r=32`) to **all 28 layers**, use cosine LR decay, and train `1,500–2,500` steps at `batch_size=8` (`12k–20k` examples, ~1.2k–2k per subtype).
2. **Make every oracle trace atomically computable** in [phase2_common.py](file:///d:/AIModelTestin_code/paradigms/phase2_common.py):
   - `stack_ops`: log the full stack (`stack=[C,A], acc=6`) at every step.
   - `registers` & `algo_trace`: print the branch evaluation + explicit arithmetic (`t0: (4+0)%3=1, y=5 odd -> x=5, y=(4+5+1)%7=3, acc=6+0=6`).
   - `neg_chain_eval`: print explicit rule substitution (`P4=(F AND NOT T)=F`) per step.
   - `csp_order`: emit real domain-elimination steps rather than copying clues.
   - `arc_rule_induction`: generate exact op-sequence traces for `d=1..6` directly on `train >= 10M` seeds.
3. **Add `dev`-only decode telemetry:** Extend `evaluate_model_on_suite` ([phase2_common.py](file:///d:/AIModelTestin_code/paradigms/phase2_common.py#L994)) to log sample `dev` failures and computed-token accuracy (strictly `dev`/`proxy` only—never emit `val`/`ood` per-item traces).
4. **Isolate `P_perp` impact:** Run `no_p_perp` alongside SFT to measure true unprojected `dev`/`val`/`ood` accuracy and PPL.

### Milestone 2: `VeriSynth-R1 v2` (Dense RLVR + Contrastive Nullspace Merge)
1. **Anchor `lp_ref` to Stage-1 SFT:** Snapshot Stage-1 SFT weights as the GRPO reference policy; keep base-model KL exclusively on `CALIBRATION_PARAGRAPHS`.
2. **Dense prefix-verified training reward (`train >= 10M` only):** Reward the longest contiguous correct intermediate state prefix (`k_correct / d`) plus `+1.0` for the verified final answer, breaking the $p^d$ sparse-reward cliff on `d=8..20` with zero eval-time verifier.
3. **Performance-gated curriculum:** Advance `d_max` only when rolling `pass_rate >= 25%`.
4. **Contrastive / Tuned Nullspace Consolidation:** Replace blind `tau_cal = 0.95` `P_perp` with generalized-eigenvalue projection (protecting directions with high $C_{\text{cal}} / C_{\text{reason}}$ ratio, or binary-searching the minimal rank `k` that keeps `PPL <= 1.03× base`) and verify against `no_p_perp`.

### Milestone 3: Structural Mechanism Tournament (Where SFT Hits Its `d >= 8` / `ood` Wall)
1. **Fix `EqDelta` bugs before re-testing:**
   - Pass `attention_mask` into `DeltaFlowBranch` ([track_a_deltaflow.py](file:///d:/AIModelTestin_code/paradigms/track_a_deltaflow.py#L307-L315)) and mask out pad updates so left-padded eval never corrupts $M_t$.
   - Align prefill/decode `K` and KM damping between train and eval in [track_b_eqloop.py](file:///d:/AIModelTestin_code/paradigms/track_b_eqloop.py) and [phase2_eqdelta_ttt.py](file:///d:/AIModelTestin_code/paradigms/phase2_eqdelta_ttt.py).
   - Pair `DeltaFlow` + `EqLoop` with full-spine LoRA.
2. **Test `TTT-FastLoRA` (`s_ttt=3` vs `0`):** Enable `TTT-FastLoRA` specifically on `arc_rule_induction` (it was `0` in v4 and remains untested).
3. **Gate against equal-compute SFT:** Evaluate all advancing mechanisms on `val`, `ood`, `d >= 8..20`, untouched `benchmark.py`, and external benchmarks (`GSM8K`, `ARC-Challenge`, `BBH/IFEval`).

---

## 3. Non-Negotiable Integrity Guardrails & Verification Checklist

- [ ] [benchmark.py](file:///d:/AIModelTestin_code/benchmark.py) and [hard_5x_suite.py](file:///d:/AIModelTestin_code/diagnostics/hard_5x_suite.py) remain byte-identical (SHA-256 unchanged).
- [ ] All training/RL seeds strictly `>= 10_000_000` with `assert_zero_suite_overlap` passing.
- [ ] Calibration retention uses **KL-only** (no CE on `CALIBRATION_PARAGRAPHS`), keeping `0.90x <= PPL / base_ppl <= 1.05x`.
- [ ] Zero eval-time external tools, solvers, or multi-agent voting; never print Kaggle API tokens.

```text
Next Session Resume Prompt:
Implement Milestone 1 in d:\AIModelTestin_code:
1. Rewrite build_oracle_trace in paradigms/phase2_common.py so every subtype (including csp_order, stack_ops, registers, algo_trace, neg_chain_eval, and d=1..6 arc_rule_induction) emits atomic, step-by-step computable traces on train>=10M seeds.
2. Add dev-only sample failure logging to evaluate_model_on_suite.
3. Add a 1.5B all-layer LoRA (r=32) SFT-floor + no_p_perp diagnostic preset in cloud/run_dual_t4.py and run on Kaggle 2x T4 to hit >=50% dev accuracy at d<=5 before Milestone 2 (VeriSynth-R1 v2).
```
