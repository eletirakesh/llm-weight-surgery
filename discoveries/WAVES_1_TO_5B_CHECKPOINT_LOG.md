# Waves 1–5B Research Checkpoint Log

> Updated: 2026-12-17 00:22 IST  
> Protected files verified untouched (`SHA-256`):
> - `benchmark.py`: `7f38c069022f4617cd5cee410b595d4999d75f8808d40f84be97c241d7ef98a2`
> - `diagnostics/hard_5x_suite.py`: `207801f1806bdc88c5fc104d4a478b245af42c838d701bfefd3ac522bfdd6bd5`
>
> Compute ledger (Modal L4 `bf16`): `18.35` GPU-hrs (Waves 1–7) + `0.091` (`w8_diag_w7_weighted`) + `0.543` (`w8_algo_3b`) + `3.657` (`W8-Rebal-HumanMath` + `W8-Rebal-NativeMath` detached fan-out) = **`~22.64` GPU-hrs** (`~$3–4` Modal free credit remaining).

---

## 1. Phase 1 Mechanistic Autopsy (Pre-Wave 1)
Why prior `0.5B` runs (`VeriSynth-R1`, `SympSoliton`, `EqDelta-TTT`, `SFT-Only`) stalled at `0.0%–4.2%`:
1. **Post-hoc `dual_gram_project_and_merge` (`tau_cal=0.95`)** erased **47.0%–63.5%** of reasoning activation energy (`L12.q_proj: 63.49%`, `L12.o_proj: 57.98%`, `L12.gate_proj: 48.27%`) because `CALIBRATION_PARAGRAPHS` spans math, logic, and code.
2. **Zero-CoT format copying & value compounding:** Base `models/base` scored `0/13` with `0` truncations (5–29 tokens), echoing prompt format examples (`#### x=4, y=2, acc=7`); teacher-forced `token_acc = 80.6%` masked `critical_value_acc = 58.5%`.
3. **Non-Markovian / stub oracle traces:** `20.6%` (`198/960`) of Phase 2 training traces were 0-step stubs (`csp_order` 100%, `arc_rule d>=4` 44.6%), `stack_ops` omitted `stack=[...]` after `Init:`, `50.6%` truncated at `max_seq_len=384`, and `95%` (`57/60`) of verbose `d=20` traces overflowed `max_new_tokens=320`.

---

## 2. Wave 1 — Clean Baseline & Representation/Loss Isolation (`1.5B`, `deep_state`, `d∈{2,3,5}` train)
Source: `paradigms/single_atom_lab.py` → `cloud/dist/wave1_results/checkpoints/w1_*.json`

| Arm | `d=2` | `d=3` | `d=5` | **`d≤5`** | `d=8` | `d=12` | **`d=8–16`** | `OOD≤5` | `OOD8–16` | `Faith` | `CalR / HOR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base` (`1.5B` `bf16`) | 4.2% | 4.2% | 0.0% | **2.8%** | 0.0% | 0.0% | **0.0%** | 0.0% | 0.0% | 0.0% | `1.0000 / 1.0000` |
| `H0` (all-28L LoRA `r=32`, verbose named) | 100.0% | 58.3% | 45.8% | **68.1%** | 16.7% | 4.2% | **6.9%** | 55.6% | 11.1% | 75.0% | `0.9891 / 1.0009` |
| `H0c` (compact positional `k>`) | 91.7% | 54.2% | 41.7% | 62.5% | 12.5% | 0.0% | 4.2% | 33.3% | 2.8% | 75.0% | `1.0061 / 0.9997` |
| `H1-noUL` (`H0c` + val-CE + alpha-ren) | 83.3% | 50.0% | 37.5% | 56.9% | 8.3% | 0.0% | 2.8% | 41.7% | 0.0% | 75.0% | `1.0037 / 1.0056` |
| `H1` (`H1-noUL` + diverging-tok UL) | 87.5% | 50.0% | 54.2% | 63.9% | 4.2% | 4.2% | 2.8% | 36.1% | 2.8% | 75.0% | `0.9920 / 1.0033` |
| `H2` (`FIX:` self-corr — **KILLED**) | 95.8% | 45.8% | 33.3% | 58.3% | 8.3% | 0.0% | 2.8% | 36.1% | 5.6% | — | `1.0056 / 1.0020` (`25%` FP) |
| `H3` (`DoRA r=64` + Fisher EWC) | 83.3% | 70.8% | 41.7% | 65.3% | 0.0% | 0.0% | 0.0% | 55.6% | 2.8% | 81.2% | `1.0119 / 1.0425` |

**Key findings:** Killing post-hoc `P_perp` + all-28L LoRA + cached-ref KL (`0.05`) produced a **24× jump on `d≤5` (`2.8% → 68.1%`)** with intact fluency (`CalR=0.9891, HOR=1.0009`). However, `state_faithfulness` plateaued at `75%` because `d≥3` fused 4–5 hops (`IF/ELSE` + signed math; `PEEK_MUL`) into 1 token.

---

## 3. Wave 2 — 1-Hop Atomic Micro-Op Decomposition (`1.5B`, `deep_state`, `d∈{2,3,5}` train)
Source: `paradigms/wave2_atomic_lab.py` → `cloud/dist/wave2_results/checkpoints/w2_*.json`

| Arm | `d=2` | `d=3` | `d=5` | **`d≤5`** | `d=8` | `d=12` | `d=16` | `d=20` | **`d=8–16`** | `OOD≤5` | `OOD8–16` | `Faith` | `CalR / HOR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `W2-A` (`NamedCompact`, 400) | 100.0% | 62.5% | 45.8% | **69.4%** | 4.2% | 0.0% | 0.0% | 0.0% | **1.4%** | 50.0% | 0.0% | 79.2% | `0.9981 / 1.0011` |
| `W2-B` (`Atomic-Exec`, 400) | 100.0% | **79.2%** | 66.7% | **81.9%** | 29.2% | 0.0% | 0.0% | 0.0% | **9.7%** | **66.7%** | 5.6% | **87.5%** | `0.9962 / 1.0032` |
| `W2-C` (`Atomic-2x`, 800) | 100.0% | 70.8% | **70.8%** | **80.6%** | **33.3%** | 0.0% | **8.3%** | **4.2%** | **13.9%** | 63.9% | **16.7%** | 83.3% | `0.9980 / 1.0018` |
| `W2-D` (`Atomic-StepDPO`, 300+100) | 100.0% | 58.3% | 58.3% | 72.2% | **33.3%** | **4.2%** | 0.0% | 0.0% | **12.5%** | 58.3% | 11.1% | 79.2% | `0.9982 / 1.0054` |

**Key findings:** 1-hop atomic decomposition (`W2-B` vs matched `W2-A`) caused a **+12.5 pt `d≤5`** and **7× `d=8` jump (`4.2% → 29.2%`)** with `0.0%` truncation; `W2-C` achieved `stack_ops d=8: 62.5%` and first `d=16/20` solves (`25% / 8%`). Exposed that delta-only `registers` decayed under longer training (`62% → 12%`) due to backward state scanning.

---

## 4. Wave 3 — Checkpointed Delta-Atomic + Curriculum/Step-DPO + `3B` Scaling (`deep_state`)
Source: `paradigms/wave3_deep_breakthrough.py` → `cloud/dist/wave3_results/w3_*.json`

| Arm | Model | Train Depths | `d≤5` | `d=8` | `d=12` | `d=16` | `d=20` | **`d=8–16`** | `OOD≤5` | `OOD8–16` | `OOD20` | `Faith` | `CalR / HOR` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `W3-A` | `1.5B` | `2,3,5,8,10` | 80.6% | 66.7% | 37.5% | 16.7% | 16.7% | **40.3%** | 63.9% | 25.0% | 0.0% | 91.7% | `0.9954 / 1.0088` |
| `W3-B` (+Step-DPO) | `1.5B` | `2,3,5,8,10` | 79.2% | 70.8% | 41.7% | 29.2% | 16.7% | **47.2%** | 52.8% | 30.6% | 8.3% | 79.2% | `0.9997 / 1.0038` |
| **`W3-C` (curr)** | **`3B`** | `2,3,5,8,10` | **97.2%** | **83.3%** | **62.5%** | **54.2%** | **50.0%** | **66.7%** | **83.3%** | **52.8%** | **41.7%** | **95.8%** | **`0.9946 / 1.0087`** |
| `W3-D` (pure `d≤5`) | `3B` | `2,3,5` only | 91.7% | 58.3% | 16.7% | 4.2% | 12.5% | **26.4%** | 66.7% | 30.6% | 0.0% | 95.8% | `0.9975 / 1.0031` |

**Breakthrough:** `W3-C` cleared every Single-Atom Gate (**G1–G6**) including unseen depths `d=12, 16, 20` (`50.0%` at `2×` max trained depth; `stack_ops d=20: 75%`, `fsm d=12: 100%`), `95.8%` counterfactual state-faithfulness, `100.0%` exact line counts, and `0.0%` `d≤16` truncation.

---

## 5. Wave 4 — First Full 4-Family + Official Benchmark + External Certification
Source: `paradigms/wave4_full_suite.py` → `cloud/dist/cert_results/cert_*.json`

| Model | `hard_5x val` (`d≥8`) | `hard_5x ood` (`d≥8`) | `deep_state` (val/ood) | `symbolic_logic` (val/ood) | `algo_trace` (val/ood) | `arc_rule` (val/ood) | `benchmark.py` | `GSM8K (200)` | `ARC-C (200)` | `CalR / HOR` |
|---|---|---|---|---|---|---|---|---|---|---|
| `base 1.5B` | 2.8% (0.0%) | 0.0% (0.0%) | 0.0% / 0.0% | 5.9% / 0.0% | 0.0% / 0.0% | 5.6% / 0.0% | 20/40 (50.0%) | 61.0% | 71.5% | `1.000 / 1.000` |
| `full 1.5B` (1200) | 31.9% (26.7%) | 15.3% (12.5%) | 60.0% / 20.0% | 52.9% / 41.2% | 5.9% / 0.0% | 5.6% / 0.0% | 17/40 (42.5%) | 50.0% | 73.5% | `1.003 / 1.001` |
| `base 3B` | 1.4% (0.0%) | 1.4% (0.0%) | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 5.6% / 5.9% | 20/40 (50.0%) | 81.0% | 41.0% | `1.000 / 1.000` |
| **`full 3B` (800)** | **33.3% (26.7%)** | **22.2% (20.0%)** | **60.0% / 30.0%** | **58.8% / 58.8%** | 5.9% / 0.0% | 5.6% / 0.0% | **20/40 (50.0%)** | 67.0% | **70.5%** | `1.003 / 1.013` |

**Diagnosis from Wave-4 `dev` + `GSM8K` autopsy (`ap-6RpZwgv5wpxvB5FWAGZdN0`):**
1. **`GSM8K` `-14 pt` drop:** Weak KL (`0.05`) caused synthetic `Init: / 1>` syntax to leak onto English math word problems.
2. **`algo_trace` (`5.9%`):** Non-Markovian omissions + no 1-hop `val` / branch checks + fixed `arr_len=4` / var names.
3. **`arc_rule_induction` (`5.6%`):** Executed ops accurately on `Q.*`, but guessed `Rule:` on line 1 with no `Sig:` diffs and hallucinated `Ex1==OK` by copying `Ex1_out`.
4. **`symbolic_logic:csp_order`:** Skipped clues whenever `len(perms) > 12`.

---

## 6. Waves 5A & 5B — Isolated Atom Fixes (`Qwen2.5-3B-Instruct`)
Sources: `paradigms/wave5_atoms.py`, `paradigms/wave5b_atoms.py` → `cloud/dist/wave5{a,b}_results/*.json`

- **Wave 5A (`w5a_algo_3b`, 500 steps):** `algo_trace` jumped **6×** (`5.9% → 35.3%` `val` & `dev`; `array_cursor_trace = 50.0% val / 66.7% dev`, `0` truncations, `CalR=1.001, HOR=0.995`).
- **Wave 5B (`w5b_algo_3b`, 500 steps):** `dual_mode_loop` hit **`60.0%` `val`** (`algo_trace` `41.2% dev / 35.3% val / 11.1% ood`), exposing remaining `loop_branch_acc` branch-check omissions & `38.9%` (`7/18`) `ood` truncation.
- **Wave 5B (`w5b_csp_3b`, 450 steps):** **`symbolic_logic:neg_chain_eval` hit `100.0%` (`11/11` `dev`, `11/11` `val`, `10/13 = 76.9%` `ood`)**, while catching an answer-order leak in `D0:` (`csp_order` sorted by `expected` instead of alphabetically).
- **Wave 5B (`w5b_arc_3b`, 600 steps):** `arc_rule_induction` tripled (`5.6% → 16.7%` `dev` & `val`) with real `E1 != NO -> T2` mismatch recovery, while showing `E2` single-line `Ex1_out` copying & missing signed diffs.

---

## 7. Wave 6A (`w6a_*_3b`, Modal 3× L4 `bf16`, `ap-A5RcUywPkkM9LJS8QlbHoo`)
Source: `paradigms/wave6a_atoms.py` → `cloud/dist/wave6a_results/w6a_*.json`

- **`w6a_csp_3b` (`symbolic_logic`, 450 steps, `CalR=0.99615`, `HOR=1.00171`):**
  - Alphabetical `D0:` ordering lifted `csp_order` from `0% → 33.3%` (`2/6` `val` & `dev`), `25.0%` (`1/4` `ood`), bringing `symbolic_logic` to **`64.7% val (11/17) / 47.1% ood (8/17)`** (`neg_chain_eval`: `81.8% val / 53.8% ood`).
- **`w6a_arc_3b` (`arc_rule_induction`, 500 steps, `CalR=0.99612`, `HOR=0.99248`):**
  - Signed `Ex1+Ex2` diffs + stepwise `Ex1` verification lifted `seq_arc` to **`25.0% val (3/12) / 10.0% ood (1/10)`** (overall `arc`: `16.7% val / 5.9% ood`). Decoded `dev` traces confirmed exact multi-step rule inference (`T1: sub1 -> append_sum`, `E1` verified, only missed final scalar sum mod 10).
- **`w6a_algo_3b` (`algo_trace`, 450 steps, `CalR=1.00095`, `HOR=1.00171`):**
  - Positional/compact format dropped `dev` accuracy (`41.2% → 11.8%`, `val 35.3% → 23.5%`), proving Wave 5B's named + 1-hop arithmetic (`_gen_algo_v2`) is superior and must be used in Wave 6B.

---

## 8. Wave 6B Final Unified Certification (`w6b_final_3b`, Modal L4 `bf16`, `ap-R2ydkz9MRFQJTuSfsGV94Q`)
Source: `paradigms/wave6b_final_cert.py` (`1,200` steps, `3,914,789` tokens, `skip=0`, `train_s=4678.2s`, `total=5470.5s`, adapter `114.34 MB` saved at `/vol/checkpoints/w6b_final_3b_adapter/lora_adapter.pt`, JSON at `/vol/checkpoints/w6b_final_3b.json`).

| Metric | `base 3B` (`cert_base_3b`) | `Wave-4 3B` (`800` steps) | **`Wave-6B 3B` (`1,200` steps)** | Delta vs `base 3B` |
|---|---:|---:|---:|---|
| **`hard_5x_suite val`** (`72` items) | 1.4% (`1/72`) | 33.3% (`24/72`) | **38.9% (`28/72`)** | **+37.5 pts (27.8×)** |
| — `deep_state` (`val`) | 0.0% | 60.0% | **60.0%** | +60.0 pts |
| — `symbolic_logic` (`val`) | 0.0% | 58.8% | **58.8%** | +58.8 pts |
| — `algo_trace` (`val`) | 0.0% | 5.9% | **29.4%** | **+29.4 pts** |
| — `arc_rule_induction` (`val`) | 5.6% | 5.6% | 5.6% | 0.0 pts |
| — `d >= 8` (`val`, `30` items) | 0.0% | 26.7% | **23.3%** (`7/30`, `d=12: 44.4%`) | **+23.3 pts** |
| **`hard_5x_suite ood`** (`72` items) | 1.4% (`1/72`) | 22.2% (`16/72`) | **22.2% (`16/72`)** | **+20.8 pts (16×)** |
| — `deep_state / symbolic_logic` (`ood`) | 0.0% / 0.0% | 30.0% / 58.8% | **35.0% / 52.9%** | +35.0 / +52.9 pts |
| **Untouched `benchmark.py` (`40` items)** | 50.0% (`20/40`) | 50.0% (`20/40`) | **67.5% (`27/40`)** (`val: 75.0%`) | **+17.5 pts transfer!** |
| **`ARC-Challenge` (`200` test)** | 41.0% | 70.5% | **76.0% (`152/200`)** | **+35.0 pts** |
| **`GSM8K` (`200` test)** | 81.0% | 67.0% | 66.5% (`133/200`) | -14.5 pts (remaining target) |
| **Calibration PPL Ratio** (`<= 1.05x`) | 1.0000× | 1.0027× | **0.9999×** (`11.0699` vs `11.0714`) | **Zero fluency loss** |
| **Held-Out PPL Ratio** (`<= 1.05x`) | 1.0000× | 1.0126× | **1.0054×** (`9.3234` vs `9.2736`) | **+0.54% only** |

---

## 9. Wave 7 — Root-Cause Autopsy, Stage-1 Isolation, and Stage-2 Equal-Compute Certification (`3B`)

### 9A. `H7-0` Zero-Train Diagnostic (`w6b_final_3b_adapter`, `ap-OFWCnaLULppTVe7TTOIijt`, `772s`)
Source: `paradigms/wave7_diag.py` → `cloud/dist/w7_diag_h7_0.json`
1. **`GSM8K` (`66.5% @ 320` → `67.0% @ 512`, only `+0.5 pts`):** `truncated_no_hash = 1/200` (`0.5%`), while **`65/67` failures (`calc_tag_or_format_drift`)** emitted raw HF `<<calc=res>>` tags from unstripped `gsm8k_train` replay + prose-only `CachedCalibrationKL`.
2. **`symbolic_logic` `ood` `d=15` (`0/4 @ 320` → `3/4 = 75.0% @ 512`):** `neg_chain_eval` recovered **`3/3` (`100%`)** with extra token budget, confirming pure `320`-tok truncation.
3. **`algo_trace ood` (`0/18` at both `320` and `512`):** Decoded `d=2, 4` traces showed branch-condition guesses (`(kx+i)%m1` skipped before `T/E/F`) and `% 13` drops on OOD moduli (`13, 17`).
4. **`arc_rule_induction val` (`1/18 = 5.6%`, `0` truncs):** Identified **parity-lock bug** in `wave6b_final_cert.py:162` & `wave6a_atoms.py:530` (`sub_idx % 2` locked `seq_arc` to `mod=10` and `grid_arc` to symbol grids with **zero** `val` digit grids), plus unconditional `Check1: OK` without `E1` execution.

### 9B. Stage-1 Isolated Atom Gates (`ap-j7wv5QrV6KevVAjE3J0GaX`, 3× L4)
Source: `paradigms/wave7_atoms.py` → `cloud/dist/w7_{algo,csp,arc}_3b.json`
- **`w7_algo` (`450` steps, `1452.7s`, `CalR=0.9987, HOR=0.9933`):** Positional unlabeled `v4` (`1>F 4 2 2`) hit `0` truncations, **but regressed `val` `35.3% → 11.8%`** (`dev 29.4%, ood 5.6%`) — **REJECTED** in favor of named 1-hop `_gen_algo_v2_fixed` (`W5B` + OOD-disjoint moduli `(6,8,9,10,12,14,15,16,18,20)` + `raw<mod` elision).
- **`w7_csp` (`450` steps, `2353.8s`, `CalR=0.9952, HOR=0.9988`):** Compressing `M5:F^F=F` → `M5=F` and skipping `C*` diff lines hit `0` truncations, **but regressed `val` `64.7% → 41.2%`** (`ood 47.1%`) — **REJECTED** in favor of Wave-6A's exact `build_fixed_csp_trace` (CPU checks also confirmed `neg_chain_eval` has `0` dead nodes).
- **`w7_arc` (`500` steps, `2539.2s`, `CalR=0.9970, HOR=0.9973`):** Decoupling `(subtype, depth, shift_ood_style, include_confuser)` lifted **`grid_arc val` `0/6 → 1/6 (16.7%)`**, matching `16.7%` (`3/18`) `val` (`dev 11.1%, ood 0.0%`) — **KEPT** (`_gen_arc_v4`).

### 9C. Stage-2 Equal-Compute Certification (`W7-Uniform` vs `W7-Weighted`, `ap-nMooF9l1j6sahit1Jq3neA`)
Source: `paradigms/wave7_cert.py` (`1,200` steps, `eff_bs=8`, `H7-G` calc-tag-stripped `gsm8k_train` + `CachedMathKL` `kl_math_w=0.15` `16/16` verified base CoTs + `kl_w=0.12`, launched via `--detach-spawn` `launch_fanout_coordinator` in `cloud/launchers/modal_app.py`) → `cloud/dist/w7_{uniform,weighted}_3b.json`

| Metric | `base 3B` | `Wave-6B` (`1,200`) | `W7-Uniform` (`1,200`) | **`W7-Weighted` (`1,200`)** |
|---|---:|---:|---:|---:|
| **`hard_5x_suite val`** (`72`) | 1.4% | 38.9% (`28/72`) | 33.3% (`24/72`) | **40.3% (`29/72`)** *(new best)* |
| — `deep_state` (`val`) | 0.0% | 60.0% | 65.0% | **70.0%** *(+10.0 pts)* |
| — `symbolic_logic` (`val`) | 0.0% | **58.8%** | 47.1% | 35.3% *(12.5% share)* |
| — `algo_trace` (`val`) | 0.0% | 29.4% | 17.6% | **35.3%** *(+5.9 pts)* |
| — `arc_rule_induction` (`val`) | 5.6% | 5.6% | 0.0% | **16.7%** *(3× W6B)* |
| — `d >= 8` (`val`, `30`) | 0.0% | 23.3% | 23.3% | **23.3%** (`d=16: 33.3%`) |
| **`hard_5x_suite ood`** (`72`) | 1.4% | 22.2% (`16/72`) | **26.4% (`19/72`)** | 20.8% (`15/72`) |
| — `deep_state / symbolic_logic` (`ood`) | 0.0% / 0.0% | 35.0% / **52.9%** | **45.0% / 52.9%** | 30.0% / **52.9%** |
| — `arc_rule / algo_trace` (`ood`) | 0.0% / 0.0% | 0.0% / 0.0% | **5.9%** / 0.0% | 0.0% / 0.0% |
| **Untouched `benchmark.py` (`40`)** | 50.0% | **67.5% (`27/40`)** | 60.0% (`24/40`) | 57.5% (`23/40`) |
| **`ARC-Challenge` (`200` test)** | 41.0% | 76.0% (`152/200`) | 72.5% (`145/200`) | **77.0% (`154/200`)** *(new best)* |
| **`GSM8K` (`200` test)** | **81.0%** | 66.5% (`133/200`) | 66.0% (`132/200`) | **72.0% (`144/200`, `226s`)** *(+5.5 pts)* |
| **Cal / Held-Out PPL Ratio** | `1.000 / 1.000` | `0.9999 / 1.0054` | `0.9985 / 1.0089` | **`0.9950 / 1.0068`** *(PASS)* |

---

## 10. Wave 8 — Diagnostic, `algo_trace` OOD Breakthrough, Mix Rebalance & Native Math (`3B`)

### 10A. `W7-Weighted` 1-Budget Diagnostic (`ap-vK2vPwcFXQO1q1tmvUAP3h`, `328.3s`)
Source: `paradigms/wave7_diag.py` on `/vol/checkpoints/w7_weighted_3b_adapter` (`320` tokens) → `cloud/dist/wave7_results/w8_diag_w7_weighted.json`
1. **`GSM8K@320` (`144/200 = 72.0%`):** `calc_tag_or_format_drift = 0` (down from **`65/67` in Wave 6B**), `trace_syntax_leak = 0`, `truncated_no_hash = 0`. All `56/56` failures were `arithmetic_or_reasoning_error` with short terse CoTs (`mean_gen_tokens = 88.39`, `p50 = 82.0` vs `117.17` in Wave 6B), confirming that SFT on terse human `gsm8k_train` answers compressed Qwen2.5's native reasoning.
2. **`algo_trace ood` (`0/18`):** All `d <= 12` failures stemmed from ungrounded branch guessing in `loop_branch_acc` (`0/9`, skipping `(kx+i)%m1` and `qv%m2` before `T/E/F`), fused `raw%mod` in `array_cursor_trace` (`0/5`), fused `2*h+nv % 97` in `dual_mode_loop` (`0/4`), plus `320`-tok truncation on `d=16, 20` (`8/8`).

### 10B. Stage-1 `algo_trace` Isolation (`w8_algo_3b`, `ap-safgv0mB8EhnJcjBIfytnf`, `1953.9s`)
Source: `paradigms/wave8_atoms.py` (`_gen_algo_v5`, `450` steps, `train_s = 1764.0s`, `final_ce = 0.006`, `CalR = 0.99699`, `HOR = 0.99648`) → `cloud/dist/wave7_results/w8_algo_3b.json`
- Preserving named variables + adding 1-hop `{s}%{m1}={r1}`/`{y}%{m2}={r2}` branch grounding, `a{p}={raw}%{mod}={nv}`, `{h2}%97={nh}`, and prime moduli `5, 19` (OOD-disjoint from `13, 17`) cleared the Stage-1 gate overwhelmingly:
  - **`val`: `35.3% → 64.7%` (`11/17`)** (`array_cursor_trace 4/6 = 66.7%`, `dual_mode_loop 3/5 = 60.0%`, `loop_branch_acc 4/6 = 66.7%`, **`11/12 = 91.7%`** on `d <= 12`; only `d=16, 20` truncated at `320` tok).
  - **`ood`: `0.0% (W7) / 11.1% (W5B) → 38.9%` (`7/18`)** (`array_cursor_trace 3/5 = 60.0%`, `loop_branch_acc 4/9 = 44.4%`; `d=2: 1/1`, `d=4: 2/2`, `d=8: 2/3`, `d=12: 2/4`).
  - **`dev`: `52.9%` (`9/17`)**.

### 10C. Stage-2 Equal-Compute Certification (`W8-Rebal-HumanMath` vs `W8-Rebal-NativeMath`, `ap-Crmkg1VSFk4SoZlFD8wsL4` & `kl=0.14` Polish `ap-eS8mzYmTPZx6qn90DxnU5M`)
Source: `paradigms/wave8_cert.py` (`1,200` steps, `eff_bs=8`, rebalanced `16`-item mix: `5 arc, 4 algo, 3 symbolic_logic, 2 deep_state, 2 gsm8k_train`, `--algo-version v5`) → `cloud/dist/wave7_results/w8_rebal_{human,native}_3b.json` and `cloud/dist/wave7_results/w8_rebal_native_kl14_3b.json`
- **`W8-Rebal-HumanMath` (`h0`, `6362.0s`):** `W7` calc-stripped human `gsm8k_train` replay + `CachedMathKL(16, kl_math_w=0.15)`.
- **`W8-Rebal-NativeMath` (`h1`, `6803.9s`):** Pre-LoRA distilled `144/160` gold-verified native Qwen2.5-3B CoTs (`fallback_cots=0`) for `gsm8k_train` SFT replay + `CachedMathKL(32, kl_math_w=0.22)`.
- **`W8-Rebal-NativeMath (kl=0.14)` (`ap-eS8mzYmTPZx6qn90DxnU5M`, `5642.261s`):** Same `144/160` native CoT pool (`4,284,768` tokens, `skip=0`, `final_ce=0.0584`), dialed to `CachedMathKL(16, kl_math_w=0.14)`.

| Metric | `base 3B` | `Wave-6B` (`1,200`) | `W7-Weighted` (`1,200`) | `W8-Rebal-HumanMath` (`1,200`) | **`W8-Rebal-NativeMath` (`kl=0.22`)** | `W8-Rebal-NativeMath` (`kl=0.14`) |
|---|---:|---:|---:|---:|---:|---:|
| **`hard_5x_suite val`** (`72`) | 1.4% | 38.9% (`28/72`) | 40.3% (`29/72`) | 45.8% (`33/72`) | **51.4% (`37/72`)** *(36.7× base, best)* | 48.6% (`35/72`) |
| — `deep_state` (`val`) | 0.0% | 60.0% | 70.0% | 60.0% | **75.0%** *(best)* | 70.0% |
| — `symbolic_logic` (`val`) | 0.0% | **58.8%** | 35.3% | 47.1% | 52.9% *(+17.6 pts vs W7-W)* | 52.9% |
| — `algo_trace` (`val`) | 0.0% | 29.4% | 35.3% | 58.8% | 58.8% *(2× W6B)* | **64.7%** *(new best)* |
| — `arc_rule_induction` (`val`) | 5.6% | 5.6% | **16.7%** | **16.7%** | **16.7%** | 5.6% |
| — `d >= 8` (`val`, `30`) | 0.0% | 23.3% | 23.3% | 30.0% (`9/30`) | **43.3% (`13/30`)** *(nearly 2× W7)* | **43.3% (`13/30`)** |
| **`hard_5x_suite ood`** (`72`) | 1.4% | 22.2% (`16/72`) | 20.8% (`15/72`) | 31.9% (`23/72`) | **38.9% (`28/72`)** *(27.8× base, best)* | 29.2% (`21/72`) |
| — `deep_state` (`ood`) | 0.0% | 35.0% | 30.0% | 35.0% | **45.0%** *(ties best)* | 30.0% |
| — `symbolic_logic` (`ood`) | 0.0% | 52.9% | 52.9% | 47.1% | **64.7%** *(new best)* | 35.3% |
| — `algo_trace` (`ood`) | 0.0% | 0.0% | 0.0% | **44.4%** (`8/18`) | **44.4%** (`8/18`) | **44.4%** (`8/18`) |
| — `arc_rule_induction` (`ood`) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **5.9%** *(ties best)* |
| — `d >= 8` (`ood`, `40`) | 0.0% | — | 12.5% (`5/40`) | 25.0% (`10/40`) | **35.0% (`14/40`)** *(2.8× W7-W)* | 20.0% (`8/40`) |
| **Untouched `benchmark.py` (`40`)** | 50.0% | 67.5% (`27/40`) | 57.5% (`23/40`) | 60.0% (`24/40`) | 52.5% (`21/40`) *(`val: 62.5%`)* | **70.0% (`28/40`)** *(`val: 68.8%, dev: 70.8%`, new best)* |
| **`ARC-Challenge` (`200` test)** | 41.0% | 76.0% (`152/200`) | **77.0% (`154/200`)** | 72.0% (`144/200`) | 60.5% (`121/200`) | 66.5% (`133/200`) *(+6.0 pts vs kl=0.22)* |
| **`GSM8K` (`200` test)** | **81.0%** | 66.5% (`133/200`) | 72.0% (`144/200`) | 66.0% (`132/200`) | **78.0% (`156/200`)** *(+12.0 pts vs h0)* | **78.0% (`156/200`)** *(ties kl=0.22)* |
| **Cal / Held-Out PPL Ratio** | `1.000 / 1.000` | `0.9999 / 1.0054` | `0.9950 / 1.0068` | `0.9936 / 1.0046` | **`0.9983 / 1.0037`** *(PASS)* | **`0.9949 / 1.0052`** *(PASS)* |

**Key Wave 8 findings:**
1. **`W8-Rebal-NativeMath` (`kl=0.22`) cleared `50%+` on `hard_5x_suite val` (`51.4%`) and `38.9%` on `ood` (`d>=8` doubled to `43.3% val / 35.0% ood`), while boosting `GSM8K` by `+12.0 pts` (`66.0% → 78.0%`, within `-3.0 pts` of `base 3B`)** with zero fluency loss (`CalR=0.9983, HOR=1.0037`).
2. **Compounding worked cleanly on `algo_trace`:** Unified `3B` matched or beat Stage-1 (`val = 58.8%` at `kl=0.22` and **`64.7%`** at `kl=0.14`; `ood = 44.4%` vs `0.0%` in W6B/W7).
3. **Observed `ARC-C` / `benchmark.py` tradeoff at `kl=0.22`:** `kl_math_w=0.22` + verbose native CoT replay lifted `hard_5x` and `GSM8K` sharply, while pulling `ARC-Challenge` (`72.0% → 60.5%`) and `benchmark.py dev` (`58.3% → 45.8%`; `val` stayed `62.5%`) relative to `HumanMath` (`72.0% ARC-C, 60.0% benchmark.py`) and `W7-Weighted` (`77.0% ARC-C`).
4. **`kl=0.14` polish (`W8-Rebal-NativeMath kl=0.14`) validated the Pareto knob:** Lowering `kl_math_w` to `0.14` (`16` entries) preserved **`78.0%` `GSM8K`** and **`43.3%` `d>=8` `val`**, lifted **`benchmark.py` to an all-time best `70.0%` (`28/40`)**, **`algo_trace val` to `64.7%`**, and **`ARC-Challenge` by `+6.0 pts` (`60.5% → 66.5%`)**, at the cost of `-2.8 pts` on `hard_5x val` (`51.4% → 48.6%`) and `-9.7 pts` on `hard_5x ood` (`38.9% → 29.2%`). Thus `kl=0.22` remains the overall `hard_5x` winner (`51.4% val / 38.9% ood`), while `kl=0.14` is the best general-transfer checkpoint (`70.0% benchmark.py / 78.0% GSM8K`).

### 10D. `0.5B` Scaling Comparison (`W8-0.5B-NativeMath`, `ap-jjE260OkoMa3CA6uLyi2wl`)
Source: `paradigms/wave8_cert.py` (`Qwen/Qwen2.5-0.5B-Instruct`, `--math-mode native --algo-version v5 --steps 1200 --micro-bs 4 --grad-accum 2 --native-cand-limit 240`, `4,368,880` tokens, `skip=0`, `train_s=2286.16s`, `final_ce=0.1024`, `mean_kl=0.0069`, `mean_math_kl=0.0372`, `31/240` verified native base CoTs, `fallback_cots=0`) → `cloud/dist/wave7_results/w8_05b_native.json`

| Model | `hard_5x val` (`d≥8`) | `hard_5x ood` (`d≥8`) | `deep_state` (val/ood) | `symbolic_logic` (val/ood) | `algo_trace` (val/ood) | `arc_rule` (val/ood) | `benchmark.py` | `GSM8K (200)` | `ARC-C (200)` | `CalR / HOR` |
|---|---|---|---|---|---|---|---|---|---|---|
| `0.5B` Phase 2 baseline | `0.0%` (2A, `0/72`) / `1.4%–2.8%` (2B) | — | — | — | — | — | — | — | — | — |
| **`0.5B` `W8-0.5B-NativeMath` (`1,200`)** | **30.6%** (`22/72`, `d≥8`: **16.7%**, `5/30`) | **11.1%** (`8/72`, `d≥8`: **2.5%**, `1/40`) | **45.0% / 10.0%** | **35.3% / 17.6%** | **35.3% / 16.7%** | **5.6% / 0.0%** | **27.5%** (`11/40`, `val: 31.3%`) | **31.5%** (`63/200`) | **33.5%** (`67/200`) | `1.0016 / 1.0280` *(PASS)* |
| **`3B` `W8-Rebal-NativeMath` (`kl=0.22, 1,200`)** | **51.4%** (`37/72`, `d≥8`: **43.3%**, `13/30`) | **38.9%** (`28/72`, `d≥8`: **35.0%**, `14/40`) | **75.0% / 45.0%** | **52.9% / 64.7%** | **58.8% / 44.4%** | **16.7% / 0.0%** | **52.5%** (`21/40`, `val: 62.5%`) | **78.0%** (`156/200`) | **60.5%** (`121/200`) | `0.9983 / 1.0037` *(PASS)* |

**`0.5B` vs `3B` scaling findings:**
1. **Wave 8 recipe transfers strongly to `0.5B` on in-distribution reasoning (`+27.8 to +29.2 pts` over Phase 2B):** `W8-0.5B-NativeMath` jumped from `0.0%` (`0/72` Phase 2A) / `1.4%–2.8%` (Phase 2B) to **`30.6%` (`22/72`) `val`** (`deep_state 45.0%`, `symbolic_logic 35.3%`, `algo_trace 35.3%`, `d>=8: 16.7%`) and **`11.1%` (`8/72`) `ood`** while passing G5 fluency (`CalR=1.0016, HOR=1.0280`, `passes_g5_ppl=true`).
2. **Capacity bottleneck at `0.5B` on OOD depth & native math (`-20.8 pts` val / `-27.8 pts` ood / `-46.5 pts` GSM8K vs `3B`):** `0.5B` retained `~59.5%` of `3B`'s `val` accuracy (`30.6%` vs `51.4%`), but fell sharply on `ood` (`11.1%` vs `38.9%`, `d>=8 ood`: `2.5%` `1/40` vs `35.0%` `14/40`, `ood truncated_rate=20.8%` vs `8.3%` on `val`) and `GSM8K` (`31.5%` vs `78.0%`), where base `0.5B` produced only `31/240` verified native CoTs (vs `144/160` at `3B`).

### 10E. Untruncated `@512` Diagnostic on `W8-Rebal-NativeMath` (`kl=0.22`, `ap-dBe2gkn19kgylpHBES0faD` `h0`)
Source: `paradigms/wave7_diag.py` on `/vol/checkpoints/w8_rebal_native_3b_adapter` (`r=32, alpha=64.0, 504 tensors, 252 merged`, `1323.26s`) → `cloud/dist/wave7_results/w8_diag_native_3b_512.json`. Note: `@320` remains the apples-to-apples headline comparison against Waves 4–8; `@512` isolates the untruncated token-budget ceiling.

| Benchmark / Slice | `@320` (Headline) | `@512` (Untruncated Ceiling) | Delta (`+` Recovered / `-` Regressed) | `@320 → @512` `truncated_no_hash` |
|---|---:|---:|---|---|
| **`hard_5x_suite val`** (`72`) | **51.4%** (`37/72`) | **58.3%** (`42/72`) | **+6.9 pts** (`+5 / -0`) | `6 (8.3%) → 0 (0.0%)` |
| — `deep_state` / `symbolic_logic` (`val`) | `75.0%` (`15/20`) / `52.9%` (`9/17`) | `75.0%` (`15/20`) / **`58.8%`** (`10/17`) | `0.0 / +5.9 pts` | `val_symbolic_logic_d15_1` recovered |
| — `algo_trace` / `arc_rule` (`val`) | `58.8%` (`10/17`) / `16.7%` (`3/18`) | **`82.4%`** (`14/17`) / `16.7%` (`3/18`) | **+23.5 pts** / `0.0 pts` | `d16: 0/3 → 3/3`, `d20: 0/2 → 1/2` |
| — `d >= 8` (`val`, `30`) | `43.3%` (`13/30`) | **60.0%** (`18/30`) | **+16.7 pts** | `value_or_branch=15`, `wrong_rule=15` |
| **`hard_5x_suite ood`** (`72`) | **38.9%** (`28/72`) | **47.2%** (`34/72`) | **+8.3 pts** (`+6 / -0`) | `9 (12.5%) → 2 (2.8%)` |
| — `deep_state` / `symbolic_logic` (`ood`) | `45.0%` (`9/20`) / `64.7%` (`11/17`) | `45.0%` (`9/20`) / `64.7%` (`11/17`) | `0.0 / 0.0 pts` | `value_or_branch=19→20`, `wrong_rule=16` |
| — `algo_trace` / `arc_rule` (`ood`) | `44.4%` (`8/18`) / `0.0%` (`0/17`) | **`77.8%`** (`14/18`) / `0.0%` (`0/17`) | **+33.3 pts** / `0.0 pts` | `d12: 2/4→3/4, d16: 0/4→4/4, d20: 0/4→1/4` |
| — `d >= 8` (`ood`, `40`) | `35.0%` (`14/40`) | **50.0%** (`20/40`) | **+15.0 pts** | `ood mean_tok: 214.04 → 233.06` |
| **`GSM8K` (`200` test)** | **78.0%** (`156/200`) | **80.0%** (`160/200`) | **+2.0 pts** (`+4 / -0`) | `9 (4.5%) → 1 (0.5%)` (`arith: 35→39`) |

**Key `@512` diagnostic findings:**
1. **Zero regressions and near-complete truncation elimination:** Raising `max_new_tokens` from `320` to `512` recovered `+5 val`, `+6 ood`, and `+4 GSM8K` items with `0` regressions (`trace_syntax_leak=0`, `calc_tag_or_format_drift=0` on GSM8K), lifting `GSM8K` to **`80.0%`** (within `-1.0 pt` of `base 3B` `81.0%`) and `hard_5x_suite` to **`58.3% val / 47.2% ood`** (**`60.0% val / 50.0% ood`** on `d >= 8`).
2. **`algo_trace` generalizes strongly to `d=16` once untruncated:** Every `algo_trace` `d=16` item passed at `@512` (**`3/3` `val`**, **`4/4` `ood`**), pushing `algo_trace` to **`82.4% val / 77.8% ood`**.
3. **Remaining `arc_rule_induction` failures (`16.7% val / 0.0% ood`) have `0` truncations:** All `15/18` `val` and `17/17` `ood` failures are rule-induction/execution misses (`wrong_rule_or_exec`), motivating verifier-guided GRPO (`paradigms/wave9_arc_grpo.py`).

---

## 11. Modal Artifacts & Completed Detached Runs (`w8_05b_native`, `w8_rebal_native_kl14_3b`, `w8_diag_native_3b_512`, `w9_arc_grpo_3b`)
- **Saved on `ai-model-testin-ckpts`:** `checkpoints/w8_{diag_w7_weighted,diag_native_3b_512,algo_3b,rebal_human_3b,rebal_native_3b,rebal_native_kl14_3b,05b_native}.json`, `checkpoints/w9_arc_grpo_3b.json`, and adapters `w8_{algo,rebal_human,rebal_native,rebal_native_kl14}_3b_adapter`, `w8_05b_native_adapter`, and `w9_arc_grpo_3b_adapter` (`w8_rebal_native_3b_adapter` also downloaded locally to `best_ckpt/w8_rebal_native_3b_adapter/lora_adapter.pt`, `.gitignore`d; `w8_rebal_native_kl14_3b_adapter`: `504` tensors, `114.34 MB`; `w8_05b_native_adapter`: `336` tensors, `33.67 MB`; `w9_arc_grpo_3b_adapter`: `504` tensors, `57.25 MB`).
- **Completed `0.5B` scaling run (`w8_05b_native`):**
  - Earlier detached attempt `ap-XBYJORkH6x0OwxAinWrpuf` reached `step=900/1200` (`ce=0.1307, kl=0.0032, mkl=0.0184, skip=0, elapsed=1752.3s`) before receiving a cancellation signal at `2026-12-17 06:28 IST` with no volume artifacts.
  - Re-launched via `--detach-spawn` as **`ap-jjE260OkoMa3CA6uLyi2wl`** (`stopped` `2026-12-17 10:15 IST`, `train_s=2286.16s`, `final_ce=0.1024`, `skip=0`), and fetched to `cloud/dist/wave7_results/w8_05b_native.json` (`30.6% val / 11.1% ood / 27.5% benchmark.py / 31.5% GSM8K / 33.5% ARC-C`).
  - Command: `python paradigms/wave8_cert.py --model-dir Qwen/Qwen2.5-0.5B-Instruct --math-mode native --algo-version v5 --steps 1200 --micro-bs 4 --grad-accum 2 --native-cand-limit 240 --save-adapter-dir /vol/checkpoints/w8_05b_native_adapter --output-json /vol/checkpoints/w8_05b_native.json`
- **Completed `3B` `kl_math_w=0.14` polish run (`w8_rebal_native_kl14_3b`):**
  - Launched via `--detach-spawn` as **`ap-eS8mzYmTPZx6qn90DxnU5M`** (`stopped` `2026-12-17 12:04 IST`, `train_s=5642.261s`, `final_ce=0.0584`, `skip=0`) after landing transient HF `datasets-server` retry/cache protection in `paradigms/wave4_full_suite.py`, and fetched to `cloud/dist/wave7_results/w8_rebal_native_kl14_3b.json` (`48.6% val / 29.2% ood / 70.0% benchmark.py / 78.0% GSM8K / 66.5% ARC-C`; `$2.06` Modal credit remaining after run).
  - Command: `python paradigms/wave8_cert.py --model-dir Qwen/Qwen2.5-3B-Instruct --math-mode native --algo-version v5 --steps 1200 --kl-math-w 0.14 --math-kl-entries 16 --save-adapter-dir /vol/checkpoints/w8_rebal_native_kl14_3b_adapter --output-json /vol/checkpoints/w8_rebal_native_kl14_3b.json`
- **Completed Wave 9 `arc_rule_induction` GRPO run (`w9_arc_grpo_3b`, `ap-dBe2gkn19kgylpHBES0faD` `h1`):**
  - `stopped` `2026-12-17 13:36 IST` (`train_s=4163.402s`, `skipped_opt_steps=0`), fetched to `cloud/dist/wave7_results/w9_arc_grpo_3b.json` (`$0.64` Modal credit remaining against `$30.00` Starter tier: `$29.43` metered, `$29.36` credits used, `$0.00` billed).
  - Command: `python paradigms/wave9_arc_grpo.py --model-dir Qwen/Qwen2.5-3B-Instruct --load-adapter-dir /vol/checkpoints/w8_rebal_native_3b_adapter --steps 100 --prompts-per-step 2 --group-size 6 --rollout-batch-size 6 --extra-eval-tokens 512 --save-adapter-dir /vol/checkpoints/w9_arc_grpo_3b_adapter --output-json /vol/checkpoints/w9_arc_grpo_3b.json`

---

## 12. Wave 9 — Verifier-Guided GRPO on `arc_rule_induction` (`w9_arc_grpo_3b`, `ap-dBe2gkn19kgylpHBES0faD` `h1`)
Source: `paradigms/wave9_arc_grpo.py` (warm-started by merging `w8_rebal_native_3b_adapter` `r=32, alpha=64.0, 252 merged/unwrapped`, fresh `LoRA r=16, alpha=32.0`, `100` steps × `2` prompts/step × `G=6` rollouts at `T=0.8, top_p=0.95, max_new_tokens=256`, `clip_eps=0.2, beta_kl=0.04`, `sft_replay_weight=0.15`, `kl_w=0.12`, `kl_math_w=0.10`, `152/160` verified native base CoTs, `fallback_cots=0`, `train_s=4163.402s`) → `cloud/dist/wave7_results/w9_arc_grpo_3b.json`

| Metric | `W8-Rebal-NativeMath` (`kl=0.22`) `@320` (`@512`) | **`W9-ARC-GRPO` (`100` steps) `@320` (`@512`)** | Delta (`W9` vs `W8` at `@320` / `@512`) |
|---|---|---|---|
| **`hard_5x_suite val`** (`72`) | **51.4%** (`37/72`) / **58.3%** (`42/72`) | **51.4%** (`37/72`) / 56.9% (`41/72`) | `0.0 pts` / `-1.4 pts` (`trunc: 11.1% / 1.4%`) |
| — `deep_state` (`val`) | 75.0% / 75.0% | **75.0%** / **75.0%** | `0.0 / 0.0 pts` |
| — `symbolic_logic` (`val`) | 52.9% / **58.8%** | 52.9% / 52.9% | `0.0 / -5.9 pts` |
| — `algo_trace` (`val`) | 58.8% / **82.4%** | **58.8%** / **82.4%** | `0.0 / 0.0 pts` |
| — `arc_rule_induction` (`val`) | **16.7%** / **16.7%** | **16.7%** / **16.7%** | `0.0 / 0.0 pts` |
| — `d >= 8` (`val`, `30`) | 43.3% (`13/30`) / **60.0%** (`18/30`) | 43.3% (`13/30`) / 56.7% (`17/30`) | `0.0 / -3.3 pts` (`d16: 83.3%`, `d20: 25.0%` `@512`) |
| **`hard_5x_suite ood`** (`72`) | **38.9%** (`28/72`) / **47.2%** (`34/72`) | 37.5% (`27/72`) / 45.8% (`33/72`) | `-1.4 pts` / `-1.4 pts` (`trunc: 15.3% / 1.4%`) |
| — `deep_state` (`ood`) | **45.0%** / **45.0%** | 35.0% / 35.0% | `-10.0 / -10.0 pts` |
| — `symbolic_logic` (`ood`) | 64.7% / 64.7% | **70.6%** / **70.6%** *(new best)* | **+5.9 / +5.9 pts** |
| — `algo_trace` (`ood`) | 44.4% / **77.8%** | **44.4%** / **77.8%** | `0.0 / 0.0 pts` |
| — `arc_rule_induction` (`ood`) | 0.0% / 0.0% | 0.0% / 0.0% | `0.0 / 0.0 pts` |
| — `d >= 8` (`ood`, `40`) | **35.0%** (`14/40`) / **50.0%** (`20/40`) | 32.5% (`13/40`) / 47.5% (`19/40`) | `-2.5 / -2.5 pts` |
| **Untouched `benchmark.py` (`40`)** | **52.5%** (`21/40`, `val: 62.5%`) | 50.0% (`20/40`, `val: 56.3%`, `dev: 45.8%`) | `-2.5 pts` |
| **`ARC-Challenge` (`200` test)** | 60.5% (`121/200`) | **62.0%** (`124/200`) | **+1.5 pts** |
| **`GSM8K` (`200` test)** | 78.0% (`156/200`, `@512: 80.0%`) | **79.5%** (`159/200` `@320`) | **+1.5 pts** *(vs W8 `@320`)* |
| **Cal / Held-Out PPL Ratio** | `0.9983 / 1.0037` | **`0.9986 / 0.9987`** *(PASS)* | Fluency preserved |

**Key Wave 9 findings:**
1. **Reward-sparsity diagnosis (`arc_rule_induction` flat at `16.7% val / 0.0% ood`):** Starting from `w8_rebal_native_3b` with only `6.0%` rollout pass rate (`mean_pass_rate=0.06`, `mean_reward=0.1548`, `mean_premature_rate=0.0`), **`77.5%` (`155/200`) of sampled prompts and `61/100` steps had zero reward variance** (`skipped_zero_var_prompts=155`, `skipped_zero_var_steps=61`, `mean_grpo_loss=2e-05`, `mean_grpo_kl=0.00038`), leaving too few positive rollouts for GRPO to shift rule-induction accuracy in 100 steps.
2. **Non-ARC capabilities stayed intact or nudged up (`symbolic_logic ood: 70.6%`, `GSM8K: 79.5%`, `ARC-C: 62.0%`):** SFT replay (`0.15`, `mean_sft_ce=0.0232`) + native MathKL (`0.10`, `mean_math_kl=0.00028`) + CalKL (`mean_cal_kl=0.00091`) lifted `symbolic_logic ood` to a new best **`70.6%`**, `GSM8K` (`@320`) to **`79.5%`**, and `ARC-Challenge` to **`62.0%`**, with zero fluency regression (`CalR=0.9986, HOR=0.9987`).
3. **Next unlock for `arc_rule_induction`:** Pure on-policy GRPO from a `6%` policy starves on `G=6`; solving `arc_rule_induction` requires either a targeted SFT Stage-1 warmup on `_gen_arc_v4` (`d=1..4` to raise base pass rate above `~25–30%`) before GRPO, or larger `G` / rejection-sampled SFT over verified rollouts.


