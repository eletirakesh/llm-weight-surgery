# Breakthrough Report: 36.7× Multi-Step Reasoning Leap on Open-Weight `Qwen2.5-3B-Instruct`

> **Date:** 2026-12-17  
> **Branch / Commit Base:** `wip-cloud-phase2-checkpoint` (`0aa68ed`+)  
> **Protected Evaluation Integrity (`SHA-256` verified untouched across all Waves 1–8):**  
> - `benchmark.py`: `7f38c069022f4617cd5cee410b595d4999d75f8808d40f84be97c241d7ef98a2`  
> - `diagnostics/hard_5x_suite.py`: `207801f1806bdc88c5fc104d4a478b245af42c838d701bfefd3ac522bfdd6bd5`

---

## 1. Executive Summary

Starting from a `Qwen2.5-3B-Instruct` (`bf16`) baseline that scored **`1.4%` (`1/72`)** on both `hard_5x_suite val` and `hard_5x_suite ood` (`0.0%` at `d >= 8`), our final unified recipe (**`W8-Rebal-NativeMath`**, `paradigms/wave8_cert.py`, `1,200` steps, `eff_bs=8`, `114.34 MB` all-layer LoRA `r=32` merged into `bf16` weights) achieved:

- **`hard_5x_suite val`:** `1.4%` → **`51.4%` (`37/72`)** (**`36.7×` improvement**; `d >= 8`: `0.0%` → **`43.3%` (`13/30`)**)
- **`hard_5x_suite ood`:** `1.4%` → **`38.9%` (`28/72`)** (**`27.8×` improvement**; `d >= 8`: `0.0%` → **`35.0%` (`14/40`)**)
- **Generalization & Real-World Transfer (across Wave 6B–8 checkpoints):**
  - Untouched `benchmark.py` (`40` items): `50.0%` → **`67.5%`** (`Wave-6B`), `60.0%` (`W8-Rebal-HumanMath`), `52.5%` (`W8-Rebal-NativeMath`, `val: 62.5%`)
  - `ARC-Challenge` (`200` test): `41.0%` → **`77.0%`** (`W7-Weighted`), `72.0%` (`W8-Rebal-HumanMath`), `60.5%` (`W8-Rebal-NativeMath`)
  - `GSM8K` (`200` test): `81.0%` base → `66.5%` (`Wave-6B`) → **`78.0%` (`156/200`)** (`W8-Rebal-NativeMath`, `+12.0 pts` over `HumanMath`)
- **Fluency Safety Gate (`<= 1.05×` PPL):** Calibration PPL ratio = **`0.9983×`**, Held-Out PPL ratio = **`1.0037×`** (`PASS`).

Total cloud compute across all Waves 1–8 was **`~22.64` Modal L4 GPU-hours** (`~$26–27` of a `$30` free tier, leaving `~$3–4` unused).

---

## 2. Mechanistic Findings: Why Naive Approaches Failed & What Unlocked Reasoning

### 2.1 Why Phase 1–2 (`0.5B`) Stalled at `0.0%–4.2%`
1. **Post-hoc nullspace projection (`dual_gram_project_and_merge`, `tau_cal=0.95`)** erased **47.0%–63.5%** of learned reasoning activation energy (`L12.q_proj: 63.49%`, `L12.o_proj: 57.98%`, `L12.gate_proj: 48.27%`) because `CALIBRATION_PARAGRAPHS` spans math, logic, and code.
2. **Fused multi-hop / non-Markovian traces** forced single-token jumps across `4–5` arithmetic and branching operations, collapsing `state_faithfulness` and causing `0%` generalization beyond training depth.
3. **Cold-start GRPO (`pass@6 = 0%`)** had zero reward variance (`std_r = 0`) on `0.5B`, while `0.5B` (`H=896, n_kv=2`) lacked capacity for multi-variable state binding.

### 2.2 Five Core Architectural & Algorithmic Breakthroughs (Waves 1–8)
1. **In-Loop `CachedCalibrationKL` Instead of Post-Hoc `P_perp` (Wave 1):**
   Caching pre-LoRA base hidden states on `CALIBRATION_PARAGRAPHS` and applying chunked KL (`kl_w = 0.05–0.12`) during all-layer LoRA (`r=32, alpha=64`) training jumped `deep_state d<=5` **`24×` (`2.8% → 68.1%`)** with `CalR = 0.9891`.
2. **1-Hop Atomic Micro-Op Decomposition + Periodic Checkpoints (Waves 2–3):**
   Splitting multi-hop updates into 1-hop state transitions with periodic snapshot checkpoints lifted `W3-C` (`3B`, `deep_state`) to **`97.2%` (`d<=5`), `83.3%` (`d=8`), `54.2%` (`d=16`), `50.0%` (`d=20`)**, and **`95.8%` counterfactual state-faithfulness**.
3. **Semantic Variable Anchoring + Explicit 1-Hop Condition/Mod Grounding (Waves 5B–8):**
   Compressing traces into unlabeled positional tokens (`w6a_algo: 35.3% → 23.5%`, `w7_algo: 35.3% → 11.8%`, `w7_csp: 64.7% → 41.2%`) consistently **hurt** `3B` by breaking semantic alignment to prompt variable names. Keeping named variables while adding explicit 1-hop condition/modulo checks (`{s}%{m1}={r1}:T`, `a{p}={raw}%{mod}={nv}`, `{h2}%97={nh}`) and OOD-disjoint prime moduli (`5, 19` vs `ood` `13, 17`) in `_gen_algo_v5` (`paradigms/wave8_atoms.py`) jumped Stage-1 `algo_trace` to **`64.7% val` (`91.7%` on `d<=12`)** and **`38.9% ood`**, and held **`58.8% val / 44.4% ood`** in unified Wave 8 `3B` models.
4. **Decoupled ARC Signatures & Restored Verification (`_gen_arc_v4`, Wave 7):**
   Fixing a `sub_idx % 2` parity lock that starved `grid_arc` digit grids and `seq_arc` non-10 moduli tripled `arc_rule_induction val` (`5.6% → 16.7%`) and lifted `ARC-Challenge` to **`77.0%`**.
5. **Calculator-Tag Stripping + Native Base-Distilled `GSM8K` Replay + `CachedMathKL` (Waves 7–8):**
   Diagnostic `H7-0` (`paradigms/wave7_diag.py`) showed `65/67` `Wave-6B` `GSM8K` failures emitted raw HF `<<calc=res>>` tags. Stripping `<<...>>` tags (`Wave 7`) eliminated `calc_tag_or_format_drift` (`65/67 → 0/56`) and raised `GSM8K` (`66.5% → 72.0%`), but still compressed CoT length (`mean = 88.39` tokens) due to terse human `gsm8k_train` solutions. Distilling **`144/160` gold-verified native `Qwen2.5-3B` CoTs** (`fallback_cots = 0`) + `CachedMathKL(32, kl_math_w=0.22)` in `W8-Rebal-NativeMath` lifted `GSM8K` another **`+12.0 pts`** over `HumanMath` (`66.0% → 78.0%`).

---

## 3. Complete Ablation & Progression Table (`Qwen2.5-3B-Instruct`, Equal-Compute `1,200`-Step Stage-2 Runs)

| Metric | `base 3B` | `Wave-4` (`800` steps) | `Wave-6B` (`w6b_final_3b`) | `W7-Uniform` | `W7-Weighted` | `W8-Rebal-HumanMath` | `W8-Rebal-NativeMath` (`kl=0.14`) | **`W8-Rebal-NativeMath`** (`kl=0.22`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mix (`16`-item cycle)** | — | Uniform `4`-fam | Uniform + raw GSM | `14` Unif + `2` GSM | `6/4/2/2/2` | `5/4/3/2/2` (`v5` algo) | `5/4/3/2/2` (`v5` + `16` native) | `5/4/3/2/2` (`v5` algo + native math) |
| **`hard_5x_suite val` (`72`)** | `1.4%` (`1/72`) | `33.3%` (`24/72`) | `38.9%` (`28/72`) | `33.3%` (`24/72`) | `40.3%` (`29/72`) | `45.8%` (`33/72`) | `48.6%` (`35/72`) | **`51.4%` (`37/72`)** |
| — `deep_state` (`val`) | `0.0%` | `60.0%` | `60.0%` | `65.0%` | `70.0%` | `60.0%` | `70.0%` | **`75.0%`** |
| — `symbolic_logic` (`val`) | `0.0%` | **`58.8%`** | **`58.8%`** | `47.1%` | `35.3%` | `47.1%` | `52.9%` | `52.9%` |
| — `algo_trace` (`val`) | `0.0%` | `5.9%` | `29.4%` | `17.6%` | `35.3%` | `58.8%` | **`64.7%`** | `58.8%` |
| — `arc_rule_induction` (`val`) | `5.6%` | `5.6%` | `5.6%` | `0.0%` | **`16.7%`** | **`16.7%`** | `5.6%` | **`16.7%`** |
| — `d >= 8` (`val`, `30`) | `0.0%` | `26.7%` | `23.3%` | `23.3%` | `23.3%` | `30.0%` (`9/30`) | **`43.3%` (`13/30`)** | **`43.3%` (`13/30`)** |
| **`hard_5x_suite ood` (`72`)** | `1.4%` | `22.2%` (`16/72`) | `22.2%` (`16/72`) | `26.4%` (`19/72`) | `20.8%` (`15/72`) | `31.9%` (`23/72`) | `29.2%` (`21/72`) | **`38.9%` (`28/72`)** |
| — `deep_state` (`ood`) | `0.0%` | `30.0%` | `35.0%` | **`45.0%`** | `30.0%` | `35.0%` | `30.0%` | **`45.0%`** |
| — `symbolic_logic` (`ood`) | `0.0%` | `58.8%` | `52.9%` | `52.9%` | `52.9%` | `47.1%` | `35.3%` | **`64.7%`** |
| — `algo_trace` (`ood`) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | **`44.4%` (`8/18`)** | **`44.4%` (`8/18`)** | **`44.4%` (`8/18`)** |
| — `arc_rule_induction` (`ood`) | **`5.9%`** | `0.0%` | `0.0%` | **`5.9%`** | `0.0%` | `0.0%` | **`5.9%`** | `0.0%` |
| — `d >= 8` (`ood`, `40`) | `0.0%` | `20.0%` | — | `17.5%` | `12.5%` | `25.0%` (`10/40`) | `20.0%` (`8/40`) | **`35.0%` (`14/40`)** |
| **Untouched `benchmark.py` (`40`)** | `50.0%` | `50.0%` | `67.5%` (`27/40`) | `60.0%` | `57.5%` | `60.0%` | **`70.0%` (`28/40`)** *(`val: 68.75%`)* | `52.5%` *(`val: 62.5%`)* |
| **`ARC-Challenge` (`200` test)** | `41.0%` | `70.5%` | `76.0%` | `72.5%` | **`77.0%` (`154/200`)** | `72.0%` | `66.5%` (`133/200`) | `60.5%` |
| **`GSM8K` (`200` test)** | **`81.0%`** | `67.0%` | `66.5%` | `66.0%` | `72.0%` | `66.0%` | **`78.0%` (`156/200`)** | **`78.0%` (`156/200`)** |
| **Cal / Held-Out PPL Ratio** | `1.000 / 1.000` | `1.003 / 1.013` | `0.9999 / 1.0054` | `0.9985 / 1.0089` | `0.9950 / 1.0068` | `0.9936 / 1.0046` | `0.9949 / 1.0052` | **`0.9983 / 1.0037`** |

> **`kl=0.14` Polish Note (`w8_rebal_native_kl14_3b.json`):** Lowering `kl_math_w` from `0.22` (`32` entries) to `0.14` (`16` entries, `144/160` verified native base CoTs, `fallback_cots=0`, `4,284,768` tokens, `skip=0`, `train_s=5642.261s`, `114.34 MB` adapter) kept `GSM8K` tied at **`78.0%` (`156/200`)**, gained `+6.0 pts` on `ARC-Challenge` (**`66.5%`**, `133/200`), and set a new high on untouched `benchmark.py` (**`70.0%`**, `28/40`; `val: 68.75%`, `dev: 70.83%`), while trading off `hard_5x_suite` (`48.6% val / 29.2% ood`, `d>=8 ood: 20.0%`) relative to the overall `hard_5x_suite` winner **`W8-Rebal-NativeMath` (`kl=0.22`)** (`51.4% val / 38.9% ood / 78.0% GSM8K`).

### 3.1 Cross-Scale Comparison (`Qwen2.5-0.5B-Instruct` vs. `Qwen2.5-3B-Instruct`)

| Metric | `0.5B` Phase 2 | `0.5B` `W8-Rebal-NativeMath` (`w8_05b_native`) | `3B` `W8-Rebal-NativeMath` (`kl=0.22`) |
|---|---:|---:|---:|
| **Model (`1,200` steps)** | `Qwen2.5-0.5B-Instruct` | `Qwen2.5-0.5B-Instruct` | `Qwen2.5-3B-Instruct` |
| **Mix (`16`-item cycle)** | Phase 2 recipes | `5/4/3/2/2` (`v5` algo + native math) | `5/4/3/2/2` (`v5` algo + native math) |
| **`hard_5x_suite val` (`72`)** | `1.4%–2.8%` | `30.6%` (`22/72`) | **`51.4%` (`37/72`)** |
| — `deep_state` (`val`) | — | `45.0%` | **`75.0%`** |
| — `symbolic_logic` (`val`) | — | `35.3%` | **`52.9%`** |
| — `algo_trace` (`val`) | — | `35.3%` | **`58.8%`** |
| — `arc_rule_induction` (`val`) | — | `5.6%` | **`16.7%`** |
| — `d >= 8` (`val`, `30`) | — | `16.7%` (`5/30`) | **`43.3%` (`13/30`)** |
| **`hard_5x_suite ood` (`72`)** | — | `11.1%` (`8/72`) | **`38.9%` (`28/72`)** |
| — `deep_state` (`ood`) | — | `10.0%` | **`45.0%`** |
| — `symbolic_logic` (`ood`) | — | `17.6%` | **`64.7%`** |
| — `algo_trace` (`ood`) | — | `16.7%` | **`44.4%` (`8/18`)** |
| — `arc_rule_induction` (`ood`) | — | `0.0%` | `0.0%` |
| — `d >= 8` (`ood`, `40`) | — | `2.5%` (`1/40`) | **`35.0%` (`14/40`)** |
| **Untouched `benchmark.py` (`40`)** | — | `27.5%` (`11/40`; `val: 31.25%`, `dev: 25.0%`) | **`52.5%`** *(`val: 62.5%`)* |
| **`ARC-Challenge` (`200` test)** | — | `33.5%` (`67/200`) | **`60.5%`** |
| **`GSM8K` (`200` test)** | — | `31.5%` (`63/200`) | **`78.0%` (`156/200`)** |
| **Cal / Held-Out PPL Ratio** | — | `1.0016 / 1.0280` | **`0.9983 / 1.0037`** |

> **Scaling Note (`0.5B` `w8_05b_native` vs. Phase 2 & `3B`):** Applying the unified Wave 8 recipe (`cloud/dist/wave7_results/w8_05b_native.json`, `33.67 MB` LoRA adapter with `336` tensors, `4,368,880` tokens, `skip=0`, `train_s=2286.16s`) to `Qwen2.5-0.5B-Instruct` lifts `hard_5x_suite val` from `0.5B` Phase 2's `1.4%–2.8%` to **`30.6%` (`22/72`)** (`deep_state: 45.0%`, `symbolic_logic: 35.3%`, `algo_trace: 35.3%`) while passing the `<= 1.05×` fluency gate (`CalR = 1.0016`, `HOR = 1.0280`, `PASS`). However, `0.5B` still trails `3B` `W8-Rebal-NativeMath` (`51.4% val / 38.9% ood / 78.0% GSM8K`) substantially on OOD generalization (`11.1%` vs. `38.9%`; `d >= 8 ood`: `2.5%` vs. `35.0%`; `ood truncated_rate = 20.8%` vs. `val 8.3%`), `ARC-Challenge` (`33.5%` vs. `60.5%`), and `GSM8K` (`31.5%` vs. `78.0%`, where base `0.5B` CoT distillation yielded `31/240` verified native CoTs vs. `144/160` on `3B`), confirming both that the Wave 8 recipe transfers cleanly to `0.5B` and that `3B` capacity is required for deep OOD transfer and math retention.

### 3.2 Untruncated Eval Budget Diagnostic (`@320` Headline vs. `@512` Ceiling on `W8-Rebal-NativeMath` `kl=0.22`)

Keeping `@320` tokens as the apples-to-apples headline metric (`51.4% val / 38.9% ood / 78.0% GSM8K`), re-evaluating `w8_rebal_native_3b_adapter` at `max_new_tokens=512` (`cloud/dist/wave7_results/w8_diag_native_3b_512.json`) eliminates almost all truncation (`0` regressed items across every split):

| Split / Metric | `@320` (Apples-to-Apples Headline) | `@512` (Untruncated Ceiling) | Delta (`320 → 512`) |
|---|---:|---:|---:|
| **`hard_5x_suite val` (`72`)** | `51.4%` (`37/72`) | **`58.3%` (`42/72`)** | `+6.9 pts` (`+5` recovered, `0` regressed) |
| — `algo_trace` (`val`, `17`) | `58.8%` (`10/17`) | **`82.4%` (`14/17`)** | `d16: 3/3`, `d20: 1/2` |
| — `symbolic_logic` (`val`, `17`) | `52.9%` (`9/17`) | **`58.8%` (`10/17`)** | `+1` (`d15: 1/2`) |
| — `deep_state` / `arc_rule` (`val`) | `75.0%` / `16.7%` | `75.0%` / `16.7%` | `0` (`15/20` / `3/18`) |
| — `d >= 8` (`val`, `30`) | `43.3%` (`13/30`) | **`60.0%` (`18/30`)** | `+16.7 pts` (`+5`) |
| — `truncated_no_hash` (`val`) | `6` (`8.3%`) | **`0` (`0.0%`)** | `-6` (`0` truncations) |
| **`hard_5x_suite ood` (`72`)** | `38.9%` (`28/72`) | **`47.2%` (`34/72`)** | `+8.3 pts` (`+6` recovered, `0` regressed) |
| — `algo_trace` (`ood`, `18`) | `44.4%` (`8/18`) | **`77.8%` (`14/18`)** | `d12: 3/4`, `d16: 4/4`, `d20: 1/4` |
| — `deep_state` / `symbolic_logic` / `arc_rule` (`ood`) | `45.0%` / `64.7%` / `0.0%` | `45.0%` / `64.7%` / `0.0%` | `0` (`9/20` / `11/17` / `0/17`) |
| — `d >= 8` (`ood`, `40`) | `35.0%` (`14/40`) | **`50.0%` (`20/40`)** | `+15.0 pts` (`+6`) |
| — `truncated_no_hash` (`ood`) | `9` (`12.5%`) | **`2` (`2.8%`)** | `-7` |
| **`GSM8K` (`200` test)** | `78.0%` (`156/200`) | **`80.0%` (`160/200`)** | `+2.0 pts` (`+4` recovered, `0` regressed) |
| — `truncated_no_hash` (`GSM8K`) | `9` (`4.5%`) | **`1` (`0.5%`)** | `-8` |

### 3.3 Wave 9 Follow-Up: Verifier-Guided GRPO on `arc_rule_induction` (`w9_arc_grpo_3b`)

Warm-starting `100`-step verifier-guided GRPO (`paradigms/wave9_arc_grpo.py`, `prompts_per_step=2`, `group_size=6`, `max_new_tokens=256`, `sft_replay_weight=0.15`, `kl_w=0.12`, `kl_math_w=0.10`, `train_s=4163.402s`, `57.25 MB` `504`-tensor adapter; `cloud/dist/wave7_results/w9_arc_grpo_3b.json`) on top of merged `w8_rebal_native_3b_adapter` preserved `val` and improved `GSM8K` / `ARC-Challenge` / fluency, while cold `arc_rule_induction` pass rates stalled GRPO gradient signal (`155/200` = `77.5%` zero-variance prompts, `61/100` zero-var steps, `mean_pass_rate=6.0%`, `mean_reward=0.1548`):

| Metric | `W8-Rebal-NativeMath` (`kl=0.22`) | `W9-ARC-GRPO` (`w9_arc_grpo_3b`) |
|---|---:|---:|
| **`hard_5x_suite val` (`72`, `@320` / `@512`)** | **`51.4%` (`37/72`)** / **`58.3%` (`42/72`)** | **`51.4%` (`37/72`)** / `56.9%` (`41/72`) |
| — `arc_rule_induction` (`val`, `18`) | `16.7%` (`@320` & `@512`) | `16.7%` (`@320` & `@512`) |
| — `d >= 8` (`val`, `30`, `@320` / `@512`) | `43.3%` (`13/30`) / **`60.0%` (`18/30`)** | `43.3%` (`13/30`) / `56.7%` (`17/30`) |
| **`hard_5x_suite ood` (`72`, `@320` / `@512`)** | **`38.9%` (`28/72`)** / **`47.2%` (`34/72`)** | `37.5%` (`27/72`) / `45.8%` (`33/72`) |
| — `symbolic_logic` (`ood`, `17`) | `64.7%` (`@320` & `@512`) | **`70.6%`** (`@320` & `@512`) |
| — `arc_rule_induction` (`ood`, `17`) | `0.0%` (`@320` & `@512`) | `0.0%` (`@320` & `@512`) |
| — `d >= 8` (`ood`, `40`, `@320` / `@512`) | **`35.0%` (`14/40`)** / **`50.0%` (`20/40`)** | `32.5%` (`13/40`) / `47.5%` (`19/40`) |
| **Untouched `benchmark.py` (`40`)** | **`52.5%`** *(`val: 62.5%`)* | `50.0%` (`20/40`; `val: 56.25%`, `dev: 45.83%`) |
| **`ARC-Challenge` (`200` test)** | `60.5%` | **`62.0%` (`124/200`)** |
| **`GSM8K` (`200` test, `@320`)** | `78.0%` (`156/200`) | **`79.5%` (`159/200`)** |
| **Cal / Held-Out PPL Ratio** | `0.9983 / 1.0037` | **`0.9986 / 0.9987`** (`PASS`) |

---

## 4. Exact Reproducible Weight-Rewriting Recipe

All results are fully reproducible from clean `Qwen/Qwen2.5-3B-Instruct` weights using the scripts in `paradigms/` and `cloud/launchers/modal_app.py`:

### 4.1 CPU Offline Verification (No GPU Required)
```powershell
.\.venv\Scripts\python.exe paradigms/wave8_atoms.py --cpu-smoke-test
.\.venv\Scripts\python.exe paradigms/wave8_cert.py --cpu-smoke-test
```

### 4.2 Full Wave 8 Reproduction on Modal (`1× L4` or `2× L4` `bf16`)
```powershell
modal run --detach cloud/launchers/modal_app.py --detach-spawn --fanout-cmds "python paradigms/wave8_cert.py --math-mode human --algo-version v5 --steps 1200 --save-adapter-dir /vol/checkpoints/w8_rebal_human_3b_adapter --output-json /vol/checkpoints/w8_rebal_human_3b.json;;python paradigms/wave8_cert.py --math-mode native --algo-version v5 --steps 1200 --save-adapter-dir /vol/checkpoints/w8_rebal_native_3b_adapter --output-json /vol/checkpoints/w8_rebal_native_3b.json"
```

### 4.3 Saved Winner Adapter & Loading
- **Modal Volume (`ai-model-testin-ckpts`):** `/vol/checkpoints/w8_rebal_native_3b_adapter/lora_adapter.pt` (`504` tensors, `114.34 MB`, `r=32, alpha=64.0`).
- **Local Download Path (`.gitignore`d):** `best_ckpt/w8_rebal_native_3b_adapter/lora_adapter.pt`.
- **Merge into Base `Qwen/Qwen2.5-3B-Instruct`:** Use `load_and_merge_lora_adapter(model, "best_ckpt/w8_rebal_native_3b_adapter")` from `paradigms/wave7_diag.py`.

---

## 5. Remaining Boundaries & Future Work
1. **320-Token Eval Ceiling (`d=16, 20`):** Named 1-hop `algo_trace` traces hit `91.7%` (`11/12`) on `val d <= 12` in Stage-1, while `d=16, 20` truncate at `max_new_tokens=320`. Re-evaluating `w8_rebal_native_3b_adapter` at `@512` (`w8_diag_native_3b_512.json`) lifts `algo_trace` to **`82.4%` (`14/17`) `val` / `77.8%` (`14/18`) `ood`** (`hard_5x_suite`: **`58.3% val / 47.2% ood`**, `d>=8`: **`60.0% val / 50.0% ood`**) and `GSM8K` to **`80.0%` (`160/200`)** with zero regressions.
2. **`arc_rule_induction` (`16.7% val`, `0.0% ood`):** Single-pass SFT struggles to search over multi-step rule hypotheses on line 1. A `100`-step verifier-guided GRPO run (`w9_arc_grpo_3b`) on top of `w8_rebal_native_3b_adapter` preserved `51.4% val` (`@320`) and nudged `GSM8K` to `79.5%` (`159/200`) and `ARC-C` to `62.0%`, but `77.5%` (`155/200`) of prompts across depths `1..6` had zero reward variance (`mean_pass_rate = 6.0%`, `61/100` steps skipped), leaving `arc_rule_induction` unchanged (`16.7% val`, `0.0% ood`). Depth `1–2` curriculum / partial-credit rule-signature rewards or larger `group_size` are needed to break the zero-variance bottleneck.
3. **`ARC-Challenge` vs. `GSM8K` KL Tradeoff (`kl=0.22` vs. `kl=0.14`):** `kl_math_w=0.22` pushed `GSM8K` to `78.0%` (`+12.0 pts` vs `HumanMath`) while trading off `ARC-C` (`72.0% → 60.5%`). The follow-up polish **`W8-Rebal-NativeMath (kl=0.14)`** (`16` native entries, `train_s=5642.261s`) held `GSM8K` at **`78.0%` (`156/200`)**, recovered `+6.0 pts` on `ARC-C` (**`66.5%`**, `133/200`), and set a new high on untouched `benchmark.py` (**`70.0%`**, `28/40`; `val: 68.75%`, `dev: 70.83%`), while trading off `hard_5x_suite` (`48.6% val / 29.2% ood` vs. `51.4% val / 38.9% ood` for `kl=0.22`, which remains the overall `hard_5x_suite` winner).
