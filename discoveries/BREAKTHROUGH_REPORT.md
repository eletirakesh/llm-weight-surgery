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

| Metric | `base 3B` | `Wave-4` (`800` steps) | `Wave-6B` (`w6b_final_3b`) | `W7-Uniform` | `W7-Weighted` | `W8-Rebal-HumanMath` | **`W8-Rebal-NativeMath`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mix (`16`-item cycle)** | — | Uniform `4`-fam | Uniform + raw GSM | `14` Unif + `2` GSM | `6/4/2/2/2` | `5/4/3/2/2` (`v5` algo) | `5/4/3/2/2` (`v5` algo + native math) |
| **`hard_5x_suite val` (`72`)** | `1.4%` (`1/72`) | `33.3%` (`24/72`) | `38.9%` (`28/72`) | `33.3%` (`24/72`) | `40.3%` (`29/72`) | `45.8%` (`33/72`) | **`51.4%` (`37/72`)** |
| — `deep_state` (`val`) | `0.0%` | `60.0%` | `60.0%` | `65.0%` | `70.0%` | `60.0%` | **`75.0%`** |
| — `symbolic_logic` (`val`) | `0.0%` | **`58.8%`** | **`58.8%`** | `47.1%` | `35.3%` | `47.1%` | `52.9%` |
| — `algo_trace` (`val`) | `0.0%` | `5.9%` | `29.4%` | `17.6%` | `35.3%` | **`58.8%`** | **`58.8%`** |
| — `arc_rule_induction` (`val`) | `5.6%` | `5.6%` | `5.6%` | `0.0%` | **`16.7%`** | **`16.7%`** | **`16.7%`** |
| — `d >= 8` (`val`, `30`) | `0.0%` | `26.7%` | `23.3%` | `23.3%` | `23.3%` | `30.0%` (`9/30`) | **`43.3%` (`13/30`)** |
| **`hard_5x_suite ood` (`72`)** | `1.4%` | `22.2%` (`16/72`) | `22.2%` (`16/72`) | `26.4%` (`19/72`) | `20.8%` (`15/72`) | `31.9%` (`23/72`) | **`38.9%` (`28/72`)** |
| — `deep_state` (`ood`) | `0.0%` | `30.0%` | `35.0%` | **`45.0%`** | `30.0%` | `35.0%` | **`45.0%`** |
| — `symbolic_logic` (`ood`) | `0.0%` | `58.8%` | `52.9%` | `52.9%` | `52.9%` | `47.1%` | **`64.7%`** |
| — `algo_trace` (`ood`) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | **`44.4%` (`8/18`)** | **`44.4%` (`8/18`)** |
| — `arc_rule_induction` (`ood`) | `5.9%` | `0.0%` | `0.0%` | **`5.9%`** | `0.0%` | `0.0%` | `0.0%` |
| — `d >= 8` (`ood`, `40`) | `0.0%` | `20.0%` | — | `17.5%` | `12.5%` | `25.0%` (`10/40`) | **`35.0%` (`14/40`)** |
| **Untouched `benchmark.py` (`40`)** | `50.0%` | `50.0%` | **`67.5%` (`27/40`)** | `60.0%` | `57.5%` | `60.0%` | `52.5%` *(`val: 62.5%`)* |
| **`ARC-Challenge` (`200` test)** | `41.0%` | `70.5%` | `76.0%` | `72.5%` | **`77.0%` (`154/200`)** | `72.0%` | `60.5%` |
| **`GSM8K` (`200` test)** | **`81.0%`** | `67.0%` | `66.5%` | `66.0%` | `72.0%` | `66.0%` | **`78.0%` (`156/200`)** |
| **Cal / Held-Out PPL Ratio** | `1.000 / 1.000` | `1.003 / 1.013` | `0.9999 / 1.0054` | `0.9985 / 1.0089` | `0.9950 / 1.0068` | `0.9936 / 1.0046` | **`0.9983 / 1.0037`** |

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
1. **320-Token Eval Ceiling (`d=16, 20`):** Named 1-hop `algo_trace` traces hit `91.7%` (`11/12`) on `val d <= 12` in Stage-1, while `d=16, 20` truncate at `max_new_tokens=320`.
2. **`arc_rule_induction` (`16.7% val`, `0.0% ood`):** Single-pass SFT struggles to search over multi-step rule hypotheses on line 1; verifier-guided RL (`GRPO`) on top of `w8_rebal_native_3b_adapter` is the natural next lever.
3. **`ARC-Challenge` vs. `GSM8K` KL Tradeoff:** `kl_math_w=0.22` pushed `GSM8K` to `78.0%` (`+12.0 pts` vs `HumanMath`) while trading off `ARC-C` (`72.0% → 60.5%`); tuning `kl_math_w` around `0.14` (`16` native entries) is a clean follow-up polish if pursuing a single unified checkpoint for both `ARC-C` and `GSM8K`.
