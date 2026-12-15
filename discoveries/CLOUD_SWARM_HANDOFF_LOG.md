# Cloud Swarm Handoff & Resume Log

> Last updated: 2026-12-15 18:44 IST.
> Use this file to resume the 5–10× breakthrough project in a fresh chat without losing progress or repeating dead ends.
> Mission prompt: `discoveries/CLOUD_SWARM_BREAKTHROUGH_PROMPT.md`.

---

## 1. Status Snapshot

| Phase | Status | Evidence |
| --- | --- | --- |
| Phase 0: free cloud GPU pipeline | **DONE** | Kaggle `2× Tesla T4` smoke benchmark passed (`57.16s` for 25 items, Section 3) |
| Phase 1: theory, math, red-team | **DONE** | `discoveries/phase1_*.md` (Section 4) |
| Phase 2 Run A v1 & v2: `VeriSynth-R1` vs `SFT-only d≤5` (`0.5B`) | **COMPLETE (FAIL/REVISE)** | v1 `4.17% / 2.78%`; v2 `1.39% / 0.00%` — blocked by `384`-tok truncation & trace bugs (Section 6A) |
| Phase 2 Run B v1–v3: `SympSoliton` vs `EqDelta-TTT` (`0.5B`) | **SympSoliton KILLED; EqDelta superseded** | `SympSoliton` finished (`1.39% val`, `0.00% ood` → **KILL**); `EqDelta` uncached eval hung `>71m` → fixed (`use_cache=True`) |
| Phase 2 Run B Diag **v4** (`0.5B` fast cached `EqDelta` + fixed `VeriSynth`) | **COMPLETE (FAIL/REVISE)** | `EqDelta`: `0% / 0%` (`26.3m` total); fixed `VeriSynth`: `1.39% / 0.00%` (Section 6C) |
| Phase 3–4 (Better Architecture + `1.5B`/`3B` + External Eval) | **NEXT** | `run_15b` preset staged & tested (`cloud/run_dual_t4.py`), architecture redesign needed (Section 7) |

---

## 2. Kaggle Setup (Verified Workflow)

- CLI: `kaggle==2.2.5` + `six==1.17.0` in `.venv` (`.\.venv\Scripts\kaggle.exe`).
- Auth: `C:\Users\eletir\.kaggle\kaggle.json` stores `KGAT_...` token under `"key"`; `cloud/launchers/kaggle/push_kaggle.py` (`build_kaggle_env()`) passes it as `KAGGLE_API_TOKEN`. **Never print the token.**
- Account is phone-verified (`30 h/week` GPU quota, resets Saturday `00:00 UTC`).
- **Always run Kaggle CLI commands with `BypassSandbox: true`.**
- Offline kernels (`enable_internet: false`) mount weights from Kaggle Models (`qwen-lm/qwen2.5/transformers/{0.5b,1.5b,3b,7b}-instruct/1`) under `/kaggle/input/models/...`.
- Always require `--accelerator NvidiaTeslaT4` (`machine_shape`), native `torch.float16` (`sm_75` — never emulate `bf16`), and `<= 700 KB` tarball embedded in `kaggle_runner.py` (never dump 942 MB checkpoints into `/kaggle/working/outputs/`).

---

## 3. Phase 0 Result (Kaggle Smoke, `aimodeltestin-cloud-runner` v4)

- `cloud/dist/kaggle_smoke_v4/outputs/smoke_summary.json`: `2× Tesla T4` (`14.56 GB` each = `29.12 GB`, `float16`, `sdpa`), `hard_5x_suite` proxy (25 items) in **`57.161s`**, accuracy `0/25`, PPL `20.182664` (baseline `20.321109`).

---

## 4. Phase 1 Verdicts & Gates (`discoveries/phase1_skeptic_rubric.md`)

- **ADVANCE:** #1 `VeriSynth-R1`, #2 `EqDelta-TTT` (decoupled `S_ttt=0` vs `3`), #3 `SympSoliton`. **KILL:** `NeuroLDPC-3F`, `SuperOpt-HyperGene`, `TropiPC-Graft`.
- **`0.5B` Gates:** ADVANCE requires `val >= 25%` (`>= 18/72`), `ood >= 25%`, `max_reliable_depth >= 8`, `>= +10 pts` over equal-FLOP SFT-only on BOTH `val` & `ood`, `>= +5 pts` over mechanism ablation, PPL in `[0.90x, 1.05x]` base (`18.29 .. 21.3372`) via KL-only calibration. HARD KILL if `val < 20%`, `ood < 15%`, or `d>=8 < 10%`.
- **Non-negotiable:** `benchmark.py` (`SHA256: 34D003A4C442890F645C50702D6D1AB8867F6F91B8C654B43B9D8C841521C226`) and `diagnostics/hard_5x_suite.py` (`SHA256: 052AE668F1D544384E3EF7F5C3DCCCCE02B9D280F71DA1F286366CED64678CC4`) MUST remain byte-identical; train seeds `>= 10_000_000` only (`0%` overlap).

---

## 5. Issues Resolved & Architectural Fixes Landed (Current Code State)

1. **Run A v1 → v2 speed & trace fixes:**
   - Fixed emulated `bf16` on T4 (`major >= 8` check → native `torch.float16`), added `FP32MasterAdamW` + `build_fp32_master_optimizer` (`grad_scale=64.0`), fixed `_trace_deep_state` (`IF/ELSE`, `stack_ops`, `fsm`), `_trace_symbolic_logic` (`exactly one of`), `_trace_arc_rule` (step search), `_trace_algo_trace` (`Trace `). SFT sped up **3.4×** (`175.96s` for 320 steps in v2).
2. **Post-A v2 truncation fix (`384` → `640` → `768`):**
   - Run A v2 failed partly because `max_seq_len=384` truncated `symbolic_logic` `Base facts:` (`p+t_len=425`). Auditing `val` traces showed `symbolic_logic` reaches `max_prompt_chars=1770`, `algo_trace` `max_trace_chars=728`, so `max_seq_len` is now **`768`** in `phase2_common.py` and `phase2_eqdelta_ttt.py`.
3. **Run B v1 (`62.3s` crash) & v2 (`32.2s` crash) fixes:**
   - v1 (`LocalEntryNotFoundError`): `run_dual_t4.py` `run_b` preset omitted `--model-dir`; fixed & asserted in `--self-test`.
   - v2 (`SympSoliton` `NotImplementedError: geqrf_cuda not implemented for Half`): initialized `W_V`/`W_T` via `fp32` QR before `.to(dtype)` (`phase2_sympsoliton.py`).
   - v2 (`EqLoop` `TypeError: create_causal_mask() got an unexpected keyword argument 'cache'`): updated `track_b_eqloop.py` using `inspect.signature` to support BOTH Kaggle `transformers 4.x` (`past_key_values` / `past_key_value` / `input_embeds` / `cache_position`) and local `transformers 5.27.1` (`cache` / `inputs_embeds`).
4. **Run B v3 uncached eval bottleneck (`>71m` hang) → `use_cache=True` O(1) decode & batching:**
   - Why v3 took `27.8m` on `SympSoliton` (only `3.2m` train, **`24.0m` eval**!) and `>71m` on `EqDelta-TTT` (`20.3m` unbatched train + `k_eval=8` uncached eval): eval forced `use_cache=False`, turning 320-token decoding into ~100× extra full-sequence passes.
   - **`SympSoliton` (`phase2_sympsoliton.py`):** Added per-branch `(q_hist, p_hist)` Hopfield cache when `persistent_state=True`; verified **bit-for-bit identical** greedy decode vs `use_cache=False` on `Qwen2ForCausalLM`.
   - **`DeltaFlow` + `EqLoop` (`track_a_deltaflow.py`, `track_b_eqloop.py`, `phase2_eqdelta_ttt.py`):** Added `defer_commit` + `commit_pending_state()` synced strictly with `EqLoopController`'s `is_last` (`k == k_target-1` or `should_halt`), fixed missing `backbone.deltaflow_branches = df_branches` binding in `_attach_eqdelta_ttt`, switched `EqDelta-TTT` eval to `use_cache=True` (`k_prefill=1, eps_halt=0.05`), and right-padded batched `s_ttt=0` training (`~3×` faster). Verified exact `DeltaFlow` + `EqLoop k=1` match and E2E `Qwen2ForCausalLM` cached `EqDelta-TTT` train+eval pass.
   - **Added presets in `cloud/run_dual_t4.py`:** `run_b_diag` (currently running on Kaggle as v4) and `run_15b` (`1.5B` `EqDelta-TTT` + `VeriSynth-R1`). `run_dual_t4.py --self-test` and `pack_bundle.py --self-test` PASS (`65` files, `251,394 B` packed).

---

## 6. Observed Scoreboard & Autopsy So Far

### 6A. Run A v1 & v2 (`VeriSynth-R1` vs `SFT-Only d≤5`, `0.5B`, BEFORE `max_seq_len=768` + trace fixes)
- **Run A v1** (`cloud/dist/kaggle_p2_run_a/outputs/`, `2438.65s`):
  - `VeriSynth-R1`: `val=3/72 (4.17%)`, `ood=2/72 (2.78%)`, `d>=8=0%`, `PPL=20.3365 (+0.08%)`, `max_orth=2.31e-7`, `GRPO pass_rate=0.94%`, `nonzero_std=51/160`.
  - `SFT-Only d<=5`: `val=2/72 (2.78%)`, `ood=0/72 (0.00%)`, `PPL=20.2629 (-0.29%)`.
- **Run A v2** (`cloud/dist/kaggle_p2_run_a_v2/outputs/`, `1397.32s`):
  - `VeriSynth-R1`: `val=1/72 (1.39%)`, `ood=0/72 (0.00%)`, `PPL=20.1904 (-0.64%)`, `GRPO pass_rate=1.02%`.
  - `SFT-Only d<=5`: `val=2/72 (2.78%)`, `ood=1/72 (1.39%)`, `PPL=20.2051 (-0.57%)`.

### 6B. Run B v3 (`SympSoliton` COMPLETE -> **KILL**; `EqDelta-TTT` superseded by v4)
- **`SympSoliton` (`0.5B`, WITH fixed traces & `640` context, from user-saved v3 Kaggle log):**
  - Train: `240` steps in `191.7s` (`3.2m`), `mean_ce=0.2608`, `kl=0.0301`.
  - Eval: `1440.6s` (`24.0m`, old `use_cache=False`), **`val = 1/72 (1.39%)`** (`deep_state d=2: 1/3`), **`ood = 0/72 (0.00%)`**, **`d>=8 = 0%`**, **`PPL = 20.464682 (+0.71%`)**.
  - **Key scientific insight:** Even after fixing traces (`CE = 0.26`), **freezing all 24 Qwen2 layers and attaching a small `d_s=64` sidecar (`2.45M` params) fails on `0.5B`** (`1.39%`). Bolted-on sidecars over a frozen weak base cannot rewire multi-step symbolic/state routing.

### 6C. Run B Diag v4 COMPLETE (aimodeltestin-p2-eqdelta-symp v4, 1579.725s = 26.3m)
Pulled into cloud/dist/kaggle_p2_run_b_diag_v4/outputs/:
- GPU 0 (EqDelta-TTT 0.5B batched + use_cache=True + k_prefill=1, k_eval=6):
  - Train: 240 steps in 565.2s (9.4m), mean_ce=0.3886 (final ce=0.2587, kl=0.0043).
  - Eval (977.5s = 16.3m): val = 0/72 (0.00%), ood = 0/72 (0.00%), d>=8 = 0%, PPL = 20.198002 (-0.61%) -> FAIL / REVISE.
- GPU 1 (VeriSynth-R1 0.5B fixed traces + max_seq_len=768, 1504.76s total):
  - Stage 1 SFT (240 steps): 158.8s, mean_ce=0.2572. Stage 2 GRPO (80 steps, 1155.3s): mean_reward=0.1119, mean_pass_rate=0.0172 (1.72%), nonzero_std=39/80, mean_grpo_kl=0.5392.
  - Eval (145.97s = 2.4m): val = 1/72 (1.39%, symbolic_logic: 1/17), ood = 0/72 (0.00%), d>=8 = 0%, PPL = 20.193492 (-0.63%) -> FAIL / REVISE.
- Decisive Diagnosis Across ALL 0.5B Runs (v1-v4): Every Phase 2 track (VeriSynth-R1, SympSoliton, EqDelta-TTT) on Qwen2.5-0.5B-Instruct plateaus at 0%-4.2% (SFT-Only d<=5: 2.78%), even with fixed traces, 768 context, and use_cache=True. Inspect decoded failure outputs first, then design a genuinely stronger architecture + scale to Qwen2.5-1.5B-Instruct (run_15b preset already staged).
---

## 7. Next Steps for Fresh Chat (Do NOT Use Shortcuts — Build a Better Architecture)

1. **Already pulled v4 (`cloud/dist/kaggle_p2_run_b_diag_v4/outputs/`):** Do NOT re-run `0.5B` v4; results are logged in Section 6C (`EqDelta-TTT: 0%/0%`, fixed `VeriSynth-R1: 1.39%/0%`).
2. **Decode Failure Autopsy before changing architecture:**
   - Modify `evaluate_model_on_suite` (`phase2_common.py`) to also record a small list of sample failed generations (`category`, `depth`, `expected`, `generated_tail`) AND per-run timing breakdown so we see *exact* failure modes (e.g., step-N arithmetic drift vs formatting vs truncation vs state loss) rather than guessing from `1/72`.
3. **Why `0.5B` stalled at `1–4%` & What a Genuinely Better Architecture Must Change (use `/swarm` in fresh chat if helpful):**
   - Look honestly at the data: even at `CE = 0.22–0.26`, a long 100–200 token autoregressive CoT trace suffers exponential compounding error `(1 - eps)^T`, AND `0.5B` (`H=896, n_kv=2`) with `~960` mixed training examples (only `~240` per task family) across frozen or narrow rank-16 LoRA adapters cannot learn reliable multi-step execution + self-correction.
   - **Concrete architectural directions to evaluate & build properly (and test at `1.5B` via `--model 1.5b` / `run_15b` on 2× T4):**
     1. **Unfreeze/LoRA the full computational spine + iterative state refinement (`EqLoop` + `DeltaFlow`) at `1.5B` (`H=1536`, `28` layers, `val base=2.78%`)**, instead of freezing the backbone or projecting away 20% of subspace capacity (`no_p_perp` vs tuned `A_l P_perp` rank).
     2. **True Weight-Rewriting / Architectural Innovations (beyond plain LoRA+SFT):** e.g., **step-verified / verifier-guided search or outcome+process intermediate reward**, **high-rank / full-MLP or multi-space fast-weight DeltaFlow recurrence integrated *across* decode + latent halting**, **curriculum scale-up of training steps/diversity (`d=1..16`, `>1000` steps batched on fast T4)**, and **TTT (`s_ttt=3`) active at inference** on `arc_rule` / few-shot tasks.
     3. **Keep true 144-item `val+ood` integrity:** do NOT replace real gates with small eval shortcuts — optimize `use_cache=True` + batched execution so real full runs complete in **~8–15 min** cleanly.
4. **Target Copy-Paste Prompt for Fresh Chat:**

```text
Start a fresh research session for the 5–10x breakthrough mission in d:\AIModelTestin_code.
First read discoveries/CLOUD_SWARM_HANDOFF_LOG.md and discoveries/CLOUD_SWARM_BREAKTHROUGH_PROMPT.md.
1. Inspect the pulled Run B Diag v4 results in cloud/dist/kaggle_p2_run_b_diag_v4/outputs/ (EqDelta-TTT 0%/0%, fixed VeriSynth-R1 1.39%/0% already logged in Section 6C).
2. Add decoded failure inspection (sample predictions) in phase2_common.py and run a fast diagnostic to see WHY predictions fail instead of using shortcuts.
3. Design and build a genuinely stronger weight-rewriting / dynamic-computation architecture + train on Qwen2.5-1.5B-Instruct (2x T4 fp16) to clear the >=25% val/ood & >=+10pt SFT gates, then Phase 3 compounding & Phase 4 (3B + external benchmarks).
Non-negotiable: keep benchmark.py & diagnostics/hard_5x_suite.py byte-identical; train seeds >= 10,000,000; KL-only calibration; never print Kaggle API keys.
/swarm
```

