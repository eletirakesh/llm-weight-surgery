# Autonomous Weight-Engineering Continuation & Research Playbook

## 1. Role, Objective & Hard Rules
You are continuing an autonomous AI weight-engineering research project in `d:\AIModelTestin_code` (`AIModelTestin`) to achieve a genuine, generalizable leap in an open-weight LLM's reasoning and instruction-following purely by mathematically transforming its `.safetensors` weights.

**Hard Rules (Non-Negotiable):**
- **Zero SGD / Fine-Tuning:** No backpropagation, gradient updates, LoRA training, or optimizer steps. All edits are analytical, spectral, geometric, or second-order weight-space operators implemented via `transforms/_streaming.py` (`stream_transform_checkpoint`).
- **Locked Benchmark (`benchmark.py` — DO NOT MODIFY):** Deterministic greedy decoding (`do_sample=False`), calibration perplexity over `CALIBRATION_PARAGRAPHS`, an 8-item Stage-1 fast gate, a 24-item Dev set (`math`, `logic`, `state`, `instruction`, 6 each), and a 16-item Held-Out Validation set (`4` per category, aggregate score only). Never alter prompts, splits, decoding config, token budgets, or verifiers.
- **Zero Validation Leakage & Zero Dev Label Leakage in Diagnostics:** Never inspect, print, or tune on Validation items or traces. Any diagnostic extraction (`diagnostics/*.py`) may read ONLY `CALIBRATION_PARAGRAPHS` and `get_dev_items()` prompt strings (`item["prompt"]`), or dev-only traces (`diagnostics/baseline_dev_traces.json`, `diagnostics/best_dev_traces.json`).
- **Promotion & PPL Gate Criteria (`loop.py`):**
  - Stage-1 fast abort (`benchmark.py`): `ppl > baseline_ppl * 1.35` or (`baseline_stage1_passed >= 3 and stage1_passed == 0`).
  - Promotion requires `ppl <= baseline_ppl * 1.10` (`<= 22.3532` on CUDA baseline `20.3211`), `val_score >= best_val`, and either `dev_score > best_dev` or (`dev_score == best_dev` and `val_score > best_val`).
  - Always delete `tmp_ckpt` and temporary param JSON files after runs; keep `experiments.jsonl`, `research_log.md`, and `runtime_config.json` clean and consistent.

---

## 2. Environment & Hardware Status (Already Set Up on This PC)
Everything is installed, calibrated, and verified on `d:\AIModelTestin_code`:
- **Hardware:** `Intel Core i5-1235U` (`10` cores / `12` logical threads), `23.69 GiB` system RAM, `Intel Iris Xe Graphics` (CPU-only PyTorch).
- **Python Environment:** `d:\AIModelTestin_code\.venv\Scripts\python.exe` with `torch 2.15.0+cpu` and `transformers 5.27.1`.
- **Configuration (`config.py`):** `NUM_THREADS = 10`, `MAX_RAM_MB = 16384`, `DEFAULT_EVAL_DEVICE = "auto"`, `MAX_PPL_INCREASE_RATIO = 1.10`, `STAGE1_MAX_PPL_RATIO = 1.35`, `MAX_NEW_TOKENS_STAGE1 = 96`, `MAX_NEW_TOKENS_DEV = 128`, `FULL_EVAL_TIMEOUT_SEC = 1200`.
- **Device Routing:** `benchmark.py`, `evaluator.py`, and `loop.py` all support `--device {auto,cpu,cuda}` (default `auto` -> `cuda` when available), with zero changes to prompts, splits, greedy decoding, or grading.
- **Models & Diagnostics Artifacts on Disk:**
  - `models/base` (`Qwen/Qwen2.5-0.5B-Instruct`, `bfloat16`, `24` layers, `hidden_size=896`, `intermediate_size=4864`, `num_attention_heads=14`, `num_key_value_heads=2`, `head_dim=64`, `kv_dim=128`, `988,097,824` bytes).
  - `models/secondary/base_pretrain` (`Qwen/Qwen2.5-0.5B`, `bfloat16`, `988,097,824` bytes).
  - `best_ckpt` (currently `exp73_cayley_swiglu_on_best`, `988,097,824` bytes).
- **Diagnostic Scripts & Artifacts on Disk (`diagnostics/`):**
  - Scripts: `diagnostics/probe.py`, `diagnostics/extract_contrast.py`, `diagnostics/extract_immune_masks.py`, `diagnostics/extract_second_order.py`.
  - Artifacts:
    - `diagnostics/immune_masks.pt` (`1.62 MB`, re-extracted on CUDA with token-0 sink + 35-token static chat-template header exclusion).
    - `diagnostics/second_order_base.pt` (`3732.5 MB`, uncentered `C_calib` and `C_dev` `4864x4864` `down_proj` + `896x896` `o_proj` covariances across layers `4..23`, sink/header-free).
    - `diagnostics/contrast_base.pt`, `diagnostics/baseline_probe.json`, `diagnostics/baseline_dev_traces.json`, `diagnostics/best_dev_traces.json`.

### Reference Scores (`Qwen/Qwen2.5-0.5B-Instruct`, `bfloat16`)
- **Baseline (`models/base`):**
  - **CPU (`Intel i5-1235U`, `runtime_config.json`):** `ppl=20.2909`, `stage1=3/8 (0.375)`, `dev=4/24 (0.167: math=1/6, logic=3/6, state=0/6, instruction=0/6)`, `val=2/16 (0.125: math=0/4, logic=1/4, state=0/4, instruction=1/4)`, `elapsed_s=464.49`, `peak_rss_mb=1706.3`.
  - **Prior CUDA Reference:** `ppl=20.3211`, `stage1=3/8`, `dev=4/24`, `val=2/16`, `elapsed_s=41.111`, `peak_rss_mb=1779.63`. *(Original pre-CUDA reference in `experiments.jsonl` row 0: `ppl=20.2201`, `stage1=3/8`, `dev=4/24`, `val=2/16`.)*
- **Current Winner (`best_ckpt` = `exp73_cayley_swiglu_on_best`):**
  - **CPU (`Intel i5-1235U`, `torch 2.15.0+cpu`):** `ppl=21.4642`, `stage1=3/8 (0.375)`, **`dev=7/24 (0.2917: math=1/6, logic=4/6, state=1/6, instruction=1/6)`**, **`val=5/16 (0.3125: math=3/4, logic=1/4, state=0/4, instruction=1/4)`**, `elapsed_s=663.72`.
  - **Prior `exp69` CPU (`i5-1235U`):** `ppl=21.9409`, `dev=7/24 (0.292)`, `val=4/16 (0.250)`; **Prior `exp69` CUDA Reference:** `ppl=21.941107`, `dev=8/24 (0.3333)`, `val=5/16 (0.3125)`.

### Fresh-PC Bootstrap (When Unpacking This Transfer Zip)
If unpacking `AIModelTestin_transfer.zip` onto a new PC (which excludes `.venv/`, `models/`, `best_ckpt/`, and `diagnostics/second_order_base.pt`):
1. **Create `.venv` (Python 3.11+) & Install Dependencies:**
   - Check hardware (`nvidia-smi`, physical CPU cores, RAM), create `.venv`, and install `torch` (CUDA wheel if an NVIDIA GPU is present, else CPU wheel) plus packages:
     ```powershell
     python -m venv .venv
     # With NVIDIA GPU (adjust CUDA tag if needed):
     .\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu126
     # Or CPU-only: .\.venv\Scripts\pip.exe install torch
     .\.venv\Scripts\pip.exe install transformers safetensors huggingface_hub numpy scipy psutil
     ```
2. **Update Machine Config & Paths:**
   - Update `config.py` (`NUM_THREADS` to physical cores, `MAX_RAM_MB` to a safe RAM ceiling for the machine).
   - Update `runtime_config.json` paths (`baseline.model_dir` and `best.model_dir`) to point to the unpacked `<WORKSPACE>\models\base` and `<WORKSPACE>\best_ckpt`.
3. **Download Models (`HF_HUB_DISABLE_XET=1`):**
   ```powershell
   $env:HF_HUB_DISABLE_XET = "1"
   .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/base'); snapshot_download('Qwen/Qwen2.5-0.5B', local_dir='models/secondary/base_pretrain')"
   ```
4. **Rebuild `best_ckpt` (`exp69`) via 4-Step `modifier.py` Chain & Verify:**
   - Write the 4 JSON parameter blocks from Section 3 (`exp55`, `exp57`, `exp62`, `exp69`) to temporary files `p55.json`, `p57.json`, `p62.json`, `p69.json`, run the chain, remove temps, and optionally regenerate `diagnostics/second_order_base.pt`:
     ```powershell
     .\.venv\Scripts\python.exe modifier.py --transform kuramoto_head_sync --base-dir models/base --out-dir tmp_s1 --params-json @p55.json
     .\.venv\Scripts\python.exe modifier.py --transform lateral_inhibition_surgery --base-dir tmp_s1 --out-dir tmp_s2 --params-json @p57.json
     .\.venv\Scripts\python.exe modifier.py --transform procrustes_polar_impedance --base-dir tmp_s2 --out-dir tmp_s3 --params-json @p62.json
     .\.venv\Scripts\python.exe modifier.py --transform hodge_laplacian_head_flow --base-dir tmp_s3 --out-dir best_ckpt --params-json @p69.json
     Remove-Item -Recurse -Force tmp_s1, tmp_s2, tmp_s3, p55.json, p57.json, p62.json, p69.json
     # Confirm restored best_ckpt:
     .\.venv\Scripts\python.exe evaluator.py --model-dir best_ckpt --dtype bfloat16 --device auto
     # Optional (needed only if running subspace_nullspace_sft):
     .\.venv\Scripts\python.exe diagnostics/extract_second_order.py --model-dir models/base --dtype bfloat16 --device auto --layer-start 4 --layer-end 23 --out-pt diagnostics/second_order_base.pt
     ```

---

## 3. Complete Research Record (70 Logged Runs: `baseline` + `exp01`–`exp69`)
Read `research_log.md`, `experiments.jsonl`, `runtime_config.json`, and `config.py` for full details.

### Exact 4-Step Reproduction Chain for Current `best_ckpt` (`exp69`)
Starting from `models/base` (`--dtype bfloat16 --device cuda`):
1. **Step 1 — `exp55_kuramoto_o_only_global_base`** (`transforms/kuramoto_head_sync.py`, `--source base` -> `ppl=21.3958`, `stage1=3/8`, `dev=6/24 [math=2/6, logic=4/6]`, `val=4/16 [math=2/4, logic=1/4, inst=1/4]`, **PROMOTED**):
   ```json
   {"sync_layer_start": 8, "sync_layer_end": 21, "sync_modules": ["o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_sync": false, "coupling_k": 0.1, "tau": 0.3, "antispike_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.2}
   ```
2. **Step 2 — `exp57_exp55_plus_retinal_gentle`** (`transforms/lateral_inhibition_surgery.py`, `--source best` [`exp55`] -> `ppl=21.8430`, `stage1=3/8`, `dev=7/24 [math=1/6, logic=4/6, state=1/6, inst=1/6]`, `val=4/16 [math=2/4, logic=1/4, inst=1/4]`, **PROMOTED**):
   ```json
   {"layer_start": 10, "layer_end": 22, "beta_o": 0.025, "beta_up": 0.025, "beta_v": 0.02, "gamma_gate": 1.03, "gamma_down": 1.0}
   ```
3. **Step 3 — `exp62_procrustes_half_on_exp57`** (`transforms/procrustes_polar_impedance.py`, `--source best` [`exp57`] -> `ppl=21.9081`, `stage1=3/8`, `dev=7/24 [math=1/6, logic=4/6, state=1/6, inst=1/6]`, `val=5/16 [math=3/4, logic=1/4, inst=1/4]`, **PROMOTED**):
   ```json
   {"procrustes_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "procrustes_modules": ["o_proj", "down_proj"], "align_alpha": 0.035, "proper_rotation": true, "strain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "strain_modules": ["gate_proj", "up_proj", "down_proj"], "hencky_mu": 1.0, "strain_eps": 1e-06, "antispike_layers": [], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 1.0, "spike_thresh": 1.2, "max_rel_norm": 0.15}
   ```
4. **Step 4 — `exp69_hodge_skew_only_on_best`** (`transforms/hodge_laplacian_head_flow.py`, `--source best` [`exp62`] -> `ppl=21.9411`, `stage1=3/8`, **`dev=8/24 [math=2/6, logic=4/6, state=1/6, inst=1/6]`**, **`val=5/16 [math=3/4, logic=1/4, inst=1/4]`**, **PROMOTED**):
   ```json
   {"hodge_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "hodge_modules": ["o_proj"], "sym_scale": 0.96, "skew_scale": 1.05, "hodge_conserve_frob": true, "lap_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "lap_modules": ["o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_graph": false, "graph_mode": "exp", "tau": 0.3, "heat_t": 0.0, "lap_conserve_head_frob": true, "max_rel_norm": 0.15}
   ```

### Transform Inventory (`24` files in `transforms/*.py`) & Key Findings Across Waves 1–10 (`exp01`–`exp69`)
- **Spectral & Structural Baselines (`exp01`–`exp22`, Waves 1–5):**
  - `spectral_qk_surgery.py` / `adaptive_spectral_mlp.py`: `exp01_spec_qk_mlp` (`ppl=20.7153`, `dev=5/24`, `val=4/16` on CPU; `ppl=20.6287, dev=5/24, val=3/16` on CUDA) held `best_ckpt` until Wave 8. Ablating MLP spectral sharpening (`exp02`) dropped Val to `1/16`.
  - `lateral_inhibition_surgery.py`: Fractional ZCA lateral inhibition (`exp15`, `ppl=21.8947`, `dev=5/24` with `inst=1/6`, `val=2/16`) breaks reflexive ```` ```json ```` markdown traps; stacking gently (`exp57`) unlocked `inst=1/6` + `state=1/6` on top of `exp55`.
  - `depth_loop_surgery.py` / `ode_midpoint_substep.py`: 24->28 layer damped duplication (`exp05`) achieved `ppl=20.0729` (`val=3/16`) without improving Dev over baseline.
  - `instruct_delta_extrap.py`: Same-basin `W_instruct - W_base` extrapolation (`exp12` `ppl=20.1337`; `exp13` `dev_math=2/6`; `exp22` `val=4/16` with `val_state=1/4` at `ppl=21.7875`). Cross-basin `Qwen2.5-Coder` (`orthogonal_coder_inject.py`, `slerp_spectral_fusion.py`: `exp03`, `exp04`, `exp09`) failed with PPL `28–105`.
  - `nullspace_contrast_edit.py` (`exp06`, `exp19`), `head_precision_surgery.py` (`exp14`), `optical_glare_impedance.py` (`exp17`), `identity.py`: Useful negative/control references (`exp14` collapsed Stage 1 to `0/8`; `exp06` spiked PPL to `40.57`).
- **Second-Order & Immune SFT Selection (`exp23`–`exp32`, Waves 6–7):**
  - `immune_sft_selection.py`: Strict top-25% dev-selective SFT amplification (`exp23`, `qkv_alpha=0.0`) kept PPL ultra-clean (`20.3472`, `val=3/16`, `dev=3/24`).
  - `subspace_nullspace_sft.py`: Full-covariance `ridge_whitened` and `nullspace_contrast` projection using `diagnostics/second_order_base.pt` (`exp27_subspace_nullspace_gateup`: `ppl=20.7303`, `stage1=3/8`, `dev=4/24`, `val=2/16`). Stacking SFT extrapolation onto `best_ckpt` (`exp30`–`exp32`) regressed Val (`1/16–2/16`).
- **Cross-Domain Waves 7.5–9 (`exp33`–`exp62`):**
  - `thermo_gibbs_anneal.py` (`exp33`–`exp34`): Helmholtz notch + Gibbs temperature annealing (`exp34`: `ppl=21.2282`, `dev=3/24 [math=2/6]`, `val=1/16`).
  - `control_kalman_damping.py` (`exp35`–`exp36`): Kalman innovation transport + RG 3-layer smoothing (`exp35` `ppl=23.6041`; `exp36` on `exp01` `ppl=20.6792, dev=4/24`).
  - `wavelet_error_correction.py` (`exp37`–`exp47`): **Breakthrough discovery of Coding-Theory Anti-Spike Channel Equalization** (`L14..22` MLP neuron L2 norm compression above `spike_thresh * median` conserving `||W||_F`). `exp38_wavelet_wht1d_on_best` hit `dev=6/24` (`ppl=21.1203`), `exp41_antispike_only_best` isolated anti-spike alone to hit `dev=6/24` at `ppl=20.9762`, and `exp45_antispike_l16_20_best` localized it to `L16..20` (`ppl=20.5919`, `dev=5/24`, `val=3/16`).
  - `kuramoto_head_sync.py` (`exp48`–`exp50`, `exp54`–`exp55`): **GQA-aware Kuramoto coupled-oscillator head synchronization** (`o_proj`/`q_proj`). `exp50_kuramoto_global_base` (`q_proj + o_proj`, `group_sync=False`) hit **all-time Dev high `8/24 (0.3333)`** across all 4 categories (`inst=1/6, logic=4/6, math=2/6, state=1/6`, `ppl=21.9194`, `val=2/16`). Restricting Kuramoto sync to `o_proj` only (`exp55`, protecting RoPE `q_proj` patterns) achieved **`dev=6/24, val=4/16`** (`ppl=21.3958`) and **PROMOTED**.
  - `procrustes_polar_impedance.py` (`exp51`–`exp53`, `exp60`, `exp62`): **Orthogonal Procrustes adjacent-layer frame alignment** (`R_frac @ W_l`, exact singular-value & Frobenius conservation) + Hencky log-strain. `exp60` (`align_alpha=0.06` on `exp57`) unlocked **all-time Val high `5/16 (0.3125, math=3/4)`**, and half-step `exp62` (`align_alpha=0.035`) preserved `exp57`'s `dev=7/24` with `val=5/16` (`PROMOTED`).
  - `working_memory_persistence.py` (`exp58`–`exp59`, `exp61`, `exp63`–`exp65`): Top-1 shortcut damping + orthogonal `v/o_proj` working-memory boost + `final_norm_scale` refractory temperature margin + optional ZCA. **`exp58_wm_retinal_on_base` achieved the all-time lowest PPL (`20.0298` < baseline `20.3211`)** with `dev=6/24` (`inst=1/6, state=1/6`), and **`exp59_wm_gentle_on_exp57` hit `dev=8/24 (0.3333)` while dropping `exp57`'s PPL by `-0.703` (`21.8430 -> 21.1399`)**. In Wave 10 on `exp62`, **`exp64_exp62_plus_wm_norm_only`** (`final_norm_scale=0.965, late_down_gain=1.015` only) and **`exp65_exp62_plus_wm_exp59`** preserved **`val=5/16`** while cutting PPL by **`-0.770` (`21.1386`)** and **`-0.710` (`21.1982`)** (`dev=6/24`).
- **Wave 10 — Optimal Transport & Algebraic Topology (`exp66`–`exp69`):**
  - `sinkhorn_ot_balance.py` (`exp66`, `exp68`): Log-domain Sinkhorn-Knopp doubly-stochastic row/col balancing conserving `||W||_F`. On `base` (`exp66`, `ot_alpha=0.18`), hit `dev=6/24 (math=2/6, inst=1/6)` at `ppl=22.7368` (`> 22.3532` limit); on `exp62` (`exp68`, `ot_alpha=0.08`, MLPs only), dropped PPL to `21.6396` with `dev=6/24, val=4/16`.
  - `hodge_laplacian_head_flow.py` (`exp67`, `exp69`): Helmholtz-Hodge symmetric/skew flow (`W_sym + W_skew`) + spectral Graph-Laplacian head heat diffusion (`matrix_exp(-heat_t * L)`). On `base` (`exp67`, `sym_scale=0.95, skew_scale=1.06, heat_t=0.08`), lowered PPL to `20.6819` (`dev=5/24, val=3/16`). On `exp62` (`exp69`, pure rotational skew boost `sym_scale=0.96, skew_scale=1.05, heat_t=0.0` on `o_proj`), unlocked `dev_math_1` (`128` -> `73` tok) to hit **`dev=8/24 (0.3333)` + `val=5/16 (0.3125)`** (`ppl=21.9411`) and **PROMOTED**.

---

## 4. Playbook: How to Theorize New Techniques, Cross-Domain Theories & Experiments

Use this exact diagnostic-to-operator loop when inventing new transforms or designing follow-up experiments:

### Step A — Empirical Pathology Diagnosis (Dev Traces + Structural Probe Only)
1. Inspect `diagnostics/best_dev_traces.json` (currently `exp69`, `8/24` Dev) and `diagnostics/baseline_probe.json`:
   - **Check generation length vs. correctness:** In `exp69`, solved items derive cleanly (`dev_math_1`: `73` tokens, `dev_math_3`: `97` tokens; `dev_inst_1`: `26` tokens; `dev_state_2`: `14` tokens), whereas `15` of the `16` failed items **short-circuit in `6–43` tokens** (`dev_math_2` `13` tok -> `48.0`, `dev_math_4` `11` tok -> `3.0`, `dev_math_5` `14` tok -> `8.75`, `dev_math_6` `34` tok -> `95.0`, `dev_logic_4` `13` tok -> `Box 3`, `dev_logic_5` `43` tok -> unfinished prose, `dev_state_3/4/5/6` `9–17` tok, `dev_inst_2/3/4/5/6` `6–17` tok), and `1` item errors on a long derivation (`dev_state_1` `113` tok -> `a=10, b=14` vs `a=14, b=7`).
   - **Inspect structural signatures (`baseline_probe.json`):** Look for per-layer kurtosis spikes (`L17` `+47.77`), premature late-layer logit-lens entropy drops (`L22` `-1.49`), early rank-1 dominance (`L0..L4`), or residual norm drops (`L24` `-7.79`).
   - **Compare adjacent checkpoints (`experiments.jsonl`):** Identify what each operator fixed vs. broke (e.g., `exp50` syncing `q_proj+o_proj` hurt `val_math`; `exp55` syncing `o_proj` only kept `val=4/16`; `exp62` Procrustes lifted `val` from `4/16` to `5/16`; `exp69` Hodge skew flow lifted `exp62` from `7/24` to `8/24`; `exp64` `final_norm_scale=0.965` cut `exp62` PPL by `-0.770` while holding `val=5/16`).

### Step B — Cross-Domain Translation Principles
Translate physical, biological, or mathematical laws into exact linear/spectral weight operators:
1. **Pick a mechanism matched to the diagnosed failure mode:**
   - *Premature short-circuiting / logit peaking* -> Statistical mechanics / control theory (`working_memory_persistence`: `final_norm_scale < 1.0`, top-1 shortcut damping, fractional ZCA lateral inhibition).
   - *MLP outlier channel dominance (`L17` kurtosis)* -> Coding theory / homeostasis (`wavelet_error_correction` anti-spike norm equalization).
   - *Inter-head routing jitter / variable swaps* -> Dynamical systems (`kuramoto_head_sync`: zero-diagonal phase coupling conserving per-head `||W_a||_F`).
   - *Inter-layer basis mismatch* -> Continuum mechanics / EM (`procrustes_polar_impedance`: `SO(d)` polar rotation conserving singular values).
   - *Optimal Transport / Sinkhorn* (`sinkhorn_ot_balance`: doubly-stochastic row/col energy balancing) and *Algebraic Topology / Spectral Graph Theory* (`hodge_laplacian_head_flow`: Helmholtz-Hodge `W_sym + W_skew` curl flow and Graph-Laplacian head heat diffusion `matrix_exp(-t L)`).
   - *Untapped candidate domains:* **Symplectic / Hamiltonian Geometry** (symplectic phase-space preservation across residual pairs), **Information Bottleneck / Rate-Distortion** (layer-wise mutual-information / SVD bitrate allocation), **Ecology / Lotka-Volterra** (competitive inhibition across competing attention heads or SwiGLU gate/up pairs), **Quantum / Unitary Cayley Flows** (Lie-algebra `exp(t A)` skew-symmetric orthogonal rotations on residual streams).
2. **Enforce invariant-preserving design rules:**
   - **GQA shape awareness:** Always verify Qwen2.5-0.5B shapes (`q/o_proj [896, 896]`, GQA `k/v_proj [128, 896]` with `2` KV heads and `7` Q heads/group, `down_proj [896, 4864]`, `gate/up_proj [4864, 896]`, `model.norm.weight [896]`).
   - **Conserve Frobenius norms / singular spectra where intended** (so you reshape direction/phase without destabilizing residual scale).
   - **Protect RoPE `q_proj` when aiming for Val generalization:** Empirically, `o_proj` + MLP edits preserve/improve Val (`exp55`, `exp57`, `exp62`), whereas aggressive `q_proj` changes often boost Dev at Val's expense (`exp48`, `exp50`).
   - **Exact identity at defaults + `max_rel_norm` trust region + `bfloat16` preservation** via `transforms/_streaming.py`, verified with `py_compile` and a synthetic GQA `bfloat16` checkpoint round-trip before running `loop.py`.

### Step C — Lean Experimentation & Verification Protocol
1. Run paired ablations (`base` vs. `best`, and half-strength steps when stacking onto a `best_ckpt` near the PPL cap — `exp69` sits at `ppl=21.9411`, leaving `~0.412` headroom below `22.3532`).
2. Use `.\.venv\Scripts\python.exe loop.py --mode run-one --source <base|best> --dtype bfloat16 --device cuda --timeout 600 --params-json '@tmp_params.json' ...`, cleaning temp JSONs after each run and stopping early to inspect any newly `PROMOTED` checkpoint.
3. Confirm every new `PROMOTED` checkpoint with a read-only CPU verification pass (`evaluator.py --model-dir best_ckpt --dtype bfloat16 --device cpu --baseline-ppl 20.2710 --baseline-stage1 3`).

---

## 5. Immediate Next Steps
1. **Recover PPL Headroom on `exp69` via `working_memory_persistence` (Top Priority):**
   - `exp69` (`ppl=21.9411`) has only `~0.412` PPL headroom before the `22.3532` cap, whereas `exp64` (`final_norm_scale=0.965, late_down_gain=1.015` on `exp62`) cut PPL by **`-0.770`** while holding `val=5/16`.
   - Test `exp64`-style `working_memory_persistence` (`final_norm_scale` in `0.965..0.980`, `late_down_gain=1.015`, `wm_top1_damp=1.0` or `0.95`, `retinal_beta=0.0`) on `best_ckpt` (`exp69`) to drop PPL toward **`~21.2`** while keeping `dev >= 8/24` and `val >= 5/16` (unlocking headroom for further transforms!).
2. **Test Graph-Laplacian Head Heat Diffusion (`heat_t`) & Solve Remaining Bottlenecks (`dev_state`, `dev_inst`):**
   - `exp70` (`hodge_laplacian_head_flow` ReLU Graph-Laplacian `heat_t=0.05` on `o_proj`) was queued after `exp69` promoted; test gentle `heat_t` (`0.03..0.06`, `sym_scale=1.0, skew_scale=1.0`) once PPL headroom is recovered (or directly on `exp69` if PPL impact is near zero).
   - Investigate the `15` short-circuit failures (`6–43` tok) and `dev_state_1` (`a=10, b=14` swap) in `diagnostics/best_dev_traces.json`, and build new cross-domain operators (e.g., Symplectic/Cayley Lie-algebra head rotations or Lotka-Volterra SwiGLU competition) targeting variable-slot binding and strict format constraints (`dev_inst_2..6`).
3. **Optional Scale Track (`Qwen/Qwen2.5-1.5B-Instruct`):**
   - Once `0.5B` gains saturate or reach `dev >= 9/24, val >= 5/16` stably, ask the user before downloading/benchmarking a parallel track on `Qwen/Qwen2.5-1.5B-Instruct` (using the same RTX 3050 CUDA + `second_order` + cross-domain pipeline).


---

## 6. Pause Checkpoint & RTX 3050 CUDA Transfer (`AIModelTestin_to_3050.zip`)
- **`0.5B` Current Winner (`best_ckpt`):** `exp73_cayley_swiglu_on_best` (`ppl=21.4642, dev=7/24, val=5/16` on CPU). Cross-size `1.5B -> 0.5B` Blueprint PoC (`exp82` on `base`) lifted `0.5B` base `4/24 -> 5/24` (`math 1 -> 2`).
  - **Step 5 (`exp73` on top of `exp69` `best_ckpt`, `transforms/cayley_swiglu_coupling.py`):**
    ```json
    {"cayley_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "cayley_t": 0.035, "swiglu_layers": [14, 15, 16, 17, 18, 19, 20, 21], "gu_align_alpha": 0.02, "gu_compete_beta": 0.06, "final_norm_scale": 0.975, "late_layers": [18, 19, 20, 21, 22], "late_down_gain": 1.015, "max_rel_norm": 0.15}
    ```
- **`1.5B` Parallel Track (`tracks/qwen1_5b/`, `models/base_1.5b`):**
  - `models/base_1.5b` is sharded into two `<1.78 GB` shards for Windows `safetensors` stability.
  - **Recorded Baseline:** `ppl=13.0153`, `stage1=3/8`, `dev=11/24 (math=5/6, logic=4/6, state=1/6, instruction=1/6)`, `val=5/16 (math=1/4, logic=3/4, state=0/4, instruction=1/4)`.

### RTX 3050 CUDA Restore Steps
1. Unzip `AIModelTestin_to_3050.zip` over `d:\AIModelTestin_code` (includes `models/base_1.5b`, all 84 `0.5B` runs, `tracks/qwen1_5b/`, all 32 transforms, blueprints, and probes; preserves existing CUDA `.venv`, `models/base`, and `diagnostics/second_order_base.pt`).
2. Restore RTX 3050 settings in `config.py`: `NUM_THREADS = 8`, `MAX_RAM_MB = 10240`, `FULL_EVAL_TIMEOUT_SEC = 600`.
3. Rebuild `0.5B` `best_ckpt` (`exp73`) in 1 step on top of existing `exp69` `best_ckpt` (copy `best_ckpt` -> `tmp_exp69`, run `modifier.py --transform cayley_swiglu_coupling --base-dir tmp_exp69 --out-dir best_ckpt --params-json @p73.json`, delete `tmp_exp69` & `p73.json`) — or run the 5-step chain (`exp55 -> exp57 -> exp62 -> exp69 -> exp73`) from `models/base`.
4. For `1.5B` on RTX 3050 (`4 GB` VRAM): set `$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"`, close GPU-heavy apps, run `diagnostics/probe.py --model-dir models/base_1.5b --dtype bfloat16 --traces-json tracks/qwen1_5b/diagnostics/baseline_dev_traces.json --out-json tracks/qwen1_5b/diagnostics/baseline_probe.json --max-dev-items 16`, confirm `1.5B` CUDA baseline (`run_1_5b.py`), and run `exp01_1p5b_kuramoto_antispike` via `run_1_5b.py --mode run-one --source base --dtype bfloat16 --device cuda`.
5. `0.5B` Wave 15 ready-to-run transforms (`acoustic_standing_wave.py`, `physarum_triad_flow.py`, pure Myelination ablation on `ei_balance_synaptic_pruning.py`) take only `~43s` each on RTX 3050 CUDA.


---

## 7. Logged Transfer Archive: Static Ceiling (`0.5B` `exp84`–`exp94`, `1.5B` `exp01`–`exp20`), Moonshot Theories & Phase 3 Prompt

### A. `0.5B` Static Runs (`exp84`–`exp94`, 95 total rows in `experiments.jsonl` & `research_log.md`)
- `exp84_myelination_only_on_best` (`ei_balance_synaptic_pruning`): `ppl=21.4024`, `dev=7/24`, `val=4/16`.
- `exp85_acoustic_dc_notch_on_best` (`acoustic_standing_wave`): `ppl=21.4570`, `dev=7/24`, `val=5/16` (tied `exp73`); `exp91_acoustic_dc_notch_strong_on_best`: `ppl=21.4021`, `dev=5/24`, `val=2/16`.
- `exp86_physarum_triad_on_best` (`physarum_triad_flow`): `ppl=21.4622`, `dev=7/24`, `val=5/16` (tied `exp73`).
- `exp87`–`exp90` (`gqa_mimo_subspace_ortho`, `passivity_loop_shaping`, `birkhoff_lie_head_braid`, `geodesic_swiglu_transport`): `dev=4–6/24`, `val=3–4/16`.
- `exp92`–`exp94` (`rosetta_scale_distill`, `1.5B -> 0.5B` closed-form OT): `dev=5–6/24`, `val=3–4/16`, `ppl=21.80–22.22`.
- **Conclusion:** Static zero-SGD `0.5B` winner remains `exp73_cayley_swiglu_on_best` (`dev=7/24`, `val=5/16`, `ppl=21.4642` on CPU / `exp69` `8/24, 5/16` on CUDA).

### B. `1.5B` Static Runs (`exp01`–`exp20`, 21 total rows in `tracks/qwen1_5b/experiments.jsonl` & `tracks/qwen1_5b/research_log.md`)
- **Promoted Winner (`tracks/qwen1_5b/best_ckpt`):** **`exp18_1p5b_vocab_manifold_l20_25_sharp_base`** (`transforms/vocab_manifold_surgery.py`, `--source base`): `ppl=13.0808`, `stage1=5/8`, **`dev=13/24 (0.5417: math=4/6, logic=5/6, state=2/6, instruction=2/6)`**, **`val=8/16 (0.5000: math=2/4, logic=4/4, state=0/4, instruction=2/4)`** (`1.6x` baseline Val).
- Other notable `1.5B` runs: `exp04` & `exp10` (`cayley_swiglu_coupling`) reached `val=7/16` (`dev=10/24`), `exp06/09/13` (`hodge_laplacian_head_flow`) reached `dev=12/24` (`val=5/16`), `exp19/20` (`recurrent_depth_1p5b`) hit `dev=10/24, 6/24`; **`val_state` remained `0/4`** across all promoted static checkpoints.

### C. Autopsy, Moonshot Theories & Phase 2B Proxy Results
- **Phase 1 Autopsy (`diagnostics/phase1_autopsy.md`, `diagnostics/rosetta_bridge_report.json`):** Static `<= 15%` perturbations of frozen weights are bounded to `<= 2.5x` (`val_state=0/4`) due to: (1) basin-preserving trust-region ceiling, (2) zero multi-token rollout credit assignment (`1.5B -> 0.5B` deep-layer CCA `cos_M_du` drops to `0.061` at L20, `cos_M_ov=0.026`), (3) untrained depth duplication drift, (4) near-full-rank MLPs (`0.94–0.96`), and (5) `n_kv_heads=2` state-overwrite aliasing + premature `L17/L22` attractor collapse.
- **Hard-5x Benchmark (`diagnostics/hard_5x_suite.py`, 216 items) & 4 Moonshot Paradigms (`discoveries/moonshot_theories_draft.md`, `paradigm_ledger.md`, `paradigms/track_{a,b,c,d}.py`):**
  - Baselines: `0.5B` `0/216 (0.00%)`; `1.5B val` `2/72 (2.78%, d>=3: 0/57)`.
  - Phase 2B `0.5B` GPU fast-fail proxies: **Track A (`DeltaFlow`)** `0/72`, **Track B (`EqLoop`)** `K=1: 2.70% -> K=12: 5.41%` (`99.58%` monotonic contraction), **Track C (`VeriSynth-NS`)** `val=1/72` (`A_l P_perp` preserved fluency `-0.14%` PPL, `max_ortho_res=8.26e-7`), **Track D (`ThermoDiff`)** `S=1: 5.71% -> S=12: 2.86%` (`+0.0 pts` vs future-mask ablation). All 4 were killed in Phase 2B because direct `"#### <ans>"` supervision lacked step-by-step traces and `0%` zero-shot `pass@6` starved GRPO.
- **Phase 3 Resume Prompt:** Full Phase 3 playbook & copy-paste prompt (Track E `VeriSynth-R1` shallow `d<=5` trace priming -> GRPO -> dual-Gram $A_l P_\perp$, Track F `TTT-FastLoRA` + `EqLoop`/`DeltaFlow` CoT, Track G `1.5B` transfer) are preserved in `discoveries/PHASE3_RESUME_PROMPT.md`.
