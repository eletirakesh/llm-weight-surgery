# Autonomous Weight-Engineering Research Log

- **Model**: `Qwen/Qwen2.5-0.5B-Instruct`
- **Eval Dtype**: `bfloat16`
- **Timestamp**: `2026-12-13T14:01:58Z`

## Baseline Summary

| Metric | Value |
| --- | --- |
| Calibration PPL | `20.2201` |
| Stage 1 Fast Gate | `3/8` |
| Dev Score | `4/24 (0.1667)` |
| Val Score (Aggregate) | `2/16 (0.1250)` |
| Elapsed Time | `245.455 s` |
| Peak RSS | `1730.15 MiB` |

### Baseline Category Breakdown

| Category | Dev | Val (Aggregate) |
| --- | --- | --- |
| instruction | 0/6 (0.000) | 1/4 (0.250) |
| logic | 3/6 (0.500) | 1/4 (0.250) |
| math | 1/6 (0.167) | 0/4 (0.000) |
| state | 0/6 (0.000) | 0/4 (0.000) |

### Per-Category Dev Failure Analysis

#### `instruction` (0/6 passed, 6 failed)
- `dev_inst_1`: expected='{"id": 7, "ok": true, "tags": ["a", "b"]}', extracted='```json\n{\n  "id": 7,\n  "ok": true,\n  "tags": ["a", "b"]\n}\n```' (empty or contains backticks)
- `dev_inst_2`: expected='FIG, PEAR, PLUM', extracted='apple, pear, plum' (expected='FIG, PEAR, PLUM', got='apple, pear, plum')
- `dev_inst_3`: expected='item,cost\nBag,12\nBook,9\nPen,3', extracted='```csv\nitem,cost\nPen,3\nBook,9\nBag,12\n```' (empty or contains backticks)
- `dev_inst_4`: expected='<6 words: w1=Green, w6=quietly.>', extracted='The green car quietly drove away.' (len=6, w1='The', w6='away.')
- `dev_inst_5`: expected='host=local\nmode=fast\nport=80', extracted='port: 80\nhost: local\nmode: fast' (lines=['port: 80', 'host: local', 'mode: fast'])
- `dev_inst_6`: expected="<2 'LOG: ' lines (>=2 words each) ending with '.', no 'e'>", extracted='LOG: Hello World\nLOG: This is a test.' (contains forbidden letter 'e')

#### `logic` (3/6 passed, 3 failed)
- `dev_logic_1`: expected='Alice=Knave, Bob=Knight', extracted='Alice=<Knight|Knave>, Bob=<Knight|Knave>' (marker:####; no key=str pairs in 'Alice=<Knight|Knave>, Bob=<Knight|Knave>')
- `dev_logic_4`: expected='Box 1', extracted='Box 3' (marker:####; expected=Box 1, got=Box 3)
- `dev_logic_5`: expected='B', extracted='This is because if all oaks are trees and no tree has metal leaves, then some me' (fallback:last_line; expected=B, got=This is because if all oaks are trees and no tree has metal leaves, then some metal )

#### `math` (1/6 passed, 5 failed)
- `dev_math_1`: expected='10', extracted='180' (fallback:last_line; expected=10.0, got=180.0)
- `dev_math_2`: expected='58', extracted='54' (fallback:last_line; expected=58.0, got=54.0)
- `dev_math_4`: expected='6', extracted='1' (fallback:last_line; expected=6.0, got=1.0)
- `dev_math_5`: expected='4.5', extracted='8.75' (fallback:last_line; expected=4.5, got=8.75)
- `dev_math_6`: expected='20', extracted='45' (marker:####; expected=20.0, got=45.0)

#### `state` (0/6 passed, 6 failed)
- `dev_state_1`: expected='a=14, b=7', extracted='a=7, b=14' (fallback:last_line; expected={'a': 14, 'b': 7}, got={'a': 7, 'b': 14})
- `dev_state_2`: expected='[3, 4]', extracted='[]]' (marker:####; expected=[3, 4], got=[])
- `dev_state_3`: expected='(5, 3), East', extracted='(4, 3), South' (marker:####; expected=(5,3,East), got=(4,3,south))
- `dev_state_4`: expected='$20, 1 books', extracted='Sam has $30 and 0 books' (marker:####; expected '$<money>, <books> books', got 'Sam has $30 and 0 books')
- `dev_state_5`: expected='1=Red, 2=Green, 3=Blue', extracted='1=Green, 2=Red, 3=Blue' (marker:####; expected={'1': 'red', '2': 'green', '3': 'blue'}, got={'1': 'green', '2': 'red', '3': 'blue'})
- `dev_state_6`: expected='my dogs', extracted='my dog is a cat.' (marker:####; expected='my dogs', got='my dog is a cat.')

## Experiments

### `exp01_spec_qk_mlp` — PROMOTED
- **Timestamp**: `2026-12-13T14:17:51Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `spectral_qk_surgery` | **Params**: `{"mid_qk_gain": 1.1, "late_qk_gain": 1.12, "l0_top1_damp": 0.85, "mlp_gamma": 1.05, "late_down_gain": 1.03}`
- **Hypothesis**: Theory 1: Damp L0 Q/K rank-1 dominance, sharpen mid/late QK attention, reshape MLP spectrum gamma=1.05, and boost late down_proj.
- **Gate / Metrics**: PPL=`20.7153`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`263.63s`, peak_rss=`1729.68 MiB`
- **Decision**: `PROMOTED` (`improved_dev (0.2083 > 0.1667, val=0.2500)`)

### `exp02_qk_sharpen_only` — REJECTED
- **Timestamp**: `2026-12-13T14:22:34Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `spectral_qk_surgery` | **Params**: `{"mid_qk_gain": 1.18, "late_qk_gain": 1.2, "l0_top1_damp": 0.8, "mlp_gamma": 1.0, "late_down_gain": 1.0}`
- **Hypothesis**: Theory 1 ablation: Stronger QK attention sharpening + L0 rank-1 damping without MLP spectral reshaping.
- **Gate / Metrics**: PPL=`20.6307`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `1/16 (0.0625)` [instruction=0/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`273.321s`, peak_rss=`1729.55 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp03_ortho_coder_mid` — ABORTED
- **Timestamp**: `2026-12-13T14:25:13Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `orthogonal_coder_inject` | **Params**: `{"secondary_dir": "models/secondary/coder", "layer_start": 6, "layer_end": 21, "outside_scale": 0.0, "attn_alpha": 0.35, "mlp_alpha": 0.35, "ortho_proj_k": 32, "svd_rank_frac": 0.5}`
- **Hypothesis**: Theory 2: Inject SVD-denoised Coder delta orthogonal to Instruct top-32 fluency subspace in layers 6..21.
- **Gate / Metrics**: PPL=`28.0110`, Stage1=`0/8`, Aborted=`True` (`Calibration PPL 28.0110 exceeded limit 27.2972 (baseline=20.2201, ratio=1.35)`)
- **Dev**: `0/0 (0.0000)` [n/a]
- **Val**: `0/0 (0.0000)` [n/a]
- **Resources**: total_elapsed=`150.165s`, peak_rss=`1730.38 MiB`
- **Decision**: `ABORTED` (`aborted: Calibration PPL 28.0110 exceeded limit 27.2972 (baseline=20.2201, ratio=1.35)`)

### `exp04_ortho_coder_strong` — ABORTED
- **Timestamp**: `2026-12-13T14:29:30Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `orthogonal_coder_inject` | **Params**: `{"secondary_dir": "models/secondary/coder", "layer_start": 4, "layer_end": 22, "outside_scale": 0.1, "attn_alpha": 0.55, "mlp_alpha": 0.55, "norm_alpha": 0.2, "ortho_proj_k": 16, "svd_rank_frac": 0.75}`
- **Hypothesis**: Theory 2 variant: Stronger Coder delta with norm_alpha=0.20 and outside_scale=0.1 to keep LayerNorms aligned with injected weights.
- **Gate / Metrics**: PPL=`34.7609`, Stage1=`0/8`, Aborted=`True` (`Calibration PPL 34.7609 exceeded limit 27.2972 (baseline=20.2201, ratio=1.35)`)
- **Dev**: `0/0 (0.0000)` [n/a]
- **Val**: `0/0 (0.0000)` [n/a]
- **Resources**: total_elapsed=`199.281s`, peak_rss=`1958.62 MiB`
- **Decision**: `ABORTED` (`aborted: Calibration PPL 34.7609 exceeded limit 27.2972 (baseline=20.2201, ratio=1.35)`)

### `exp05_depth_loop_4l` — REJECTED
- **Timestamp**: `2026-12-13T14:35:36Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `depth_loop_surgery` | **Params**: `{"start_layer": 12, "end_layer": 15, "dup_o_scale": 0.25, "dup_down_scale": 0.25, "dup_qk_gain": 1.05, "extrap_beta": 0.0}`
- **Hypothesis**: Theory 3a: Duplicate middle reasoning block (layers 12..15 -> 28 layers) with 0.25x attenuated output/down projections.
- **Gate / Metrics**: PPL=`20.0729`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=3/6, math=1/6, state=0/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=0/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`355.604s`, peak_rss=`1843.99 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.2500)`)

### `exp06_nullspace_contrast` — ABORTED
- **Timestamp**: `2026-12-13T14:38:49Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `nullspace_contrast_edit` | **Params**: `{"artifact_path": "diagnostics/contrast_base.pt", "alpha": 0.08, "target_modules": ["down_proj", "o_proj"], "max_rel_norm": 0.15}`
- **Hypothesis**: Theory 3b: Inject dev-only activation-contrast update projected onto calibration fluency null space.
- **Gate / Metrics**: PPL=`40.5679`, Stage1=`0/8`, Aborted=`True` (`Calibration PPL 40.5679 exceeded limit 27.2972 (baseline=20.2201, ratio=1.35)`)
- **Dev**: `0/0 (0.0000)` [n/a]
- **Val**: `0/0 (0.0000)` [n/a]
- **Resources**: total_elapsed=`40.966s`, peak_rss=`1730.55 MiB`
- **Decision**: `ABORTED` (`aborted: Calibration PPL 40.5679 exceeded limit 27.2972 (baseline=20.2201, ratio=1.35)`)

### `exp07_pure_mlp_spectral` — REJECTED
- **Timestamp**: `2026-12-13T14:46:03Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `spectral_qk_surgery` | **Params**: `{"mid_qk_gain": 1.0, "late_qk_gain": 1.0, "l0_top1_damp": 1.0, "mlp_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "mlp_gamma": 1.08, "late_down_gain": 1.03}`
- **Hypothesis**: Isolate pure Frobenius-preserving MLP spectral power reshaping (gamma=1.08, L10-21) + late_down_gain=1.03 with zero QK distortion.
- **Gate / Metrics**: PPL=`20.8559`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`270.552s`, peak_rss=`1729.27 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp08_swiglu_asym_spectral` — REJECTED
- **Timestamp**: `2026-12-13T14:51:13Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `adaptive_spectral_mlp` | **Params**: `{"layer_start": 8, "layer_end": 21, "cosine_taper": true, "gamma_gate": 1.14, "gamma_up": 1.06, "gamma_down": 1.1, "gamma_o": 1.04, "mp_tau": 0.0, "late_down_gain": 1.04}`
- **Hypothesis**: Theory 4: Asymmetric SwiGLU routing/value spectral sharpening (gate=1.14, down=1.10, up=1.06, o=1.04) with smooth cosine layer taper.
- **Gate / Metrics**: PPL=`20.3289`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`300.72s`, peak_rss=`1730.37 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp09_slerp_coder_025` — ABORTED
- **Timestamp**: `2026-12-13T14:52:23Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `slerp_spectral_fusion` | **Params**: `{"secondary_dir": "models/secondary/coder", "t_embed": 0.15, "t_attn": 0.25, "t_mlp": 0.25, "t_norm": 0.2, "t_bias": 0.25, "mlp_gamma": 1.0}`
- **Hypothesis**: Theory 5: Full-model coordinate-aligned SLERP fusion with Qwen2.5-Coder-0.5B-Instruct (t=0.15-0.25) to inject algorithmic state tracking without PPL blowup.
- **Gate / Metrics**: PPL=`104.9417`, Stage1=`0/8`, Aborted=`True` (`Calibration PPL 104.9417 exceeded limit 27.2972 (baseline=20.2201, ratio=1.35)`)
- **Dev**: `0/0 (0.0000)` [n/a]
- **Val**: `0/0 (0.0000)` [n/a]
- **Resources**: total_elapsed=`60.439s`, peak_rss=`2189.56 MiB`
- **Decision**: `ABORTED` (`aborted: Calibration PPL 104.9417 exceeded limit 27.2972 (baseline=20.2201, ratio=1.35)`)

### `exp10_compound_best_depth` — REJECTED
- **Timestamp**: `2026-12-13T15:01:34Z` | **Source**: `best` -> `C:\Users\layal\Downloads\AIModelTestin\best_ckpt`
- **Transform**: `depth_loop_surgery` | **Params**: `{"start_layer": 12, "end_layer": 15, "dup_o_scale": 0.3, "dup_down_scale": 0.3, "dup_qk_gain": 1.0, "extrap_beta": 0.1}`
- **Hypothesis**: Compound orthogonal wins: stack PPL-lowering damped extrapolated depth loop (24->28) directly onto best_ckpt (exp01 spectral winner).
- **Gate / Metrics**: PPL=`20.8226`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `0/16 (0.0000)` [instruction=0/4, logic=0/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`430.212s`, peak_rss=`1844.12 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0000 < 0.1250)`)

### `exp11_depth_extrap_5l` — REJECTED
- **Timestamp**: `2026-12-13T15:08:54Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `depth_loop_surgery` | **Params**: `{"start_layer": 11, "end_layer": 15, "dup_o_scale": 0.4, "dup_down_scale": 0.4, "dup_qk_gain": 1.0, "extrap_beta": 0.15}`
- **Hypothesis**: Push Theory 3a: +5 duplicated layers (24->29) with 0.40x residual scale and extrap_beta=0.15 depth-derivative extrapolation.
- **Gate / Metrics**: PPL=`21.4160`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=2/6, math=0/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=0/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`427.048s`, peak_rss=`1872.08 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp12_instruct_extrap_bandpass` — REJECTED
- **Timestamp**: `2026-12-13T15:26:19Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `instruct_delta_extrap` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "layer_start": 4, "layer_end": 23, "outside_scale": 0.2, "attn_alpha": 0.3, "mlp_alpha": 0.3, "norm_alpha": 0.15, "embed_alpha": 0.0, "bias_alpha": 0.15, "skip_top_k": 2, "top_damp": 0.4, "svd_rank_frac": 0.65, "max_rel_norm": 0.25}`
- **Hypothesis**: Theory 6a: Band-pass filtered Instruct-Base delta extrapolation (+0.30, damping top-2 stylistic modes 0.4x).
- **Gate / Metrics**: PPL=`20.1337`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=2/6, math=1/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`381.738s`, peak_rss=`1875.54 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp13_instruct_extrap_pure` — REJECTED
- **Timestamp**: `2026-12-13T15:32:16Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `instruct_delta_extrap` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "layer_start": 0, "layer_end": 23, "outside_scale": 1.0, "attn_alpha": 0.4, "mlp_alpha": 0.35, "norm_alpha": 0.25, "embed_alpha": 0.15, "bias_alpha": 0.25, "skip_top_k": 0, "top_damp": 1.0, "svd_rank_frac": 0.85, "max_rel_norm": 0.25}`
- **Hypothesis**: Theory 6b: Full-model pure SFT/RLHF task-vector extrapolation inside same pretrain basin.
- **Gate / Metrics**: PPL=`20.5022`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=2/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`338.465s`, peak_rss=`2189.36 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp14_head_precision_best` — ABORTED
- **Timestamp**: `2026-12-13T15:34:16Z` | **Source**: `best` -> `C:\Users\layal\Downloads\AIModelTestin\best_ckpt`
- **Transform**: `head_precision_surgery` | **Params**: `{"layer_start": 0, "layer_end": 23, "collapse_thresh": 0.12, "collapse_damp": 0.75, "diffuse_thresh": 0.78, "diffuse_gamma": 1.12, "diffuse_gain": 1.04}`
- **Hypothesis**: Theory 7: Head-adaptive spectral surgery on best_ckpt — damp collapsed shortcut heads and sharpen diffuse heads.
- **Gate / Metrics**: PPL=`24.0512`, Stage1=`0/8`, Aborted=`True` (`Stage 1 passed 0/8 probes (baseline passed 3)`)
- **Dev**: `0/0 (0.0000)` [n/a]
- **Val**: `0/0 (0.0000)` [n/a]
- **Resources**: total_elapsed=`104.285s`, peak_rss=`1729.66 MiB`
- **Decision**: `ABORTED` (`aborted: Stage 1 passed 0/8 probes (baseline passed 3)`)

### `exp15_retinal_lateral_inhibit` — REJECTED
- **Timestamp**: `2026-12-13T15:42:38Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `lateral_inhibition_surgery` | **Params**: `{"layer_start": 8, "layer_end": 22, "beta_o": 0.06, "beta_up": 0.05, "beta_v": 0.04, "gamma_gate": 1.1, "gamma_down": 1.05}`
- **Hypothesis**: Neuroscience (Retinal Lateral Inhibition): fractional ZCA decorrelation on o/up/v_proj + crisp gate/down_proj sharpening.
- **Gate / Metrics**: PPL=`21.8947`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=1/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`345.414s`, peak_rss=`1730.74 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp16_ode_midpoint_substep` — REJECTED
- **Timestamp**: `2026-12-13T15:50:25Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `ode_midpoint_substep` | **Params**: `{"start_layer": 11, "end_layer": 15, "orig_step_scale": 0.65, "mid_step_scale": 0.45}`
- **Hypothesis**: Numerical Physics (RK2 ODE Sub-Stepping): interleave geodesic midpoint layers L11.5..L14.5 (24->28L) with conserved step size.
- **Gate / Metrics**: PPL=`21.0935`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `1/24 (0.0417)` [instruction=0/6, logic=0/6, math=1/6, state=0/6]
- **Val**: `1/16 (0.0625)` [instruction=0/4, logic=1/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`459.913s`, peak_rss=`1844.44 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp17_optical_glare_impedance` — REJECTED
- **Timestamp**: `2026-12-13T15:54:51Z` | **Source**: `best` -> `C:\Users\layal\Downloads\AIModelTestin\best_ckpt`
- **Transform**: `optical_glare_impedance` | **Params**: `{"sigma_thresh": 3.0, "knee": 0.5, "smooth_alpha": 0.2, "include_final_norm": false}`
- **Hypothesis**: Optics/Waveguides: soft HDR tanh compression of RMSNorm glare channels + 3-point binomial depth impedance matching on best_ckpt.
- **Gate / Metrics**: PPL=`21.8233`, Stage1=`1/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`258.94s`, peak_rss=`1730.39 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.2500)`)

### `exp18_sft_gradient_120` — REJECTED
- **Timestamp**: `2026-12-13T16:01:09Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `instruct_delta_extrap` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "layer_start": 0, "layer_end": 23, "outside_scale": 1.0, "attn_alpha": 1.2, "mlp_alpha": 1.0, "norm_alpha": 0.6, "embed_alpha": 0.35, "bias_alpha": 0.6, "skip_top_k": 0, "top_damp": 1.0, "svd_rank_frac": 0.9, "max_rel_norm": 0.25}`
- **Hypothesis**: Evolutionary Fitness-Gradient Extrapolation: push same-basin Instruct-Base delta from 1.6% (exp13 unlocked dev math 2/6) to ~4.5% shift.
- **Gate / Metrics**: PPL=`24.1790`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=1/6, math=2/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=0/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`367.488s`, peak_rss=`2189.05 MiB`
- **Decision**: `REJECTED` (`ppl_exceeded_limit (24.1790 > 22.2421)`)

### `exp19_nullspace_gentle` — REJECTED
- **Timestamp**: `2026-12-13T16:06:11Z` | **Source**: `best` -> `C:\Users\layal\Downloads\AIModelTestin\best_ckpt`
- **Transform**: `nullspace_contrast_edit` | **Params**: `{"artifact_path": "diagnostics/contrast_base.pt", "alpha": 0.015, "target_modules": ["down_proj"], "max_rel_norm": 0.015}`
- **Hypothesis**: Gentle calibration-nullspace activation contrast steering (down_proj only, 5x smaller than exp06) on best_ckpt.
- **Gate / Metrics**: PPL=`20.9458`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=2/6, math=1/6, state=0/6]
- **Val**: `1/16 (0.0625)` [instruction=0/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`294.846s`, peak_rss=`1729.96 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp20_best_plus_retinal` — REJECTED
- **Timestamp**: `2026-12-13T16:12:19Z` | **Source**: `best` -> `C:\Users\layal\Downloads\AIModelTestin\best_ckpt`
- **Transform**: `lateral_inhibition_surgery` | **Params**: `{"layer_start": 10, "layer_end": 22, "beta_o": 0.035, "beta_up": 0.03, "beta_v": 0.025, "gamma_gate": 1.04, "gamma_down": 1.0}`
- **Hypothesis**: Synthesize best_ckpt (exp01) + gentle retinal lateral inhibition to keep val=4/16 while unlocking dev_inst_1 within ppl<=22.24.
- **Gate / Metrics**: PPL=`21.0461`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=2/6, math=1/6, state=0/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`277.701s`, peak_rss=`1730.24 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.2500)`)

### `exp21_best_plus_sft_055` — REJECTED
- **Timestamp**: `2026-12-13T16:19:11Z` | **Source**: `best` -> `C:\Users\layal\Downloads\AIModelTestin\best_ckpt`
- **Transform**: `instruct_delta_extrap` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "layer_start": 0, "layer_end": 23, "outside_scale": 1.0, "attn_alpha": 0.6, "mlp_alpha": 0.5, "norm_alpha": 0.25, "embed_alpha": 0.0, "bias_alpha": 0.25, "skip_top_k": 0, "top_damp": 1.0, "svd_rank_frac": 0.85, "max_rel_norm": 0.25}`
- **Hypothesis**: Synthesize best_ckpt (exp01) + sweet-spot SFT gradient extrapolation (embed_alpha=0.0) to combine dev math=2/6 with val=4/16.
- **Gate / Metrics**: PPL=`21.9874`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=2/6, state=0/6]
- **Val**: `1/16 (0.0625)` [instruction=1/4, logic=0/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`379.303s`, peak_rss=`1873.83 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp22_sft_sweetspot_075` — REJECTED
- **Timestamp**: `2026-12-13T16:27:41Z` | **Source**: `base` -> `C:\Users\layal\Downloads\AIModelTestin\models\base`
- **Transform**: `instruct_delta_extrap` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "layer_start": 0, "layer_end": 23, "outside_scale": 1.0, "attn_alpha": 0.75, "mlp_alpha": 0.65, "norm_alpha": 0.35, "embed_alpha": 0.1, "bias_alpha": 0.35, "skip_top_k": 0, "top_damp": 1.0, "svd_rank_frac": 0.85, "max_rel_norm": 0.25}`
- **Hypothesis**: Sweet-spot SFT gradient extrapolation between exp13 (alpha=0.40) and exp18 (alpha=1.20) inside ppl<=22.24.
- **Gate / Metrics**: PPL=`21.7875`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=2/6, math=1/6, state=0/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=0/4, math=2/4, state=1/4]
- **Resources**: total_elapsed=`447.876s`, peak_rss=`2189.14 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.1250 vs best=0.2083, val=0.2500 vs best=0.2500)`)

### `exp23_immune_strict_top25` — REJECTED
- **Timestamp**: `2026-12-13T18:51:59Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `immune_sft_selection` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "mask_path": "diagnostics/immune_masks.pt", "layer_start": 4, "layer_end": 23, "zero_below_q": 0.75, "top_frac": 0.2, "alpha_hi": 1.6, "attn_alpha_hi": 0.6, "qkv_alpha": 0.0, "norm_alpha": 0.0, "bias_alpha": 0.0, "embed_alpha": 0.0, "retinal_beta": 0.0, "max_rel_norm": 0.25}`
- **Hypothesis**: Theory 8 (strict top 20-25%): amplify only top-25% dev-selective MLP/o_proj SFT neurons (zero_below_q=0.75, top_frac=0.20) with qkv_alpha=0.0 so fluency neurons and QKV remain untouched.
- **Gate / Metrics**: PPL=`20.3472`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=2/6, math=1/6, state=0/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`334.615s`, peak_rss=`2070.17 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.2500)`)

### `exp24_immune_default_full` — REJECTED
- **Timestamp**: `2026-12-13T18:58:21Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `immune_sft_selection` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "mask_path": "diagnostics/immune_masks.pt", "layer_start": 4, "layer_end": 23, "zero_below_q": 0.6, "top_frac": 0.25, "alpha_hi": 1.8, "attn_alpha_hi": 0.6, "qkv_alpha": 0.25, "norm_alpha": 0.0, "bias_alpha": 0.0, "embed_alpha": 0.0, "retinal_beta": 0.0, "max_rel_norm": 0.25}`
- **Hypothesis**: Theory 8 (Wave 6 defaults): ramp SFT delta from 60th to 75th percentile (alpha_hi=1.80, attn_alpha_hi=0.60) with uniform qkv_alpha=0.25 across L4-23.
- **Gate / Metrics**: PPL=`20.7473`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=3/6, math=0/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`374.453s`, peak_rss=`2096.29 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp25_immune_retinal_composite` — REJECTED
- **Timestamp**: `2026-12-13T19:03:49Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `immune_sft_selection` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "mask_path": "diagnostics/immune_masks.pt", "layer_start": 4, "layer_end": 23, "zero_below_q": 0.7, "top_frac": 0.2, "alpha_hi": 1.5, "attn_alpha_hi": 0.5, "qkv_alpha": 0.15, "norm_alpha": 0.0, "bias_alpha": 0.0, "embed_alpha": 0.0, "retinal_beta": 0.03, "retinal_eps": 0.0001, "max_rel_norm": 0.25}`
- **Hypothesis**: Theory 8 + Signal 2 composite: top-20/30% immune SFT amplification (qkv_alpha=0.15) combined with gentle retinal ZCA lateral inhibition (retinal_beta=0.03) on o_proj/up_proj to unlock instruction adherence without PPL blowup.
- **Gate / Metrics**: PPL=`20.6209`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=2/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`320.058s`, peak_rss=`2141.86 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp26_subspace_ridge_pure` — REJECTED
- **Timestamp**: `2026-12-13T19:22:53Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `subspace_nullspace_sft` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "second_order_path": "diagnostics/second_order_base.pt", "proj_mode": "ridge_whitened", "device": "auto", "layer_start": 4, "layer_end": 23, "ridge": 0.05, "zero_below_q": 0.6, "top_frac": 0.25, "mu_power": 1.0, "mlp_alpha": 1.5, "gate_up_scale": 0.35, "attn_alpha": 0.75, "qkv_alpha": 0.0, "calib_suppress": 0.0, "retinal_beta": 0.0, "mlp_gamma": 1.0, "max_rel_norm": 0.2}`
- **Hypothesis**: Full-covariance ridge_whitened projection of dW = W_instruct - W_base (L4-23, qkv_alpha=0.0) amplifies coordinated dev-vs-calib reasoning directions while suppressing fluency subspaces (lambda = 0.05 * tr(C_calib)/d), keeping PPL near ~20.4-20.7 while outperforming diagonal exp23.
- **Gate / Metrics**: PPL=`20.3107`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `2/24 (0.0833)` [instruction=0/6, logic=2/6, math=0/6, state=0/6]
- **Val**: `1/16 (0.0625)` [instruction=0/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`136.684s`, peak_rss=`4946.12 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp27_subspace_nullspace_gateup` — REJECTED
- **Timestamp**: `2026-12-13T19:25:23Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `subspace_nullspace_sft` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "second_order_path": "diagnostics/second_order_base.pt", "proj_mode": "nullspace_contrast", "device": "auto", "layer_start": 4, "layer_end": 23, "null_calib_frac": 0.9, "null_calib_k": 0, "zero_below_q": 0.55, "top_frac": 0.25, "mu_power": 1.0, "mlp_alpha": 1.4, "gate_up_scale": 0.75, "attn_alpha": 0.7, "qkv_alpha": 0.0, "calib_suppress": 0.08, "retinal_beta": 0.0, "mlp_gamma": 1.0, "max_rel_norm": 0.2}`
- **Hypothesis**: Exact orthogonal calibration-nullspace projection (null_calib_frac=0.90) across the full SwiGLU gate/up/down pathway (gate_up_scale=0.75) plus gentle fluency-delta damping (calib_suppress=0.08) isolates reasoning circuits orthogonal to top-90% calibration prose variance.
- **Gate / Metrics**: PPL=`20.7303`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=3/6, math=1/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`144.792s`, peak_rss=`6511.62 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp28_subspace_ridge_retinal` — REJECTED
- **Timestamp**: `2026-12-13T19:28:10Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `subspace_nullspace_sft` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "second_order_path": "diagnostics/second_order_base.pt", "proj_mode": "ridge_whitened", "device": "auto", "layer_start": 4, "layer_end": 23, "ridge": 0.05, "zero_below_q": 0.6, "top_frac": 0.25, "mu_power": 1.0, "mlp_alpha": 1.35, "gate_up_scale": 0.4, "attn_alpha": 0.65, "qkv_alpha": 0.0, "calib_suppress": 0.0, "retinal_beta": 0.035, "retinal_eps": 0.0001, "mlp_gamma": 1.0, "max_rel_norm": 0.2}`
- **Hypothesis**: Combining full-covariance ridge_whitened SFT amplification with gentle retinal ZCA decorrelation (retinal_beta=0.035 on o_proj/up_proj, matching exp15/exp25 sweet spot) reduces repetitive/markdown attractors to unlock instruction & math items while keeping PPL well under 22.24.
- **Gate / Metrics**: PPL=`20.7548`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `2/24 (0.0833)` [instruction=0/6, logic=2/6, math=0/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`160.937s`, peak_rss=`4947.54 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp29_subspace_ridge_mlp_gamma` — REJECTED
- **Timestamp**: `2026-12-13T19:31:14Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `subspace_nullspace_sft` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "second_order_path": "diagnostics/second_order_base.pt", "proj_mode": "ridge_whitened", "device": "auto", "layer_start": 4, "layer_end": 23, "ridge": 0.05, "zero_below_q": 0.6, "top_frac": 0.25, "mu_power": 1.0, "mlp_alpha": 1.35, "gate_up_scale": 0.4, "attn_alpha": 0.75, "qkv_alpha": 0.0, "calib_suppress": 0.0, "retinal_beta": 0.0, "mlp_gamma": 1.05, "max_rel_norm": 0.2}`
- **Hypothesis**: Compounding ridge_whitened SFT subspace selection with exp01's Frobenius-preserving MLP spectral sharpening (mlp_gamma=1.05) sharpens dominant reasoning singular modes without perturbing QKV or calibration fluency, targeting Dev >= 5/24 and Val >= 4/16.
- **Gate / Metrics**: PPL=`20.4233`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=3/6, math=0/6, state=0/6]
- **Val**: `1/16 (0.0625)` [instruction=0/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`179.082s`, peak_rss=`4946.09 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp30_best_plus_immune25` — REJECTED
- **Timestamp**: `2026-12-13T19:39:40Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `immune_sft_selection` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "mask_path": "diagnostics/immune_masks.pt", "layer_start": 4, "layer_end": 23, "zero_below_q": 0.75, "top_frac": 0.2, "alpha_hi": 1.6, "attn_alpha_hi": 0.6, "qkv_alpha": 0.0, "norm_alpha": 0.0, "bias_alpha": 0.0, "embed_alpha": 0.0, "retinal_beta": 0.0, "max_rel_norm": 0.25}`
- **Hypothesis**: Stack strict top-25% immune SFT selection (qkv_alpha=0.0, exp23) directly onto best_ckpt (exp01 spectral winner) to combine Val=3/16 low-PPL reasoning with exp01 Dev=5/24.
- **Gate / Metrics**: PPL=`21.3386`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=2/6, math=1/6, state=0/6]
- **Val**: `1/16 (0.0625)` [instruction=0/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`47.697s`, peak_rss=`2070.43 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp31_best_plus_nullspace_gateup` — REJECTED
- **Timestamp**: `2026-12-13T19:42:11Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `subspace_nullspace_sft` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "second_order_path": "diagnostics/second_order_base.pt", "proj_mode": "nullspace_contrast", "device": "auto", "layer_start": 4, "layer_end": 23, "null_calib_frac": 0.9, "null_calib_k": 0, "zero_below_q": 0.55, "top_frac": 0.25, "mu_power": 1.0, "mlp_alpha": 1.4, "gate_up_scale": 0.75, "attn_alpha": 0.7, "qkv_alpha": 0.0, "calib_suppress": 0.08, "retinal_beta": 0.0, "mlp_gamma": 1.0, "max_rel_norm": 0.2}`
- **Hypothesis**: Stack orthogonal calibration-nullspace contrast (exp27) onto best_ckpt (exp01) to preserve exp01 spectral gains while adding nullspace math/instruction SFT signal.
- **Gate / Metrics**: PPL=`21.2184`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=3/6, math=0/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`145.738s`, peak_rss=`6505.11 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp32_best_immune25_retinal` — REJECTED
- **Timestamp**: `2026-12-13T19:43:14Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `immune_sft_selection` | **Params**: `{"secondary_dir": "models/secondary/base_pretrain", "mask_path": "diagnostics/immune_masks.pt", "layer_start": 4, "layer_end": 23, "zero_below_q": 0.75, "top_frac": 0.2, "alpha_hi": 1.4, "attn_alpha_hi": 0.5, "qkv_alpha": 0.0, "norm_alpha": 0.0, "bias_alpha": 0.0, "embed_alpha": 0.0, "retinal_beta": 0.03, "retinal_eps": 0.0001, "max_rel_norm": 0.25}`
- **Hypothesis**: Stack strict top-25% immune SFT + gentle retinal ZCA lateral inhibition (beta=0.03) onto best_ckpt to break markdown/format traps while holding Dev/Val gains.
- **Gate / Metrics**: PPL=`21.3234`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `2/24 (0.0833)` [instruction=0/6, logic=2/6, math=0/6, state=0/6]
- **Val**: `1/16 (0.0625)` [instruction=0/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`58.063s`, peak_rss=`2107.56 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp33_thermo_helmholtz_base` — REJECTED
- **Timestamp**: `2026-12-13T19:45:10Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `thermo_gibbs_anneal` | **Params**: `{"early_notch_layers": [0, 1, 2, 3, 4], "early_notch_depth": 0.18, "late_notch_layers": [18, 19, 20, 21, 22, 23], "late_notch_depth": 0.12, "notch_modules": ["q_proj", "k_proj", "o_proj"], "notch_k": 4, "notch_width": 1.5, "notch_conserve_energy": true, "qk_gain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "qk_gain": 1.0, "mid_mlp_layers": [8, 9, 10, 11, 12, 13, 14], "T_mid": 1.0, "late_mlp_layers": [15, 16, 17, 18, 19, 20, 21, 22], "T_late": 1.12, "mlp_modules": ["gate_proj", "up_proj", "down_proj"], "anneal_cosine_taper": true, "gain_layers": [20, 21, 22, 23], "late_down_gain": 1.03, "late_post_ln_gain": 1.02, "final_norm_gain": 1.04}`
- **Hypothesis**: Helmholtz acoustic notch on L0..L4 (depth=0.18) and L18..L23 (depth=0.12) damps standing-wave echo loops, Gibbs annealing (T_late=1.12 on L15..L22 with cosine taper) flattens L17 kurtosis spikes and lifts L22 logit-lens entropy, and Boltzmann output gains (down=1.03, post_ln=1.02, final_norm=1.04) counter L24 norm drop.
- **Gate / Metrics**: PPL=`21.7960`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `2/24 (0.0833)` [instruction=0/6, logic=1/6, math=1/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`71.746s`, peak_rss=`1766.02 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp34_thermo_mid_sharp_late_anneal` — REJECTED
- **Timestamp**: `2026-12-13T19:46:41Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `thermo_gibbs_anneal` | **Params**: `{"early_notch_layers": [0, 1, 2, 3, 4], "early_notch_depth": 0.15, "late_notch_layers": [18, 19, 20, 21, 22, 23], "late_notch_depth": 0.08, "notch_modules": ["q_proj", "k_proj", "o_proj"], "notch_k": 3, "notch_width": 1.5, "notch_conserve_energy": true, "qk_gain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "qk_gain": 1.08, "mid_mlp_layers": [8, 9, 10, 11, 12, 13, 14], "T_mid": 0.93, "late_mlp_layers": [15, 16, 17, 18, 19, 20, 21, 22], "T_late": 1.1, "mlp_modules": ["gate_proj", "up_proj", "down_proj"], "anneal_cosine_taper": true, "gain_layers": [20, 21, 22, 23], "late_down_gain": 1.03, "late_post_ln_gain": 1.0, "final_norm_gain": 1.02}`
- **Hypothesis**: Combine mid-layer Gibbs routing sharpening (T_mid=0.93 on L8..L14) and moderate QK gain (1.08 on L12..L21) with late-layer Gibbs entropy lifting (T_late=1.10 on L15..L22) and gentle Helmholtz notch to gain exp01-style reasoning precision without late-layer format collapse.
- **Gate / Metrics**: PPL=`21.2282`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=1/6, math=2/6, state=0/6]
- **Val**: `1/16 (0.0625)` [instruction=0/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`87.153s`, peak_rss=`1992.72 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp35_control_kalman_rg_base` — REJECTED
- **Timestamp**: `2026-12-13T19:48:50Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `control_kalman_damping` | **Params**: `{"obs_layers": [0, 1, 2, 3, 4], "obs_top1_damp": 0.88, "obs_qk_gain": 1.04, "innov_layer_start": 8, "innov_layer_end": 17, "innov_modules": ["v_proj", "o_proj"], "innov_suppress_k": 1, "innov_dom_damp": 0.65, "innov_boost": 1.2, "innov_gamma": 1.02, "preserve_frobenius": true, "innov_total_gain": 1.01, "rg_layer_start": 1, "rg_layer_end": 22, "rg_modules": ["o_proj", "down_proj", "input_layernorm", "post_attention_layernorm"], "rg_eps": 0.05, "max_rel_norm": 0.22}`
- **Hypothesis**: Early Kalman observation-noise damping (L0..L4 top-1=0.88, qk_gain=1.04) plus mid-layer v/o innovation transport (dom_damp=0.65, boost=1.20) reduces entity-slot aliasing for state tracking, while RG 3-layer binomial smoothing (rg_eps=0.05) dampens inter-layer impedance shocks to preserve low PPL.
- **Gate / Metrics**: PPL=`23.6041`, Stage1=`1/8`, Aborted=`False`
- **Dev**: `2/24 (0.0833)` [instruction=0/6, logic=1/6, math=0/6, state=1/6]
- **Val**: `1/16 (0.0625)` [instruction=1/4, logic=0/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`122.791s`, peak_rss=`1827.88 MiB`
- **Decision**: `REJECTED` (`ppl_exceeded_limit (23.6041 > 22.3532)`)

### `exp36_control_kalman_on_best` — REJECTED
- **Timestamp**: `2026-12-13T19:49:52Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `control_kalman_damping` | **Params**: `{"obs_layers": [0, 1, 2, 3, 4], "obs_top1_damp": 0.92, "obs_qk_gain": 1.0, "innov_layer_start": 9, "innov_layer_end": 17, "innov_modules": ["v_proj", "o_proj"], "innov_suppress_k": 1, "innov_dom_damp": 0.78, "innov_boost": 1.12, "innov_gamma": 1.0, "preserve_frobenius": true, "innov_total_gain": 1.0, "rg_layer_start": 2, "rg_layer_end": 21, "rg_modules": ["o_proj", "down_proj", "input_layernorm", "post_attention_layernorm"], "rg_eps": 0.03, "max_rel_norm": 0.2}`
- **Hypothesis**: Stack gentle RG impedance smoothing (rg_eps=0.03) and conservative v/o Kalman innovation transport (dom_damp=0.78, boost=1.12) onto best_ckpt (exp01) to stabilize multi-step state tracking and math without eroding exp01 spectral MLP gains.
- **Gate / Metrics**: PPL=`20.6792`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `1/16 (0.0625)` [instruction=1/4, logic=0/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`57.189s`, peak_rss=`1779.16 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp37_wavelet_wht2d_eq_base` — REJECTED
- **Timestamp**: `2026-12-13T19:50:46Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 4, "wht_layer_end": 22, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "2d", "block_size": 64, "dc_bands": 4, "dc_scale": 0.96, "detail_gain": 1.08, "conserve_norm": true, "eq_layer_start": 14, "eq_layer_end": 22, "eq_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.75, "spike_thresh": 1.2, "max_rel_norm": 0.2}`
- **Hypothesis**: 2D sequency-ordered Walsh-Hadamard equalization (block_size=64, dc_scale=0.96, detail_gain=1.08, conserve_norm=True) across L4..L22 damps low-frequency markdown/echo habits while sharpening fine feature discrimination, and late-MLP anti-spike channel equalization (L14..L22, norm_power=0.75, spike_thresh=1.20) suppresses L17 kurtosis outliers to improve math/state reasoning at low PPL.
- **Gate / Metrics**: PPL=`21.0670`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=3/6, math=0/6, state=0/6]
- **Val**: `1/16 (0.0625)` [instruction=1/4, logic=0/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`48.582s`, peak_rss=`2057.5 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp38_wavelet_wht1d_on_best` — REJECTED
- **Timestamp**: `2026-12-13T19:51:40Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 6, "wht_layer_end": 21, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 0.97, "detail_gain": 1.06, "conserve_norm": true, "eq_layer_start": 14, "eq_layer_end": 22, "eq_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.82, "spike_thresh": 1.25, "max_rel_norm": 0.18}`
- **Hypothesis**: Stack 1D feature-axis Walsh-Hadamard subband equalization (block_size=128, dc_scale=0.97, detail_gain=1.06) and gentle anti-spike homeostasis (norm_power=0.82, spike_thresh=1.25) onto best_ckpt (exp01) to break greedy format/echo loops and suppress L17 outlier channels while preserving exp01 spectral math/val gains.
- **Gate / Metrics**: PPL=`21.1203`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=0/6, logic=3/6, math=2/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`48.495s`, peak_rss=`2026.32 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp39_wht1d_mlp_only_best` — REJECTED
- **Timestamp**: `2026-12-13T19:53:27Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 6, "wht_layer_end": 21, "wht_modules": ["down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 0.97, "detail_gain": 1.06, "conserve_norm": true, "eq_layer_start": 14, "eq_layer_end": 22, "eq_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.82, "spike_thresh": 1.25, "max_rel_norm": 0.18}`
- **Hypothesis**: Apply exp38's 1D WHT + anti-spike homeostasis to MLPs only (leaving o_proj untouched) on best_ckpt to hold Dev=6/24 while preserving Val logic.
- **Gate / Metrics**: PPL=`21.1517`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=3/6, math=0/6, state=0/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=0/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`45.565s`, peak_rss=`1972.5 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.1250 vs best=0.2083, val=0.1875 vs best=0.1875)`)

### `exp40_wht1d_gentle_best` — REJECTED
- **Timestamp**: `2026-12-13T19:54:22Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 10, "wht_layer_end": 21, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 0.985, "detail_gain": 1.035, "conserve_norm": true, "eq_layer_start": 14, "eq_layer_end": 22, "eq_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.9, "spike_thresh": 1.25, "max_rel_norm": 0.15}`
- **Hypothesis**: Half-strength 1D WHT on L10..21 + gentle anti-spike homeostasis (norm_power=0.90) on best_ckpt keeps PPL near 20.8 while holding Dev>=6/24 and Val>=3/16.
- **Gate / Metrics**: PPL=`20.8645`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`50.657s`, peak_rss=`1889.99 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2083 vs best=0.2083, val=0.1875 vs best=0.1875)`)

### `exp41_antispike_only_best` — REJECTED
- **Timestamp**: `2026-12-13T19:55:15Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 6, "wht_layer_end": 21, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 1.0, "detail_gain": 1.0, "conserve_norm": true, "eq_layer_start": 14, "eq_layer_end": 22, "eq_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.18}`
- **Hypothesis**: Ablation of exp38 isolating coding-theory anti-spike channel equalization only (L14..22 MLPs, norm_power=0.80, no WHT) on best_ckpt.
- **Gate / Metrics**: PPL=`20.9762`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=0/6, logic=3/6, math=2/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`48.656s`, peak_rss=`1778.57 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp42_wht1d_only_best` — REJECTED
- **Timestamp**: `2026-12-13T19:56:07Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 6, "wht_layer_end": 21, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 0.97, "detail_gain": 1.06, "conserve_norm": true, "eq_layer_start": 14, "eq_layer_end": 22, "eq_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 1.0, "spike_thresh": 1.25, "max_rel_norm": 0.18}`
- **Hypothesis**: Ablation of exp38 isolating 1D Walsh-Hadamard subband equalization only (no anti-spike compression) on best_ckpt.
- **Gate / Metrics**: PPL=`20.8198`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`46.587s`, peak_rss=`1997.37 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.1667 vs best=0.2083, val=0.1875 vs best=0.1875)`)

### `exp43_antispike_sweet_best` — REJECTED
- **Timestamp**: `2026-12-13T19:57:46Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 6, "wht_layer_end": 21, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 1.0, "detail_gain": 1.0, "conserve_norm": true, "eq_layer_start": 15, "eq_layer_end": 21, "eq_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.86, "spike_thresh": 1.22, "max_rel_norm": 0.18}`
- **Hypothesis**: Sweet-spot anti-spike homeostasis (L15..21, norm_power=0.86, spike_thresh=1.22) between exp40 (val=3/16) and exp41 (dev=6/24) to retain Val=3/16 while achieving Dev=6/24.
- **Gate / Metrics**: PPL=`20.9198`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=0/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`45.819s`, peak_rss=`1781.0 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp44_antispike_down_only_best` — REJECTED
- **Timestamp**: `2026-12-13T19:58:33Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 6, "wht_layer_end": 21, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 1.0, "detail_gain": 1.0, "conserve_norm": true, "eq_layer_start": 14, "eq_layer_end": 22, "eq_modules": ["down_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.18}`
- **Hypothesis**: Apply coding-theory anti-spike equalization exclusively to down_proj (L14..22) on best_ckpt so gate/up SwiGLU routing preserves Val logic while taming L17 output kurtosis spikes.
- **Gate / Metrics**: PPL=`20.6372`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`42.853s`, peak_rss=`1779.62 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.1667 vs best=0.2083, val=0.1875 vs best=0.1875)`)

### `exp45_antispike_l16_20_best` — REJECTED
- **Timestamp**: `2026-12-13T19:59:23Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 6, "wht_layer_end": 21, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 1.0, "detail_gain": 1.0, "conserve_norm": true, "eq_layer_start": 16, "eq_layer_end": 20, "eq_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.18}`
- **Hypothesis**: Localize anti-spike homeostasis tightly to L16..20 around the L17 kurtosis spike (+47.77) on best_ckpt to get Dev=6/24 without eroding Val logic.
- **Gate / Metrics**: PPL=`20.5919`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`44.393s`, peak_rss=`1779.16 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2083 vs best=0.2083, val=0.1875 vs best=0.1875)`)

### `exp46_antispike_down_gate_best` — REJECTED
- **Timestamp**: `2026-12-14T02:56:50Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 6, "wht_layer_end": 21, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 1.0, "detail_gain": 1.0, "conserve_norm": true, "eq_layer_start": 14, "eq_layer_end": 22, "eq_modules": ["down_proj", "gate_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.18}`
- **Hypothesis**: Apply L14..22 anti-spike equalization to down_proj and gate_proj only (leaving up_proj intact) on best_ckpt to capture Dev=6/24 while preserving Val=3/16.
- **Gate / Metrics**: PPL=`20.8794`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`48.383s`, peak_rss=`1779.9 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp47_antispike_l15_21_thresh115_best` — REJECTED
- **Timestamp**: `2026-12-14T02:57:44Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `wavelet_error_correction` | **Params**: `{"wht_layer_start": 6, "wht_layer_end": 21, "wht_modules": ["o_proj", "down_proj", "gate_proj", "up_proj"], "wht_mode": "1d", "block_size": 128, "dc_bands": 4, "dc_scale": 1.0, "detail_gain": 1.0, "conserve_norm": true, "eq_layer_start": 15, "eq_layer_end": 21, "eq_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.85, "spike_thresh": 1.15, "max_rel_norm": 0.18}`
- **Hypothesis**: Lower spike_thresh=1.15 with gentle norm_power=0.85 across L15..21 on best_ckpt to tame moderate kurtosis outliers without harming Val logic.
- **Gate / Metrics**: PPL=`20.8664`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=0/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`48.037s`, peak_rss=`1779.05 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp48_kuramoto_gqa_best` — REJECTED
- **Timestamp**: `2026-12-14T03:00:22Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `kuramoto_head_sync` | **Params**: `{"sync_layer_start": 8, "sync_layer_end": 21, "sync_modules": ["q_proj", "o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_sync": true, "coupling_k": 0.14, "tau": 0.25, "antispike_layers": [], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 1.0, "spike_thresh": 1.2, "max_rel_norm": 0.2}`
- **Hypothesis**: Pure intra-GQA Kuramoto phase synchronization (group_sync=True, K=0.14, tau=0.25, L8..21) couples the 7 query/output heads sharing each KV group without altering per-head Frobenius norms, reducing head-routing phase jitter on best_ckpt (exp01) to stabilize multi-step math/state tracking and lift Dev/Val.
- **Gate / Metrics**: PPL=`22.5509`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=2/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=1/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`38.693s`, peak_rss=`1778.88 MiB`
- **Decision**: `REJECTED` (`ppl_exceeded_limit (22.5509 > 22.3532)`)

### `exp49_kuramoto_antispike_best` — REJECTED
- **Timestamp**: `2026-12-14T03:01:09Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `kuramoto_head_sync` | **Params**: `{"sync_layer_start": 8, "sync_layer_end": 21, "sync_modules": ["q_proj", "o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_sync": true, "coupling_k": 0.12, "tau": 0.25, "antispike_layers": [16, 17, 18, 19, 20], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.2}`
- **Hypothesis**: Combine gentle intra-GQA Kuramoto head synchronization (K=0.12, L8..21) with exp45's localized L16..20 anti-spike homeostasis (norm_power=0.80, spike_thresh=1.20) on best_ckpt to simultaneously align attention-head routing and suppress L17 kurtosis spikes, targeting Dev >= 6/24 while preserving Val >= 3/16.
- **Gate / Metrics**: PPL=`22.1346`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=4/6, math=1/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=1/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`40.687s`, peak_rss=`1781.03 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp50_kuramoto_global_base` — REJECTED
- **Timestamp**: `2026-12-14T03:02:01Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `kuramoto_head_sync` | **Params**: `{"sync_layer_start": 8, "sync_layer_end": 21, "sync_modules": ["q_proj", "o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_sync": false, "coupling_k": 0.15, "tau": 0.3, "antispike_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.2}`
- **Hypothesis**: Global 14-head Kuramoto phase synchronization (group_sync=False, K=0.15, tau=0.30, L8..21) paired with L14..22 anti-spike channel equalization (norm_power=0.80, spike_thresh=1.20) on base coordinates cross-group attention heads while suppressing exp41-style MLP spike outliers.
- **Gate / Metrics**: PPL=`21.9194`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `8/24 (0.3333)` [instruction=1/6, logic=4/6, math=2/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=1/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`45.134s`, peak_rss=`1779.91 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.1875)`)

### `exp51_procrustes_waveguide_best` — REJECTED
- **Timestamp**: `2026-12-14T03:03:00Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `procrustes_polar_impedance` | **Params**: `{"procrustes_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "procrustes_modules": ["o_proj", "down_proj"], "align_alpha": 0.12, "proper_rotation": true, "strain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "strain_modules": ["gate_proj", "up_proj", "down_proj"], "hencky_mu": 1.0, "strain_eps": 1e-06, "antispike_layers": [], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 1.0, "spike_thresh": 1.2, "max_rel_norm": 0.2}`
- **Hypothesis**: Pure Orthogonal Procrustes waveguide alignment (align_alpha=0.12 on L8..21 o_proj/down_proj, proper_rotation=True, hencky_mu=1.0) aligns adjacent-layer residual bases on best_ckpt with exact singular-value and Frobenius conservation (zero spectral blurring) to stabilize multi-step state/math reasoning.
- **Gate / Metrics**: PPL=`22.0267`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=0/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`50.773s`, peak_rss=`1780.11 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.1667 vs best=0.2083, val=0.1875 vs best=0.1875)`)

### `exp52_procrustes_hencky_base` — REJECTED
- **Timestamp**: `2026-12-14T03:04:34Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `procrustes_polar_impedance` | **Params**: `{"procrustes_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "procrustes_modules": ["o_proj", "down_proj"], "align_alpha": 0.15, "proper_rotation": true, "strain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "strain_modules": ["gate_proj", "up_proj", "down_proj"], "hencky_mu": 0.9, "strain_eps": 1e-06, "antispike_layers": [], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 1.0, "spike_thresh": 1.2, "max_rel_norm": 0.2}`
- **Hypothesis**: Combine Orthogonal Procrustes frame alignment (align_alpha=0.15, L8..21 o_proj/down_proj) with Hencky log-strain singular equalization (hencky_mu=0.90, L12..21 MLPs) on base to compress extreme condition-number anisotropy smoothly around median stretch while harmonizing inter-layer waveguide frames.
- **Gate / Metrics**: PPL=`22.4072`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=1/6, logic=2/6, math=0/6, state=0/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`87.276s`, peak_rss=`1863.28 MiB`
- **Decision**: `REJECTED` (`ppl_exceeded_limit (22.4072 > 22.3532)`)

### `exp53_procrustes_antispike_best` — REJECTED
- **Timestamp**: `2026-12-14T03:05:32Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `procrustes_polar_impedance` | **Params**: `{"procrustes_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "procrustes_modules": ["o_proj", "down_proj"], "align_alpha": 0.1, "proper_rotation": true, "strain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "strain_modules": ["gate_proj", "up_proj", "down_proj"], "hencky_mu": 1.0, "strain_eps": 1e-06, "antispike_layers": [16, 17, 18, 19, 20], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.18}`
- **Hypothesis**: Pair Orthogonal Procrustes waveguide alignment (align_alpha=0.10, L8..21 o_proj/down_proj) with exp45's localized L16..20 anti-spike homeostasis (norm_power=0.80, spike_thresh=1.20) on best_ckpt to tame L17 kurtosis outliers while aligning residual frames without sacrificing Val=3/16.
- **Gate / Metrics**: PPL=`21.7386`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=1/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=0/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`51.28s`, peak_rss=`1780.07 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.1667 vs best=0.2083, val=0.1875 vs best=0.1875)`)

### `exp54_kuramoto_gentle_global_base` — REJECTED
- **Timestamp**: `2026-12-14T03:07:43Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `kuramoto_head_sync` | **Params**: `{"sync_layer_start": 10, "sync_layer_end": 21, "sync_modules": ["q_proj", "o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_sync": false, "coupling_k": 0.075, "tau": 0.3, "antispike_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.2}`
- **Hypothesis**: Halve exp50 global Kuramoto coupling (K=0.075, L10..21) + L14..22 anti-spike on base to lower PPL below 21.3 and lift Val >= 3/16 while preserving Dev >= 6/24.
- **Gate / Metrics**: PPL=`21.2687`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=0/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `1/16 (0.0625)` [instruction=1/4, logic=0/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`48.109s`, peak_rss=`1780.14 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp55_kuramoto_o_only_global_base` — PROMOTED
- **Timestamp**: `2026-12-14T03:08:39Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `kuramoto_head_sync` | **Params**: `{"sync_layer_start": 8, "sync_layer_end": 21, "sync_modules": ["o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_sync": false, "coupling_k": 0.1, "tau": 0.3, "antispike_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.8, "spike_thresh": 1.2, "max_rel_norm": 0.2}`
- **Hypothesis**: Restrict global Kuramoto sync (K=0.10) to o_proj only so RoPE q_proj attention patterns remain unperturbed, keeping Val >= 3/16 while preserving exp50's Dev reasoning gain.
- **Gate / Metrics**: PPL=`21.3958`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=0/6, logic=4/6, math=2/6, state=0/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`49.471s`, peak_rss=`1779.67 MiB`
- **Decision**: `PROMOTED` (`improved_dev (0.2500 > 0.2083, val=0.2500)`)

### `exp56_exp55_plus_gentle_spec` — REJECTED
- **Timestamp**: `2026-12-14T03:24:24Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `spectral_qk_surgery` | **Params**: `{"mid_qk_gain": 1.05, "late_qk_gain": 1.06, "l0_top1_damp": 0.9, "mlp_gamma": 1.03, "late_down_gain": 1.02}`
- **Hypothesis**: Stack gentle exp01 spectral QK/MLP surgery (~50% strength) onto exp55 best_ckpt to unlock state tracking while preserving Kuramoto+anti-spike Math/Logic/Val gains.
- **Gate / Metrics**: PPL=`21.3105`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=0/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `1/16 (0.0625)` [instruction=1/4, logic=0/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`58.056s`, peak_rss=`1779.89 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.0625 < 0.1250)`)

### `exp57_exp55_plus_retinal_gentle` — PROMOTED
- **Timestamp**: `2026-12-14T03:25:24Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `lateral_inhibition_surgery` | **Params**: `{"layer_start": 10, "layer_end": 22, "beta_o": 0.025, "beta_up": 0.025, "beta_v": 0.02, "gamma_gate": 1.03, "gamma_down": 1.0}`
- **Hypothesis**: Stack gentle retinal ZCA lateral inhibition onto exp55 best_ckpt to break reflexive markdown/short-circuit habits and unlock Dev instruction without eroding Val=4/16.
- **Gate / Metrics**: PPL=`21.8430`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`52.708s`, peak_rss=`1780.16 MiB`
- **Decision**: `PROMOTED` (`improved_dev (0.2917 > 0.2500, val=0.2500)`)

### `exp58_wm_retinal_on_base` — REJECTED
- **Timestamp**: `2026-12-14T03:27:32Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `working_memory_persistence` | **Params**: `{"wm_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19], "wm_modules": ["v_proj", "o_proj"], "wm_suppress_k": 1, "wm_top1_damp": 0.82, "wm_orth_gain": 1.08, "wm_conserve_frob": true, "wm_total_gain": 1.01, "final_norm_scale": 0.96, "late_layers": [18, 19, 20, 21, 22], "late_down_gain": 1.03, "post_ln_scale": 1.01, "retinal_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "retinal_beta": 0.025, "retinal_eps": 0.0001, "max_rel_norm": 0.2}`
- **Hypothesis**: Isolate working_memory_persistence (top-1 shortcut damping + orthogonal v/o boost + 0.96 final_norm temperature margin + late_down_gain=1.03 + retinal ZCA) on base to lengthen derivations past 19 tokens.
- **Gate / Metrics**: PPL=`20.0298`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=1/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`57.94s`, peak_rss=`1759.68 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp59_wm_gentle_on_exp57` — REJECTED
- **Timestamp**: `2026-12-14T03:28:23Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `working_memory_persistence` | **Params**: `{"wm_layers": [12, 13, 14, 15, 16, 17, 18], "wm_modules": ["v_proj", "o_proj"], "wm_suppress_k": 1, "wm_top1_damp": 0.9, "wm_orth_gain": 1.04, "wm_conserve_frob": true, "wm_total_gain": 1.0, "final_norm_scale": 0.97, "late_layers": [18, 19, 20, 21, 22], "late_down_gain": 1.02, "post_ln_scale": 1.0, "retinal_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "retinal_beta": 0.0, "retinal_eps": 0.0001, "max_rel_norm": 0.15}`
- **Hypothesis**: Gentle working-memory persistence (v/o top1_damp=0.90, final_norm_scale=0.97, late_down_gain=1.02, zero extra ZCA) stacked onto exp57 best_ckpt stays under PPL 22.35 while unlocking remaining short-circuited math/state items.
- **Gate / Metrics**: PPL=`21.1399`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `8/24 (0.3333)` [instruction=1/6, logic=4/6, math=2/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`44.539s`, peak_rss=`1779.46 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.2500)`)

### `exp60_exp57_plus_procrustes_gentle` — REJECTED
- **Timestamp**: `2026-12-14T03:29:18Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `procrustes_polar_impedance` | **Params**: `{"procrustes_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "procrustes_modules": ["o_proj", "down_proj"], "align_alpha": 0.06, "proper_rotation": true, "strain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "strain_modules": ["gate_proj", "up_proj", "down_proj"], "hencky_mu": 1.0, "strain_eps": 1e-06, "antispike_layers": [], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 1.0, "spike_thresh": 1.2, "max_rel_norm": 0.15}`
- **Hypothesis**: Gentle Orthogonal Procrustes waveguide alignment (align_alpha=0.06, zero spectral blurring) on exp57 best_ckpt harmonizes Kuramoto+ZCA residual frames across layers.
- **Gate / Metrics**: PPL=`21.8719`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=1/6, logic=3/6, math=0/6, state=0/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`48.795s`, peak_rss=`1779.74 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.1667 vs best=0.2917, val=0.3125 vs best=0.2500)`)

### `exp61_wm_half_on_exp57` — REJECTED
- **Timestamp**: `2026-12-14T03:31:06Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `working_memory_persistence` | **Params**: `{"wm_layers": [12, 13, 14, 15, 16, 17, 18], "wm_modules": ["v_proj", "o_proj"], "wm_suppress_k": 1, "wm_top1_damp": 0.95, "wm_orth_gain": 1.02, "wm_conserve_frob": true, "wm_total_gain": 1.0, "final_norm_scale": 0.985, "late_layers": [18, 19, 20, 21, 22], "late_down_gain": 1.01, "post_ln_scale": 1.0, "retinal_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "retinal_beta": 0.0, "retinal_eps": 0.0001, "max_rel_norm": 0.15}`
- **Hypothesis**: Half-strength working-memory persistence (wm_top1_damp=0.95, wm_orth_gain=1.02, final_norm_scale=0.985, late_down_gain=1.01) on exp57 captures exp59's Dev=8/24 and lower PPL while retaining exp57's Val=4/16.
- **Gate / Metrics**: PPL=`21.4937`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`44.333s`, peak_rss=`1780.51 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.2500)`)

### `exp62_procrustes_half_on_exp57` — PROMOTED
- **Timestamp**: `2026-12-14T03:32:03Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `procrustes_polar_impedance` | **Params**: `{"procrustes_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "procrustes_modules": ["o_proj", "down_proj"], "align_alpha": 0.035, "proper_rotation": true, "strain_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "strain_modules": ["gate_proj", "up_proj", "down_proj"], "hencky_mu": 1.0, "strain_eps": 1e-06, "antispike_layers": [], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 1.0, "spike_thresh": 1.2, "max_rel_norm": 0.15}`
- **Hypothesis**: Half-step Orthogonal Procrustes waveguide alignment (align_alpha=0.035) on exp57 retains exp60's Val=5/16 breakthrough without eroding exp57's Dev=7/24.
- **Gate / Metrics**: PPL=`21.9081`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`51.266s`, peak_rss=`1778.77 MiB`
- **Decision**: `PROMOTED` (`tied_dev_improved_val (dev=0.2917, val=0.3125 > 0.2500)`)

### `exp63_exp62_plus_wm_gentle` — REJECTED
- **Timestamp**: `2026-12-14T03:51:00Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `working_memory_persistence` | **Params**: `{"wm_layers": [12, 13, 14, 15, 16, 17, 18], "wm_modules": ["v_proj", "o_proj"], "wm_suppress_k": 1, "wm_top1_damp": 0.92, "wm_orth_gain": 1.03, "wm_conserve_frob": true, "wm_total_gain": 1.0, "final_norm_scale": 0.975, "late_layers": [18, 19, 20, 21, 22], "late_down_gain": 1.015, "post_ln_scale": 1.0, "retinal_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "retinal_beta": 0.0, "retinal_eps": 0.0001, "max_rel_norm": 0.15}`
- **Hypothesis**: Apply gentle working-memory persistence (wm_top1_damp=0.92, final_norm_scale=0.975, late_down_gain=1.015) onto exp62 best_ckpt to drop PPL toward ~21.3 while uniting Dev=8/24 with Val>=5/16.
- **Gate / Metrics**: PPL=`21.3170`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=4/6, math=0/6, state=1/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`40.46s`, peak_rss=`1780.05 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.2500 < 0.3125)`)

### `exp64_exp62_plus_wm_norm_only` — REJECTED
- **Timestamp**: `2026-12-14T03:51:46Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `working_memory_persistence` | **Params**: `{"wm_layers": [12, 13, 14, 15, 16, 17, 18], "wm_modules": ["v_proj", "o_proj"], "wm_suppress_k": 1, "wm_top1_damp": 1.0, "wm_orth_gain": 1.0, "wm_conserve_frob": true, "wm_total_gain": 1.0, "final_norm_scale": 0.965, "late_layers": [18, 19, 20, 21, 22], "late_down_gain": 1.015, "post_ln_scale": 1.0, "retinal_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "retinal_beta": 0.0, "retinal_eps": 0.0001, "max_rel_norm": 0.15}`
- **Hypothesis**: Ablation isolating output-gate refractory temperature margin (final_norm_scale=0.965) + late_down_gain=1.015 on exp62 without altering v_proj/o_proj subspaces.
- **Gate / Metrics**: PPL=`21.1386`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`39.862s`, peak_rss=`1780.44 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2500 vs best=0.2917, val=0.3125 vs best=0.3125)`)

### `exp65_exp62_plus_wm_exp59` — REJECTED
- **Timestamp**: `2026-12-14T03:52:29Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `working_memory_persistence` | **Params**: `{"wm_layers": [12, 13, 14, 15, 16, 17, 18], "wm_modules": ["v_proj", "o_proj"], "wm_suppress_k": 1, "wm_top1_damp": 0.9, "wm_orth_gain": 1.04, "wm_conserve_frob": true, "wm_total_gain": 1.0, "final_norm_scale": 0.97, "late_layers": [18, 19, 20, 21, 22], "late_down_gain": 1.02, "post_ln_scale": 1.0, "retinal_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "retinal_beta": 0.0, "retinal_eps": 0.0001, "max_rel_norm": 0.15}`
- **Hypothesis**: Apply exact exp59 working-memory persistence params directly onto exp62 best_ckpt to test if exp59's Dev=8/24 and -0.70 PPL gain stack cleanly after Procrustes waveguide alignment.
- **Gate / Metrics**: PPL=`21.1982`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=4/6, math=0/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`36.687s`, peak_rss=`1779.92 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2500 vs best=0.2917, val=0.3125 vs best=0.3125)`)

### `exp66_sinkhorn_ot_base` — REJECTED
- **Timestamp**: `2026-12-14T03:55:00Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `sinkhorn_ot_balance` | **Params**: `{"sinkhorn_layer_start": 12, "sinkhorn_layer_end": 21, "sinkhorn_modules": ["gate_proj", "up_proj", "down_proj", "o_proj"], "energy_power": 2.0, "eps": 1e-06, "n_iters": 8, "ot_alpha": 0.18, "max_rel_norm": 0.2}`
- **Hypothesis**: Fractional log-domain Sinkhorn-Knopp doubly-stochastic scaling (ot_alpha=0.18, L12..21) on base jointly equalizes row/col channel energies to prevent dominant channels from masking state-binding swaps.
- **Gate / Metrics**: PPL=`22.7368`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=3/6, math=2/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`74.07s`, peak_rss=`1779.39 MiB`
- **Decision**: `REJECTED` (`ppl_exceeded_limit (22.7368 > 22.3532)`)

### `exp67_hodge_skew_lap_base` — REJECTED
- **Timestamp**: `2026-12-14T03:55:54Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `hodge_laplacian_head_flow` | **Params**: `{"hodge_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "hodge_modules": ["o_proj"], "sym_scale": 0.95, "skew_scale": 1.06, "hodge_conserve_frob": true, "lap_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "lap_modules": ["o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_graph": false, "graph_mode": "exp", "tau": 0.3, "heat_t": 0.08, "lap_conserve_head_frob": true, "max_rel_norm": 0.2}`
- **Hypothesis**: Helmholtz-Hodge skew amplification (skew_scale=1.06, sym_scale=0.95) + 14-head Graph-Laplacian heat diffusion (heat_t=0.08) on base o_proj enhances rotational state tracking and harmonic head consensus while protecting RoPE q_proj.
- **Gate / Metrics**: PPL=`20.6819`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=4/6, math=1/6, state=0/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`47.312s`, peak_rss=`1779.35 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.3125)`)

### `exp68_sinkhorn_ot_on_best` — REJECTED
- **Timestamp**: `2026-12-14T03:56:43Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `sinkhorn_ot_balance` | **Params**: `{"sinkhorn_layer_start": 14, "sinkhorn_layer_end": 21, "sinkhorn_modules": ["gate_proj", "up_proj", "down_proj"], "energy_power": 2.0, "eps": 1e-06, "n_iters": 8, "ot_alpha": 0.08, "max_rel_norm": 0.15}`
- **Hypothesis**: Gentle Sinkhorn-Knopp MLP balancing (ot_alpha=0.08, L14..21 MLPs only) on exp62 best_ckpt equalizes row+col neuron routing without perturbing o_proj to unlock Dev state/math while holding Val>=5/16.
- **Gate / Metrics**: PPL=`21.6396`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=4/6, math=0/6, state=1/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`43.5s`, peak_rss=`1779.23 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.2500 < 0.3125)`)

### `exp69_hodge_skew_only_on_best` — PROMOTED
- **Timestamp**: `2026-12-14T03:57:32Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `hodge_laplacian_head_flow` | **Params**: `{"hodge_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "hodge_modules": ["o_proj"], "sym_scale": 0.96, "skew_scale": 1.05, "hodge_conserve_frob": true, "lap_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "lap_modules": ["o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_graph": false, "graph_mode": "exp", "tau": 0.3, "heat_t": 0.0, "lap_conserve_head_frob": true, "max_rel_norm": 0.15}`
- **Hypothesis**: Pure Helmholtz-Hodge rotational skew boost (skew_scale=1.05, sym_scale=0.96, heat_t=0.0) on exp62 o_proj strengthens cyclic/swap state transitions while holding Val=5/16.
- **Gate / Metrics**: PPL=`21.9411`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `8/24 (0.3333)` [instruction=1/6, logic=4/6, math=2/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`43.959s`, peak_rss=`1779.68 MiB`
- **Decision**: `PROMOTED` (`improved_dev (0.3333 > 0.2917, val=0.3125)`)

### `exp70_exp69_wm_norm_gentle` — REJECTED
- **Timestamp**: `2026-12-14T07:38:06Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `working_memory_persistence` | **Params**: `{"wm_top1_damp": 1.0, "wm_orth_gain": 1.0, "wm_total_gain": 1.0, "final_norm_scale": 0.975, "late_down_gain": 1.015, "post_ln_scale": 1.0, "retinal_beta": 0.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Gentle final_norm_scale=0.975 + late_down_gain=1.015 on exp69 recovers PPL headroom without hurting dev/val.
- **Gate / Metrics**: PPL=`21.4399`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`830.072s`, peak_rss=`1706.45 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.2500 < 0.3125)`)

### `exp71_exp69_laplacian_relu_heat` — ERROR
- **Timestamp**: `2026-12-14T08:47:24Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `hodge_laplacian_head_flow` | **Params**: `{"hodge_layers": [], "sym_scale": 1.0, "skew_scale": 1.0, "lap_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "lap_modules": ["o_proj"], "num_heads": 14, "num_kv_heads": 2, "group_graph": false, "graph_mode": "relu", "heat_t": 0.05, "lap_conserve_head_frob": true, "max_rel_norm": 0.15}`
- **Hypothesis**: Graph-Laplacian ReLU heat diffusion (heat_t=0.05) on exp69 o_proj heads smooths inter-head routing without disturbing skew curl.
- **Error**: `evaluator_failed (exit=3221225477, report_exists=True)`
- **Decision**: `ERROR` (`evaluator_failed (exit=3221225477, report_exists=True)`)

### `exp72_cayley_swiglu_base` — REJECTED
- **Timestamp**: `2026-12-14T08:59:08Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `cayley_swiglu_coupling` | **Params**: `{"cayley_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "cayley_t": 0.08, "swiglu_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "gu_align_alpha": 0.04, "gu_compete_beta": 0.12, "final_norm_scale": 0.97, "late_layers": [18, 19, 20, 21, 22], "late_down_gain": 1.015, "max_rel_norm": 0.2}`
- **Hypothesis**: Cayley skew-symmetric SO(d) o_proj head rotation + SwiGLU gate/up competition + refractory final_norm_scale=0.97 on base improves multi-category reasoning and PPL headroom.
- **Gate / Metrics**: PPL=`20.0087`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=0/6, logic=3/6, math=0/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`683.315s`, peak_rss=`1706.68 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.2500)`)

### `exp73_cayley_swiglu_on_best` — PROMOTED
- **Timestamp**: `2026-12-14T09:10:57Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `cayley_swiglu_coupling` | **Params**: `{"cayley_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "cayley_t": 0.035, "swiglu_layers": [14, 15, 16, 17, 18, 19, 20, 21], "gu_align_alpha": 0.02, "gu_compete_beta": 0.06, "final_norm_scale": 0.975, "late_layers": [18, 19, 20, 21, 22], "late_down_gain": 1.015, "max_rel_norm": 0.15}`
- **Hypothesis**: Gentle Cayley SO(d) rotation + SwiGLU coupling + refractory final_norm_scale=0.975/late_down_gain=1.015 on exp69 recovers PPL headroom while improving dev/val.
- **Gate / Metrics**: PPL=`21.4642`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`687.895s`, peak_rss=`1706.97 MiB`
- **Decision**: `PROMOTED` (`tied_dev_improved_val (dev=0.2917, val=0.3125 > 0.2500)`)

### `exp74_rd_ln_symp_on_best` — REJECTED
- **Timestamp**: `2026-12-14T09:38:37Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `rate_distortion_layernorm_eq` | **Params**: `{"ln_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22], "ln_power": 0.88, "ln_thresh": 1.2, "symp_layers": [16, 17, 18, 19, 20, 21, 22], "symp_theta": 0.04, "num_heads": 14, "num_kv_heads": 2, "final_norm_scale": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Combined Rate-Distortion post_attention_layernorm equalization (ln_power=0.88) + GQA det=1 symplectic o_proj coupling (symp_theta=0.04) on exp73 suppresses L16-L17 kurtosis and fixes variable-swap errors using our 0.86 PPL headroom.
- **Gate / Metrics**: PPL=`21.4631`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`721.186s`, peak_rss=`1706.88 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2917 vs best=0.2917, val=0.3125 vs best=0.3125)`)

### `exp75_rd_ln_only_on_best` — REJECTED
- **Timestamp**: `2026-12-14T09:45:48Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `rate_distortion_layernorm_eq` | **Params**: `{"ln_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22], "ln_power": 0.84, "ln_thresh": 1.15, "symp_layers": [], "symp_theta": 0.0, "num_heads": 14, "num_kv_heads": 2, "final_norm_scale": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Isolate Rate-Distortion post_attention_layernorm equalization (ln_power=0.84, ln_thresh=1.15) without symplectic rotation on exp73 to test pure kurtosis suppression.
- **Gate / Metrics**: PPL=`21.5661`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=4/6, math=1/6, state=0/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`410.048s`, peak_rss=`1706.29 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2500 vs best=0.2917, val=0.3125 vs best=0.3125)`)

### `exp76_symp_only_on_best` — REJECTED
- **Timestamp**: `2026-12-14T09:55:14Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `rate_distortion_layernorm_eq` | **Params**: `{"ln_layers": [], "ln_power": 1.0, "ln_thresh": 1.2, "symp_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "symp_theta": 0.05, "num_heads": 14, "num_kv_heads": 2, "final_norm_scale": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Isolate pure GQA det=1 symplectic o_proj coupling (symp_theta=0.05) across L12..21 on exp73 to unlock multi-step math/state swaps at near-zero PPL cost.
- **Gate / Metrics**: PPL=`21.4301`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`549.869s`, peak_rss=`1706.75 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2917 vs best=0.2917, val=0.3125 vs best=0.3125)`)

### `exp77_tsallis_v_cayley_on_best` — REJECTED
- **Timestamp**: `2026-12-14T10:03:34Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `tsallis_v_cayley_norm` | **Params**: `{"in_ln_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "in_ln_power": 0.88, "in_ln_thresh": 1.2, "tsallis_layers": [15, 16, 17, 18, 19, 20, 21], "tsallis_alpha": 0.94, "v_cayley_layers": [14, 15, 16, 17, 18, 19, 20, 21], "v_cayley_t": 0.06, "num_kv_heads": 2, "max_rel_norm": 0.15}`
- **Hypothesis**: Combined input_layernorm rate-distortion eq (in_ln_power=0.88) + down_proj Tsallis spectral tempering (tsallis_alpha=0.94) + per-KV-head SO(head_dim) Cayley v_proj flow (v_cayley_t=0.06) resolves exp73 L16/L21 MLP kurtosis explosion, L17 logit-lens pinch, and L18-L21 residual dip.
- **Gate / Metrics**: PPL=`21.4571`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=1/6, logic=3/6, math=0/6, state=0/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`456.029s`, peak_rss=`1706.28 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.2500 < 0.3125)`)

### `exp78_ei_balance_only_on_best` — REJECTED
- **Timestamp**: `2026-12-14T10:18:44Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `ei_balance_synaptic_pruning` | **Params**: `{"ei_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "ei_inhib_boost": 0.25, "ei_excit_damp": 0.2, "prune_layers": [], "prune_tau": 0.0, "myelin_damp_gain": 1.0, "myelin_boost_gain": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Cortical E/I homeostasis (boosting inhibitory/rewriting cos(down_i, up_i) < 0 neurons and damping excitatory positive-feedback reflex loops cos > 0) cures sign-inversions (dev_state_4), copy-paste habits (dev_inst_3/5), and L16/L21 kurtosis spikes.
- **Gate / Metrics**: PPL=`22.2332`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=1/6, logic=2/6, math=1/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=0/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`558.056s`, peak_rss=`1706.32 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.3125)`)

### `exp79_synaptic_prune_myelin_on_best` — REJECTED
- **Timestamp**: `2026-12-14T10:29:59Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `ei_balance_synaptic_pruning` | **Params**: `{"ei_layers": [], "ei_inhib_boost": 0.0, "ei_excit_damp": 0.0, "prune_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "prune_modules": ["gate_proj", "up_proj", "down_proj", "o_proj"], "prune_tau": 0.25, "myelin_damp_layers": [15, 16, 17], "myelin_damp_gain": 0.98, "myelin_boost_layers": [18, 19, 20, 21, 22], "myelin_boost_gain": 1.02, "max_rel_norm": 0.15}`
- **Hypothesis**: Postnatal smooth Garrote synaptic pruning denoises dense superposition cross-talk while myelination depth gain damps premature L15-17 shortcutting and reinforces L18-22 deliberation.
- **Gate / Metrics**: PPL=`21.2245`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=0/6, logic=2/6, math=0/6, state=2/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`656.03s`, peak_rss=`1706.79 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.3125)`)

### `exp80_ei_prune_combo_on_best` — REJECTED
- **Timestamp**: `2026-12-14T10:59:35Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `ei_balance_synaptic_pruning` | **Params**: `{"ei_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "ei_inhib_boost": 0.2, "ei_excit_damp": 0.15, "prune_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "prune_modules": ["gate_proj", "up_proj", "down_proj", "o_proj"], "prune_tau": 0.18, "myelin_damp_gain": 1.0, "myelin_boost_gain": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Combining gentle Cortical E/I balance + Garrote synaptic pruning yields additive noise suppression + inhibitory control.
- **Gate / Metrics**: PPL=`21.6732`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `3/24 (0.1250)` [instruction=1/6, logic=1/6, math=0/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`360.67s`, peak_rss=`1707.25 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.3125)`)

### `exp81_cortical_depth_adapt_on_best` — REJECTED
- **Timestamp**: `2026-12-14T11:11:09Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `cortical_depth_adaptation` | **Params**: `{"adapt_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "adapt_modules": ["o_proj", "down_proj"], "adapt_beta": 0.08, "adapt_mode": "row", "max_rel_norm": 0.15}`
- **Hypothesis**: Predictive-coding depth adaptation attenuates redundant positive echoes of W_{l-1} inside W_l, forcing each layer to compute novel reasoning steps instead of repeating premature guesses.
- **Gate / Metrics**: PPL=`21.4885`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`671.355s`, peak_rss=`1706.83 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.2500 < 0.3125)`)

### `exp82_blueprint_1p5b_to_0p5b_base` — REJECTED
- **Timestamp**: `2026-12-14T12:20:01Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `blueprint_spectral_match` | **Params**: `{"blueprint_json": "diagnostics/blueprint_1p5b.json", "spectral_alpha": 0.4, "hodge_alpha": 0.5, "gu_alpha": 0.4, "max_rel_norm": 0.15}`
- **Hypothesis**: 1.5B -> 0.5B Geometric Blueprint transfer (spectral_alpha=0.40, hodge_alpha=0.50, gu_alpha=0.40) morphs 0.5B base spectral power-law, Hodge skew ratio, and SwiGLU coherence toward 1.5B normalized-depth targets.
- **Gate / Metrics**: PPL=`20.5030`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=2/6, state=0/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=1/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`618.836s`, peak_rss=`1706.3 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.3125)`)

### `exp83_blueprint_1p5b_to_0p5b_best` — REJECTED
- **Timestamp**: `2026-12-14T12:29:05Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `blueprint_spectral_match` | **Params**: `{"blueprint_json": "diagnostics/blueprint_1p5b.json", "spectral_alpha": 0.35, "hodge_alpha": 0.0, "gu_alpha": 0.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Pure 1.5B -> 0.5B spectral power-law morphing (spectral_alpha=0.35, hodge_alpha=0.0, gu_alpha=0.0) on exp73 flattens down_proj/o_proj spectrum toward 1.5B without undoing exp69 Hodge skew.
- **Gate / Metrics**: PPL=`21.6457`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`515.949s`, peak_rss=`1706.58 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2500 vs best=0.2917, val=0.3125 vs best=0.3125)`)

### `exp84_myelination_only_on_best` — REJECTED
- **Timestamp**: `2026-12-14T16:44:15Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `ei_balance_synaptic_pruning` | **Params**: `{"ei_layers": [], "ei_inhib_boost": 0.0, "ei_excit_damp": 0.0, "prune_layers": [], "prune_tau": 0.0, "myelin_damp_layers": [15, 16, 17], "myelin_damp_gain": 0.98, "myelin_boost_layers": [18, 19, 20, 21, 22], "myelin_boost_gain": 1.02, "max_rel_norm": 0.15}`
- **Hypothesis**: Pure myelination depth-conductance ablation isolating exp79 L15-17 damping (0.98) + L18-22 boost (1.02) without Garrote pruning.
- **Gate / Metrics**: PPL=`21.4024`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`134.557s`, peak_rss=`1779.05 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.2500 < 0.3125)`)

### `exp85_acoustic_dc_notch_on_best` — REJECTED
- **Timestamp**: `2026-12-14T16:46:54Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `acoustic_standing_wave` | **Params**: `{"wave_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22], "wave_modules": ["o_proj", "down_proj"], "alpha_dc": 0.25, "max_rel_norm": 0.15}`
- **Hypothesis**: Acoustic standing-wave rank-1 DC-mode notch (alpha_dc=0.25) on L14..22 o_proj/down_proj conserving ||W||_F.
- **Gate / Metrics**: PPL=`21.4570`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`141.793s`, peak_rss=`1779.41 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2917 vs best=0.2917, val=0.3125 vs best=0.3125)`)

### `exp86_physarum_triad_on_best` — REJECTED
- **Timestamp**: `2026-12-14T16:49:15Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `physarum_triad_flow` | **Params**: `{"physarum_layers": [14, 15, 16, 17, 18, 19, 20, 21], "physarum_p": 0.15, "physarum_coh": 0.2, "max_rel_norm": 0.15}`
- **Hypothesis**: Physarum slime-mold SwiGLU triad conductance flow (p=0.15, coh=0.2) on L14..21 down_proj conserving ||W||_F.
- **Gate / Metrics**: PPL=`21.4622`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `7/24 (0.2917)` [instruction=1/6, logic=4/6, math=1/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=1/4, math=3/4, state=0/4]
- **Resources**: total_elapsed=`125.708s`, peak_rss=`1779.57 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.2917 vs best=0.2917, val=0.3125 vs best=0.3125)`)

### `exp87_gqa_mimo_ortho_on_best` — REJECTED
- **Timestamp**: `2026-12-14T16:51:58Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `gqa_mimo_subspace_ortho` | **Params**: `{"num_heads": 14, "num_kv_heads": 2, "kv_ortho_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22, 23], "kv_ortho_beta": 0.25, "kv_ortho_rank": 8, "v_spec_layers": [21, 22, 23], "v_spec_beta": 0.22, "o_group_ortho_layers": [11, 14, 15, 16, 17, 20], "o_group_ortho_beta": 0.12, "o_group_ortho_rank": 16, "o_spec_layers": [11, 15, 16, 20], "o_spec_beta": 0.1, "max_rel_norm": 0.15}`
- **Hypothesis**: Decorrelating the 2 GQA KV value streams and restoring L21-23 v_proj + L11/15/16/20 o_proj effective rank reduces variable/register swapping (dev_state, dev_inst) while conserving per-head ||W||_F and protecting q_proj.
- **Gate / Metrics**: PPL=`23.1425`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=1/6, logic=3/6, math=0/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`145.762s`, peak_rss=`1778.84 MiB`
- **Decision**: `REJECTED` (`ppl_exceeded_limit (23.1425 > 22.3532)`)

### `exp88_passivity_loop_on_best` — REJECTED
- **Timestamp**: `2026-12-14T16:53:06Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `passivity_loop_shaping` | **Params**: `{"loop_layers": [14, 15, 16, 17], "attn_mlp_damp": 0.2, "attn_top_k": 8, "passive_layers": [14, 15, 16, 17], "du_passivity_beta": 0.25, "hill_layers": [16, 20, 21, 22], "hill_alpha": 0.35, "hill_thresh": 1.25, "hill_order": 2.0, "final_norm_scale": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Breaking the L14-17 Attention->MLP positive-feedback loop and taming L16/L21 kurtosis spikes prevents premature L17 heuristic collapse (dev_math, dev_inst, dev_state) without distorting normal neuron scales.
- **Gate / Metrics**: PPL=`21.7484`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `4/24 (0.1667)` [instruction=1/6, logic=3/6, math=0/6, state=0/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`55.945s`, peak_rss=`1779.59 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.3125)`)

### `exp89_birkhoff_lie_braid_on_best` — REJECTED
- **Timestamp**: `2026-12-14T17:07:44Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `birkhoff_lie_head_braid` | **Params**: `{"braid_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "num_heads": 14, "num_kv_heads": 2, "group_only": true, "potential_mode": "top1_energy", "bracket_t": 0.05, "max_rel_norm": 0.15}`
- **Hypothesis**: Exact SO(7) per-GQA-group Brockett double-bracket commutator braiding (bracket_t=0.05, top1_energy) on L8..21 o_proj conserving W_o W_o^T and singular values to recover dev_math_1 / dev_logic_5 while holding val>=5/16 at low PPL.
- **Gate / Metrics**: PPL=`21.6944`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=1/6, logic=3/6, math=1/6, state=0/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`49.687s`, peak_rss=`1779.7 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.2500 < 0.3125)`)

### `exp90_geodesic_swiglu_on_best` — REJECTED
- **Timestamp**: `2026-12-14T17:08:55Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `geodesic_swiglu_transport` | **Params**: `{"gate_transport_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "gate_geo_t": 0.035, "down_transport_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "down_geo_t": 0.035, "proper_rotation": true, "max_rel_norm": 0.15}`
- **Hypothesis**: Exact SO(896) Riemannian polar-Cayley geodesic transport (t=0.035) aligning SwiGLU gate/up input frames and advancing down*up residual-Jacobian rotation on L10..21 conserving all singular values and per-neuron norms.
- **Gate / Metrics**: PPL=`21.6592`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=4/6, math=1/6, state=0/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`59.264s`, peak_rss=`1779.12 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.2500 < 0.3125)`)

### `exp91_acoustic_dc_notch_strong_on_best` — REJECTED
- **Timestamp**: `2026-12-14T17:10:02Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `acoustic_standing_wave` | **Params**: `{"wave_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "wave_modules": ["o_proj", "down_proj"], "alpha_dc": 0.65, "max_rel_norm": 0.15}`
- **Hypothesis**: Surgical single-knob escalation of PPL-lowering exp85 rank-1 DC standing-wave notch (alpha_dc=0.25->0.65 across L10..22 o_proj/down_proj, predicted rel~0.033-0.048) to suppress short-circuit cliche attractors while conserving ||W||_F and val>=5/16.
- **Gate / Metrics**: PPL=`21.4021`, Stage1=`2/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=3/6, math=1/6, state=1/6]
- **Val**: `2/16 (0.1250)` [instruction=1/4, logic=1/4, math=0/4, state=0/4]
- **Resources**: total_elapsed=`56.466s`, peak_rss=`1780.56 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1250 < 0.3125)`)

### `exp92_rosetta_distill_base` — REJECTED
- **Timestamp**: `2026-12-14T18:38:46Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `rosetta_scale_distill` | **Params**: `{"teacher_dir": "models/base_1.5b", "target_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23], "cca_top_k": 256, "cca_power": 2.0, "bridge_mode": "procrustes", "cov_alpha_down": 0.45, "cov_alpha_o": 0.16, "read_cov_alpha": 0.15, "op_alpha_mlp": 0.55, "op_alpha_ov": 0.35, "align_gate": true, "quantile_alpha_o": 0.22, "quantile_alpha_mlp": 0.25, "transport_alpha_o": 0.14, "bw_reg": 0.05, "op_ridge": 0.05, "max_rel_norm": 0.12}`
- **Hypothesis**: Zero-SGD Rosetta Bridge cross-scale distillation (1.5B->0.5B) on raw base across L8..23 (top-256 CCA-gated Bures-Wasserstein write/read covariance transport, alignment-gated closed-form M_du/M_ov distillation, full-spectrum SV quantile matching, and o_proj cross-layer transport smoothing) to lift 0.5B base well above 4/24 Dev, 2/16 Val within the 10% PPL gate.
- **Gate / Metrics**: PPL=`21.7997`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=0/6, logic=3/6, math=2/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`103.161s`, peak_rss=`2078.85 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.3125)`)

### `exp93_rosetta_distill_best` — REJECTED
- **Timestamp**: `2026-12-14T18:40:50Z` | **Source**: `best` -> `D:\AIModelTestin_code\best_ckpt`
- **Transform**: `rosetta_scale_distill` | **Params**: `{"teacher_dir": "models/base_1.5b", "target_layers": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23], "cca_top_k": 256, "cca_power": 2.0, "bridge_mode": "procrustes", "cov_alpha_down": 0.45, "cov_alpha_o": 0.16, "read_cov_alpha": 0.15, "op_alpha_mlp": 0.55, "op_alpha_ov": 0.35, "align_gate": true, "quantile_alpha_o": 0.22, "quantile_alpha_mlp": 0.25, "transport_alpha_o": 0.14, "bw_reg": 0.05, "op_ridge": 0.05, "max_rel_norm": 0.12}`
- **Hypothesis**: Stacking balanced zero-SGD Rosetta Bridge cross-scale distillation (1.5B->0.5B) directly onto best_ckpt (exp73) via a live best-to-1.5B Rosetta Bridge to push 0.5B reasoning to a new best.
- **Gate / Metrics**: PPL=`22.2192`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=2/6, math=2/6, state=1/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`110.912s`, peak_rss=`2077.25 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.2500 < 0.3125)`)

### `exp94_rosetta_late_highcca_bold_base` — REJECTED
- **Timestamp**: `2026-12-14T18:42:33Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base`
- **Transform**: `rosetta_scale_distill` | **Params**: `{"teacher_dir": "models/base_1.5b", "target_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23], "cca_top_k": 128, "cca_power": 1.5, "bridge_mode": "procrustes", "cov_alpha_down": 0.65, "cov_alpha_o": 0.35, "read_cov_alpha": 0.25, "op_alpha_mlp": 0.75, "op_alpha_ov": 0.65, "align_gate": true, "quantile_alpha_o": 0.3, "quantile_alpha_mlp": 0.3, "transport_alpha_o": 0.2, "bw_reg": 0.05, "op_ridge": 0.05, "max_rel_norm": 0.15}`
- **Hypothesis**: Bolder late-circuit Rosetta distillation (L12..23) focused tightly inside the ultra-aligned top-128 CCA core (rho in [0.76,0.98], where C_down/C_o/M_ov/M_du reach +0.56/+0.61/+0.35/+0.30), keeping 85.7% of orthogonal residual dimensions invariant for fluency while strongly injecting 1.5B's late reasoning circuits.
- **Gate / Metrics**: PPL=`21.9870`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `5/24 (0.2083)` [instruction=0/6, logic=2/6, math=2/6, state=1/6]
- **Val**: `3/16 (0.1875)` [instruction=1/4, logic=1/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`90.51s`, peak_rss=`1980.66 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.1875 < 0.3125)`)

