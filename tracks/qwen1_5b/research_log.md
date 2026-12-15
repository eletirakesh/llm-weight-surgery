# Autonomous Weight-Engineering Research Log

- **Model**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Eval Dtype**: `bfloat16`
- **Timestamp**: `2026-12-14T13:55:17Z`

## Baseline Summary

| Metric | Value |
| --- | --- |
| Calibration PPL | `13.0153` |
| Stage 1 Fast Gate | `3/8` |
| Dev Score | `11/24 (0.4583)` |
| Val Score (Aggregate) | `5/16 (0.3125)` |
| Elapsed Time | `1979.615 s` |
| Peak RSS | `3709.75 MiB` |

### Baseline Category Breakdown

| Category | Dev | Val (Aggregate) |
| --- | --- | --- |
| instruction | 1/6 (0.167) | 1/4 (0.250) |
| logic | 4/6 (0.667) | 3/4 (0.750) |
| math | 5/6 (0.833) | 1/4 (0.250) |
| state | 1/6 (0.167) | 0/4 (0.000) |

### Per-Category Dev Failure Analysis

#### `instruction` (1/6 passed, 5 failed)
- `dev_inst_1`: expected='{"id": 7, "ok": true, "tags": ["a", "b"]}', extracted='```json\n{\n  "id": 7,\n  "ok": true,\n  "tags": ["a", "b"]\n}\n```' (empty or contains backticks)
- `dev_inst_2`: expected='FIG, PEAR, PLUM', extracted='APPLE, FIG' (expected='FIG, PEAR, PLUM', got='APPLE, FIG')
- `dev_inst_4`: expected='<6 words: w1=Green, w6=quietly.>', extracted='Green quietly.' (expected 6 words, got 2)
- `dev_inst_5`: expected='host=local\nmode=fast\nport=80', extracted='port=80\nhost=local\nmode=fast' (lines=['port=80', 'host=local', 'mode=fast'])
- `dev_inst_6`: expected="<2 'LOG: ' lines (>=2 words each) ending with '.', no 'e'>", extracted='LOG: System is running smoothly.\n\nLOG: No errors detected.' (contains forbidden letter 'e')

#### `logic` (4/6 passed, 2 failed)
- `dev_logic_3`: expected='Chem', extracted='Bio' (marker:####; expected=Chem, got=Bio)
- `dev_logic_4`: expected='Box 1', extracted='- Thus, the' (fallback:last_line; expected=Box 1, got=- Thus, the)

#### `math` (5/6 passed, 1 failed)
- `dev_math_4`: expected='6', extracted='2' (fallback:last_line; expected=6.0, got=2.0)

#### `state` (1/6 passed, 5 failed)
- `dev_state_1`: expected='a=14, b=7', extracted='a=7, b=14' (marker:####; expected={'a': 14, 'b': 7}, got={'a': 7, 'b': 14})
- `dev_state_3`: expected='(5, 3), East', extracted='(-2, -4), West' (fallback:last_line; expected=(5,3,East), got=(-2,-4,west))
- `dev_state_4`: expected='$20, 1 books', extracted='$14, 1 book' (marker:####; expected=(20,1), got=(14,1))
- `dev_state_5`: expected='1=Red, 2=Green, 3=Blue', extracted='1=Green, 2=Red, 3=Blue' (marker:####; expected={'1': 'red', '2': 'green', '3': 'blue'}, got={'1': 'green', '2': 'red', '3': 'blue'})
- `dev_state_6`: expected='my dogs', extracted='mysca' (marker:####; expected='my dogs', got='mysca')

## Experiments

### `exp01_1p5b_kuramoto_antispike_base` — REJECTED
- **Timestamp**: `2026-12-14T17:24:22Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `kuramoto_head_sync` | **Params**: `{"sync_layer_start": 10, "sync_layer_end": 25, "sync_modules": ["o_proj"], "num_heads": 12, "num_kv_heads": 2, "group_sync": false, "coupling_k": 0.08, "tau": 0.3, "antispike_layers": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 0.85, "spike_thresh": 1.2, "max_rel_norm": 0.15}`
- **Hypothesis**: Depth-scaled Kuramoto o_proj head sync (12 heads, L10..25, k=0.08) + late MLP anti-spike equalization (L16..26 targeting L24..26 kurtosis surge, norm_power=0.85) protecting q/k/v_proj to stabilize multi-step state swaps (dev_state_1/5) and break dev_inst_1 markdown traps.
- **Gate / Metrics**: PPL=`13.8652`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `9/24 (0.3750)` [instruction=0/6, logic=4/6, math=3/6, state=2/6]
- **Val**: `6/16 (0.3750)` [instruction=1/4, logic=4/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`90.412s`, peak_rss=`3783.5 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.3750 vs best=0.4583, val=0.3750 vs best=0.3750)`)

### `exp02_1p5b_hodge_skew_o_base` — REJECTED
- **Timestamp**: `2026-12-14T17:26:10Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `hodge_laplacian_head_flow` | **Params**: `{"hodge_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "hodge_modules": ["o_proj"], "sym_scale": 0.96, "skew_scale": 1.05, "hodge_conserve_frob": true, "lap_layers": [], "lap_modules": ["o_proj"], "num_heads": 12, "num_kv_heads": 2, "group_graph": false, "graph_mode": "exp", "tau": 0.3, "heat_t": 0.0, "lap_conserve_head_frob": true, "max_rel_norm": 0.15}`
- **Hypothesis**: Pure Frobenius-conserving Helmholtz-Hodge skew-symmetric rotational flow (sym=0.96, skew=1.05, heat_t=0.0) on L10..25 o_proj to enhance asymmetric state/permutation transport (dev_state_1/5, dev_logic_3, dev_inst_5) with zero q/k/v/MLP distortion.
- **Gate / Metrics**: PPL=`12.9862`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `11/24 (0.4583)` [instruction=1/6, logic=3/6, math=5/6, state=2/6]
- **Val**: `6/16 (0.3750)` [instruction=1/4, logic=4/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`93.097s`, peak_rss=`3783.35 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.4583 vs best=0.4583, val=0.3750 vs best=0.3750)`)

### `exp03_1p5b_wm_o_refractory_base` — REJECTED
- **Timestamp**: `2026-12-14T17:28:10Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `working_memory_persistence` | **Params**: `{"wm_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "wm_modules": ["o_proj"], "wm_suppress_k": 1, "wm_top1_damp": 0.88, "wm_orth_gain": 1.04, "wm_conserve_frob": true, "wm_total_gain": 1.0, "final_norm_scale": 0.97, "late_layers": [21, 22, 23, 24, 25, 26], "late_down_gain": 1.02, "post_ln_scale": 1.0, "retinal_layers": [], "retinal_beta": 0.0, "retinal_eps": 0.0001, "max_rel_norm": 0.15}`
- **Hypothesis**: o_proj-only working-memory persistence (protecting v_proj/q_proj) + refractory final_norm_scale=0.97 + L21..26 late_down_gain=1.02 to soften reflexive ```json / premature short-circuit peaks (dev_inst_1/2/4, dev_state_3/4/6) while lowering PPL.
- **Gate / Metrics**: PPL=`12.7990`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `10/24 (0.4167)` [instruction=1/6, logic=3/6, math=4/6, state=2/6]
- **Val**: `6/16 (0.3750)` [instruction=1/4, logic=3/4, math=1/4, state=1/4]
- **Resources**: total_elapsed=`107.112s`, peak_rss=`3782.91 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.4167 vs best=0.4583, val=0.3750 vs best=0.3750)`)

### `exp04_1p5b_cayley_swiglu_stack` — REJECTED
- **Timestamp**: `2026-12-14T17:30:14Z` | **Source**: `best` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `cayley_swiglu_coupling` | **Params**: `{"cayley_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "cayley_t": 0.035, "swiglu_layers": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "gu_align_alpha": 0.02, "gu_compete_beta": 0.06, "final_norm_scale": 0.985, "late_layers": [21, 22, 23, 24, 25, 26], "late_down_gain": 1.015, "max_rel_norm": 0.15}`
- **Hypothesis**: Exact SO(1536) Cayley Lie flow on L12..25 o_proj + Lotka-Volterra SwiGLU gate/up coupling (L16..25) + gentle refractory margin (0.985) and L21..26 down_proj gain (1.015) stacked onto best (or base if none promoted) to refine reasoning and recover PPL headroom.
- **Gate / Metrics**: PPL=`12.9357`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `10/24 (0.4167)` [instruction=1/6, logic=4/6, math=4/6, state=1/6]
- **Val**: `7/16 (0.4375)` [instruction=1/4, logic=4/4, math=1/4, state=1/4]
- **Resources**: total_elapsed=`106.789s`, peak_rss=`3784.19 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.4167 vs best=0.4583, val=0.4375 vs best=0.3750)`)

### `exp05_1p5b_cayley_swiglu_clean_base` — REJECTED
- **Timestamp**: `2026-12-14T17:37:52Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `cayley_swiglu_coupling` | **Params**: `{"cayley_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26], "cayley_t": 0.03, "swiglu_layers": [18, 19, 20, 21, 22, 23, 24, 25], "gu_align_alpha": 0.02, "gu_compete_beta": 0.05, "final_norm_scale": 0.99, "late_layers": [], "late_down_gain": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Probe-targeted Cayley SO(1536) o_proj (L14..26, t=0.03) + SwiGLU coupling (L18..25) + ultra-gentle final_norm_scale=0.99 with late_down_gain=1.0 removed to retain dev_math_5 (<=128 tok) while preserving exp04 val=7/16 (val_state=1/4) for first 1.5B promotion.
- **Gate / Metrics**: PPL=`12.9960`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `11/24 (0.4583)` [instruction=1/6, logic=4/6, math=4/6, state=2/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=3/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`100.085s`, peak_rss=`3783.12 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.3125 < 0.3750)`)

### `exp06_1p5b_hodge_skew_probe_best` — REJECTED
- **Timestamp**: `2026-12-14T17:39:41Z` | **Source**: `best` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `hodge_laplacian_head_flow` | **Params**: `{"hodge_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26], "hodge_modules": ["o_proj"], "sym_scale": 0.975, "skew_scale": 1.03, "hodge_conserve_frob": true, "lap_layers": [], "lap_modules": ["o_proj"], "num_heads": 12, "num_kv_heads": 2, "group_graph": false, "graph_mode": "exp", "tau": 0.3, "heat_t": 0.0, "lap_conserve_head_frob": true, "max_rel_norm": 0.15}`
- **Hypothesis**: Half-strength probe-targeted Hodge rotational skew flow (sym=0.975, skew=1.03, L14..26 o_proj, rel~0.0274) stacked onto best (exp05 or base) to unlock dev_state_5 + s1_state_1 without losing dev_logic_1.
- **Gate / Metrics**: PPL=`13.0137`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `12/24 (0.5000)` [instruction=1/6, logic=4/6, math=5/6, state=2/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=3/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`98.671s`, peak_rss=`3783.27 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.3125 < 0.3750)`)

### `exp07_1p5b_procrustes_o_down_best` — REJECTED
- **Timestamp**: `2026-12-14T17:41:58Z` | **Source**: `best` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `procrustes_polar_impedance` | **Params**: `{"procrustes_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "procrustes_modules": ["o_proj", "down_proj"], "align_alpha": 0.035, "proper_rotation": true, "strain_layers": [], "strain_modules": ["gate_proj", "up_proj", "down_proj"], "hencky_mu": 1.0, "strain_eps": 1e-06, "antispike_layers": [], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 1.0, "spike_thresh": 1.2, "max_rel_norm": 0.15}`
- **Hypothesis**: Exact SO(1536) adjacent-layer Procrustes frame alignment (align_alpha=0.035, L12..25 o_proj/down_proj, conserving all singular values and norms) to improve cross-layer state/math transport and lift val_math (1/4 -> 2+/4).
- **Gate / Metrics**: PPL=`13.0490`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `11/24 (0.4583)` [instruction=1/6, logic=4/6, math=4/6, state=2/6]
- **Val**: `6/16 (0.3750)` [instruction=1/4, logic=4/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`125.492s`, peak_rss=`3782.58 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.4583 vs best=0.4583, val=0.3750 vs best=0.3750)`)

### `exp08_1p5b_retinal_zca_o_best` — REJECTED
- **Timestamp**: `2026-12-14T17:43:53Z` | **Source**: `best` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `lateral_inhibition_surgery` | **Params**: `{"layer_start": 14, "layer_end": 26, "beta_o": 0.025, "beta_up": 0.0, "beta_v": 0.0, "eps": 0.0001, "gamma_gate": 1.0, "gamma_down": 1.0}`
- **Hypothesis**: Fast o_proj-only fractional ZCA lateral inhibition (beta_o=0.025, L14..26, protecting q/k/v_proj and MLPs, rel~0.0187) to suppress top-mode reflexive attractors (dev_inst_1 ```json fence, dev_inst_4/dev_state_1 lock-in) while conserving ||W_o||_F.
- **Gate / Metrics**: PPL=`13.2329`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `11/24 (0.4583)` [instruction=1/6, logic=4/6, math=4/6, state=2/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=3/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`104.279s`, peak_rss=`3783.09 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.3125 < 0.3750)`)

### `exp09_1p5b_hodge_skew_l14_25_base` — REJECTED
- **Timestamp**: `2026-12-14T17:51:12Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `hodge_laplacian_head_flow` | **Params**: `{"hodge_layers": [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "hodge_modules": ["o_proj"], "sym_scale": 0.975, "skew_scale": 1.03, "hodge_conserve_frob": true, "lap_layers": [], "lap_modules": ["o_proj"], "num_heads": 12, "num_kv_heads": 2, "group_graph": false, "graph_mode": "exp", "tau": 0.3, "heat_t": 0.0, "lap_conserve_head_frob": true, "max_rel_norm": 0.15}`
- **Hypothesis**: L26-protected fix of exp06 (hodge_layers 14..25, sym=0.975, skew=1.03) to preserve exp06 dev=12/24 (gained dev_state_5, lost none) while keeping val_logic=4/4 (val=6/16) for immediate first 1.5B promotion.
- **Gate / Metrics**: PPL=`13.0153`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `12/24 (0.5000)` [instruction=1/6, logic=4/6, math=5/6, state=2/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=3/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`96.509s`, peak_rss=`3783.34 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.3125 < 0.3750)`)

### `exp10_1p5b_cayley_swiglu_l12_25_best` — REJECTED
- **Timestamp**: `2026-12-14T17:53:12Z` | **Source**: `best` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `cayley_swiglu_coupling` | **Params**: `{"cayley_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "cayley_t": 0.03, "swiglu_layers": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "gu_align_alpha": 0.02, "gu_compete_beta": 0.06, "final_norm_scale": 0.985, "late_layers": [], "late_down_gain": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: L26-protected Cayley SO(1536) o_proj (t=0.03) + exp04 val_state-unlocking SwiGLU (L16..25) + final_norm_scale=0.985 (without late_down_gain boost) stacked onto best (exp09) to hit dev>=12/24 and val>=7/16 at ppl<13.0.
- **Gate / Metrics**: PPL=`12.9863`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `10/24 (0.4167)` [instruction=1/6, logic=4/6, math=4/6, state=1/6]
- **Val**: `7/16 (0.4375)` [instruction=1/4, logic=4/4, math=1/4, state=1/4]
- **Resources**: total_elapsed=`107.236s`, peak_rss=`3783.05 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.4167 vs best=0.4583, val=0.4375 vs best=0.3750)`)

### `exp11_1p5b_kurtosis_damp_best` — REJECTED
- **Timestamp**: `2026-12-14T17:55:11Z` | **Source**: `best` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `spectral_kurtosis_damping` | **Params**: `{"kurt_layers": [19, 20, 21, 22, 23, 24, 25], "kurt_beta": 0.35, "kurt_thresh": 1.25, "damp_layers": [24, 25, 26], "damp_gain": 0.985, "notch_layers": [20, 21, 22, 23, 24, 25], "notch_k": 1, "top1_damp": 0.94, "max_rel_norm": 0.15}`
- **Hypothesis**: 1.5B probe-targeted log-barrier kurtosis tempering (L19..25) + inverse-myelination late MLP damping (L24..26, 0.985) + L20..25 o_proj top-1 notch (strictly protecting L26 o_proj) to curb premature L22/L27 lock-in (dev_inst_1/4, dev_state_1/3/4/6, dev_math_4).
- **Gate / Metrics**: PPL=`13.0879`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `10/24 (0.4167)` [instruction=1/6, logic=4/6, math=4/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=3/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`107.091s`, peak_rss=`3782.92 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.3125 < 0.3750)`)

### `exp12_1p5b_procrustes_l12_25_best` — REJECTED
- **Timestamp**: `2026-12-14T17:57:29Z` | **Source**: `best` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `procrustes_polar_impedance` | **Params**: `{"procrustes_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "procrustes_modules": ["o_proj", "down_proj"], "align_alpha": 0.035, "proper_rotation": true, "strain_layers": [], "strain_modules": ["gate_proj", "up_proj", "down_proj"], "hencky_mu": 1.0, "strain_eps": 1e-06, "antispike_layers": [], "antispike_modules": ["gate_proj", "up_proj", "down_proj"], "norm_power": 1.0, "spike_thresh": 1.2, "max_rel_norm": 0.15}`
- **Hypothesis**: Exact SO(1536) adjacent-layer Procrustes frame alignment (L12..25 o_proj/down_proj, L26 protected) stacked onto best to lift dev>=13/24 and/or val_math (1/4 -> 2/4) while conserving all singular values.
- **Gate / Metrics**: PPL=`13.0490`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `11/24 (0.4583)` [instruction=1/6, logic=4/6, math=4/6, state=2/6]
- **Val**: `6/16 (0.3750)` [instruction=1/4, logic=4/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`124.367s`, peak_rss=`3782.02 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.4583 vs best=0.4583, val=0.3750 vs best=0.3750)`)

### `exp13_1p5b_hodge_l10_25_gentle_base` — REJECTED
- **Timestamp**: `2026-12-14T18:03:39Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `hodge_laplacian_head_flow` | **Params**: `{"hodge_layers": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "hodge_modules": ["o_proj"], "sym_scale": 0.975, "skew_scale": 1.03, "hodge_conserve_frob": true, "lap_layers": [], "lap_modules": ["o_proj"], "num_heads": 12, "num_kv_heads": 2, "group_graph": false, "graph_mode": "exp", "tau": 0.3, "heat_t": 0.0, "lap_conserve_head_frob": true, "max_rel_norm": 0.15}`
- **Hypothesis**: Combines exp02's L10..25 val_logic=4/4 span with exp09's gentle sym=0.975/skew=1.03 dev=12/24 strength (L26 protected) for first 1.5B promotion.
- **Gate / Metrics**: PPL=`13.0088`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `12/24 (0.5000)` [instruction=1/6, logic=4/6, math=5/6, state=2/6]
- **Val**: `5/16 (0.3125)` [instruction=1/4, logic=3/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`244.15s`, peak_rss=`3784.27 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.3125 < 0.3750)`)

### `exp14_1p5b_swiglu_norm_ablation_best` — REJECTED
- **Timestamp**: `2026-12-14T18:07:50Z` | **Source**: `best` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `cayley_swiglu_coupling` | **Params**: `{"cayley_layers": [], "cayley_t": 0.0, "swiglu_layers": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "gu_align_alpha": 0.02, "gu_compete_beta": 0.06, "final_norm_scale": 0.985, "late_layers": [], "late_down_gain": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Isolates SwiGLU Lotka-Volterra coupling (L16..25) + final_norm_scale=0.985 without Cayley o_proj (stacked onto exp13 if promoted, else base) to unlock exp04/exp10's val=7/16 without losing dev_math_5.
- **Gate / Metrics**: PPL=`13.0003`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `11/24 (0.4583)` [instruction=1/6, logic=4/6, math=4/6, state=2/6]
- **Val**: `6/16 (0.3750)` [instruction=1/4, logic=4/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`232.715s`, peak_rss=`3782.75 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.4583 vs best=0.4583, val=0.3750 vs best=0.3750)`)

### `exp15_1p5b_cayley_only_ablation_base` — REJECTED
- **Timestamp**: `2026-12-14T18:12:22Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `cayley_swiglu_coupling` | **Params**: `{"cayley_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "cayley_t": 0.03, "swiglu_layers": [], "gu_align_alpha": 0.0, "gu_compete_beta": 0.0, "final_norm_scale": 1.0, "late_layers": [], "late_down_gain": 1.0, "max_rel_norm": 0.15}`
- **Hypothesis**: Isolates pure SO(1536) Cayley Lie flow on L12..25 o_proj (no SwiGLU/norm edits) on base to separate which half of exp04/exp10 drove val=7/16 vs dev_math_5 loss.
- **Gate / Metrics**: PPL=`13.0218`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `11/24 (0.4583)` [instruction=1/6, logic=4/6, math=5/6, state=1/6]
- **Val**: `6/16 (0.3750)` [instruction=1/4, logic=4/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`254.332s`, peak_rss=`3783.3 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.4583 vs best=0.4583, val=0.3750 vs best=0.3750)`)

### `exp16_1p5b_acoustic_dc_l12_25_best` — REJECTED
- **Timestamp**: `2026-12-14T18:16:52Z` | **Source**: `best` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `acoustic_standing_wave` | **Params**: `{"wave_layers": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "wave_modules": ["o_proj", "down_proj"], "alpha_dc": 0.3, "max_rel_norm": 0.15}`
- **Hypothesis**: Frobenius-conserving rank-1 DC standing-wave notch (alpha_dc=0.30) across L12..25 o_proj/down_proj (obeying L10/12 smooth onset and 100% protecting L26, q/k/v_proj, LayerNorms) stacked onto best to break reflexive boilerplate/markdown traps (dev_inst_1, dev_math_4, dev_state_1, dev_inst_5) while lowering PPL and preserving val>=6-7/16.
- **Gate / Metrics**: PPL=`13.0283`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `11/24 (0.4583)` [instruction=1/6, logic=3/6, math=5/6, state=2/6]
- **Val**: `6/16 (0.3750)` [instruction=1/4, logic=4/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`251.639s`, peak_rss=`3782.54 MiB`
- **Decision**: `REJECTED` (`did_not_beat_best (dev=0.4583 vs best=0.4583, val=0.3750 vs best=0.3750)`)

### `exp17_1p5b_vocab_manifold_bold_base` — REJECTED
- **Timestamp**: `2026-12-14T18:29:11Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `vocab_manifold_surgery` | **Params**: `{"target_layers": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25], "target_modules": ["o_proj", "down_proj"], "fluency_k": 64, "fence_rank": 12, "sym_rank": 16, "alpha_fence": 0.75, "alpha_sym": 0.35, "final_norm_scale": 0.985, "max_rel_norm": 0.15}`
- **Hypothesis**: Fluency-orthogonal unembedding-dual surgery (alpha_fence=0.75, alpha_sym=0.35 across L16..25 o_proj/down_proj, L26 & U_fl protected) suppressing reflexive markdown/boilerplate subspaces and boosting symbolic/logic tokens to break dev_inst_1, dev_math_4 verbosity, and dev_state swaps.
- **Gate / Metrics**: PPL=`12.9303`, Stage1=`4/8`, Aborted=`False`
- **Dev**: `9/24 (0.3750)` [instruction=2/6, logic=4/6, math=2/6, state=1/6]
- **Val**: `5/16 (0.3125)` [instruction=2/4, logic=2/4, math=1/4, state=0/4]
- **Resources**: total_elapsed=`211.478s`, peak_rss=`3782.52 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.3125 < 0.3750)`)

### `exp18_1p5b_vocab_manifold_l20_25_sharp_base` — PROMOTED
- **Timestamp**: `2026-12-14T18:31:53Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `vocab_manifold_surgery` | **Params**: `{"target_layers": [20, 21, 22, 23, 24, 25], "target_modules": ["o_proj", "down_proj"], "fluency_k": 64, "fence_rank": 16, "sym_rank": 24, "alpha_fence": 0.95, "alpha_sym": 0.55, "final_norm_scale": 0.98, "max_rel_norm": 0.15}`
- **Hypothesis**: High-amplitude late-readout unembedding-dual ablation tightly targeting L20..25 (where L25 o_proj has 2.04x fence & 1.70x sym energy) with 95% fluency-orthogonal fence suppression + 55% symbolic boost to force decisive flips on dev_inst_1/4/5 and dev_state.
- **Gate / Metrics**: PPL=`13.0808`, Stage1=`5/8`, Aborted=`False`
- **Dev**: `13/24 (0.5417)` [instruction=2/6, logic=5/6, math=4/6, state=2/6]
- **Val**: `8/16 (0.5000)` [instruction=2/4, logic=4/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`144.114s`, peak_rss=`3782.77 MiB`
- **Decision**: `PROMOTED` (`improved_dev (0.5417 > 0.4583, val=0.5000)`)

### `exp19_1p5b_recurrent_depth_30l_base` — REJECTED
- **Timestamp**: `2026-12-14T18:34:14Z` | **Source**: `base` -> `D:\AIModelTestin_code\models\base_1.5b`
- **Transform**: `recurrent_depth_1p5b` | **Params**: `{"insert_layers": [15, 16], "substep_mode": "recurrent", "orig_scale": 0.72, "dup_scale": 0.36, "dup_sym_scale": 0.96, "dup_skew_scale": 1.05, "dup_qk_gain": 1.0, "max_shard_bytes": 1750000000, "max_rel_norm": 0.15}`
- **Hypothesis**: Zero-SGD RK2 predictor-corrector recurrent depth expansion (28->30 layers at peak working-memory entropy L15..16, ~3.27 GB 2-shard BF16) adding 2 real sequential attention+MLP compute steps with skew-rotated corrector o_proj to unlock multi-step state (dev_state_1/3/4/5/6) and logic (dev_logic_3/4).
- **Gate / Metrics**: PPL=`12.9271`, Stage1=`1/8`, Aborted=`False`
- **Dev**: `10/24 (0.4167)` [instruction=0/6, logic=4/6, math=4/6, state=2/6]
- **Val**: `4/16 (0.2500)` [instruction=1/4, logic=1/4, math=1/4, state=1/4]
- **Resources**: total_elapsed=`123.899s`, peak_rss=`3961.66 MiB`
- **Decision**: `REJECTED` (`val_below_baseline (0.2500 < 0.3750)`)

### `exp20_1p5b_recurrent_l14_16_qk_best` — REJECTED
- **Timestamp**: `2026-12-14T18:36:42Z` | **Source**: `best` -> `D:\AIModelTestin_code\tracks\qwen1_5b\best_ckpt`
- **Transform**: `recurrent_depth_1p5b` | **Params**: `{"insert_layers": [14, 16], "substep_mode": "recurrent", "orig_scale": 0.68, "dup_scale": 0.4, "dup_sym_scale": 0.96, "dup_skew_scale": 1.05, "dup_qk_gain": 1.03, "max_shard_bytes": 1750000000, "max_rel_norm": 0.15}`
- **Hypothesis**: Recurrent 28->30L depth expansion at L14,L16 with sharper corrector QK (1.03) stacked onto best (combining Paradigm B on Paradigm A if exp17/18 promoted).
- **Gate / Metrics**: PPL=`13.1355`, Stage1=`3/8`, Aborted=`False`
- **Dev**: `6/24 (0.2500)` [instruction=1/6, logic=2/6, math=2/6, state=1/6]
- **Val**: `6/16 (0.3750)` [instruction=2/4, logic=2/4, math=2/4, state=0/4]
- **Resources**: total_elapsed=`129.07s`, peak_rss=`3961.76 MiB`
- **Decision**: `REJECTED` (`val_below_best (0.3750 < 0.5000)`)

