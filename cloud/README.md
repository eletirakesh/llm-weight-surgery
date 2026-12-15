# Phase 0: Free Cloud GPU Audit & Execution Pipeline (`cloud/`)

This directory provides a reproducible, ToS-compliant, zero-path-fragility execution pipeline to break out of the local hardware bottleneck (`4 GB` RTX 3050 / CPU-only `i5-1235U`, `batch_size=1`, `20-min` burst caps, `477.89s` for `0.5B all` and `455.84s` for `1.5B val`).

---

## 1. Free Cloud GPU Tier Audit & Ranking

| Rank | Platform | Free GPU Hardware & VRAM | Free Quota / Limits | Automation / CLI | Persistence & Sync | Best Fit |
| :---: | --- | --- | --- | --- | --- | --- |
| **#1 (Primary)** | **Kaggle Notebooks** | `1× P100 (16 GB)` or `2× T4 (15 GB × 2 = 30 GB total)` | **30 hrs/week** GPU quota; **9–12 hr** max single session | **Headless CLI**: `kaggle kernels push` / `kaggle kernels output` | `/kaggle/working` output artifacts + Kaggle Datasets + HF Hub sync | Long RLVR/GRPO sweeps, `1.5B`/`3B` training, multi-seed runs |
| **#2 (Fallback)** | **Modal (Starter)** | `T4 (16 GB)`, `L4 (24 GB, native bf16)`, `A10G (24 GB, native bf16)` | **$30/month** free compute credit (`~$0.59/hr` T4, `~$0.80/hr` L4, `~$1.10/hr` A10G $\implies$ ~27–50 GPU-hrs/mo) | **Python-native CLI**: `modal run cloud/launchers/modal_app.py` | `modal.Volume` persistent storage + instant local return | Fast parallel fan-out, `L4`/`A10G` native `bf16` & `3B`/`7B` evals |
| **#3** | **Google Colab** | `1× T4 (16 GB)` (occasional `L4` on promos, rare) | Dynamic (~2–4 hrs/day, ~90 min idle timeout, **12 hr** max) | Interactive browser `.ipynb` (no official headless CLI on free tier) | Google Drive mount (`/content/drive`) + HF Hub sync | Interactive debugging, visual inspection, backup T4 runs |
| **#4** | **Lightning AI Studios** | `1× T4 (16 GB)` or `L4 (24 GB)` | **15–22 free GPU credits/month** (~15–20 T4 hrs) | Web Studio + SSH / `lightning` CLI | Persistent Studio filesystem | Persistent dev environment; lower monthly hours than Kaggle |
| **#5** | **HF Spaces ZeroGPU** | Shared `H200` / `A100` slices (up to `70 GB` VRAM) | Ephemeral **60–120s** per-call GPU duration; requires Gradio `@spaces.GPU` wrapper | Git push to HF Space | Ephemeral per-request; not for multi-hour training | Fast `3B`/`7B` inference/evals only; unsuitable for GRPO training |

### Recommendation & Tradeoffs

- **#1 Primary — Kaggle (`2× T4 30 GB` / `P100 16 GB`, 30 hrs/week):**
  - **Why #1:** Highest sustained free weekly compute (**120+ hrs/month** vs Modal's ~35 hrs/mo) and **fully scriptable headless CLI** (`kaggle kernels push` + `kaggle kernels status` + `kaggle kernels output`) that is 100% ToS-compliant without browser automation.
  - **Tradeoff:** T4 (`sm_75`) and P100 (`sm_60`) lack native `bf16` tensor cores — `run_cloud_job.py` automatically selects **`fp16`** on `sm < 8.0` for 2–4× tensor-core speedup, reserving `bf16` for Ampere/Ada (`L4`, `A10G`, `A100`).
- **#2 Fallback — Modal (`L4 24 GB` / `A10G 24 GB`, $30/mo credit):**
  - **Why #2:** Zero notebook friction, instant `modal run` from local terminal, native `bf16` + Flash/SDPA on `L4`/`A10G` (`24 GB` VRAM unlocks `3B` training and `7B` eval), and trivial `modal.Volume` step-checkpoint persistence.
  - **Tradeoff:** `$30/mo` credit caps sustained heavy sweeps (~37 hrs `L4` or ~27 hrs `A10G`/month), so reserve Modal for `L4`/`A10G` `bf16` runs, `3B`/`7B` scaling checks, and parallel fast-fail fan-outs, while running bulk `0.5B`/`1.5B` GRPO sweeps on Kaggle's 30 hrs/week.

---

## 2. Local Environment Audit (Observed)

Checked on `d:\AIModelTestin_code` via read-only inspection:
- **Local Python (`.venv`):** `torch 2.15.0+cpu` (`cuda: False`), `transformers 5.27.1`, `huggingface_hub 2.7.0`, `safetensors 0.8.0`, `kernels 0.19.1`, `psutil 7.2.2`, `scipy 1.18.1`, `sympy 1.14.0`, `PyYAML 6.0.4`.
- **Cloud CLIs:** `kaggle`, `modal`, `huggingface-cli`/`hf`, `gh`, `nvidia-smi` are **not installed** in the local environment/sandbox.
- **Local Baselines (`paradigm_ledger.md` Section 6.1):**
  - `Qwen2.5-0.5B-Instruct` (`all`, 216 items): `477.89s` (`8.0m`), `0/216` (`0.00%`), PPL `20.321109`
  - `Qwen2.5-1.5B-Instruct` (`val`, 72 items): `455.84s` (`7.6m`), `2/72` (`2.78%`), PPL `13.034295`

---

## 3. Architecture of `cloud/`

| File | Purpose |
| --- | --- |
| `cloud/pack_bundle.py` | Creates a clean, portable `.tar.gz` bundle containing `paradigms/`, `diagnostics/hard_5x_suite.py`, `diagnostics/gpu_guard.py`, `benchmark.py`, `config.py`, `transforms/`, and `cloud/`, excluding `.venv/`, `models/`, `tmp_ckpt/`, `best_ckpt/`, `__pycache__/`, and large weights. |
| `cloud/run_cloud_job.py` | Unified cloud runner: auto-detects GPU VRAM (`4 GB` / `16 GB` / `24–30 GB+`) and compute capability (`sm >= 8.0` -> `bf16`, else `fp16`), configures batched generation (`batch_size=8..32`), parallel GRPO (`G=8..16`), SDPA/Flash attention, step-level resumable checkpoint sync, and a 2-minute smoke benchmark comparing cloud vs local timing. |
| `cloud/launchers/kaggle/` | `kernel-metadata.json`, `kaggle_runner.py`, and `push_kaggle.py` for headless `kaggle kernels push` execution (`2× T4` / `P100`). |
| `cloud/launchers/modal_app.py` | Serverless Modal app (`T4` / `L4` / `A10G`) with `modal.Volume` checkpoint persistence and parallel smoke/eval entrypoints. |
| `cloud/launchers/colab_runner.ipynb` | Ready-to-run Google Colab notebook (`T4 16 GB`) with Drive/HF checkpoint sync and 2-minute smoke benchmark. |

---

## 4. Quick Verification (Local CPU Dry-Run & Self-Tests)

```powershell
# 1. Verify bundle packer (creates dry-run bundle and checks integrity)
.\.venv\Scripts\python.exe cloud/pack_bundle.py --self-test

# 2. Verify unified cloud runner (VRAM profiles, precision, batch/GRPO sizing, checkpoint sync, smoke dry-run)
.\.venv\Scripts\python.exe cloud/run_cloud_job.py --self-test
```

---

## 5. Single-Step User Authentication Required for Live Cloud Execution

No credentials exist locally, and this pipeline never bypasses or fakes authentication. To go live on **#1 Kaggle** or **#2 Modal**, complete **one** of the following single setup steps on your machine:

### Option A — Kaggle (#1 Primary, 30 hrs/week `2× T4` / `P100`)
1. Install CLI & place your Kaggle API token (`https://www.kaggle.com/settings` -> **Create New Token** -> save to `%USERPROFILE%\.kaggle\kaggle.json`):
   ```powershell
   pip install kaggle
   ```
2. Package & push the 2-minute smoke benchmark:
   ```powershell
   python cloud/pack_bundle.py --out cloud/dist/code_bundle.tar.gz
   python cloud/launchers/kaggle/push_kaggle.py --username <YOUR_KAGGLE_USERNAME> --push
   ```

### Option B — Modal (#2 Fallback, $30/mo `L4` / `A10G` / `T4`)
1. Install Modal & authenticate once in browser:
   ```powershell
   pip install modal
   modal token new
   ```
2. Run the 2-minute smoke benchmark on an `L4 (24 GB)`:
   ```powershell
   modal run cloud/launchers/modal_app.py --smoke-benchmark --gpu L4
   ```

### Option C — Google Colab (#3 Backup, `T4 16 GB`)
1. Open `cloud/launchers/colab_runner.ipynb` in Google Colab, select **Runtime -> Change runtime type -> T4 GPU**, and run all cells.
