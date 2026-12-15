# Phase 3 Resume Playbook & Copy-Paste Prompt

> **Status at Pause (2026-12-15):** Phase 1 & Phase 2 (Baselines + 4 Serialized `0.5B` GPU Fast-Fail Proxies) are complete, verified, and logged in `paradigm_ledger.md`. GPU is idle (`46°C`, `174 MiB` VRAM, no active locks). `benchmark.py` is untouched (`SHA256=34D003A4...226`).

---

## 1. Fresh-PC Bootstrap (After Unzipping `AIModelTestin_5x_phase3_transfer.zip`)

*(The transfer zip excludes `.venv/`, `models/`, `best_ckpt/`, `tracks/qwen1_5b/best_ckpt/`, `diagnostics/second_order_base.pt`, `__pycache__/`, and prior `.zip` files so it stays tiny and portable.)*

1. **Create `.venv` (Python 3.11+) & Install Packages:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu126
   .\.venv\Scripts\pip.exe install transformers==5.27.1 safetensors huggingface_hub numpy scipy psutil
   ```
   *(Adjust `cu126` if your new PC uses a newer/different CUDA driver or GPU.)*

2. **Download Base Models (`models/base` & `models/base_1.5b`):**
   ```powershell
   $env:HF_HUB_DISABLE_XET = "1"
   .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/base'); snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', local_dir='models/base_1.5b'); snapshot_download('Qwen/Qwen2.5-0.5B', local_dir='models/secondary/base_pretrain')"
   ```

3. **Verify Guards & Benchmark Suite on CPU:**
   ```powershell
   .\.venv\Scripts\python.exe diagnostics/gpu_guard.py --self-test
   .\.venv\Scripts\python.exe diagnostics/hard_5x_suite.py --self-test
   .\.venv\Scripts\python.exe paradigms/common.py --self-test
   ```

---

## 2. Verified Phase 1 & Phase 2 Results on Disk

- **Guards & Benchmarks:** `diagnostics/gpu_guard.py`, `diagnostics/hard_5x_suite.py` (`proxy=25, dev=72, val=72, ood=72`; `0%` overlap; `<= 5%` PPL retention gate), `diagnostics/phase1_autopsy.md`, `paradigm_ledger.md` (Section 6).
- **Recalibrated Phase 2A Baselines:**
  - `Qwen2.5-0.5B-Instruct` (`diagnostics/hard5x_base_0p5b.json`): `0/216 (0.00%)`, `PPL = 20.321109`, `peak_reserved = 1.2559 GiB` (`smi = 1.5234 GiB`).
  - `Qwen2.5-1.5B-Instruct` `val` (`diagnostics/hard5x_base_1p5b_val.json`): `2/72 (2.78%)` (`d=1: 1/3`, `d=2: 1/12`, `d>=3: 0/57`), `PPL = 13.034295`, `peak_reserved = 3.2227 GiB` (`smi = 3.5010 GiB`).
- **Phase 2B `0.5B` Fast-Fail Proxies (`paradigms/` & `diagnostics/proxy_results/`):**
  - **Track A (`DeltaFlow`)** — `KILL`: `0/72 (0.00%)`, `PPL = 20.5205 (+0.98%)`, `5.82m`. Direct `"#### <ans>"` supervision without step unrolling gave loops only 1 token pass.
  - **Track B (`EqLoop`)** — `KILL`: `K=1: 1/37 (2.70%)` -> `K=12: 2/37 (5.41%)` (`99.58%` monotonic contraction, `contraction = 0.1495`), `PPL = 20.6272 (+1.51%)`, `13.11m`. Contractive latent recurrence worked cleanly, but direct-answer MLE lacked multi-step supervision.
  - **Track C (`VeriSynth-NS`)** — `KILL`: `val = 1/72 (1.39%)`, `ood = 0/72 (0.00%)`, `PPL = 20.2930 (-0.14%)`, `max_ortho_res = 8.26e-7`, `29.26m`. $A_l P_\perp$ consolidation preserved fluency, and GRPO cured premature `####`, but `0%` zero-shot `pass@6` starved GRPO (`std_r = 0`).
  - **Track D (`ThermoDiff`)** — `PERMANENT KILL`: `S=1: 5.71%` -> `S=12: 2.86%` (`+0.0 pts` vs future-masked ablation), `5.25m`.

---

## 3. Copy-Paste Prompt to Resume Phase 3 on Your New PC

```text
Continue the 5–10x Intelligence Breakthrough project in this workspace (Python .venv: .\.venv\Scripts\python.exe) from Phase 3. Do NOT repeat Phase 1 or Phase 2.

First inspect hardware (`nvidia-smi` for GPU VRAM/temp & adjust gpu_guard limits if on a larger GPU, or keep <= 3.6 GB / <= 80°C if on 4 GB) and read:
1. paradigm_ledger.md (Section 6: Phase 2A baselines, Phase 2B 0.5B kills, and Phase 3 autopsy)
2. discoveries/PHASE3_RESUME_PROMPT.md
3. paradigms/common.py, diagnostics/gpu_guard.py, and diagnostics/hard_5x_suite.py (keep benchmark.py untouched!)

Non-Negotiable Anti-Cheat & Safety Rules:
- Single-GPU lock (diagnostics/gpu_guard.py), thermal watchdog, and strict <= 20 min burst per proxy run (reserve ~480s for val-only 72-item eval inside the 20m cap; run ood separately or only on advancing winners).
- Training/SFT/RL must ONLY use strictly disjoint train seeds (>= 10_000_000) — zero overlap with proxy/dev/val/ood.
- Any advancing 0.5B candidate must achieve >= 25%–50%+ on held-out val AND unseen-vocab ood (>= 9x–18x over unmodified 1.5B's 2.78%), push Max Reliably Solved Depth Horizon to d >= 8–20 (beyond shallow SFT depths), keep calibration PPL <= 1.05x (<= 21.3372 on 0.5B), and pass ablations against SFT-only.

Execute Phase 3 Breakthrough Tracks:
1. Track E (VeriSynth-R1: Shallow Trace Priming -> Length-Generalizing GRPO -> Fast Dual-Gram A_l P_perp):
   - Stage 1 (~120 steps): SFT rank-16 LoRA + calibration KL on shallow disjoint train seeds ONLY (d <= 5) using compact deterministic execution traces (~5-9 tok/step so d=20 fits inside 320 tokens) to lift pass@6 > 0%.
   - Stage 2 (~80-100 steps): Curriculum GRPO (G=6, d=2..6 -> d=6..14) with exact verifier + compact-trace reward + calibration_kl_loss.
   - Stage 3 (~1s): Compute P_perp using the N_cal x N_cal dual Gram (X X^T, ~3 MB) instead of 4864x4864 eigh, mapping U_k = X^T V_k Sigma_k^{-1}.
   - Mandatory Ablation: Compare SFT-only (d<=5) vs SFT+GRPO+P_perp on unseen depths d=8..20 (val), unseen-vocab ood, and untouched benchmark.py.
2. Track F (TTT-FastLoRA + EqLoop/DeltaFlow CoT Integration):
   - F1: Per-query Test-Time Training (3-5 inner LoRA steps on each prompt's 4 ARC examples before predicting Query, resetting weights per item; optionally meta-learn init/LRs via FOMAML on disjoint train seeds).
   - F2: Combine trace priming with DeltaFlow (fp32 M_t) or EqLoop (K=8..12) to push depth d=12..20 accuracy.
3. Track G (1.5B Scale Transfer): Transfer winning Phase 3 paradigm to Qwen2.5-1.5B-Instruct (using paradigms/common/ledger Path 2 int4 base or MeZO/CPU-offloaded AdamW if on 4 GB VRAM, or native bf16 if the new GPU has >= 8 GB VRAM) and verify >= 5x capability / depth-horizon leap and <= 5% PPL regression, then write discoveries/BREAKTHROUGH_<name>.md.

/swarm
```
