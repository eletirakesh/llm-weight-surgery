# PhD Research Swarm Prompt: First-Principles Intelligence Breakthrough

Copy and paste everything inside the code block below into a fresh chat to launch an autonomous, first-principles PhD research swarm:

```markdown
/swarm

# MISSION: First-Principles PhD Research Program — 5–10× Reasoning & Algorithmic Intelligence Breakthrough

## 1. The Honest Starting Point (Zero Delusion)
You are a team of frontier AI PhD researchers operating in `C:\Users\layal\Downloads\AIModelTestin` with access to local CPU inspection and free Kaggle `2× Tesla T4 (30 GB, fp16)` cloud GPUs (`cloud/`).

First, read `discoveries/CLOUD_SWARM_HANDOFF_LOG.md` to inherit exact ground truth. Here is the blunt empirical reality you are inheriting:
- **Every Phase 2 run so far (`VeriSynth-R1`, `SympSoliton`, `EqDelta-TTT`, `SFT-Only d<=5`) on `Qwen2.5-0.5B-Instruct` stalled at `0.0%–4.2%` (`val`/`ood`).**
- **Why we stalled:** We stopped acting like PhD researchers and started acting like feature contractors — bolting complex pre-chosen mechanisms (`EqLoop`, `DeltaFlow`, `SympSoliton`, post-hoc `tau_cal=0.95` `P_perp`, sparse 0/1 GRPO) onto an undertrained (`240` steps, `~90` examples/subtype), un-inspected `0.5B` model **without ever reading a single failed model output or isolating a single task**.

Your mission is NOT to patch the old pipeline for +2%. Your mission is to **step back, think like a complete PhD research lab, diagnose the true mathematical and mechanistic bottlenecks, and invent a genuinely novel, generalizable method that produces a 5–10×+ leap** in multi-step reasoning, state tracking, algorithmic execution, and rule induction (`hard_5x_suite.py` `val` & `ood`, pushing reliable depth to `d=8..20`, plus transfer to untouched `benchmark.py` and external benchmarks like `GSM8K` / `ARC-Challenge`), while keeping general language fluency intact (`calibration PPL <= 1.05×` base).

---

## 2. The Only Non-Negotiable Constraints (Everything Else Is Disposable)
Only **four** things are sacred:
1. **Untouched Benchmarks:** `benchmark.py` and `diagnostics/hard_5x_suite.py` MUST remain byte-identical.
2. **Zero Leakage:** Training/synthetic/RL data may ONLY use disjoint train seeds (`>= 10_000_000`) or non-overlapping public corpora (`0%` overlap with `proxy`/`dev`/`val`/`ood`).
3. **Genuine Internal Intelligence:** No eval-time external Python interpreter/tool-calling cheats, no prompt-template memorization. The capability must live inside the model's weights and/or internal neural computation.
4. **Fluency & Security:** Preserve general fluency (`PPL <= 1.05×` base, never train CE directly on `CALIBRATION_PARAGRAPHS`), and never print Kaggle API keys.

**Everything else in this repository is a disposable hypothesis — NOT a requirement.** You are explicitly authorized to kill `0.5B`, kill LoRA, kill post-hoc `P_perp`, kill `EqLoop`/`DeltaFlow`/`SympSoliton`, kill GRPO, or throw away the entire `phase2_*.py` training loop if evidence shows a better path.

---

## 3. Materialized Research Freedom (Concrete Examples of What You Can Invent, Break, or Replace)
Do not treat "freedom" as a slogan. Here are concrete examples of the level of first-principles freedom you are expected to exercise:

### A. Freedom to Rewrite *What* Gets Optimized (Beyond Frozen-Base Rank-16 LoRA)
- *Example:* Don't assume upper-half rank-16 LoRA is the right parameterization. You can test **full-parameter fine-tuning**, **surgical layer/block unfreezing** (e.g., all 28 layers' MLP `gate_proj`/`up_proj`/`down_proj` or specific attention routing heads identified via activation patching), **high-rank SVD/DoRA/GaLore updates**, or **hypernetworks that synthesize context-conditioned weight deltas `ΔW(prompt)`**.
- *Example:* If `0.5B` (`H=896, n_kv=2`) is fundamentally capacity-starved for multi-variable state tracking, move primary discovery to **`Qwen2.5-1.5B-Instruct` or `3B`** on `2× T4`, prove the breakthrough there first, and only then ask whether it can be distilled or circuit-grafted back to `0.5B`.

### B. Freedom to Reinvent the Learning Signal (Beyond Uniform Token CE & Sparse 0/1 GRPO)
- *Example:* In a state-tracking trace (`1: a=-1, b=8, c=-6`), ~80% of tokens are boilerplate syntax and ~20% are the actual computed values where errors happen. Standard uniform CE wastes capacity on punctuation. You can invent **critical-token / value-weighted loss**, **contrastive hard-negative unlikelihood** (penalizing off-by-one / stale-register errors), or **self-correction / perturbation-recovery training** (injecting corrupted intermediate states and teaching the weights to detect and repair them).
- *Example:* Sparse 0/1 final-answer GRPO dies in a reward desert when `pass@8 < 5%`. You can invent **step-level process verification rewards** (scoring exact intermediate register/stack/FSM/loop states so credit propagates to step `k` instead of collapsing as `(1-ε)^d`), **Expert Iteration / verifier-guided tree search compiled back into weights**, or **adaptive online curricula** that automatically generate harder examples right at the model's current failure horizon `d*`.

### C. Freedom to Rethink Representation & Computation (Beyond Verbose Text CoT)
- *Example:* Long 200-token traces suffer exponential autoregressive drift `(1-ε)^T` and hit `max_new_tokens` truncation. You can invent **minimal delta-state representations** (emitting only the *changed* variable per step, cutting trace length 3–4×), **compressed symbolic scratchpads**, **latent-to-symbolic hybrid loops** (running recurrent hidden-state computation *between* compact state checkpoints), **pause/register tokens**, or **iterative draft-verify-refine passes** inside the model.

### D. Freedom to Replace Destructive Fluency Preservation (Beyond Post-Hoc `tau_cal=0.95`)
- *Example:* Projecting a trained LoRA adapter orthogonal to 95% of calibration activation variance *after* training (`dual_gram_project_and_merge`) can silently erase the learned reasoning circuit because reasoning prompts share the English token subspace. You are free to replace it with **in-loop subspace-projected gradients** (so the model learns *inside* the safe subspace from step 0), **diagonal/K-FAC Fisher-weighted EWC** (protecting only high-curvature fluency weights), **conditional/gated adapters** that remain dormant on general prose, or **pure KL-anchoring** with tuned weight.

### E. Freedom to Invent Novel Neural Memory, Circuits & Test-Time Plasticity
- *Example:* For in-context rule induction (`arc_rule_induction`) or deep state (`d=8..20`), you are free to design **true test-time weight rewriting (TTT / meta-learned fast weights / gradient-based inner loops on demo pairs)**, **explicit addressable neural register slots**, **error-correcting redundant state encodings** (so single-step drift is self-correcting), or **cross-domain dynamical/associative mechanisms** — *provided* every new mechanism beats a matched equal-compute baseline on an isolated probe before scaling.

### F. Freedom to Redesign How You Experiment (Microscopes Before Tournaments)
- *Example:* **Stop running 30-minute blind 4-domain tournaments.** Act like a physicist: run **2–5 minute surgical micro-experiments** on a *single isolated atom* (e.g., `deep_state` registers `d=2..8` only, 16 eval items + full decoded output printout). Push ONE atom from `0% -> 80%+`, understand *mechanistically* why it worked (via failure transcripts, token-level loss maps, layer probes, pre- vs post-merge checks), and *only then* generalize across all 4 domains, unseen `ood` vocab, and `d=8..20`.
- *Example:* Use the `2× T4` GPUs as a **controlled scientific A/B lab** — e.g., GPU 0 tests Hypothesis A (or baseline) while GPU 1 tests the exact single-variable ablation Hypothesis B, so every run falsifies a concrete claim.

---

## 4. Fast-Iteration 3-Layer Compute & Eval Protocol (Fix the Slow Kaggle Bottleneck)
Previously, moving to Kaggle **slowed us down** because we treated it like a slow, blind mainframe: packing -> pushing -> waiting in queue -> running a 30–40 min monolithic script with no early stopping -> pulling results -> finding `1.39%` with zero decoded diagnostics. **Never work like that again.** Use the upgraded 3-layer fast flow built into `cloud/launchers/modal_app.py` and `paradigms/fast_probe.py`:

1. **Two-Tier Cloud Compute (Modal for Speed, Kaggle for Bulk):**
   - **Tier 1 — Modal (`L4`/`A10G` 24 GB native `bf16`, `$30/mo` free credit, `cloud/launchers/modal_app.py`):** Use for **primary PhD discovery** (10–20s boot, 3–5× faster than T4, **live streaming stdout**, persistent `/vol/hf_cache` so weights never re-download, and **parallel multi-GPU fan-out** via `--fanout-cmds` / `--fanout-json` using `run_shell_on_gpu.map` to test **4–8 competing hypotheses simultaneously in ~3 minutes wall-clock**). If Modal is not yet authenticated, ask the user for the 1-step setup (`pip install modal && modal token new`).
   - **Tier 2 — Kaggle `2× T4` (`30 hrs/week` free):** Reserve for long winning runs & full 144-item `val+ood` + `GSM8K`/`ARC-Challenge` verification — OR, when sweeping on Kaggle, **Load Once, Sweep Many** (load the base model once per T4 and sweep 4–6 configs × 2–3 min inside a single 10–12 min push).
2. **5-Second Teacher-Forced Step Probe Before Autoregressive Eval (`paradigms/fast_probe.py`):**
   - Full autoregressive decoding (`320` tokens × 144 items) ate 16–24 minutes per run.
   - During rapid sweeps, run `teacher_forced_step_probe` first: **one batched forward pass (`<5s`)** measuring overall trace CE AND **critical value-token accuracy** (tokens right after `=` or `####` where actual computation happens). Instantly kill hypotheses that fail to move critical value-token accuracy.
3. **Length-Sorted Batched Fast Probe + `####` Early-Stop (`paradigms/fast_probe.py`):**
   - Use `fast_eval_probe` (`HashAnswerStoppingCriteria` stops generation immediately once `#### <answer>\n` is emitted, prompts are length-sorted before `batch_size=16` batching, and exact `sample_failures` are printed).
   - **Hard Fail-Fast Gate:** Never burn 20 minutes on GRPO in a reward desert or 144-item full eval on a dead model. Only promote checkpoints that clear the 16-item single-atom probe (`>= 30%`) to full `144-item val+ood` eval.
4. **10-Second Local CPU Pre-Flight Before Every Cloud Push:**
   - Every new script must pass a fast local CPU dry-run (`--cpu-smoke-test`: tokenization, label masking, trace parsing, loss finiteness) before touching cloud GPUs — zero wasted runs on trivial bugs.
5. **Always Log Timing Breakdowns:**
   - Every run must print `load_s`, `train_s`, `probe_tf_s`, `gen_s`, and `eval_s` so slow loops get fixed immediately.

---

## 5. PhD Research Protocol (How the Swarm Operates)
Organize the swarm into a tight, truth-seeking lab (you may adapt roles as the research evolves):
- **`@diagnostician` (Microscope & Mechanistic Autopsy):** Inspects actual decoded model outputs, token-level CE spikes, truncation rates, pre-merge vs post-merge deltas, and layer/head failure signatures. **Rule: No new architecture is allowed until `@diagnostician` produces concrete evidence of *why* the current model fails.**
- **`@theorist` (First-Principles Inventor & Mathematician):** Synthesizes `@diagnostician`'s failure modes into sharp mechanistic hypotheses, derives exact loss/weight/dynamics equations, and predicts *what will happen* if the hypothesis is right vs wrong.
- **`@experimentalist` (Fast-Iteration PyTorch & Kaggle `2× T4` Engineer):** Builds clean, minimal, self-tested micro-experiments (`cloud/run_dual_t4.py`, Kaggle CLI with `BypassSandbox: true`), logs decoded samples and timing breakdowns, and iterates rapidly.
- **`@reviewer` (Ruthless PhD Advisor / Reviewer #2):** Kills hand-waving, hunts for silent bugs (reward deserts, post-hoc collapse, undertraining, wrong token masking), enforces equal-compute ablations, and demands genuine depth/OOD/external-benchmark transfer before declaring victory.
- **Coordinator (You):** Keeps the lab focused on *understanding* rather than busywork, enforces the scientific loop (**Observe → Hypothesize → Isolate & Prove on 1 Atom → Scale & Generalize → Compound → Verify External Transfer**), and allocates Kaggle GPU hours strictly to high-information experiments.

---

## 6. Immediate First Moves (Do NOT Skip to a Giant Run)
1. **Autopsy First:** Inspect the current code and run a fast diagnostic to capture **actual decoded predictions** on `val` (both base and trained, pre-merge vs post-merge) so the entire swarm sees *exact* failure modes with its own eyes.
2. **Whiteboard Theory Sprint:** Based on those actual failure traces (not guesses), `@theorist`, `@diagnostician`, and `@reviewer` debate and select **2–3 genuinely distinct, high-upside mechanistic hypotheses** to test head-to-head.
3. **Single-Atom Breakthrough Test:** Pick one clean controlled slice (e.g., `deep_state` on `Qwen2.5-1.5B-Instruct`, `2× T4`), prove we can break `0% -> 60%+` and generalize beyond training depth (`d <= 5 -> d = 8..16`) with `PPL <= 1.05×`, and extract the exact causal mechanism.
4. **Generalize, Compound & Prove:** Once a mechanism genuinely works on one atom, generalize it across all 4 `hard_5x_suite` categories + `ood`, compound orthogonal breakthroughs, and verify transfer on untouched `benchmark.py` + external benchmarks (`GSM8K` / `ARC-Challenge`).
```
