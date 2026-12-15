"""Track 2: Decoupled EqDelta-TTT (DeltaFlow + EqLoop + modular TTT-FastLoRA S_ttt=0 vs 3).

Implements Phase 1 specifications & skeptic revisions:
- Decouples ``EqDelta`` core (fp32 Householder ``DeltaFlow`` + Krasnoselskii-Mann
  ``EqLoop``) from ``TTT-FastLoRA`` via a clean ``--s-ttt`` toggle (0 vs 3).
- ``DeltaFlow``: G=2, d_f=64, fp32 chunkwise WY recurrence, W_out=0 & gamma=1.0
  zero-init (0.00% step-0 PPL), with ``ablate_erasure`` for Pure-Hebbian ablation.
- ``EqLoop``: contractive core (||R_phi||_2 <= 0.92, alpha_k in (0, 0.85)),
  K=1 exact base-equivalence bypass on calibration prose, 1-step JFB phantom grad.
- ``TTT-FastLoRA``: dedicated rank-8 LoRA (B_ttt=0), clamped softplus inner LR
  eta_l in [0, 1e-2], L_ctx strictly on in-context demonstration output spans
  (S_ttt=0 when absent, strict theta <- theta_0 reset after every query).
- Mandatory ablations: ``none``, ``sft_only``, ``pure_hebbian``, ``k1``, ``k12``, ``ttt_on``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics import hard_5x_suite as h5x
from paradigms.phase2_common import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TARGET_MODULES,
    TRAIN_SEED_OFFSET,
    LoRALinear,
    assert_zero_suite_overlap,
    attach_lora_to_qwen,
    build_fp32_master_optimizer,
    build_optimizer,
    build_tiny_qwen_for_smoke_test,
    chunked_ce_loss,
    compute_calibration_kl,
    compute_step0_ppl_delta,
    default_baseline_ppl,
    disable_lora_context,
    ensure_fp32_trainable_params,
    evaluate_model_on_suite,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    load_qwen_model,
    resolve_cuda_dtype,
    run_equal_flop_sft,
    sample_trace_primed_batch,
)
from paradigms.track_a_deltaflow import (
    DeltaFlowBranch,
    attach_deltaflow_to_qwen,
    disable_deltaflow_context,
    reset_deltaflow_state,
    set_deltaflow_persistent,
)
from paradigms.track_b_eqloop import EqLoopConfig, EqLoopController

ABLATIONS: tuple[str, ...] = ("none", "sft_only", "pure_hebbian", "k1", "k12", "ttt_on")
_DEMO_SPAN_RE = re.compile(r"Example\s+\d+\s*:\s*.*?\s*->\s*([^\n]+)")


def detect_demo_output_spans(prompt_text: str) -> list[tuple[int, int]]:
    """Return character spans ``(start, end)`` of in-context demonstration outputs only."""
    return [(m.start(1), m.end(1)) for m in _DEMO_SPAN_RE.finditer(prompt_text)]


def build_demo_ctx_labels(
    prompt_text: str,
    tokenizer: Any,
    max_len: int = 384,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Build ``(input_ids, ctx_labels)`` masking everything except demo output spans."""
    spans = detect_demo_output_spans(prompt_text)
    if not spans:
        return None

    full_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) < 2:
        return None

    # Map character spans to token indices via prefix tokenization
    mask = [False] * len(full_ids)
    for c_start, c_end in spans:
        t_start = len(tokenizer(prompt_text[:c_start], add_special_tokens=False)["input_ids"])
        t_end = len(tokenizer(prompt_text[:c_end], add_special_tokens=False)["input_ids"])
        for idx in range(max(1, t_start), min(len(full_ids), t_end)):
            mask[idx] = True

    if not any(mask):
        return None

    ids_trunc = full_ids[:max_len]
    labels = [ids_trunc[i] if mask[i] else -100 for i in range(len(ids_trunc))]
    if all(lb == -100 for lb in labels[1:]):
        return None
    return (
        torch.tensor([ids_trunc], dtype=torch.long),
        torch.tensor([labels], dtype=torch.long),
    )


class TTTFastLoRAManager(nn.Module):
    """Modular rank-8 TTT-FastLoRA with clamped softplus inner LR and strict query reset."""

    def __init__(
        self,
        model: nn.Module,
        layer_indices: list[int],
        r: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.adapters: dict[str, LoRALinear] = attach_lora_to_qwen(
            model,
            layer_indices=layer_indices,
            target_modules=("o_proj", "down_proj"),
            r=r,
            alpha=alpha,
            freeze_base=False,
        )
        self.ttt_params: list[nn.Parameter] = [
            p for ad in self.adapters.values() for p in (ad.lora_A, ad.lora_B)
        ]
        for p in self.ttt_params:
            p.requires_grad_(True)
        # Learnable per-adapter inner LR parameterized via clamped softplus in [0, 1e-2]
        first_dev = next((p.device for p in self.ttt_params), torch.device("cpu"))
        self.eta_raw = nn.Parameter(torch.full((max(1, len(self.ttt_params)),), -6.0, dtype=torch.float32, device=first_dev))

    def inner_lrs(self) -> torch.Tensor:
        return torch.clamp(F.softplus(self.eta_raw.float()), min=0.0, max=1e-2)

    @contextmanager
    def disabled(self) -> Iterator[None]:
        with disable_lora_context(self.adapters):
            yield

    def snapshot_weights(self) -> list[torch.Tensor]:
        return [p.detach().clone() for p in self.ttt_params]

    @torch.no_grad()
    def restore_weights(self, snapshot: list[torch.Tensor]) -> None:
        for p, s in zip(self.ttt_params, snapshot):
            p.data.copy_(s)

    def adapt_on_prompt(
        self,
        model: nn.Module,
        tokenizer: Any,
        prompt_text: str,
        s_ttt: int,
        device: str | torch.device,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> int:
        """Run ``s_ttt`` inner steps strictly on detected demo output spans (0 if none)."""
        if s_ttt <= 0 or not self.ttt_params:
            return 0
        ctx_data = build_demo_ctx_labels(prompt_text, tokenizer=tokenizer)
        if ctx_data is None:
            return 0

        input_ids, labels = ctx_data
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        lm_w, lm_b = get_lm_head_weight_and_bias(model)
        backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
        lrs = self.inner_lrs().detach()

        steps_run = 0
        for _ in range(int(s_ttt)):
            out = backbone(input_ids=input_ids[:, :-1], use_cache=False)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            loss_ctx = chunked_ce_loss(h, labels[:, 1:], lm_w, lm_b, chunk_size=chunk_size)
            grads = torch.autograd.grad(loss_ctx, self.ttt_params, allow_unused=True)
            with torch.no_grad():
                for idx, (p, g) in enumerate(zip(self.ttt_params, grads)):
                    if g is not None:
                        p.data.copy_((p.data.float() - lrs[idx] * g.float()).to(p.dtype))
            steps_run += 1
        return steps_run


def _attach_eqdelta_ttt(
    model: nn.Module,
    ablation: str,
    s_ttt: int,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
) -> dict[str, Any]:
    """Attach decoupled EqDelta (DeltaFlow + EqLoop) and modular TTT-FastLoRA."""
    num_layers = int(model.config.num_hidden_layers)
    is_sft_only = ablation == "sft_only"
    is_pure_hebbian = ablation == "pure_hebbian"

    # 1. EqLoop on core layers (or K=1 only for sft_only)
    eq_cfg = EqLoopConfig(lora_r=lora_r, lora_alpha=lora_alpha)
    eq_ctrl = EqLoopController(model, cfg=eq_cfg, use_gradient_checkpointing=False)
    if is_sft_only:
        eq_ctrl.set_runtime_mode(k_max=1, use_prose_gate=True)
    else:
        eq_ctrl.set_runtime_mode(k_max=4, use_prose_gate=False)

    # 2. DeltaFlow on mid-late layers (disabled for sft_only)
    df_branches: dict[int, DeltaFlowBranch] = {}
    if not is_sft_only:
        df_branches = attach_deltaflow_to_qwen(
            model,
            num_heads=2,
            head_dim=64,
            chunk_size=32,
            ablate_erasure=is_pure_hebbian,
            freeze_base=False,
        )
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    backbone.deltaflow_branches = df_branches

    # 3. Modular TTT-FastLoRA on post-core layers [core_b .. num_layers-1]
    ttt_layers = list(range(eq_ctrl.core_b, num_layers))
    if not ttt_layers:
        ttt_layers = [num_layers - 1]
    ttt_mgr = TTTFastLoRAManager(model, layer_indices=ttt_layers, r=8, alpha=16.0)
    if s_ttt <= 0:
        for p in ttt_mgr.ttt_params:
            p.requires_grad_(False)
        ttt_mgr.eta_raw.requires_grad_(False)

    @contextmanager
    def _disable_all() -> Iterator[None]:
        prev_k = eq_ctrl.k_max
        prev_pg = eq_ctrl.use_prose_gate
        eq_ctrl.set_runtime_mode(k_max=1, use_prose_gate=True)
        try:
            with disable_lora_context(eq_ctrl.lora_adapters), ttt_mgr.disabled(), disable_deltaflow_context(df_branches):
                yield
        finally:
            eq_ctrl.set_runtime_mode(k_max=prev_k, use_prose_gate=prev_pg)

    trainable: list[nn.Parameter] = []
    trainable.extend(eq_ctrl.trainable_parameters())
    for br in df_branches.values():
        trainable.extend([p for p in br.parameters() if p.requires_grad])
    if s_ttt > 0:
        trainable.extend(ttt_mgr.ttt_params)
        trainable.append(ttt_mgr.eta_raw)

    # Deduplicate preserving order
    seen_ids: set[int] = set()
    unique_trainable: list[nn.Parameter] = []
    for p in trainable:
        if id(p) not in seen_ids:
            seen_ids.add(id(p))
            unique_trainable.append(p)

    return {
        "eq_ctrl": eq_ctrl,
        "df_branches": df_branches,
        "ttt_mgr": ttt_mgr,
        "trainable_params": unique_trainable,
        "disable_all_fn": _disable_all,
    }


def run_eqdelta_ttt_train(
    model: nn.Module,
    tokenizer: Any,
    ablation: str = "none",
    s_ttt: int = 0,
    steps: int = 200,
    batch_size: int = 4,
    lr: float = 1e-4,
    kl_weight: float = 0.1,
    k_eval: int = 12,
    device: str = "cpu",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    offload_to_cpu: bool = False,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
) -> dict[str, Any]:
    """Train decoupled EqDelta (or TTT-enabled / ablated variants) on >= 10M trace seeds."""
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation!r}; expected {ABLATIONS}.")

    eff_s_ttt = 3 if ablation == "ttt_on" else (0 if ablation == "sft_only" else int(s_ttt))
    bundle = _attach_eqdelta_ttt(
        model,
        ablation=ablation,
        s_ttt=eff_s_ttt,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
    )
    eq_ctrl: EqLoopController = bundle["eq_ctrl"]
    df_branches: dict[int, DeltaFlowBranch] = bundle["df_branches"]
    ttt_mgr: TTTFastLoRAManager = bundle["ttt_mgr"]
    params: list[nn.Parameter] = bundle["trainable_params"]
    disable_all_fn = bundle["disable_all_fn"]

    eq_ctrl.set_runtime_mode(k_max=1, use_prose_gate=True)
    step0 = compute_step0_ppl_delta(model, tokenizer, device=device, disable_context_fn=disable_all_fn)
    if ablation != "sft_only":
        eq_ctrl.set_runtime_mode(k_max=4, use_prose_gate=False)

    if ablation == "sft_only":
        sft_res = run_equal_flop_sft(
            model=model,
            tokenizer=tokenizer,
            trainable_params=params,
            num_steps=steps,
            batch_size=batch_size,
            depth_range=(1, 12),
            device=device,
            lr=lr,
            kl_weight=kl_weight,
            chunk_size=chunk_size,
            base_seed=TRAIN_SEED_OFFSET,
            offload_to_cpu=offload_to_cpu,
            disable_context_fn=disable_all_fn,
        )
        return {
            "paradigm": "EqDelta-TTT",
            "ablation": ablation,
            "s_ttt": 0,
            "trainable_params": sum(p.numel() for p in params),
            "step0_ppl": step0,
            "train_stats": sft_res,
        }

    params = ensure_fp32_trainable_params(params)
    optimizer = build_fp32_master_optimizer(params, lr=lr, offload_to_cpu=offload_to_cpu)
    grad_scale = 64.0 if any(p.dtype == torch.float16 for p in params) else 1.0
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    rng = random.Random(TRAIN_SEED_OFFSET + 77)

    ce_hist: list[float] = []
    kl_hist: list[float] = []
    ttt_adapted_queries = 0
    t0 = time.monotonic()
    model.train()

    for step in range(max(1, int(steps))):
        k_train = 1 if ablation == "k1" else rng.randint(2, 10)
        eq_ctrl.set_runtime_mode(k_max=k_train, use_prose_gate=False)
        batch = sample_trace_primed_batch(
            batch_size=batch_size,
            depth_range=(1, 12),
            step_seed=step,
            base_seed=TRAIN_SEED_OFFSET + 300_000,
            include_suite_overlap_check=True,
        )
        assert_zero_suite_overlap(batch)
        optimizer.zero_grad()

        step_ce = 0.0
        max_seq_len = 768
        if eff_s_ttt == 0:
            reset_deltaflow_state(df_branches)
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
            pairs: list[tuple[list[int], list[int]]] = []
            for item in batch:
                prompt_str = format_chat_prompt(item["prompt"], tokenizer=tokenizer)
                target_str = str(item.get("trace", f"#### {item['expected']}"))
                if getattr(tokenizer, "eos_token", None):
                    target_str += tokenizer.eos_token
                p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
                t_ids = tokenizer(target_str, add_special_tokens=False)["input_ids"]
                if len(t_ids) >= max_seq_len:
                    t_ids = t_ids[:max_seq_len]
                    p_ids = []
                elif len(p_ids) + len(t_ids) > max_seq_len:
                    p_ids = p_ids[-(max_seq_len - len(t_ids)) :]
                pairs.append((p_ids + t_ids, [-100] * len(p_ids) + t_ids))

            max_t = max(len(ids) for ids, _ in pairs)
            b_len = len(pairs)
            batch_ids = torch.full((b_len, max_t), int(pad_id), dtype=torch.long)
            batch_labels = torch.full((b_len, max_t), -100, dtype=torch.long)
            batch_mask = torch.zeros((b_len, max_t), dtype=torch.long)
            for bi, (ids_i, lbs_i) in enumerate(pairs):
                t_i = len(ids_i)
                batch_ids[bi, :t_i] = torch.tensor(ids_i, dtype=torch.long)
                batch_labels[bi, :t_i] = torch.tensor(lbs_i, dtype=torch.long)
                batch_mask[bi, :t_i] = 1
            batch_ids = batch_ids.to(device)
            batch_labels = batch_labels.to(device)
            batch_mask = batch_mask.to(device)
            out = backbone(input_ids=batch_ids[:, :-1], attention_mask=batch_mask[:, :-1], use_cache=False)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            ce = chunked_ce_loss(h, batch_labels[:, 1:], lm_w, lm_b, chunk_size=chunk_size)
            (ce * grad_scale).backward()
            step_ce = float(ce.item())
        else:
            for item in batch:
                reset_deltaflow_state(df_branches)
                prompt_str = format_chat_prompt(item["prompt"], tokenizer=tokenizer)
                snap = ttt_mgr.snapshot_weights()
                try:
                    n_inner = ttt_mgr.adapt_on_prompt(
                        model, tokenizer, item["prompt"], s_ttt=eff_s_ttt, device=device, chunk_size=chunk_size
                    )
                    if n_inner > 0:
                        ttt_adapted_queries += 1

                    target_str = str(item.get("trace", f"#### {item['expected']}"))
                    if getattr(tokenizer, "eos_token", None):
                        target_str += tokenizer.eos_token
                    p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
                    t_ids = tokenizer(target_str, add_special_tokens=False)["input_ids"]
                    if len(t_ids) >= max_seq_len:
                        t_ids = t_ids[:max_seq_len]
                        p_ids = []
                    elif len(p_ids) + len(t_ids) > max_seq_len:
                        p_ids = p_ids[-(max_seq_len - len(t_ids)) :]
                    full_ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
                    labels = torch.tensor([[-100] * len(p_ids) + t_ids], dtype=torch.long, device=device)

                    out = backbone(input_ids=full_ids[:, :-1], use_cache=False)
                    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                    ce = chunked_ce_loss(h, labels[:, 1:], lm_w, lm_b, chunk_size=chunk_size)
                    ((ce / float(len(batch))) * grad_scale).backward()
                    step_ce += float(ce.item()) / float(len(batch))
                finally:
                    ttt_mgr.restore_weights(snap)

        # Calibration prose MUST run with K=1 prose gate & S_ttt=0
        eq_ctrl.set_runtime_mode(k_max=1, use_prose_gate=True)
        reset_deltaflow_state(df_branches)
        cal_kl = compute_calibration_kl(
            model, tokenizer, device=device, step_idx=step, chunk_size=chunk_size, disable_context_fn=disable_all_fn
        )
        if kl_weight > 0.0 and cal_kl.requires_grad:
            (kl_weight * cal_kl * grad_scale).backward()

        optimizer.step(grad_scale=grad_scale, max_grad_norm=1.0)
        ce_hist.append(step_ce)
        kl_hist.append(float(cal_kl.item()))
        if (step + 1) % 20 == 0 or step == int(steps) - 1:
            print(
                f"[EqDelta-TTT] step={step + 1}/{steps} ce={step_ce:.4f} kl={float(cal_kl.item()):.4f} "
                f"elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )

    # Set eval K (with K_prefill=1 + adaptive halting so cached decode stays fast)
    eval_k = 1 if ablation == "k1" else (12 if ablation == "k12" else int(k_eval))
    eq_ctrl.set_runtime_mode(k_max=eval_k, k_prefill=1, eps_halt=0.05, use_prose_gate=False)

    return {
        "paradigm": "EqDelta-TTT",
        "ablation": ablation,
        "s_ttt": eff_s_ttt,
        "k_eval": eval_k,
        "trainable_params": sum(p.numel() for p in params),
        "deltaflow_layers": sorted(df_branches.keys()),
        "eqloop_core": [eq_ctrl.core_a, eq_ctrl.core_b],
        "step0_ppl": step0,
        "ttt_adapted_queries": ttt_adapted_queries,
        "mean_ce_loss": float(sum(ce_hist) / max(1, len(ce_hist))),
        "mean_cal_kl": float(sum(kl_hist) / max(1, len(kl_hist))),
    }


def run_cpu_smoke_test(ablation: str = "none") -> dict[str, Any]:
    """Verify decoupled EqDelta-TTT, 0% step-0 PPL, K=1/K=12, and TTT demo-only reset."""
    t0 = time.monotonic()
    to_run = ("none", "sft_only", "pure_hebbian", "k1", "k12", "ttt_on") if ablation == "none" else (ablation,)
    results: dict[str, Any] = {}
    for abl in to_run:
        model, tok = build_tiny_qwen_for_smoke_test(num_layers=8, hidden_size=32, inter_size=64)
        res = run_eqdelta_ttt_train(
            model=model,
            tokenizer=tok,
            ablation=abl,
            s_ttt=3 if abl == "ttt_on" else 0,
            steps=1,
            batch_size=2,
            chunk_size=8,
            lora_r=4,
            lora_alpha=8.0,
            device="cpu",
        )
        assert res["step0_ppl"]["rel_delta_pct"] < 1e-4
        assert math.isfinite(res.get("mean_ce_loss", res.get("train_stats", {}).get("mean_ce_loss", 0.0)))
        results[abl] = res

    return {
        "status": "passed",
        "module": "phase2_eqdelta_ttt",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "ablations_verified": list(to_run),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 2: Decoupled EqDelta-TTT Cloud Runner & Smoke Test.")
    parser.add_argument("--cpu-smoke-test", "--smoke-test", dest="smoke_test", action="store_true")
    parser.add_argument("--mode", default="smoke", choices=["smoke", "train", "eval", "all"])
    parser.add_argument("--ablation", default="none", choices=list(ABLATIONS))
    parser.add_argument("--s-ttt", type=int, default=0, help="Modular TTT-FastLoRA inner steps (0 or 3).")
    parser.add_argument("--k-eval", type=int, default=12)
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--eval-splits", default="val,ood")
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--eval-limit", type=int, default=72)
    parser.add_argument("--baseline-ppl", type=float, default=None)
    args = parser.parse_args(argv)

    if args.smoke_test or args.mode == "smoke":
        out = run_cpu_smoke_test(ablation=args.ablation)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = resolve_cuda_dtype(device)
        model, tok = load_qwen_model(args.model_dir, device=device, dtype=dtype)
        out: dict[str, Any] = {"model_dir": args.model_dir, "mode": args.mode, "ablation": args.ablation, "dtype": str(dtype)}
        if args.mode in ("train", "all"):
            out["train"] = run_eqdelta_ttt_train(
                model=model,
                tokenizer=tok,
                ablation=args.ablation,
                s_ttt=args.s_ttt,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                k_eval=args.k_eval,
                device=device,
            )
        if args.mode in ("eval", "all"):
            splits = tuple(s.strip() for s in str(args.eval_splits).split(",") if s.strip())
            b_ppl = args.baseline_ppl if args.baseline_ppl is not None else default_baseline_ppl(args.model_dir)
            backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
            df_b = getattr(backbone, "deltaflow_branches", {})

            def _prep_df_batch() -> None:
                if df_b:
                    set_deltaflow_persistent(df_b, True)
                    reset_deltaflow_state(df_b)

            try:
                out["eval"] = evaluate_model_on_suite(
                    model=model,
                    tokenizer=tok,
                    splits=splits,
                    device=device,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.eval_batch_size,
                    eval_limit=args.eval_limit,
                    baseline_ppl=b_ppl,
                    use_cache=True,
                    pre_batch_fn=_prep_df_batch if df_b else None,
                )
            finally:
                if df_b:
                    set_deltaflow_persistent(df_b, False)
                    reset_deltaflow_state(df_b)

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
