"""Track C (VeriSynth-NS): Chunked LoRA-GRPO + Factored Spectral Fluency-Nullspace Consolidation.

Implements Moonshot Track C from ``paradigm_ledger.md`` (Sections 2.3 & 4):
1. Pure-PyTorch ``LoRALinear`` (``r=16``, ``alpha=32.0``) attached to the upper half of
   Qwen2.5 (``L12-L23`` on 0.5B; ``L14-L27`` on 1.5B) via ``paradigms.common``.
2. Critic-free LoRA-GRPO over verifiable procedural worlds (``deep_state``,
   ``algo_trace``, ``symbolic_logic``) with strictly disjoint seeds (``>= 10_000_000``):
   - Zero-duplicate-model reference logprobs via ``disable_lora_context``.
   - Memory-safe ``T_c=32`` chunked log-softmax (checkpointed per chunk during backward
     to bound peak LM-head VRAM <= ~28 MiB).
   - Clipped surrogate (``eps=0.2``), Schulman unbiased KL (``beta_kl=0.04``), and
     anti-premature-``####`` reward shaping.
3. Optional zero-backward antithetic ``MeZO / GRPO-ES`` optimizer (``--optimizer mezo``)
   for 1.5B pure-``bf16`` forward-only execution inside <= 3.6 GB VRAM.
4. CPU-streamed Factored Spectral Fluency-Nullspace Consolidation:
   Accumulates ``C_l = E[h_l h_l^T]`` over ``CALIBRATION_PARAGRAPHS`` one layer at a
   time on CPU, extracts top-k calibration eigenvectors ``U_{l,k}`` (>= 90% trace energy),
   and projects ``A_l^{cons} = A_l - (A_l U_{l,k}) U_{l,k}^T`` before merging into base
   weights so ``||A_l^{cons} U_{l,k}||_F < 1e-5``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import CALIBRATION_PARAGRAPHS
from config import configure_cpu_env
from diagnostics import gpu_guard as gg
from diagnostics import hard_5x_suite as h5x
from paradigms.common import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TARGET_MODULES,
    TRAIN_SEED_OFFSET,
    LoRALinear,
    attach_lora_to_qwen,
    build_optimizer,
    calibration_kl_loss,
    chunked_token_logprobs,
    disable_lora_context,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    get_suite_prompts,
    load_qwen_model,
    sample_training_batch,
)

DEFAULT_CATEGORIES: tuple[str, ...] = ("deep_state", "algo_trace")
DEFAULT_REPORT_PATH = ROOT / "diagnostics" / "proxy_results" / "track_c_proxy.json"
_LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.(.+)$")


# ---------------------------------------------------------------------------
# Reward Shaping & Verification
# ---------------------------------------------------------------------------
def _count_tokens_before_marker(
    response_text: str,
    response_token_count: int,
    tokenizer: Any = None,
) -> tuple[bool, bool, int]:
    """Return ``(has_hash_marker, has_fallback_marker, tokens_before_marker)``."""
    m = re.search(r"####", response_text)
    if m:
        prefix = response_text[: m.start()].strip()
        if not prefix:
            tok_before = 0
        elif tokenizer is not None:
            try:
                tok_before = len(tokenizer.encode(prefix, add_special_tokens=False))
            except Exception:
                tok_before = len(prefix.split())
        else:
            tok_before = len(prefix.split())
        return True, False, int(tok_before)

    has_fb = bool(re.search(r"(?:final\s+answer|answer)\s*[:=]", response_text, re.IGNORECASE))
    return False, has_fb, int(response_token_count)


def compute_verisynth_reward(
    item: dict[str, Any],
    response_text: str,
    response_token_count: int,
    tokenizer: Any = None,
    premature_token_thresh: int = 12,
) -> dict[str, Any]:
    """Compute Track C outcome + format + anti-premature-``####`` reward.

    ``R(x, y) = I[verified] + 0.15 * R_format(y) - 0.25 * I[premature #### < 12 tok]``
    """
    verified_bool, extracted, detail = item["verifier"](response_text)
    verified = 1.0 if verified_bool else 0.0

    has_hash, has_fb, tok_before = _count_tokens_before_marker(
        response_text, response_token_count, tokenizer=tokenizer
    )
    if has_hash:
        r_format = 1.0
    elif has_fb:
        r_format = 0.5
    else:
        r_format = 0.0

    premature = bool(
        (has_hash and tok_before < premature_token_thresh)
        or (not has_hash and response_token_count < premature_token_thresh and not verified_bool)
    )
    premature_penalty = 0.25 if premature else 0.0
    total_reward = verified + 0.15 * r_format - premature_penalty

    return {
        "reward": float(total_reward),
        "verified": bool(verified_bool),
        "r_format": float(r_format),
        "premature": premature,
        "tokens_before_marker": int(tok_before),
        "extracted": extracted,
        "detail": detail,
    }


# ---------------------------------------------------------------------------
# Model Introspection & Backbone Helpers
# ---------------------------------------------------------------------------
def resolve_target_layers(num_layers: int) -> list[int]:
    """Select upper half of transformer layers (L12-L23 on 0.5B; L14-L27 on 1.5B)."""
    start = num_layers // 2
    return list(range(start, num_layers))


def _get_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and isinstance(model.model, nn.Module):
        return model.model
    return model


def _get_layers(model: nn.Module) -> nn.ModuleList:
    backbone = _get_backbone(model)
    if hasattr(backbone, "layers"):
        return backbone.layers  # type: ignore[return-value]
    raise AttributeError("Could not locate transformer layers on model.")


def _enable_gradient_checkpointing(model: nn.Module) -> bool:
    enabled = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            enabled = True
        except TypeError:
            model.gradient_checkpointing_enable()
            enabled = True
    if enabled and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return enabled


def _forward_backbone_hidden(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Run causal backbone without materializing full-vocab logits."""
    backbone = _get_backbone(model)
    if hasattr(model, "forward_hidden"):
        return model.forward_hidden(input_ids)
    out = backbone(input_ids=input_ids, use_cache=False)
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    return out[0]


# ---------------------------------------------------------------------------
# Memory-Safe Chunked GRPO Loss
# ---------------------------------------------------------------------------
def _grpo_chunk_objective(
    h_chunk: torch.Tensor,
    y_chunk: torch.Tensor,
    lp_old_chunk: torch.Tensor | None,
    lp_ref_chunk: torch.Tensor,
    advantage: float,
    lm_w: torch.Tensor,
    lm_b: torch.Tensor | None,
    clip_eps: float,
    beta_kl: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GRPO clipped surrogate + Schulman unbiased KL for one ``T_c`` chunk."""
    logits_c = F.linear(h_chunk.to(lm_w.dtype), lm_w, lm_b).float()
    log_z = torch.logsumexp(logits_c, dim=-1)
    tgt_logits = logits_c.gather(dim=-1, index=y_chunk.unsqueeze(-1)).squeeze(-1)
    lp_new_c = tgt_logits - log_z

    old_c = lp_new_c.detach() if lp_old_chunk is None else lp_old_chunk.float()
    log_ratio = torch.clamp(lp_new_c - old_c, -10.0, 10.0)
    rho = torch.exp(log_ratio)
    adv_t = lp_new_c.new_full(lp_new_c.shape, float(advantage))
    if lp_old_chunk is None:
        surrogate = rho * adv_t
    else:
        surr1 = rho * adv_t
        surr2 = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        surrogate = torch.minimum(surr1, surr2)

    # Schulman non-negative unbiased KL estimator: r_ref - log(r_ref) - 1
    log_ref_diff = torch.clamp(lp_ref_chunk.float() - lp_new_c, -10.0, 10.0)
    kl_c = torch.exp(log_ref_diff) - log_ref_diff - 1.0

    loss_sum = -(surrogate - beta_kl * kl_c).sum()
    kl_sum = kl_c.sum()
    return loss_sum, kl_sum


def compute_chunked_grpo_rollout_loss(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    resp_ids: torch.Tensor,
    lp_old: torch.Tensor | None,
    lp_ref: torch.Tensor,
    advantage: float,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    checkpoint_chunks: bool = True,
) -> tuple[torch.Tensor, float]:
    """Compute exact GRPO loss over ``resp_ids`` using ``T_c=32`` LM-head chunks."""
    full_ids = torch.cat([prompt_ids, resp_ids], dim=1)
    if full_ids.is_inference():
        full_ids = full_ids.clone()
    t_p = int(prompt_ids.size(1))
    t_y = int(resp_ids.size(1))
    if t_y == 0:
        dummy = next((p for p in model.parameters() if p.requires_grad), None)
        z = (dummy.sum() * 0.0) if dummy is not None else torch.zeros((), device=full_ids.device)
        return z, 0.0

    h_full = _forward_backbone_hidden(model, full_ids)
    h_resp = h_full[:, t_p - 1 : t_p - 1 + t_y, :].reshape(t_y, -1)
    y_flat = resp_ids.reshape(t_y).clone() if resp_ids.is_inference() else resp_ids.reshape(t_y)
    if lp_old is not None:
        lp_old_flat = (lp_old.reshape(t_y).clone() if lp_old.is_inference() else lp_old.reshape(t_y)).detach()
    else:
        lp_old_flat = None
    lp_ref_flat = (lp_ref.reshape(t_y).clone() if lp_ref.is_inference() else lp_ref.reshape(t_y)).detach()
    lm_w, lm_b = get_lm_head_weight_and_bias(model)

    loss_total = h_resp.new_zeros((), dtype=torch.float32)
    kl_total = h_resp.new_zeros((), dtype=torch.float32)
    step = max(1, int(chunk_size))

    for start in range(0, t_y, step):
        end = min(start + step, t_y)
        h_c = h_resp[start:end]
        y_c = y_flat[start:end]
        old_c = lp_old_flat[start:end] if lp_old_flat is not None else None
        ref_c = lp_ref_flat[start:end]

        if checkpoint_chunks and h_c.requires_grad:
            if old_c is None:
                def _fn_no_old(hc: torch.Tensor, yc: torch.Tensor, rc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    return _grpo_chunk_objective(
                        hc, yc, None, rc, advantage, lm_w, lm_b, clip_eps, beta_kl
                    )

                l_c, k_c = torch.utils.checkpoint.checkpoint(
                    _fn_no_old, h_c, y_c, ref_c, use_reentrant=False
                )
            else:
                def _fn_with_old(hc: torch.Tensor, yc: torch.Tensor, oc: torch.Tensor, rc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    return _grpo_chunk_objective(
                        hc, yc, oc, rc, advantage, lm_w, lm_b, clip_eps, beta_kl
                    )

                l_c, k_c = torch.utils.checkpoint.checkpoint(
                    _fn_with_old, h_c, y_c, old_c, ref_c, use_reentrant=False
                )
        else:
            l_c, k_c = _grpo_chunk_objective(
                h_c, y_c, old_c, ref_c, advantage, lm_w, lm_b, clip_eps, beta_kl
            )
        loss_total = loss_total + l_c
        kl_total = kl_total + k_c

    mean_loss = loss_total / float(t_y)
    mean_kl = float((kl_total / float(t_y)).detach().item())
    return mean_loss, mean_kl


@torch.no_grad()
def compute_sequence_resp_logprobs(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    resp_ids: torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """Compute detached per-token log-probs for ``resp_ids`` conditioned on ``prompt_ids``."""
    t_p = int(prompt_ids.size(1))
    t_y = int(resp_ids.size(1))
    if t_y == 0:
        return torch.zeros((1, 0), device=prompt_ids.device, dtype=torch.float32)
    full_ids = torch.cat([prompt_ids, resp_ids], dim=1)
    h_full = _forward_backbone_hidden(model, full_ids)
    h_resp = h_full[:, t_p - 1 : t_p - 1 + t_y, :]
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    return chunked_token_logprobs(h_resp, resp_ids, lm_w, lm_b, chunk_size=chunk_size)


# ---------------------------------------------------------------------------
# Rollout Generation
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_group_rollouts(
    model: nn.Module,
    tokenizer: Any,
    prompt_text: str,
    device: str,
    group_size: int = 6,
    rollout_batch_size: int = 6,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> tuple[torch.Tensor, list[torch.Tensor], list[str]]:
    """Sample ``group_size`` rollouts for ``prompt_text`` using bounded batching."""
    formatted = format_chat_prompt(prompt_text, tokenizer=tokenizer)
    enc = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
    prompt_ids = enc["input_ids"].to(device).clone()
    t_p = int(prompt_ids.size(1))
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    resp_id_list: list[torch.Tensor] = []
    resp_text_list: list[str] = []

    was_training = model.training
    model.eval()
    try:
        remaining = int(group_size)
        b_sz = max(1, int(rollout_batch_size))
        while remaining > 0:
            cur_b = min(b_sz, remaining)
            batch_in = prompt_ids.expand(cur_b, -1).contiguous()
            attn_mask = torch.ones_like(batch_in)
            out = model.generate(
                input_ids=batch_in,
                attention_mask=attn_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            gen = out[:, t_p:]
            for row_idx in range(cur_b):
                seq = gen[row_idx]
                if eos_id is not None:
                    eos_pos = (seq == eos_id).nonzero(as_tuple=False)
                    if eos_pos.numel() > 0:
                        seq = seq[: int(eos_pos[0].item()) + 1]
                if seq.numel() == 0 and eos_id is not None:
                    seq = torch.tensor([eos_id], device=device, dtype=prompt_ids.dtype)
                resp_id_list.append(seq.unsqueeze(0).contiguous().clone())
                resp_text_list.append(tokenizer.decode(seq, skip_special_tokens=True))
            remaining -= cur_b
    finally:
        if was_training:
            model.train()

    return prompt_ids, resp_id_list, resp_text_list


# ---------------------------------------------------------------------------
# Zero-Backward Antithetic MeZO / GRPO-ES Step (1.5B-ready)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _apply_rademacher_perturbation(
    params: Sequence[nn.Parameter],
    seed: int,
    scale: float,
) -> None:
    """Apply ``p += scale * z`` with ``z in {-1, +1}^P`` regenerated from ``seed``."""
    for idx, p in enumerate(params):
        gen = torch.Generator(device=p.device)
        gen.manual_seed(int(seed) + idx * 10007)
        bits = torch.randint(0, 2, p.shape, generator=gen, device=p.device, dtype=torch.int8)
        z = bits.to(p.dtype).mul_(2.0).sub_(1.0)
        p.data.add_(z, alpha=float(scale))


@torch.inference_mode()
def _evaluate_mezo_batch_reward(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: str,
    adapters: dict[str, LoRALinear],
    max_new_tokens: int,
    eval_seed: int,
    calib_kl_weight: float,
) -> float:
    """Evaluate deterministic verifiable reward minus optional calibration KL."""
    rewards: list[float] = []
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    model.eval()
    for item in items:
        torch.manual_seed(eval_seed)
        if torch.cuda.is_available() and "cuda" in str(device):
            torch.cuda.manual_seed_all(eval_seed)
        formatted = format_chat_prompt(item["prompt"], tokenizer=tokenizer)
        enc = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        prompt_ids = enc["input_ids"].to(device)
        t_p = int(prompt_ids.size(1))
        out = model.generate(
            input_ids=prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        seq = out[0, t_p:]
        text = tokenizer.decode(seq, skip_special_tokens=True)
        r_info = compute_verisynth_reward(item, text, int(seq.numel()), tokenizer=tokenizer)
        rewards.append(r_info["reward"])

    mean_reward = sum(rewards) / max(1, len(rewards))
    if calib_kl_weight > 0.0:
        kl = calibration_kl_loss(
            model,
            tokenizer,
            device=device,
            adapters=adapters,
            step_idx=eval_seed,
            max_len=160,
        )
        mean_reward -= float(calib_kl_weight) * float(kl.item())
    return float(mean_reward)


def run_mezo_step(
    model: nn.Module,
    tokenizer: Any,
    adapters: dict[str, LoRALinear],
    items: Sequence[dict[str, Any]],
    device: str,
    step_idx: int,
    lr: float = 5e-4,
    mu: float = 1e-3,
    max_new_tokens: int = 160,
    calib_kl_weight: float = 0.05,
    base_seed: int = TRAIN_SEED_OFFSET,
) -> dict[str, float]:
    """Perform one zero-backward antithetic MeZO/ES update maximizing reward."""
    trainable = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B) if p.requires_grad]
    zo_seed = int(base_seed) + int(step_idx) * 131 + 17
    eval_seed = int(base_seed) + int(step_idx) * 977 + 3

    _apply_rademacher_perturbation(trainable, zo_seed, +mu)
    r_plus = _evaluate_mezo_batch_reward(
        model, tokenizer, items, device, adapters, max_new_tokens, eval_seed, calib_kl_weight
    )

    _apply_rademacher_perturbation(trainable, zo_seed, -2.0 * mu)
    r_minus = _evaluate_mezo_batch_reward(
        model, tokenizer, items, device, adapters, max_new_tokens, eval_seed, calib_kl_weight
    )

    # Restore theta from (theta - mu*z) back to theta
    _apply_rademacher_perturbation(trainable, zo_seed, +mu)

    grad_proj = (r_plus - r_minus) / (2.0 * mu)
    # Clipped directional step to guard against bf16 spikes
    step_scale = max(-5.0, min(5.0, float(lr) * float(grad_proj)))
    if step_scale != 0.0:
        _apply_rademacher_perturbation(trainable, zo_seed, step_scale)

    return {
        "r_plus": float(r_plus),
        "r_minus": float(r_minus),
        "grad_proj": float(grad_proj),
        "mean_reward": 0.5 * (float(r_plus) + float(r_minus)),
    }


# ---------------------------------------------------------------------------
# CPU-Streamed Factored Spectral Fluency-Nullspace Consolidation
# ---------------------------------------------------------------------------
def _input_group_key(sub_name: str) -> str:
    leaf = sub_name.split(".")[-1]
    if leaf in ("q_proj", "k_proj", "v_proj"):
        return "attn_qkv"
    if leaf == "o_proj":
        return "attn_o"
    if leaf in ("gate_proj", "up_proj"):
        return "mlp_gu"
    if leaf == "down_proj":
        return "mlp_down"
    return leaf


def _extract_top_k_eigenvectors(
    cov_cpu: torch.Tensor,
    energy_threshold: float = 0.90,
    max_k: int = 128,
) -> tuple[torch.Tensor, float]:
    """Extract top-k orthonormal eigenvectors capturing >= ``energy_threshold`` trace energy."""
    sym = 0.5 * (cov_cpu + cov_cpu.T)
    evals, evecs = torch.linalg.eigh(sym)
    evals = torch.clamp(evals, min=0.0)
    # eigh returns ascending order -> reverse to descending
    evals_desc = torch.flip(evals, dims=[0])
    evecs_desc = torch.flip(evecs, dims=[1])

    total_energy = float(evals_desc.sum().item())
    d_in = int(cov_cpu.size(0))
    if total_energy <= 1e-12 or d_in <= 1:
        k = min(1, max(1, d_in - 1))
        return evecs_desc[:, :k].contiguous(), 1.0

    cum_frac = torch.cumsum(evals_desc, dim=0) / total_energy
    hits = (cum_frac >= float(energy_threshold)).nonzero(as_tuple=False)
    k_energy = int(hits[0].item()) + 1 if hits.numel() > 0 else d_in - 1
    k_cap = min(int(max_k), max(1, d_in - 1))
    k = max(1, min(k_energy, k_cap))
    captured = float(cum_frac[k - 1].item())
    return evecs_desc[:, :k].contiguous(), captured


@torch.inference_mode()
def consolidate_lora_nullspace(
    model: nn.Module,
    adapters: dict[str, LoRALinear],
    calib_input_ids: Sequence[torch.Tensor],
    device: str,
    energy_threshold: float = 0.90,
    max_k: int = 128,
    ablate_no_nullspace: bool = False,
    merge_weights: bool = True,
) -> dict[str, Any]:
    """Consolidate LoRA deltas via CPU-streamed per-layer ``A_l^{cons} = A_l (I - U_k U_k^T)``.

    Processes ONE transformer layer at a time on CPU (``0 B`` extra VRAM) so even
    ``1.5B`` ``down_proj`` (``8960 x 8960`` fp32 = 321 MiB) stays well under 8 GiB RAM.
    """
    if ablate_no_nullspace:
        total_norm_sq = 0.0
        merged_count = 0
        for ad in adapters.values():
            if merge_weights:
                nrm = ad.merge_delta(reset_adapter=True)
            else:
                nrm = float(ad.delta_weight().float().norm().item())
            total_norm_sq += nrm * nrm
            merged_count += 1
        return {
            "ablate_no_nullspace": True,
            "merged_modules": merged_count,
            "total_delta_frob": round(math.sqrt(total_norm_sq), 6),
            "max_ortho_residual": None,
            "mean_k": 0.0,
            "mean_captured_energy": 0.0,
        }

    # Group adapters by layer index and input-sharing group
    by_layer: dict[int, dict[str, list[tuple[str, LoRALinear]]]] = {}
    for full_name, ad in adapters.items():
        m = _LAYER_KEY_RE.match(full_name)
        if not m:
            raise ValueError(f"Unexpected adapter key format: {full_name!r}")
        l_idx = int(m.group(1))
        sub_name = m.group(2)
        grp = _input_group_key(sub_name)
        by_layer.setdefault(l_idx, {}).setdefault(grp, []).append((full_name, ad))

    was_training = model.training
    model.eval()
    max_ortho_residual = 0.0
    k_values: list[int] = []
    energy_values: list[float] = []
    norm_ratios: list[float] = []
    merged_count = 0
    total_delta_norm_sq = 0.0

    try:
        with disable_lora_context(adapters):
            for l_idx in sorted(by_layer.keys()):
                groups = by_layer[l_idx]
                covs: dict[str, torch.Tensor] = {}
                tok_counts: dict[str, int] = {}
                hooks: list[Any] = []

                for grp, mod_list in groups.items():
                    rep_name, rep_ad = mod_list[0]
                    d_in = rep_ad.in_features
                    covs[grp] = torch.zeros((d_in, d_in), dtype=torch.float32, device="cpu")
                    tok_counts[grp] = 0

                    def _make_hook(g_key: str) -> Callable[[nn.Module, tuple[torch.Tensor, ...]], None]:
                        def _pre_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                            x = inputs[0].detach().reshape(-1, inputs[0].size(-1))
                            x_cpu = x.to(device="cpu", dtype=torch.float32)
                            covs[g_key].addmm_(x_cpu.T, x_cpu)
                            tok_counts[g_key] += int(x_cpu.size(0))

                        return _pre_hook

                    hooks.append(rep_ad.register_forward_pre_hook(_make_hook(grp)))

                try:
                    for ids in calib_input_ids:
                        _forward_backbone_hidden(model, ids.to(device))
                finally:
                    for h in hooks:
                        h.remove()

                # Compute U_{l,k} on CPU and project A_l -> A_l - (A_l U) U^T per group
                for grp, mod_list in groups.items():
                    cnt = max(1, tok_counts[grp])
                    cov_norm = covs[grp] / float(cnt)
                    u_k, captured = _extract_top_k_eigenvectors(
                        cov_norm,
                        energy_threshold=energy_threshold,
                        max_k=max_k,
                    )
                    k_values.append(int(u_k.size(1)))
                    energy_values.append(float(captured))

                    for _full_name, ad in mod_list:
                        a_fp32 = ad.lora_A.detach().to(device="cpu", dtype=torch.float32)
                        raw_norm = float(a_fp32.norm().item())
                        proj = a_fp32 @ u_k
                        a_cons = a_fp32 - proj @ u_k.T

                        ortho_res = float((a_cons @ u_k).norm().item())
                        max_ortho_residual = max(max_ortho_residual, ortho_res)
                        cons_norm = float(a_cons.norm().item())
                        if raw_norm > 1e-12:
                            norm_ratios.append(cons_norm / raw_norm)

                        a_cons_dev = a_cons.to(device=ad.lora_A.device)
                        if merge_weights:
                            b_fp32 = ad.lora_B.detach().to(dtype=torch.float32)
                            delta = (b_fp32 @ a_cons_dev) * ad.scaling
                            delta_norm = float(delta.norm().item())
                            ad.base.weight.data.add_(delta.to(ad.base.weight.dtype))
                            ad.lora_B.data.zero_()
                            total_delta_norm_sq += delta_norm * delta_norm
                        else:
                            ad.lora_A.data.copy_(a_cons_dev.to(ad.lora_A.dtype))
                            delta_norm = float(ad.delta_weight().float().norm().item())
                            total_delta_norm_sq += delta_norm * delta_norm
                        merged_count += 1

                    del cov_norm, u_k
                del covs
                gc.collect()
    finally:
        if was_training:
            model.train()

    return {
        "ablate_no_nullspace": False,
        "merged_modules": merged_count,
        "total_delta_frob": round(math.sqrt(total_delta_norm_sq), 6),
        "max_ortho_residual": max_ortho_residual,
        "mean_k": round(sum(k_values) / max(1, len(k_values)), 2),
        "max_k": max(k_values) if k_values else 0,
        "mean_captured_energy": round(sum(energy_values) / max(1, len(energy_values)), 4),
        "mean_A_norm_retained": round(sum(norm_ratios) / max(1, len(norm_ratios)), 4),
    }


def _tokenize_calibration_paragraphs(
    tokenizer: Any,
    max_len: int = 256,
) -> list[torch.Tensor]:
    """Tokenize ``CALIBRATION_PARAGRAPHS`` into chunked ID tensors for CPU covariance."""
    tensors: list[torch.Tensor] = []
    for para in CALIBRATION_PARAGRAPHS:
        enc = tokenizer(
            para,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=int(max_len),
        )
        ids = enc["input_ids"]
        if ids.size(1) >= 2:
            tensors.append(ids)
    return tensors


# ---------------------------------------------------------------------------
# Evaluation Helper (Read-Only hard_5x_suite Integration)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_verisynth_splits(
    model: nn.Module,
    tokenizer: Any,
    device: str,
    splits_to_eval: Sequence[str],
    max_new_tokens: int = 320,
    baseline_report: dict[str, Any] | None = None,
    thermal: gg.ThermalWatchdog | None = None,
) -> dict[str, Any]:
    """Evaluate current model on ``hard_5x_suite`` splits + calibration PPL."""
    suite = h5x.build_suite()
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    base_ppl = None
    base_splits: dict[str, Any] = {}
    if baseline_report is not None:
        base_ppl = baseline_report.get("ppl")
        base_splits = baseline_report.get("splits") or {}

    ppl = h5x.compute_calibration_ppl(model, tokenizer, torch, device=device)
    ppl_info = h5x.evaluate_ppl_retention(ppl, base_ppl)

    split_reports: dict[str, Any] = {}
    for sp in splits_to_eval:
        if sp not in suite:
            raise ValueError(f"Unknown split {sp!r}; expected one of {tuple(suite.keys())}")
        specs = suite[sp]
        responses: list[str] = []
        gen_toks: list[int] = []
        elapsed_list: list[float] = []

        for idx, item in enumerate(specs):
            if thermal is not None and (idx % 16 == 0):
                thermal.check_and_cool()
            formatted = format_chat_prompt(item["prompt"], tokenizer=tokenizer)
            enc = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
            in_ids = enc["input_ids"].to(device)
            t_p = int(in_ids.size(1))
            t0 = time.monotonic()
            out = model.generate(
                input_ids=in_ids,
                attention_mask=torch.ones_like(in_ids),
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            dt = time.monotonic() - t0
            seq = out[0, t_p:]
            responses.append(tokenizer.decode(seq, skip_special_tokens=True))
            gen_toks.append(int(seq.numel()))
            elapsed_list.append(round(dt, 4))

        b_sp = base_splits.get(sp) if isinstance(base_splits, dict) else None
        b_acc = b_sp.get("accuracy") if isinstance(b_sp, dict) else None
        b_depth = b_sp.get("max_reliable_depth") if isinstance(b_sp, dict) else None
        b_auc = b_sp.get("depth_auc") if isinstance(b_sp, dict) else None

        split_reports[sp] = h5x.score_predictions(
            specs,
            responses,
            split_name=sp,
            include_dev_traces=False,
            baseline_accuracy=b_acc,
            baseline_max_depth=b_depth,
            baseline_depth_auc=b_auc,
            gen_tokens_list=gen_toks,
            elapsed_list=elapsed_list,
        )

    return {
        "ppl": ppl,
        "ppl_retention": ppl_info,
        "splits": split_reports,
    }


def _snapshot_lora_state(adapters: dict[str, LoRALinear]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return {
        k: (ad.lora_A.detach().cpu().clone(), ad.lora_B.detach().cpu().clone())
        for k, ad in adapters.items()
    }


def _restore_lora_state(
    adapters: dict[str, LoRALinear],
    state: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    for k, (a_cpu, b_cpu) in state.items():
        ad = adapters[k]
        ad.lora_A.data.copy_(a_cpu.to(device=ad.lora_A.device, dtype=ad.lora_A.dtype))
        ad.lora_B.data.copy_(b_cpu.to(device=ad.lora_B.device, dtype=ad.lora_B.dtype))


# ---------------------------------------------------------------------------
# End-to-End Track C Training & Proxy Driver
# ---------------------------------------------------------------------------
def run_verisynth_proxy(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Track C (VeriSynth-NS) under full ``diagnostics.gpu_guard`` protection."""
    configure_cpu_env(configure_torch=True)
    if args.train_seed < TRAIN_SEED_OFFSET:
        raise ValueError(
            f"--train-seed must be >= {TRAIN_SEED_OFFSET} for split isolation, got {args.train_seed}."
        )

    device = args.device.strip().lower()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    eval_splits = [s.strip() for s in args.eval_splits.split(",") if s.strip()]

    baseline_report: dict[str, Any] | None = None
    if args.baseline_report:
        baseline_report = json.loads(Path(args.baseline_report).read_text(encoding="utf-8"))

    lock_ctx: Any = gg.SingleGPULock(label="track_c_verisynth") if device == "cuda" else None
    if lock_ctx is None:
        from contextlib import nullcontext

        lock_ctx = nullcontext()

    gg.configure_cuda_memory(expandable_segments=True)
    thermal = gg.ThermalWatchdog(max_temp_c=80.0, resume_temp_c=70.0, poll_s=5.0)
    timer = gg.BurstTimer(max_minutes=float(args.max_minutes))

    with lock_ctx:
        timer.reset()
        if device == "cuda":
            thermal.check_and_cool()
            torch.cuda.reset_peak_memory_stats()

        model, tokenizer = load_qwen_model(args.model_dir, device=device, dtype=dtype)
        layers = _get_layers(model)
        num_layers = len(layers)
        target_layers = resolve_target_layers(num_layers)
        is_large = num_layers >= 28

        adapters = attach_lora_to_qwen(
            model,
            layer_indices=target_layers,
            target_modules=DEFAULT_TARGET_MODULES,
            r=int(args.lora_r),
            alpha=float(args.lora_alpha),
            freeze_base=True,
        )
        trainable_params = [
            p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B) if p.requires_grad
        ]
        trainable_count = sum(p.numel() for p in trainable_params)

        use_cpu_adam = bool(args.offload_adam or is_large)
        use_grad_ckpt = bool(args.grad_ckpt or is_large)
        if args.optimizer == "adamw" and use_grad_ckpt:
            _enable_gradient_checkpointing(model)

        rollout_bs = int(args.rollout_batch_size) if args.rollout_batch_size > 0 else (1 if is_large else int(args.group_size))

        optimizer = (
            build_optimizer(trainable_params, lr=float(args.lr), weight_decay=0.0, offload_to_cpu=use_cpu_adam)
            if args.optimizer == "adamw"
            else None
        )

        if device == "cuda":
            gg.assert_vram_under(3.6)
        gg.assert_ram_under(8.0)

        history: list[dict[str, Any]] = []
        steps_completed = 0
        eval_reserve_s = 210.0 if device == "cuda" else 10.0

        for step_idx in range(int(args.steps)):
            if timer.remaining_seconds() <= eval_reserve_s:
                break
            if device == "cuda" and (step_idx % 5 == 0):
                thermal.check_and_cool()

            batch = sample_training_batch(
                batch_size=1,
                categories=categories,
                depth_range=(int(args.depth_min), int(args.depth_max)),
                step_seed=step_idx,
                base_seed=int(args.train_seed),
                include_suite_overlap_check=True,
            )
            item = batch[0]

            if args.optimizer == "mezo":
                step_metrics = run_mezo_step(
                    model=model,
                    tokenizer=tokenizer,
                    adapters=adapters,
                    items=batch,
                    device=device,
                    step_idx=step_idx,
                    lr=float(args.lr),
                    mu=float(args.mezo_eps),
                    max_new_tokens=int(args.max_new_tokens),
                    calib_kl_weight=float(args.calib_kl_weight),
                    base_seed=int(args.train_seed),
                )
                history.append({"step": step_idx, "category": item["category"], "depth": item["depth"], **step_metrics})
            else:
                assert optimizer is not None
                prompt_ids, resp_ids_list, resp_texts = generate_group_rollouts(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=item["prompt"],
                    device=device,
                    group_size=int(args.group_size),
                    rollout_batch_size=rollout_bs,
                    max_new_tokens=int(args.max_new_tokens),
                    temperature=float(args.temperature),
                    top_p=float(args.top_p),
                )

                r_infos = [
                    compute_verisynth_reward(item, txt, int(r_ids.size(1)), tokenizer=tokenizer)
                    for txt, r_ids in zip(resp_texts, resp_ids_list)
                ]
                rewards = [r["reward"] for r in r_infos]
                mean_r = sum(rewards) / len(rewards)
                var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
                std_r = math.sqrt(var_r)
                ver_rate = sum(1 for r in r_infos if r["verified"]) / len(r_infos)
                prem_rate = sum(1 for r in r_infos if r["premature"]) / len(r_infos)

                step_loss_val = 0.0
                step_kl_val = 0.0
                if std_r > 1e-6:
                    advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
                    lp_refs: list[torch.Tensor] = []
                    with disable_lora_context(adapters):
                        for r_ids in resp_ids_list:
                            lp_refs.append(
                                compute_sequence_resp_logprobs(
                                    model, prompt_ids, r_ids, chunk_size=DEFAULT_CHUNK_SIZE
                                )
                            )
                    n_epochs = max(1, int(args.ppo_epochs))
                    lp_olds: list[torch.Tensor | None] = (
                        [
                            compute_sequence_resp_logprobs(
                                model, prompt_ids, r_ids, chunk_size=DEFAULT_CHUNK_SIZE
                            )
                            for r_ids in resp_ids_list
                        ]
                        if n_epochs > 1
                        else [None] * len(resp_ids_list)
                    )

                    model.train()
                    for _ep in range(n_epochs):
                        optimizer.zero_grad(set_to_none=True)
                        ep_loss = 0.0
                        ep_kl = 0.0
                        g_len = len(resp_ids_list)
                        for r_ids, lp_old, lp_ref, adv in zip(resp_ids_list, lp_olds, lp_refs, advantages):
                            if abs(adv) < 1e-8:
                                continue
                            loss_i, kl_i = compute_chunked_grpo_rollout_loss(
                                model=model,
                                prompt_ids=prompt_ids,
                                resp_ids=r_ids,
                                lp_old=lp_old,
                                lp_ref=lp_ref,
                                advantage=adv,
                                clip_eps=float(args.clip_eps),
                                beta_kl=float(args.beta_kl),
                                chunk_size=DEFAULT_CHUNK_SIZE,
                                checkpoint_chunks=True,
                            )
                            scaled_loss = loss_i / float(g_len)
                            scaled_loss.backward()
                            ep_loss += float(scaled_loss.detach().item())
                            ep_kl += kl_i / float(g_len)

                        if float(args.calib_kl_weight) > 0.0 and (step_idx % 4 == 0):
                            c_kl = calibration_kl_loss(
                                model, tokenizer, device=device, adapters=adapters, step_idx=step_idx, max_len=160
                            )
                            (float(args.calib_kl_weight) * c_kl).backward()

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                        step_loss_val = ep_loss
                        step_kl_val = ep_kl

                history.append(
                    {
                        "step": step_idx,
                        "category": item["category"],
                        "depth": item["depth"],
                        "mean_reward": round(mean_r, 4),
                        "verified_rate": round(ver_rate, 4),
                        "premature_rate": round(prem_rate, 4),
                        "loss": round(step_loss_val, 5),
                        "kl": round(step_kl_val, 5),
                    }
                )

            steps_completed += 1
            if device == "cuda" and (step_idx % 10 == 0):
                gg.assert_vram_under(3.6)
                gg.assert_ram_under(8.0)

        # Consolidation + Evaluation
        calib_ids = _tokenize_calibration_paragraphs(tokenizer, max_len=256)
        unprojected_eval: dict[str, Any] | None = None
        if args.compare_ablation and not args.ablate_no_nullspace:
            # Evaluate pre-consolidation (active unprojected LoRA) before permanent merge
            unprojected_eval = evaluate_verisynth_splits(
                model,
                tokenizer,
                device=device,
                splits_to_eval=eval_splits,
                max_new_tokens=int(args.eval_max_new_tokens),
                baseline_report=baseline_report,
                thermal=thermal,
            )

        consolidation_stats = consolidate_lora_nullspace(
            model=model,
            adapters=adapters,
            calib_input_ids=calib_ids,
            device=device,
            energy_threshold=float(args.nullspace_energy),
            max_k=int(args.nullspace_max_k),
            ablate_no_nullspace=bool(args.ablate_no_nullspace),
            merge_weights=True,
        )

        # Disable LoRA wrappers (already reset B=0 on merge) and evaluate consolidated base weights
        consolidated_eval = evaluate_verisynth_splits(
            model,
            tokenizer,
            device=device,
            splits_to_eval=eval_splits,
            max_new_tokens=int(args.eval_max_new_tokens),
            baseline_report=baseline_report,
            thermal=thermal,
        )

        if args.save_ckpt:
            out_dir = Path(args.save_ckpt)
            out_dir.mkdir(parents=True, exist_ok=True)
            # Save unwrapped base weights if merged, copying standard HF files
            base_state = {}
            for k, v in model.state_dict().items():
                if ".lora_A" in k or ".lora_B" in k:
                    continue
                clean_k = k.replace(".base.", ".")
                base_state[clean_k] = v.detach().to("cpu", dtype=dtype)
            from safetensors.torch import save_file

            save_file(base_state, str(out_dir / "model.safetensors"))
            tokenizer.save_pretrained(str(out_dir))
            model.config.save_pretrained(str(out_dir))

        vram_stats = gg.assert_vram_under(3.6) if device == "cuda" else {"allocated_gb": 0.0, "peak_reserved_gb": 0.0}
        ram_stats = gg.assert_ram_under(8.0)

        report: dict[str, Any] = {
            "track": "Track C (VeriSynth-NS)",
            "model_dir": str(args.model_dir),
            "dtype": args.dtype,
            "device": device,
            "optimizer": args.optimizer,
            "offload_adam": use_cpu_adam,
            "target_layers": target_layers,
            "trainable_params": trainable_count,
            "steps_requested": int(args.steps),
            "steps_completed": steps_completed,
            "elapsed_s": round(timer.elapsed_seconds(), 3),
            "vram": vram_stats,
            "ram": ram_stats,
            "thermal": {
                "last_temp_c": thermal.last_temp_c,
                "cooldown_events": thermal.cooldown_events,
                "total_cooldown_s": round(thermal.total_cooldown_s, 3),
            },
            "consolidation": consolidation_stats,
            "eval": consolidated_eval,
            "unprojected_eval": unprojected_eval,
            "train_history_tail": history[-20:],
        }

        report_path = Path(args.report_out)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report


# ---------------------------------------------------------------------------
# CPU Smoke Test
# ---------------------------------------------------------------------------
def run_cpu_smoke_test() -> dict[str, Any]:
    """Run adversarial CPU unit tests for every Track C invariant."""
    torch.manual_seed(1234)
    configure_cpu_env(configure_torch=True)

    # Tiny Qwen-compatible causal LM with 4 layers (so L2-L3 are targeted)
    class _TinyAttn(nn.Module):
        def __init__(self, h: int = 32) -> None:
            super().__init__()
            self.q_proj = nn.Linear(h, h, bias=True)
            self.k_proj = nn.Linear(h, h // 2, bias=True)
            self.v_proj = nn.Linear(h, h // 2, bias=True)
            self.o_proj = nn.Linear(h, h, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.q_proj(x)
            k = self.k_proj(x).repeat_interleave(2, dim=-1)
            v = self.v_proj(x).repeat_interleave(2, dim=-1)
            t = x.size(1)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
            mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device), diagonal=1)
            attn = F.softmax(scores + mask, dim=-1)
            return self.o_proj(attn @ v)

    class _TinyMLP(nn.Module):
        def __init__(self, h: int = 32, inter: int = 64) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(h, inter, bias=False)
            self.up_proj = nn.Linear(h, inter, bias=False)
            self.down_proj = nn.Linear(inter, h, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyBlock(nn.Module):
        def __init__(self, h: int = 32, inter: int = 64) -> None:
            super().__init__()
            self.self_attn = _TinyAttn(h=h)
            self.mlp = _TinyMLP(h=h, inter=inter)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x + self.self_attn(x)
            return h + self.mlp(h)

    class _TinyBackbone(nn.Module):
        def __init__(self, vocab: int, h: int, inter: int, n_layers: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, h)
            self.layers = nn.ModuleList([_TinyBlock(h=h, inter=inter) for _ in range(n_layers)])

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **kwargs: Any) -> Any:
            from types import SimpleNamespace

            h = self.embed_tokens(input_ids)
            for blk in self.layers:
                h = blk(h)
            return SimpleNamespace(last_hidden_state=h)

    class _TinyQwen(nn.Module):
        def __init__(self, vocab: int = 128, h: int = 32, inter: int = 64, n_layers: int = 4) -> None:
            super().__init__()
            self.model = _TinyBackbone(vocab=vocab, h=h, inter=inter, n_layers=n_layers)
            self.lm_head = nn.Linear(h, vocab, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

        def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
            return self.model(input_ids=ids, use_cache=False).last_hidden_state

        @torch.no_grad()
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 6, do_sample: bool = False, **kwargs: Any) -> torch.Tensor:
            cur = input_ids
            for _ in range(max_new_tokens):
                h = self.forward_hidden(cur)[:, -1, :]
                logits = F.linear(h, self.lm_head.weight)
                if do_sample:
                    probs = F.softmax(logits.float(), dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                else:
                    nxt = torch.argmax(logits, dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    class _MockTokenizer:
        eos_token_id = 2
        pad_token_id = 0

        def __call__(self, text: str, return_tensors: str = "pt", **kwargs: Any) -> dict[str, torch.Tensor]:
            ids = [((ord(ch) % 120) + 5) for ch in text[:32]] or [5, 6]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [((ord(ch) % 120) + 5) for ch in text.split()]

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "step 1 step 2 #### 42"

    # 1. Verify disjoint training seeds vs hard_5x_suite
    suite_prompts = get_suite_prompts()
    train_samples: list[dict[str, Any]] = []
    for s in range(16):
        train_samples.extend(
            sample_training_batch(
                batch_size=4,
                categories=("deep_state", "algo_trace", "symbolic_logic"),
                depth_range=(3, 8),
                step_seed=s,
                base_seed=TRAIN_SEED_OFFSET,
                include_suite_overlap_check=True,
            )
        )
    assert len(train_samples) == 64
    for it in train_samples:
        norm_p = re.sub(r"\s+", " ", it["prompt"]).strip()
        assert norm_p not in suite_prompts, f"Leak detected in training sample {it['id']}"

    # 2. Verify anti-premature-#### reward shaping
    sample_item = train_samples[0]
    exp_ans = sample_item["expected"]
    long_ok = "Step 1 compute register A. Step 2 update register B. Step 3 finalize value. " * 2 + f"#### {exp_ans}"
    short_ok = f"#### {exp_ans}"
    wrong_short = "#### WRONG_VAL"
    r_long = compute_verisynth_reward(sample_item, long_ok, response_token_count=28)
    r_short = compute_verisynth_reward(sample_item, short_ok, response_token_count=4)
    r_wrong = compute_verisynth_reward(sample_item, wrong_short, response_token_count=3)
    assert abs(r_long["reward"] - 1.15) < 1e-6, f"Expected 1.15, got {r_long}"
    assert abs(r_short["reward"] - 0.90) < 1e-6, f"Expected 0.90, got {r_short}"
    assert abs(r_wrong["reward"] - (-0.10)) < 1e-6, f"Expected -0.10, got {r_wrong}"

    # 3. Verify Zero-Init Identity + Layer Selection
    tiny = _TinyQwen()
    tok = _MockTokenizer()
    probe_ids = torch.randint(3, 125, (1, 14))
    with torch.no_grad():
        base_h = tiny.forward_hidden(probe_ids)

    target_layers = resolve_target_layers(len(tiny.model.layers))
    assert target_layers == [2, 3], f"Expected [2, 3], got {target_layers}"
    adapters = attach_lora_to_qwen(tiny, layer_indices=target_layers, r=4, alpha=8.0, freeze_base=True)
    assert len(adapters) == 14  # 2 layers * 7 modules
    with torch.no_grad():
        init_h = tiny.forward_hidden(probe_ids)
    assert torch.allclose(base_h, init_h, atol=1e-6), "Zero-init LoRA violated base identity!"

    # Verify all base weights frozen, only lora_A / lora_B trainable
    for name, p in tiny.named_parameters():
        if ".lora_A" in name or ".lora_B" in name:
            assert p.requires_grad
        else:
            assert not p.requires_grad

    # 4. Verify end-to-end generate_group_rollouts -> compute_sequence_resp_logprobs -> compute_chunked_grpo_rollout_loss.backward()
    for ad in adapters.values():
        ad.lora_B.data.normal_(std=0.05)

    g_prompt_ids, g_resp_list, _ = generate_group_rollouts(
        model=tiny,
        tokenizer=tok,
        prompt_text=sample_item["prompt"],
        device="cpu",
        group_size=2,
        rollout_batch_size=2,
        max_new_tokens=9,
        temperature=1.5,
        top_p=1.0,
    )
    assert not g_prompt_ids.is_inference() and all(not r.is_inference() for r in g_resp_list)
    if torch.equal(g_resp_list[0], g_resp_list[1]):
        g_resp_list[1] = torch.randint(3, 125, (1, 9))

    with disable_lora_context(adapters):
        lp_ref_a = compute_sequence_resp_logprobs(tiny, g_prompt_ids, g_resp_list[0], chunk_size=4)
        lp_ref_b = compute_sequence_resp_logprobs(tiny, g_prompt_ids, g_resp_list[1], chunk_size=4)
    lp_old_a = compute_sequence_resp_logprobs(tiny, g_prompt_ids, g_resp_list[0], chunk_size=4)
    lp_old_b = compute_sequence_resp_logprobs(tiny, g_prompt_ids, g_resp_list[1], chunk_size=4)

    trainable = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B) if p.requires_grad]
    opt = build_optimizer(trainable, lr=1e-2, weight_decay=0.0, offload_to_cpu=True)

    # Test both ppo_epochs=1 (lp_old=None, exact checkpointed path from GPU proxy) and ppo_epochs=2 (clipped rho != 1)
    grad_norm_seen = 0.0
    for ep in range(2):
        opt.zero_grad(set_to_none=True)
        old_a_arg = None if ep == 0 else lp_old_a
        old_b_arg = None if ep == 0 else lp_old_b
        loss_a, kl_a = compute_chunked_grpo_rollout_loss(
            tiny, g_prompt_ids, g_resp_list[0], old_a_arg, lp_ref_a, advantage=1.0, clip_eps=0.2, beta_kl=0.04, chunk_size=4, checkpoint_chunks=True
        )
        loss_b, kl_b = compute_chunked_grpo_rollout_loss(
            tiny, g_prompt_ids, g_resp_list[1], old_b_arg, lp_ref_b, advantage=-1.0, clip_eps=0.2, beta_kl=0.04, chunk_size=4, checkpoint_chunks=True
        )
        assert math.isfinite(float(loss_a.item())) and math.isfinite(float(loss_b.item()))
        assert kl_a >= 0.0 and kl_b >= 0.0
        (0.5 * (loss_a + loss_b)).backward()
        gn = math.sqrt(sum(float(p.grad.float().pow(2).sum().item()) for p in trainable if p.grad is not None))
        assert math.isfinite(gn) and gn > 1e-4, f"Expected non-trivial finite GRPO gradients, got {gn}!"
        grad_norm_seen = gn
        opt.step()

    # 5. Verify MeZO antithetic zero-backward step (exercise non-zero directional update via KL term)
    opt.zero_grad(set_to_none=True)
    mezo_metrics = run_mezo_step(
        model=tiny,
        tokenizer=tok,
        adapters=adapters,
        items=[sample_item],
        device="cpu",
        step_idx=0,
        lr=1e-3,
        mu=1e-2,
        max_new_tokens=4,
        calib_kl_weight=0.25,
    )
    assert all(p.grad is None for p in trainable), "MeZO must not allocate gradients!"
    assert math.isfinite(mezo_metrics["mean_reward"]) and mezo_metrics["grad_proj"] != 0.0

    # 6. Verify CPU-streamed Factored Spectral Fluency-Nullspace Consolidation (||A_cons U_k||_F < 1e-5)
    calib_inputs = [torch.randint(3, 125, (1, 16)) for _ in range(4)]
    snap = _snapshot_lora_state(adapters)
    cons_nomerge = consolidate_lora_nullspace(
        model=tiny,
        adapters=adapters,
        calib_input_ids=calib_inputs,
        device="cpu",
        energy_threshold=0.90,
        max_k=64,
        ablate_no_nullspace=False,
        merge_weights=False,
    )
    assert cons_nomerge["max_ortho_residual"] < 1e-5, (
        f"Orthogonality check failed: {cons_nomerge['max_ortho_residual']}"
    )
    assert cons_nomerge["mean_captured_energy"] >= 0.90

    # Test ablate_no_nullspace path on snapshot without altering merged result
    _restore_lora_state(adapters, snap)
    cons_ablate = consolidate_lora_nullspace(
        model=tiny,
        adapters=adapters,
        calib_input_ids=calib_inputs,
        device="cpu",
        ablate_no_nullspace=True,
        merge_weights=False,
    )
    assert cons_ablate["ablate_no_nullspace"] is True and cons_ablate["total_delta_frob"] > 0.0

    # Restore and test full nullspace-projected merge
    _restore_lora_state(adapters, snap)
    cons_merge = consolidate_lora_nullspace(
        model=tiny,
        adapters=adapters,
        calib_input_ids=calib_inputs,
        device="cpu",
        energy_threshold=0.90,
        max_k=64,
        ablate_no_nullspace=False,
        merge_weights=True,
    )
    assert cons_merge["max_ortho_residual"] < 1e-5 and cons_merge["mean_captured_energy"] >= 0.90
    assert all(torch.allclose(ad.lora_B, torch.zeros_like(ad.lora_B)) for ad in adapters.values())

    # 7. Verify gpu_guard integration API
    ram_stats = gg.assert_ram_under(8.0)
    timer = gg.BurstTimer(20.0)
    assert timer.remaining_seconds() > 0.0

    return {
        "status": "passed",
        "zero_init_identity": True,
        "disjoint_train_samples": len(train_samples),
        "zero_suite_overlap": True,
        "reward_shaping": {
            "long_ok": r_long["reward"],
            "premature_ok": r_short["reward"],
            "premature_wrong": r_wrong["reward"],
        },
        "grpo_grad_norm": round(grad_norm_seen, 6),
        "mezo_step": mezo_metrics,
        "nullspace_consolidation": cons_merge,
        "ram_rss_gb": round(ram_stats["rss_gb"], 4),
        "gpu_guard_wired": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Track C (VeriSynth-NS): Chunked LoRA-GRPO + Nullspace Consolidation.")
    p.add_argument("--cpu-smoke-test", action="store_true", help="Run CPU unit tests only.")
    p.add_argument("--model-dir", default=str(ROOT / "models" / "base"))
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--rollout-batch-size", type=int, default=0, help="0=auto (G for <=1B, 1 for 1.5B)")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--beta-kl", type=float, default=0.04)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--calib-kl-weight", type=float, default=0.02)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "mezo"])
    p.add_argument("--mezo-eps", type=float, default=1e-3)
    p.add_argument("--offload-adam", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--categories", default=",".join(DEFAULT_CATEGORIES))
    p.add_argument("--depth-min", type=int, default=3)
    p.add_argument("--depth-max", type=int, default=8)
    p.add_argument("--train-seed", type=int, default=TRAIN_SEED_OFFSET)
    p.add_argument("--nullspace-energy", type=float, default=0.90)
    p.add_argument("--nullspace-max-k", type=int, default=128)
    p.add_argument("--ablate-no-nullspace", action="store_true")
    p.add_argument("--compare-ablation", action="store_true")
    p.add_argument("--baseline-report", default=None)
    p.add_argument("--eval-splits", default="val,ood")
    p.add_argument("--eval-max-new-tokens", type=int, default=320)
    p.add_argument("--max-minutes", type=float, default=20.0)
    p.add_argument("--report-out", default=str(DEFAULT_REPORT_PATH))
    p.add_argument("--save-ckpt", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cpu_smoke_test:
        res = run_cpu_smoke_test()
        print(json.dumps(res, indent=2))
        return 0
    res = run_verisynth_proxy(args)
    print(json.dumps({"track": res["track"], "steps_completed": res["steps_completed"], "elapsed_s": res["elapsed_s"], "consolidation": res["consolidation"], "ppl": res["eval"]["ppl"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
