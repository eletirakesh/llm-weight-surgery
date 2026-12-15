"""Track D — ThermoDiff: Smoothly-Annealed Masked Diffusion + Boltzmann Energy Remasking.

Implements the Phase 2 Track D specification from ``paradigm_ledger.md`` (Section 2.4 & 4):
- Frozen Qwen2.5 backbone with rank-16 Bi-LoRA on upper-half layers
  (``L12-L23`` for 0.5B / ``L14-L27`` for 1.5B).
- ``[MASK]`` mapped to unused embedding row ``id_mask = 151665`` initialized to the
  mean active vocab embedding (0 new parameters; ``logit[151665:] = -1e4`` at sampling).
- NaN-free smooth attention annealing:
    M_ij(alpha_bi) = -inf                           if i < T_p and j > i
                   = log(alpha_bi + exp(-20)(1-a))  if i, j >= T_p and j > i
                   = 0.0                            otherwise
- MDLM masked diffusion loss with w(tau) = min(1/tau, 10.0), T_c=32 chunked CE,
  and 15% causal NTP replay on CALIBRATION_PARAGRAPHS + training targets.
- Thermodynamic Boltzmann-Gibbs parallel remasking (S in {1, 12}) with
  ``--ablate-future-mask`` flag masking Y_{>t}.
- Strict ``diagnostics/gpu_guard.py`` integration and disjoint training seeds
  (``seed >= 10_000_000``).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import CALIBRATION_PARAGRAPHS
from diagnostics import gpu_guard as gg
from diagnostics import hard_5x_suite as h5x
from paradigms.common import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TARGET_MODULES,
    LoRALinear,
    TRAIN_SEED_OFFSET,
    _normalize_prompt,
    attach_lora_to_qwen,
    build_optimizer,
    calibration_kl_loss,
    chunked_ce_loss,
    disable_lora_context,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    get_suite_prompts,
    load_qwen_model,
    sample_training_batch,
)

ID_MASK: int = 151665
ACTIVE_VOCAB_LIMIT: int = 151665
ANNEAL_KAPPA: float = 20.0
MAX_TAU_WEIGHT: float = 10.0
CAUSAL_REPLAY_PROB: float = 0.15
BOLTZMANN_BETA_MAX: float = 4.0
DEFAULT_CANVAS_LEN: int = 64


def get_thermodiff_layer_indices(num_hidden_layers: int) -> list[int]:
    """Return upper-half layer indices (L12-L23 for 0.5B, L14-L27 for 1.5B)."""
    if num_hidden_layers == 24:
        return list(range(12, 24))
    if num_hidden_layers == 28:
        return list(range(14, 28))
    start = num_hidden_layers // 2
    return list(range(start, num_hidden_layers))


def _get_backbone_and_embeddings(model: nn.Module) -> tuple[nn.Module, nn.Embedding]:
    backbone = model.model if hasattr(model, "model") and isinstance(model.model, nn.Module) else model
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if isinstance(emb, nn.Embedding):
            return backbone, emb
    if hasattr(backbone, "embed_tokens") and isinstance(backbone.embed_tokens, nn.Embedding):
        return backbone, backbone.embed_tokens
    raise AttributeError("Could not locate input embedding table on model.")


def initialize_mask_embedding(
    model: nn.Module,
    id_mask: int = ID_MASK,
    active_vocab_limit: int | None = ACTIVE_VOCAB_LIMIT,
) -> int:
    """Initialize unused vocab row ``id_mask`` to the mean active vocab embedding."""
    _, embed = _get_backbone_and_embeddings(model)
    vocab_size = int(embed.weight.size(0))
    eff_id = id_mask if id_mask < vocab_size else vocab_size - 1
    limit = min(eff_id, active_vocab_limit) if active_vocab_limit is not None else eff_id
    limit = max(1, limit)
    with torch.no_grad():
        mean_emb = embed.weight[:limit].float().mean(dim=0).to(embed.weight.dtype)
        embed.weight[eff_id].copy_(mean_emb)
    embed.weight.requires_grad_(False)
    return eff_id


def attach_thermodiff_adapters(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: float = 32.0,
    id_mask: int = ID_MASK,
    active_vocab_limit: int | None = ACTIVE_VOCAB_LIMIT,
) -> tuple[dict[str, LoRALinear], int]:
    """Freeze backbone, initialize ``[MASK]`` row, and attach rank-16 Bi-LoRA."""
    backbone, _ = _get_backbone_and_embeddings(model)
    layers = backbone.layers if hasattr(backbone, "layers") else model.layers
    layer_indices = get_thermodiff_layer_indices(len(layers))
    adapters = attach_lora_to_qwen(
        model,
        layer_indices=layer_indices,
        target_modules=DEFAULT_TARGET_MODULES,
        r=r,
        alpha=alpha,
        freeze_base=True,
    )
    eff_mask_id = initialize_mask_embedding(
        model, id_mask=id_mask, active_vocab_limit=active_vocab_limit
    )
    return adapters, eff_mask_id


def compute_smooth_future_bias(alpha_bi: float, kappa: float = ANNEAL_KAPPA) -> float:
    """Compute NaN-free smooth upper-triangular log-bias ``log(a + e^-k * (1 - a))``."""
    a = min(1.0, max(0.0, float(alpha_bi)))
    if a >= 1.0:
        return 0.0
    val = a + math.exp(-float(kappa)) * (1.0 - a)
    return math.log(max(val, 1e-30))


def build_thermodiff_attention_mask(
    total_len: int,
    prompt_len: int,
    alpha_bi: float,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    ablate_future_mask: bool = False,
    kappa: float = ANNEAL_KAPPA,
) -> torch.Tensor:
    """Build 4D additive float attention mask ``(1, 1, T, T)`` for ThermoDiff.

    - Prompt queries (``i < prompt_len``) are always strictly causal (``j > i -> -inf``).
    - Response queries (``i >= prompt_len``) receive smooth future log-bias
      ``log(alpha_bi + exp(-kappa)*(1-alpha_bi))`` for ``j > i``, or ``-inf`` if
      ``ablate_future_mask=True``.
    """
    mask = torch.zeros((1, 1, total_len, total_len), dtype=dtype, device=device)
    if total_len <= 1:
        return mask

    idx = torch.arange(total_len, device=device)
    future_upper = idx.unsqueeze(0) > idx.unsqueeze(1)  # j > i

    if ablate_future_mask:
        mask[0, 0].masked_fill_(future_upper, float("-inf"))
        return mask

    prompt_rows = idx.unsqueeze(1) < int(prompt_len)
    mask[0, 0].masked_fill_(prompt_rows & future_upper, float("-inf"))

    resp_future = (~prompt_rows) & future_upper
    bias = compute_smooth_future_bias(alpha_bi, kappa=kappa)
    if bias != 0.0:
        mask[0, 0].masked_fill_(resp_future, bias)
    return mask


# ---------------------------------------------------------------------------
# Disjoint Coupled-Constraint & Symbolic/ARC Training Data Generator
# ---------------------------------------------------------------------------
def _generate_coupled_constraint_item(
    rng: random.Random,
    depth: int,
    idx: int,
) -> dict[str, Any]:
    """Generate a coupled-constraint task (exact word count + lipogram + sort/CSP)."""
    kind = idx % 3
    if kind == 0:
        # Coupled length + forbidden-letter lipogram selection & exact formatting
        forbidden = rng.choice(("e", "a", "o", "i"))
        target_k = rng.randint(4, 6)
        word_bank = [
            "plum", "fig", "pear", "kiwi", "lime", "mint", "corn", "bean",
            "dusk", "glow", "fern", "moss", "bolt", "rust", "clay", "salt",
            "zinc", "iron", "jade", "ruby", "opal", "onyx", "wolf", "lynx",
            "hawk", "crow", "wren", "crab", "frog", "moth", "star", "moon",
        ]
        valid = [w for w in word_bank if forbidden not in w]
        invalid = [w for w in word_bank if forbidden in w]
        chosen_valid = rng.sample(valid, target_k)
        chosen_invalid = rng.sample(invalid, min(len(invalid), 4))
        candidates = chosen_valid + chosen_invalid
        rng.shuffle(candidates)
        expected_words = sorted(w.upper() for w in chosen_valid)
        expected_str = ", ".join(expected_words)
        prompt = (
            f"Select ONLY the words from [{', '.join(candidates)}] that do NOT contain "
            f"the letter '{forbidden}'. Sort the selected words alphabetically in UPPERCASE, "
            f"separated by ', ', with exact count={target_k}.\n"
            "End with `#### <WORD1>, <WORD2>, ...`."
        )

        def _verify_words(resp: str, exp: list[str] = expected_words, forb: str = forbidden) -> tuple[bool, str, str]:
            raw_ext, src = h5x.extract_after_marker(resp)
            if not raw_ext:
                return False, "", f"missing ({src})"
            got = [w.strip().upper() for w in raw_ext.split(",") if w.strip()]
            ok = got == exp and all(forb.upper() not in w for w in got)
            return ok, raw_ext, f"{src}; expected={exp}, got={got}"

        return {
            "subtype": "coupled_lipogram_sort",
            "prompt": prompt,
            "expected": expected_str,
            "verifier": _verify_words,
        }

    if kind == 1:
        # Coupled arithmetic-constrained sequence assignment (bidirectional constraints)
        k = 4 if depth <= 5 else 5
        syms = ["X1", "X2", "X3", "X4", "X5"][:k]
        vals = [rng.randint(1, 9) for _ in range(k)]
        # Guarantee uniqueness by simple pairwise + sum constraints
        total_sum = sum(vals)
        adj_diffs = [vals[i + 1] - vals[i] for i in range(k - 1)]
        clues = [f"{syms[i + 1]} - {syms[i]} = {adj_diffs[i]}" for i in range(k - 1)]
        clues.append(f"Sum({' + '.join(syms)}) = {total_sum}")
        rng.shuffle(clues)
        expected_map = {syms[i]: vals[i] for i in range(k)}
        expected_str = ", ".join(f"{s}={expected_map[s]}" for s in syms)
        fmt_str = ", ".join(f"{s}=<int>" for s in syms)
        prompt = (
            f"Solve the coupled integer constraints for {', '.join(syms)}:\n"
            + "\n".join(f"- {c}" for c in clues)
            + f"\nEnd with `#### {fmt_str}`."
        )
        return {
            "subtype": "coupled_linear_system",
            "prompt": prompt,
            "expected": expected_str,
            "verifier": h5x._verify_kv_ints(expected_map),
        }

    # Coupled JSON/CSV slot permutation constraint
    keys = rng.sample(["alpha", "beta", "gamma", "delta", "omega"], 4)
    vals = [rng.randint(10, 49) for _ in range(4)]
    pairs = list(zip(keys, vals))
    sorted_pairs = sorted(pairs, key=lambda kv: kv[0])
    expected_str = ", ".join(f"{k}={v}" for k, v in sorted_pairs)
    expected_map = {k: v for k, v in sorted_pairs}
    prompt = (
        f"Reorder these key-value pairs alphabetically by key: "
        + ", ".join(f"{k}={v}" for k, v in pairs)
        + ".\nEnd with `#### <k1>=<v1>, <k2>=<v2>, ...`."
    )
    return {
        "subtype": "coupled_kv_sort",
        "prompt": prompt,
        "expected": expected_str,
        "verifier": h5x._verify_kv_ints(expected_map),
    }


def sample_thermodiff_training_item(
    step_seed: int,
    *,
    base_seed: int = TRAIN_SEED_OFFSET,
    depth_range: tuple[int, int] = (2, 8),
) -> dict[str, Any]:
    """Sample one strictly disjoint training item from symbolic_logic, arc_rule_induction, or coupled constraints."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed must be >= {TRAIN_SEED_OFFSET}, got {base_seed}.")

    mode = step_seed % 3
    if mode in (0, 1):
        cat = "symbolic_logic" if mode == 0 else "arc_rule_induction"
        batch = sample_training_batch(
            batch_size=1,
            categories=(cat,),
            depth_range=depth_range,
            step_seed=step_seed,
            base_seed=base_seed,
            include_suite_overlap_check=True,
        )
        return batch[0]

    suite_prompts = get_suite_prompts()
    for retry in range(32):
        key = f"thermodiff_coupled:{base_seed}:{step_seed}:{retry}"
        seed_int = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed_int)
        depth = rng.choice((3, 5, 8))
        cand = _generate_coupled_constraint_item(rng, depth=depth, idx=step_seed)
        if _normalize_prompt(cand["prompt"]) not in suite_prompts:
            return {
                "id": f"train_coupled_d{depth}_s{step_seed}",
                "category": "coupled_constraints",
                "subtype": cand["subtype"],
                "depth": depth,
                "prompt": cand["prompt"],
                "expected": cand["expected"],
                "verifier": cand["verifier"],
                "seed_used": int(base_seed) + int(step_seed),
            }
    raise RuntimeError(f"Failed to sample disjoint coupled constraint item at step {step_seed}.")


# ---------------------------------------------------------------------------
# MDLM Forward & Loss + 15% Causal Replay
# ---------------------------------------------------------------------------
def compute_mdlm_loss(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    alpha_bi: float,
    id_mask: int = ID_MASK,
    active_vocab_limit: int | None = ACTIVE_VOCAB_LIMIT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    ablate_future_mask: bool = False,
    rng: random.Random | None = None,
    tau_override: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute chunked MDLM masked diffusion loss with smooth attention annealing."""
    if prompt_ids.ndim != 2 or target_ids.ndim != 2:
        raise ValueError("prompt_ids and target_ids must be 2D [B, T] tensors.")
    if prompt_ids.size(0) != 1 or target_ids.size(0) != 1:
        raise ValueError("ThermoDiff micro-batch size must be 1 for 4 GB VRAM safety.")

    device = prompt_ids.device
    t_p = int(prompt_ids.size(1))
    t_r = int(target_ids.size(1))
    if t_p < 1 or t_r < 1:
        zero = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
        return zero, {"tau": 0.0, "w_tau": 0.0, "masked_frac": 0.0}

    if tau_override is not None:
        tau = float(tau_override)
    elif rng is not None:
        tau = rng.uniform(0.05, 1.0)
    else:
        tau = float(torch.empty((), device=device).uniform_(0.05, 1.0).item())
    tau = max(0.05, min(1.0, tau))
    w_tau = min(1.0 / tau, MAX_TAU_WEIGHT)

    mask_probs = torch.rand((1, t_r), device=device)
    mask_bool = mask_probs < tau
    if not bool(mask_bool.any().item()):
        mask_bool[0, t_r - 1] = True

    noisy_resp = target_ids.clone()
    noisy_resp[mask_bool] = int(id_mask)
    full_ids = torch.cat([prompt_ids, noisy_resp], dim=1)

    backbone, embed = _get_backbone_and_embeddings(model)
    attn_mask = build_thermodiff_attention_mask(
        t_p + t_r,
        t_p,
        alpha_bi=alpha_bi,
        dtype=embed.weight.dtype,
        device=device,
        ablate_future_mask=ablate_future_mask,
    )

    out = backbone(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)
    hidden = out.last_hidden_state[:, t_p - 1 : t_p + t_r - 1, :]

    labels = target_ids.clone()
    labels[~mask_bool] = -100

    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    ce_loss = chunked_ce_loss(
        hidden,
        labels,
        lm_head_weight=lm_w,
        lm_head_bias=lm_b,
        chunk_size=chunk_size,
        ignore_index=-100,
        reduction="mean",
        vocab_limit=active_vocab_limit,
    )
    loss = ce_loss * w_tau
    stats = {
        "tau": round(tau, 4),
        "w_tau": round(w_tau, 4),
        "masked_frac": round(float(mask_bool.float().mean().item()), 4),
        "ce_loss": float(ce_loss.detach().item()),
    }
    return loss, stats


def compute_causal_replay_loss(
    model: nn.Module,
    tokenizer: Any,
    *,
    step_idx: int,
    device: str | torch.device,
    adapters: Any = None,
    max_len: int = 160,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    active_vocab_limit: int | None = ACTIVE_VOCAB_LIMIT,
) -> torch.Tensor:
    """Compute 15% causal NTP + KL replay loss on ``CALIBRATION_PARAGRAPHS``."""
    para = CALIBRATION_PARAGRAPHS[int(step_idx) % len(CALIBRATION_PARAGRAPHS)]
    enc = tokenizer(
        para,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
    )
    input_ids = enc["input_ids"].to(device)
    if input_ids.size(1) < 2:
        return torch.zeros((), device=device, dtype=torch.float32)

    backbone, _ = _get_backbone_and_embeddings(model)
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    target_adapters = adapters if adapters is not None else model

    with torch.no_grad():
        with disable_lora_context(target_adapters):
            ref_out = backbone(input_ids=input_ids, use_cache=False)
            ref_hidden = ref_out.last_hidden_state[:, :-1, :].detach()

    stu_out = backbone(input_ids=input_ids, use_cache=False)
    stu_hidden = stu_out.last_hidden_state[:, :-1, :]

    ce = chunked_ce_loss(
        stu_hidden,
        input_ids[:, 1:],
        lm_head_weight=lm_w,
        lm_head_bias=lm_b,
        chunk_size=chunk_size,
        vocab_limit=active_vocab_limit,
    )
    from paradigms.common import chunked_kl_loss

    kl = chunked_kl_loss(
        stu_hidden,
        ref_hidden,
        lm_head_weight=lm_w,
        lm_head_bias=lm_b,
        chunk_size=chunk_size,
    )
    return 0.25 * ce + kl


# ---------------------------------------------------------------------------
# Thermodynamic Boltzmann-Gibbs Energy Remasking Sampler
# ---------------------------------------------------------------------------
def compute_constraint_violation_energy(
    token_ids: torch.Tensor,
    tokenizer: Any,
    *,
    eos_token_id: int | None = None,
    id_mask: int = ID_MASK,
) -> torch.Tensor:
    """Compute local structural/constraint violation energy ``psi_viol`` over canvas ``[T]``."""
    t_len = int(token_ids.numel())
    viol = torch.zeros((t_len,), dtype=torch.float32, device=token_ids.device)
    ids_list = token_ids.detach().cpu().tolist()

    # 1. Penalize unmasked [MASK] residue or immediate consecutive token stutter
    for i, tid in enumerate(ids_list):
        if tid == id_mask:
            viol[i] += 5.0
        if i > 0 and tid == ids_list[i - 1] and (eos_token_id is None or tid != eos_token_id):
            viol[i] += 0.5

    # 2. Check marker placement: reward presence of '####' only after prefix or penalize missing
    if tokenizer is not None:
        try:
            decoded = tokenizer.decode(ids_list, skip_special_tokens=True)
            if "####" not in decoded:
                # Encourage marker formation in early-to-mid slots if missing globally
                for i in range(min(4, t_len)):
                    viol[i] += 1.0
            else:
                # Penalize premature marker at index 0 if answer needs space
                marker_pos = decoded.find("####")
                if marker_pos == 0 and t_len > 8:
                    viol[0] += 0.5
        except Exception:
            pass

    return viol


def _sample_chunked_boltzmann(
    hidden: torch.Tensor,
    lm_w: torch.Tensor,
    lm_b: torch.Tensor | None,
    *,
    beta: float,
    active_vocab_limit: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    greedy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample tokens and compute exact ``-log p_theta(tok)`` in ``T_c=32`` chunks."""
    # hidden: [1, T, H]
    flat_h = hidden.squeeze(0)
    t_len = flat_h.size(0)
    sampled_ids: list[torch.Tensor] = []
    neg_log_probs: list[torch.Tensor] = []

    for start in range(0, t_len, max(1, int(chunk_size))):
        end = min(start + max(1, int(chunk_size)), t_len)
        logits_c = F.linear(
            flat_h[start:end].to(lm_w.dtype), lm_w, lm_b
        ).float()
        if active_vocab_limit < logits_c.size(-1):
            logits_c[:, active_vocab_limit:] = -1e4

        log_p_base = F.log_softmax(logits_c, dim=-1)
        if greedy or beta >= 50.0:
            tok_c = logits_c.argmax(dim=-1)
        else:
            probs_beta = F.softmax(logits_c * float(beta), dim=-1)
            tok_c = torch.multinomial(probs_beta, num_samples=1).squeeze(-1)

        tok_lp = log_p_base.gather(-1, tok_c.unsqueeze(-1)).squeeze(-1)
        sampled_ids.append(tok_c)
        neg_log_probs.append(-tok_lp)

    return torch.cat(sampled_ids, dim=0), torch.cat(neg_log_probs, dim=0)


@torch.no_grad()
def thermodiff_generate(
    model: nn.Module,
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    *,
    num_sweeps: int = 12,
    canvas_len: int = DEFAULT_CANVAS_LEN,
    id_mask: int = ID_MASK,
    active_vocab_limit: int | None = ACTIVE_VOCAB_LIMIT,
    ablate_future_mask: bool = False,
    beta_max: float = BOLTZMANN_BETA_MAX,
    lambda_inv: float = 0.5,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_new_tokens_causal: int = 96,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Decode response via S=1 causal AR or S>1 Boltzmann-Gibbs parallel remasking."""
    device = prompt_ids.device
    backbone, embed = _get_backbone_and_embeddings(model)
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    vocab_lim = (
        min(int(lm_w.size(0)), int(active_vocab_limit))
        if active_vocab_limit is not None
        else int(lm_w.size(0))
    )
    eos_id = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None

    if num_sweeps <= 1:
        # S=1 causal greedy baseline (with logit[id_mask:] = -1e4)
        cur_ids = prompt_ids.clone()
        gen_tokens: list[int] = []
        past_key_values = None
        next_in = cur_ids
        for _ in range(int(max_new_tokens_causal)):
            out = backbone(
                input_ids=next_in,
                cache=past_key_values,
                use_cache=True,
            )
            past_key_values = getattr(out, "cache", None)
            if past_key_values is None:
                past_key_values = getattr(out, "past_key_values", None)
            last_h = out.last_hidden_state[:, -1, :]
            logits = F.linear(last_h.to(lm_w.dtype), lm_w, lm_b).float()
            if vocab_lim < logits.size(-1):
                logits[:, vocab_lim:] = -1e4
            next_tok = int(logits.argmax(dim=-1).item())
            gen_tokens.append(next_tok)
            if eos_id is not None and next_tok == int(eos_id):
                break
            next_in = torch.tensor([[next_tok]], dtype=prompt_ids.dtype, device=device)
        out_tensor = torch.tensor(gen_tokens, dtype=prompt_ids.dtype, device=device)
        return out_tensor, {"sweeps_used": 1, "mode": "causal_s1"}

    t_p = int(prompt_ids.size(1))
    t_r = int(canvas_len)
    attn_mask = build_thermodiff_attention_mask(
        t_p + t_r,
        t_p,
        alpha_bi=1.0,
        dtype=embed.weight.dtype,
        device=device,
        ablate_future_mask=ablate_future_mask,
    )

    # Sweep 0: initialize Y^(0) = [MASK]^T and evaluate full canvas
    canvas = torch.full((1, t_r), int(id_mask), dtype=prompt_ids.dtype, device=device)
    full_ids = torch.cat([prompt_ids, canvas], dim=1)
    out = backbone(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)
    pred_h = out.last_hidden_state[:, t_p - 1 : t_p + t_r - 1, :]
    cand_tokens, neg_lp = _sample_chunked_boltzmann(
        pred_h,
        lm_w,
        lm_b,
        beta=1.0,
        active_vocab_limit=vocab_lim,
        chunk_size=chunk_size,
        greedy=False,
    )
    canvas[0] = cand_tokens
    viol = compute_constraint_violation_energy(
        canvas[0], tokenizer, eos_token_id=eos_id, id_mask=id_mask
    )
    energy = neg_lp + float(lambda_inv) * viol

    sweeps_used = 1
    for s in range(1, int(num_sweeps)):
        sweeps_used = s + 1
        rho_s = math.cos(math.pi * float(s) / (2.0 * float(num_sweeps))) ** 2
        k_remask = max(1, min(t_r, int(round(rho_s * t_r))))

        _, topk_idx = torch.topk(energy, k=k_remask, largest=True)
        remask_mask = torch.zeros((t_r,), dtype=torch.bool, device=device)
        remask_mask[topk_idx] = True

        masked_canvas = canvas.clone()
        masked_canvas[0, remask_mask] = int(id_mask)
        full_ids = torch.cat([prompt_ids, masked_canvas], dim=1)
        out = backbone(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)
        pred_h = out.last_hidden_state[:, t_p - 1 : t_p + t_r - 1, :]

        beta_s = 1.0 + (float(beta_max) - 1.0) * (float(s) / float(num_sweeps))
        is_final = s == int(num_sweeps) - 1
        new_toks, new_nlp = _sample_chunked_boltzmann(
            pred_h,
            lm_w,
            lm_b,
            beta=beta_s,
            active_vocab_limit=vocab_lim,
            chunk_size=chunk_size,
            greedy=is_final,
        )

        prev_canvas = canvas[0].clone()
        canvas[0, remask_mask] = new_toks[remask_mask]
        neg_lp[remask_mask] = new_nlp[remask_mask]

        viol = compute_constraint_violation_energy(
            canvas[0], tokenizer, eos_token_id=eos_id, id_mask=id_mask
        )
        energy = neg_lp + float(lambda_inv) * viol

        if s >= 2 and torch.equal(canvas[0], prev_canvas) and not bool((canvas[0] == id_mask).any().item()):
            break

    # Safety cleanup if any [MASK] survived final sweep
    if bool((canvas[0] == id_mask).any().item()):
        full_ids = torch.cat([prompt_ids, canvas], dim=1)
        out = backbone(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)
        pred_h = out.last_hidden_state[:, t_p - 1 : t_p + t_r - 1, :]
        final_toks, _ = _sample_chunked_boltzmann(
            pred_h, lm_w, lm_b, beta=10.0, active_vocab_limit=vocab_lim, chunk_size=chunk_size, greedy=True
        )
        rem = canvas[0] == id_mask
        canvas[0, rem] = final_toks[rem]

    out_ids = canvas[0]
    if eos_id is not None:
        eos_hits = (out_ids == int(eos_id)).nonzero(as_tuple=False)
        if eos_hits.numel() > 0:
            out_ids = out_ids[: int(eos_hits[0].item())]

    return out_ids, {
        "sweeps_used": sweeps_used,
        "mode": "boltzmann_ablate_future" if ablate_future_mask else "boltzmann_bidirectional",
        "final_mean_energy": round(float(energy.mean().item()), 4),
    }


def decode_response_ids(tokenizer: Any, token_ids: torch.Tensor) -> str:
    return str(tokenizer.decode(token_ids.detach().cpu().tolist(), skip_special_tokens=True))


# ---------------------------------------------------------------------------
# CPU Smoke Test (includes Qwen2Attention bidirectional mask proof!)
# ---------------------------------------------------------------------------
def run_cpu_smoke_test() -> dict[str, Any]:
    """Run CPU-only verification of Qwen2Attention bidirectionality, MDLM, and sampler."""
    t0 = time.perf_counter()
    torch.manual_seed(1234)

    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2Attention,
        Qwen2Config,
        Qwen2ForCausalLM,
        Qwen2RotaryEmbedding,
    )

    # 1. Direct Qwen2Attention (transformers 5.27.1 SDPA) bidirectional mask proof
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    cfg._attn_implementation = "sdpa"
    attn_mod = Qwen2Attention(cfg, layer_idx=0).eval()
    assert attn_mod.config._attn_implementation == "sdpa", f"Expected sdpa, got {attn_mod.config._attn_implementation}"
    rotary = Qwen2RotaryEmbedding(cfg)
    seq_t = 8
    prompt_t = 3
    h_base = torch.randn((1, seq_t, cfg.hidden_size), dtype=torch.float32)
    h_future_mod = h_base.clone()
    h_future_mod[0, seq_t - 1] += 3.0  # perturb last response token
    pos_ids = torch.arange(seq_t).unsqueeze(0)
    pos_emb = rotary(h_base, pos_ids)

    mask_bi = build_thermodiff_attention_mask(
        seq_t, prompt_t, alpha_bi=1.0, dtype=torch.float32, device="cpu", ablate_future_mask=False
    )
    mask_causal = build_thermodiff_attention_mask(
        seq_t, prompt_t, alpha_bi=1.0, dtype=torch.float32, device="cpu", ablate_future_mask=True
    )
    assert not torch.isnan(mask_bi).any() and not torch.isnan(mask_causal).any()

    with torch.no_grad():
        out_bi_1, _ = attn_mod(h_base, position_embeddings=pos_emb, attention_mask=mask_bi)
        out_bi_2, _ = attn_mod(h_future_mod, position_embeddings=pos_emb, attention_mask=mask_bi)
        out_ca_1, _ = attn_mod(h_base, position_embeddings=pos_emb, attention_mask=mask_causal)
        out_ca_2, _ = attn_mod(h_future_mod, position_embeddings=pos_emb, attention_mask=mask_causal)

    qwen2attn_prompt_diff_bi = float((out_bi_1[0, 1] - out_bi_2[0, 1]).abs().max().item())
    qwen2attn_resp_diff_bi = float((out_bi_1[0, prompt_t] - out_bi_2[0, prompt_t]).abs().max().item())
    qwen2attn_resp_diff_causal = float((out_ca_1[0, prompt_t] - out_ca_2[0, prompt_t]).abs().max().item())
    assert qwen2attn_prompt_diff_bi == 0.0, f"Prompt leaked future token: {qwen2attn_prompt_diff_bi}"
    assert qwen2attn_resp_diff_bi > 1e-3, f"SDPA silently forced causal! diff={qwen2attn_resp_diff_bi}"
    assert qwen2attn_resp_diff_causal == 0.0, f"Causal ablation leaked future: {qwen2attn_resp_diff_causal}"

    # 2. Full Qwen2ForCausalLM (bfloat16 + sdpa) bidirectional & smooth alpha_bi NaN-free check
    qwen_lm = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    qwen_lm.config._attn_implementation = "sdpa"
    assert qwen_lm.config._attn_implementation == "sdpa"
    x1 = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]])
    x2 = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 99]])
    for a_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        m_a = build_thermodiff_attention_mask(
            seq_t, prompt_t, alpha_bi=a_val, dtype=torch.bfloat16, device="cpu"
        )
        assert not torch.isnan(m_a).any(), f"NaN in mask at alpha_bi={a_val}"
        with torch.no_grad():
            o_a = qwen_lm.model(input_ids=x1, attention_mask=m_a, use_cache=False)
        assert not torch.isnan(o_a.last_hidden_state).any(), f"NaN in hidden states at alpha_bi={a_val}"

    m_full_bi = build_thermodiff_attention_mask(
        seq_t, prompt_t, alpha_bi=1.0, dtype=torch.bfloat16, device="cpu"
    )
    with torch.no_grad():
        lm_o1 = qwen_lm.model(input_ids=x1, attention_mask=m_full_bi, use_cache=False).last_hidden_state
        lm_o2 = qwen_lm.model(input_ids=x2, attention_mask=m_full_bi, use_cache=False).last_hidden_state
    lm_prompt_diff = float((lm_o1[0, 1] - lm_o2[0, 1]).float().abs().max().item())
    lm_resp_diff = float((lm_o1[0, prompt_t] - lm_o2[0, prompt_t]).float().abs().max().item())
    assert lm_prompt_diff == 0.0, f"Full Qwen2Model prompt leaked future: {lm_prompt_diff}"
    assert lm_resp_diff > 1e-3, f"Full Qwen2Model SDPA ignored 4D bidirectional mask: {lm_resp_diff}"

    # 3. Bi-LoRA zero-init identity, [MASK] init, MDLM backward & gradient isolation
    with torch.no_grad():
        base_out = qwen_lm.model(input_ids=x1, attention_mask=m_full_bi, use_cache=False).last_hidden_state.clone()

    tiny_mask_id = 250
    adapters, eff_mask_id = attach_thermodiff_adapters(
        qwen_lm, r=4, alpha=8.0, id_mask=tiny_mask_id, active_vocab_limit=tiny_mask_id
    )
    assert eff_mask_id == tiny_mask_id
    assert len(adapters) == 2 * 7  # upper half of 4 layers = 2 layers * 7 modules
    with torch.no_grad():
        init_out = qwen_lm.model(input_ids=x1, attention_mask=m_full_bi, use_cache=False).last_hidden_state
    assert torch.allclose(base_out, init_out, atol=1e-5), "Zero-init Bi-LoRA must match base identically"

    # Check mean vocab embedding init
    _, emb = _get_backbone_and_embeddings(qwen_lm)
    expected_mean = emb.weight[:tiny_mask_id].float().mean(dim=0).to(emb.weight.dtype)
    assert torch.allclose(emb.weight[tiny_mask_id], expected_mean, atol=1e-4)

    qwen_lm.train()
    opt = build_optimizer(qwen_lm.parameters(), lr=1e-3, offload_to_cpu=False)
    opt.zero_grad()
    loss, mdlm_stats = compute_mdlm_loss(
        qwen_lm,
        prompt_ids=x1[:, :4],
        target_ids=x1[:, 4:],
        alpha_bi=1.0,
        id_mask=tiny_mask_id,
        active_vocab_limit=tiny_mask_id,
        chunk_size=2,
        tau_override=0.5,
    )
    assert torch.isfinite(loss) and mdlm_stats["w_tau"] == 2.0
    loss.backward()
    trainable_grads = [
        p.grad.abs().sum().item()
        for p in qwen_lm.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(trainable_grads) > 0 and sum(trainable_grads) > 0.0
    assert emb.weight.grad is None, "Frozen embeddings must have zero/None grad"
    opt.step()

    with disable_lora_context(adapters):
        with torch.no_grad():
            ref_out = qwen_lm.model(input_ids=x1, attention_mask=m_full_bi, use_cache=False).last_hidden_state
            assert torch.allclose(base_out, ref_out, atol=1e-5)

    # 4. Boltzmann sampler S=1 vs S=4 & --ablate-future-mask check
    qwen_lm.eval()
    s1_ids, s1_meta = thermodiff_generate(
        qwen_lm, None, x1[:, :4], num_sweeps=1, canvas_len=6, id_mask=tiny_mask_id,
        active_vocab_limit=tiny_mask_id, max_new_tokens_causal=6,
    )
    s4_ids, s4_meta = thermodiff_generate(
        qwen_lm, None, x1[:, :4], num_sweeps=4, canvas_len=6, id_mask=tiny_mask_id,
        active_vocab_limit=tiny_mask_id, ablate_future_mask=False,
    )
    s4_ab_ids, s4_ab_meta = thermodiff_generate(
        qwen_lm, None, x1[:, :4], num_sweeps=4, canvas_len=6, id_mask=tiny_mask_id,
        active_vocab_limit=tiny_mask_id, ablate_future_mask=True,
    )
    assert not bool((s4_ids >= tiny_mask_id).any().item()), "MASK or out-of-range ID sampled!"
    assert not bool((s4_ab_ids >= tiny_mask_id).any().item()), "MASK sampled in ablated mode!"
    assert s1_meta["mode"] == "causal_s1"
    assert s4_meta["mode"] == "boltzmann_bidirectional"
    assert s4_ab_meta["mode"] == "boltzmann_ablate_future"

    # 5. Disjoint seed check vs all hard_5x_suite splits + format_chat_prompt
    suite_prompts = get_suite_prompts()
    sampled = [sample_thermodiff_training_item(step_seed=s) for s in range(18)]
    for item in sampled:
        assert item["seed_used"] >= TRAIN_SEED_OFFSET
        assert _normalize_prompt(item["prompt"]) not in suite_prompts, f"Overlap on {item['id']}"
        formatted = format_chat_prompt(item["prompt"], tokenizer=None)
        assert item["prompt"] in formatted
        ok, _, _ = item["verifier"](f"Step 1.\n#### {item['expected']}")
        assert ok, f"Verifier failed on oracle expected for {item['id']}"

    return {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "attn_implementation": attn_mod.config._attn_implementation,
        "qwen2attn_prompt_diff_bi": qwen2attn_prompt_diff_bi,
        "qwen2attn_resp_diff_bi": round(qwen2attn_resp_diff_bi, 6),
        "qwen2attn_resp_diff_causal": qwen2attn_resp_diff_causal,
        "qwen2model_bf16_prompt_diff_bi": lm_prompt_diff,
        "qwen2model_bf16_resp_diff_bi": round(lm_resp_diff, 6),
        "mdlm_loss": round(float(loss.item()), 4),
        "mdlm_w_tau": mdlm_stats["w_tau"],
        "s1_len": int(s1_ids.numel()),
        "s4_len": int(s4_ids.numel()),
        "s4_ablate_len": int(s4_ab_ids.numel()),
        "disjoint_train_items_checked": len(sampled),
        "suite_prompts_checked": len(suite_prompts),
    }


# ---------------------------------------------------------------------------
# Fast-Fail GPU Proxy Runner (<= 20 min, Guarded by gpu_guard.py)
# ---------------------------------------------------------------------------
def _compute_thermodiff_verdict(
    *,
    acc_s1: float,
    acc_s12: float,
    acc_ablate: float,
    ppl_ratio: float | None,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    mult_s12_vs_s1 = (acc_s12 / acc_s1) if acc_s1 > 0.0 else (float("inf") if acc_s12 > 0.0 else 1.0)
    edge_over_ablate_pts = (acc_s12 - acc_ablate) * 100.0

    if ppl_ratio is not None and ppl_ratio > 1.05:
        reasons.append(f"causal ppl_ratio={ppl_ratio:.4f} > 1.05")
    if mult_s12_vs_s1 < 3.0 and acc_s12 < 0.15:
        reasons.append(f"S=12/S=1 ratio={mult_s12_vs_s1:.2f}x < 3.0x")
    if edge_over_ablate_pts < 5.0 and acc_s12 <= acc_ablate:
        reasons.append(f"S=12 vs future-masked edge={edge_over_ablate_pts:+.1f} pts <= 0")

    if ppl_ratio is not None and ppl_ratio > 1.05:
        return "KILL", reasons
    if mult_s12_vs_s1 >= 4.0 and edge_over_ablate_pts >= 15.0:
        return "ADVANCE", ["S=12 >= 4.0x S=1 with >= +15 pts future-mask edge and PPL <= 1.05x"]
    if mult_s12_vs_s1 < 3.0 or acc_s12 <= acc_ablate:
        return "KILL", reasons or ["Failed 3.0x S=12/S=1 or future-mask ablation gate"]
    return "BORDERLINE_HOLD", reasons or ["Between KILL (3x) and ADVANCE (4x / +15pts)"]


def run_fast_fail_proxy(
    *,
    model_dir: str | Path = ROOT / "models" / "base",
    steps: int = 400,
    anneal_steps: int = 200,
    lr: float = 2e-4,
    max_seq_len: int = 384,
    canvas_len: int = DEFAULT_CANVAS_LEN,
    eval_sweeps: int = 12,
    ablate_future_mask_only: bool = False,
    offload_adam: bool = False,
    baseline_report: str | Path | None = None,
    report_out: str | Path = ROOT / "diagnostics" / "proxy_results" / "track_d_proxy.json",
    max_burst_minutes: float = 20.0,
) -> dict[str, Any]:
    """Run guarded Track D fast-fail proxy training and evaluation on CUDA."""
    t0 = time.perf_counter()
    gg.configure_cuda_memory(expandable_segments=True)

    baseline_ppl: float | None = None
    baseline_val_acc: float | None = None
    baseline_ood_acc: float | None = None
    baseline_val_depth: int | None = None
    if baseline_report and Path(baseline_report).exists():
        b_data = json.loads(Path(baseline_report).read_text(encoding="utf-8"))
        baseline_ppl = b_data.get("ppl")
        b_splits = b_data.get("splits") or {}
        if "val" in b_splits:
            baseline_val_acc = b_splits["val"].get("accuracy")
            baseline_val_depth = b_splits["val"].get("max_reliable_depth")
        if "ood" in b_splits:
            baseline_ood_acc = b_splits["ood"].get("accuracy")

    watchdog = gg.ThermalWatchdog(max_temp_c=80.0, resume_temp_c=70.0, poll_s=5.0)
    timer = gg.BurstTimer(max_minutes=max_burst_minutes)
    peak_vram_gb = 0.0
    peak_smi_gb = 0.0
    max_temp_c: float | None = None

    def _check_guards() -> None:
        nonlocal peak_vram_gb, peak_smi_gb, max_temp_c
        timer.check()
        gg.assert_ram_under(8.0)
        t_res = watchdog.check_and_cool()
        for k in ("initial_temp_c", "temp_c"):
            tv = t_res.get(k)
            if isinstance(tv, (int, float)):
                max_temp_c = float(tv) if max_temp_c is None else max(max_temp_c, float(tv))
        v_stats = gg.assert_vram_under(3.6)
        peak_vram_gb = max(peak_vram_gb, v_stats["peak_reserved_gb"], v_stats["peak_allocated_gb"])
        if "nvidia_smi_used_gb" in v_stats:
            peak_smi_gb = max(peak_smi_gb, v_stats["nvidia_smi_used_gb"])

    model = None
    tokenizer = None
    with gg.SingleGPULock(label="track_d_thermodiff"):
        try:
            _check_guards()
            torch.cuda.reset_peak_memory_stats()

            model, tokenizer = load_qwen_model(model_dir, device="cuda", dtype=torch.bfloat16)
            adapters, eff_mask_id = attach_thermodiff_adapters(model, r=16, alpha=32.0)
            has_chat = bool(getattr(tokenizer, "chat_template", None))

            if baseline_ppl is None:
                model.eval()
                with disable_lora_context(adapters):
                    baseline_ppl = h5x.compute_calibration_ppl(model, tokenizer, torch, device="cuda")

            # Enable gradient checkpointing for memory safety (with input require grads so Bi-LoRA gets grads)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

            trainable_params = [p for p in model.parameters() if p.requires_grad]
            opt = build_optimizer(trainable_params, lr=lr, weight_decay=0.01, offload_to_cpu=offload_adam)
            rng = random.Random(TRAIN_SEED_OFFSET + 404)

            model.train()
            train_losses: list[float] = []
            replay_losses: list[float] = []
            steps_completed = 0

            for step in range(steps):
                # Reserve >= 5.5 minutes for multi-mode validation + PPL eval
                if timer.remaining_minutes() < 5.5:
                    break
                if step % 10 == 0:
                    _check_guards()

                alpha_bi = min(1.0, float(step + 1) / float(max(1, anneal_steps)))
                opt.zero_grad(set_to_none=True)

                if rng.random() < CAUSAL_REPLAY_PROB:
                    loss = compute_causal_replay_loss(
                        model,
                        tokenizer,
                        step_idx=step,
                        device="cuda",
                        adapters=adapters,
                        max_len=160,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                        active_vocab_limit=ACTIVE_VOCAB_LIMIT,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    opt.step()
                    replay_losses.append(float(loss.detach().item()))
                else:
                    item = sample_thermodiff_training_item(step_seed=step, depth_range=(1, 8))
                    prompt_str = format_chat_prompt(item["prompt"], tokenizer=tokenizer)
                    p_ids = tokenizer(
                        prompt_str, return_tensors="pt", add_special_tokens=not has_chat
                    )["input_ids"]
                    target_text = f"#### {item['expected']}"
                    eos_tok = tokenizer.eos_token or ""
                    r_ids = tokenizer(
                        target_text + eos_tok, return_tensors="pt", add_special_tokens=False
                    )["input_ids"]

                    max_p = max(32, int(max_seq_len) - int(r_ids.size(1)))
                    if p_ids.size(1) > max_p:
                        p_ids = p_ids[:, -max_p:]
                    if r_ids.size(1) > canvas_len:
                        r_ids = r_ids[:, :canvas_len]

                    p_ids = p_ids.to("cuda")
                    r_ids = r_ids.to("cuda")

                    loss, _ = compute_mdlm_loss(
                        model,
                        p_ids,
                        r_ids,
                        alpha_bi=alpha_bi,
                        id_mask=eff_mask_id,
                        active_vocab_limit=ACTIVE_VOCAB_LIMIT,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                        ablate_future_mask=ablate_future_mask_only,
                        rng=rng,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    opt.step()
                    train_losses.append(float(loss.detach().item()))

                steps_completed += 1

            # Evaluation phase
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            model.eval()
            _check_guards()

            active_ppl = h5x.compute_calibration_ppl(model, tokenizer, torch, device="cuda")
            ppl_info = h5x.evaluate_ppl_retention(active_ppl, baseline_ppl)
            with disable_lora_context(adapters):
                off_ppl = h5x.compute_calibration_ppl(model, tokenizer, torch, device="cuda")

            suite = h5x.build_suite()
            # Focus proxy evaluation on Track D target categories (symbolic_logic, arc_rule_induction) + full val/ood
            val_specs = suite["val"]
            ood_specs = suite["ood"]

            def _eval_split(
                specs: tuple[dict[str, Any], ...],
                split_name: str,
                sweeps: int,
                ablate_future: bool,
                base_acc: float | None,
                base_depth: int | None,
            ) -> dict[str, Any]:
                resps: list[str] = []
                for idx_i, sp in enumerate(specs):
                    if idx_i % 8 == 0:
                        _check_guards()
                    ptxt = format_chat_prompt(sp["prompt"], tokenizer=tokenizer)
                    pids = tokenizer(
                        ptxt, return_tensors="pt", add_special_tokens=not has_chat
                    )["input_ids"].to("cuda")
                    if pids.size(1) > 768:
                        pids = pids[:, -768:]
                    out_ids, _ = thermodiff_generate(
                        model,
                        tokenizer,
                        pids,
                        num_sweeps=sweeps,
                        canvas_len=canvas_len,
                        id_mask=eff_mask_id,
                        active_vocab_limit=ACTIVE_VOCAB_LIMIT,
                        ablate_future_mask=ablate_future,
                        max_new_tokens_causal=canvas_len,
                    )
                    resps.append(decode_response_ids(tokenizer, out_ids))
                return h5x.score_predictions(
                    specs,
                    resps,
                    split_name=split_name,
                    include_dev_traces=False,
                    baseline_accuracy=base_acc,
                    baseline_max_depth=base_depth,
                )

            # Evaluate val under S=1 causal, S=12 bidirectional, and S=12 future-masked ablation
            # Subset symbolic_logic + arc_rule_induction first for fast S=1 / ablation comparison
            target_cats = {"symbolic_logic", "arc_rule_induction"}
            val_target_specs = tuple(s for s in val_specs if s["category"] in target_cats)
            val_s1_target = _eval_split(val_target_specs, "val", 1, True, baseline_val_acc, baseline_val_depth)
            val_s12_all = _eval_split(val_specs, "val", eval_sweeps, ablate_future_mask_only, baseline_val_acc, baseline_val_depth)
            val_ablate_target = _eval_split(val_target_specs, "val", eval_sweeps, True, baseline_val_acc, baseline_val_depth)

            ood_s12_all = None
            if timer.remaining_minutes() >= 1.5:
                ood_s12_all = _eval_split(ood_specs, "ood", eval_sweeps, ablate_future_mask_only, baseline_ood_acc, None)

            val_s12_target_passed = sum(
                val_s12_all["by_category"][c]["passed"] for c in target_cats
            )
            val_s12_target_total = sum(
                val_s12_all["by_category"][c]["total"] for c in target_cats
            )
            val_s12_target_acc = round(val_s12_target_passed / max(1, val_s12_target_total), 4)

            verdict, verdict_reasons = _compute_thermodiff_verdict(
                acc_s1=val_s1_target["accuracy"],
                acc_s12=val_s12_target_acc,
                acc_ablate=val_ablate_target["accuracy"],
                ppl_ratio=ppl_info.get("ppl_ratio"),
            )

            report = {
                "track": "D_ThermoDiff",
                "model_dir": str(model_dir),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "steps_completed": steps_completed,
                "anneal_steps": anneal_steps,
                "mean_mdlm_loss": round(sum(train_losses) / max(1, len(train_losses)), 4),
                "mean_replay_loss": round(sum(replay_losses) / max(1, len(replay_losses)), 4),
                "peak_vram_gb": round(peak_vram_gb, 4),
                "peak_nvidia_smi_used_gb": round(peak_smi_gb, 4),
                "max_temp_c": round(max_temp_c, 1) if max_temp_c is not None else None,
                "cooldown_events": watchdog.cooldown_events,
                "ppl_active": active_ppl,
                "ppl_adapter_off": off_ppl,
                **ppl_info,
                "val_s1_target": val_s1_target,
                "val_s12_all": val_s12_all,
                "val_s12_target_accuracy": val_s12_target_acc,
                "val_ablate_future_target": val_ablate_target,
                "ood_s12_all": ood_s12_all,
                "ablation_delta_pts": round((val_s12_target_acc - val_ablate_target["accuracy"]) * 100.0, 2),
                "s12_over_s1_ratio": round(
                    val_s12_target_acc / val_s1_target["accuracy"], 3
                ) if val_s1_target["accuracy"] > 0 else None,
                "verdict": verdict,
                "verdict_reasons": verdict_reasons,
            }
            out_path = Path(report_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return report
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track D — ThermoDiff (Bi-LoRA Masked Diffusion)")
    parser.add_argument("--cpu-smoke-test", action="store_true", help="Run CPU unit tests (0 GPU usage).")
    parser.add_argument("--run-proxy", action="store_true", help="Run guarded 0.5B GPU fast-fail proxy.")
    parser.add_argument("--model-dir", default=str(ROOT / "models" / "base"))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--anneal-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=384)
    parser.add_argument("--canvas-len", type=int, default=DEFAULT_CANVAS_LEN)
    parser.add_argument("--eval-sweeps", type=int, default=12)
    parser.add_argument("--ablate-future-mask", action="store_true", help="Force strictly causal mask on Y_{>t}.")
    parser.add_argument("--offload-adam", action="store_true", help="Use CPUOffloadAdamW (for 1.5B path).")
    parser.add_argument("--baseline-report", default=str(ROOT / "diagnostics" / "hard5x_base_0p5b.json"))
    parser.add_argument("--report-out", default=str(ROOT / "diagnostics" / "proxy_results" / "track_d_proxy.json"))
    parser.add_argument("--max-burst-minutes", type=float, default=20.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cpu_smoke_test:
        res = run_cpu_smoke_test()
        print(json.dumps(res, indent=2))
        return 0
    if args.run_proxy:
        res = run_fast_fail_proxy(
            model_dir=args.model_dir,
            steps=args.steps,
            anneal_steps=args.anneal_steps,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            canvas_len=args.canvas_len,
            eval_sweeps=args.eval_sweeps,
            ablate_future_mask_only=bool(args.ablate_future_mask),
            offload_adam=bool(args.offload_adam),
            baseline_report=args.baseline_report,
            report_out=args.report_out,
            max_burst_minutes=args.max_burst_minutes,
        )
        print(json.dumps({k: res[k] for k in ("track", "elapsed_s", "steps_completed", "peak_vram_gb", "peak_nvidia_smi_used_gb", "max_temp_c", "ppl_active", "ppl_ratio", "val_s12_target_accuracy", "ablation_delta_pts", "verdict", "verdict_reasons")}, indent=2))
        return 0
    build_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
