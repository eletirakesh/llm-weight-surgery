"""Shared pure-PyTorch primitives for Phase 2 Moonshot Paradigms.

Provides:
- ``LoRALinear`` & ``attach_lora_to_qwen`` (zero ``peft`` dependency, ``adapter_enabled`` toggle).
- ``chunked_ce_loss``, ``chunked_token_logprobs``, ``chunked_kl_loss`` ($T_c=32$ chunked LM head).
- ``CPUOffloadAdamW`` & ``build_optimizer`` (fp32 master/m/v in Host RAM for 1.5B path).
- ``sample_training_batch`` (disjoint seed >= 10,000,000, 0% overlap with ``hard_5x_suite``).
- ``calibration_kl_loss`` (teacher-forced ``CALIBRATION_PARAGRAPHS`` KL retention helper).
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
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import CALIBRATION_PARAGRAPHS, SYSTEM_PROMPT, format_prompt
from diagnostics import hard_5x_suite as h5x

TRAIN_SEED_OFFSET: int = 10_000_000
DEFAULT_CHUNK_SIZE: int = 32
DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_CACHED_SUITE_PROMPTS: frozenset[str] | None = None


def _normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def get_suite_prompts() -> frozenset[str]:
    """Return normalized prompts across ``proxy``, ``dev``, ``val``, ``ood`` splits."""
    global _CACHED_SUITE_PROMPTS
    if _CACHED_SUITE_PROMPTS is None:
        suite = h5x.build_suite()
        prompts: set[str] = set()
        for split_items in suite.values():
            for item in split_items:
                prompts.add(_normalize_prompt(item["prompt"]))
        _CACHED_SUITE_PROMPTS = frozenset(prompts)
    return _CACHED_SUITE_PROMPTS


class LoRALinear(nn.Module):
    """Pure-PyTorch zero-init LoRA wrapper around an existing frozen ``nn.Linear``."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}.")
        self.base = base
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.adapter_enabled = True

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        device = self.base.weight.device
        dtype = self.base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def set_adapter_enabled(self, enabled: bool) -> None:
        self.adapter_enabled = bool(enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.adapter_enabled:
            return out
        xa = F.linear(x.to(self.lora_A.dtype), self.lora_A)
        delta = F.linear(xa, self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    def delta_weight(self, A_override: torch.Tensor | None = None) -> torch.Tensor:
        A = A_override if A_override is not None else self.lora_A
        return (self.lora_B @ A.to(self.lora_B.dtype)) * self.scaling

    @torch.no_grad()
    def merge_delta(
        self,
        A_override: torch.Tensor | None = None,
        reset_adapter: bool = True,
    ) -> float:
        """Merge ``scaling * B @ A`` into ``base.weight`` and return delta Frobenius norm."""
        delta = self.delta_weight(A_override=A_override)
        norm = float(delta.float().norm().item())
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        if reset_adapter:
            self.lora_B.data.zero_()
        return norm


def _get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers  # type: ignore[return-value]
    if hasattr(model, "layers"):
        return model.layers  # type: ignore[return-value]
    raise AttributeError("Could not locate transformer layer list on model.")


def attach_lora_to_qwen(
    model: nn.Module,
    layer_indices: Sequence[int] | None = None,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
    r: int = 16,
    alpha: float = 32.0,
    freeze_base: bool = True,
) -> dict[str, LoRALinear]:
    """Wrap target ``nn.Linear`` layers inside selected transformer blocks with ``LoRALinear``."""
    if freeze_base:
        for param in model.parameters():
            param.requires_grad_(False)

    layers = _get_transformer_layers(model)
    num_layers = len(layers)
    selected = set(range(num_layers) if layer_indices is None else layer_indices)
    target_set = set(target_modules)
    attached: dict[str, LoRALinear] = {}

    for idx in sorted(selected):
        if idx < 0 or idx >= num_layers:
            raise IndexError(f"Layer index {idx} out of bounds for {num_layers} layers.")
        block = layers[idx]
        for sub_name, mod in list(block.named_modules()):
            if not sub_name:
                continue
            leaf_name = sub_name.split(".")[-1]
            if leaf_name not in target_set:
                continue
            if isinstance(mod, LoRALinear):
                attached[f"layers.{idx}.{sub_name}"] = mod
                continue
            if not isinstance(mod, nn.Linear):
                continue

            parts = sub_name.split(".")
            parent: nn.Module = block
            for part in parts[:-1]:
                parent = getattr(parent, part)
            wrapped = LoRALinear(mod, r=r, alpha=alpha)
            setattr(parent, parts[-1], wrapped)
            attached[f"layers.{idx}.{sub_name}"] = wrapped

    return attached


def _iter_lora_modules(target: nn.Module | dict[str, LoRALinear] | Iterable[LoRALinear]) -> list[LoRALinear]:
    if isinstance(target, dict):
        return [m for m in target.values() if isinstance(m, LoRALinear)]
    if isinstance(target, nn.Module):
        return [m for m in target.modules() if isinstance(m, LoRALinear)]
    return [m for m in target if isinstance(m, LoRALinear)]


def set_lora_enabled(
    target: nn.Module | dict[str, LoRALinear] | Iterable[LoRALinear],
    enabled: bool,
) -> None:
    """Enable or disable all ``LoRALinear`` adapters on ``target``."""
    for mod in _iter_lora_modules(target):
        mod.set_adapter_enabled(enabled)


@contextmanager
def disable_lora_context(
    target: nn.Module | dict[str, LoRALinear] | Iterable[LoRALinear],
) -> Iterator[None]:
    """Temporarily disable ``LoRALinear`` adapters (for zero-VRAM reference logprobs)."""
    mods = _iter_lora_modules(target)
    prev = [m.adapter_enabled for m in mods]
    try:
        for m in mods:
            m.set_adapter_enabled(False)
        yield
    finally:
        for m, state in zip(mods, prev):
            m.set_adapter_enabled(state)


def get_lm_head_weight_and_bias(model: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract tied or standalone LM head weight and optional bias."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if head is None and hasattr(model, "lm_head"):
        head = model.lm_head
    if head is None or not hasattr(head, "weight"):
        raise AttributeError("Could not locate LM head weight on model.")
    return head.weight, getattr(head, "bias", None)


def chunked_ce_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    ignore_index: int = -100,
    token_weights: torch.Tensor | None = None,
    reduction: str = "mean",
    vocab_limit: int | None = None,
) -> torch.Tensor:
    """Compute LM-head cross-entropy in chunks of ``chunk_size`` tokens to cap VRAM."""
    flat_h = hidden_states.reshape(-1, hidden_states.size(-1))
    flat_y = labels.reshape(-1)
    flat_w = token_weights.reshape(-1) if token_weights is not None else None
    total_tokens = flat_h.size(0)

    if total_tokens == 0:
        return flat_h.sum() * 0.0

    loss_sum = flat_h.new_zeros((), dtype=torch.float32)
    valid_weight_sum = flat_h.new_zeros((), dtype=torch.float32)
    valid_count = 0

    for start in range(0, total_tokens, max(1, int(chunk_size))):
        end = min(start + max(1, int(chunk_size)), total_tokens)
        h_c = flat_h[start:end]
        y_c = flat_y[start:end]
        logits_c = F.linear(h_c.to(lm_head_weight.dtype), lm_head_weight, lm_head_bias).float()
        if vocab_limit is not None and vocab_limit < logits_c.size(-1):
            logits_c[:, vocab_limit:] = -1e4

        ce_c = F.cross_entropy(logits_c, y_c, ignore_index=ignore_index, reduction="none")
        mask_c = y_c != ignore_index
        if flat_w is not None:
            w_c = flat_w[start:end].float() * mask_c.float()
            loss_sum = loss_sum + (ce_c * w_c).sum()
            valid_weight_sum = valid_weight_sum + w_c.sum()
        else:
            loss_sum = loss_sum + ce_c.sum()
        valid_count += int(mask_c.sum().item())

    if reduction == "sum":
        return loss_sum
    if reduction == "mean":
        denom = valid_weight_sum if flat_w is not None else float(max(1, valid_count))
        if isinstance(denom, torch.Tensor):
            return loss_sum / denom.clamp_min(1e-8)
        return loss_sum / denom if valid_count > 0 else loss_sum * 0.0
    raise ValueError(f"Unsupported reduction: {reduction}")


def chunked_token_logprobs(
    hidden_states: torch.Tensor,
    target_ids: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    vocab_limit: int | None = None,
) -> torch.Tensor:
    """Compute exact per-token ``log p(target_ids)`` in chunks of ``chunk_size`` tokens."""
    orig_shape = target_ids.shape
    flat_h = hidden_states.reshape(-1, hidden_states.size(-1))
    flat_y = target_ids.reshape(-1)
    total_tokens = flat_h.size(0)
    if total_tokens == 0:
        return flat_h.new_zeros(orig_shape, dtype=torch.float32)

    chunks: list[torch.Tensor] = []
    for start in range(0, total_tokens, max(1, int(chunk_size))):
        end = min(start + max(1, int(chunk_size)), total_tokens)
        logits_c = F.linear(
            flat_h[start:end].to(lm_head_weight.dtype), lm_head_weight, lm_head_bias
        ).float()
        if vocab_limit is not None and vocab_limit < logits_c.size(-1):
            logits_c[:, vocab_limit:] = -1e4
        log_z = torch.logsumexp(logits_c, dim=-1)
        target_logits = logits_c.gather(dim=-1, index=flat_y[start:end].unsqueeze(-1)).squeeze(-1)
        chunks.append(target_logits - log_z)

    return torch.cat(chunks, dim=0).reshape(orig_shape)


def chunked_kl_loss(
    student_hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact token-wise ``KL(ref || student)`` in chunks of ``chunk_size`` tokens."""
    flat_s = student_hidden.reshape(-1, student_hidden.size(-1))
    flat_r = ref_hidden.reshape(-1, ref_hidden.size(-1)).detach()
    flat_m = mask.reshape(-1).float() if mask is not None else None
    total_tokens = flat_s.size(0)
    if total_tokens == 0:
        return flat_s.sum() * 0.0

    kl_sum = flat_s.new_zeros((), dtype=torch.float32)
    denom = flat_s.new_zeros((), dtype=torch.float32)

    for start in range(0, total_tokens, max(1, int(chunk_size))):
        end = min(start + max(1, int(chunk_size)), total_tokens)
        logits_s = F.linear(
            flat_s[start:end].to(lm_head_weight.dtype), lm_head_weight, lm_head_bias
        ).float()
        with torch.no_grad():
            logits_r = F.linear(
                flat_r[start:end].to(lm_head_weight.dtype), lm_head_weight, lm_head_bias
            ).float()
            log_p_r = F.log_softmax(logits_r, dim=-1)
            p_r = log_p_r.exp()
        log_p_s = F.log_softmax(logits_s, dim=-1)
        kl_c = (p_r * (log_p_r - log_p_s)).sum(dim=-1)
        if flat_m is not None:
            m_c = flat_m[start:end]
            kl_sum = kl_sum + (kl_c * m_c).sum()
            denom = denom + m_c.sum()
        else:
            kl_sum = kl_sum + kl_c.sum()
            denom = denom + float(end - start)

    return kl_sum / denom.clamp_min(1.0)


class CPUOffloadAdamW:
    """Zero-VRAM-state AdamW keeping ``fp32`` master weights, ``m``, and ``v`` in Host RAM."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params: list[nn.Parameter] = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_count = 0

        self.state: list[dict[str, torch.Tensor]] = []
        for p in self.params:
            master = p.detach().to(device="cpu", dtype=torch.float32).clone()
            self.state.append(
                {
                    "master": master,
                    "m": torch.zeros_like(master),
                    "v": torch.zeros_like(master),
                }
            )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        beta1, beta2 = self.betas
        bc1 = 1.0 - (beta1 ** self.step_count)
        bc2 = 1.0 - (beta2 ** self.step_count)

        for p, st in zip(self.params, self.state):
            if p.grad is None:
                continue
            grad_cpu = p.grad.detach().to(device="cpu", dtype=torch.float32)
            master = st["master"]
            m = st["m"]
            v = st["v"]

            if self.weight_decay != 0.0:
                master.mul_(1.0 - self.lr * self.weight_decay)

            m.mul_(beta1).add_(grad_cpu, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(grad_cpu, grad_cpu, value=1.0 - beta2)

            m_hat = m / bc1
            v_hat = v / bc2
            master.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)
            p.data.copy_(master.to(device=p.device, dtype=p.dtype))


def build_optimizer(
    params: Iterable[nn.Parameter],
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    offload_to_cpu: bool = False,
) -> CPUOffloadAdamW | torch.optim.AdamW:
    """Build either Host-RAM ``CPUOffloadAdamW`` or standard ``torch.optim.AdamW``."""
    param_list = [p for p in params if p.requires_grad]
    if offload_to_cpu:
        return CPUOffloadAdamW(param_list, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay)


def format_chat_prompt(prompt: str, tokenizer: Any = None) -> str:
    """Format a procedural prompt identically to ``benchmark.py`` / ``hard_5x_suite.py``."""
    return format_prompt(tokenizer, {"prompt": prompt})


def _train_item_rng(base_seed: int, category: str, depth: int, idx: int, salt_extra: int = 0) -> random.Random:
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(
            f"Training base_seed must be >= {TRAIN_SEED_OFFSET} to guarantee split isolation; got {base_seed}."
        )
    key = f"train_isolated:{base_seed}:{category}:d{depth}:i{idx}:r{salt_extra}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def sample_training_batch(
    batch_size: int = 4,
    categories: Sequence[str] = h5x.CATEGORIES,
    depth_range: tuple[int, int] | None = None,
    step_seed: int = 0,
    base_seed: int = TRAIN_SEED_OFFSET,
    include_suite_overlap_check: bool = True,
) -> list[dict[str, Any]]:
    """Sample procedural training items strictly disjoint from ``hard_5x_suite`` splits."""
    if base_seed < TRAIN_SEED_OFFSET:
        raise ValueError(f"base_seed must be >= {TRAIN_SEED_OFFSET}, got {base_seed}.")

    suite_prompts = get_suite_prompts() if include_suite_overlap_check else frozenset()
    meta_rng = random.Random(int(base_seed) + int(step_seed) * 7919)

    valid_cats = [c for c in categories if c in h5x.DEPTH_GRIDS]
    if not valid_cats:
        raise ValueError(f"No valid categories in {categories}.")

    items: list[dict[str, Any]] = []
    batch_seen: set[str] = set()
    for b_idx in range(batch_size):
        cat = valid_cats[(int(step_seed) + b_idx) % len(valid_cats)]
        avail_depths = list(h5x.DEPTH_GRIDS[cat])
        if depth_range is not None:
            lo, hi = depth_range
            filtered = [d for d in avail_depths if lo <= d <= hi]
            if filtered:
                avail_depths = filtered
        depth = meta_rng.choice(avail_depths)

        built: dict[str, Any] | None = None
        for retry in range(32):
            item_idx = int(step_seed) * 100 + b_idx
            rng = _train_item_rng(base_seed, cat, depth, item_idx, salt_extra=retry)
            cand = h5x._FAMILY_GENERATORS[cat](rng, depth, "train", item_idx)
            norm_p = _normalize_prompt(cand["prompt"])
            if norm_p in suite_prompts or norm_p in batch_seen:
                continue
            batch_seen.add(norm_p)
            built = cand
            break

        if built is None:
            raise RuntimeError(f"Failed to sample disjoint training item for {cat}/d{depth}.")

        items.append(
            {
                "id": f"train_{cat}_d{depth}_s{step_seed}_{b_idx}",
                "category": cat,
                "subtype": built["subtype"],
                "depth": depth,
                "prompt": built["prompt"],
                "expected": built["expected"],
                "verifier": built["verifier"],
                "seed_used": int(base_seed) + int(step_seed),
            }
        )

    return items


def _get_base_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and isinstance(model.model, nn.Module):
        return model.model
    return model


def calibration_kl_loss(
    model: nn.Module,
    tokenizer: Any,
    device: str | torch.device,
    adapters: Any = None,
    step_idx: int = 0,
    max_len: int = 192,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """Compute teacher-forced ``KL(base || adapted)`` on one ``CALIBRATION_PARAGRAPHS`` slice."""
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

    backbone = _get_base_backbone(model)
    lm_w, lm_b = get_lm_head_weight_and_bias(model)
    target_adapters = adapters if adapters is not None else model

    with torch.no_grad():
        with disable_lora_context(target_adapters):
            ref_out = backbone(input_ids=input_ids, use_cache=False)
            ref_hidden = ref_out.last_hidden_state[:, :-1, :].detach()

    stu_out = backbone(input_ids=input_ids, use_cache=False)
    stu_hidden = stu_out.last_hidden_state[:, :-1, :]
    return chunked_kl_loss(
        stu_hidden,
        ref_hidden,
        lm_head_weight=lm_w,
        lm_head_bias=lm_b,
        chunk_size=chunk_size,
    )


def load_qwen_model(
    model_dir: str | Path,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Any, Any]:
    """Load local or HF Hub Qwen2.5 model and tokenizer with low host RAM overhead."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = Path(model_dir)
    is_local = model_path.exists()
    model_ref = str(model_path) if is_local else str(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_ref, local_files_only=is_local)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        local_files_only=is_local,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    model.to(device)
    gc.collect()
    return model, tokenizer


def run_self_test() -> dict[str, Any]:
    """Run CPU unit tests verifying LoRA, chunked losses, CPUOffloadAdamW, and 0% overlap."""
    torch.manual_seed(42)

    # 1. Tiny transformer-like module with LoRA + zero-init + disable_lora_context + merge
    class _TinyBlock(nn.Module):
        def __init__(self, h: int = 32, inter: int = 64) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(h, h, bias=True)
            self.self_attn.k_proj = nn.Linear(h, h // 2, bias=True)
            self.self_attn.v_proj = nn.Linear(h, h // 2, bias=True)
            self.self_attn.o_proj = nn.Linear(h, h, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(h, inter, bias=False)
            self.mlp.up_proj = nn.Linear(h, inter, bias=False)
            self.mlp.down_proj = nn.Linear(inter, h, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.self_attn.q_proj(x)
            o = self.self_attn.o_proj(q)
            h = F.silu(self.mlp.gate_proj(x + o)) * self.mlp.up_proj(x + o)
            return x + self.mlp.down_proj(h)

    class _TinyLM(nn.Module):
        def __init__(self, v: int = 128, h: int = 32) -> None:
            super().__init__()
            self.embed = nn.Embedding(v, h)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_TinyBlock(h=h), _TinyBlock(h=h)])
            self.lm_head = nn.Linear(h, v, bias=False)
            self.lm_head.weight = self.embed.weight

        def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(ids)
            for blk in self.model.layers:
                h = blk(h)
            return h

    tiny = _TinyLM()
    x_ids = torch.randint(0, 128, (2, 19))
    with torch.no_grad():
        base_h = tiny.forward_hidden(x_ids)

    adapters = attach_lora_to_qwen(tiny, layer_indices=[1], r=4, alpha=8.0)
    assert len(adapters) == 7
    with torch.no_grad():
        init_h = tiny.forward_hidden(x_ids)
    assert torch.allclose(base_h, init_h, atol=1e-6), "Zero-init LoRA must match base identically"

    # Perturb B to verify disable_lora_context and chunked losses + CPUOffloadAdamW
    for ad in adapters.values():
        ad.lora_B.data.normal_(std=0.05)
    with disable_lora_context(adapters):
        ref_h = tiny.forward_hidden(x_ids)
        assert torch.allclose(base_h, ref_h, atol=1e-6)

    stu_h = tiny.forward_hidden(x_ids)
    assert not torch.allclose(base_h, stu_h, atol=1e-4)

    lm_w, lm_b = get_lm_head_weight_and_bias(tiny)
    loss_chunked = chunked_ce_loss(stu_h[:, :-1, :], x_ids[:, 1:], lm_w, lm_b, chunk_size=5)
    full_logits = F.linear(stu_h[:, :-1, :], lm_w, lm_b).float()
    loss_exact = F.cross_entropy(full_logits.reshape(-1, 128), x_ids[:, 1:].reshape(-1))
    assert abs(float(loss_chunked.item()) - float(loss_exact.item())) < 1e-5

    lp_chunked = chunked_token_logprobs(stu_h[:, :-1, :], x_ids[:, 1:], lm_w, lm_b, chunk_size=5)
    lp_exact = F.log_softmax(full_logits, dim=-1).gather(-1, x_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp_chunked, lp_exact, atol=1e-5)

    kl = chunked_kl_loss(stu_h, ref_h, lm_w, lm_b, chunk_size=5)
    assert float(kl.item()) > 0.0

    opt = build_optimizer(tiny.parameters(), lr=1e-2, offload_to_cpu=True)
    assert isinstance(opt, CPUOffloadAdamW)
    opt.zero_grad()
    (loss_chunked + 0.1 * kl).backward()
    grads_nonzero = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in opt.params)
    assert grads_nonzero
    opt.step()

    # Merge test
    sample_ad = next(iter(adapters.values()))
    norm_merged = sample_ad.merge_delta(reset_adapter=True)
    assert norm_merged > 0.0 and torch.allclose(sample_ad.lora_B, torch.zeros_like(sample_ad.lora_B))

    # 2. Disjoint procedural training sampler vs hard_5x_suite
    suite_prompts = get_suite_prompts()
    batch = sample_training_batch(batch_size=16, step_seed=0) + sample_training_batch(batch_size=16, step_seed=1)
    assert len(batch) == 32
    for item in batch:
        assert _normalize_prompt(item["prompt"]) not in suite_prompts, "Prompt leaked into suite!"
        ok, _, _ = item["verifier"](f"Reasoning.\n#### {item['expected']}")
        assert ok, f"Verifier failed on oracle answer for {item['id']}"

    # 3. format_chat_prompt (plain fallback + chat_template tokenizer)
    plain_fmt = format_chat_prompt("Test question?", tokenizer=None)
    assert SYSTEM_PROMPT in plain_fmt and "Test question?" in plain_fmt

    class _MockChatTokenizer:
        chat_template = "mock"

        def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            return f"SYS:{messages[0]['content']}|USR:{messages[1]['content']}|GEN:{add_generation_prompt}"

    chat_fmt = format_chat_prompt("Test question?", tokenizer=_MockChatTokenizer())
    assert "USR:Test question?|GEN:True" in chat_fmt

    return {
        "status": "passed",
        "suite_prompts_count": len(suite_prompts),
        "sampled_train_items": len(batch),
        "zero_overlap_verified": True,
        "format_chat_prompt_verified": True,
        "chunked_ce_diff": round(abs(float(loss_chunked.item()) - float(loss_exact.item())), 8),
        "cpu_offload_adamw_step": opt.step_count,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shared Moonshot primitives self-test.")
    parser.add_argument("--self-test", action="store_true", help="Run CPU unit tests.")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
