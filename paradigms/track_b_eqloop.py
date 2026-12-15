"""Track B — EqLoop: Input-Injected Krasnoselskii-Mann Latent Recurrent Depth.

Implements Weight-Tied Contractive Equilibrium Looping (`EqLoop`) for Qwen2.5:
- Partitions ``L`` transformer layers into frozen Prelude ``[0..a-1]``,
  Weight-Tied Core ``[a..b-1]`` (``m=6`` for 0.5B L9-L14; ``m=8`` for 1.5B
  L10-L17) with rank-16 LoRA, and frozen Coda ``[b..L-1]``.
- Compact-sphere RMSNorm bounded input injection with zero-init ``eta_inj=0``
  and step embeddings ``E=0`` (``r_inj=32``).
- Damped Krasnoselskii-Mann fixed-point update with exact spectral-norm
  clamping ``||R_phi||_2 <= 0.92`` and ``alpha_max=0.85``.
- Last-Pass KV Caching: iterations ``k < K-1`` run against an ephemeral
  non-mutating view of ``DynamicCache``; only the final step commits new KV
  entries to the persistent cache (``0 B`` KV growth across arbitrary ``K``).
- ``K=1`` exact base-equivalence gate (``0.00%`` PPL delta at initialization).
- 1-Step Jacobian-Free Backprop (JFB) phantom gradient: steps ``0..K-2`` run
  under ``torch.no_grad()``, differentiating only through step ``K-1``.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import CALIBRATION_PARAGRAPHS, SYSTEM_PROMPT, format_prompt
from diagnostics import gpu_guard
from diagnostics import hard_5x_suite as h5x
from paradigms.common import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TARGET_MODULES,
    LoRALinear,
    TRAIN_SEED_OFFSET,
    attach_lora_to_qwen,
    build_optimizer,
    calibration_kl_loss,
    chunked_ce_loss,
    chunked_kl_loss,
    disable_lora_context,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    load_qwen_model,
    sample_training_batch,
)

DEFAULT_PROXY_REPORT = ROOT / "diagnostics" / "proxy_results" / "track_b_proxy.json"
DEFAULT_SWEEP_K: tuple[int, ...] = (1, 2, 4, 8, 12, 16)


@dataclass
class EqLoopConfig:
    """Hyperparameters for EqLoop core partitioning and contraction bounds."""

    core_start: int | None = None
    core_end: int | None = None
    lora_r: int = 16
    lora_alpha: float = 32.0
    r_inj: int = 32
    k_max_table: int = 16
    gamma_max: float = 0.92
    alpha_max: float = 0.85
    eps_halt: float = 0.02
    k_train_min: int = 2
    k_train_max: int = 10


def resolve_core_bounds(num_layers: int, core_start: int | None = None, core_end: int | None = None) -> tuple[int, int]:
    """Return ``(a, b)`` half-open layer range for the weight-tied core."""
    if core_start is not None and core_end is not None:
        if not (0 < core_start < core_end < num_layers):
            raise ValueError(f"Invalid core bounds ({core_start}, {core_end}) for L={num_layers}.")
        return int(core_start), int(core_end)
    if num_layers == 24:
        return 9, 15  # m=6 (L9-L14), D_eff = 9 + 6*K + 9
    if num_layers == 28:
        return 10, 18  # m=8 (L10-L17), D_eff = 10 + 8*K + 10
    if num_layers >= 4:
        a = max(1, num_layers // 3)
        b = min(num_layers - 1, a + max(2, num_layers // 3))
        return a, b
    raise ValueError(f"Model must have >= 4 layers for EqLoop, got {num_layers}.")


def _exact_lowrank_spectral_norm(b_mat: torch.Tensor, a_mat: torch.Tensor) -> torch.Tensor:
    """Compute exact ``||B @ A||_2`` in ``fp32`` via ``r x r`` QR-SVD."""
    b_f = b_mat.float()
    a_f = a_mat.float()
    _, r_b = torch.linalg.qr(b_f, mode="reduced")
    _, r_a = torch.linalg.qr(a_f.t(), mode="reduced")
    core = r_b @ r_a.t()
    svals = torch.linalg.svdvals(core)
    return svals[0]


class _EphemeralStepCache:
    """Non-mutating cache view for intermediate recurrent iterations ``k < K-1``.

    Reads historical KV tensors from ``base_cache`` without modifying them,
    concatenates the current iteration's ``(k_new, v_new)`` transiently for
    attention, and retains only the latest ``(k_new, v_new)`` per core layer so
    only the final iteration can commit to ``base_cache``.
    """

    def __init__(self, base_cache: Any | None) -> None:
        self.base_cache = base_cache
        self.latest_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.latest_kv[int(layer_idx)] = (key_states, value_states)
        if self.base_cache is not None and hasattr(self.base_cache, "layers"):
            layers = self.base_cache.layers
            if layer_idx < len(layers):
                layer_cache = layers[layer_idx]
                if getattr(layer_cache, "is_initialized", False) and layer_cache.get_seq_length() > 0:
                    past_k = layer_cache.keys
                    past_v = layer_cache.values
                    if past_k is not None and past_v is not None and past_k.numel() > 0:
                        return (
                            torch.cat([past_k, key_states], dim=-2),
                            torch.cat([past_v, value_states], dim=-2),
                        )
        elif self.base_cache is not None and hasattr(self.base_cache, "key_cache"):
            if layer_idx < len(self.base_cache.key_cache):
                past_k = self.base_cache.key_cache[layer_idx]
                past_v = self.base_cache.value_cache[layer_idx]
                if past_k is not None and past_v is not None and past_k.numel() > 0:
                    return (
                        torch.cat([past_k, key_states], dim=-2),
                        torch.cat([past_v, value_states], dim=-2),
                    )
        return key_states, value_states


class EqLoopAdapter(nn.Module):
    """Input injection, compact-sphere RMSNorm, and contractive KM update."""

    def __init__(
        self,
        hidden_size: int,
        cfg: EqLoopConfig,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.cfg = cfg
        self.r_inj = int(cfg.r_inj)
        self.k_max_table = int(cfg.k_max_table)
        self.gamma_max = float(cfg.gamma_max)
        self.alpha_max = float(cfg.alpha_max)
        self.eps = 1e-6

        # Input injection (eta_inj=0, E=0 at init; non-zero B_inj so dL/d(eta_inj) != 0)
        self.inj_norm_weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))
        self.A_inj = nn.Linear(hidden_size, self.r_inj, bias=False, dtype=dtype, device=device)
        self.B_inj = nn.Linear(self.r_inj, hidden_size, bias=False, dtype=dtype, device=device)
        nn.init.kaiming_uniform_(self.A_inj.weight, a=math.sqrt(5))
        nn.init.normal_(self.B_inj.weight, mean=0.0, std=0.02)

        self.eta_inj = nn.Parameter(torch.zeros((), dtype=dtype, device=device))
        self.step_embed = nn.Parameter(torch.zeros((self.k_max_table, hidden_size), dtype=dtype, device=device))
        self.u_gamma = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))

        # Contractive residual operator R_phi(delta) = s_eff * delta + scale_R * B_R(A_R delta)
        self.s_cap = min(0.88, self.gamma_max - 0.02)
        s_init = min(0.85, self.s_cap - 0.01)
        s_raw_init = math.atanh(s_init / self.s_cap)
        self.s_raw = nn.Parameter(torch.tensor(s_raw_init, dtype=torch.float32, device=device))
        self.A_R = nn.Parameter(torch.empty((self.r_inj, hidden_size), dtype=dtype, device=device))
        self.B_R = nn.Parameter(torch.zeros((hidden_size, self.r_inj), dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.A_R, a=math.sqrt(5))
        nn.init.zeros_(self.B_R)

        # Ponder / Krasnoselskii-Mann damping gate alpha_k in (0, alpha_max)
        self.alpha_norm_weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))
        self.alpha_proj = nn.Linear(hidden_size, 1, bias=True, dtype=dtype, device=device)
        nn.init.zeros_(self.alpha_proj.weight)
        nn.init.constant_(self.alpha_proj.bias, 2.5)

    def _rmsnorm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * weight.to(x.dtype)

    def prepare_input(self, z_k: torch.Tensor, h_in: torch.Tensor, step_idx: int) -> torch.Tensor:
        """Compute bounded sphere-projected ``u^(k) = SphereRMSNorm(z^(k) + inj + e_k)``."""
        if (
            step_idx == 0
            and float(self.eta_inj.detach().abs().item()) == 0.0
            and float(self.step_embed[0].detach().abs().max().item()) == 0.0
            and torch.all(self.u_gamma.detach() == 1.0)
            and not self.training
        ):
            return z_k

        h_norm = self._rmsnorm(h_in, self.inj_norm_weight)
        inj_proj = torch.tanh(self.B_inj(self.A_inj(h_norm)))
        e_k = self.step_embed[min(step_idx, self.k_max_table - 1)].view(1, 1, -1)
        v = z_k + self.eta_inj.to(z_k.dtype) * inj_proj + e_k.to(z_k.dtype)

        # Exact scale-preserving RMSNorm onto compact ball of radius ||h_in||_2:
        # At k=0 with eta_inj=0, e_0=0, u_gamma=1: v == h_in => u^(0) == h_in identically.
        v_f = v.float()
        ref_rms = torch.sqrt(h_in.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        v_rms = torch.sqrt(v_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        u_f = (v_f / v_rms) * ref_rms * self.u_gamma.float()
        return u_f.to(z_k.dtype)

    def _effective_residual_parts(self) -> tuple[torch.Tensor, torch.Tensor]:
        s_eff = self.s_cap * torch.tanh(self.s_raw.float())
        with torch.no_grad():
            sigma_ba = _exact_lowrank_spectral_norm(self.B_R, self.A_R)
            budget = (self.gamma_max - s_eff.detach().abs()).clamp_min(1e-6)
            scale_r = torch.clamp(budget / (sigma_ba + 1e-8), max=1.0)
        return s_eff, scale_r

    def apply_contractive_residual(self, delta: torch.Tensor) -> torch.Tensor:
        """Apply ``R_phi(delta)`` with guaranteed ``||R_phi||_2 <= gamma_max``."""
        s_eff, scale_r = self._effective_residual_parts()
        ba_delta = F.linear(F.linear(delta.to(self.A_R.dtype), self.A_R), self.B_R)
        out = s_eff.to(delta.dtype) * delta + scale_r.to(delta.dtype) * ba_delta.to(delta.dtype)
        return out

    @torch.no_grad()
    def residual_spectral_norm(self) -> float:
        """Return exact ``||s_eff * I + scale_R * B_R @ A_R||_2`` (bounded <= gamma_max)."""
        s_eff, scale_r = self._effective_residual_parts()
        h = self.hidden_size
        mat = s_eff * torch.eye(h, dtype=torch.float32, device=self.B_R.device)
        mat = mat + scale_r * (self.B_R.float() @ self.A_R.float())
        return float(torch.linalg.matrix_norm(mat, ord=2).item())

    def km_step(self, z_k: torch.Tensor, tilde_z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute Krasnoselskii-Mann update and return ``(z_next, alpha_mean)``."""
        z_norm = self._rmsnorm(z_k, self.alpha_norm_weight)
        alpha_k = self.alpha_max * torch.sigmoid(self.alpha_proj(z_norm).float()).to(z_k.dtype)
        r_delta = self.apply_contractive_residual(tilde_z - z_k)
        z_next = z_k + alpha_k * r_delta
        return z_next, alpha_k.detach().mean()


class EqLoopController:
    """Attaches EqLoop recurrence & Last-Pass KV caching to a Qwen2ForCausalLM model."""

    def __init__(
        self,
        model: nn.Module,
        cfg: EqLoopConfig | None = None,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        self.model = model
        self.backbone = model.model if hasattr(model, "model") else model
        self.config = model.config
        self.num_layers = int(self.config.num_hidden_layers)
        self.hidden_size = int(self.config.hidden_size)
        self.cfg = cfg or EqLoopConfig()
        self.core_a, self.core_b = resolve_core_bounds(
            self.num_layers, self.cfg.core_start, self.cfg.core_end
        )
        self.core_width = self.core_b - self.core_a
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        # Attach rank-16 LoRA ONLY to weight-tied core layers [a..b-1]
        self.lora_adapters: dict[str, LoRALinear] = attach_lora_to_qwen(
            model,
            layer_indices=list(range(self.core_a, self.core_b)),
            target_modules=DEFAULT_TARGET_MODULES,
            r=self.cfg.lora_r,
            alpha=self.cfg.lora_alpha,
            freeze_base=True,
        )

        first_param = next(self.backbone.parameters())
        self.eq_adapter = EqLoopAdapter(
            hidden_size=self.hidden_size,
            cfg=self.cfg,
            dtype=first_param.dtype,
            device=first_param.device,
        )
        # Register as submodule on backbone so .to(), .eval(), .train(), .parameters() work
        self.backbone.eq_adapter = self.eq_adapter

        # Runtime execution controls
        self.k_max: int = 1
        self.k_prefill: int | None = None
        self.eps_halt: float = float(self.cfg.eps_halt)
        self.use_prose_gate: bool = False
        self.last_trace: dict[str, Any] = {}
        self.contraction_history: list[dict[str, Any]] = []

        # Hook backbone.forward while preserving original forward
        self._orig_backbone_forward = self.backbone.forward
        self._install_forward_hook()

    def trainable_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for ad in self.lora_adapters.values():
            params.extend([ad.lora_A, ad.lora_B])
        params.extend(list(self.eq_adapter.parameters()))
        return [p for p in params if p.requires_grad]

    def set_runtime_mode(
        self,
        k_max: int,
        k_prefill: int | None = None,
        eps_halt: float | None = None,
        use_prose_gate: bool = False,
    ) -> None:
        self.k_max = max(1, int(k_max))
        self.k_prefill = None if k_prefill is None else max(1, int(k_prefill))
        if eps_halt is not None:
            self.eps_halt = float(eps_halt)
        self.use_prose_gate = bool(use_prose_gate)

    def _run_layer_block(
        self,
        hidden_states: torch.Tensor,
        layer_indices: range,
        causal_mask_mapping: dict[str, torch.Tensor | None],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        cache: Any,
        use_cache: bool,
        extra_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        layer_params = inspect.signature(self.backbone.layers[0].forward).parameters
        if "cache" in layer_params:
            layer_cache_kwarg = "cache"
        elif "past_key_values" in layer_params:
            layer_cache_kwarg = "past_key_values"
        else:
            layer_cache_kwarg = "past_key_value"
        layer_wants_cache_pos = "cache_position" in layer_params
        layer_types = getattr(self.config, "layer_types", None)
        for idx in layer_indices:
            decoder_layer = self.backbone.layers[idx]
            l_type = layer_types[idx] if layer_types is not None else "full_attention"
            attn_mask = causal_mask_mapping[l_type]
            call_kw = dict(extra_kwargs)
            if layer_wants_cache_pos and "cache_position" not in call_kw:
                call_kw["cache_position"] = position_ids[0] if position_ids.dim() == 2 else position_ids
            if (
                self.use_gradient_checkpointing
                and torch.is_grad_enabled()
                and hidden_states.requires_grad
            ):
                def _call_layer(
                    hs: torch.Tensor,
                    _layer=decoder_layer,
                    _mask=attn_mask,
                    _ckw=call_kw,
                ) -> torch.Tensor:
                    _ckw_step = dict(_ckw)
                    _ckw_step[layer_cache_kwarg] = None
                    return _layer(
                        hs,
                        attention_mask=_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        use_cache=False,
                        **_ckw_step,
                    )

                hidden_states = torch_checkpoint(_call_layer, hidden_states, use_reentrant=False)
            else:
                call_kw[layer_cache_kwarg] = cache
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=attn_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    use_cache=use_cache,
                    **call_kw,
                )
        return hidden_states

    def _install_forward_hook(self) -> None:
        from transformers.modeling_outputs import BaseModelOutputWithPast
        from transformers.cache_utils import DynamicCache
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        mask_params = inspect.signature(create_causal_mask).parameters
        out_fields = getattr(BaseModelOutputWithPast, "__dataclass_fields__", {})
        ctrl = self

        def eqloop_backbone_forward(
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            cache: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            use_cache: bool | None = None,
            **kwargs: Any,
        ) -> BaseModelOutputWithPast:
            # Handle deprecated past_key_values kwarg gracefully if passed
            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            if use_cache is None:
                use_cache = bool(getattr(ctrl.config, "use_cache", False))

            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

            if inputs_embeds is None:
                inputs_embeds = ctrl.backbone.embed_tokens(input_ids)

            if use_cache and cache is None:
                try:
                    cache = DynamicCache(config=ctrl.config)
                except TypeError:
                    cache = DynamicCache()

            if position_ids is None:
                past_seen_tokens = cache.get_seq_length() if cache is not None else 0
                position_ids = (
                    torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
                ).unsqueeze(0)

            if not isinstance(causal_mask_mapping := attention_mask, dict):
                mask_kwargs: dict[str, Any] = {
                    "config": ctrl.config,
                    "attention_mask": attention_mask,
                }
                if "inputs_embeds" in mask_params:
                    mask_kwargs["inputs_embeds"] = inputs_embeds
                elif "input_embeds" in mask_params:
                    mask_kwargs["input_embeds"] = inputs_embeds
                if "cache" in mask_params:
                    mask_kwargs["cache"] = cache
                elif "past_key_values" in mask_params:
                    mask_kwargs["past_key_values"] = cache
                if "position_ids" in mask_params:
                    mask_kwargs["position_ids"] = position_ids
                if "cache_position" in mask_params:
                    mask_kwargs["cache_position"] = (
                        kwargs["cache_position"]
                        if "cache_position" in kwargs
                        else (position_ids[0] if position_ids.dim() == 2 else position_ids)
                    )
                causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
                if getattr(ctrl.backbone, "has_sliding_layers", False):
                    causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

            position_embeddings = ctrl.backbone.rotary_emb(inputs_embeds, position_ids)

            # Determine effective loop budget K
            q_len = int(inputs_embeds.shape[1])
            adapters_off = not any(m.adapter_enabled for m in ctrl.lora_adapters.values())
            if adapters_off or ctrl.use_prose_gate:
                k_target = 1
            elif not ctrl.backbone.training and q_len > 1 and ctrl.k_prefill is not None:
                k_target = ctrl.k_prefill
            else:
                k_target = ctrl.k_max

            # 1. Prelude [0 .. a-1]: frozen weights, no_grad during training saves VRAM
            prelude_ctx = torch.no_grad() if ctrl.backbone.training else nullcontext()
            with prelude_ctx:
                h_in = ctrl._run_layer_block(
                    inputs_embeds,
                    range(0, ctrl.core_a),
                    causal_mask_mapping,
                    position_embeddings,
                    position_ids,
                    cache,
                    bool(use_cache),
                    kwargs,
                )

            # 2. Weight-Tied Contractive Core [a .. b-1] with Last-Pass KV Caching
            z_k = h_in
            residuals: list[float] = []
            alphas: list[float] = []

            core_df = [
                getattr(ctrl.backbone.layers[idx].self_attn, "deltaflow", None)
                for idx in range(ctrl.core_a, ctrl.core_b)
            ]
            core_df = [br for br in core_df if br is not None]

            if k_target == 1:
                for br in core_df:
                    br.defer_commit = False
                # Exact K=1 base-equivalence path (bypass KM damping)
                u_0 = ctrl.eq_adapter.prepare_input(z_k, h_in, 0)
                if use_cache and cache is not None:
                    eph = _EphemeralStepCache(cache)
                    tilde_z = ctrl._run_layer_block(
                        u_0,
                        range(ctrl.core_a, ctrl.core_b),
                        causal_mask_mapping,
                        position_embeddings,
                        position_ids,
                        eph,
                        True,
                        kwargs,
                    )
                    for l_idx in range(ctrl.core_a, ctrl.core_b):
                        k_new, v_new = eph.latest_kv[l_idx]
                        cache.update(k_new, v_new, l_idx)
                else:
                    tilde_z = ctrl._run_layer_block(
                        u_0,
                        range(ctrl.core_a, ctrl.core_b),
                        causal_mask_mapping,
                        position_embeddings,
                        position_ids,
                        None,
                        False,
                        kwargs,
                    )
                with torch.no_grad():
                    r0 = float(
                        ((tilde_z - z_k).float().norm() / (z_k.float().norm() + 1e-6)).item()
                    )
                residuals.append(r0)
                z_out = tilde_z
                steps_executed = 1
            else:
                steps_executed = 0
                prev_defer = [getattr(br, "defer_commit", False) for br in core_df]
                for br in core_df:
                    br.defer_commit = True
                try:
                    for k in range(k_target):
                        is_final_train_step = ctrl.backbone.training and (k == k_target - 1)
                        step_ctx = (
                            nullcontext()
                            if (not ctrl.backbone.training or is_final_train_step)
                            else torch.no_grad()
                        )
                        with step_ctx:
                            u_k = ctrl.eq_adapter.prepare_input(z_k, h_in, k)
                            eph = _EphemeralStepCache(cache) if (use_cache and cache is not None) else None
                            tilde_z = ctrl._run_layer_block(
                                u_k,
                                range(ctrl.core_a, ctrl.core_b),
                                causal_mask_mapping,
                                position_embeddings,
                                position_ids,
                                eph,
                                bool(use_cache and cache is not None),
                                kwargs,
                            )
                            z_next, alpha_mean = ctrl.eq_adapter.km_step(z_k, tilde_z)

                        with torch.no_grad():
                            r_k = float(
                                ((tilde_z - z_k).float().norm() / (z_k.float().norm() + 1e-6)).item()
                            )
                        residuals.append(r_k)
                        alphas.append(float(alpha_mean.item()))
                        steps_executed += 1

                        should_halt = (
                            (not ctrl.backbone.training)
                            and k >= 1
                            and ctrl.eps_halt > 0.0
                            and r_k < ctrl.eps_halt
                        )
                        is_last = (k == k_target - 1) or should_halt
                        z_k = z_next

                        if is_last:
                            for br in core_df:
                                if hasattr(br, "commit_pending_state"):
                                    br.commit_pending_state()
                            if use_cache and cache is not None and eph is not None:
                                # Commit ONLY the converged final step's KV tensors into persistent cache
                                for l_idx in range(ctrl.core_a, ctrl.core_b):
                                    k_new, v_new = eph.latest_kv[l_idx]
                                    cache.update(k_new, v_new, l_idx)
                            break
                finally:
                    for br, st in zip(core_df, prev_defer):
                        br.defer_commit = st

                z_out = z_k

            # Record contraction telemetry
            monotonic = True
            if len(residuals) >= 2:
                monotonic = all(residuals[i] <= residuals[i - 1] * 1.05 for i in range(1, len(residuals)))
            ctrl.last_trace = {
                "k_target": k_target,
                "steps_executed": steps_executed,
                "residuals": [round(x, 6) for x in residuals],
                "alphas": [round(x, 4) for x in alphas],
                "contraction_ratio": (
                    round(residuals[-1] / max(residuals[0], 1e-8), 4) if residuals else 1.0
                ),
                "monotonic": monotonic,
            }
            if not ctrl.backbone.training and len(residuals) >= 2:
                ctrl.contraction_history.append(ctrl.last_trace)

            # 3. Coda [b .. L-1] + final norm
            hidden_states = ctrl._run_layer_block(
                z_out,
                range(ctrl.core_b, ctrl.num_layers),
                causal_mask_mapping,
                position_embeddings,
                position_ids,
                cache,
                bool(use_cache),
                kwargs,
            )
            hidden_states = ctrl.backbone.norm(hidden_states)
            out_kw: dict[str, Any] = {"last_hidden_state": hidden_states}
            if "cache" in out_fields:
                out_kw["cache"] = cache if use_cache else None
            else:
                out_kw["past_key_values"] = cache if use_cache else None
            return BaseModelOutputWithPast(**out_kw)

        self.backbone.forward = eqloop_backbone_forward


def _build_train_example_tensors(
    prompt: str,
    expected: str,
    tokenizer: Any,
    device: str | torch.device,
    max_seq_len: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``prompt -> #### <expected>`` with prompt tokens masked (-100)."""
    has_chat = bool(getattr(tokenizer, "chat_template", None))
    prompt_text = format_prompt(tokenizer, {"prompt": prompt}) if has_chat else f"{SYSTEM_PROMPT}\n\n{prompt}"
    prompt_ids = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=not has_chat,
    )["input_ids"]

    eos_tok = tokenizer.eos_token or ""
    target_text = f"#### {expected}{eos_tok}"
    target_ids = tokenizer(
        target_text,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"]

    full_ids = torch.cat([prompt_ids, target_ids], dim=1)
    p_len = int(prompt_ids.shape[1])
    if full_ids.shape[1] > max_seq_len:
        # Keep full answer and rightmost prompt suffix if ever needed
        keep_p = max(16, max_seq_len - int(target_ids.shape[1]))
        prompt_ids = prompt_ids[:, -keep_p:]
        full_ids = torch.cat([prompt_ids, target_ids], dim=1)
        p_len = int(prompt_ids.shape[1])

    labels = full_ids.clone()
    labels[:, :p_len] = -100
    return full_ids.to(device), labels.to(device)


def run_eqloop_eval_split(
    ctrl: EqLoopController,
    tokenizer: Any,
    specs: Sequence[dict[str, Any]],
    *,
    k_max: int,
    device: str,
    max_new_tokens: int = 192,
    k_prefill: int | None = None,
    eps_halt: float = 0.02,
    watchdog: Any | None = None,
    timer: Any | None = None,
    vram_limit_gb: float = 3.6,
    ram_limit_gb: float = 8.0,
) -> dict[str, Any]:
    """Evaluate ``specs`` at a given ``k_max`` budget using Last-Pass KV caching."""
    from transformers import GenerationConfig

    ctrl.model.eval()
    ctrl.set_runtime_mode(k_max=k_max, k_prefill=k_prefill, eps_halt=eps_halt, use_prose_gate=False)
    ctrl.contraction_history.clear()

    gen_config = h5x._build_greedy_generation_config(ctrl.model, tokenizer, GenerationConfig)
    has_chat_tmpl = bool(getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"))

    responses: list[str] = []
    gen_tokens_list: list[int] = []
    elapsed_list: list[float] = []

    for idx, spec in enumerate(specs):
        if timer is not None:
            timer.check()
        gpu_guard.assert_ram_under(ram_limit_gb)
        if device == "cuda":
            if watchdog is not None and idx % 5 == 0:
                watchdog.check_and_cool()
            gpu_guard.assert_vram_under(vram_limit_gb)

        t0 = time.perf_counter()
        prompt_text = format_prompt(tokenizer, spec)
        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=not has_chat_tmpl,
        )
        input_len = int(inputs["input_ids"].shape[1])
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = ctrl.model.generate(
                **inputs,
                generation_config=gen_config,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        gen_ids = out_ids[0, input_len:].detach().cpu()
        resp = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
        responses.append(resp)
        gen_tokens_list.append(int(gen_ids.shape[0]))
        elapsed_list.append(round(time.perf_counter() - t0, 3))
        del inputs, out_ids, gen_ids

    report = h5x.score_predictions(
        list(specs),
        responses,
        split_name=f"k_{k_max}",
        include_dev_traces=False,
        gen_tokens_list=gen_tokens_list,
        elapsed_list=elapsed_list,
    )

    hist = list(ctrl.contraction_history)
    monotonic_cnt = sum(1 for h in hist if h.get("monotonic", False))
    mean_ratio = (
        round(sum(h["contraction_ratio"] for h in hist) / len(hist), 4) if hist else 1.0
    )
    mean_steps = (
        round(sum(h["steps_executed"] for h in hist) / len(hist), 2) if hist else float(k_max)
    )
    report["contraction_telemetry"] = {
        "traces_logged": len(hist),
        "monotonic_frac": round(monotonic_cnt / len(hist), 4) if hist else 1.0,
        "mean_contraction_ratio": mean_ratio,
        "mean_steps_executed": mean_steps,
    }
    return report


def run_fast_fail_proxy(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the <= 20 min Track B (EqLoop) Fast-Fail Proxy on GPU."""
    t_start = time.perf_counter()
    gpu_guard.configure_cuda_memory()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    dtype_map = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}
    torch_dtype = dtype_map[args.dtype]

    watchdog = gpu_guard.ThermalWatchdog(max_temp_c=80.0, resume_temp_c=70.0, poll_s=5.0)
    timer = gpu_guard.BurstTimer(max_minutes=args.burst_minutes)
    lock_ctx = gpu_guard.SingleGPULock(label="track_b_eqloop") if device == "cuda" else nullcontext()

    peak_vram_gb = 0.0
    peak_smi_gb = 0.0
    max_temp_c: float | None = None
    model = None
    tokenizer = None

    def _track_hw(cool: dict[str, Any] | None = None, vstat: dict[str, Any] | None = None) -> None:
        nonlocal peak_vram_gb, peak_smi_gb, max_temp_c
        if cool is not None:
            for key in ("initial_temp_c", "temp_c"):
                val = cool.get(key)
                if isinstance(val, (int, float)):
                    max_temp_c = float(val) if max_temp_c is None else max(max_temp_c, float(val))
        if vstat is not None:
            for key in ("reserved_gb", "peak_reserved_gb", "peak_allocated_gb"):
                val = vstat.get(key)
                if isinstance(val, (int, float)):
                    peak_vram_gb = max(peak_vram_gb, float(val))
            smi = vstat.get("nvidia_smi_used_gb")
            if isinstance(smi, (int, float)):
                peak_smi_gb = max(peak_smi_gb, float(smi))

    with lock_ctx:
        try:
            gpu_guard.assert_ram_under(8.0)
            if device == "cuda":
                _track_hw(cool=watchdog.check_and_cool())
                torch.cuda.reset_peak_memory_stats()

            model, tokenizer = load_qwen_model(args.model_dir, device=device, dtype=torch_dtype)
            cfg = EqLoopConfig(
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                r_inj=args.r_inj,
                k_train_min=args.k_train_min,
                k_train_max=args.k_train_max,
                eps_halt=args.eps_halt,
            )
            ctrl = EqLoopController(model, cfg=cfg, use_gradient_checkpointing=True)
            offload = bool(args.cpu_offload or ctrl.num_layers >= 28)
            optimizer = build_optimizer(
                ctrl.trainable_parameters(),
                lr=args.lr,
                weight_decay=0.01,
                offload_to_cpu=offload,
            )

            gpu_guard.assert_ram_under(8.0)
            if device == "cuda":
                _track_hw(vstat=gpu_guard.assert_vram_under(3.6))

            # Measure K=1 baseline PPL before training
            ctrl.model.eval()
            ctrl.set_runtime_mode(k_max=1, use_prose_gate=True)
            base_ppl = h5x.compute_calibration_ppl(ctrl.model, tokenizer, torch, device=device)

            # 1-Step Phantom Gradient Training Loop
            lm_w, lm_b = get_lm_head_weight_and_bias(ctrl.model)
            rng = random.Random(args.train_seed)
            train_losses: list[float] = []
            kl_losses: list[float] = []

            ctrl.model.train()
            for step in range(args.train_steps):
                timer.check()
                gpu_guard.assert_ram_under(8.0)
                if device == "cuda":
                    if step % 20 == 0:
                        _track_hw(cool=watchdog.check_and_cool())
                    _track_hw(vstat=gpu_guard.assert_vram_under(3.6))

                k_train = rng.randint(cfg.k_train_min, cfg.k_train_max)
                items = sample_training_batch(
                    batch_size=1,
                    categories=("symbolic_logic", "deep_state"),
                    depth_range=(3, 10),
                    step_seed=step,
                    base_seed=args.train_seed,
                )
                item = items[0]
                full_ids, labels = _build_train_example_tensors(
                    item["prompt"], item["expected"], tokenizer, device=device, max_seq_len=args.max_seq_len
                )

                optimizer.zero_grad()
                ctrl.set_runtime_mode(k_max=k_train, use_prose_gate=False)
                out = ctrl.backbone(input_ids=full_ids, use_cache=False)
                shift_h = out.last_hidden_state[:, :-1, :]
                shift_y = labels[:, 1:]
                ce = chunked_ce_loss(
                    shift_h,
                    shift_y,
                    lm_head_weight=lm_w,
                    lm_head_bias=lm_b,
                    chunk_size=DEFAULT_CHUNK_SIZE,
                )

                total_loss = ce
                kl_val = 0.0
                if args.kl_weight > 0.0 and (step % args.kl_every == 0):
                    ctrl.set_runtime_mode(k_max=1, use_prose_gate=True)
                    kl = calibration_kl_loss(
                        ctrl.model,
                        tokenizer,
                        device=device,
                        adapters=ctrl.lora_adapters,
                        step_idx=step,
                        max_len=160,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                    )
                    total_loss = total_loss + args.kl_weight * kl
                    kl_val = float(kl.detach().item())

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(ctrl.trainable_parameters(), 1.0)
                optimizer.step()

                train_losses.append(float(ce.detach().item()))
                if kl_val > 0.0:
                    kl_losses.append(kl_val)
                del full_ids, labels, out, shift_h, shift_y, ce, total_loss

            # Post-training PPL retention at K=1 (prose gate) & K=12
            ctrl.model.eval()
            ctrl.set_runtime_mode(k_max=1, use_prose_gate=True)
            ppl_k1 = h5x.compute_calibration_ppl(ctrl.model, tokenizer, torch, device=device)
            ppl_ret_k1 = h5x.evaluate_ppl_retention(ppl_k1, base_ppl)

            ctrl.set_runtime_mode(k_max=12, k_prefill=1, eps_halt=args.eps_halt, use_prose_gate=False)
            ppl_k12 = h5x.compute_calibration_ppl(ctrl.model, tokenizer, torch, device=device)

            # Build evaluation subset (symbolic_logic + deep_state on target split)
            suite = h5x.build_suite()
            raw_specs = suite[args.eval_split]
            eval_specs = [s for s in raw_specs if s["category"] in ("symbolic_logic", "deep_state")]

            sweep_results: dict[str, Any] = {}
            for k_val in args.sweep_k:
                sweep_results[f"K={k_val}"] = run_eqloop_eval_split(
                    ctrl,
                    tokenizer,
                    eval_specs,
                    k_max=int(k_val),
                    device=device,
                    max_new_tokens=args.eval_max_new_tokens,
                    k_prefill=args.k_prefill,
                    eps_halt=args.eps_halt,
                    watchdog=watchdog if device == "cuda" else None,
                    timer=timer,
                )

            k1_rep = sweep_results.get("K=1", {})
            k12_rep = sweep_results.get("K=12", {})
            k1_depth = k1_rep.get("max_reliable_depth", 0)
            k12_depth = k12_rep.get("max_reliable_depth", 0)
            k1_d8 = [
                v["accuracy"]
                for d, v in (k1_rep.get("accuracy_vs_depth") or {}).items()
                if int(d) >= 8
            ]
            k12_d8 = [
                v["accuracy"]
                for d, v in (k12_rep.get("accuracy_vs_depth") or {}).items()
                if int(d) >= 8
            ]
            acc_d8_k1 = sum(k1_d8) / len(k1_d8) if k1_d8 else 0.0
            acc_d8_k12 = sum(k12_d8) / len(k12_d8) if k12_d8 else 0.0
            d8_mult = round(acc_d8_k12 / acc_d8_k1, 4) if acc_d8_k1 > 0 else None

            advance = bool(
                (k12_depth - k1_depth >= 4 or (d8_mult is not None and d8_mult >= 3.0))
                and ppl_ret_k1.get("ppl_pass", False)
                and (k12_rep.get("contraction_telemetry", {}).get("monotonic_frac", 0.0) >= 0.85)
            )
            verdict = "ADVANCE" if advance else "KILL"

            result = {
                "track": "Track B (EqLoop)",
                "model_dir": str(args.model_dir),
                "core_bounds": [ctrl.core_a, ctrl.core_b],
                "train_steps": args.train_steps,
                "eval_split": args.eval_split,
                "eval_items_count": len(eval_specs),
                "mean_train_ce_last20": round(sum(train_losses[-20:]) / max(1, len(train_losses[-20:])), 4),
                "residual_spectral_norm": round(ctrl.eq_adapter.residual_spectral_norm(), 5),
                "baseline_ppl_k1": base_ppl,
                "post_ppl_k1": ppl_k1,
                "post_ppl_k12": ppl_k12,
                "ppl_retention_k1": ppl_ret_k1,
                "sweep": sweep_results,
                "delta_max_depth_k12_vs_k1": k12_depth - k1_depth,
                "d8plus_acc_k1": round(acc_d8_k1, 4),
                "d8plus_acc_k12": round(acc_d8_k12, 4),
                "d8plus_mult_k12_vs_k1": d8_mult,
                "verdict": verdict,
                "peak_vram_gb": round(peak_vram_gb, 4),
                "peak_nvidia_smi_used_gb": round(peak_smi_gb, 4),
                "max_temp_c": max_temp_c,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            }

            out_path = Path(args.report_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            return result
        finally:
            del model, tokenizer
            gc.collect()
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()


def run_cpu_smoke_test() -> dict[str, Any]:
    """Run exhaustive CPU smoke tests for Track B EqLoop without GPU usage."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.cache_utils import DynamicCache

    torch.manual_seed(123)
    cfg_hf = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg_hf).to(torch.float32)
    model.eval()

    x_ids = torch.randint(0, 256, (1, 14))
    with torch.no_grad():
        base_out = model(input_ids=x_ids, use_cache=False)
        base_logits = base_out.logits.clone()
        base_cache = DynamicCache(config=model.config)
        _ = model(input_ids=x_ids, cache=base_cache, use_cache=True)
        base_kv_len = base_cache.get_seq_length()
        base_kv_bytes = sum(
            (lay.keys.numel() + lay.values.numel()) * lay.keys.element_size()
            for lay in base_cache.layers
            if getattr(lay, "is_initialized", False)
        )

    # Attach EqLoop (core layers [2, 4) for 6-layer tiny model)
    eq_cfg = EqLoopConfig(core_start=2, core_end=4, lora_r=4, lora_alpha=8.0, r_inj=16, k_max_table=8)
    ctrl = EqLoopController(model, cfg=eq_cfg, use_gradient_checkpointing=False)
    ctrl.model.eval()

    # 1. Verify zero-init K=1 identity
    ctrl.set_runtime_mode(k_max=1, use_prose_gate=True)
    with torch.no_grad():
        init_out = ctrl.model(input_ids=x_ids, use_cache=False)
    init_diff = float((init_out.logits - base_logits).abs().max().item())
    assert init_diff < 1e-5, f"Zero-init K=1 must match base identically, got diff={init_diff}"

    # 2. Verify Last-Pass KV caching across K=4 (0 B extra KV growth across all layers)
    ctrl.set_runtime_mode(k_max=4, eps_halt=0.0, use_prose_gate=False)
    cache_k4 = DynamicCache(config=model.config)
    with torch.no_grad():
        out_prefill = ctrl.model(input_ids=x_ids, cache=cache_k4, use_cache=True)
        assert ctrl.last_trace["steps_executed"] == 4
        # Decode 3 autoregressive tokens with K=4
        next_tok = out_prefill.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(3):
            out_dec = ctrl.model(input_ids=next_tok, cache=cache_k4, use_cache=True)
            assert ctrl.last_trace["steps_executed"] == 4
            next_tok = out_dec.logits[:, -1:, :].argmax(dim=-1)

    # Compare against K=1 KV cache size over the exact same 14 + 3 = 17 tokens
    ctrl.set_runtime_mode(k_max=1, use_prose_gate=False)
    cache_k1 = DynamicCache(config=model.config)
    with torch.no_grad():
        out_p1 = ctrl.model(input_ids=x_ids, cache=cache_k1, use_cache=True)
        nt1 = out_p1.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(3):
            out_d1 = ctrl.model(input_ids=nt1, cache=cache_k1, use_cache=True)
            nt1 = out_d1.logits[:, -1:, :].argmax(dim=-1)

    kv_lens_k1 = [lay.get_seq_length() for lay in cache_k1.layers]
    kv_lens_k4 = [lay.get_seq_length() for lay in cache_k4.layers]
    assert kv_lens_k1 == kv_lens_k4 == [17] * 6, f"KV length mismatch: k1={kv_lens_k1}, k4={kv_lens_k4}"
    kv_bytes_k1 = sum((lay.keys.numel() + lay.values.numel()) * lay.keys.element_size() for lay in cache_k1.layers)
    kv_bytes_k4 = sum((lay.keys.numel() + lay.values.numel()) * lay.keys.element_size() for lay in cache_k4.layers)
    assert kv_bytes_k1 == kv_bytes_k4, f"Extra KV bytes allocated for K=4: {kv_bytes_k4} vs {kv_bytes_k1}"

    # 3. Verify spectral norm bound ||R_phi||_2 <= 0.92 at init AND under extreme perturbation
    spec_init = ctrl.eq_adapter.residual_spectral_norm()
    assert spec_init <= 0.92 + 1e-6, f"Init spectral norm exceeded 0.92: {spec_init}"
    with torch.no_grad():
        saved_s = ctrl.eq_adapter.s_raw.data.clone()
        saved_b = ctrl.eq_adapter.B_R.data.clone()
        saved_a = ctrl.eq_adapter.A_R.data.clone()
        ctrl.eq_adapter.s_raw.data.fill_(25.0)
        ctrl.eq_adapter.B_R.data.normal_(std=10.0)
        ctrl.eq_adapter.A_R.data.normal_(std=10.0)
    spec_extreme = ctrl.eq_adapter.residual_spectral_norm()
    assert spec_extreme <= 0.92 + 1e-5, f"Spectral norm clamp failed: {spec_extreme} > 0.92"
    with torch.no_grad():
        ctrl.eq_adapter.s_raw.data.copy_(saved_s)
        ctrl.eq_adapter.B_R.data.copy_(saved_b)
        ctrl.eq_adapter.A_R.data.copy_(saved_a)

    # 4. Verify finite 1-step JFB phantom gradients + CPUOffloadAdamW step
    ctrl.model.train()
    ctrl.set_runtime_mode(k_max=4, use_prose_gate=False)
    opt = build_optimizer(ctrl.trainable_parameters(), lr=1e-2, offload_to_cpu=True)
    opt.zero_grad()
    labels = x_ids.clone()
    labels[:, :5] = -100
    out_tr = ctrl.backbone(input_ids=x_ids, use_cache=False)
    lm_w, lm_b = get_lm_head_weight_and_bias(ctrl.model)
    loss = chunked_ce_loss(out_tr.last_hidden_state[:, :-1, :], labels[:, 1:], lm_w, lm_b, chunk_size=4)
    loss.backward()

    grad_norms = {}
    for name, p in [
        ("eta_inj", ctrl.eq_adapter.eta_inj),
        ("step_embed_k3", ctrl.eq_adapter.step_embed),
        ("B_R", ctrl.eq_adapter.B_R),
        ("s_raw", ctrl.eq_adapter.s_raw),
        ("alpha_proj_w", ctrl.eq_adapter.alpha_proj.weight),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        grad_norms[name] = round(float(p.grad.norm().item()), 6)
    assert grad_norms["eta_inj"] > 0.0, "eta_inj must receive nonzero step-1 gradient!"
    assert grad_norms["B_R"] > 0.0, "B_R must receive nonzero phantom gradient!"
    assert any(
        ad.lora_B.grad is not None and float(ad.lora_B.grad.norm().item()) > 0.0
        for ad in ctrl.lora_adapters.values()
    ), "Core LoRA B must receive nonzero 1-step phantom gradient!"
    opt.step()

    # 5. Verify model.generate() end-to-end with EqLoop + Last-Pass KV caching
    ctrl.model.eval()
    ctrl.set_runtime_mode(k_max=4, k_prefill=1, eps_halt=0.0, use_prose_gate=False)
    gen_out = ctrl.model.generate(
        input_ids=x_ids,
        max_new_tokens=4,
        do_sample=False,
        use_cache=True,
        pad_token_id=0,
        eos_token_id=1,
    )
    assert gen_out.shape[1] <= x_ids.shape[1] + 4

    # 6. Verify disjoint training seed generation for Track B categories
    batch = sample_training_batch(
        batch_size=8,
        categories=("symbolic_logic", "deep_state"),
        depth_range=(3, 10),
        step_seed=0,
        base_seed=TRAIN_SEED_OFFSET,
    )
    assert len(batch) == 8

    # 7. Verify bfloat16 numerical stability (init, K=4 forward + 1-step phantom backward)
    model_bf16 = Qwen2ForCausalLM(cfg_hf).to(torch.bfloat16)
    ctrl_bf16 = EqLoopController(model_bf16, cfg=eq_cfg, use_gradient_checkpointing=False)
    ctrl_bf16.model.train()
    ctrl_bf16.set_runtime_mode(k_max=4, use_prose_gate=False)
    out_bf16 = ctrl_bf16.backbone(input_ids=x_ids, use_cache=False)
    lm_w_b, lm_b_b = get_lm_head_weight_and_bias(ctrl_bf16.model)
    loss_bf16 = chunked_ce_loss(out_bf16.last_hidden_state[:, :-1, :], labels[:, 1:], lm_w_b, lm_b_b, chunk_size=4)
    loss_bf16.backward()
    assert torch.isfinite(loss_bf16)
    assert all(torch.isfinite(p.grad).all() for p in ctrl_bf16.trainable_parameters() if p.grad is not None)

    # 8. Verify 0.5B & 1.5B core partition helper
    assert resolve_core_bounds(24) == (9, 15)
    assert resolve_core_bounds(28) == (10, 18)

    return {
        "status": "passed",
        "zero_init_k1_max_diff": round(init_diff, 8),
        "kv_lens_k1": kv_lens_k1,
        "kv_lens_k4": kv_lens_k4,
        "kv_bytes_k1": kv_bytes_k1,
        "kv_bytes_k4": kv_bytes_k4,
        "kv_extra_bytes": kv_bytes_k4 - kv_bytes_k1,
        "spectral_norm_init": round(spec_init, 6),
        "spectral_norm_extreme": round(spec_extreme, 6),
        "phantom_grad_norms": grad_norms,
        "bfloat16_loss": round(float(loss_bf16.item()), 4),
        "disjoint_train_samples": len(batch),
        "core_bounds_0p5b": list(resolve_core_bounds(24)),
        "core_bounds_1p5b": list(resolve_core_bounds(28)),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Track B (EqLoop): Contractive Latent Recurrent Depth.")
    p.add_argument("--cpu-smoke-test", action="store_true", help="Run CPU unit & invariant tests.")
    p.add_argument("--model-dir", type=str, default=str(ROOT / "models" / "base"))
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float32", "float16"))
    p.add_argument("--train-steps", type=int, default=350)
    p.add_argument("--train-seed", type=int, default=TRAIN_SEED_OFFSET + 2000)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--r-inj", type=int, default=32)
    p.add_argument("--k-train-min", type=int, default=2)
    p.add_argument("--k-train-max", type=int, default=10)
    p.add_argument("--eps-halt", type=float, default=0.02)
    p.add_argument("--kl-weight", type=float, default=0.25)
    p.add_argument("--kl-every", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=448)
    p.add_argument("--eval-split", type=str, default="proxy", choices=("proxy", "dev", "val", "ood"))
    p.add_argument("--eval-max-new-tokens", type=int, default=192)
    p.add_argument("--k-prefill", type=int, default=1)
    p.add_argument("--sweep-k", type=int, nargs="+", default=list(DEFAULT_SWEEP_K))
    p.add_argument("--cpu-offload", action="store_true")
    p.add_argument("--burst-minutes", type=float, default=20.0)
    p.add_argument("--report-out", type=str, default=str(DEFAULT_PROXY_REPORT))
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.cpu_smoke_test:
        res = run_cpu_smoke_test()
        print(json.dumps(res, indent=2))
        return 0
    res = run_fast_fail_proxy(args)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
