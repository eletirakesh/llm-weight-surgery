"""Moonshot paradigm prototypes and shared infrastructure."""

from __future__ import annotations

from paradigms.common import (
    TRAIN_SEED_OFFSET,
    CPUOffloadAdamW,
    LoRALinear,
    attach_lora_to_qwen,
    build_optimizer,
    calibration_kl_loss,
    chunked_ce_loss,
    chunked_kl_loss,
    chunked_token_logprobs,
    disable_lora_context,
    format_chat_prompt,
    get_lm_head_weight_and_bias,
    get_suite_prompts,
    load_qwen_model,
    sample_training_batch,
    set_lora_enabled,
)

__all__ = [
    "TRAIN_SEED_OFFSET",
    "CPUOffloadAdamW",
    "LoRALinear",
    "attach_lora_to_qwen",
    "build_optimizer",
    "calibration_kl_loss",
    "chunked_ce_loss",
    "chunked_kl_loss",
    "chunked_token_logprobs",
    "disable_lora_context",
    "format_chat_prompt",
    "get_lm_head_weight_and_bias",
    "get_suite_prompts",
    "load_qwen_model",
    "sample_training_batch",
    "set_lora_enabled",
]
