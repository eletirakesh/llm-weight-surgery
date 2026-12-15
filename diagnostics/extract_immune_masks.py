"""Dev-only Adaptive Immune Clonal Selection mask extractor (Theory 8).

STRICTLY DEV PROMPTS + CALIBRATION_PARAGRAPHS ONLY (zero Val access, zero Dev labels).
Captures per-neuron RMS activations at ``mlp.down_proj`` ([4864]) and ``self_attn.o_proj``
([896]) inputs across calibration fluency text vs. dev reasoning prompts, saving compact
``ratio_mlp`` and ``ratio_attn`` selectivity masks to ``--out-pt`` (< 2 MB).
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import BASE_MODEL_DIR, DIAGNOSTICS_DIR, configure_cpu_env, get_ram_stats


def _resolve_device(device_spec: str, torch_mod: Any) -> str:
    spec = device_spec.strip().lower()
    if spec == "auto":
        return "cuda" if torch_mod.cuda.is_available() else "cpu"
    if spec == "cuda" and not torch_mod.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available.")
    if spec not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported --device {device_spec!r}; expected auto, cpu, or cuda.")
    return spec


def _compute_static_header_ids(
    tokenizer: Any,
    format_prompt_fn: Any,
    has_chat_tmpl: bool,
) -> list[int]:
    """Tokenize only the static prefix before the user prompt in format_prompt."""
    marker = "__DEV_PROMPT_BOUNDARY_9F2A__"
    templated = format_prompt_fn(tokenizer, {"prompt": marker})
    if marker not in templated:
        return []
    prefix_str, _ = templated.split(marker, 1)
    if not prefix_str:
        return []
    return list(tokenizer(prefix_str, add_special_tokens=not has_chat_tmpl)["input_ids"])


def _count_matching_prefix(ids_1d: list[int], header_ids: list[int]) -> int:
    limit = min(len(ids_1d), len(header_ids))
    n = 0
    while n < limit and ids_1d[n] == header_ids[n]:
        n += 1
    return n


def _accumulate_rms(
    model: Any,
    token_batches: list[tuple[Any, int]],
    sum_sq_mlp: dict[int, Any],
    sum_sq_attn: dict[int, Any],
    counts_mlp: dict[int, int],
    counts_attn: dict[int, int],
    hook_state: dict[str, Any],
    device: str,
    torch_mod: Any,
) -> None:
    with torch_mod.no_grad():
        for input_ids, drop_prefix in token_batches:
            hook_state["drop_prefix"] = drop_prefix
            hook_state["mlp"].clear()
            hook_state["attn"].clear()
            dev_ids = input_ids.to(device) if device != "cpu" else input_ids
            _ = model(input_ids=dev_ids, use_cache=False)
            if device != "cpu":
                del dev_ids

            for l_idx, (ssq, cnt) in hook_state["mlp"].items():
                if l_idx not in sum_sq_mlp:
                    sum_sq_mlp[l_idx] = ssq
                else:
                    sum_sq_mlp[l_idx] += ssq
                counts_mlp[l_idx] = counts_mlp.get(l_idx, 0) + cnt

            for l_idx, (ssq, cnt) in hook_state["attn"].items():
                if l_idx not in sum_sq_attn:
                    sum_sq_attn[l_idx] = ssq
                else:
                    sum_sq_attn[l_idx] += ssq
                counts_attn[l_idx] = counts_attn.get(l_idx, 0) + cnt

            hook_state["mlp"].clear()
            hook_state["attn"].clear()
            gc.collect()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract dev-only neuron activation selectivity masks (calibration vs dev prompts)."
    )
    parser.add_argument(
        "--model-dir",
        default=str(BASE_MODEL_DIR),
        help="Path to the checkpoint directory to probe.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float32", "bfloat16", "float16"],
        help="Model inference dtype (default: bfloat16).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device: auto, cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--out-pt",
        default=str(DIAGNOSTICS_DIR / "immune_masks.pt"),
        help="Output path for compact .pt mask artifact.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_cpu_env()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmark import CALIBRATION_PARAGRAPHS, format_prompt, get_dev_items

    t0 = time.perf_counter()
    device = _resolve_device(args.device, torch)
    torch_dtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[args.dtype]

    model_dir = Path(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    has_chat_tmpl = bool(
        getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template")
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    if device != "cpu":
        model = model.to(device)
    model.eval()

    core = getattr(model, "model", model)
    layers = getattr(core, "layers", [])
    num_layers = len(layers)

    hook_state: dict[str, Any] = {"drop_prefix": 1, "mlp": {}, "attn": {}}
    handles: list[Any] = []

    def _make_pre_hook(bucket: str, layer_idx: int):
        def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            if not inputs or inputs[0] is None:
                return
            x = inputs[0].detach()
            drop = int(hook_state.get("drop_prefix", 1))
            if x.ndim == 3:
                if x.shape[1] <= drop:
                    return
                x_slice = x[:, drop:, :].to(torch.float32)
                cnt = int(x_slice.shape[0] * x_slice.shape[1])
                ssq = (x_slice * x_slice).sum(dim=(0, 1)).cpu()
                del x_slice
            elif x.ndim == 2:
                if x.shape[0] <= drop:
                    return
                x_slice = x[drop:, :].to(torch.float32)
                cnt = int(x_slice.shape[0])
                ssq = (x_slice * x_slice).sum(dim=0).cpu()
                del x_slice
            else:
                flat = x.reshape(-1, x.shape[-1])
                if flat.shape[0] <= drop:
                    return
                x_slice = flat[drop:, :].to(torch.float32)
                cnt = int(x_slice.shape[0])
                ssq = (x_slice * x_slice).sum(dim=0).cpu()
                del x_slice
            hook_state[bucket][layer_idx] = (ssq, cnt)

        return _hook

    for l_idx, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_pre_hook("mlp", l_idx)))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_make_pre_hook("attn", l_idx)))

    try:
        # Drop token position 0 (attention sink) on calibration sequences, matching extract_contrast.py.
        calib_batches: list[tuple[Any, int]] = []
        for para in CALIBRATION_PARAGRAPHS:
            ids = tokenizer(para, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if ids.shape[1] > 1:
                calib_batches.append((ids, 1))
        if not calib_batches:
            raise RuntimeError("No usable calibration batches with >1 tokens.")

        calib_ssq_mlp: dict[int, Any] = {}
        calib_ssq_attn: dict[int, Any] = {}
        calib_cnt_mlp: dict[int, int] = {}
        calib_cnt_attn: dict[int, int] = {}
        _accumulate_rms(
            model,
            calib_batches,
            calib_ssq_mlp,
            calib_ssq_attn,
            calib_cnt_mlp,
            calib_cnt_attn,
            hook_state,
            device,
            torch,
        )

        # Strictly dev prompt strings only (never labels, never val).
        dev_prompts = [{"prompt": str(item["prompt"])} for item in get_dev_items()]
        header_ids = _compute_static_header_ids(tokenizer, format_prompt, has_chat_tmpl)
        dev_batches: list[tuple[Any, int]] = []
        dropped_headers: list[int] = []
        for item in dev_prompts:
            ids = tokenizer(
                format_prompt(tokenizer, item),
                return_tensors="pt",
                add_special_tokens=not has_chat_tmpl,
            )["input_ids"]
            seq_len = int(ids.shape[1])
            if seq_len <= 1:
                continue
            prefix_match = _count_matching_prefix(ids[0].tolist(), header_ids)
            drop_prefix = max(1, prefix_match)
            if seq_len <= drop_prefix:
                drop_prefix = 1
            dev_batches.append((ids, drop_prefix))
            dropped_headers.append(drop_prefix)
        if not dev_batches:
            raise RuntimeError("No usable dev prompt batches with >1 tokens.")

        dev_ssq_mlp: dict[int, Any] = {}
        dev_ssq_attn: dict[int, Any] = {}
        dev_cnt_mlp: dict[int, int] = {}
        dev_cnt_attn: dict[int, int] = {}
        _accumulate_rms(
            model,
            dev_batches,
            dev_ssq_mlp,
            dev_ssq_attn,
            dev_cnt_mlp,
            dev_cnt_attn,
            hook_state,
            device,
            torch,
        )
    finally:
        for h in handles:
            h.remove()
        handles.clear()
        del model, tokenizer
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    ratio_mlp: dict[int, Any] = {}
    ratio_attn: dict[int, Any] = {}
    a_calib_mlp: dict[int, Any] = {}
    a_calib_attn: dict[int, Any] = {}
    a_dev_mlp: dict[int, Any] = {}
    a_dev_attn: dict[int, Any] = {}

    for l_idx in range(num_layers):
        cm = torch.sqrt(calib_ssq_mlp[l_idx] / max(calib_cnt_mlp[l_idx], 1)).to(torch.float32)
        dm = torch.sqrt(dev_ssq_mlp[l_idx] / max(dev_cnt_mlp[l_idx], 1)).to(torch.float32)
        ca = torch.sqrt(calib_ssq_attn[l_idx] / max(calib_cnt_attn[l_idx], 1)).to(torch.float32)
        da = torch.sqrt(dev_ssq_attn[l_idx] / max(dev_cnt_attn[l_idx], 1)).to(torch.float32)

        a_calib_mlp[l_idx] = cm.contiguous()
        a_dev_mlp[l_idx] = dm.contiguous()
        a_calib_attn[l_idx] = ca.contiguous()
        a_dev_attn[l_idx] = da.contiguous()
        ratio_mlp[l_idx] = (dm / (cm + 1e-5)).to(torch.float32).contiguous()
        ratio_attn[l_idx] = (da / (ca + 1e-5)).to(torch.float32).contiguous()

    mean_dev_drop = sum(dropped_headers) / len(dropped_headers) if dropped_headers else 1.0
    artifact: dict[str, Any] = {
        "meta": {
            "model_dir": str(model_dir),
            "dtype": args.dtype,
            "device": device,
            "num_layers": num_layers,
            "num_calib_paragraphs": len(calib_batches),
            "num_dev_prompts": len(dev_batches),
            "calib_tokens": calib_cnt_mlp.get(0, 0),
            "dev_prompt_tokens": dev_cnt_mlp.get(0, 0),
            "calib_drop_prefix": 1,
            "dev_header_tokens_dropped_mean": round(mean_dev_drop, 2),
            "dev_only_no_labels": True,
        },
        "ratio_mlp": ratio_mlp,
        "ratio_attn": ratio_attn,
        "a_calib_mlp": a_calib_mlp,
        "a_calib_attn": a_calib_attn,
        "a_dev_mlp": a_dev_mlp,
        "a_dev_attn": a_dev_attn,
    }

    out_path = Path(args.out_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, str(out_path))
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    ram = get_ram_stats()
    print(
        f"[immune_masks] device={device} layers={num_layers} calib_tok={calib_cnt_mlp.get(0, 0)} "
        f"dev_tok={dev_cnt_mlp.get(0, 0)} dev_drop_mean={mean_dev_drop:.1f} "
        f"out={out_path} ({size_mb:.2f} MB) elapsed_s={time.perf_counter() - t0:.1f} "
        f"peak_rss_mb={ram['peak_rss_mb']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
