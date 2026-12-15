"""Dev-only full second-order activation covariance extractor (Wave 7).

STRICTLY DEV PROMPTS + CALIBRATION_PARAGRAPHS ONLY (zero Val access, zero Dev labels).
Collects uncentered second-moment matrices ``C_calib = (1/N) X^T X`` and
``C_dev = (1/M) X^T X`` at ``mlp.down_proj`` inputs ([4864, 4864]) and
``self_attn.o_proj`` inputs ([896, 896]) across target layers, dropping token-0
attention sinks and static chat-template / SYSTEM_PROMPT headers.

Processes layers in small groups on GPU/CPU with in-place ``addmm_`` accumulation
so RTX 3050 VRAM stays < 2 GB and CPU RAM stays < 6 GB.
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


def _run_group_pass(
    model: Any,
    batches: list[tuple[Any, int]],
    acc_down: dict[int, Any],
    acc_o: dict[int, Any],
    cnt_down: dict[int, int],
    cnt_o: dict[int, int],
    hook_state: dict[str, int],
    device: str,
    torch_mod: Any,
) -> None:
    for buf in acc_down.values():
        buf.zero_()
    for buf in acc_o.values():
        buf.zero_()
    for k in list(cnt_down.keys()):
        cnt_down[k] = 0
    for k in list(cnt_o.keys()):
        cnt_o[k] = 0

    with torch_mod.no_grad():
        for input_ids, drop_prefix in batches:
            hook_state["drop_prefix"] = drop_prefix
            dev_ids = input_ids.to(device) if device != "cpu" else input_ids
            _ = model(input_ids=dev_ids, use_cache=False)
            if device != "cpu":
                del dev_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract dev-only uncentered second-moment covariances (C_calib, C_dev)."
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
        help="Model forward inference dtype (default: bfloat16).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device: auto, cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--layer-start",
        type=int,
        default=4,
        help="First transformer layer index (inclusive, default: 4).",
    )
    parser.add_argument(
        "--layer-end",
        type=int,
        default=23,
        help="Last transformer layer index (inclusive, default: 23).",
    )
    parser.add_argument(
        "--layer-group-size",
        type=int,
        default=4,
        help="Number of layers accumulated simultaneously per pass (default: 4).",
    )
    parser.add_argument(
        "--cov-dtype",
        default="float32",
        choices=["float32", "float16"],
        help="CPU storage dtype for saved covariance matrices (default: float32).",
    )
    parser.add_argument(
        "--out-pt",
        default=str(DIAGNOSTICS_DIR / "second_order_base.pt"),
        help="Output path for second-order covariance .pt artifact.",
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
    cov_dtype = torch.float32 if args.cov_dtype == "float32" else torch.float16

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
    hidden_size = int(getattr(model.config, "hidden_size", 896))
    intermediate_size = int(getattr(model.config, "intermediate_size", 4864))

    layer_start = int(args.layer_start)
    layer_end = int(args.layer_end)
    if not (0 <= layer_start <= layer_end < num_layers):
        raise ValueError(
            f"Invalid layer range [{layer_start}, {layer_end}] for model with {num_layers} layers."
        )
    target_layers = list(range(layer_start, layer_end + 1))

    group_size = max(1, int(args.layer_group_size))
    if device == "cuda" and args.dtype == "float32" and group_size > 2:
        group_size = 2

    calib_batches: list[tuple[Any, int]] = []
    for para in CALIBRATION_PARAGRAPHS:
        ids = tokenizer(para, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if ids.shape[1] > 1:
            calib_batches.append((ids, 1))
    if not calib_batches:
        raise RuntimeError("No usable calibration batches with >1 tokens.")

    # Strictly dev prompt strings only (never dev labels, never val).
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

    c_calib_down: dict[int, Any] = {}
    c_dev_down: dict[int, Any] = {}
    c_calib_o: dict[int, Any] = {}
    c_dev_o: dict[int, Any] = {}
    calib_tokens_map: dict[int, int] = {}
    dev_tokens_map: dict[int, int] = {}

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    hook_state: dict[str, int] = {"drop_prefix": 1}
    try:
        for grp_start in range(0, len(target_layers), group_size):
            grp = target_layers[grp_start : grp_start + group_size]
            acc_down: dict[int, Any] = {
                l_idx: torch.zeros((intermediate_size, intermediate_size), dtype=torch.float32, device=device)
                for l_idx in grp
            }
            acc_o: dict[int, Any] = {
                l_idx: torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=device)
                for l_idx in grp
            }
            cnt_down: dict[int, int] = {l_idx: 0 for l_idx in grp}
            cnt_o: dict[int, int] = {l_idx: 0 for l_idx in grp}
            handles: list[Any] = []

            def _make_cov_hook(
                acc_map: dict[int, Any],
                cnt_map: dict[int, int],
                l_idx: int,
            ):
                def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
                    if not inputs or inputs[0] is None:
                        return
                    x = inputs[0].detach()
                    drop = hook_state["drop_prefix"]
                    if x.ndim == 3:
                        if x.shape[1] <= drop:
                            return
                        x2d = x[:, drop:, :].reshape(-1, x.shape[-1]).to(torch.float32)
                    elif x.ndim == 2:
                        if x.shape[0] <= drop:
                            return
                        x2d = x[drop:, :].to(torch.float32)
                    else:
                        flat = x.reshape(-1, x.shape[-1])
                        if flat.shape[0] <= drop:
                            return
                        x2d = flat[drop:, :].to(torch.float32)
                    acc_map[l_idx].addmm_(x2d.T, x2d)
                    cnt_map[l_idx] += int(x2d.shape[0])
                    del x2d

                return _hook

            for l_idx in grp:
                layer = layers[l_idx]
                handles.append(
                    layer.mlp.down_proj.register_forward_pre_hook(
                        _make_cov_hook(acc_down, cnt_down, l_idx)
                    )
                )
                handles.append(
                    layer.self_attn.o_proj.register_forward_pre_hook(
                        _make_cov_hook(acc_o, cnt_o, l_idx)
                    )
                )

            try:
                _run_group_pass(
                    model,
                    calib_batches,
                    acc_down,
                    acc_o,
                    cnt_down,
                    cnt_o,
                    hook_state,
                    device,
                    torch,
                )
                for l_idx in grp:
                    cd = acc_down[l_idx] / float(max(cnt_down[l_idx], 1))
                    cd = 0.5 * (cd + cd.T)
                    c_calib_down[l_idx] = cd.to(device="cpu", dtype=cov_dtype).contiguous()
                    del cd

                    co = acc_o[l_idx] / float(max(cnt_o[l_idx], 1))
                    co = 0.5 * (co + co.T)
                    c_calib_o[l_idx] = co.to(device="cpu", dtype=cov_dtype).contiguous()
                    del co
                    calib_tokens_map[l_idx] = int(cnt_down[l_idx])

                _run_group_pass(
                    model,
                    dev_batches,
                    acc_down,
                    acc_o,
                    cnt_down,
                    cnt_o,
                    hook_state,
                    device,
                    torch,
                )
                for l_idx in grp:
                    dd = acc_down[l_idx] / float(max(cnt_down[l_idx], 1))
                    dd = 0.5 * (dd + dd.T)
                    c_dev_down[l_idx] = dd.to(device="cpu", dtype=cov_dtype).contiguous()
                    del dd

                    do = acc_o[l_idx] / float(max(cnt_o[l_idx], 1))
                    do = 0.5 * (do + do.T)
                    c_dev_o[l_idx] = do.to(device="cpu", dtype=cov_dtype).contiguous()
                    del do
                    dev_tokens_map[l_idx] = int(cnt_down[l_idx])
            finally:
                for h in handles:
                    h.remove()
                handles.clear()
                acc_down.clear()
                acc_o.clear()
                del acc_down, acc_o
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
    finally:
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
            if device == "cuda"
            else 0.0
        )
        del model, tokenizer
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    mean_dev_drop = sum(dropped_headers) / len(dropped_headers) if dropped_headers else 1.0
    first_l = target_layers[0]
    artifact: dict[str, Any] = {
        "meta": {
            "model_dir": str(model_dir),
            "dtype": args.dtype,
            "cov_dtype": args.cov_dtype,
            "device": device,
            "layer_start": layer_start,
            "layer_end": layer_end,
            "layers": target_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_calib_paragraphs": len(calib_batches),
            "num_dev_prompts": len(dev_batches),
            "calib_tokens": calib_tokens_map.get(first_l, 0),
            "dev_tokens": dev_tokens_map.get(first_l, 0),
            "calib_drop_prefix": 1,
            "dev_header_tokens_dropped_mean": round(mean_dev_drop, 2),
            "uncentered": True,
            "dev_only_no_labels": True,
            "peak_vram_mb": peak_vram_mb,
        },
        "C_calib_down": c_calib_down,
        "C_dev_down": c_dev_down,
        "C_calib_o": c_calib_o,
        "C_dev_o": c_dev_o,
    }

    out_path = Path(args.out_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, str(out_path))
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    ram = get_ram_stats()
    print(
        f"[second_order] device={device} layers={layer_start}..{layer_end} "
        f"calib_tok={calib_tokens_map.get(first_l, 0)} dev_tok={dev_tokens_map.get(first_l, 0)} "
        f"dev_drop_mean={mean_dev_drop:.1f} out={out_path} ({size_mb:.1f} MB) "
        f"peak_vram_mb={peak_vram_mb} peak_rss_mb={ram['peak_rss_mb']} "
        f"elapsed_s={time.perf_counter() - t0:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
