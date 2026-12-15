"""Chunked 1.5B benchmark evaluator and report merger (strictly read-only on benchmark.py)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark  # noqa: E402
from config import DEFAULT_EVAL_DEVICE, configure_cpu_env, get_ram_stats  # noqa: E402


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _eval_subsplit(
    model_dir: str,
    dtype_str: str,
    device: str,
    split_name: str,
) -> dict[str, Any]:
    run_t0 = time.perf_counter()
    configure_cpu_env(configure_torch=False)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    configure_cpu_env(configure_torch=True)

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype={dtype_str!r}")
    torch_dtype = dtype_map[dtype_str]
    target_device = benchmark._resolve_device(device, torch)
    peak_rss_mb = get_ram_stats()["peak_rss_mb"]

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    if target_device != "cpu":
        model = model.to(target_device)
    model.eval()
    gen_config = benchmark._build_greedy_generation_config(model, tokenizer, GenerationConfig)
    peak_rss_mb = max(peak_rss_mb, get_ram_stats()["peak_rss_mb"])

    if split_name == "dev_a":
        specs = benchmark._DEV_SPECS[:12]
        capture_traces = True
        is_val = False
    elif split_name == "dev_b":
        specs = benchmark._DEV_SPECS[12:]
        capture_traces = True
        is_val = False
    elif split_name == "val":
        specs = benchmark._VAL_SPECS
        capture_traces = False
        is_val = True
    else:
        raise ValueError(f"Unsupported subsplit: {split_name}")

    res = benchmark._evaluate_split(
        specs,
        model,
        tokenizer,
        gen_config,
        benchmark.MAX_NEW_TOKENS_DEV,
        torch,
        capture_traces=capture_traces,
        is_validation=is_val,
        device=target_device,
    )
    peak_rss_mb = round(max(peak_rss_mb, get_ram_stats()["peak_rss_mb"]), 2)
    if is_val:
        res.pop("traces", None)

    return {
        "split": split_name,
        "model_dir": model_dir,
        "dtype": dtype_str,
        "device": target_device,
        "elapsed_s": round(time.perf_counter() - run_t0, 3),
        "peak_rss_mb": peak_rss_mb,
        "result": res,
    }


def _merge_reports(paths: list[Path]) -> dict[str, Any]:
    s1_doc, da_doc, db_doc, val_doc = (_read_json(p) for p in paths)

    if s1_doc.get("aborted", False):
        return {
            "model_dir": s1_doc["model_dir"],
            "dtype": s1_doc["dtype"],
            "device": s1_doc["device"],
            "elapsed_s": round(float(s1_doc.get("elapsed_s", 0.0)), 3),
            "peak_rss_mb": round(float(s1_doc.get("peak_rss_mb", 0.0)), 2),
            "aborted": True,
            "abort_reason": s1_doc.get("abort_reason"),
            "ppl": s1_doc.get("ppl"),
            "stage1": s1_doc.get("stage1"),
            "dev": None,
            "val": None,
        }

    da_res = da_doc["result"]
    db_res = db_doc["result"]
    val_raw = val_doc["result"]

    merged_by_cat: dict[str, dict[str, Any]] = {}
    for src in (da_res.get("by_category") or {}, db_res.get("by_category") or {}):
        for cat, stats in src.items():
            entry = merged_by_cat.setdefault(cat, {"passed": 0, "total": 0, "score": 0.0})
            entry["passed"] += int(stats.get("passed", 0))
            entry["total"] += int(stats.get("total", 0))
    for entry in merged_by_cat.values():
        entry["score"] = round(entry["passed"] / entry["total"], 4) if entry["total"] else 0.0

    dev_passed = int(da_res.get("passed", 0)) + int(db_res.get("passed", 0))
    dev_total = int(da_res.get("total", 0)) + int(db_res.get("total", 0))
    dev_merged: dict[str, Any] = {
        "passed": dev_passed,
        "total": dev_total,
        "score": round(dev_passed / dev_total, 4) if dev_total else 0.0,
        "by_category": merged_by_cat,
        "elapsed_s": round(float(da_res.get("elapsed_s", 0.0)) + float(db_res.get("elapsed_s", 0.0)), 3),
        "traces": list(da_res.get("traces") or []) + list(db_res.get("traces") or []),
    }

    val_clean: dict[str, Any] = {
        "passed": int(val_raw.get("passed", 0)),
        "total": int(val_raw.get("total", 0)),
        "score": float(val_raw.get("score", 0.0)),
        "by_category": val_raw.get("by_category") or {},
        "elapsed_s": float(val_raw.get("elapsed_s", 0.0)),
    }

    total_elapsed = round(
        float(s1_doc.get("elapsed_s", 0.0))
        + float(da_doc.get("elapsed_s", 0.0))
        + float(db_doc.get("elapsed_s", 0.0))
        + float(val_doc.get("elapsed_s", 0.0)),
        3,
    )
    peak_rss = round(
        max(
            float(s1_doc.get("peak_rss_mb", 0.0)),
            float(da_doc.get("peak_rss_mb", 0.0)),
            float(db_doc.get("peak_rss_mb", 0.0)),
            float(val_doc.get("peak_rss_mb", 0.0)),
        ),
        2,
    )

    return {
        "model_dir": s1_doc["model_dir"],
        "dtype": s1_doc["dtype"],
        "device": s1_doc["device"],
        "elapsed_s": total_elapsed,
        "peak_rss_mb": peak_rss,
        "aborted": False,
        "abort_reason": None,
        "ppl": s1_doc.get("ppl"),
        "stage1": s1_doc.get("stage1"),
        "dev": dev_merged,
        "val": val_clean,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chunked 1.5B evaluator and merger.")
    parser.add_argument("--model-dir", default="", help="Checkpoint directory.")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--device", default=DEFAULT_EVAL_DEVICE, choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--split",
        required=True,
        choices=["stage1", "dev_a", "dev_b", "val", "merge"],
    )
    parser.add_argument("--out-json", required=True, help="Output JSON path.")
    parser.add_argument(
        "--merge-inputs",
        nargs=4,
        default=None,
        metavar=("S1", "DEV_A", "DEV_B", "VAL"),
        help="4 split JSON files to merge when --split merge.",
    )
    parser.add_argument("--baseline-ppl", type=float, default=None)
    parser.add_argument("--baseline-stage1", type=int, default=None)
    args = parser.parse_args(argv)

    out_path = Path(args.out_json)
    if args.split == "merge":
        if not args.merge_inputs:
            parser.error("--merge-inputs S1 DEV_A DEV_B VAL is required for --split merge")
        merged = _merge_reports([Path(p) for p in args.merge_inputs])
        _write_json(out_path, merged)
        print(
            f"[eval_1_5b_split] merged: ppl={merged.get('ppl')} "
            f"dev={(merged.get('dev') or {}).get('passed', 0)}/{(merged.get('dev') or {}).get('total', 0)} "
            f"val={(merged.get('val') or {}).get('passed', 0)}/{(merged.get('val') or {}).get('total', 0)}"
        )
        return 0

    if not args.model_dir:
        parser.error("--model-dir is required for evaluation splits")

    if args.split == "stage1":
        report = benchmark.run_benchmark(
            model_dir=args.model_dir,
            dtype_str=args.dtype,
            stage1_only=True,
            baseline_ppl=args.baseline_ppl,
            baseline_stage1_passed=args.baseline_stage1,
            capture_dev_traces=True,
            device=args.device,
        )
        _write_json(out_path, report)
        s1 = report.get("stage1") or {}
        print(
            f"[eval_1_5b_split] stage1: ppl={report.get('ppl')} "
            f"passed={s1.get('passed', 0)}/{s1.get('total', 0)} aborted={report.get('aborted')}"
        )
        return 0

    doc = _eval_subsplit(args.model_dir, args.dtype, args.device, args.split)
    _write_json(out_path, doc)
    res = doc["result"]
    print(
        f"[eval_1_5b_split] {args.split}: passed={res['passed']}/{res['total']} "
        f"elapsed={doc['elapsed_s']}s peak_rss={doc['peak_rss_mb']} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
