"""CLI entry point for evaluating a checkpoint via benchmark.run_benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_EVAL_DEVICE, configure_cpu_env, get_ram_stats, load_runtime_config


def _write_json_report(report_path: Path, report: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


def _format_bucket_summary(label: str, bucket: dict[str, Any] | None) -> str:
    if not bucket:
        return f"{label}: skipped"
    passed = bucket.get("passed", 0)
    total = bucket.get("total", 0)
    score = bucket.get("score", 0.0)
    by_cat = bucket.get("by_category") or {}
    if isinstance(by_cat, dict) and by_cat:
        cat_parts = []
        for cat_name in sorted(by_cat.keys()):
            cat_info = by_cat[cat_name]
            if isinstance(cat_info, dict):
                cat_parts.append(
                    f"{cat_name}={cat_info.get('passed', 0)}/{cat_info.get('total', 0)}"
                )
        cat_str = f" ({', '.join(cat_parts)})" if cat_parts else ""
    else:
        cat_str = ""
    return f"{label}: {passed}/{total} ({score:.3f}){cat_str}"


def _print_concise_summary(report: dict[str, Any]) -> None:
    ppl = report.get("ppl")
    ppl_str = f"{ppl:.4f}" if isinstance(ppl, (int, float)) and math.isfinite(ppl) else str(ppl)
    aborted = bool(report.get("aborted", False))
    abort_reason = report.get("abort_reason")
    status = f"ABORTED ({abort_reason})" if aborted else "OK"

    lines = [
        f"[eval] status={status} model={report.get('model_dir')} dtype={report.get('dtype')} "
        f"device={report.get('device', 'cpu')} ppl={ppl_str} elapsed_s={report.get('elapsed_s')} "
        f"peak_rss_mb={report.get('peak_rss_mb')}",
        f"[eval] {_format_bucket_summary('stage1', report.get('stage1'))}",
    ]
    if report.get("dev") is not None:
        lines.append(f"[eval] {_format_bucket_summary('dev', report.get('dev'))}")
    if report.get("val") is not None:
        # Only aggregate scores/counts are ever logged; never validation traces.
        lines.append(f"[eval] {_format_bucket_summary('val', report.get('val'))}")

    print("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint deterministically via benchmark.run_benchmark."
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to the model checkpoint directory to evaluate.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float32", "bfloat16", "float16"],
        help="Inference dtype (defaults to eval_dtype in runtime_config.json or float32).",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_EVAL_DEVICE,
        choices=["auto", "cpu", "cuda"],
        help=f"Execution device (default: {DEFAULT_EVAL_DEVICE}).",
    )
    parser.add_argument(
        "--stage1-only",
        action="store_true",
        help="Run only calibration PPL and Stage 1 fast probes.",
    )
    parser.add_argument(
        "--baseline-ppl",
        type=float,
        default=None,
        help="Baseline perplexity for Stage 1 fast-abort gate.",
    )
    parser.add_argument(
        "--baseline-stage1",
        type=int,
        default=None,
        help="Baseline Stage 1 passed count for fast-abort gate.",
    )
    parser.add_argument(
        "--no-dev-traces",
        action="store_true",
        help="Disable capturing per-item dev traces in the output report.",
    )
    parser.add_argument(
        "--report-out",
        default=None,
        help="Optional output path for the full evaluation JSON report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_cpu_env()

    dtype_str = args.dtype
    if dtype_str is None:
        runtime_cfg = load_runtime_config()
        dtype_str = str(runtime_cfg.get("eval_dtype", "float32"))

    from benchmark import run_benchmark

    report = run_benchmark(
        model_dir=str(args.model_dir),
        dtype_str=dtype_str,
        stage1_only=bool(args.stage1_only),
        baseline_ppl=args.baseline_ppl,
        baseline_stage1_passed=args.baseline_stage1,
        capture_dev_traces=not bool(args.no_dev_traces),
        device=str(args.device),
    )

    ram = get_ram_stats()
    reported_peak = report.get("peak_rss_mb")
    if isinstance(reported_peak, (int, float)):
        report["peak_rss_mb"] = round(max(float(reported_peak), ram["peak_rss_mb"]), 2)
    else:
        report["peak_rss_mb"] = ram["peak_rss_mb"]

    if args.report_out:
        _write_json_report(Path(args.report_out), report)

    _print_concise_summary(report)
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
