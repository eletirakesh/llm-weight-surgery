"""CLI entry point for applying a streaming weight/config transform to a checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import configure_cpu_env, get_ram_stats
from transforms import copy_non_weight_files, load_transform


def _parse_json_arg(raw: str | None, arg_name: str) -> dict[str, Any]:
    """Parse a JSON string or '@path/to/file.json' into a dictionary."""
    if raw is None or not raw.strip():
        return {}
    text = raw.strip()
    if text.startswith("@"):
        json_path = Path(text[1:])
        if not json_path.is_file():
            raise FileNotFoundError(f"{arg_name} JSON file not found: {json_path}")
        text = json_path.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{arg_name} must decode to a JSON object, got {type(data).__name__}")
    return data


def _write_json_report(report_path: Path, report: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply a streaming checkpoint transform to produce a modified model directory."
    )
    parser.add_argument(
        "--transform",
        required=True,
        help="Transform module name under transforms/ (e.g. 'identity') or path to a .py file.",
    )
    parser.add_argument(
        "--base-dir",
        required=True,
        help="Path to the source checkpoint directory.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Path to the output checkpoint directory.",
    )
    parser.add_argument(
        "--params-json",
        default="{}",
        help="Transform parameters as a JSON string or '@path/to/params.json'.",
    )
    parser.add_argument(
        "--context-json",
        default="{}",
        help="Optional transform context as a JSON string or '@path/to/context.json'.",
    )
    parser.add_argument(
        "--report-out",
        default=None,
        help="Optional output path for the modifier JSON execution report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_cpu_env()

    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    params = _parse_json_arg(args.params_json, "--params-json")
    context = _parse_json_arg(args.context_json, "--context-json")

    t0 = time.perf_counter()
    transform_mod = load_transform(args.transform)
    transform_result = transform_mod.apply(base_dir, out_dir, params, context)
    extra_copied = copy_non_weight_files(base_dir, out_dir, skip_existing=True)
    gc.collect()

    elapsed_s = round(time.perf_counter() - t0, 4)
    ram = get_ram_stats()

    report: dict[str, Any] = {
        "status": "ok",
        "transform": args.transform,
        "base_dir": str(base_dir),
        "out_dir": str(out_dir),
        "params": params,
        "elapsed_s": elapsed_s,
        "rss_mb": ram["rss_mb"],
        "peak_rss_mb": ram["peak_rss_mb"],
        "extra_copied_non_weight_files": extra_copied,
        "transform_summary": transform_result if isinstance(transform_result, dict) else {"result": transform_result},
    }

    if args.report_out:
        _write_json_report(Path(args.report_out), report)

    print(
        json.dumps(
            {
                "status": "ok",
                "transform": args.transform,
                "out_dir": str(out_dir),
                "elapsed_s": elapsed_s,
                "peak_rss_mb": ram["peak_rss_mb"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
