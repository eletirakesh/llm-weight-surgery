"""Isolated CLI wrapper for the Qwen/Qwen2.5-1.5B-Instruct experiment track."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import loop  # noqa: E402

TRACK_DIR = ROOT / "tracks" / "qwen1_5b"
TRACK_DIAGNOSTICS_DIR = TRACK_DIR / "diagnostics"
TRACK_RUNTIME_CONFIG = TRACK_DIR / "runtime_config.json"


def _init_track() -> None:
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    TRACK_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    if not TRACK_RUNTIME_CONFIG.exists():
        initial_cfg = {
            "active_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "eval_dtype": "bfloat16",
        }
        TRACK_RUNTIME_CONFIG.write_text(
            json.dumps(initial_cfg, indent=2) + "\n", encoding="utf-8"
        )


def _rebind_globals() -> None:
    config.RUNTIME_CONFIG_JSON = TRACK_RUNTIME_CONFIG
    loop.BASE_MODEL_DIR = ROOT / "models" / "base_1.5b"
    loop.BEST_CKPT_DIR = TRACK_DIR / "best_ckpt"
    loop.TMP_CKPT_DIR = TRACK_DIR / "tmp_ckpt"
    loop.EXPERIMENTS_JSONL = TRACK_DIR / "experiments.jsonl"
    loop.RESEARCH_LOG_MD = TRACK_DIR / "research_log.md"
    loop.DIAGNOSTICS_DIR = TRACK_DIAGNOSTICS_DIR
    loop.FULL_EVAL_TIMEOUT_SEC = 3600


def _record_baseline(report_json: Path) -> int:
    report = loop._read_json_file(report_json)
    cfg = config.load_runtime_config()
    dtype_str = str(report.get("dtype") or cfg.get("eval_dtype") or "bfloat16")

    stage1_compact, _ = loop._strip_traces_bucket(report.get("stage1"))
    dev_compact, dev_traces = loop._strip_traces_bucket(report.get("dev"))
    val_summary = loop._extract_val_summary(report.get("val"))
    baseline_snap = loop._build_metrics_snapshot(report, str(loop.BASE_MODEL_DIR), dtype_str)

    loop.DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    loop._save_dev_traces(
        loop.DIAGNOSTICS_DIR / "baseline_dev_traces.json",
        exp_id="baseline",
        model_dir=str(loop.BASE_MODEL_DIR),
        dtype_str=baseline_snap["dtype"],
        dev_compact=dev_compact,
        traces=dev_traces,
    )

    cfg["eval_dtype"] = baseline_snap["dtype"]
    cfg["baseline"] = baseline_snap
    if (
        "best" not in cfg
        or cfg["best"].get("exp_id") == "baseline"
        or not loop.BEST_CKPT_DIR.exists()
    ):
        cfg["best"] = {**baseline_snap, "exp_id": "baseline"}
    config.save_runtime_config(cfg)

    exp_record: dict[str, Any] = {
        "exp_id": "baseline",
        "kind": "baseline",
        "timestamp": baseline_snap["timestamp"],
        "transform": None,
        "params": {},
        "context": {},
        "hypothesis": "Unmodified base model baseline evaluation",
        "requested_source": "base",
        "source_dir": str(loop.BASE_MODEL_DIR),
        "dtype": baseline_snap["dtype"],
        "aborted": bool(report.get("aborted", False)),
        "abort_reason": report.get("abort_reason"),
        "ppl": report.get("ppl"),
        "stage1": stage1_compact,
        "dev": dev_compact,
        "val": val_summary,
        "elapsed_s": report.get("elapsed_s"),
        "peak_rss_mb": report.get("peak_rss_mb"),
        "promoted": False,
        "promotion_reason": "baseline",
    }
    loop._append_jsonl(loop.EXPERIMENTS_JSONL, exp_record)
    loop.RESEARCH_LOG_MD.write_text(
        loop._render_baseline_research_log(cfg, baseline_snap, dev_traces),
        encoding="utf-8",
    )
    print(
        f"[run_1_5b] Baseline saved: ppl={loop._format_ppl(baseline_snap['ppl'])} "
        f"stage1={baseline_snap['stage1_passed']}/{baseline_snap['stage1_total']} "
        f"dev={baseline_snap['dev_passed']}/{baseline_snap['dev_total']} ({baseline_snap['dev_score']:.4f}) "
        f"val={baseline_snap['val_passed']}/{baseline_snap['val_total']} ({baseline_snap['val_score']:.4f})"
    )
    return 0


def _record_one(args: argparse.Namespace) -> int:
    cfg = config.load_runtime_config()
    baseline = cfg.get("baseline")
    best = cfg.get("best")
    if not isinstance(baseline, dict) or not isinstance(best, dict):
        raise RuntimeError("Baseline must be recorded before record-one.")

    eval_report = loop._read_json_file(Path(args.report_json))
    mod_report = (
        loop._read_json_file(Path(args.mod_report_json)) if args.mod_report_json else {}
    )
    params = loop._parse_json_arg(args.params_json, "--params-json")
    source_dir = loop._resolve_source_dir(args.source)
    dtype_str = str(eval_report.get("dtype") or cfg.get("eval_dtype") or "bfloat16")

    stage1_compact, _ = loop._strip_traces_bucket(eval_report.get("stage1"))
    dev_compact, dev_traces = loop._strip_traces_bucket(eval_report.get("dev"))
    val_summary = loop._extract_val_summary(eval_report.get("val"))
    promoted, reason = loop._check_promotion(eval_report, baseline, best)

    mod_peak = float(mod_report.get("peak_rss_mb") or 0.0)
    eval_peak = float(eval_report.get("peak_rss_mb") or 0.0)
    peak_rss_mb = round(max(mod_peak, eval_peak), 2)

    if promoted:
        config.safe_rmtree(loop.BEST_CKPT_DIR)
        if loop.BEST_CKPT_DIR.exists():
            raise RuntimeError(f"Failed to remove previous best checkpoint: {loop.BEST_CKPT_DIR}")
        loop.BEST_CKPT_DIR.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(loop.TMP_CKPT_DIR), str(loop.BEST_CKPT_DIR))
        tmp_ckpt_cleaned = not loop.TMP_CKPT_DIR.exists()

        best_snap = loop._build_metrics_snapshot(
            eval_report, str(loop.BEST_CKPT_DIR), dtype_str, exp_id=args.exp_id
        )
        cfg["best"] = best_snap
        config.save_runtime_config(cfg)

        loop.DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
        loop._save_dev_traces(
            loop.DIAGNOSTICS_DIR / "best_dev_traces.json",
            exp_id=args.exp_id,
            model_dir=str(loop.BEST_CKPT_DIR),
            dtype_str=best_snap["dtype"],
            dev_compact=dev_compact,
            traces=dev_traces,
        )
    else:
        tmp_ckpt_cleaned = loop._cleanup_tmp_ckpt()
        if not tmp_ckpt_cleaned:
            raise RuntimeError(f"Failed to delete rejected temporary checkpoint: {loop.TMP_CKPT_DIR}")

    total_elapsed_s = round(
        float(mod_report.get("elapsed_s") or 0.0) + float(eval_report.get("elapsed_s") or 0.0),
        3,
    )
    record: dict[str, Any] = {
        "exp_id": args.exp_id,
        "kind": "experiment",
        "timestamp": loop._utc_now_iso(),
        "transform": args.transform,
        "params": params,
        "context": {},
        "hypothesis": args.hypothesis,
        "requested_source": args.source,
        "source_dir": str(source_dir),
        "dtype": dtype_str,
        "modifier": {
            "elapsed_s": mod_report.get("elapsed_s"),
            "peak_rss_mb": mod_report.get("peak_rss_mb"),
            "transform_summary": mod_report.get("transform_summary"),
        },
        "aborted": bool(eval_report.get("aborted", False)),
        "abort_reason": eval_report.get("abort_reason"),
        "ppl": eval_report.get("ppl"),
        "stage1": stage1_compact,
        "dev": dev_compact,
        "val": val_summary,
        "eval_elapsed_s": eval_report.get("elapsed_s"),
        "eval_peak_rss_mb": eval_report.get("peak_rss_mb"),
        "total_elapsed_s": total_elapsed_s,
        "peak_rss_mb": peak_rss_mb,
        "promoted": promoted,
        "promotion_reason": reason,
        "tmp_ckpt_cleaned": tmp_ckpt_cleaned,
    }
    loop._append_jsonl(loop.EXPERIMENTS_JSONL, record)
    loop._append_experiment_research_log(record)

    dev_d = dev_compact or {}
    val_d = val_summary or {}
    print(
        f"[run_1_5b] {args.exp_id}: promoted={promoted} ({reason}) | "
        f"ppl={loop._format_ppl(record['ppl'])} | "
        f"dev={dev_d.get('passed', 0)}/{dev_d.get('total', 0)} ({dev_d.get('score', 0.0):.4f}) | "
        f"val={val_d.get('passed', 0)}/{val_d.get('total', 0)} ({val_d.get('score', 0.0):.4f})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    _init_track()
    _rebind_globals()

    raw_argv = sys.argv[1:] if argv is None else argv
    if "--mode" in raw_argv:
        idx = raw_argv.index("--mode")
        mode_val = raw_argv[idx + 1] if idx + 1 < len(raw_argv) else ""
        if mode_val == "record-baseline":
            p = argparse.ArgumentParser()
            p.add_argument("--mode", required=True)
            p.add_argument("--report-json", required=True)
            ns = p.parse_args(raw_argv)
            return _record_baseline(Path(ns.report_json))
        if mode_val == "record-one":
            p = argparse.ArgumentParser()
            p.add_argument("--mode", required=True)
            p.add_argument("--exp-id", required=True)
            p.add_argument("--transform", required=True)
            p.add_argument("--params-json", default="{}")
            p.add_argument("--hypothesis", required=True)
            p.add_argument("--source", choices=["base", "best"], default="base")
            p.add_argument("--report-json", required=True)
            p.add_argument("--mod-report-json", default=None)
            ns = p.parse_args(raw_argv)
            return _record_one(ns)

    return int(loop.main(raw_argv))


if __name__ == "__main__":
    raise SystemExit(main())
