"""Autonomous experiment controller CLI spawning modifier and evaluator in isolated subprocesses."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    BASE_MODEL_DIR,
    BEST_CKPT_DIR,
    DEFAULT_EVAL_DEVICE,
    DIAGNOSTICS_DIR,
    EXPERIMENTS_JSONL,
    FULL_EVAL_TIMEOUT_SEC,
    MAX_PPL_INCREASE_RATIO,
    RESEARCH_LOG_MD,
    TMP_CKPT_DIR,
    configure_cpu_env,
    load_runtime_config,
    safe_rmtree,
    save_runtime_config,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_json_arg(raw: str | None, arg_name: str) -> dict[str, Any]:
    """Parse an inline JSON string or '@path/to/file.json' into a dict."""
    if raw is None or not raw.strip():
        return {}
    text = raw.strip()
    if text.startswith("@"):
        path = Path(text[1:])
        if not path.is_file():
            raise FileNotFoundError(f"{arg_name} JSON file not found: {path}")
        text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{arg_name} must decode to a JSON object, got {type(data).__name__}")
    return data


def _read_json_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _write_json_file(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    tmp_path.replace(path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_experiments() -> list[dict[str, Any]]:
    if not EXPERIMENTS_JSONL.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in EXPERIMENTS_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError:
            continue
    return records


def _format_ppl(ppl: Any) -> str:
    if isinstance(ppl, (int, float)) and math.isfinite(ppl):
        return f"{ppl:.4f}"
    return str(ppl)


def _format_cat_summary(by_cat: dict[str, Any] | None) -> str:
    if not isinstance(by_cat, dict) or not by_cat:
        return "n/a"
    parts: list[str] = []
    for cat in sorted(by_cat.keys()):
        info = by_cat[cat]
        if isinstance(info, dict):
            parts.append(f"{cat}={info.get('passed', 0)}/{info.get('total', 0)}")
    return ", ".join(parts) if parts else "n/a"


def _strip_traces_bucket(bucket: dict[str, Any] | None) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Return a trace-free copy of a non-validation bucket and the extracted traces list."""
    if not isinstance(bucket, dict):
        return None, []
    traces = list(bucket.get("traces") or [])
    failed_ids = [t.get("id") for t in traces if isinstance(t, dict) and not t.get("passed", False)]
    compact = {k: v for k, v in bucket.items() if k != "traces"}
    compact["failed_ids"] = failed_ids
    return compact, traces


def _extract_val_summary(val_bucket: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strictly preserve only aggregate validation fields (never traces/prompts)."""
    if not isinstance(val_bucket, dict):
        return None
    allowed_keys = ("passed", "total", "score", "by_category", "elapsed_s")
    return {k: val_bucket[k] for k in allowed_keys if k in val_bucket}


def _save_dev_traces(
    out_path: Path,
    exp_id: str,
    model_dir: str,
    dtype_str: str,
    dev_compact: dict[str, Any] | None,
    traces: list[dict[str, Any]],
) -> None:
    payload = {
        "exp_id": exp_id,
        "timestamp": _utc_now_iso(),
        "model_dir": model_dir,
        "dtype": dtype_str,
        "dev_passed": (dev_compact or {}).get("passed", 0),
        "dev_total": (dev_compact or {}).get("total", 0),
        "dev_score": (dev_compact or {}).get("score", 0.0),
        "by_category": (dev_compact or {}).get("by_category", {}),
        "traces": traces,
    }
    _write_json_file(out_path, payload)


def _run_subprocess(cmd: list[str], timeout_s: int, label: str) -> subprocess.CompletedProcess[str]:
    """Run a child Python script as an isolated OS process and stream/capture output."""
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    if proc.stdout:
        for line in proc.stdout.rstrip().splitlines():
            print(f"[{label}] {line}")
    if proc.stderr:
        for line in proc.stderr.rstrip().splitlines():
            print(f"[{label}:err] {line}", file=sys.stderr)
    return proc


def _build_metrics_snapshot(
    report: dict[str, Any],
    model_dir: str,
    dtype_str: str,
    exp_id: str | None = None,
) -> dict[str, Any]:
    stage1 = report.get("stage1") or {}
    dev = report.get("dev") or {}
    val = report.get("val") or {}
    snap: dict[str, Any] = {
        "model_dir": model_dir,
        "dtype": report.get("dtype", dtype_str),
        "ppl": report.get("ppl"),
        "stage1_passed": int(stage1.get("passed", 0)),
        "stage1_total": int(stage1.get("total", 0)),
        "dev_score": float(dev.get("score", 0.0)),
        "dev_passed": int(dev.get("passed", 0)),
        "dev_total": int(dev.get("total", 0)),
        "dev_by_category": dev.get("by_category", {}),
        "val_score": float(val.get("score", 0.0)),
        "val_passed": int(val.get("passed", 0)),
        "val_total": int(val.get("total", 0)),
        "val_by_category": val.get("by_category", {}),
        "elapsed_s": report.get("elapsed_s"),
        "peak_rss_mb": report.get("peak_rss_mb"),
        "timestamp": _utc_now_iso(),
    }
    if exp_id is not None:
        snap["exp_id"] = exp_id
    return snap


def _render_baseline_research_log(
    cfg: dict[str, Any],
    baseline: dict[str, Any],
    traces: list[dict[str, Any]],
) -> str:
    lines: list[str] = [
        "# Autonomous Weight-Engineering Research Log",
        "",
        f"- **Model**: `{cfg.get('active_model_id', 'unknown')}`",
        f"- **Eval Dtype**: `{baseline.get('dtype', 'float32')}`",
        f"- **Timestamp**: `{baseline.get('timestamp')}`",
        "",
        "## Baseline Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Calibration PPL | `{_format_ppl(baseline.get('ppl'))}` |",
        f"| Stage 1 Fast Gate | `{baseline.get('stage1_passed', 0)}/{baseline.get('stage1_total', 0)}` |",
        f"| Dev Score | `{baseline.get('dev_passed', 0)}/{baseline.get('dev_total', 0)} ({baseline.get('dev_score', 0.0):.4f})` |",
        f"| Val Score (Aggregate) | `{baseline.get('val_passed', 0)}/{baseline.get('val_total', 0)} ({baseline.get('val_score', 0.0):.4f})` |",
        f"| Elapsed Time | `{baseline.get('elapsed_s')} s` |",
        f"| Peak RSS | `{baseline.get('peak_rss_mb')} MiB` |",
        "",
        "### Baseline Category Breakdown",
        "",
        "| Category | Dev | Val (Aggregate) |",
        "| --- | --- | --- |",
    ]

    dev_cats = baseline.get("dev_by_category") or {}
    val_cats = baseline.get("val_by_category") or {}
    all_cats = sorted(set(dev_cats.keys()) | set(val_cats.keys()))
    for cat in all_cats:
        d = dev_cats.get(cat) or {}
        v = val_cats.get(cat) or {}
        d_str = f"{d.get('passed', 0)}/{d.get('total', 0)} ({d.get('score', 0.0):.3f})" if d else "n/a"
        v_str = f"{v.get('passed', 0)}/{v.get('total', 0)} ({v.get('score', 0.0):.3f})" if v else "n/a"
        lines.append(f"| {cat} | {d_str} | {v_str} |")

    lines.extend(["", "### Per-Category Dev Failure Analysis", ""])
    traces_by_cat: dict[str, list[dict[str, Any]]] = {}
    for tr in traces:
        if not isinstance(tr, dict):
            continue
        cat = str(tr.get("category", "unknown"))
        traces_by_cat.setdefault(cat, []).append(tr)

    if not traces_by_cat:
        lines.append("_No dev traces were captured._")
    else:
        for cat in sorted(traces_by_cat.keys()):
            cat_items = traces_by_cat[cat]
            failed = [t for t in cat_items if not t.get("passed", False)]
            passed_cnt = len(cat_items) - len(failed)
            lines.append(f"#### `{cat}` ({passed_cnt}/{len(cat_items)} passed, {len(failed)} failed)")
            if not failed:
                lines.append("- All dev items passed.")
            else:
                for item in failed:
                    item_id = item.get("id", "?")
                    expected = repr(str(item.get("expected", ""))[:80])
                    extracted = repr(str(item.get("extracted", ""))[:80])
                    detail = str(item.get("detail", ""))[:120]
                    lines.append(
                        f"- `{item_id}`: expected={expected}, extracted={extracted}"
                        + (f" ({detail})" if detail else "")
                    )
            lines.append("")

    lines.extend(["## Experiments", ""])
    return "\n".join(lines) + "\n"


def _append_experiment_research_log(record: dict[str, Any]) -> None:
    exp_id = record.get("exp_id", "unknown")
    promoted = bool(record.get("promoted", False))
    status_tag = "PROMOTED" if promoted else ("ABORTED" if record.get("aborted") else "REJECTED")
    if record.get("error"):
        status_tag = "ERROR"

    dev = record.get("dev") or {}
    val = record.get("val") or {}
    stage1 = record.get("stage1") or {}

    lines: list[str] = [
        f"### `{exp_id}` — {status_tag}",
        f"- **Timestamp**: `{record.get('timestamp')}` | **Source**: `{record.get('requested_source')}` -> `{record.get('source_dir')}`",
        f"- **Transform**: `{record.get('transform')}` | **Params**: `{json.dumps(record.get('params', {}), ensure_ascii=False)}`",
        f"- **Hypothesis**: {record.get('hypothesis', '')}",
    ]
    if record.get("error"):
        lines.append(f"- **Error**: `{record.get('error')}`")
    else:
        lines.extend(
            [
                f"- **Gate / Metrics**: PPL=`{_format_ppl(record.get('ppl'))}`, "
                f"Stage1=`{stage1.get('passed', 0)}/{stage1.get('total', 0)}`, "
                f"Aborted=`{bool(record.get('aborted', False))}`"
                + (f" (`{record.get('abort_reason')}`)" if record.get("abort_reason") else ""),
                f"- **Dev**: `{dev.get('passed', 0)}/{dev.get('total', 0)} ({dev.get('score', 0.0):.4f})` "
                f"[{_format_cat_summary(dev.get('by_category'))}]",
                f"- **Val**: `{val.get('passed', 0)}/{val.get('total', 0)} ({val.get('score', 0.0):.4f})` "
                f"[{_format_cat_summary(val.get('by_category'))}]",
                f"- **Resources**: total_elapsed=`{record.get('total_elapsed_s')}s`, peak_rss=`{record.get('peak_rss_mb')} MiB`",
            ]
        )
    lines.append(f"- **Decision**: `{status_tag}` (`{record.get('promotion_reason', '')}`)")
    lines.append("")

    if not RESEARCH_LOG_MD.exists():
        RESEARCH_LOG_MD.write_text("# Autonomous Weight-Engineering Research Log\n\n## Experiments\n\n", encoding="utf-8")
    with RESEARCH_LOG_MD.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _check_promotion(
    report: dict[str, Any],
    baseline: dict[str, Any],
    best: dict[str, Any],
) -> tuple[bool, str]:
    """Enforce strict scientific promotion criteria."""
    if report.get("aborted"):
        return False, f"aborted: {report.get('abort_reason') or 'stage1_gate'}"

    ppl = report.get("ppl")
    baseline_ppl = baseline.get("ppl")
    if not isinstance(ppl, (int, float)) or not math.isfinite(ppl):
        return False, f"non_finite_ppl: {ppl}"
    if not isinstance(baseline_ppl, (int, float)) or not math.isfinite(baseline_ppl):
        return False, f"invalid_baseline_ppl: {baseline_ppl}"

    max_ppl = float(baseline_ppl) * MAX_PPL_INCREASE_RATIO
    if float(ppl) > max_ppl:
        return False, f"ppl_exceeded_limit ({ppl:.4f} > {max_ppl:.4f})"

    dev = report.get("dev") or {}
    val = report.get("val") or {}
    dev_score = float(dev.get("score", 0.0))
    val_score = float(val.get("score", 0.0))

    baseline_val_score = float(baseline.get("val_score", 0.0))
    best_val_score = float(best.get("val_score", baseline_val_score))
    best_dev_score = float(best.get("dev_score", baseline.get("dev_score", 0.0)))

    if val_score < baseline_val_score:
        return False, f"val_below_baseline ({val_score:.4f} < {baseline_val_score:.4f})"
    if val_score < best_val_score:
        return False, f"val_below_best ({val_score:.4f} < {best_val_score:.4f})"

    if dev_score > best_dev_score:
        return True, f"improved_dev ({dev_score:.4f} > {best_dev_score:.4f}, val={val_score:.4f})"
    if dev_score == best_dev_score and val_score > best_val_score:
        return True, f"tied_dev_improved_val (dev={dev_score:.4f}, val={val_score:.4f} > {best_val_score:.4f})"

    return (
        False,
        f"did_not_beat_best (dev={dev_score:.4f} vs best={best_dev_score:.4f}, val={val_score:.4f} vs best={best_val_score:.4f})",
    )


def _run_baseline(args: argparse.Namespace) -> int:
    cfg = load_runtime_config()
    dtype_str = args.dtype or str(cfg.get("eval_dtype", "float32"))
    timeout_s = args.timeout if args.timeout is not None else (FULL_EVAL_TIMEOUT_SEC + 60)

    if not BASE_MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Base model directory not found: {BASE_MODEL_DIR}")

    with tempfile.TemporaryDirectory(prefix="eval_baseline_") as tmp_dir:
        report_path = Path(tmp_dir) / "baseline_eval_report.json"
        cmd = [
            sys.executable,
            str(ROOT / "evaluator.py"),
            "--model-dir",
            str(BASE_MODEL_DIR),
            "--dtype",
            dtype_str,
            "--device",
            str(getattr(args, "device", DEFAULT_EVAL_DEVICE)),
            "--report-out",
            str(report_path),
        ]
        proc = _run_subprocess(cmd, timeout_s=timeout_s, label="eval-baseline")
        if proc.returncode != 0 or not report_path.is_file():
            raise RuntimeError(
                f"Baseline evaluator failed (exit={proc.returncode}, report_exists={report_path.is_file()})"
            )
        report = _read_json_file(report_path)

    stage1_compact, _ = _strip_traces_bucket(report.get("stage1"))
    dev_compact, dev_traces = _strip_traces_bucket(report.get("dev"))
    val_summary = _extract_val_summary(report.get("val"))
    baseline_snap = _build_metrics_snapshot(report, str(BASE_MODEL_DIR), dtype_str)

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    _save_dev_traces(
        DIAGNOSTICS_DIR / "baseline_dev_traces.json",
        exp_id="baseline",
        model_dir=str(BASE_MODEL_DIR),
        dtype_str=baseline_snap["dtype"],
        dev_compact=dev_compact,
        traces=dev_traces,
    )

    cfg["eval_dtype"] = baseline_snap["dtype"]
    cfg["baseline"] = baseline_snap
    if "best" not in cfg or cfg["best"].get("exp_id") == "baseline" or not BEST_CKPT_DIR.exists():
        cfg["best"] = {**baseline_snap, "exp_id": "baseline"}
    save_runtime_config(cfg)

    exp_record: dict[str, Any] = {
        "exp_id": "baseline",
        "kind": "baseline",
        "timestamp": baseline_snap["timestamp"],
        "transform": None,
        "params": {},
        "context": {},
        "hypothesis": "Unmodified base model baseline evaluation",
        "requested_source": "base",
        "source_dir": str(BASE_MODEL_DIR),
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
    _append_jsonl(EXPERIMENTS_JSONL, exp_record)
    RESEARCH_LOG_MD.write_text(
        _render_baseline_research_log(cfg, baseline_snap, dev_traces),
        encoding="utf-8",
    )

    print(
        f"[loop] Baseline saved: ppl={_format_ppl(baseline_snap['ppl'])} "
        f"stage1={baseline_snap['stage1_passed']}/{baseline_snap['stage1_total']} "
        f"dev={baseline_snap['dev_passed']}/{baseline_snap['dev_total']} ({baseline_snap['dev_score']:.4f}) "
        f"val={baseline_snap['val_passed']}/{baseline_snap['val_total']} ({baseline_snap['val_score']:.4f}) "
        f"peak_rss={baseline_snap['peak_rss_mb']} MiB"
    )
    return 0


def _resolve_source_dir(requested_source: str) -> Path:
    if requested_source == "best" and BEST_CKPT_DIR.is_dir() and any(BEST_CKPT_DIR.iterdir()):
        return BEST_CKPT_DIR
    return BASE_MODEL_DIR


def _cleanup_tmp_ckpt() -> bool:
    safe_rmtree(TMP_CKPT_DIR)
    return not TMP_CKPT_DIR.exists()


def _run_one(args: argparse.Namespace) -> int:
    if not args.exp_id:
        raise ValueError("--exp-id is required in --mode run-one")
    if not args.transform:
        raise ValueError("--transform is required in --mode run-one")
    if args.hypothesis is None or not str(args.hypothesis).strip():
        raise ValueError("--hypothesis is required in --mode run-one")

    cfg = load_runtime_config()
    baseline = cfg.get("baseline")
    if not isinstance(baseline, dict) or "ppl" not in baseline:
        raise RuntimeError("Baseline metrics missing in runtime_config.json. Run `--mode baseline` first.")
    best = cfg.get("best") if isinstance(cfg.get("best"), dict) else {**baseline, "exp_id": "baseline"}

    dtype_str = args.dtype or str(cfg.get("eval_dtype", baseline.get("dtype", "float32")))
    timeout_s = args.timeout if args.timeout is not None else (FULL_EVAL_TIMEOUT_SEC + 60)

    params = _parse_json_arg(args.params_json, "--params-json")
    context = _parse_json_arg(args.context_json, "--context-json")

    if not _cleanup_tmp_ckpt():
        raise RuntimeError(f"Failed to clean stale temporary checkpoint before experiment: {TMP_CKPT_DIR}")

    source_dir = _resolve_source_dir(args.source)
    t_total_start = time.perf_counter()

    mod_report: dict[str, Any] | None = None
    eval_report: dict[str, Any] | None = None
    error_msg: str | None = None

    with tempfile.TemporaryDirectory(prefix=f"exp_{args.exp_id}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        params_file = tmp_path / "params.json"
        context_file = tmp_path / "context.json"
        mod_report_path = tmp_path / "modifier_report.json"
        eval_report_path = tmp_path / "eval_report.json"

        _write_json_file(params_file, params)
        _write_json_file(context_file, context)

        mod_cmd = [
            sys.executable,
            str(ROOT / "modifier.py"),
            "--transform",
            args.transform,
            "--base-dir",
            str(source_dir),
            "--out-dir",
            str(TMP_CKPT_DIR),
            "--params-json",
            f"@{params_file}",
            "--context-json",
            f"@{context_file}",
            "--report-out",
            str(mod_report_path),
        ]
        try:
            mod_proc = _run_subprocess(mod_cmd, timeout_s=timeout_s, label=f"mod:{args.exp_id}")
            if mod_proc.returncode != 0:
                error_msg = f"modifier_failed (exit={mod_proc.returncode})"
            elif mod_report_path.is_file():
                mod_report = _read_json_file(mod_report_path)
        except subprocess.TimeoutExpired:
            error_msg = f"modifier_timeout ({timeout_s}s)"

        if error_msg is None:
            eval_cmd = [
                sys.executable,
                str(ROOT / "evaluator.py"),
                "--model-dir",
                str(TMP_CKPT_DIR),
                "--dtype",
                dtype_str,
                "--device",
                str(getattr(args, "device", DEFAULT_EVAL_DEVICE)),
                "--baseline-ppl",
                str(baseline["ppl"]),
                "--baseline-stage1",
                str(baseline.get("stage1_passed", 0)),
                "--report-out",
                str(eval_report_path),
            ]
            try:
                eval_proc = _run_subprocess(eval_cmd, timeout_s=timeout_s, label=f"eval:{args.exp_id}")
                if eval_proc.returncode != 0 or not eval_report_path.is_file():
                    error_msg = f"evaluator_failed (exit={eval_proc.returncode}, report_exists={eval_report_path.is_file()})"
                else:
                    eval_report = _read_json_file(eval_report_path)
            except subprocess.TimeoutExpired:
                error_msg = f"evaluator_timeout ({timeout_s}s)"

    total_elapsed_s = round(time.perf_counter() - t_total_start, 3)

    if error_msg is not None or eval_report is None:
        cleaned = _cleanup_tmp_ckpt()
        if not cleaned:
            raise RuntimeError(f"Experiment failed ({error_msg}) and failed to delete {TMP_CKPT_DIR}")

        mod_peak = float((mod_report or {}).get("peak_rss_mb") or 0.0)
        record: dict[str, Any] = {
            "exp_id": args.exp_id,
            "kind": "experiment",
            "timestamp": _utc_now_iso(),
            "transform": args.transform,
            "params": params,
            "context": context,
            "hypothesis": args.hypothesis,
            "requested_source": args.source,
            "source_dir": str(source_dir),
            "dtype": dtype_str,
            "error": error_msg,
            "modifier": mod_report,
            "aborted": True,
            "abort_reason": error_msg,
            "total_elapsed_s": total_elapsed_s,
            "peak_rss_mb": round(mod_peak, 2),
            "promoted": False,
            "promotion_reason": error_msg or "execution_error",
            "tmp_ckpt_cleaned": cleaned,
        }
        _append_jsonl(EXPERIMENTS_JSONL, record)
        _append_experiment_research_log(record)
        print(f"[loop] {args.exp_id} FAILED: {error_msg}; tmp_ckpt_cleaned={cleaned}")
        return 1

    stage1_compact, _ = _strip_traces_bucket(eval_report.get("stage1"))
    dev_compact, dev_traces = _strip_traces_bucket(eval_report.get("dev"))
    val_summary = _extract_val_summary(eval_report.get("val"))
    promoted, reason = _check_promotion(eval_report, baseline, best)

    mod_peak = float((mod_report or {}).get("peak_rss_mb") or 0.0)
    eval_peak = float(eval_report.get("peak_rss_mb") or 0.0)
    peak_rss_mb = round(max(mod_peak, eval_peak), 2)

    tmp_ckpt_cleaned = False
    if promoted:
        safe_rmtree(BEST_CKPT_DIR)
        if BEST_CKPT_DIR.exists():
            raise RuntimeError(f"Failed to remove previous best checkpoint: {BEST_CKPT_DIR}")
        BEST_CKPT_DIR.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(TMP_CKPT_DIR), str(BEST_CKPT_DIR))
        tmp_ckpt_cleaned = not TMP_CKPT_DIR.exists()

        best_snap = _build_metrics_snapshot(eval_report, str(BEST_CKPT_DIR), dtype_str, exp_id=args.exp_id)
        cfg["best"] = best_snap
        save_runtime_config(cfg)

        DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
        _save_dev_traces(
            DIAGNOSTICS_DIR / "best_dev_traces.json",
            exp_id=args.exp_id,
            model_dir=str(BEST_CKPT_DIR),
            dtype_str=best_snap["dtype"],
            dev_compact=dev_compact,
            traces=dev_traces,
        )
    else:
        tmp_ckpt_cleaned = _cleanup_tmp_ckpt()
        if not tmp_ckpt_cleaned:
            raise RuntimeError(f"Failed to delete rejected temporary checkpoint: {TMP_CKPT_DIR}")

    record = {
        "exp_id": args.exp_id,
        "kind": "experiment",
        "timestamp": _utc_now_iso(),
        "transform": args.transform,
        "params": params,
        "context": context,
        "hypothesis": args.hypothesis,
        "requested_source": args.source,
        "source_dir": str(source_dir),
        "dtype": eval_report.get("dtype", dtype_str),
        "modifier": {
            "elapsed_s": (mod_report or {}).get("elapsed_s"),
            "peak_rss_mb": (mod_report or {}).get("peak_rss_mb"),
            "transform_summary": (mod_report or {}).get("transform_summary"),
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
    _append_jsonl(EXPERIMENTS_JSONL, record)
    _append_experiment_research_log(record)

    dev_d = dev_compact or {}
    val_d = val_summary or {}
    print(
        f"[loop] {args.exp_id}: promoted={promoted} ({reason}) | "
        f"ppl={_format_ppl(record['ppl'])} | "
        f"dev={dev_d.get('passed', 0)}/{dev_d.get('total', 0)} ({dev_d.get('score', 0.0):.4f}) | "
        f"val={val_d.get('passed', 0)}/{val_d.get('total', 0)} ({val_d.get('score', 0.0):.4f}) | "
        f"peak_rss={peak_rss_mb} MiB"
    )
    return 0


def _run_status() -> int:
    cfg = load_runtime_config()
    baseline = cfg.get("baseline")
    best = cfg.get("best")
    experiments = _load_experiments()

    print(
        f"Model: {cfg.get('active_model_id', 'unknown')} | "
        f"Eval dtype: {cfg.get('eval_dtype', 'unset')} | "
        f"Best checkpoint present: {BEST_CKPT_DIR.is_dir()}"
    )

    if isinstance(baseline, dict):
        print(
            f"Baseline: ppl={_format_ppl(baseline.get('ppl'))} | "
            f"stage1={baseline.get('stage1_passed', 0)}/{baseline.get('stage1_total', 0)} | "
            f"dev={baseline.get('dev_passed', 0)}/{baseline.get('dev_total', 0)} ({baseline.get('dev_score', 0.0):.4f}) | "
            f"val={baseline.get('val_passed', 0)}/{baseline.get('val_total', 0)} ({baseline.get('val_score', 0.0):.4f})"
        )
    else:
        print("Baseline: not run yet")

    if isinstance(best, dict):
        print(
            f"Best ({best.get('exp_id', 'baseline')}): ppl={_format_ppl(best.get('ppl'))} | "
            f"stage1={best.get('stage1_passed', 0)}/{best.get('stage1_total', 0)} | "
            f"dev={best.get('dev_passed', 0)}/{best.get('dev_total', 0)} ({best.get('dev_score', 0.0):.4f}) | "
            f"val={best.get('val_passed', 0)}/{best.get('val_total', 0)} ({best.get('val_score', 0.0):.4f})"
        )

    if isinstance(baseline, dict) and isinstance(best, dict):
        print("\nCategory Breakdown (Baseline -> Best):")
        b_dev = baseline.get("dev_by_category") or {}
        k_dev = best.get("dev_by_category") or {}
        b_val = baseline.get("val_by_category") or {}
        k_val = best.get("val_by_category") or {}
        cats = sorted(set(b_dev.keys()) | set(k_dev.keys()) | set(b_val.keys()) | set(k_val.keys()))
        for cat in cats:
            bd = b_dev.get(cat) or {}
            kd = k_dev.get(cat) or {}
            bv = b_val.get(cat) or {}
            kv = k_val.get(cat) or {}
            print(
                f"  - {cat:16s} | "
                f"dev: {bd.get('passed', 0)}/{bd.get('total', 0)} -> {kd.get('passed', 0)}/{kd.get('total', 0)} | "
                f"val: {bv.get('passed', 0)}/{bv.get('total', 0)} -> {kv.get('passed', 0)}/{kv.get('total', 0)}"
            )

    if experiments:
        print("\nLeaderboard (top 15):")
        def _sort_key(rec: dict[str, Any]) -> tuple[float, float, float]:
            d = rec.get("dev") or {}
            v = rec.get("val") or {}
            ppl = rec.get("ppl")
            neg_ppl = -float(ppl) if isinstance(ppl, (int, float)) and math.isfinite(ppl) else float("-inf")
            return (float(d.get("score", -1.0)), float(v.get("score", -1.0)), neg_ppl)

        ranked = sorted(experiments, key=_sort_key, reverse=True)[:15]
        for rec in ranked:
            d = rec.get("dev") or {}
            v = rec.get("val") or {}
            tag = "PROMOTED" if rec.get("promoted") else ("BASE" if rec.get("kind") == "baseline" else ("ABORT" if rec.get("aborted") else "REJ"))
            print(
                f"  {str(rec.get('exp_id', '?')):18s} [{tag:8s}] "
                f"tx={str(rec.get('transform') or '-'):22s} "
                f"ppl={_format_ppl(rec.get('ppl')):8s} "
                f"dev={d.get('passed', 0)}/{d.get('total', 0)} ({d.get('score', 0.0):.3f}) "
                f"val={v.get('passed', 0)}/{v.get('total', 0)} ({v.get('score', 0.0):.3f})"
            )
    else:
        print("\nNo entries in experiments.jsonl yet.")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomous experiment controller for checkpoint modification and evaluation."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["baseline", "run-one", "status"],
        help="Controller operating mode.",
    )
    parser.add_argument("--exp-id", default=None, help="Unique experiment identifier (run-one).")
    parser.add_argument("--transform", default=None, help="Transform module name or .py path (run-one).")
    parser.add_argument(
        "--params-json",
        default="{}",
        help="Transform params as inline JSON or '@path/to/params.json' (run-one).",
    )
    parser.add_argument("--hypothesis", default=None, help="Scientific hypothesis text (run-one).")
    parser.add_argument(
        "--source",
        choices=["base", "best"],
        default="base",
        help="Source checkpoint to modify (run-one, default: base).",
    )
    parser.add_argument(
        "--context-json",
        default="{}",
        help="Optional transform context as inline JSON or '@path/to/context.json' (run-one).",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "bfloat16", "float16"],
        default=None,
        help="Optional override for evaluation dtype.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=DEFAULT_EVAL_DEVICE,
        help=f"Evaluation device (default: {DEFAULT_EVAL_DEVICE}).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Optional subprocess timeout override in seconds.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_cpu_env(configure_torch=False)
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "baseline":
        return _run_baseline(args)
    if args.mode == "run-one":
        return _run_one(args)
    if args.mode == "status":
        return _run_status()
    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
