"""Dual-T4 Parallel Cloud Runner for Phase 2 Tournament Sweeps.

Launches two independent experiments concurrently on Kaggle 2x T4 (GPU 0 & GPU 1),
or sequentially when only 0/1 GPU is available, streams prefixed logs, and writes
``$CLOUD_OUTPUT_DIR/dual_t4_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def build_preset_commands(
    preset: str,
    model_dir: str,
    out_dir: str,
    py_exe: str = sys.executable,
) -> tuple[list[str], list[str]]:
    """Build deterministic command lists for GPU 0 and GPU 1."""
    out = Path(out_dir)
    if preset == "run_a":
        cmd0 = [
            py_exe,
            str(REPO_ROOT / "paradigms" / "phase2_verisynth_r1.py"),
            "--mode",
            "all",
            "--ablation",
            "none",
            "--model-dir",
            model_dir,
            "--sft-steps",
            "240",
            "--grpo-steps",
            "80",
            "--batch-size",
            "4",
            "--grpo-batch-size",
            "2",
            "--group-size",
            "8",
            "--lr",
            "1.5e-4",
            "--max-new-tokens",
            "256",
            "--eval-splits",
            "val,ood",
            "--eval-batch-size",
            "8",
            "--output-json",
            str(out / "verisynth_r1_full.json"),
        ]
        cmd1 = [
            py_exe,
            str(REPO_ROOT / "paradigms" / "phase2_verisynth_r1.py"),
            "--mode",
            "all",
            "--ablation",
            "sft_only_d5",
            "--model-dir",
            model_dir,
            "--sft-steps",
            "240",
            "--grpo-steps",
            "80",
            "--batch-size",
            "4",
            "--lr",
            "1.5e-4",
            "--max-new-tokens",
            "256",
            "--eval-splits",
            "val,ood",
            "--eval-batch-size",
            "8",
            "--output-json",
            str(out / "verisynth_r1_sft_only_d5.json"),
        ]
        return cmd0, cmd1

    if preset == "run_b":
        cmd0 = [
            py_exe,
            str(REPO_ROOT / "paradigms" / "phase2_eqdelta_ttt.py"),
            "--mode",
            "all",
            "--ablation",
            "none",
            "--model-dir",
            model_dir,
            "--s-ttt",
            "0",
            "--k-eval",
            "8",
            "--steps",
            "240",
            "--batch-size",
            "4",
            "--lr",
            "1.5e-4",
            "--max-new-tokens",
            "320",
            "--eval-splits",
            "val,ood",
            "--eval-batch-size",
            "8",
            "--output-json",
            str(out / "eqdelta_core.json"),
        ]
        cmd1 = [
            py_exe,
            str(REPO_ROOT / "paradigms" / "phase2_sympsoliton.py"),
            "--mode",
            "all",
            "--ablation",
            "none",
            "--model-dir",
            model_dir,
            "--steps",
            "240",
            "--batch-size",
            "4",
            "--lr",
            "1.5e-4",
            "--max-new-tokens",
            "320",
            "--eval-splits",
            "val,ood",
            "--eval-batch-size",
            "8",
            "--output-json",
            str(out / "sympsoliton_full.json"),
        ]
        return cmd0, cmd1

    if preset == "run_b_diag":
        cmd0 = [
            py_exe,
            str(REPO_ROOT / "paradigms" / "phase2_eqdelta_ttt.py"),
            "--mode",
            "all",
            "--ablation",
            "none",
            "--model-dir",
            model_dir,
            "--s-ttt",
            "0",
            "--k-eval",
            "6",
            "--steps",
            "240",
            "--batch-size",
            "4",
            "--lr",
            "1.5e-4",
            "--max-new-tokens",
            "320",
            "--eval-splits",
            "val,ood",
            "--eval-batch-size",
            "8",
            "--output-json",
            str(out / "eqdelta_core_v2.json"),
        ]
        cmd1 = [
            py_exe,
            str(REPO_ROOT / "paradigms" / "phase2_verisynth_r1.py"),
            "--mode",
            "all",
            "--ablation",
            "none",
            "--model-dir",
            model_dir,
            "--sft-steps",
            "240",
            "--grpo-steps",
            "80",
            "--batch-size",
            "4",
            "--grpo-batch-size",
            "2",
            "--group-size",
            "8",
            "--lr",
            "1.5e-4",
            "--max-new-tokens",
            "320",
            "--eval-splits",
            "val,ood",
            "--eval-batch-size",
            "8",
            "--output-json",
            str(out / "verisynth_r1_fixed_768.json"),
        ]
        return cmd0, cmd1

    if preset == "run_15b":
        cmd0 = [
            py_exe,
            str(REPO_ROOT / "paradigms" / "phase2_eqdelta_ttt.py"),
            "--mode",
            "all",
            "--ablation",
            "none",
            "--model-dir",
            model_dir,
            "--s-ttt",
            "0",
            "--k-eval",
            "6",
            "--steps",
            "240",
            "--batch-size",
            "4",
            "--lr",
            "1.5e-4",
            "--max-new-tokens",
            "320",
            "--eval-splits",
            "val,ood",
            "--eval-batch-size",
            "8",
            "--output-json",
            str(out / "eqdelta_15b.json"),
        ]
        cmd1 = [
            py_exe,
            str(REPO_ROOT / "paradigms" / "phase2_verisynth_r1.py"),
            "--mode",
            "all",
            "--ablation",
            "none",
            "--model-dir",
            model_dir,
            "--sft-steps",
            "320",
            "--grpo-steps",
            "80",
            "--batch-size",
            "4",
            "--grpo-batch-size",
            "1",
            "--group-size",
            "6",
            "--lr",
            "1.5e-4",
            "--max-new-tokens",
            "320",
            "--eval-splits",
            "val,ood",
            "--eval-batch-size",
            "8",
            "--output-json",
            str(out / "verisynth_15b.json"),
        ]
        return cmd0, cmd1

    raise ValueError(f"Unknown preset {preset!r}; expected 'run_a', 'run_b', 'run_b_diag', or 'run_15b'.")


def _stream_pipe(pipe: Any, prefix: str) -> None:
    for line in iter(pipe.readline, ""):
        print(f"{prefix} {line.rstrip()}", flush=True)
    pipe.close()


def _run_worker(cmd: list[str] | str, gpu_idx: int, shell: bool = False) -> dict[str, Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    _stream_pipe(proc.stdout, f"[GPU{gpu_idx}]")
    rc = proc.wait()
    return {
        "gpu": gpu_idx,
        "returncode": int(rc),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "cmd": cmd if isinstance(cmd, str) else " ".join(cmd),
    }


def _gpu_count() -> int:
    try:
        import torch

        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:
        return 0


def run_self_test() -> dict[str, Any]:
    """Verify preset command generation without launching GPU training."""
    c0_a, c1_a = build_preset_commands("run_a", "/kaggle/input/qwen", "/kaggle/working/outputs")
    c0_b, c1_b = build_preset_commands("run_b", "/kaggle/input/qwen", "/kaggle/working/outputs")
    c0_bd, c1_bd = build_preset_commands("run_b_diag", "/kaggle/input/qwen", "/kaggle/working/outputs")
    c0_15b, c1_15b = build_preset_commands("run_15b", "/kaggle/input/qwen", "/kaggle/working/outputs")
    assert "phase2_verisynth_r1.py" in " ".join(c0_a)
    assert "sft_only_d5" in " ".join(c1_a)
    assert "phase2_eqdelta_ttt.py" in " ".join(c0_b)
    assert "phase2_sympsoliton.py" in " ".join(c1_b)
    assert "eqdelta_core_v2.json" in " ".join(c0_bd)
    assert "verisynth_r1_fixed_768.json" in " ".join(c1_bd)
    assert "eqdelta_15b.json" in " ".join(c0_15b)
    assert "verisynth_15b.json" in " ".join(c1_15b)
    for cmd in (c0_a, c1_a, c0_b, c1_b, c0_bd, c1_bd, c0_15b, c1_15b):
        assert "/kaggle/input/qwen" in cmd, f"Missing --model-dir target in {cmd}"
    return {
        "status": "PASS",
        "module": "run_dual_t4",
        "run_a_gpu0_len": len(c0_a),
        "run_a_gpu1_len": len(c1_a),
        "run_b_gpu0_len": len(c0_b),
        "run_b_gpu1_len": len(c1_b),
        "run_b_diag_gpu0_len": len(c0_bd),
        "run_b_diag_gpu1_len": len(c1_bd),
        "run_15b_gpu0_len": len(c0_15b),
        "run_15b_gpu1_len": len(c1_15b),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run two Phase 2 jobs in parallel on 2x T4.")
    parser.add_argument("--preset", default="run_a", choices=["run_a", "run_b", "run_b_diag", "run_15b"])
    parser.add_argument("--cmd0", default="", help="Optional custom command for GPU 0.")
    parser.add_argument("--cmd1", default="", help="Optional custom command for GPU 1.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    out_dir = Path(os.environ.get("CLOUD_OUTPUT_DIR", str(REPO_ROOT / "cloud" / "dist" / "smoke_out")))
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = os.environ.get("CLOUD_LOCAL_MODEL_DIR", os.environ.get("CLOUD_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct"))

    if args.cmd0 and args.cmd1:
        c0: list[str] | str = args.cmd0
        c1: list[str] | str = args.cmd1
        use_shell = True
    else:
        c0, c1 = build_preset_commands(args.preset, model_dir=model_dir, out_dir=str(out_dir))
        use_shell = False

    n_gpus = _gpu_count()
    t0 = time.monotonic()
    results: dict[str, Any] = {}

    if n_gpus >= 2:
        t_a = threading.Thread(target=lambda: results.__setitem__("gpu0", _run_worker(c0, 0, shell=use_shell)))
        t_b = threading.Thread(target=lambda: results.__setitem__("gpu1", _run_worker(c1, 1, shell=use_shell)))
        t_a.start()
        t_b.start()
        t_a.join()
        t_b.join()
    else:
        results["gpu0"] = _run_worker(c0, 0, shell=use_shell)
        results["gpu1"] = _run_worker(c1, 0, shell=use_shell)

    summary = {
        "preset": args.preset,
        "gpu_count_detected": n_gpus,
        "model_dir": model_dir,
        "total_elapsed_s": round(time.monotonic() - t0, 3),
        "workers": results,
    }
    (out_dir / "dual_t4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    rc0 = int(results["gpu0"]["returncode"])
    rc1 = int(results["gpu1"]["returncode"])
    return 0 if (rc0 == 0 and rc1 == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
