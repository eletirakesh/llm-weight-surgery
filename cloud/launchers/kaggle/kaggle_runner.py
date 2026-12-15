"""Kaggle headless kernel entrypoint (2x T4 30 GB or P100 16 GB).

Supports two bundle modes:
1. Embedded self-contained mode (default when staged via ``push_kaggle.py``):
   decodes ``EMBEDDED_BUNDLE_B64`` directly into ``/kaggle/working/repo`` with
   zero manual dataset setup.
2. External dataset mode: searches ``/kaggle/input`` or ``/kaggle/working`` for
   ``code_bundle.tar.gz``.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

# Populated automatically by push_kaggle.py when staging for headless execution.
EMBEDDED_BUNDLE_B64: str = ""
DEFAULT_JOB_CONFIG: dict[str, Any] = {
    "model": "0.5b",
    "split": "proxy",
    "smoke_benchmark": True,
    "run_cmd": "",
}

WORK_ROOT = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
REPO_DIR = Path(os.environ.get("KAGGLE_REPO_DIR", str(Path(tempfile.gettempdir()) / "aimodeltestin_repo")))
OUTPUT_DIR = WORK_ROOT / "outputs"
SYNC_DIR = WORK_ROOT / "checkpoints"


def find_bundle() -> Path | None:
    candidates = [
        Path("code_bundle.tar.gz"),
        WORK_ROOT / "code_bundle.tar.gz",
    ]
    if INPUT_ROOT.is_dir():
        candidates.extend(sorted(INPUT_ROOT.rglob("code_bundle.tar.gz")))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def prepare_repo() -> Path:
    if (REPO_DIR / "cloud" / "run_cloud_job.py").is_file():
        return REPO_DIR

    if EMBEDDED_BUNDLE_B64.strip():
        raw_bytes = base64.b64decode(EMBEDDED_BUNDLE_B64.strip())
        REPO_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
            tf.extractall(REPO_DIR)
        return REPO_DIR

    bundle = find_bundle()
    if bundle is None:
        raise FileNotFoundError(
            "No embedded bundle and no code_bundle.tar.gz in /kaggle/input or /kaggle/working. "
            "Stage via `python cloud/launchers/kaggle/push_kaggle.py`."
        )
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(REPO_DIR)
    return REPO_DIR


def main() -> int:
    model = os.environ.get("CLOUD_TARGET_MODEL", str(DEFAULT_JOB_CONFIG.get("model", "0.5b")))
    split = os.environ.get("CLOUD_TARGET_SPLIT", str(DEFAULT_JOB_CONFIG.get("split", "proxy")))
    run_cmd = os.environ.get("CLOUD_RUN_CMD", str(DEFAULT_JOB_CONFIG.get("run_cmd", ""))).strip()
    smoke_benchmark = bool(DEFAULT_JOB_CONFIG.get("smoke_benchmark", True))

    if "--self-test" in sys.argv:
        extracted_ok = False
        if EMBEDDED_BUNDLE_B64.strip():
            repo = prepare_repo()
            extracted_ok = (repo / "cloud" / "run_cloud_job.py").is_file() and (
                repo / "paradigms" / "phase2_verisynth_r1.py"
            ).is_file()
            if not extracted_ok:
                raise RuntimeError(f"Embedded bundle extraction incomplete in {repo}")
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "launcher": "kaggle_runner",
                    "work_root": str(WORK_ROOT),
                    "has_embedded_bundle": bool(EMBEDDED_BUNDLE_B64.strip()),
                    "extracted_ok": extracted_ok,
                    "job_config": {
                        "model": model,
                        "split": split,
                        "smoke_benchmark": smoke_benchmark,
                        "run_cmd": run_cmd,
                    },
                },
                indent=2,
            )
        )
        return 0

    repo = prepare_repo()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SYNC_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(repo / "cloud" / "run_cloud_job.py"),
        "--model",
        model,
        "--split",
        split,
        "--ckpt-dir",
        str(WORK_ROOT / "local_ckpts"),
        "--out-dir",
        str(OUTPUT_DIR),
        "--sync-dir",
        str(SYNC_DIR),
    ]
    if run_cmd:
        cmd.extend(["--run-cmd", run_cmd])
    elif smoke_benchmark:
        cmd.append("--smoke-benchmark")

    proc = subprocess.run(cmd, cwd=str(repo), check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
