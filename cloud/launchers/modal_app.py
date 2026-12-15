"""Modal Serverless GPU Launcher ($30/mo free tier: T4 / L4 / A10G).

Usage (after ``pip install modal && modal token new``):
  # 1. Pack bundle first:
  python cloud/pack_bundle.py --out cloud/dist/code_bundle.tar.gz

  # 2. Run 2-minute smoke benchmark on L4 (24 GB, native bf16):
  modal run cloud/launchers/modal_app.py --smoke-benchmark --model 0.5b --split proxy

  # 3. Run custom experiment command with persistent volume sync:
  modal run cloud/launchers/modal_app.py --run-cmd "python cloud/run_cloud_job.py --model 1.5b --smoke-benchmark --split val"
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None  # Allows local syntax/dry-run checks without modal installed.

BUNDLE_LOCAL_PATH = Path(__file__).resolve().parent.parent / "dist" / "code_bundle.tar.gz"
REMOTE_BUNDLE_PATH = "/root/code_bundle.tar.gz"
REMOTE_REPO_DIR = "/root/repo"
REMOTE_VOL_DIR = "/vol/checkpoints"

if modal is not None:
    app = modal.App("ai-model-testin-cloud")
    ckpt_volume = modal.Volume.from_name("ai-model-testin-ckpts", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.4.0",
            "transformers>=4.45.0",
            "huggingface_hub>=0.25.0",
            "safetensors>=0.4.5",
            "accelerate>=0.34.0",
            "psutil",
            "scipy",
            "sympy",
            "pyyaml",
        )
    )
    if BUNDLE_LOCAL_PATH.is_file():
        image = image.add_local_file(str(BUNDLE_LOCAL_PATH), remote_path=REMOTE_BUNDLE_PATH)

    def _unpack_remote_repo() -> Path:
        repo = Path(REMOTE_REPO_DIR)
        if not (repo / "cloud" / "run_cloud_job.py").is_file():
            repo.mkdir(parents=True, exist_ok=True)
            with tarfile.open(REMOTE_BUNDLE_PATH, "r:gz") as tf:
                tf.extractall(repo)
        return repo

    @app.function(
        image=image,
        gpu=os.environ.get("MODAL_GPU", "L4"),
        timeout=3600,
        volumes={REMOTE_VOL_DIR: ckpt_volume},
    )
    def run_remote_task(
        model: str = "0.5b",
        split: str = "proxy",
        smoke_benchmark: bool = True,
        run_cmd: str = "",
    ) -> dict:
        repo = _unpack_remote_repo()
        cmd = [
            sys.executable,
            str(repo / "cloud" / "run_cloud_job.py"),
            "--model",
            model,
            "--split",
            split,
            "--ckpt-dir",
            "/tmp/local_ckpts",
            "--sync-dir",
            REMOTE_VOL_DIR,
        ]
        if run_cmd:
            cmd.extend(["--run-cmd", run_cmd])
        elif smoke_benchmark:
            cmd.append("--smoke-benchmark")

        proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, check=False)
        ckpt_volume.commit()
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    @app.local_entrypoint()
    def main(
        model: str = "0.5b",
        split: str = "proxy",
        smoke_benchmark: bool = True,
        run_cmd: str = "",
    ) -> None:
        if not BUNDLE_LOCAL_PATH.is_file():
            raise FileNotFoundError(
                f"Bundle not found at {BUNDLE_LOCAL_PATH}. Run: python cloud/pack_bundle.py"
            )
        result = run_remote_task.remote(
            model=model,
            split=split,
            smoke_benchmark=smoke_benchmark,
            run_cmd=run_cmd,
        )
        print(json.dumps(result, indent=2))
        if result["returncode"] != 0:
            raise SystemExit(result["returncode"])
else:

    def main() -> int:
        print(
            json.dumps(
                {
                    "status": "MODAL_NOT_INSTALLED",
                    "install_cmd": "pip install modal && modal token new",
                    "run_cmd": "modal run cloud/launchers/modal_app.py --smoke-benchmark --model 0.5b --split proxy",
                },
                indent=2,
            )
        )
        return 0


if __name__ == "__main__" and modal is None:
    raise SystemExit(main())
