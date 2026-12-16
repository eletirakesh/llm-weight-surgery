"""Modal Serverless GPU Launcher ($30/mo free tier: L4 / A10G / T4, native bf16, parallel fan-out).

Usage (after ``pip install modal && modal token new``):
  # 1. Fast 2-minute zero-train autopsy + 5-sec teacher-forced probe on L4 (24 GB, native bf16):
  modal run cloud/launchers/modal_app.py --autopsy --model 1.5b --category deep_state --limit 16

  # 2. Run a single command with live streaming logs & persistent HF weight cache:
  modal run cloud/launchers/modal_app.py --run-cmd "python paradigms/fast_probe.py --model-dir Qwen/Qwen2.5-1.5B-Instruct --limit 16"

  # 3. Parallel multi-GPU hypothesis fan-out (runs N commands concurrently on N GPUs!):
  modal run cloud/launchers/modal_app.py --fanout-cmds "python paradigms/fast_probe.py --model-dir Qwen/Qwen2.5-1.5B-Instruct --category deep_state --limit 16;;python paradigms/fast_probe.py --model-dir Qwen/Qwen2.5-1.5B-Instruct --category algo_trace --limit 16"
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None  # Allows local syntax/dry-run checks without modal installed.

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLE_LOCAL_PATH = REPO_ROOT / "cloud" / "dist" / "code_bundle.tar.gz"
REMOTE_BUNDLE_PATH = "/root/code_bundle.tar.gz"
REMOTE_REPO_DIR = "/root/repo"
REMOTE_VOL_DIR = "/vol"
REMOTE_HF_CACHE = "/vol/hf_cache"
REMOTE_CKPT_DIR = "/vol/checkpoints"

MODEL_ALIASES: dict[str, str] = {
    "0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "3b": "Qwen/Qwen2.5-3B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
}


def _resolve_model_id(model: str) -> str:
    return MODEL_ALIASES.get(model.strip().lower(), model)


def _ensure_local_bundle(force: bool = True) -> Path:
    """Pack fresh code_bundle.tar.gz locally so modal run always ships latest edits."""
    if force or not BUNDLE_LOCAL_PATH.is_file():
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from cloud.pack_bundle import pack_bundle

        pack_bundle(BUNDLE_LOCAL_PATH)
    return BUNDLE_LOCAL_PATH


if modal is not None:
    app = modal.App("ai-model-testin-cloud")
    ckpt_volume = modal.Volume.from_name("ai-model-testin-ckpts", create_if_missing=True)

    # Pack fresh bundle at local import time BEFORE image.add_local_file() so
    # first-time runs never miss /root/code_bundle.tar.gz and edits are never stale.
    if modal.is_local():
        _ensure_local_bundle(force=True)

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
        .env(
            {
                "HF_HOME": REMOTE_HF_CACHE,
                "HUGGINGFACE_HUB_CACHE": REMOTE_HF_CACHE,
                "PYTHONUNBUFFERED": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
    )
    if modal.is_local() and BUNDLE_LOCAL_PATH.is_file():
        image = image.add_local_file(str(BUNDLE_LOCAL_PATH), remote_path=REMOTE_BUNDLE_PATH)

    def _unpack_remote_repo() -> Path:
        repo = Path(REMOTE_REPO_DIR)
        if not (repo / "cloud" / "run_cloud_job.py").is_file():
            repo.mkdir(parents=True, exist_ok=True)
            with tarfile.open(REMOTE_BUNDLE_PATH, "r:gz") as tf:
                tf.extractall(repo)
        Path(REMOTE_HF_CACHE).mkdir(parents=True, exist_ok=True)
        Path(REMOTE_CKPT_DIR).mkdir(parents=True, exist_ok=True)
        return repo

    @app.function(
        image=image,
        gpu=os.environ.get("MODAL_GPU", "L4"),
        timeout=7200,
        volumes={REMOTE_VOL_DIR: ckpt_volume},
    )
    def run_shell_on_gpu(job: dict) -> dict:
        """Run one shell command on a dedicated GPU with live streaming stdout."""
        t0 = time.monotonic()
        repo = _unpack_remote_repo()
        name = str(job.get("name", "job"))
        cmd_str = str(job["cmd"]).strip()
        cmd = shlex.split(cmd_str)
        if cmd and cmd[0] in ("python", "python3"):
            cmd[0] = sys.executable

        print(f"[modal:{name}] START cmd={cmd_str}", flush=True)
        lines: list[str] = []
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"[{name}] {line}", end="", flush=True)
            lines.append(line)
        rc = proc.wait()
        ckpt_volume.commit()
        elapsed = round(time.monotonic() - t0, 2)
        print(f"[modal:{name}] DONE rc={rc} elapsed={elapsed}s", flush=True)
        return {
            "name": name,
            "cmd": cmd_str,
            "returncode": rc,
            "elapsed_s": elapsed,
            "tail": "".join(lines[-40:]),
        }

    @app.function(
        image=image,
        timeout=7500,
        volumes={REMOTE_VOL_DIR: ckpt_volume},
    )
    def launch_fanout_coordinator(jobs: list[dict]) -> list[dict]:
        """Run a multi-GPU fan-out strictly inside Modal cloud (immune to local client disconnect)."""
        results = list(run_shell_on_gpu.map(jobs))
        summary_path = Path(REMOTE_CKPT_DIR) / f"fanout_summary_{int(time.time())}.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        ckpt_volume.commit()
        return results

    @app.local_entrypoint()
    def main(
        model: str = "1.5b",
        split: str = "dev",
        category: str = "",
        limit: int = 16,
        autopsy: bool = False,
        smoke_benchmark: bool = False,
        run_cmd: str = "",
        fanout_cmds: str = "",
        fanout_json: str = "",
        detach_spawn: bool = False,
    ) -> None:
        _ensure_local_bundle(force=False)
        jobs: list[dict] = []

        if fanout_json:
            raw = json.loads(Path(fanout_json).read_text(encoding="utf-8"))
            for i, entry in enumerate(raw):
                if isinstance(entry, str):
                    jobs.append({"name": f"h{i}", "cmd": entry})
                else:
                    jobs.append({"name": str(entry.get("name", f"h{i}")), "cmd": str(entry["cmd"])})
        elif fanout_cmds:
            for i, c in enumerate(c.strip() for c in fanout_cmds.split(";;") if c.strip()):
                jobs.append({"name": f"h{i}", "cmd": c})
        elif run_cmd:
            jobs.append({"name": "run", "cmd": run_cmd})
        elif autopsy:
            model_id = _resolve_model_id(model)
            cat_flag = f" --category {category}" if category else ""
            jobs.append(
                {
                    "name": f"autopsy_{model}_{category or 'all'}",
                    "cmd": (
                        f"python paradigms/fast_probe.py --model-dir {model_id} "
                        f"--split {split}{cat_flag} --limit {int(limit)} --batch-size 16"
                    ),
                }
            )
        else:
            cmd = (
                f"python cloud/run_cloud_job.py --model {model} --split {split} "
                f"--ckpt-dir /tmp/local_ckpts --sync-dir {REMOTE_CKPT_DIR}"
            )
            if smoke_benchmark:
                cmd += " --smoke-benchmark"
            jobs.append({"name": f"smoke_{model}", "cmd": cmd})

        if detach_spawn:
            fc = launch_fanout_coordinator.spawn(jobs)
            print(
                json.dumps(
                    {
                        "status": "SPAWNED",
                        "function_call_id": fc.object_id,
                        "jobs": [j["name"] for j in jobs],
                    },
                    indent=2,
                ),
                flush=True,
            )
            return

        if len(jobs) == 1:
            results = [run_shell_on_gpu.remote(jobs[0])]
        else:
            results = list(run_shell_on_gpu.map(jobs))

        summary_dir = REPO_ROOT / "cloud" / "dist" / "modal_runs"
        summary_dir.mkdir(parents=True, exist_ok=True)
        out_path = summary_dir / f"modal_{int(time.time())}.json"
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\n=== MODAL SUMMARY ({len(results)} job(s)) -> {out_path} ===")
        for r in results:
            print(f"  - {r['name']}: rc={r['returncode']} elapsed={r['elapsed_s']}s")
        if any(r["returncode"] != 0 for r in results):
            raise SystemExit(1)
else:

    def main() -> int:
        print(
            json.dumps(
                {
                    "status": "MODAL_NOT_INSTALLED",
                    "install_cmd": "pip install modal && modal token new",
                    "autopsy_cmd": "modal run cloud/launchers/modal_app.py --autopsy --model 1.5b --category deep_state --limit 16",
                    "fanout_example": (
                        "modal run cloud/launchers/modal_app.py --fanout-cmds "
                        "\"python paradigms/fast_probe.py --model-dir Qwen/Qwen2.5-1.5B-Instruct --category deep_state --limit 16;;"
                        "python paradigms/fast_probe.py --model-dir Qwen/Qwen2.5-1.5B-Instruct --category algo_trace --limit 16\""
                    ),
                },
                indent=2,
            )
        )
        return 0


if __name__ == "__main__" and modal is None:
    raise SystemExit(main())
