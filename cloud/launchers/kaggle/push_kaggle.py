"""1-Command Headless Kaggle Kernel Launcher.

Features:
- Packs/uses ``cloud/dist/code_bundle.tar.gz`` and embeds it as base64 directly
  into the staged ``kaggle_runner.py`` when < 700 KB (zero manual UI dataset setup).
- Bakes job configuration (``--model``, ``--split``, ``--smoke-benchmark`` /
  ``--run-cmd``) directly into the staged ``kaggle_runner.py``.
- Auto-reads ``username`` from ``%USERPROFILE%\\.kaggle\\kaggle.json`` (or
  ``KAGGLE_USERNAME``) when ``--username`` is omitted.
- Supports ``--push``, ``--status``, and ``--pull <dir>`` wrapping Kaggle CLI.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cloud.pack_bundle import DEFAULT_OUT_PATH as DEFAULT_BUNDLE_PATH
from cloud.pack_bundle import pack_bundle

STAGE_DIR = REPO_ROOT / "cloud" / "dist" / "kaggle_stage"
MAX_EMBED_BUNDLE_BYTES = 700 * 1024  # 700 KB

KAGGLE_MODEL_SOURCES: dict[str, str] = {
    "0.5b": "qwen-lm/qwen2.5/transformers/0.5b-instruct/1",
    "1.5b": "qwen-lm/qwen2.5/transformers/1.5b-instruct/1",
    "3b": "qwen-lm/qwen2.5/transformers/3b-instruct/1",
    "7b": "qwen-lm/qwen2.5/transformers/7b-instruct/1",
}


def get_kaggle_json_path() -> Path:
    cfg_dir = os.environ.get("KAGGLE_CONFIG_DIR")
    if cfg_dir:
        return Path(cfg_dir) / "kaggle.json"
    return Path.home() / ".kaggle" / "kaggle.json"


def build_kaggle_env() -> dict[str, str]:
    env = os.environ.copy()
    if not env.get("KAGGLE_API_TOKEN"):
        token_path = get_kaggle_json_path()
        if token_path.is_file():
            try:
                data = json.loads(token_path.read_text(encoding="utf-8"))
                key = str(data.get("key", "")).strip()
                if key.startswith("KGAT_"):
                    env["KAGGLE_API_TOKEN"] = key
            except Exception:
                pass
    return env


def resolve_kaggle_username(explicit_username: str | None) -> str:
    if explicit_username:
        return explicit_username.strip()
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user
    token_path = get_kaggle_json_path()
    if token_path.is_file():
        data = json.loads(token_path.read_text(encoding="utf-8"))
        user = str(data.get("username", "")).strip()
        if user:
            return user
    raise ValueError(
        "Kaggle username not provided and not found in KAGGLE_USERNAME or "
        f"{token_path}. Pass --username <USER> or configure kaggle.json."
    )


def check_kaggle_auth() -> tuple[bool, str]:
    cli = shutil.which("kaggle")
    if not cli:
        venv_cli = REPO_ROOT / ".venv" / "Scripts" / "kaggle.exe"
        if venv_cli.is_file():
            cli = str(venv_cli)
    if not cli:
        return False, "kaggle CLI not found in PATH or .venv. Install with: pip install kaggle"

    token_path = get_kaggle_json_path()
    access_token_path = token_path.parent / "access_token"
    has_env = bool(
        os.environ.get("KAGGLE_API_TOKEN")
        or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    )
    if not token_path.is_file() and not access_token_path.is_file() and not has_env:
        return (
            False,
            f"Kaggle token missing. Save kaggle.json to {token_path} or set KAGGLE_API_TOKEN.",
        )
    return True, cli


def stage_kaggle_kernel(
    username: str,
    slug: str = "aimodeltestin-cloud-runner",
    model: str = "0.5b",
    split: str = "proxy",
    smoke_benchmark: bool = True,
    run_cmd: str = "",
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    dataset_source: str | None = None,
    model_source: str | None = None,
    accelerator: str = "NvidiaTeslaT4",
) -> dict[str, Any]:
    """Stage ``kernel-metadata.json`` and self-contained ``kaggle_runner.py``."""
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    if not bundle_path.is_file():
        pack_bundle(out_path=bundle_path)

    bundle_bytes = bundle_path.read_bytes()
    embedded = False
    b64_payload = ""
    if len(bundle_bytes) < MAX_EMBED_BUNDLE_BYTES:
        b64_payload = base64.b64encode(bundle_bytes).decode("ascii")
        embedded = True
    elif not dataset_source:
        raise ValueError(
            f"Bundle size {len(bundle_bytes)} bytes >= {MAX_EMBED_BUNDLE_BYTES} limit; "
            "pass --dataset <user/dataset-slug>."
        )

    meta = json.loads((HERE / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = f"{username}/{slug}"
    if slug != "aimodeltestin-cloud-runner":
        meta["title"] = slug.replace("-", " ").title()
    if dataset_source:
        meta["dataset_sources"] = [dataset_source]
    resolved_model_source = model_source or KAGGLE_MODEL_SOURCES.get(model.lower())
    if resolved_model_source:
        meta["model_sources"] = [resolved_model_source]
    if accelerator:
        meta["machine_shape"] = accelerator
    (STAGE_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    runner_src = (HERE / "kaggle_runner.py").read_text(encoding="utf-8")
    job_cfg = {
        "model": model,
        "split": split,
        "smoke_benchmark": bool(smoke_benchmark),
        "run_cmd": run_cmd,
    }
    target_cfg_block = (
        'DEFAULT_JOB_CONFIG: dict[str, Any] = {\n'
        '    "model": "0.5b",\n'
        '    "split": "proxy",\n'
        '    "smoke_benchmark": True,\n'
        '    "run_cmd": "",\n'
        '}'
    )
    if 'EMBEDDED_BUNDLE_B64: str = ""' not in runner_src or target_cfg_block not in runner_src:
        raise RuntimeError("Unexpected template structure in kaggle_runner.py")

    staged_src = runner_src.replace(
        'EMBEDDED_BUNDLE_B64: str = ""',
        f'EMBEDDED_BUNDLE_B64: str = "{b64_payload}"',
        1,
    ).replace(
        target_cfg_block,
        f"DEFAULT_JOB_CONFIG: dict[str, Any] = {repr(job_cfg)}",
        1,
    )
    staged_runner = STAGE_DIR / "kaggle_runner.py"
    staged_runner.write_text(staged_src, encoding="utf-8")

    return {
        "stage_dir": str(STAGE_DIR),
        "kernel_id": meta["id"],
        "bundle_bytes": len(bundle_bytes),
        "embedded_bundle": embedded,
        "staged_runner_bytes": staged_runner.stat().st_size,
        "job_config": job_cfg,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="1-command headless Kaggle cloud runner.")
    parser.add_argument("--username", default=None, help="Kaggle username (auto-read from kaggle.json if omitted).")
    parser.add_argument("--slug", default="aimodeltestin-cloud-runner", help="Kaggle kernel slug.")
    parser.add_argument("--model", default="0.5b", help="Target model alias or HF ID.")
    parser.add_argument("--split", default="proxy", choices=["proxy", "dev", "val", "ood", "all"])
    parser.add_argument("--smoke-benchmark", action="store_true", default=True, help="Run smoke benchmark (default).")
    parser.add_argument("--no-smoke-benchmark", action="store_false", dest="smoke_benchmark")
    parser.add_argument("--run-cmd", default="", help="Optional custom command inside repo.")
    parser.add_argument("--dataset", default=None, help="Optional Kaggle dataset slug if bundle >= 700 KB.")
    parser.add_argument("--model-source", default=None, help="Optional Kaggle model source slug (auto-mapped for 0.5b/1.5b/3b/7b).")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", help="Kaggle GPU accelerator (e.g. NvidiaTeslaT4).")
    parser.add_argument("--repack", action="store_true", help="Force repack code_bundle.tar.gz before staging.")
    parser.add_argument("--push", action="store_true", help="Push staged kernel via `kaggle kernels push`.")
    parser.add_argument("--status", action="store_true", help="Check live kernel status via `kaggle kernels status`.")
    parser.add_argument("--pull", default=None, help="Download kernel outputs to directory via `kaggle kernels output`.")
    args = parser.parse_args(argv)

    username = resolve_kaggle_username(args.username)
    kernel_id = f"{username}/{args.slug}"

    if args.status or args.pull:
        ok, msg = check_kaggle_auth()
        if not ok:
            print(f"AUTH_REQUIRED: {msg}")
            return 1
        if args.status:
            proc = subprocess.run([msg, "kernels", "status", kernel_id], env=build_kaggle_env(), check=False)
            return proc.returncode
        if args.pull:
            out_dir = Path(args.pull)
            out_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run([msg, "kernels", "output", kernel_id, "-p", str(out_dir)], env=build_kaggle_env(), check=False)
            return proc.returncode

    if args.repack:
        pack_bundle(out_path=DEFAULT_BUNDLE_PATH)

    info = stage_kaggle_kernel(
        username=username,
        slug=args.slug,
        model=args.model,
        split=args.split,
        smoke_benchmark=args.smoke_benchmark,
        run_cmd=args.run_cmd,
        dataset_source=args.dataset,
        model_source=args.model_source,
        accelerator=args.accelerator,
    )
    print(json.dumps(info, indent=2))

    if not args.push:
        print(f'To push manually: kaggle kernels push -p "{info["stage_dir"]}"')
        return 0

    ok, msg = check_kaggle_auth()
    if not ok:
        print(f"AUTH_REQUIRED: {msg}")
        return 1

    push_cmd = [msg, "kernels", "push", "-p", info["stage_dir"]]
    if args.accelerator:
        push_cmd.extend(["--accelerator", args.accelerator])
    proc = subprocess.run(push_cmd, env=build_kaggle_env(), check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
