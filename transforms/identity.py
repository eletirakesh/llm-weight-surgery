"""Identity reference transform: streams untouched weights through the checkpoint pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transforms._streaming import stream_transform_checkpoint


def apply(
    base_dir: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream all tensors unchanged from ``base_dir`` to ``out_dir``."""
    del params  # Unused reference transform.

    def _identity(key: str, tensor: Any, orig_dtype: Any) -> Any:
        del key, orig_dtype
        return tensor

    summary = stream_transform_checkpoint(
        base_dir=Path(base_dir),
        out_dir=Path(out_dir),
        tensor_fn=_identity,
        context=context,
    )
    summary["transform"] = "identity"
    return summary
