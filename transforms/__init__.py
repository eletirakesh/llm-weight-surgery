"""Transform registry and streaming checkpoint utilities."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from types import ModuleType

from transforms._streaming import (
    compute_gram_svd,
    copy_non_weight_files,
    list_weight_files,
    stream_transform_checkpoint,
)

__all__ = [
    "compute_gram_svd",
    "copy_non_weight_files",
    "list_weight_files",
    "load_transform",
    "stream_transform_checkpoint",
]


def load_transform(transform_spec: str) -> ModuleType:
    """Load a transform module by name under ``transforms`` or from a ``.py`` path.

    Validates that the resolved module exposes a callable ``apply`` function.
    """
    spec_str = transform_spec.strip()
    if not spec_str:
        raise ValueError("Transform specification must be non-empty.")

    candidate_path = Path(spec_str)
    if spec_str.endswith(".py") or candidate_path.is_file():
        if not candidate_path.is_file():
            raise FileNotFoundError(f"Transform file not found: {candidate_path}")
        module_name = f"transforms._dynamic_{candidate_path.stem}"
        mod_spec = importlib.util.spec_from_file_location(module_name, str(candidate_path))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not create module spec for {candidate_path}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module_name = spec_str if spec_str.startswith("transforms.") else f"transforms.{spec_str}"
        module = importlib.import_module(module_name)

    apply_fn = getattr(module, "apply", None)
    if not callable(apply_fn):
        raise AttributeError(f"Transform {transform_spec!r} does not define a callable apply(...) function.")
    return module
