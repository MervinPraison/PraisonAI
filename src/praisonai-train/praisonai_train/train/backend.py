"""Which compute backend a training run uses: ``cuda``, ``mlx`` or ``cpu``.

``backend:`` in the config wins; otherwise ``mlx`` on an Apple Silicon Mac
with unsloth's MLX path installed (``pip install 'praisonai-train[mlx]'``),
``cuda`` with an NVIDIA GPU, else ``cpu``. On ``mlx`` unsloth routes
FastLanguageModel / FastModel / SFTTrainer to MLX, so the trainers keep one
code path; only CUDA-only steps (bitsandbytes 4-bit, vLLM, triton) differ.
"""
from __future__ import annotations

import platform
import sys
from typing import Callable, Mapping, Optional

BACKENDS = ("cuda", "mlx", "cpu")
MLX_INSTALL_HINT = "pip install 'praisonai-train[mlx]'  (unsloth + unsloth_zoo[mlx])"


def apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def mlx_available() -> bool:
    """unsloth's MLX path is installed (mlx + unsloth_zoo.mlx) on Apple Silicon."""
    if not apple_silicon():
        return False
    try:
        from unsloth_zoo.mlx import is_mlx_available
    except ImportError:
        return False
    return bool(is_mlx_available())


def _torch_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def torch_unsloth(config: Optional[Mapping] = None) -> bool:
    """Whether a PyTorch task trainer may load unsloth's classes. Not on MLX:
    there unsloth hands back MLX models, so the trainer runs its plain
    transformers / peft path on the Mac's GPU (MPS) instead."""
    config = config or {}
    return config.get("use_unsloth") is not False and resolve(config) != "mlx"


def resolve(config: Optional[Mapping] = None,
            cuda: Optional[Callable[[], bool]] = None) -> str:
    """The backend for ``config`` (see the module docstring); ``cuda`` says
    whether an NVIDIA GPU is usable (default: torch.cuda.is_available)."""
    chosen = str((config or {}).get("backend") or "auto").lower()
    if chosen not in BACKENDS + ("auto",):
        raise ValueError(f"backend must be one of auto, {', '.join(BACKENDS)}; got {chosen!r}.")
    if chosen == "mlx" and not mlx_available():
        raise ValueError(f"backend: mlx needs an Apple Silicon Mac with {MLX_INSTALL_HINT}.")
    if chosen != "auto":
        return chosen
    if mlx_available():
        return "mlx"
    return "cuda" if (cuda or _torch_cuda)() else "cpu"
