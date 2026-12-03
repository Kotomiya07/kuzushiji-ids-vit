"""Shared GPU training & inference optimization utilities (AMP, TF32, DataLoader kwargs)."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict

import torch


def configure_torch_performance(device: torch.device) -> None:
    """Enable TF32 and cuDNN benchmark on CUDA devices for faster ViT matmuls."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


def select_amp_dtype(device: torch.device, amp_mode: str = "auto") -> torch.dtype | None:
    """Choose optimal autocast dtype: bf16 on Ampere+, fp16 on older CUDA, None on CPU/off."""
    if device.type != "cuda" or amp_mode == "off":
        return None
    if amp_mode == "bf16":
        return torch.bfloat16
    if amp_mode == "fp16":
        return torch.float16
    # auto
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def amp_autocast(device: torch.device, amp_dtype: torch.dtype | None):
    """Return torch.autocast context manager or nullcontext when disabled."""
    if amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def make_grad_scaler(device: torch.device, amp_dtype: torch.dtype | None) -> torch.amp.GradScaler:
    """Create a GradScaler enabled only for CUDA float16 (not needed for bf16/fp32)."""
    enabled = device.type == "cuda" and amp_dtype == torch.float16
    return torch.amp.GradScaler(device.type, enabled=enabled)


def make_dataloader_kwargs(
    device: torch.device,
    num_workers: int = 4,
    prefetch_factor: int = 2,
) -> Dict[str, Any]:
    """Return optimized DataLoader keyword arguments."""
    kwargs: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = prefetch_factor
    return kwargs
