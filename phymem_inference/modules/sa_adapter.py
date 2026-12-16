#!/usr/bin/env python3
"""SA adapter helpers for inference."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import torch

MODULE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = MODULE_DIR.parent
TRAINING_SA_DIR = PIPELINE_ROOT.parent / "phymem_training" / "src"
if str(TRAINING_SA_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_SA_DIR))

from sa_adapter import SelfAttentionMemoryAdapter, generate_wan_attention_mask  # type: ignore  # noqa: E402


def build_inference_ref_mask(retrieval_exists_mask: torch.Tensor) -> torch.Tensor:
    """Inference keeps every retrieved reference enabled."""
    return retrieval_exists_mask.to(dtype=torch.bool)


def build_inference_soft_gates(ref_mask: torch.Tensor) -> torch.Tensor:
    """Inference uses deterministic full-strength gates for valid references."""
    return ref_mask.to(dtype=torch.float32)


def _extract_adapter_state_dict(ckpt: Any) -> dict[str, torch.Tensor]:
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint object type: {type(ckpt)}")

    if "adapter" in ckpt and isinstance(ckpt["adapter"], dict):
        return ckpt["adapter"]

    adapter_prefix = "adapter."
    prefixed_keys = [k for k in ckpt.keys() if isinstance(k, str) and k.startswith(adapter_prefix)]
    if prefixed_keys:
        return {k[len(adapter_prefix):]: ckpt[k] for k in prefixed_keys}

    if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        state_dict = ckpt["state_dict"]
        prefixed_keys = [k for k in state_dict.keys() if k.startswith(adapter_prefix)]
        if prefixed_keys:
            return {k[len(adapter_prefix):]: state_dict[k] for k in prefixed_keys}
        return state_dict

    return ckpt


def load_sa_adapter_checkpoint(
    checkpoint_path: str,
    device: str = "cuda",
) -> SelfAttentionMemoryAdapter:
    adapter = SelfAttentionMemoryAdapter()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _extract_adapter_state_dict(ckpt)
    missing, unexpected = adapter.load_state_dict(state_dict, strict=False)
    if missing:
        raise RuntimeError(f"Missing adapter keys while loading {checkpoint_path}: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected adapter keys while loading {checkpoint_path}: {unexpected}")
    return adapter.to(device).eval()
