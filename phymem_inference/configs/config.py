#!/usr/bin/env python3
"""Configuration for SA inference pipeline."""

import os
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
SUPP_ROOT = PIPELINE_ROOT.parent
THIRD_PARTY_ROOT = PIPELINE_ROOT / "third_party"
DATA_ROOT = Path(os.environ.get("PHYMEM_INFER_DATA_ROOT", PIPELINE_ROOT / "data"))

VJEPA_TOKEN_CACHE = Path(os.environ.get("VJEPA_TOKEN_CACHE", DATA_ROOT / "vjepa_token_cache"))
WAN_CHECKPOINT_DIR = Path(os.environ.get("WAN_CHECKPOINT_DIR", ""))
VJEPA_CHECKPOINT = Path(os.environ.get("VJEPA_CHECKPOINT", THIRD_PARTY_ROOT / "vjepa2" / "vitg-384.pt"))
CAPTIONS_CSV = Path(os.environ.get("CAPTIONS_CSV", DATA_ROOT / "openvidhd_captions.csv"))
VIDEO_DIR = Path(os.environ.get("VIDEO_DIR", DATA_ROOT / "OpenVidHD"))
OUTPUT_DIR = Path(os.environ.get("PHYMEM_OUTPUT_DIR", PIPELINE_ROOT / "outputs"))
ADAPTER_CHECKPOINT = Path(
    os.environ.get(
        "ADAPTER_CHECKPOINT",
        SUPP_ROOT / "phymem_training" / "outputs" / "checkpoints" / "latest.pt",
    )
)
