"""Standalone SA adapter module reused by the training pipeline."""

import os
from pathlib import Path
import sys

MODULE_DIR = Path(__file__).resolve().parent
TRAINING_ROOT = MODULE_DIR.parent
LEGACY_DIR = TRAINING_ROOT / 'legacy_adapter'
if str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

from self_attention_adapter import (  # noqa: F401
    SelfAttentionMemoryAdapter,
    generate_hard_ref_mask,
    generate_soft_gates,
    generate_wan_attention_mask,
)
