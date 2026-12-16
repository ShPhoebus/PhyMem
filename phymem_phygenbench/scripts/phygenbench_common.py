#!/usr/bin/env python3
"""Shared helpers for PhyGenBench SA evaluation scripts."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
RESULTS_DIR = ROOT / "results"
SCRIPTS_DIR = ROOT / "scripts"
OLD_DIR = ROOT / "old_mlp_adapter_eval"
DITMEM_SA_DIR = ROOT.parent / "phymem_inference"
PREFETCHED_REFS_DIR = ROOT / "prefetched_refs"

OFFICIAL_PROMPTS_PATH = DATA_DIR / "official_prompts.json"
OFFICIAL_SINGLE_PATH = DATA_DIR / "official_single_question.json"
OFFICIAL_MULTI_PATH = DATA_DIR / "official_multi_question.json"
OFFICIAL_VIDEO_PATH = DATA_DIR / "official_video_question.json"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def slugify(text: str, max_len: int = 48) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_")
    return text[:max_len] or "sample"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_command(cmd: list[str], cwd: Path | None = None, dry_run: bool = False) -> int:
    if dry_run:
        print("DRY_RUN", " ".join(cmd))
        return 0
    result = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    return result.returncode
