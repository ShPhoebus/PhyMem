#!/usr/bin/env python3
"""Shared video/frame helpers for PhyGenBench stage evaluation."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from phygenbench_common import OUTPUTS_DIR, RESULTS_DIR, ensure_dir


def sanitize_sub_category(text: str) -> str:
    return text.lower().replace(" ", "_").replace("&", "and")


def _default_video_base() -> Path:
    return OUTPUTS_DIR / "phygenbench_sa"


def _default_results_base() -> Path:
    return RESULTS_DIR / "phygenbench_sa"


def get_video_path(version: str, idx: int, sub_category: str, video_base_dir: Path | None = None) -> Path:
    base = Path(video_base_dir) if video_base_dir else _default_video_base()
    return base / version / f"{idx:03d}_{sanitize_sub_category(sub_category)}.mp4"


def sample_frames(video_path: Path, num_frames: int, cache_key: str | None = None, results_base_dir: Path | None = None) -> list[Path]:
    cache_name = cache_key or video_path.stem
    base = Path(results_base_dir) if results_base_dir else _default_results_base()
    frame_dir = base / "sampled_frames" / cache_name
    ensure_dir(frame_dir)

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frame_paths: list[Path] = []
    for pos, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        frame_path = frame_dir / f"frame_{pos:02d}.jpg"
        cv2.imwrite(str(frame_path), frame)
        frame_paths.append(frame_path)
    cap.release()
    return frame_paths


def extract_specific_frames(video_path: Path, frame_indices: Iterable[int], cache_key: str | None = None, results_base_dir: Path | None = None) -> list[Path]:
    cache_name = cache_key or video_path.stem
    base = Path(results_base_dir) if results_base_dir else _default_results_base()
    frame_dir = base / "selected_frames" / cache_name
    ensure_dir(frame_dir)

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    frame_paths: list[Path] = []
    for pos, idx in enumerate(frame_indices):
        idx = max(0, min(int(idx), total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        frame_path = frame_dir / f"frame_{pos:02d}.jpg"
        cv2.imwrite(str(frame_path), frame)
        frame_paths.append(frame_path)
    cap.release()
    return frame_paths


def first_middle_last(video_path: Path, cache_key: str | None = None, results_base_dir: Path | None = None) -> list[Path]:
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total_frames <= 0:
        return []
    mid = total_frames // 2
    return extract_specific_frames(video_path, [0, mid, total_frames - 1], cache_key=cache_key, results_base_dir=results_base_dir)


@lru_cache(maxsize=1)
def _load_clip():
    from PIL import Image
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    return model.eval(), processor, Image, torch


def select_best_frame(video_path: Path, retrieval_prompt: str, sample_count: int = 16, cache_key: str | None = None, results_base_dir: Path | None = None) -> list[Path]:
    if retrieval_prompt == "Last Frame":
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return extract_specific_frames(video_path, [max(total_frames - 1, 0)], cache_key=cache_key, results_base_dir=results_base_dir)
    if retrieval_prompt == "Middle Frame":
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return extract_specific_frames(video_path, [total_frames // 2], cache_key=cache_key, results_base_dir=results_base_dir)

    sampled = sample_frames(video_path, sample_count, cache_key=f"{cache_key}_retrieval", results_base_dir=results_base_dir)
    if not sampled:
        return []

    try:
        model, processor, Image, torch = _load_clip()
        images = [Image.open(path).convert("RGB") for path in sampled]
        inputs = processor(text=[retrieval_prompt], images=images, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
        scores = outputs.logits_per_image.squeeze(1).tolist()
        if not isinstance(scores, list):
            scores = [scores]
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        return [sampled[best_idx]]
    except Exception:
        mid = len(sampled) // 2
        return [sampled[mid]]

