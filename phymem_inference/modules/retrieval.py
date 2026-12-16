#!/usr/bin/env python3
"""Retrieval and V-JEPA encoding reused from the earlier working pipeline."""

from __future__ import annotations

import json
import csv
from collections import Counter
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    from transformers import AutoModel, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

MODULE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = MODULE_DIR.parent
VJEPA_ROOT = Path(os.environ.get("VJEPA_CODE_DIR", PIPELINE_ROOT / "third_party" / "vjepa2"))
if str(VJEPA_ROOT) not in sys.path:
    sys.path.insert(0, str(VJEPA_ROOT))

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def load_video_frames(video_path, num_frames=64):
    from decord import VideoReader

    vr = VideoReader(video_path)
    total_frames = len(vr)
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    video = vr.get_batch(indices)
    video_np = np.ascontiguousarray(video.asnumpy())
    video_tensor = torch.tensor(video_np.tolist(), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    return video_tensor


def resize_video(video, target_size=384):
    t, c, h, w = video.shape
    if h < w:
        new_h, new_w = target_size, int(w * target_size / h)
    else:
        new_h, new_w = int(h * target_size / w), target_size

    video = video.permute(1, 0, 2, 3).reshape(1, t * c, h, w)
    video = F.interpolate(video, size=(new_h, new_w), mode="bilinear", align_corners=False)
    return video.reshape(c, t, new_h, new_w).permute(1, 0, 2, 3)


def center_crop(video, crop_size=384):
    _, _, h, w = video.shape
    if h > crop_size:
        top = (h - crop_size) // 2
        video = video[:, :, top:top + crop_size, :]
    if w > crop_size:
        left = (w - crop_size) // 2
        video = video[:, :, :, left:left + crop_size]
    return video


def normalize_video(video, mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD):
    mean_t = torch.tensor(mean).view(1, 3, 1, 1)
    std_t = torch.tensor(std).view(1, 3, 1, 1)
    return (video - mean_t) / std_t


def preprocess_video(video, img_size=384):
    return normalize_video(center_crop(resize_video(video, target_size=img_size), crop_size=img_size))


class SimpleVideoRetriever:
    def __init__(self, captions_csv_path: str, video_dir: str):
        self.video_dir = Path(video_dir)
        self.records = []
        with open(captions_csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                video_id = row.get("video") or row.get("video_id")
                caption = row.get("caption") or ""
                if not video_id:
                    continue
                tokens = self._tokenize(caption)
                self.records.append(
                    {
                        "video": video_id,
                        "caption": caption,
                        "token_counts": Counter(tokens),
                    }
                )

    def _tokenize(self, text: str) -> List[str]:
        cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
        tokens = [tok for tok in cleaned.split() if len(tok) > 1]
        return tokens

    def _cosine(self, a: Counter, b: Counter) -> float:
        if not a or not b:
            return 0.0
        dot = sum(a[token] * b[token] for token in a.keys() & b.keys())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        query_counts = Counter(self._tokenize(query))
        scored = []
        for idx, record in enumerate(self.records):
            scored.append((self._cosine(query_counts, record["token_counts"]), idx))
        sorted_scored = sorted(scored, reverse=True)[:top_k]
        score_by_idx = {idx: score for score, idx in sorted_scored}
        top_indices = [idx for _, idx in sorted_scored]

        results = []
        for rank, idx in enumerate(top_indices, 1):
            record = self.records[idx]
            video_id = record["video"]
            video_path = self.video_dir / video_id
            results.append(
                {
                    "rank": rank,
                    "video_id": video_id,
                    "caption": record["caption"],
                    "similarity_score": float(score_by_idx.get(idx, 0.0)),
                    "video_path": str(video_path) if video_path.exists() else None,
                    "file_exists": video_path.exists(),
                }
            )
        return results


class FAISSVideoRetriever:
    VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".webm", ".mkv", ".flv", ".wmv")

    def __init__(
        self,
        index_path: str,
        id_map_path: str,
        video_dir: str,
        metadata_path: str | None = None,
        model_name: str = "Alibaba-NLP/gte-base-en-v1.5",
        device: str | None = None,
    ):
        if not FAISS_AVAILABLE or not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("FAISS retriever requires faiss and transformers.")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.video_dir = Path(video_dir)
        self.index = faiss.read_index(index_path)
        with open(id_map_path, "r") as f:
            id_map = json.load(f)
        self.idx_to_video_id = {int(k): v for k, v in id_map.items()}
        self.metadata = {}
        if metadata_path and Path(metadata_path).exists():
            with open(metadata_path, "r") as f:
                metadata_list = json.load(f)
            self.metadata = {item["video_id"]: item for item in metadata_list}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(self.device).eval()

    @torch.no_grad()
    def encode_query(self, query: str) -> np.ndarray:
        batch_dict = self.tokenizer(
            [query],
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model(**batch_dict)
        embedding = F.normalize(outputs.last_hidden_state[:, 0], p=2, dim=1)
        return embedding.cpu().numpy().astype("float32")

    def retrieve(self, query: str, top_k: int = 5, exclude_video_id: str | None = None) -> List[Dict]:
        query_vec = self.encode_query(query)
        search_k = top_k + (1 if exclude_video_id else 0)
        scores, indices = self.index.search(query_vec, search_k)

        results = []
        rank = 1
        for score, idx in zip(scores[0], indices[0]):
            video_id = self.idx_to_video_id.get(int(idx))
            if video_id is None or (exclude_video_id and video_id == exclude_video_id):
                continue
            video_path = self.video_dir / video_id
            if not video_path.exists():
                for ext in self.VIDEO_EXTENSIONS:
                    candidate = self.video_dir / f"{video_id}{ext}"
                    if candidate.exists():
                        video_path = candidate
                        break
            results.append(
                {
                    "rank": rank,
                    "video_id": video_id,
                    "caption": self.metadata.get(video_id, {}).get("caption", ""),
                    "similarity_score": float(score),
                    "video_path": str(video_path) if video_path.exists() else None,
                    "file_exists": video_path.exists(),
                }
            )
            rank += 1
            if len(results) >= top_k:
                break
        return results


def load_retriever_faiss(index_dir: str, video_dir: str, device: str = "cuda") -> FAISSVideoRetriever:
    index_dir_path = Path(index_dir)
    return FAISSVideoRetriever(
        index_path=str(index_dir_path / "labels.index"),
        id_map_path=str(index_dir_path / "id_map.json"),
        metadata_path=str(index_dir_path / "metadata.json"),
        video_dir=video_dir,
        device=device,
    )


class VJEPAMemoryEncoder:
    def __init__(
        self,
        model_path: str,
        checkpoint_path: Optional[str] = None,
        device: str = "cuda",
        num_frames: int = 64,
        img_size: int = 384,
        target_t: int = 8,
        target_h: int = 5,
        target_w: int = 5,
        use_fp16: bool = True,
        use_compile: bool = False,
        cache_dir: Optional[str] = None,
    ):
        sys.path.insert(0, str(Path(model_path).parent))
        from src.models.vision_transformer import vit_giant_xformers_rope

        self.device = device
        self.num_frames = num_frames
        self.img_size = img_size
        self.use_fp16 = use_fp16
        self.cache_dir = Path(cache_dir) if cache_dir else None

        if use_fp16 and torch.cuda.is_available():
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32

        self.model = vit_giant_xformers_rope(img_size=(img_size, img_size), num_frames=num_frames)
        self.model = self.model.to(device).to(self.dtype).eval()

        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            state_dict = checkpoint.get("encoder", checkpoint.get("target_encoder", checkpoint))
            if any(k.startswith("module.backbone.") for k in state_dict.keys()):
                state_dict = {
                    k[16:] if k.startswith("module.backbone.") else k: v
                    for k, v in state_dict.items()
                }
            self.model.load_state_dict(state_dict, strict=False)

        if use_compile:
            self.model = torch.compile(self.model, mode="reduce-overhead")

        self.target_t = target_t
        self.target_h = target_h
        self.target_w = target_w
        self.target_tokens = target_t * target_h * target_w
        self.embed_dim = 1408
        self.vjepa_t = 32
        self.vjepa_h = 24
        self.vjepa_w = 24

    def preprocess_video(self, video_path: str) -> torch.Tensor:
        video_tensor = load_video_frames(video_path, num_frames=self.num_frames)
        video_tensor = preprocess_video(video_tensor, img_size=self.img_size)
        return video_tensor.unsqueeze(0).permute(0, 2, 1, 3, 4).to(self.device)

    @torch.inference_mode()
    def encode(self, video_path: str) -> torch.Tensor:
        # Check cache first
        if self.cache_dir is not None:
            token_name = Path(video_path).stem + ".pt"
            cache_path = self.cache_dir / token_name
            if cache_path.exists():
                cached = torch.load(cache_path, map_location=self.device)
                if isinstance(cached, dict):
                    tokens = cached["memory_tokens"].to(self.device)
                else:
                    tokens = cached.to(self.device)
                if tokens.dim() == 2:
                    tokens = tokens.unsqueeze(0)
                return tokens

        video = self.preprocess_video(video_path)
        if self.use_fp16:
            video = video.to(self.dtype)
        autocast_enabled = self.use_fp16 and self.device.startswith("cuda")
        with torch.autocast(device_type="cuda", dtype=self.dtype, enabled=autocast_enabled):
            tokens = self.model(video)

        tokens_5d = tokens.permute(0, 2, 1).reshape(1, self.embed_dim, self.vjepa_t, self.vjepa_h, self.vjepa_w)
        pooled = F.adaptive_avg_pool3d(tokens_5d, (self.target_t, self.target_h, self.target_w))
        return pooled.permute(0, 2, 3, 4, 1).reshape(1, self.target_tokens, self.embed_dim).float()
