"""Dataset helpers for latent-based SA adapter training."""

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import Dataset

TRAINING_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get('PHYMEM_DATA_ROOT', TRAINING_ROOT / 'data'))
K_MAX = 5
DEFAULT_RETRIEVAL_CACHE_SIZE = 512


def build_default_paths():
    return {
        'train_split': DATA_ROOT / 'train_split.json',
        'valid_split': DATA_ROOT / 'valid_split.json',
        'top5_path': DATA_ROOT / 'top5_retrieval_results.json',
        'vae_latents_dir': DATA_ROOT / 'vae_latents',
        'retrieval_tokens_dir': DATA_ROOT / 'vjepa_tokens',
    }


class LatentRetrievalDataset(Dataset):
    def __init__(
        self,
        split_path: Path,
        top5_path: Path,
        vae_latents_dir: Path,
        retrieval_tokens_dir: Path,
        max_frames: int = 0,
        retrieval_cache_size: int = DEFAULT_RETRIEVAL_CACHE_SIZE,
    ):
        with open(split_path, 'r') as f:
            raw_samples = json.load(f)
        with open(top5_path, 'r') as f:
            top5_raw = json.load(f)
        self.top5_results = {
            item['target_video_id']: [ref['video_id'] for ref in item['references'][:K_MAX]]
            for item in top5_raw
        }
        self.vae_latents_dir = vae_latents_dir
        self.retrieval_tokens_dir = retrieval_tokens_dir
        self.max_frames = max_frames
        self.current_epoch = 0
        self.retrieval_cache_size = max(0, retrieval_cache_size)
        self._retrieval_token_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._missing_retrieval_token = torch.zeros(200, 1408)

        self.original_sample_count = len(raw_samples)
        self.missing_target_latent_ids = [
            item['video_id']
            for item in raw_samples
            if not (self.vae_latents_dir / f"{item['video_id']}.pt").exists()
        ]
        missing_target_latents = set(self.missing_target_latent_ids)
        self.filtered_sample_count = len(missing_target_latents)
        self.samples = [
            item for item in raw_samples if item['video_id'] not in missing_target_latents
        ]

    def __len__(self):
        return len(self.samples)

    def set_epoch(self, epoch: int):
        self.current_epoch = int(epoch)

    def __getitem__(self, idx):
        item = self.samples[idx]
        video_id = item['video_id']
        retrieval_tokens, retrieval_exists_mask = self.load_retrieval_tokens(video_id)
        return {
            'video_id': video_id,
            'prompt': item['caption'],
            'latent': self.load_vae_latent(video_id),
            'retrieval_tokens': retrieval_tokens,
            'retrieval_exists_mask': retrieval_exists_mask,
            'ref_video_ids': self.top5_results.get(video_id, [])[:K_MAX],
        }

    def _deterministic_crop_start(self, video_id: str, num_frames: int) -> int:
        if not self.max_frames or num_frames <= self.max_frames:
            return 0
        max_start = num_frames - self.max_frames
        seed_bytes = hashlib.sha256(f'{video_id}:{self.current_epoch}'.encode('utf-8')).digest()[:8]
        seed = int.from_bytes(seed_bytes, 'little', signed=False)
        generator = torch.Generator(device='cpu')
        generator.manual_seed(seed)
        return torch.randint(0, max_start + 1, (1,), generator=generator).item()

    def load_vae_latent(self, video_id: str):
        data = torch.load(self.vae_latents_dir / f'{video_id}.pt', map_location='cpu', weights_only=False)
        latent = data['latent'] if isinstance(data, dict) else data
        if self.max_frames and latent.shape[1] > self.max_frames:
            start = self._deterministic_crop_start(video_id, latent.shape[1])
            latent = latent[:, start:start + self.max_frames]
        return latent

    def _put_retrieval_token_cache(self, video_id: str, token: torch.Tensor):
        if self.retrieval_cache_size <= 0:
            return
        self._retrieval_token_cache[video_id] = token
        self._retrieval_token_cache.move_to_end(video_id)
        while len(self._retrieval_token_cache) > self.retrieval_cache_size:
            self._retrieval_token_cache.popitem(last=False)

    def load_single_retrieval_token(self, video_id: str):
        if video_id in self._retrieval_token_cache:
            self._retrieval_token_cache.move_to_end(video_id)
            return self._retrieval_token_cache[video_id]

        data = torch.load(self.retrieval_tokens_dir / f'{video_id}.pt', map_location='cpu', weights_only=False)
        token = data['memory_tokens'] if isinstance(data, dict) else data
        token = token.contiguous()
        self._put_retrieval_token_cache(video_id, token)
        return token

    def load_retrieval_tokens(self, video_id: str):
        refs = self.top5_results.get(video_id, [])[:K_MAX]
        tokens = []
        exists = []
        for ref_id in refs:
            try:
                tokens.append(self.load_single_retrieval_token(ref_id))
                exists.append(True)
            except FileNotFoundError:
                tokens.append(self._missing_retrieval_token)
                exists.append(False)
        while len(tokens) < K_MAX:
            tokens.append(self._missing_retrieval_token)
            exists.append(False)
        return torch.stack(tokens, dim=0), torch.tensor(exists, dtype=torch.bool)

    @staticmethod
    def collate_fn(batch):
        return {
            'video_id': [item['video_id'] for item in batch],
            'prompt': [item['prompt'] for item in batch],
            'latent': torch.stack([item['latent'] for item in batch], dim=0),
            'retrieval_tokens': torch.stack([item['retrieval_tokens'] for item in batch], dim=0),
            'retrieval_exists_mask': torch.stack([item['retrieval_exists_mask'] for item in batch], dim=0),
            'ref_video_ids': [item['ref_video_ids'] for item in batch],
        }
