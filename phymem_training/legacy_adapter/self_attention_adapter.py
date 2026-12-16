#!/usr/bin/env python3
"""
Self-attention memory adapter for V-JEPA tokens.

This module keeps the adapter design independent from the Wan parallelism mode.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn


def get_1d_sincos_pos_embed(embed_dim: int, length: int) -> torch.Tensor:
    if embed_dim <= 0:
        return torch.zeros(length, 0)

    half_dim = (embed_dim + 1) // 2
    omega = torch.arange(half_dim, dtype=torch.float32)
    if half_dim > 1:
        omega = omega / (half_dim - 1)
    omega = 1.0 / (10000**omega)

    pos = torch.arange(length, dtype=torch.float32)
    out = torch.einsum("i,j->ij", pos, omega)
    emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    return emb[:, :embed_dim]


def get_3d_sincos_pos_embed(embed_dim: int, grid_t: int, grid_h: int, grid_w: int) -> torch.Tensor:
    dim_t = embed_dim // 3 + (1 if embed_dim % 3 > 0 else 0)
    dim_h = embed_dim // 3 + (1 if embed_dim % 3 > 1 else 0)
    dim_w = embed_dim - dim_t - dim_h

    emb_t = get_1d_sincos_pos_embed(dim_t, grid_t).view(grid_t, 1, 1, dim_t)
    emb_h = get_1d_sincos_pos_embed(dim_h, grid_h).view(1, grid_h, 1, dim_h)
    emb_w = get_1d_sincos_pos_embed(dim_w, grid_w).view(1, 1, grid_w, dim_w)

    emb = torch.cat(
        [
            emb_t.expand(grid_t, grid_h, grid_w, dim_t),
            emb_h.expand(grid_t, grid_h, grid_w, dim_h),
            emb_w.expand(grid_t, grid_h, grid_w, dim_w),
        ],
        dim=-1,
    )
    return emb.reshape(grid_t * grid_h * grid_w, embed_dim)


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_mult: float = 2.0, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"{dim=} must be divisible by {num_heads=}")

        hidden_dim = int(dim * ffn_mult)
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_in = self.norm1(x)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class SelfAttentionMemoryAdapter(nn.Module):
    def __init__(
        self,
        in_dim: int = 1408,
        out_dim: int = 1536,
        num_tokens: int = 200,
        grid_shape: Tuple[int, int, int] = (8, 5, 5),
        num_layers: int = 2,
        num_heads: int = 22,
        ffn_mult: float = 2.0,
        dropout: float = 0.0,
        k_max: int = 5,
        init_alpha: float = 0.2,
        use_rank_embedding: bool = True,
    ):
        super().__init__()
        if grid_shape[0] * grid_shape[1] * grid_shape[2] != num_tokens:
            raise ValueError(f"{grid_shape=} does not match {num_tokens=}")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_tokens = num_tokens
        self.k_max = k_max
        self.use_rank_embedding = use_rank_embedding

        self.register_buffer("pos_embed", get_3d_sincos_pos_embed(in_dim, *grid_shape), persistent=False)

        if use_rank_embedding:
            self.rank_embed = nn.Parameter(torch.zeros(k_max, in_dim))
            nn.init.normal_(self.rank_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(in_dim, num_heads, ffn_mult=ffn_mult, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(in_dim, eps=1e-5)
        self.proj = nn.Linear(in_dim, out_dim)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

        if init_alpha < 1e-4:
            init_alpha = 1e-4
        if init_alpha >= 1.0 - 1e-4:
            init_logit = 9.995
        else:
            init_logit = math.log(init_alpha / (1.0 - init_alpha))
        self.logit_alpha = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_alpha)

    def forward(self, x: torch.Tensor, soft_gates: torch.Tensor) -> torch.Tensor:
        bsz, k, tok, dim = x.shape
        if k != self.k_max:
            raise ValueError(f"expected K={self.k_max}, got {k}")
        if tok != self.num_tokens:
            raise ValueError(f"expected tokens={self.num_tokens}, got {tok}")

        x = x + self.pos_embed.view(1, 1, tok, dim).to(device=x.device, dtype=x.dtype)
        if self.use_rank_embedding:
            x = x + self.rank_embed.view(1, k, 1, dim).to(device=x.device, dtype=x.dtype)

        x = x.reshape(bsz * k, tok, dim)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        x = self.proj(x)
        x = x.reshape(bsz, k, tok, self.out_dim)

        gates = soft_gates.view(bsz, k, 1, 1).to(device=x.device, dtype=x.dtype)
        x = self.alpha.to(device=x.device, dtype=x.dtype) * gates * x
        return x.reshape(bsz, k * tok, self.out_dim)

    def get_num_parameters(self) -> dict:
        stats = {
            "rank_embed": self.rank_embed.numel() if self.use_rank_embedding else 0,
            "blocks": sum(p.numel() for block in self.blocks for p in block.parameters()),
            "final_norm": sum(p.numel() for p in self.final_norm.parameters()),
            "proj": sum(p.numel() for p in self.proj.parameters()),
            "logit_alpha": 1,
        }
        stats["total"] = sum(stats.values())
        return stats


def generate_hard_ref_mask(batch_size: int = 1, k: int = 5, p_drop: float = 0.3, device: str = "cuda") -> torch.Tensor:
    mask = torch.ones(batch_size, k, dtype=torch.bool, device=device)
    if k > 1:
        drop = torch.rand(batch_size, k - 1, device=device) < p_drop
        mask[:, 1:] = ~drop
    return mask


def generate_soft_gates(ref_mask: torch.Tensor, gate_min: float = 0.7, gate_max: float = 1.0) -> torch.Tensor:
    bsz, k = ref_mask.shape
    gates = torch.ones(bsz, k, dtype=torch.float32, device=ref_mask.device)
    if k > 1:
        gates[:, 1:] = torch.rand(bsz, k - 1, device=ref_mask.device) * (gate_max - gate_min) + gate_min
    return gates * ref_mask.float()


def generate_wan_attention_mask(ref_mask: torch.Tensor, tokens_per_ref: int = 200) -> torch.Tensor:
    return ref_mask.unsqueeze(-1).expand(-1, -1, tokens_per_ref).reshape(ref_mask.shape[0], -1)
