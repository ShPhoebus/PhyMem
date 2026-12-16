#!/usr/bin/env python3
"""Wan block patches for SA adapter inference."""

from __future__ import annotations

import math
import types

import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F


def rope_apply_split(x, grid_sizes, freqs):
    """Apply RoPE only to main video tokens, keep reference tokens unrotated."""
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        main_len = f * h * w
        total_len = x.size(1)

        x_main = x[i, :main_len]
        x_ref = x[i, main_len:total_len]

        x_main_complex = torch.view_as_complex(x_main.to(torch.float64).reshape(main_len, n, -1, 2))
        freqs_i = torch.cat(
            [
                freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(main_len, 1, -1)
        x_main_rotated = torch.view_as_real(x_main_complex * freqs_i).flatten(2)

        output.append(torch.cat([x_main_rotated, x_ref.flatten(2)], dim=0))

    return torch.stack(output).float()


class WanSelfAttentionWithSARef(nn.Module):
    def __init__(self, original_self_attn: nn.Module):
        super().__init__()
        self.dim = original_self_attn.dim
        self.num_heads = original_self_attn.num_heads
        self.head_dim = original_self_attn.head_dim
        self.window_size = original_self_attn.window_size
        self.qk_norm = original_self_attn.qk_norm
        self.eps = original_self_attn.eps
        self.q = original_self_attn.q
        self.k = original_self_attn.k
        self.v = original_self_attn.v
        self.o = original_self_attn.o
        self.norm_q = original_self_attn.norm_q
        self.norm_k = original_self_attn.norm_k

    def _apply_ref_mask(self, ref_tokens, ref_attention_mask):
        if ref_tokens is None or ref_attention_mask is None:
            return ref_tokens
        mask = ref_attention_mask.unsqueeze(-1).to(device=ref_tokens.device, dtype=ref_tokens.dtype)
        return ref_tokens * mask

    def forward(self, x, seq_lens, grid_sizes, freqs, reference_tokens=None, ref_attention_mask=None):
        b, s_main, n, d = *x.shape[:2], self.num_heads, self.head_dim

        if reference_tokens is not None:
            reference_tokens = self._apply_ref_mask(reference_tokens, ref_attention_mask)
            x_with_ref = torch.cat([x, reference_tokens], dim=1)
        else:
            x_with_ref = x

        q = self.norm_q(self.q(x)).view(b, s_main, n, d)
        k = self.norm_k(self.k(x_with_ref)).view(b, x_with_ref.shape[1], n, d)
        v = self.v(x_with_ref).view(b, x_with_ref.shape[1], n, d)

        q = rope_apply_split(q, grid_sizes, freqs).transpose(1, 2)
        k = rope_apply_split(k, grid_sizes, freqs).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if ref_attention_mask is not None and reference_tokens is not None:
            full_mask = torch.cat(
                [
                    torch.ones(b, s_main, dtype=torch.bool, device=x.device),
                    ref_attention_mask.to(torch.bool),
                ],
                dim=1,
            )
            attn_mask = torch.where(
                full_mask[:, None, None, :],
                torch.zeros(1, device=x.device, dtype=torch.float32),
                torch.full((1,), float("-inf"), device=x.device, dtype=torch.float32),
            )

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=False,
            scale=1.0 / math.sqrt(d),
        ).transpose(1, 2)

        out = out.flatten(2)
        if out.dtype != self.o.weight.dtype:
            out = out.to(self.o.weight.dtype)
        return self.o(out)


def patch_wan_attention_block_with_sa_reference(block):
    block.self_attn_with_sa_ref = WanSelfAttentionWithSARef(block.self_attn)

    def forward_with_sa_reference(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        reference_tokens=None,
        ref_attention_mask=None,
    ):
        assert e.dtype == torch.float32
        with amp.autocast(dtype=torch.float32):
            e = (self.modulation + e).chunk(6, dim=1)

        ref_tokens = getattr(self, "_reference_tokens", None)
        ref_mask = getattr(self, "_ref_attention_mask", None)
        y = self.self_attn_with_sa_ref(
            self.norm1(x).float() * (1 + e[1]) + e[0],
            seq_lens,
            grid_sizes,
            freqs,
            reference_tokens=ref_tokens,
            ref_attention_mask=ref_mask,
        )
        with amp.autocast(dtype=torch.float32):
            x = x + y * e[2]

        x = x + self.cross_attn(self.norm3(x), context, context_lens)
        y = self.ffn(self.norm2(x).float() * (1 + e[4]) + e[3])
        with amp.autocast(dtype=torch.float32):
            x = x + y * e[5]
        return x

    block.forward = types.MethodType(forward_with_sa_reference, block)
    return block


def patch_wan_model_for_sa_reference(model):
    if hasattr(model, "blocks"):
        target_model = model
    elif hasattr(model, "model") and hasattr(model.model, "blocks"):
        target_model = model.model
    else:
        raise RuntimeError(f"Could not find Wan blocks in model type: {type(model)}")

    for block in target_model.blocks:
        patch_wan_attention_block_with_sa_reference(block)

    def propagate_reference_state(self):
        ref_tokens = getattr(self, "_reference_tokens", None)
        ref_mask = getattr(self, "_ref_attention_mask", None)
        for block in self.blocks:
            block._reference_tokens = ref_tokens
            block._ref_attention_mask = ref_mask

    target_model.propagate_reference_state = types.MethodType(propagate_reference_state, target_model)
    original_forward = target_model.forward

    def forward_with_propagation(self, *args, **kwargs):
        self.propagate_reference_state()
        return original_forward(*args, **kwargs)

    target_model.forward = types.MethodType(forward_with_propagation, target_model)
    return model
