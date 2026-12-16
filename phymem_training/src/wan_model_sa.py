"""Training-oriented Wan model extension points for SA adapter integration.

This module keeps the explicit reference-token interface while
adding an optional USP-aware forward path for sequence parallel execution.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F

from wan.modules.model import rope_apply, sinusoidal_embedding_1d


@dataclass
class WanForwardInputs:
    latents: torch.Tensor
    timesteps: torch.Tensor
    text_context: list[torch.Tensor]
    seq_len: int
    reference_tokens: Optional[torch.Tensor] = None
    ref_attention_mask: Optional[torch.Tensor] = None


def _split_with_padding(x: Optional[torch.Tensor], world_size: int, rank: int):
    if x is None:
        return None, 0
    seq = x.shape[1]
    pad = (world_size - (seq % world_size)) % world_size
    if pad:
        if x.dim() == 2:
            x = F.pad(x, (0, pad))
        elif x.dim() == 3:
            x = F.pad(x, (0, 0, 0, pad))
        else:
            raise ValueError(f'Unsupported tensor rank for sequence split: {x.dim()}')
    chunk = x.shape[1] // world_size
    return x[:, rank * chunk:(rank + 1) * chunk], pad


def _pad_freqs(original_tensor: torch.Tensor, target_len: int) -> torch.Tensor:
    seq_len, s1, s2 = original_tensor.shape
    if target_len <= seq_len:
        return original_tensor
    padding = torch.ones(
        target_len - seq_len,
        s1,
        s2,
        dtype=original_tensor.dtype,
        device=original_tensor.device,
    )
    return torch.cat([original_tensor, padding], dim=0)


@amp.autocast(enabled=False)
def rope_apply_split_usp(x: torch.Tensor, grid_sizes: torch.Tensor, freqs: torch.Tensor, main_seq_len: int) -> torch.Tensor:
    from xfuser.core.distributed import get_sequence_parallel_rank, get_sequence_parallel_world_size

    n = x.size(2)
    c = x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    sp_size = get_sequence_parallel_world_size()
    sp_rank = get_sequence_parallel_rank()

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        global_main = f * h * w
        x_main = x[i, :main_seq_len]
        x_ref = x[i, main_seq_len:]

        x_main_complex = torch.view_as_complex(x_main.to(torch.float64).reshape(main_seq_len, n, -1, 2))
        freqs_i = torch.cat(
            [
                freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(global_main, 1, -1)

        freqs_i = _pad_freqs(freqs_i, main_seq_len * sp_size)
        freqs_local = freqs_i[sp_rank * main_seq_len:(sp_rank + 1) * main_seq_len]
        x_main = torch.view_as_real(x_main_complex * freqs_local).flatten(2)
        output.append(torch.cat([x_main, x_ref], dim=0))

    return torch.stack(output).float()


class WanSelfAttentionWithRef(nn.Module):
    def __init__(self, original_self_attn: nn.Module, usp_enabled: bool = False):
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
        self.usp_enabled = usp_enabled

    def _apply_ref_mask(self, ref_tokens: Optional[torch.Tensor], ref_attention_mask: Optional[torch.Tensor]):
        if ref_tokens is None or ref_attention_mask is None:
            return ref_tokens
        mask = ref_attention_mask.unsqueeze(-1).to(device=ref_tokens.device, dtype=ref_tokens.dtype)
        return ref_tokens * mask

    def forward(self, x, seq_lens, grid_sizes, freqs, reference_tokens=None, ref_attention_mask=None):
        b, s_main, n, d = *x.shape[:2], self.num_heads, self.head_dim
        half_dtypes = (torch.float16, torch.bfloat16)

        def half(t):
            return t if t.dtype in half_dtypes else t.to(torch.bfloat16)

        if reference_tokens is not None:
            reference_tokens = self._apply_ref_mask(reference_tokens, ref_attention_mask)
            x_with_ref = torch.cat([x, reference_tokens], dim=1)
        else:
            x_with_ref = x

        q = self.norm_q(self.q(x)).view(b, s_main, n, d)
        k = self.norm_k(self.k(x_with_ref)).view(b, x_with_ref.shape[1], n, d)
        v = self.v(x_with_ref).view(b, x_with_ref.shape[1], n, d)

        if self.usp_enabled:
            from xfuser.core.long_ctx_attention import xFuserLongContextAttention

            q = rope_apply_split_usp(q, grid_sizes, freqs, s_main)
            k = rope_apply_split_usp(k, grid_sizes, freqs, s_main)
            out = xFuserLongContextAttention()(
                None,
                query=half(q),
                key=half(k),
                value=half(v),
                window_size=self.window_size,
            )
        else:
            q = rope_apply(q, grid_sizes, freqs).transpose(1, 2)
            k = rope_apply(k, grid_sizes, freqs).transpose(1, 2)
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
                    torch.full((1,), float('-inf'), device=x.device, dtype=torch.float32),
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


class WanAttentionBlockWithRef(nn.Module):
    def __init__(self, block: nn.Module, usp_enabled: bool = False):
        super().__init__()
        self.block = block
        self.self_attn_with_ref = WanSelfAttentionWithRef(block.self_attn, usp_enabled=usp_enabled)

    def forward(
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
            e = (self.block.modulation + e).chunk(6, dim=1)

        y = self.self_attn_with_ref(
            self.block.norm1(x).float() * (1 + e[1]) + e[0],
            seq_lens,
            grid_sizes,
            freqs,
            reference_tokens=reference_tokens,
            ref_attention_mask=ref_attention_mask,
        )
        with amp.autocast(dtype=torch.float32):
            x = x + y * e[2]

        x = x + self.block.cross_attn(self.block.norm3(x), context, context_lens)
        y = self.block.ffn(self.block.norm2(x).float() * (1 + e[4]) + e[3])
        with amp.autocast(dtype=torch.float32):
            x = x + y * e[5]
        return x


class WanModelWithSAAdapter(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        usp_enabled: bool = False,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ):
        super().__init__()
        self.model = model
        self.usp_enabled = usp_enabled
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.blocks = nn.ModuleList([WanAttentionBlockWithRef(block, usp_enabled=usp_enabled) for block in model.blocks])

        for param in self.model.parameters():
            param.requires_grad = False

    def encode_text(self, text_encoder: nn.Module, prompts, device: str):
        with torch.no_grad():
            if hasattr(text_encoder, 'model'):
                model_device = next(text_encoder.model.parameters()).device
                if str(model_device) != str(device):
                    text_encoder.model = text_encoder.model.to(device)
                return text_encoder(prompts, device=device)
            return text_encoder(prompts, device=device)

    def _patchify_inputs(self, x_list, seq_len: int):
        x_embed = [self.model.patch_embedding(u.unsqueeze(0)) for u in x_list]
        grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long, device=x_embed[0].device) for u in x_embed])
        x_embed = [u.flatten(2).transpose(1, 2) for u in x_embed]
        seq_lens = torch.tensor([u.size(1) for u in x_embed], dtype=torch.long, device=x_embed[0].device)
        if seq_lens.max().item() > seq_len:
            raise ValueError(f'seq_len={seq_len} is smaller than actual max sequence length={seq_lens.max().item()}')
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
            for u in x_embed
        ])
        return x, seq_lens, grid_sizes

    def forward(self, inputs: WanForwardInputs):
        model = self.model
        x_list = [sample for sample in inputs.latents]
        device = model.patch_embedding.weight.device
        if model.freqs.device != device:
            model.freqs = model.freqs.to(device)

        x, seq_lens, grid_sizes = self._patchify_inputs(x_list, inputs.seq_len)

        with amp.autocast(dtype=torch.float32):
            e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, inputs.timesteps).float())
            e0 = model.time_projection(e).unflatten(1, (6, model.dim))

        context_lens = None
        context = model.text_embedding(
            torch.stack([
                torch.cat([u, u.new_zeros(model.text_len - u.size(0), u.size(1))])
                for u in inputs.text_context
            ])
        )

        ref_tokens = inputs.reference_tokens
        ref_mask = inputs.ref_attention_mask
        if self.usp_enabled:
            from xfuser.core.distributed import get_sequence_parallel_rank, get_sequence_parallel_world_size, get_sp_group

            sp_rank = get_sequence_parallel_rank()
            sp_size = get_sequence_parallel_world_size()
            x = torch.chunk(x, sp_size, dim=1)[sp_rank]
            ref_tokens, _ = _split_with_padding(ref_tokens, sp_size, sp_rank)
            ref_mask, _ = _split_with_padding(ref_mask, sp_size, sp_rank)
        else:
            get_sp_group = None

        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=model.freqs,
            context=context,
            context_lens=context_lens,
            reference_tokens=ref_tokens,
            ref_attention_mask=ref_mask,
        )

        def create_custom_forward(module):
            def custom_forward(hidden_states):
                return module(hidden_states, **kwargs)
            return custom_forward

        for block in self.blocks:
            if self.training and self.use_gradient_checkpointing:
                if self.use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            x,
                            use_reentrant=False,
                        )
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x,
                        use_reentrant=False,
                    )
            else:
                x = block(x, **kwargs)

        x = model.head(x, e)
        if self.usp_enabled:
            x = get_sp_group().all_gather(x, dim=1)
        x = model.unpatchify(x, grid_sizes)
        return torch.stack([u.float() for u in x], dim=0)
