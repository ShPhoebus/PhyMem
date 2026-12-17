"""Training-oriented pipeline for SA adapter experiments."""

import math
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .sa_adapter import (
    SelfAttentionMemoryAdapter,
    generate_hard_ref_mask,
    generate_soft_gates,
    generate_wan_attention_mask,
)

TRAINING_ROOT = Path(__file__).resolve().parents[1]
WAN_CODE_DIR = Path(os.environ.get('WAN_CODE_DIR', TRAINING_ROOT / 'third_party' / 'Wan2.1'))
if str(WAN_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(WAN_CODE_DIR))

from .wan_model_sa import WanForwardInputs, WanModelWithSAAdapter  # noqa: E402
from wan.configs import WAN_CONFIGS  # noqa: E402
from wan.text2video import WanT2V  # noqa: E402


class FlowMatchScheduler:
    """Minimal DiT-Mem-compatible training scheduler."""

    def __init__(
        self,
        num_inference_steps=100,
        num_train_timesteps=1000,
        shift=5.0,
        sigma_max=1.0,
        sigma_min=0.0,
        inverse_timesteps=False,
        extra_one_step=True,
        reverse_sigmas=False,
        exponential_shift=False,
        exponential_shift_mu=None,
        shift_terminal=None,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.inverse_timesteps = inverse_timesteps
        self.extra_one_step = extra_one_step
        self.reverse_sigmas = reverse_sigmas
        self.exponential_shift = exponential_shift
        self.exponential_shift_mu = exponential_shift_mu
        self.shift_terminal = shift_terminal
        self.set_timesteps(num_inference_steps)

    def set_timesteps(
        self,
        num_inference_steps=100,
        denoising_strength=1.0,
        training=False,
        shift=None,
        dynamic_shift_len=None,
        exponential_shift_mu=None,
    ):
        if shift is not None:
            self.shift = shift
        sigma_start = self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        if self.extra_one_step:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps + 1)[:-1]
        else:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps)
        if self.inverse_timesteps:
            self.sigmas = torch.flip(self.sigmas, dims=[0])
        if self.exponential_shift:
            if exponential_shift_mu is not None:
                mu = exponential_shift_mu
            elif dynamic_shift_len is not None:
                mu = self.calculate_shift(dynamic_shift_len)
            else:
                mu = self.exponential_shift_mu
            self.sigmas = math.exp(mu) / (math.exp(mu) + (1 / self.sigmas - 1))
        else:
            self.sigmas = self.shift * self.sigmas / (1 + (self.shift - 1) * self.sigmas)
        if self.shift_terminal is not None:
            one_minus_z = 1 - self.sigmas
            scale_factor = one_minus_z[-1] / (1 - self.shift_terminal)
            self.sigmas = 1 - (one_minus_z / scale_factor)
        if self.reverse_sigmas:
            self.sigmas = 1 - self.sigmas
        self.timesteps = self.sigmas * self.num_train_timesteps
        if training:
            x = self.timesteps
            y = torch.exp(-2 * ((x - num_inference_steps / 2) / num_inference_steps) ** 2)
            y_shifted = y - y.min()
            self.linear_timesteps_weights = y_shifted * (num_inference_steps / y_shifted.sum())
            self.training = True
        else:
            self.training = False

    def add_noise(self, original_samples, noise, timestep):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id].to(device=original_samples.device, dtype=original_samples.dtype)
        return (1 - sigma) * original_samples + sigma * noise

    def training_target(self, sample, noise, timestep):
        return noise - sample

    def training_weight(self, timestep):
        timestep_id = torch.argmin((self.timesteps - timestep.to(self.timesteps.device)).abs())
        return self.linear_timesteps_weights[timestep_id]

    def calculate_shift(
        self,
        image_seq_len,
        base_seq_len: int = 256,
        max_seq_len: int = 8192,
        base_shift: float = 0.5,
        max_shift: float = 0.9,
    ):
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        return image_seq_len * m + b


class SATrainingModule(nn.Module):
    def __init__(self, pipeline, adapter, wan_model, device: str = 'cuda'):
        super().__init__()
        self.pipeline = pipeline
        self.adapter = adapter
        self.wan_model = wan_model
        self.device = torch.device(device)
        self.scheduler = FlowMatchScheduler(
            num_inference_steps=1000,
            num_train_timesteps=1000,
            shift=5.0,
            sigma_min=0.0,
            extra_one_step=True,
        )
        self.scheduler.set_timesteps(1000, training=True)
        self.offload_text_encoder = getattr(pipeline, "_offload_text_encoder", True)
        self.offload_vae = getattr(pipeline, "_offload_vae", True)
        self._offload_unused_modules()

    @classmethod
    def from_args(cls, args, local_rank: int = 0, global_rank: int = 0):
        cfg = WAN_CONFIGS['t2v-1.3B']
        default_wan_dir = os.environ.get('WAN_CHECKPOINT_DIR', '')
        wan_dir = args.wan_dir or default_wan_dir
        if not wan_dir:
            raise ValueError(
                'Wan checkpoint directory is required. Pass --wan_dir or set WAN_CHECKPOINT_DIR.'
            )
        pipeline = WanT2V(
            config=cfg,
            checkpoint_dir=wan_dir,
            device_id=local_rank,
            rank=global_rank,
            t5_fsdp=False,
            dit_fsdp=False,
            use_usp=args.use_usp,
            t5_cpu=True,
        )
        pipeline._offload_text_encoder = args.offload_text_encoder
        pipeline._offload_vae = args.offload_vae
        init_alpha = getattr(args, 'init_alpha', 0.2)
        adapter = SelfAttentionMemoryAdapter(init_alpha=init_alpha).to(args.device)
        wan_model = WanModelWithSAAdapter(
            pipeline.model,
            usp_enabled=args.use_usp,
            use_gradient_checkpointing=args.gradient_checkpointing,
            use_gradient_checkpointing_offload=args.gradient_checkpointing_offload,
        ).to(args.device)
        return cls(pipeline=pipeline, adapter=adapter, wan_model=wan_model, device=args.device)

    def _usp_sync_enabled(self) -> bool:
        return self.wan_model.usp_enabled and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    def _broadcast_from_rank0(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._usp_sync_enabled():
            dist.broadcast(tensor, src=0)
        return tensor

    def _is_rank0(self) -> bool:
        return not self._usp_sync_enabled() or dist.get_rank() == 0

    def _move_module(self, module, device: str):
        if module is None:
            return
        if hasattr(module, 'model') and isinstance(module.model, nn.Module):
            module.model = module.model.to(device)
        elif isinstance(module, nn.Module):
            module.to(device)

    def _offload_unused_modules(self):
        if self.offload_text_encoder and hasattr(self.pipeline, 'text_encoder'):
            self._move_module(self.pipeline.text_encoder, 'cpu')
        if self.offload_vae and hasattr(self.pipeline, 'vae'):
            self._move_module(self.pipeline.vae, 'cpu')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def trainable_parameters(self):
        return self.adapter.parameters()

    def encode_text(self, prompts):
        self._move_module(self.pipeline.text_encoder, str(self.device))
        text_context = self.wan_model.encode_text(self.pipeline.text_encoder, prompts, str(self.device))
        if self.offload_text_encoder:
            self._move_module(self.pipeline.text_encoder, 'cpu')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return [t.float() if isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16 else t for t in text_context]

    def build_reference_tokens(self, retrieval_tokens: torch.Tensor, retrieval_exists_mask: torch.Tensor):
        retrieval_tokens = retrieval_tokens.to(self.device)
        retrieval_exists_mask = retrieval_exists_mask.to(self.device, dtype=torch.bool)
        batch_size = retrieval_tokens.shape[0]

        if self._is_rank0():
            random_ref_mask = generate_hard_ref_mask(batch_size=batch_size, device=str(self.device))
            ref_mask = random_ref_mask & retrieval_exists_mask
            soft_gates = generate_soft_gates(ref_mask)
        else:
            ref_mask = torch.ones(batch_size, retrieval_tokens.shape[1], dtype=torch.bool, device=self.device)
            soft_gates = torch.ones(batch_size, retrieval_tokens.shape[1], dtype=torch.float32, device=self.device)

        ref_mask = self._broadcast_from_rank0(ref_mask)
        soft_gates = self._broadcast_from_rank0(soft_gates)
        memory_tokens = self.adapter(retrieval_tokens, soft_gates)
        attention_mask = generate_wan_attention_mask(ref_mask)
        return memory_tokens, attention_mask

    def training_loss(self, pred: torch.Tensor, x0: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor):
        target = self.scheduler.training_target(x0, noise, timestep).to(pred.device, dtype=pred.dtype)
        loss = F.mse_loss(pred.float(), target.float())
        weight = self.scheduler.training_weight(timestep).to(device=pred.device, dtype=pred.dtype)
        return loss * weight

    def training_step(self, batch):
        latent = batch['latent'].to(self.device)
        prompts = batch['prompt']
        retrieval_tokens = batch['retrieval_tokens']
        retrieval_exists_mask = batch['retrieval_exists_mask']

        memory_tokens, attention_mask = self.build_reference_tokens(retrieval_tokens, retrieval_exists_mask)
        text_context = self.encode_text(prompts)

        if self._is_rank0():
            noise = torch.randn_like(latent)
            timestep_id = torch.randint(0, self.scheduler.num_train_timesteps, (1,), device=self.device, dtype=torch.long)
        else:
            noise = torch.empty_like(latent)
            timestep_id = torch.empty((1,), device=self.device, dtype=torch.long)

        noise = self._broadcast_from_rank0(noise)
        timestep_id = self._broadcast_from_rank0(timestep_id)

        timestep = self.scheduler.timesteps[timestep_id.cpu()].to(device=self.device, dtype=latent.dtype)
        xt = self.scheduler.add_noise(latent, noise, timestep).to(device=self.device, dtype=latent.dtype)
        timesteps = timestep.expand(latent.shape[0])

        inputs = WanForwardInputs(
            latents=xt,
            timesteps=timesteps,
            text_context=text_context,
            seq_len=latent.shape[2] * latent.shape[3] * latent.shape[4],
            reference_tokens=memory_tokens,
            ref_attention_mask=attention_mask,
        )
        pred = self.wan_model(inputs)
        loss = self.training_loss(pred, latent, noise, timestep)
        if not loss.requires_grad:
            raise RuntimeError('Loss is detached from the graph in the new training-oriented pipeline.')
        return loss, {
            'batch_size': latent.shape[0],
            'frames': latent.shape[2],
            'seq_len': inputs.seq_len,
            'usp': self.wan_model.usp_enabled,
            'timestep': float(timestep.item()),
        }
