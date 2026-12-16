#!/usr/bin/env python3
"""Training entrypoint for the SA adapter project."""

import argparse
import datetime
import json
import os
import time
from pathlib import Path


import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.dataset import LatentRetrievalDataset, build_default_paths
from src.pipeline_sa_adapter import SATrainingModule


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_split', type=str, default='')
    parser.add_argument('--valid_split', type=str, default='')
    parser.add_argument('--top5_path', type=str, default='')
    parser.add_argument('--vae_latents_dir', type=str, default='')
    parser.add_argument('--retrieval_tokens_dir', type=str, default='')
    parser.add_argument('--wan_dir', type=str, default='')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--max_frames', type=int, default=0)
    parser.add_argument('--gradient_checkpointing', action='store_true', default=False)
    parser.add_argument('--gradient_checkpointing_offload', action='store_true', default=False)
    parser.add_argument('--offload_text_encoder', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--offload_vae', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--use_usp', action='store_true', default=False)
    parser.add_argument('--ulysses_size', type=int, default=1)
    parser.add_argument('--ring_size', type=int, default=1)
    parser.add_argument('--max_train_steps', type=int, default=0)
    parser.add_argument('--save_every', type=int, default=0)
    parser.add_argument('--output_dir', type=str, default='')
    parser.add_argument('--resume_from', type=str, default='')
    parser.add_argument('--init_alpha', type=float, default=0.2, help='Initial global alpha (0 < alpha < 1). Use value close to 1 for near-full strength, e.g. 0.99995.')
    parser.add_argument('--device', type=str, default='cuda')
    return parser.parse_args()


def is_dist():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_dist() else 0


def get_world_size():
    return dist.get_world_size() if is_dist() else 1


def is_main():
    return get_rank() == 0


def apply_xfuser_runtime_patch():
    try:
        from xfuser.core.long_ctx_attention.ring.ring_flash_attn import xFuserRingFlashAttnFunc
        from yunchang.ring.ring_flash_attn import RingFlashAttnFunc
    except Exception:
        return False

    if getattr(xFuserRingFlashAttnFunc, '_ditmem_runtime_patch', False):
        return True

    def backward(ctx, dout, *args):
        base = RingFlashAttnFunc.backward(ctx, dout, *args)
        return (*base, None, None, None)

    xFuserRingFlashAttnFunc.backward = staticmethod(backward)
    xFuserRingFlashAttnFunc._ditmem_runtime_patch = True
    return True


def setup_distributed(args):
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)

    if world_size > 1:
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            timeout=datetime.timedelta(minutes=90),
        )
        if args.use_usp:
            from xfuser.core.distributed import init_distributed_environment, initialize_model_parallel

            apply_xfuser_runtime_patch()
            init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
            initialize_model_parallel(
                sequence_parallel_degree=dist.get_world_size(),
                ring_degree=args.ring_size,
                ulysses_degree=args.ulysses_size,
            )
    return local_rank, world_size


def cleanup_distributed():
    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


def unwrap_adapter(module: SATrainingModule):
    adapter = module.adapter
    return adapter.module if isinstance(adapter, DDP) else adapter


def get_output_dir(args) -> Path:
    default_dir = Path(__file__).resolve().parent / 'outputs' / 'checkpoints'
    return Path(args.output_dir) if args.output_dir else default_dir


def save_checkpoint(args, module: SATrainingModule, optimizer, epoch: int, step: int, step_in_epoch: int):
    if not is_main():
        return None
    output_dir = get_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f'step_{step:07d}.pt'
    payload = {
        'epoch': epoch,
        'step': step,
        'step_in_epoch': step_in_epoch,
        'adapter': unwrap_adapter(module).state_dict(),
        'optimizer': optimizer.state_dict(),
        'args': vars(args),
    }
    torch.save(payload, ckpt_path)
    latest_path = output_dir / 'latest.pt'
    torch.save(payload, latest_path)
    return ckpt_path


def load_checkpoint_if_needed(args, module: SATrainingModule, optimizer) -> tuple[int, int, int]:
    if not args.resume_from:
        return 0, 0, 0
    ckpt = torch.load(args.resume_from, map_location='cpu')
    unwrap_adapter(module).load_state_dict(ckpt['adapter'])
    optimizer.load_state_dict(ckpt['optimizer'])
    start_epoch = int(ckpt.get('epoch', 0))
    start_step = int(ckpt.get('step', 0))
    start_step_in_epoch = int(ckpt.get('step_in_epoch', 0))
    if is_main():
        print(f"resumed_from={args.resume_from} epoch={start_epoch} step={start_step} step_in_epoch={start_step_in_epoch}", flush=True)
    return start_epoch, start_step, start_step_in_epoch


def main():
    args = parse_args()
    local_rank, world_size = setup_distributed(args)
    args.device = f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu'

    defaults = build_default_paths()
    train_dataset = LatentRetrievalDataset(
        split_path=Path(args.train_split or defaults['train_split']),
        top5_path=Path(args.top5_path or defaults['top5_path']),
        vae_latents_dir=Path(args.vae_latents_dir or defaults['vae_latents_dir']),
        retrieval_tokens_dir=Path(args.retrieval_tokens_dir or defaults['retrieval_tokens_dir']),
        max_frames=args.max_frames,
    )
    if is_main() and getattr(train_dataset, 'filtered_sample_count', 0):
        print(
            f"filtered_missing_target_latents={train_dataset.filtered_sample_count} \
remaining_train_samples={len(train_dataset)} original_train_samples={getattr(train_dataset, 'original_sample_count', len(train_dataset))}",
            flush=True,
        )

    sampler = None
    shuffle = True
    if world_size > 1 and not args.use_usp:
        sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=get_rank(), shuffle=True)
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=train_dataset.collate_fn,
    )

    module = SATrainingModule.from_args(args, local_rank=local_rank, global_rank=get_rank())
    if world_size > 1:
        module.adapter = DDP(module.adapter, device_ids=[local_rank], output_device=local_rank)

    optimizer = torch.optim.AdamW(module.trainable_parameters(), lr=args.lr)
    start_epoch, step, start_step_in_epoch = load_checkpoint_if_needed(args, module, optimizer)

    # Per-step loss log (JSONL, append-friendly)
    loss_log_fh = None
    if is_main() and args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        loss_log_path = Path(args.output_dir) / 'loss_log.jsonl'
        loss_log_fh = open(loss_log_path, 'a')
        loss_log_fh.write(f'// resumed at step={step}\n' if step > 0 else f'// started at {datetime.datetime.now().isoformat()}\n')
        loss_log_fh.flush()

    try:
        for epoch in range(start_epoch, args.epochs):
            if hasattr(train_dataset, 'set_epoch'):
                train_dataset.set_epoch(epoch)
            if sampler is not None:
                sampler.set_epoch(epoch)
            skip_batches = start_step_in_epoch if epoch == start_epoch else 0
            if skip_batches and is_main():
                print(f'skipping_batches_for_resume epoch={epoch} count={skip_batches}', flush=True)
            for batch_idx, batch in enumerate(train_loader, start=1):
                if batch_idx <= skip_batches:
                    continue
                step_start = time.perf_counter()
                loss, metrics = module.training_step(batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step += 1
                step_time = time.perf_counter() - step_start
                if is_main():
                    loss_val = loss.item()
                    print(f'epoch={epoch} step={step} step_in_epoch={batch_idx} loss={loss_val:.6f} step_time={step_time:.2f}s metrics={metrics}', flush=True)
                    if loss_log_fh is not None:
                        loss_log_fh.write(json.dumps({
                            'epoch': epoch, 'step': step,
                            'step_in_epoch': batch_idx, 'loss': loss_val,
                            'step_time': step_time,
                            'timestamp': datetime.datetime.now().isoformat(),
                            **metrics,
                        }) + '\n')
                        loss_log_fh.flush()
                if args.save_every and step % args.save_every == 0:
                    ckpt_path = save_checkpoint(args, module, optimizer, epoch, step, batch_idx)
                    if is_main() and ckpt_path is not None:
                        print(f'saved_checkpoint={ckpt_path}', flush=True)
                if args.max_train_steps and step >= args.max_train_steps:
                    if args.save_every == 0:
                        ckpt_path = save_checkpoint(args, module, optimizer, epoch, step, batch_idx)
                        if is_main() and ckpt_path is not None:
                            print(f'saved_checkpoint={ckpt_path}', flush=True)
                    return
            start_step_in_epoch = 0
    finally:
        if loss_log_fh is not None:
            loss_log_fh.close()
        cleanup_distributed()


if __name__ == '__main__':
    main()
