#!/usr/bin/env python3
"""Batch VideoPhy2 video generation using the PhyMem supplementary pipeline.

Supports multi-GPU parallel generation. Uses the exact same generation functions
from the supplementary PhyMem inference package to ensure consistency with the
paper code release.

Usage:
    # Single GPU, all 30 prompts (with_ref + baseline)
    python batch_generate_videophy2.py --mode both

    # Multi-GPU parallel generation
    python batch_generate_videophy2.py --gpus 0,1 --mode with_ref

    # Full parameterized example
    python batch_generate_videophy2.py \
        --gpus 0,1 \
        --mode both \
        --wan_checkpoint /path/to/Wan2.1-T2V-1.3B \
        --adapter /path/to/adapter/latest.pt \
        --vjepa_checkpoint /path/to/vitg-384.pt \
        --video_dir /path/to/reference_videos \
        --output_dir outputs/my_experiment \
        --frames 49 --fps 15
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
VIDEOPHY2_DIR = SCRIPT_DIR.parent
SUPP_ROOT = VIDEOPHY2_DIR.parent
PHYMEM_INFERENCE_DIR = SUPP_ROOT / "phymem_inference"

# Lazy-loaded module references (populated by _load_ditmem_modules)
_ditmem_gen = None
generate_video = None
load_retriever_and_encoder = None
load_sa_adapter = None
load_wan_model = None
retrieve_encode_and_adapt = None
save_video = None
patch_wan_model_for_sa_reference = None
patch_want2v_for_sa_reference = None
set_reference_state = None


def _load_ditmem_modules():
    """Load PhyMem inference modules. Deferred to avoid CUDA init at import time."""
    global _ditmem_gen, generate_video, load_retriever_and_encoder, load_sa_adapter
    global load_wan_model, retrieve_encode_and_adapt, save_video
    global patch_wan_model_for_sa_reference, patch_want2v_for_sa_reference, set_reference_state

    if _ditmem_gen is not None:
        return

    import importlib.util

    wan_code_dir = Path(os.environ.get("WAN_CODE_DIR", PHYMEM_INFERENCE_DIR / "third_party" / "Wan2.1"))
    vjepa_code_dir = Path(os.environ.get("VJEPA_CODE_DIR", PHYMEM_INFERENCE_DIR / "third_party" / "vjepa2"))

    for p in [str(PHYMEM_INFERENCE_DIR), str(wan_code_dir), str(vjepa_code_dir)]:
        if p not in sys.path:
            sys.path.insert(0, p)

    _spec = importlib.util.spec_from_file_location("ditmem_generate", str(PHYMEM_INFERENCE_DIR / "generate.py"))
    _ditmem_gen = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_ditmem_gen)

    generate_video = _ditmem_gen.generate_video
    load_retriever_and_encoder = _ditmem_gen.load_retriever_and_encoder
    load_sa_adapter = _ditmem_gen.load_sa_adapter
    load_wan_model = _ditmem_gen.load_wan_model
    retrieve_encode_and_adapt = _ditmem_gen.retrieve_encode_and_adapt
    save_video = _ditmem_gen.save_video
    set_reference_state = _ditmem_gen.set_reference_state

    from modules import patch_wan_model_for_sa_reference as _p1, patch_want2v_for_sa_reference as _p2
    patch_wan_model_for_sa_reference = _p1
    patch_want2v_for_sa_reference = _p2


def _override_config(args):
    """Override hardcoded config values with CLI arguments."""
    import configs.config as _cfg
    if hasattr(args, 'video_dir') and args.video_dir:
        _cfg.VIDEO_DIR = Path(args.video_dir)
        _ditmem_gen.VIDEO_DIR = Path(args.video_dir)
    if hasattr(args, 'captions_csv') and args.captions_csv:
        _cfg.CAPTIONS_CSV = Path(args.captions_csv)
        _ditmem_gen.CAPTIONS_CSV = Path(args.captions_csv)
    if hasattr(args, 'vjepa_checkpoint') and args.vjepa_checkpoint:
        _cfg.VJEPA_CHECKPOINT = Path(args.vjepa_checkpoint)
        _ditmem_gen.VJEPA_CHECKPOINT = Path(args.vjepa_checkpoint)
    if hasattr(args, 'wan_checkpoint') and args.wan_checkpoint:
        _cfg.WAN_CHECKPOINT_DIR = Path(args.wan_checkpoint)
        _ditmem_gen.WAN_CHECKPOINT_DIR = Path(args.wan_checkpoint)


def parse_prompts(prompts_file: str) -> list[dict]:
    with open(prompts_file, "r", encoding="utf-8") as f:
        return json.load(f)


def run_generation(gpu_id: int, prompts: list[dict], args: argparse.Namespace, log_queue: multiprocessing.Queue):
    """Run generation on a single GPU for a subset of prompts."""
    # Re-load modules in spawned subprocess (spawn doesn't inherit parent state)
    _load_ditmem_modules()

    device = f"cuda:{gpu_id}"
    output_dir = Path(args.output_dir)
    with_ref_dir = output_dir / "with_ref"
    baseline_dir = output_dir / "baseline"
    logs_dir = output_dir / "logs"

    with_ref_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_entries = []
    start_time = time.time()

    def log_entry(entry):
        entry["gpu_id"] = gpu_id
        entry["timestamp"] = datetime.now().isoformat()
        log_entries.append(entry)
        print(f"  [GPU{gpu_id}] {entry.get('action', '')} | {entry.get('prompt_id', '')} | {entry.get('info', '')}")

    # Override config paths with CLI args
    _override_config(args)

    # Load models
    print(f"[GPU{gpu_id}] Loading models...")

    retriever = None
    encoder = None
    adapter = None
    need_live_ref = False
    if args.mode in ("both", "with_ref"):
        for p in prompts:
            prompt_id = p["id"]
            precomputed_dir = None
            if args.precomputed_ref_root:
                candidate = Path(args.precomputed_ref_root) / prompt_id
                if (candidate / "reference_state.pt").exists():
                    precomputed_dir = candidate
            if precomputed_dir is None:
                need_live_ref = True
                break

    if args.mode in ("both", "with_ref"):
        if need_live_ref:
            print(f"[GPU{gpu_id}] Loading retriever, encoder, adapter...")
            retriever, encoder = load_retriever_and_encoder(device, args.retrieval_method)
            if args.cache_dir:
                encoder.cache_dir = Path(args.cache_dir)
                print(f"[GPU{gpu_id}] V-JEPA cache enabled: {args.cache_dir}")
            adapter = load_sa_adapter(args.adapter, device)
        else:
            print(f"[GPU{gpu_id}] All assigned prompts have precomputed refs; loading adapter only...")
            adapter = load_sa_adapter(args.adapter, device)

    print(f"[GPU{gpu_id}] Loading Wan2.1 model...")
    model = load_wan_model(args.wan_checkpoint, device_id=gpu_id)
    if args.native_no_ref:
        print(f"[GPU{gpu_id}] native_no_ref=True -> using raw Wan2.1 generation path")
    else:
        model = patch_wan_model_for_sa_reference(model)
        model = patch_want2v_for_sa_reference(model, None, None)
    print(f"[GPU{gpu_id}] All models loaded. Processing {len(prompts)} prompts...")
    log_entry({"action": "models_loaded", "info": f"prompts={len(prompts)}, mode={args.mode}, native_no_ref={args.native_no_ref}, need_live_ref={need_live_ref}"})

    for i, p in enumerate(prompts):
        prompt_id = p['id']
        prompt_text = p['upsampled_caption']

        print(f"\n[GPU{gpu_id}] [{prompt_id}] {p['caption'][:80]}...")

        # --- with_ref ---
        if args.mode in ("both", "with_ref"):
            video_path = with_ref_dir / f"{prompt_id}.mp4"
            if args.skip_existing and video_path.exists():
                log_entry({"action": "skip", "prompt_id": prompt_id, "info": "with_ref already exists"})
            else:
                t0 = time.time()
                try:
                    precomputed_dir = None
                    if args.precomputed_ref_root:
                        candidate = Path(args.precomputed_ref_root) / prompt_id
                        if (candidate / "reference_state.pt").exists():
                            precomputed_dir = candidate

                    if precomputed_dir is not None:
                        reference_tokens, ref_attention_mask, valid_results = _ditmem_gen.load_precomputed_reference_state(
                            precomputed_ref_dir=str(precomputed_dir),
                            top_k=args.top_k,
                            device=device,
                        )
                    else:
                        reference_tokens, ref_attention_mask, valid_results = retrieve_encode_and_adapt(
                            retriever=retriever,
                            encoder=encoder,
                            adapter=adapter,
                            prompt=prompt_text,
                            top_k=args.top_k,
                            device=device,
                            save_dir=str(with_ref_dir),
                            save_prefix=prompt_id,
                        )

                    if reference_tokens is not None and ref_attention_mask is not None:
                        set_reference_state(model, reference_tokens, ref_attention_mask)

                        video = generate_video(
                            model=model,
                            prompt=prompt_text,
                            size=(args.width, args.height),
                            frame_num=args.frames,
                            sampling_steps=args.steps,
                            guide_scale=args.guide_scale,
                            seed=args.seed,
                        )
                        save_video(video, str(video_path), fps=args.fps)
                        elapsed = time.time() - t0
                        log_entry({
                            "action": "generated",
                            "prompt_id": prompt_id,
                            "mode": "with_ref",
                            "info": f"refs={len(valid_results)}, time={elapsed:.1f}s",
                        })
                    else:
                        log_entry({"action": "skip", "prompt_id": prompt_id, "mode": "with_ref", "info": "no valid references"})
                except Exception as e:
                    log_entry({"action": "error", "prompt_id": prompt_id, "mode": "with_ref", "info": str(e)})
                    import traceback
                    traceback.print_exc()

        # --- baseline ---
        if args.mode in ("both", "baseline"):
            video_path = baseline_dir / f"{prompt_id}.mp4"
            if args.skip_existing and video_path.exists():
                log_entry({"action": "skip", "prompt_id": prompt_id, "info": "baseline already exists"})
            else:
                t0 = time.time()
                try:
                    if not args.native_no_ref:
                        set_reference_state(model, None, None)
                    video = generate_video(
                        model=model,
                        prompt=prompt_text,
                        size=(args.width, args.height),
                        frame_num=args.frames,
                        sampling_steps=args.steps,
                        guide_scale=args.guide_scale,
                        seed=args.seed,
                    )
                    save_video(video, str(video_path), fps=args.fps)
                    elapsed = time.time() - t0
                    log_entry({
                        "action": "generated",
                        "prompt_id": prompt_id,
                        "mode": "baseline",
                        "info": f"time={elapsed:.1f}s",
                    })
                except Exception as e:
                    log_entry({"action": "error", "prompt_id": prompt_id, "mode": "baseline", "info": str(e)})
                    import traceback
                    traceback.print_exc()

    total_time = time.time() - start_time
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / f"videophy2_gen_gpu{gpu_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump({
            "gpu_id": gpu_id,
            "num_prompts": len(prompts),
            "total_time_seconds": round(total_time, 1),
            "config": {
                "top_k": args.top_k,
                "adapter": args.adapter,
                "wan_checkpoint": args.wan_checkpoint,
                "width": args.width,
                "height": args.height,
                "frames": args.frames,
                "steps": args.steps,
                "seed": args.seed,
                "fps": args.fps,
                "mode": args.mode,
            },
            "entries": log_entries,
        }, f, indent=2, ensure_ascii=False)

    print(f"[GPU{gpu_id}] Done. {len(prompts)} prompts in {total_time:.1f}s. Log: {log_file}")
    log_queue.put(log_entries)


def main():
    parser = argparse.ArgumentParser(
        description="Batch VideoPhy2 generation with SA adapter",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # I/O paths
    parser.add_argument("--prompts_file", type=str, default=str(VIDEOPHY2_DIR / "data" / "selected_prompts.json"))
    parser.add_argument("--output_dir", type=str, default=str(VIDEOPHY2_DIR / "outputs"))

    # Model checkpoints
    parser.add_argument("--wan_checkpoint", type=str,
                        default=os.environ.get("WAN_CHECKPOINT_DIR", ""),
                        help="Wan2.1 T2V checkpoint directory")
    parser.add_argument("--adapter", type=str,
                        default=str(SUPP_ROOT / "phymem_training" / "outputs" / "checkpoints" / "latest.pt"),
                        help="SA adapter checkpoint path")
    parser.add_argument("--vjepa_checkpoint", type=str,
                        default=os.environ.get("VJEPA_CHECKPOINT", str(PHYMEM_INFERENCE_DIR / "third_party" / "vjepa2" / "vitg-384.pt")),
                        help="V-JEPA2 checkpoint path (passed to encoder)")
    parser.add_argument("--video_dir", type=str,
                        default=str(VIDEOPHY2_DIR / "data" / "OpenVidHD"),
                        help="Reference video directory for retrieval")
    parser.add_argument("--captions_csv", type=str,
                        default=str(VIDEOPHY2_DIR / "data" / "openvidhd_captions.csv"),
                        help="Captions CSV for reference videos")
    parser.add_argument("--cache_dir", type=str,
                        default=None,
                        help="V-JEPA2 pre-encoded token cache directory (avoids re-encoding reference videos)")
    parser.add_argument("--precomputed_ref_root", type=str, default=None,
                        help="Optional root dir containing prompt-level reference_state.pt bundles keyed by prompt id.")

    # GPU and parallelism
    parser.add_argument("--gpus", type=str, default="0",
                        help="Comma-separated GPU IDs for parallel generation (e.g. '0,1')")
    parser.add_argument("--start_idx", type=int, default=0, help="Start prompt index (inclusive)")
    parser.add_argument("--end_idx", type=int, default=None, help="End prompt index (exclusive, default=all)")

    # Retrieval
    parser.add_argument("--top_k", type=int, default=3, help="Number of reference videos to retrieve")
    parser.add_argument("--retrieval_method", type=str, default="faiss", choices=["tfidf", "faiss"])

    # Generation parameters
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=33, help="Number of frames (must be 4n+1)")
    parser.add_argument("--steps", type=int, default=40, help="Diffusion sampling steps")
    parser.add_argument("--guide_scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=15, help="Output video FPS")

    # Mode
    parser.add_argument("--mode", type=str, default="both", choices=["both", "with_ref", "baseline"])
    parser.add_argument("--native_no_ref", action="store_true",
                        help="Use raw Wan2.1 no-ref baseline path. Only valid with --mode baseline.")
    parser.add_argument("--skip_existing", action="store_true", default=True, help="Skip already generated videos")
    parser.add_argument("--no_skip_existing", action="store_true", help="Do not skip existing videos")

    args = parser.parse_args()
    if args.no_skip_existing:
        args.skip_existing = False
    if args.native_no_ref and args.mode != "baseline":
        parser.error("--native_no_ref currently requires --mode baseline")

    # Parse GPU list
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",")]
    num_gpus = len(gpu_ids)

    # Parse prompts
    all_prompts = parse_prompts(args.prompts_file)
    if args.end_idx is None:
        args.end_idx = len(all_prompts)
    prompts = all_prompts[args.start_idx:args.end_idx]

    print(f"Total prompts: {len(prompts)} (index {args.start_idx}-{args.end_idx-1})")
    print(f"Mode: {args.mode}, K={args.top_k}")
    print(f"GPUs: {gpu_ids} ({num_gpus} GPU{'s' if num_gpus > 1 else ''})")
    print(f"Output: {args.output_dir}")
    print(f"Wan checkpoint: {args.wan_checkpoint}")
    print(f"Adapter: {args.adapter}")
    print(f"Frames: {args.frames}, Steps: {args.steps}, Size: {args.width}x{args.height}, FPS: {args.fps}")

    if len(prompts) == 0:
        print("No prompts to process. Exiting.")
        return

    # Load modules (deferred to avoid CUDA init during --help)
    _load_ditmem_modules()

    if num_gpus == 1:
        # Single GPU: run in current process
        run_generation(gpu_ids[0], prompts, args, multiprocessing.Queue())
    else:
        # Multi-GPU: split prompts evenly across GPUs
        chunk_size = math.ceil(len(prompts) / num_gpus)
        chunks = []
        for i in range(num_gpus):
            start = i * chunk_size
            end = min(start + chunk_size, len(prompts))
            chunk = prompts[start:end]
            if chunk:
                chunks.append((gpu_ids[i], chunk))
                print(f"  GPU {gpu_ids[i]}: prompts {start}-{end-1} ({len(chunk)} videos)")

        multiprocessing.set_start_method("spawn", force=True)

        log_queue = multiprocessing.Queue()
        processes = []
        for gpu_id, chunk in chunks:
            p = multiprocessing.Process(target=run_generation, args=(gpu_id, chunk, args, log_queue))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        # Check for failures
        for i, p in enumerate(processes):
            if p.exitcode != 0:
                print(f"[WARN] GPU {gpu_ids[i]} process exited with code {p.exitcode}")

        print(f"\nAll {num_gpus} GPU processes finished.")


if __name__ == "__main__":
    main()
