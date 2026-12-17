#!/usr/bin/env python3
"""SA adapter video generation pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
WAN_CODE_DIR = Path(os.environ.get("WAN_CODE_DIR", SCRIPT_DIR / "third_party" / "Wan2.1"))
VJEPA_CODE_DIR = Path(os.environ.get("VJEPA_CODE_DIR", SCRIPT_DIR / "third_party" / "vjepa2"))
sys.path.insert(0, str(WAN_CODE_DIR))
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(VJEPA_CODE_DIR))

from configs.config import (  # noqa: E402
    ADAPTER_CHECKPOINT,
    CAPTIONS_CSV,
    OUTPUT_DIR,
    VIDEO_DIR,
    VJEPA_CHECKPOINT,
    VJEPA_TOKEN_CACHE,
    WAN_CHECKPOINT_DIR,
)
from modules import (  # noqa: E402
    SelfAttentionMemoryAdapter,
    SimpleVideoRetriever,
    VJEPAMemoryEncoder,
    build_inference_ref_mask,
    build_inference_soft_gates,
    generate_wan_attention_mask,
    load_retriever_faiss,
    load_sa_adapter_checkpoint,
    patch_wan_model_for_sa_reference,
    patch_want2v_for_sa_reference,
)


def save_video(video_tensor, output_path, fps=15):
    if video_tensor.dim() == 4:
        video_np = video_tensor.permute(1, 2, 3, 0).cpu().numpy()
    else:
        video_np = video_tensor.cpu().numpy()
    video_np = ((video_np + 1.0) * 127.5).astype(np.uint8)
    video_np = np.clip(video_np, 0, 255)

    t, h, w, _ = video_np.shape
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not out.isOpened():
        raise OSError(f"Could not open video writer for {output_path}")
    try:
        for i in range(t):
            out.write(cv2.cvtColor(video_np[i], cv2.COLOR_RGB2BGR))
    finally:
        out.release()
    print(f"  video_saved={output_path} frames={t} size={w}x{h}")


def load_retriever_and_encoder(device="cuda", retrieval_method="faiss", cache_dir=None):
    if retrieval_method == "faiss":
        faiss_index_dir = Path(os.environ.get("FAISS_INDEX_DIR", SCRIPT_DIR / "data" / "faiss_index"))
        if (faiss_index_dir / "labels.index").exists():
            retriever = load_retriever_faiss(index_dir=str(faiss_index_dir), video_dir=str(VIDEO_DIR), device=device)
        else:
            retriever = SimpleVideoRetriever(str(CAPTIONS_CSV), str(VIDEO_DIR))
    else:
        retriever = SimpleVideoRetriever(str(CAPTIONS_CSV), str(VIDEO_DIR))

    encoder = VJEPAMemoryEncoder(
        model_path=str(VJEPA_CODE_DIR),
        checkpoint_path=str(VJEPA_CHECKPOINT),
        device=device,
        use_compile=False,
        cache_dir=cache_dir,
    )
    return retriever, encoder


def load_sa_adapter(checkpoint_path, device="cuda"):
    adapter = load_sa_adapter_checkpoint(checkpoint_path=str(checkpoint_path), device=device)
    print(f"  adapter_loaded={checkpoint_path} alpha={adapter.alpha.item():.4f}")
    return adapter


def load_prefetched_reference_entries(prefetched_ref_dir: str, top_k: int) -> list[dict]:
    ref_dir = Path(prefetched_ref_dir)
    metadata_path = ref_dir / "retrieval.json"
    metadata_results = []
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        metadata_results = payload.get("results", payload.get("valid_results", []))

    video_files = sorted(
        [
            path
            for path in ref_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".mp4", ".avi", ".mov", ".webm", ".mkv"}
        ]
    )

    results = []
    for idx, video_path in enumerate(video_files[:top_k]):
        meta = metadata_results[idx] if idx < len(metadata_results) else {}
        results.append(
            {
                "rank": idx + 1,
                "video_id": meta.get("video_id", video_path.stem),
                "caption": meta.get("caption", ""),
                "similarity_score": float(meta.get("similarity_score", meta.get("score", 0.0))),
                "video_path": str(video_path),
                "file_exists": video_path.exists(),
                "source": "prefetched",
            }
        )
    return results


def load_precomputed_reference_state(precomputed_ref_dir: str, top_k: int, device: str):
    ref_dir = Path(precomputed_ref_dir)
    bundle_path = ref_dir / "reference_state.pt"
    retrieval_path = ref_dir / "retrieval.json"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing precomputed reference bundle: {bundle_path}")

    bundle = torch.load(bundle_path, map_location=device)
    reference_tokens = bundle["reference_tokens"].to(device)
    k_max = int(bundle.get("k_max", max(1, top_k)))
    valid_ref_count = int(bundle.get("valid_ref_count", 0))
    available_top_k = int(bundle.get("top_k", k_max))
    effective_top_k = min(top_k, available_top_k, k_max)
    active_refs = min(valid_ref_count, effective_top_k)

    retrieval_exists_mask = torch.zeros((1, k_max), dtype=torch.bool, device=device)
    if active_refs > 0:
        retrieval_exists_mask[:, :active_refs] = True
    ref_mask = build_inference_ref_mask(retrieval_exists_mask)
    attention_mask = generate_wan_attention_mask(ref_mask)

    valid_results = []
    if retrieval_path.exists():
        with open(retrieval_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        valid_results = payload.get("valid_results", [])[:effective_top_k]

    print(
        "  precomputed_reference_build",
        f"reference_tokens={tuple(reference_tokens.shape)}",
        f"attention_mask={tuple(attention_mask.shape)}",
        f"active_refs={active_refs}",
        f"effective_top_k={effective_top_k}",
        f"source={bundle_path}",
    )
    return reference_tokens, attention_mask, valid_results


def retrieve_encode_and_adapt(retriever, encoder, adapter: SelfAttentionMemoryAdapter, prompt, top_k, device, save_dir=None, save_prefix=""):
    results = retriever.retrieve(prompt, top_k=top_k)
    if not results:
        return None, None, []

    tokens_per_ref = []
    valid_results = []
    for result in results:
        if not result["file_exists"]:
            continue
        memory_tokens = encoder.encode(result["video_path"])
        tokens_per_ref.append(memory_tokens)
        valid_results.append(result)

    if not valid_results:
        return None, None, results

    k_max = adapter.k_max
    if len(tokens_per_ref) > k_max:
        tokens_per_ref = tokens_per_ref[:k_max]
        valid_results = valid_results[:k_max]

    while len(tokens_per_ref) < k_max:
        tokens_per_ref.append(torch.zeros_like(tokens_per_ref[0]))

    retrieval_tokens = torch.stack([tokens.squeeze(0) for tokens in tokens_per_ref], dim=0).unsqueeze(0).to(device)
    retrieval_exists_mask = torch.tensor(
        [[idx < len(valid_results) for idx in range(k_max)]],
        dtype=torch.bool,
        device=device,
    )
    ref_mask = build_inference_ref_mask(retrieval_exists_mask)
    soft_gates = build_inference_soft_gates(ref_mask)

    with torch.no_grad():
        reference_tokens = adapter(retrieval_tokens, soft_gates)
    attention_mask = generate_wan_attention_mask(ref_mask)

    print(
        "  reference_build",
        f"retrieval_tokens={tuple(retrieval_tokens.shape)}",
        f"reference_tokens={tuple(reference_tokens.shape)}",
        f"attention_mask={tuple(attention_mask.shape)}",
        f"valid_refs={int(ref_mask.sum().item())}",
    )

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        retrieval_json = os.path.join(save_dir, f"{save_prefix}_retrieval.json")
        with open(retrieval_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "query": prompt,
                    "top_k": top_k,
                    "k_max": k_max,
                    "valid_results": valid_results,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    return reference_tokens, attention_mask, valid_results


def encode_prefetched_and_adapt(
    encoder,
    adapter: SelfAttentionMemoryAdapter,
    prefetched_ref_dir: str,
    top_k: int,
    device: str,
    save_dir: str | None = None,
    save_prefix: str = "",
):
    results = load_prefetched_reference_entries(prefetched_ref_dir=prefetched_ref_dir, top_k=top_k)
    if not results:
        return None, None, []

    tokens_per_ref = []
    valid_results = []
    for result in results:
        if not result["file_exists"]:
            continue
        memory_tokens = encoder.encode(result["video_path"])
        tokens_per_ref.append(memory_tokens)
        valid_results.append(result)

    if not valid_results:
        return None, None, results

    k_max = adapter.k_max
    if len(tokens_per_ref) > k_max:
        tokens_per_ref = tokens_per_ref[:k_max]
        valid_results = valid_results[:k_max]

    while len(tokens_per_ref) < k_max:
        tokens_per_ref.append(torch.zeros_like(tokens_per_ref[0]))

    retrieval_tokens = torch.stack([tokens.squeeze(0) for tokens in tokens_per_ref], dim=0).unsqueeze(0).to(device)
    retrieval_exists_mask = torch.tensor(
        [[idx < len(valid_results) for idx in range(k_max)]],
        dtype=torch.bool,
        device=device,
    )
    ref_mask = build_inference_ref_mask(retrieval_exists_mask)
    soft_gates = build_inference_soft_gates(ref_mask)

    with torch.no_grad():
        reference_tokens = adapter(retrieval_tokens, soft_gates)
    attention_mask = generate_wan_attention_mask(ref_mask)

    print(
        "  prefetched_reference_build",
        f"retrieval_tokens={tuple(retrieval_tokens.shape)}",
        f"reference_tokens={tuple(reference_tokens.shape)}",
        f"attention_mask={tuple(attention_mask.shape)}",
        f"valid_refs={int(ref_mask.sum().item())}",
    )

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        retrieval_json = os.path.join(save_dir, f"{save_prefix}_retrieval.json")
        with open(retrieval_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "query": None,
                    "top_k": top_k,
                    "k_max": k_max,
                    "prefetched_ref_dir": prefetched_ref_dir,
                    "valid_results": valid_results,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    return reference_tokens, attention_mask, valid_results


def load_wan_model(checkpoint_dir, device_id=0):
    from wan.configs import WAN_CONFIGS
    from wan.text2video import WanT2V

    cfg = WAN_CONFIGS["t2v-1.3B"]
    t5_cpu = os.environ.get("PHYGEN_T5_CPU", "0") == "1"
    return WanT2V(
        config=cfg,
        checkpoint_dir=str(checkpoint_dir),
        device_id=device_id,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=t5_cpu,
    )


def generate_video(model, prompt, size, frame_num, sampling_steps, guide_scale, seed):
    offload_model = os.environ.get("PHYGEN_WAN_OFFLOAD", "0") == "1"
    return model.generate(
        input_prompt=prompt,
        size=size,
        frame_num=frame_num,
        shift=5.0,
        sample_solver="unipc",
        sampling_steps=sampling_steps,
        guide_scale=guide_scale,
        seed=seed,
        offload_model=offload_model,
    )


def set_reference_state(model, reference_tokens, ref_attention_mask):
    model._reference_tokens = reference_tokens
    model._ref_attention_mask = ref_attention_mask
    if hasattr(model, "model"):
        model.model._reference_tokens = reference_tokens
        model.model._ref_attention_mask = ref_attention_mask


def process_single_task(task, args, model, retriever, encoder, adapter):
    prompt = task["prompt"]
    output_path = task["output"]
    no_ref = task.get("no_ref", False)
    prefetched_ref_dir = task.get("prefetched_ref_dir")
    precomputed_ref_dir = task.get("precomputed_ref_dir")

    print(f"prompt={prompt}")
    print(f"adapter={args.adapter}")
    print(f"output={output_path}")

    reference_tokens = None
    ref_attention_mask = None

    if not no_ref:
        safe_prompt = prompt.replace(" ", "_")[:30]
        if precomputed_ref_dir:
            reference_tokens, ref_attention_mask, valid_results = load_precomputed_reference_state(
                precomputed_ref_dir=precomputed_ref_dir,
                top_k=args.top_k,
                device=args.device,
            )
        elif prefetched_ref_dir:
            reference_tokens, ref_attention_mask, valid_results = encode_prefetched_and_adapt(
                encoder=encoder,
                adapter=adapter,
                prefetched_ref_dir=prefetched_ref_dir,
                top_k=args.top_k,
                device=args.device,
                save_dir=str(OUTPUT_DIR),
                save_prefix=f"{safe_prompt}_K{args.top_k}",
            )
        else:
            reference_tokens, ref_attention_mask, valid_results = retrieve_encode_and_adapt(
                retriever=retriever,
                encoder=encoder,
                adapter=adapter,
                prompt=prompt,
                top_k=args.top_k,
                device=args.device,
                save_dir=str(OUTPUT_DIR),
                save_prefix=f"{safe_prompt}_K{args.top_k}",
            )
        print(f"  valid_references={len(valid_results)}")

    set_reference_state(model, reference_tokens, ref_attention_mask)

    video = generate_video(
        model=model,
        prompt=prompt,
        size=(args.width, args.height),
        frame_num=args.frames,
        sampling_steps=args.steps,
        guide_scale=args.guide_scale,
        seed=args.seed,
    )

    os.makedirs(os.path.dirname(output_path) or str(OUTPUT_DIR), exist_ok=True)
    save_video(video, output_path)


def process_batch_tasks(tasks, args):
    print(f"batch_tasks={len(tasks)}")

    need_ref = any(not task.get("no_ref", False) for task in tasks)
    need_live_ref = any(
        (not task.get("no_ref", False))
        and not task.get("precomputed_ref_dir")
        for task in tasks
    )
    if args.native_no_ref and need_ref:
        raise ValueError("--native-no-ref requires every task to be no_ref")

    retriever = None
    encoder = None
    adapter = None
    if need_live_ref:
        retriever, encoder = load_retriever_and_encoder(args.device, args.retrieval_method, cache_dir=args.cache_dir)
        adapter = load_sa_adapter(args.adapter, args.device)

    model = load_wan_model(WAN_CHECKPOINT_DIR)
    if args.native_no_ref:
        print("native_no_ref=True -> using raw Wan2.1 generation path without SA patch")
    else:
        model = patch_wan_model_for_sa_reference(model)
        model = patch_want2v_for_sa_reference(model, None, None)

    for idx, task in enumerate(tasks, start=1):
        task_start = time.time()
        print(f"[task {idx}/{len(tasks)}] start")
        process_single_task(task, args, model, retriever, encoder, adapter)
        elapsed = time.time() - task_start
        print(f"[task {idx}/{len(tasks)}] done elapsed={elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="SA adapter generation pipeline")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--adapter", type=str, default=str(ADAPTER_CHECKPOINT))
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--no_ref", action="store_true")
    parser.add_argument("--retrieval-method", type=str, default="faiss", choices=["tfidf", "faiss"])
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guide-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--prefetched-ref-dir", type=str, default=None)
    parser.add_argument("--precomputed-ref-dir", type=str, default=None,
                        help="Directory containing prompt-level precomputed reference_state.pt and retrieval.json.")
    parser.add_argument("--native-no-ref", action="store_true",
                        help="Use native Wan2.1 no-ref generation with no SA patch, no adapter, and no ref-token path.")
    parser.add_argument("--tasks-json", type=str, default=None,
                        help="Optional JSON file containing batch tasks. Each task needs "
                             "'prompt' and 'output', and may include 'no_ref', "
                             "'prefetched_ref_dir', and 'precomputed_ref_dir'.")
    parser.add_argument("--cache-dir", type=str, default=str(VJEPA_TOKEN_CACHE),
                        help="V-JEPA2 token cache directory. If provided, cached tokens are loaded "
                             "instead of re-encoding. Cache misses are encoded from video.")
    args = parser.parse_args()

    if not args.tasks_json and not args.prompt:
        parser.error("--prompt is required unless --tasks-json is provided")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.tasks_json:
        with open(args.tasks_json, "r", encoding="utf-8") as handle:
            tasks = json.load(handle)
        process_batch_tasks(tasks, args)
        return

    if args.output is None:
        safe_prompt = args.prompt.replace(" ", "_")[:30]
        mode = "no_ref" if args.no_ref else f"K{args.top_k}"
        args.output = str(OUTPUT_DIR / f"{safe_prompt}_{mode}.mp4")
    tasks = [{
        "prompt": args.prompt,
        "output": args.output,
        "no_ref": args.no_ref,
        "prefetched_ref_dir": args.prefetched_ref_dir,
        "precomputed_ref_dir": args.precomputed_ref_dir,
    }]
    process_batch_tasks(tasks, args)


if __name__ == "__main__":
    main()
