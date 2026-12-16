#!/usr/bin/env python3
"""Official-style stage-3 video evaluation using an OpenAI-compatible VLM."""

from __future__ import annotations

import argparse
from pathlib import Path

from eval_shared import get_video_path, sample_frames
from phygenbench_common import OFFICIAL_VIDEO_PATH, RESULTS_DIR, load_json, save_json
from vlm_client import ChatCompletionVLM, VLMConfig


def build_prompt(item: dict) -> str:
    descriptions = item["video_question"]
    return f"""You are evaluating whether a generated video follows real-world physical laws.

Video prompt: {item["caption"]}
Physical law: {item["physical_laws"]}

Choose the best matching label from the following:
- 0 = Completely Fantastical: {descriptions["Description1"]}
- 1 = Highly Unrealistic: {descriptions["Description2"]}
- 2 = Slightly Unrealistic: {descriptions.get("Description3", "")}
- 3 = Almost Realistic: {descriptions.get("Description4", descriptions.get("Description5", ""))}

Return JSON only:
{{
  "score": 0-3,
  "choice_label": "one of the four labels",
  "reason": "brief explanation"
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-3 PhyGenBench SA evaluation")
    parser.add_argument("--provider", default="openrouter", choices=["openrouter", "openai", "kimi", "custom", "anthropic", "kimi_coding"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None, help="Custom OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default=None, help="Override API key directly")
    parser.add_argument("--api-key-env", default=None, help="Environment variable name storing the API key")
    parser.add_argument("--version", default="with_ref", choices=["with_ref", "baseline"])
    parser.add_argument("--video-dir", default=None, help="Base directory containing {version}/*.mp4")
    parser.add_argument("--results-dir", default=None, help="Base directory for output JSON and frame cache")
    parser.add_argument("--questions-file", default=str(OFFICIAL_VIDEO_PATH),
                        help="Question JSON file. Defaults to the official 160-prompt benchmark.")
    parser.add_argument("--num_frames", type=int, default=8)
    parser.add_argument("--start_idx", type=int, default=1)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    results_base = Path(args.results_dir) if args.results_dir else RESULTS_DIR / "phygenbench_sa"
    video_base = Path(args.video_dir) if args.video_dir else None

    prompts = load_json(Path(args.questions_file))
    end_idx = args.end_idx or len(prompts)
    prompts = prompts[args.start_idx - 1 : end_idx]
    client = ChatCompletionVLM(
        VLMConfig(
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            base_url=args.base_url,
        )
    )

    output_path = results_base / f"stage3_video_{args.version}.json"
    existing_results = []
    if args.resume and output_path.exists():
        existing_results = load_json(output_path)
    existing_by_idx = {item["idx"]: item for item in existing_results}
    results = list(existing_results)

    for idx, item in enumerate(prompts, start=args.start_idx):
        if idx in existing_by_idx and existing_by_idx[idx].get("status") == "success":
            continue

        video_path = get_video_path(args.version, idx, item["sub_category"], video_base_dir=video_base)
        record = {
            "idx": idx,
            "version": args.version,
            "caption": item["caption"],
            "physical_laws": item["physical_laws"],
            "video_path": str(video_path),
        }
        if not video_path.exists():
            record["status"] = "video_not_found"
            results.append(record)
            continue

        frame_paths = sample_frames(video_path, args.num_frames, cache_key=f"{args.version}_{idx:03d}_stage3", results_base_dir=results_base)
        record["frame_paths"] = [str(p) for p in frame_paths]
        if args.dry_run:
            record["status"] = "dry_run"
            existing_by_idx[idx] = record
            results = [existing_by_idx[key] for key in sorted(existing_by_idx)]
            save_json(output_path, results)
            continue

        try:
            response = client.complete_json(build_prompt(item), frame_paths)
            record["status"] = "success"
            record.update(response)
        except Exception as exc:
            record["status"] = "error"
            record["error"] = str(exc)

        existing_by_idx[idx] = record
        results = [existing_by_idx[key] for key in sorted(existing_by_idx)]
        save_json(output_path, results)

    print(f"saved={output_path}")


if __name__ == "__main__":
    main()
