#!/usr/bin/env python3
"""Official-style stage-2 multi-image temporal evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from eval_shared import first_middle_last, get_video_path, select_best_frame
from phygenbench_common import OFFICIAL_MULTI_PATH, RESULTS_DIR, load_json, save_json
from vlm_client import ChatCompletionVLM, VLMConfig


def build_prompt(item: dict) -> str:
    mq = item["multiimage_question"]
    desc1 = mq.get("Description1", "")
    desc2 = mq.get("Description2", "")
    desc3 = f"The overall temporal sequence is physically coherent and consistent with {item['physical_laws']}."
    return f"""You are evaluating a three-frame sequence from a generated video for physical order correctness.

Video prompt: {item["caption"]}
Physical law: {item["physical_laws"]}
Middle frame retrieval intent: {mq.get("Retrieval Prompt", "Middle Frame")}

Assess the following statements using the frame sequence:
1. {desc1}
2. {desc2}
3. {desc3}

Return JSON only:
{{
  "q1_yes": true/false,
  "q2_yes": true/false,
  "q3_yes": true/false,
  "reason": "brief explanation"
}}
"""


def score_from_parsed(parsed: dict) -> int:
    score = 0
    for key in ("q1_yes", "q2_yes", "q3_yes"):
        if parsed.get(key):
            score += 1
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 PhyGenBench SA evaluation")
    parser.add_argument("--provider", default="openrouter", choices=["openrouter", "openai", "kimi", "custom", "anthropic", "kimi_coding"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None, help="Custom OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default=None, help="Override API key directly")
    parser.add_argument("--api-key-env", default=None, help="Environment variable name storing the API key")
    parser.add_argument("--version", default="with_ref", choices=["with_ref", "baseline"])
    parser.add_argument("--video-dir", default=None, help="Base directory containing {version}/*.mp4")
    parser.add_argument("--results-dir", default=None, help="Base directory for output JSON and frame cache")
    parser.add_argument("--questions-file", default=str(OFFICIAL_MULTI_PATH),
                        help="Question JSON file. Defaults to the official 160-prompt benchmark.")
    parser.add_argument("--start_idx", type=int, default=1)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    video_base = Path(args.video_dir) if args.video_dir else None
    results_base = Path(args.results_dir) if args.results_dir else RESULTS_DIR / "phygenbench_sa"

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

    results = []
    for idx, item in enumerate(prompts, start=args.start_idx):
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

        middle_frame = select_best_frame(
            video_path,
            item["multiimage_question"].get("Retrieval Prompt", "Middle Frame"),
            cache_key=f"{args.version}_{idx:03d}_multi_middle",
            results_base_dir=results_base,
        )
        flm = first_middle_last(video_path, cache_key=f"{args.version}_{idx:03d}_multi_flm", results_base_dir=results_base)
        frame_paths = flm
        if len(flm) >= 3 and middle_frame:
            frame_paths = [flm[0], middle_frame[0], flm[-1]]

        record["frame_paths"] = [str(p) for p in frame_paths]
        if args.dry_run:
            record["status"] = "dry_run"
            record["score"] = None
            results.append(record)
            continue

        response = client.complete_json(build_prompt(item), frame_paths)
        record["status"] = "success"
        record.update(response)
        record["score"] = score_from_parsed(response["parsed"])
        results.append(record)

    output_path = results_base / f"stage2_multi_{args.version}.json"
    save_json(output_path, results)
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()
