#!/usr/bin/env python3
"""Official-style stage-1 single-image evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from eval_shared import get_video_path, select_best_frame
from phygenbench_common import OFFICIAL_SINGLE_PATH, RESULTS_DIR, load_json, save_json
from vlm_client import ChatCompletionVLM, VLMConfig


def build_prompt(item: dict, question: dict) -> str:
    return f"""You are evaluating a single frame from a generated video for physical correctness.

Video prompt: {item["caption"]}
Physical law: {item["physical_laws"]}
Retrieved frame intent: {question["Retrieval Prompt"]}
Question: {question["Question"]}
Positive statement: {question["Statement"]}
Negative statement: {question["Antonym"]}

Return JSON only:
{{
  "statement_supported": true/false,
  "antonym_supported": true/false,
  "answer_matches_expected": true/false,
  "confidence": 0.0-1.0,
  "reason": "brief explanation"
}}
"""


def discrete_score(question_results: list[dict]) -> int:
    total = 0.0
    for result in question_results:
        parsed = result.get("parsed", {})
        pos = 1.0 if parsed.get("statement_supported") else 0.0
        neg = 1.0 if parsed.get("antonym_supported") else 0.0
        conf = float(parsed.get("confidence", 1.0))
        total += max(0.0, (pos - 0.5 * neg) * conf)

    if total <= 0.25:
        return 0
    if total <= 0.75:
        return 1
    if total <= 1.25:
        return 2
    return 3


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 PhyGenBench SA evaluation")
    parser.add_argument("--provider", default="openrouter", choices=["openrouter", "openai", "kimi", "custom", "anthropic", "kimi_coding"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None, help="Custom OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default=None, help="Override API key directly")
    parser.add_argument("--api-key-env", default=None, help="Environment variable name storing the API key")
    parser.add_argument("--version", default="with_ref", choices=["with_ref", "baseline"])
    parser.add_argument("--video-dir", default=None, help="Base directory containing {version}/*.mp4")
    parser.add_argument("--results-dir", default=None, help="Base directory for output JSON and frame cache")
    parser.add_argument("--questions-file", default=str(OFFICIAL_SINGLE_PATH),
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
            "questions": [],
        }
        if not video_path.exists():
            record["status"] = "video_not_found"
            results.append(record)
            continue

        if args.dry_run:
            record["status"] = "dry_run"
            record["score"] = None
            results.append(record)
            continue

        for q_idx, question in enumerate(item["singleimage_question"], start=1):
            selected = select_best_frame(video_path, question["Retrieval Prompt"], cache_key=f"{args.version}_{idx:03d}_single_{q_idx}", results_base_dir=results_base)
            if not selected:
                record["questions"].append({"question_index": q_idx, "status": "no_frame"})
                continue
            response = client.complete_json(build_prompt(item, question), selected)
            response["question_index"] = q_idx
            response["retrieval_prompt"] = question["Retrieval Prompt"]
            response["frame_paths"] = [str(p) for p in selected]
            record["questions"].append(response)

        record["status"] = "success"
        record["score"] = discrete_score(record["questions"])
        results.append(record)

    output_path = results_base / f"stage1_single_{args.version}.json"
    save_json(output_path, results)
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()
