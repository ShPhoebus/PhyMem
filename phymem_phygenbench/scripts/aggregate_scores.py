#!/usr/bin/env python3
"""Aggregate stage scores into a simple comparison table."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from phygenbench_common import OFFICIAL_PROMPTS_PATH, RESULTS_DIR, load_json, save_json


def score_from_record(record: dict, stage: str) -> int | None:
    if record.get("status") != "success":
        return None
    if stage in {"stage1", "stage2"}:
        score = record.get("score")
    else:
        parsed = record.get("parsed", {})
        score = parsed.get("score")
    if isinstance(score, int):
        return score
    try:
        return int(score)
    except Exception:
        return None


def load_stage(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    return {item["idx"]: item for item in load_json(path)}


def combined_score(single: int | None, multi: int | None, video: int | None) -> int | None:
    parts = [x for x in [single, multi, video] if x is not None]
    if len(parts) != 3:
        return None
    return round(sum(parts) / 3)


def average_or_none(values: list[int | None]) -> float | None:
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate SA PhyGenBench scores")
    base = RESULTS_DIR / "phygenbench_sa"
    parser.add_argument("--results-dir", default=None, help="Base directory containing stage JSON files; output also written here")
    parser.add_argument("--stage1_with_ref", default=None)
    parser.add_argument("--stage1_baseline", default=None)
    parser.add_argument("--stage2_with_ref", default=None)
    parser.add_argument("--stage2_baseline", default=None)
    parser.add_argument("--stage3_with_ref", default=None)
    parser.add_argument("--stage3_baseline", default=None)
    parser.add_argument("--prompts-file", default=str(OFFICIAL_PROMPTS_PATH),
                        help="Prompt JSON file used to label aggregate rows. Defaults to the official 160-prompt benchmark.")
    args = parser.parse_args()

    results_base = Path(args.results_dir) if args.results_dir else base

    def _resolve(cli_val: str | None, default_name: str) -> Path:
        if cli_val:
            return Path(cli_val)
        return results_base / default_name

    s1_wr = _resolve(args.stage1_with_ref, "stage1_single_with_ref.json")
    s1_bl = _resolve(args.stage1_baseline, "stage1_single_baseline.json")
    s2_wr = _resolve(args.stage2_with_ref, "stage2_multi_with_ref.json")
    s2_bl = _resolve(args.stage2_baseline, "stage2_multi_baseline.json")
    s3_wr = _resolve(args.stage3_with_ref, "stage3_video_with_ref.json")
    s3_bl = _resolve(args.stage3_baseline, "stage3_video_baseline.json")

    ref_stage1 = load_stage(s1_wr)
    ref_stage2 = load_stage(s2_wr)
    ref_stage3 = load_stage(s3_wr)
    base_stage1 = load_stage(s1_bl)
    base_stage2 = load_stage(s2_bl)
    base_stage3 = load_stage(s3_bl)
    prompts = load_json(Path(args.prompts_file))
    prompts_by_idx = {idx: item for idx, item in enumerate(prompts, start=1)}

    rows = []
    summary = {"with_ref_better": 0, "baseline_better": 0, "tie": 0, "total_compared": 0}

    indices = sorted(set(ref_stage1) | set(ref_stage2) | set(ref_stage3) | set(base_stage1) | set(base_stage2) | set(base_stage3))
    for idx in indices:
        ref_single = score_from_record(ref_stage1.get(idx, {}), "stage1")
        ref_multi = score_from_record(ref_stage2.get(idx, {}), "stage2")
        ref_video = score_from_record(ref_stage3.get(idx, {}), "stage3")
        base_single = score_from_record(base_stage1.get(idx, {}), "stage1")
        base_multi = score_from_record(base_stage2.get(idx, {}), "stage2")
        base_video = score_from_record(base_stage3.get(idx, {}), "stage3")
        score_ref = combined_score(ref_single, ref_multi, ref_video)
        score_base = combined_score(base_single, base_multi, base_video)
        prompt_item = prompts_by_idx.get(idx, {})
        row = {
            "idx": idx,
            "category": prompt_item.get("sub_category"),
            "caption": prompt_item.get("caption"),
            "with_ref_single": ref_single,
            "with_ref_multi": ref_multi,
            "with_ref_video": ref_video,
            "with_ref_score": score_ref,
            "baseline_single": base_single,
            "baseline_multi": base_multi,
            "baseline_video": base_video,
            "baseline_score": score_base,
        }
        if score_ref is None or score_base is None:
            row["winner"] = "n/a"
        elif score_ref > score_base:
            row["winner"] = "with_ref"
            summary["with_ref_better"] += 1
            summary["total_compared"] += 1
        elif score_base > score_ref:
            row["winner"] = "baseline"
            summary["baseline_better"] += 1
            summary["total_compared"] += 1
        else:
            row["winner"] = "tie"
            summary["tie"] += 1
            summary["total_compared"] += 1
        rows.append(row)

    summary = {
        "with_ref_better": sum(1 for row in rows if row["winner"] == "with_ref"),
        "baseline_better": sum(1 for row in rows if row["winner"] == "baseline"),
        "tie": sum(1 for row in rows if row["winner"] == "tie"),
        "total_compared": sum(1 for row in rows if row["winner"] in {"with_ref", "baseline", "tie"}),
    }

    category_groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        category = row.get("category") or "unknown"
        category_groups[category].append(row)

    category_summary = []
    for category in sorted(category_groups):
        category_rows = category_groups[category]
        category_summary.append(
            {
                "category": category,
                "num_prompts": len(category_rows),
                "with_ref_single_avg": average_or_none([row["with_ref_single"] for row in category_rows]),
                "baseline_single_avg": average_or_none([row["baseline_single"] for row in category_rows]),
                "with_ref_multi_avg": average_or_none([row["with_ref_multi"] for row in category_rows]),
                "baseline_multi_avg": average_or_none([row["baseline_multi"] for row in category_rows]),
                "with_ref_video_avg": average_or_none([row["with_ref_video"] for row in category_rows]),
                "baseline_video_avg": average_or_none([row["baseline_video"] for row in category_rows]),
                "with_ref_score_avg": average_or_none([row["with_ref_score"] for row in category_rows]),
                "baseline_score_avg": average_or_none([row["baseline_score"] for row in category_rows]),
                "with_ref_better": sum(1 for row in category_rows if row["winner"] == "with_ref"),
                "baseline_better": sum(1 for row in category_rows if row["winner"] == "baseline"),
                "tie": sum(1 for row in category_rows if row["winner"] == "tie"),
                "prompt_indices": [row["idx"] for row in category_rows],
            }
        )

    payload = {"summary": summary, "category_summary": category_summary, "rows": rows}
    output_path = results_base / "aggregate_scores.json"
    save_json(output_path, payload)
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()
