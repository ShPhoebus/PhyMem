#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent
VIDEOPHY2_DIR = SCRIPT_DIR.parent
VIDEOPHY2_CODE_DIR = VIDEOPHY2_DIR / "third_party" / "VIDEOPHY2"


def load_prompts(prompts_file: str) -> list[dict]:
    with open(prompts_file, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_pairwise_csvs(prompts, video_a_dir: Path, video_b_dir: Path, eval_csv_dir: Path):
    eval_csv_dir.mkdir(parents=True, exist_ok=True)

    sa_path = eval_csv_dir / "sa_pairwise.csv"
    pc_path = eval_csv_dir / "pc_pairwise.csv"
    rule_path = eval_csv_dir / "rule_pairwise.csv"

    sa_rows = []
    pc_rows = []
    rule_rows = []

    for p in prompts:
        prompt_id = p["id"]
        video_a = video_a_dir / f"{prompt_id}.mp4"
        video_b = video_b_dir / f"{prompt_id}.mp4"
        if not video_a.exists() or not video_b.exists():
            print(f"[WARN] missing pair for {prompt_id}")
            continue

        pair = {
            "prompt_id": prompt_id,
            "caption": p["caption"],
            "videopath_a": str(video_a),
            "videopath_b": str(video_b),
        }
        sa_rows.append(pair.copy())
        pc_rows.append(pair.copy())

        if p["metadata_rules"] and p["metadata_rules"] != "nan":
            try:
                rules = ast.literal_eval(p["metadata_rules"])
                for rule_text, law_category in rules.items():
                    rule_rows.append(
                        {
                            **pair,
                            "rule": rule_text,
                            "law_category": law_category if isinstance(law_category, str) else str(law_category),
                        }
                    )
            except (json.JSONDecodeError, ValueError, SyntaxError):
                print(f"[WARN] Failed to parse rules for {prompt_id}")

    for path, rows, fieldnames in [
        (sa_path, sa_rows, ["prompt_id", "caption", "videopath_a", "videopath_b"]),
        (pc_path, pc_rows, ["prompt_id", "caption", "videopath_a", "videopath_b"]),
        (rule_path, rule_rows, ["prompt_id", "caption", "videopath_a", "videopath_b", "rule", "law_category"]),
    ]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"sa_pairwise.csv: {len(sa_rows)} rows -> {sa_path}")
    print(f"pc_pairwise.csv: {len(pc_rows)} rows -> {pc_path}")
    print(f"rule_pairwise.csv: {len(rule_rows)} rows -> {rule_path}")


def run_inference(input_csv, task, checkpoint, output_csv, num_frames=32, gpu_id=0):
    cmd = [
        sys.executable,
        str(VIDEOPHY2_CODE_DIR / "pairwise_inference.py"),
        "--input_csv",
        str(input_csv),
        "--task",
        task,
        "--checkpoint",
        str(checkpoint),
        "--output_csv",
        str(output_csv),
        "--num_frames",
        str(num_frames),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    print(f"[GPU{gpu_id}] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-500:])
        print(result.stderr[-500:])
        return False
    return True


def summarize_decisions(df, a_name: str, b_name: str):
    total = len(df)
    counts = df["decision"].fillna("UNKNOWN").value_counts().to_dict()
    a_wins = int(counts.get("A", 0))
    b_wins = int(counts.get("B", 0))
    ties = int(counts.get("TIE", 0))
    unknown = int(counts.get("UNKNOWN", 0))
    return {
        "total": total,
        a_name: a_wins,
        b_name: b_wins,
        "tie": ties,
        "unknown": unknown,
        f"{a_name}_pct": float(a_wins / total * 100) if total else 0.0,
        f"{b_name}_pct": float(b_wins / total * 100) if total else 0.0,
        "tie_pct": float(ties / total * 100) if total else 0.0,
        "unknown_pct": float(unknown / total * 100) if total else 0.0,
        "net_win": a_wins - b_wins,
    }


def compute_summary(results_dir: Path, a_name: str, b_name: str):
    import pandas as pd

    summary = {
        "video_a_name": a_name,
        "video_b_name": b_name,
    }
    for key in ["sa_pairwise", "pc_pairwise", "rule_pairwise"]:
        path = results_dir / f"{key}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        summary[key] = summarize_decisions(df, a_name, b_name)

    summary_path = results_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run VideoPhy2 pairwise evaluation")
    parser.add_argument("--prompts_file", type=str, required=True)
    parser.add_argument("--video_a_dir", type=str, required=True)
    parser.add_argument("--video_b_dir", type=str, required=True)
    parser.add_argument("--video_a_name", type=str, default="video_a")
    parser.add_argument("--video_b_name", type=str, default="video_b")
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--eval_csv_dir", type=str, default=None)
    parser.add_argument("--gpus", type=str, default="0,1,2")
    parser.add_argument("--num_frames", type=int, default=32)
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    args = parser.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",")]
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    eval_csv_dir = Path(args.eval_csv_dir) if args.eval_csv_dir else results_dir / "eval_csv"
    prompts = load_prompts(args.prompts_file)

    if not args.eval_only:
        prepare_pairwise_csvs(
            prompts,
            Path(args.video_a_dir),
            Path(args.video_b_dir),
            eval_csv_dir,
        )
    if args.prepare_only:
        return

    tasks = [
        ("sa_pairwise", eval_csv_dir / "sa_pairwise.csv", results_dir / "sa_pairwise.csv"),
        ("pc_pairwise", eval_csv_dir / "pc_pairwise.csv", results_dir / "pc_pairwise.csv"),
        ("rule_pairwise", eval_csv_dir / "rule_pairwise.csv", results_dir / "rule_pairwise.csv"),
    ]

    futures = {}
    with ProcessPoolExecutor(max_workers=len(gpu_ids)) as executor:
        for i, (task_name, input_csv, output_csv) in enumerate(tasks):
            gpu_id = gpu_ids[i % len(gpu_ids)]
            future = executor.submit(
                run_inference,
                input_csv=input_csv,
                task=task_name,
                checkpoint=args.checkpoint,
                output_csv=output_csv,
                num_frames=args.num_frames,
                gpu_id=gpu_id,
            )
            futures[future] = (task_name, gpu_id)

        failures = []
        for future in as_completed(futures):
            task_name, gpu_id = futures[future]
            ok = future.result()
            if not ok:
                failures.append(f"{task_name} on GPU {gpu_id}")

    if failures:
        print("[ERROR] Some pairwise tasks failed:")
        for item in failures:
            print(f"  - {item}")
        raise SystemExit(1)

    summary = compute_summary(results_dir, args.video_a_name, args.video_b_name)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
