#!/usr/bin/env python3
"""Run VideoPhy2 AutoEval on generated videos.

This script:
1. Prepares evaluation CSVs (sa_pc.csv, rule.csv) for with_ref and baseline
2. Runs VideoPhy2 AutoEval inference (SA, PC, Rule tasks)
3. Computes and summarizes results

Supports multi-GPU parallel evaluation.

Usage:
    # Run all evaluation steps (single GPU)
    python run_videophy2_eval.py --output_dir outputs/my_experiment

    # Multi-GPU parallel evaluation
    python run_videophy2_eval.py --gpus 0,1 --output_dir outputs/my_experiment

    # Only prepare CSVs
    python run_videophy2_eval.py --prepare_only

    # Only run inference (assumes CSVs already prepared)
    python run_videophy2_eval.py --eval_only
"""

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

VIDEOPHY2_DIR = Path(__file__).parent.parent
VIDEOPHY2_CODE_DIR = VIDEOPHY2_DIR / "third_party" / "VIDEOPHY2"


def load_selected_prompts(prompts_file: str) -> list[dict]:
    with open(prompts_file, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_eval_csvs(prompts, output_dir: Path, with_ref_dir: Path, baseline_dir: Path, eval_csv_dir: Path = None):
    """Prepare sa_pc.csv and rule.csv for both with_ref and baseline."""
    if eval_csv_dir is None:
        eval_csv_dir = VIDEOPHY2_DIR / "eval_csv"
    eval_csv_dir.mkdir(parents=True, exist_ok=True)

    modes = {}
    if with_ref_dir.exists():
        modes["with_ref"] = with_ref_dir
    if baseline_dir.exists():
        modes["baseline"] = baseline_dir

    for mode_name, video_dir in modes.items():
        # --- sa_pc.csv (for SA and PC evaluation) ---
        sa_pc_path = eval_csv_dir / f"sa_pc_{mode_name}.csv"
        rule_path = eval_csv_dir / f"rule_{mode_name}.csv"

        sa_pc_rows = []
        rule_rows = []

        for p in prompts:
            prompt_id = p['id']
            video_file = video_dir / f"{prompt_id}.mp4"
            if not video_file.exists():
                print(f"  [WARN] Video not found: {video_file}")
                continue

            # SA evaluation uses the short caption
            sa_pc_rows.append({
                'caption': p['caption'],
                'videopath': str(video_file),
            })

            # Rule evaluation uses the physical rules from metadata
            if p['metadata_rules'] and p['metadata_rules'] != 'nan':
                try:
                    rules = ast.literal_eval(p['metadata_rules'])
                    for rule_text, law_category in rules.items():
                        rule_rows.append({
                            'videopath': str(video_file),
                            'rule': rule_text,
                            'prompt_id': prompt_id,
                            'law_category': law_category if isinstance(law_category, str) else str(law_category),
                        })
                except (json.JSONDecodeError, ValueError, SyntaxError):
                    print(f"  [WARN] Failed to parse rules for {prompt_id}")

        # Write sa_pc.csv
        with open(sa_pc_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['caption', 'videopath'])
            writer.writeheader()
            writer.writerows(sa_pc_rows)
        print(f"  {mode_name} sa_pc.csv: {len(sa_pc_rows)} rows -> {sa_pc_path}")

        # Write rule.csv
        with open(rule_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['videopath', 'rule'], extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rule_rows)
        print(f"  {mode_name} rule.csv: {len(rule_rows)} rows -> {rule_path}")

    return eval_csv_dir


def run_inference(input_csv, task, checkpoint, output_csv, num_frames=32, gpu_id=0):
    """Run VideoPhy2 AutoEval inference."""
    cmd = [
        sys.executable, str(VIDEOPHY2_CODE_DIR / "inference.py"),
        "--input_csv", str(input_csv),
        "--task", task,
        "--checkpoint", str(checkpoint),
        "--output_csv", str(output_csv),
        "--num_frames", str(num_frames),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"  [GPU{gpu_id}] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] Inference failed: {result.stderr[-500:]}")
        return False
    return True


def compute_summary(results_dir: Path):
    """Compute and save summary of evaluation results."""
    import pandas as pd

    summary = {}

    for mode in ["with_ref", "baseline"]:
        sa_path = results_dir / f"sa_{mode}.csv"
        pc_path = results_dir / f"pc_{mode}.csv"
        rule_path = results_dir / f"rule_{mode}.csv"

        if not sa_path.exists() or not pc_path.exists():
            print(f"  [WARN] Missing results for {mode}")
            continue

        sa_df = pd.read_csv(sa_path)
        pc_df = pd.read_csv(pc_path)

        # Merge SA and PC on videopath
        merged = sa_df[['videopath', 'score']].merge(
            pc_df[['videopath', 'score']],
            on='videopath',
            suffixes=('_sa', '_pc')
        )

        sa_scores = merged['score_sa'].values
        pc_scores = merged['score_pc'].values

        # Joint score: SA >= 4 AND PC >= 4
        joint = (sa_scores >= 4) & (pc_scores >= 4)
        joint_score = joint.mean()

        summary[mode] = {
            "num_videos": len(merged),
            "sa_mean": float(sa_scores.mean()),
            "sa_median": float(pd.Series(sa_scores).median()),
            "sa_ge4_pct": float((sa_scores >= 4).mean() * 100),
            "pc_mean": float(pc_scores.mean()),
            "pc_median": float(pd.Series(pc_scores).median()),
            "pc_ge4_pct": float((pc_scores >= 4).mean() * 100),
            "joint_score": float(joint_score * 100),
            "joint_count": int(joint.sum()),
            "sa_scores": sa_scores.tolist(),
            "pc_scores": pc_scores.tolist(),
        }

        # Rule evaluation
        if rule_path.exists():
            rule_df = pd.read_csv(rule_path)
            rule_scores = rule_df['score'].values
            total_rules = len(rule_scores)
            followed = int((rule_scores == 1).sum())
            violated = int((rule_scores == 0).sum())
            indeterminate = int((rule_scores == 2).sum())
            summary[mode]["rule_total"] = total_rules
            summary[mode]["rule_followed"] = followed
            summary[mode]["rule_violated"] = violated
            summary[mode]["rule_indeterminate"] = indeterminate
            summary[mode]["rule_followed_pct"] = float(followed / total_rules * 100) if total_rules > 0 else 0

    # Save summary
    summary_path = results_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print comparison
    print("\n" + "=" * 60)
    print("VideoPhy2 Evaluation Summary")
    print("=" * 60)

    if "with_ref" in summary and "baseline" in summary:
        ref = summary["with_ref"]
        base = summary["baseline"]
        print(f"\n{'Metric':<25} {'with_ref':>12} {'baseline':>12} {'Diff':>10}")
        print("-" * 60)
        print(f"{'SA Mean':<25} {ref['sa_mean']:>12.3f} {base['sa_mean']:>12.3f} {ref['sa_mean']-base['sa_mean']:>+10.3f}")
        print(f"{'PC Mean':<25} {ref['pc_mean']:>12.3f} {base['pc_mean']:>12.3f} {ref['pc_mean']-base['pc_mean']:>+10.3f}")
        print(f"{'SA >= 4 (%)':<25} {ref['sa_ge4_pct']:>11.1f}% {base['sa_ge4_pct']:>11.1f}% {ref['sa_ge4_pct']-base['sa_ge4_pct']:>+9.1f}%")
        print(f"{'PC >= 4 (%)':<25} {ref['pc_ge4_pct']:>11.1f}% {base['pc_ge4_pct']:>11.1f}% {ref['pc_ge4_pct']-base['pc_ge4_pct']:>+9.1f}%")
        print(f"{'Joint Score (%)':<25} {ref['joint_score']:>11.1f}% {base['joint_score']:>11.1f}% {ref['joint_score']-base['joint_score']:>+9.1f}%")
        if 'rule_followed_pct' in ref:
            print(f"{'Rule Followed (%)':<25} {ref['rule_followed_pct']:>11.1f}% {base['rule_followed_pct']:>11.1f}% {ref['rule_followed_pct']-base['rule_followed_pct']:>+9.1f}%")
    elif summary:
        for mode, s in summary.items():
            print(f"\n--- {mode} ---")
            print(f"  SA Mean: {s['sa_mean']:.3f}, PC Mean: {s['pc_mean']:.3f}")
            print(f"  Joint Score: {s['joint_score']:.1f}% ({s['joint_count']}/{s['num_videos']})")

    print(f"\nSummary saved to: {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run VideoPhy2 AutoEval evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--prompts_file", type=str, default=str(VIDEOPHY2_DIR / "data" / "selected_prompts.json"))
    parser.add_argument("--output_dir", type=str, default=str(VIDEOPHY2_DIR / "outputs"),
                        help="Directory containing with_ref/ and baseline/ video folders")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Directory for evaluation results (default: output_dir/results)")
    parser.add_argument("--checkpoint", type=str,
                        default=str(VIDEOPHY2_DIR / "third_party" / "videophy_2_auto"),
                        help="AutoEval model checkpoint directory")
    parser.add_argument("--eval_csv_dir", type=str, default=None,
                        help="Directory for intermediate eval CSVs (default: results_dir/eval_csv)")
    parser.add_argument("--gpus", type=str, default="0",
                        help="Comma-separated GPU IDs for parallel evaluation (e.g. '0,1')")
    parser.add_argument("--num_frames", type=int, default=32)
    parser.add_argument("--prepare_only", action="store_true", help="Only prepare CSVs, don't run inference")
    parser.add_argument("--eval_only", action="store_true", help="Only run inference, don't prepare CSVs")
    args = parser.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",")]
    output_dir = Path(args.output_dir)
    results_dir = Path(args.results_dir) if args.results_dir else output_dir / "results"
    eval_csv_dir = Path(args.eval_csv_dir) if args.eval_csv_dir else results_dir / "eval_csv"
    results_dir.mkdir(parents=True, exist_ok=True)
    with_ref_dir = output_dir / "with_ref"
    baseline_dir = output_dir / "baseline"

    prompts = load_selected_prompts(args.prompts_file)

    # Step 1: Prepare evaluation CSVs
    if not args.eval_only:
        print("=" * 60)
        print("Step 1: Preparing evaluation CSVs")
        print("=" * 60)
        prepare_eval_csvs(prompts, output_dir, with_ref_dir, baseline_dir, eval_csv_dir)

    if args.prepare_only:
        print("\nDone (prepare_only mode).")
        return

    # Step 2: Run AutoEval inference
    print("\n" + "=" * 60)
    print("Step 2: Running AutoEval inference")
    print("=" * 60)

    checkpoint = args.checkpoint
    if not Path(checkpoint).exists():
        print(f"[ERROR] AutoEval checkpoint not found: {checkpoint}")
        return

    # Build list of inference tasks
    tasks = []
    for mode in ["with_ref", "baseline"]:
        sa_pc_csv = eval_csv_dir / f"sa_pc_{mode}.csv"
        rule_csv = eval_csv_dir / f"rule_{mode}.csv"

        if not sa_pc_csv.exists():
            print(f"  [SKIP] {mode}: sa_pc CSV not found")
            continue

        tasks.append((f"{mode}: SA", sa_pc_csv, "sa", results_dir / f"sa_{mode}.csv"))
        tasks.append((f"{mode}: PC", sa_pc_csv, "pc", results_dir / f"pc_{mode}.csv"))
        if rule_csv.exists():
            tasks.append((f"{mode}: Rule", rule_csv, "rule", results_dir / f"rule_{mode}.csv"))

    # Distribute tasks across GPUs
    if len(gpu_ids) == 1:
        # Single GPU: run sequentially
        for label, input_csv, task, output_csv in tasks:
            print(f"\n--- {label} evaluation ---")
            run_inference(
                input_csv=input_csv,
                task=task,
                checkpoint=checkpoint,
                output_csv=output_csv,
                num_frames=args.num_frames,
                gpu_id=gpu_ids[0],
            )
    else:
        # Multi-GPU: launch inference tasks concurrently.
        print(f"Distributing {len(tasks)} tasks across {len(gpu_ids)} GPUs")
        futures = {}
        with ProcessPoolExecutor(max_workers=len(gpu_ids)) as executor:
            for i, (label, input_csv, task, output_csv) in enumerate(tasks):
                gpu_id = gpu_ids[i % len(gpu_ids)]
                print(f"\n--- {label} evaluation (GPU {gpu_id}) ---")
                future = executor.submit(
                    run_inference,
                    input_csv=input_csv,
                    task=task,
                    checkpoint=checkpoint,
                    output_csv=output_csv,
                    num_frames=args.num_frames,
                    gpu_id=gpu_id,
                )
                futures[future] = (label, gpu_id)

            failures = []
            for future in as_completed(futures):
                label, gpu_id = futures[future]
                ok = future.result()
                if not ok:
                    failures.append(f"{label} on GPU {gpu_id}")

        if failures:
            print("\n[ERROR] Some inference tasks failed:")
            for item in failures:
                print(f"  - {item}")
            return

    # Step 3: Compute summary
    print("\n" + "=" * 60)
    print("Step 3: Computing summary")
    print("=" * 60)
    compute_summary(results_dir)


if __name__ == "__main__":
    main()
