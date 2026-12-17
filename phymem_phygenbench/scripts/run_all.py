#!/usr/bin/env python3
"""One-click runner for the full PhyGenBench SA pipeline: generate → evaluate → aggregate."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from phygenbench_common import RESULTS_DIR, OUTPUTS_DIR, ensure_dir, save_json


SCRIPTS_DIR = Path(__file__).resolve().parent


def derive_results_dir(output_dir: Path) -> Path:
    """Derive results dir from output dir by replacing 'outputs' with 'results'."""
    parts = output_dir.resolve().parts
    try:
        idx = parts.index("outputs")
        result_parts = parts[:idx] + ("results",) + parts[idx + 1 :]
        return Path(*result_parts)
    except ValueError:
        return RESULTS_DIR / output_dir.name


def run_generation(args: argparse.Namespace) -> None:
    cmd = [
        sys.executable, str(SCRIPTS_DIR / "run_phygenbench.py"),
        "--output-dir", str(args.output_dir),
        "--steps", str(args.steps),
        "--frames", str(args.frames),
        "--width", str(args.width),
        "--height", str(args.height),
        "--seed", str(args.seed),
        "--top_k", str(args.top_k),
    ]
    if args.adapter:
        cmd.extend(["--adapter", args.adapter])
    if args.skip_existing:
        cmd.append("--skip_existing")
    if args.gpus:
        cmd.extend(["--gpus", args.gpus])
    if args.cache_dir:
        cmd.extend(["--cache-dir", args.cache_dir])
    if args.start_idx:
        cmd.extend(["--start_idx", str(args.start_idx)])
    if args.end_idx:
        cmd.extend(["--end_idx", str(args.end_idx)])

    print(f"[generate] {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"Generation failed (exit {result.returncode}). Evaluation stopped.")


def run_evaluation(args: argparse.Namespace, results_dir: Path) -> None:
    video_dir = Path(args.output_dir).resolve()
    eval_scripts = [
        ("stage1_with_ref", "eval_stage1_single.py", "with_ref"),
        ("stage1_baseline", "eval_stage1_single.py", "baseline"),
        ("stage2_with_ref", "eval_stage2_multi.py", "with_ref"),
        ("stage2_baseline", "eval_stage2_multi.py", "baseline"),
        ("stage3_with_ref", "eval_stage3_video.py", "with_ref"),
        ("stage3_baseline", "eval_stage3_video.py", "baseline"),
    ]

    processes = []
    env = None
    key_name = args.api_key_env
    if args.api_key:
        key_name = "PHYMEM_EVAL_KEY"
        env = {**os.environ, key_name: args.api_key}
    for label, script, version in eval_scripts:
        cmd = [
            sys.executable, str(SCRIPTS_DIR / script),
            "--version", version,
            "--video-dir", str(video_dir),
            "--results-dir", str(results_dir),
        ]
        if args.provider:
            cmd.extend(["--provider", args.provider])
        if args.model:
            cmd.extend(["--model", args.model])
        if args.base_url:
            cmd.extend(["--base-url", args.base_url])
        if key_name:
            cmd.extend(["--api-key-env", key_name])
        cmd.extend(["--start_idx", str(args.start_idx)])
        if args.end_idx is not None:
            cmd.extend(["--end_idx", str(args.end_idx)])

        print(f"[eval {label}] starting")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        processes.append((label, proc))

    failures = []
    for label, proc in processes:
        stdout, _ = proc.communicate()
        if proc.returncode:
            failures.append(label)
        print(f"[eval {label}] exit code {proc.returncode}")
        if stdout:
            for line in stdout.decode(errors="replace").strip().split("\n")[-5:]:
                print(f"  {line}")

    if failures:
        raise SystemExit("Evaluation failed for " + ", ".join(failures))


def run_aggregate(args: argparse.Namespace, results_dir: Path) -> None:
    cmd = [
        sys.executable, str(SCRIPTS_DIR / "aggregate_scores.py"),
        "--results-dir", str(results_dir),
    ]
    print(f"[aggregate] {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"Aggregation failed (exit {result.returncode}).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-click PhyGenBench SA pipeline: generate → evaluate → aggregate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Full pipeline with default generation params
  python run_all.py --output-dir outputs/phygenbench_sa/my_experiment

  # Skip generation, just evaluate + aggregate existing videos
  python run_all.py --output-dir outputs/phygenbench_sa/my_experiment --skip-generation

  # Custom generation parameters
  python run_all.py --output-dir outputs/phygenbench_sa/my_experiment \\
      --steps 40 --frames 33 --width 832 --height 480 --top_k 2

  # Multi-GPU parallel generation
  python run_all.py --output-dir outputs/phygenbench_sa/my_experiment \\
      --gpus 0,1

  # Only aggregate from existing results
  python run_all.py --output-dir outputs/phygenbench_sa/my_experiment \\
      --skip-generation --skip-eval
""",
    )

    # Output directory (key parameter)
    parser.add_argument("--output-dir", required=True, help="Version output directory for videos (e.g. outputs/phygenbench_sa/0418_xxx)")

    # Generation parameters
    gen = parser.add_argument_group("generation")
    gen.add_argument("--steps", type=int, default=40)
    gen.add_argument("--frames", type=int, default=33)
    gen.add_argument("--width", type=int, default=832)
    gen.add_argument("--height", type=int, default=480)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--top_k", type=int, default=1)
    gen.add_argument("--adapter", default=None)
    gen.add_argument("--skip-existing", action="store_true")
    gen.add_argument("--cache-dir", type=str,
                     default=None,
                     help="Optional V-JEPA2 token cache directory")
    gen.add_argument("--gpus", type=str, default=None,
                     help="Comma-separated GPU IDs for parallel generation (e.g. '0,1')")
    gen.add_argument("--start_idx", type=int, default=1)
    gen.add_argument("--end_idx", type=int, default=None)

    # Evaluation parameters
    ev = parser.add_argument_group("evaluation")
    ev.add_argument("--provider", default="openrouter", choices=["openrouter", "openai", "kimi", "custom", "anthropic", "kimi_coding"])
    ev.add_argument("--model", default=None)
    ev.add_argument("--base-url", default=None, help="Custom OpenAI-compatible API base URL")
    ev.add_argument("--api-key", default=None, help="Override API key directly")
    ev.add_argument("--api-key-env", default=None, help="Environment variable name storing the API key")

    # Skip flags
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-aggregate", action="store_true")
    parser.add_argument("--dry_run", action="store_true")

    args = parser.parse_args()
    if args.start_idx < 1 or (args.end_idx is not None and args.end_idx < args.start_idx):
        parser.error("Expected 1 <= start_idx <= end_idx")

    output_dir = Path(args.output_dir).resolve()
    results_dir = derive_results_dir(output_dir)

    print(f"output_dir  = {output_dir}")
    print(f"results_dir = {results_dir}")
    print()

    ensure_dir(output_dir / "with_ref")
    ensure_dir(output_dir / "baseline")
    ensure_dir(results_dir)

    # Save run config
    config = {
        "output_dir": str(output_dir),
        "results_dir": str(results_dir),
        "steps": args.steps,
        "frames": args.frames,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "top_k": args.top_k,
        "adapter": args.adapter,
        "gpus": args.gpus,
        "provider": args.provider,
        "model": args.model,
        "base_url": args.base_url,
        "api_key_env": args.api_key_env,
    }
    save_json(results_dir / "run_config.json", config)
    print(f"config saved to {results_dir / 'run_config.json'}")
    print()

    if not args.skip_generation:
        print("=" * 60)
        print("STEP 1/3: Generation")
        print("=" * 60)
        if args.dry_run:
            print("[dry_run] skipping generation")
        else:
            run_generation(args)
        print()

    if not args.skip_eval:
        print("=" * 60)
        print("STEP 2/3: Evaluation (6 stages in parallel)")
        print("=" * 60)
        if args.dry_run:
            print("[dry_run] skipping evaluation")
        else:
            run_evaluation(args, results_dir)
        print()

    if not args.skip_aggregate:
        print("=" * 60)
        print("STEP 3/3: Aggregation")
        print("=" * 60)
        if args.dry_run:
            print("[dry_run] skipping aggregation")
        else:
            run_aggregate(args, results_dir)
        print()

    print("Done.")


if __name__ == "__main__":
    main()
