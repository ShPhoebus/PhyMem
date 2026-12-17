#!/usr/bin/env python3
"""Batch generator for the SA adapter PhyGenBench benchmark."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from phygenbench_common import (
    DITMEM_SA_DIR,
    OFFICIAL_PROMPTS_PATH,
    OUTPUTS_DIR,
    PREFETCHED_REFS_DIR,
    RESULTS_DIR,
    ensure_dir,
    load_json,
    save_json,
    slugify,
)


def build_output_path(version: str, idx: int, sub_category: str, output_base: Path | None = None) -> Path:
    safe_name = sub_category.lower().replace(" ", "_").replace("&", "and")
    base = Path(output_base).resolve() if output_base else (OUTPUTS_DIR / "phygenbench_sa").resolve()
    return base / version / f"{idx:03d}_{safe_name}.mp4"


def build_generate_command(prompt_item: dict, args: argparse.Namespace, version: str, output_base: Path | None = None, device: str = "cuda") -> list[str]:
    output_path = build_output_path(version, prompt_item["idx"], prompt_item["sub_category"], output_base)
    cmd = [
        sys.executable,
        str(DITMEM_SA_DIR / "generate.py"),
        "--prompt",
        prompt_item["caption"],
        "--steps",
        str(args.steps),
        "--frames",
        str(args.frames),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--seed",
        str(args.seed),
        "--retrieval-method",
        args.retrieval_method,
        "--output",
        str(output_path),
        "--device",
        device,
    ]
    if version == "with_ref":
        cmd.extend(["--top_k", str(args.top_k)])
        if args.adapter:
            cmd.extend(["--adapter", args.adapter])
        if args.cache_dir:
            cmd.extend(["--cache-dir", args.cache_dir])
        if args.use_prefetched_refs:
            prefetched_root = Path(args.prefetched_root) if args.prefetched_root else PREFETCHED_REFS_DIR
            prefetched_dir = prefetched_root / f"{prompt_item['idx']:03d}_{prompt_item['sub_category'].lower().replace(' ', '_').replace('&', 'and')}"
            if prefetched_dir.exists():
                cmd.extend(["--prefetched-ref-dir", str(prefetched_dir)])
    else:
        cmd.append("--no_ref")
    return cmd


def build_batch_task(task: dict, prompt_item: dict, args: argparse.Namespace, output_base: Path | None = None) -> dict:
    payload = {
        "prompt": prompt_item["caption"],
        "output": task["output_path"],
        "no_ref": task["version"] != "with_ref",
    }
    if task["version"] == "with_ref":
        ref_dir_name = f"{prompt_item['idx']:03d}_{prompt_item['sub_category'].lower().replace(' ', '_').replace('&', 'and')}"
        if args.use_precomputed_refs:
            precomputed_root = Path(args.precomputed_ref_root)
            precomputed_dir = precomputed_root / ref_dir_name
            if (precomputed_dir / "reference_state.pt").exists():
                payload["precomputed_ref_dir"] = str(precomputed_dir)
        elif args.use_prefetched_refs:
            prefetched_root = Path(args.prefetched_root) if args.prefetched_root else PREFETCHED_REFS_DIR
            prefetched_dir = prefetched_root / ref_dir_name
            if prefetched_dir.exists():
                payload["prefetched_ref_dir"] = str(prefetched_dir)
    return payload


def prepare_prompts(prompts: list[dict]) -> list[dict]:
    prepared = []
    for idx, item in enumerate(prompts, start=1):
        prompt_item = dict(item)
        prompt_item.setdefault("idx", idx)
        prepared.append(prompt_item)
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PhyGenBench SA videos")
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrieval-method", choices=["faiss", "tfidf"], default="faiss")
    parser.add_argument("--prefetched-root", type=str, default=str(PREFETCHED_REFS_DIR))
    parser.add_argument("--use_prefetched_refs", action="store_true")
    parser.add_argument("--precomputed-ref-root", type=str, default=None,
                        help="Root directory containing prompt-level precomputed reference_state.pt bundles.")
    parser.add_argument("--use_precomputed_refs", action="store_true",
                        help="Prefer prompt-level precomputed reference bundles over online retrieval.")
    parser.add_argument("--start_idx", type=int, default=1)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--only_with_ref", action="store_true")
    parser.add_argument("--only_baseline", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None, help="Custom output base directory")
    parser.add_argument("--prompts-file", type=str, default=str(OFFICIAL_PROMPTS_PATH),
                        help="Prompt JSON file. Defaults to the official 160-prompt benchmark.")
    parser.add_argument("--native-no-ref", action="store_true",
                        help="Use native Wan2.1 no-ref generation path. Only valid for baseline-only runs.")
    parser.add_argument("--cache-dir", type=str,
                        default=None,
                        help="Optional V-JEPA2 token cache directory (avoids re-encoding reference videos)")
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated GPU IDs for parallel generation (e.g. '0,1'). "
                             "Prompts are distributed round-robin across GPUs.")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    output_base = Path(args.output_dir) if args.output_dir else None

    prompts_file = Path(args.prompts_file)
    prompts = prepare_prompts(load_json(prompts_file))
    end_idx = args.end_idx or len(prompts)
    prompts = [item for item in prompts if args.start_idx <= item["idx"] <= end_idx]
    versions = ["with_ref", "baseline"]
    if args.only_with_ref:
        versions = ["with_ref"]
    elif args.only_baseline:
        versions = ["baseline"]
    if args.native_no_ref and versions != ["baseline"]:
        parser.error("--native-no-ref currently requires --only_baseline")
    if args.use_precomputed_refs and not args.precomputed_ref_root:
        parser.error("--use_precomputed_refs requires --precomputed-ref-root")

    # Parse GPU list
    gpu_list = None
    if args.gpus:
        gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
        print(f"using GPUs: {gpu_list}")
    if prompts_file.resolve() == OFFICIAL_PROMPTS_PATH.resolve() and args.use_prefetched_refs:
        print("warning: official full160 selected but prefetched refs may cover only a smaller diagnostic subset")
    if args.use_precomputed_refs:
        print(f"precomputed_ref_root={args.precomputed_ref_root}")
    print(f"prompts_file={prompts_file}")
    print(f"num_prompts={len(prompts)}")

    # Build all tasks
    all_tasks = []
    for version in versions:
        for prompt_item in prompts:
            output_path = build_output_path(version, prompt_item["idx"], prompt_item["sub_category"], output_base)
            ensure_dir(output_path.parent)
            device = "cuda"
            all_tasks.append({
                "idx": prompt_item["idx"],
                "version": version,
                "caption": prompt_item["caption"],
                "output_path": str(output_path),
                "skip": args.skip_existing and output_path.exists(),
            })

    if args.dry_run:
        print(f"DRY_RUN: {len(all_tasks)} tasks")
        for t in all_tasks:
            print(f"  idx={t['idx']} version={t['version']} skip={t['skip']}")
        return

    if gpu_list:
        if len(gpu_list) > 1:
            # Multi-GPU parallel mode
            _run_parallel(all_tasks, args, output_base, gpu_list, prompts)
        else:
            # Single-GPU serial mode with CUDA_VISIBLE_DEVICES
            _run_serial(all_tasks, args, output_base, gpu_list[0], prompts)
    else:
        _run_serial(all_tasks, args, output_base, None, prompts)

    manifest_dir = Path(output_base) if output_base else RESULTS_DIR / "phygenbench_sa"
    manifest_path = manifest_dir / f"generation_manifest_{slugify('_'.join(versions))}.json"
    save_json(manifest_path, all_tasks)
    print(f"manifest={manifest_path}")
    if any(task["exit_code"] != 0 for task in all_tasks):
        raise SystemExit("Generation failed. Check the exit codes in the manifest.")


def _make_env(gpu_id: str | None) -> dict[str, str] | None:
    """Build subprocess env with CUDA_VISIBLE_DEVICES set, or None for default."""
    import os
    if gpu_id is not None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        return env
    return None


def _write_batch_manifest(tasks: list[dict], args: argparse.Namespace, output_base: Path | None, prompts: list[dict]) -> Path:
    prompt_lookup = {item["idx"]: item for item in prompts}
    batch_tasks = [build_batch_task(task, prompt_lookup[task["idx"]], args, output_base) for task in tasks]

    manifest = tempfile.NamedTemporaryFile(prefix="phygenbench_batch_", suffix=".json", delete=False)
    manifest_path = Path(manifest.name)
    manifest.close()
    save_json(manifest_path, batch_tasks)
    return manifest_path


def _build_batch_cmd(args: argparse.Namespace, tasks_json: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(DITMEM_SA_DIR / "generate.py"),
        "--tasks-json",
        str(tasks_json),
        "--steps",
        str(args.steps),
        "--frames",
        str(args.frames),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--seed",
        str(args.seed),
        "--retrieval-method",
        args.retrieval_method,
        "--device",
        "cuda",
    ]
    if args.adapter:
        cmd.extend(["--adapter", args.adapter])
    if args.cache_dir:
        cmd.extend(["--cache-dir", args.cache_dir])
    if args.top_k is not None:
        cmd.extend(["--top_k", str(args.top_k)])
    if args.native_no_ref:
        cmd.append("--native-no-ref")
    return cmd


def _run_serial(tasks: list[dict], args: argparse.Namespace, output_base: Path | None, gpu_id: str | None, prompts: list[dict]) -> None:
    """Serial execution via one long-running subprocess."""
    env = _make_env(gpu_id)
    runnable_tasks = []
    for task in tasks:
        if task["skip"]:
            print(f"skip_existing={task['output_path']}")
            task["exit_code"] = 0
            continue
        runnable_tasks.append(task)

    if not runnable_tasks:
        return

    tasks_json = _write_batch_manifest(runnable_tasks, args, output_base, prompts)
    cmd = _build_batch_cmd(args, tasks_json)
    print(f"[gpu={gpu_id or 'default'}] batch_start tasks={len(runnable_tasks)} manifest={tasks_json}")
    exit_code = subprocess.run(cmd, cwd=str(DITMEM_SA_DIR), env=env).returncode
    status = "OK" if exit_code == 0 else f"FAIL({exit_code})"
    print(f"[gpu={gpu_id or 'default'}] batch_done tasks={len(runnable_tasks)} -> {status}")
    for task in runnable_tasks:
        task["exit_code"] = exit_code
    try:
        tasks_json.unlink()
    except FileNotFoundError:
        pass


def _run_parallel(tasks: list[dict], args: argparse.Namespace, output_base: Path | None, gpu_list: list[str], prompts: list[dict]) -> None:
    """Parallel execution: one long-running subprocess per GPU."""
    # Distribute non-skipped tasks round-robin
    gpu_queues: dict[str, list[dict]] = {gpu: [] for gpu in gpu_list}
    for i, task in enumerate(tasks):
        if task["skip"]:
            print(f"skip_existing={task['output_path']}")
            task["exit_code"] = 0
            continue
        gpu = gpu_list[i % len(gpu_list)]
        gpu_queues[gpu].append(task)

    print(f"task distribution: {', '.join(f'{gpu}:{len(q)}' for gpu, q in gpu_queues.items())}")
    processes: list[tuple[str, list[dict], Path, subprocess.Popen]] = []
    for gpu in gpu_list:
        queue = gpu_queues[gpu]
        if not queue:
            continue
        tasks_json = _write_batch_manifest(queue, args, output_base, prompts)
        cmd = _build_batch_cmd(args, tasks_json)
        env = _make_env(gpu)
        print(f"[gpu={gpu}] batch_start tasks={len(queue)} manifest={tasks_json}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(DITMEM_SA_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        processes.append((gpu, queue, tasks_json, proc))

    for gpu, queue, tasks_json, proc in processes:
        stdout, _ = proc.communicate()
        for task in queue:
            task["exit_code"] = proc.returncode
        status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
        print(f"[gpu={gpu}] batch_done tasks={len(queue)} -> {status}")
        if stdout:
            for line in stdout.decode(errors="replace").strip().split("\n")[-10:]:
                print(f"  {line}")
        try:
            tasks_json.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
