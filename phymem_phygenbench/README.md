# PhyGenBench evaluation

Run these commands from `phymem_phygenbench/`. The default input contains 160 prompts.

### Included components

- `scripts/`: generation, stage-wise evaluation, and aggregation scripts
- `data/`: benchmark prompt and question JSON files

### Repository layout

Keep the inference code in its sibling directory.

```text
PhyMem/
  phymem_inference/
  phymem_phygenbench/
```

`run_phygenbench.py` calls the generator in `../phymem_inference/generate.py`.

### Not included

- generated benchmark videos
- cached sampled frames
- API keys
- full OpenVidHD retrieval assets
- full benchmark workspaces from the original runs

### Directory layout

```text
phymem_phygenbench/
  README.md
  data/
  scripts/
  outputs/
  results/
```

### Running the evaluation

Preview the 320 generation tasks without loading models or contacting an API.

```bash
python scripts/run_phygenbench.py --top_k 3 --dry_run
```

For a full run, first configure [PhyMem inference](../phymem_inference/README.md). Frame selection uses CLIP. The evaluator sends selected frames and prompts to the configured provider and may incur charges. Use a fresh output directory for each run.

For OpenAI-compatible evaluation, install the Python client with `python -m pip install "openai>=1"`. The example below uses Kimi and reads `MOONSHOT_API_KEY` from the environment. Set the key outside the repository. Set `--api-key-env` to the **name** of a different variable if needed. Other providers use `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `KIMI_CODING_API_KEY`, `ANTHROPIC_API_KEY`, or `VLM_API_KEY` for a custom endpoint. For a custom endpoint, set `VLM_BASE_URL` as well.

```bash
python scripts/run_all.py \
  --output-dir outputs/phygenbench_sa/example_run \
  --adapter /path/to/phymem_checkpoint.pt \
  --steps 40 \
  --frames 33 \
  --width 832 \
  --height 480 \
  --top_k 3 \
  --provider kimi \
  --model kimi-k2.6
```

For a single prompt, add `--start_idx 1 --end_idx 1`. For generation only, add `--skip-eval --skip-aggregate`.

To aggregate existing stage files locally, run

```bash
python scripts/aggregate_scores.py \
  --results-dir results/phygenbench_sa/example_run
```

### External requirements

- `phymem_inference/` package available next to this folder
- VLM API key configured through environment variables
- any external retrieval/video assets required by `phymem_inference`

### Notes

- This package is limited to the evaluation path used in the paper.
- Historical runners, logs, and unrelated experimental branches were intentionally omitted.
