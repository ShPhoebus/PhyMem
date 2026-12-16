## PhyGenBench Evaluation Package

This directory contains the cleaned `PhyGenBench` evaluation code used for the paper. The default configuration targets the official 160-prompt benchmark.

### Included components

- `scripts/`: generation, stage-wise evaluation, and aggregation scripts
- `data/`: benchmark prompt and question JSON files

### Relationship to supplementary packages

This package expects the cleaned inference code to be present alongside it:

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

Set VLM_PROVIDER and VLM_MODEL to your provider and model, then configure the corresponding API key in your environment.

```bash
python scripts/run_all.py \
  --output-dir outputs/phygenbench_sa/example_run \
  --adapter /path/to/phymem_checkpoint.pt \
  --steps 40 \
  --frames 33 \
  --width 832 \
  --height 480 \
  --top_k 3 \
  --provider "$VLM_PROVIDER" \
  --model "$VLM_MODEL"
```

Example aggregation from existing stage files:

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
