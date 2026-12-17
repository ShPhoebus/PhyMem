# VideoPhy2 Evaluation Package

This directory contains the minimal scripts and prompt metadata used to run the VideoPhy2 benchmark for `Wan2.1` and `Wan2.1+PhyMem`.

Contents:
- `scripts/batch_generate_videophy2.py`: generate benchmark videos with or without retrieved references.
- `scripts/run_videophy2_eval.py`: run VideoPhy2 AutoEval and summarize SA, PC, and Joint metrics.
- `scripts/run_videophy2_pairwise_eval.py`: optional pairwise comparison script.
- `data/selected_prompts.json`: 30 examples from the 120-prompt evaluation. Scores on this subset are not the full-paper results.

Not included:
- generated videos
- historical results
- VideoPhy2 model weights
- OpenVidHD videos, captions, or token caches

External dependencies should be placed under `third_party/` or provided through environment variables. See the sibling `phymem_inference/` package for generation dependencies.
