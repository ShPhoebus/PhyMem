## PhyMem Main Training Code

This directory contains the cleaned training code for the main `PhyMem` V-JEPA-memory model used in the paper. It corresponds to the training line that produced the main 400-step checkpoint used for the controlled evaluation setting.

### Included files

- `train_sa_adapter.py`: main training entrypoint
- `src/`: training dataset loader, Wan integration, and memory module wrapper
- `legacy_adapter/self_attention_adapter.py`: core self-attention memory adapter implementation
- `run_train_2gpu_usp_formal.sh`: example 2-GPU launcher
- `run_train_3gpu_usp_formal.sh`: example 3-GPU launcher

### Not included

- pretrained Wan weights
- Wan source code
- V-JEPA token cache
- VAE latent cache
- training split JSON files
- checkpoints, logs, and generated outputs

These large external assets are omitted from the supplementary package. The code expects them to be mounted locally by the user.

### Expected directory layout

```text
phymem_training/
  README.md
  train_sa_adapter.py
  run_train_2gpu_usp_formal.sh
  run_train_3gpu_usp_formal.sh
  src/
  legacy_adapter/
  data/
  third_party/
  outputs/
```

### External dependencies

The code expects:

- Wan source code under `third_party/Wan2.1/`, or `WAN_CODE_DIR` set explicitly
- Wan checkpoint directory provided through `--wan_dir` or `WAN_CHECKPOINT_DIR`
- training metadata and cached features under `data/`, or `PHYMEM_DATA_ROOT` set explicitly

The default `data/` layout is:

```text
data/
  train_split.json
  valid_split.json
  top5_retrieval_results.json
  vae_latents/
  vjepa_tokens/
```

### Example usage

```bash
export WAN_CODE_DIR=/path/to/Wan2.1
export WAN_CHECKPOINT_DIR=/path/to/Wan2.1-T2V-1.3B
export PHYMEM_DATA_ROOT=/path/to/training_data

bash run_train_3gpu_usp_formal.sh --max_train_steps 10
```

### Notes

- The launcher scripts are included as examples and were cleaned to remove machine-specific absolute paths.
- This package only contains the code for the main V-JEPA-memory training line. Evaluation scripts, benchmark-specific wrappers, and ablation branches should be organized separately.
