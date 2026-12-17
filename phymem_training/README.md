# Training the PhyMem adapter

The main Wan2.1 experiments use the adapter checkpoint at step 400. Run the commands below from `phymem_training/`.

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

Provide these assets locally before launching training.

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

### Check the training setup

Both launchers use sequence parallelism and require the Wan distributed training dependencies, including xFuser and Yunchang. The following command runs at most ten steps on three GPUs.

```bash
export WAN_CODE_DIR=/path/to/Wan2.1
export WAN_CHECKPOINT_DIR=/path/to/Wan2.1-T2V-1.3B
export PHYMEM_DATA_ROOT=/path/to/training_data

SAVE_EVERY=10 bash run_train_3gpu_usp_formal.sh --max_train_steps 10
```

With the default output directory, point `ADAPTER_CHECKPOINT` at `$PWD/outputs/3gpu/checkpoints/latest.pt` after the first save. This short run checks the setup only.
