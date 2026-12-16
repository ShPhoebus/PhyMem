## PhyMem Main Inference Code

This directory contains the cleaned inference pipeline for `Wan2.1 + PhyMem`, corresponding to the main V-JEPA-memory generation path used in the paper.

### Included files

- `generate.py`: main inference entrypoint
- `configs/`: default path configuration through environment variables
- `modules/`: retrieval, V-JEPA encoding, adapter loading, and Wan patching logic

### Relationship to training code

This inference package expects the cleaned training package to be present alongside it:

```text
PhyMem/
  phymem_training/
  phymem_inference/
```

The inference loader imports the adapter definition from `../phymem_training/src/`.

### Not included

- Wan source code
- Wan pretrained checkpoints
- V-JEPA source code
- V-JEPA pretrained checkpoint
- OpenVidHD videos and captions
- FAISS index files
- adapter checkpoints
- generated videos and retrieval logs

### Expected directory layout

```text
phymem_inference/
  README.md
  generate.py
  configs/
  modules/
  data/
  third_party/
  outputs/
```

### External dependencies

Set these environment variables before running:

```bash
export WAN_CODE_DIR=/path/to/Wan2.1
export WAN_CHECKPOINT_DIR=/path/to/Wan2.1-T2V-1.3B
export VJEPA_CODE_DIR=/path/to/vjepa2
export VJEPA_CHECKPOINT=/path/to/vitg-384.pt
export ADAPTER_CHECKPOINT=/path/to/phymem_checkpoint.pt
export CAPTIONS_CSV=/path/to/openvidhd_captions.csv
export VIDEO_DIR=/path/to/OpenVidHD
export FAISS_INDEX_DIR=/path/to/faiss_index
```

Optional:

```bash
export VJEPA_TOKEN_CACHE=/path/to/vjepa_token_cache
export PHYMEM_OUTPUT_DIR=/path/to/output_dir
```

### Example usage

Native no-reference baseline:

```bash
python generate.py \
  --prompt "A ray of light passes through a dusty room." \
  --native-no-ref --no_ref \
  --steps 20 \
  --frames 33 \
  --width 832 \
  --height 480 \
  --output outputs/native_noref.mp4
```

PhyMem generation with retrieval:

```bash
python generate.py \
  --prompt "A ray of light passes through a dusty room." \
  --top_k 3 \
  --retrieval-method faiss \
  --steps 20 \
  --frames 33 \
  --width 832 \
  --height 480 \
  --output outputs/phymem.mp4
```

### Notes

- This package is intentionally limited to the main inference path used for the paper.
- Benchmark wrappers and large cached artifacts should be organized separately.
