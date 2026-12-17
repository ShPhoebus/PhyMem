# Inference with Wan2.1

Run these commands from `phymem_inference/` after following the [installation instructions](../README.md#quick-start).

### Included files

- `generate.py`: main inference entrypoint
- `configs/`: default path configuration through environment variables
- `modules/`: retrieval, V-JEPA encoding, adapter loading, and Wan patching logic

### Relationship to training code

Keep the training and inference directories together.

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

Use absolute paths. Native Wan2.1 needs only the two Wan paths. For PhyMem, also configure the adapter, V-JEPA2 and reference data.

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

Native Wan2.1 baseline

```bash
python generate.py \
  --prompt "A ray of light passes through a dusty room." \
  --native-no-ref --no_ref \
  --steps 40 \
  --frames 33 \
  --width 832 \
  --height 480 \
  --output outputs/native_noref.mp4
```

PhyMem with retrieval

```bash
python generate.py \
  --prompt "A ray of light passes through a dusty room." \
  --top_k 3 \
  --retrieval-method faiss \
  --steps 40 \
  --frames 33 \
  --width 832 \
  --height 480 \
  --output outputs/phymem.mp4
```

### Reference library

- **FAISS** uses `labels.index` and `id_map.json` in `FAISS_INDEX_DIR`. The JSON object maps row numbers (as strings) to video filenames or stems under `VIDEO_DIR`. Optional `metadata.json` provides captions by `video_id`. Use an index built with the same caption encoder as the retriever.
- **Caption matching** runs when you specify `--retrieval-method tfidf` or when `labels.index` is absent. Provide a UTF-8 CSV with columns `video` (a relative filename including its extension) and `caption`. Check that the retrieved videos exist before comparing results.
- **Token cache** is optional. A file named `<video_stem>.pt` can hold a pooled token tensor shaped `[200, 1408]` or `[1, 200, 1408]`, or a dictionary with that tensor under `memory_tokens`. Use unique video stems. Cache misses are encoded from the original clips.
