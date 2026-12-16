# PhyMem

**PhyMem: Retrieved Predictive Memories for Physically Plausible Video Generation**

PhyMem retrieves real videos for a text prompt and encodes their dynamics with a frozen V-JEPA2 encoder. A lightweight memory module supplies extra keys and values to a frozen Wan video generator.

[Training](phymem_training/) · [Inference](phymem_inference/) · [PhyGenBench](phymem_phygenbench/) · [VideoPhy2](phymem_videophy2/)

## Code release

This snapshot contains the Wan2.1 code from the original submission. **PhyMem weights are pending.** Generation with PhyMem requires a compatible adapter checkpoint. Training requires external data, cached features and split files. The repository does not contain the later Wan2.2 experiments.

The PhyGenBench files cover 160 prompts. The bundled VideoPhy2 file contains 30 prompts. Running that subset alone will not reproduce the 120-prompt evaluation.

## Component relationships

The four components are intended to be used together:

1. `phymem_training/` defines the trainable memory module and training entrypoint.
2. `phymem_inference/` loads the trained memory module and performs video generation.
3. `phymem_phygenbench/` calls `phymem_inference/generate.py` to run the `PhyGenBench` pipeline.
4. `phymem_videophy2/` uses the same inference package to generate videos and then runs `VideoPhy2` AutoEval.

## Setup

The repository excludes the following external assets.

- Wan2.1 source code or pretrained checkpoints
- V-JEPA2 source code or pretrained checkpoints
- OpenVidHD videos, captions, or retrieval caches
- benchmark outputs, generated videos, or historical result archives
- API keys for external evaluators

These assets should be provided locally through the directory layouts described in the component READMEs or through environment variables such as:

```bash
export WAN_CODE_DIR=/path/to/Wan2.1
export WAN_CHECKPOINT_DIR=/path/to/Wan2.1-T2V-1.3B
export VJEPA_CODE_DIR=/path/to/vjepa2
export VJEPA_CHECKPOINT=/path/to/vitg-384.pt
export ADAPTER_CHECKPOINT=/path/to/phymem_checkpoint.pt
export VIDEO_DIR=/path/to/OpenVidHD
export CAPTIONS_CSV=/path/to/openvidhd_captions.csv
export FAISS_INDEX_DIR=/path/to/faiss_index
```

Install a CUDA-compatible PyTorch build first, then install the base dependencies.

```bash
pip install -r requirements.txt
```

For sequence-parallel training, configure the attention dependencies used by Wan and xFuser. The OpenAI client path in the PhyGenBench evaluator also requires the openai Python package. External evaluation requests may incur charges. Keep API keys in environment variables.

## Getting started

Follow the component instructions in this order.

1. Set up external Wan2.1 and V-JEPA2 dependencies.
2. Train or provide a compatible PhyMem checkpoint with `phymem_training/`.
3. Test single-sample generation with `phymem_inference/generate.py`.
4. Run `phymem_phygenbench/` for `PhyGenBench`.
5. Run `phymem_videophy2/` for `VideoPhy2`.
