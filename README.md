<h1 align="center"><img src="assets/phymem.svg" width="46" alt=""> PhyMem</h1>

<p align="center"><strong>Retrieved Predictive Memories for Physically Plausible Video Generation</strong></p>

<p align="center">
  Tianyi Li<sup>1</sup> · Zhengyu Fang<sup>1</sup> · Xiaoge Zhang<sup>1</sup> · Kaiyu Tang<sup>1</sup> · Huiyuan Chen<sup>2</sup><br>
  Yuzhong Chen<sup>3</sup> · Zhimeng Jiang<sup>4</sup> · Yuanxi Li<sup>1</sup> · Jing Li<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Case Western Reserve University &nbsp; <sup>2</sup> Amazon &nbsp; <sup>3</sup> Visa &nbsp; <sup>4</sup> Google
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=ugQBs0hXdx">Paper</a> &nbsp; · &nbsp;
  Project page (coming soon) &nbsp; · &nbsp;
  <a href="#models">Models</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#citation">BibTeX</a>
</p>

When a basketball drops through a hoop, how should the net move? **PhyMem** retrieves real videos that match the prompt and uses their motion to guide video generation. A frozen V-JEPA2 encoder represents each clip as a grid of features. PhyMem pools the grid into 200 tokens and adapts them into extra keys and values for Wan’s self-attention.

[![PhyMem architecture. A text prompt retrieves reference clips. V-JEPA2 encodes them and a trainable memory module supplies extra keys and values to the frozen video generator.](assets/architecture.png)](assets/architecture.png)

On Wan2.1-T2V-1.3B, we trained **33.9M parameters** in the memory interface using about **800 target videos**. Both the video generator and the reference encoder stayed frozen.

## Models

| Component | Source | Configuration |
| --- | --- | --- |
| **PhyMem adapter** | **Weights pending** · [Train your own](phymem_training/README.md) | `ADAPTER_CHECKPOINT` |
| Wan2.1-T2V-1.3B | [Weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) · [Code](https://github.com/Wan-Video/Wan2.1) | `WAN_CHECKPOINT_DIR` |
| V-JEPA2 ViT-g/16 at 384 px | [Pretrained checkpoints](https://github.com/facebookresearch/vjepa2#v-jepa-2-pretrained-checkpoints) · [Code](https://github.com/facebookresearch/vjepa2) | `VJEPA_CHECKPOINT` (`vitg-384.pt`) |
| GTE for caption retrieval | [gte-base-en-v1.5](https://huggingface.co/Alibaba-NLP/gte-base-en-v1.5) | Loaded by the FAISS retriever |

## Quick start

This repository covers the Wan2.1 implementation. You can run the native baseline without a PhyMem checkpoint. For generation with PhyMem, you need a compatible adapter and a reference library.

Install a CUDA-compatible build of PyTorch and follow the Wan2.1 installation instructions. From the repository root, set the paths to your local Wan2.1 source and weights.

```bash
pip install -r requirements.txt
export WAN_CODE_DIR=/path/to/Wan2.1
export WAN_CHECKPOINT_DIR=/path/to/Wan2.1-T2V-1.3B

cd phymem_inference
python generate.py --native-no-ref --no_ref \
  --prompt "A basketball drops through a hoop, pulling the net downward." \
  --seed 42 --frames 33 --steps 40 --output outputs/wan.mp4
```

<details>
<summary><strong>Run PhyMem with a local adapter and reference library</strong></summary>

Stay in `phymem_inference/`. Install the V-JEPA2 dependencies and point the following variables to your local files. The reference videos, captions and retrieval index are external assets.

```bash
export ADAPTER_CHECKPOINT=/path/to/phymem.pt
export VJEPA_CODE_DIR=/path/to/vjepa2
export VJEPA_CHECKPOINT=/path/to/vitg-384.pt
export VIDEO_DIR=/path/to/OpenVidHD
export CAPTIONS_CSV=/path/to/openvidhd_captions.csv
export FAISS_INDEX_DIR=/path/to/faiss_index

python generate.py --retrieval-method faiss --top_k 3 \
  --prompt "A basketball drops through a hoop, pulling the net downward." \
  --seed 42 --frames 33 --steps 40 --output outputs/phymem.mp4
```

Check that `FAISS_INDEX_DIR` contains `labels.index` and `id_map.json`. If `labels.index` is missing, the script falls back to caption matching. See the [inference guide](phymem_inference/README.md) for cache settings.

</details>

## Training and evaluation

- [Training](phymem_training/README.md) requires data splits, cached features and Wan dependencies for sequence parallelism. Keep the training and inference directories together.
- [PhyGenBench](phymem_phygenbench/README.md) includes all 160 prompts and the three evaluation stages. External evaluator calls may incur charges. Keep API keys in environment variables.
- [VideoPhy2](phymem_videophy2/README.md) includes 30 prompts from the submission package. The paper reports results on 120 prompts.

## Citation

```bibtex
@misc{li2026phymem,
  title  = {{PhyMem}: Retrieved Predictive Memories for Physically Plausible Video Generation},
  author = {Li, Tianyi and Fang, Zhengyu and Zhang, Xiaoge and
            Tang, Kaiyu and Chen, Huiyuan and Chen, Yuzhong and
            Jiang, Zhimeng and Li, Yuanxi and Li, Jing},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://openreview.net/forum?id=ugQBs0hXdx}
}
```
