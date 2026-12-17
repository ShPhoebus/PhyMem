<h1 align="center"><img src="assets/phymem.svg" width="46" alt=""> PhyMem</h1>

<p align="center"><strong>Retrieved Predictive Memories for Physically Plausible Video Generation</strong></p>

<p align="center"><strong>Accepted at ICLR 2027</strong></p>

<p align="center">
  Tianyi Li<sup>1</sup> · Zhengyu Fang<sup>1</sup> · Xiaoge Zhang<sup>1</sup> · Kaiyu Tang<sup>1</sup> · Huiyuan Chen<sup>1</sup><br>
  Yuzhong Chen<sup>2</sup> · Zhimeng Jiang<sup>3</sup> · Yuanxi Li<sup>1</sup> · Jing Li<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Department of Computer and Data Sciences, Case Western Reserve University<br>
  <sup>2</sup> Independent Researcher<br>
  <sup>3</sup> Department of Computer Science and Engineering, Texas A&amp;M University
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=ugQBs0hXdx">Paper</a> &nbsp; · &nbsp;
  <a href="https://shphoebus.github.io/PhyMem/">Project Page</a> &nbsp; · &nbsp;
  <a href="#citation">BibTeX</a>
</p>

**PhyMem** uses motion from real videos to make text-to-video generation more physically plausible. It retrieves clips whose captions match the prompt and pools features from a frozen V-JEPA2 encoder into 200 memory tokens per clip. A lightweight adapter supplies these tokens as additional keys and values to Wan’s self-attention.

[![PhyMem architecture. A text prompt retrieves reference clips. V-JEPA2 encodes them and a trainable memory module supplies extra keys and values to the frozen video generator.](assets/architecture.png)](assets/architecture.png)

On Wan2.1-T2V-1.3B, we trained **33.9M parameters** in the memory interface using about **800 target videos**. Both the video generator and the reference encoder stayed frozen.

## Models

This repository contains the Wan2.1 training, inference and evaluation code. The trained PhyMem adapter and the reference library are not included.

| Component | Source | Configuration |
| --- | --- | --- |
| **PhyMem adapter** | Weights coming soon · [Train your own](phymem_training/README.md) | `ADAPTER_CHECKPOINT` |
| Wan2.1-T2V-1.3B | [Weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) · [Code](https://github.com/Wan-Video/Wan2.1) | `WAN_CHECKPOINT_DIR` |
| V-JEPA2 ViT-g/16 at 384 px | [Pretrained checkpoints](https://github.com/facebookresearch/vjepa2#v-jepa-2-pretrained-checkpoints) · [Code](https://github.com/facebookresearch/vjepa2) | `VJEPA_CHECKPOINT` (`vitg-384.pt`) |
| GTE for caption retrieval | [gte-base-en-v1.5](https://huggingface.co/Alibaba-NLP/gte-base-en-v1.5) | Loaded by the FAISS retriever |

## Quick start

Start with the native Wan2.1 baseline on a CUDA GPU. In a Python 3.10+ environment, install a CUDA-compatible build of PyTorch and the [Wan2.1 dependencies](https://github.com/Wan-Video/Wan2.1#installation). Run the following from the repository root. Use absolute paths for the model and code directories.

```bash
python -m pip install -r requirements.txt
export WAN_CODE_DIR=/path/to/Wan2.1
export WAN_CHECKPOINT_DIR=/path/to/Wan2.1-T2V-1.3B

cd phymem_inference
python generate.py --native-no-ref --no_ref \
  --prompt "A hand draws a curved line on a blackboard with white chalk." \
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
  --prompt "A hand draws a curved line on a blackboard with white chalk." \
  --seed 42 --frames 33 --steps 40 --output outputs/phymem.mp4
```

Check that `FAISS_INDEX_DIR` contains `labels.index` and `id_map.json`. If `labels.index` is missing, the script falls back to caption matching. The [inference guide](phymem_inference/README.md) describes the expected files and cache format.

</details>

## Training and evaluation

- [Training](phymem_training/README.md) requires data splits, cached features and Wan dependencies for sequence parallelism. Keep the training and inference directories together.
- [PhyGenBench](phymem_phygenbench/README.md) includes all 160 prompts and the three evaluation stages. External evaluator calls may incur charges. Keep API keys in environment variables.
- [VideoPhy2](phymem_videophy2/README.md) includes a 30-prompt subset. The paper reports results on 120 prompts.

Run the offline checks from the repository root with `python -m unittest discover -s tests`. They use PyTorch, NumPy and OpenCV on CPU and make no API calls.

## Citation

```bibtex
@inproceedings{li2027phymem,
  title  = {{PhyMem}: Retrieved Predictive Memories for Physically Plausible Video Generation},
  author = {Li, Tianyi and Fang, Zhengyu and Zhang, Xiaoge and
            Tang, Kaiyu and Chen, Huiyuan and Chen, Yuzhong and
            Jiang, Zhimeng and Li, Yuanxi and Li, Jing},
  booktitle = {International Conference on Learning Representations},
  year   = {2027},
  url    = {https://openreview.net/forum?id=ugQBs0hXdx}
}
```
