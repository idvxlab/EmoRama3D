# EmoRama3D

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2611.41312)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-yellow)](https://huggingface.co/datasets/SII-iDVX/EmoRama3D)

## Abstract

Understanding human emotional responses to 3D environments is essential for affect-aware spatial design and virtual environment creation. However, existing visual affective datasets primarily focus on images and videos, with limited resources capturing emotional responses to immersive 3D environments.

To address this gap, we introduce **EmoRama3D**, a human-annotated dataset for affective perception of 3D environments. It features diverse and editable 3D scenes, immersive VR-based annotations, and complementary dimensional and categorical affective representations, including Valence, Arousal, and Dominance (VAD) dimensions and Mikels-8 emotion categories.

EmoRama3D comprises **159 editable 3D scenes and 186 panoramic renderings**, annotated by 22 participants in immersive VR. We develop a complete pipeline for 3D scene collection, rendering, and VR-based emotion annotation. We further benchmark existing visual models on predicting human emotional responses to 3D environments, demonstrating the potential of EmoRama3D for computational affective understanding of spatial environments.

## Installation

We recommend Python 3.10+ on Linux with a CUDA-enabled GPU.

First, install a CUDA-compatible version of PyTorch and torchvision. Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Data

Download the benchmark inputs using:

```bash
python scripts/download_dataset.py
```

The downloaded data is organized as follows:

```text
data/emorama3d/
├── Emotion/
│   └── <scene_id>/<render_id>.json
├── Panorama/
│   └── <scene_id>/<render_id>.png
└── Cubemap/
    └── <scene_id>/<render_id>/
        ├── front.png
        ├── right.png
        ├── back.png
        ├── left.png
        ├── up.png
        └── down.png
```

If you already have the dataset locally, configure `paths.dataset_root` and `paths.distributions` in [`configs/base.yaml`](configs/base.yaml) accordingly.

**Note:** All commands should be executed from the repository root.

## Running Experiments

### Main Benchmark

Run the main experiments using four GPUs:

```bash
GPU_IDS=0,1,2,3 bash scripts/run_benchmarks.sh
```

For single-GPU execution:

```bash
GPU_IDS=0 bash scripts/run_benchmarks.sh
```

Model weights are automatically downloaded on first use.

The experiment configurations and fixed scene-level splits are provided in `configs/` and `splits/`, respectively. Refer to the paper for details of the training protocol.

### Yaw Augmentation Experiments

Yaw-augmented images are not included in the distributed dataset. They are generated locally from the panoramic images during the experiment.

Run:

```bash
GPU_IDS=0,1,2,3 bash scripts/run_yaw.sh
```

The script generates yaw-augmented inputs and runs the corresponding data augmentation experiments.

## Evaluation

To evaluate the benchmark results:

```bash
python scripts/paper_benchmarks.py
```

To include the yaw augmentation results:

```bash
python scripts/paper_benchmarks.py --include-yaw
```

Evaluation results are saved in `results/` in CSV, JSON, and table formats, covering the following metrics:

- **VAD:** Mean Absolute Error (MAE) and \(R^2\)
- **Emotion:** MAE and Bernoulli KL divergence
- **Emotion ranking:** Top-3 Recall

Results are first aggregated across the five test folds for each seed, followed by reporting the mean and standard deviation across seeds.

Training logs and model outputs are saved in `outputs/`.

## Citation

If you use EmoRama3D in your research, please cite the paper:

```
@article{liu2026emorama3d,
  title   = {EmoRama3D: A Human-Annotated Dataset for Affective Perception in 3D Environments},
  author  = {Liu, Qiqi and Dang, Shengqi and Li, Jiaxin and Zhang, Chenxi and Cao, Nan},
  journal = {arXiv preprint arXiv:2611.41312},
  year    = {2026}
}
```