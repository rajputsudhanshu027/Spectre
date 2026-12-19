<div align="center">

<img src="assets/banner.svg" alt="DepthWise: depth estimation workbench" width="100%">

<br>

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white)](https://gradio.app/)
[![Model](https://img.shields.io/badge/Model-Depth%20Anything%20V2-7c3aed)](https://github.com/DepthAnything/Depth-Anything-V2)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2406.09414-b31b1b)](https://arxiv.org/abs/2406.09414)

**Image, video, and metric depth workflows in one local web app.**

[Features](#-features) · [Quick start](#-quick-start) · [CLI](#-command-line-inference) · [Metric depth](#-metric-depth-and-training) · [Credits](#-credits-and-licensing)

</div>

<p align="center">
  <img src="assets/teaser.png" alt="DepthWise preview" width="85%">
</p>

## ✨ Features

| | Capability | Details |
| --- | --- | --- |
| 🖼️ | **Image depth** | Relative depth for a single image or a whole batch |
| 🎞️ | **Video depth** | Process videos and export depth visualizations |
| 📏 | **Metric depth** | Depth in meters for indoor and outdoor scenes |
| 🧊 | **3D point cloud** | Interactive, orbitable view; export to PLY |
| 📊 | **Benchmarking** | Evaluate relative-depth predictions on DA-2K |
| 🔧 | **Fine-tuning** | Train metric models on prepared Hypersim or Virtual KITTI 2 splits |

Model weights download automatically from the official Hugging Face repositories the first time each model is used. The **Small (`vits`)** model is a good starting point on machines with limited GPU memory. Inference also runs on CPU, just more slowly.

## 🔄 How it works

```mermaid
flowchart LR
    A[Image / Video] --> B[Depth Anything V2]
    B --> C[Relative depth map]
    B --> D[Metric model<br/>Hypersim · VKITTI 2]
    D --> E[Depth in meters]
    E --> F[3D point cloud<br/>PLY export]
    C --> G[Visualization & export]
```

## 🚀 Quick start

```bash
git clone https://github.com/rajputsudhanshu027/DepthWise.git
cd DepthWise
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:7860** in your browser.

<details>
<summary><b>Windows</b></summary>

Activate the environment with `.venv\Scripts\activate` instead of the `source` line, then continue with the remaining commands.

</details>

## 💻 Command-line inference

**Images** (a file, a folder, or a text file of image paths):

```bash
python run.py --encoder vits --img-path path/to/image-or-folder --outdir depth_outputs
```

**Videos** (a file or a folder):

```bash
python run_video.py --encoder vits --video-path path/to/video-or-folder --outdir video_depth_outputs
```

Both scripts accept `--input-size`, `--pred-only`, and `--grayscale`. Run `python run.py --help` or `python run_video.py --help` for every option.

## 📏 Metric depth and training

Metric inference uses separate models: **Hypersim** for indoor scenes and **Virtual KITTI 2** for outdoor scenes. You choose the dataset-specific model in the app.

Fine-tuning requires:

1. The corresponding dataset prepared locally.
2. Split-list text files containing **absolute** image and depth paths.

See [metric_depth/README.md](metric_depth/README.md) for dataset and training details.

## 🙏 Credits and licensing

DepthWise is a project by **[Sudhanshu Rajput](https://github.com/rajputsudhanshu027)** that brings practical depth estimation workflows into one usable interface.

Its model architecture is based on [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) by Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, and Hengshuang Zhao. Pretrained weights come from the [official Hugging Face model repositories](https://huggingface.co/depth-anything).

- **Code:** [Apache License 2.0](LICENSE).
- **Checkpoints:** each has its own terms. Check the official model card before use, especially for Base and Large.

<details>
<summary><b>Cite Depth Anything V2</b></summary>

```bibtex
@article{depth_anything_v2,
  title   = {Depth Anything V2},
  author  = {Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal = {arXiv:2406.09414},
  year    = {2024}
}
```

</details>

<div align="center">

If DepthWise is useful to you, consider giving it a ⭐

</div>
