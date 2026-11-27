# DepthWise

**A depth estimation workbench by Sudhanshu Rajput.** DepthWise brings image, video, and metric depth workflows together in a local web app powered by Depth Anything V2.

![DepthWise preview](assets/teaser.png)

## What it does

- Estimate relative depth for a single image or a batch of images.
- Process videos and export depth visualizations.
- Estimate metric depth in meters for indoor and outdoor scenes.
- Inspect metric depth as an interactive, orbitable 3D point cloud; export it in PLY format.
- Evaluate relative-depth predictions on the DA-2K benchmark.
- Launch metric model fine-tuning with prepared Hypersim or Virtual KITTI 2 split lists.

The Gradio interface downloads model weights from their official Hugging Face repositories the first time each model is used. The Small (`vits`) model is a good starting point on machines with limited GPU memory; inference can also run on CPU, but will take longer.

## Run locally

Clone the repository, create a virtual environment, install the requirements, and start the app:

```bash
git clone https://github.com/rajputsudhanshu027/DepthWise.git
cd DepthWise
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser. On Windows, activate the environment with `.venv\Scripts\activate` before installing requirements.

## Command-line inference

Run relative-depth estimation on an image, folder, or text file containing image paths:

```bash
python run.py --encoder vits --img-path path/to/image-or-folder --outdir depth_outputs
```

For video input:

```bash
python run_video.py --encoder vits --video-path path/to/video-or-folder --outdir video_depth_outputs
```

Both scripts accept `--input-size`, `--pred-only`, and `--grayscale`. Run `python run.py --help` or `python run_video.py --help` for all options.

## Metric depth and training data

Metric inference uses separate indoor Hypersim and outdoor Virtual KITTI 2 models. The dataset-specific model is selected in the app. Fine-tuning requires the corresponding dataset to be prepared locally and split-list text files containing absolute image and depth paths. See [metric_depth/README.md](metric_depth/README.md) for dataset and training details.

## Project notes

DepthWise is my project for bringing practical depth estimation workflows into one usable interface. Its depth model architecture is based on [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) by Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, and Hengshuang Zhao. The model paper is available at [arXiv:2406.09414](https://arxiv.org/abs/2406.09414), and pretrained weights are fetched from the [official Hugging Face model repositories](https://huggingface.co/depth-anything).

The source code is provided under the [Apache License 2.0](LICENSE). Pretrained checkpoints have their own terms: consult each official model card before use, especially for Base and Large checkpoints.
