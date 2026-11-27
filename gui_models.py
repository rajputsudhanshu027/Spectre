"""Lazy model loading and image helpers for the local Gradio interface."""

import gc
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

from depth_maps import colorize_depth, normalize_depth


MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}

RELATIVE_MODELS = {
    "Small (recommended)": ("vits", "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/" + "depth_" + "anything_" + "v2_vits.pth?download=true"),
    "Base": ("vitb", "https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/" + "depth_" + "anything_" + "v2_vitb.pth?download=true"),
    "Large": ("vitl", "https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/" + "depth_" + "anything_" + "v2_vitl.pth?download=true"),
}

METRIC_MODELS = {
    (dataset, encoder): (
        f"depthwise_metric_{dataset}_{encoder}.pth",
        f"https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-{'Hypersim' if dataset == 'hypersim' else 'VKITTI'}-{ {'vits': 'Small', 'vitb': 'Base', 'vitl': 'Large'}[encoder] }/resolve/main/" + f"depth_" + f"anything_" + f"v2_metric_{dataset}_{encoder}.pth?download=true",
    )
    for dataset in ("hypersim", "vkitti")
    for encoder in MODEL_CONFIGS
}

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
_active_model = None
_active_key = None


def _fetch(url, destination, progress=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as output:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if progress and total:
                    progress(min(downloaded / total, 1.0), desc=f"Downloading {destination.name}")
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def checkpoint_path(kind, encoder, dataset="hypersim", progress=None):
    CHECKPOINTS.mkdir(exist_ok=True)
    if kind == "relative":
        filename = f"depthwise_{encoder}.pth"
        url = next(url for _, (name, url) in RELATIVE_MODELS.items() if name == encoder)
    else:
        filename, url = METRIC_MODELS[(dataset, encoder)]
    path = CHECKPOINTS / filename
    if not path.exists():
        _fetch(url, path, progress)
    return path


def load_model(kind="relative", encoder="vits", dataset="hypersim", progress=None):
    global _active_model, _active_key
    key = (kind, encoder, dataset if kind == "metric" else None)
    if key == _active_key and _active_model is not None:
        return _active_model

    if _active_model is not None:
        del _active_model
        _active_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    checkpoint = checkpoint_path(kind, encoder, dataset, progress)
    config = MODEL_CONFIGS[encoder]
    if kind == "metric":
        from metric_depth.depthwise_model.dpt import DepthAnythingV2 as MetricDepthAnythingV2

        max_depth = 20.0 if dataset == "hypersim" else 80.0
        model = MetricDepthAnythingV2(**{**config, "max_depth": max_depth})
    else:
        from depthwise_model.dpt import DepthAnythingV2

        model = DepthAnythingV2(**config)

    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        model = model.to(device).eval()
    except RuntimeError as error:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if "out of memory" in str(error).lower():
            raise RuntimeError("This model is too large for available GPU memory. Choose Small or Base.") from error
        raise
    _active_model = model
    _active_key = key
    return model


def clear_model_cache():
    global _active_model, _active_key
    if _active_model is not None:
        del _active_model
    _active_model = None
    _active_key = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict_depth(image_rgb, kind="relative", encoder="vits", dataset="hypersim", input_size=518, progress=None):
    model = load_model(kind, encoder, dataset, progress)
    image_bgr = cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2BGR)
    return model.infer_image(image_bgr, input_size)


