"""Relative-depth image prediction and artifact generation."""

import io
import os
import tempfile
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from depth_maps import colorize_depth, normalize_depth


class RelativeImageArtifacts(NamedTuple):
    color: np.ndarray
    color_path: str
    gray_path: str
    gray_16_path: str
    raw_path: str


def _temporary_file(suffix, prefix="depthwise_"):
    handle, path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.close(handle)
    return path


def _png_bytes(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _predict(image_rgb, encoder, input_size, predictor, progress):
    return predictor(
        image_rgb,
        "relative",
        encoder,
        input_size=int(input_size),
        progress=progress,
    )


def process_relative_image(image_rgb, encoder, input_size, predictor, progress=None):
    """Predict relative depth and write the single-image download artifacts."""
    depth = _predict(image_rgb, encoder, input_size, predictor, progress)
    _, normalized = normalize_depth(depth)
    color = colorize_depth(depth, "Spectral_r")
    paths = []
    try:
        color_path = _temporary_file(".png")
        paths.append(color_path)
        gray_path = _temporary_file(".png")
        paths.append(gray_path)
        gray_16_path = _temporary_file(".png")
        paths.append(gray_16_path)
        raw_path = _temporary_file(".npy")
        paths.append(raw_path)

        Image.fromarray(color).save(color_path)
        Image.fromarray(np.round(normalized * 255).astype(np.uint8)).save(gray_path)
        Image.fromarray(np.round(normalized * 65535).astype(np.uint16)).save(gray_16_path)
        np.save(raw_path, np.asarray(depth, dtype=np.float32))
    except Exception:
        for path in paths:
            Path(path).unlink(missing_ok=True)
        raise

    return RelativeImageArtifacts(color, color_path, gray_path, gray_16_path, raw_path)


def process_relative_image_batch(
    image_paths,
    encoder,
    input_size,
    predictor,
    progress=None,
):
    """Predict relative depth for image paths and return a ZIP of image artifacts."""
    if not image_paths:
        raise ValueError("Choose one or more images first.")

    archive_path = _temporary_file(".zip")
    try:
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for index, source_path in enumerate(image_paths):
                with Image.open(source_path) as source:
                    image = np.asarray(source.convert("RGB"))
                depth = _predict(image, encoder, input_size, predictor, progress)
                _, normalized = normalize_depth(depth)
                color = colorize_depth(depth, "Spectral_r")
                stem = f"{index + 1:03d}_{Path(source_path).stem}"
                gray = np.round(normalized * 255).astype(np.uint8)
                gray_16 = np.round(normalized * 65535).astype(np.uint16)
                archive.writestr(f"{stem}_color.png", _png_bytes(color))
                archive.writestr(f"{stem}_gray.png", _png_bytes(gray))
                archive.writestr(f"{stem}_16bit.png", _png_bytes(gray_16))
                if progress:
                    progress(
                        (index + 1) / len(image_paths),
                        desc=f"Processed {index + 1} of {len(image_paths)} images",
                    )
    except Exception:
        Path(archive_path).unlink(missing_ok=True)
        raise
    return archive_path
