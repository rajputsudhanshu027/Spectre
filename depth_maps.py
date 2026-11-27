"""Shared depth-map normalization and color rendering."""

import numpy as np


def normalize_depth(depth):
    depth = np.nan_to_num(np.asarray(depth, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    low = float(depth.min())
    high = float(depth.max())
    normalized = np.clip((depth - low) / max(high - low, 1e-8), 0.0, 1.0)
    return depth, normalized


def colorize_depth(depth, palette="Spectral_r"):
    import matplotlib

    _, normalized = normalize_depth(depth)
    cmap = matplotlib.colormaps.get_cmap(palette)
    return np.round(cmap(normalized)[..., :3] * 255).astype(np.uint8)
