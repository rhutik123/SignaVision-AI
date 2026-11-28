"""Reusable image decoding, resizing, normalization, and PNG caching."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def decode_rgb_image(image_path: Path) -> np.ndarray:
    """Decode an image file (PPM, PNG, JPEG, etc.) into an RGB uint8 numpy array."""
    path_str = str(image_path)
    bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Fallback to Pillow for edge-case PPM/image headers
    with Image.open(image_path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def resize_and_normalize(
    rgb_image: np.ndarray,
    target_size: Tuple[int, int] = (64, 64),
) -> np.ndarray:
    """Resize RGB uint8 image to target_size (H, W) and normalize to [0.0, 1.0] float32."""
    height, width = target_size
    resized = cv2.resize(
        rgb_image,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )
    return (resized.astype(np.float32)) / 255.0


def load_and_preprocess_image(
    image_path: Path,
    target_size: Tuple[int, int] = (64, 64),
) -> np.ndarray:
    """Load image from disk, convert to RGB, resize to target_size, normalize to [0, 1]."""
    rgb = decode_rgb_image(image_path)
    return resize_and_normalize(rgb, target_size=target_size)


def cache_resized_png(
    src_path: Path,
    dst_path: Path,
    target_size: Tuple[int, int] = (64, 64),
) -> Tuple[int, int]:
    """Decode src_path, resize to target_size RGB, and save lossless PNG to dst_path.

    Returns (original_width, original_height).
    """
    rgb = decode_rgb_image(src_path)
    orig_h, orig_w = rgb.shape[:2]
    height, width = target_size
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if not dst_path.exists():
        bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(dst_path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise IOError(f"Failed to write cached PNG to {dst_path}")
    return orig_w, orig_h
