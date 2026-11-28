"""Input image validation and RGB standardization for SignaVision AI."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.preprocessing.image_processor import decode_rgb_image, resize_and_normalize

SUPPORTED_IMAGE_EXTENSIONS = {".ppm", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MAX_IMAGE_DIMENSION = 8192
MAX_TOTAL_PIXELS = 50_000_000

ImageInput = Union[str, Path, Image.Image, np.ndarray]


def validate_and_to_rgb_uint8(image_input: ImageInput) -> np.ndarray:
    """Validate an image (path, PIL Image, or ndarray) and return (H, W, 3) uint8 RGB."""
    if image_input is None:
        raise ValueError("Input image cannot be None.")

    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not str(image_input).strip():
            raise ValueError("Input image path cannot be empty.")
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Image file is empty (0 bytes): {path}")
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image format '{suffix}'. "
                f"Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            )
        try:
            rgb = decode_rgb_image(path)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Corrupted or unreadable image file '{path}': {exc}") from exc

    elif isinstance(image_input, Image.Image):
        if image_input.width == 0 or image_input.height == 0:
            raise ValueError("Input PIL image has zero width or height.")
        _check_dimensions(image_input.height, image_input.width)
        rgb = np.asarray(image_input.convert("RGB"), dtype=np.uint8)

    elif isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.size == 0:
            raise ValueError("Input numpy image array is empty.")
        if not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"Unsupported numpy array dtype: {arr.dtype}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input numpy image contains NaN or Inf values.")

        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3:
            channels = arr.shape[2]
            if channels == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif channels == 3:
                pass
            elif channels == 4:
                arr = arr[:, :, :3]
            else:
                raise ValueError(
                    f"Unsupported channel count {channels}; expected 1, 3, or 4."
                )
        else:
            raise ValueError(
                f"Unsupported array dimensions {arr.ndim}D; expected 2D or 3D (H, W[, C])."
            )

        _check_dimensions(arr.shape[0], arr.shape[1])

        if np.issubdtype(arr.dtype, np.floating):
            max_val = float(np.max(arr))
            min_val = float(np.min(arr))
            if min_val < 0.0:
                raise ValueError("Floating-point image array contains negative values.")
            if max_val <= 1.0:
                rgb = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            else:
                rgb = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        else:
            rgb = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        raise TypeError(
            f"Unsupported image input type: {type(image_input).__name__}. "
            "Expected str, Path, PIL.Image.Image, or numpy.ndarray."
        )

    _check_dimensions(rgb.shape[0], rgb.shape[1])
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _check_dimensions(height: int, width: int) -> None:
    """Validate image height, width, and total pixel budget."""
    if height < 1 or width < 1:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    if height > MAX_IMAGE_DIMENSION or width > MAX_IMAGE_DIMENSION:
        raise ValueError(
            f"Image dimensions {width}x{height} exceed maximum allowed "
            f"{MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}."
        )
    if height * width > MAX_TOTAL_PIXELS:
        raise ValueError(
            f"Image pixel count ({height * width}) exceeds limit ({MAX_TOTAL_PIXELS})."
        )


def prepare_model_input(
    image_input: ImageInput,
    target_size: Tuple[int, int] = (64, 64),
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate input image and return (rgb_uint8, preprocessed_float32_64x64x3).

    Uses resize_and_normalize from src.preprocessing.image_processor so inference
    preprocessing matches Stage 2 training preprocessing identically.
    """
    rgb_uint8 = validate_and_to_rgb_uint8(image_input)
    model_tensor = resize_and_normalize(rgb_uint8, target_size=target_size)
    return rgb_uint8, model_tensor
