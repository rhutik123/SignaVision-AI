"""Moderate, orientation-preserving data augmentation for GTSRB training.

Applies small rotations, translations, zoom, and minor brightness/contrast
adjustments inside a Keras Sequential layer or tf.data map function.
Horizontal and vertical flips are strictly excluded to preserve traffic sign
directional semantics.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_augmentation_layer(seed: int = 42) -> keras.Sequential:
    """Create an orientation-preserving Keras augmentation pipeline."""
    return keras.Sequential(
        [
            layers.RandomRotation(
                factor=0.04,  # ~ +/- 14.4 degrees
                fill_mode="nearest",
                seed=seed,
            ),
            layers.RandomTranslation(
                height_factor=0.08,
                width_factor=0.08,
                fill_mode="nearest",
                seed=seed + 1,
            ),
            layers.RandomZoom(
                height_factor=(-0.08, 0.08),
                width_factor=(-0.08, 0.08),
                fill_mode="nearest",
                seed=seed + 2,
            ),
            layers.RandomContrast(
                factor=0.10,
                seed=seed + 3,
            ),
        ],
        name="gtsrb_training_augmentation",
    )


def apply_training_augmentation(
    image: tf.Tensor,
    augmentation_layer: keras.Sequential,
) -> tf.Tensor:
    """Apply geometric/contrast augmentation + minor brightness jitter to [0, 1] image."""
    aug = augmentation_layer(image, training=True)
    aug = tf.image.random_brightness(aug, max_delta=0.08)
    return tf.clip_by_value(aug, 0.0, 1.0)
