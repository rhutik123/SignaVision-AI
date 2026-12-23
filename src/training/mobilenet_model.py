"""MobileNetV2 architecture builder and preprocessing for fair GTSRB benchmarking.

Uses the same shared RGB [0, 1] float32 data-loading contract as the custom CNN,
while explicitly applying MobileNetV2's required [-1, 1] input scaling.
"""

from __future__ import annotations

from typing import Literal, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

FineTuneMode = Literal["frozen", "partial", "full"]


def preprocess_for_mobilenetv2(images_unit_float: np.ndarray) -> np.ndarray:
    """Convert [0.0, 1.0] RGB float32 images to MobileNetV2 [-1.0, 1.0] range."""
    arr = np.asarray(images_unit_float, dtype=np.float32)
    return (arr * 2.0) - 1.0


def build_mobilenetv2_model(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 43,
    weights: str | None = "imagenet",
    fine_tune_mode: FineTuneMode = "frozen",
    fine_tune_at: int | None = None,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.3,
    alpha: float = 1.0,
) -> keras.Model:
    """Build and compile a MobileNetV2 classifier with a 43-class softmax head.

    Args:
        input_shape: Input image shape (H, W, C). Note MobileNetV2 ImageNet weights
            require H, W >= 32; 64x64 is supported.
        num_classes: Number of target traffic sign classes (default 43 for GTSRB).
        weights: ``"imagenet"`` for transfer learning or ``None`` for from scratch.
        fine_tune_mode: One of ``"frozen"``, ``"partial"``, or ``"full"``.
        fine_tune_at: Layer index inside the backbone to unfreeze from when
            ``fine_tune_mode="partial"`` (defaults to the last 30% of layers).
        learning_rate: Adam optimizer learning rate.
        dropout_rate: Dropout rate before the final Dense layer.
        alpha: MobileNetV2 width multiplier.
    """
    if fine_tune_mode not in {"frozen", "partial", "full"}:
        raise ValueError(
            f"Invalid fine_tune_mode '{fine_tune_mode}'. "
            "Expected one of: 'frozen', 'partial', 'full'."
        )

    inputs = keras.Input(shape=input_shape, name="input_image")
    # Input is expected in [0, 1] RGB float32; convert explicitly to [-1, 1].
    scaled = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenetv2_rescale")(inputs)

    backbone = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
        alpha=alpha,
        pooling=None,
    )

    if fine_tune_mode == "frozen":
        backbone.trainable = False
    elif fine_tune_mode == "partial":
        backbone.trainable = True
        split_idx = (
            int(fine_tune_at)
            if fine_tune_at is not None
            else int(len(backbone.layers) * 0.7)
        )
        split_idx = max(0, min(split_idx, len(backbone.layers)))
        for layer in backbone.layers[:split_idx]:
            layer.trainable = False
        for layer in backbone.layers[split_idx:]:
            # Keep BatchNormalization frozen during partial fine-tuning to preserve
            # ImageNet moving statistics and prevent train/val divergence.
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True
    else:
        backbone.trainable = True

    # Let Keras respect per-layer trainable flags; passing training=True forces
    # frozen BatchNormalization layers to ignore their learned moving statistics.
    x = backbone(scaled, training=False) if fine_tune_mode == "frozen" else backbone(scaled)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    init_tag = "imagenet" if weights == "imagenet" else "scratch"
    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=f"SignaVision_MobileNetV2_{init_tag}_{fine_tune_mode}",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_mobilenetv2_last_conv_layer_name(model: keras.Model) -> str:
    """Return the name of the last convolutional activation layer for Grad-CAM."""
    for layer in reversed(model.layers):
        if isinstance(layer, keras.Model):
            for sub_layer in reversed(layer.layers):
                if sub_layer.name == "out_relu" or isinstance(
                    sub_layer, (layers.Conv2D, layers.DepthwiseConv2D)
                ):
                    return f"{layer.name}/{sub_layer.name}"
        if layer.name == "out_relu" or isinstance(
            layer, (layers.Conv2D, layers.DepthwiseConv2D)
        ):
            return layer.name
    raise ValueError("Could not locate a convolutional layer for Grad-CAM.")


def get_mobilenetv2_config_dict(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 43,
    weights: str | None = "imagenet",
    fine_tune_mode: FineTuneMode = "frozen",
    fine_tune_at: int | None = None,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.3,
    alpha: float = 1.0,
) -> dict[str, object]:
    """Return a JSON-serializable configuration manifest for reproducibility."""
    return {
        "architecture": "MobileNetV2",
        "input_shape": list(input_shape),
        "num_classes": num_classes,
        "weights": weights,
        "fine_tune_mode": fine_tune_mode,
        "fine_tune_at": fine_tune_at,
        "learning_rate": learning_rate,
        "dropout_rate": dropout_rate,
        "alpha": alpha,
        "input_contract": "rgb_float32_0_to_1",
        "model_specific_normalization": "rescaling_2x_minus_1_to_neg1_pos1",
    }
