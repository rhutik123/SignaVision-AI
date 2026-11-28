"""Lightweight custom CNN architecture for GTSRB classification.

Inspired by Assemlali & Sael (2024), DOI: 10.1016/j.procs.2024.03.283.
Uses 4 convolutional blocks (16 -> 32 -> 64 -> 128 filters, 3x3 kernels),
BatchNormalization, ReLU, MaxPooling2D, Flatten, Dense(512), Dropout(0.5),
and Dense(43, Softmax). The final convolutional layer is explicitly named
'last_conv' for Stage 3 Grad-CAM integration.
"""

from __future__ import annotations

import io
from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

LAST_CONV_LAYER_NAME = "last_conv"


def build_traffic_sign_cnn(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 43,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build and compile the custom CNN for 43-class traffic sign classification."""
    inputs = keras.Input(shape=input_shape, name="input_image")

    # Block 1: 16 filters
    x = layers.Conv2D(16, (3, 3), padding="same", use_bias=False, name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)

    # Block 2: 32 filters
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)

    # Block 3: 64 filters
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(name="relu3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)

    # Block 4: 128 filters (explicitly named for Grad-CAM)
    x = layers.Conv2D(
        128, (3, 3), padding="same", use_bias=False, name=LAST_CONV_LAYER_NAME
    )(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.ReLU(name="relu4")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool4")(x)

    # Classification head
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(512, use_bias=False, name="fc1")(x)
    x = layers.ReLU(name="relu_fc1")(x)
    x = layers.BatchNormalization(name="bn_fc1")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="SignaVision_Custom_CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_summary_text(model: keras.Model) -> str:
    """Capture keras model.summary() output as a string."""
    buf = io.StringIO()
    model.summary(print_fn=lambda line: buf.write(line + "\n"))
    return buf.getvalue()


def get_parameter_counts(model: keras.Model) -> dict[str, int]:
    """Return total, trainable, and non-trainable parameter counts."""
    trainable = int(
        sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    )
    non_trainable = int(
        sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
    )
    return {
        "total_params": trainable + non_trainable,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
    }
