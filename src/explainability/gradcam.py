"""Grad-CAM visual explainability for SignaVision AI custom CNN."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import tensorflow as tf

from src.data.class_names import get_class_name
from src.prediction.image_validator import ImageInput, prepare_model_input
from src.prediction.predictor import TrafficSignPredictor
from src.training.cnn_model import LAST_CONV_LAYER_NAME


class GradCAMExplainer:
    """Computes Grad-CAM heatmaps and overlays for the custom CNN."""

    def __init__(
        self,
        model_or_predictor: TrafficSignPredictor | tf.keras.Model,
        layer_name: str = LAST_CONV_LAYER_NAME,
        target_size: tuple[int, int] = (64, 64),
    ) -> None:
        self.layer_name = layer_name
        self.target_size = target_size
        self._predictor: TrafficSignPredictor | None = None
        self._model: tf.keras.Model | None = None
        self._grad_model: tf.keras.Model | None = None
        self._logits_dense_layer: tf.keras.layers.Dense | None = None

        if isinstance(model_or_predictor, TrafficSignPredictor):
            self._predictor = model_or_predictor
        elif isinstance(model_or_predictor, tf.keras.Model):
            self._model = model_or_predictor
        else:
            raise TypeError(
                "GradCAMExplainer requires a TrafficSignPredictor or tf.keras.Model."
            )

    def _get_model(self) -> tf.keras.Model:
        if self._model is not None:
            return self._model
        assert self._predictor is not None
        if not self._predictor.is_loaded:
            self._predictor.load_model()
        self._model = self._predictor.model
        return self._model

    def _get_grad_model(self) -> tf.keras.Model:
        if self._grad_model is not None:
            return self._grad_model

        model = self._get_model()
        try:
            conv_layer = model.get_layer(self.layer_name)
        except ValueError as exc:
            raise ValueError(
                f"Target convolutional layer '{self.layer_name}' not found in model."
            ) from exc

        if len(conv_layer.output.shape) != 4:
            raise ValueError(
                f"Layer '{self.layer_name}' must have 4D output (B, H, W, C), "
                f"got {conv_layer.output.shape}."
            )

        output_layer = model.layers[-1]
        if (
            isinstance(output_layer, tf.keras.layers.Dense)
            and getattr(output_layer, "activation", None) is tf.keras.activations.softmax
        ):
            self._logits_dense_layer = output_layer
            self._grad_model = tf.keras.Model(
                inputs=model.inputs,
                outputs=[conv_layer.output, output_layer.input, model.output],
            )
        else:
            self._logits_dense_layer = None
            self._grad_model = tf.keras.Model(
                inputs=model.inputs,
                outputs=[conv_layer.output, model.output],
            )
        return self._grad_model

    def explain(
        self,
        image: ImageInput,
        target_class: int | None = None,
        overlay_alpha: float = 0.4,
    ) -> dict[str, Any]:
        """Generate Grad-CAM heatmap and overlay for an input image."""
        orig_rgb, model_tensor = prepare_model_input(
            image, target_size=self.target_size
        )
        orig_h, orig_w = orig_rgb.shape[:2]
        grad_model = self._get_grad_model()

        input_batch = tf.convert_to_tensor(
            np.expand_dims(model_tensor, axis=0), dtype=tf.float32
        )

        with tf.GradientTape() as tape:
            grad_outputs = grad_model(input_batch, training=False)
            if self._logits_dense_layer is not None:
                conv_outputs, penult_features, predictions = grad_outputs
                logits = tf.matmul(penult_features, self._logits_dense_layer.kernel)
                if self._logits_dense_layer.bias is not None:
                    logits = tf.nn.bias_add(logits, self._logits_dense_layer.bias)
            else:
                conv_outputs, predictions = grad_outputs
                logits = predictions

            num_classes = int(predictions.shape[-1])

            if target_class is None:
                class_idx = int(tf.argmax(predictions[0]).numpy())
            else:
                class_idx = int(target_class)
                if class_idx < 0 or class_idx >= num_classes:
                    raise ValueError(
                        f"Invalid target_class {class_idx}; expected 0..{num_classes - 1}."
                    )

            target_logit_tensor = logits[:, class_idx]

        grads = tape.gradient(target_logit_tensor, conv_outputs)
        target_score = float(predictions[0, class_idx].numpy())

        status = "ok"
        if grads is None:
            status = "degenerate_zero_gradients"
            heatmap_small = np.zeros(
                (int(conv_outputs.shape[1]), int(conv_outputs.shape[2])),
                dtype=np.float32,
            )
        else:
            grads_np = grads.numpy()
            if not np.all(np.isfinite(grads_np)):
                status = "degenerate_nan_gradients"
                heatmap_small = np.zeros(
                    (int(conv_outputs.shape[1]), int(conv_outputs.shape[2])),
                    dtype=np.float32,
                )
            else:
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                conv_map = conv_outputs[0]
                weighted_map = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
                wm_np = weighted_map.numpy().astype(np.float32)
                relu_map = np.maximum(wm_np, 0.0)

                max_val = float(np.max(relu_map)) if relu_map.size > 0 else 0.0
                if max_val > 1e-12:
                    heatmap_small = relu_map / max_val
                elif float(np.max(np.abs(grads_np))) > 1e-12 and wm_np.size > 0 and float(np.ptp(wm_np)) > 1e-12:
                    # Pre-BN/ReLU conv layers (e.g. last_conv) can yield negative weighted maps;
                    # preserve spatial attribution ranking via safe min-max normalization.
                    wm_min = float(np.min(wm_np))
                    heatmap_small = (wm_np - wm_min) / float(np.ptp(wm_np))
                else:
                    status = "degenerate_zero_gradients"
                    heatmap_small = np.zeros_like(relu_map, dtype=np.float32)

        raw_heatmap = cv2.resize(
            heatmap_small,
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )
        raw_heatmap = np.clip(raw_heatmap, 0.0, 1.0).astype(np.float32)

        heatmap_uint8 = np.uint8(np.round(raw_heatmap * 255.0))
        colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

        alpha = float(np.clip(overlay_alpha, 0.0, 1.0))
        overlay = cv2.addWeighted(
            orig_rgb, 1.0 - alpha, colored_rgb, alpha, 0.0
        )

        return {
            "original_image": orig_rgb,
            "raw_heatmap": raw_heatmap,
            "colored_heatmap": colored_rgb,
            "overlay_image": overlay,
            "target_class_id": class_idx,
            "target_class_name": get_class_name(class_idx),
            "target_score": round(target_score, 6),
            "layer_name": self.layer_name,
            "status": status,
            "interpretation_note": (
                "Grad-CAM highlights spatial regions that most influenced the target "
                "class score; it is an approximate visual attribution, not a complete "
                "causal explanation or guarantee of correctness."
            ),
        }
