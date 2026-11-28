"""Training history and confusion matrix plots for SignaVision AI."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_training_history(history_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Generate accuracy, loss, and learning-rate charts from training_history.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"] + 1 if "epoch" in history_df.columns else range(1, len(history_df) + 1)
    saved: list[Path] = []

    # 1. Accuracy vs Epochs
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history_df["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    if "val_accuracy" in history_df.columns:
        ax.plot(epochs, history_df["val_accuracy"], label="Validation Accuracy", marker="s", markersize=3)
    ax.set_title("Training and Validation Accuracy vs. Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    acc_path = output_dir / "training_accuracy.png"
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)
    saved.append(acc_path)

    # 2. Loss vs Epochs
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history_df["loss"], label="Train Loss", marker="o", markersize=3)
    if "val_loss" in history_df.columns:
        ax.plot(epochs, history_df["val_loss"], label="Validation Loss", marker="s", markersize=3)
    ax.set_title("Training and Validation Loss vs. Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Categorical Cross-Entropy Loss")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    loss_path = output_dir / "training_loss.png"
    fig.savefig(loss_path, dpi=150)
    plt.close(fig)
    saved.append(loss_path)

    # 3. Learning rate vs Epochs (if recorded)
    lr_col = next((c for c in ("learning_rate", "lr") if c in history_df.columns), None)
    if lr_col:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(epochs, history_df[lr_col], label="Learning Rate", color="#10B981", marker="o", markersize=3)
        ax.set_title("Learning Rate Schedule vs. Epochs")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        lr_path = output_dir / "learning_rate.png"
        fig.savefig(lr_path, dpi=150)
        plt.close(fig)
        saved.append(lr_path)

    return saved


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> Path:
    """Save a 43x43 confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("Official GTSRB Test Set — 43-Class Confusion Matrix", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(cm.shape[0])
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(ticks, fontsize=6, rotation=90)
    ax.set_yticklabels(ticks, fontsize=6)
    ax.set_xlabel("Predicted Class ID")
    ax.set_ylabel("True Class ID")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
