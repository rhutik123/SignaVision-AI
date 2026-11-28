"""Train the SignaVision AI custom CNN on the prepared GTSRB dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.training.trainer import train_custom_cnn  # noqa: E402


def main() -> int:
    """Run custom CNN training and print summary."""
    settings = get_settings()
    settings.ensure_directories()

    summary = train_custom_cnn(settings)
    print("Training complete:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
