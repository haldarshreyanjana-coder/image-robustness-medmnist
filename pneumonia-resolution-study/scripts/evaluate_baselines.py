"""Evaluate the six saved baseline checkpoints once on official test splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import DEFAULT_OUTPUT_DIR, evaluate_all
from src.train import DEFAULT_CONFIG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    results = evaluate_all(args.config, args.output_dir)
    print(f"\nEvaluation summary: {args.output_dir / 'test_metrics.csv'}")
    for result in results:
        print(
            f"{result['model']} {result['resolution']}x{result['resolution']}: "
            f"balanced accuracy={result['balanced_accuracy']:.4f}, "
            f"ROC-AUC={result['roc_auc_pneumonia_probability']:.4f}"
        )


if __name__ == "__main__":
    main()

