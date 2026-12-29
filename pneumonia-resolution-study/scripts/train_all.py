"""Run all six clean-image baseline experiments sequentially."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import (
    DEFAULT_CONFIG,
    SUPPORTED_MODELS,
    SUPPORTED_RESOLUTIONS,
    load_config,
    train_experiment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--epochs", type=int, help="Override configured epoch count for every run.")
    parser.add_argument("--batch-size", type=int, help="Override configured batch size.")
    parser.add_argument("--seed", type=int, help="Override configured random seed.")
    parser.add_argument("--num-workers", type=int, help="Override DataLoader workers.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Override configured device.")
    parser.add_argument("--run-label", default="baseline", help="Output group name (default: baseline).")
    args = parser.parse_args()
    configuration = load_config(args.config)

    results = []
    for model_name in SUPPORTED_MODELS:
        for resolution in SUPPORTED_RESOLUTIONS:
            print(f"\n===== {model_name} at {resolution}x{resolution} =====", flush=True)
            results.append(
                train_experiment(
                    model_name,
                    resolution,
                    configuration,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    num_workers=args.num_workers,
                    device_name=args.device,
                    run_label=args.run_label,
                )
            )
    print("\nAll six baseline experiments finished sequentially:")
    for result in results:
        print(
            f"{result['model']} {result['resolution']}x{result['resolution']}: "
            f"best val accuracy={result['best_validation_accuracy']}, "
            f"checkpoint={result['checkpoint_path']}"
        )


if __name__ == "__main__":
    main()

