"""Command-line entry point for one model/resolution baseline experiment."""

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--size", required=True, type=int, choices=SUPPORTED_RESOLUTIONS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--epochs", type=int, help="Override configured epoch count.")
    parser.add_argument("--batch-size", type=int, help="Override configured batch size.")
    parser.add_argument("--learning-rate", type=float, help="Override this model's configured learning rate.")
    parser.add_argument("--seed", type=int, help="Override configured random seed.")
    parser.add_argument("--num-workers", type=int, help="Override configured DataLoader workers.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Override configured device.")
    parser.add_argument("--run-label", default="baseline", help="Output group name (default: baseline).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configuration = load_config(args.config)
    train_experiment(
        args.model,
        args.size,
        configuration,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        num_workers=args.num_workers,
        device_name=args.device,
        run_label=args.run_label,
    )


if __name__ == "__main__":
    main()

