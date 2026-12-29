"""Verify corruption behavior or explicitly run all 120 robustness conditions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corruptions import DEFAULT_CORRUPTION_CONFIG
from src.evaluate_robustness import (
    FULL_OUTPUT_DIR,
    SMOKE_OUTPUT_DIR,
    run_full_evaluation,
    run_smoke_test,
)
from src.train import DEFAULT_CONFIG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true", help="Run invariants and a small six-checkpoint smoke test.")
    mode.add_argument("--full", action="store_true", help="Run all 120 model/corruption/severity conditions.")
    parser.add_argument("--baseline-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--corruption-config", type=Path, default=DEFAULT_CORRUPTION_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.smoke_test:
        output = args.output_dir or SMOKE_OUTPUT_DIR
        result = run_smoke_test(args.baseline_config, args.corruption_config, output)
        print(f"Smoke test passed for {result['checkpoint_count']} checkpoints.")
        print(f"Smoke metrics: {result['metrics_path']}")
        print(f"Visual comparison: {result['visual_path']}")
    else:
        output = args.output_dir or FULL_OUTPUT_DIR
        metrics_path = run_full_evaluation(args.baseline_config, args.corruption_config, output)
        print(f"Full corruption metrics: {metrics_path}")


if __name__ == "__main__":
    main()

