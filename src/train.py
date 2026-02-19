"""
entrypoint for training  drone vs. noise classifier.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Train drone sound detection model")
    parser.add_argument("--config", type=str, default="config/default.yaml", help="Path to YAML config")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV with file_path, label")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    csv_path = Path(args.csv) if args.csv else None

    from .training.trainer import run_training
    best_ckpt = run_training(
        config=config,
        csv_path=csv_path,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"Best checkpoint saved: {best_ckpt}")


if __name__ == "__main__":
    main()
