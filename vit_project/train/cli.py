from __future__ import annotations

import argparse

from vit_project.config import load_experiment_config
from vit_project.train.pipeline import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a ViT classifier on CIFAR datasets."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cifar100_vit.yaml",
        help="Path to the experiment YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    run_training(config)
