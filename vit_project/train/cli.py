from __future__ import annotations

import argparse
from pathlib import Path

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


def resolve_config_path(config_path: str) -> str:
    candidate = Path(config_path)
    if candidate.exists():
        return str(candidate)

    repo_root = Path(__file__).resolve().parents[2]
    repo_relative_candidate = repo_root / config_path
    if repo_relative_candidate.exists():
        return str(repo_relative_candidate)

    return config_path


def main() -> None:
    args = parse_args()
    config = load_experiment_config(resolve_config_path(args.config))
    run_training(config)
