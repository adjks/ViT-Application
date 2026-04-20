from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from vit_project.config import load_experiment_config
from vit_project.train import (
    build_image_transform,
    build_label_mappings,
    build_model_from_config,
    build_training_arguments,
    main,
    maybe_limit_dataset,
    parse_args,
    run_training,
)


def test_parse_args_uses_existing_default_config_path(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train.py"])

    args = parse_args()

    assert args.config == "configs/cifar100_vit.yaml"


def test_main_resolves_default_config_outside_repo_root(monkeypatch):
    captured = {}
    repo_root = Path(__file__).resolve().parents[1]

    monkeypatch.setattr("sys.argv", ["train.py"])
    monkeypatch.chdir(repo_root / "vit_project")
    monkeypatch.setattr(
        "vit_project.train.cli.run_training",
        lambda config: captured.setdefault("config", config),
    )

    main()

    assert captured["config"].data.dataset_name == "cifar100"


def test_build_training_arguments_uses_artifact_output_dir():
    config = load_experiment_config({"training": {}})

    training_args = build_training_arguments(config)

    assert training_args.output_dir == "./artifacts/train/cifar100_vit"


def test_build_label_mappings_returns_bidirectional_lookup():
    id2label, label2id = build_label_mappings(["apple", "bear", "cat"])

    assert id2label == {0: "apple", 1: "bear", 2: "cat"}
    assert label2id == {"apple": 0, "bear": 1, "cat": 2}


def test_maybe_limit_dataset_rejects_negative_max_samples():
    dataset = TensorDataset(torch.arange(3))

    with pytest.raises(ValueError, match="max_samples"):
        maybe_limit_dataset(dataset, -1)


def test_run_training_preserves_caller_config_num_classes(monkeypatch):
    config = load_experiment_config(
        {
            "model": {
                "checkpoint": "google/vit-base-patch16-224-in21k",
                "num_classes": 100,
                "use_pretrained": False,
                "image_size": 32,
                "patch_size": 16,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            "data": {"dataset_name": "cifar10", "batch_size": 4},
            "training": {"output_dir": "./artifacts/train/test_run_training"},
        }
    )
    observed = {}

    monkeypatch.setattr("vit_project.train.pipeline.build_processor_from_config", lambda cfg: object())
    monkeypatch.setattr(
        "vit_project.train.pipeline.build_datasets",
        lambda cfg, processor: ([], [], ["apple", "bear", "cat"]),
    )

    def fake_build_model_from_config(runtime_config, id2label=None, label2id=None):
        observed["num_classes"] = runtime_config.model.num_classes
        observed["id2label"] = id2label
        observed["label2id"] = label2id
        return object()

    class DummyTrainer:
        def __init__(self, **kwargs):
            observed["trainer_kwargs"] = kwargs

        def train(self):
            return None

        def evaluate(self):
            return {"accuracy": 1.0}

        def save_model(self, output_dir):
            observed["save_model_output_dir"] = output_dir

    monkeypatch.setattr("vit_project.train.pipeline.build_model_from_config", fake_build_model_from_config)
    monkeypatch.setattr("vit_project.train.pipeline.build_training_arguments", lambda cfg: object())
    monkeypatch.setattr(
        "vit_project.train.pipeline.save_metrics",
        lambda metrics, output_dir: Path(output_dir) / "eval_metrics.json",
    )
    monkeypatch.setattr("vit_project.train.pipeline.Trainer", DummyTrainer)

    metrics = run_training(config)

    assert metrics == {"accuracy": 1.0}
    assert observed["num_classes"] == 3
    assert observed["id2label"] == {0: "apple", 1: "bear", 2: "cat"}
    assert observed["label2id"] == {"apple": 0, "bear": 1, "cat": 2}
    assert observed["save_model_output_dir"] == "./artifacts/train/test_run_training"
    assert config.model.num_classes == 100
