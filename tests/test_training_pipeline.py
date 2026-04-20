import json
import numpy as np
import pytest
import torch
from PIL import Image
from pathlib import Path
from uuid import uuid4

from config import load_experiment_config
from train import (
    SimpleImageProcessor,
    TorchVisionImageClassificationDataset,
    build_datasets,
    build_image_transform,
    build_label_mappings,
    build_model_from_config,
    build_processor_from_config,
    build_training_arguments,
    compute_metrics,
    maybe_limit_dataset,
    parse_args,
    run_training,
    save_metrics,
)
from vit_project.train import (
    SimpleImageProcessor as package_simple_image_processor,
    TorchVisionImageClassificationDataset as package_torchvision_image_classification_dataset,
    build_datasets as package_build_datasets,
    build_image_transform as package_build_image_transform,
    build_label_mappings as package_build_label_mappings,
    build_model_from_config as package_build_model_from_config,
    build_processor_from_config as package_build_processor_from_config,
    build_training_arguments as package_build_training_arguments,
    maybe_limit_dataset as package_maybe_limit_dataset,
    parse_args as package_parse_args,
    run_training as package_run_training,
)
from vit_project.eval import save_metrics as package_save_metrics
from vit_project.eval import compute_metrics as package_compute_metrics


def test_root_train_exports_match_package_api():
    assert SimpleImageProcessor is package_simple_image_processor
    assert TorchVisionImageClassificationDataset is package_torchvision_image_classification_dataset
    assert build_datasets is package_build_datasets
    assert build_image_transform is package_build_image_transform
    assert build_label_mappings is package_build_label_mappings
    assert build_model_from_config is package_build_model_from_config
    assert build_processor_from_config is package_build_processor_from_config
    assert build_training_arguments is package_build_training_arguments
    assert compute_metrics is package_compute_metrics
    assert maybe_limit_dataset is package_maybe_limit_dataset
    assert parse_args is package_parse_args
    assert run_training is package_run_training
    assert save_metrics is package_save_metrics


@pytest.mark.parametrize(
    ("config_path", "expected_output_dir"),
    [
        ("configs/cifar100_vit.yaml", "./artifacts/train/cifar100_vit"),
        ("configs/cifar10_vit.yaml", "./artifacts/train/cifar10_vit"),
    ],
)
def test_yaml_configs_use_artifact_paths(config_path, expected_output_dir):
    config = load_experiment_config(config_path)

    assert config.data.data_dir == "./artifacts/data"
    assert config.training.output_dir == expected_output_dir


def test_local_debug_yaml_uses_smaller_artifact_defaults():
    config = load_experiment_config("configs/cifar10_vit_local_debug.yaml")

    assert config.data.data_dir == "./artifacts/data"
    assert config.data.batch_size == 4
    assert config.data.eval_batch_size == 4
    assert config.data.download is True
    assert config.data.max_train_samples == 16
    assert config.data.max_eval_samples == 8
    assert config.training.output_dir == "./artifacts/train/cifar10_vit_local_debug"
    assert config.training.num_train_epochs == 1
    assert config.training.save_strategy == "no"
    assert config.training.load_best_model_at_end is False


def test_load_experiment_config_reads_nested_yaml():
    config = load_experiment_config("configs/cifar100_vit.yaml")

    assert config.data.dataset_name == "cifar100"
    assert config.model.num_classes == 100
    assert config.model.use_pretrained is True
    assert config.data.batch_size == 16
    assert config.training.learning_rate == 0.00002
    assert config.training.num_train_epochs == 3


def test_build_model_from_non_pretrained_config_produces_expected_logits_shape():
    config = load_experiment_config(
        {
            "model": {
                "checkpoint": "google/vit-base-patch16-224-in21k",
                "num_classes": 10,
                "use_pretrained": False,
                "image_size": 32,
                "patch_size": 16,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            "data": {"dataset_name": "cifar10", "batch_size": 4},
            "training": {"num_train_epochs": 1},
        }
    )

    model = build_model_from_config(config)
    pixel_values = torch.randn(2, 3, 32, 32)

    outputs = model(pixel_values=pixel_values)

    assert outputs.logits.shape == (2, 10)


def test_build_label_mappings_creates_consistent_bidirectional_lookup():
    class_names = ["apple", "bear", "cat"]

    id2label, label2id = build_label_mappings(class_names)

    assert id2label == {0: "apple", 1: "bear", 2: "cat"}
    assert label2id == {"apple": 0, "bear": 1, "cat": 2}


def test_compute_metrics_returns_accuracy_and_macro_f1():
    logits = np.array(
        [
            [4.0, 1.0, 0.2],
            [0.2, 3.0, 0.5],
            [0.1, 0.4, 2.2],
            [2.0, 1.5, 0.4],
        ]
    )
    labels = np.array([0, 1, 2, 1])

    metrics = compute_metrics((logits, labels))

    assert metrics["accuracy"] == 0.75
    assert round(metrics["macro_f1"], 4) == 0.7778


def test_build_image_transform_returns_processor_pixel_values():
    class DummyProcessor:
        def __call__(self, image, return_tensors="pt"):
            assert return_tensors == "pt"
            assert image.size == (32, 32)
            return {"pixel_values": torch.ones(1, 3, 32, 32)}

    transform = build_image_transform(DummyProcessor())
    image = Image.new("RGB", (32, 32), color="white")

    pixel_values = transform(image)

    assert pixel_values.shape == (3, 32, 32)
    assert torch.all(pixel_values == 1)


def test_build_training_arguments_uses_artifact_output_dir():
    config = load_experiment_config({"training": {}})

    training_args = build_training_arguments(config)

    assert training_args.output_dir == "./artifacts/train/cifar100_vit"


def test_parse_args_defaults_to_root_config_path(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train.py"])

    args = parse_args()

    assert args.config == "configs/cifar100_vit.yaml"


def test_save_metrics_writes_into_artifact_directory():
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = repo_root / "artifacts" / ".tmp_training_pipeline" / uuid4().hex / "train" / "run-1"

    metrics = {"accuracy": 0.5}
    metrics_path = save_metrics(metrics, output_dir)

    assert metrics_path == output_dir / "eval_metrics.json"
    assert metrics_path.exists()
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == metrics
