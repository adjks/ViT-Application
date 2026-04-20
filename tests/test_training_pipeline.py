import torch
import numpy as np
from PIL import Image

from config import load_experiment_config
from train import (
    build_image_transform,
    build_label_mappings,
    build_model_from_config,
    compute_metrics,
)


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
