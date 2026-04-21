from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
import torch.nn.functional as F

from vit_project.config import load_experiment_config
from vit_project.train.datasets import build_training_data
from vit_project.train.pipeline import SoftTargetViTTrainer


def test_build_training_data_uses_mixup_collator_for_cifar10(monkeypatch):
    config = load_experiment_config(
        {
            "data": {
                "dataset_name": "cifar10",
                "batch_size": 4,
                "num_workers": 0,
                "use_mixup": True,
                "mixup_alpha": 0.4,
            }
        }
    )
    train_dataset = object()
    eval_dataset = object()

    def fake_build_cifar10(root, train, processor, augment=None, download=True):
        if train:
            assert augment is not None
            return train_dataset
        assert augment is None
        return eval_dataset

    monkeypatch.setattr("vit_project.train.datasets.build_cifar10", fake_build_cifar10)
    monkeypatch.setattr("vit_project.train.datasets.build_train_augment", lambda **kwargs: "augment")

    processor = SimpleNamespace(size={"height": 224, "width": 224})
    built_train, built_eval, class_names, collator = build_training_data(config, processor)

    assert built_train is train_dataset
    assert built_eval is eval_dataset
    assert class_names[0] == "airplane"
    assert collator.num_classes == 10
    assert collator.alpha == 0.4


def test_build_training_data_respects_fine_tune_size(monkeypatch):
    config = load_experiment_config(
        {
            "data": {
                "dataset_name": "cifar10",
                "fine_tune_size": 384,
            }
        }
    )
    resized_processor = object()
    train_processors = []

    monkeypatch.setattr(
        "vit_project.train.datasets.configure_processor_for_finetuning",
        lambda processor, size: resized_processor,
    )
    monkeypatch.setattr("vit_project.train.datasets.build_train_augment", lambda **kwargs: "augment")

    def fake_build_cifar10(root, train, processor, augment=None, download=True):
        train_processors.append(processor)
        return object()

    monkeypatch.setattr("vit_project.train.datasets.build_cifar10", fake_build_cifar10)

    processor = SimpleNamespace(size={"height": 224, "width": 224})
    build_training_data(config, processor)

    assert train_processors == [resized_processor, resized_processor]


def test_soft_target_vit_trainer_uses_soft_cross_entropy():
    class DummyModel(torch.nn.Module):
        def forward(self, pixel_values, labels=None, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float32))

    trainer = SoftTargetViTTrainer(model=DummyModel())
    inputs = {
        "pixel_values": torch.randn(2, 3, 32, 32),
        "labels": torch.tensor([[0.7, 0.3], [0.2, 0.8]], dtype=torch.float32),
    }

    loss = trainer.compute_loss(trainer.model, inputs)
    expected = -(inputs["labels"] * F.log_softmax(torch.tensor([[2.0, 0.0], [0.0, 2.0]]), dim=-1)).sum(dim=-1).mean()

    assert torch.allclose(loss, expected)


def test_soft_target_vit_trainer_passes_interpolation_flag():
    captured = {}

    class DummyModel(torch.nn.Module):
        def forward(self, pixel_values, labels=None, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(logits=torch.randn(2, 3))

    trainer = SoftTargetViTTrainer(model=DummyModel(), interpolate_pos_encoding=True)
    inputs = {
        "pixel_values": torch.randn(2, 3, 64, 64),
        "labels": torch.tensor([0, 1]),
    }

    _ = trainer.compute_loss(trainer.model, inputs)

    assert captured["interpolate_pos_encoding"] is True
