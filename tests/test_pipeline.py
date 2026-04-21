from unittest.mock import MagicMock

import torch
from PIL import Image
from transformers import ViTImageProcessor

from vit_project.data import DataPipelineConfig, build_dataloaders
from vit_project.data.pipeline import _image_size_from_processor

CHECKPOINT = "google/vit-base-patch16-224-in21k"


def _make_image_folder(root):
    for split in ("train", "val"):
        for cls in ("cat", "dog"):
            cls_dir = root / split / cls
            cls_dir.mkdir(parents=True)
            for index in range(4):
                Image.new("RGB", (64, 64), color=(index * 60, 80, 120)).save(cls_dir / f"{index}.jpg")


def test_image_size_from_processor_dict_height():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)

    assert _image_size_from_processor(processor) == 224


def test_image_size_from_processor_dict_shortest_edge():
    processor = MagicMock()
    processor.size = {"shortest_edge": 384}

    assert _image_size_from_processor(processor) == 384


def test_image_size_from_processor_int():
    processor = MagicMock()
    processor.size = 512

    assert _image_size_from_processor(processor) == 512


def test_image_size_from_processor_missing():
    processor = MagicMock(spec=[])

    assert _image_size_from_processor(processor) == 224


def test_config_defaults():
    config = DataPipelineConfig()

    assert config.batch_size == 32
    assert config.use_mixup is True
    assert config.mixup_alpha == 0.2


def test_config_override():
    config = DataPipelineConfig(batch_size=16, num_classes=10, use_mixup=False)

    assert config.batch_size == 16
    assert config.num_classes == 10
    assert config.use_mixup is False


def test_build_dataloaders_returns_two_loaders(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_image_folder(tmp_path)
    config = DataPipelineConfig(batch_size=4, num_classes=2, num_workers=0)

    train_loader, val_loader = build_dataloaders(tmp_path / "train", tmp_path / "val", processor, config)

    assert train_loader is not None
    assert val_loader is not None


def test_train_loader_dataset_length(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_image_folder(tmp_path)
    config = DataPipelineConfig(batch_size=4, num_classes=2, num_workers=0)

    train_loader, _ = build_dataloaders(tmp_path / "train", tmp_path / "val", processor, config)

    assert len(train_loader.dataset) == 8


def test_val_loader_dataset_length(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_image_folder(tmp_path)
    config = DataPipelineConfig(batch_size=4, num_classes=2, num_workers=0)

    _, val_loader = build_dataloaders(tmp_path / "train", tmp_path / "val", processor, config)

    assert len(val_loader.dataset) == 8


def test_train_batch_pixel_values_shape_with_mixup(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_image_folder(tmp_path)
    config = DataPipelineConfig(batch_size=4, num_classes=2, use_mixup=True, num_workers=0, drop_last=False)

    train_loader, _ = build_dataloaders(tmp_path / "train", tmp_path / "val", processor, config)
    batch = next(iter(train_loader))

    assert batch["pixel_values"].shape == (4, 3, 224, 224)


def test_train_batch_labels_are_soft_with_mixup(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_image_folder(tmp_path)
    config = DataPipelineConfig(batch_size=4, num_classes=2, use_mixup=True, num_workers=0, drop_last=False)

    train_loader, _ = build_dataloaders(tmp_path / "train", tmp_path / "val", processor, config)
    batch = next(iter(train_loader))

    assert batch["labels"].shape == (4, 2)
    assert torch.allclose(batch["labels"].sum(dim=1), torch.ones(4), atol=1e-5)


def test_val_batch_labels_are_hard_integers(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_image_folder(tmp_path)
    config = DataPipelineConfig(batch_size=4, num_classes=2, num_workers=0)

    _, val_loader = build_dataloaders(tmp_path / "train", tmp_path / "val", processor, config)
    batch = next(iter(val_loader))

    assert batch["labels"].dtype == torch.int64


def test_train_batch_labels_are_hard_without_mixup(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_image_folder(tmp_path)
    config = DataPipelineConfig(batch_size=4, num_classes=2, use_mixup=False, num_workers=0, drop_last=False)

    train_loader, _ = build_dataloaders(tmp_path / "train", tmp_path / "val", processor, config)
    batch = next(iter(train_loader))

    assert batch["labels"].dtype == torch.int64


def test_default_config_is_used_when_none(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_image_folder(tmp_path)

    train_loader, val_loader = build_dataloaders(tmp_path / "train", tmp_path / "val", processor)

    assert train_loader is not None
    assert val_loader is not None
