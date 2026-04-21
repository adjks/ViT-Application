from unittest.mock import patch

import torch
from PIL import Image
from transformers import ViTImageProcessor

from vit_project.data import (
    FLOWERS102_CLASSES,
    DataPipelineConfig,
    ViTWrappedDataset,
    build_flowers102,
    build_flowers102_dataloaders,
)

CHECKPOINT = "google/vit-base-patch16-224-in21k"


class _FakeFlowers:
    def __init__(self, size: int = 16):
        self._items = [
            (Image.new("RGB", (320 + index * 10, 240 + index * 5)), index % 102)
            for index in range(size)
        ]

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]


def test_flowers102_classes_length():
    assert len(FLOWERS102_CLASSES) == 102


def test_flowers102_classes_are_strings():
    assert all(isinstance(name, str) for name in FLOWERS102_CLASSES)


def test_flowers102_known_names():
    assert FLOWERS102_CLASSES[73] == "rose"
    assert FLOWERS102_CLASSES[53] == "sunflower"


def test_build_flowers102_returns_wrapped_dataset(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    with patch("vit_project.data.standard_datasets.Flowers102", return_value=_FakeFlowers(16)):
        dataset = build_flowers102(str(tmp_path), split="train", processor=processor)

    assert isinstance(dataset, ViTWrappedDataset)
    assert dataset.num_classes == 102


def test_build_flowers102_invalid_split(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    try:
        build_flowers102(str(tmp_path), split="invalid", processor=processor)
    except ValueError as exc:
        assert "split" in str(exc)
    else:
        raise AssertionError("expected invalid split to raise")


def test_build_flowers102_val_split(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    with patch("vit_project.data.standard_datasets.Flowers102", return_value=_FakeFlowers(8)):
        dataset = build_flowers102(str(tmp_path), split="val", processor=processor)

    assert len(dataset) == 8


def test_build_flowers102_test_split(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    with patch("vit_project.data.standard_datasets.Flowers102", return_value=_FakeFlowers(6)):
        dataset = build_flowers102(str(tmp_path), split="test", processor=processor)

    assert len(dataset) == 6


def test_build_flowers102_pixel_values_shape(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    with patch("vit_project.data.standard_datasets.Flowers102", return_value=_FakeFlowers(4)):
        dataset = build_flowers102(str(tmp_path), split="train", processor=processor)

    assert dataset[0]["pixel_values"].shape == (3, 224, 224)


def test_build_flowers102_augment_applied(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    called = []

    def track(image):
        called.append(True)
        return image

    with patch("vit_project.data.standard_datasets.Flowers102", return_value=_FakeFlowers(4)):
        dataset = build_flowers102(str(tmp_path), split="train", processor=processor, augment=track)

    _ = dataset[0]
    assert called


def _fake_flowers_pair(train_count=8, val_count=4):
    return _FakeFlowers(train_count), _FakeFlowers(val_count)


def test_flowers102_dataloaders_returns_two_loaders(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_flowers_pair()
    with patch("vit_project.data.standard_datasets.Flowers102", side_effect=[fake_train, fake_eval]):
        config = DataPipelineConfig(batch_size=4, num_classes=102, num_workers=0, drop_last=False)
        train_loader, val_loader = build_flowers102_dataloaders(str(tmp_path), processor, config)

    assert train_loader is not None
    assert val_loader is not None


def test_flowers102_train_batch_shape(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_flowers_pair()
    with patch("vit_project.data.standard_datasets.Flowers102", side_effect=[fake_train, fake_eval]):
        config = DataPipelineConfig(batch_size=4, num_classes=102, use_mixup=False, num_workers=0, drop_last=False)
        train_loader, _ = build_flowers102_dataloaders(str(tmp_path), processor, config)

    batch = next(iter(train_loader))
    assert batch["pixel_values"].shape == (4, 3, 224, 224)
    assert batch["labels"].dtype == torch.int64


def test_flowers102_soft_labels_with_mixup(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_flowers_pair()
    with patch("vit_project.data.standard_datasets.Flowers102", side_effect=[fake_train, fake_eval]):
        config = DataPipelineConfig(batch_size=4, num_classes=102, use_mixup=True, num_workers=0, drop_last=False)
        train_loader, _ = build_flowers102_dataloaders(str(tmp_path), processor, config)

    batch = next(iter(train_loader))
    assert batch["labels"].shape == (4, 102)
    assert torch.allclose(batch["labels"].sum(dim=1), torch.ones(4), atol=1e-5)


def test_flowers102_val_hard_labels(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_flowers_pair()
    with patch("vit_project.data.standard_datasets.Flowers102", side_effect=[fake_train, fake_eval]):
        config = DataPipelineConfig(batch_size=4, num_classes=102, num_workers=0, drop_last=False)
        _, val_loader = build_flowers102_dataloaders(str(tmp_path), processor, config)

    batch = next(iter(val_loader))
    assert batch["labels"].dtype == torch.int64


def test_flowers102_dataloaders_default_config(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_flowers_pair()
    with patch("vit_project.data.standard_datasets.Flowers102", side_effect=[fake_train, fake_eval]):
        train_loader, val_loader = build_flowers102_dataloaders(str(tmp_path), processor)

    assert train_loader is not None
    assert val_loader is not None
