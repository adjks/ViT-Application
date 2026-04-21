from unittest.mock import MagicMock, patch

import torch
from PIL import Image
from transformers import ViTImageProcessor

from vit_project.data import (
    CIFAR10_CLASSES,
    CIFAR100_CLASSES,
    DataPipelineConfig,
    ViTWrappedDataset,
    build_cifar10,
    build_cifar10_dataloaders,
    build_cifar100,
    build_cifar100_dataloaders,
    build_train_augment,
)

CHECKPOINT = "google/vit-base-patch16-224-in21k"


class _FakeCIFAR:
    def __init__(self, size: int = 20, num_classes: int = 10):
        self._items = [
            (Image.new("RGB", (32, 32), color=(index * 10 % 255, 80, 120)), index % num_classes)
            for index in range(size)
        ]

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]


def test_cifar10_classes_length():
    assert len(CIFAR10_CLASSES) == 10


def test_cifar100_classes_length():
    assert len(CIFAR100_CLASSES) == 100


def test_cifar10_classes_are_strings():
    assert all(isinstance(name, str) for name in CIFAR10_CLASSES)


def test_wrapped_dataset_length():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    dataset = ViTWrappedDataset(_FakeCIFAR(20, 10), processor)

    assert len(dataset) == 20


def test_wrapped_dataset_pixel_values_shape():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    dataset = ViTWrappedDataset(_FakeCIFAR(4, 10), processor)
    item = dataset[0]

    assert item["pixel_values"].shape == (3, 224, 224)
    assert item["pixel_values"].dtype == torch.float32


def test_wrapped_dataset_label_present():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    dataset = ViTWrappedDataset(_FakeCIFAR(4, 10), processor)

    assert "labels" in dataset[0]


def test_wrapped_dataset_no_label():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    dataset = ViTWrappedDataset(_FakeCIFAR(4, 10), processor, return_labels=False)

    assert "labels" not in dataset[0]


def test_wrapped_dataset_augment_called():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    called = []

    def track(image):
        called.append(True)
        return image

    dataset = ViTWrappedDataset(_FakeCIFAR(4, 10), processor, augment=track)
    _ = dataset[0]

    assert called


def test_wrapped_dataset_num_classes_from_class_names():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    dataset = ViTWrappedDataset(_FakeCIFAR(20, 10), processor, class_names=CIFAR10_CLASSES)

    assert dataset.num_classes == 10


def test_wrapped_dataset_num_classes_fallback():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    dataset = ViTWrappedDataset(_FakeCIFAR(20, 10), processor)

    assert dataset.num_classes == 10


def test_wrapped_dataset_accepts_tensor_image():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = MagicMock()
    fake.__len__ = MagicMock(return_value=1)
    fake.__getitem__ = MagicMock(return_value=(torch.randint(0, 255, (3, 32, 32), dtype=torch.uint8), 0))
    dataset = ViTWrappedDataset(fake, processor)

    assert dataset[0]["pixel_values"].shape == (3, 224, 224)


def test_build_cifar10_returns_wrapped_dataset(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    with patch("vit_project.data.standard_datasets.CIFAR10", return_value=_FakeCIFAR(20, 10)):
        dataset = build_cifar10(str(tmp_path), train=True, processor=processor)

    assert isinstance(dataset, ViTWrappedDataset)
    assert dataset.num_classes == 10


def test_build_cifar100_returns_wrapped_dataset(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    with patch("vit_project.data.standard_datasets.CIFAR100", return_value=_FakeCIFAR(20, 100)):
        dataset = build_cifar100(str(tmp_path), train=True, processor=processor)

    assert isinstance(dataset, ViTWrappedDataset)
    assert dataset.num_classes == 100


def test_build_cifar10_train_augment_applied(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    augment = build_train_augment(image_size=224)
    with patch("vit_project.data.standard_datasets.CIFAR10", return_value=_FakeCIFAR(4, 10)):
        dataset = build_cifar10(str(tmp_path), train=True, processor=processor, augment=augment)

    assert dataset[0]["pixel_values"].shape == (3, 224, 224)


def _fake_cifar_pair(count=8, num_classes=10):
    return _FakeCIFAR(count, num_classes), _FakeCIFAR(count // 2, num_classes)


def test_build_cifar10_dataloaders_returns_two_loaders(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_cifar_pair(8, 10)
    with patch("vit_project.data.standard_datasets.CIFAR10", side_effect=[fake_train, fake_eval]):
        config = DataPipelineConfig(batch_size=4, num_classes=10, num_workers=0, drop_last=False)
        train_loader, val_loader = build_cifar10_dataloaders(str(tmp_path), processor, config)

    assert train_loader is not None
    assert val_loader is not None


def test_cifar10_train_batch_shape(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_cifar_pair(8, 10)
    with patch("vit_project.data.standard_datasets.CIFAR10", side_effect=[fake_train, fake_eval]):
        config = DataPipelineConfig(batch_size=4, num_classes=10, use_mixup=False, num_workers=0, drop_last=False)
        train_loader, _ = build_cifar10_dataloaders(str(tmp_path), processor, config)

    batch = next(iter(train_loader))
    assert batch["pixel_values"].shape == (4, 3, 224, 224)
    assert batch["labels"].dtype == torch.int64


def test_cifar10_train_soft_labels_with_mixup(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_cifar_pair(8, 10)
    with patch("vit_project.data.standard_datasets.CIFAR10", side_effect=[fake_train, fake_eval]):
        config = DataPipelineConfig(batch_size=4, num_classes=10, use_mixup=True, num_workers=0, drop_last=False)
        train_loader, _ = build_cifar10_dataloaders(str(tmp_path), processor, config)

    batch = next(iter(train_loader))
    assert batch["labels"].shape == (4, 10)
    assert torch.allclose(batch["labels"].sum(dim=1), torch.ones(4), atol=1e-5)


def test_cifar100_dataloaders_num_classes(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_cifar_pair(8, 100)
    with patch("vit_project.data.standard_datasets.CIFAR100", side_effect=[fake_train, fake_eval]):
        config = DataPipelineConfig(batch_size=4, num_classes=100, use_mixup=True, num_workers=0, drop_last=False)
        train_loader, _ = build_cifar100_dataloaders(str(tmp_path), processor, config)

    batch = next(iter(train_loader))
    assert batch["labels"].shape == (4, 100)


def test_cifar10_dataloaders_default_config(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake_train, fake_eval = _fake_cifar_pair(8, 10)
    with patch("vit_project.data.standard_datasets.CIFAR10", side_effect=[fake_train, fake_eval]):
        train_loader, val_loader = build_cifar10_dataloaders(str(tmp_path), processor)

    assert train_loader is not None
    assert val_loader is not None
