from unittest.mock import MagicMock, patch

import torch
from PIL import Image
from transformers import ViTImageProcessor

from vit_project.data import (
    EUROSAT_CLASSES,
    RESISC45_CLASSES,
    DataPipelineConfig,
    build_eurosat,
    build_eurosat_dataloaders,
    build_resisc45,
    build_resisc45_dataloaders,
)
from vit_project.data.dataset import ViTImageDataset
from vit_project.data.standard_datasets import _seed_split

CHECKPOINT = "google/vit-base-patch16-224-in21k"


def _make_fake_samples(count: int, num_classes: int) -> list:
    return [(MagicMock(), index % num_classes) for index in range(count)]


def _make_resisc_folder(tmp_path, n_classes: int = 3, n_per_class: int = 10):
    for class_index in range(n_classes):
        class_dir = tmp_path / f"class_{class_index:02d}"
        class_dir.mkdir()
        for index in range(n_per_class):
            Image.new("RGB", (256, 256), color=(class_index * 80, index * 20 % 255, 100)).save(
                class_dir / f"{index:04d}.jpg"
            )
    return tmp_path


def _make_eurosat_fake(tmp_path, count: int = 20):
    image_dir = tmp_path / "_eurosat_imgs"
    image_dir.mkdir(exist_ok=True)
    samples = []
    for index in range(count):
        image_path = image_dir / f"{index:04d}.jpg"
        Image.new("RGB", (64, 64), color=(index * 10 % 255, 80, 50)).save(image_path)
        samples.append((image_path, index % 10))
    fake = MagicMock()
    fake.samples = samples
    return fake


def test_eurosat_classes_length():
    assert len(EUROSAT_CLASSES) == 10


def test_resisc45_classes_length():
    assert len(RESISC45_CLASSES) == 45


def test_eurosat_known_class():
    assert "Forest" in EUROSAT_CLASSES
    assert "SeaLake" in EUROSAT_CLASSES


def test_resisc45_known_class():
    assert "airplane" in RESISC45_CLASSES
    assert "wetland" in RESISC45_CLASSES


def test_seed_split_sizes():
    train, val = _seed_split(list(range(100)), val_fraction=0.2, seed=42)

    assert len(train) == 80
    assert len(val) == 20


def test_seed_split_no_overlap():
    train, val = _seed_split(list(range(100)), val_fraction=0.2, seed=42)

    assert set(train).isdisjoint(set(val))


def test_seed_split_covers_all():
    samples = list(range(100))
    train, val = _seed_split(samples, val_fraction=0.2, seed=42)

    assert sorted(train + val) == samples


def test_seed_split_reproducible():
    samples = list(range(200))
    train1, val1 = _seed_split(samples, 0.2, seed=7)
    train2, val2 = _seed_split(samples, 0.2, seed=7)

    assert train1 == train2
    assert val1 == val2


def test_seed_split_different_seeds_differ():
    train1, _ = _seed_split(list(range(200)), 0.2, seed=1)
    train2, _ = _seed_split(list(range(200)), 0.2, seed=2)

    assert train1 != train2


def test_build_eurosat_returns_vit_dataset(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = _make_eurosat_fake(tmp_path, count=20)
    with patch("vit_project.data.standard_datasets.EuroSAT", return_value=fake):
        dataset = build_eurosat(str(tmp_path), split="train", processor=processor)

    assert isinstance(dataset, ViTImageDataset)


def test_build_eurosat_train_larger_than_val(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = _make_eurosat_fake(tmp_path, count=100)
    with patch("vit_project.data.standard_datasets.EuroSAT", return_value=fake):
        train_dataset = build_eurosat(str(tmp_path), split="train", processor=processor, val_fraction=0.2, seed=42)
    with patch("vit_project.data.standard_datasets.EuroSAT", return_value=fake):
        val_dataset = build_eurosat(str(tmp_path), split="val", processor=processor, val_fraction=0.2, seed=42)

    assert len(train_dataset) == 80
    assert len(val_dataset) == 20


def test_build_eurosat_split_is_reproducible(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = _make_eurosat_fake(tmp_path, count=50)
    with patch("vit_project.data.standard_datasets.EuroSAT", return_value=fake):
        dataset1 = build_eurosat(str(tmp_path), split="train", processor=processor, seed=0)
    with patch("vit_project.data.standard_datasets.EuroSAT", return_value=fake):
        dataset2 = build_eurosat(str(tmp_path), split="train", processor=processor, seed=0)

    assert [sample[1] for sample in dataset1.samples] == [sample[1] for sample in dataset2.samples]


def test_build_eurosat_invalid_split(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = _make_eurosat_fake(tmp_path, count=10)
    with patch("vit_project.data.standard_datasets.EuroSAT", return_value=fake):
        try:
            build_eurosat(str(tmp_path), split="test", processor=processor)
        except ValueError as exc:
            assert "split" in str(exc)
        else:
            raise AssertionError("expected invalid split to raise")


def test_build_resisc45_returns_vit_dataset(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_resisc_folder(tmp_path, n_classes=3, n_per_class=10)

    dataset = build_resisc45(str(tmp_path), split="train", processor=processor, val_fraction=0.2, seed=42)

    assert isinstance(dataset, ViTImageDataset)


def test_build_resisc45_train_val_sizes(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_resisc_folder(tmp_path, n_classes=3, n_per_class=10)

    train_dataset = build_resisc45(str(tmp_path), split="train", processor=processor, val_fraction=0.2, seed=42)
    val_dataset = build_resisc45(str(tmp_path), split="val", processor=processor, val_fraction=0.2, seed=42)

    assert len(train_dataset) + len(val_dataset) == 30
    assert len(val_dataset) == 6


def test_build_resisc45_pixel_values_shape(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_resisc_folder(tmp_path, n_classes=2, n_per_class=5)
    dataset = build_resisc45(str(tmp_path), split="train", processor=processor)

    assert dataset[0]["pixel_values"].shape == (3, 224, 224)


def test_build_resisc45_invalid_split(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_resisc_folder(tmp_path, n_classes=2, n_per_class=4)

    try:
        build_resisc45(str(tmp_path), split="test", processor=processor)
    except ValueError as exc:
        assert "split" in str(exc)
    else:
        raise AssertionError("expected invalid split to raise")


def test_build_resisc45_empty_root_raises(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)

    try:
        build_resisc45(str(tmp_path), split="train", processor=processor)
    except ValueError:
        pass
    else:
        raise AssertionError("expected empty root to raise")


def test_eurosat_dataloaders_batch_shape(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = _make_eurosat_fake(tmp_path, count=20)
    with patch("vit_project.data.standard_datasets.EuroSAT", return_value=fake):
        config = DataPipelineConfig(batch_size=4, num_classes=10, use_mixup=False, num_workers=0, drop_last=False)
        train_loader, _ = build_eurosat_dataloaders(str(tmp_path), processor, config, val_fraction=0.2)

    batch = next(iter(train_loader))
    assert batch["pixel_values"].shape == (4, 3, 224, 224)
    assert batch["labels"].dtype == torch.int64


def test_eurosat_soft_labels_with_mixup(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = _make_eurosat_fake(tmp_path, count=20)
    with patch("vit_project.data.standard_datasets.EuroSAT", return_value=fake):
        config = DataPipelineConfig(batch_size=4, num_classes=10, use_mixup=True, num_workers=0, drop_last=False)
        train_loader, _ = build_eurosat_dataloaders(str(tmp_path), processor, config, val_fraction=0.2)

    batch = next(iter(train_loader))
    assert batch["labels"].shape == (4, 10)
    assert torch.allclose(batch["labels"].sum(dim=1), torch.ones(4), atol=1e-5)


def test_resisc45_dataloaders_batch_shape(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_resisc_folder(tmp_path, n_classes=3, n_per_class=10)
    config = DataPipelineConfig(batch_size=4, num_classes=3, use_mixup=False, num_workers=0, drop_last=False)
    train_loader, _ = build_resisc45_dataloaders(str(tmp_path), processor, config)

    assert next(iter(train_loader))["pixel_values"].shape == (4, 3, 224, 224)


def test_resisc45_soft_labels_with_mixup(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_resisc_folder(tmp_path, n_classes=3, n_per_class=10)
    config = DataPipelineConfig(batch_size=4, num_classes=3, use_mixup=True, num_workers=0, drop_last=False)
    train_loader, _ = build_resisc45_dataloaders(str(tmp_path), processor, config)

    batch = next(iter(train_loader))
    assert batch["labels"].shape == (4, 3)
    assert torch.allclose(batch["labels"].sum(dim=1), torch.ones(4), atol=1e-5)


def test_resisc45_default_config(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    _make_resisc_folder(tmp_path, n_classes=3, n_per_class=10)

    train_loader, val_loader = build_resisc45_dataloaders(str(tmp_path), processor)

    assert train_loader is not None
    assert val_loader is not None
