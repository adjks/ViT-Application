from unittest.mock import patch

from PIL import Image
from transformers import ViTImageProcessor

from vit_project.data import (
    DataPipelineConfig,
    build_cifar10_dataloaders,
    build_dataloaders,
    configure_processor_for_finetuning,
)
from vit_project.data.pipeline import _resolve_processor_and_size

CHECKPOINT = "google/vit-base-patch16-224-in21k"


class _FakeCIFAR:
    def __init__(self, size=8):
        self._items = [
            (Image.new("RGB", (32, 32), color=(index * 30 % 255, 80, 120)), index % 10)
            for index in range(size)
        ]

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]


def test_returns_new_object():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fine_tuned = configure_processor_for_finetuning(processor, 384)

    assert fine_tuned is not processor


def test_does_not_mutate_original():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    original_size = dict(processor.size)

    configure_processor_for_finetuning(processor, 384)

    assert processor.size == original_size


def test_new_processor_has_correct_size():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fine_tuned = configure_processor_for_finetuning(processor, 384)

    assert fine_tuned.size == {"height": 384, "width": 384}


def test_size_512():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fine_tuned = configure_processor_for_finetuning(processor, 512)

    assert fine_tuned.size["height"] == 512
    assert fine_tuned.size["width"] == 512


def test_preserves_other_attributes():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fine_tuned = configure_processor_for_finetuning(processor, 384)

    assert fine_tuned.image_mean == processor.image_mean
    assert fine_tuned.image_std == processor.image_std
    assert fine_tuned.do_normalize == processor.do_normalize


def test_resolve_no_fine_tune_size():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    config = DataPipelineConfig(fine_tune_size=None)

    returned_processor, size = _resolve_processor_and_size(processor, config)

    assert returned_processor is processor
    assert size == 224


def test_resolve_with_fine_tune_size():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    config = DataPipelineConfig(fine_tune_size=384)

    returned_processor, size = _resolve_processor_and_size(processor, config)

    assert returned_processor is not processor
    assert size == 384
    assert returned_processor.size == {"height": 384, "width": 384}


def test_resolve_does_not_mutate_original():
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    original_size = dict(processor.size)

    _resolve_processor_and_size(processor, DataPipelineConfig(fine_tune_size=384))

    assert processor.size == original_size


def test_config_fine_tune_size_default_is_none():
    assert DataPipelineConfig().fine_tune_size is None


def test_config_fine_tune_size_set():
    assert DataPipelineConfig(fine_tune_size=384).fine_tune_size == 384


def test_cifar10_batch_is_224_without_fine_tune_size(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = _FakeCIFAR(8)
    with patch("vit_project.data.standard_datasets.CIFAR10", return_value=fake):
        config = DataPipelineConfig(
            batch_size=4,
            num_classes=10,
            use_mixup=False,
            num_workers=0,
            drop_last=False,
            fine_tune_size=None,
        )
        train_loader, _ = build_cifar10_dataloaders(str(tmp_path), processor, config)

    assert next(iter(train_loader))["pixel_values"].shape == (4, 3, 224, 224)


def test_cifar10_batch_is_384_with_fine_tune_size(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = _FakeCIFAR(8)
    with patch("vit_project.data.standard_datasets.CIFAR10", return_value=fake):
        config = DataPipelineConfig(
            batch_size=4,
            num_classes=10,
            use_mixup=False,
            num_workers=0,
            drop_last=False,
            fine_tune_size=384,
        )
        train_loader, _ = build_cifar10_dataloaders(str(tmp_path), processor, config)

    assert next(iter(train_loader))["pixel_values"].shape == (4, 3, 384, 384)


def test_val_batch_is_384_with_fine_tune_size(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    fake = _FakeCIFAR(8)
    with patch("vit_project.data.standard_datasets.CIFAR10", return_value=fake):
        config = DataPipelineConfig(
            batch_size=4,
            num_classes=10,
            use_mixup=False,
            num_workers=0,
            drop_last=False,
            fine_tune_size=384,
        )
        _, val_loader = build_cifar10_dataloaders(str(tmp_path), processor, config)

    assert next(iter(val_loader))["pixel_values"].shape == (4, 3, 384, 384)


def test_imagefolder_batch_is_384_with_fine_tune_size(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    for split in ("train", "val"):
        for cls in ("cat", "dog"):
            cls_dir = tmp_path / split / cls
            cls_dir.mkdir(parents=True)
            for index in range(4):
                Image.new("RGB", (64, 64)).save(cls_dir / f"{index}.jpg")

    config = DataPipelineConfig(
        batch_size=4,
        num_classes=2,
        use_mixup=False,
        num_workers=0,
        drop_last=False,
        fine_tune_size=384,
    )
    train_loader, val_loader = build_dataloaders(tmp_path / "train", tmp_path / "val", processor, config)

    assert next(iter(train_loader))["pixel_values"].shape == (4, 3, 384, 384)
    assert next(iter(val_loader))["pixel_values"].shape == (4, 3, 384, 384)
