import pytest
import torch
from PIL import Image
from torchvision import transforms

from vit_project.data import MixupCollator, build_train_augment, build_val_augment


def test_train_augment_returns_pil():
    augment = build_train_augment(image_size=32)
    result = augment(Image.new("RGB", (64, 64)))

    assert isinstance(result, Image.Image)


def test_train_augment_output_size():
    augment = build_train_augment(image_size=32)
    result = augment(Image.new("RGB", (64, 64)))

    assert result.size == (32, 32)


def test_train_augment_is_compose():
    assert isinstance(build_train_augment(), transforms.Compose)


def test_train_augment_no_color_jitter():
    augment = build_train_augment(image_size=32, color_jitter_strength=0)

    assert isinstance(augment(Image.new("RGB", (64, 64))), Image.Image)


def test_val_augment_returns_none():
    assert build_val_augment() is None


def _make_batch(batch_size: int = 4, num_classes: int = 5) -> list[dict]:
    return [
        {
            "pixel_values": torch.randn(3, 224, 224),
            "labels": index % num_classes,
        }
        for index in range(batch_size)
    ]


def test_mixup_output_pixel_values_shape():
    collator = MixupCollator(alpha=0.2, num_classes=5)
    batch = collator(_make_batch(4, 5))

    assert batch["pixel_values"].shape == (4, 3, 224, 224)


def test_mixup_output_labels_shape():
    collator = MixupCollator(alpha=0.2, num_classes=5)
    batch = collator(_make_batch(4, 5))

    assert batch["labels"].shape == (4, 5)


def test_mixup_labels_sum_to_one():
    collator = MixupCollator(alpha=0.2, num_classes=5)
    batch = collator(_make_batch(4, 5))

    assert torch.allclose(batch["labels"].sum(dim=1), torch.ones(4), atol=1e-5)


def test_mixup_disabled_gives_onehot_labels():
    collator = MixupCollator(alpha=0, num_classes=5)
    batch = collator(_make_batch(4, 5))

    assert ((batch["labels"] == 0) | (batch["labels"] == 1)).all()
    assert torch.allclose(batch["labels"].sum(dim=1), torch.ones(4))


def test_mixup_raises_on_negative_alpha():
    with pytest.raises(ValueError):
        MixupCollator(alpha=-0.1, num_classes=5)


def test_mixup_raises_on_invalid_num_classes():
    with pytest.raises(ValueError):
        MixupCollator(alpha=0.2, num_classes=1)
