import torch
from PIL import Image
from transformers import ViTImageProcessor

from vit_project.data import ViTImageDataset

CHECKPOINT = "google/vit-base-patch16-224-in21k"


def test_from_pairs_length(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    sample_pairs = []
    for label, cls in enumerate(("cat", "dog")):
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for i in range(3):
            img_path = cls_dir / f"{i}.jpg"
            Image.new("RGB", (64, 64), color=(i * 80, i * 40, 100)).save(img_path)
            sample_pairs.append((img_path, label))

    dataset = ViTImageDataset(sample_pairs, processor)

    assert len(dataset) == 6


def test_from_folder_length(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    for cls in ("cat", "dog"):
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for i in range(3):
            Image.new("RGB", (64, 64), color=(i * 80, i * 40, 100)).save(cls_dir / f"{i}.jpg")

    dataset = ViTImageDataset.from_folder(tmp_path, processor)

    assert len(dataset) == 6
    assert dataset.class_names == ["cat", "dog"]


def test_from_folder_raises_on_empty_root(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)

    try:
        ViTImageDataset.from_folder(tmp_path, processor)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for empty dataset root")


def test_item_pixel_values_shape(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    sample = tmp_path / "sample.jpg"
    Image.new("RGB", (64, 64)).save(sample)
    dataset = ViTImageDataset([(sample, 1)], processor)

    item = dataset[0]

    assert item["pixel_values"].shape == (3, 224, 224)
    assert item["pixel_values"].dtype == torch.float32
    assert item["labels"] == 1


def test_item_no_label_when_disabled(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    sample = tmp_path / "sample.jpg"
    Image.new("RGB", (64, 64)).save(sample)
    dataset = ViTImageDataset([(sample, 1)], processor, return_labels=False)

    item = dataset[0]

    assert "labels" not in item


def test_augment_is_applied(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    sample = tmp_path / "sample.jpg"
    Image.new("RGB", (64, 64)).save(sample)
    called = []

    def track_augment(image):
        called.append(True)
        return image

    dataset = ViTImageDataset([(sample, 0)], processor, augment=track_augment)

    _ = dataset[0]

    assert called


def test_num_classes(tmp_path):
    processor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    samples = []
    for index in range(4):
        image_path = tmp_path / f"{index}.jpg"
        Image.new("RGB", (64, 64)).save(image_path)
        samples.append((image_path, index % 2))

    dataset = ViTImageDataset(samples, processor)

    assert dataset.num_classes == 2
