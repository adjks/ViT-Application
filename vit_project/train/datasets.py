from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset

from vit_project.config import ExperimentConfig
from vit_project.data import (
    CIFAR10_CLASSES,
    CIFAR100_CLASSES,
    EUROSAT_CLASSES,
    FLOWERS102_CLASSES,
    RESISC45_CLASSES,
    MixupCollator,
    ViTImageDataset,
    build_cifar10,
    build_cifar100,
    build_eurosat,
    build_flowers102,
    build_resisc45,
    build_train_augment,
    configure_processor_for_finetuning,
)
from vit_project.models import load_vit_image_processor


@dataclass
class SimpleImageProcessor:
    image_size: int
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    def __call__(self, image, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        if return_tensors != "pt":
            raise ValueError("SimpleImageProcessor only supports return_tensors='pt'.")

        image = image.convert("RGB")
        image = image.resize((self.image_size, self.image_size))

        tensor = torch.tensor(list(image.getdata()), dtype=torch.float32)
        tensor = tensor.view(self.image_size, self.image_size, 3).permute(2, 0, 1) / 255.0

        mean = torch.tensor(self.image_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(self.image_std, dtype=torch.float32).view(3, 1, 1)
        pixel_values = (tensor - mean) / std

        return {"pixel_values": pixel_values.unsqueeze(0)}


class TorchVisionImageClassificationDataset(Dataset):
    def __init__(self, base_dataset: Dataset) -> None:
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        pixel_values, label = self.base_dataset[index]
        return {"pixel_values": pixel_values, "labels": label}


def build_image_transform(processor):
    def transform(image):
        encoded = processor(image, return_tensors="pt")
        return encoded["pixel_values"].squeeze(0)

    return transform


def build_processor_from_config(config: ExperimentConfig):
    if config.model.use_pretrained:
        return load_vit_image_processor(config.model.checkpoint)
    image_size = config.data.fine_tune_size or config.model.image_size
    return SimpleImageProcessor(image_size=image_size)


def build_label_mappings(class_names: list[str]) -> tuple[dict[int, str], dict[str, int]]:
    id2label = {index: name for index, name in enumerate(class_names)}
    label2id = {name: index for index, name in id2label.items()}
    return id2label, label2id


def get_torchvision_dataset_class(dataset_name: str):
    try:
        from torchvision.datasets import CIFAR10, CIFAR100
    except ImportError as exc:
        raise ImportError(
            "This CIFAR fine-tuning example depends on torchvision. "
            "Install it with `pip install torchvision` or `pip install -r requirements.txt`."
        ) from exc

    registry = {
        "cifar10": CIFAR10,
        "cifar100": CIFAR100,
    }
    normalized = dataset_name.lower()
    if normalized not in registry:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return registry[normalized]


def maybe_limit_dataset(dataset: Dataset, max_samples: int | None) -> Dataset:
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    if max_samples < 0:
        raise ValueError("max_samples must be non-negative or None.")
    return Subset(dataset, range(max_samples))


def build_datasets(
    config: ExperimentConfig,
    processor,
) -> tuple[Dataset, Dataset, list[str]]:
    dataset_class = get_torchvision_dataset_class(config.data.dataset_name)
    transform = build_image_transform(processor)

    train_base = dataset_class(
        root=config.data.data_dir,
        train=True,
        download=config.data.download,
        transform=transform,
    )
    eval_base = dataset_class(
        root=config.data.data_dir,
        train=False,
        download=config.data.download,
        transform=transform,
    )

    class_names = list(getattr(train_base, "classes", [str(i) for i in range(config.model.num_classes)]))

    train_dataset = TorchVisionImageClassificationDataset(
        maybe_limit_dataset(train_base, config.data.max_train_samples)
    )
    eval_dataset = TorchVisionImageClassificationDataset(
        maybe_limit_dataset(eval_base, config.data.max_eval_samples)
    )
    return train_dataset, eval_dataset, class_names


def _image_size_from_processor(processor) -> int:
    size = getattr(processor, "size", None)
    if isinstance(size, dict):
        return int(size.get("height", size.get("shortest_edge", 224)))
    if isinstance(size, int):
        return size
    return getattr(processor, "image_size", 224)


def _resolve_training_processor(config: ExperimentConfig, processor):
    fine_tune_size = config.data.fine_tune_size
    if fine_tune_size is None:
        return processor, _image_size_from_processor(processor)

    if config.model.use_pretrained:
        return configure_processor_for_finetuning(processor, fine_tune_size), fine_tune_size
    return SimpleImageProcessor(image_size=fine_tune_size), fine_tune_size


def build_training_data(
    config: ExperimentConfig,
    processor,
) -> tuple[Dataset, Dataset, list[str], MixupCollator | None]:
    runtime_processor, image_size = _resolve_training_processor(config, processor)
    train_augment = build_train_augment(
        image_size=image_size,
        color_jitter_strength=config.data.color_jitter_strength,
        randaugment_num_ops=config.data.randaugment_num_ops,
        randaugment_magnitude=config.data.randaugment_magnitude,
    )

    dataset_name = config.data.dataset_name.lower()
    train_dataset: Dataset
    eval_dataset: Dataset
    class_names: list[str]

    if dataset_name == "cifar10":
        train_dataset = build_cifar10(
            config.data.data_dir,
            train=True,
            processor=runtime_processor,
            augment=train_augment,
            download=config.data.download,
        )
        eval_dataset = build_cifar10(
            config.data.data_dir,
            train=False,
            processor=runtime_processor,
            download=config.data.download,
        )
        class_names = CIFAR10_CLASSES
    elif dataset_name == "cifar100":
        train_dataset = build_cifar100(
            config.data.data_dir,
            train=True,
            processor=runtime_processor,
            augment=train_augment,
            download=config.data.download,
        )
        eval_dataset = build_cifar100(
            config.data.data_dir,
            train=False,
            processor=runtime_processor,
            download=config.data.download,
        )
        class_names = CIFAR100_CLASSES
    elif dataset_name == "flowers102":
        train_dataset = build_flowers102(
            config.data.data_dir,
            split="train",
            processor=runtime_processor,
            augment=train_augment,
            download=config.data.download,
        )
        eval_dataset = build_flowers102(
            config.data.data_dir,
            split="val",
            processor=runtime_processor,
            download=config.data.download,
        )
        class_names = FLOWERS102_CLASSES
    elif dataset_name == "eurosat":
        train_dataset = build_eurosat(
            config.data.data_dir,
            split="train",
            processor=runtime_processor,
            augment=train_augment,
            download=config.data.download,
            val_fraction=config.data.val_fraction,
            seed=config.training.seed,
        )
        eval_dataset = build_eurosat(
            config.data.data_dir,
            split="val",
            processor=runtime_processor,
            download=config.data.download,
            val_fraction=config.data.val_fraction,
            seed=config.training.seed,
        )
        class_names = EUROSAT_CLASSES
    elif dataset_name == "resisc45":
        train_dataset = build_resisc45(
            config.data.data_dir,
            split="train",
            processor=runtime_processor,
            augment=train_augment,
            val_fraction=config.data.val_fraction,
            seed=config.training.seed,
        )
        eval_dataset = build_resisc45(
            config.data.data_dir,
            split="val",
            processor=runtime_processor,
            val_fraction=config.data.val_fraction,
            seed=config.training.seed,
        )
        class_names = RESISC45_CLASSES
    else:
        data_root = Path(config.data.data_dir)
        train_dataset = ViTImageDataset.from_folder(data_root / "train", processor=runtime_processor, augment=train_augment)
        eval_dataset = ViTImageDataset.from_folder(data_root / "val", processor=runtime_processor)
        class_names = train_dataset.class_names or [str(index) for index in range(train_dataset.num_classes)]

    train_dataset = maybe_limit_dataset(train_dataset, config.data.max_train_samples)
    eval_dataset = maybe_limit_dataset(eval_dataset, config.data.max_eval_samples)

    collator = None
    if config.data.use_mixup:
        collator = MixupCollator(alpha=config.data.mixup_alpha, num_classes=len(class_names))

    return train_dataset, eval_dataset, class_names, collator
