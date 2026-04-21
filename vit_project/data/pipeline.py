from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from torch.utils.data import DataLoader, Dataset
from transformers import BaseImageProcessor

from .augment import MixupCollator, build_train_augment, build_val_augment
from .dataset import ViTImageDataset
from .standard_datasets import (
    build_cifar10,
    build_cifar100,
    build_eurosat,
    build_flowers102,
    build_resisc45,
)


def _image_size_from_processor(processor: BaseImageProcessor) -> int:
    size = getattr(processor, "size", None)
    if isinstance(size, dict):
        return int(size.get("height", size.get("shortest_edge", 224)))
    if isinstance(size, int):
        return size
    return 224


def configure_processor_for_finetuning(
    processor: BaseImageProcessor,
    size: int,
) -> BaseImageProcessor:
    configured = deepcopy(processor)
    configured.size = {"height": size, "width": size}
    return configured


def _resolve_processor_and_size(
    processor: BaseImageProcessor,
    config: "DataPipelineConfig",
) -> tuple[BaseImageProcessor, int]:
    if config.fine_tune_size is not None:
        return configure_processor_for_finetuning(processor, config.fine_tune_size), config.fine_tune_size
    return processor, _image_size_from_processor(processor)


@dataclass
class DataPipelineConfig:
    checkpoint: str = "google/vit-base-patch16-224-in21k"
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = False
    drop_last: bool = True
    use_mixup: bool = True
    mixup_alpha: float = 0.2
    num_classes: int = 1000
    color_jitter_strength: float = 0.4
    randaugment_num_ops: int = 2
    randaugment_magnitude: int = 9
    fine_tune_size: Optional[int] = None


def build_dataloaders(
    train_root: Union[str, Path],
    val_root: Union[str, Path],
    processor: BaseImageProcessor,
    config: Optional[DataPipelineConfig] = None,
) -> tuple[DataLoader, DataLoader]:
    if config is None:
        config = DataPipelineConfig()

    processor, image_size = _resolve_processor_and_size(processor, config)
    train_augment = build_train_augment(
        image_size=image_size,
        color_jitter_strength=config.color_jitter_strength,
        randaugment_num_ops=config.randaugment_num_ops,
        randaugment_magnitude=config.randaugment_magnitude,
    )
    train_dataset = ViTImageDataset.from_folder(train_root, processor=processor, augment=train_augment)
    val_dataset = ViTImageDataset.from_folder(val_root, processor=processor, augment=build_val_augment())
    return _make_loaders(train_dataset, val_dataset, config)


def _make_loaders(
    train_ds: Dataset,
    val_ds: Dataset,
    config: DataPipelineConfig,
) -> tuple[DataLoader, DataLoader]:
    collate_fn = None
    if config.use_mixup:
        collate_fn = MixupCollator(alpha=config.mixup_alpha, num_classes=config.num_classes)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=config.drop_last,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    return train_loader, val_loader


def build_cifar10_dataloaders(
    root: str,
    processor: BaseImageProcessor,
    config: Optional[DataPipelineConfig] = None,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    if config is None:
        config = DataPipelineConfig(num_classes=10)

    processor, image_size = _resolve_processor_and_size(processor, config)
    train_augment = build_train_augment(
        image_size=image_size,
        color_jitter_strength=config.color_jitter_strength,
        randaugment_num_ops=config.randaugment_num_ops,
        randaugment_magnitude=config.randaugment_magnitude,
    )
    train_dataset = build_cifar10(root, train=True, processor=processor, augment=train_augment, download=download)
    val_dataset = build_cifar10(root, train=False, processor=processor, download=download)
    return _make_loaders(train_dataset, val_dataset, config)


def build_cifar100_dataloaders(
    root: str,
    processor: BaseImageProcessor,
    config: Optional[DataPipelineConfig] = None,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    if config is None:
        config = DataPipelineConfig(num_classes=100)

    processor, image_size = _resolve_processor_and_size(processor, config)
    train_augment = build_train_augment(
        image_size=image_size,
        color_jitter_strength=config.color_jitter_strength,
        randaugment_num_ops=config.randaugment_num_ops,
        randaugment_magnitude=config.randaugment_magnitude,
    )
    train_dataset = build_cifar100(root, train=True, processor=processor, augment=train_augment, download=download)
    val_dataset = build_cifar100(root, train=False, processor=processor, download=download)
    return _make_loaders(train_dataset, val_dataset, config)


def build_flowers102_dataloaders(
    root: str,
    processor: BaseImageProcessor,
    config: Optional[DataPipelineConfig] = None,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    if config is None:
        config = DataPipelineConfig(num_classes=102)

    processor, image_size = _resolve_processor_and_size(processor, config)
    train_augment = build_train_augment(
        image_size=image_size,
        color_jitter_strength=config.color_jitter_strength,
        randaugment_num_ops=config.randaugment_num_ops,
        randaugment_magnitude=config.randaugment_magnitude,
    )
    train_dataset = build_flowers102(root, split="train", processor=processor, augment=train_augment, download=download)
    val_dataset = build_flowers102(root, split="val", processor=processor, download=download)
    return _make_loaders(train_dataset, val_dataset, config)


def build_eurosat_dataloaders(
    root: str,
    processor: BaseImageProcessor,
    config: Optional[DataPipelineConfig] = None,
    download: bool = True,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    if config is None:
        config = DataPipelineConfig(num_classes=10)

    processor, image_size = _resolve_processor_and_size(processor, config)
    train_augment = build_train_augment(
        image_size=image_size,
        color_jitter_strength=config.color_jitter_strength,
        randaugment_num_ops=config.randaugment_num_ops,
        randaugment_magnitude=config.randaugment_magnitude,
    )
    train_dataset = build_eurosat(
        root,
        split="train",
        processor=processor,
        augment=train_augment,
        download=download,
        val_fraction=val_fraction,
        seed=seed,
    )
    val_dataset = build_eurosat(
        root,
        split="val",
        processor=processor,
        download=download,
        val_fraction=val_fraction,
        seed=seed,
    )
    return _make_loaders(train_dataset, val_dataset, config)


def build_resisc45_dataloaders(
    root: str,
    processor: BaseImageProcessor,
    config: Optional[DataPipelineConfig] = None,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    if config is None:
        config = DataPipelineConfig(num_classes=45)

    processor, image_size = _resolve_processor_and_size(processor, config)
    train_augment = build_train_augment(
        image_size=image_size,
        color_jitter_strength=config.color_jitter_strength,
        randaugment_num_ops=config.randaugment_num_ops,
        randaugment_magnitude=config.randaugment_magnitude,
    )
    train_dataset = build_resisc45(
        root,
        split="train",
        processor=processor,
        augment=train_augment,
        val_fraction=val_fraction,
        seed=seed,
    )
    val_dataset = build_resisc45(
        root,
        split="val",
        processor=processor,
        val_fraction=val_fraction,
        seed=seed,
    )
    return _make_loaders(train_dataset, val_dataset, config)
