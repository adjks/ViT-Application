from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, Subset

from vit_project.config import ExperimentConfig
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
    return SimpleImageProcessor(image_size=config.model.image_size)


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
