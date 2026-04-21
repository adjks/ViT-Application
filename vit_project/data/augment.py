from __future__ import annotations

import random

import torch
import torch.nn.functional as F
from torchvision import transforms


def build_train_augment(
    image_size: int = 224,
    scale: tuple[float, float] = (0.08, 1.0),
    hflip_prob: float = 0.5,
    color_jitter_strength: float = 0.4,
    randaugment_num_ops: int = 2,
    randaugment_magnitude: int = 9,
) -> transforms.Compose:
    ops: list = [
        transforms.RandomResizedCrop(image_size, scale=scale),
        transforms.RandomHorizontalFlip(p=hflip_prob),
    ]
    if color_jitter_strength > 0:
        strength = color_jitter_strength
        ops.append(
            transforms.ColorJitter(
                brightness=strength,
                contrast=strength,
                saturation=strength,
                hue=strength * 0.25,
            )
        )
    ops.append(
        transforms.RandAugment(
            num_ops=randaugment_num_ops,
            magnitude=randaugment_magnitude,
        )
    )
    return transforms.Compose(ops)


def build_val_augment() -> None:
    return None


class MixupCollator:
    def __init__(self, alpha: float = 0.2, num_classes: int = 1000) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        self.alpha = alpha
        self.num_classes = num_classes

    def __call__(self, batch: list[dict]) -> dict:
        pixel_values = torch.stack([sample["pixel_values"] for sample in batch])
        hard_labels = torch.tensor([sample["labels"] for sample in batch], dtype=torch.long)
        soft_labels = F.one_hot(hard_labels, self.num_classes).float()

        if self.alpha > 0:
            lam = float(random.betavariate(self.alpha, self.alpha))
            index = torch.randperm(len(batch))
            pixel_values = lam * pixel_values + (1 - lam) * pixel_values[index]
            soft_labels = lam * soft_labels + (1 - lam) * soft_labels[index]

        return {"pixel_values": pixel_values, "labels": soft_labels}
