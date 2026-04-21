from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple, Union

from PIL import Image
from torch.utils.data import Dataset
from transformers import BaseImageProcessor


class ViTImageDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[Union[str, Path], int]],
        processor: BaseImageProcessor,
        augment: Optional[Callable[[Image.Image], Image.Image]] = None,
        return_labels: bool = True,
    ) -> None:
        self.samples = list(samples)
        self.processor = processor
        self.augment = augment
        self.return_labels = return_labels
        self._class_names: Optional[list[str]] = None

    @classmethod
    def from_folder(
        cls,
        root: Union[str, Path],
        processor: BaseImageProcessor,
        augment: Optional[Callable[[Image.Image], Image.Image]] = None,
        return_labels: bool = True,
        extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
    ) -> "ViTImageDataset":
        root_path = Path(root)
        class_dirs = sorted(path for path in root_path.iterdir() if path.is_dir())
        if not class_dirs:
            raise ValueError(f"No class sub-directories found under {root_path}")

        class_names = [path.name for path in class_dirs]
        class_to_idx = {name: index for index, name in enumerate(class_names)}
        samples: list[Tuple[Path, int]] = []
        for class_dir in class_dirs:
            label = class_to_idx[class_dir.name]
            for image_path in sorted(class_dir.iterdir()):
                if image_path.suffix.lower() in extensions:
                    samples.append((image_path, label))

        dataset = cls(samples, processor, augment=augment, return_labels=return_labels)
        dataset._class_names = class_names
        return dataset

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")

        if self.augment is not None:
            image = self.augment(image)

        encoding = self.processor(images=image, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze(0)

        item = {"pixel_values": pixel_values}
        if self.return_labels:
            item["labels"] = label
        return item

    @property
    def class_names(self) -> Optional[list[str]]:
        return self._class_names

    @property
    def num_classes(self) -> int:
        return len({label for _, label in self.samples})
