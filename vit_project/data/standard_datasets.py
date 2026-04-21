from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Optional

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, EuroSAT, Flowers102
from transformers import BaseImageProcessor

from .dataset import ViTImageDataset

CIFAR10_CLASSES: list[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CIFAR100_CLASSES: list[str] = [
    "apple",
    "aquarium_fish",
    "baby",
    "bear",
    "beaver",
    "bed",
    "bee",
    "beetle",
    "bicycle",
    "bottle",
    "bowl",
    "boy",
    "bridge",
    "bus",
    "butterfly",
    "camel",
    "can",
    "castle",
    "caterpillar",
    "cattle",
    "chair",
    "chimpanzee",
    "clock",
    "cloud",
    "cockroach",
    "couch",
    "crab",
    "crocodile",
    "cup",
    "dinosaur",
    "dolphin",
    "elephant",
    "flatfish",
    "forest",
    "fox",
    "girl",
    "hamster",
    "house",
    "kangaroo",
    "keyboard",
    "lamp",
    "lawn_mower",
    "leopard",
    "lion",
    "lizard",
    "lobster",
    "man",
    "maple_tree",
    "motorcycle",
    "mountain",
    "mouse",
    "mushroom",
    "oak_tree",
    "orange",
    "orchid",
    "otter",
    "palm_tree",
    "pear",
    "pickup_truck",
    "pine_tree",
    "plain",
    "plate",
    "poppy",
    "porcupine",
    "possum",
    "rabbit",
    "raccoon",
    "ray",
    "road",
    "rocket",
    "rose",
    "sea",
    "seal",
    "shark",
    "shrew",
    "skunk",
    "skyscraper",
    "snail",
    "snake",
    "spider",
    "squirrel",
    "streetcar",
    "sunflower",
    "sweet_pepper",
    "table",
    "tank",
    "telephone",
    "television",
    "tiger",
    "tractor",
    "train",
    "trout",
    "tulip",
    "turtle",
    "wardrobe",
    "whale",
    "willow_tree",
    "wolf",
    "woman",
    "worm",
]

FLOWERS102_CLASSES: list[str] = [
    "pink primrose",
    "hard-leaved pocket orchid",
    "canterbury bells",
    "sweet pea",
    "english marigold",
    "tiger lily",
    "moon orchid",
    "bird of paradise",
    "monkshood",
    "globe thistle",
    "snapdragon",
    "colt's foot",
    "king protea",
    "spear thistle",
    "yellow iris",
    "globe-flower",
    "purple coneflower",
    "peruvian lily",
    "balloon flower",
    "giant white arum lily",
    "fire lily",
    "pincushion flower",
    "fritillary",
    "red ginger",
    "grape hyacinth",
    "corn poppy",
    "prince of wales feathers",
    "stemless gentian",
    "artichoke",
    "sweet william",
    "carnation",
    "garden phlox",
    "love in the mist",
    "mexican aster",
    "alpine sea holly",
    "ruby-lipped cattleya",
    "cape flower",
    "great masterwort",
    "siam tulip",
    "lenten rose",
    "barbeton daisy",
    "daffodil",
    "sword lily",
    "poinsettia",
    "bolero deep blue",
    "wallflower",
    "marigold",
    "buttercup",
    "oxeye daisy",
    "common dandelion",
    "petunia",
    "wild pansy",
    "primula",
    "sunflower",
    "pelargonium",
    "bishop of llandaff",
    "gaura",
    "geranium",
    "orange dahlia",
    "pink-yellow dahlia",
    "cautleya spicata",
    "japanese anemone",
    "black-eyed susan",
    "silverbush",
    "californian poppy",
    "osteospermum",
    "spring crocus",
    "bearded iris",
    "windflower",
    "tree poppy",
    "gazania",
    "azalea",
    "water lily",
    "rose",
    "thorn apple",
    "morning glory",
    "passion flower",
    "lotus",
    "toad lily",
    "anthurium",
    "frangipani",
    "clematis",
    "hibiscus",
    "columbine",
    "desert-rose",
    "tree mallow",
    "magnolia",
    "cyclamen",
    "watercress",
    "canna lily",
    "hippeastrum",
    "bee balm",
    "pink quill",
    "foxglove",
    "bougainvillea",
    "camellia",
    "mallow",
    "mexican petunia",
    "bromelia",
    "blanket flower",
    "trumpet creeper",
    "blackberry lily",
]

EUROSAT_CLASSES: list[str] = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

RESISC45_CLASSES: list[str] = [
    "airplane",
    "airport",
    "baseball_diamond",
    "basketball_court",
    "beach",
    "bridge",
    "chaparral",
    "church",
    "circular_farmland",
    "cloud",
    "commercial_area",
    "dense_residential",
    "desert",
    "forest",
    "freeway",
    "golf_course",
    "ground_track_field",
    "harbor",
    "industrial_area",
    "intersection",
    "island",
    "lake",
    "meadow",
    "medium_residential",
    "mobile_home_park",
    "mountain",
    "overpass",
    "palace",
    "parking_lot",
    "railway",
    "railway_station",
    "rectangular_farmland",
    "river",
    "roundabout",
    "runway",
    "sea_ice",
    "ship",
    "snowberg",
    "sparse_residential",
    "stadium",
    "storage_tank",
    "tennis_court",
    "terrace",
    "thermal_power_station",
    "wetland",
]

_to_pil = transforms.ToPILImage()


class ViTWrappedDataset(Dataset):
    def __init__(
        self,
        base_dataset: Dataset,
        processor: BaseImageProcessor,
        augment: Optional[Callable[[Image.Image], Image.Image]] = None,
        return_labels: bool = True,
        class_names: Optional[list[str]] = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.processor = processor
        self.augment = augment
        self.return_labels = return_labels
        self.class_names = class_names

    def __len__(self) -> int:
        return len(self.base_dataset)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> dict:
        image, label = self.base_dataset[idx]

        if not isinstance(image, Image.Image):
            image = _to_pil(image)

        if self.augment is not None:
            image = self.augment(image)

        encoding = self.processor(images=image, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze(0)

        item: dict = {"pixel_values": pixel_values}
        if self.return_labels:
            item["labels"] = label
        return item

    @property
    def num_classes(self) -> int:
        if self.class_names is not None:
            return len(self.class_names)
        return len({self.base_dataset[index][1] for index in range(len(self))})  # type: ignore[index]


def build_cifar10(
    root: str,
    train: bool,
    processor: BaseImageProcessor,
    augment: Optional[Callable[[Image.Image], Image.Image]] = None,
    download: bool = True,
) -> ViTWrappedDataset:
    base = CIFAR10(root=root, train=train, download=download)
    return ViTWrappedDataset(base, processor, augment=augment, class_names=CIFAR10_CLASSES)


def build_cifar100(
    root: str,
    train: bool,
    processor: BaseImageProcessor,
    augment: Optional[Callable[[Image.Image], Image.Image]] = None,
    download: bool = True,
) -> ViTWrappedDataset:
    base = CIFAR100(root=root, train=train, download=download)
    return ViTWrappedDataset(base, processor, augment=augment, class_names=CIFAR100_CLASSES)


def build_flowers102(
    root: str,
    split: str,
    processor: BaseImageProcessor,
    augment: Optional[Callable[[Image.Image], Image.Image]] = None,
    download: bool = True,
) -> ViTWrappedDataset:
    if split not in {"train", "val", "test"}:
        raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")
    base = Flowers102(root=root, split=split, download=download)
    return ViTWrappedDataset(base, processor, augment=augment, class_names=FLOWERS102_CLASSES)


def _seed_split(samples: list, val_fraction: float, seed: int) -> tuple[list, list]:
    rng = random.Random(seed)
    shuffled = samples.copy()
    rng.shuffle(shuffled)
    val_count = max(1, int(len(shuffled) * val_fraction))
    return shuffled[val_count:], shuffled[:val_count]


def build_eurosat(
    root: str,
    split: str,
    processor: BaseImageProcessor,
    augment: Optional[Callable[[Image.Image], Image.Image]] = None,
    download: bool = True,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> ViTImageDataset:
    if split not in {"train", "val"}:
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")

    base = EuroSAT(root=root, download=download)
    train_samples, val_samples = _seed_split(base.samples, val_fraction, seed)
    chosen = train_samples if split == "train" else val_samples
    return ViTImageDataset(chosen, processor, augment=augment)


def build_resisc45(
    root: str,
    split: str,
    processor: BaseImageProcessor,
    augment: Optional[Callable[[Image.Image], Image.Image]] = None,
    val_fraction: float = 0.2,
    seed: int = 42,
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png"),
) -> ViTImageDataset:
    if split not in {"train", "val"}:
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")

    root_path = Path(root)
    class_dirs = sorted(path for path in root_path.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No class sub-directories found under {root_path}")

    samples: list[tuple[Path, int]] = []
    for label, class_dir in enumerate(class_dirs):
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in extensions:
                samples.append((image_path, label))

    train_samples, val_samples = _seed_split(samples, val_fraction, seed)
    chosen = train_samples if split == "train" else val_samples
    return ViTImageDataset(chosen, processor, augment=augment)
