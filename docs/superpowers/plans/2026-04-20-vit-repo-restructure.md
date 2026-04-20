# ViT Repo Restructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize the ViT project into `config`, `train`, `eval`, and artifact-focused areas while preserving existing entry points and removing oversized Git history so the branch can be pushed.

**Architecture:** Keep the current public surfaces stable and move real implementation into package modules under `vit_project`. Root-level `config.py` and `train.py` become thin compatibility layers, while training and evaluation logic are split into focused modules and runtime outputs move under ignored `artifacts/` paths. Repair the local branch history before structural changes so the cleaned branch never reintroduces blocked GitHub blobs.

**Tech Stack:** Python 3, PyTorch, Hugging Face Transformers, PyTest, PowerShell, Git

---

## File Map

- Modify: `.gitignore`
- Modify: `config.py`
- Modify: `train.py`
- Modify: `configs/cifar100_vit.yaml`
- Modify: `configs/cifar10_vit.yaml`
- Modify: `configs/cifar10_vit_local_debug.yaml`
- Modify: `README.md`
- Modify: `tests/test_training_pipeline.py`
- Create: `tests/test_config_compat.py`
- Create: `tests/test_eval_utils.py`
- Create: `tests/test_train_package.py`
- Create: `vit_project/config/__init__.py`
- Create: `vit_project/config/experiment.py`
- Create: `vit_project/eval/__init__.py`
- Create: `vit_project/eval/metrics.py`
- Create: `vit_project/eval/io.py`
- Create: `vit_project/train/__init__.py`
- Create: `vit_project/train/arguments.py`
- Create: `vit_project/train/datasets.py`
- Create: `vit_project/train/pipeline.py`
- Create: `vit_project/train/cli.py`

### Planned Responsibilities

- `.gitignore`: block bytecode, pytest cache folders, legacy local datasets, and artifact output trees.
- `vit_project/config/experiment.py`: canonical config dataclasses and YAML loading.
- `vit_project/config/__init__.py`: config package re-export surface.
- `config.py`: compatibility re-export for existing root imports.
- `vit_project/eval/metrics.py`: `compute_metrics`.
- `vit_project/eval/io.py`: `save_metrics`.
- `vit_project/eval/__init__.py`: evaluation helper re-export surface.
- `vit_project/train/datasets.py`: processors, transforms, dataset adapters, label mapping, dataset construction.
- `vit_project/train/arguments.py`: `build_training_arguments`.
- `vit_project/train/pipeline.py`: `build_model_from_config` and `run_training`.
- `vit_project/train/cli.py`: `parse_args` and `main`.
- `vit_project/train/__init__.py`: stable import surface for the internal training package.
- `train.py`: root compatibility module and CLI entry point.
- `tests/*`: protect compatibility imports, path defaults, evaluation helpers, and the new package layout.

### Task 1: Repair Git Tracking and Ignore Rules

**Files:**
- Modify: `.gitignore`

- [ ] **Step 1: Capture the failing Git state before rewriting history**

Run:

```powershell
git log --oneline --decorate origin/main..HEAD
git diff --name-only origin/main..HEAD
git ls-files | Select-String -Pattern '__pycache__|pytest-cache|data/cifar-100-python|outputs/'
```

Expected:
- `git log` shows the local-only commits on top of `origin/main`
- `git ls-files` still shows tracked cache files
- `git diff --name-only` shows source changes that should survive the rewrite

- [ ] **Step 2: Expand `.gitignore` so regenerated artifacts stay out of Git**

Replace the file contents with:

```gitignore
# Python bytecode and test caches
__pycache__/
*.py[cod]
.pytest_cache/
pytest-cache-files-*/

# Legacy local datasets and outputs
data/cifar-100-python/
data/cifar-100-python.tar.gz
outputs/

# New local runtime artifacts
artifacts/
```

- [ ] **Step 3: Verify the ignore rules match the intended local-only files**

Run:

```powershell
git check-ignore -v __pycache__/config.cpython-39.pyc
git check-ignore -v tests/__pycache__/conftest.cpython-313-pytest-8.3.4.pyc.18596
git check-ignore -v data/cifar-100-python.tar.gz
git check-ignore -v outputs/cifar100_vit/model.safetensors
git check-ignore -v artifacts/train/cifar100_vit/eval_metrics.json
```

Expected:
- each command prints the matching `.gitignore` rule

- [ ] **Step 4: Rewrite the local branch back to `origin/main` while keeping intended source changes**

Run:

```powershell
git reset --soft origin/main
git restore --source=origin/main --staged --worktree -- README_zh.md
git restore --staged --worktree -- __pycache__ tests/__pycache__ vit_project/__pycache__ vit_project/models/__pycache__
Get-ChildItem -Recurse -Directory -Filter __pycache__ | ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }
Get-ChildItem -Directory -Filter 'pytest-cache-files-*' | ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }
```

Expected:
- the branch is no longer carrying the rejected commits
- cache directories are gone from the working tree
- `README_zh.md` is restored unless later changes intentionally modify it

- [ ] **Step 5: Re-stage only the intended project files after the soft reset**

Run:

```powershell
git add .gitignore README.md config.py train.py requirements.txt configs tests vit_project report_assets docs
git status --short
```

Expected:
- staged files are only code, tests, configs, docs, and report assets
- no `data/`, `outputs/`, or `__pycache__/` paths appear in staged changes

- [ ] **Step 6: Commit the cleaned working tree baseline**

Run:

```powershell
git commit -m "chore: clean local repo tracking before restructure"
```

Expected:
- one clean commit exists on top of `origin/main`

### Task 2: Extract the Config Package and Preserve Root Imports

**Files:**
- Create: `vit_project/config/__init__.py`
- Create: `vit_project/config/experiment.py`
- Create: `tests/test_config_compat.py`
- Modify: `config.py`

- [ ] **Step 1: Write the failing compatibility test for config imports and default artifact paths**

Create `tests/test_config_compat.py` with:

```python
from config import ExperimentConfig as RootExperimentConfig
from config import load_experiment_config as load_from_root
from vit_project.config import ExperimentConfig as PackageExperimentConfig
from vit_project.config import load_experiment_config as load_from_package


def test_root_and_package_config_exports_match():
    assert RootExperimentConfig is PackageExperimentConfig
    assert load_from_root is load_from_package


def test_default_runtime_paths_point_to_artifacts_tree():
    config = load_from_package({"model": {}, "data": {}, "training": {}})

    assert config.data.data_dir == "./artifacts/data"
    assert config.training.output_dir == "./artifacts/train/cifar100_vit"
```

- [ ] **Step 2: Run the config compatibility test and confirm it fails for the expected reason**

Run:

```powershell
pytest tests/test_config_compat.py -v
```

Expected:
- FAIL with `ModuleNotFoundError: No module named 'vit_project.config'`
- or FAIL because the old defaults are still `./data` and `./outputs/...`

- [ ] **Step 3: Create the canonical config implementation under `vit_project/config`**

Create `vit_project/config/experiment.py` with:

```python
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    checkpoint: str = "google/vit-base-patch16-224-in21k"
    num_classes: int = 100
    use_pretrained: bool = True
    image_size: int = 224
    patch_size: int = 16
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12


@dataclass
class DataConfig:
    dataset_name: str = "cifar100"
    data_dir: str = "./artifacts/data"
    batch_size: int = 16
    eval_batch_size: int = 32
    num_workers: int = 0
    download: bool = True
    max_train_samples: int | None = None
    max_eval_samples: int | None = None


@dataclass
class TrainingConfig:
    output_dir: str = "./artifacts/train/cifar100_vit"
    num_train_epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    logging_steps: int = 20
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    save_total_limit: int = 1
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "accuracy"
    fp16: bool = False


@dataclass
class ExperimentConfig:
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_dataclass(dataclass_type, values: dict[str, Any] | None):
    values = values or {}
    allowed = {field.name for field in fields(dataclass_type)}
    filtered = {key: value for key, value in values.items() if key in allowed}
    return dataclass_type(**filtered)


def build_experiment_config(payload: dict[str, Any] | None = None) -> ExperimentConfig:
    payload = payload or {}
    return ExperimentConfig(
        model=_build_dataclass(ModelConfig, payload.get("model")),
        data=_build_dataclass(DataConfig, payload.get("data")),
        training=_build_dataclass(TrainingConfig, payload.get("training")),
    )


def load_experiment_config(source: str | Path | dict[str, Any]) -> ExperimentConfig:
    if isinstance(source, dict):
        return build_experiment_config(source)

    path = Path(source)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return build_experiment_config(payload)
```

Create `vit_project/config/__init__.py` with:

```python
from .experiment import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
    build_experiment_config,
    load_experiment_config,
)

__all__ = [
    "DataConfig",
    "ExperimentConfig",
    "ModelConfig",
    "TrainingConfig",
    "build_experiment_config",
    "load_experiment_config",
]
```

- [ ] **Step 4: Turn the root `config.py` into a compatibility re-export module**

Replace `config.py` with:

```python
from vit_project.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
    build_experiment_config,
    load_experiment_config,
)

__all__ = [
    "DataConfig",
    "ExperimentConfig",
    "ModelConfig",
    "TrainingConfig",
    "build_experiment_config",
    "load_experiment_config",
]
```

- [ ] **Step 5: Re-run the config compatibility test and confirm it passes**

Run:

```powershell
pytest tests/test_config_compat.py -v
```

Expected:
- PASS with 2 passed tests

- [ ] **Step 6: Commit the config extraction**

Run:

```powershell
git add config.py vit_project/config tests/test_config_compat.py
git commit -m "refactor: extract config package with root compatibility"
```

### Task 3: Extract Evaluation Helpers into `vit_project.eval`

**Files:**
- Create: `vit_project/eval/__init__.py`
- Create: `vit_project/eval/metrics.py`
- Create: `vit_project/eval/io.py`
- Create: `tests/test_eval_utils.py`

- [ ] **Step 1: Write the failing tests for the evaluation package**

Create `tests/test_eval_utils.py` with:

```python
import json

import numpy as np

from vit_project.eval import compute_metrics, save_metrics


def test_compute_metrics_returns_accuracy_and_macro_f1():
    logits = np.array(
        [
            [4.0, 1.0, 0.2],
            [0.2, 3.0, 0.5],
            [0.1, 0.4, 2.2],
            [2.0, 1.5, 0.4],
        ]
    )
    labels = np.array([0, 1, 2, 1])

    metrics = compute_metrics((logits, labels))

    assert metrics["accuracy"] == 0.75
    assert round(metrics["macro_f1"], 4) == 0.7778


def test_save_metrics_writes_eval_metrics_json(tmp_path):
    metrics_path = save_metrics({"accuracy": 1.0}, tmp_path / "nested")

    assert metrics_path.name == "eval_metrics.json"
    assert metrics_path.exists()
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == {"accuracy": 1.0}
```

- [ ] **Step 2: Run the evaluation tests and confirm they fail because the package does not exist yet**

Run:

```powershell
pytest tests/test_eval_utils.py -v
```

Expected:
- FAIL with `ModuleNotFoundError: No module named 'vit_project.eval'`

- [ ] **Step 3: Implement the evaluation package**

Create `vit_project/eval/metrics.py` with:

```python
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(eval_pred) -> dict[str, float]:
    if hasattr(eval_pred, "predictions"):
        logits = eval_pred.predictions
        labels = eval_pred.label_ids
    else:
        logits, labels = eval_pred

    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
    }
```

Create `vit_project/eval/io.py` with:

```python
from __future__ import annotations

import json
from pathlib import Path


def save_metrics(metrics: dict[str, float], output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path / "eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics_path
```

Create `vit_project/eval/__init__.py` with:

```python
from .io import save_metrics
from .metrics import compute_metrics

__all__ = ["compute_metrics", "save_metrics"]
```

- [ ] **Step 4: Re-run the evaluation tests and confirm they pass**

Run:

```powershell
pytest tests/test_eval_utils.py -v
```

Expected:
- PASS with 2 passed tests

- [ ] **Step 5: Commit the evaluation package extraction**

Run:

```powershell
git add vit_project/eval tests/test_eval_utils.py
git commit -m "refactor: extract evaluation helpers"
```

### Task 4: Move Training Logic into `vit_project.train`

**Files:**
- Create: `vit_project/train/__init__.py`
- Create: `vit_project/train/arguments.py`
- Create: `vit_project/train/datasets.py`
- Create: `vit_project/train/pipeline.py`
- Create: `vit_project/train/cli.py`
- Create: `tests/test_train_package.py`

- [ ] **Step 1: Write the failing tests for the internal training package**

Create `tests/test_train_package.py` with:

```python
from vit_project.train import (
    build_image_transform,
    build_label_mappings,
    build_model_from_config,
    build_training_arguments,
    parse_args,
)
from vit_project.config import load_experiment_config


def test_parse_args_uses_existing_default_config_path(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train.py"])
    args = parse_args()

    assert args.config == "configs/cifar100_vit.yaml"


def test_build_training_arguments_uses_artifact_output_dir():
    config = load_experiment_config({"training": {}})

    training_args = build_training_arguments(config)

    assert training_args.output_dir == "./artifacts/train/cifar100_vit"


def test_build_label_mappings_returns_bidirectional_lookup():
    id2label, label2id = build_label_mappings(["apple", "bear", "cat"])

    assert id2label == {0: "apple", 1: "bear", 2: "cat"}
    assert label2id == {"apple": 0, "bear": 1, "cat": 2}
```

- [ ] **Step 2: Run the training package tests and confirm they fail because the package is missing**

Run:

```powershell
pytest tests/test_train_package.py -v
```

Expected:
- FAIL with `ModuleNotFoundError: No module named 'vit_project.train'`

- [ ] **Step 3: Create the dataset and transform module**

Create `vit_project/train/datasets.py` with:

```python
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
    from torchvision.datasets import CIFAR10, CIFAR100

    registry = {"cifar10": CIFAR10, "cifar100": CIFAR100}
    normalized = dataset_name.lower()
    if normalized not in registry:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return registry[normalized]


def maybe_limit_dataset(dataset: Dataset, max_samples: int | None) -> Dataset:
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    return Subset(dataset, range(max_samples))


def build_datasets(config: ExperimentConfig, processor) -> tuple[Dataset, Dataset, list[str]]:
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
```

- [ ] **Step 4: Create the training arguments and pipeline modules**

Create `vit_project/train/arguments.py` with:

```python
from __future__ import annotations

import inspect

import torch
from transformers import TrainingArguments

from vit_project.config import ExperimentConfig


def build_training_arguments(config: ExperimentConfig) -> TrainingArguments:
    kwargs = {
        "output_dir": config.training.output_dir,
        "per_device_train_batch_size": config.data.batch_size,
        "per_device_eval_batch_size": config.data.eval_batch_size,
        "num_train_epochs": config.training.num_train_epochs,
        "learning_rate": config.training.learning_rate,
        "weight_decay": config.training.weight_decay,
        "warmup_ratio": config.training.warmup_ratio,
        "logging_steps": config.training.logging_steps,
        "save_strategy": config.training.save_strategy,
        "save_total_limit": config.training.save_total_limit,
        "load_best_model_at_end": config.training.load_best_model_at_end,
        "metric_for_best_model": config.training.metric_for_best_model,
        "fp16": config.training.fp16 and torch.cuda.is_available(),
        "seed": config.training.seed,
        "remove_unused_columns": False,
        "report_to": [],
        "dataloader_num_workers": config.data.num_workers,
    }

    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = config.training.eval_strategy
    else:
        kwargs["evaluation_strategy"] = config.training.eval_strategy

    return TrainingArguments(**kwargs)
```

Create `vit_project/train/pipeline.py` with:

```python
from __future__ import annotations

from transformers import DefaultDataCollator, Trainer, ViTConfig, set_seed

from vit_project.config import ExperimentConfig
from vit_project.eval import compute_metrics, save_metrics
from vit_project.models import build_vit_classifier
from vit_project.train.arguments import build_training_arguments
from vit_project.train.datasets import build_datasets, build_label_mappings, build_processor_from_config


def build_model_from_config(
    config: ExperimentConfig,
    id2label: dict[int, str] | None = None,
    label2id: dict[str, int] | None = None,
):
    if config.model.use_pretrained:
        return build_vit_classifier(
            checkpoint=config.model.checkpoint,
            num_classes=config.model.num_classes,
            id2label=id2label,
            label2id=label2id,
        )

    vit_config = ViTConfig(
        image_size=config.model.image_size,
        patch_size=config.model.patch_size,
        num_channels=3,
        hidden_size=config.model.hidden_size,
        intermediate_size=config.model.intermediate_size,
        num_hidden_layers=config.model.num_hidden_layers,
        num_attention_heads=config.model.num_attention_heads,
        num_labels=config.model.num_classes,
        id2label=id2label,
        label2id=label2id,
    )
    return build_vit_classifier(
        config=vit_config,
        num_classes=config.model.num_classes,
        id2label=id2label,
        label2id=label2id,
    )


def run_training(config: ExperimentConfig) -> dict[str, float]:
    set_seed(config.training.seed)

    processor = build_processor_from_config(config)
    train_dataset, eval_dataset, class_names = build_datasets(config, processor)

    config.model.num_classes = len(class_names)
    id2label, label2id = build_label_mappings(class_names)
    model = build_model_from_config(config, id2label=id2label, label2id=label2id)

    trainer = Trainer(
        model=model,
        args=build_training_arguments(config),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DefaultDataCollator(return_tensors="pt"),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(config.training.output_dir)
    save_metrics(metrics, config.training.output_dir)
    return metrics
```

- [ ] **Step 5: Create the CLI and package export modules**

Create `vit_project/train/cli.py` with:

```python
from __future__ import annotations

import argparse

from vit_project.config import load_experiment_config
from vit_project.train.pipeline import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a ViT classifier on CIFAR datasets.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cifar100_vit.yaml",
        help="Path to the experiment YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    run_training(config)
```

Create `vit_project/train/__init__.py` with:

```python
from .arguments import build_training_arguments
from .cli import main, parse_args
from .datasets import (
    SimpleImageProcessor,
    TorchVisionImageClassificationDataset,
    build_datasets,
    build_image_transform,
    build_label_mappings,
    build_processor_from_config,
    get_torchvision_dataset_class,
    maybe_limit_dataset,
)
from .pipeline import build_model_from_config, run_training

__all__ = [
    "SimpleImageProcessor",
    "TorchVisionImageClassificationDataset",
    "build_datasets",
    "build_image_transform",
    "build_label_mappings",
    "build_model_from_config",
    "build_processor_from_config",
    "build_training_arguments",
    "get_torchvision_dataset_class",
    "main",
    "maybe_limit_dataset",
    "parse_args",
    "run_training",
]
```

- [ ] **Step 6: Re-run the new training package tests and confirm they pass**

Run:

```powershell
pytest tests/test_train_package.py -v
```

Expected:
- PASS with 3 passed tests

- [ ] **Step 7: Commit the internal training package split**

Run:

```powershell
git add vit_project/train tests/test_train_package.py
git commit -m "refactor: split training pipeline into package modules"
```

### Task 5: Restore Root Compatibility and Update Config Paths

**Files:**
- Modify: `train.py`
- Modify: `config.py`
- Modify: `configs/cifar100_vit.yaml`
- Modify: `configs/cifar10_vit.yaml`
- Modify: `configs/cifar10_vit_local_debug.yaml`
- Modify: `README.md`
- Modify: `tests/test_training_pipeline.py`

- [ ] **Step 1: Extend the existing training test to protect root compatibility imports**

Replace `tests/test_training_pipeline.py` with:

```python
import torch
import numpy as np
from PIL import Image

from config import load_experiment_config
from train import (
    build_image_transform,
    build_label_mappings,
    build_model_from_config,
    build_training_arguments,
    compute_metrics,
    parse_args,
)
from vit_project.eval import save_metrics


def test_load_experiment_config_reads_nested_yaml():
    config = load_experiment_config("configs/cifar100_vit.yaml")

    assert config.data.dataset_name == "cifar100"
    assert config.model.num_classes == 100
    assert config.model.use_pretrained is True
    assert config.data.batch_size == 16
    assert config.training.learning_rate == 0.00002
    assert config.training.num_train_epochs == 3


def test_build_model_from_non_pretrained_config_produces_expected_logits_shape():
    config = load_experiment_config(
        {
            "model": {
                "checkpoint": "google/vit-base-patch16-224-in21k",
                "num_classes": 10,
                "use_pretrained": False,
                "image_size": 32,
                "patch_size": 16,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            "data": {"dataset_name": "cifar10", "batch_size": 4},
            "training": {"num_train_epochs": 1},
        }
    )

    model = build_model_from_config(config)
    pixel_values = torch.randn(2, 3, 32, 32)

    outputs = model(pixel_values=pixel_values)

    assert outputs.logits.shape == (2, 10)


def test_build_label_mappings_creates_consistent_bidirectional_lookup():
    class_names = ["apple", "bear", "cat"]

    id2label, label2id = build_label_mappings(class_names)

    assert id2label == {0: "apple", 1: "bear", 2: "cat"}
    assert label2id == {"apple": 0, "bear": 1, "cat": 2}


def test_compute_metrics_returns_accuracy_and_macro_f1():
    logits = np.array(
        [
            [4.0, 1.0, 0.2],
            [0.2, 3.0, 0.5],
            [0.1, 0.4, 2.2],
            [2.0, 1.5, 0.4],
        ]
    )
    labels = np.array([0, 1, 2, 1])

    metrics = compute_metrics((logits, labels))

    assert metrics["accuracy"] == 0.75
    assert round(metrics["macro_f1"], 4) == 0.7778


def test_build_image_transform_returns_processor_pixel_values():
    class DummyProcessor:
        def __call__(self, image, return_tensors="pt"):
            assert return_tensors == "pt"
            assert image.size == (32, 32)
            return {"pixel_values": torch.ones(1, 3, 32, 32)}

    transform = build_image_transform(DummyProcessor())
    image = Image.new("RGB", (32, 32), color="white")

    pixel_values = transform(image)

    assert pixel_values.shape == (3, 32, 32)
    assert torch.all(pixel_values == 1)


def test_build_training_arguments_uses_yaml_artifact_output_dir():
    config = load_experiment_config("configs/cifar100_vit.yaml")

    training_args = build_training_arguments(config)

    assert training_args.output_dir == "./artifacts/train/cifar100_vit"


def test_parse_args_defaults_to_existing_config_file(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train.py"])

    args = parse_args()

    assert args.config == "configs/cifar100_vit.yaml"


def test_save_metrics_writes_into_artifact_directory(tmp_path):
    output_dir = tmp_path / "artifacts" / "train" / "run-1"

    metrics_path = save_metrics({"accuracy": 0.5}, output_dir)

    assert metrics_path == output_dir / "eval_metrics.json"
```

- [ ] **Step 2: Run the updated training pipeline tests and confirm they fail because the root compatibility layer is incomplete**

Run:

```powershell
pytest tests/test_training_pipeline.py -v
```

Expected:
- FAIL because root `train.py` does not yet re-export the split functions
- or FAIL because YAML paths still point at legacy `./data` and `./outputs/...`

- [ ] **Step 3: Turn the root `train.py` into a compatibility module that re-exports the package API**

Replace `train.py` with:

```python
from vit_project.eval import compute_metrics, save_metrics
from vit_project.train import (
    SimpleImageProcessor,
    TorchVisionImageClassificationDataset,
    build_datasets,
    build_image_transform,
    build_label_mappings,
    build_model_from_config,
    build_processor_from_config,
    build_training_arguments,
    get_torchvision_dataset_class,
    main,
    maybe_limit_dataset,
    parse_args,
    run_training,
)

__all__ = [
    "SimpleImageProcessor",
    "TorchVisionImageClassificationDataset",
    "build_datasets",
    "build_image_transform",
    "build_label_mappings",
    "build_model_from_config",
    "build_processor_from_config",
    "build_training_arguments",
    "compute_metrics",
    "get_torchvision_dataset_class",
    "main",
    "maybe_limit_dataset",
    "parse_args",
    "run_training",
    "save_metrics",
]


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Update the YAML configs to use the artifact tree explicitly**

Set the path fields in each config file to:

`configs/cifar100_vit.yaml`

```yaml
data:
  dataset_name: cifar100
  data_dir: ./artifacts/data
  batch_size: 16
  eval_batch_size: 32
  num_workers: 0
  download: true

training:
  output_dir: ./artifacts/train/cifar100_vit
  num_train_epochs: 3
  learning_rate: 2.0e-5
  weight_decay: 0.01
  warmup_ratio: 0.1
  seed: 42
  logging_steps: 20
  eval_strategy: epoch
  save_strategy: epoch
  save_total_limit: 1
  load_best_model_at_end: true
  metric_for_best_model: accuracy
  fp16: false
```

`configs/cifar10_vit.yaml`

```yaml
data:
  dataset_name: cifar10
  data_dir: ./artifacts/data
  batch_size: 16
  eval_batch_size: 32
  num_workers: 0
  download: true

training:
  output_dir: ./artifacts/train/cifar10_vit
  num_train_epochs: 3
  learning_rate: 2.0e-5
  weight_decay: 0.01
  warmup_ratio: 0.1
  seed: 42
  logging_steps: 20
  eval_strategy: epoch
  save_strategy: epoch
  save_total_limit: 1
  load_best_model_at_end: true
  metric_for_best_model: accuracy
  fp16: false
```

`configs/cifar10_vit_local_debug.yaml`

```yaml
data:
  dataset_name: cifar10
  data_dir: ./artifacts/data
  batch_size: 4
  eval_batch_size: 4
  num_workers: 0
  download: false
  max_train_samples: 16
  max_eval_samples: 8

training:
  output_dir: ./artifacts/train/cifar10_vit_local_debug
  num_train_epochs: 1
  learning_rate: 1.0e-4
  weight_decay: 0.0
  warmup_ratio: 0.0
  seed: 42
  logging_steps: 1
  eval_strategy: epoch
  save_strategy: no
  save_total_limit: 1
  load_best_model_at_end: false
  metric_for_best_model: accuracy
  fp16: false
```

- [ ] **Step 5: Update the README usage examples so the documented paths match the new layout**

Add or replace the usage section in `README.md` with:

````markdown
## Project layout

- `vit_project/models/`: stable model API
- `vit_project/config/`: experiment config loading
- `vit_project/train/`: training pipeline internals
- `vit_project/eval/`: evaluation helpers
- `artifacts/`: local-only runtime outputs, datasets, and checkpoints

## Training

Existing entry points still work:

```bash
python train.py --config configs/cifar100_vit.yaml
```

Common imports also remain stable:

```python
from config import load_experiment_config
from vit_project.models import build_vit_classifier
```
````

- [ ] **Step 6: Re-run the updated root compatibility tests and confirm they pass**

Run:

```powershell
pytest tests/test_training_pipeline.py tests/test_config_compat.py tests/test_eval_utils.py tests/test_train_package.py -v
```

Expected:
- PASS for all four test files

- [ ] **Step 7: Commit the compatibility layer and config path updates**

Run:

```powershell
git add train.py config.py configs README.md tests/test_training_pipeline.py
git commit -m "refactor: preserve root entrypoints after repo split"
```

### Task 6: End-to-End Verification and Push Readiness

**Files:**
- Modify: none

- [ ] **Step 1: Run the full targeted test suite from a clean shell**

Run:

```powershell
pytest tests/test_config_compat.py tests/test_eval_utils.py tests/test_train_package.py tests/test_training_pipeline.py tests/test_vit_classifier.py -v
```

Expected:
- PASS with zero failures

- [ ] **Step 2: Run a CLI smoke check to confirm the root command still works**

Run:

```powershell
python train.py --help
```

Expected:
- exit code 0
- help text includes `--config`

- [ ] **Step 3: Verify the rewritten branch no longer tracks blocked blobs**

Run:

```powershell
git diff --name-only origin/main..HEAD
git ls-files | Select-String -Pattern '__pycache__|pytest-cache|data/cifar-100-python|outputs/'
git rev-list --objects HEAD | Select-String -Pattern 'model.safetensors|optimizer.pt|cifar-100-python.tar.gz'
```

Expected:
- `git diff --name-only` lists only source files, configs, tests, docs, and report assets
- `git ls-files` returns no cache or local artifact matches
- `git rev-list --objects HEAD` returns no offending large artifact paths

- [ ] **Step 4: Push only after the branch is proven clean**

Run:

```powershell
git push origin main
```

Expected:
- push succeeds without GitHub's `GH001` large file rejection

- [ ] **Step 5: If the push fails again, capture evidence before changing code**

Run:

```powershell
git log --oneline --decorate origin/main..HEAD
git rev-list --objects HEAD | Sort-Object
```

Expected:
- enough evidence to identify any remaining tracked path before attempting another rewrite
