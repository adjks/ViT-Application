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
    pin_memory: bool = False
    drop_last: bool = False
    download: bool = True
    use_mixup: bool = False
    mixup_alpha: float = 0.2
    color_jitter_strength: float = 0.4
    randaugment_num_ops: int = 2
    randaugment_magnitude: int = 9
    fine_tune_size: int | None = None
    val_fraction: float = 0.2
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
