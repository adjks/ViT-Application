from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """模型相关配置。

    这一部分主要控制 ViT 本身的来源和结构：
    - 如果 `use_pretrained=True`，就从 Hugging Face checkpoint 加载预训练模型
    - 如果 `use_pretrained=False`，就按下面这些超参数构建一个本地小模型
    """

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
    """数据相关配置。

    这一部分负责控制：
    - 使用哪个数据集
    - 数据下载/存放路径
    - 训练和评估 batch size
    - 是否截断样本数量做快速测试
    """

    dataset_name: str = "cifar100"
    data_dir: str = "./data"
    batch_size: int = 16
    eval_batch_size: int = 32
    num_workers: int = 0
    download: bool = True
    max_train_samples: int | None = None
    max_eval_samples: int | None = None


@dataclass
class TrainingConfig:
    """训练过程相关配置。

    这一部分基本对应 Hugging Face `TrainingArguments` 的核心字段，
    包括学习率、训练轮数、日志频率、保存策略和是否加载最佳模型等。
    """

    output_dir: str = "./outputs/cifar100_vit"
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
    """完整实验配置。

    为了让代码结构更清晰，我们把实验配置拆成三块：
    - `model`：模型结构和权重来源
    - `data`：数据集和 dataloader 相关参数
    - `training`：训练过程参数
    """

    model: ModelConfig
    data: DataConfig
    training: TrainingConfig

    def to_dict(self) -> dict[str, Any]:
        """把 dataclass 配置对象转成普通字典，方便保存到日志或 checkpoint。"""

        return asdict(self)


def _build_dataclass(dataclass_type, values: dict[str, Any] | None):
    """根据字典内容构建指定的 dataclass。

    这里会自动过滤掉不属于该 dataclass 的字段，
    这样即使 YAML 里多写了一些无关项，也不会直接报错。
    """

    values = values or {}
    allowed = {field.name for field in fields(dataclass_type)}
    filtered = {key: value for key, value in values.items() if key in allowed}
    return dataclass_type(**filtered)


def build_experiment_config(payload: dict[str, Any] | None = None) -> ExperimentConfig:
    """从原始字典构建完整的实验配置对象。"""

    payload = payload or {}
    return ExperimentConfig(
        model=_build_dataclass(ModelConfig, payload.get("model")),
        data=_build_dataclass(DataConfig, payload.get("data")),
        training=_build_dataclass(TrainingConfig, payload.get("training")),
    )


def load_experiment_config(source: str | Path | dict[str, Any]) -> ExperimentConfig:
    """加载实验配置。

    支持两种输入：
    - 直接传入字典
    - 传入 YAML 文件路径
    """

    if isinstance(source, dict):
        return build_experiment_config(source)

    path = Path(source)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return build_experiment_config(payload)
