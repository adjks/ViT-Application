from __future__ import annotations

import argparse
import inspect
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset, Subset
from transformers import DefaultDataCollator, Trainer, TrainingArguments, ViTConfig, set_seed

from config import ExperimentConfig, load_experiment_config
from vit_project.models import build_vit_classifier, load_vit_image_processor


@dataclass
class SimpleImageProcessor:
    """离线或本地调试时使用的简化版图像预处理器。

    这个类尽量保留 ViT 预处理里最重要的几步：
    1. 将图片缩放到固定大小
    2. 转成张量
    3. 对 RGB 三个通道做归一化

    它只会在 `use_pretrained=False` 时启用，
    这样即使没有下载 Hugging Face 的 processor，也能先做本地调试。
    """

    image_size: int
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    def __call__(self, image, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        if return_tensors != "pt":
            raise ValueError("SimpleImageProcessor 目前只支持 return_tensors='pt'。")

        image = image.convert("RGB")
        image = image.resize((self.image_size, self.image_size))

        tensor = torch.tensor(list(image.getdata()), dtype=torch.float32)
        tensor = tensor.view(self.image_size, self.image_size, 3).permute(2, 0, 1) / 255.0

        mean = torch.tensor(self.image_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(self.image_std, dtype=torch.float32).view(3, 1, 1)
        pixel_values = (tensor - mean) / std

        return {"pixel_values": pixel_values.unsqueeze(0)}


class TorchVisionImageClassificationDataset(Dataset):
    """将 torchvision 数据集样本包装成 Trainer 可直接使用的格式。

    Hugging Face Trainer 希望每个样本都是一个字典，
    其中的键名需要和模型 forward 的输入保持一致。
    对图像分类来说，最关键的两个字段是：
    - `pixel_values`：预处理后的图像张量
    - `labels`：整数形式的类别编号
    """

    def __init__(self, base_dataset: Dataset) -> None:
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        pixel_values, label = self.base_dataset[index]
        return {"pixel_values": pixel_values, "labels": label}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 Hugging Face Trainer 在 CIFAR 数据集上微调 ViT 分类模型。"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cifar100_vit.yaml",
        help="实验 YAML 配置文件路径。",
    )
    return parser.parse_args()


def build_model_from_config(
    config: ExperimentConfig,
    id2label: dict[int, str] | None = None,
    label2id: dict[str, int] | None = None,
):
    """根据配置构建 ViT 模型。

    这里有两条路径：
    1. `use_pretrained=True`
       这是项目真正要用的路径：从预训练 ViT checkpoint 出发，
       然后在 CIFAR-100 或其他下游数据集上做微调。
    2. `use_pretrained=False`
       这是为了离线调试和 smoke test 保留的小模型路径，
       不依赖在线下载权重。
    """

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


def build_image_transform(processor):
    """把 PIL 图片转成 ViT 所需的 `pixel_values` 张量。"""

    def transform(image):
        encoded = processor(image, return_tensors="pt")
        return encoded["pixel_values"].squeeze(0)

    return transform


def build_processor_from_config(config: ExperimentConfig):
    """根据配置选择合适的图像预处理器。

    如果是微调预训练 ViT，就尽量复用对应 checkpoint 的 processor，
    这样输入尺寸和归一化方式才能和原模型保持一致。
    如果是离线/本地调试，就退回到上面的简化版 processor。
    """

    if config.model.use_pretrained:
        return load_vit_image_processor(config.model.checkpoint)
    return SimpleImageProcessor(image_size=config.model.image_size)


def build_label_mappings(class_names: list[str]) -> tuple[dict[int, str], dict[str, int]]:
    """构建 Hugging Face 分类模型常用的双向标签映射表。"""

    id2label = {index: name for index, name in enumerate(class_names)}
    label2id = {name: index for index, name in id2label.items()}
    return id2label, label2id


def compute_metrics(eval_pred) -> dict[str, float]:
    """计算和作业风格一致的基础分类指标。"""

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


def get_torchvision_dataset_class(dataset_name: str):
    """根据配置里的数据集名字选择对应的 torchvision 数据集类。"""

    try:
        from torchvision.datasets import CIFAR10, CIFAR100
    except ImportError as exc:
        raise ImportError(
            "这个 CIFAR 微调示例依赖 torchvision。"
            "请先执行 `pip install torchvision` 或 `pip install -r requirements.txt`。"
        ) from exc

    registry = {
        "cifar10": CIFAR10,
        "cifar100": CIFAR100,
    }
    normalized = dataset_name.lower()
    if normalized not in registry:
        raise ValueError(f"暂不支持的数据集名称：{dataset_name}")
    return registry[normalized]


def maybe_limit_dataset(dataset: Dataset, max_samples: int | None) -> Dataset:
    """可选地截断数据集大小，方便快速做 smoke test。"""

    if max_samples is None or max_samples >= len(dataset):
        return dataset
    return Subset(dataset, range(max_samples))


def build_datasets(
    config: ExperimentConfig,
    processor,
) -> tuple[Dataset, Dataset, list[str]]:
    """构建 Trainer 所需的训练集和验证集。

    torchvision 原始数据集返回的是 `(image, label)` 二元组。
    我们先对图片应用 ViT 预处理，
    再包装成 Trainer 能直接接收的字典格式：
    `pixel_values` 和 `labels`。
    """

    dataset_class = get_torchvision_dataset_class(config.data.dataset_name)
    transform = build_image_transform(processor)

    # 对 CIFAR 这类 torchvision 数据集来说：
    # `train=True` 代表训练集，`train=False` 代表测试集。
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

    # torchvision 数据集通常会通过 `.classes` 提供可读的类别名称。
    # 我们把这些名称也传进模型配置，后续看预测结果和做分析会更直观。
    class_names = list(getattr(train_base, "classes", [str(i) for i in range(config.model.num_classes)]))

    # Trainer 最喜欢的输入形式就是一个字典样本，
    # 所以这里额外做一层包装，把每个样本改成：
    # {"pixel_values": ..., "labels": ...}
    train_dataset = TorchVisionImageClassificationDataset(
        maybe_limit_dataset(train_base, config.data.max_train_samples)
    )
    eval_dataset = TorchVisionImageClassificationDataset(
        maybe_limit_dataset(eval_base, config.data.max_eval_samples)
    )
    return train_dataset, eval_dataset, class_names


def build_training_arguments(config: ExperimentConfig) -> TrainingArguments:
    """把 YAML 配置翻译成 Hugging Face 的 TrainingArguments。

    这里故意写得和你之前作业里的微调流程接近：
    读完配置之后，后面的实验过程基本就是
    `TrainingArguments + Trainer` 的标准写法。
    """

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

    training_args_signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in training_args_signature.parameters:
        kwargs["eval_strategy"] = config.training.eval_strategy
    else:
        kwargs["evaluation_strategy"] = config.training.eval_strategy

    return TrainingArguments(**kwargs)


def save_metrics(metrics: dict[str, float], output_dir: str) -> Path:
    """把评估指标保存成 JSON，方便后续写报告时直接引用。"""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path / "eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics_path


def run_training(config: ExperimentConfig) -> dict[str, float]:
    """完整执行一次微调实验。

    高层流程如下：
    1. 加载合适的图像预处理器
    2. 构建 CIFAR 训练集和验证集
    3. 构建标签映射和 ViT 分类模型
    4. 创建 TrainingArguments 和 Trainer
    5. 执行微调、评估并保存结果
    """

    set_seed(config.training.seed)

    # 第一步：构建图像预处理器。
    # 对真正的微调实验来说，通常要复用预训练 checkpoint 对应的 processor，
    # 这样输入尺寸和归一化方式才不会和原模型错位。
    processor = build_processor_from_config(config)

    # 第二步：构建下游数据集。
    # 在你们项目里，这一步就对应“拿预训练 ViT 基准模型，
    # 然后切到 CIFAR-100 这样的数据集上做微调”。
    train_dataset, eval_dataset, class_names = build_datasets(config, processor)

    # 第三步：让分类头输出维度和下游任务类别数保持一致。
    config.model.num_classes = len(class_names)
    id2label, label2id = build_label_mappings(class_names)
    model = build_model_from_config(config, id2label=id2label, label2id=label2id)

    # 第四步：把整个实验交给 Hugging Face Trainer。
    # 这样代码风格会和你之前作业里的 fine-tuning 写法非常接近。
    trainer = Trainer(
        model=model,
        args=build_training_arguments(config),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DefaultDataCollator(return_tensors="pt"),
        compute_metrics=compute_metrics,
    )

    print("----- 开始训练 -----")
    trainer.train()
    print("----- 开始评估 -----")
    metrics = trainer.evaluate()

    # 同时保存模型权重和评估指标文件，
    # 这样后面写报告、画表格时可以直接引用。
    trainer.save_model(config.training.output_dir)
    metrics_path = save_metrics(metrics, config.training.output_dir)
    print(metrics)
    print(f"评估指标已保存到：{metrics_path}")
    return metrics


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    run_training(config)


if __name__ == "__main__":
    main()
