from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn
from transformers import AutoImageProcessor, ViTConfig, ViTForImageClassification


@dataclass(frozen=True)
class ViTBuildConfig:
    """ViT 模型构建时使用的默认配置。"""

    checkpoint: str = "google/vit-base-patch16-224-in21k"
    num_classes: int = 1000
    ignore_mismatched_sizes: bool = True


class ViTClassifier(nn.Module):
    """对 Hugging Face ViT 图像分类模型的轻量封装。"""

    def __init__(self, model: ViTForImageClassification) -> None:
        super().__init__()
        self.model = model

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str,
        num_classes: int,
        id2label: dict[int, str] | None = None,
        label2id: dict[str, int] | None = None,
        ignore_mismatched_sizes: bool = True,
        **kwargs: Any,
    ) -> "ViTClassifier":
        """从预训练 checkpoint 加载 ViT，并替换成下游任务需要的分类头。"""

        model = ViTForImageClassification.from_pretrained(
            checkpoint,
            num_labels=num_classes,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
            **kwargs,
        )
        return cls(model)

    @classmethod
    def from_config(
        cls,
        config: ViTConfig,
        num_classes: int | None = None,
        id2label: dict[int, str] | None = None,
        label2id: dict[str, int] | None = None,
    ) -> "ViTClassifier":
        """从本地 ViTConfig 构建模型，适合离线调试或小模型测试。"""

        config = ViTConfig.from_dict(config.to_dict())
        if num_classes is not None:
            config.num_labels = num_classes
        if id2label is not None:
            config.id2label = id2label
        if label2id is not None:
            config.label2id = label2id
        model = ViTForImageClassification(config)
        return cls(model)

    @property
    def num_labels(self) -> int:
        return self.model.num_labels

    @property
    def hidden_size(self) -> int:
        return self.model.config.hidden_size

    @property
    def classifier(self) -> nn.Module:
        return self.model.classifier

    def forward(
        self,
        pixel_values,
        labels=None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ):
        if pixel_values is not None and interpolate_pos_encoding is None:
            expected_size = self.model.config.image_size
            if isinstance(expected_size, (tuple, list)):
                expected_height, expected_width = expected_size
            else:
                expected_height = expected_width = int(expected_size)
            actual_height, actual_width = pixel_values.shape[-2:]
            interpolate_pos_encoding = (actual_height, actual_width) != (expected_height, expected_width)

        return self.model(
            pixel_values=pixel_values,
            labels=labels,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
            return_dict=return_dict,
            **kwargs,
        )


def build_vit_classifier(
    checkpoint: str | None = None,
    *,
    config: ViTConfig | None = None,
    num_classes: int,
    id2label: dict[int, str] | None = None,
    label2id: dict[str, int] | None = None,
    ignore_mismatched_sizes: bool = True,
    **kwargs: Any,
) -> ViTClassifier:
    """构建项目中统一使用的 ViT 分类模型入口。"""

    if config is not None:
        return ViTClassifier.from_config(
            config=config,
            num_classes=num_classes,
            id2label=id2label,
            label2id=label2id,
        )
    if checkpoint is None:
        checkpoint = ViTBuildConfig().checkpoint
    return ViTClassifier.from_pretrained(
        checkpoint=checkpoint,
        num_classes=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=ignore_mismatched_sizes,
        **kwargs,
    )


def load_vit_image_processor(checkpoint: str):
    """加载与指定 checkpoint 对应的图像预处理器。"""

    return AutoImageProcessor.from_pretrained(checkpoint)
