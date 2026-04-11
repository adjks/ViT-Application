from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn
from transformers import AutoImageProcessor, ViTConfig, ViTForImageClassification


@dataclass(frozen=True)
class ViTBuildConfig:
    checkpoint: str = "google/vit-base-patch16-224-in21k"
    num_classes: int = 1000
    ignore_mismatched_sizes: bool = True


class ViTClassifier(nn.Module):
    """Thin project wrapper around Hugging Face's ViT image classifier."""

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
    return AutoImageProcessor.from_pretrained(checkpoint)
