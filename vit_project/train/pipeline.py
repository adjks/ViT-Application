from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F
from transformers import DefaultDataCollator, Trainer as HFTrainer, ViTConfig, set_seed

from vit_project.config import ExperimentConfig
from vit_project.eval import compute_metrics, save_metrics
from vit_project.models import build_vit_classifier
from vit_project.train.arguments import build_training_arguments
from vit_project.train.datasets import (
    build_label_mappings,
    build_processor_from_config,
    build_training_data,
)


class SoftTargetViTTrainer(HFTrainer):
    def __init__(self, *args, interpolate_pos_encoding: bool | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.interpolate_pos_encoding = interpolate_pos_encoding

    def compute_loss(self, model, inputs, return_outputs: bool = False, num_items_in_batch=None):
        labels = inputs.get("labels")
        model_inputs = {key: value for key, value in inputs.items() if key != "labels"}
        if self.interpolate_pos_encoding is not None:
            model_inputs.setdefault("interpolate_pos_encoding", self.interpolate_pos_encoding)

        outputs = model(**model_inputs)
        logits = outputs.logits

        if labels is None:
            loss = getattr(outputs, "loss", None)
        else:
            labels = labels.to(logits.device)
            if labels.dtype.is_floating_point and labels.ndim == 2:
                loss = -(labels * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            else:
                loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1))

        if return_outputs:
            return loss, outputs
        return loss


Trainer = SoftTargetViTTrainer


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
    train_dataset, eval_dataset, class_names, data_collator = build_training_data(config, processor)

    id2label, label2id = build_label_mappings(class_names)
    runtime_config = replace(
        config,
        model=replace(config.model, num_classes=len(class_names)),
    )
    model = build_model_from_config(runtime_config, id2label=id2label, label2id=label2id)

    trainer = Trainer(
        model=model,
        args=build_training_arguments(runtime_config),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator or DefaultDataCollator(return_tensors="pt"),
        compute_metrics=compute_metrics,
        interpolate_pos_encoding=config.data.fine_tune_size is not None,
    )

    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(runtime_config.training.output_dir)
    save_metrics(metrics, runtime_config.training.output_dir)
    return metrics
