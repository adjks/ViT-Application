from __future__ import annotations

from dataclasses import replace

from transformers import DefaultDataCollator, Trainer, ViTConfig, set_seed

from vit_project.config import ExperimentConfig
from vit_project.eval import compute_metrics, save_metrics
from vit_project.models import build_vit_classifier
from vit_project.train.arguments import build_training_arguments
from vit_project.train.datasets import (
    build_datasets,
    build_label_mappings,
    build_processor_from_config,
)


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
        data_collator=DefaultDataCollator(return_tensors="pt"),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(runtime_config.training.output_dir)
    save_metrics(metrics, runtime_config.training.output_dir)
    return metrics
