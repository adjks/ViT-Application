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
        "dataloader_pin_memory": config.data.pin_memory,
        "dataloader_drop_last": config.data.drop_last,
    }

    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = config.training.eval_strategy
    else:
        kwargs["evaluation_strategy"] = config.training.eval_strategy

    return TrainingArguments(**kwargs)
