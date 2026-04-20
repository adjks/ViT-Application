from vit_project.config import load_experiment_config
from vit_project.train import (
    build_image_transform,
    build_label_mappings,
    build_model_from_config,
    build_training_arguments,
    parse_args,
)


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
