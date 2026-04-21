import torch
from transformers import ViTConfig

from vit_project.models import ViTClassifier, build_vit_classifier


def make_test_config(num_labels: int = 5) -> ViTConfig:
    return ViTConfig(
        image_size=32,
        patch_size=16,
        num_channels=3,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_labels=num_labels,
    )


def test_vit_classifier_from_config_produces_expected_logits_shape():
    config = make_test_config(num_labels=5)
    model = ViTClassifier.from_config(config)
    pixel_values = torch.randn(2, 3, 32, 32)

    outputs = model(pixel_values)

    assert outputs.logits.shape == (2, 5)


def test_vit_classifier_replaces_classification_head_for_target_num_classes():
    config = make_test_config(num_labels=3)

    model = build_vit_classifier(config=config, num_classes=7)

    assert model.num_labels == 7
    assert model.model.classifier.out_features == 7


def test_vit_classifier_can_return_hidden_states():
    config = make_test_config(num_labels=4)
    model = ViTClassifier.from_config(config)
    pixel_values = torch.randn(2, 3, 32, 32)

    outputs = model(pixel_values, output_hidden_states=True)

    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == config.num_hidden_layers + 1
    assert outputs.hidden_states[-1].shape == (2, 5, config.hidden_size)


def test_vit_classifier_auto_interpolates_for_larger_inputs():
    config = make_test_config(num_labels=3)
    model = ViTClassifier.from_config(config)
    pixel_values = torch.randn(2, 3, 64, 64)

    outputs = model(pixel_values)

    assert outputs.logits.shape == (2, 3)
