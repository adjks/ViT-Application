import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from vit_project.eval import compute_metrics, save_metrics


def test_compute_metrics_returns_accuracy_and_macro_f1():
    logits = np.array(
        [
            [4.0, 1.0, 0.2],
            [0.2, 3.0, 0.5],
            [0.1, 0.4, 2.2],
            [2.0, 1.5, 0.4],
        ]
    )
    labels = np.array([0, 1, 2, 1])

    metrics = compute_metrics((logits, labels))

    assert metrics["accuracy"] == 0.75
    assert round(metrics["macro_f1"], 4) == 0.7778


def test_compute_metrics_accepts_evalprediction_style_tuple_predictions():
    class DummyEvalPrediction:
        def __init__(self, predictions, label_ids):
            self.predictions = predictions
            self.label_ids = label_ids

    logits = np.array(
        [
            [4.0, 1.0, 0.2],
            [0.2, 3.0, 0.5],
            [0.1, 0.4, 2.2],
            [2.0, 1.5, 0.4],
        ]
    )
    labels = np.array([0, 1, 2, 1])

    eval_prediction = DummyEvalPrediction((logits, np.zeros_like(logits)), labels)
    metrics = compute_metrics(eval_prediction)

    assert metrics["accuracy"] == 0.75
    assert round(metrics["macro_f1"], 4) == 0.7778


def test_compute_metrics_accepts_evalprediction_style_array_predictions():
    class DummyEvalPrediction:
        def __init__(self, predictions, label_ids):
            self.predictions = predictions
            self.label_ids = label_ids

    logits = np.array(
        [
            [4.0, 1.0, 0.2],
            [0.2, 3.0, 0.5],
            [0.1, 0.4, 2.2],
            [2.0, 1.5, 0.4],
        ]
    )
    labels = np.array([0, 1, 2, 1])

    eval_prediction = DummyEvalPrediction(logits, labels)
    metrics = compute_metrics(eval_prediction)

    assert metrics["accuracy"] == 0.75
    assert round(metrics["macro_f1"], 4) == 0.7778


def test_save_metrics_writes_eval_metrics_json():
    metrics = {"accuracy": 0.75, "macro_f1": 0.7778}

    repo_root = Path(__file__).resolve().parents[1]
    temp_root = repo_root / "artifacts" / ".tmp_eval_utils" / uuid4().hex
    output_dir = temp_root / "nested"
    metrics_file = output_dir / "eval_metrics.json"

    assert not metrics_file.exists()
    metrics_path = save_metrics(metrics, output_dir)

    assert metrics_path == metrics_file
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == metrics
