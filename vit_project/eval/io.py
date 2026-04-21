from __future__ import annotations

import json
from pathlib import Path


def save_metrics(metrics: dict[str, float], output_dir: str | Path) -> Path:
    """Persist evaluation metrics to a stable JSON artifact."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_path = output_path / "eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics_path
