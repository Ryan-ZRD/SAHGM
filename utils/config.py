from __future__ import annotations

from pathlib import Path

import yaml

from config import ExperimentConfig


def load_experiment_config(path: str) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return ExperimentConfig(**data)
