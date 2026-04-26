from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from config import ExperimentConfig
from experiments.train_sahgm import run_training


@dataclass
class FederatedRoundTrainer:
    config: ExperimentConfig

    def fit(self) -> Dict[str, object]:
        return run_training(self.config)
