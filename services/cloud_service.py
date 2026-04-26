from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

from config import ExperimentConfig
from core.alignment.semantic_alignment import SemanticAnchorBank
from core.federated.server import CloudServer


@dataclass
class CloudAggregationService:
    config: ExperimentConfig

    def __post_init__(self) -> None:
        self.server = CloudServer(
            config=self.config,
            anchor_bank=SemanticAnchorBank(
                num_anchors=self.config.num_anchors,
                hidden_dim=self.config.hidden_dim,
                momentum=self.config.anchor_momentum,
            ),
        )

    def aggregate(self, client_updates: Iterable[Dict[str, object]]) -> Dict[str, object]:
        return self.server.aggregate_round(client_updates)
