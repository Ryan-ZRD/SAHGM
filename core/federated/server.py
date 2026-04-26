from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

from config import ExperimentConfig
from core.aggregation.hierarchical_gradient_mapping import HierarchicalGradientMapper
from core.alignment.semantic_alignment import SemanticAnchorBank


@dataclass
class CloudServer:
    config: ExperimentConfig
    anchor_bank: SemanticAnchorBank

    def __post_init__(self) -> None:
        self.mapper = HierarchicalGradientMapper(
            alpha_m=self.config.alpha_m,
            beta_m=self.config.beta_m,
            gamma_m=self.config.gamma_m,
        )

    def aggregate_round(self, client_updates: Iterable[Dict[str, object]]) -> Dict[str, object]:
        grouped: Dict[str, List[Dict[int, float]]] = {}
        anchor_payloads = []
        for update in client_updates:
            grouped.setdefault(str(update["capability"]), []).append(update["layer_updates"])
            if update["anchor_embeddings"]:
                anchor_payloads.append(update["anchor_embeddings"])

        aggregated = self.mapper.aggregate(
            grouped_updates=grouped,
            shared_layers=self.config.shared_layers,
            max_present_layer=max(self.config.vehicle_profiles.values()),
            cloud_layers=self.config.cloud_layers,
        )

        if anchor_payloads:
            anchor_count = min(self.config.num_anchors, len(anchor_payloads[0]))
            averaged_embeddings = []
            for anchor_id in range(anchor_count):
                dims = len(anchor_payloads[0][anchor_id])
                averaged_embeddings.append(
                    [
                        sum(payload[anchor_id][dim_id] for payload in anchor_payloads) / len(anchor_payloads)
                        for dim_id in range(dims)
                    ]
                )
            self.anchor_bank.update(averaged_embeddings)

        return {"aggregated_layers": aggregated, "num_groups": len(grouped)}
