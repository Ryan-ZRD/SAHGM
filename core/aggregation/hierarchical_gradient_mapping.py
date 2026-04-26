from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, MutableMapping


LayerUpdate = Dict[int, float]


def average_layer_updates(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


@dataclass
class HierarchicalGradientMapper:
    alpha_m: float = 0.2
    beta_m: float = 0.5
    gamma_m: float = 0.3

    def homogeneous_group_aggregate(self, updates: List[LayerUpdate]) -> LayerUpdate:
        layer_to_values: MutableMapping[int, List[float]] = {}
        for update in updates:
            for layer_id, value in update.items():
                layer_to_values.setdefault(layer_id, []).append(float(value))
        return {layer_id: average_layer_updates(values) for layer_id, values in layer_to_values.items()}

    def aggregate(
        self,
        grouped_updates: Mapping[str, List[LayerUpdate]],
        shared_layers: int,
        max_present_layer: int,
        cloud_layers: int,
    ) -> LayerUpdate:
        homogeneous = {
            group_name: self.homogeneous_group_aggregate(group_updates)
            for group_name, group_updates in grouped_updates.items()
        }

        group_layer_sets = {
            group_name: set(group_update.keys())
            for group_name, group_update in homogeneous.items()
        }

        final_updates: LayerUpdate = {}
        for target_layer in range(1, cloud_layers + 1):
            direct_sources = [
                homogeneous[group_name][target_layer]
                for group_name, layers in group_layer_sets.items()
                if target_layer in layers
            ]
            theta_homo = average_layer_updates(direct_sources)

            if target_layer <= shared_layers:
                theta_heter = theta_homo
            elif target_layer <= max_present_layer:
                theta_heter = self._partially_overlapping_layer(
                    target_layer=target_layer,
                    homogeneous_updates=homogeneous,
                    shared_layers=shared_layers,
                    max_present_layer=max_present_layer,
                )
            else:
                theta_heter = self._reconstruct_unmatched_upper_layer(
                    target_layer=target_layer,
                    homogeneous_updates=homogeneous,
                    shared_layers=shared_layers,
                    max_present_layer=max_present_layer,
                )

            final_updates[target_layer] = 0.5 * (theta_homo + theta_heter)
        return final_updates

    def _partially_overlapping_layer(
        self,
        target_layer: int,
        homogeneous_updates: Mapping[str, LayerUpdate],
        shared_layers: int,
        max_present_layer: int,
    ) -> float:
        weighted_sum = 0.0
        normalizer = 0.0

        for source_layer in range(shared_layers, target_layer):
            mapped = self._mapped_layer_value(homogeneous_updates, source_layer)
            weight = self.alpha_m / (2 ** (target_layer - source_layer))
            weighted_sum += weight * mapped
            normalizer += weight

        current = self._mapped_layer_value(homogeneous_updates, target_layer)
        weighted_sum += self.beta_m * current
        normalizer += self.beta_m

        for source_layer in range(target_layer + 1, max_present_layer + 1):
            mapped = self._mapped_layer_value(homogeneous_updates, source_layer)
            weighted_sum += self.gamma_m * mapped
            normalizer += self.gamma_m

        if normalizer == 0.0:
            return 0.0
        return weighted_sum / normalizer

    def _reconstruct_unmatched_upper_layer(
        self,
        target_layer: int,
        homogeneous_updates: Mapping[str, LayerUpdate],
        shared_layers: int,
        max_present_layer: int,
    ) -> float:
        reconstructed = 0.0
        for source_layer in range(shared_layers, max_present_layer + 1):
            mapped = self._mapped_layer_value(homogeneous_updates, source_layer)
            reconstructed += (1 / (2 ** (max_present_layer - source_layer))) * mapped
        return reconstructed

    @staticmethod
    def _mapped_layer_value(homogeneous_updates: Mapping[str, LayerUpdate], source_layer: int) -> float:
        candidates = [
            group_update[source_layer]
            for group_update in homogeneous_updates.values()
            if source_layer in group_update
        ]
        return average_layer_updates(candidates)
