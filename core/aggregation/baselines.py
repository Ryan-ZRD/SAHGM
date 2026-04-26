from __future__ import annotations

from typing import Dict, Iterable, List


def fedavg(updates: Iterable[Dict[int, float]]) -> Dict[int, float]:
    updates = list(updates)
    if not updates:
        return {}
    layer_ids = sorted({layer_id for update in updates for layer_id in update})
    return {
        layer_id: sum(update.get(layer_id, 0.0) for update in updates) / len(updates)
        for layer_id in layer_ids
    }


def fedprox(updates: Iterable[Dict[int, float]], mu: float = 0.01) -> Dict[int, float]:
    averaged = fedavg(updates)
    return {layer_id: value / (1.0 + mu) for layer_id, value in averaged.items()}


def standalone(update: Dict[int, float]) -> Dict[int, float]:
    return dict(update)
