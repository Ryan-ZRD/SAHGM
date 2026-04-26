from __future__ import annotations

from typing import Iterable


def accuracy(predictions: Iterable[int], labels: Iterable[int]) -> float:
    predictions = list(predictions)
    labels = list(labels)
    if not labels:
        return 0.0
    correct = sum(int(pred == label) for pred, label in zip(predictions, labels))
    return correct / len(labels)
