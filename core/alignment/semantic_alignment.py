from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


def build_layer_mapping(teacher_layers: int, student_layers: int) -> List[Tuple[int, int]]:
    if teacher_layers <= 0 or student_layers <= 0:
        return []
    mapping: List[Tuple[int, int]] = []
    for student_idx in range(student_layers):
        teacher_idx = round(student_idx * (teacher_layers - 1) / max(student_layers - 1, 1))
        mapping.append((teacher_idx, student_idx))
    return mapping


@dataclass
class SemanticAnchorBank:
    num_anchors: int
    hidden_dim: int
    momentum: float = 0.9
    anchors: List[List[float]] | None = None

    def initialize(self) -> None:
        if self.anchors is None:
            self.anchors = [[0.0 for _ in range(self.hidden_dim)] for _ in range(self.num_anchors)]

    def update(self, collected_embeddings: Sequence[Sequence[float]]) -> None:
        self.initialize()
        if not collected_embeddings:
            return
        for anchor_id in range(min(self.num_anchors, len(collected_embeddings))):
            old_anchor = self.anchors[anchor_id]
            new_embedding = collected_embeddings[anchor_id]
            self.anchors[anchor_id] = [
                self.momentum * old_anchor[i] + (1.0 - self.momentum) * float(new_embedding[i])
                for i in range(self.hidden_dim)
            ]

    def loss(self, embeddings: Sequence[Sequence[float]]) -> float:
        self.initialize()
        total = 0.0
        limit = min(len(embeddings), len(self.anchors))
        for anchor_id in range(limit):
            for dim_id in range(self.hidden_dim):
                diff = float(embeddings[anchor_id][dim_id]) - float(self.anchors[anchor_id][dim_id])
                total += diff * diff
        return total


def hidden_state_alignment_loss(
    teacher_hidden_states: Sequence[Sequence[float]],
    student_hidden_states: Sequence[Sequence[float]],
    mapping: Iterable[Tuple[int, int]],
) -> float:
    total = 0.0
    for teacher_idx, student_idx in mapping:
        teacher_state = teacher_hidden_states[teacher_idx]
        student_state = student_hidden_states[student_idx]
        for teacher_value, student_value in zip(teacher_state, student_state):
            diff = float(student_value) - float(teacher_value)
            total += diff * diff
    return total
