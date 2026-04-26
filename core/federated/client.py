from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from config import ExperimentConfig
from core.alignment.semantic_alignment import SemanticAnchorBank, build_layer_mapping
from core.distillation.losses import distillation_loss


def _torch():
    import torch

    return torch


@dataclass
class VehicleClient:
    vehicle_id: str
    capability_name: str
    model: Any
    train_loader: Any
    config: ExperimentConfig

    def local_train(self, teacher_model, anchor_bank: SemanticAnchorBank) -> Dict[str, object]:
        torch = _torch()
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            betas=(self.config.adam_beta1, self.config.adam_beta2),
            eps=self.config.adam_epsilon,
        )
        self.model.train()
        teacher_model.eval()

        total_loss = 0.0
        collected_anchor_embeddings: List[List[float]] = []
        mapping = build_layer_mapping(len(teacher_model.layers), len(self.model.layers))

        for _ in range(self.config.local_epochs):
            for batch in self.train_loader:
                input_ids = batch["input_ids"]
                labels = batch["labels"]
                with torch.no_grad():
                    teacher_outputs = teacher_model(input_ids)
                student_outputs = self.model(input_ids)

                kd = distillation_loss(
                    student_logits=student_outputs["logits"],
                    teacher_logits=teacher_outputs["logits"],
                    labels=labels,
                    temperature=self.config.temperature,
                    alpha_kd=self.config.alpha_kd,
                )

                hidden_loss = torch.tensor(0.0, device=labels.device)
                attention_loss = torch.tensor(0.0, device=labels.device)
                for teacher_idx, student_idx in mapping:
                    hidden_loss = hidden_loss + torch.mean(
                        (student_outputs["hidden_states"][student_idx] - teacher_outputs["hidden_states"][teacher_idx]) ** 2
                    )
                    attention_loss = attention_loss + torch.nn.functional.kl_div(
                        torch.log_softmax(student_outputs["attentions"][student_idx], dim=-1),
                        torch.softmax(teacher_outputs["attentions"][teacher_idx], dim=-1),
                        reduction="batchmean",
                    )

                aligned = self.config.lambda_h * hidden_loss + self.config.lambda_a * attention_loss
                anchor_embeddings = student_outputs["hidden_states"][-1][: self.config.num_anchors]
                collected_anchor_embeddings = anchor_embeddings.detach().cpu().tolist()
                anchor_loss = torch.tensor(anchor_bank.loss(collected_anchor_embeddings), device=labels.device)
                semantic_alignment = aligned + self.config.lambda_anc * anchor_loss
                total_objective = kd["total"] + self.config.gamma_sa * semantic_alignment

                optimizer.zero_grad()
                total_objective.backward()
                optimizer.step()
                total_loss += float(total_objective.detach().cpu())

        return {
            "vehicle_id": self.vehicle_id,
            "capability": self.capability_name,
            "loss": total_loss,
            "layer_updates": self.model.extract_layer_updates(),
            "anchor_embeddings": collected_anchor_embeddings,
        }
