from __future__ import annotations

from typing import Dict


def _require_torch():
    import torch
    import torch.nn.functional as F

    return torch, F


def distillation_loss(
    student_logits,
    teacher_logits,
    labels,
    temperature: float,
    alpha_kd: float,
) -> Dict[str, object]:
    torch, F = _require_torch()
    ce_loss = F.cross_entropy(student_logits, labels)
    kl_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature ** 2)
    total = alpha_kd * ce_loss + (1.0 - alpha_kd) * kl_loss
    return {"ce": ce_loss, "kl": kl_loss, "total": total}
