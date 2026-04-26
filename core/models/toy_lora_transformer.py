from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Type


@dataclass
class ModelSpec:
    vocab_size: int = 512
    hidden_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    lora_rank: int = 8
    num_labels: int = 2


def build_torch_model_class() -> Type[object]:
    import torch
    import torch.nn as nn

    class TransformerBlock(nn.Module):
        def __init__(self, spec: ModelSpec) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(
                embed_dim=spec.hidden_dim,
                num_heads=spec.num_heads,
                batch_first=True,
            )
            self.ffn_1 = nn.Linear(spec.hidden_dim, spec.hidden_dim * 4)
            self.ffn_2 = nn.Linear(spec.hidden_dim * 4, spec.hidden_dim)
            self.norm_1 = nn.LayerNorm(spec.hidden_dim)
            self.norm_2 = nn.LayerNorm(spec.hidden_dim)

        def forward(self, x):
            attn_out, attn_weights = self.attn(x, x, x, need_weights=True, average_attn_weights=False)
            x = self.norm_1(x + attn_out)
            ffn_out = self.ffn_2(torch.relu(self.ffn_1(x)))
            x = self.norm_2(x + ffn_out)
            return x, attn_weights

    class TinyTransformerForSAHGM(nn.Module):
        def __init__(self, spec: ModelSpec | None = None) -> None:
            super().__init__()
            spec = spec or ModelSpec()
            self.spec = spec
            self.embedding = nn.Embedding(spec.vocab_size, spec.hidden_dim)
            self.layers = nn.ModuleList([TransformerBlock(spec) for _ in range(spec.num_layers)])
            self.lm_head = nn.Linear(spec.hidden_dim, spec.num_labels)

        def forward(self, input_ids):
            hidden = self.embedding(input_ids)
            hidden_states = []
            attentions = []
            for layer in self.layers:
                hidden, attn = layer(hidden)
                hidden_states.append(hidden.mean(dim=1))
                attentions.append(attn.mean(dim=1))
            logits = self.lm_head(hidden.mean(dim=1))
            return {"logits": logits, "hidden_states": hidden_states, "attentions": attentions}

        def extract_layer_updates(self) -> Dict[int, float]:
            updates: Dict[int, float] = {}
            for index, layer in enumerate(self.layers, start=1):
                total = 0.0
                for parameter in layer.parameters():
                    total += float(parameter.detach().abs().mean().cpu())
                updates[index] = total
            return updates

    return TinyTransformerForSAHGM
