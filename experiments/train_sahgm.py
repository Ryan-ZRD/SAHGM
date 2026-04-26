from __future__ import annotations

import random
from pathlib import Path
from typing import Dict

from config import ExperimentConfig
from core.alignment.semantic_alignment import SemanticAnchorBank
from core.federated.server import CloudServer
from utils.logging import append_jsonl, write_json
from utils.runtime import resolve_backend
from utils.seed import seed_everything


def run_training(config: ExperimentConfig) -> Dict[str, object]:
    seed_everything(config.seed)
    config.output_path.mkdir(parents=True, exist_ok=True)
    backend = resolve_backend(config.backend)
    if backend == "torch":
        return _run_training_torch(config)
    return _run_training_mock(config)


def _run_training_torch(config: ExperimentConfig) -> Dict[str, object]:
    from core.federated.client import VehicleClient
    from core.models.toy_lora_transformer import ModelSpec, build_torch_model_class
    from datasets.synthetic_vehicle_cloud import build_synthetic_federated_loaders

    model_class = build_torch_model_class()
    loaders = build_synthetic_federated_loaders(config.vehicle_profiles, config.batch_size)
    teacher_model = model_class(
        ModelSpec(
            vocab_size=config.vocab_size,
            hidden_dim=config.hidden_dim,
            num_layers=config.cloud_layers,
            num_heads=config.num_heads,
            lora_rank=config.lora_rank,
            num_labels=config.num_labels,
        )
    )
    anchor_bank = SemanticAnchorBank(
        num_anchors=config.num_anchors,
        hidden_dim=config.hidden_dim,
        momentum=config.anchor_momentum,
    )
    server = CloudServer(config=config, anchor_bank=anchor_bank)

    clients = []
    for vehicle_name, layer_count in config.vehicle_profiles.items():
        model = model_class(
            ModelSpec(
                vocab_size=config.vocab_size,
                hidden_dim=config.hidden_dim,
                num_layers=layer_count,
                num_heads=config.num_heads,
                lora_rank=config.lora_rank,
                num_labels=config.num_labels,
            )
        )
        clients.append(
            VehicleClient(
                vehicle_id=f"{vehicle_name}-0",
                capability_name=vehicle_name,
                model=model,
                train_loader=loaders[vehicle_name],
                config=config,
            )
        )

    log_path = Path(config.output_dir) / "logs" / f"{config.experiment_name}.jsonl"
    final_round = 0
    for round_id in range(1, config.rounds + 1):
        final_round = round_id
        round_updates = [client.local_train(teacher_model=teacher_model, anchor_bank=anchor_bank) for client in clients]
        aggregate_info = server.aggregate_round(round_updates)
        append_jsonl(
            log_path,
            {
                "round": round_id,
                "client_losses": {update["vehicle_id"]: update["loss"] for update in round_updates},
                "num_groups": aggregate_info["num_groups"],
            },
        )
        if round_id == 1 or round_id % 10 == 0:
            print(f"[torch] round={round_id} groups={aggregate_info['num_groups']}")
    summary = {
        "experiment_name": config.experiment_name,
        "backend": "torch",
        "rounds": final_round,
        "log_path": str(log_path),
        "num_clients": len(clients),
    }
    write_json(Path(config.output_dir) / "csv" / f"{config.experiment_name}_summary.json", summary)
    return summary


def _run_training_mock(config: ExperimentConfig) -> Dict[str, object]:
    anchor_bank = SemanticAnchorBank(
        num_anchors=config.num_anchors,
        hidden_dim=config.hidden_dim,
        momentum=config.anchor_momentum,
    )
    server = CloudServer(config=config, anchor_bank=anchor_bank)
    log_path = Path(config.output_dir) / "logs" / f"{config.experiment_name}.jsonl"

    for round_id in range(1, config.rounds + 1):
        round_updates = []
        for vehicle_index, (vehicle_name, layer_count) in enumerate(config.vehicle_profiles.items()):
            rng = random.Random(config.seed + round_id * 100 + vehicle_index)
            base_loss = 1.5 / (1.0 + round_id * 0.08) + vehicle_index * 0.05
            alignment_bonus = config.gamma_sa * 0.1 + min(config.num_anchors, 32) * 0.0005
            layer_updates = {
                layer_id: round((0.03 * layer_id) + rng.uniform(0.0, 0.02) + alignment_bonus, 6)
                for layer_id in range(1, layer_count + 1)
            }
            anchor_embeddings = [
                [round(rng.uniform(-0.2, 0.2) + 0.01 * round_id, 6) for _ in range(config.hidden_dim)]
                for _ in range(config.num_anchors)
            ]
            round_updates.append(
                {
                    "vehicle_id": f"{vehicle_name}-0",
                    "capability": vehicle_name,
                    "loss": round(base_loss - alignment_bonus, 6),
                    "layer_updates": layer_updates,
                    "anchor_embeddings": anchor_embeddings,
                }
            )

        aggregate_info = server.aggregate_round(round_updates)
        append_jsonl(
            log_path,
            {
                "round": round_id,
                "backend": "mock",
                "client_losses": {update["vehicle_id"]: update["loss"] for update in round_updates},
                "num_groups": aggregate_info["num_groups"],
                "max_layer": max(aggregate_info["aggregated_layers"]),
            },
        )
        if round_id == 1 or round_id % 10 == 0:
            print(f"[mock] round={round_id} groups={aggregate_info['num_groups']}")
    summary = {
        "experiment_name": config.experiment_name,
        "backend": "mock",
        "rounds": config.rounds,
        "log_path": str(log_path),
        "num_clients": len(config.vehicle_profiles),
    }
    write_json(Path(config.output_dir) / "csv" / f"{config.experiment_name}_summary.json", summary)
    return summary
