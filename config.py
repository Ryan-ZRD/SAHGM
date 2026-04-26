from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class ExperimentConfig:
    seed: int = 42
    backend: str = "auto"
    rounds: int = 100
    local_epochs: int = 5
    batch_size: int = 2
    learning_rate: float = 1e-5
    temperature: float = 6.0
    alpha_kd: float = 0.7
    lambda_h: float = 1.0
    lambda_a: float = 0.5
    lambda_anc: float = 0.1
    gamma_sa: float = 0.3
    alpha_m: float = 0.2
    beta_m: float = 0.5
    gamma_m: float = 0.3
    anchor_momentum: float = 0.9
    num_anchors: int = 16
    shared_layers: int = 16
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_epsilon: float = 1e-8
    lora_rank: int = 8
    output_dir: str = "results"
    task_names: List[str] = field(
        default_factory=lambda: ["rte", "cqa", "mnli", "sst2", "sni", "dialogsum", "samsum"]
    )
    vehicle_profiles: Dict[str, int] = field(
        default_factory=lambda: {"low": 16, "medium": 21, "high": 25}
    )
    cloud_layers: int = 32
    hidden_dim: int = 128
    vocab_size: int = 512
    num_heads: int = 4
    num_labels: int = 2
    experiment_name: str = "sahgm_default"
    service_host: str = "127.0.0.1"
    service_port: int = 8765

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)
