from __future__ import annotations

from dataclasses import replace

from config import ExperimentConfig
from pipelines.experiment_pipeline import ExperimentPipeline


def run_ablation(config: ExperimentConfig) -> None:
    variants = {
        "full": replace(config, experiment_name="ablation_full"),
        "w_o_sa": replace(config, experiment_name="ablation_w_o_sa", gamma_sa=0.0),
        "hidden_only": replace(config, experiment_name="ablation_hidden_only", lambda_anc=0.0),
        "anchor_only": replace(config, experiment_name="ablation_anchor_only", lambda_h=0.0, lambda_a=0.0),
        "w_o_hgm": replace(config, experiment_name="ablation_w_o_hgm", alpha_m=0.0, beta_m=1.0, gamma_m=0.0),
    }
    for name, variant in variants.items():
        print(f"[ablation] {name}")
        ExperimentPipeline(variant).run()
