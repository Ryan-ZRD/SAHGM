from __future__ import annotations

from dataclasses import replace

from config import ExperimentConfig
from pipelines.experiment_pipeline import ExperimentPipeline


def run_shared_layer_sweep(config: ExperimentConfig) -> None:
    for shared_layer_count in [8, 12, 16]:
        print(f"[shared_layer_sweep] x={shared_layer_count}")
        ExperimentPipeline(
            replace(config, experiment_name=f"shared_layer_sweep_x{shared_layer_count}", shared_layers=shared_layer_count)
        ).run()
