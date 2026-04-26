from __future__ import annotations

from dataclasses import replace

from config import ExperimentConfig
from pipelines.experiment_pipeline import ExperimentPipeline


def run_anchor_sweep(config: ExperimentConfig) -> None:
    for anchor_count in [8, 16, 32, 64]:
        print(f"[anchor_sweep] K={anchor_count}")
        ExperimentPipeline(replace(config, experiment_name=f"anchor_sweep_k{anchor_count}", num_anchors=anchor_count)).run()
