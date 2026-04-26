from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

from config import ExperimentConfig
from pipelines.experiment_pipeline import ExperimentPipeline


def run_rq2(config: ExperimentConfig) -> List[Dict[str, object]]:
    reports = []
    for shared_layer_count in [8, 12, 16]:
        rq_config = replace(config, experiment_name=f"rq2_hgm_x{shared_layer_count}", shared_layers=shared_layer_count)
        reports.append(ExperimentPipeline(rq_config).run())
    return reports
