from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

from config import ExperimentConfig
from pipelines.experiment_pipeline import ExperimentPipeline


def run_rq3(config: ExperimentConfig) -> List[Dict[str, object]]:
    reports = []
    for anchor_count in [8, 16, 32, 64]:
        rq_config = replace(config, experiment_name=f"rq3_sa_k{anchor_count}", num_anchors=anchor_count)
        reports.append(ExperimentPipeline(rq_config).run())
    return reports
