from __future__ import annotations

from dataclasses import replace
from typing import Dict

from config import ExperimentConfig
from pipelines.experiment_pipeline import ExperimentPipeline
from visualization.export_figures import export_experiment_artifacts


def run_rq1(config: ExperimentConfig) -> Dict[str, object]:
    rq_config = replace(config, experiment_name="rq1_effectiveness")
    report = ExperimentPipeline(rq_config).run()
    report.update(export_experiment_artifacts(config.output_dir, rq_config.experiment_name))
    return report
