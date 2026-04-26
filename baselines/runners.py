from __future__ import annotations

from dataclasses import replace
from typing import Dict

from config import ExperimentConfig
from pipelines.experiment_pipeline import ExperimentPipeline


def _run_variant(config: ExperimentConfig, name: str, **kwargs) -> Dict[str, object]:
    variant = replace(config, experiment_name=name, **kwargs)
    return ExperimentPipeline(variant).run()


def run_fedavg_baseline(config: ExperimentConfig) -> Dict[str, object]:
    return _run_variant(config, "fedavg_baseline", gamma_sa=0.0, alpha_m=0.0, beta_m=1.0, gamma_m=0.0)


def run_fedprox_baseline(config: ExperimentConfig) -> Dict[str, object]:
    return _run_variant(config, "fedprox_baseline", gamma_sa=0.0)


def run_fedkd_baseline(config: ExperimentConfig) -> Dict[str, object]:
    return _run_variant(config, "fedkd_baseline", lambda_h=0.0, lambda_a=0.0, lambda_anc=0.0)


def run_inclusivefl_baseline(config: ExperimentConfig) -> Dict[str, object]:
    return _run_variant(config, "inclusivefl_baseline", gamma_sa=0.0, beta_m=0.7, gamma_m=0.3)


def run_standalone_baseline(config: ExperimentConfig) -> Dict[str, object]:
    return _run_variant(config, "standalone_baseline", gamma_sa=0.0, alpha_m=0.0, beta_m=0.0, gamma_m=0.0)
