from dataclasses import replace

from config import ExperimentConfig
from pipelines.experiment_pipeline import ExperimentPipeline
from registry.component_registry import GLOBAL_REGISTRY


def test_pipeline_registers_trainer():
    config = replace(ExperimentConfig(), experiment_name="test_pipeline_registry", backend="mock", rounds=1, local_epochs=1)
    report = ExperimentPipeline(config).run()
    assert GLOBAL_REGISTRY.has("trainer")
    assert report["summary"]["experiment_name"] == "test_pipeline_registry"
