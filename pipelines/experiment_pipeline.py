from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from config import ExperimentConfig
from evaluators.report_builder import build_experiment_report
from evaluators.round_evaluator import summarize_training_log
from hooks.lifecycle import ConsoleLifecycleHook, HookManager
from registry.component_registry import GLOBAL_REGISTRY
from trainers.federated_round_trainer import FederatedRoundTrainer


@dataclass
class ExperimentPipeline:
    config: ExperimentConfig
    hook_manager: HookManager = field(default_factory=lambda: HookManager([ConsoleLifecycleHook()]))

    def run(self) -> Dict[str, object]:
        self.hook_manager.emit_start(self.config.experiment_name)
        trainer = FederatedRoundTrainer(self.config)
        GLOBAL_REGISTRY.register("trainer", trainer)
        summary = trainer.fit()
        evaluation = summarize_training_log(summary["log_path"])
        report = build_experiment_report(summary, evaluation, self.config.output_dir)
        self.hook_manager.emit_finish(self.config.experiment_name, summary)
        return report
