from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Protocol


class LifecycleHook(Protocol):
    def on_start(self, experiment_name: str) -> None: ...
    def on_finish(self, experiment_name: str, summary: dict) -> None: ...


@dataclass
class ConsoleLifecycleHook:
    def on_start(self, experiment_name: str) -> None:
        print(f"[pipeline:start] {experiment_name}")

    def on_finish(self, experiment_name: str, summary: dict) -> None:
        print(f"[pipeline:finish] {experiment_name} backend={summary.get('backend')}")


@dataclass
class HookManager:
    hooks: List[LifecycleHook] = field(default_factory=list)

    def emit_start(self, experiment_name: str) -> None:
        for hook in self.hooks:
            hook.on_start(experiment_name)

    def emit_finish(self, experiment_name: str, summary: dict) -> None:
        for hook in self.hooks:
            hook.on_finish(experiment_name, summary)
