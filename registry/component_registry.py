from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class ComponentRegistry:
    components: Dict[str, Any] = field(default_factory=dict)

    def register(self, name: str, component: Any) -> None:
        self.components[name] = component

    def get(self, name: str) -> Any:
        return self.components[name]

    def has(self, name: str) -> bool:
        return name in self.components


GLOBAL_REGISTRY = ComponentRegistry()
