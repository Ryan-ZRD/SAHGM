from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LLaMAFactoryAdapter:
    enabled: bool = False
    note: str = "Placeholder adapter for future LLama-Factory integration."

    def build_command(self) -> str:
        return "llamafactory-cli train <config>"
