from __future__ import annotations

from dataclasses import dataclass

from utils.runtime import resolve_backend


@dataclass
class BackendAdapter:
    preferred_backend: str = "auto"

    @property
    def resolved_backend(self) -> str:
        return resolve_backend(self.preferred_backend)

    def describe(self) -> str:
        return f"BackendAdapter(preferred={self.preferred_backend}, resolved={self.resolved_backend})"


def get_backend_adapter(preferred_backend: str = "auto") -> BackendAdapter:
    return BackendAdapter(preferred_backend=preferred_backend)
