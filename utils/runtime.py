from __future__ import annotations

import platform
from importlib.util import find_spec


def has_torch() -> bool:
    return find_spec("torch") is not None


def resolve_backend(preferred_backend: str = "auto") -> str:
    if preferred_backend == "torch":
        return "torch" if has_torch() else "mock"
    if preferred_backend == "mock":
        return "mock"
    return "torch" if has_torch() else "mock"


def build_runtime_report(preferred_backend: str = "auto") -> dict:
    resolved_backend = resolve_backend(preferred_backend)
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_installed": has_torch(),
        "preferred_backend": preferred_backend,
        "resolved_backend": resolved_backend,
    }


def print_runtime_report(preferred_backend: str = "auto") -> None:
    report = build_runtime_report(preferred_backend)
    print("SAHGM Runtime Report")
    for key, value in report.items():
        print(f"- {key}: {value}")
