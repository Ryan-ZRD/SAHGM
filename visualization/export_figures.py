from __future__ import annotations

from pathlib import Path
from typing import Dict

from utils.logging import write_json
from visualization.plot_specs import PLOT_SPECS


def export_experiment_artifacts(output_dir: str, experiment_name: str) -> Dict[str, object]:
    manifest = {
        "experiment_name": experiment_name,
        "plots": PLOT_SPECS,
    }
    path = Path(output_dir) / "plots" / f"{experiment_name}_plots.json"
    write_json(path, manifest)
    return {"plot_manifest": str(path)}
