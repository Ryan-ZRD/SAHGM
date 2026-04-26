from __future__ import annotations

from pathlib import Path
from typing import Dict

from utils.logging import write_json


def build_experiment_report(summary: Dict[str, object], evaluation: Dict[str, object], output_dir: str) -> Dict[str, object]:
    report = {"summary": summary, "evaluation": evaluation}
    report_path = Path(output_dir) / "csv" / f"{summary['experiment_name']}_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report
