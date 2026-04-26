from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, Sequence


def export_series_csv(path: str | Path, categories: Sequence[str], series: Dict[str, Sequence[float]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", *categories])
        for method, values in series.items():
            writer.writerow([method, *values])


def export_scalar_csv(path: str | Path, rows: Iterable[tuple[str, float]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "value"])
        for row in rows:
            writer.writerow(row)
