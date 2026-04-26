from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.paper_figures.common import read_json, require_input, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Fig.8 convergence CSV from experiment metrics.")
    parser.add_argument("--input", default="results/metrics/fig8_convergence_metrics.json")
    parser.add_argument("--output", default="results/csv/fig8_convergence.csv")
    args = parser.parse_args()

    data = read_json(require_input(args.input, "Fig.8 raw metrics JSON"))
    rows = []
    for item in data["rows"]:
        rows.append(
            [
                item["round"],
                item["low_ours"],
                item["low_inclusivefl"],
                item["medium_ours"],
                item["medium_inclusivefl"],
                item["high_ours"],
                item["high_inclusivefl"],
                item["cloud_ours"],
                item["cloud_inclusivefl"],
            ]
        )
    write_csv(
        args.output,
        [
            "round",
            "low_ours",
            "low_inclusivefl",
            "medium_ours",
            "medium_inclusivefl",
            "high_ours",
            "high_inclusivefl",
            "cloud_ours",
            "cloud_inclusivefl",
        ],
        rows,
    )
    print(f"Prepared Fig.8 CSV: {args.output}")


if __name__ == "__main__":
    main()
