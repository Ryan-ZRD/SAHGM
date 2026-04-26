from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.paper_figures.common import read_json, require_input, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Fig.10 CQA CSV files from experiment metrics.")
    parser.add_argument("--input", default="results/metrics/fig10_cqa_metrics.json")
    parser.add_argument("--output-local", default="results/csv/fig10_cqa_local.csv")
    parser.add_argument("--output-cloud", default="results/csv/fig10_cqa_cloud.csv")
    args = parser.parse_args()

    data = read_json(require_input(args.input, "Fig.10 raw metrics JSON"))
    write_csv(args.output_local, ["method", "low", "medium", "high"], data["local_rows"])
    write_csv(args.output_cloud, ["method", "value"], data["cloud_rows"])
    print(f"Prepared Fig.10 CSVs: {args.output_local}, {args.output_cloud}")


if __name__ == "__main__":
    main()
