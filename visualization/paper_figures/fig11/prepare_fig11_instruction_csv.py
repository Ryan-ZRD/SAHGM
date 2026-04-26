from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.paper_figures.common import read_json, require_input, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Fig.11 instruction-task CSV files from experiment metrics.")
    parser.add_argument("--input", default="results/metrics/fig11_instruction_metrics.json")
    parser.add_argument("--output-sni-local", default="results/csv/fig11_sni_local.csv")
    parser.add_argument("--output-sni-cloud", default="results/csv/fig11_sni_cloud.csv")
    parser.add_argument("--output-dialogsum-local", default="results/csv/fig11_dialogsum_local.csv")
    parser.add_argument("--output-dialogsum-cloud", default="results/csv/fig11_dialogsum_cloud.csv")
    args = parser.parse_args()

    data = read_json(require_input(args.input, "Fig.11 raw metrics JSON"))
    write_csv(args.output_sni_local, ["method", "low", "medium", "high"], data["sni_local_rows"])
    write_csv(args.output_sni_cloud, ["method", "value"], data["sni_cloud_rows"])
    write_csv(args.output_dialogsum_local, ["method", "low", "medium", "high"], data["dialogsum_local_rows"])
    write_csv(args.output_dialogsum_cloud, ["method", "value"], data["dialogsum_cloud_rows"])
    print(
        f"Prepared Fig.11 CSVs: {args.output_sni_local}, {args.output_sni_cloud}, "
        f"{args.output_dialogsum_local}, {args.output_dialogsum_cloud}"
    )


if __name__ == "__main__":
    main()
