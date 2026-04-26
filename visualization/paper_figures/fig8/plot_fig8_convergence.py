from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Fig.8 from prepared CSV.")
    parser.add_argument("--input", default="results/csv/fig8_convergence.csv")
    parser.add_argument("--output", default="results/plots/fig8_convergence.png")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing CSV: {input_path}. Run prepare_fig8_convergence_csv.py first.")

    with input_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    print(f"Loaded {len(rows) - 1} rows from {input_path}.")
    print(f"Use your preferred plotting backend to render the final figure to {args.output}.")


if __name__ == "__main__":
    main()
