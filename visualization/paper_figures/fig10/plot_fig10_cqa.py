from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Fig.10 from prepared CSV files.")
    parser.add_argument("--input-local", default="results/csv/fig10_cqa_local.csv")
    parser.add_argument("--input-cloud", default="results/csv/fig10_cqa_cloud.csv")
    parser.add_argument("--output", default="results/plots/fig10_cqa.png")
    args = parser.parse_args()

    for path in [args.input_local, args.input_cloud]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing CSV: {path}. Run prepare_fig10_cqa_csv.py first.")
    print(f"Loaded {args.input_local} and {args.input_cloud}.")
    print(f"Use your preferred plotting backend to render the final figure to {args.output}.")


if __name__ == "__main__":
    main()
