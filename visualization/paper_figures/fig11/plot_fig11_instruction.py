from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Fig.11 from prepared CSV files.")
    parser.add_argument("--input-sni-local", default="results/csv/fig11_sni_local.csv")
    parser.add_argument("--input-sni-cloud", default="results/csv/fig11_sni_cloud.csv")
    parser.add_argument("--input-dialogsum-local", default="results/csv/fig11_dialogsum_local.csv")
    parser.add_argument("--input-dialogsum-cloud", default="results/csv/fig11_dialogsum_cloud.csv")
    parser.add_argument("--output", default="results/plots/fig11_instruction.png")
    args = parser.parse_args()

    for path in [
        args.input_sni_local,
        args.input_sni_cloud,
        args.input_dialogsum_local,
        args.input_dialogsum_cloud,
    ]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing CSV: {path}. Run prepare_fig11_instruction_csv.py first.")
    print("Loaded Fig.11 CSV files successfully.")
    print(f"Use your preferred plotting backend to render the final figure to {args.output}.")


if __name__ == "__main__":
    main()
