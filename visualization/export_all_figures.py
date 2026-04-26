from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.paper_figures.fig8.prepare_fig8_convergence_csv import main as prepare_fig8
from visualization.paper_figures.fig9.prepare_fig9_rte_csv import main as prepare_fig9
from visualization.paper_figures.fig10.prepare_fig10_cqa_csv import main as prepare_fig10
from visualization.paper_figures.fig11.prepare_fig11_instruction_csv import main as prepare_fig11


def main() -> None:
    prepare_fig8()
    prepare_fig9()
    prepare_fig10()
    prepare_fig11()
    print("Prepared Fig.8-Fig.11 CSV files from experiment metrics.")


if __name__ == "__main__":
    main()
