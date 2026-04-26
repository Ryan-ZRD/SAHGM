import argparse

from baselines.runners import (
    run_fedavg_baseline,
    run_fedkd_baseline,
    run_fedprox_baseline,
    run_inclusivefl_baseline,
    run_standalone_baseline,
)
from experiments.ablation_study import run_ablation
from experiments.anchor_sweep import run_anchor_sweep
from experiments.rq import run_rq1, run_rq2, run_rq3
from experiments.shared_layer_sweep import run_shared_layer_sweep
from pipelines.experiment_pipeline import ExperimentPipeline
from utils.config import load_experiment_config
from utils.runtime import print_runtime_report


def main() -> None:
    parser = argparse.ArgumentParser(description="SAHGM runner")
    parser.add_argument("--config", type=str, default="configs/sahgm_default.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        choices=[
            "train",
            "ablation",
            "anchor-sweep",
            "shared-layer-sweep",
            "doctor",
            "demo",
            "rq1",
            "rq2",
            "rq3",
            "baseline-fedavg",
            "baseline-fedprox",
            "baseline-fedkd",
            "baseline-inclusivefl",
            "baseline-standalone",
        ],
        default="train",
    )
    parser.add_argument("--backend", type=str, choices=["auto", "torch", "mock"], default=None)
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    if args.backend is not None:
        config.backend = args.backend

    if args.mode == "doctor":
        print_runtime_report(preferred_backend=config.backend)
        return

    if args.mode == "demo":
        print_runtime_report(preferred_backend=config.backend)
        ExperimentPipeline(config).run()
        return

    if args.mode == "train":
        ExperimentPipeline(config).run()
        return
    if args.mode == "ablation":
        run_ablation(config)
        return
    if args.mode == "anchor-sweep":
        run_anchor_sweep(config)
        return
    if args.mode == "shared-layer-sweep":
        run_shared_layer_sweep(config)
        return
    if args.mode == "rq1":
        run_rq1(config)
        return
    if args.mode == "rq2":
        run_rq2(config)
        return
    if args.mode == "rq3":
        run_rq3(config)
        return
    if args.mode == "baseline-fedavg":
        run_fedavg_baseline(config)
        return
    if args.mode == "baseline-fedprox":
        run_fedprox_baseline(config)
        return
    if args.mode == "baseline-fedkd":
        run_fedkd_baseline(config)
        return
    if args.mode == "baseline-inclusivefl":
        run_inclusivefl_baseline(config)
        return
    run_standalone_baseline(config)


if __name__ == "__main__":
    main()
