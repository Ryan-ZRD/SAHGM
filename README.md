# SAHGM

Open-source reference implementation of the paper:

> Collaborative Learning with Semantic Alignment and Hierarchical Gradient Mapping for Heterogeneous Vehicle-Cloud LLMs

This repository implements the two core ideas in the paper:

1. Joint Anchor-Representation semantic alignment for cloud-to-vehicle LoRA-based knowledge distillation.
2. Hierarchical Gradient Mapping (HGM) for vehicle-to-cloud aggregation across heterogeneous model depths.

## Highlights

- Paper-aligned loss decomposition:
  - `L_V = alpha_kd * L_CE + (1 - alpha_kd) * L_KL`
  - `L_SA = L_Align + lambda_anc * L_Anc`
  - `L_Total = L_V + gamma_sa * L_SA`
- Paper-aligned aggregation:
  - homogeneous intra-group averaging
  - direct aggregation on shared layers
  - weighted fusion on partially overlapping layers
  - missing-gradient reconstruction for unmatched upper layers
- Reproducible configuration files mirroring the paper's reported hyperparameters.
- Lightweight research scaffold with a tiny Transformer + LoRA path so the training pipeline is understandable and extensible.
- Publication-style repository decomposition with pipelines, baselines, services, trainers, evaluators, hooks, adapters, prompts, and visualization modules.

## Repository Structure

```text
SAHGM/
|-- core/
|-- datasets/
|-- deployment/
|-- docs/
|-- baselines/
|-- pipelines/
|-- trainers/
|-- evaluators/
|-- services/
|-- adapters/
|-- registry/
|-- hooks/
|-- prompts/
|-- visualization/
|-- scripts/
|-- utils/
|-- configs/
|-- experiments/
|-- tests/
|-- results/
|-- run.py
|-- config.py
|-- requirements.txt
`-- setup.py
```

## Implemented Paper Mapping

- `core/alignment/semantic_alignment.py`
  - hidden-state alignment loss
  - attention alignment loss
  - semantic anchor alignment and momentum update
  - depth-aware teacher/student layer mapping
- `core/distillation/losses.py`
  - CE + KL distillation objective
- `core/aggregation/hierarchical_gradient_mapping.py`
  - Eq. (16) to Eq. (20) style aggregation
- `core/federated/client.py`
  - cloud-to-vehicle local adaptation loop
- `core/federated/server.py`
  - vehicle-to-cloud hierarchical aggregation loop

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the default SAHGM experiment:

```bash
python run.py --config configs/sahgm_default.yaml --mode train
```

Check runtime and backend:

```bash
python run.py --mode doctor
```

Start a bootable demo:

```bash
python run.py --mode demo --config configs/sahgm_demo.yaml
```

Run ablation:

```bash
python run.py --config configs/sahgm_ablation.yaml --mode ablation
```

Run paper RQ workflows:

```bash
python run.py --config configs/sahgm_demo.yaml --mode rq1
python run.py --config configs/sahgm_demo.yaml --mode rq2
python run.py --config configs/sahgm_demo.yaml --mode rq3
```

Run baselines:

```bash
python run.py --config configs/sahgm_demo.yaml --mode baseline-fedavg
python run.py --config configs/sahgm_demo.yaml --mode baseline-fedprox
python run.py --config configs/sahgm_demo.yaml --mode baseline-fedkd
python run.py --config configs/sahgm_demo.yaml --mode baseline-inclusivefl
python run.py --config configs/sahgm_demo.yaml --mode baseline-standalone
```

Run paper-style sweeps:

```bash
python -c "from utils.config import load_experiment_config; from experiments.shared_layer_sweep import run_shared_layer_sweep; run_shared_layer_sweep(load_experiment_config('configs/shared_layer_sweep.yaml'))"
python -c "from utils.config import load_experiment_config; from experiments.anchor_sweep import run_anchor_sweep; run_anchor_sweep(load_experiment_config('configs/anchor_sweep.yaml'))"
```

### Figure Reproduction (Fig.8-Fig.11)

The paper's key experimental result figures in the RQ1 section follow the standard workflow:

1. Run the corresponding experiments or baselines to collect raw metrics;
2. Convert the raw metrics into figure-ready `.csv` files;
3. Plot the final figures from the prepared `.csv` files.

#### Step 1. Run Experiments / Baselines

```bash
# SAHGM main experiment
python run.py --config configs/sahgm_default.yaml --mode rq1

# Baselines used in Fig.8-Fig.11
python run.py --config configs/sahgm_default.yaml --mode baseline-fedavg
python run.py --config configs/sahgm_default.yaml --mode baseline-fedprox
python run.py --config configs/sahgm_default.yaml --mode baseline-fedkd
python run.py --config configs/sahgm_default.yaml --mode baseline-inclusivefl
python run.py --config configs/sahgm_default.yaml --mode baseline-standalone
```

These runs are expected to produce raw metrics or aggregated experiment artifacts under `results/`.

#### Step 2. Prepare CSV Files

After the experiment metrics are ready, run the following scripts to prepare the `.csv` files corresponding to each paper figure.

```bash
# Fig. 8: Convergence
python visualization/paper_figures/fig8/prepare_fig8_convergence_csv.py

# Fig. 9: RTE
python visualization/paper_figures/fig9/prepare_fig9_rte_csv.py

# Fig. 10: CQA
python visualization/paper_figures/fig10/prepare_fig10_cqa_csv.py

# Fig. 11: Instruction-following tasks (S-NI / DialogSum)
python visualization/paper_figures/fig11/prepare_fig11_instruction_csv.py
```

The corresponding CSV outputs are:

- `prepare_fig8_convergence_csv.py`
  - `results/csv/fig8_convergence.csv`
- `prepare_fig9_rte_csv.py`
  - `results/csv/fig9_rte_local.csv`
  - `results/csv/fig9_rte_cloud.csv`
- `prepare_fig10_cqa_csv.py`
  - `results/csv/fig10_cqa_local.csv`
  - `results/csv/fig10_cqa_cloud.csv`
- `prepare_fig11_instruction_csv.py`
  - `results/csv/fig11_sni_local.csv`
  - `results/csv/fig11_sni_cloud.csv`
  - `results/csv/fig11_dialogsum_local.csv`
  - `results/csv/fig11_dialogsum_cloud.csv`

#### Step 3. Plot Figures Individually

```bash
# Fig. 8
python visualization/paper_figures/fig8/plot_fig8_convergence.py

# Fig. 9
python visualization/paper_figures/fig9/plot_fig9_rte.py

# Fig. 10
python visualization/paper_figures/fig10/plot_fig10_cqa.py

# Fig. 11
python visualization/paper_figures/fig11/plot_fig11_instruction.py
```

#### Step 4. Prepare All Figure CSV Files at Once

```bash
python visualization/export_all_figures.py
```

This script runs all `prepare_fig*.py` modules and generates the figure-ready CSV files from the experiment metrics.

### Final Figure Preview

#### Fig. 8. Impact of collaborative learning on the convergence of vehicle-side and cloud-side LLMs.

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig8%28a%29.png" alt="Fig. 8(a) Low-capacity Vehicle" width="95%"/><br>
      <b>(a) Low-capacity Vehicle</b>
    </td>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig8%28b%29.png" alt="Fig. 8(b) Medium-capacity Vehicle" width="95%"/><br>
      <b>(b) Medium-capacity Vehicle</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig8%28c%29.png" alt="Fig. 8(c) High-capacity Vehicle" width="95%"/><br>
      <b>(c) High-capacity Vehicle</b>
    </td>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig8%28d%29.png" alt="Fig. 8(d) Regional cloud" width="95%"/><br>
      <b>(d) Regional cloud</b>
    </td>
  </tr>
</table>

<p align="center">
  <b>Fig. 8.</b> Impact of collaborative learning on the convergence of vehicle-side and cloud-side LLMs.
</p>

#### Fig. 9. Performance comparison of collaborative learning methods on the RTE dataset.

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig9%28a%29.png" alt="Fig. 9(a) RTE local model" width="95%"/><br>
      <b>(a) Local model</b>
    </td>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig9%28b%29.png" alt="Fig. 9(b) RTE cloud model" width="95%"/><br>
      <b>(b) Regional cloud center model</b>
    </td>
  </tr>
</table>

<p align="center">
  <b>Fig. 9.</b> Performance comparison of collaborative learning methods on the RTE dataset.
</p>

#### Fig. 10. Performance comparison of collaborative learning methods on the CQA dataset.

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig10%28a%29.png" alt="Fig. 10(a) CQA local model" width="95%"/><br>
      <b>(a) Local model</b>
    </td>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig10%28b%29.png" alt="Fig. 10(b) CQA cloud model" width="95%"/><br>
      <b>(b) Regional cloud center model</b>
    </td>
  </tr>
</table>

<p align="center">
  <b>Fig. 10.</b> Performance comparison of collaborative learning methods on the CQA dataset.
</p>

#### Fig. 11. Performance comparison of collaborative learning methods on instruction tracing datasets.

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig11%28a%29.png" alt="Fig. 11(a) S-NI local model" width="95%"/><br>
      <b>(a) S-NI local model</b>
    </td>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig11%28b%29.png" alt="Fig. 11(b) S-NI cloud model" width="95%"/><br>
      <b>(b) S-NI regional cloud model</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig11%28c%29.png" alt="Fig. 11(c) DialogSum local model" width="95%"/><br>
      <b>(c) DialogSum local model</b>
    </td>
    <td align="center" width="50%">
      <img src="https://sahgm.oss-cn-beijing.aliyuncs.com/Fig11%28d%29.png" alt="Fig. 11(d) DialogSum cloud model" width="95%"/><br>
      <b>(d) DialogSum regional cloud model</b>
    </td>
  </tr>
</table>

<p align="center">
  <b>Fig. 11.</b> Performance comparison of collaborative learning methods on instruction tracing datasets.
</p>

Run tests:

```bash
pytest tests -q
```

## Notes

- The paper reports experiments with compressed LLaMA2 variants and LLama-Factory. This repository keeps those interfaces configurable, but ships with a lightweight default setup so the algorithmic pipeline is inspectable and reusable without requiring proprietary weights.
- The repository now supports two backends:
  - `torch`: uses the lightweight Transformer training scaffold
  - `mock`: preserves the same paper-aligned vehicle-cloud control flow and always boots, even when PyTorch is unavailable
- The default configuration mirrors the paper's main hyperparameters:
  - collaborative rounds: `100`
  - local epochs: `5`
  - LoRA rank: `8`
  - temperature: `6`
  - `alpha_m=0.2`, `beta_m=0.5`, `gamma_m=0.3`
  - anchor momentum `rho=0.9`

## Extra Docs

- [Paper Mapping](docs/PAPER_MAPPING.md)
- [Startup Guide](docs/STARTUP.md)

## Expanded Research Modules

- `pipelines/`
  - experiment orchestration
- `trainers/`
  - federated round training entrypoint
- `evaluators/`
  - log summarization and report generation
- `baselines/`
  - FedAvg / FedProx / FedKD / InclusiveFL / Standalone runners
- `services/`
  - cloud / vehicle / RSU simulation services
- `adapters/`
  - backend abstraction and future LLama-Factory integration placeholder
- `registry/`
  - component registry for extensibility
- `hooks/`
  - lifecycle hooks for experiment instrumentation
- `prompts/`
  - semantic anchor prompt templates
- `visualization/`
  - artifact export and plot manifests

## Citation

If you use this codebase, please cite the corresponding paper.
