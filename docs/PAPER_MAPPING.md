# Paper-to-Code Mapping

This document explains how the repository maps the paper's method into code modules.

## Cloud-to-Vehicle Stage

Paper concept:
- LoRA-based KD
- hidden-state alignment
- attention alignment
- semantic anchor regularization

Repository mapping:
- `core/distillation/losses.py`
  - CE and KL distillation objective
- `core/alignment/semantic_alignment.py`
  - layer mapping
  - hidden-state alignment support
  - semantic anchor bank and momentum update
- `core/federated/client.py`
  - local optimization loop for vehicle-side adaptation

## Vehicle-to-Cloud Stage

Paper concept:
- homogeneous intra-group aggregation
- shared-layer direct aggregation
- partially overlapping layer fusion
- unmatched upper-layer reconstruction

Repository mapping:
- `core/aggregation/hierarchical_gradient_mapping.py`
  - Eq. (16) to Eq. (20) style logic
- `core/federated/server.py`
  - round-level cloud aggregation and anchor update

## Experimental Protocol

Paper concept:
- 3 vehicle capability levels
- shared-layer sweep
- semantic anchor count sweep
- ablation for SA and HGM

Repository mapping:
- `configs/sahgm_default.yaml`
- `configs/shared_layer_sweep.yaml`
- `configs/anchor_sweep.yaml`
- `experiments/ablation_study.py`
- `experiments/shared_layer_sweep.py`
- `experiments/anchor_sweep.py`

## Startup Behavior

- If `torch` is installed, `run.py` uses the `torch` backend.
- If `torch` is unavailable, `run.py` automatically falls back to a `mock` backend that preserves the same vehicle-cloud control flow and paper-aligned interfaces.
- This keeps the repository bootable for review, demo, and code release scenarios even without heavyweight model dependencies.
