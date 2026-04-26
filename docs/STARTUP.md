# Startup Guide

## 1. Environment Check

```bash
python run.py --mode doctor
```

## 2. Start a Bootable Demo

```bash
python run.py --mode demo --config configs/sahgm_default.yaml
```

This command always starts:
- with `torch` backend if PyTorch is installed
- with `mock` backend otherwise

## 3. Force a Specific Backend

```bash
python run.py --mode train --backend mock
python run.py --mode train --backend torch
```

## 4. Expected Outputs

- console round logs
- JSONL training logs under `results/logs/`
- paper-oriented config-driven execution flow
