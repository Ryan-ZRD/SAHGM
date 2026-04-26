from __future__ import annotations

from typing import Dict


def _torch_data():
    import torch
    from torch.utils.data import DataLoader, Dataset

    return torch, DataLoader, Dataset


def build_synthetic_federated_loaders(vehicle_profiles: Dict[str, int], batch_size: int):
    torch, DataLoader, Dataset = _torch_data()

    class SyntheticTaskDataset(Dataset):
        def __init__(self, size: int = 32, seq_len: int = 24, vocab_size: int = 512) -> None:
            self.input_ids = torch.randint(0, vocab_size, (size, seq_len))
            self.labels = (self.input_ids.sum(dim=1) % 2).long()

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, index: int):
            return {"input_ids": self.input_ids[index], "labels": self.labels[index]}

    return {
        name: DataLoader(SyntheticTaskDataset(), batch_size=batch_size, shuffle=True)
        for name in vehicle_profiles
    }
