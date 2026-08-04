"""PyTorch model, MNIST partitions, local training and FedAvg."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import MNIST


class DigitClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def make_client_loaders(root: Path, samples_per_client: int = 192) -> dict[str, DataLoader]:
    dataset = MNIST(root=root, train=True, download=True, transform=transforms.ToTensor())
    generator = torch.Generator().manual_seed(20260804)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    names = ["HospitalA", "HospitalB", "HospitalC"]
    return {
        name: DataLoader(
            Subset(dataset, order[index * samples_per_client : (index + 1) * samples_per_client]),
            batch_size=64,
            shuffle=False,
        )
        for index, name in enumerate(names)
    }


def clone_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in state.items()}


def train_local(
    base_state: dict[str, torch.Tensor],
    loader: DataLoader,
    *,
    epochs: int = 1,
    delay_per_batch: float = 0.0,
) -> tuple[dict[str, torch.Tensor], float]:
    model = DigitClassifier()
    model.load_state_dict(clone_state(base_state))
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.08)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    batches = 0
    for _ in range(epochs):
        for inputs, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
            if delay_per_batch:
                time.sleep(delay_per_batch)
    return clone_state(model.state_dict()), total_loss / max(batches, 1)


def fedavg(states: Iterable[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    states = list(states)
    if not states:
        raise ValueError("FedAvg requires at least one model state")
    result = copy.deepcopy(states[0])
    for key in result:
        result[key] = torch.stack([state[key].float() for state in states]).mean(dim=0)
    return result


def state_to_json(state: dict[str, torch.Tensor]) -> dict[str, list]:
    return {name: tensor.tolist() for name, tensor in state.items()}


def state_from_json(payload: dict[str, list]) -> dict[str, torch.Tensor]:
    return {name: torch.tensor(value, dtype=torch.float32) for name, value in payload.items()}


def state_checksum(state: dict[str, torch.Tensor]) -> float:
    """Compact numeric witness that trained model parameters actually changed."""
    return round(sum(float(tensor.double().sum()) for tensor in state.values()), 8)
