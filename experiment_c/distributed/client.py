"""Independent client process: owns one MNIST partition and local training."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import MNIST

from experiment_c.runtime.model import state_from_json, state_to_json, train_local


CLIENT_INDEX = {"HospitalA": 0, "HospitalB": 1, "HospitalC": 2}


def _get(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def _loader(data_root: str, client_id: str, samples: int = 192) -> DataLoader:
    dataset = MNIST(
        root=data_root, train=True, download=False, transform=transforms.ToTensor()
    )
    generator = torch.Generator().manual_seed(20260804)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    index = CLIENT_INDEX[client_id]
    partition = order[index * samples : (index + 1) * samples]
    return DataLoader(Subset(dataset, partition), batch_size=64, shuffle=False)


def client_process(
    client_id: str,
    update_id: str,
    coordinator_url: str,
    data_root: str,
    output_file: str,
    training_delay_per_batch: float = 0.0,
    upload_delay_seconds: float = 0.0,
) -> None:
    events: list[dict[str, Any]] = []

    def emit(event_type: str, **payload: Any) -> None:
        events.append(
            {
                "event_type": event_type,
                "client_id": client_id,
                "update_id": update_id,
                "process_role": "client",
                "process_id": os.getpid(),
                "wall_time_ns": time.time_ns(),
                "monotonic_ns": time.perf_counter_ns(),
                **payload,
            }
        )

    downloaded = _get(f"{coordinator_url}/model")
    base_model = downloaded["model_id"]
    emit("model_downloaded", base_model=base_model, current_model=base_model)
    emit("training_started", base_model=base_model, current_model=base_model)
    state, loss = train_local(
        state_from_json(downloaded["state"]), _loader(data_root, client_id),
        delay_per_batch=training_delay_per_batch,
    )
    current = _get(f"{coordinator_url}/status")["model_id"]
    emit(
        "training_completed", base_model=base_model, current_model=current,
        training_loss=loss,
    )
    _post(
        f"{coordinator_url}/submission",
        {"client_id": client_id, "update_id": update_id, "base_model": base_model},
    )
    if upload_delay_seconds:
        time.sleep(upload_delay_seconds)
    _post(
        f"{coordinator_url}/updates",
        {
            "client_id": client_id, "update_id": update_id,
            "base_model": base_model, "state": state_to_json(state),
        },
    )
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
