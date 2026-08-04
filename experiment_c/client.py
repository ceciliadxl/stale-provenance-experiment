"""Free-running FL client with no scripted delay or stale outcome."""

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

from experiment_b.runtime.model import state_from_json, state_to_json, train_local


def _get(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read())


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def _wait_for_version_advance(url: str, base_version: int) -> None:
    """Do not let one fast client issue multiple updates for one global version."""
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if _get(f"{url}/status")["version"] > base_version:
            return
        time.sleep(0.05)
    raise TimeoutError("Global model did not advance")


def _loader(data_root: str, client_index: int, samples: int, seed: int) -> DataLoader:
    dataset = MNIST(
        root=data_root, train=True, download=False, transform=transforms.ToTensor()
    )
    order = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(seed)
    ).tolist()
    start = client_index * 1500
    return DataLoader(
        Subset(dataset, order[start:start + samples]), batch_size=64, shuffle=False
    )


def client_process(
    client_id: str,
    client_index: int,
    samples: int,
    cycles: int,
    coordinator_url: str,
    data_root: str,
    output_file: str,
    start_event: Any | None,
    seed: int,
) -> None:
    """Train and submit immediately; no sleep or prescribed execution order."""
    events: list[dict[str, Any]] = []

    def emit(event_type: str, **payload: Any) -> None:
        events.append({
            "event_type": event_type,
            "client_id": client_id,
            "process_id": os.getpid(),
            "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.perf_counter_ns(),
            **payload,
        })

    torch.set_num_threads(1)
    loader = _loader(data_root, client_index, samples, seed)
    if start_event is not None:
        start_event.wait()
    for cycle in range(1, cycles + 1):
        update_id = f"{client_id}_U{cycle}"
        downloaded = _get(f"{coordinator_url}/model")
        base_version = downloaded["version"]
        emit(
            "model_downloaded", update_id=update_id,
            base_version=base_version, sample_count=samples,
        )
        emit("training_started", update_id=update_id, base_version=base_version)
        started = time.perf_counter_ns()
        state, loss = train_local(
            state_from_json(downloaded["state"]), loader, delay_per_batch=0.0
        )
        ended = time.perf_counter_ns()
        observed = _get(f"{coordinator_url}/status")["version"]
        emit(
            "training_completed", update_id=update_id,
            base_version=base_version, observed_version=observed,
            training_duration_ms=(ended - started) / 1_000_000,
            training_loss=loss,
        )
        response = _post(f"{coordinator_url}/updates", {
            "client_id": client_id,
            "update_id": update_id,
            "base_version": base_version,
            "training_end_version": observed,
            "state": state_to_json(state),
        })
        emit(
            "update_uploaded", update_id=update_id,
            base_version=base_version,
            received_version=response["received_version"],
            incorporated_in=response.get("incorporated_in"),
        )
        if cycle < cycles:
            _wait_for_version_advance(coordinator_url, base_version)

    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
