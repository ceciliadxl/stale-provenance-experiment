"""Container entry point for one free-running client."""

from __future__ import annotations

import os
import time
import urllib.request

from experiment_c.client import client_process


def _wait_for_coordinator(url: str) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/status", timeout=2):
                return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("Coordinator did not become ready")


if __name__ == "__main__":
    coordinator_url = os.environ.get("COORDINATOR_URL", "http://coordinator:8000")
    _wait_for_coordinator(coordinator_url)
    client_id = os.environ["CLIENT_ID"]
    client_process(
        client_id=client_id,
        client_index=int(os.environ["CLIENT_INDEX"]),
        samples=int(os.environ["SAMPLES"]),
        cycles=int(os.environ.get("CYCLES", "3")),
        coordinator_url=coordinator_url,
        data_root=os.environ.get("DATA_ROOT", "/data"),
        output_file=f"/results/client_logs/{client_id}.jsonl",
        start_event=None,
        seed=int(os.environ.get("SEED", "20260804")),
    )
