"""Run repeated free-asynchronous FL trials and derive results after execution."""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import time
import urllib.request
from pathlib import Path
from typing import Any

from experiment_c.client import client_process
from experiment_c.coordinator import coordinator_process


PROFILES = {
    "HospitalA": 768,
    "HospitalB": 128,
    "HospitalC": 256,
    "HospitalD": 384,
}


def _post(url: str, path: str) -> None:
    request = urllib.request.Request(
        f"{url}{path}", data=b"{}",
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=30):
        pass


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def run_trial(root: Path, trial: int, cycles: int = 3) -> list[dict[str, Any]]:
    context = mp.get_context("spawn")
    trial_dir = root / "results" / f"trial_{trial:02d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    queue = context.Queue()
    coordinator = context.Process(
        target=coordinator_process,
        args=(str(trial_dir / "coordinator_audit.jsonl"), queue),
    )
    coordinator.start()
    url = queue.get(timeout=30)["url"]
    start_event = context.Event()
    processes = []
    for index, (client_id, samples) in enumerate(PROFILES.items()):
        process = context.Process(
            target=client_process,
            args=(
                client_id, index, samples, cycles, url,
                str(root.parent / "experiment_b" / "runtime_data"),
                str(trial_dir / "client_logs" / f"{client_id}.jsonl"),
                start_event, 20260804 + trial,
            ),
        )
        process.start()
        processes.append(process)
    start_event.set()
    for process in processes:
        process.join(timeout=180)
        if process.is_alive():
            process.terminate()
            raise TimeoutError("A free-running client did not finish")
        if process.exitcode != 0:
            raise RuntimeError(f"Client failed with exit code {process.exitcode}")
    _post(url, "/shutdown")
    coordinator.join(timeout=30)
    if coordinator.exitcode != 0:
        raise RuntimeError(f"Coordinator failed with exit code {coordinator.exitcode}")

    client_events = []
    for path in sorted((trial_dir / "client_logs").glob("*.jsonl")):
        client_events.extend(_read(path))
    server_events = _read(trial_dir / "coordinator_audit.jsonl")
    completed = {
        event["update_id"]: event
        for event in client_events if event["event_type"] == "training_completed"
    }
    rows = []
    for event in server_events:
        if event["event_type"] != "update_received":
            continue
        end = completed[event["update_id"]]
        base = event["base_version"]
        training_end = end["observed_version"]
        received = event["received_version"]
        stale = received > base
        if not stale:
            stage = "not_stale"
        elif training_end > base:
            stage = "during_training"
        else:
            stage = "after_training_before_reception"
        rows.append({
            "trial": trial,
            "client_id": event["client_id"],
            "update_id": event["update_id"],
            "sample_count": PROFILES[event["client_id"]],
            "base_version": base,
            "training_end_version": training_end,
            "received_version": received,
            "version_lag": received - base,
            "is_stale": stale,
            "stale_stage": stage,
            "training_duration_ms": round(end["training_duration_ms"], 3),
        })
    with (trial_dir / "detected_updates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_all(root: Path, trials: int = 3) -> Path:
    started = time.perf_counter()
    rows = []
    for trial in range(1, trials + 1):
        rows.extend(run_trial(root, trial))
    output = root / "results" / "all_updates.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stale = sum(row["is_stale"] for row in rows)
    report = (
        "# Experiment C — Free-Asynchronous FL\n\n"
        "No client was assigned a stale outcome, delay location, or sleep duration. "
        "Clients trained concurrently and uploaded immediately; the coordinator used "
        "one uniform rule: aggregate every two arrivals.\n\n"
        f"- Trials: {trials}\n- Updates observed: {len(rows)}\n"
        f"- Stale updates discovered after execution: {stale}\n"
        f"- Runtime: {time.perf_counter() - started:.2f} seconds\n"
    )
    report_path = root / "results" / "report.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path
