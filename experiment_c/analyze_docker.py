"""Analyze Docker execution only after all containers have stopped."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROFILES = {
    "HospitalA": {"samples": 768, "cpus": 0.40, "network": "80±25 ms, 8 Mbit/s"},
    "HospitalB": {"samples": 128, "cpus": 1.00, "network": "10±2 ms, 100 Mbit/s"},
    "HospitalC": {"samples": 256, "cpus": 0.70, "network": "35±10 ms, 30 Mbit/s"},
    "HospitalD": {"samples": 384, "cpus": 0.55, "network": "60±20 ms, 15 Mbit/s"},
}


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def analyze(root: Path) -> tuple[Path, Path]:
    server = _read(root / "coordinator_audit.jsonl")
    clients = []
    for path in sorted((root / "client_logs").glob("*.jsonl")):
        clients.extend(_read(path))
    completed = {
        event["update_id"]: event
        for event in clients if event["event_type"] == "training_completed"
    }
    incorporated = {}
    for event in server:
        if event["event_type"] == "aggregation_completed":
            for update_id in event["update_ids"]:
                incorporated[update_id] = event["version"]

    rows = []
    for event in server:
        if event["event_type"] != "update_received":
            continue
        end = completed[event["update_id"]]
        base = event["base_version"]
        training_end = end["observed_version"]
        received = event["received_version"]
        if received == base:
            stage = "not_stale"
        elif training_end > base:
            stage = "during_training"
        else:
            stage = "after_training_before_reception"
        rows.append({
            "client_id": event["client_id"],
            "update_id": event["update_id"],
            "samples": PROFILES[event["client_id"]]["samples"],
            "cpu_limit": PROFILES[event["client_id"]]["cpus"],
            "network_profile": PROFILES[event["client_id"]]["network"],
            "base_version": base,
            "training_end_version": training_end,
            "received_version": received,
            "incorporated_version": incorporated[event["update_id"]],
            "version_lag": received - base,
            "is_stale": received > base,
            "stale_stage": stage,
            "training_duration_ms": round(end["training_duration_ms"], 3),
        })

    csv_path = root / "docker_updates.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stale = [row for row in rows if row["is_stale"]]
    stages = sorted({row["stale_stage"] for row in stale})
    versions = [event for event in server if event["event_type"] == "global_model_generated"]
    aggregations = [event for event in server if event["event_type"] == "aggregation_completed"]
    report = (
        "# Experiment C — Docker Free-Asynchronous Run\n\n"
        "This run used four independent Linux client containers and one coordinator "
        "container. No client had a scripted sleep, stale label, stale stage, or fixed "
        "execution order. Docker CPU quotas and Linux traffic control created compute "
        "and network heterogeneity. The coordinator applied one rule to all arrivals.\n\n"
        f"- Updates: {len(rows)}\n"
        f"- Aggregations: {len(aggregations)}\n"
        f"- Initial model records: {len(versions)}\n"
        f"- Stale updates discovered after execution: {len(stale)}\n"
        f"- Observed stale stages: {', '.join(stages) if stages else 'none'}\n\n"
        "These are single-run feasibility results. Repeated trials and provenance-vs-audit "
        "accuracy evaluation are required before drawing the final research conclusion.\n"
    )
    report_path = root / "docker_report.md"
    report_path.write_text(report, encoding="utf-8")
    return csv_path, report_path


if __name__ == "__main__":
    output = Path(__file__).parent / "docker_results"
    print(analyze(output))
