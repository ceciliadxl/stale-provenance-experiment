"""Evaluate runtime provenance against coordinator audit truth for all Docker trials."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any


QUERY_DEFINITIONS = {
    "C1": "Which client generated the update?",
    "C2": "Which global model version was used for local training?",
    "C3": "Was the update stale when received by the coordinator?",
    "C4": "How many global model versions behind was the update?",
    "C5": "During which lifecycle stage did the update become stale?",
    "C6": "Which global model version incorporated the update?",
    "C7": "Is the update lifecycle evidence complete?",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _trial_events(trial: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clients = []
    for path in sorted((trial / "client_logs").glob("*.jsonl")):
        clients.extend(_read_jsonl(path))
    return clients, _read_jsonl(trial / "coordinator_audit.jsonl")


def _index_events(events: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (event["update_id"], event["event_type"]): event
        for event in events if "update_id" in event
    }


def _incorporation_index(server: list[dict[str, Any]]) -> dict[str, int]:
    result = {}
    for event in server:
        if event["event_type"] == "aggregation_completed":
            for update_id in event["update_ids"]:
                result[update_id] = event["version"]
    return result


def _truth_rows(trial_number: int, server: list[dict[str, Any]]) -> list[dict[str, Any]]:
    incorporation = _incorporation_index(server)
    rows = []
    for event in server:
        if event["event_type"] != "update_received":
            continue
        base = event["base_version"]
        end = event["training_end_version"]
        received = event["received_version"]
        if received == base:
            stage = "not_stale"
        elif end > base:
            stage = "during_training"
        else:
            stage = "after_training_before_reception"
        rows.append({
            "trial": trial_number,
            "update_id": event["update_id"],
            "client_id": event["client_id"],
            "base_version": base,
            "is_stale": received > base,
            "version_lag": received - base,
            "stale_stage": stage,
            "incorporated_version": incorporation[event["update_id"]],
        })
    return rows


def _answer_queries(
    truth: dict[str, Any],
    client_index: dict[tuple[str, str], dict[str, Any]],
    server_index: dict[tuple[str, str], dict[str, Any]],
    incorporation: dict[str, int],
) -> dict[str, Any]:
    update = truth["update_id"]
    downloaded = client_index.get((update, "model_downloaded"))
    started = client_index.get((update, "training_started"))
    completed = client_index.get((update, "training_completed"))
    uploaded = client_index.get((update, "update_uploaded"))
    received = server_index.get((update, "update_received"))
    if downloaded is None:
        client_id = base = None
    else:
        client_id = downloaded["client_id"]
        base = downloaded["base_version"]
    stale = lag = stage = None
    if base is not None and received is not None:
        lag = received["received_version"] - base
        stale = lag > 0
        if not stale:
            stage = "not_stale"
        elif completed is None:
            stage = None
        elif completed["observed_version"] > base:
            stage = "during_training"
        else:
            stage = "after_training_before_reception"
    evidence_complete = all(
        item is not None for item in (downloaded, started, completed, uploaded, received)
    ) and update in incorporation
    return {
        "C1": client_id,
        "C2": base,
        "C3": stale,
        "C4": lag,
        "C5": stage,
        "C6": incorporation.get(update),
        "C7": evidence_complete,
    }


def evaluate(root: Path) -> tuple[Path, Path]:
    result_rows = []
    truth_all = []
    raw_bytes = 0
    query_ns = 0
    for trial_number in range(1, 11):
        trial = root / f"trial_{trial_number:02d}"
        clients, server = _trial_events(trial)
        for path in [trial / "coordinator_audit.jsonl", *(trial / "client_logs").glob("*.jsonl")]:
            raw_bytes += path.stat().st_size
        truths = _truth_rows(trial_number, server)
        truth_all.extend(truths)
        client_index = _index_events(clients)
        server_index = _index_events(server)
        incorporation = _incorporation_index(server)
        for truth in truths:
            started_ns = time.perf_counter_ns()
            answers = _answer_queries(truth, client_index, server_index, incorporation)
            query_ns += time.perf_counter_ns() - started_ns
            expected = {
                "C1": truth["client_id"],
                "C2": truth["base_version"],
                "C3": truth["is_stale"],
                "C4": truth["version_lag"],
                "C5": truth["stale_stage"],
                "C6": truth["incorporated_version"],
                "C7": True,
            }
            for query_id in QUERY_DEFINITIONS:
                answer = answers[query_id]
                result_rows.append({
                    "trial": trial_number,
                    "update_id": truth["update_id"],
                    "query_id": query_id,
                    "status": "DIRECT" if answer is not None else "UNAVAILABLE",
                    "answer": answer,
                    "expected": expected[query_id],
                    "correct": answer == expected[query_id],
                })

    output = root / "provenance_query_results.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    detection = [row for row in result_rows if row["query_id"] == "C3"]
    tp = sum(row["answer"] is True and row["expected"] is True for row in detection)
    tn = sum(row["answer"] is False and row["expected"] is False for row in detection)
    fp = sum(row["answer"] is True and row["expected"] is False for row in detection)
    fn = sum(row["answer"] is False and row["expected"] is True for row in detection)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    accuracy = (tp + tn) / len(detection)
    stage_rows = [row for row in result_rows if row["query_id"] == "C5" and row["expected"] != "not_stale"]
    report = (
        "# Experiment C — Provenance Evaluation\n\n"
        f"- Runtime updates evaluated: {len(truth_all)}\n"
        f"- Tracing answers evaluated: {len(result_rows)}\n"
        f"- Correct tracing answers: {sum(row['correct'] for row in result_rows)}\n"
        f"- Stale detection: TP={tp}, TN={tn}, FP={fp}, FN={fn}\n"
        f"- Detection accuracy: {accuracy:.4f}\n"
        f"- Detection precision: {precision:.4f}\n"
        f"- Detection recall: {recall:.4f}\n"
        f"- Stale-stage accuracy: {sum(row['correct'] for row in stage_rows) / len(stage_rows):.4f}\n"
        f"- Mean seven-query time per update: {query_ns / len(truth_all) / 1_000_000:.4f} ms\n"
        f"- Raw provenance/audit storage: {raw_bytes} bytes\n"
        f"- Raw storage per update: {raw_bytes / len(truth_all):.1f} bytes\n\n"
        "Accuracy here measures reconstruction from complete captured runtime events. "
        "It does not imply robustness when records are missing or dishonest.\n"
    )
    report_path = root / "provenance_evaluation_report.md"
    report_path.write_text(report, encoding="utf-8")
    return output, report_path


def missing_event_evaluation(root: Path) -> Path:
    """Remove evidence from copies and verify uncertainty is exposed."""
    trial = root / "trial_01"
    clients, server = _trial_events(trial)
    truth = next(row for row in _truth_rows(1, server) if row["is_stale"])
    cases = {
        "complete": clients,
        "missing_download": [e for e in clients if not (
            e.get("update_id") == truth["update_id"] and e["event_type"] == "model_downloaded"
        )],
        "missing_training_end": [e for e in clients if not (
            e.get("update_id") == truth["update_id"] and e["event_type"] == "training_completed"
        )],
    }
    rows = []
    for case, client_events in cases.items():
        answers = _answer_queries(
            truth, _index_events(client_events), _index_events(server),
            _incorporation_index(server),
        )
        rows.append({
            "case": case,
            "base_model_answer": answers["C2"],
            "stale_detection_answer": answers["C3"],
            "stage_answer": answers["C5"],
            "evidence_complete": answers["C7"],
        })
    path = root / "missing_event_results.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    trial_root = Path(__file__).parent / "docker_trials"
    print(evaluate(trial_root))
    print(missing_event_evaluation(trial_root))
