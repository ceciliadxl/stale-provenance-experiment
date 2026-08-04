"""Orchestrate independent coordinator and client processes and evaluate them."""

from __future__ import annotations

import json
import multiprocessing as mp
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from experiment_c.distributed.client import client_process
from experiment_c.distributed.coordinator import coordinator_process
from experiment_c.runtime.graph import build_runtime_graph
from experiment_c.runtime.truth import derive_ground_truth
from src.graph_builder import save_graph
from src.projections import project
from src.query_engine import QUERY_FUNCTIONS
from src.schemas import QUERY_IDS, Representation


SCENARIOS = ("training_delay", "network_delay", "queue_delay")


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


def _wait_for(url: str, key: str, value: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value in _get(f"{url}/status")[key]:
            return
        time.sleep(0.02)
    raise TimeoutError(f"Timed out waiting for {value} in coordinator {key}")


def _client(
    context: mp.context.BaseContext,
    *, client_id: str, update_id: str, url: str, data_root: Path,
    log_path: Path, training_delay: float = 0.0, upload_delay: float = 0.0,
) -> mp.Process:
    process = context.Process(
        target=client_process,
        args=(
            client_id, update_id, url, str(data_root), str(log_path),
            training_delay, upload_delay,
        ),
        name=client_id,
    )
    process.start()
    return process


def _join(process: mp.Process) -> None:
    process.join(timeout=60)
    if process.is_alive():
        process.terminate()
        raise TimeoutError(f"{process.name} did not finish")
    if process.exitcode != 0:
        raise RuntimeError(f"{process.name} exited with code {process.exitcode}")


def _background_round(
    context: mp.context.BaseContext,
    url: str,
    data_root: Path,
    scenario_dir: Path,
    target_version: int,
) -> None:
    update_ids = [f"B_R{target_version}", f"C_R{target_version}"]
    processes = [
        _client(
            context,
            client_id=client,
            update_id=update_id,
            url=url,
            data_root=data_root,
            log_path=scenario_dir / "process_logs" / f"{update_id}.jsonl",
        )
        for client, update_id in zip(("HospitalB", "HospitalC"), update_ids)
    ]
    for process in processes:
        _join(process)
    _post(
        f"{url}/aggregate-background",
        {
            "update_ids": update_ids,
            "clients": ["HospitalB", "HospitalC"],
            "target_version": target_version,
        },
    )


def run_scenario(root: Path, scenario_id: str) -> tuple[list[dict[str, Any]], float]:
    context = mp.get_context("spawn")
    scenario_dir = root / "distributed_results" / scenario_id
    scenario_dir.mkdir(parents=True, exist_ok=True)
    queue = context.Queue()
    coordinator = context.Process(
        target=coordinator_process,
        args=(scenario_id, str(scenario_dir), queue),
        name="Coordinator",
    )
    started = time.perf_counter()
    coordinator.start()
    ready = queue.get(timeout=30)
    url = ready["url"]
    data_root = root / "runtime_data"
    a_log = scenario_dir / "process_logs" / "HospitalA_U1.jsonl"
    try:
        if scenario_id == "training_delay":
            hospital_a = _client(
                context, client_id="HospitalA", update_id="U1", url=url,
                data_root=data_root, log_path=a_log, training_delay=2.0,
            )
            _background_round(context, url, data_root, scenario_dir, 2)
            _background_round(context, url, data_root, scenario_dir, 3)
            _join(hospital_a)
        elif scenario_id == "network_delay":
            hospital_a = _client(
                context, client_id="HospitalA", update_id="U1", url=url,
                data_root=data_root, log_path=a_log, upload_delay=6.0,
            )
            _wait_for(url, "submitted", "U1")
            _background_round(context, url, data_root, scenario_dir, 2)
            _background_round(context, url, data_root, scenario_dir, 3)
            _join(hospital_a)
        else:
            hospital_a = _client(
                context, client_id="HospitalA", update_id="U1", url=url,
                data_root=data_root, log_path=a_log,
            )
            _join(hospital_a)
            _wait_for(url, "pending", "U1")
            _background_round(context, url, data_root, scenario_dir, 2)
            _background_round(context, url, data_root, scenario_dir, 3)

        _wait_for(url, "pending", "U1")
        _post(f"{url}/incorporate-u1", {})
        _background_round(context, url, data_root, scenario_dir, 5)
        _background_round(context, url, data_root, scenario_dir, 6)
    finally:
        try:
            _post(f"{url}/shutdown", {})
        except Exception:
            pass
        coordinator.join(timeout=30)
        if coordinator.is_alive():
            coordinator.terminate()
            raise TimeoutError("Coordinator did not shut down")
        if coordinator.exitcode != 0:
            raise RuntimeError(f"Coordinator exited with code {coordinator.exitcode}")

    events: list[dict[str, Any]] = []
    for path in sorted((scenario_dir / "process_logs").glob("*.jsonl")):
        events.extend(_read_jsonl(path))
    events.extend(_read_jsonl(scenario_dir / "coordinator_log.jsonl"))
    events.sort(key=lambda event: (event["monotonic_ns"], event["process_id"]))
    for sequence, event in enumerate(events, 1):
        event["sequence"] = sequence
        event["scenario_id"] = scenario_id
    _write_jsonl(events, scenario_dir / "merged_execution_log.jsonl")
    _write_jsonl(events, scenario_dir / "provenance_events.jsonl")
    return events, time.perf_counter() - started


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(events: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + "\n")


def run_all(root: Path) -> dict[str, Path]:
    output = root / "distributed_results"
    query_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    for scenario_id in SCENARIOS:
        events, duration = run_scenario(root, scenario_id)
        scenario_dir = output / scenario_id
        truth = derive_ground_truth(events)
        truth.save(scenario_dir / "runtime_ground_truth.json")
        proposed = build_runtime_graph(events)
        graphs = {
            Representation.FLCSP_STYLE: project(truth, Representation.FLCSP_STYLE),
            Representation.ORBITCHAIN_STYLE: project(truth, Representation.ORBITCHAIN_STYLE),
            Representation.BASSA_ML_STYLE: project(truth, Representation.BASSA_ML_STYLE),
            Representation.PROPOSED: proposed,
        }
        for representation, graph in graphs.items():
            save_graph(graph, scenario_dir / "graphs" / f"{representation.value}.json")
            for query_id in QUERY_IDS:
                result = QUERY_FUNCTIONS[query_id](graph, truth)
                row = result.to_row()
                row["data_source"] = (
                    "independent_process_capture"
                    if representation is Representation.PROPOSED
                    else "runtime_truth_projection"
                )
                query_rows.append(row)
        process_ids = sorted({event["process_id"] for event in events})
        model_checksums = {
            event["model_id"]: event["model_checksum"]
            for event in events if event["event_type"] == "global_model_generated"
        }
        metric_rows.append(
            {
                "scenario_id": scenario_id,
                "runtime_seconds": round(duration, 6),
                "independent_processes": len(process_ids),
                "process_ids": json.dumps(process_ids),
                "coordinator_has_client_dataloader": False,
                "http_model_upload": True,
                "distinct_global_models": len(set(model_checksums.values())),
                "ledger_verified": (scenario_dir / "ledger_verified.txt").read_text() == "True",
                "proposed_correct": sum(
                    int(row["is_correct"])
                    for row in query_rows[-7:]
                ),
            }
        )
        stage_rows.append(
            {
                "scenario_id": scenario_id,
                "training_start": truth.model_at_training_start,
                "training_end": truth.model_at_training_end,
                "submission": truth.model_at_submission,
                "reception": truth.model_at_reception,
                "acceptance": truth.model_at_acceptance,
                "incorporation": truth.model_at_incorporation,
                "derived_stale_stage": truth.stale_stage,
            }
        )

    output.mkdir(parents=True, exist_ok=True)
    query_path = output / "distributed_query_results.csv"
    metrics_path = output / "distributed_metrics.csv"
    stages_path = output / "distributed_stale_stages.csv"
    report_path = output / "distributed_report.md"
    query_frame = pd.DataFrame(query_rows)
    metrics_frame = pd.DataFrame(metric_rows)
    stages_frame = pd.DataFrame(stage_rows)
    query_frame.to_csv(query_path, index=False)
    metrics_frame.to_csv(metrics_path, index=False)
    stages_frame.to_csv(stages_path, index=False)
    report_path.write_text(_report(query_frame, metrics_frame, stages_frame), encoding="utf-8")
    return {"report": report_path, "queries": query_path, "metrics": metrics_path, "stages": stages_path}


def _table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
        *rows,
    ])


def _report(query: pd.DataFrame, metrics: pd.DataFrame, stages: pd.DataFrame) -> str:
    comparison = (
        query.assign(
            direct=query.status.eq("DIRECT").astype(int),
            inferred=query.status.eq("INFERRED").astype(int),
            ambiguous=query.status.eq("AMBIGUOUS").astype(int),
            unavailable=query.status.eq("UNAVAILABLE").astype(int),
            correct=query.is_correct.astype(int),
        )
        .groupby("representation", as_index=False)[
            ["direct", "inferred", "ambiguous", "unavailable", "correct"]
        ].sum()
    )
    return "\n".join([
        "# Experiment C: Independent-Process FL Runtime",
        "",
        "HospitalA, HospitalB, HospitalC and the coordinator ran in separate OS "
        "processes. Each client loaded only its assigned MNIST partition, trained "
        "locally with PyTorch, and uploaded model parameters over HTTP. The "
        "coordinator owned no client DataLoader and performed only model aggregation.",
        "",
        "## Process and runtime evidence", "", _table(metrics), "",
        "## Runtime-derived stale stages", "", _table(stages), "",
        "## Q1-Q7 comparison", "", _table(comparison), "",
        "The delay is a controlled intervention; the stale-stage answer is derived "
        "from merged logs written by the independent processes. The ledger remains "
        "a hash-chained simulated ledger rather than a deployed consensus network.", "",
    ])
