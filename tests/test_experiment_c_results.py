import csv
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_docker_trials_are_complete() -> None:
    path = ROOT / "experiment_c" / "docker_trials" / "all_trials_updates.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 120
    assert {int(row["trial"]) for row in rows} == set(range(1, 11))
    assert sum(row["is_stale"] == "True" for row in rows) == 47


def test_docker_results_were_not_prelabelled() -> None:
    client = (ROOT / "experiment_c" / "client.py").read_text()
    assert "delay_per_batch=0.0" in client
    assert "stale_stage" not in client
    assert "is_stale" not in client


def test_each_update_was_incorporated() -> None:
    path = ROOT / "experiment_c" / "docker_trials" / "all_trials_updates.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["incorporated_version"] for row in rows)


def test_provenance_queries_match_runtime_audit() -> None:
    path = ROOT / "experiment_c" / "docker_trials" / "provenance_query_results.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 840
    assert all(row["correct"] == "True" for row in rows)


def test_missing_evidence_is_exposed() -> None:
    path = ROOT / "experiment_c" / "docker_trials" / "missing_event_results.csv"
    with path.open(newline="") as handle:
        rows = {row["case"]: row for row in csv.DictReader(handle)}
    assert rows["complete"]["evidence_complete"] == "True"
    assert rows["missing_download"]["stale_detection_answer"] == ""
    assert rows["missing_training_end"]["stage_answer"] == ""
    assert rows["missing_training_end"]["evidence_complete"] == "False"
