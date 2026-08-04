"""Consistency checks for the generated independent-process results."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / "experiment_c" / "distributed_results"


def test_experiment_c_runtime_stages_and_process_isolation() -> None:
    stages = pd.read_csv(ROOT / "distributed_stale_stages.csv").set_index("scenario_id")
    assert stages.loc["training_delay", "derived_stale_stage"] == "during_training"
    assert stages.loc["network_delay", "derived_stale_stage"] == "during_transmission"
    assert (
        stages.loc["queue_delay", "derived_stale_stage"]
        == "after_acceptance_before_incorporation"
    )
    metrics = pd.read_csv(ROOT / "distributed_metrics.csv")
    assert (metrics["independent_processes"] >= 4).all()
    assert (~metrics["coordinator_has_client_dataloader"]).all()
    assert metrics["http_model_upload"].all()
    assert (metrics["distinct_global_models"] == 6).all()
    assert metrics["ledger_verified"].all()


def test_experiment_c_proposed_answers_all_queries_directly() -> None:
    results = pd.read_csv(ROOT / "distributed_query_results.csv")
    proposed = results[results["representation"] == "proposed"]
    assert len(proposed) == 21
    assert proposed["is_correct"].all()
    assert (proposed["status"] == "DIRECT").all()
