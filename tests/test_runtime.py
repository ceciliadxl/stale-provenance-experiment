"""Runtime validation checks for Experiment B."""

from pathlib import Path

from experimet_b.runtime.evaluate import derive_ground_truth
from experimet_b.runtime.experiment import run_scenario
from experimet_b.runtime.graph import build_runtime_graph
from experimet_b.runtime.ledger import HashChainedLedger
from src.query_engine import run_all_queries
from src.schemas import QueryStatus


def test_hash_chained_ledger_verifies() -> None:
    ledger = HashChainedLedger("test")
    ledger.record("submitted", {"update_id": "U1"})
    ledger.record("accepted", {"update_id": "U1"})
    assert ledger.verify()
    assert ledger.records[1].previous_hash == ledger.records[0].block_hash


def test_runtime_training_delay_is_derived_and_traceable() -> None:
    root = Path(__file__).resolve().parents[1]
    run = run_scenario("training_delay", root / "experimet_b" / "runtime_data")
    truth = derive_ground_truth(run.bus.audit_log.events)
    assert truth.model_at_training_start == "GM1"
    assert truth.model_at_training_end == "GM3"
    assert truth.stale_stage == "during_training"
    graph = build_runtime_graph(run.bus.provenance.events)
    results = run_all_queries(graph, truth)
    assert len(results) == 7
    assert all(result.status is QueryStatus.DIRECT for result in results)
    assert all(result.is_correct for result in results)
    assert run.ledger.verify()
    assert len(run.model_checksums) == 6
    assert len(set(run.model_checksums.values())) == 6
