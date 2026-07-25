"""Tests for the ablation study and for the generated output files."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import pytest

import main
from src.projections.proposed_projection import ABLATIONS, apply_ablation
from src.query_engine import run_all_queries
from src.schemas import GroundTruth, QueryStatus, Representation


def _status(
    graph: nx.MultiDiGraph, ground_truth: GroundTruth, query_id: str
) -> tuple[QueryStatus, object, bool]:
    """Return ``(status, answer, is_correct)`` of one query on one graph."""
    for result in run_all_queries(graph, ground_truth):
        if result.query_id == query_id:
            return result.status, result.answer, result.is_correct
    raise AssertionError(f"no result for {query_id}")


def test_removing_submission_state_breaks_q2(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Requirement 6: without the submission state, Q2 is no longer DIRECT."""
    for scenario_id, ground_truth in ground_truth_by_id.items():
        graph = graphs[Representation.PROPOSED][scenario_id]
        assert _status(graph, ground_truth, "Q2")[0] is QueryStatus.DIRECT
        ablated = apply_ablation(graph, "A1")
        status, _, _ = _status(ablated, ground_truth, "Q2")
        assert status is not QueryStatus.DIRECT
        assert status is QueryStatus.UNAVAILABLE


def test_removing_submission_state_makes_transmission_staleness_ambiguous(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """A1 costs Q5 its precision exactly where the submission state mattered."""
    ground_truth = ground_truth_by_id["network_delay"]
    graph = graphs[Representation.PROPOSED]["network_delay"]
    assert _status(graph, ground_truth, "Q5")[0] is QueryStatus.DIRECT
    ablated = apply_ablation(graph, "A1")
    assert _status(ablated, ground_truth, "Q5")[0] is QueryStatus.AMBIGUOUS


def test_removing_acceptance_event_breaks_q3_q5_and_q7(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """A2 removes the acceptance record used by three different queries."""
    ground_truth = ground_truth_by_id["queue_delay"]
    ablated = apply_ablation(graphs[Representation.PROPOSED]["queue_delay"], "A2")
    assert _status(ablated, ground_truth, "Q3")[0] is QueryStatus.UNAVAILABLE
    assert _status(ablated, ground_truth, "Q5")[0] is QueryStatus.AMBIGUOUS
    assert _status(ablated, ground_truth, "Q7")[0] is QueryStatus.UNAVAILABLE


def test_removing_aggregation_state_hides_queue_staleness(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """A3: without the aggregation-time state, queue staleness cannot be located."""
    ground_truth = ground_truth_by_id["queue_delay"]
    ablated = apply_ablation(graphs[Representation.PROPOSED]["queue_delay"], "A3")
    status, _, correct = _status(ablated, ground_truth, "Q5")
    assert status is QueryStatus.AMBIGUOUS
    assert correct is False


def test_removing_cross_round_derivation_truncates_q6(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Requirement 7: without cross-round lineage, Q6 only returns GM4."""
    for scenario_id, ground_truth in ground_truth_by_id.items():
        graph = graphs[Representation.PROPOSED][scenario_id]
        _, before, correct_before = _status(graph, ground_truth, "Q6")
        assert before["all"] == ["GM4", "GM5", "GM6"] and correct_before
        ablated = apply_ablation(graph, "A4")
        _, after, correct_after = _status(ablated, ground_truth, "Q6")
        assert after["all"] == ["GM4"]
        assert after["later"] == []
        assert correct_after is False


def test_removing_transaction_binding_breaks_q7(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Requirement 8: without event-to-transaction binding, Q7 has no evidence."""
    for scenario_id, ground_truth in ground_truth_by_id.items():
        ablated = apply_ablation(graphs[Representation.PROPOSED][scenario_id], "A5")
        status, answer, correct = _status(ablated, ground_truth, "Q7")
        assert status is QueryStatus.UNAVAILABLE
        assert not answer
        assert correct is False


def test_merging_lifecycle_events_reintroduces_commit_ambiguity(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """A6: a single merged Commit brings back the ORBITCHAIN-style ambiguity."""
    ground_truth = ground_truth_by_id["network_delay"]
    ablated = apply_ablation(graphs[Representation.PROPOSED]["network_delay"], "A6")
    status_q2, answer_q2, correct_q2 = _status(ablated, ground_truth, "Q2")
    assert status_q2 is QueryStatus.INFERRED
    assert answer_q2 == "GM3" and correct_q2 is False
    assert _status(ablated, ground_truth, "Q5")[0] is QueryStatus.AMBIGUOUS
    assert _status(ablated, ground_truth, "Q7")[0] is QueryStatus.AMBIGUOUS


def test_ablation_never_touches_the_original_graph(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Ablations operate on copies so the study can be replayed in any order."""
    graph = graphs[Representation.PROPOSED]["training_delay"]
    before = (graph.number_of_nodes(), graph.number_of_edges())
    for ablation_id in ABLATIONS:
        apply_ablation(graph, ablation_id)
    assert (graph.number_of_nodes(), graph.number_of_edges()) == before


def test_unknown_ablation_is_rejected(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """An unknown ablation identifier raises a clear error."""
    with pytest.raises(KeyError):
        apply_ablation(graphs[Representation.PROPOSED]["training_delay"], "A99")


def test_pipeline_writes_all_non_empty_outputs(tmp_path, monkeypatch) -> None:
    """Requirement 10: every CSV and the Markdown report are produced and filled."""
    monkeypatch.setattr(main, "GROUND_TRUTH_DIR", tmp_path / "ground_truth")
    monkeypatch.setattr(main, "GENERATED_DIR", tmp_path / "generated")
    monkeypatch.setattr(main, "RESULTS_DIR", tmp_path / "results")

    main.generate(verbose=False)
    paths = main.report(verbose=False)

    for name in (
        "query_results",
        "query_coverage",
        "indistinguishable_pairs",
        "ablation_results",
    ):
        frame = pd.read_csv(paths[name])
        assert not frame.empty, f"{name}.csv is empty"

    report_text = paths["experiment_report"].read_text(encoding="utf-8")
    assert len(report_text) > 2000
    for heading in (
        "Objective",
        "Ground-truth scenarios",
        "Representations",
        "Queries",
        "Coverage results",
        "Indistinguishability findings",
        "Ablation findings",
        "Limitations",
    ):
        assert heading in report_text
    assert "full reproduction of FLCSP or ORBITCHAIN" in report_text
    assert "representation sufficiency" in report_text
