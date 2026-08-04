"""Tests for the seven tracing queries."""

from __future__ import annotations

import networkx as nx
import pytest

from src.query_engine import run_all_queries
from src.schemas import QUERY_IDS, GroundTruth, QueryStatus, Representation


def _results(graph: nx.MultiDiGraph, ground_truth: GroundTruth) -> dict[str, object]:
    """Run every query and index the results by query id."""
    return {result.query_id: result for result in run_all_queries(graph, ground_truth)}


@pytest.mark.parametrize("scenario_id", ["training_delay", "network_delay", "queue_delay"])
def test_proposed_answers_every_query_correctly(
    scenario_id: str,
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Requirement 5: the proposed representation answers Q1..Q7 correctly."""
    ground_truth = ground_truth_by_id[scenario_id]
    results = _results(graphs[Representation.PROPOSED][scenario_id], ground_truth)
    assert set(results) == set(QUERY_IDS)
    for query_id, result in results.items():
        assert result.status is QueryStatus.DIRECT, f"{query_id} is {result.status}"
        assert result.is_correct, f"{query_id} answered {result.answer}"


def test_proposed_recovers_the_stale_stage_of_each_history(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Q5 must return a different, correct stage for each of the three histories."""
    answers = {}
    for scenario_id, ground_truth in ground_truth_by_id.items():
        result = _results(
            graphs[Representation.PROPOSED][scenario_id], ground_truth
        )["Q5"]
        answers[scenario_id] = result.answer["stale_stage"]
    assert answers == {
        "training_delay": "during_training",
        "network_delay": "during_transmission",
        "queue_delay": "after_acceptance_before_incorporation",
    }


def test_flcsp_cannot_answer_lifecycle_state_queries(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """The FLCSP-style abstraction has no submission/acceptance state or evidence."""
    for scenario_id, ground_truth in ground_truth_by_id.items():
        results = _results(
            graphs[Representation.FLCSP_STYLE][scenario_id], ground_truth
        )
        assert results["Q1"].status is QueryStatus.DIRECT and results["Q1"].is_correct
        assert results["Q4"].status is QueryStatus.DIRECT and results["Q4"].is_correct
        assert results["Q6"].status is QueryStatus.DIRECT and results["Q6"].is_correct
        for query_id in ("Q2", "Q3", "Q7"):
            assert results[query_id].status is QueryStatus.UNAVAILABLE
            assert results[query_id].missing_information
        assert results["Q5"].status is QueryStatus.AMBIGUOUS
        assert len(results["Q5"].possible_answers) > 1
        assert results["Q5"].ambiguity_reason


def test_orbitchain_depends_on_inference_and_loses_the_stale_stage(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """The ORBITCHAIN-style abstraction answers state queries only by assumption."""
    for scenario_id, ground_truth in ground_truth_by_id.items():
        results = _results(
            graphs[Representation.ORBITCHAIN_STYLE][scenario_id], ground_truth
        )
        for query_id in ("Q1", "Q2", "Q3"):
            assert results[query_id].status is QueryStatus.INFERRED
            assert results[query_id].inference_assumption
        assert results["Q4"].status is QueryStatus.DIRECT
        assert results["Q5"].status is QueryStatus.UNAVAILABLE
        assert results["Q5"].missing_information
        assert results["Q7"].status is QueryStatus.AMBIGUOUS


def test_orbitchain_inference_is_wrong_when_the_commit_is_conflated(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Treating Commit as the submission misdates the network-delay history."""
    results = _results(
        graphs[Representation.ORBITCHAIN_STYLE]["network_delay"],
        ground_truth_by_id["network_delay"],
    )
    assert results["Q2"].answer == "GM3"
    assert ground_truth_by_id["network_delay"].model_at_submission == "GM1"
    assert results["Q2"].is_correct is False


def test_bassa_ml_capability_profile(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Bassa-ML answers model/aggregation lineage but lacks lifecycle states."""
    for scenario_id, ground_truth in ground_truth_by_id.items():
        results = _results(
            graphs[Representation.BASSA_ML_STYLE][scenario_id], ground_truth
        )
        assert results["Q1"].status is QueryStatus.DIRECT
        assert results["Q4"].status is QueryStatus.DIRECT
        assert results["Q6"].status is QueryStatus.INFERRED
        assert results["Q6"].inference_assumption
        assert results["Q2"].status is QueryStatus.UNAVAILABLE
        assert results["Q3"].status is QueryStatus.UNAVAILABLE
        assert results["Q5"].status is QueryStatus.AMBIGUOUS
        assert results["Q7"].status is QueryStatus.UNAVAILABLE


def test_no_query_ever_raises_on_an_empty_graph(
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Requirement 17: missing information yields a status, never an exception."""
    empty: nx.MultiDiGraph = nx.MultiDiGraph(representation="empty", scenario_id="none")
    results = run_all_queries(empty, ground_truth_by_id["training_delay"])
    assert len(results) == len(QUERY_IDS)
    for result in results:
        assert result.status is QueryStatus.UNAVAILABLE
        assert result.is_correct is False


def test_results_are_reproducible(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Running the same query twice yields identical results."""
    graph = graphs[Representation.PROPOSED]["queue_delay"]
    ground_truth = ground_truth_by_id["queue_delay"]
    first = [result.to_dict() for result in run_all_queries(graph, ground_truth)]
    second = [result.to_dict() for result in run_all_queries(graph, ground_truth)]
    assert first == second
