"""Tests for the ground-truth histories and the three projections."""

from __future__ import annotations

import networkx as nx
import pytest

from src.graph_builder import nodes_by_subtype
from src.schemas import GroundTruth, Relation, Representation, Subtype


def test_scenarios_share_outcome_but_differ_in_stale_stage(
    ground_truths: list[GroundTruth],
) -> None:
    """Requirement 1: the three histories differ only in where staleness formed."""
    assert len(ground_truths) == 3
    stages = [item.stale_stage for item in ground_truths]
    causes = [item.stale_cause for item in ground_truths]
    assert len(set(stages)) == 3, "the three stale stages must be pairwise different"
    assert len(set(causes)) == 3

    for item in ground_truths:
        assert item.base_model == "GM1"
        assert item.aggregation_id == "A4"
        assert item.output_model == "GM4"
        assert item.descendant_models == ["GM5", "GM6"]
        assert item.all_downstream_models == ["GM4", "GM5", "GM6"]


def test_ground_truth_round_trips_through_json(
    tmp_path, ground_truths: list[GroundTruth]
) -> None:
    """A saved history reloads into an equal object, so runs are reproducible."""
    for item in ground_truths:
        path = tmp_path / f"{item.scenario_id}.json"
        item.save(path)
        assert GroundTruth.load(path) == item


def test_network_delay_separates_submission_and_reception(
    ground_truth_by_id: dict[str, GroundTruth],
) -> None:
    """Scenario 2 must distinguish sending from receiving the update."""
    history = ground_truth_by_id["network_delay"]
    assert history.submission_time < history.reception_time
    assert history.model_at_submission == "GM1"
    assert history.model_at_reception == "GM3"


def test_proposed_projection_keeps_every_lifecycle_event(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Requirement 2: the proposed graph keeps all lifecycle events and states."""
    required_activities = [
        Subtype.LOCAL_TRAINING,
        Subtype.UPDATE_GENERATION,
        Subtype.UPDATE_SUBMISSION,
        Subtype.UPDATE_RECEPTION,
        Subtype.UPDATE_ACCEPTANCE,
        Subtype.UPDATE_INCORPORATION,
        Subtype.AGGREGATION,
        Subtype.GLOBAL_MODEL_GENERATION,
        Subtype.BLOCKCHAIN_RECORDING,
    ]
    required_phases = {
        "training_start",
        "training_end",
        "submission",
        "reception",
        "acceptance",
        "incorporation",
        "aggregation",
    }
    for graph in graphs[Representation.PROPOSED].values():
        for subtype in required_activities:
            assert nodes_by_subtype(graph, subtype), f"missing {subtype.value}"
        phases = {
            graph.nodes[node]["phase"]
            for node in nodes_by_subtype(graph, Subtype.MODEL_STATE_SNAPSHOT)
        }
        assert required_phases <= phases
        assert nodes_by_subtype(graph, Subtype.TRANSACTION)
        assert nodes_by_subtype(graph, Subtype.BLOCK)


def test_flcsp_projection_has_no_submission_state(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Requirement 3: the FLCSP-style graph carries no submission information."""
    forbidden = [
        Subtype.MODEL_STATE_SNAPSHOT,
        Subtype.UPDATE_SUBMISSION,
        Subtype.UPDATE_RECEPTION,
        Subtype.UPDATE_ACCEPTANCE,
        Subtype.UPDATE_INCORPORATION,
        Subtype.TRANSACTION,
        Subtype.BLOCK,
    ]
    for graph in graphs[Representation.FLCSP_STYLE].values():
        for subtype in forbidden:
            assert not nodes_by_subtype(graph, subtype), f"unexpected {subtype.value}"
        assert nodes_by_subtype(graph, Subtype.LOCAL_TRAINING)
        assert nodes_by_subtype(graph, Subtype.AGGREGATION)


def test_orbitchain_projection_has_commit_partialagg_globalagg(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Requirement 4: the ORBITCHAIN-style graph keeps the on-chain event chain."""
    for graph in graphs[Representation.ORBITCHAIN_STYLE].values():
        for subtype in (
            Subtype.COMMIT,
            Subtype.PARTIAL_AGG,
            Subtype.GLOBAL_AGG,
            Subtype.DISTRIBUTE,
        ):
            assert nodes_by_subtype(graph, subtype), f"missing {subtype.value}"
        update = nodes_by_subtype(graph, Subtype.LOCAL_UPDATE)[0]
        assert graph.nodes[update]["update_hash"]
        assert graph.nodes[update]["signature"]
        assert isinstance(graph.nodes[update]["round"], int)
        # No lifecycle state snapshot and no explicit stale-stage field.
        assert not nodes_by_subtype(graph, Subtype.MODEL_STATE_SNAPSHOT)
        assert all("stale_stage" not in data for _, data in graph.nodes(data=True))


def test_orbitchain_update_hash_is_scenario_independent(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """The on-chain update hash depends on content, not on timing."""
    hashes = {
        graph.nodes["U1"]["update_hash"]
        for graph in graphs[Representation.ORBITCHAIN_STYLE].values()
    }
    assert len(hashes) == 1


def test_bassa_ml_projection_keeps_paper_grounded_objects(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Bassa-ML keeps Model Cards/ledger records but not invented checkpoints."""
    for graph in graphs[Representation.BASSA_ML_STYLE].values():
        assert nodes_by_subtype(graph, Subtype.LOCAL_TRAINING)
        assert nodes_by_subtype(graph, Subtype.LOCAL_UPDATE)
        assert nodes_by_subtype(graph, Subtype.MODEL_CARD)
        assert nodes_by_subtype(graph, Subtype.UPDATE_SUBMISSION)
        assert nodes_by_subtype(graph, Subtype.TRANSACTION)
        assert nodes_by_subtype(graph, Subtype.BLOCK)
        assert nodes_by_subtype(graph, Subtype.AGGREGATION)
        for subtype in (
            Subtype.UPDATE_RECEPTION,
            Subtype.UPDATE_ACCEPTANCE,
            Subtype.UPDATE_INCORPORATION,
            Subtype.MODEL_STATE_SNAPSHOT,
        ):
            assert not nodes_by_subtype(graph, subtype)


@pytest.mark.parametrize("representation", list(Representation))
def test_every_node_and_edge_carries_the_minimum_contract(
    representation: Representation,
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Requirement 8 of the graph model: nodes and edges carry mandatory fields."""
    for scenario_id, graph in graphs[representation].items():
        for node, data in graph.nodes(data=True):
            assert data["id"] == node
            assert data["node_type"] in {"Entity", "Activity", "Agent"}
            assert data["subtype"]
            assert data["representation"] == representation.value
            assert data["scenario_id"] == scenario_id
            assert "timestamp" in data
        for _, _, data in graph.edges(data=True):
            assert data["relation"] in {item.value for item in Relation}
            assert data["representation"] == representation.value
            assert data["scenario_id"] == scenario_id
