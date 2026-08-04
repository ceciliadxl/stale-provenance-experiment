"""Tests for canonicalisation, hashing and the indistinguishability analysis."""

from __future__ import annotations

import networkx as nx

from src.indistinguishability import (
    compare_all,
    graphs_isomorphic,
    representation_hash,
    scenario_distinguishability,
)
from src.schemas import GroundTruth, Representation


def test_canonical_hash_ignores_the_scenario_label(
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Relabelling a graph's scenario must not change its representation hash."""
    graph = graphs[Representation.PROPOSED]["training_delay"]
    relabelled = graph.copy()
    relabelled.graph["scenario_id"] = "somewhere_else"
    for _, data in relabelled.nodes(data=True):
        data["scenario_id"] = "somewhere_else"
    for _, _, data in relabelled.edges(data=True):
        data["scenario_id"] = "somewhere_else"
    assert representation_hash(graph) == representation_hash(relabelled)


def test_identical_projections_are_detected(
    ground_truths: list[GroundTruth],
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Requirement 9: histories mapping to the same record must be flagged."""
    findings = compare_all(ground_truths, graphs)
    identical = {
        (finding.representation, finding.scenario_a, finding.scenario_b)
        for finding in findings
        if finding.same_projection_hash
    }
    assert identical, "at least one pair of histories must collapse onto one record"
    for representation, scenario_a, scenario_b in identical:
        left = graphs[Representation(representation)][scenario_a]
        right = graphs[Representation(representation)][scenario_b]
        assert representation_hash(left) == representation_hash(right)
        assert graphs_isomorphic(left, right)
        # A collapsed pair must be reported as indistinguishable for Q5.
        collapsed = [
            finding
            for finding in findings
            if finding.representation == representation
            and finding.scenario_a == scenario_a
            and finding.scenario_b == scenario_b
            and finding.query_id == "Q5"
        ]
        assert collapsed and collapsed[0].indistinguishable
        assert collapsed[0].conclusion == "IDENTICAL_PROJECTION"


def test_baselines_cannot_separate_the_histories_but_the_proposal_can(
    ground_truths: list[GroundTruth],
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Q5 separates all three histories only under the proposed representation."""
    findings = compare_all(ground_truths, graphs)
    by_representation = {
        representation: [
            finding
            for finding in findings
            if finding.representation == representation.value
            and finding.query_id == "Q5"
        ]
        for representation in Representation
    }
    assert all(
        finding.indistinguishable
        for finding in by_representation[Representation.FLCSP_STYLE]
    )
    assert all(
        finding.indistinguishable
        for finding in by_representation[Representation.ORBITCHAIN_STYLE]
    )
    assert all(
        finding.indistinguishable
        for finding in by_representation[Representation.BASSA_ML_STYLE]
    )
    assert all(
        finding.distinguishable_by_query and not finding.indistinguishable
        for finding in by_representation[Representation.PROPOSED]
    )
    assert (
        scenario_distinguishability(findings, Representation.PROPOSED, "Q5") == 1.0
    )
    assert scenario_distinguishability(findings, Representation.FLCSP_STYLE, "Q5") == 0.0
    assert (
        scenario_distinguishability(findings, Representation.ORBITCHAIN_STYLE, "Q5")
        == 0.0
    )


def test_findings_cover_every_pair_and_query(
    ground_truths: list[GroundTruth],
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> None:
    """Four representations x three scenario pairs x seven queries."""
    findings = compare_all(ground_truths, graphs)
    assert len(findings) == 4 * 3 * 7
    assert {finding.conclusion for finding in findings} <= {
        "SAME_GROUND_TRUTH",
        "IDENTICAL_PROJECTION",
        "ISOMORPHIC_PROJECTION",
        "QUERY_INDISTINGUISHABLE",
        "DISTINGUISHABLE",
    }
