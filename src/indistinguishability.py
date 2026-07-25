"""Indistinguishability analysis between ground-truth histories.

Two ground-truth histories are *indistinguishable* under a representation when
they have different ground-truth answers but the representation does not allow
an observer to tell them apart.  Three complementary criteria are computed:

``same_projection_hash``
    The canonicalised projections (scenario labels removed, nodes and edges
    sorted) hash to the same value -- the recorded provenance is byte-for-byte
    the same history.

``graph_isomorphic``
    The projections are isomorphic under attribute-preserving node and edge
    matching, i.e. they are the same record up to node renaming.

``distinguishable_by_query``
    Running a query on both projections yields two answers that are *both
    correct* and *different*.  Only then can an analyst actually separate the
    two histories by asking that question.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable

import networkx as nx

from .graph_builder import graph_to_dict
from .query_engine import QUERY_FUNCTIONS, run_all_queries
from .schemas import (
    QUERY_IDS,
    GroundTruth,
    QueryResult,
    QueryStatus,
    Representation,
)

#: Node and edge attributes that carry no semantics for the comparison.
VOLATILE_ATTRIBUTES = frozenset({"scenario_id", "ablation_id"})


def canonical_form(graph: nx.MultiDiGraph) -> dict[str, Any]:
    """Return a canonical, scenario-independent dictionary form of `graph`.

    Scenario labels are removed, nodes are sorted by identifier and edges by
    ``(source, relation, target)`` so that two projections of two different
    histories can be compared directly.
    """
    payload = graph_to_dict(graph)
    return {
        "representation": payload["graph"].get("representation"),
        "nodes": [
            {
                key: value
                for key, value in node.items()
                if key not in VOLATILE_ATTRIBUTES
            }
            for node in payload["nodes"]
        ],
        "edges": [
            {
                key: value
                for key, value in edge.items()
                if key not in VOLATILE_ATTRIBUTES
            }
            for edge in payload["edges"]
        ],
    }


def canonical_json(graph: nx.MultiDiGraph) -> str:
    """Return the canonical JSON serialisation used for hashing."""
    return json.dumps(
        canonical_form(graph), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def representation_hash(graph: nx.MultiDiGraph) -> str:
    """Return the SHA-256 hash of the canonical form of `graph`."""
    return hashlib.sha256(canonical_json(graph).encode("utf-8")).hexdigest()


def _node_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Compare two nodes ignoring their identifier and volatile attributes."""
    ignored = VOLATILE_ATTRIBUTES | {"id"}
    return {k: v for k, v in left.items() if k not in ignored} == {
        k: v for k, v in right.items() if k not in ignored
    }


def _edge_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Compare two multi-edge bundles by the set of relations they carry."""

    def relations(bundle: dict[str, Any]) -> set[str]:
        """Return the relation names present in one multi-edge bundle."""
        return {data.get("relation") for data in bundle.values()}

    return relations(left) == relations(right)


def graphs_isomorphic(left: nx.MultiDiGraph, right: nx.MultiDiGraph) -> bool:
    """Return whether two projections are isomorphic with matching attributes."""
    return nx.is_isomorphic(left, right, node_match=_node_match, edge_match=_edge_match)


@dataclass(frozen=True)
class PairFinding:
    """One row of ``indistinguishable_pairs.csv``."""

    representation: str
    scenario_a: str
    scenario_b: str
    same_projection_hash: bool
    graph_isomorphic: bool
    query_id: str
    ground_truth_a: str
    ground_truth_b: str
    answer_a: str
    answer_b: str
    status_a: str
    status_b: str
    distinguishable_by_query: bool
    indistinguishable: bool
    conclusion: str

    def to_row(self) -> dict[str, Any]:
        """Return the finding as a CSV-friendly dictionary."""
        return {
            "representation": self.representation,
            "scenario_a": self.scenario_a,
            "scenario_b": self.scenario_b,
            "same_projection_hash": self.same_projection_hash,
            "graph_isomorphic": self.graph_isomorphic,
            "query_id": self.query_id,
            "ground_truth_a": self.ground_truth_a,
            "ground_truth_b": self.ground_truth_b,
            "answer_a": self.answer_a,
            "answer_b": self.answer_b,
            "status_a": self.status_a,
            "status_b": self.status_b,
            "distinguishable_by_query": self.distinguishable_by_query,
            "indistinguishable": self.indistinguishable,
            "conclusion": self.conclusion,
        }


def _as_text(value: Any) -> str:
    """Render an answer or ground-truth value as a compact string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _result_for(results: Iterable[QueryResult], query_id: str) -> QueryResult:
    """Return the result of `query_id` inside a list of results."""
    for result in results:
        if result.query_id == query_id:
            return result
    raise KeyError(f"No result for {query_id}")


def compare_pair(
    representation: Representation,
    ground_truth_a: GroundTruth,
    graph_a: nx.MultiDiGraph,
    ground_truth_b: GroundTruth,
    graph_b: nx.MultiDiGraph,
    query_ids: list[str] | None = None,
) -> list[PairFinding]:
    """Compare two histories under one representation, query by query."""
    query_ids = query_ids or QUERY_IDS
    same_hash = representation_hash(graph_a) == representation_hash(graph_b)
    isomorphic = same_hash or graphs_isomorphic(graph_a, graph_b)

    results_a = {result.query_id: result for result in run_all_queries(graph_a, ground_truth_a)}
    results_b = {result.query_id: result for result in run_all_queries(graph_b, ground_truth_b)}

    findings: list[PairFinding] = []
    for query_id in query_ids:
        result_a = results_a[query_id]
        result_b = results_b[query_id]
        truth_a = ground_truth_a.ground_truth_for(query_id)
        truth_b = ground_truth_b.ground_truth_for(query_id)
        truth_differs = _as_text(truth_a) != _as_text(truth_b)

        distinguishable = (
            result_a.is_correct
            and result_b.is_correct
            and _as_text(result_a.answer) != _as_text(result_b.answer)
        )
        indistinguishable = truth_differs and not distinguishable

        findings.append(
            PairFinding(
                representation=representation.value,
                scenario_a=ground_truth_a.scenario_id,
                scenario_b=ground_truth_b.scenario_id,
                same_projection_hash=same_hash,
                graph_isomorphic=isomorphic,
                query_id=query_id,
                ground_truth_a=_as_text(truth_a),
                ground_truth_b=_as_text(truth_b),
                answer_a=_as_text(result_a.answer),
                answer_b=_as_text(result_b.answer),
                status_a=result_a.status.value,
                status_b=result_b.status.value,
                distinguishable_by_query=distinguishable,
                indistinguishable=indistinguishable,
                conclusion=_conclusion(
                    same_hash, isomorphic, truth_differs, distinguishable
                ),
            )
        )
    return findings


def _conclusion(
    same_hash: bool, isomorphic: bool, truth_differs: bool, distinguishable: bool
) -> str:
    """Summarise one pairwise comparison in a single label."""
    if not truth_differs:
        return "SAME_GROUND_TRUTH"
    if same_hash:
        return "IDENTICAL_PROJECTION"
    if isomorphic:
        return "ISOMORPHIC_PROJECTION"
    if not distinguishable:
        return "QUERY_INDISTINGUISHABLE"
    return "DISTINGUISHABLE"


def compare_all(
    ground_truths: list[GroundTruth],
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    query_ids: list[str] | None = None,
) -> list[PairFinding]:
    """Compare every pair of histories under every representation."""
    by_id = {ground_truth.scenario_id: ground_truth for ground_truth in ground_truths}
    findings: list[PairFinding] = []
    for representation, scenario_graphs in graphs.items():
        for scenario_a, scenario_b in combinations(sorted(scenario_graphs), 2):
            findings.extend(
                compare_pair(
                    representation,
                    by_id[scenario_a],
                    scenario_graphs[scenario_a],
                    by_id[scenario_b],
                    scenario_graphs[scenario_b],
                    query_ids=query_ids,
                )
            )
    return findings


def scenario_distinguishability(
    findings: list[PairFinding], representation: Representation, query_id: str
) -> float:
    """Return the share of scenarios uniquely identified by `query_id`.

    A scenario counts as uniquely identified when, for every other scenario
    with a different ground-truth answer, the query separates the two.
    """
    scenarios: set[str] = set()
    blocked: set[str] = set()
    for finding in findings:
        if finding.representation != representation.value or finding.query_id != query_id:
            continue
        scenarios.update({finding.scenario_a, finding.scenario_b})
        if finding.indistinguishable:
            blocked.update({finding.scenario_a, finding.scenario_b})
    if not scenarios:
        return 0.0
    return (len(scenarios) - len(blocked)) / len(scenarios)


def structural_distinguishability(
    graphs: dict[str, nx.MultiDiGraph]
) -> float:
    """Return the share of scenarios whose projection hash is unique."""
    if not graphs:
        return 0.0
    hashes = {scenario: representation_hash(graph) for scenario, graph in graphs.items()}
    counts: dict[str, int] = {}
    for value in hashes.values():
        counts[value] = counts.get(value, 0) + 1
    unique = sum(1 for value in hashes.values() if counts[value] == 1)
    return unique / len(hashes)


def query_status_matrix(
    graph: nx.MultiDiGraph, ground_truth: GroundTruth
) -> dict[str, QueryStatus]:
    """Return ``{query id: status}`` for one projected graph (used in tests)."""
    return {
        query_id: QUERY_FUNCTIONS[query_id](graph, ground_truth).status
        for query_id in QUERY_IDS
    }
