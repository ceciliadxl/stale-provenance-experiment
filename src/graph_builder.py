"""Construction, (de)serialisation and traversal helpers for provenance graphs.

All three representations are materialised as `networkx.MultiDiGraph` objects
that follow the same conventions, so that the query engine can be written once
and applied to every representation:

* every node carries ``id``, ``node_type``, ``subtype``, ``representation`` and
  ``scenario_id``; ``timestamp`` is present when the node is time-stamped;
* every edge carries ``relation``, ``representation`` and ``scenario_id``.

Domain specific attributes (``round``, ``observed_model``, ``update_hash`` ...)
are added on top of that minimum contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import networkx as nx

from .schemas import NodeType, Relation, Representation, Subtype


class ProvenanceGraphBuilder:
    """Small helper that keeps `representation`/`scenario_id` off the call site."""

    def __init__(self, representation: Representation, scenario_id: str) -> None:
        """Create an empty graph tagged with a representation and a scenario."""
        self.representation = representation
        self.scenario_id = scenario_id
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph(
            representation=representation.value, scenario_id=scenario_id
        )

    def add_node(
        self,
        node_id: str,
        node_type: NodeType,
        subtype: Subtype,
        timestamp: int | None = None,
        **attributes: Any,
    ) -> str:
        """Add (or update) a node and return its identifier."""
        self.graph.add_node(
            node_id,
            id=node_id,
            node_type=node_type.value,
            subtype=subtype.value,
            timestamp=timestamp,
            representation=self.representation.value,
            scenario_id=self.scenario_id,
            **attributes,
        )
        return node_id

    def add_edge(
        self,
        source: str,
        relation: Relation,
        target: str,
        **attributes: Any,
    ) -> None:
        """Add a relation edge from `source` to `target`."""
        if source not in self.graph or target not in self.graph:
            raise KeyError(
                f"Cannot add edge {source} -{relation.value}-> {target}: "
                "both endpoints must exist"
            )
        self.graph.add_edge(
            source,
            target,
            key=relation.value,
            relation=relation.value,
            representation=self.representation.value,
            scenario_id=self.scenario_id,
            **attributes,
        )


# --------------------------------------------------------------------------- #
# Traversal helpers
# --------------------------------------------------------------------------- #
def nodes_by_subtype(graph: nx.MultiDiGraph, subtype: Subtype) -> list[str]:
    """Return the identifiers of all nodes with the given subtype, sorted."""
    return sorted(
        node
        for node, data in graph.nodes(data=True)
        if data.get("subtype") == subtype.value
    )


def node_attr(graph: nx.MultiDiGraph, node: str, key: str, default: Any = None) -> Any:
    """Return one attribute of `node`, or `default` when it is absent."""
    if node not in graph:
        return default
    value = graph.nodes[node].get(key, default)
    return default if value is None else value


def successors(
    graph: nx.MultiDiGraph, node: str, relation: Relation
) -> list[str]:
    """Return the targets of all `relation` edges leaving `node`, sorted."""
    if node not in graph:
        return []
    return sorted(
        {
            target
            for _, target, data in graph.out_edges(node, data=True)
            if data.get("relation") == relation.value
        }
    )


def predecessors(
    graph: nx.MultiDiGraph, node: str, relation: Relation
) -> list[str]:
    """Return the sources of all `relation` edges entering `node`, sorted."""
    if node not in graph:
        return []
    return sorted(
        {
            source
            for source, _, data in graph.in_edges(node, data=True)
            if data.get("relation") == relation.value
        }
    )


def successors_of_subtype(
    graph: nx.MultiDiGraph, node: str, relation: Relation, subtype: Subtype
) -> list[str]:
    """Return `relation` successors of `node` restricted to one subtype."""
    return [
        target
        for target in successors(graph, node, relation)
        if graph.nodes[target].get("subtype") == subtype.value
    ]


def predecessors_of_subtype(
    graph: nx.MultiDiGraph, node: str, relation: Relation, subtype: Subtype
) -> list[str]:
    """Return `relation` predecessors of `node` restricted to one subtype."""
    return [
        source
        for source in predecessors(graph, node, relation)
        if graph.nodes[source].get("subtype") == subtype.value
    ]


def iter_edges(graph: nx.MultiDiGraph) -> Iterator[tuple[str, str, str]]:
    """Yield ``(source, relation, target)`` triples for every edge."""
    for source, target, data in graph.edges(data=True):
        yield source, data.get("relation", ""), target


def remove_nodes(graph: nx.MultiDiGraph, nodes: list[str]) -> None:
    """Remove `nodes` (and their incident edges) from `graph`, ignoring absentees."""
    graph.remove_nodes_from([node for node in nodes if node in graph])


def remove_edges_with_relation(graph: nx.MultiDiGraph, relation: Relation) -> int:
    """Remove every edge carrying `relation` and return how many were removed."""
    doomed = [
        (source, target, key)
        for source, target, key, data in graph.edges(keys=True, data=True)
        if data.get("relation") == relation.value
    ]
    graph.remove_edges_from(doomed)
    return len(doomed)


# --------------------------------------------------------------------------- #
# Serialisation
# --------------------------------------------------------------------------- #
def graph_to_dict(graph: nx.MultiDiGraph) -> dict[str, Any]:
    """Return a deterministic, JSON-serialisable dictionary form of `graph`."""
    return {
        "graph": dict(sorted(graph.graph.items())),
        "nodes": [
            dict(sorted(data.items()))
            for _, data in sorted(graph.nodes(data=True), key=lambda item: item[0])
        ],
        "edges": sorted(
            (
                {
                    "source": source,
                    "target": target,
                    **dict(sorted(data.items())),
                }
                for source, target, data in graph.edges(data=True)
            ),
            key=lambda edge: (edge["source"], edge["relation"], edge["target"]),
        ),
    }


def dict_to_graph(payload: dict[str, Any]) -> nx.MultiDiGraph:
    """Rebuild a `MultiDiGraph` from `graph_to_dict` output."""
    graph: nx.MultiDiGraph = nx.MultiDiGraph(**payload.get("graph", {}))
    for node in payload["nodes"]:
        attributes = dict(node)
        graph.add_node(attributes["id"], **attributes)
    for edge in payload["edges"]:
        attributes = dict(edge)
        source = attributes.pop("source")
        target = attributes.pop("target")
        graph.add_edge(source, target, key=attributes["relation"], **attributes)
    return graph


def save_graph(graph: nx.MultiDiGraph, path: str | Path) -> Path:
    """Write `graph` to `path` as indented JSON and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(graph_to_dict(graph), handle, indent=2, sort_keys=False)
        handle.write("\n")
    return path


def load_graph(path: str | Path) -> nx.MultiDiGraph:
    """Read a graph previously written by `save_graph`."""
    with open(path, "r", encoding="utf-8") as handle:
        return dict_to_graph(json.load(handle))


def graph_summary(graph: nx.MultiDiGraph) -> dict[str, Any]:
    """Return a small summary used for logging and for the JSONL index."""
    subtype_counts: dict[str, int] = {}
    for _, data in graph.nodes(data=True):
        subtype_counts[data["subtype"]] = subtype_counts.get(data["subtype"], 0) + 1
    relation_counts: dict[str, int] = {}
    for _, relation, _ in iter_edges(graph):
        relation_counts[relation] = relation_counts.get(relation, 0) + 1
    return {
        "representation": graph.graph.get("representation"),
        "scenario_id": graph.graph.get("scenario_id"),
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "node_subtypes": dict(sorted(subtype_counts.items())),
        "relations": dict(sorted(relation_counts.items())),
    }
