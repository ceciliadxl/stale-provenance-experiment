"""Proposed representation projection (and its ablations).

The proposed representation keeps everything the two baselines keep and adds
the three ingredients that the experiment claims are necessary for
unambiguous stale-update tracing:

1. **explicit lifecycle events** -- ``UpdateGeneration``, ``UpdateSubmission``,
   ``UpdateReception``, ``UpdateAcceptance`` and ``UpdateIncorporation`` are
   distinct activities linked by ``wasInformedBy``;
2. **asynchronous state snapshots** -- every lifecycle event carries an
   ``observedState`` edge to a ``ModelStateSnapshot`` recording which global
   model version was current *at that moment*;
3. **cross-round lineage and event-level blockchain evidence** -- global models
   are linked by ``wasDerivedFrom`` across rounds, and each on-chain lifecycle
   event is linked to its own ``Transaction``, which is ``includedIn`` a
   ``Block``.

Modelling assumptions:

A-PROP-1  Reception is modelled as an on-chain event as well, so that the
          send/receive distinction is verifiable rather than assumed.
A-PROP-2  ``wasDerivedFrom`` between global models is recorded exhaustively;
          the absence of such an edge therefore means "no derivation", which is
          what makes the descendant query closed under the recorded relation.
"""

from __future__ import annotations

import networkx as nx

from ..graph_builder import ProvenanceGraphBuilder, remove_nodes
from ..schemas import (
    GroundTruth,
    LifecyclePhase,
    NodeType,
    Relation,
    Representation,
    Subtype,
)

REPRESENTATION = Representation.PROPOSED

ASSUMPTIONS: list[str] = [
    "Full lifecycle representation: generation, submission, reception, "
    "acceptance and incorporation are distinct activities chained by "
    "wasInformedBy.",
    "Every lifecycle event carries an observedState edge to a "
    "ModelStateSnapshot holding the global model version current at that "
    "moment, so staleness formation can be localised in time.",
    "Cross-round global-model derivation is recorded explicitly and "
    "exhaustively, so descendant queries are closed under the relation.",
    "On-chain lifecycle events are bound to their own transaction and block, "
    "so evidence for submission, acceptance, incorporation and aggregation is "
    "separately verifiable.",
]

#: Ablation catalogue: identifier -> (removed element, what it should affect).
ABLATIONS: dict[str, tuple[str, str]] = {
    "A1": ("submission_state", "model_at_submission and its ModelStateSnapshot"),
    "A2": ("acceptance_event", "UpdateAcceptance activity and its relations"),
    "A3": ("aggregation_state", "model_at_incorporation and the aggregation state"),
    "A4": ("cross_round_derivation", "GM5 wasDerivedFrom GM4, GM6 wasDerivedFrom GM5"),
    "A5": ("event_transaction_binding", "lifecycle event -> transaction -> block"),
    "A6": (
        "merged_lifecycle_events",
        "UpdateSubmission, UpdateAcceptance and UpdateIncorporation merged into "
        "a single Commit activity",
    ),
}


def build(ground_truth: GroundTruth) -> nx.MultiDiGraph:
    """Project one ground-truth history into the proposed provenance graph."""
    builder = ProvenanceGraphBuilder(REPRESENTATION, ground_truth.scenario_id)
    update_id = ground_truth.update_id

    # Agents ---------------------------------------------------------------- #
    client = builder.add_node(
        ground_truth.client_id, NodeType.AGENT, Subtype.HOSPITAL_CLIENT
    )
    coordinator = builder.add_node(
        ground_truth.coordinator_id, NodeType.AGENT, Subtype.COORDINATOR
    )
    for contributor in ground_truth.co_contributors:
        builder.add_node(contributor, NodeType.AGENT, Subtype.HOSPITAL_CLIENT)

    # Global model versions with full cross-round derivation ---------------- #
    for record in ground_truth.global_model_timeline:
        builder.add_node(
            record.model_id,
            NodeType.ENTITY,
            Subtype.GLOBAL_MODEL_VERSION,
            timestamp=record.created_at,
            version=record.version,
            round=record.round,
        )
    for record in ground_truth.global_model_timeline:
        if record.derived_from is not None:
            builder.add_edge(
                record.model_id, Relation.WAS_DERIVED_FROM, record.derived_from
            )

    # Local training -------------------------------------------------------- #
    training = builder.add_node(
        f"LocalTraining_{update_id}",
        NodeType.ACTIVITY,
        Subtype.LOCAL_TRAINING,
        timestamp=ground_truth.training_end_time,
        start_time=ground_truth.training_start_time,
        end_time=ground_truth.training_end_time,
        update_id=update_id,
        lifecycle_status="trained",
    )
    builder.add_edge(training, Relation.USED, ground_truth.base_model)
    builder.add_edge(training, Relation.WAS_ASSOCIATED_WITH, client)
    _attach_state(
        builder,
        training,
        LifecyclePhase.TRAINING_START,
        ground_truth.model_at_training_start,
        ground_truth.training_start_time,
    )
    _attach_state(
        builder,
        training,
        LifecyclePhase.TRAINING_END,
        ground_truth.model_at_training_end,
        ground_truth.training_end_time,
    )

    # The update itself ------------------------------------------------------ #
    update = builder.add_node(
        update_id,
        NodeType.ENTITY,
        Subtype.LOCAL_UPDATE,
        client_id=ground_truth.client_id,
        base_model=ground_truth.base_model,
        weight=ground_truth.update_weight,
    )
    generation = builder.add_node(
        f"UpdateGeneration_{update_id}",
        NodeType.ACTIVITY,
        Subtype.UPDATE_GENERATION,
        timestamp=ground_truth.training_end_time,
        update_id=update_id,
        lifecycle_status="generated",
    )
    builder.add_edge(generation, Relation.WAS_INFORMED_BY, training)
    builder.add_edge(generation, Relation.WAS_ASSOCIATED_WITH, client)
    builder.add_edge(update, Relation.WAS_GENERATED_BY, training)
    builder.add_edge(update, Relation.WAS_GENERATED_BY, generation)
    builder.add_edge(update, Relation.WAS_ATTRIBUTED_TO, client)

    # Lifecycle events -------------------------------------------------------- #
    submission = _lifecycle_event(
        builder,
        node_id=f"UpdateSubmission_{update_id}",
        subtype=Subtype.UPDATE_SUBMISSION,
        timestamp=ground_truth.submission_time,
        update_id=update_id,
        lifecycle_status="submitted",
        agent=client,
        informed_by=generation,
        uses=update,
        phase=LifecyclePhase.SUBMISSION,
        observed_model=ground_truth.model_at_submission,
        transaction_id=ground_truth.submission_transaction,
        block_id=ground_truth.submission_block,
    )
    reception = _lifecycle_event(
        builder,
        node_id=f"UpdateReception_{update_id}",
        subtype=Subtype.UPDATE_RECEPTION,
        timestamp=ground_truth.reception_time,
        update_id=update_id,
        lifecycle_status="received",
        agent=coordinator,
        informed_by=submission,
        uses=update,
        phase=LifecyclePhase.RECEPTION,
        observed_model=ground_truth.model_at_reception,
        transaction_id=ground_truth.reception_transaction,
        block_id=ground_truth.reception_block,
    )
    acceptance = _lifecycle_event(
        builder,
        node_id=f"UpdateAcceptance_{update_id}",
        subtype=Subtype.UPDATE_ACCEPTANCE,
        timestamp=ground_truth.acceptance_time,
        update_id=update_id,
        lifecycle_status=ground_truth.acceptance_result,
        agent=coordinator,
        informed_by=reception,
        uses=update,
        phase=LifecyclePhase.ACCEPTANCE,
        observed_model=ground_truth.model_at_acceptance,
        transaction_id=ground_truth.acceptance_transaction,
        block_id=ground_truth.acceptance_block,
    )
    incorporation = _lifecycle_event(
        builder,
        node_id=f"UpdateIncorporation_{update_id}",
        subtype=Subtype.UPDATE_INCORPORATION,
        timestamp=ground_truth.incorporation_time,
        update_id=update_id,
        lifecycle_status="incorporated",
        agent=coordinator,
        informed_by=acceptance,
        uses=update,
        phase=LifecyclePhase.INCORPORATION,
        observed_model=ground_truth.model_at_incorporation,
        transaction_id=ground_truth.incorporation_transaction,
        block_id=ground_truth.incorporation_block,
    )

    # Aggregation and global model generation --------------------------------- #
    aggregation = builder.add_node(
        f"Aggregation_{ground_truth.aggregation_id}",
        NodeType.ACTIVITY,
        Subtype.AGGREGATION,
        timestamp=ground_truth.aggregation_time,
        aggregation_id=ground_truth.aggregation_id,
        round=ground_truth.aggregation_round,
        update_id=update_id,
        lifecycle_status="aggregated",
    )
    builder.add_edge(aggregation, Relation.USED, update)
    builder.add_edge(aggregation, Relation.USED, ground_truth.model_at_incorporation)
    builder.add_edge(aggregation, Relation.WAS_INFORMED_BY, incorporation)
    builder.add_edge(aggregation, Relation.WAS_ASSOCIATED_WITH, coordinator)
    builder.add_edge(aggregation, Relation.HAD_CONTRIBUTOR, client)
    for contributor in ground_truth.co_contributors:
        builder.add_edge(aggregation, Relation.HAD_CONTRIBUTOR, contributor)
    _attach_state(
        builder,
        aggregation,
        LifecyclePhase.AGGREGATION,
        ground_truth.model_at_incorporation,
        ground_truth.aggregation_time,
    )
    _record_on_chain(
        builder,
        aggregation,
        ground_truth.aggregation_transaction,
        ground_truth.aggregation_block,
        coordinator,
    )

    model_generation = builder.add_node(
        f"GlobalModelGeneration_{ground_truth.output_model}",
        NodeType.ACTIVITY,
        Subtype.GLOBAL_MODEL_GENERATION,
        timestamp=ground_truth.aggregation_time,
        lifecycle_status="published",
    )
    builder.add_edge(model_generation, Relation.WAS_INFORMED_BY, aggregation)
    builder.add_edge(model_generation, Relation.WAS_ASSOCIATED_WITH, coordinator)
    builder.add_edge(ground_truth.output_model, Relation.WAS_GENERATED_BY, aggregation)

    return builder.graph


# --------------------------------------------------------------------------- #
# Builder helpers
# --------------------------------------------------------------------------- #
def _attach_state(
    builder: ProvenanceGraphBuilder,
    activity: str,
    phase: LifecyclePhase,
    observed_model: str,
    timestamp: int,
) -> str:
    """Attach a `ModelStateSnapshot` for `phase` to `activity` and return its id."""
    snapshot = builder.add_node(
        f"State_{phase.value}",
        NodeType.ENTITY,
        Subtype.MODEL_STATE_SNAPSHOT,
        timestamp=timestamp,
        phase=phase.value,
        observed_model=observed_model,
    )
    builder.add_edge(activity, Relation.OBSERVED_STATE, snapshot)
    return snapshot


def _record_on_chain(
    builder: ProvenanceGraphBuilder,
    activity: str,
    transaction_id: str,
    block_id: str,
    agent: str,
) -> None:
    """Bind `activity` to its own transaction and block via a recording activity."""
    builder.add_node(
        transaction_id,
        NodeType.ENTITY,
        Subtype.TRANSACTION,
        transaction_id=transaction_id,
    )
    builder.add_node(block_id, NodeType.ENTITY, Subtype.BLOCK, block_id=block_id)
    recording = builder.add_node(
        f"BlockchainRecording_{transaction_id}",
        NodeType.ACTIVITY,
        Subtype.BLOCKCHAIN_RECORDING,
    )
    builder.add_edge(activity, Relation.RECORDED_IN, transaction_id)
    builder.add_edge(transaction_id, Relation.INCLUDED_IN, block_id)
    builder.add_edge(recording, Relation.WAS_INFORMED_BY, activity)
    builder.add_edge(transaction_id, Relation.WAS_GENERATED_BY, recording)
    builder.add_edge(recording, Relation.WAS_ASSOCIATED_WITH, agent)


def _lifecycle_event(
    builder: ProvenanceGraphBuilder,
    *,
    node_id: str,
    subtype: Subtype,
    timestamp: int,
    update_id: str,
    lifecycle_status: str,
    agent: str,
    informed_by: str,
    uses: str,
    phase: LifecyclePhase,
    observed_model: str,
    transaction_id: str,
    block_id: str,
) -> str:
    """Create one lifecycle event with its state snapshot and on-chain evidence."""
    event = builder.add_node(
        node_id,
        NodeType.ACTIVITY,
        subtype,
        timestamp=timestamp,
        update_id=update_id,
        lifecycle_status=lifecycle_status,
    )
    builder.add_edge(event, Relation.USED, uses)
    builder.add_edge(event, Relation.WAS_INFORMED_BY, informed_by)
    builder.add_edge(event, Relation.WAS_ASSOCIATED_WITH, agent)
    _attach_state(builder, event, phase, observed_model, timestamp)
    _record_on_chain(builder, event, transaction_id, block_id, agent)
    return event


# --------------------------------------------------------------------------- #
# Ablations
# --------------------------------------------------------------------------- #
def apply_ablation(graph: nx.MultiDiGraph, ablation_id: str) -> nx.MultiDiGraph:
    """Return a copy of `graph` with the information of `ablation_id` removed."""
    if ablation_id not in ABLATIONS:
        raise KeyError(f"Unknown ablation: {ablation_id}")
    ablated: nx.MultiDiGraph = graph.copy()
    ablated.graph["ablation_id"] = ablation_id
    handler = {
        "A1": _ablate_submission_state,
        "A2": _ablate_acceptance_event,
        "A3": _ablate_aggregation_state,
        "A4": _ablate_cross_round_derivation,
        "A5": _ablate_event_transaction_binding,
        "A6": _ablate_merge_lifecycle_events,
    }[ablation_id]
    handler(ablated)
    return ablated


def _snapshot_id(phase: LifecyclePhase) -> str:
    """Return the node identifier of the snapshot for `phase`."""
    return f"State_{phase.value}"


def _ablate_submission_state(graph: nx.MultiDiGraph) -> None:
    """A1: drop the submission-time model state snapshot."""
    remove_nodes(graph, [_snapshot_id(LifecyclePhase.SUBMISSION)])


def _ablate_acceptance_event(graph: nx.MultiDiGraph) -> None:
    """A2: drop the UpdateAcceptance activity, re-linking the lifecycle chain."""
    acceptance = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("subtype") == Subtype.UPDATE_ACCEPTANCE.value
    ]
    reception = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("subtype") == Subtype.UPDATE_RECEPTION.value
    ]
    incorporation = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("subtype") == Subtype.UPDATE_INCORPORATION.value
    ]
    remove_nodes(graph, acceptance)
    remove_nodes(graph, [_snapshot_id(LifecyclePhase.ACCEPTANCE)])
    # The acceptance transaction is no longer bound to any lifecycle event.
    remove_nodes(graph, ["TX_ACC_U1", "BlockchainRecording_TX_ACC_U1"])
    if reception and incorporation:
        graph.add_edge(
            incorporation[0],
            reception[0],
            key=Relation.WAS_INFORMED_BY.value,
            relation=Relation.WAS_INFORMED_BY.value,
            representation=graph.graph.get("representation"),
            scenario_id=graph.graph.get("scenario_id"),
        )


def _ablate_aggregation_state(graph: nx.MultiDiGraph) -> None:
    """A3: drop the incorporation- and aggregation-time model states.

    The ``Aggregation used <current global model>`` edge is removed as well,
    because that edge is the second way in which the aggregation-time state is
    recorded; keeping it would leave the ablation ineffective.
    """
    remove_nodes(
        graph,
        [
            _snapshot_id(LifecyclePhase.INCORPORATION),
            _snapshot_id(LifecyclePhase.AGGREGATION),
        ],
    )
    doomed = [
        (source, target, key)
        for source, target, key, data in graph.edges(keys=True, data=True)
        if data.get("relation") == Relation.USED.value
        and graph.nodes[source].get("subtype") == Subtype.AGGREGATION.value
        and graph.nodes[target].get("subtype") == Subtype.GLOBAL_MODEL_VERSION.value
    ]
    graph.remove_edges_from(doomed)


def _ablate_cross_round_derivation(graph: nx.MultiDiGraph) -> None:
    """A4: drop the derivation edges that leave the aggregation output model."""
    output_rounds = [
        graph.nodes[source].get("round", 0) or 0
        for source, _, data in graph.edges(data=True)
        if data.get("relation") == Relation.WAS_GENERATED_BY.value
        and graph.nodes[source].get("subtype") == Subtype.GLOBAL_MODEL_VERSION.value
    ]
    if not output_rounds:
        return
    last_output_round = max(output_rounds)

    # Remove only the *forward* lineage of the aggregation output model, i.e.
    # GM5 wasDerivedFrom GM4 and, transitively, GM6 wasDerivedFrom GM5.
    doomed = [
        (source, target, key)
        for source, target, key, data in graph.edges(keys=True, data=True)
        if data.get("relation") == Relation.WAS_DERIVED_FROM.value
        and graph.nodes[target].get("subtype") == Subtype.GLOBAL_MODEL_VERSION.value
        and (graph.nodes[source].get("round", 0) or 0) > last_output_round
    ]
    graph.remove_edges_from(doomed)


def _ablate_event_transaction_binding(graph: nx.MultiDiGraph) -> None:
    """A5: drop every lifecycle-event -> transaction -> block relation."""
    doomed = [
        (source, target, key)
        for source, target, key, data in graph.edges(keys=True, data=True)
        if data.get("relation")
        in {Relation.RECORDED_IN.value, Relation.INCLUDED_IN.value}
    ]
    graph.remove_edges_from(doomed)


def _ablate_merge_lifecycle_events(graph: nx.MultiDiGraph) -> None:
    """A6: merge submission, acceptance and incorporation into one Commit event.

    The merged event follows the ORBITCHAIN-style convention: a single on-chain
    commit, tagged with the round in which the coordinator registered the
    update, carrying a single observed model state and a single transaction.
    """
    merged_subtypes = {
        Subtype.UPDATE_SUBMISSION.value,
        Subtype.UPDATE_ACCEPTANCE.value,
        Subtype.UPDATE_INCORPORATION.value,
    }
    merged = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("subtype") in merged_subtypes
    ]
    if not merged:
        return

    acceptance = next(
        (
            node
            for node in merged
            if graph.nodes[node].get("subtype") == Subtype.UPDATE_ACCEPTANCE.value
        ),
        merged[0],
    )
    update_id = graph.nodes[acceptance].get("update_id", "U1")
    commit_time = graph.nodes[acceptance].get("timestamp")
    observed_model = _observed_model_of(graph, acceptance)
    representation = graph.graph.get("representation")
    scenario_id = graph.graph.get("scenario_id")

    reception = next(
        (
            node
            for node, data in graph.nodes(data=True)
            if data.get("subtype") == Subtype.UPDATE_RECEPTION.value
        ),
        None,
    )
    aggregation = next(
        (
            node
            for node, data in graph.nodes(data=True)
            if data.get("subtype") == Subtype.AGGREGATION.value
        ),
        None,
    )
    commit_round = _round_of_model(graph, observed_model)

    # Remove the three separate events, their snapshots and their evidence.
    remove_nodes(graph, merged)
    remove_nodes(
        graph,
        [
            _snapshot_id(LifecyclePhase.SUBMISSION),
            _snapshot_id(LifecyclePhase.ACCEPTANCE),
            _snapshot_id(LifecyclePhase.INCORPORATION),
            "TX_SUB_U1",
            "TX_ACC_U1",
            "TX_INC_U1",
            "BlockchainRecording_TX_SUB_U1",
            "BlockchainRecording_TX_ACC_U1",
            "BlockchainRecording_TX_INC_U1",
        ],
    )

    commit = f"Commit_{update_id}"
    graph.add_node(
        commit,
        id=commit,
        node_type=NodeType.ACTIVITY.value,
        subtype=Subtype.COMMIT.value,
        timestamp=commit_time,
        representation=representation,
        scenario_id=scenario_id,
        update_id=update_id,
        round=commit_round + 1 if commit_round is not None else None,
        lifecycle_status="committed",
    )
    snapshot = f"State_{LifecyclePhase.COMMIT.value}"
    graph.add_node(
        snapshot,
        id=snapshot,
        node_type=NodeType.ENTITY.value,
        subtype=Subtype.MODEL_STATE_SNAPSHOT.value,
        timestamp=commit_time,
        representation=representation,
        scenario_id=scenario_id,
        phase=LifecyclePhase.COMMIT.value,
        observed_model=observed_model,
    )

    def link(source: str, relation: Relation, target: str) -> None:
        """Add one relation edge carrying the graph-level tags."""
        graph.add_edge(
            source,
            target,
            key=relation.value,
            relation=relation.value,
            representation=representation,
            scenario_id=scenario_id,
        )

    link(commit, Relation.USED, update_id)
    link(commit, Relation.OBSERVED_STATE, snapshot)
    if reception is not None:
        link(commit, Relation.WAS_INFORMED_BY, reception)
    if aggregation is not None:
        link(aggregation, Relation.WAS_INFORMED_BY, commit)
    if "TX_RCV_U1" in graph:
        link(commit, Relation.RECORDED_IN, "TX_RCV_U1")


def _observed_model_of(graph: nx.MultiDiGraph, activity: str) -> str | None:
    """Return the model recorded by the state snapshot attached to `activity`."""
    for _, target, data in graph.out_edges(activity, data=True):
        if data.get("relation") == Relation.OBSERVED_STATE.value:
            return graph.nodes[target].get("observed_model")
    return None


def _round_of_model(graph: nx.MultiDiGraph, model_id: str | None) -> int | None:
    """Return the round index of a global model node."""
    if model_id is None or model_id not in graph:
        return None
    return graph.nodes[model_id].get("round")
