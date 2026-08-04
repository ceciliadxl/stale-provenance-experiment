"""Build the proposed provenance graph only from captured runtime events."""

from __future__ import annotations

from typing import Any

import networkx as nx

from src.graph_builder import ProvenanceGraphBuilder
from src.schemas import LifecyclePhase, NodeType, Relation, Representation, Subtype


PHASE_EVENT: dict[str, tuple[Subtype, LifecyclePhase]] = {
    "update_submitted": (Subtype.UPDATE_SUBMISSION, LifecyclePhase.SUBMISSION),
    "update_received": (Subtype.UPDATE_RECEPTION, LifecyclePhase.RECEPTION),
    "update_accepted": (Subtype.UPDATE_ACCEPTANCE, LifecyclePhase.ACCEPTANCE),
    "update_incorporated": (Subtype.UPDATE_INCORPORATION, LifecyclePhase.INCORPORATION),
}


def build_runtime_graph(events: list[dict[str, Any]]) -> nx.MultiDiGraph:
    if not events:
        raise ValueError("Cannot build a runtime graph without events")
    scenario_id = events[0]["scenario_id"]
    builder = ProvenanceGraphBuilder(Representation.PROPOSED, scenario_id)
    client = builder.add_node("HospitalA", NodeType.AGENT, Subtype.HOSPITAL_CLIENT)
    coordinator = builder.add_node("Coordinator", NodeType.AGENT, Subtype.COORDINATOR)
    for peer in ("HospitalB", "HospitalC"):
        builder.add_node(peer, NodeType.AGENT, Subtype.HOSPITAL_CLIENT)

    by_type: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        by_type.setdefault(event["event_type"], []).append(event)

    for event in by_type.get("global_model_generated", []):
        model_id = event["model_id"]
        builder.add_node(
            model_id,
            NodeType.ENTITY,
            Subtype.GLOBAL_MODEL_VERSION,
            timestamp=event["sequence"],
            version=event["version"],
            round=event["version"],
        )
    for event in by_type.get("global_model_generated", []):
        if event.get("derived_from"):
            builder.add_edge(event["model_id"], Relation.WAS_DERIVED_FROM, event["derived_from"])

    start = _one(by_type, "training_started")
    end = _one(by_type, "training_completed")
    training = builder.add_node(
        "LocalTraining_U1",
        NodeType.ACTIVITY,
        Subtype.LOCAL_TRAINING,
        timestamp=end["sequence"],
        start_time=start["sequence"],
        end_time=end["sequence"],
        update_id="U1",
    )
    builder.add_edge(training, Relation.USED, start["base_model"])
    builder.add_edge(training, Relation.WAS_ASSOCIATED_WITH, client)
    _attach_state(builder, training, LifecyclePhase.TRAINING_START, start)
    _attach_state(builder, training, LifecyclePhase.TRAINING_END, end)

    update = builder.add_node(
        "U1", NodeType.ENTITY, Subtype.LOCAL_UPDATE,
        timestamp=end["sequence"], client_id="HospitalA", base_model=start["base_model"]
    )
    builder.add_edge(update, Relation.WAS_GENERATED_BY, training)
    builder.add_edge(update, Relation.WAS_ATTRIBUTED_TO, client)

    previous = training
    for event_type in ("update_submitted", "update_received", "update_accepted", "update_incorporated"):
        event = _one(by_type, event_type)
        subtype, phase = PHASE_EVENT[event_type]
        node_id = {
            "update_submitted": "UpdateSubmission_U1",
            "update_received": "UpdateReception_U1",
            "update_accepted": "UpdateAcceptance_U1",
            "update_incorporated": "UpdateIncorporation_U1",
        }[event_type]
        activity = builder.add_node(
            node_id, NodeType.ACTIVITY, subtype,
            timestamp=event["sequence"], update_id="U1",
            lifecycle_status=event_type.removeprefix("update_"),
        )
        builder.add_edge(activity, Relation.USED, update)
        builder.add_edge(activity, Relation.WAS_INFORMED_BY, previous)
        builder.add_edge(
            activity,
            Relation.WAS_ASSOCIATED_WITH,
            client if event_type == "update_submitted" else coordinator,
        )
        _attach_state(builder, activity, phase, event)
        _attach_ledger(builder, activity, event)
        previous = activity

    aggregation_event = next(
        event for event in by_type["aggregation_completed"] if event["aggregation_id"] == "A4"
    )
    aggregation = builder.add_node(
        "Aggregation_A4", NodeType.ACTIVITY, Subtype.AGGREGATION,
        timestamp=aggregation_event["sequence"], aggregation_id="A4", round=4,
        update_id="U1", lifecycle_status="aggregated",
    )
    builder.add_edge(aggregation, Relation.USED, update)
    builder.add_edge(aggregation, Relation.USED, aggregation_event["input_model"])
    builder.add_edge(aggregation, Relation.WAS_INFORMED_BY, previous)
    builder.add_edge(aggregation, Relation.WAS_ASSOCIATED_WITH, coordinator)
    builder.add_edge(aggregation, Relation.HAD_CONTRIBUTOR, client)
    _attach_state(builder, aggregation, LifecyclePhase.AGGREGATION, aggregation_event)
    _attach_ledger(builder, aggregation, aggregation_event)
    builder.add_edge("GM4", Relation.WAS_GENERATED_BY, aggregation)
    return builder.graph


def _one(by_type: dict[str, list[dict[str, Any]]], event_type: str) -> dict[str, Any]:
    matches = [event for event in by_type.get(event_type, []) if event.get("update_id") in (None, "U1")]
    if len(matches) != 1:
        raise ValueError(f"Expected one {event_type} event for U1, got {len(matches)}")
    return matches[0]


def _attach_state(
    builder: ProvenanceGraphBuilder,
    activity: str,
    phase: LifecyclePhase,
    event: dict[str, Any],
) -> None:
    snapshot = builder.add_node(
        f"State_{phase.value}", NodeType.ENTITY, Subtype.MODEL_STATE_SNAPSHOT,
        timestamp=event["sequence"], phase=phase.value,
        observed_model=event["current_model"],
    )
    builder.add_edge(activity, Relation.OBSERVED_STATE, snapshot)


def _attach_ledger(
    builder: ProvenanceGraphBuilder, activity: str, event: dict[str, Any]
) -> None:
    transaction = builder.add_node(
        event["transaction_id"], NodeType.ENTITY, Subtype.TRANSACTION,
        timestamp=event["sequence"], transaction_id=event["transaction_id"],
    )
    block = builder.add_node(
        event["block_id"], NodeType.ENTITY, Subtype.BLOCK,
        timestamp=event["sequence"], block_id=event["block_id"],
        block_hash=event["block_hash"],
    )
    builder.add_edge(activity, Relation.RECORDED_IN, transaction)
    builder.add_edge(transaction, Relation.INCLUDED_IN, block)
