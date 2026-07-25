"""Representation-agnostic tracing query engine.

The engine is written **once** and applied to every representation.  It never
looks at the ground truth to decide *how* to answer -- it only inspects the
nodes, edges and attributes that are actually present in the projected graph.
The ground truth is used exclusively to score the answer afterwards.

Each query follows the same cascade:

1. is the answer *directly* supported by a node / relation / attribute?
   -> ``DIRECT``
2. can it be derived after stating an explicit extra assumption?
   -> ``INFERRED`` (with ``inference_assumption``)
3. are several ground-truth answers compatible with what is recorded?
   -> ``AMBIGUOUS`` (with ``possible_answers`` and ``ambiguity_reason``)
4. otherwise -> ``UNAVAILABLE`` (with ``missing_information``)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import networkx as nx

from .graph_builder import (
    node_attr,
    nodes_by_subtype,
    predecessors_of_subtype,
    successors,
    successors_of_subtype,
)
from .schemas import (
    CHECKPOINT_POSITIONS,
    GAP_STAGES,
    QUERY_IDS,
    STAGE_TO_CAUSE,
    GroundTruth,
    QueryResult,
    QueryStatus,
    Relation,
    StaleStage,
    Subtype,
)

#: Activity subtypes that represent an aggregation step.
AGGREGATION_SUBTYPES = (Subtype.AGGREGATION, Subtype.GLOBAL_AGG, Subtype.PARTIAL_AGG)


# --------------------------------------------------------------------------- #
# Low level graph accessors
# --------------------------------------------------------------------------- #
def _update_node(graph: nx.MultiDiGraph, update_id: str) -> str | None:
    """Return the node representing `update_id`, if the graph contains it."""
    if update_id in graph and graph.nodes[update_id].get("subtype") == (
        Subtype.LOCAL_UPDATE.value
    ):
        return update_id
    updates = nodes_by_subtype(graph, Subtype.LOCAL_UPDATE)
    return updates[0] if updates else None


def _activities_of_subtype(graph: nx.MultiDiGraph, subtype: Subtype) -> list[str]:
    """Return all activity nodes of `subtype`."""
    return nodes_by_subtype(graph, subtype)


def _activity_for_update(
    graph: nx.MultiDiGraph, subtype: Subtype, update: str | None
) -> str | None:
    """Return the activity of `subtype` that concerns `update`, if any."""
    candidates = _activities_of_subtype(graph, subtype)
    if not candidates:
        return None
    if update is None:
        return candidates[0]
    linked = _linked_activities(graph, update)
    for activity in candidates:
        if activity in linked:
            return activity
        if update in successors(graph, activity, Relation.USED):
            return activity
        if node_attr(graph, activity, "update_id") == update:
            return activity
    return None


def _linked_activities(graph: nx.MultiDiGraph, update: str) -> set[str]:
    """Return activities connected to `update` through use/generation/derivation.

    Starting from the activities that directly ``used`` or generated the update,
    the set is closed under ``wasInformedBy`` in both directions, which is how
    the ORBITCHAIN-style ``Commit -> PartialAgg -> GlobalAgg`` chain and the
    proposed lifecycle chain are traversed.
    """
    frontier = set(successors(graph, update, Relation.WAS_GENERATED_BY))
    frontier |= {
        source
        for source, _, data in graph.in_edges(update, data=True)
        if data.get("relation") == Relation.USED.value
    }
    linked = set(frontier)
    while frontier:
        current = frontier.pop()
        neighbours = set(successors(graph, current, Relation.WAS_INFORMED_BY))
        neighbours |= {
            source
            for source, _, data in graph.in_edges(current, data=True)
            if data.get("relation") == Relation.WAS_INFORMED_BY.value
        }
        for neighbour in neighbours - linked:
            linked.add(neighbour)
            frontier.add(neighbour)
    return linked


def _global_model_rounds(graph: nx.MultiDiGraph) -> dict[str, int]:
    """Return ``{global model id: round}`` for every global model in the graph."""
    rounds: dict[str, int] = {}
    for model in nodes_by_subtype(graph, Subtype.GLOBAL_MODEL_VERSION):
        round_index = node_attr(graph, model, "round")
        if isinstance(round_index, int):
            rounds[model] = round_index
    return rounds


def _latest_model_before_round(
    graph: nx.MultiDiGraph, round_index: int
) -> str | None:
    """Return the global model of the highest round strictly below `round_index`."""
    rounds = _global_model_rounds(graph)
    candidates = [
        (value, model) for model, value in rounds.items() if value < round_index
    ]
    return max(candidates)[1] if candidates else None


def _commit_activity(graph: nx.MultiDiGraph, update: str | None) -> str | None:
    """Return the merged on-chain ``Commit`` activity, if the graph has one."""
    return _activity_for_update(graph, Subtype.COMMIT, update)


def _snapshot_for_phase(graph: nx.MultiDiGraph, phase: str) -> str | None:
    """Return a `ModelStateSnapshot` for `phase` that is attached to an activity."""
    for snapshot in nodes_by_subtype(graph, Subtype.MODEL_STATE_SNAPSHOT):
        if node_attr(graph, snapshot, "phase") != phase:
            continue
        observers = [
            source
            for source, _, data in graph.in_edges(snapshot, data=True)
            if data.get("relation") == Relation.OBSERVED_STATE.value
        ]
        if observers:
            return snapshot
    return None


def _state_at(graph: nx.MultiDiGraph, phase: str) -> str | None:
    """Return the global model observed at `phase`, if a snapshot records it."""
    snapshot = _snapshot_for_phase(graph, phase)
    if snapshot is None:
        return None
    return node_attr(graph, snapshot, "observed_model")


def _base_model(graph: nx.MultiDiGraph, update: str | None) -> str | None:
    """Return the global model that local training consumed to produce `update`."""
    if update is None:
        return None
    for activity in successors(graph, update, Relation.WAS_GENERATED_BY):
        models = successors_of_subtype(
            graph, activity, Relation.USED, Subtype.GLOBAL_MODEL_VERSION
        )
        if models:
            return models[0]
    return None


def _incorporating_aggregation(
    graph: nx.MultiDiGraph, update: str | None
) -> tuple[str | None, list[str]]:
    """Return the aggregation id incorporating `update` and its activity nodes."""
    if update is None:
        return None, []
    aggregation_subtypes = {subtype.value for subtype in AGGREGATION_SUBTYPES}
    activities = [
        activity
        for activity in sorted(_linked_activities(graph, update))
        if graph.nodes[activity].get("subtype") in aggregation_subtypes
    ]
    identifiers = {
        node_attr(graph, activity, "aggregation_id")
        for activity in activities
        if node_attr(graph, activity, "aggregation_id")
    }
    if len(identifiers) == 1:
        return identifiers.pop(), activities
    if len(identifiers) > 1:
        return None, activities
    return None, activities


# --------------------------------------------------------------------------- #
# Lifecycle checkpoints (used by Q5)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Checkpoint:
    """One observation of the current global model at a lifecycle position."""

    name: str
    lower: int
    upper: int
    model: str
    source: str


def collect_checkpoints(
    graph: nx.MultiDiGraph, update: str | None
) -> list[Checkpoint]:
    """Collect every observation of "which global model was current" in `graph`.

    Three kinds of evidence are recognised, all of them read from the graph:
    the base model consumed by local training, the ``ModelStateSnapshot``
    entities attached to lifecycle activities, and the global model that an
    aggregation activity declares it ``used``.
    """
    checkpoints: dict[str, Checkpoint] = {}

    base_model = _base_model(graph, update)
    if base_model is not None:
        lower, upper = CHECKPOINT_POSITIONS["training_start"]
        checkpoints["training_start"] = Checkpoint(
            "training_start", lower, upper, base_model, "LocalTraining used <model>"
        )

    for snapshot in nodes_by_subtype(graph, Subtype.MODEL_STATE_SNAPSHOT):
        phase = node_attr(graph, snapshot, "phase")
        model = node_attr(graph, snapshot, "observed_model")
        if phase not in CHECKPOINT_POSITIONS or model is None:
            continue
        observers = [
            source
            for source, _, data in graph.in_edges(snapshot, data=True)
            if data.get("relation") == Relation.OBSERVED_STATE.value
        ]
        if not observers:
            continue
        lower, upper = CHECKPOINT_POSITIONS[phase]
        checkpoints[phase] = Checkpoint(
            phase, lower, upper, model, f"observedState of {sorted(observers)[0]}"
        )

    for subtype in (Subtype.AGGREGATION, Subtype.GLOBAL_AGG):
        for activity in _activities_of_subtype(graph, subtype):
            models = successors_of_subtype(
                graph, activity, Relation.USED, Subtype.GLOBAL_MODEL_VERSION
            )
            if models and "aggregation" not in checkpoints:
                lower, upper = CHECKPOINT_POSITIONS["aggregation"]
                checkpoints["aggregation"] = Checkpoint(
                    "aggregation", lower, upper, models[0], f"{activity} used <model>"
                )

    return sorted(checkpoints.values(), key=lambda item: (item.lower, item.upper))


def _stages_between(lower: int, upper: int) -> list[str]:
    """Return the lifecycle stages covered by the interval ``[lower, upper]``."""
    stages: list[str] = []
    for index in range(lower, min(upper, len(GAP_STAGES))):
        stage = GAP_STAGES[index].value
        if stage not in stages:
            stages.append(stage)
    return stages


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #
def query_q1(graph: nx.MultiDiGraph, ground_truth: GroundTruth) -> QueryResult:
    """Q1: which global model version was used to generate the update?"""
    result = _new_result(graph, ground_truth, "Q1")
    update = _update_node(graph, ground_truth.update_id)

    base_model = _base_model(graph, update)
    if base_model is not None:
        result.status = QueryStatus.DIRECT
        result.answer = base_model
        result.reason = (
            "The activity that generated the update has an explicit "
            "'used' relation to a GlobalModelVersion."
        )
        return _score(result, ground_truth)

    commit = _commit_activity(graph, update)
    commit_round = node_attr(graph, commit, "round") if commit else None
    if commit_round is None and update is not None:
        commit_round = node_attr(graph, update, "round")
    if isinstance(commit_round, int):
        inferred = _latest_model_before_round(graph, commit_round)
        if inferred is not None:
            result.status = QueryStatus.INFERRED
            result.answer = inferred
            result.inference_assumption = (
                "Exactly one global model exists per round and a client always "
                "trains on the model of the round preceding the round its "
                "commit is recorded in; the base model is therefore inferred "
                f"from the recorded round {commit_round}."
            )
            result.reason = (
                "No relation links the update to the global model it was "
                "trained on; the answer is derived from the round index."
            )
            return _score(result, ground_truth)

    result.status = QueryStatus.UNAVAILABLE
    result.missing_information = [
        "LocalTraining activity with a 'used' relation to a GlobalModelVersion",
        "base_model attribute on the LocalUpdate",
    ]
    result.reason = "The representation records no link between the update and its base model."
    return _score(result, ground_truth)


def query_q2(graph: nx.MultiDiGraph, ground_truth: GroundTruth) -> QueryResult:
    """Q2: which global model was current when the update was submitted?"""
    return _state_query(
        graph,
        ground_truth,
        query_id="Q2",
        phase="submission",
        activity_subtype=Subtype.UPDATE_SUBMISSION,
        commit_assumption=(
            "The single on-chain Commit event is interpreted as the submission "
            "of the update, i.e. sending and on-chain registration are assumed "
            "to be simultaneous."
        ),
    )


def query_q3(graph: nx.MultiDiGraph, ground_truth: GroundTruth) -> QueryResult:
    """Q3: which global model was current when the update was accepted?"""
    return _state_query(
        graph,
        ground_truth,
        query_id="Q3",
        phase="acceptance",
        activity_subtype=Subtype.UPDATE_ACCEPTANCE,
        commit_assumption=(
            "The single on-chain Commit event is interpreted as the acceptance "
            "of the update, i.e. a committed update is assumed to be accepted "
            "at commit time."
        ),
    )


def _state_query(
    graph: nx.MultiDiGraph,
    ground_truth: GroundTruth,
    *,
    query_id: str,
    phase: str,
    activity_subtype: Subtype,
    commit_assumption: str,
) -> QueryResult:
    """Answer a "which model was current at <phase>" query."""
    result = _new_result(graph, ground_truth, query_id)
    update = _update_node(graph, ground_truth.update_id)

    observed = _state_at(graph, phase)
    if observed is not None:
        result.status = QueryStatus.DIRECT
        result.answer = observed
        result.reason = (
            f"The {activity_subtype.value} activity has an 'observedState' "
            f"relation to a ModelStateSnapshot for phase '{phase}'."
        )
        return _score(result, ground_truth)

    commit = _commit_activity(graph, update)
    if commit is not None:
        commit_state = _state_at(graph, "commit")
        commit_round = node_attr(graph, commit, "round")
        inferred = commit_state
        if inferred is None and isinstance(commit_round, int):
            inferred = _latest_model_before_round(graph, commit_round)
        if inferred is not None:
            result.status = QueryStatus.INFERRED
            result.answer = inferred
            result.inference_assumption = commit_assumption
            result.reason = (
                f"No ModelStateSnapshot exists for phase '{phase}'; the answer "
                f"is derived from the merged Commit event ({commit})."
            )
            return _score(result, ground_truth)

    result.status = QueryStatus.UNAVAILABLE
    result.missing_information = [
        f"{activity_subtype.value} activity",
        f"ModelStateSnapshot for phase '{phase}'",
    ]
    result.reason = (
        f"The representation records neither a distinct {activity_subtype.value} "
        f"event nor the global model state observed at '{phase}'."
    )
    return _score(result, ground_truth)


def query_q4(graph: nx.MultiDiGraph, ground_truth: GroundTruth) -> QueryResult:
    """Q4: which aggregation incorporated the update?"""
    result = _new_result(graph, ground_truth, "Q4")
    update = _update_node(graph, ground_truth.update_id)
    aggregation_id, activities = _incorporating_aggregation(graph, update)

    if aggregation_id is not None:
        result.status = QueryStatus.DIRECT
        result.answer = aggregation_id
        result.reason = (
            "The update is connected to aggregation activities "
            f"{sorted(activities)} that all carry the same aggregation id."
        )
        return _score(result, ground_truth)

    if activities:
        result.status = QueryStatus.AMBIGUOUS
        result.possible_answers = sorted(
            {
                node_attr(graph, activity, "aggregation_id", activity)
                for activity in activities
            }
        )
        result.ambiguity_reason = (
            "Several aggregation activities are connected to the update and "
            "they do not agree on a single aggregation identifier."
        )
        result.reason = result.ambiguity_reason
        return _score(result, ground_truth)

    result.status = QueryStatus.UNAVAILABLE
    result.missing_information = [
        "Aggregation activity connected to the update",
        "aggregation_id attribute",
    ]
    result.reason = "No aggregation activity is connected to the update."
    return _score(result, ground_truth)


def query_q5(graph: nx.MultiDiGraph, ground_truth: GroundTruth) -> QueryResult:
    """Q5: at which lifecycle stage did the update become stale, and why?"""
    result = _new_result(graph, ground_truth, "Q5")
    update = _update_node(graph, ground_truth.update_id)
    checkpoints = collect_checkpoints(graph, update)

    if not checkpoints:
        result.status = QueryStatus.UNAVAILABLE
        result.missing_information = [
            "base model of the update",
            "ModelStateSnapshot at training end",
            "ModelStateSnapshot at submission",
            "ModelStateSnapshot at reception",
            "ModelStateSnapshot at acceptance",
            "ModelStateSnapshot at incorporation / aggregation",
        ]
        result.reason = (
            "The representation records no observation of the current global "
            "model at any point of the update lifecycle, so staleness can "
            "neither be detected nor localised."
        )
        return _score(result, ground_truth)

    observed = ", ".join(f"{point.name}={point.model}" for point in checkpoints)

    for previous, current in zip(checkpoints, checkpoints[1:]):
        if previous.model == current.model:
            continue
        candidates = _stages_between(previous.lower, current.upper)
        if len(candidates) == 1:
            stage = candidates[0]
            result.status = QueryStatus.DIRECT
            result.answer = {
                "stale_stage": stage,
                "stale_cause": STAGE_TO_CAUSE[stage],
            }
            result.reason = (
                f"The observed global model changes from {previous.model} at "
                f"'{previous.name}' to {current.model} at '{current.name}', and "
                "these two checkpoints are adjacent in the lifecycle, so the "
                "stage is uniquely determined. Observed checkpoints: "
                f"{observed}."
            )
            return _score(result, ground_truth)
        result.status = QueryStatus.AMBIGUOUS
        result.possible_answers = [
            {"stale_stage": stage, "stale_cause": STAGE_TO_CAUSE[stage]}
            for stage in candidates
        ]
        result.ambiguity_reason = (
            f"The observed global model changes from {previous.model} at "
            f"'{previous.name}' to {current.model} at '{current.name}', but the "
            "lifecycle checkpoints in between are not recorded, so the change "
            f"may have happened in any of {candidates}."
        )
        result.reason = f"{result.ambiguity_reason} Observed checkpoints: {observed}."
        result.missing_information = [
            f"ModelStateSnapshot between '{previous.name}' and '{current.name}'"
        ]
        return _score(result, ground_truth)

    last = checkpoints[-1]
    if last.upper >= len(GAP_STAGES):
        result.status = QueryStatus.DIRECT
        result.answer = {
            "stale_stage": StaleStage.NOT_STALE.value,
            "stale_cause": STAGE_TO_CAUSE[StaleStage.NOT_STALE.value],
        }
        result.reason = (
            "The current global model is identical at every recorded "
            f"checkpoint up to incorporation ({observed}), so the update never "
            "became stale."
        )
        return _score(result, ground_truth)

    candidates = _stages_between(last.lower, len(GAP_STAGES))
    result.status = QueryStatus.AMBIGUOUS
    result.possible_answers = [
        {"stale_stage": stage, "stale_cause": STAGE_TO_CAUSE[stage]}
        for stage in [*candidates, StaleStage.NOT_STALE.value]
    ]
    result.ambiguity_reason = (
        "No model change is observed among the recorded checkpoints, but the "
        f"lifecycle is only observed up to '{last.name}'; the update may still "
        "have become stale afterwards."
    )
    result.reason = f"{result.ambiguity_reason} Observed checkpoints: {observed}."
    result.missing_information = [
        "ModelStateSnapshot at incorporation / aggregation time"
    ]
    return _score(result, ground_truth)


def query_q6(graph: nx.MultiDiGraph, ground_truth: GroundTruth) -> QueryResult:
    """Q6: which global models are downstream of the update?"""
    result = _new_result(graph, ground_truth, "Q6")
    update = _update_node(graph, ground_truth.update_id)
    _, activities = _incorporating_aggregation(graph, update)

    immediate: list[str] = []
    for activity in activities:
        immediate.extend(
            predecessors_of_subtype(
                graph, activity, Relation.WAS_GENERATED_BY, Subtype.GLOBAL_MODEL_VERSION
            )
        )
    immediate = sorted(set(immediate))

    if not immediate:
        result.status = QueryStatus.UNAVAILABLE
        result.missing_information = [
            "GlobalModelVersion generated by the aggregation that used the update"
        ]
        result.reason = (
            "No global model version is linked to an aggregation of this update."
        )
        return _score(result, ground_truth)

    has_derivation = any(
        data.get("relation") == Relation.WAS_DERIVED_FROM.value
        and graph.nodes[source].get("subtype") == Subtype.GLOBAL_MODEL_VERSION.value
        for source, _, data in graph.edges(data=True)
    )

    if has_derivation:
        later = _forward_derivation_closure(graph, immediate)
        result.status = QueryStatus.DIRECT
        result.answer = {
            "immediate": immediate,
            "later": later,
            "all": [*immediate, *later],
        }
        result.reason = (
            "The immediate output model is obtained from 'wasGeneratedBy' and "
            "the later descendants from the transitive closure of the recorded "
            "'wasDerivedFrom' relation between global model versions."
        )
        return _score(result, ground_truth)

    rounds = _global_model_rounds(graph)
    immediate_round = max((rounds.get(model, -1) for model in immediate), default=-1)
    later = [
        model
        for model, round_index in sorted(rounds.items(), key=lambda item: item[1])
        if round_index > immediate_round
    ]
    if later:
        result.status = QueryStatus.INFERRED
        result.answer = {
            "immediate": immediate,
            "later": later,
            "all": [*immediate, *later],
        }
        result.inference_assumption = (
            "The representation records no cross-round derivation relation "
            "between global models; assuming the global model of round r+1 is "
            "always derived from the global model of round r, every later "
            "round is a descendant."
        )
        result.reason = (
            "Only the immediate output model is directly supported; later "
            "descendants are derived from the round ordering."
        )
        return _score(result, ground_truth)

    result.status = QueryStatus.DIRECT
    result.answer = {"immediate": immediate, "later": [], "all": list(immediate)}
    result.reason = (
        "The immediate output model is recorded and no further derivation is "
        "recorded from it."
    )
    return _score(result, ground_truth)


def _forward_derivation_closure(
    graph: nx.MultiDiGraph, seeds: list[str]
) -> list[str]:
    """Return all global models transitively derived *from* `seeds`."""
    found: list[str] = []
    frontier = list(seeds)
    seen = set(seeds)
    while frontier:
        current = frontier.pop(0)
        children = sorted(
            source
            for source, _, data in graph.in_edges(current, data=True)
            if data.get("relation") == Relation.WAS_DERIVED_FROM.value
            and graph.nodes[source].get("subtype")
            == Subtype.GLOBAL_MODEL_VERSION.value
        )
        for child in children:
            if child in seen:
                continue
            seen.add(child)
            found.append(child)
            frontier.append(child)
    return sorted(found, key=lambda model: node_attr(graph, model, "round", 0) or 0)


def query_q7(graph: nx.MultiDiGraph, ground_truth: GroundTruth) -> QueryResult:
    """Q7: which transaction and block evidence exists for the lifecycle events?"""
    result = _new_result(graph, ground_truth, "Q7")
    update = _update_node(graph, ground_truth.update_id)

    plan: list[tuple[str, Subtype, tuple[Subtype, ...]]] = [
        ("submission", Subtype.UPDATE_SUBMISSION, (Subtype.COMMIT,)),
        ("acceptance", Subtype.UPDATE_ACCEPTANCE, (Subtype.COMMIT,)),
        (
            "incorporation",
            Subtype.UPDATE_INCORPORATION,
            (Subtype.PARTIAL_AGG, Subtype.COMMIT),
        ),
        ("aggregation", Subtype.AGGREGATION, (Subtype.GLOBAL_AGG,)),
    ]

    evidence: dict[str, Any] = {}
    conflated: list[str] = []
    missing: list[str] = []

    for label, subtype, fallbacks in plan:
        activity = _activity_for_update(graph, subtype, update)
        if activity is not None:
            record = _on_chain_record(graph, activity)
            if record is not None:
                evidence[label] = record
                continue
            missing.append(f"transaction bound to the {subtype.value} activity")
            continue

        fallback_activity = None
        fallback_subtype = None
        for candidate_subtype in fallbacks:
            fallback_activity = _activity_for_update(graph, candidate_subtype, update)
            if fallback_activity is not None:
                fallback_subtype = candidate_subtype
                break

        if fallback_activity is None:
            missing.append(f"{subtype.value} activity and its transaction")
            continue

        record = _on_chain_record(graph, fallback_activity)
        if record is None:
            missing.append(f"transaction bound to {fallback_activity}")
            continue

        if fallback_subtype is Subtype.GLOBAL_AGG:
            # A GlobalAgg event *is* the aggregation, so this is direct evidence.
            evidence[label] = record
            continue

        evidence[label] = {**record, "derived_from_event": fallback_activity}
        conflated.append(
            f"{label} evidence is taken from {fallback_activity}, which the "
            f"representation does not distinguish from {subtype.value}"
        )

    if missing:
        result.status = QueryStatus.UNAVAILABLE
        result.missing_information = missing
        result.answer = evidence or None
        result.reason = (
            "The representation does not bind every requested lifecycle event "
            "to a transaction and a block."
        )
        return _score(result, ground_truth)

    if conflated:
        result.status = QueryStatus.AMBIGUOUS
        result.answer = evidence
        result.possible_answers = [evidence]
        result.ambiguity_reason = "; ".join(conflated)
        result.reason = (
            "Evidence exists, but a single on-chain event is reused for several "
            "distinct lifecycle stages, so the attribution is not unique."
        )
        return _score(result, ground_truth)

    result.status = QueryStatus.DIRECT
    result.answer = evidence
    result.reason = (
        "Each requested lifecycle event is bound to its own transaction, which "
        "is included in a block."
    )
    return _score(result, ground_truth)


def _on_chain_record(
    graph: nx.MultiDiGraph, activity: str
) -> dict[str, str] | None:
    """Return ``{"transaction": ..., "block": ...}`` recorded for `activity`."""
    transactions = successors_of_subtype(
        graph, activity, Relation.RECORDED_IN, Subtype.TRANSACTION
    )
    if not transactions:
        return None
    transaction = transactions[0]
    blocks = successors_of_subtype(
        graph, transaction, Relation.INCLUDED_IN, Subtype.BLOCK
    )
    return {
        "transaction": transaction,
        "block": blocks[0] if blocks else None,
    }


# --------------------------------------------------------------------------- #
# Scoring and orchestration
# --------------------------------------------------------------------------- #
QUERY_FUNCTIONS: dict[str, Callable[[nx.MultiDiGraph, GroundTruth], QueryResult]] = {
    "Q1": query_q1,
    "Q2": query_q2,
    "Q3": query_q3,
    "Q4": query_q4,
    "Q5": query_q5,
    "Q6": query_q6,
    "Q7": query_q7,
}


def _new_result(
    graph: nx.MultiDiGraph, ground_truth: GroundTruth, query_id: str
) -> QueryResult:
    """Create an empty result pre-filled with its identifying fields."""
    return QueryResult(
        scenario_id=ground_truth.scenario_id,
        representation=str(graph.graph.get("representation", "unknown")),
        query_id=query_id,
        status=QueryStatus.UNAVAILABLE,
        ground_truth=ground_truth.ground_truth_for(query_id),
    )


def answers_match(query_id: str, answer: Any, expected: Any) -> bool:
    """Return whether `answer` agrees with the ground-truth `expected` value."""
    if answer is None:
        return False
    if query_id == "Q5":
        return (
            isinstance(answer, dict)
            and answer.get("stale_stage") == expected["stale_stage"]
            and answer.get("stale_cause") == expected["stale_cause"]
        )
    if query_id == "Q6":
        if not isinstance(answer, dict):
            return False
        return sorted(answer.get("all", [])) == sorted(expected["all"]) and sorted(
            answer.get("immediate", [])
        ) == sorted(expected["immediate"])
    if query_id == "Q7":
        if not isinstance(answer, dict) or set(answer) != set(expected):
            return False
        return all(
            answer[key].get("transaction") == expected[key]["transaction"]
            and answer[key].get("block") == expected[key]["block"]
            for key in expected
        )
    return answer == expected


def _score(result: QueryResult, ground_truth: GroundTruth) -> QueryResult:
    """Fill in `is_correct`; ambiguous and unavailable results never count as correct."""
    if result.status in (QueryStatus.AMBIGUOUS, QueryStatus.UNAVAILABLE):
        result.is_correct = False
        return result
    result.is_correct = answers_match(
        result.query_id, result.answer, ground_truth.ground_truth_for(result.query_id)
    )
    return result


def run_all_queries(
    graph: nx.MultiDiGraph, ground_truth: GroundTruth
) -> list[QueryResult]:
    """Run Q1..Q7 against `graph` and score them against `ground_truth`."""
    results: list[QueryResult] = []
    for query_id in QUERY_IDS:
        try:
            results.append(QUERY_FUNCTIONS[query_id](graph, ground_truth))
        except Exception as error:  # pragma: no cover - defensive by design
            fallback = _new_result(graph, ground_truth, query_id)
            fallback.status = QueryStatus.UNAVAILABLE
            fallback.missing_information = [f"query failed: {type(error).__name__}"]
            fallback.reason = (
                "The query could not be evaluated on this graph; missing "
                f"information is reported instead of raising ({error})."
            )
            results.append(fallback)
    return results
