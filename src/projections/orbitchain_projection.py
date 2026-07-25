"""ORBITCHAIN-style representation projection.

**Scope disclaimer.**  This module does *not* reimplement ORBITCHAIN.  It builds
a representation-level abstraction that keeps only the on-chain objects and
events that the published ORBITCHAIN design explicitly describes and that are
relevant to the stale-update tracing queries of this experiment.

Modelling assumptions:

A-ORBIT-1  The representation records update identity (id, hash, signature),
           the contributing vendor/client, a round index, a timestamp, and the
           on-chain event chain ``Commit -> PartialAgg -> GlobalAgg ->
           Distribute`` together with the aggregation id, the contributor list
           and the resulting global model.
A-ORBIT-2  **Timestamp semantics.**  The published design does not clearly
           separate "the client finished training", "the client sent the
           update" and "the coordinator received the update".  Following the
           protocol of this experiment, the single recorded timestamp is
           interpreted as *contribution metadata / commit timestamp*: the time
           at which the update was registered on-chain by the coordinator.
           Consequently the ground-truth reception transaction is used as the
           Commit transaction.
A-ORBIT-3  The ``round`` attached to an update is the protocol round in which
           its Commit transaction is processed.  The representation does not
           separately record which global model version local training
           consumed.
A-ORBIT-4  No training-completion, send, reception or acceptance event is
           added, and no model-state snapshot is attached to any lifecycle
           point, because these are not explicitly distinguished in the
           published design.
A-ORBIT-5  Global model versions are on-chain artefacts (they are distributed),
           so they exist as entities with a round index, but the representation
           records **no explicit cross-round derivation relation** between
           consecutive global models.
A-ORBIT-6  ``PartialAgg`` is an aggregation-level event covering a batch of
           contributions; it is not a per-update acceptance or incorporation
           record.
"""

from __future__ import annotations

import hashlib

import networkx as nx

from ..graph_builder import ProvenanceGraphBuilder
from ..schemas import GroundTruth, NodeType, Relation, Representation, Subtype

REPRESENTATION = Representation.ORBITCHAIN_STYLE

ASSUMPTIONS: list[str] = [
    "Simplified representation-level abstraction of the published ORBITCHAIN "
    "design; not a reimplementation of ORBITCHAIN.",
    "Kept: update id / hash / signature, vendor identity, round, commit "
    "timestamp, Commit -> PartialAgg -> GlobalAgg -> Distribute event chain, "
    "contributor list, aggregation id, output global model, and the "
    "transaction and block of the explicitly on-chain events.",
    "Timestamp semantics: the single update timestamp is interpreted as the "
    "commit timestamp, i.e. the on-chain registration of the received update.",
    "Dropped: training-completion, send, reception and acceptance events, "
    "model state at submission / reception / acceptance / incorporation, and "
    "any explicit stale-stage field.",
    "Global model versions are present with a round index but without explicit "
    "cross-round wasDerivedFrom relations.",
]


def content_hash(ground_truth: GroundTruth) -> str:
    """Return a deterministic, scenario-independent hash of the update payload.

    The hash is a function of the update *content* only (client, update id and
    aggregation weight), so two histories that differ solely in their timing
    produce the same on-chain update hash.
    """
    payload = f"{ground_truth.client_id}|{ground_truth.update_id}|{ground_truth.update_weight}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _signature(update_hash: str, client_id: str) -> str:
    """Return a deterministic stand-in for the client signature over the update."""
    return hashlib.sha256(f"{client_id}|{update_hash}".encode("utf-8")).hexdigest()[:16]


def build(ground_truth: GroundTruth) -> nx.MultiDiGraph:
    """Project one ground-truth history into an ORBITCHAIN-style graph."""
    builder = ProvenanceGraphBuilder(REPRESENTATION, ground_truth.scenario_id)

    # Agents -------------------------------------------------------------- #
    vendor = builder.add_node(
        ground_truth.client_id, NodeType.AGENT, Subtype.HOSPITAL_CLIENT
    )
    aggregator = builder.add_node(
        ground_truth.coordinator_id, NodeType.AGENT, Subtype.COORDINATOR
    )
    for contributor in ground_truth.co_contributors:
        builder.add_node(contributor, NodeType.AGENT, Subtype.HOSPITAL_CLIENT)

    # Global model versions (distributed on-chain, no derivation relation) -- #
    for record in ground_truth.global_model_timeline:
        builder.add_node(
            record.model_id,
            NodeType.ENTITY,
            Subtype.GLOBAL_MODEL_VERSION,
            version=record.version,
            round=record.round,
        )

    # Update identity ------------------------------------------------------ #
    update_hash = content_hash(ground_truth)
    update = builder.add_node(
        ground_truth.update_id,
        NodeType.ENTITY,
        Subtype.LOCAL_UPDATE,
        timestamp=ground_truth.reception_time,
        client_id=ground_truth.client_id,
        round=ground_truth.commit_round,
        update_hash=update_hash,
        signature=_signature(update_hash, ground_truth.client_id),
    )

    # Commit --------------------------------------------------------------- #
    commit = builder.add_node(
        f"Commit_{ground_truth.update_id}",
        NodeType.ACTIVITY,
        Subtype.COMMIT,
        timestamp=ground_truth.reception_time,
        round=ground_truth.commit_round,
    )
    builder.add_edge(commit, Relation.USED, update)
    builder.add_edge(commit, Relation.WAS_ASSOCIATED_WITH, vendor)
    _record_on_chain(
        builder,
        commit,
        ground_truth.reception_transaction,
        ground_truth.reception_block,
    )

    # PartialAgg ----------------------------------------------------------- #
    partial = builder.add_node(
        f"PartialAgg_{ground_truth.aggregation_id}",
        NodeType.ACTIVITY,
        Subtype.PARTIAL_AGG,
        timestamp=ground_truth.aggregation_time - 1,
        round=ground_truth.aggregation_round,
        aggregation_id=ground_truth.aggregation_id,
    )
    builder.add_edge(partial, Relation.USED, update)
    builder.add_edge(partial, Relation.WAS_INFORMED_BY, commit)
    builder.add_edge(partial, Relation.WAS_ASSOCIATED_WITH, aggregator)
    _record_on_chain(
        builder,
        partial,
        ground_truth.partial_aggregation_transaction,
        ground_truth.partial_aggregation_block,
    )

    # GlobalAgg ------------------------------------------------------------ #
    global_agg = builder.add_node(
        f"GlobalAgg_{ground_truth.aggregation_id}",
        NodeType.ACTIVITY,
        Subtype.GLOBAL_AGG,
        timestamp=ground_truth.aggregation_time,
        round=ground_truth.aggregation_round,
        aggregation_id=ground_truth.aggregation_id,
    )
    builder.add_edge(global_agg, Relation.WAS_INFORMED_BY, partial)
    builder.add_edge(global_agg, Relation.WAS_ASSOCIATED_WITH, aggregator)
    builder.add_edge(global_agg, Relation.HAD_CONTRIBUTOR, vendor)
    for contributor in ground_truth.co_contributors:
        builder.add_edge(global_agg, Relation.HAD_CONTRIBUTOR, contributor)
    builder.add_edge(
        ground_truth.output_model, Relation.WAS_GENERATED_BY, global_agg
    )
    _record_on_chain(
        builder,
        global_agg,
        ground_truth.aggregation_transaction,
        ground_truth.aggregation_block,
    )

    # Distribute ------------------------------------------------------------ #
    for record in ground_truth.global_model_timeline:
        distribute = builder.add_node(
            f"Distribute_{record.model_id}",
            NodeType.ACTIVITY,
            Subtype.DISTRIBUTE,
            timestamp=record.created_at,
            round=record.round,
        )
        builder.add_edge(distribute, Relation.USED, record.model_id)
        builder.add_edge(distribute, Relation.WAS_ASSOCIATED_WITH, aggregator)
    _record_on_chain(
        builder,
        f"Distribute_{ground_truth.output_model}",
        ground_truth.distribution_transaction,
        ground_truth.distribution_block,
    )

    return builder.graph


def _record_on_chain(
    builder: ProvenanceGraphBuilder,
    activity: str,
    transaction_id: str,
    block_id: str,
) -> None:
    """Attach ``activity -recordedIn-> Transaction -includedIn-> Block``."""
    builder.add_node(
        transaction_id, NodeType.ENTITY, Subtype.TRANSACTION, transaction_id=transaction_id
    )
    builder.add_node(block_id, NodeType.ENTITY, Subtype.BLOCK, block_id=block_id)
    builder.add_edge(activity, Relation.RECORDED_IN, transaction_id)
    builder.add_edge(transaction_id, Relation.INCLUDED_IN, block_id)
