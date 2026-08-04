"""Bassa-ML-style representation projection.

This is a conservative representation-level abstraction of Bandara et al.'s
Bassa-ML design, not a reimplementation.  It is grounded in Sections III-IV
and Algorithms 1-3 of the paper:

* a peer fetches the model and parameters from block ``b_i`` and trains a
  local model (Algorithm 2, lines 1-6);
* it publishes a transaction containing the local model parameters and Model
  Card (Algorithm 2, lines 7-9);
* the block-generating peer reads those transactions, aggregates the local
  parameters, and creates ``b_(i+1)`` with the global model, Model Card, and
  transactions (Algorithm 3, lines 1-8);
* Model Cards record participating clients, model generator, aggregator, and
  model generation time (Section III-C and Section IV-C).

The paper does not distinguish reception, acceptance, and incorporation as
separate per-update lifecycle events, nor does it attach the current global
model state to those checkpoints.  Those facts are therefore not added here.
"""

from __future__ import annotations

import networkx as nx

from ..graph_builder import ProvenanceGraphBuilder
from ..schemas import GroundTruth, NodeType, Relation, Representation, Subtype

REPRESENTATION = Representation.BASSA_ML_STYLE

ASSUMPTIONS: list[str] = [
    "Simplified representation-level abstraction of Bassa-ML; not a full "
    "reimplementation of its Rahasak blockchain, smart contracts, or services.",
    "Paper-grounded kept objects: local/global models, peers, local training, "
    "Model Cards, local-model transactions, aggregation, and blocks.",
    "Algorithm 2 explicitly links a local model to the model fetched from the "
    "preceding block, so LocalTraining directly uses the recorded base model.",
    "Publishing the local-model transaction is represented as submission, but "
    "no current-global-model snapshot is invented for that event.",
    "Reception, acceptance, and incorporation are not represented as distinct "
    "per-update events because the paper does not distinguish them.",
    "The aggregation consumes ledger transactions and produces the next global "
    "model/block, but cross-round global-model derivation edges are not added: "
    "the paper describes incremental versions without specifying such edges.",
]


def build(ground_truth: GroundTruth) -> nx.MultiDiGraph:
    """Project one ground-truth history into a Bassa-ML-style graph."""
    builder = ProvenanceGraphBuilder(REPRESENTATION, ground_truth.scenario_id)

    client = builder.add_node(
        ground_truth.client_id, NodeType.AGENT, Subtype.HOSPITAL_CLIENT
    )
    aggregator = builder.add_node(
        ground_truth.coordinator_id, NodeType.AGENT, Subtype.COORDINATOR
    )
    for contributor in ground_truth.co_contributors:
        builder.add_node(contributor, NodeType.AGENT, Subtype.HOSPITAL_CLIENT)

    for record in ground_truth.global_model_timeline:
        builder.add_node(
            record.model_id,
            NodeType.ENTITY,
            Subtype.GLOBAL_MODEL_VERSION,
            timestamp=record.created_at,
            version=record.version,
            round=record.round,
        )

    training = builder.add_node(
        f"LocalTraining_{ground_truth.update_id}",
        NodeType.ACTIVITY,
        Subtype.LOCAL_TRAINING,
        timestamp=ground_truth.training_end_time,
        start_time=ground_truth.training_start_time,
        end_time=ground_truth.training_end_time,
        update_id=ground_truth.update_id,
    )
    update = builder.add_node(
        ground_truth.update_id,
        NodeType.ENTITY,
        Subtype.LOCAL_UPDATE,
        timestamp=ground_truth.training_end_time,
        client_id=ground_truth.client_id,
        weight=ground_truth.update_weight,
    )
    builder.add_edge(training, Relation.USED, ground_truth.base_model)
    builder.add_edge(training, Relation.WAS_ASSOCIATED_WITH, client)
    builder.add_edge(update, Relation.WAS_GENERATED_BY, training)
    builder.add_edge(update, Relation.WAS_ATTRIBUTED_TO, client)

    local_card = builder.add_node(
        f"ModelCard_{ground_truth.update_id}",
        NodeType.ENTITY,
        Subtype.MODEL_CARD,
        timestamp=ground_truth.training_end_time,
        model_type="local",
        model_id=ground_truth.update_id,
        generator=ground_truth.client_id,
        participating_clients=[ground_truth.client_id],
        generation_time=ground_truth.training_end_time,
    )
    builder.add_edge(local_card, Relation.DESCRIBES, update)

    submission = builder.add_node(
        f"UpdateSubmission_{ground_truth.update_id}",
        NodeType.ACTIVITY,
        Subtype.UPDATE_SUBMISSION,
        timestamp=ground_truth.submission_time,
        update_id=ground_truth.update_id,
    )
    builder.add_edge(submission, Relation.USED, update)
    builder.add_edge(submission, Relation.USED, local_card)
    builder.add_edge(submission, Relation.WAS_ASSOCIATED_WITH, client)

    local_tx = builder.add_node(
        ground_truth.submission_transaction,
        NodeType.ENTITY,
        Subtype.TRANSACTION,
        timestamp=ground_truth.submission_time,
        transaction_id=ground_truth.submission_transaction,
        transaction_type="local_model_update",
    )
    aggregation_block = builder.add_node(
        ground_truth.aggregation_block,
        NodeType.ENTITY,
        Subtype.BLOCK,
        timestamp=ground_truth.aggregation_time,
        block_id=ground_truth.aggregation_block,
        round=ground_truth.aggregation_round,
    )
    builder.add_edge(submission, Relation.RECORDED_IN, local_tx)
    builder.add_edge(local_card, Relation.INCLUDED_IN, local_tx)
    builder.add_edge(local_tx, Relation.INCLUDED_IN, aggregation_block)

    aggregation = builder.add_node(
        f"Aggregation_{ground_truth.aggregation_id}",
        NodeType.ACTIVITY,
        Subtype.AGGREGATION,
        timestamp=ground_truth.aggregation_time,
        aggregation_id=ground_truth.aggregation_id,
        round=ground_truth.aggregation_round,
    )
    builder.add_edge(aggregation, Relation.USED, update)
    builder.add_edge(aggregation, Relation.USED, ground_truth.model_at_incorporation)
    builder.add_edge(aggregation, Relation.WAS_ASSOCIATED_WITH, aggregator)
    builder.add_edge(aggregation, Relation.HAD_CONTRIBUTOR, client)
    for contributor in ground_truth.co_contributors:
        builder.add_edge(aggregation, Relation.HAD_CONTRIBUTOR, contributor)
    builder.add_edge(ground_truth.output_model, Relation.WAS_GENERATED_BY, aggregation)

    global_card = builder.add_node(
        f"ModelCard_{ground_truth.output_model}",
        NodeType.ENTITY,
        Subtype.MODEL_CARD,
        timestamp=ground_truth.aggregation_time,
        model_type="global",
        model_id=ground_truth.output_model,
        aggregator=ground_truth.coordinator_id,
        participating_clients=[ground_truth.client_id, *ground_truth.co_contributors],
        generation_time=ground_truth.aggregation_time,
    )
    builder.add_edge(global_card, Relation.DESCRIBES, ground_truth.output_model)
    builder.add_edge(global_card, Relation.INCLUDED_IN, aggregation_block)

    return builder.graph
