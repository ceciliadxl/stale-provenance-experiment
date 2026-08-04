"""Schema definitions for the stale-update provenance representation experiment.

This module contains the *representation-neutral* ground-truth schema, the
vocabulary used by all provenance graphs (node types, domain subtypes and
relation names), and the result schema returned by the query engine.

The ground truth stores **every** fact about a simulated history.  Individual
representations (FLCSP-style, ORBITCHAIN-style, Proposed) are obtained by
*projecting* the ground truth, i.e. by deliberately dropping the facts that the
corresponding representation does not model.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
class Representation(str, Enum):
    """The representation-level abstractions compared in the experiment."""

    FLCSP_STYLE = "flcsp_style"
    ORBITCHAIN_STYLE = "orbitchain_style"
    BASSA_ML_STYLE = "bassa_ml_style"
    PROPOSED = "proposed"

    @property
    def label(self) -> str:
        """Return the human-readable name used in the report."""
        return {
            "flcsp_style": "FLCSP-style representation",
            "orbitchain_style": "ORBITCHAIN-style representation",
            "bassa_ml_style": "Bassa-ML-style representation",
            "proposed": "Proposed representation",
        }[self.value]


class NodeType(str, Enum):
    """PROV-style top level node categories."""

    ENTITY = "Entity"
    ACTIVITY = "Activity"
    AGENT = "Agent"


class Subtype(str, Enum):
    """Domain specific node subtypes."""

    # Entities
    GLOBAL_MODEL_VERSION = "GlobalModelVersion"
    LOCAL_UPDATE = "LocalUpdate"
    MODEL_STATE_SNAPSHOT = "ModelStateSnapshot"
    TRANSACTION = "Transaction"
    BLOCK = "Block"
    MODEL_CARD = "ModelCard"

    # Activities
    LOCAL_TRAINING = "LocalTraining"
    UPDATE_GENERATION = "UpdateGeneration"
    UPDATE_SUBMISSION = "UpdateSubmission"
    UPDATE_RECEPTION = "UpdateReception"
    UPDATE_ACCEPTANCE = "UpdateAcceptance"
    UPDATE_INCORPORATION = "UpdateIncorporation"
    AGGREGATION = "Aggregation"
    GLOBAL_MODEL_GENERATION = "GlobalModelGeneration"
    BLOCKCHAIN_RECORDING = "BlockchainRecording"

    # ORBITCHAIN-style on-chain events
    COMMIT = "Commit"
    PARTIAL_AGG = "PartialAgg"
    GLOBAL_AGG = "GlobalAgg"
    DISTRIBUTE = "Distribute"

    # Agents
    HOSPITAL_CLIENT = "HospitalClient"
    COORDINATOR = "Coordinator"


class Relation(str, Enum):
    """Relation names used on graph edges."""

    USED = "used"
    WAS_GENERATED_BY = "wasGeneratedBy"
    WAS_ASSOCIATED_WITH = "wasAssociatedWith"
    WAS_ATTRIBUTED_TO = "wasAttributedTo"
    WAS_DERIVED_FROM = "wasDerivedFrom"
    WAS_INFORMED_BY = "wasInformedBy"
    OBSERVED_STATE = "observedState"
    RECORDED_IN = "recordedIn"
    INCLUDED_IN = "includedIn"
    HAD_CONTRIBUTOR = "hadContributor"
    DESCRIBES = "describes"


class LifecyclePhase(str, Enum):
    """Phases at which a `ModelStateSnapshot` may be attached to an activity."""

    TRAINING_START = "training_start"
    TRAINING_END = "training_end"
    SUBMISSION = "submission"
    RECEPTION = "reception"
    ACCEPTANCE = "acceptance"
    INCORPORATION = "incorporation"
    AGGREGATION = "aggregation"
    COMMIT = "commit"  # only produced by the A6 "merged lifecycle" ablation


class QueryStatus(str, Enum):
    """The four possible outcome states of a tracing query."""

    DIRECT = "DIRECT"
    INFERRED = "INFERRED"
    AMBIGUOUS = "AMBIGUOUS"
    UNAVAILABLE = "UNAVAILABLE"


class StaleStage(str, Enum):
    """Lifecycle stage at which an update becomes stale.

    The three ground-truth histories only use `DURING_TRAINING`,
    `DURING_TRANSMISSION` and `AFTER_ACCEPTANCE_BEFORE_INCORPORATION`, but the
    query engine reasons over the full five-stage partition of the lifecycle,
    because a representation with missing checkpoints cannot exclude the other
    two stages a priori.
    """

    DURING_TRAINING = "during_training"
    AFTER_TRAINING_BEFORE_SUBMISSION = "after_training_before_submission"
    DURING_TRANSMISSION = "during_transmission"
    DURING_REVIEW = "during_review"
    AFTER_ACCEPTANCE_BEFORE_INCORPORATION = "after_acceptance_before_incorporation"
    NOT_STALE = "not_stale"


#: Canonical cause label attached to each lifecycle stage.  This is an
#: *interpretation rule* of the lifecycle model, not a fact recovered from the
#: graph: once the stage is known, the cause label follows deterministically.
STAGE_TO_CAUSE: dict[str, str] = {
    StaleStage.DURING_TRAINING.value: "slow_local_training",
    StaleStage.AFTER_TRAINING_BEFORE_SUBMISSION.value: "client_side_hold",
    StaleStage.DURING_TRANSMISSION.value: "network_delay",
    StaleStage.DURING_REVIEW.value: "coordinator_review_delay",
    StaleStage.AFTER_ACCEPTANCE_BEFORE_INCORPORATION.value: "aggregation_queue_delay",
    StaleStage.NOT_STALE.value: "none",
}

#: Ordered lifecycle checkpoints at which the current global model may be
#: observed.  Index `k` and index `k + 1` delimit the stage `GAP_STAGES[k]`.
CHECKPOINT_ORDER: list[str] = [
    "training_start",
    "training_end",
    "submission",
    "reception",
    "acceptance",
    "incorporation",
]

#: Stage delimited by each pair of consecutive checkpoints.
GAP_STAGES: list[StaleStage] = [
    StaleStage.DURING_TRAINING,
    StaleStage.AFTER_TRAINING_BEFORE_SUBMISSION,
    StaleStage.DURING_TRANSMISSION,
    StaleStage.DURING_REVIEW,
    StaleStage.AFTER_ACCEPTANCE_BEFORE_INCORPORATION,
]

#: Position of each observable checkpoint on `CHECKPOINT_ORDER`, expressed as a
#: closed interval.  A merged lifecycle event (an ORBITCHAIN-style ``Commit``)
#: cannot be located precisely, hence its wide interval.
CHECKPOINT_POSITIONS: dict[str, tuple[int, int]] = {
    "training_start": (0, 0),
    "training_end": (1, 1),
    "submission": (2, 2),
    "reception": (3, 3),
    "acceptance": (4, 4),
    "incorporation": (5, 5),
    "aggregation": (5, 5),
    "commit": (2, 5),
}


#: Definition of the seven tracing queries evaluated in this experiment.
QUERY_DEFINITIONS: dict[str, str] = {
    "Q1": "Which global model version was used to generate update U1?",
    "Q2": "What was the current global model when U1 was submitted?",
    "Q3": "What was the current global model when U1 was accepted?",
    "Q4": "Which aggregation incorporated U1?",
    "Q5": "At which lifecycle stage did U1 become stale, and why?",
    "Q6": "Which global models were directly or indirectly downstream of U1?",
    "Q7": (
        "Which transaction and block provide evidence for submission, "
        "acceptance, incorporation and aggregation?"
    ),
}

QUERY_IDS: list[str] = list(QUERY_DEFINITIONS)


# --------------------------------------------------------------------------- #
# Ground truth
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GlobalModelRecord:
    """One global model version on the coordinator-side timeline."""

    model_id: str
    version: int
    round: int
    created_at: int
    derived_from: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GlobalModelRecord":
        """Rebuild a record from its dictionary form."""
        return cls(**payload)


@dataclass(frozen=True)
class GroundTruth:
    """Complete, representation-neutral history of one simulated scenario.

    Every fact needed by *any* of the three representations is stored here, so
    that all projections are derived from a single source of truth.
    """

    scenario_id: str
    description: str

    client_id: str
    coordinator_id: str
    update_id: str

    base_model: str
    base_model_version: int

    training_start_time: int
    training_end_time: int
    model_at_training_start: str
    model_at_training_end: str

    submission_time: int
    model_at_submission: str

    reception_time: int
    model_at_reception: str

    acceptance_time: int
    model_at_acceptance: str
    acceptance_result: str

    incorporation_time: int
    model_at_incorporation: str

    aggregation_id: str
    aggregation_round: int
    aggregation_time: int
    update_weight: float
    co_contributors: list[str]

    #: Protocol round during which the coordinator registered the update
    #: on-chain (the round an ORBITCHAIN-style `Commit` event is tagged with).
    commit_round: int

    output_model: str
    descendant_models: list[str]

    submission_transaction: str
    submission_block: str
    reception_transaction: str
    reception_block: str
    acceptance_transaction: str
    acceptance_block: str
    incorporation_transaction: str
    incorporation_block: str
    partial_aggregation_transaction: str
    partial_aggregation_block: str
    aggregation_transaction: str
    aggregation_block: str
    distribution_transaction: str
    distribution_block: str

    global_model_timeline: list[GlobalModelRecord]

    stale_stage: str
    stale_cause: str

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary of the whole history."""
        payload = asdict(self)
        payload["global_model_timeline"] = [
            record.to_dict() for record in self.global_model_timeline
        ]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GroundTruth":
        """Rebuild a `GroundTruth` from its dictionary form."""
        data = dict(payload)
        data["global_model_timeline"] = [
            GlobalModelRecord.from_dict(item) for item in data["global_model_timeline"]
        ]
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path) -> "GroundTruth":
        """Load a ground-truth history from a JSON file."""
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def save(self, path: str | Path) -> None:
        """Write the ground-truth history to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")

    # ------------------------------------------------------------------ #
    def model_at_round(self, round_index: int) -> str | None:
        """Return the global model produced in `round_index`, if any."""
        for record in self.global_model_timeline:
            if record.round == round_index:
                return record.model_id
        return None

    @property
    def all_downstream_models(self) -> list[str]:
        """Return the immediate output model followed by all later descendants."""
        return [self.output_model, *self.descendant_models]

    @property
    def blockchain_evidence(self) -> dict[str, dict[str, str]]:
        """Return the ground-truth transaction/block evidence for Q7."""
        return {
            "submission": {
                "transaction": self.submission_transaction,
                "block": self.submission_block,
            },
            "acceptance": {
                "transaction": self.acceptance_transaction,
                "block": self.acceptance_block,
            },
            "incorporation": {
                "transaction": self.incorporation_transaction,
                "block": self.incorporation_block,
            },
            "aggregation": {
                "transaction": self.aggregation_transaction,
                "block": self.aggregation_block,
            },
        }

    def ground_truth_for(self, query_id: str) -> Any:
        """Return the ground-truth answer of `query_id` for this history."""
        answers: dict[str, Any] = {
            "Q1": self.base_model,
            "Q2": self.model_at_submission,
            "Q3": self.model_at_acceptance,
            "Q4": self.aggregation_id,
            "Q5": {"stale_stage": self.stale_stage, "stale_cause": self.stale_cause},
            "Q6": {
                "immediate": [self.output_model],
                "later": list(self.descendant_models),
                "all": self.all_downstream_models,
            },
            "Q7": self.blockchain_evidence,
        }
        if query_id not in answers:
            raise KeyError(f"Unknown query id: {query_id}")
        return answers[query_id]


# --------------------------------------------------------------------------- #
# Query results
# --------------------------------------------------------------------------- #
@dataclass
class QueryResult:
    """Outcome of running one tracing query against one projected graph."""

    scenario_id: str
    representation: str
    query_id: str
    status: QueryStatus
    answer: Any = None
    ground_truth: Any = None
    reason: str = ""
    missing_information: list[str] = field(default_factory=list)
    inference_assumption: str | None = None
    possible_answers: list[Any] = field(default_factory=list)
    ambiguity_reason: str | None = None
    is_correct: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the unified result dictionary described in the protocol."""
        return {
            "scenario_id": self.scenario_id,
            "representation": self.representation,
            "query_id": self.query_id,
            "query_text": QUERY_DEFINITIONS[self.query_id],
            "status": self.status.value,
            "answer": self.answer,
            "ground_truth": self.ground_truth,
            "reason": self.reason,
            "missing_information": list(self.missing_information),
            "inference_assumption": self.inference_assumption,
            "possible_answers": list(self.possible_answers),
            "ambiguity_reason": self.ambiguity_reason,
            "is_correct": self.is_correct,
        }

    def to_row(self) -> dict[str, Any]:
        """Return a flat, CSV-friendly row (complex values are JSON encoded)."""
        payload = self.to_dict()
        for key in ("answer", "ground_truth", "missing_information", "possible_answers"):
            value = payload[key]
            if value is None or isinstance(value, str):
                continue
            payload[key] = json.dumps(value, sort_keys=True, ensure_ascii=False)
        return payload
