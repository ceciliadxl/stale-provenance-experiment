"""The three ground-truth histories used in Experiment A.

All three histories share the same *observable outcome*:

    HospitalA trains U1 on GM1 -> U1 is aggregated in A4 -> A4 produces GM4
    -> GM4 leads to GM5 -> GM5 leads to GM6

They differ only in **where in the update lifecycle the staleness was formed**.
That is the property the three representations are asked to recover.
"""

from __future__ import annotations

from pathlib import Path

from .schemas import GlobalModelRecord, GroundTruth, StaleStage

#: Coordinator-side global model timeline shared by all three scenarios.
#: `created_at` values are simulated integer clock ticks.
GLOBAL_MODEL_TIMELINE: list[GlobalModelRecord] = [
    GlobalModelRecord("GM1", version=1, round=1, created_at=0, derived_from=None),
    GlobalModelRecord("GM2", version=2, round=2, created_at=10, derived_from="GM1"),
    GlobalModelRecord("GM3", version=3, round=3, created_at=20, derived_from="GM2"),
    GlobalModelRecord("GM4", version=4, round=4, created_at=32, derived_from="GM3"),
    GlobalModelRecord("GM5", version=5, round=5, created_at=40, derived_from="GM4"),
    GlobalModelRecord("GM6", version=6, round=6, created_at=50, derived_from="GM5"),
]

CLIENT_ID = "HospitalA"
COORDINATOR_ID = "Coordinator"
UPDATE_ID = "U1"
AGGREGATION_ID = "A4"
CO_CONTRIBUTORS = ["HospitalB", "HospitalC"]


def _block(time_tick: int) -> str:
    """Return the identifier of the block sealed at simulated time `time_tick`."""
    return f"BLOCK_{time_tick}"


def _make(
    scenario_id: str,
    description: str,
    *,
    training_start_time: int,
    training_end_time: int,
    model_at_training_end: str,
    submission_time: int,
    model_at_submission: str,
    reception_time: int,
    model_at_reception: str,
    acceptance_time: int,
    model_at_acceptance: str,
    incorporation_time: int,
    model_at_incorporation: str,
    commit_round: int,
    stale_stage: StaleStage,
    stale_cause: str,
) -> GroundTruth:
    """Build one ground-truth history from its lifecycle timeline."""
    return GroundTruth(
        scenario_id=scenario_id,
        description=description,
        client_id=CLIENT_ID,
        coordinator_id=COORDINATOR_ID,
        update_id=UPDATE_ID,
        base_model="GM1",
        base_model_version=1,
        training_start_time=training_start_time,
        training_end_time=training_end_time,
        model_at_training_start="GM1",
        model_at_training_end=model_at_training_end,
        submission_time=submission_time,
        model_at_submission=model_at_submission,
        reception_time=reception_time,
        model_at_reception=model_at_reception,
        acceptance_time=acceptance_time,
        model_at_acceptance=model_at_acceptance,
        acceptance_result="accepted",
        incorporation_time=incorporation_time,
        model_at_incorporation=model_at_incorporation,
        aggregation_id=AGGREGATION_ID,
        aggregation_round=4,
        aggregation_time=32,
        update_weight=0.25,
        co_contributors=list(CO_CONTRIBUTORS),
        commit_round=commit_round,
        output_model="GM4",
        descendant_models=["GM5", "GM6"],
        submission_transaction="TX_SUB_U1",
        submission_block=_block(submission_time),
        reception_transaction="TX_RCV_U1",
        reception_block=_block(reception_time),
        acceptance_transaction="TX_ACC_U1",
        acceptance_block=_block(acceptance_time),
        incorporation_transaction="TX_INC_U1",
        incorporation_block=_block(incorporation_time),
        partial_aggregation_transaction="TX_PAGG_A4",
        partial_aggregation_block=_block(31),
        aggregation_transaction="TX_AGG_A4",
        aggregation_block=_block(32),
        distribution_transaction="TX_DIST_GM4",
        distribution_block=_block(33),
        global_model_timeline=list(GLOBAL_MODEL_TIMELINE),
        stale_stage=stale_stage.value,
        stale_cause=stale_cause,
    )


def training_delay() -> GroundTruth:
    """Scenario 1: staleness is formed while HospitalA is still training."""
    return _make(
        "training_delay",
        (
            "HospitalA downloads GM1 at t=1 and trains slowly. While training is "
            "still running, other hospitals drive the system to GM2 and then GM3. "
            "Training finishes at t=28, when the current global model is already "
            "GM3. The update is submitted, received, accepted and incorporated "
            "without further delay, and is aggregated in A4 which produces GM4."
        ),
        training_start_time=1,
        training_end_time=28,
        model_at_training_end="GM3",
        submission_time=29,
        model_at_submission="GM3",
        reception_time=30,
        model_at_reception="GM3",
        acceptance_time=31,
        model_at_acceptance="GM3",
        incorporation_time=32,
        model_at_incorporation="GM3",
        commit_round=4,
        stale_stage=StaleStage.DURING_TRAINING,
        stale_cause="slow_local_training",
    )


def network_delay() -> GroundTruth:
    """Scenario 2: staleness is formed while the update is in transit."""
    return _make(
        "network_delay",
        (
            "HospitalA downloads GM1 at t=1 and finishes training quickly at t=5. "
            "The update is sent at t=6, while the current global model is still "
            "GM1, but it is delayed in the network. During transmission the "
            "system advances to GM2 and then GM3. The coordinator only receives "
            "the update at t=30, when the current model is GM3. It is accepted "
            "and incorporated immediately and aggregated in A4 producing GM4."
        ),
        training_start_time=1,
        training_end_time=5,
        model_at_training_end="GM1",
        submission_time=6,
        model_at_submission="GM1",
        reception_time=30,
        model_at_reception="GM3",
        acceptance_time=31,
        model_at_acceptance="GM3",
        incorporation_time=32,
        model_at_incorporation="GM3",
        commit_round=4,
        stale_stage=StaleStage.DURING_TRANSMISSION,
        stale_cause="network_delay",
    )


def queue_delay() -> GroundTruth:
    """Scenario 3: staleness is formed in the accepted-but-not-yet-aggregated queue."""
    return _make(
        "queue_delay",
        (
            "HospitalA downloads GM1 at t=1, finishes training at t=5 and submits "
            "at t=6 while the current model is still GM1. The coordinator "
            "receives the update at t=7 and accepts it at t=8, still on GM1. The "
            "update then waits in the accepted queue. Other updates drive the "
            "system to GM2 and GM3. Only at t=32 is the update incorporated into "
            "aggregation A4, which produces GM4."
        ),
        training_start_time=1,
        training_end_time=5,
        model_at_training_end="GM1",
        submission_time=6,
        model_at_submission="GM1",
        reception_time=7,
        model_at_reception="GM1",
        acceptance_time=8,
        model_at_acceptance="GM1",
        incorporation_time=32,
        model_at_incorporation="GM3",
        commit_round=2,
        stale_stage=StaleStage.AFTER_ACCEPTANCE_BEFORE_INCORPORATION,
        stale_cause="aggregation_queue_delay",
    )


#: Factories for the three ground-truth histories, in a fixed order.
SCENARIO_FACTORIES = {
    "training_delay": training_delay,
    "network_delay": network_delay,
    "queue_delay": queue_delay,
}

SCENARIO_IDS: list[str] = list(SCENARIO_FACTORIES)


def build_all() -> list[GroundTruth]:
    """Build all three ground-truth histories."""
    return [factory() for factory in SCENARIO_FACTORIES.values()]


def write_all(directory: str | Path) -> list[Path]:
    """Write all ground-truth histories as JSON files into `directory`."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ground_truth in build_all():
        path = directory / f"{ground_truth.scenario_id}.json"
        ground_truth.save(path)
        paths.append(path)
    return paths


def load_all(directory: str | Path) -> list[GroundTruth]:
    """Load all three ground-truth histories from `directory`."""
    directory = Path(directory)
    return [
        GroundTruth.load(directory / f"{scenario_id}.json")
        for scenario_id in SCENARIO_IDS
    ]
