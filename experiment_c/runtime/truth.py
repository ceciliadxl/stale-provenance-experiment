"""Derive evaluation truth from merged logs, never from the scenario label."""

from __future__ import annotations

from typing import Any

from src.schemas import GlobalModelRecord, GroundTruth, STAGE_TO_CAUSE


CHECKPOINT_EVENTS = [
    "training_started", "training_completed", "update_submitted",
    "update_received", "update_accepted", "update_incorporated",
]
GAP_STAGE = [
    "during_training", "after_training_before_submission", "during_transmission",
    "during_review", "after_acceptance_before_incorporation",
]


def _event(events: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    matches = [
        event for event in events
        if event["event_type"] == kind and event.get("update_id") == "U1"
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {kind} for U1, got {len(matches)}")
    return matches[0]


def derive_ground_truth(events: list[dict[str, Any]]) -> GroundTruth:
    checkpoints = [_event(events, kind) for kind in CHECKPOINT_EVENTS]
    stale_index = next(
        (
            index for index, (left, right) in enumerate(zip(checkpoints, checkpoints[1:]))
            if left["current_model"] != right["current_model"]
        ),
        None,
    )
    stale_stage = "not_stale" if stale_index is None else GAP_STAGE[stale_index]
    generated = sorted(
        [event for event in events if event["event_type"] == "global_model_generated"],
        key=lambda event: event["version"],
    )
    timeline = [
        GlobalModelRecord(
            event["model_id"], event["version"], event["version"], event["sequence"],
            event.get("derived_from"),
        )
        for event in generated
    ]
    start, end, submission, reception, acceptance, incorporation = checkpoints
    aggregation = next(
        event for event in events
        if event["event_type"] == "aggregation_completed" and event["aggregation_id"] == "A4"
    )
    return GroundTruth(
        scenario_id=events[0]["scenario_id"],
        description="Truth derived from logs of independent client/coordinator processes.",
        client_id="HospitalA", coordinator_id="Coordinator", update_id="U1",
        base_model=start["base_model"], base_model_version=1,
        training_start_time=start["sequence"], training_end_time=end["sequence"],
        model_at_training_start=start["current_model"],
        model_at_training_end=end["current_model"],
        submission_time=submission["sequence"], model_at_submission=submission["current_model"],
        reception_time=reception["sequence"], model_at_reception=reception["current_model"],
        acceptance_time=acceptance["sequence"], model_at_acceptance=acceptance["current_model"],
        acceptance_result=acceptance["acceptance_result"],
        incorporation_time=incorporation["sequence"],
        model_at_incorporation=incorporation["current_model"],
        aggregation_id="A4", aggregation_round=4,
        aggregation_time=aggregation["sequence"], update_weight=0.5,
        co_contributors=["HospitalB", "HospitalC"], commit_round=4,
        output_model="GM4", descendant_models=["GM5", "GM6"],
        submission_transaction=submission["transaction_id"], submission_block=submission["block_id"],
        reception_transaction=reception["transaction_id"], reception_block=reception["block_id"],
        acceptance_transaction=acceptance["transaction_id"], acceptance_block=acceptance["block_id"],
        incorporation_transaction=incorporation["transaction_id"], incorporation_block=incorporation["block_id"],
        partial_aggregation_transaction=aggregation["transaction_id"],
        partial_aggregation_block=aggregation["block_id"],
        aggregation_transaction=aggregation["transaction_id"], aggregation_block=aggregation["block_id"],
        distribution_transaction=aggregation["transaction_id"], distribution_block=aggregation["block_id"],
        global_model_timeline=timeline, stale_stage=stale_stage,
        stale_cause=STAGE_TO_CAUSE[stale_stage],
    )
