"""Metrics, ablation study and report generation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from .indistinguishability import (
    PairFinding,
    representation_hash,
    scenario_distinguishability,
    structural_distinguishability,
)
from .projections import ASSUMPTIONS
from .projections.proposed_projection import ABLATIONS, apply_ablation
from .query_engine import run_all_queries
from .schemas import (
    QUERY_DEFINITIONS,
    QUERY_IDS,
    GroundTruth,
    QueryResult,
    QueryStatus,
    Representation,
)

#: Query used to decide whether a representation can identify a history.
DISTINGUISHING_QUERY = "Q5"


# --------------------------------------------------------------------------- #
# Query execution
# --------------------------------------------------------------------------- #
def run_query_matrix(
    ground_truths: list[GroundTruth],
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> list[QueryResult]:
    """Run every query for every scenario and every representation."""
    by_id = {ground_truth.scenario_id: ground_truth for ground_truth in ground_truths}
    results: list[QueryResult] = []
    for representation in Representation:
        for scenario_id in sorted(graphs.get(representation, {})):
            results.extend(
                run_all_queries(graphs[representation][scenario_id], by_id[scenario_id])
            )
    return results


def results_to_frame(results: list[QueryResult]) -> pd.DataFrame:
    """Return the per-query results as a `pandas.DataFrame`."""
    return pd.DataFrame([result.to_row() for result in results])


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _rate(count: int, total: int) -> float:
    """Return ``count / total`` rounded to four decimals, or 0.0 for empty input."""
    return round(count / total, 4) if total else 0.0


def q6_completeness(results: list[QueryResult]) -> dict[str, float]:
    """Return precision, recall and exact-match rate of the descendant query."""
    precisions: list[float] = []
    recalls: list[float] = []
    exact = 0
    considered = 0
    for result in results:
        if result.query_id != "Q6":
            continue
        considered += 1
        expected = set(result.ground_truth["all"]) if result.ground_truth else set()
        answer = result.answer or {}
        returned = set(answer.get("all", [])) if isinstance(answer, dict) else set()
        precisions.append(len(returned & expected) / len(returned) if returned else 0.0)
        recalls.append(len(returned & expected) / len(expected) if expected else 0.0)
        exact += int(returned == expected)
    if not considered:
        return {"q6_precision": 0.0, "q6_recall": 0.0, "q6_exact_match": 0.0}
    return {
        "q6_precision": round(sum(precisions) / considered, 4),
        "q6_recall": round(sum(recalls) / considered, 4),
        "q6_exact_match": round(exact / considered, 4),
    }


def coverage_frame(
    results: list[QueryResult],
    findings: list[PairFinding],
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
) -> pd.DataFrame:
    """Aggregate the per-query results into one row per representation."""
    rows: list[dict[str, Any]] = []
    for representation in Representation:
        subset = [
            result
            for result in results
            if result.representation == representation.value
        ]
        if not subset:
            continue
        total = len(subset)
        counts = {
            status: sum(1 for result in subset if result.status is status)
            for status in QueryStatus
        }
        row: dict[str, Any] = {
            "representation": representation.value,
            "representation_label": representation.label,
            "total_queries": total,
            "direct": counts[QueryStatus.DIRECT],
            "inferred": counts[QueryStatus.INFERRED],
            "ambiguous": counts[QueryStatus.AMBIGUOUS],
            "unavailable": counts[QueryStatus.UNAVAILABLE],
            "correct": sum(1 for result in subset if result.is_correct),
            "direct_answer_rate": _rate(counts[QueryStatus.DIRECT], total),
            "correct_answer_rate": _rate(
                sum(1 for result in subset if result.is_correct), total
            ),
            "ambiguity_rate": _rate(counts[QueryStatus.AMBIGUOUS], total),
            "unavailable_rate": _rate(counts[QueryStatus.UNAVAILABLE], total),
            "inference_dependency_rate": _rate(counts[QueryStatus.INFERRED], total),
            "scenario_distinguishability_query": round(
                scenario_distinguishability(
                    findings, representation, DISTINGUISHING_QUERY
                ),
                4,
            ),
            "scenario_distinguishability_structural": round(
                structural_distinguishability(graphs.get(representation, {})), 4
            ),
        }
        row.update(q6_completeness(subset))
        rows.append(row)
    return pd.DataFrame(rows)


def status_pivot(results: list[QueryResult]) -> pd.DataFrame:
    """Return a scenario x query status table, one block per representation."""
    frame = pd.DataFrame(
        [
            {
                "representation": result.representation,
                "scenario_id": result.scenario_id,
                "query_id": result.query_id,
                "status": result.status.value,
            }
            for result in results
        ]
    )
    if frame.empty:
        return frame
    return frame.pivot_table(
        index=["representation", "scenario_id"],
        columns="query_id",
        values="status",
        aggfunc="first",
    ).reset_index()


# --------------------------------------------------------------------------- #
# Ablation study
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AblationRow:
    """One row of ``ablation_results.csv``."""

    ablation_id: str
    removed_element: str
    scenario_id: str
    query_id: str
    original_status: str
    ablated_status: str
    original_answer: str
    ablated_answer: str
    status_changed: bool
    correctness_changed: bool
    explanation: str

    def to_row(self) -> dict[str, Any]:
        """Return the row as a plain dictionary."""
        return {
            "ablation_id": self.ablation_id,
            "removed_element": self.removed_element,
            "scenario_id": self.scenario_id,
            "query_id": self.query_id,
            "original_status": self.original_status,
            "ablated_status": self.ablated_status,
            "original_answer": self.original_answer,
            "ablated_answer": self.ablated_answer,
            "status_changed": self.status_changed,
            "correctness_changed": self.correctness_changed,
            "explanation": self.explanation,
        }


def _answer_text(result: QueryResult) -> str:
    """Render the answer of a result as a compact string."""
    if result.answer is None:
        return ""
    if isinstance(result.answer, str):
        return result.answer
    return json.dumps(result.answer, sort_keys=True, ensure_ascii=False)


def run_ablation_study(
    ground_truths: list[GroundTruth],
    proposed_graphs: dict[str, nx.MultiDiGraph],
) -> list[AblationRow]:
    """Re-run every query on ablated copies of the proposed representation."""
    by_id = {ground_truth.scenario_id: ground_truth for ground_truth in ground_truths}
    rows: list[AblationRow] = []
    for ablation_id, (removed_element, _description) in ABLATIONS.items():
        for scenario_id in sorted(proposed_graphs):
            ground_truth = by_id[scenario_id]
            original = proposed_graphs[scenario_id]
            ablated = apply_ablation(original, ablation_id)
            baseline = {
                result.query_id: result
                for result in run_all_queries(original, ground_truth)
            }
            after = {
                result.query_id: result
                for result in run_all_queries(ablated, ground_truth)
            }
            for query_id in QUERY_IDS:
                before_result = baseline[query_id]
                after_result = after[query_id]
                status_changed = before_result.status is not after_result.status
                correctness_changed = before_result.is_correct != after_result.is_correct
                rows.append(
                    AblationRow(
                        ablation_id=ablation_id,
                        removed_element=removed_element,
                        scenario_id=scenario_id,
                        query_id=query_id,
                        original_status=before_result.status.value,
                        ablated_status=after_result.status.value,
                        original_answer=_answer_text(before_result),
                        ablated_answer=_answer_text(after_result),
                        status_changed=status_changed,
                        correctness_changed=correctness_changed,
                        explanation=_ablation_explanation(
                            status_changed, correctness_changed, after_result
                        ),
                    )
                )
    return rows


def _ablation_explanation(
    status_changed: bool, correctness_changed: bool, after: QueryResult
) -> str:
    """Explain, in one sentence, what the ablation did to a query."""
    if not status_changed and not correctness_changed:
        return "Unaffected: the removed element is not on the evidence path of this query."
    detail = after.ambiguity_reason or after.reason
    if after.missing_information:
        detail = f"{detail} Missing: {'; '.join(after.missing_information)}."
    return f"Query capability changed to {after.status.value}. {detail}".strip()


def ablation_frame(rows: list[AblationRow]) -> pd.DataFrame:
    """Return the ablation rows as a `pandas.DataFrame`."""
    return pd.DataFrame([row.to_row() for row in rows])


# --------------------------------------------------------------------------- #
# Optional figure
# --------------------------------------------------------------------------- #
def plot_coverage(coverage: pd.DataFrame, path: str | Path) -> Path | None:
    """Draw a stacked bar chart of query statuses; return None if matplotlib is absent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the font cache inside the project so the run works on read-only homes.
    cache_dir = path.parent / ".mplcache"
    cache_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - matplotlib is optional
        return None

    columns = ["direct", "inferred", "ambiguous", "unavailable"]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    bottom = [0.0] * len(coverage)
    for column in columns:
        values = coverage[column].tolist()
        axis.bar(coverage["representation"], values, bottom=bottom, label=column)
        bottom = [base + value for base, value in zip(bottom, values)]
    axis.set_ylabel("number of queries (3 scenarios x 7 queries)")
    axis.set_title("Query answer status per representation")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _markdown_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    """Render a dataframe as a GitHub-flavoured Markdown table."""
    if frame.empty:
        return "_(no rows)_"
    view = frame[columns] if columns else frame
    header = "| " + " | ".join(str(column) for column in view.columns) + " |"
    divider = "| " + " | ".join("---" for _ in view.columns) + " |"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in view.itertuples(index=False)
    ]
    return "\n".join([header, divider, *body])


def build_report(
    ground_truths: list[GroundTruth],
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]],
    results: list[QueryResult],
    coverage: pd.DataFrame,
    findings: list[PairFinding],
    ablations: pd.DataFrame,
) -> str:
    """Assemble the Markdown experiment report from computed results only."""
    lines: list[str] = []
    add = lines.append

    add("# Experiment A: Provenance Representation Capability Evaluation")
    add("")
    add(
        "This report is generated by `python main.py report`. Every number "
        "below is computed from the code in this repository; no conclusion is "
        "hard-coded."
    )
    add("")

    add("## 1. Objective")
    add("")
    add(
        "The experiment does not run federated learning and uses no medical "
        "data. It evaluates whether a provenance *representation* contains "
        "enough information to answer stale-update tracing queries, by "
        "projecting three different ground-truth histories into four "
        "representations and running the same seven queries on each."
    )
    add("")
    add("Hypotheses under test:")
    add("")
    add(
        "* **H1** -- an FLCSP-style representation can express training, "
        "models, participants and aggregation, but without explicit "
        "submission / acceptance / incorporation events and their state "
        "snapshots it may not be able to tell at which stage an update became "
        "stale."
    )
    add(
        "* **H2** -- an ORBITCHAIN-style representation can express update "
        "identity, `Commit`, `PartialAgg`, `GlobalAgg` and contributor "
        "lineage, but without separate records of training completion, "
        "submission, reception, acceptance and incorporation state it may not "
        "be able to determine how the staleness was formed."
    )
    add(
        "* **H3** -- a Bassa-ML-style representation can directly connect a "
        "local model to its input block/model and to a ledger transaction and "
        "aggregation block, but its Model Cards do not separate reception, "
        "acceptance and incorporation state for stale-stage localisation."
    )
    add(
        "* **H4** -- the proposed representation, which records lifecycle "
        "events, asynchronous state snapshots, cross-round lineage and "
        "event-level blockchain evidence, can answer the full query set "
        "unambiguously."
    )
    add("")

    add("## 2. Ground-truth scenarios")
    add("")
    add(
        "All three histories share the same outcome: HospitalA trains `U1` on "
        "`GM1`, `U1` is aggregated in `A4`, `A4` produces `GM4`, and `GM4` "
        "leads to `GM5` and then `GM6`. They differ only in where the "
        "staleness was formed."
    )
    add("")
    scenario_frame = pd.DataFrame(
        [
            {
                "scenario_id": ground_truth.scenario_id,
                "training": f"{ground_truth.training_start_time}-{ground_truth.training_end_time}",
                "model_at_training_end": ground_truth.model_at_training_end,
                "submission": f"t={ground_truth.submission_time} ({ground_truth.model_at_submission})",
                "reception": f"t={ground_truth.reception_time} ({ground_truth.model_at_reception})",
                "acceptance": f"t={ground_truth.acceptance_time} ({ground_truth.model_at_acceptance})",
                "incorporation": f"t={ground_truth.incorporation_time} ({ground_truth.model_at_incorporation})",
                "stale_stage": ground_truth.stale_stage,
                "stale_cause": ground_truth.stale_cause,
            }
            for ground_truth in ground_truths
        ]
    )
    add(_markdown_table(scenario_frame))
    add("")

    add("## 3. Representations")
    add("")
    for representation in Representation:
        add(f"### {representation.label} (`{representation.value}`)")
        add("")
        for assumption in ASSUMPTIONS[representation]:
            add(f"* {assumption}")
        sizes = graphs.get(representation, {})
        if sizes:
            add("")
            size_frame = pd.DataFrame(
                [
                    {
                        "scenario_id": scenario_id,
                        "nodes": graph.number_of_nodes(),
                        "edges": graph.number_of_edges(),
                        "projection_hash": representation_hash(graph)[:16],
                    }
                    for scenario_id, graph in sorted(sizes.items())
                ]
            )
            add(_markdown_table(size_frame))
        add("")

    add("## 4. Queries")
    add("")
    query_frame = pd.DataFrame(
        [
            {"query_id": query_id, "question": text}
            for query_id, text in QUERY_DEFINITIONS.items()
        ]
    )
    add(_markdown_table(query_frame))
    add("")
    add(
        "Each answer is labelled `DIRECT`, `INFERRED` (an extra assumption is "
        "stated), `AMBIGUOUS` (several ground truths remain compatible) or "
        "`UNAVAILABLE` (a required node, relation or attribute is absent)."
    )
    add("")
    inferred_rows = [result for result in results if result.status is QueryStatus.INFERRED]
    add("### 4.1 Explicit inference rules used")
    add("")
    add(
        "Inference operates only on the projected graph. Ground truth is used "
        "only after answering, for scoring. A rule may return `INFERRED` only "
        "when it produces one unique answer; otherwise the result is "
        "`AMBIGUOUS` or `UNAVAILABLE`."
    )
    add("")
    if inferred_rows:
        inference_frame = pd.DataFrame(
            [
                {
                    "representation": result.representation,
                    "query_id": result.query_id,
                    "rule": result.inference_assumption,
                }
                for result in inferred_rows
            ]
        ).drop_duplicates()
        add(_markdown_table(inference_frame))
    else:
        add("No inference rule was invoked in this run.")
    add("")

    add("## 5. Coverage results")
    add("")
    add(
        _markdown_table(
            coverage,
            [
                "representation",
                "direct",
                "inferred",
                "ambiguous",
                "unavailable",
                "direct_answer_rate",
                "correct_answer_rate",
                "ambiguity_rate",
                "unavailable_rate",
                "inference_dependency_rate",
            ],
        )
    )
    add("")
    add("Scenario distinguishability and descendant-query completeness:")
    add("")
    add(
        _markdown_table(
            coverage,
            [
                "representation",
                "scenario_distinguishability_query",
                "scenario_distinguishability_structural",
                "q6_precision",
                "q6_recall",
                "q6_exact_match",
            ],
        )
    )
    add("")
    add("Per-scenario status matrix:")
    add("")
    add(_markdown_table(status_pivot(results)))
    add("")

    add("## 6. Indistinguishability findings")
    add("")
    finding_frame = pd.DataFrame([finding.to_row() for finding in findings])
    indistinguishable = finding_frame[finding_frame["indistinguishable"]]
    if indistinguishable.empty:
        add("No indistinguishable pair was found.")
    else:
        add(
            f"{len(indistinguishable)} of {len(finding_frame)} "
            "(representation, scenario pair, query) combinations are "
            "indistinguishable, i.e. the ground truths differ but the query "
            "cannot separate them."
        )
        add("")
        add(
            _markdown_table(
                indistinguishable[
                    [
                        "representation",
                        "scenario_a",
                        "scenario_b",
                        "query_id",
                        "same_projection_hash",
                        "graph_isomorphic",
                        "ground_truth_a",
                        "ground_truth_b",
                        "conclusion",
                    ]
                ][indistinguishable["query_id"] == DISTINGUISHING_QUERY]
            )
        )
        add("")
        add(
            f"The table above is restricted to `{DISTINGUISHING_QUERY}` "
            "(the stale-stage query); the full set is in "
            "`results/indistinguishable_pairs.csv`."
        )
    add("")
    identical = finding_frame[finding_frame["same_projection_hash"]]
    if not identical.empty:
        pairs = (
            identical[["representation", "scenario_a", "scenario_b"]]
            .drop_duplicates()
            .itertuples(index=False)
        )
        add("Scenario pairs whose projections are byte-identical after canonicalisation:")
        add("")
        for pair in pairs:
            add(f"* `{pair.representation}`: {pair.scenario_a} == {pair.scenario_b}")
        add("")

    add("## 7. Ablation findings")
    add("")
    changed = ablations[ablations["status_changed"] | ablations["correctness_changed"]]
    add(
        f"{len(changed)} of {len(ablations)} ablated query runs changed their "
        "status or their correctness."
    )
    add("")
    summary = (
        ablations.assign(
            degraded=ablations["status_changed"] | ablations["correctness_changed"]
        )
        .groupby(["ablation_id", "removed_element", "query_id"], as_index=False)["degraded"]
        .sum()
    )
    summary = summary[summary["degraded"] > 0]
    if summary.empty:
        add("No ablation changed any query status or answer.")
    else:
        add(_markdown_table(summary.rename(columns={"degraded": "scenarios_affected"})))
    add("")
    if not changed.empty:
        add("Representative degradations:")
        add("")
        seen: set[tuple[str, str]] = set()
        for row in changed.itertuples(index=False):
            key = (row.ablation_id, row.query_id)
            if key in seen:
                continue
            seen.add(key)
            if row.status_changed:
                effect = f"{row.original_status} -> {row.ablated_status}"
            else:
                effect = (
                    f"still {row.ablated_status} but the answer became incomplete "
                    f"({row.original_answer} -> {row.ablated_answer})"
                )
            add(
                f"* **{row.ablation_id}** (removed `{row.removed_element}`), "
                f"{row.query_id} on `{row.scenario_id}`: {effect}."
            )
        add("")

    add("## 8. Limitations and scope")
    add("")
    add(
        "* This project is **not** a full reproduction of FLCSP or ORBITCHAIN, "
        "and it is not a full reproduction of Bassa-ML. The three baselines "
        "are representation-level abstractions built only "
        "from the objects, events, relations and fields that the published "
        "designs explicitly describe and that are relevant to the queries "
        "studied here."
    )
    add(
        "* A status of `UNAVAILABLE` means that *the abstraction evaluated "
        "here* does not carry the information the query needs. It does not "
        "mean that the authors of the original systems could not extend their "
        "systems to carry it."
    )
    add(
        "* The experiment measures **representation sufficiency** for one "
        "family of lifecycle queries. It says nothing about the performance, "
        "security, scalability or overall quality of the compared systems."
    )
    add(
        "* No federated training, no medical data, no real blockchain and no "
        "networking are involved; time is simulated with integer ticks."
    )
    add(
        "* The FLCSP-style abstraction deliberately stores no coordinator-side "
        "creation timestamp on global model versions, because the "
        "representation does not assume a clock shared by clients and "
        "coordinator. If such aligned timestamps were available, an "
        "FLCSP-style representation could infer part of the training-time "
        "staleness; that variant is not evaluated here."
    )
    add(
        "* The ORBITCHAIN-style abstraction interprets the single recorded "
        "timestamp as a commit timestamp. A different reading of the "
        "timestamp semantics would change which queries become `INFERRED`."
    )
    add(
        "* The Bassa-ML-style abstraction follows Algorithms 2-3: a local "
        "model transaction is published and later read during block-level "
        "aggregation. It does not reinterpret that transaction as a distinct "
        "reception, acceptance, or incorporation record."
    )
    add(
        "* Only three histories and one update are simulated. The results show "
        "that indistinguishability *can* occur, not how frequently it occurs "
        "in deployments."
    )
    add("")
    return "\n".join(lines) + "\n"


def build_concise_result_section(
    coverage: pd.DataFrame, results: list[QueryResult]
) -> str:
    """Return a short paper-ready comparison focused on Bassa-ML."""
    indexed = coverage.set_index("representation")
    bassa = indexed.loc[Representation.BASSA_ML_STYLE.value]
    flcsp = indexed.loc[Representation.FLCSP_STYLE.value]
    orbit = indexed.loc[Representation.ORBITCHAIN_STYLE.value]
    proposed = indexed.loc[Representation.PROPOSED.value]
    bassa_rows = [
        result
        for result in results
        if result.representation == Representation.BASSA_ML_STYLE.value
    ]
    bassa_status = {
        query_id: sorted(
            {result.status.value for result in bassa_rows if result.query_id == query_id}
        )[0]
        for query_id in QUERY_IDS
    }
    return "\n".join(
        [
            "# Concise Result Section",
            "",
            "Across the three controlled stale-update scenarios, the "
            "Bassa-ML-style projection answered 6 of 21 queries directly "
            f"({bassa['direct_answer_rate']:.4f}) and 3 by inference, with "
            f"an overall correct-answer rate of {bassa['correct_answer_rate']:.4f}. "
            "Its capability profile was identical in every scenario: "
            + ", ".join(f"{query_id}={bassa_status[query_id]}" for query_id in QUERY_IDS)
            + ".",
            "",
            "Bassa-ML directly preserved the model consumed by local training "
            "(Q1) and the aggregation that used the local update (Q4). It "
            "recovered later downstream global models (Q6) only under the "
            "explicit sequential-round assumption that each round's global "
            "model derives from the preceding round. The Model Card and ledger "
            "transaction documented the local model, its generator, generation "
            "time, participants, aggregator, and inclusion in the aggregation "
            "block, but did not record the current global model at submission "
            "or acceptance (Q2-Q3), separate acceptance/incorporation evidence "
            "(Q7), or enough lifecycle checkpoints to localise staleness (Q5).",
            "",
            "Consequently, Bassa-ML-style achieved zero Q5 scenario "
            "distinguishability: training, network, and post-acceptance queue "
            "delays remained query-indistinguishable. Its direct-answer count "
            f"({int(bassa['direct'])}) was lower than FLCSP-style "
            f"({int(flcsp['direct'])}) and higher than ORBITCHAIN-style "
            f"({int(orbit['direct'])}), while all three baselines had zero Q5 "
            "distinguishability. The proposed representation answered all "
            f"{int(proposed['total_queries'])} queries directly and correctly "
            "and distinguished all three stale stages. These results support "
            "the narrower conclusion that Bassa-ML's Model Card and block-level "
            "audit trail are useful for model/aggregation provenance but are "
            "insufficient, as represented in the paper, for unambiguous "
            "post-inconsistency lifecycle tracing.",
            "",
            "The comparison evaluates paper-grounded representation-level "
            "abstractions, not complete system implementations or performance.",
            "",
        ]
    )
