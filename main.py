"""Command line entry point for Experiment A.

Usage::

    python main.py generate   # build the ground truths and the three projections
    python main.py query      # run Q1..Q7 on every projection
    python main.py compare    # run the indistinguishability comparison
    python main.py ablate     # run the ablation study on the proposed graph
    python main.py report     # write the CSV files and the Markdown report
    python main.py all        # run the whole pipeline in order
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

from src import scenarios
from src.evaluator import (
    ablation_frame,
    build_concise_result_section,
    build_report,
    coverage_frame,
    plot_coverage,
    results_to_frame,
    run_ablation_study,
    run_query_matrix,
)
from src.graph_builder import graph_summary, load_graph, save_graph
from src.indistinguishability import compare_all
from src.projections import project_all
from src.schemas import GroundTruth, QueryStatus, Representation

PROJECT_ROOT = Path(__file__).resolve().parent
GROUND_TRUTH_DIR = PROJECT_ROOT / "data" / "ground_truth"
GENERATED_DIR = PROJECT_ROOT / "data" / "generated"
RESULTS_DIR = PROJECT_ROOT / "results"


# --------------------------------------------------------------------------- #
# Pipeline stages
# --------------------------------------------------------------------------- #
def generate(verbose: bool = True) -> dict[Representation, dict[str, nx.MultiDiGraph]]:
    """Write the three ground-truth histories and all representation projections."""
    scenarios.write_all(GROUND_TRUTH_DIR)
    ground_truths = scenarios.load_all(GROUND_TRUTH_DIR)

    graphs: dict[Representation, dict[str, nx.MultiDiGraph]] = {
        representation: {} for representation in Representation
    }
    index_path = GENERATED_DIR / "index.jsonl"
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as index:
        for ground_truth in ground_truths:
            for representation, graph in project_all(ground_truth).items():
                graphs[representation][ground_truth.scenario_id] = graph
                path = (
                    GENERATED_DIR
                    / representation.value
                    / f"{ground_truth.scenario_id}.json"
                )
                save_graph(graph, path)
                index.write(
                    json.dumps(graph_summary(graph), ensure_ascii=False) + "\n"
                )

    if verbose:
        print(f"[generate] {len(ground_truths)} ground-truth histories -> {GROUND_TRUTH_DIR}")
        for representation in Representation:
            sizes = ", ".join(
                f"{scenario}: {graph.number_of_nodes()}n/{graph.number_of_edges()}e"
                for scenario, graph in sorted(graphs[representation].items())
            )
            print(f"[generate] {representation.value:18s} {sizes}")
    return graphs


def load_generated() -> tuple[
    list[GroundTruth], dict[Representation, dict[str, nx.MultiDiGraph]]
]:
    """Load the ground truths and projections, generating them when missing."""
    missing = not (GROUND_TRUTH_DIR / "training_delay.json").exists()
    if missing:
        generate(verbose=False)
    ground_truths = scenarios.load_all(GROUND_TRUTH_DIR)
    graphs: dict[Representation, dict[str, nx.MultiDiGraph]] = {}
    for representation in Representation:
        graphs[representation] = {}
        for scenario_id in scenarios.SCENARIO_IDS:
            path = GENERATED_DIR / representation.value / f"{scenario_id}.json"
            if not path.exists():
                generate(verbose=False)
            graphs[representation][scenario_id] = load_graph(path)
    return ground_truths, graphs


def query(verbose: bool = True) -> pd.DataFrame:
    """Run every query on every projection and return the result table."""
    ground_truths, graphs = load_generated()
    results = run_query_matrix(ground_truths, graphs)
    frame = results_to_frame(results)
    if verbose:
        print(f"[query] {len(frame)} query runs")
        counts = frame.groupby(["representation", "status"]).size().unstack(fill_value=0)
        print(counts.to_string())
    return frame


def compare(verbose: bool = True) -> pd.DataFrame:
    """Run the pairwise indistinguishability comparison."""
    ground_truths, graphs = load_generated()
    findings = compare_all(ground_truths, graphs)
    frame = pd.DataFrame([finding.to_row() for finding in findings])
    if verbose:
        hidden = frame[frame["indistinguishable"]]
        print(f"[compare] {len(hidden)} indistinguishable (pair, query) combinations")
        for row in hidden[hidden["query_id"] == "Q5"].itertuples(index=False):
            print(
                f"[compare] {row.representation:18s} {row.scenario_a} vs "
                f"{row.scenario_b}: {row.conclusion}"
            )
    return frame


def ablate(verbose: bool = True) -> pd.DataFrame:
    """Run the ablation study on the proposed representation."""
    ground_truths, graphs = load_generated()
    rows = run_ablation_study(ground_truths, graphs[Representation.PROPOSED])
    frame = ablation_frame(rows)
    if verbose:
        degraded = frame[frame["status_changed"]]
        print(f"[ablate] {len(degraded)} of {len(frame)} query runs changed status")
        for key, group in degraded.groupby(["ablation_id", "query_id"]):
            statuses = sorted(set(group["ablated_status"]))
            print(f"[ablate] {key[0]} {key[1]}: -> {', '.join(statuses)}")
    return frame


def report(verbose: bool = True) -> dict[str, Path]:
    """Write every CSV file plus the Markdown report and return their paths."""
    ground_truths, graphs = load_generated()
    results = run_query_matrix(ground_truths, graphs)
    findings = compare_all(ground_truths, graphs)
    ablation_rows = run_ablation_study(ground_truths, graphs[Representation.PROPOSED])

    query_results = results_to_frame(results)
    coverage = coverage_frame(results, findings, graphs)
    pairs = pd.DataFrame([finding.to_row() for finding in findings])
    ablations = ablation_frame(ablation_rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "query_results": RESULTS_DIR / "query_results.csv",
        "query_coverage": RESULTS_DIR / "query_coverage.csv",
        "indistinguishable_pairs": RESULTS_DIR / "indistinguishable_pairs.csv",
        "ablation_results": RESULTS_DIR / "ablation_results.csv",
        "experiment_report": RESULTS_DIR / "experiment_report.md",
        "inference_rules": RESULTS_DIR / "inference_rules.csv",
        "concise_results": RESULTS_DIR / "concise_result_section.md",
    }
    query_results.to_csv(paths["query_results"], index=False)
    coverage.to_csv(paths["query_coverage"], index=False)
    pairs.to_csv(paths["indistinguishable_pairs"], index=False)
    ablations.to_csv(paths["ablation_results"], index=False)
    inference_columns = [
        "representation", "scenario_id", "query_id", "answer",
        "inference_assumption", "reason", "is_correct",
    ]
    query_results.loc[
        query_results["status"] == QueryStatus.INFERRED.value, inference_columns
    ].to_csv(paths["inference_rules"], index=False)

    markdown = build_report(
        ground_truths, graphs, results, coverage, findings, ablations
    )
    paths["experiment_report"].write_text(markdown, encoding="utf-8")
    paths["concise_results"].write_text(
        build_concise_result_section(coverage, results), encoding="utf-8"
    )

    figure = plot_coverage(coverage, RESULTS_DIR / "query_coverage.png")
    if figure is not None:
        paths["coverage_figure"] = figure

    if verbose:
        for name, path in paths.items():
            print(f"[report] {name:24s} {path.relative_to(PROJECT_ROOT)}")
    return paths


def run_all() -> dict[str, Path]:
    """Run the whole pipeline and print a short console summary."""
    generate()
    query()
    compare()
    ablate()
    paths = report()
    _print_summary()
    return paths


def _print_summary() -> None:
    """Print the headline numbers of the experiment to stdout."""
    coverage = pd.read_csv(RESULTS_DIR / "query_coverage.csv")
    results = pd.read_csv(RESULTS_DIR / "query_results.csv")
    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(
        coverage[
            [
                "representation",
                "direct",
                "inferred",
                "ambiguous",
                "unavailable",
                "correct_answer_rate",
                "scenario_distinguishability_query",
            ]
        ].to_string(index=False)
    )
    print()
    pivot = results.pivot_table(
        index=["representation", "scenario_id"],
        columns="query_id",
        values="status",
        aggfunc="first",
    )
    print(pivot.to_string())
    print()
    unanswered = results[results["status"].isin([QueryStatus.AMBIGUOUS.value, QueryStatus.UNAVAILABLE.value])]
    print(f"Queries that cannot be answered at all: {len(unanswered)} / {len(results)}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Experiment A: provenance representation capability evaluation for "
            "stale federated-learning updates."
        ),
    )
    parser.add_argument(
        "command",
        choices=["generate", "query", "compare", "ablate", "report", "all"],
        help="pipeline stage to run",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the requested pipeline stage."""
    arguments = build_parser().parse_args(argv)
    if arguments.command == "generate":
        generate()
    elif arguments.command == "query":
        query()
    elif arguments.command == "compare":
        compare()
    elif arguments.command == "ablate":
        ablate()
    elif arguments.command == "report":
        report()
    else:
        run_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
