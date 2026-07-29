"""Inspect and draw the projected provenance graphs.

The generated graphs are stored as JSON under ``data/generated/<representation>/``.
This helper offers two ways of looking at them:

``--text``
    A readable listing: nodes grouped by category, the lifecycle chain of the
    update, the observed model state at every checkpoint, and the on-chain
    evidence. This is the view to use when checking *what a representation
    knows*.

``--draw``
    A PNG diagram. The horizontal axis is the simulated clock, so a node's
    position shows *when* it happened; the vertical axis groups nodes into lanes
    by category. Missing lanes are exactly the information a representation
    dropped.

Usage::

    python tools/view_graph.py --text proposed queue_delay
    python tools/view_graph.py --draw proposed queue_delay
    python tools/view_graph.py --draw --all
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx  # noqa: E402

from src.graph_builder import load_graph  # noqa: E402
from src.scenarios import SCENARIO_IDS  # noqa: E402
from src.schemas import CHECKPOINT_ORDER, Relation, Representation, Subtype  # noqa: E402

GENERATED_DIR = PROJECT_ROOT / "data" / "generated"
FIGURE_DIR = PROJECT_ROOT / "results" / "graphs"

#: Vertical lane of each node category, plus its colour and how many sub-rows
#: the lane may use when several nodes fall on nearly the same clock value.
LANES: dict[str, tuple[float, str, str, int]] = {
    "Agent": (13.0, "#9c6ade", "Agent", 2),
    "ModelStateSnapshot": (10.0, "#e8a33d", "ModelStateSnapshot", 3),
    "Activity": (6.5, "#3d7ee8", "Activity", 5),
    "LocalUpdate": (4.0, "#2fb87b", "LocalUpdate", 1),
    "GlobalModelVersion": (2.0, "#1f9d55", "GlobalModelVersion", 1),
    "Transaction": (-0.5, "#c94f4f", "Transaction", 3),
    "Block": (-3.0, "#7a4a2f", "Block", 2),
}

#: Label abbreviations that keep the diagram legible.
LABEL_SHORTENINGS: list[tuple[str, str]] = [
    ("BlockchainRecording_", "Rec:"),
    ("GlobalModelGeneration_", "GMGen_"),
    ("UpdateGeneration_", "Generation_"),
    ("UpdateSubmission_", "Submission_"),
    ("UpdateReception_", "Reception_"),
    ("UpdateAcceptance_", "Acceptance_"),
    ("UpdateIncorporation_", "Incorporation_"),
    ("LocalTraining_", "Training_"),
    ("Aggregation_", "Agg_"),
    ("_U1", ""),
]


def short_label(node: str, data: dict[str, Any]) -> str:
    """Return a compact label for one node."""
    if data.get("subtype") == Subtype.MODEL_STATE_SNAPSHOT.value:
        return f"{data.get('phase')}={data.get('observed_model')}"
    label = node
    for long, short in LABEL_SHORTENINGS:
        label = label.replace(long, short)
    return label

#: Order in which lifecycle activities are laid out when they carry no timestamp.
FALLBACK_ORDER: list[str] = [
    Subtype.LOCAL_TRAINING.value,
    Subtype.UPDATE_GENERATION.value,
    Subtype.UPDATE_SUBMISSION.value,
    Subtype.COMMIT.value,
    Subtype.UPDATE_RECEPTION.value,
    Subtype.UPDATE_ACCEPTANCE.value,
    Subtype.UPDATE_INCORPORATION.value,
    Subtype.PARTIAL_AGG.value,
    Subtype.AGGREGATION.value,
    Subtype.GLOBAL_AGG.value,
    Subtype.GLOBAL_MODEL_GENERATION.value,
    Subtype.DISTRIBUTE.value,
]


def graph_path(representation: str, scenario_id: str) -> Path:
    """Return the JSON path of one projected graph."""
    return GENERATED_DIR / representation / f"{scenario_id}.json"


def lane_of(data: dict[str, Any]) -> str:
    """Return the lane key of a node, falling back to its PROV category."""
    subtype = data.get("subtype", "")
    if subtype in LANES:
        return subtype
    return data.get("node_type", "Activity")


# --------------------------------------------------------------------------- #
# Text view
# --------------------------------------------------------------------------- #
def show_text(graph: nx.MultiDiGraph) -> None:
    """Print a readable summary of one projected graph."""
    representation = graph.graph.get("representation")
    scenario_id = graph.graph.get("scenario_id")
    print("=" * 78)
    print(f"{representation}  /  {scenario_id}")
    print(f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print("=" * 78)

    print("\n--- NODES BY CATEGORY " + "-" * 55)
    by_lane: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for node, data in graph.nodes(data=True):
        by_lane.setdefault(lane_of(data), []).append((node, data))
    for lane in LANES:
        entries = sorted(by_lane.get(lane, []), key=lambda item: item[0])
        if not entries:
            print(f"{lane:22s} (none)")
            continue
        labels = []
        for node, data in entries:
            stamp = data.get("timestamp")
            labels.append(f"{node}@t{stamp}" if stamp is not None else node)
        print(f"{lane:22s} {', '.join(labels)}")

    print("\n--- OBSERVED GLOBAL MODEL PER CHECKPOINT " + "-" * 36)
    states = {
        data["phase"]: data["observed_model"]
        for _, data in graph.nodes(data=True)
        if data.get("subtype") == Subtype.MODEL_STATE_SNAPSHOT.value
    }
    for phase in [*CHECKPOINT_ORDER, "aggregation", "commit"]:
        marker = states.get(phase)
        print(f"  {phase:18s} {marker if marker else '-- not recorded --'}")

    print("\n--- LIFECYCLE CHAIN (wasInformedBy) " + "-" * 41)
    chain = [
        (source, target)
        for source, target, data in graph.edges(data=True)
        if data.get("relation") == Relation.WAS_INFORMED_BY.value
    ]
    if chain:
        for source, target in sorted(chain):
            print(f"  {source:34s} wasInformedBy  {target}")
    else:
        print("  (no lifecycle chain recorded)")

    print("\n--- ON-CHAIN EVIDENCE " + "-" * 55)
    evidence = [
        (source, target)
        for source, target, data in graph.edges(data=True)
        if data.get("relation") == Relation.RECORDED_IN.value
    ]
    if evidence:
        for activity, transaction in sorted(evidence):
            blocks = [
                block
                for _, block, data in graph.out_edges(transaction, data=True)
                if data.get("relation") == Relation.INCLUDED_IN.value
            ]
            print(f"  {activity:34s} -> {transaction:14s} -> {blocks[0] if blocks else '?'}")
    else:
        print("  (no transaction or block recorded)")

    print("\n--- GLOBAL MODEL DERIVATION " + "-" * 49)
    derivation = [
        (source, target)
        for source, target, data in graph.edges(data=True)
        if data.get("relation") == Relation.WAS_DERIVED_FROM.value
    ]
    if derivation:
        for source, target in sorted(derivation):
            print(f"  {source} wasDerivedFrom {target}")
    else:
        print("  (no cross-round derivation recorded)")
    print()


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def compute_positions(
    graph: nx.MultiDiGraph, x_mode: str = "rank"
) -> tuple[dict[str, tuple[float, float]], list[float], list[str]]:
    """Place nodes with the lifecycle order on x and category lanes on y.

    Nodes without a timestamp inherit one from the neighbour they are attached
    to (a transaction from the event that recorded it, a global model from its
    round index), so the horizontal axis stays interpretable as time.

    With ``x_mode="time"`` the axis is the raw simulated clock, which makes a
    long delay visible as a wide gap. With ``x_mode="rank"`` consecutive
    distinct timestamps are spaced evenly, which keeps dense regions readable.
    Returns the positions together with the tick locations and labels.
    """
    times: dict[str, float] = {}
    for node, data in graph.nodes(data=True):
        stamp = data.get("timestamp")
        if isinstance(stamp, (int, float)):
            times[node] = float(stamp)
    # Only genuinely recorded timestamps become axis ticks; values interpolated
    # for untimed nodes (agents, transactions) must not invent a clock reading.
    recorded = set(times.values())

    # Global models without a timestamp: spread them by round index.
    round_times = {
        data.get("round"): times[node]
        for node, data in graph.nodes(data=True)
        if node in times and data.get("subtype") == Subtype.GLOBAL_MODEL_VERSION.value
    }
    for node, data in graph.nodes(data=True):
        if node in times or data.get("subtype") != Subtype.GLOBAL_MODEL_VERSION.value:
            continue
        round_index = data.get("round")
        times[node] = float(
            round_times.get(round_index, (round_index - 1) * 10 if round_index else 0)
        )

    # Lifecycle activities without a timestamp: use the canonical order.
    span = max(times.values()) if times else 10.0
    for node, data in graph.nodes(data=True):
        if node in times:
            continue
        subtype = data.get("subtype", "")
        if subtype in FALLBACK_ORDER:
            index = FALLBACK_ORDER.index(subtype)
            times[node] = span * (index + 1) / (len(FALLBACK_ORDER) + 1)

    # Everything else (transactions, blocks, agents): inherit from a neighbour.
    for _ in range(4):
        for node in graph.nodes:
            if node in times:
                continue
            neighbours = [
                other
                for other in list(graph.predecessors(node)) + list(graph.successors(node))
                if other in times
            ]
            if neighbours:
                times[node] = sum(times[other] for other in neighbours) / len(neighbours)
    for node in graph.nodes:
        times.setdefault(node, 0.0)

    clock = dict(times)
    unique = sorted(set(clock.values()))
    labelled = sorted(recorded)
    if x_mode == "rank":
        ranks = {value: float(index) for index, value in enumerate(unique)}
        times = {node: ranks[value] for node, value in clock.items()}
        ticks = [ranks[value] for value in labelled]
    else:
        ticks = list(labelled)
    tick_labels = [f"t{value:g}" for value in labelled]

    # Pack nodes that landed on nearly the same clock value into sub-rows, so
    # that neither the markers nor their labels overlap.
    span = (max(times.values()) - min(times.values())) or 1.0
    min_gap = span * 0.075
    positions: dict[str, tuple[float, float]] = {}
    per_lane: dict[str, list[str]] = {}
    for node, data in graph.nodes(data=True):
        per_lane.setdefault(lane_of(data), []).append(node)

    for lane, nodes in per_lane.items():
        base_y, _colour, _label, rows = LANES.get(lane, (6.5, "#888888", lane, 3))
        occupied: list[float] = [float("-inf")] * rows
        for node in sorted(nodes, key=lambda item: times[item]):
            x = times[node]
            row = min(range(rows), key=lambda index: occupied[index])
            for index in range(rows):
                if x - occupied[index] >= min_gap:
                    row = index
                    break
            occupied[row] = x
            offset = (row - (rows - 1) / 2) * 1.15
            positions[node] = (x, base_y + offset)
    return positions, ticks, tick_labels


def draw(graph: nx.MultiDiGraph, path: Path, x_mode: str = "rank") -> Path | None:
    """Draw one projected graph to `path` and return it."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / ".mplcache"))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; use --text instead")
        return None

    positions, ticks, tick_labels = compute_positions(graph, x_mode)
    figure, axis = plt.subplots(figsize=(18, 10))

    for lane, (base_y, _colour, label, _rows) in LANES.items():
        axis.axhline(base_y, color="#f2f2f2", zorder=0, linewidth=34)
        axis.text(
            -0.012,
            base_y,
            label,
            transform=axis.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=9,
            color="#555555",
        )

    # Faint guide lines mark the checkpoints, so a horizontal gap is visible as
    # elapsed time rather than as empty space.
    for node, data in graph.nodes(data=True):
        if data.get("subtype") == Subtype.MODEL_STATE_SNAPSHOT.value:
            axis.axvline(positions[node][0], color="#f6e2c0", zorder=0, linewidth=1)

    for source, target, data in graph.edges(data=True):
        x1, y1 = positions[source]
        x2, y2 = positions[target]
        relation = data.get("relation", "")
        faint = relation in {"hadContributor", "wasAssociatedWith"}
        axis.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#d8d8d8" if faint else "#a8b4c4",
                "linewidth": 0.7,
                "linestyle": "dotted" if faint else "solid",
                "shrinkA": 10,
                "shrinkB": 10,
                "connectionstyle": "arc3,rad=0.1",
            },
            zorder=1,
        )
        # Only label the edges that are long enough to carry readable text.
        if not faint and (abs(x2 - x1) > 0.9 or abs(y2 - y1) > 1.6):
            axis.text(
                x1 * 0.62 + x2 * 0.38,
                y1 * 0.62 + y2 * 0.38,
                relation,
                fontsize=5.4,
                color="#98a4b4",
                ha="center",
                va="center",
                zorder=2,
            )

    for node, data in graph.nodes(data=True):
        x, y = positions[node]
        lane = lane_of(data)
        colour = LANES.get(lane, (6.5, "#888888", lane, 3))[1]
        marker = {"Activity": "s", "Agent": "^"}.get(data.get("node_type"), "o")
        axis.scatter([x], [y], s=150, c=colour, marker=marker, zorder=3,
                     edgecolors="white", linewidths=1.1)
        axis.text(
            x,
            y + 0.34,
            short_label(node, data),
            fontsize=7,
            ha="center",
            va="bottom",
            zorder=4,
        )

    axis.set_xlabel(
        "simulated clock"
        if x_mode == "time"
        else "lifecycle order (distinct timestamps, evenly spaced)"
    )
    axis.set_title(
        f"{graph.graph.get('representation')}  /  {graph.graph.get('scenario_id')}   "
        f"({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges)"
    )
    axis.set_xticks(ticks)
    axis.set_xticklabels(tick_labels, fontsize=8)
    axis.set_yticks([])
    for spine in ("top", "right", "left"):
        axis.spines[spine].set_visible(False)
    axis.legend(
        handles=[
            mpatches.Patch(color=colour, label=label)
            for _, (_, colour, label, _rows) in LANES.items()
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=7,
        frameon=False,
        fontsize=8,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """Show or draw the requested projected graphs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "representation",
        nargs="?",
        choices=[item.value for item in Representation],
        help="which representation to inspect",
    )
    parser.add_argument(
        "scenario", nargs="?", choices=SCENARIO_IDS, help="which history to inspect"
    )
    parser.add_argument("--text", action="store_true", help="print a readable listing")
    parser.add_argument("--draw", action="store_true", help="write a PNG diagram")
    parser.add_argument("--all", action="store_true", help="process all nine graphs")
    parser.add_argument(
        "--x",
        choices=["rank", "time"],
        default="rank",
        help=(
            "horizontal axis: 'rank' spaces distinct timestamps evenly (readable), "
            "'time' uses the raw clock so delays show up as wide gaps"
        ),
    )
    arguments = parser.parse_args(argv)

    if arguments.all:
        targets = [
            (representation.value, scenario_id)
            for representation in Representation
            for scenario_id in SCENARIO_IDS
        ]
    elif arguments.representation and arguments.scenario:
        targets = [(arguments.representation, arguments.scenario)]
    else:
        parser.error("give a representation and a scenario, or use --all")

    if not arguments.text and not arguments.draw:
        arguments.text = True

    for representation, scenario_id in targets:
        path = graph_path(representation, scenario_id)
        if not path.exists():
            print(f"missing {path}; run `python main.py generate` first")
            continue
        graph = load_graph(path)
        if arguments.text:
            show_text(graph)
        if arguments.draw:
            suffix = "" if arguments.x == "rank" else "__timeaxis"
            output = draw(
                graph,
                FIGURE_DIR / f"{representation}__{scenario_id}{suffix}.png",
                arguments.x,
            )
            if output is not None:
                print(f"wrote {output.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
