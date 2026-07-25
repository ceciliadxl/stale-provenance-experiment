"""Shared pytest fixtures.

Living at the project root, this file also puts the root on ``sys.path`` so
that the tests can ``import src`` and ``import main`` without installation.
"""

from __future__ import annotations

import networkx as nx
import pytest

from src import scenarios
from src.projections import project_all
from src.schemas import GroundTruth, Representation


@pytest.fixture(scope="session")
def ground_truths() -> list[GroundTruth]:
    """Return the three ground-truth histories."""
    return scenarios.build_all()


@pytest.fixture(scope="session")
def ground_truth_by_id(ground_truths: list[GroundTruth]) -> dict[str, GroundTruth]:
    """Return the ground-truth histories indexed by scenario id."""
    return {item.scenario_id: item for item in ground_truths}


@pytest.fixture(scope="session")
def graphs(
    ground_truths: list[GroundTruth],
) -> dict[Representation, dict[str, nx.MultiDiGraph]]:
    """Return ``{representation: {scenario id: graph}}`` for all projections."""
    result: dict[Representation, dict[str, nx.MultiDiGraph]] = {
        representation: {} for representation in Representation
    }
    for ground_truth in ground_truths:
        for representation, graph in project_all(ground_truth).items():
            result[representation][ground_truth.scenario_id] = graph
    return result
