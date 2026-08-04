"""Representation projections of the shared ground truth.

Every projection consumes the same `GroundTruth` object and emits a
`networkx.MultiDiGraph`.  The paper-specific modelling assumptions of each
representation are documented at the top of the corresponding module and are
exposed through its ``ASSUMPTIONS`` list.
"""

from __future__ import annotations

from typing import Callable

import networkx as nx

from ..schemas import GroundTruth, Representation
from . import bassa_ml_projection, flcsp_projection, orbitchain_projection, proposed_projection

#: Mapping from representation to its builder function.
PROJECTIONS: dict[Representation, Callable[[GroundTruth], nx.MultiDiGraph]] = {
    Representation.FLCSP_STYLE: flcsp_projection.build,
    Representation.ORBITCHAIN_STYLE: orbitchain_projection.build,
    Representation.BASSA_ML_STYLE: bassa_ml_projection.build,
    Representation.PROPOSED: proposed_projection.build,
}

#: Mapping from representation to its documented modelling assumptions.
ASSUMPTIONS: dict[Representation, list[str]] = {
    Representation.FLCSP_STYLE: flcsp_projection.ASSUMPTIONS,
    Representation.ORBITCHAIN_STYLE: orbitchain_projection.ASSUMPTIONS,
    Representation.BASSA_ML_STYLE: bassa_ml_projection.ASSUMPTIONS,
    Representation.PROPOSED: proposed_projection.ASSUMPTIONS,
}


def project(
    ground_truth: GroundTruth, representation: Representation
) -> nx.MultiDiGraph:
    """Project `ground_truth` into the graph of the given `representation`."""
    return PROJECTIONS[representation](ground_truth)


def project_all(ground_truth: GroundTruth) -> dict[Representation, nx.MultiDiGraph]:
    """Project `ground_truth` into all three representations."""
    return {
        representation: builder(ground_truth)
        for representation, builder in PROJECTIONS.items()
    }


__all__ = [
    "ASSUMPTIONS",
    "PROJECTIONS",
    "bassa_ml_projection",
    "flcsp_projection",
    "orbitchain_projection",
    "project",
    "project_all",
    "proposed_projection",
]
