"""Experiment A: provenance representation capability evaluation.

The package is organised as follows:

``schemas``            ground-truth schema, graph vocabulary, result schema
``scenarios``          the three ground-truth histories
``graph_builder``      graph construction, traversal and (de)serialisation
``projections``        FLCSP-style / ORBITCHAIN-style / Proposed projections
``query_engine``       the seven tracing queries and their status logic
``indistinguishability`` canonicalisation, hashing and pairwise comparison
``evaluator``          metrics, ablation study and report generation
"""

from __future__ import annotations

__all__ = [
    "evaluator",
    "graph_builder",
    "indistinguishability",
    "projections",
    "query_engine",
    "scenarios",
    "schemas",
]

__version__ = "1.0.0"
