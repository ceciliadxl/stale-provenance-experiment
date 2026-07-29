# Experiment A: Stale-Update Provenance (Representation Evaluation)

Post-hoc tracing of **stale FL updates** via provenance **representations** (not FL training).

## Technical scope

**Pipeline:** synthetic ground truth → three graph projections → shared query engine (Q1–Q7) → indistinguishability + ablation → CSV/report.

**Stack:** Python 3.11+, NetworkX (`MultiDiGraph`), pandas, pytest, matplotlib (optional). JSON/JSONL on disk.

**Not used:** PyTorch, TensorFlow, FL frameworks, real datasets, Neo4j, real blockchain, networking/multiprocess. Time = integer ticks; TX/block IDs are simulated strings.

**Data:** three hand-built scenarios in `data/ground_truth/` (`src/scenarios.py`); nine projected graphs in `data/generated/`.

**Representations** (same ground truth, different projections):

| | Module |
| --- | --- |
| FLCSP-style | `src/projections/flcsp_projection.py` |
| ORBITCHAIN-style | `src/projections/orbitchain_projection.py` |
| Proposed (lifecycle + state snapshots + cross-round lineage + event↔TX↔block) | `src/projections/proposed_projection.py` |

**Core code:** `src/query_engine.py` (answers: DIRECT / INFERRED / AMBIGUOUS / UNAVAILABLE), `src/indistinguishability.py`, `src/evaluator.py`, CLI `main.py`.

**Tests:** 33 pytest cases in `tests/`.

## Run

```bash
pip install -r requirements.txt
python main.py all
python -m pytest -q
```

Outputs: `results/query_results.csv`, `query_coverage.csv`, `indistinguishable_pairs.csv`, `ablation_results.csv`, `experiment_report.md`.

## Layout

```
data/{ground_truth,generated}/   src/{schemas,scenarios,graph_builder,query_engine,
                                   indistinguishability,evaluator,projections/}
main.py  tests/  results/  tools/view_graph.py
```

Baselines are **paper-inspired abstractions**, not full FLCSP/ORBITCHAIN reimplementations.
