# Stale-Update Provenance: Experiments A, B and D

Post-hoc tracing of **stale FL updates** via provenance **representations** (not FL training).

Experiment A is the controlled representation evaluation described below.
Experiment B is a runtime validation with real PyTorch/MNIST local training,
FedAvg, localhost HTTP upload, a coordinator queue, automatic provenance
capture, and a hash-chained simulated ledger.

## Technical scope

**Pipeline:** synthetic ground truth → four graph projections → shared query engine (Q1–Q7) → indistinguishability + ablation → CSV/report.

**Stack:** Python 3.11+, NetworkX (`MultiDiGraph`), pandas, pytest, matplotlib (optional). JSON/JSONL on disk.

**Experiment A does not use:** PyTorch, real datasets, real blockchain or networking. Time = integer ticks.

**Data:** three hand-built scenarios in `data/ground_truth/` (`src/scenarios.py`); twelve projected graphs in `data/generated/`.

**Representations** (same ground truth, different projections):

| | Module |
| --- | --- |
| FLCSP-style | `src/projections/flcsp_projection.py` |
| ORBITCHAIN-style | `src/projections/orbitchain_projection.py` |
| Bassa-ML-style | `src/projections/bassa_ml_projection.py` |
| Proposed (lifecycle + state snapshots + cross-round lineage + event↔TX↔block) | `src/projections/proposed_projection.py` |

**Core code:** `src/query_engine.py` (answers: DIRECT / INFERRED / AMBIGUOUS / UNAVAILABLE), `src/indistinguishability.py`, `src/evaluator.py`, CLI `main.py`.

Experiment C is the free-asynchronous Docker evaluation. It uses four client
containers with heterogeneous CPU, data and Linux network profiles. No client,
update, stale stage or sleep duration is preassigned.

## Run

```bash
pip install -r requirements.txt
python main.py all
python -m experiment_b.distributed_main
python -m experiment_c.repeat_docker
python -m experiment_c.evaluate_provenance
python -m pytest -q
```

Outputs: `results/query_results.csv`, `query_coverage.csv`, `indistinguishable_pairs.csv`, `ablation_results.csv`, `inference_rules.csv`, `experiment_report.md`, `concise_result_section.md`.

Experiment B is under `experiment_b/`, with results in
`experiment_b/distributed_results/`.

- `runtime_query_results.csv`: FLCSP, ORBITCHAIN, Bassa-ML and proposed Q1-Q7 results;
- `runtime_stale_stage_derivation.csv`: checkpoint models used to derive truth;
- `runtime_metrics.csv`: runtime, capture, ledger, storage and latency metrics;
- `runtime_report.md`: concise runtime result report;
- one folder per scenario containing the independent execution log, captured
  provenance events, ledger, ground truth and all four graphs.

## Layout

```
data/{ground_truth,generated}/   src/{schemas,scenarios,graph_builder,query_engine,
                                   indistinguishability,evaluator,projections/}
main.py  experiment_b/  experiment_c/  tests/  results/
tools/view_graph.py
```

Baselines are **paper-inspired abstractions**, not full FLCSP/ORBITCHAIN/Bassa-ML reimplementations.
