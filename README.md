# Experiment A: Provenance Representation Capability Evaluation

**For advisor / implementation review (中文):** [docs/IMPLEMENTATION_CN.md](docs/IMPLEMENTATION_CN.md)  
**GitHub upload steps:** [docs/GITHUB.md](docs/GITHUB.md)

This project evaluates whether a federated-learning **provenance
representation** carries enough information to trace a *stale update* through
its lifecycle. It runs no federated training, uses no medical data, no real
blockchain and no networking: time is simulated with integer ticks and the only
object of study is the recorded provenance itself.

The experiment builds three ground-truth histories that end in exactly the same
observable outcome but become stale for three different reasons, projects each
history into three representations, and asks the same seven tracing queries of
every projection.

```
                     one shared ground truth per scenario
                                    |
        +---------------------------+---------------------------+
        |                           |                           |
FLCSP-style projection    ORBITCHAIN-style projection    Proposed projection
        |                           |                           |
        +---------------------------+---------------------------+
                                    |
                     Q1..Q7  ->  DIRECT / INFERRED / AMBIGUOUS / UNAVAILABLE
                                    |
              indistinguishability analysis  +  ablation study
```

## Scope disclaimer

This project is **not** a reproduction of FLCSP or of ORBITCHAIN. The two
baselines are *representation-level abstractions* built only from the objects,
events, relations and fields that the published designs explicitly describe and
that are relevant to the queries studied here. Throughout the code and the
generated report the three abstractions are consistently called:

* **FLCSP-style representation**
* **ORBITCHAIN-style representation**
* **Proposed representation**

A query status of `UNAVAILABLE` means that *the abstraction evaluated here* does
not carry the information the query needs. It does not mean that the authors of
the original systems could not extend their systems to carry it. What is being
measured is **representation sufficiency for one family of lifecycle queries**,
not the overall quality of any system.

## Installation

Python 3.11 or newer is required.

```bash
cd stale_provenance_experiment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
python main.py generate   # build the 3 ground truths and the 3 projections
python main.py query      # run Q1..Q7 on every projection
python main.py compare    # pairwise indistinguishability analysis
python main.py ablate     # ablation study on the proposed representation
python main.py report     # write every CSV and results/experiment_report.md
python main.py all        # run the whole pipeline and print a summary
```

Tests:

```bash
python -m pytest -q
```

Everything is deterministic: the same command always produces the same files.

## The three ground-truth histories

All three share the outcome *HospitalA trains `U1` on `GM1` -> `U1` is
aggregated in `A4` -> `A4` produces `GM4` -> `GM4` leads to `GM5` -> `GM5` leads
to `GM6`*. The coordinator-side timeline is also shared: `GM1` at t=0, `GM2` at
t=10, `GM3` at t=20, `GM4` at t=32, `GM5` at t=40, `GM6` at t=50.

| scenario | training | submitted | received | accepted | incorporated | stale stage |
| --- | --- | --- | --- | --- | --- | --- |
| `training_delay` | 1-28, ends on GM3 | t=29 (GM3) | t=30 (GM3) | t=31 (GM3) | t=32 (GM3) | `during_training` / `slow_local_training` |
| `network_delay` | 1-5, ends on GM1 | t=6 (GM1) | t=30 (GM3) | t=31 (GM3) | t=32 (GM3) | `during_transmission` / `network_delay` |
| `queue_delay` | 1-5, ends on GM1 | t=6 (GM1) | t=7 (GM1) | t=8 (GM1) | t=32 (GM3) | `after_acceptance_before_incorporation` / `aggregation_queue_delay` |

The full facts of each history live in `data/ground_truth/*.json` and are
defined in `src/scenarios.py`. The schema is representation-neutral: it stores
every fact, including the ones a given representation is not allowed to see.

## The three representations

Each projection module documents its modelling assumptions in its docstring and
exposes them as an `ASSUMPTIONS` list, which the generated report reproduces.

### FLCSP-style (`src/projections/flcsp_projection.py`)

Keeps global model versions and their derivation chain, the local update, the
client, `LocalTraining` (with start and end time) and `Aggregation` (with time).
Drops submission, reception, acceptance and incorporation events, all
model-state snapshots and all blockchain evidence. Global model versions carry a
version and round index but **no coordinator-side creation timestamp**, because
this representation does not assume a clock shared by clients and coordinator.

### ORBITCHAIN-style (`src/projections/orbitchain_projection.py`)

Keeps update identity (id, content hash, signature), the vendor, the round, a
timestamp, the on-chain chain `Commit -> PartialAgg -> GlobalAgg -> Distribute`,
the contributor list, the aggregation id, the output global model, and the
transaction and block of each explicitly on-chain event.

**Timestamp assumption.** The published design does not clearly separate "the
client finished training", "the client sent the update" and "the coordinator
received the update". Following the experiment protocol, the single recorded
timestamp is interpreted as *contribution metadata / commit timestamp*: the
moment the coordinator registered the update on-chain. The `round` attached to
an update is therefore the round in which its `Commit` was processed, and the
representation does not separately record which global model version local
training consumed.

### Proposed (`src/projections/proposed_projection.py`)

Adds the three ingredients under test:

1. explicit lifecycle events -- `UpdateGeneration`, `UpdateSubmission`,
   `UpdateReception`, `UpdateAcceptance`, `UpdateIncorporation`, chained by
   `wasInformedBy`;
2. asynchronous state snapshots -- every lifecycle event has an `observedState`
   edge to a `ModelStateSnapshot` recording the global model current at that
   moment;
3. cross-round lineage (`wasDerivedFrom` between consecutive global models) and
   event-level blockchain evidence (each event has its own `Transaction`, which
   is `includedIn` a `Block`).

## Graph model

Every projection is a `networkx.MultiDiGraph`. Nodes always carry `id`,
`node_type` (`Entity` / `Activity` / `Agent`), `subtype`, `timestamp`,
`representation` and `scenario_id`; edges always carry `relation`,
`representation` and `scenario_id`.

## The seven queries

| id | question |
| --- | --- |
| Q1 | Which global model version was used to generate update `U1`? |
| Q2 | What was the current global model when `U1` was submitted? |
| Q3 | What was the current global model when `U1` was accepted? |
| Q4 | Which aggregation incorporated `U1`? |
| Q5 | At which lifecycle stage did `U1` become stale, and why? |
| Q6 | Which global models are directly or indirectly downstream of `U1`? |
| Q7 | Which transaction and block prove submission, acceptance, incorporation and aggregation? |

The engine in `src/query_engine.py` is written once and applied to all three
representations. It never consults the ground truth to decide *how* to answer,
only to score the answer afterwards. Each answer gets one of four statuses:

* `DIRECT` -- supported by an explicit node, relation or attribute;
* `INFERRED` -- derivable only after stating an extra assumption, which is
  returned in `inference_assumption`;
* `AMBIGUOUS` -- several ground truths remain compatible; `possible_answers` and
  `ambiguity_reason` are returned;
* `UNAVAILABLE` -- a required node, relation or attribute is absent;
  `missing_information` is returned.

### How Q5 decides

Q5 collects every observation of "which global model was current" that the graph
actually contains: the base model consumed by training, the state snapshots
attached to lifecycle events, and the model an aggregation declares it `used`.
Each observation is placed on the ordered checkpoint list
`training_start, training_end, submission, reception, acceptance, incorporation`.
The first pair of consecutive observations whose model differs bounds the
interval in which staleness formed. If that interval spans exactly one
lifecycle gap, the stage is `DIRECT`; if unrecorded checkpoints lie in between,
every gap in the interval stays possible and the answer is `AMBIGUOUS`. A merged
`Commit` event cannot be located precisely, so it occupies the wide interval
`submission..incorporation` -- which is how a conflated event reintroduces
ambiguity.

The engine reasons over a five-stage partition (`during_training`,
`after_training_before_submission`, `during_transmission`, `during_review`,
`after_acceptance_before_incorporation`), even though the ground truths only use
three of them, because a representation with missing checkpoints cannot exclude
the other two a priori.

## Indistinguishability analysis

`src/indistinguishability.py` canonicalises each projection (scenario labels
removed, nodes and edges sorted), serialises it to canonical JSON and hashes it
with SHA-256. Three criteria are reported per scenario pair and query:

* `same_projection_hash` -- the two histories produced byte-identical records;
* `graph_isomorphic` -- identical up to node renaming, with attribute matching;
* `distinguishable_by_query` -- running the query on both projections gives two
  answers that are *both correct and different*; only then can an analyst
  actually tell the histories apart.

A pair is recorded as **indistinguishable** when the ground truths differ but the
query cannot separate them. Results are written to
`results/indistinguishable_pairs.csv`.

## Ablation study

Applied to the proposed representation only, re-running all queries after each
removal (`results/ablation_results.csv`):

| id | removed element |
| --- | --- |
| A1 | submission-time model state |
| A2 | `UpdateAcceptance` activity and its relations |
| A3 | incorporation- and aggregation-time model state |
| A4 | cross-round derivation (`GM5 wasDerivedFrom GM4`, `GM6 wasDerivedFrom GM5`) |
| A5 | lifecycle event -> transaction -> block binding |
| A6 | submission, acceptance and incorporation merged into one `Commit` |

## Outputs

| file | content |
| --- | --- |
| `results/query_results.csv` | one row per scenario, representation and query |
| `results/query_coverage.csv` | per-representation status counts and all metrics |
| `results/indistinguishable_pairs.csv` | which histories collapse under which representation |
| `results/ablation_results.csv` | which queries degrade after each removal |
| `results/experiment_report.md` | generated Markdown report |
| `results/query_coverage.png` | optional bar chart (matplotlib) |

Metrics in `query_coverage.csv`: direct answer rate, correct answer rate,
ambiguity rate, unavailable rate, inference dependency rate, scenario
distinguishability (both query-based and structural) and the Q6 completeness
figures (precision, recall, exact match).

## Project layout

```
stale_provenance_experiment/
├── README.md
├── requirements.txt
├── conftest.py                 # pytest fixtures + sys.path for `import src`
├── main.py                     # CLI: generate / query / compare / ablate / report / all
├── data/
│   ├── ground_truth/           # the three histories as JSON
│   └── generated/              # the nine projected graphs as JSON + index.jsonl
├── src/
│   ├── schemas.py              # ground truth, vocabulary, result schema
│   ├── scenarios.py            # the three ground-truth histories
│   ├── graph_builder.py        # graph construction, traversal, (de)serialisation
│   ├── query_engine.py         # Q1..Q7 and the four-state status logic
│   ├── indistinguishability.py # canonicalisation, hashing, pair comparison
│   ├── evaluator.py            # metrics, ablation study, report generation
│   └── projections/            # the three representation projections
├── tests/
└── results/
```

## Limitations

* Not a reproduction of FLCSP or ORBITCHAIN; see the scope disclaimer above.
* Only three histories and a single update are simulated. The results show that
  indistinguishability *can* occur, not how often it occurs in practice.
* If the FLCSP-style abstraction were given coordinator-side creation timestamps
  on global models *and* a clock shared with clients, it could partially infer
  training-time staleness. That variant is not evaluated here.
* A different reading of ORBITCHAIN timestamp semantics would change which
  queries become `INFERRED`.
* Mapping a lifecycle stage to a cause label (for example `during_training` ->
  `slow_local_training`) is an interpretation rule of the lifecycle model, not a
  fact recovered from the graph.
