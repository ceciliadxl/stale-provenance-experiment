# Experiment B: Runtime Validation

PyTorch performed real MNIST local training. HospitalA sent U1 to a live localhost HTTP coordinator; HospitalB/C updates advanced the global model through real FedAvg operations. Runtime events were captured automatically and sealed in a hash-chained simulated ledger.

## Headline results

* Automatically captured proposed graph: **21/21** correct answers.
* Automatically captured proposed graph: **21/21** direct answers.
* Ledger verification passed in **3/3** runs.
* Mean capture completeness: **100.00%**.

## Four-representation comparison on runtime histories

| representation | direct | inferred | ambiguous | unavailable | correct | total |
| --- | --- | --- | --- | --- | --- | --- |
| bassa_ml_style | 6 | 3 | 3 | 9 | 9 | 21 |
| flcsp_style | 9 | 0 | 3 | 9 | 9 | 21 |
| orbitchain_style | 3 | 12 | 3 | 3 | 9 | 21 |
| proposed | 21 | 0 | 0 | 0 | 21 | 21 |

## Runtime-derived stale stages

| scenario_id | training_start_model | training_end_model | submission_model | reception_model | acceptance_model | incorporation_model | derived_stale_stage | derived_stale_cause |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training_delay | GM1 | GM3 | GM3 | GM3 | GM3 | GM3 | during_training | slow_local_training |
| network_delay | GM1 | GM1 | GM1 | GM3 | GM3 | GM3 | during_transmission | network_delay |
| queue_delay | GM1 | GM1 | GM1 | GM1 | GM1 | GM3 | after_acceptance_before_incorporation | aggregation_queue_delay |

## Runtime metrics

| scenario_id | runtime_seconds | captured_events | capture_completeness | ledger_records | ledger_verified | distinct_model_checksums | graph_nodes | graph_edges | storage_bytes | correct_queries | total_queries | mean_query_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training_delay | 0.764309 | 17 | 1.0 | 5 | True | 6 | 34 | 44 | 57273 | 7 | 7 | 0.12775 |
| network_delay | 0.06559 | 17 | 1.0 | 5 | True | 6 | 34 | 44 | 56938 | 7 | 7 | 0.106244 |
| queue_delay | 0.066286 | 17 | 1.0 | 5 | True | 6 | 34 | 44 | 56299 | 7 | 7 | 0.051071 |

## Scope

The FL training, HTTP upload, coordinator queue, FedAvg operations, and event capture are executed at runtime. Delay conditions are controlled experimental interventions. The stale-stage label is not read from the scenario name; it is derived from model-state changes in the independent execution log. The blockchain component is a local hash-chained ledger, not a deployed consensus network. The proposed graph is built from automatically captured runtime events. FLCSP-style, ORBITCHAIN-style, and Bassa-ML-style are paper-grounded projections of the independent runtime execution truth; they are not full runtime deployments of the original baseline systems.
