# Experiment C: Independent-Process FL Runtime

HospitalA, HospitalB, HospitalC and the coordinator ran in separate OS processes. Each client loaded only its assigned MNIST partition, trained locally with PyTorch, and uploaded model parameters over HTTP. The coordinator owned no client DataLoader and performed only model aggregation.

## Process and runtime evidence

| scenario_id | runtime_seconds | independent_processes | process_ids | coordinator_has_client_dataloader | http_model_upload | distinct_global_models | ledger_verified | proposed_correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training_delay | 11.708845 | 10 | [39273, 39290, 39291, 39292, 39293, 39294, 39325, 39326, 39341, 39342] | False | True | 6 | True | 7 |
| network_delay | 10.975692 | 10 | [39358, 39361, 39377, 39378, 39379, 39380, 39413, 39414, 39430, 39431] | False | True | 6 | True | 7 |
| queue_delay | 8.120749 | 10 | [39446, 39449, 39462, 39463, 39478, 39479, 39494, 39495, 39510, 39511] | False | True | 6 | True | 7 |

## Runtime-derived stale stages

| scenario_id | training_start | training_end | submission | reception | acceptance | incorporation | derived_stale_stage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| training_delay | GM1 | GM3 | GM3 | GM3 | GM3 | GM3 | during_training |
| network_delay | GM1 | GM1 | GM1 | GM3 | GM3 | GM3 | during_transmission |
| queue_delay | GM1 | GM1 | GM1 | GM1 | GM1 | GM3 | after_acceptance_before_incorporation |

## Q1-Q7 comparison

| representation | direct | inferred | ambiguous | unavailable | correct |
| --- | --- | --- | --- | --- | --- |
| bassa_ml_style | 6 | 3 | 3 | 9 | 9 |
| flcsp_style | 9 | 0 | 3 | 9 | 9 |
| orbitchain_style | 3 | 12 | 3 | 3 | 9 |
| proposed | 21 | 0 | 0 | 0 | 21 |

The delay is a controlled intervention; the stale-stage answer is derived from merged logs written by the independent processes. The ledger remains a hash-chained simulated ledger rather than a deployed consensus network.
