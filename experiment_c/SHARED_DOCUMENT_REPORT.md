# Experiment C: Unscripted Runtime Evaluation in a Heterogeneous Docker-Based Federated Learning Environment

## Introduction

Experiment A evaluated whether different provenance representations retained
enough information to answer stale-update tracing questions. Experiment B then
showed that the proposed provenance events could be captured during real
PyTorch training, although its training, transmission, and queue-delay cases
were deliberately orchestrated. Experiment C removes this predefined stale
update script. Its purpose is to evaluate whether stale updates emerge during
free asynchronous federated learning under heterogeneous computation, data,
and network conditions, and whether the proposed provenance records can detect
and explain them after execution.

## Experimental Method

The experiment ran four independent Linux client containers and one
coordinator container using Docker Desktop. Every client executed the same
workflow: download the latest global model, train locally on its MNIST
partition with PyTorch, and upload the resulting parameters immediately. The
client code did not contain a fixed sleep used to create staleness and did not
assign a stale label, stale stage, or expected outcome to any client or update.

The coordinator applied one uniform rule to all clients: it performed FedAvg
after receiving two updates. Each client waited for the global version to
advance before beginning its next local update. Docker CPU quotas and Linux
traffic control created heterogeneous runtime conditions.

| Client | MNIST samples | CPU quota | Network profile |
|---|---:|---:|---|
| Hospital A | 768 | 0.40 CPU | 80 ± 25 ms, 8 Mbit/s |
| Hospital B | 128 | 1.00 CPU | 10 ± 2 ms, 100 Mbit/s |
| Hospital C | 256 | 0.70 CPU | 35 ± 10 ms, 30 Mbit/s |
| Hospital D | 384 | 0.55 CPU | 60 ± 20 ms, 15 Mbit/s, 0.2% loss |

The same declared configuration was executed ten times. Each trial generated
twelve local updates, producing 120 updates in total. Staleness was determined
only after execution by comparing the global model used for local training
with the model current when the coordinator received the update.

## Runtime Results

The ten trials produced 47 stale updates out of 120 updates, corresponding to
39.2%. Individual trials produced between four and five stale updates, with a
mean of 4.7. Of the 47 stale updates, 27 became stale while local training was
still taking place and 20 became stale after training but before coordinator
reception.

| Metric | Result |
|---|---:|
| Independent trials | 10 |
| Runtime updates | 120 |
| Stale updates | 47 |
| Stale-update proportion | 39.2% |
| Mean stale updates per trial | 4.7 |
| Range per trial | 4–5 |
| Became stale during training | 27 |
| Became stale before reception | 20 |

Hospital D produced 25 stale updates, Hospital A produced 14, Hospital C
produced 8, and Hospital B produced none. These counts were not encoded in the
client or coordinator logic. They emerged from training time, resource
allocation, container scheduling, and message arrival order.

## Provenance Tracing Evaluation

Seven tracing questions (C1–C7) were evaluated for every runtime update. They
identified the originating client, base global model, stale status, version
lag, stale lifecycle stage, incorporating global model, and evidence
completeness. This produced 840 answers, which were checked against the client
execution records and coordinator audit log.

| Metric | Result |
|---|---:|
| Tracing answers | 840 |
| Correct answers | 840 |
| True positives / true negatives | 47 / 73 |
| False positives / false negatives | 0 / 0 |
| Detection precision / recall | 100% / 100% |
| Stale-stage accuracy | 100% |
| Mean C1–C7 query time per update | 0.0007 ms |
| Raw runtime record storage | 158,698 bytes |
| Raw storage per update | 1,322.5 bytes |

The 100% result has a limited interpretation: when all required runtime events
were captured in these trials, the provenance answers agreed with the audit
records from the same executions. It does not demonstrate 100% accuracy in all
federated learning environments. The reported query time covers in-memory
lookup after indexing and excludes training, transmission, file loading, and
graph-construction time.

## Missing-Evidence Evaluation

The evaluation also removed critical events from copies of the captured
records. When the model-download event was removed, the method could no longer
determine the base model or reliably decide whether the update was stale. When
the training-completion event was removed, it could still determine that the
update was stale from the base and reception versions, but it could not locate
the stage in which staleness arose. In both cases, evidence completeness was
reported as false rather than producing an unsupported definite answer.

This establishes an explicit failure boundary: the diagnostic resolution of
the method depends on successful capture of lifecycle checkpoints. Missing
events should produce an unavailable or incomplete result, not a fabricated
explanation.

## Conclusion

Experiment C moves the evaluation beyond predefined delay scripts. Stale
updates emerged from free asynchronous execution under heterogeneous Docker
CPU and Linux network conditions, and the captured provenance reconstructed
their origin, version lag, lifecycle stage, and incorporation path when the
required evidence was complete. The experiment therefore provides evidence of
runtime feasibility and diagnostic usefulness under the tested conditions.

The evaluation remains a controlled prototype on one physical Mac using
Docker Desktop and MNIST. It is not a deployment across real hospitals, a real
wide-area network, or a production blockchain. Further work should vary client
scale and resource profiles, test dishonest records and process failures, and
measure end-to-end graph-construction and blockchain overhead.
