# Experiment B: Runtime Validation in an Independent-Process Federated-Learning Prototype

## Short introduction

Experiment A evaluated whether each provenance representation retained enough
information to answer stale-update tracing questions over controlled synthetic
histories. Experiment B extends that evaluation to runtime-generated data. It
tests whether the proposed provenance model can be captured automatically while
federated learning is executing, rather than being constructed from a
pre-scripted timeline.

The prototype uses PyTorch and MNIST. HospitalA, HospitalB, HospitalC, and the
coordinator run in separate operating-system processes. Each hospital creates
only its assigned MNIST DataLoader, performs local training, and uploads model
parameters over HTTP. The coordinator has no client DataLoader and performs
only update management and FedAvg aggregation. Runtime events are recorded
automatically and bound to transactions and blocks in a hash-chained simulated
ledger.

## Experimental method

Three controlled runtime interventions generate stale updates at different
lifecycle stages:

| Scenario | Runtime intervention | Evidence used to derive the stale stage |
| --- | --- | --- |
| Training delay | HospitalA performs slowed local training while HospitalB/C advance the global model | Model changes from GM1 at training start to GM3 at training completion |
| Network delay | HospitalA records submission, but its HTTP weight upload is held while HospitalB/C advance the model | Model changes from GM1 at submission to GM3 at coordinator reception |
| Queue delay | The coordinator receives and accepts U1, but U1 remains pending while other updates advance the model | Model changes from GM1 at acceptance to GM3 at incorporation |

The scenario name is not used as the ground-truth answer. Logs written by the
independent client and coordinator processes are merged by monotonic runtime
timestamp. The stale stage is derived from the first adjacent lifecycle
checkpoints at which the observed global model changes.

The proposed graph is generated only from captured runtime provenance events.
The Q1-Q7 query engine reads this graph and does not read the execution truth.
After answering, each result is compared with the runtime-derived ground truth.
FLCSP-style, ORBITCHAIN-style, and Bassa-ML-style graphs are also projected from
the same runtime truth using the information explicitly supported by their
published representations. These baselines are representation-level
projections, not full deployments of the original systems.

## Runtime evidence

Each scenario used separate client and coordinator process instances, HTTP
model upload, and six distinct global-model parameter checksums. The
coordinator had no access to a client DataLoader. All three ledger chains passed
hash verification.

| Scenario | Runtime | Distinct process instances | HTTP upload | Coordinator has client data | Distinct global models | Ledger verified |
| --- | ---: | ---: | --- | --- | ---: | --- |
| Training delay | 11.71 s | 10 | Yes | No | 6 | Yes |
| Network delay | 10.98 s | 10 | Yes | No | 6 | Yes |
| Queue delay | 8.12 s | 10 | Yes | No | 6 | Yes |

There are four process roles: three hospitals and one coordinator. HospitalB
and HospitalC use new process instances in each training round, which is why a
complete scenario contains ten distinct process IDs.

## Q1-Q7 results

Across three scenarios and seven queries, the automatically captured proposed
graph answered all 21 query instances directly and correctly.

| Representation | DIRECT | INFERRED | AMBIGUOUS | UNAVAILABLE | Correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLCSP-style | 9 | 0 | 3 | 9 | 9/21 |
| ORBITCHAIN-style | 3 | 12 | 3 | 3 | 9/21 |
| Bassa-ML-style | 6 | 3 | 3 | 9 | 9/21 |
| Proposed | 21 | 0 | 0 | 0 | 21/21 |

The baseline representations preserved useful model, participant,
aggregation, or ledger information, but did not preserve the complete set of
lifecycle-specific model-state observations required to distinguish all three
stale-update formation stages. In particular, Bassa-ML provided model-level
and block-level auditability through Model Cards and ledger records, but did
not separately preserve the global model observed at submission, acceptance,
and incorporation.

## Conclusion

The experiment provides runtime evidence that the proposed lifecycle-oriented
provenance model is both capturable and sufficient for post-inconsistency
tracing. Explicit submission, reception, acceptance, and incorporation events,
together with the global model observed at each checkpoint, enabled the query
engine to identify whether U1 became stale during local training, model
transmission, or the accepted-update queue. Explicit cross-round derivation
supported downstream-model tracing, and event-to-transaction-to-block bindings
supported evidence queries.

The result therefore extends the representation-level conclusion from
Experiment A: the proposed fields are not only sufficient in a synthetic graph,
but can also be captured automatically during independent-process PyTorch
federated-learning execution and used to recover the actual runtime history.

## Limitations and next validation

All processes currently run on one physical computer and communicate through
localhost HTTP. The network-delay scenario uses a controlled hold between
submission recording and model-weight upload; it is not an operating-system
packet-level delay. The ledger is a local hash-chained simulated ledger rather
than a deployed permissioned blockchain consensus network. The current runs
also do not establish large-scale performance or provenance-capture overhead.

The next validation should add collector-disabled control runs, repeated trials
with multiple seeds, larger client/round counts, packet-level network emulation,
and runtime fault injection. Fault-injection tests should verify graceful
degradation: missing or conflicting evidence must cause affected queries to
become AMBIGUOUS or UNAVAILABLE rather than return a false DIRECT answer.
