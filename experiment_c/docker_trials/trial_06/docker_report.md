# Experiment C — Docker Free-Asynchronous Run

This run used four independent Linux client containers and one coordinator container. No client had a scripted sleep, stale label, stale stage, or fixed execution order. Docker CPU quotas and Linux traffic control created compute and network heterogeneity. The coordinator applied one rule to all arrivals.

- Updates: 12
- Aggregations: 6
- Initial model records: 1
- Stale updates discovered after execution: 4
- Observed stale stages: after_training_before_reception, during_training

These are single-run feasibility results. Repeated trials and provenance-vs-audit accuracy evaluation are required before drawing the final research conclusion.
