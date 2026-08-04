"""Container entry point for the uniform asynchronous coordinator."""

from experiment_c.coordinator import coordinator_process


if __name__ == "__main__":
    coordinator_process(
        output_file="/results/coordinator_audit.jsonl",
        ready_queue=None,
        aggregation_size=2,
        host="0.0.0.0",
        port=8000,
        expected_updates=12,
    )
