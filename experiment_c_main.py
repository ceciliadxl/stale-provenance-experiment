"""Command-line entry point for Experiment C."""

from pathlib import Path

from experiment_c.run import run_all


if __name__ == "__main__":
    print(run_all(Path(__file__).parent / "experiment_c"))
