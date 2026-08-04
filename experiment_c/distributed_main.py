"""Run Experiment C and write everything beneath experiment_c/."""

from pathlib import Path

from experiment_c.distributed.run import run_all


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for name, path in run_all(root).items():
        print(f"[experiment-c] {name:10s} {path.relative_to(root)}")
