"""Command line entry point for Experiment B."""

from pathlib import Path

from experimet_b.runtime.evaluate import run_and_write


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    paths = run_and_write(root)
    for name, path in paths.items():
        print(f"[runtime] {name:18s} {path.relative_to(root)}")
