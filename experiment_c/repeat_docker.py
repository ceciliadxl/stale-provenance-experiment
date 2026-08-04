"""Repeat the Docker experiment and aggregate every trial without cherry-picking."""

from __future__ import annotations

import csv
import shutil
import subprocess
from pathlib import Path

from experiment_c.analyze_docker import analyze


def run_trials(repo: Path, total: int = 10) -> Path:
    experiment = repo / "experiment_c"
    live = experiment / "docker_results"
    trials = experiment / "docker_trials"
    trials.mkdir(exist_ok=True)
    all_rows = []

    # The already-completed corrected run becomes trial 1.
    if (live / "docker_updates.csv").exists() and not (trials / "trial_01").exists():
        shutil.copytree(live, trials / "trial_01")

    for number in range(1, total + 1):
        destination = trials / f"trial_{number:02d}"
        if not (destination / "docker_updates.csv").exists():
            if live.exists():
                shutil.rmtree(live)
            live.mkdir()
            subprocess.run(
                [
                    "docker", "compose", "-f", "experiment_c/docker-compose.yml",
                    "up", "--force-recreate",
                ],
                cwd=repo,
                check=True,
            )
            analyze(live)
            shutil.copytree(live, destination)
        with (destination / "docker_updates.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        stale = sum(row["is_stale"] == "True" for row in rows)
        print(f"trial {number}: {stale}/{len(rows)} stale updates", flush=True)
        for row in rows:
            all_rows.append({"trial": number, **row})

    summary = trials / "all_trials_updates.csv"
    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    stale_counts = [
        sum(
            row["trial"] == trial and row["is_stale"] == "True"
            for row in all_rows
        )
        for trial in range(1, total + 1)
    ]
    total_stale = sum(stale_counts)
    stage_counts: dict[str, int] = {}
    client_counts: dict[str, int] = {}
    for row in all_rows:
        if row["is_stale"] != "True":
            continue
        stage_counts[row["stale_stage"]] = stage_counts.get(row["stale_stage"], 0) + 1
        client_counts[row["client_id"]] = client_counts.get(row["client_id"], 0) + 1
    report = (
        "# Experiment C — Ten Docker Trials\n\n"
        f"- Trials: {total}\n"
        f"- Total updates: {len(all_rows)}\n"
        f"- Total stale updates: {total_stale}\n"
        f"- Mean stale updates per trial: {total_stale / total:.2f}\n"
        f"- Range per trial: {min(stale_counts)}–{max(stale_counts)}\n"
        f"- Stale stages: {stage_counts}\n"
        f"- Stale updates by client: {client_counts}\n\n"
        "The experiment did not preassign a stale client, update, stage, or sleep duration. "
        "All trials used the same declared resource profiles and aggregation rule.\n"
    )
    report_path = trials / "summary_report.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path


if __name__ == "__main__":
    print(run_trials(Path(__file__).resolve().parents[1]))
