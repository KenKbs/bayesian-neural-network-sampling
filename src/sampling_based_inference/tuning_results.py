"""Aggregate Hydra tuning and final-evaluation results from disk."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from omegaconf import OmegaConf

_SUMMARY_FIELDS = (
    "sampler",
    "target",
    "job_index",
    "job_dir",
    "status",
    "parameters",
    "requested_budget",
    "runs",
    "completed_runs",
    "grid_size",
    "seed_protocol",
    "chain_seeds",
    "mean_overlap",
    "std_overlap",
    "error",
)


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _write_csv(path: Path, fields, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _job_summaries(root: Path) -> list[dict]:
    job_dirs = {path.parent for path in root.rglob("summary.json")}
    job_dirs.update(path.parent.parent for path in root.rglob(".hydra/config.yaml"))
    summaries = []
    for job_dir in sorted(job_dirs):
        summary_path = job_dir / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            config = OmegaConf.load(job_dir / ".hydra/config.yaml")
            summary = {
                "status": "incomplete",
                "phase": config.phase,
                "sampler": config.sampler.name,
                "target": config.target,
                "error": "Job has no summary.",
            }
            if config.get("candidate_index") is not None:
                from sampling_based_inference.search_space import (
                    PLAN_FILENAME,
                    read_plan,
                    trial_metadata,
                )

                index = config.candidate_index
                candidate = read_plan(root / PLAN_FILENAME)["candidates"][index]
                summary.update(trial_metadata(candidate, index))
        summary["job_dir"] = job_dir.relative_to(root).as_posix()
        summaries.append(summary)
    return summaries


def _summary_row(summary: dict, fields: tuple[str, ...] = _SUMMARY_FIELDS) -> dict:
    row = {name: summary.get(name) for name in fields}
    for key in ("parameters", "seed_protocol", "chain_seeds", "search_trial"):
        if row.get(key) is not None:
            row[key] = json.dumps(row[key], sort_keys=True)
    return row


def _aggregate_tuning(root: Path, summaries: list[dict]) -> tuple[Path, Path]:
    table_path = root / "tuning_summary.csv"
    fields = _SUMMARY_FIELDS
    if any("search_trial" in summary for summary in summaries):
        fields = (*fields, "search_trial")
    _write_csv(
        table_path, fields, (_summary_row(summary, fields) for summary in summaries)
    )

    groups = defaultdict(list)
    for summary in summaries:
        if (
            summary["status"] == "complete"
            and summary["completed_runs"] == summary["runs"]
        ):
            groups[summary["sampler"], summary["target"]].append(summary)

    winners = {}
    for (sampler, target), candidates in groups.items():
        protocols = {
            (
                row["requested_budget"],
                row["grid_size"],
                json.dumps(row["seed_protocol"], sort_keys=True),
                tuple(row["chain_seeds"]),
            )
            for row in candidates
        }
        if len(protocols) != 1:
            raise ValueError(
                f"Mixed budgets, grids, or seed protocols for {sampler} on {target}."
            )
        best = min(candidates, key=lambda row: (-row["mean_overlap"], row["job_index"]))
        winners.setdefault(sampler, {})[target] = {
            key: best[key]
            for key in (
                "parameters",
                "requested_budget",
                "grid_size",
                "runs",
                "seed_protocol",
                "mean_overlap",
                "std_overlap",
                "job_index",
                "job_dir",
            )
        } | {"tuning_seeds": best["chain_seeds"]}
        if "search_trial" in best:
            winners[sampler][target]["search_trial"] = best["search_trial"]

    winners_path = root / "best_parameters.json"
    write_json(winners_path, winners)
    return table_path, winners_path


def _aggregate_final(root: Path, summaries: list[dict]) -> tuple[Path, Path]:
    rows = []
    fields = ()
    signatures = set()
    resolved = next((row for row in summaries if "seed_protocol" in row), summaries[0])
    for summary in summaries:
        if "seed_protocol" in summary:
            signatures.add(
                (
                    summary["sampler"],
                    summary["target"],
                    json.dumps(summary["parameters"], sort_keys=True),
                    summary["requested_budget"],
                    summary["grid_size"],
                    summary["runs"],
                    summary["seed_protocol"]["base_seed"],
                )
            )
        with_path = root / summary["job_dir"] / "chains.csv"
        if with_path.is_file():
            with with_path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                fields = reader.fieldnames or fields
                if summary["status"] == "complete":
                    rows.extend(reader)

    if len(signatures) > 1:
        raise ValueError("Aggregate one final-evaluation configuration at a time.")
    rows.sort(key=lambda row: int(row["run_index"]))
    if len({row["run_index"] for row in rows}) != len(rows):
        raise ValueError("Final evaluation contains duplicate chain indices.")

    runs = resolved.get("runs", len(summaries))
    scores = [float(row["overlap_score"]) for row in rows]
    summary = _summary_row(resolved)
    summary.update(
        job_index=None,
        job_dir=".",
        runs=runs,
        completed_runs=len(rows),
        status="complete" if len(rows) == runs else "incomplete",
        chain_seeds=json.dumps([int(row["seed"]) for row in rows]),
        mean_overlap=mean(scores) if scores else None,
        std_overlap=pstdev(scores) if scores else None,
        error="",
    )
    if protocol := resolved.get("seed_protocol"):
        summary["seed_protocol"] = json.dumps(
            protocol | {"chain_indices": [int(row["run_index"]) for row in rows]},
            sort_keys=True,
        )
    chains_path = root / "final_chains.csv"
    summary_path = root / "final_summary.csv"
    _write_csv(chains_path, fields, rows)
    _write_csv(
        summary_path,
        (*_SUMMARY_FIELDS, "failed_jobs"),
        [
            summary
            | {"failed_jobs": sum(row["status"] == "failed" for row in summaries)}
        ],
    )
    return chains_path, summary_path


def aggregate_experiment(root: Path) -> tuple[Path, Path]:
    summaries = _job_summaries(root)
    if not summaries:
        raise ValueError(f"No sampler-tune jobs found in {root}.")
    phases = {summary["phase"] for summary in summaries}
    if phases == {"tune"}:
        return _aggregate_tuning(root, summaries)
    if phases == {"final"}:
        return _aggregate_final(root, summaries)
    raise ValueError("Select one tuning or final-evaluation directory.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate a sampler-tune experiment.")
    parser.add_argument("experiment_dir", type=Path)
    args = parser.parse_args()
    try:
        paths = aggregate_experiment(args.experiment_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for path in paths:
        print(f"Saved {path}")
