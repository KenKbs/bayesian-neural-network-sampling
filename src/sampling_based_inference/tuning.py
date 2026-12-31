"""Hydra jobs for tuning configurations and rerunning their winners."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
from pathlib import Path
from statistics import mean, pstdev
from typing import TYPE_CHECKING

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from sampling_based_inference.tuning_results import write_json

if TYPE_CHECKING:
    from sampling_based_inference.evaluation import EvaluationCase

logger = logging.getLogger(__name__)


def _positive_int(value, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer.")
    return value


def _resolve_experiment(config: dict) -> tuple[EvaluationCase, dict]:
    from sampling_based_inference.evaluation import (
        DEFAULT_GRID_SIZE,
        SEED_PROTOCOL_VERSION,
        EvaluationCase,
        evaluation_seed,
    )
    from sampling_based_inference.sampling import (
        DEFAULT_SEED,
        SAMPLERS,
        TARGETS,
        Sampler,
        Target,
        default_sampler_settings,
        draws_for_budget,
    )

    sampler = Sampler(config["sampler"]["name"])
    target = Target(config["target"])
    if sampler not in SAMPLERS or target not in TARGETS:
        raise ValueError("Select one sampler and one target per job.")

    phase = config["phase"]
    runs = _positive_int(config["runs"], "runs")
    parameters = default_sampler_settings(sampler, target)
    overrides = {
        name: value
        for name, value in config["sampler"]["parameters"].items()
        if value is not None
    }
    budget = config["budget"]
    grid_size = config["grid_size"]
    base_seed = config["seed"]
    stride = len(SAMPLERS) * len(TARGETS)
    tuning_seeds = []

    if phase == "final":
        if overrides or config["grid_sampler"] is not None:
            raise ValueError(
                "Final evaluation takes its parameters from the winner file."
            )
        if not config["winner_file"]:
            raise ValueError("Set winner_file to the path to best_parameters.json.")
        winner_file = Path(to_absolute_path(config["winner_file"]))
        winners = json.loads(winner_file.read_text(encoding="utf-8"))
        try:
            winner = winners[sampler][target]
        except KeyError as error:
            raise ValueError(f"No tuning winner for {sampler} on {target}.") from error
        overrides = winner["parameters"]
        if overrides.keys() != parameters.keys():
            raise ValueError("The winner's parameter keys do not match the sampler.")
        tuning_seeds = winner["tuning_seeds"]
        if not tuning_seeds:
            raise ValueError("The winner must include its tuning seeds.")
        if base_seed is None:
            protocol = winner["seed_protocol"]
            if protocol["version"] != SEED_PROTOCOL_VERSION:
                raise ValueError(
                    "Set seed explicitly for a winner with an older seed protocol."
                )
            base_seed = protocol["base_seed"] + protocol["stride"] * (
                max(protocol["chain_indices"]) + 1
            )
        budget = winner["requested_budget"] if budget is None else budget
        grid_size = winner["grid_size"] if grid_size is None else grid_size
        index = config["chain_index"]
        if type(index) is not int or not 0 <= index < runs:
            raise ValueError("Final evaluation needs a chain index in [0, runs).")
        indices = [index]
    else:
        if config["grid_sampler"] not in (None, sampler):
            raise ValueError("Select a grid that matches the sampler.")
        if config["chain_index"] is not None or config["winner_file"] is not None:
            raise ValueError("chain_index and winner_file are for final evaluation.")
        indices = range(runs)

    for name, value in overrides.items():
        if name not in parameters:
            raise ValueError(f"Unknown parameter {name} for {sampler}.")
        expected = type(parameters[name])
        allowed_types = (int,) if expected is int else (int, float)
        if type(value) not in allowed_types or value <= 0 or not math.isfinite(value):
            requirement = (
                "a positive integer" if expected is int else "positive and finite"
            )
            raise ValueError(f"{sampler}.{name} must be {requirement}.")
        parameters[name] = value

    budget = _positive_int(budget, "budget")
    grid_size = (
        DEFAULT_GRID_SIZE
        if grid_size is None
        else _positive_int(grid_size, "grid_size")
    )
    base_seed = DEFAULT_SEED if base_seed is None else base_seed
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    first_seed = evaluation_seed(base_seed, sampler, target, 0)
    last_seed = evaluation_seed(base_seed, sampler, target, runs - 1)
    if last_seed >= 2**32:
        raise ValueError("Chain seeds exceed the 32-bit range. Lower seed or runs.")
    if any(seed in range(first_seed, last_seed + 1, stride) for seed in tuning_seeds):
        raise ValueError("Final seeds overlap with the winner's tuning seeds.")

    case = EvaluationCase(
        target, sampler, parameters, draws_for_budget(sampler, parameters, budget)
    )
    return case, {
        "parameters": parameters,
        "requested_budget": budget,
        "grid_size": grid_size,
        "runs": runs,
        "seed_protocol": {
            "version": SEED_PROTOCOL_VERSION,
            "base_seed": base_seed,
            "stride": stride,
            "chain_indices": list(indices),
        },
    }


def _apply_search_trial(config: dict, summary: dict) -> None:
    plan_path = config["search_plan"]
    index = config["candidate_index"]
    if plan_path is None and index is None:
        return
    if plan_path is None or type(index) is not int or config["phase"] != "tune":
        raise ValueError("A random-search job requires a plan and a candidate index.")

    from sampling_based_inference.search_space import read_plan, trial_metadata

    plan = read_plan(Path(to_absolute_path(plan_path)))
    if not 0 <= index < len(plan["candidates"]):
        raise ValueError(f"Candidate index {index} is outside the search plan.")
    candidate = plan["candidates"][index]
    summary.update(trial_metadata(candidate, index))
    config.update(
        sampler={"name": candidate["sampler"], "parameters": candidate["parameters"]},
        target=candidate["target"],
        budget=plan["budget"],
        runs=plan["runs"],
        seed=plan["chain_seed"],
        grid_size=plan["grid_size"],
    )


@hydra.main(version_base="1.3", config_path="tuning_conf", config_name="config")
def _run(config: DictConfig) -> None:
    from sampling_based_inference.evaluation import EvaluationRun, evaluate_runs

    hydra_config = HydraConfig.get()
    output = Path(hydra_config.runtime.output_dir)
    summary = {
        "phase": config.phase,
        "sampler": config.sampler.name,
        "target": config.target,
        "job_index": OmegaConf.select(hydra_config, "job.num", default=0),
        "worker_pid": os.getpid(),
    }
    scores = []
    chain_seeds = []
    with (output / "chains.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=EvaluationRun._fields)
        writer.writeheader()
        try:
            settings = OmegaConf.to_container(
                config, resolve=True, throw_on_missing=True
            )
            _apply_search_trial(settings, summary)
            case, metadata = _resolve_experiment(settings)
            summary.update(metadata)
            protocol = metadata["seed_protocol"]
            for run in evaluate_runs(
                [case],
                budget=metadata["requested_budget"],
                runs=metadata["runs"],
                seed=protocol["base_seed"],
                grid_size=metadata["grid_size"],
                run_indices=protocol["chain_indices"],
            ):
                writer.writerow(run.csv_row())
                file.flush()
                scores.append(run.overlap_score)
                chain_seeds.append(run.seed)
        except Exception as error:
            # Report task failures as results so Hydra can finish the other jobs.
            summary.update(status="failed", error=str(error))
            logger.exception(
                "Evaluation failed for %s on %s", summary["sampler"], summary["target"]
            )
        else:
            summary.update(
                status="complete", mean_overlap=mean(scores), std_overlap=pstdev(scores)
            )
            logger.info(
                "Mean overlap %.3f across %d chains",
                summary["mean_overlap"],
                len(scores),
            )

    summary["completed_runs"] = len(scores)
    summary["chain_seeds"] = chain_seeds
    write_json(output / "summary.json", summary)


def main() -> None:
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(variable, "1")
    _run()
