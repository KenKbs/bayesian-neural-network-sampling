"""Generate and persist seeded random-search configurations."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from sampling_based_inference.evaluation import evaluation_seed
from sampling_based_inference.sampling import (
    SAMPLERS,
    TARGETS,
    Sampler,
    Target,
    default_sampler_settings,
    draws_for_budget,
)

PLAN_FILENAME = "search_plan.json"
_STEP_BOUNDS = {
    Sampler.MH: (0.025, 6.0),
    Sampler.ULA: (0.0005, 0.19),
    Sampler.MALA: (0.001, 2.0),
    Sampler.HMC: (0.005, 0.6),
    Sampler.NUTS: (0.005, 0.6),
    Sampler.MCHMC: (0.005, 1.2),
    Sampler.MCLMC: (0.005, 1.2),
}
_LEAPFROG_BOUNDS = (1, 64)
_LENGTH_FACTOR_BOUNDS = (0.125, 8.0)
_REFERENCE_LENGTHS = {Target.BANANA: math.sqrt(5.53), Target.GAUSSIAN: math.sqrt(2.0)}


def _log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    lower, upper = bounds
    return math.exp(rng.uniform(math.log(lower), math.log(upper)))


def _derived_values(sampler: Sampler, target: Target, parameters: dict) -> dict:
    step = parameters["step_size"]
    if sampler == Sampler.HMC:
        return {"trajectory_length": step * parameters["num_integration_steps"]}
    if sampler == Sampler.MCHMC:
        return {
            "reference_length": _REFERENCE_LENGTHS[target],
            "actual_refresh_length": step * parameters["bounce_interval"],
        }
    if sampler == Sampler.MCLMC:
        return {"reference_length": _REFERENCE_LENGTHS[target]}
    return {}


def _random_candidate(
    sampler: Sampler, target: Target, defaults: dict, rng: np.random.Generator
) -> tuple[dict, dict, dict]:
    step = _log_uniform(rng, _STEP_BOUNDS[sampler])
    sampled = {"step_size": step}
    parameters = defaults | sampled
    derived = {}
    if sampler == Sampler.HMC:
        lower, upper = _LEAPFROG_BOUNDS
        leaps = min(upper, max(lower, round(_log_uniform(rng, _LEAPFROG_BOUNDS))))
        sampled["num_integration_steps"] = leaps
        parameters["num_integration_steps"] = leaps
    if sampler in (Sampler.MCHMC, Sampler.MCLMC):
        factor = _log_uniform(rng, _LENGTH_FACTOR_BOUNDS)
        sampled["length_factor"] = factor
        length = factor * _REFERENCE_LENGTHS[target]
        if sampler == Sampler.MCHMC:
            parameters["bounce_interval"] = max(1, round(length / step))
            derived.update(
                requested_refresh_length=length,
                bounce_interval=parameters["bounce_interval"],
            )
        else:
            parameters["decoherence_length"] = length
            derived["decoherence_length"] = length
    return parameters, sampled, derived | _derived_values(sampler, target, parameters)


def prepare_plan(
    *,
    sampler: Sampler,
    target: Target,
    configurations: int,
    runs: int,
    budget: int,
    grid_size: int,
    search_seed: int,
    chain_seed: int,
) -> dict:
    methods = SAMPLERS if sampler == Sampler.ALL else (sampler,)
    targets = TARGETS if target == Target.ALL else (target,)
    if min(configurations, runs, budget, grid_size) < 1:
        raise ValueError(
            "Configurations, runs, budget, and grid size must be positive."
        )
    if min(search_seed, chain_seed) < 0:
        raise ValueError("Search and chain seeds must be nonnegative.")

    candidates = []
    for current in targets:
        for method in methods:
            if evaluation_seed(chain_seed, method, current, runs - 1) >= 2**32:
                raise ValueError(
                    "Chain seeds exceed the 32-bit range. Lower --seed or --runs."
                )
            defaults = default_sampler_settings(method, current)
            draws = draws_for_budget(method, defaults, budget)
            if method == Sampler.MCHMC and defaults["bounce_interval"] >= draws:
                raise ValueError(
                    "Increase the budget so the default MCHMC bounce affects a draw."
                )

            pair_seed = np.random.SeedSequence(
                [
                    search_seed,
                    SAMPLERS.index(method),
                    TARGETS.index(current),
                ]
            )
            rng = np.random.Generator(np.random.PCG64(pair_seed))
            group = [
                ("default", defaults, {}, _derived_values(method, current, defaults))
            ]
            while len(group) < configurations:
                parameters, sampled, derived = _random_candidate(
                    method, current, defaults, rng
                )
                if (
                    method == Sampler.HMC
                    and parameters["num_integration_steps"] > budget
                ):
                    continue
                if method == Sampler.MCHMC and parameters["bounce_interval"] >= draws:
                    continue
                group.append(("random", parameters, sampled, derived))
            candidates.extend(
                dict(
                    sampler=method,
                    target=current,
                    source=source,
                    parameters=params,
                    sampled=sampled,
                    derived=derived,
                )
                for source, params, sampled, derived in group
            )

    return {
        "version": 1,
        "budget": budget,
        "runs": runs,
        "grid_size": grid_size,
        "configurations_per_pair": configurations,
        "search_seed": search_seed,
        "search_rng": "PCG64, seeded by search seed, sampler index, and target index",
        "chain_seed": chain_seed,
        "search_space": {
            "distribution": "log_uniform",
            "step_size": {method: _STEP_BOUNDS[method] for method in methods},
            "hmc_num_integration_steps": _LEAPFROG_BOUNDS,
            "microcanonical_length_factor": _LENGTH_FACTOR_BOUNDS,
            "reference_lengths": {
                current: _REFERENCE_LENGTHS[current] for current in targets
            },
        },
        "candidates": candidates,
    }


@lru_cache(maxsize=1)
def read_plan(path: Path) -> dict:
    """Read an immutable experiment plan once per worker."""
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan.get("version") != 1 or not plan.get("candidates"):
        raise ValueError(f"Invalid or unsupported search plan at {path}.")
    return plan


def trial_metadata(candidate: dict, index: int) -> dict:
    return {
        "sampler": candidate["sampler"],
        "target": candidate["target"],
        "parameters": candidate["parameters"],
        "search_trial": {"candidate_index": index}
        | {key: candidate[key] for key in ("source", "sampled", "derived")},
    }
