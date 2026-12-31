"""Targets, sampler defaults, and nominal costs shared by both CLIs."""

from collections.abc import Callable
from enum import StrEnum
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from sampling_based_inference.samplers.hamiltonian import run_hmc
from sampling_based_inference.samplers.langevin import (
    run_adjusted_langevin,
    run_unadjusted_langevin,
)
from sampling_based_inference.samplers.metropolis_hastings import run_mh
from sampling_based_inference.samplers.microcanonical import (
    DEFAULT_BOUNCE_INTERVAL,
    DEFAULT_DECOHERENCE_LENGTH,
    DEFAULT_STEP_SIZE,
    run_mchmc,
    run_mclmc,
)
from sampling_based_inference.samplers.nuts import (
    DEFAULT_MAX_DELTA_ENERGY,
    run_nuts_with_cost,
)
from sampling_based_inference.targets.banana import banana_log_prob
from sampling_based_inference.targets.gaussian_mixture import gaussian_mixture_log_prob


class Sampler(StrEnum):
    MH = "mh"
    ULA = "ula"
    MALA = "mala"
    HMC = "hmc"
    NUTS = "nuts"
    MCHMC = "mchmc"
    MCLMC = "mclmc"
    ALL = "all"


class Target(StrEnum):
    BANANA = "banana"
    GAUSSIAN = "gaussian"
    ALL = "all"


SAMPLERS = tuple(sampler for sampler in Sampler if sampler != Sampler.ALL)
TARGETS = (Target.BANANA, Target.GAUSSIAN)
MICROCANONICAL = (Sampler.MCHMC, Sampler.MCLMC)
DEFAULT_SEED = 42

SAMPLER_RUNNERS = {
    Sampler.MH: run_mh,
    Sampler.ULA: run_unadjusted_langevin,
    Sampler.MALA: run_adjusted_langevin,
    Sampler.HMC: run_hmc,
    Sampler.NUTS: run_nuts_with_cost,
    Sampler.MCHMC: run_mchmc,
    Sampler.MCLMC: run_mclmc,
}

SamplerSettings = dict[str, int | float]
Bounds = tuple[tuple[float, float], tuple[float, float]]


class TargetDefinition(NamedTuple):
    log_prob: Callable[[jax.Array], jax.Array]
    initial_theta: jax.Array
    coverage_bounds: Bounds


def target_definition(target: Target) -> TargetDefinition:
    if target == Target.BANANA:
        return TargetDefinition(
            banana_log_prob, jnp.array([-2.0, -0.5]), ((-5.5, 5.5), (-4.5, 3.0))
        )
    if target == Target.GAUSSIAN:
        log_prob = partial(
            gaussian_mixture_log_prob,
            means=jnp.array([[0.0, 0.0]]),
            covariance=jnp.array([[[1.0, 0.9], [0.9, 1.0]]]),
        )
        return TargetDefinition(
            log_prob, jnp.array([-2.0, -2.0]), ((-4.25, 4.25), (-4.25, 4.25))
        )
    raise ValueError(f"Expected a single target, got {target}.")


def default_sampler_settings(sampler: Sampler, target: Target) -> SamplerSettings:
    return {
        Sampler.MH: {"step_size": 1.0 if target == Target.BANANA else 0.5},
        Sampler.ULA: {"step_size": 0.1},
        Sampler.MALA: {"step_size": 0.1},
        Sampler.HMC: {"step_size": 0.1, "num_integration_steps": 8},
        Sampler.NUTS: {
            "step_size": 0.1,
            "max_tree_depth": 6,
            "max_delta_energy": DEFAULT_MAX_DELTA_ENERGY,
        },
        Sampler.MCHMC: {
            "step_size": DEFAULT_STEP_SIZE,
            "bounce_interval": DEFAULT_BOUNCE_INTERVAL,
        },
        Sampler.MCLMC: {
            "step_size": DEFAULT_STEP_SIZE,
            "decoherence_length": DEFAULT_DECOHERENCE_LENGTH,
        },
    }[sampler]


def nominal_draw_cost(sampler: Sampler, settings: SamplerSettings) -> int | None:
    if sampler == Sampler.HMC:
        return int(settings["num_integration_steps"])
    return {
        Sampler.MH: 1,
        Sampler.ULA: 1,
        Sampler.MALA: 1,
        Sampler.NUTS: None,
        Sampler.MCHMC: 2,
        Sampler.MCLMC: 2,
    }[sampler]


def draws_for_budget(
    sampler: Sampler, settings: SamplerSettings, budget: int
) -> int | None:
    cost = nominal_draw_cost(sampler, settings)
    minimum = 1 if cost is None else cost
    if budget < minimum:
        raise ValueError(
            f"{sampler} requires a budget of at least {minimum} for one draw."
        )
    return None if cost is None else budget // cost


def unpack_chain(sampler: Sampler, settings: SamplerSettings, result):
    """Return the sampler result, all chain positions, and nominal cost."""
    if sampler == Sampler.NUTS:
        chain, budget_used = result
        return chain, chain.positions, budget_used
    positions = result if sampler == Sampler.ULA else result[0]
    cost = nominal_draw_cost(sampler, settings)
    assert cost is not None
    return result, positions, (len(positions) - 1) * cost
