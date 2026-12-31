"""Distribution overlap and repeated budget-based runs."""

import json
from collections.abc import Callable, Iterator, Sequence
from itertools import groupby
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss

from sampling_based_inference.sampling import (
    SAMPLER_RUNNERS,
    SAMPLERS,
    TARGETS,
    Bounds,
    Sampler,
    SamplerSettings,
    Target,
    target_definition,
    unpack_chain,
)

DEFAULT_GRID_SIZE = 15
SEED_PROTOCOL_VERSION = 1


class OverlapGrid(NamedTuple):
    x_edges: np.ndarray
    y_edges: np.ndarray
    probabilities: np.ndarray


def _bin_quadrature(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    widths = np.diff(edges)
    panels = int(np.ceil(widths.max() / 0.5))
    nodes, weights = leggauss(8)
    # Map the quadrature rule from [-1, 1] into each panel of each bin.
    offsets = (np.arange(panels)[:, None] + (nodes + 1) / 2).ravel() / panels
    points = edges[:-1, None] + widths[:, None] * offsets
    return points, widths[:, None] * np.tile(weights / (2 * panels), panels)


def overlap_grid(
    log_prob: Callable[[jax.Array], jax.Array],
    bounds: Bounds,
    grid_size: int = DEFAULT_GRID_SIZE,
) -> OverlapGrid:
    """Integrate a normalized target over a grid and include its outside mass."""
    if grid_size < 1:
        raise ValueError("Grid size must be positive.")
    x_edges, y_edges = (np.linspace(*limits, grid_size + 1) for limits in bounds)
    x_nodes, x_weights = _bin_quadrature(x_edges)
    y_nodes, y_weights = _bin_quadrature(y_edges)
    evaluate = jax.jit(jax.vmap(log_prob))
    mass = np.empty((grid_size, grid_size))
    # Integrate one x bin at a time to bound the number of quadrature points in memory.
    for i, x in enumerate(x_nodes):
        xx, yy = np.meshgrid(x, y_nodes.ravel(), indexing="ij")
        points = jnp.asarray(np.column_stack((xx.ravel(), yy.ravel())))
        log_density = np.asarray(evaluate(points), dtype=np.float64)
        density = np.exp(log_density.reshape(len(x), *y_nodes.shape))
        mass[i] = np.einsum("ajb,a,jb->j", density, x_weights[i], y_weights)

    total = mass.sum()
    if not np.isfinite(total) or total > 1 + 1e-6:
        raise ValueError(f"Integrated target mass {total:g} is invalid.")
    if total > 1:
        mass /= total
        total = 1.0
    return OverlapGrid(x_edges, y_edges, np.append(mass, 1 - total))


def empirical_bin_probabilities(
    positions: jax.Array | np.ndarray, grid: OverlapGrid
) -> np.ndarray:
    """Bin the chain after skipping the initial position."""
    draws = np.asarray(positions)[1:]
    if not len(draws):
        raise ValueError("The chain has no retained draws.")
    if not np.isfinite(draws).all():
        raise ValueError("The chain has non-finite retained draws.")
    counts, _, _ = np.histogram2d(*draws.T, bins=(grid.x_edges, grid.y_edges))
    return np.append(counts, len(draws) - counts.sum()) / len(draws)


def overlap_score(true: np.ndarray, empirical: np.ndarray) -> float:
    """Return the percentage of probability mass shared by two bin distributions."""
    return float(100 * np.minimum(true, empirical).sum())


class EvaluationCase(NamedTuple):
    target: Target
    sampler: Sampler
    parameters: SamplerSettings
    num_steps: int | None


class EvaluationRun(NamedTuple):
    sampler: Sampler
    target: Target
    run_index: int
    seed: int
    parameters: SamplerSettings
    grid_size: int
    requested_budget: int
    nominal_budget_used: int
    retained_draws: int
    overlap_score: float

    def csv_row(self) -> dict:
        row = self._asdict()
        row["parameters"] = json.dumps(self.parameters, sort_keys=True)
        return row


def evaluation_seed(base: int, sampler: Sampler, target: Target, run_index: int) -> int:
    sampler_offset = run_index * len(SAMPLERS) + SAMPLERS.index(sampler)
    return base + sampler_offset * len(TARGETS) + TARGETS.index(target)


def evaluate_runs(
    cases: Sequence[EvaluationCase],
    *,
    budget: int,
    runs: int,
    seed: int,
    grid_size: int,
    run_indices: Sequence[int] | None = None,
) -> Iterator[EvaluationRun]:
    """Evaluate cases grouped by target, reusing the reference grid across runs."""
    indices = range(runs) if run_indices is None else run_indices
    for target, target_cases in groupby(cases, key=lambda case: case.target):
        log_prob, start, bounds = target_definition(target)
        grid = overlap_grid(log_prob, bounds, grid_size)
        log_prob = jax.jit(log_prob)
        for case in target_cases:
            sampler = case.sampler
            sample = SAMPLER_RUNNERS[sampler]
            parameters = case.parameters
            if sampler == Sampler.NUTS:
                parameters = parameters | {"budget": budget}
            for run_index in indices:
                run_seed = evaluation_seed(seed, sampler, target, run_index)
                try:
                    result = sample(
                        initial_theta=start,
                        log_prob=log_prob,
                        num_steps=case.num_steps,
                        rng_key=jax.random.key(run_seed),
                        **parameters,
                    )
                    _, positions, cost = unpack_chain(sampler, case.parameters, result)
                    empirical = empirical_bin_probabilities(positions, grid)
                except (ValueError, FloatingPointError) as error:
                    raise ValueError(
                        f"{sampler} on {target}, run {run_index + 1}, seed {run_seed}. "
                        f"{error}"
                    ) from error
                yield EvaluationRun(
                    sampler,
                    target,
                    run_index,
                    run_seed,
                    case.parameters,
                    grid_size,
                    budget,
                    cost,
                    len(positions) - 1,
                    overlap_score(grid.probabilities, empirical),
                )
