"""Run and save repeated sampler evaluations from the command line."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Annotated

import typer

from sampling_based_inference.evaluation import (
    DEFAULT_GRID_SIZE,
    EvaluationCase,
    EvaluationRun,
    evaluate_runs,
    evaluation_seed,
)
from sampling_based_inference.sampling import (
    DEFAULT_SEED,
    SAMPLERS,
    TARGETS,
    Sampler,
    SamplerSettings,
    Target,
    default_sampler_settings,
    draws_for_budget,
)

app = typer.Typer(add_completion=False)
_MAX_SEED = 2**32 - 1


@app.command(no_args_is_help=True)
def evaluate(
    budget: Annotated[int, typer.Option(min=1, help="Nominal budget for each chain.")],
    sampler: Annotated[Sampler, typer.Option(help="Sampler to evaluate, or all.")] = (
        Sampler.ALL
    ),
    target: Annotated[Target, typer.Option(help="Target distribution, or both.")] = (
        Target.BANANA
    ),
    runs: Annotated[
        int, typer.Option(min=1, help="Runs per sampler and target.")
    ] = 100,
    seed: Annotated[
        int, typer.Option(min=0, max=_MAX_SEED, help="Base random seed.")
    ] = (DEFAULT_SEED),
    grid_size: Annotated[int, typer.Option(min=1, help="Number of bins per axis.")] = (
        DEFAULT_GRID_SIZE
    ),
    output: Annotated[
        Path, typer.Option(dir_okay=False, help="New CSV file for runs.")
    ] = (Path("outputs/evaluation_runs.csv")),
    mh_step_size: Annotated[
        float | None, typer.Option(help="MH proposal scale.")
    ] = None,
    ula_step_size: Annotated[float | None, typer.Option(help="ULA step size.")] = None,
    mala_step_size: Annotated[
        float | None, typer.Option(help="MALA step size.")
    ] = None,
    hmc_step_size: Annotated[float | None, typer.Option(help="HMC step size.")] = None,
    nuts_step_size: Annotated[
        float | None, typer.Option(help="NUTS step size.")
    ] = None,
    mchmc_step_size: Annotated[
        float | None, typer.Option(help="MCHMC step size.")
    ] = None,
    mclmc_step_size: Annotated[
        float | None, typer.Option(help="MCLMC step size.")
    ] = None,
    hmc_leapfrog_steps: Annotated[
        int | None, typer.Option(min=1, help="HMC leapfrog steps per proposal.")
    ] = None,
    nuts_max_tree_depth: Annotated[
        int | None, typer.Option(min=1, help="Maximum NUTS tree depth.")
    ] = None,
    nuts_max_delta_energy: Annotated[
        float | None, typer.Option(help="NUTS energy threshold for stopping a subtree.")
    ] = None,
    mchmc_bounce_interval: Annotated[
        int | None, typer.Option(min=1, help="Draws between MCHMC direction refreshes.")
    ] = None,
    mclmc_decoherence_length: Annotated[
        float | None, typer.Option(help="MCLMC momentum decoherence length.")
    ] = None,
) -> None:
    """Measure distribution overlap for independent, budget-based chains."""
    methods = SAMPLERS if sampler == Sampler.ALL else (sampler,)
    targets = TARGETS if target == Target.ALL else (target,)
    step_sizes = {
        Sampler.MH: mh_step_size,
        Sampler.ULA: ula_step_size,
        Sampler.MALA: mala_step_size,
        Sampler.HMC: hmc_step_size,
        Sampler.NUTS: nuts_step_size,
        Sampler.MCHMC: mchmc_step_size,
        Sampler.MCLMC: mclmc_step_size,
    }
    options = [
        (method, "step-size", "step_size", value)
        for method, value in step_sizes.items()
    ]
    options.extend(
        (
            (
                Sampler.HMC,
                "leapfrog-steps",
                "num_integration_steps",
                hmc_leapfrog_steps,
            ),
            (Sampler.NUTS, "max-tree-depth", "max_tree_depth", nuts_max_tree_depth),
            (
                Sampler.NUTS,
                "max-delta-energy",
                "max_delta_energy",
                nuts_max_delta_energy,
            ),
            (
                Sampler.MCHMC,
                "bounce-interval",
                "bounce_interval",
                mchmc_bounce_interval,
            ),
            (
                Sampler.MCLMC,
                "decoherence-length",
                "decoherence_length",
                mclmc_decoherence_length,
            ),
        )
    )
    overrides: dict[Sampler, SamplerSettings] = {method: {} for method in methods}
    for method, option, parameter, value in options:
        if value is None:
            continue
        flag = f"--{method}-{option}"
        if method not in overrides:
            raise typer.BadParameter(
                f"Select {method} or all to use this option.", param_hint=flag
            )
        if not math.isfinite(value) or value <= 0:
            raise typer.BadParameter("Use a positive finite value.", param_hint=flag)
        overrides[method][parameter] = value

    cases = []
    for current in targets:
        for method in methods:
            if evaluation_seed(seed, method, current, runs - 1) > _MAX_SEED:
                raise typer.BadParameter(
                    "Run seeds exceed the 32-bit range. Lower --seed or --runs.",
                    param_hint="--seed",
                )
            parameters = default_sampler_settings(method, current) | overrides[method]
            try:
                num_steps = draws_for_budget(method, parameters, budget)
            except ValueError as error:
                raise typer.BadParameter(str(error), param_hint="--budget") from error
            cases.append(EvaluationCase(current, method, parameters, num_steps))

    scores = defaultdict(list)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=EvaluationRun._fields)
            writer.writeheader()
            for result in evaluate_runs(
                cases, budget=budget, runs=runs, seed=seed, grid_size=grid_size
            ):
                row = result._asdict()
                row["parameters"] = json.dumps(result.parameters, sort_keys=True)
                writer.writerow(row)
                file.flush()
                scores[result.sampler, result.target].append(result.overlap_score)
    except FileExistsError as error:
        raise typer.BadParameter(
            "Choose a new CSV file.", param_hint="--output"
        ) from error
    except (OSError, ValueError) as error:
        typer.echo(f"Evaluation failed. {error}", err=True)
        raise typer.Exit(1) from error

    typer.echo("Sampler  Target    Runs    Mean overlap   Std dev")
    for (method, current), values in scores.items():
        typer.echo(
            f"{method:<8} {current:<8} {len(values):>5} "
            f"{mean(values):>15.3f} {pstdev(values):>9.3f}"
        )
    typer.echo(f"Saved {output}")
