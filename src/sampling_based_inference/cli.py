"""Generate presentation figures for one sampler or the full collection."""

import logging
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Annotated

import jax.numpy as jnp
import typer

from sampling_based_inference import demos
from sampling_based_inference.targets.banana import banana_log_prob
from sampling_based_inference.targets.gaussian_mixture import gaussian_mixture_log_prob


class Sampler(StrEnum):
    MH = "mh"
    ULA = "ula"
    MALA = "mala"
    HMC = "hmc"
    NUTS = "nuts"
    ALL = "all"


class Target(StrEnum):
    BANANA = "banana"
    GAUSSIAN = "gaussian"
    ALL = "all"


def run_plots(sampler: Sampler, target: Target, output_dir: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    targets = (Target.BANANA, Target.GAUSSIAN) if target == Target.ALL else (target,)
    for current in targets:
        banana = current == Target.BANANA
        if banana:
            log_prob = banana_log_prob
            start = jnp.array([0.0, 1.2])
            limits = (-6.0, 6.0)
        else:
            log_prob = partial(
                gaussian_mixture_log_prob,
                means=jnp.array([[0.0, 0.0]]),
                covariance=jnp.array([[[1.0, 0.9], [0.9, 1.0]]]),
            )
            start = jnp.array([-2.0, -2.0])
            limits = (-4.25, 4.25)

        runners = {
            Sampler.MH: partial(demos.run_mh_demo, step_size=1.0 if banana else 0.5),
            Sampler.ULA: partial(demos.run_ula_demo, step_size=0.1),
            Sampler.MALA: partial(demos.run_mala_demo, step_size=0.1),
            Sampler.HMC: partial(
                demos.run_hmc_demo, step_size=0.1, num_integration_steps=8
            ),
            Sampler.NUTS: partial(demos.run_nuts_demo, step_size=0.1, max_tree_depth=6),
        }
        methods = runners if sampler == Sampler.ALL else (sampler,)
        suffix = "_banana" if banana else ""
        for method in methods:
            runners[method](
                log_prob,
                start,
                num_steps=100,
                axis_limits=(-7.0, 6.0)
                if banana and method == Sampler.NUTS
                else limits,
                output_path=output_dir / f"{method}{suffix}_path.pdf",
            )
            if banana and method == Sampler.MH:
                demos.run_banana_mh_summary(output_dir)


app = typer.Typer(add_completion=False)


@app.command(no_args_is_help=True)
def generate(
    sampler: Annotated[Sampler, typer.Argument(help="Sampler to plot, or all five.")],
    target: Annotated[
        Target, typer.Option(help="Target distribution, or both.")
    ] = Target.BANANA,
) -> None:
    """Generate the selected sampler figures in outputs/."""
    run_plots(sampler, target, Path("outputs"))
