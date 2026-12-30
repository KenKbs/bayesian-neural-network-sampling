"""Generate presentation figures for one sampler or the full collection."""

import logging
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Annotated

import jax
import jax.numpy as jnp
import numpy as np
import typer

from sampling_based_inference import demos
from sampling_based_inference.animation import export_mh_frames, write_final_slide
from sampling_based_inference.samplers.hamiltonian import run_hmc, run_hmc_with_trace
from sampling_based_inference.samplers.langevin import (
    run_adjusted_langevin,
    run_unadjusted_langevin,
)
from sampling_based_inference.samplers.metropolis_hastings import run_mh
from sampling_based_inference.samplers.nuts import run_nuts, run_nuts_with_trace
from sampling_based_inference.targets.banana import banana_log_prob
from sampling_based_inference.targets.gaussian_mixture import gaussian_mixture_log_prob
from sampling_based_inference.transition_animation import (
    NUTS_DETAILED_STEPS,
    FrameLayout,
    export_hmc_frames,
    export_langevin_frames,
    export_nuts_frames,
)
from sampling_based_inference.visualization import evaluate_target_grid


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


class Output(StrEnum):
    ALL = "all"
    STATIC = "static"
    FRAMES = "frames"


_SLIDE_TITLES = {
    Sampler.MH: "Metropolis--Hastings",
    Sampler.ULA: "Unadjusted Langevin algorithm",
    Sampler.MALA: "Metropolis-adjusted Langevin algorithm",
    Sampler.HMC: "Hamiltonian Monte Carlo",
    Sampler.NUTS: "The No-U-Turn Sampler",
}


def run_plots(
    sampler: Sampler,
    target: Target,
    output_dir: Path,
    *,
    only: Output = Output.ALL,
    draws: int = 1000,
    frame_marginals: bool = True,
) -> None:
    animate = only != Output.STATIC
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    targets = (Target.BANANA, Target.GAUSSIAN) if target == Target.ALL else (target,)
    for current in targets:
        banana = current == Target.BANANA
        if banana:
            log_prob = banana_log_prob
            start = jnp.array([0.0, 1.2])
            limits = (-6.0, 6.0)
            summary_start = jnp.array([-2.0, -0.5])
            # Integrate across the curved tails, beyond the visible plot.
            x, y = np.linspace(-12, 12, 601), np.linspace(-36, 8, 1101)
        else:
            log_prob = partial(
                gaussian_mixture_log_prob,
                means=jnp.array([[0.0, 0.0]]),
                covariance=jnp.array([[[1.0, 0.9], [0.9, 1.0]]]),
            )
            start = jnp.array([-2.0, -2.0])
            limits = (-4.25, 4.25)
            summary_start = start
            x = y = np.linspace(-8, 8, 401)

        coverage_xlim, coverage_ylim = (
            ((-5.5, 5.5), (-4.5, 3.0)) if banana else (limits, limits)
        )
        grid = evaluate_target_grid(log_prob, x, y)
        summary_log_prob = jax.jit(log_prob)
        runners = {
            Sampler.MH: (
                demos.run_mh_demo,
                run_mh,
                {"step_size": 1.0 if banana else 0.5},
            ),
            Sampler.ULA: (
                demos.run_ula_demo,
                run_unadjusted_langevin,
                {"step_size": 0.1},
            ),
            Sampler.MALA: (
                demos.run_mala_demo,
                run_adjusted_langevin,
                {"step_size": 0.1},
            ),
            Sampler.HMC: (
                demos.run_hmc_demo,
                run_hmc,
                {"step_size": 0.1, "num_integration_steps": 8},
            ),
            Sampler.NUTS: (
                demos.run_nuts_demo,
                run_nuts,
                {"step_size": 0.1, "max_tree_depth": 6},
            ),
        }
        methods = runners if sampler == Sampler.ALL else (sampler,)
        suffix = "_banana" if banana else ""
        for method in methods:
            run_path_demo, sample, settings = runners[method]
            if only != Output.FRAMES:
                run_path_demo(
                    log_prob,
                    start,
                    num_steps=100,
                    **settings,
                    axis_limits=(-7.0, 6.0)
                    if banana and method == Sampler.NUTS
                    else limits,
                    output_path=output_dir / f"{method}{suffix}_path.pdf",
                )
            recording = {}
            if animate and method == Sampler.HMC:
                sample = run_hmc_with_trace
            elif animate and method == Sampler.NUTS:
                sample = run_nuts_with_trace
                recording = {"trace_steps": NUTS_DETAILED_STEPS}
            chain = sample(
                initial_theta=summary_start,
                log_prob=summary_log_prob,
                num_steps=draws,
                rng_key=jax.random.key(42),
                **settings,
                **recording,
            )
            # ULA returns positions directly. Other samplers return them first.
            positions = chain if method == Sampler.ULA else chain[0]
            label = "Random-walk MH" if banana and method == Sampler.MH else method.name
            target_label = "the banana target" if banana else "a correlated Gaussian"
            title = f"{label} on {target_label}"
            x_label_edge_fraction = 0.65 if banana else None
            if method in (Sampler.MH, Sampler.MALA, Sampler.HMC):
                accepted = chain[1]
                logging.getLogger(__name__).info(
                    "%s: accepted %d of %d summary proposals.",
                    title,
                    accepted.sum(),
                    accepted.size,
                )
            slide_title = _SLIDE_TITLES[method]
            if animate:
                frame_dir = output_dir / "animations" / method / current
                layout = FrameLayout(
                    grid,
                    coverage_xlim,
                    coverage_ylim,
                    frame_marginals,
                    x_label_edge_fraction if frame_marginals else None,
                )
                if method == Sampler.MH:
                    export_mh_frames(
                        grid,
                        chain,
                        step_size=settings["step_size"],
                        limits=coverage_xlim,
                        title=title,
                        output_dir=frame_dir,
                        show_marginals=frame_marginals,
                        ylim=coverage_ylim,
                        x_label_edge_fraction=layout.x_label_edge_fraction,
                    )
                elif method in (Sampler.ULA, Sampler.MALA):
                    export_langevin_frames(
                        layout,
                        positions,
                        log_prob=summary_log_prob,
                        step_size=settings["step_size"],
                        adjustment=chain if method == Sampler.MALA else None,
                        output_dir=frame_dir,
                        slide_title=slide_title,
                    )
                elif method == Sampler.HMC:
                    export_hmc_frames(
                        layout, *chain, output_dir=frame_dir, slide_title=slide_title
                    )
                else:
                    export_nuts_frames(
                        layout, chain, output_dir=frame_dir, slide_title=slide_title
                    )
            if only == Output.FRAMES:
                continue
            summaries = [(f"{method}_{current}_summary_marginals.pdf", True)]
            if banana and method == Sampler.MH:
                summaries.append(("mh_banana_summary.pdf", False))
            for filename, show_marginals in summaries:
                summary = output_dir / filename
                demos.save_coverage_summary(
                    grid,
                    positions,
                    axis_limits=coverage_xlim,
                    title=title if method == Sampler.MH else None,
                    output_path=summary,
                    show_marginals=show_marginals,
                    ylim=coverage_ylim,
                    x_label_edge_fraction=(
                        x_label_edge_fraction if show_marginals else None
                    ),
                    fixed_marginals=method != Sampler.MH,
                )
                if method != Sampler.MH:
                    write_final_slide(
                        summary,
                        output_dir / f"{method}_{current}_final_slide.tex",
                        slide_title,
                    )


app = typer.Typer(add_completion=False)


@app.command(no_args_is_help=True)
def generate(
    sampler: Annotated[Sampler, typer.Argument(help="Sampler to plot, or all five.")],
    target: Annotated[
        Target, typer.Option(help="Target distribution, or both.")
    ] = Target.BANANA,
    only: Annotated[
        Output, typer.Option(help="Select static PDFs, animation frames, or both.")
    ] = Output.ALL,
    draws: Annotated[
        int,
        typer.Option(min=1, help="Transitions for coverage summaries and animations."),
    ] = 1000,
    frame_marginals: Annotated[
        bool,
        typer.Option(
            "--frame-marginals/--no-frame-marginals",
            help="Display marginal histograms in animation frames.",
        ),
    ] = True,
) -> None:
    """Generate the selected sampler figures in outputs/."""
    run_plots(
        sampler,
        target,
        Path("outputs"),
        only=only,
        draws=draws,
        frame_marginals=frame_marginals,
    )
