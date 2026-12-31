"""Generate presentation figures for one sampler or the full collection."""

import hashlib
import logging
import math
from contextlib import nullcontext
from enum import StrEnum
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from zipfile import BadZipFile

import jax
import jax.numpy as jnp
import numpy as np
import typer

from sampling_based_inference import demos
from sampling_based_inference.animation import export_mh_frames, write_final_slide
from sampling_based_inference.samplers.hamiltonian import run_hmc, run_hmc_with_trace
from sampling_based_inference.samplers.integrators import MINIMAL_NORM_SUBSTEPS
from sampling_based_inference.samplers.langevin import (
    run_adjusted_langevin,
    run_unadjusted_langevin,
)
from sampling_based_inference.samplers.metropolis_hastings import run_mh
from sampling_based_inference.samplers.microcanonical import (
    DEFAULT_BOUNCE_INTERVAL,
    DEFAULT_DECOHERENCE_LENGTH,
    DEFAULT_STEP_SIZE,
    MicrocanonicalResult,
    MicrocanonicalTrace,
    MomentumRefresh,
    run_mchmc,
    run_mclmc,
)
from sampling_based_inference.samplers.nuts import run_nuts_with_cost
from sampling_based_inference.targets.banana import banana_log_prob
from sampling_based_inference.targets.gaussian_mixture import gaussian_mixture_log_prob
from sampling_based_inference.transition_animation import (
    NUTS_DETAILED_STEPS,
    FrameLayout,
    export_hmc_frames,
    export_langevin_frames,
    export_microcanonical_frames,
    export_nuts_frames,
)
from sampling_based_inference.visualization import evaluate_target_grid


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
    Sampler.MCHMC: "Microcanonical Hamiltonian Monte Carlo",
    Sampler.MCLMC: "Microcanonical Langevin Monte Carlo",
}
_MICROCANONICAL = (Sampler.MCHMC, Sampler.MCLMC)
_COVERAGE_SEED = 42
_TRACE_FORMAT_VERSION = 1
_HMC_LEAPFROG_STEPS = 8
_FIXED_DRAW_COSTS = {
    Sampler.MH: 1,
    Sampler.ULA: 1,
    Sampler.MALA: 1,
    Sampler.HMC: _HMC_LEAPFROG_STEPS,
    Sampler.MCHMC: 2,
    Sampler.MCLMC: 2,
}


def _microcanonical_runners(
    sampler: Sampler,
    only: Output,
    step_size: float | None,
    bounce_interval: int | None,
    decoherence_length: float | None,
    save_trace: bool,
):
    selected = _MICROCANONICAL if sampler == Sampler.ALL else (sampler,)
    mchmc_selected = Sampler.MCHMC in selected
    mclmc_selected = Sampler.MCLMC in selected
    any_microcanonical = mchmc_selected or mclmc_selected
    for supplied, applicable, flag in (
        (step_size is not None, any_microcanonical, "--microcanonical-step-size"),
        (bounce_interval is not None, mchmc_selected, "--bounce-interval"),
        (decoherence_length is not None, mclmc_selected, "--decoherence-length"),
        (save_trace, any_microcanonical and only != Output.FRAMES, "--save-trace"),
    ):
        if supplied and not applicable:
            raise typer.BadParameter(
                "Select a sampler and output that use this option.",
                param_hint=flag,
            )
    for value, flag in (
        (step_size, "--microcanonical-step-size"),
        (decoherence_length, "--decoherence-length"),
    ):
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            raise typer.BadParameter("Use a positive finite value.", param_hint=flag)
    if bounce_interval is not None and bounce_interval < 1:
        raise typer.BadParameter(
            "Use a positive integer.", param_hint="--bounce-interval"
        )

    runners = {}
    step_size = DEFAULT_STEP_SIZE if step_size is None else step_size
    if mchmc_selected:
        runners[Sampler.MCHMC] = (
            run_mchmc,
            {
                "step_size": step_size,
                "bounce_interval": (
                    DEFAULT_BOUNCE_INTERVAL
                    if bounce_interval is None
                    else bounce_interval
                ),
            },
        )
    if mclmc_selected:
        runners[Sampler.MCLMC] = (
            run_mclmc,
            {
                "step_size": step_size,
                "decoherence_length": (
                    DEFAULT_DECOHERENCE_LENGTH
                    if decoherence_length is None
                    else decoherence_length
                ),
            },
        )
    return runners


def _write_microcanonical_trace(
    destination: Path,
    summary: Path,
    result: MicrocanonicalResult,
    sampler: Sampler,
    target: Target,
    settings: dict[str, float | int],
) -> None:
    if result.trace is None:
        raise ValueError("A recorded chain is required to save a trace.")
    np.savez_compressed(
        destination,
        format_version=_TRACE_FORMAT_VERSION,
        sampler=str(sampler),
        target=str(target),
        seed=_COVERAGE_SEED,
        summary_sha256=hashlib.sha256(summary.read_bytes()).hexdigest(),
        positions=result.positions,
        total_gradient_evaluations=result.gradient_evaluations,
        **settings,
        **result.trace._asdict(),
    )


def _read_microcanonical_trace(
    path: Path, sampler: Sampler, target: Target
) -> tuple[MicrocanonicalResult, str]:
    if path.suffix.lower() != ".npz":
        raise typer.BadParameter(
            "Select a saved .npz trace.", param_hint="--replay-trace"
        )
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive["format_version"].item() != _TRACE_FORMAT_VERSION:
                raise ValueError("Unsupported trace format version.")
            if (archive["sampler"].item(), archive["target"].item()) != (
                sampler,
                target,
            ):
                raise ValueError("The sampler and target must match the saved trace.")
            positions = archive["positions"]
            gradients = int(archive["total_gradient_evaluations"].item())
            summary_digest = str(archive["summary_sha256"].item())
            fields = {name: archive[name] for name in MicrocanonicalTrace._fields}
            substep_types = tuple(fields.pop("substep_types").tolist())
            trace = MicrocanonicalTrace(substep_types=substep_types, **fields)
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as error:
        raise typer.BadParameter(
            f"Could not load {path.name}. {error}", param_hint="--replay-trace"
        ) from error

    draws = len(positions) - 1 if positions.ndim == 2 else 0
    checkpoints = len(MINIMAL_NORM_SUBSTEPS) + 1
    expected_shapes = (
        (positions, (draws + 1, 2)),
        (trace.substep_positions, (draws, checkpoints, 2)),
        (trace.substep_directions, (draws, checkpoints, 2)),
        (trace.final_directions, (draws, 2)),
        (trace.refresh_types, (draws,)),
        (trace.refresh_noise, (draws, 2)),
        (trace.refresh_direction_scale, ()),
        (trace.refresh_noise_scale, ()),
    )
    if (
        draws < 1
        or trace.substep_types != MINIMAL_NORM_SUBSTEPS
        or any(array.shape != shape for array, shape in expected_shapes)
        or any(
            array.dtype.kind not in "iuf" or not np.isfinite(array).all()
            for array, _ in expected_shapes
        )
        or not np.isin(trace.refresh_types, tuple(MomentumRefresh)).all()
        or not np.array_equal(trace.substep_positions[:, 0], positions[:-1])
        or not np.array_equal(trace.substep_positions[:, -1], positions[1:])
    ):
        raise typer.BadParameter(
            "The trace does not contain a complete two-dimensional run.",
            param_hint="--replay-trace",
        )
    return MicrocanonicalResult(positions, trace, gradients), summary_digest


def run_plots(
    sampler: Sampler,
    target: Target,
    output_dir: Path,
    *,
    only: Output = Output.ALL,
    draws: int | None = None,
    budget: int | None = None,
    frame_marginals: bool = True,
    microcanonical_step_size: float | None = None,
    bounce_interval: int | None = None,
    decoherence_length: float | None = None,
    save_trace: bool = False,
    replay_trace: Path | None = None,
) -> None:
    methods = tuple(method for method in Sampler if method != Sampler.ALL)
    if sampler != Sampler.ALL:
        methods = (sampler,)
    if budget is not None:
        if draws is not None:
            raise typer.BadParameter(
                "Use either --budget or --draws.", param_hint="--budget"
            )
        for method in methods:
            minimum = _FIXED_DRAW_COSTS.get(method, 1)
            if budget < minimum:
                raise typer.BadParameter(
                    f"{method} requires a budget of at least {minimum} for one draw.",
                    param_hint="--budget",
                )

    replayed, replayed_summary_digest = None, None
    if replay_trace is not None:
        if sampler not in _MICROCANONICAL or target == Target.ALL:
            raise typer.BadParameter(
                "Select one microcanonical sampler and one target.",
                param_hint="--replay-trace",
            )
        if save_trace or any(
            option is not None
            for option in (
                draws,
                budget,
                microcanonical_step_size,
                bounce_interval,
                decoherence_length,
            )
        ):
            raise typer.BadParameter(
                "Replay uses the saved draws and settings.", param_hint="--replay-trace"
            )
        replayed, replayed_summary_digest = _read_microcanonical_trace(
            replay_trace, sampler, target
        )
    microcanonical = _microcanonical_runners(
        sampler,
        only,
        microcanonical_step_size,
        bounce_interval,
        decoherence_length,
        save_trace,
    )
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
                {"step_size": 0.1, "num_integration_steps": _HMC_LEAPFROG_STEPS},
            ),
            Sampler.NUTS: (
                demos.run_nuts_demo,
                run_nuts_with_cost,
                {"step_size": 0.1, "max_tree_depth": 6},
            ),
        }
        suffix = "_banana" if banana else ""
        for method in methods:
            is_microcanonical = method in microcanonical
            animate = only != Output.STATIC
            path = output_dir / f"{method}{suffix}_path.pdf"
            recording = {}
            if is_microcanonical:
                sample, settings = microcanonical[method]
                recording = {"record_trajectories": animate or save_trace}
            else:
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
                        output_path=path,
                    )
                if animate and method == Sampler.HMC:
                    sample = run_hmc_with_trace
                elif method == Sampler.NUTS:
                    recording = {
                        "budget": budget,
                        "trace_steps": NUTS_DETAILED_STEPS if animate else 0,
                    }
            cost_per_draw = _FIXED_DRAW_COSTS.get(method)
            num_steps = 1000 if draws is None else draws
            if budget is not None:
                num_steps = None if cost_per_draw is None else budget // cost_per_draw
            chain = replayed
            if chain is None:
                chain = sample(
                    initial_theta=summary_start,
                    log_prob=summary_log_prob,
                    num_steps=num_steps,
                    rng_key=jax.random.key(_COVERAGE_SEED),
                    **settings,
                    **recording,
                )
            if cost_per_draw is None:
                chain, budget_used = chain
                positions = chain.positions
            else:
                positions = chain if method == Sampler.ULA else chain[0]
                budget_used = (len(positions) - 1) * cost_per_draw
            logging.getLogger(__name__).info(
                "%s on %s, retained draws %d, nominal budget used %d%s",
                method,
                current,
                len(positions) - 1,
                budget_used,
                f", requested budget {budget}" if budget is not None else "",
            )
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
            if is_microcanonical and only != Output.FRAMES:
                demos.save_chain_path(
                    log_prob,
                    positions[:101],
                    title=slide_title,
                    axis_limits=limits,
                    output_path=path,
                )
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
                elif is_microcanonical:
                    export_microcanonical_frames(
                        layout, chain, output_dir=frame_dir, slide_title=slide_title
                    )
                else:
                    export_nuts_frames(
                        layout, chain, output_dir=frame_dir, slide_title=slide_title
                    )
            if only == Output.FRAMES:
                continue
            archive_requested = is_microcanonical and save_trace
            staging = (
                TemporaryDirectory(dir=output_dir)
                if archive_requested
                else nullcontext(output_dir)
            )
            with staging as directory:
                directory = Path(directory)
                coverage = directory / f"{method}_{current}_summary_marginals.pdf"
                summaries = [(coverage, True)]
                if banana and method == Sampler.MH:
                    summaries.append((directory / "mh_banana_summary.pdf", False))
                for summary, show_marginals in summaries:
                    if (
                        replayed_summary_digest is not None
                        and summary.is_file()
                        and hashlib.sha256(summary.read_bytes()).hexdigest()
                        == replayed_summary_digest
                    ):
                        continue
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
                slide = directory / f"{method}_{current}_final_slide.tex"
                if method != Sampler.MH:
                    write_final_slide(coverage, slide, slide_title)
                if archive_requested:
                    archive = directory / f"{method}_{current}_trace.npz"
                    _write_microcanonical_trace(
                        archive, coverage, chain, method, current, settings
                    )
                    for artifact in (coverage, slide, archive):
                        artifact.replace(output_dir / artifact.name)
                    logging.getLogger(__name__).info(
                        "Saved %s", output_dir / archive.name
                    )


app = typer.Typer(add_completion=False)


@app.command(no_args_is_help=True)
def generate(
    sampler: Annotated[Sampler, typer.Argument(help="Sampler to plot, or all.")],
    target: Annotated[
        Target, typer.Option(help="Target distribution, or both.")
    ] = Target.BANANA,
    only: Annotated[
        Output, typer.Option(help="Select static PDFs, animation frames, or both.")
    ] = Output.ALL,
    draws: Annotated[
        int | None,
        typer.Option(min=1, help="Transitions to sample (default 1000)."),
    ] = None,
    budget: Annotated[
        int | None,
        typer.Option(min=1, help="Nominal evaluation budget per sampler and target."),
    ] = None,
    frame_marginals: Annotated[
        bool,
        typer.Option(
            "--frame-marginals/--no-frame-marginals",
            help="Display marginal histograms in animation frames.",
        ),
    ] = True,
    microcanonical_step_size: Annotated[
        float | None, typer.Option(help="Step size for MCHMC and MCLMC.")
    ] = None,
    bounce_interval: Annotated[
        int | None, typer.Option(min=1, help="Draws between MCHMC direction refreshes.")
    ] = None,
    decoherence_length: Annotated[
        float | None, typer.Option(help="Momentum decoherence length for MCLMC.")
    ] = None,
    save_trace: Annotated[
        bool, typer.Option(help="Save a microcanonical trace beside its coverage PDF.")
    ] = False,
    replay_trace: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="Use the saved draws and settings from a microcanonical trace.",
        ),
    ] = None,
) -> None:
    """Generate the selected sampler figures in outputs/."""
    run_plots(
        sampler,
        target,
        Path("outputs"),
        only=only,
        draws=draws,
        budget=budget,
        frame_marginals=frame_marginals,
        microcanonical_step_size=microcanonical_step_size,
        bounce_interval=bounce_interval,
        decoherence_length=decoherence_length,
        save_trace=save_trace,
        replay_trace=replay_trace,
    )
