"""Generate presentation figures for one sampler or the full collection."""

import hashlib
import logging
import math
from contextlib import nullcontext
from enum import StrEnum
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
from sampling_based_inference.samplers.hamiltonian import run_hmc_with_trace
from sampling_based_inference.samplers.integrators import MINIMAL_NORM_SUBSTEPS
from sampling_based_inference.samplers.microcanonical import (
    MicrocanonicalResult,
    MicrocanonicalTrace,
    MomentumRefresh,
)
from sampling_based_inference.sampling import (
    DEFAULT_SEED,
    MICROCANONICAL,
    SAMPLER_RUNNERS,
    SAMPLERS,
    TARGETS,
    Sampler,
    SamplerSettings,
    Target,
    default_sampler_settings,
    draws_for_budget,
    target_definition,
    unpack_chain,
)
from sampling_based_inference.transition_animation import (
    NUTS_DETAILED_STEPS,
    FrameLayout,
    export_hmc_frames,
    export_langevin_frames,
    export_microcanonical_frames,
    export_nuts_frames,
)
from sampling_based_inference.visualization import evaluate_target_grid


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
_TRACE_FORMAT_VERSION = 1


def _microcanonical_overrides(
    sampler: Sampler,
    only: Output,
    step_size: float | None,
    bounce_interval: int | None,
    decoherence_length: float | None,
    save_trace: bool,
) -> dict[Sampler, SamplerSettings]:
    selected = MICROCANONICAL if sampler == Sampler.ALL else (sampler,)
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

    overrides: dict[Sampler, SamplerSettings] = {
        method: {} for method in MICROCANONICAL
    }
    if step_size is not None:
        for settings in overrides.values():
            settings["step_size"] = step_size
    if bounce_interval is not None:
        overrides[Sampler.MCHMC]["bounce_interval"] = bounce_interval
    if decoherence_length is not None:
        overrides[Sampler.MCLMC]["decoherence_length"] = decoherence_length
    return overrides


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
        seed=DEFAULT_SEED,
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
    methods = SAMPLERS if sampler == Sampler.ALL else (sampler,)
    targets = TARGETS if target == Target.ALL else (target,)
    if budget is not None and draws is not None:
        raise typer.BadParameter(
            "Use either --budget or --draws.", param_hint="--budget"
        )

    replayed, replayed_summary_digest = None, None
    if replay_trace is not None:
        if sampler not in MICROCANONICAL or target == Target.ALL:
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
    overrides = _microcanonical_overrides(
        sampler,
        only,
        microcanonical_step_size,
        bounce_interval,
        decoherence_length,
        save_trace,
    )
    settings_by_pair = {
        (method, current): default_sampler_settings(method, current)
        | overrides.get(method, {})
        for current in targets
        for method in methods
    }
    try:
        draw_counts = (
            {
                (method, current): draws_for_budget(method, settings, budget)
                for (method, current), settings in settings_by_pair.items()
            }
            if budget is not None
            else {}
        )
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--budget") from error

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    path_demos = {
        Sampler.MH: demos.run_mh_demo,
        Sampler.ULA: demos.run_ula_demo,
        Sampler.MALA: demos.run_mala_demo,
        Sampler.HMC: demos.run_hmc_demo,
        Sampler.NUTS: demos.run_nuts_demo,
    }
    for current in targets:
        banana = current == Target.BANANA
        log_prob, summary_start, (coverage_xlim, coverage_ylim) = target_definition(
            current
        )
        if banana:
            start = jnp.array([0.0, 1.2])
            limits = (-6.0, 6.0)
            # Integrate across the curved tails, beyond the visible plot.
            x, y = np.linspace(-12, 12, 601), np.linspace(-36, 8, 1101)
        else:
            start = summary_start
            limits = coverage_xlim
            x = y = np.linspace(-8, 8, 401)

        grid = evaluate_target_grid(log_prob, x, y)
        summary_log_prob = jax.jit(log_prob)
        suffix = "_banana" if banana else ""
        for method in methods:
            is_microcanonical = method in MICROCANONICAL
            animate = only != Output.STATIC
            path = output_dir / f"{method}{suffix}_path.pdf"
            settings = settings_by_pair[method, current]
            sample = SAMPLER_RUNNERS[method]
            recording = {}
            if is_microcanonical:
                recording = {"record_trajectories": animate or save_trace}
            else:
                if only != Output.FRAMES:
                    path_demos[method](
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
            num_steps = draw_counts.get(
                (method, current), 1000 if draws is None else draws
            )
            chain = replayed
            if chain is None:
                chain = sample(
                    initial_theta=summary_start,
                    log_prob=summary_log_prob,
                    num_steps=num_steps,
                    rng_key=jax.random.key(DEFAULT_SEED),
                    **settings,
                    **recording,
                )
            chain, positions, budget_used = unpack_chain(method, settings, chain)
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
