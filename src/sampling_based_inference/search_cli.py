"""Prepare immutable random-search plans and run them through Hydra."""

import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from sampling_based_inference.evaluation import DEFAULT_GRID_SIZE
from sampling_based_inference.sampling import DEFAULT_SEED, Sampler, Target
from sampling_based_inference.search_space import PLAN_FILENAME, prepare_plan, read_plan
from sampling_based_inference.tuning_results import aggregate_experiment, write_json

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def prepare(
    output: Annotated[Path, typer.Argument(dir_okay=False, help="New JSON plan file.")],
    sampler: Annotated[
        Sampler, typer.Option(help="Sampler to tune, or all.")
    ] = Sampler.ALL,
    target: Annotated[
        Target, typer.Option(help="Target to tune, or both.")
    ] = Target.BANANA,
    configurations: Annotated[
        int, typer.Option(min=1, help="Configurations per sampler and target.")
    ] = 1000,
    runs: Annotated[
        int, typer.Option(min=1, help="Independent chains per configuration.")
    ] = 5,
    budget: Annotated[
        int, typer.Option(min=1, help="Nominal budget per chain.")
    ] = 5000,
    search_seed: Annotated[
        int, typer.Option(min=0, help="Seed for drawing parameters.")
    ] = 2027,
    seed: Annotated[
        int, typer.Option(min=0, help="Base seed for the chains.")
    ] = DEFAULT_SEED,
    grid_size: Annotated[
        int, typer.Option(min=1, help="Overlap bins per axis.")
    ] = DEFAULT_GRID_SIZE,
) -> None:
    """Draw reproducible parameter tuples and save them before sampling."""
    try:
        plan = prepare_plan(
            sampler=sampler,
            target=target,
            configurations=configurations,
            runs=runs,
            budget=budget,
            grid_size=grid_size,
            search_seed=search_seed,
            chain_seed=seed,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            json.dump(plan, file, indent=2, allow_nan=False)
            file.write("\n")
    except (OSError, ValueError) as error:
        typer.echo(f"Could not prepare search. {error}", err=True)
        raise typer.Exit(1) from error

    total = len(plan["candidates"])
    typer.echo(
        f"Saved {total:,} configurations for {total * runs:,} chains to {output}"
    )


def _launch_search(output: Path, plan: dict, workers: int) -> Counter:
    total = len(plan["candidates"])
    snapshot = output / PLAN_FILENAME
    log_path = output / "search.log"
    command = [
        sys.executable,
        "-c",
        "from sampling_based_inference.tuning import main; main()",
        "-m",
        f"search_plan={json.dumps(str(snapshot))}",
        f"candidate_index=range(0,{total})",
        f"runs={plan['runs']}",
        f"execution.workers={workers}",
        f"hydra.sweep.dir={json.dumps(str(output))}",
    ]
    finished = set()
    counts = Counter()
    typer.echo(
        f"Running {total:,} configurations with {workers} workers. Logs at {log_path}"
    )
    with log_path.open("x", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
            while True:
                try:
                    exit_code = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    exit_code = None
                for path in (output / "jobs").glob("*/summary.json"):
                    if path not in finished:
                        counts[
                            json.loads(path.read_text(encoding="utf-8"))["status"]
                        ] += 1
                        finished.add(path)
                typer.echo(
                    f"{len(finished):,}/{total:,} finished "
                    f"({counts['complete']:,} complete, {counts['failed']:,} failed)"
                )
                if exit_code is not None:
                    break
    if exit_code or len(finished) != total:
        raise RuntimeError(f"Hydra stopped with exit code {exit_code}. See {log_path}.")
    return counts


@app.command()
def run(
    plan_file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True)
    ],
    workers: Annotated[int, typer.Option(min=1, help="Concurrent Hydra jobs.")] = 1,
    output_dir: Annotated[
        Path | None, typer.Option(help="New experiment directory.")
    ] = None,
) -> None:
    """Evaluate each saved parameter tuple and aggregate the winners."""
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output_dir = plan_file.parent / f"{plan_file.stem}-{stamp}"
    output = output_dir.resolve()

    try:
        plan = read_plan(plan_file.resolve())
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / PLAN_FILENAME, plan)
        counts = _launch_search(output, plan, workers)
        for path in aggregate_experiment(output):
            typer.echo(f"Saved {path}")
        if not counts["complete"]:
            raise RuntimeError("Every configuration failed. See tuning_summary.csv.")
    except (OSError, RuntimeError, ValueError) as error:
        typer.echo(f"Search stopped. {error}", err=True)
        raise typer.Exit(1) from error
