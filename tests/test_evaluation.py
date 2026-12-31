import csv
import json

import jax.numpy as jnp
import numpy as np
import pytest
from typer.testing import CliRunner

from sampling_based_inference import cli, evaluation, evaluation_cli
from sampling_based_inference.evaluation import (
    EvaluationCase,
    empirical_bin_probabilities,
    evaluate_runs,
    overlap_grid,
    overlap_score,
)
from sampling_based_inference.sampling import (
    DEFAULT_SEED,
    SAMPLER_RUNNERS,
    SAMPLERS,
    Sampler,
    Target,
    default_sampler_settings,
    draws_for_budget,
    target_definition,
)


def test_overlap_for_identical_disjoint_and_partially_shared_mass():
    true = np.array([0.75, 0.25, 0])
    assert overlap_score(true, true) == 100
    assert overlap_score(true, np.array([0, 0, 1])) == 0
    assert overlap_score(true, np.array([0.5, 0.25, 0.25])) == 75


def test_absolute_bin_mass_edges_and_overflow_exclude_the_start():
    def uniform_log_prob(theta):
        inside = jnp.all((theta >= 0) & (theta <= 2))
        return jnp.where(inside, -np.log(4), -jnp.inf)

    grid = overlap_grid(uniform_log_prob, ((0, 1), (0, 1)), grid_size=2)
    np.testing.assert_allclose(grid.probabilities, [1 / 16] * 4 + [3 / 4])
    positions = np.array(
        [[25, 25], [0, 0], [0.5, 0.5], [1, 1], [1.01, 0], [0.25, 0.75]]
    )
    empirical = empirical_bin_probabilities(positions, grid)
    np.testing.assert_array_equal(empirical, [0.2, 0.2, 0, 0.4, 0.2])


@pytest.mark.parametrize("target", [Target.BANANA, Target.GAUSSIAN])
def test_default_grid_matches_independent_target_draws(target):
    log_prob, _, bounds = target_definition(target)
    grid = overlap_grid(log_prob, bounds)
    assert grid.probabilities.shape == (15**2 + 1,)
    assert np.all(grid.probabilities >= 0)
    assert grid.probabilities.sum() == pytest.approx(1, abs=1e-12)

    rng = np.random.default_rng(42)
    if target == Target.BANANA:
        u, v = rng.multivariate_normal([0, 4], [[1, 0.5], [0.5, 1]], size=100_000).T
        x = 2 * u
        draws = np.column_stack((x, v / 2 - 0.2 * (x**2 + 4)))
        assert grid.probabilities[-1] == pytest.approx(0.00929, rel=0.005)
    else:
        draws = rng.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], size=100_000)
        assert grid.probabilities[-1] == pytest.approx(3.62e-5, rel=0.01)

    empirical = empirical_bin_probabilities(np.vstack(([0, 0], draws)), grid)
    assert overlap_score(grid.probabilities, empirical) > 97


def _read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_evaluate_all_pairs_overrides_and_reproducibility(tmp_path):
    runner = CliRunner()
    common = ["--budget", "13", "--runs", "2", "--seed", "117", "--grid-size", "5"]
    hmc_options = ["--hmc-leapfrog-steps", "5", "--hmc-step-size", "0.2"]
    all_output = tmp_path / "all.csv"
    outcome = runner.invoke(
        evaluation_cli.app,
        [
            "--sampler",
            "all",
            "--target",
            "all",
            "--output",
            str(all_output),
            *common,
            *hmc_options,
            "--mh-step-size",
            "0.7",
            "--nuts-max-tree-depth",
            "2",
            "--nuts-max-delta-energy",
            "500",
            "--mchmc-step-size",
            "0.08",
            "--mchmc-bounce-interval",
            "2",
            "--mclmc-step-size",
            "0.12",
            "--mclmc-decoherence-length",
            "0.8",
        ],
    )
    assert outcome.exit_code == 0, outcome.output
    assert "Mean overlap" in outcome.output and "Std dev" in outcome.output
    rows = _read_rows(all_output)
    assert len(rows) == 28
    assert sorted(int(row["seed"]) for row in rows) == list(range(117, 145))
    assert {row["target"] for row in rows} == {"banana", "gaussian"}
    assert {row["sampler"] for row in rows} == set(SAMPLERS)
    for row in rows:
        assert row["grid_size"] == "5" and row["requested_budget"] == "13"
        assert 0 <= float(row["overlap_score"]) <= 100
        parameters = json.loads(row["parameters"])
        if row["sampler"] == "hmc":
            assert parameters == {"step_size": 0.2, "num_integration_steps": 5}
            assert row["retained_draws"] == "2" and row["nominal_budget_used"] == "10"
        elif row["sampler"] == "nuts":
            assert parameters["max_tree_depth"] == 2
            assert parameters["max_delta_energy"] == 500
            assert 13 <= int(row["nominal_budget_used"]) <= 15
        elif row["sampler"] == "mchmc":
            assert parameters == {"step_size": 0.08, "bounce_interval": 2}
        elif row["sampler"] == "mclmc":
            assert parameters == {"step_size": 0.12, "decoherence_length": 0.8}
        elif row["sampler"] == "mh":
            assert parameters["step_size"] == 0.7

    hmc_rows = [
        row for row in rows if row["sampler"] == "hmc" and row["target"] == "gaussian"
    ]
    for name in ("hmc.csv", "hmc_repeat.csv"):
        path = tmp_path / name
        result = runner.invoke(
            evaluation_cli.app,
            [
                "--sampler",
                "hmc",
                "--target",
                "gaussian",
                "--output",
                str(path),
                *common,
                *hmc_options,
            ],
        )
        assert result.exit_code == 0, result.output
        assert _read_rows(path) == hmc_rows


def test_nuts_keeps_a_full_transition_with_a_budget_of_one(tmp_path):
    path = tmp_path / "nuts.csv"
    result = CliRunner().invoke(
        evaluation_cli.app,
        ["--sampler", "nuts", "--budget", "1", "--runs", "1", "--output", str(path)],
    )
    assert result.exit_code == 0, result.output
    (row,) = _read_rows(path)
    assert row["retained_draws"] == "1"
    assert int(row["nominal_budget_used"]) > 1
    assert "0.000" in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--budget", "0"], "--budget"),
        (["--budget", "7"], "hmc requires a budget of at least 8"),
        (
            ["--budget", "8", "--hmc-leapfrog-steps", "9"],
            "hmc requires a budget of at least 9",
        ),
        (["--budget", "8", "--mh-step-size", "nan"], "Use a positive finite value"),
        (
            ["--budget", "8", "--sampler", "mh", "--ula-step-size", "0.2"],
            "Select ula or all",
        ),
        (["--budget", "8", "--grid-size", "0"], "--grid-size"),
        (["--budget", "8", "--runs", "0"], "--runs"),
        (
            ["--budget", "8", "--seed", str(2**32 - 1)],
            "Run seeds exceed the 32-bit range",
        ),
    ],
)
def test_invalid_options_leave_no_output(tmp_path, args, message):
    path = tmp_path / "invalid.csv"
    result = CliRunner().invoke(evaluation_cli.app, [*args, "--output", str(path)])
    assert result.exit_code == 2, result.output
    assert message in result.output
    assert not path.exists()


def test_evaluation_preserves_csv_rows_on_failure_and_refuses_overwrite(
    monkeypatch, tmp_path
):
    path = tmp_path / "partial.csv"
    call = 0

    def sample_ula(**kwargs):
        nonlocal call
        call += 1
        if call == 2:
            assert len(_read_rows(path)) == 1
            return np.array([[0, 0], [np.nan, 0]])
        return np.array([[0, 0], [0, 0]])

    monkeypatch.setitem(SAMPLER_RUNNERS, Sampler.ULA, sample_ula)
    runner = CliRunner()
    args = ["--sampler", "ula", "--budget", "1", "--runs", "2", "--output", str(path)]
    result = runner.invoke(evaluation_cli.app, args)
    assert result.exit_code == 1, result.output
    assert "ula on banana, run 2, seed 58" in result.output
    assert "non-finite retained draws" in result.output
    csv_contents = path.read_bytes()
    repeated = runner.invoke(evaluation_cli.app, args)
    assert repeated.exit_code == 2, repeated.output
    assert "Choose a new CSV file" in repeated.output
    assert path.read_bytes() == csv_contents


def test_evaluation_and_plotting_use_same_chains_for_identical_keys(
    monkeypatch, tmp_path
):
    plotted = {}
    evaluated = []

    def record_summary(grid, positions, *, output_path, **kwargs):
        if output_path.name.endswith("_summary_marginals.pdf"):
            plotted[output_path.name.split("_", 1)[0]] = positions

    def skip_output(*args, **kwargs):
        pass

    for sampler in ("mh", "ula", "mala", "hmc", "nuts"):
        monkeypatch.setattr(cli.demos, f"run_{sampler}_demo", skip_output)
    monkeypatch.setattr(cli.demos, "save_chain_path", skip_output)
    monkeypatch.setattr(cli.demos, "save_coverage_summary", record_summary)
    monkeypatch.setattr(cli, "write_final_slide", skip_output)
    monkeypatch.setattr(cli, "evaluate_target_grid", lambda *_: object())
    cli.run_plots(
        Sampler.ALL, Target.BANANA, tmp_path, budget=13, only=cli.Output.STATIC
    )

    def record_empirical(positions, grid):
        evaluated.append(positions)
        return empirical_bin_probabilities(positions, grid)

    monkeypatch.setattr(evaluation, "empirical_bin_probabilities", record_empirical)
    monkeypatch.setattr(evaluation, "evaluation_seed", lambda *args: DEFAULT_SEED)
    cases = []
    for sampler in SAMPLERS:
        params = default_sampler_settings(sampler, Target.BANANA)
        num_steps = draws_for_budget(sampler, params, 13)
        cases.append(EvaluationCase(Target.BANANA, sampler, params, num_steps))
    runs = list(
        evaluate_runs(cases, budget=13, runs=1, seed=DEFAULT_SEED, grid_size=15)
    )
    assert len(runs) == len(plotted) == len(SAMPLERS)
    for run, positions in zip(runs, evaluated, strict=True):
        np.testing.assert_array_equal(positions, plotted[run.sampler])
