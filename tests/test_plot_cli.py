import hashlib

import numpy as np
import pytest
from typer.testing import CliRunner

from sampling_based_inference import cli
from sampling_based_inference.samplers.metropolis_hastings import MHResult
from sampling_based_inference.samplers.microcanonical import MicrocanonicalResult
from sampling_based_inference.samplers.nuts import NUTSTraceResult


def test_sampler_and_target_selection(monkeypatch):
    path_demos = ("mh", "ula", "mala", "hmc", "nuts")
    samplers = (*path_demos, "mchmc", "mclmc")
    positions = np.zeros((1001, 2))
    grid = object()
    outputs = []
    sampled = []
    recording = []
    momenta = object()
    microcanonical_trace = object()

    def record_demo(*args, output_path, **kwargs):
        assert kwargs["num_steps"] == 100
        outputs.append(output_path.name)

    def fake_sampler(name, *, with_trace=False):
        def sample(*, num_steps, initial_theta, **kwargs):
            assert num_steps == 1000
            sampled.append((name, tuple(initial_theta.tolist())))
            if name in ("mh", "mala"):
                return MHResult(positions, np.ones(num_steps, dtype=bool), None, None)
            if name == "ula":
                return positions
            if name in ("mchmc", "mclmc"):
                assert kwargs["step_size"] == 0.1
                if name == "mchmc":
                    assert kwargs["bounce_interval"] == 10
                else:
                    assert kwargs["decoherence_length"] == 1.0
                trace = microcanonical_trace if kwargs["record_trajectories"] else None
                return MicrocanonicalResult(positions, trace, 2 * num_steps + 1)
            if name == "hmc":
                recording.append(with_trace)
                result = positions, np.ones(num_steps, dtype=bool), None, None
                return (*result, momenta) if with_trace else result
            assert name == "nuts"
            assert kwargs["trace_steps"] == (0 if output_mode == "static" else 6)
            assert kwargs["budget"] is None
            return NUTSTraceResult(positions, [], momenta), 1000

        return sample

    def record_frames(
        target_grid, result, *, output_dir, show_marginals, limits, ylim, **kwargs
    ):
        assert target_grid is grid and result.positions is positions
        assert show_marginals
        assert kwargs["x_label_edge_fraction"] == (
            0.65 if output_dir.name == "banana" else None
        )
        expected = (
            ((-5.5, 5.5), (-4.5, 3.0))
            if output_dir.name == "banana"
            else ((-4.25, 4.25), (-4.25, 4.25))
        )
        assert (limits, ylim) == expected
        outputs.append(f"frames-{output_dir.parent.name}-{output_dir.name}")

    monkeypatch.setattr(cli, "export_mh_frames", record_frames)

    def record_transition_frames(layout, *chain, output_dir, slide_title, **kwargs):
        assert layout.grid is grid and slide_title
        method, target = output_dir.parent.name, output_dir.name
        traced_methods = ("nuts", "mchmc", "mclmc")
        states = chain[0].positions if method in traced_methods else chain[0]
        assert states is positions
        assert layout.show_marginals == ("--no-frame-marginals" not in arguments)
        expected_fraction = (
            0.65 if target == "banana" and layout.show_marginals else None
        )
        assert layout.x_label_edge_fraction == expected_fraction
        if method in ("mala", "ula"):
            adjustment = kwargs["adjustment"]
            if method == "mala":
                assert adjustment.positions is positions
            else:
                assert adjustment is None
        if method == "hmc":
            assert chain[-1] is momenta
        if method in ("mchmc", "mclmc"):
            assert chain[0].trace is microcanonical_trace
        outputs.append(f"frames-{method}-{target}")

    for animation in ("langevin", "hmc", "nuts", "microcanonical"):
        monkeypatch.setattr(cli, f"export_{animation}_frames", record_transition_frames)

    def record_summary(
        target_grid, states, *, axis_limits, output_path, show_marginals, ylim, **kwargs
    ):
        assert target_grid is grid and states is positions
        assert show_marginals == output_path.name.endswith("_summary_marginals.pdf")
        assert kwargs["x_label_edge_fraction"] == (
            0.65 if "banana" in output_path.name and show_marginals else None
        )
        is_mh = output_path.name.startswith("mh_")
        assert (kwargs["title"] is not None) == is_mh
        assert kwargs["fixed_marginals"] != is_mh
        expected = (
            ((-5.5, 5.5), (-4.5, 3.0))
            if "banana" in output_path.name
            else ((-4.25, 4.25), (-4.25, 4.25))
        )
        assert (axis_limits, ylim) == expected
        outputs.append(output_path.name)

    def record_chain_path(log_prob, states, *, output_path, **kwargs):
        assert states.shape == (101, 2)
        assert np.shares_memory(states, positions)
        outputs.append(output_path.name)

    for name in path_demos:
        monkeypatch.setattr(cli.demos, f"run_{name}_demo", record_demo)
    monkeypatch.setattr(cli.demos, "save_chain_path", record_chain_path)
    for name, function in zip(
        samplers,
        (
            "run_mh",
            "run_unadjusted_langevin",
            "run_adjusted_langevin",
            "run_hmc",
            "run_nuts_with_cost",
            "run_mchmc",
            "run_mclmc",
        ),
        strict=True,
    ):
        monkeypatch.setattr(cli, function, fake_sampler(name))
    monkeypatch.setattr(cli, "evaluate_target_grid", lambda *_: grid)
    monkeypatch.setattr(cli.demos, "save_coverage_summary", record_summary)
    monkeypatch.setattr(
        cli,
        "write_final_slide",
        lambda summary, destination, title: outputs.append(destination.name),
    )
    monkeypatch.setattr(cli, "run_hmc_with_trace", fake_sampler("hmc", with_trace=True))

    arguments = ()
    output_mode = "all"

    def check(methods, targets, *args, only="all"):
        nonlocal arguments, output_mode
        arguments = args
        output_mode = only
        outputs.clear()
        sampled.clear()
        recording.clear()
        result = CliRunner().invoke(cli.app, [*args, "--only", only])
        assert result.exit_code == 0, result.output
        expected, expected_runs = [], []
        for target in targets:
            for name in methods:
                suffix = "_banana" if target == "banana" else ""
                if only != "frames":
                    expected.append(f"{name}{suffix}_path.pdf")
                    expected.append(f"{name}_{target}_summary_marginals.pdf")
                    if name != "mh":
                        expected.append(f"{name}_{target}_final_slide.tex")
                    elif target == "banana":
                        expected.append("mh_banana_summary.pdf")
                if only != "static":
                    expected.append(f"frames-{name}-{target}")
                start = (-2, -0.5) if target == "banana" else (-2, -2)
                expected_runs.append((name, start))
        assert sorted(outputs) == sorted(expected)
        assert sorted(sampled) == sorted(expected_runs)
        if "hmc" in methods:
            assert recording == [only != "static"] * len(targets)

    for name in samplers:
        check([name], ["banana"], name)
        check([name], ["gaussian"], name, "--target", "gaussian")
    check(["mh"], ["banana"], "mh", "--target", "banana")
    check(samplers, ["banana"], "all")
    check(samplers, ["banana", "gaussian"], "all", "--target", "all")
    check(samplers, ["banana"], "all", only="frames")
    check(samplers, ["gaussian"], "all", "--target", "gaussian", only="static")
    check(["ula"], ["banana"], "ula", "--no-frame-marginals", only="frames")


def test_cli_help_and_invalid_arguments(monkeypatch):
    def unexpected_run(*args):
        raise AssertionError("Unexpected sampler run")

    monkeypatch.setattr(cli, "run_plots", unexpected_run)
    runner = CliRunner()
    for args in ([], ["--help"]):
        assert "Usage:" in runner.invoke(cli.app, args).output
    assert "--budget" in runner.invoke(cli.app, ["--help"]).output
    for args in (["typo"], ["mh", "--target", "typo"]):
        assert runner.invoke(cli.app, args).exit_code == 2


def test_budget_applies_to_each_sampler_and_target(monkeypatch, caplog):
    positions_by_run = {}
    animated_nuts = {}

    def record_summary(grid, positions, *, output_path, **kwargs):
        if output_path.name.endswith("_summary_marginals.pdf"):
            positions_by_run[output_path.name] = positions

    def record_nuts_frames(layout, result, *, output_dir, **kwargs):
        animated_nuts[output_dir.name] = result

    def skip_output(*args, **kwargs):
        pass

    for method in ("mh", "ula", "mala", "hmc", "nuts"):
        monkeypatch.setattr(cli.demos, f"run_{method}_demo", skip_output)
    for animation in ("mh", "langevin", "hmc", "microcanonical"):
        monkeypatch.setattr(cli, f"export_{animation}_frames", skip_output)
    monkeypatch.setattr(cli.demos, "save_chain_path", skip_output)
    monkeypatch.setattr(cli.demos, "save_coverage_summary", record_summary)
    monkeypatch.setattr(cli, "export_nuts_frames", record_nuts_frames)
    monkeypatch.setattr(cli, "write_final_slide", skip_output)
    monkeypatch.setattr(cli, "evaluate_target_grid", lambda *_: object())
    caplog.set_level("INFO", logger=cli.__name__)

    runner = CliRunner()
    args = ["all", "--target", "all"]
    budget_run = runner.invoke(cli.app, [*args, "--budget", "19"])
    assert budget_run.exit_code == 0, budget_run.output
    budget_positions = positions_by_run.copy()
    budget_nuts = animated_nuts.copy()
    budget_messages = set(caplog.messages)

    caplog.clear()
    positions_by_run.clear()
    draw_run = runner.invoke(cli.app, [*args, "--draws", "19"])
    assert draw_run.exit_code == 0, draw_run.output
    assert len(budget_positions) == len(positions_by_run) == 14
    fixed_costs = {"mh": 1, "ula": 1, "mala": 1, "hmc": 8, "mchmc": 2, "mclmc": 2}
    for target in ("banana", "gaussian"):
        for method, cost in fixed_costs.items():
            key = f"{method}_{target}_summary_marginals.pdf"
            draws = 19 // cost
            assert len(budget_positions[key]) == draws + 1
            assert (
                f"{method} on {target}, retained draws {draws}, nominal budget used "
                f"{draws * cost}, requested budget 19"
            ) in budget_messages
            assert (
                f"{method} on {target}, retained draws 19, "
                f"nominal budget used {19 * cost}"
            ) in caplog.messages

        key = f"nuts_{target}_summary_marginals.pdf"
        assert animated_nuts[target].positions is positions_by_run[key]
        assert budget_nuts[target].positions is budget_positions[key]
        assert len(budget_nuts[target].expansions) >= 1

    for key, positions in budget_positions.items():
        reference = positions_by_run[key][: len(positions)]
        np.testing.assert_array_equal(positions, reference)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["mh", "--budget", "0"], "--budget"),
        (["mh", "--budget", "-1"], "--budget"),
        (["mh", "--budget", "2.5"], "--budget"),
        (["mh", "--draws", "1", "--budget", "1"], "Use either --budget or --draws"),
        (["mclmc", "--budget", "1"], "mclmc requires a budget of at least 2"),
        (
            ["all", "--target", "all", "--budget", "7"],
            "hmc requires a budget of at least 8",
        ),
    ],
)
def test_invalid_budgets_are_rejected_before_plotting(monkeypatch, arguments, message):
    def unexpected_grid(*args):
        pytest.fail("The CLI began plotting before validating its budget.")

    monkeypatch.setattr(cli, "evaluate_target_grid", unexpected_grid)
    result = CliRunner().invoke(cli.app, arguments)
    assert result.exit_code == 2, result.output
    assert message in result.output


@pytest.mark.parametrize(
    ("name", "flag", "value"),
    [("mchmc", "--bounce-interval", "2"), ("mclmc", "--decoherence-length", "0.8")],
)
def test_microcanonical_trace_archive_matches_coverage_run(
    monkeypatch, tmp_path, name, flag, value
):
    sample = getattr(cli, f"run_{name}")
    runs = []
    coverage_inputs = []
    path_inputs = []
    frames_inputs = []
    monkeypatch.chdir(tmp_path)

    def record_run(**kwargs):
        result = sample(**kwargs)
        runs.append(result)
        return result

    def record_path(log_prob, positions, *, output_path, **kwargs):
        path_inputs.append(positions)
        output_path.parent.mkdir(exist_ok=True, parents=True)
        output_path.write_bytes(b"Path PDF")

    def record_summary(grid, positions, *, output_path, **kwargs):
        coverage_inputs.append(positions)
        output_path.write_bytes(b"Coverage PDF")

    monkeypatch.setattr(cli, f"run_{name}", record_run)
    monkeypatch.setattr(cli, "evaluate_target_grid", lambda *_: object())
    monkeypatch.setattr(cli.demos, "save_chain_path", record_path)
    monkeypatch.setattr(cli.demos, "save_coverage_summary", record_summary)
    monkeypatch.setattr(
        cli,
        "export_microcanonical_frames",
        lambda layout, result, **kwargs: frames_inputs.append(result),
    )
    arguments = [
        name,
        "--target",
        "gaussian",
        "--microcanonical-step-size",
        "0.2",
        flag,
        value,
    ]
    runner = CliRunner()
    archive_path = tmp_path / "outputs" / f"{name}_gaussian_trace.npz"
    ordinary = runner.invoke(cli.app, [*arguments, "--only", "static", "--draws", "5"])
    assert ordinary.exit_code == 0, ordinary.output
    assert len(runs) == 1 and runs[0].trace is None
    assert not archive_path.exists()

    recorded = runner.invoke(cli.app, [*arguments, "--save-trace", "--budget", "9"])
    assert recorded.exit_code == 0, recorded.output
    assert len(runs) == 2 and runs[-1].trace is not None
    assert len(frames_inputs) == 1 and frames_inputs[0] is runs[-1]
    assert coverage_inputs[-1] is runs[-1].positions
    np.testing.assert_array_equal(path_inputs[-1], coverage_inputs[-1])
    np.testing.assert_array_equal(runs[0].positions[:5], runs[-1].positions)
    with np.load(archive_path, allow_pickle=False) as archive:
        assert archive["format_version"] == 1
        assert archive["sampler"] == name
        assert archive["target"] == "gaussian"
        assert archive["seed"] == 42
        assert archive["step_size"] == 0.2
        assert archive[flag[2:].replace("-", "_")] == float(value)
        assert archive["total_gradient_evaluations"] == 9
        coverage = archive_path.with_name(f"{name}_gaussian_summary_marginals.pdf")
        assert (
            archive["summary_sha256"]
            == hashlib.sha256(coverage.read_bytes()).hexdigest()
        )
        np.testing.assert_array_equal(archive["positions"], coverage_inputs[-1])
        np.testing.assert_array_equal(
            archive["log_denominators"], runs[-1].trace.log_denominators
        )
        np.testing.assert_array_equal(
            archive["energy_errors"], runs[-1].trace.energy_errors
        )

    replay_arguments = [name, "--only", "frames", "--replay-trace", str(archive_path)]
    wrong_target = runner.invoke(cli.app, replay_arguments)
    assert wrong_target.exit_code == 2
    assert "must match the saved trace" in wrong_target.output
    replay_with_budget = runner.invoke(
        cli.app, [*replay_arguments, "--target", "gaussian", "--budget", "9"]
    )
    assert replay_with_budget.exit_code == 2, replay_with_budget.output
    assert "Replay uses the saved draws and settings" in replay_with_budget.output
    replay = runner.invoke(cli.app, [*replay_arguments, "--target", "gaussian"])
    assert replay.exit_code == 0, replay.output
    assert (
        len(runs) == len(path_inputs) == len(coverage_inputs) == len(frames_inputs) == 2
    )
    np.testing.assert_array_equal(frames_inputs[-1].positions, runs[-1].positions)
    np.testing.assert_array_equal(
        frames_inputs[-1].trace.substep_directions, runs[-1].trace.substep_directions
    )
    static_replay = runner.invoke(
        cli.app,
        [
            name,
            "--target",
            "gaussian",
            "--only",
            "static",
            "--replay-trace",
            str(archive_path),
        ],
    )
    assert static_replay.exit_code == 0, static_replay.output
    assert len(coverage_inputs) == len(runs) == 2
    np.testing.assert_array_equal(path_inputs[-1], runs[-1].positions)


@pytest.mark.parametrize(
    ("arguments", "flag"),
    [
        (["mclmc", "--bounce-interval", "3"], "--bounce-interval"),
        (["mchmc", "--decoherence-length", "2"], "--decoherence-length"),
        (["all", "--only", "frames", "--save-trace"], "--save-trace"),
        (["hmc", "--save-trace"], "--save-trace"),
        (["mclmc", "--microcanonical-step-size", "0"], "--microcanonical-step-size"),
        (["mclmc", "--decoherence-length", "nan"], "--decoherence-length"),
    ],
)
def test_microcanonical_cli_rejects_invalid_options(monkeypatch, arguments, flag):
    def unexpected_grid(*args):
        pytest.fail("The CLI began plotting before validating its options.")

    monkeypatch.setattr(cli, "evaluate_target_grid", unexpected_grid)
    result = CliRunner().invoke(cli.app, arguments)
    assert result.exit_code == 2, result.output
    assert flag in result.output
