import numpy as np
from typer.testing import CliRunner

from sampling_based_inference import cli
from sampling_based_inference.samplers.metropolis_hastings import MHResult


def test_sampler_and_target_selection(monkeypatch):
    samplers = ("mh", "ula", "mala", "hmc", "nuts")
    positions = object()
    grid = object()
    outputs = []
    sampled = []

    def record_demo(*args, output_path, **kwargs):
        assert kwargs["num_steps"] == 100
        outputs.append(output_path.name)

    def fake_sampler(name):
        def sample(*, num_steps, initial_theta, **kwargs):
            assert num_steps == 1000
            sampled.append((name, tuple(initial_theta.tolist())))
            if name == "mh":
                return MHResult(positions, np.ones(num_steps, dtype=bool), None, None)
            return (
                positions
                if name == "ula"
                else (positions, np.ones(num_steps, dtype=bool))
            )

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
        outputs.append(f"frames-{output_dir.name}")

    monkeypatch.setattr(cli, "export_mh_frames", record_frames)

    def record_summary(
        target_grid, states, *, axis_limits, output_path, show_marginals, ylim, **kwargs
    ):
        assert target_grid is grid and states is positions
        assert show_marginals == output_path.name.endswith("_summary_marginals.pdf")
        assert kwargs["x_label_edge_fraction"] == (
            0.65 if output_path.name == "mh_banana_summary_marginals.pdf" else None
        )
        expected = (
            ((-5.5, 5.5), (-4.5, 3.0))
            if "banana" in output_path.name
            else ((-4.25, 4.25), (-4.25, 4.25))
        )
        assert (axis_limits, ylim) == expected
        outputs.append(output_path.name)

    for name in samplers:
        monkeypatch.setattr(cli.demos, f"run_{name}_demo", record_demo)
    for name, function in zip(
        samplers,
        (
            "run_mh",
            "run_unadjusted_langevin",
            "run_adjusted_langevin",
            "run_hmc",
            "run_nuts",
        ),
        strict=True,
    ):
        monkeypatch.setattr(cli, function, fake_sampler(name))
    monkeypatch.setattr(cli, "evaluate_target_grid", lambda *_: grid)
    monkeypatch.setattr(cli.demos, "save_coverage_summary", record_summary)

    def check(methods, targets, *args):
        outputs.clear()
        sampled.clear()
        result = CliRunner().invoke(cli.app, args)
        assert result.exit_code == 0, result.output
        expected, expected_runs = [], []
        for target in targets:
            for name in methods:
                suffix = "_banana" if target == "banana" else ""
                expected.append(f"{name}{suffix}_path.pdf")
                expected.append(f"{name}_{target}_summary_marginals.pdf")
                if name == "mh":
                    expected.append(f"frames-{target}")
                if name == "mh" and target == "banana":
                    expected.append("mh_banana_summary.pdf")
                start = (-2, -0.5) if target == "banana" else (-2, -2)
                expected_runs.append((name, start))
        assert sorted(outputs) == sorted(expected)
        assert sorted(sampled) == sorted(expected_runs)

    for name in samplers:
        check([name], ["banana"], name)
        check([name], ["gaussian"], name, "--target", "gaussian")
    check(["mh"], ["banana"], "mh", "--target", "banana")
    check(samplers, ["banana"], "all")
    check(samplers, ["banana", "gaussian"], "all", "--target", "all")


def test_cli_help_and_invalid_arguments(monkeypatch):
    def unexpected_run(*args):
        raise AssertionError("Unexpected sampler run")

    monkeypatch.setattr(cli, "run_plots", unexpected_run)
    runner = CliRunner()
    for args in ([], ["--help"]):
        assert "Usage:" in runner.invoke(cli.app, args).output
    for args in (["typo"], ["mh", "--target", "typo"]):
        assert runner.invoke(cli.app, args).exit_code == 2
