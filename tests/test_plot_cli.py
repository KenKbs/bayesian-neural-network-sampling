import numpy as np
from typer.testing import CliRunner

from sampling_based_inference import cli
from sampling_based_inference.samplers.metropolis_hastings import MHResult
from sampling_based_inference.samplers.nuts import NUTSTraceResult


def test_sampler_and_target_selection(monkeypatch):
    samplers = ("mh", "ula", "mala", "hmc", "nuts")
    positions = object()
    grid = object()
    outputs = []
    sampled = []
    recording = []
    momenta = object()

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
            if name == "hmc":
                recording.append(with_trace)
                result = positions, np.ones(num_steps, dtype=bool), None, None
                return (*result, momenta) if with_trace else result
            if "trace_steps" in kwargs:
                assert kwargs["trace_steps"] == 6
                return NUTSTraceResult(positions, [], momenta)
            return positions, None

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
        states = chain[0].positions if method == "nuts" else chain[0]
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
        outputs.append(f"frames-{method}-{target}")

    for animation in ("langevin", "hmc", "nuts"):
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
    monkeypatch.setattr(
        cli,
        "write_final_slide",
        lambda summary, destination, title: outputs.append(destination.name),
    )
    monkeypatch.setattr(cli, "run_nuts_with_trace", fake_sampler("nuts"))
    monkeypatch.setattr(cli, "run_hmc_with_trace", fake_sampler("hmc", with_trace=True))

    arguments = ()

    def check(methods, targets, *args, only="all"):
        nonlocal arguments
        arguments = args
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
    for args in (["typo"], ["mh", "--target", "typo"]):
        assert runner.invoke(cli.app, args).exit_code == 2
