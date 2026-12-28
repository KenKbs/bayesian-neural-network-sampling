from typer.testing import CliRunner

from sampling_based_inference import cli


def test_sampler_and_target_selection(monkeypatch):
    paths = []
    summaries = []

    def record_demo(*args, output_path, **kwargs):
        paths.append(output_path.name)

    for name in ("mh", "ula", "mala", "hmc", "nuts"):
        monkeypatch.setattr(cli.demos, f"run_{name}_demo", record_demo)
    monkeypatch.setattr(cli.demos, "run_banana_mh_summary", summaries.append)

    def invoke(*args):
        paths.clear()
        summaries.clear()
        result = CliRunner().invoke(cli.app, args)
        assert result.exit_code == 0, result.output
        return sorted(paths), len(summaries)

    samplers = ("mh", "ula", "mala", "hmc", "nuts")
    banana_files = sorted(f"{s}_banana_path.pdf" for s in samplers)
    gaussian_files = sorted(f"{s}_path.pdf" for s in samplers)
    for sampler in samplers:
        assert (
            invoke(sampler)
            == invoke(sampler, "--target", "banana")
            == ([f"{sampler}_banana_path.pdf"], int(sampler == "mh"))
        )
    assert invoke("mh", "--target", "all") == (["mh_banana_path.pdf", "mh_path.pdf"], 1)
    assert invoke("all") == invoke("all", "--target", "banana") == (banana_files, 1)
    assert invoke("all", "--target", "gaussian") == (gaussian_files, 0)
    assert invoke("all", "--target", "all") == (
        sorted(banana_files + gaussian_files),
        1,
    )


def test_cli_help_and_invalid_arguments(monkeypatch):
    def unexpected_run(*args):
        raise AssertionError("Unexpected sampler run")

    monkeypatch.setattr(cli, "run_plots", unexpected_run)
    runner = CliRunner()
    for args in ([], ["--help"]):
        assert "Usage:" in runner.invoke(cli.app, args).output
    for args in (["typo"], ["mh", "--target", "typo"]):
        assert runner.invoke(cli.app, args).exit_code == 2
