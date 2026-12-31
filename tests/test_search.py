import csv
import json
import math
from collections import defaultdict

import pytest
from typer.testing import CliRunner

from sampling_based_inference.sampling import Sampler, Target, default_sampler_settings
from sampling_based_inference.search_cli import app
from sampling_based_inference.search_space import prepare_plan


def test_full_search_space_and_reproducibility():
    settings = dict(
        configurations=1000,
        runs=5,
        budget=5000,
        grid_size=15,
        search_seed=2027,
        chain_seed=42,
    )
    plan = prepare_plan(sampler=Sampler.ALL, target=Target.ALL, **settings)
    assert len(plan["candidates"]) == 14_000
    grouped = defaultdict(list)
    for candidate in plan["candidates"]:
        grouped[candidate["sampler"], candidate["target"]].append(candidate)

    bounds = {
        Sampler.MH: (0.025, 6),
        Sampler.ULA: (0.0005, 0.19),
        Sampler.MALA: (0.001, 2),
        Sampler.HMC: (0.005, 0.6),
        Sampler.NUTS: (0.005, 0.6),
        Sampler.MCHMC: (0.005, 1.2),
        Sampler.MCLMC: (0.005, 1.2),
    }
    assert len(grouped) == 14
    for (sampler, target), candidates in grouped.items():
        assert len(candidates) == 1000
        assert candidates[0]["source"] == "default"
        assert candidates[0]["parameters"] == default_sampler_settings(sampler, target)
        assert (
            len({json.dumps(item["parameters"], sort_keys=True) for item in candidates})
            == 1000
        )
        reference = math.sqrt(5.53 if target == Target.BANANA else 2.0)
        for item in candidates[1:]:
            assert item["source"] == "random"
            params, sampled, derived = (
                item["parameters"],
                item["sampled"],
                item["derived"],
            )
            step = params["step_size"]
            assert bounds[sampler][0] <= step <= bounds[sampler][1]
            assert step == sampled["step_size"]
            if sampler == Sampler.HMC:
                leaps = params["num_integration_steps"]
                assert type(leaps) is int and 1 <= leaps <= 64
                assert derived["trajectory_length"] == step * leaps
            elif sampler == Sampler.NUTS:
                assert (
                    params["max_tree_depth"] == 6 and params["max_delta_energy"] == 1000
                )
            elif sampler == Sampler.MCHMC:
                factor = sampled["length_factor"]
                assert 0.125 <= factor <= 8
                bounce = params["bounce_interval"]
                assert bounce == max(1, round(factor * reference / step))
                assert bounce < settings["budget"] // 2
                assert derived["actual_refresh_length"] == bounce * step
            elif sampler == Sampler.MCLMC:
                factor = sampled["length_factor"]
                assert 0.125 <= factor <= 8
                assert params["decoherence_length"] == factor * reference

    independent_chain_seed = settings | {"chain_seed": 91}
    again = prepare_plan(
        sampler=Sampler.HMC, target=Target.GAUSSIAN, **independent_chain_seed
    )
    assert again["candidates"] == grouped[Sampler.HMC, Target.GAUSSIAN]
    another_search = prepare_plan(
        sampler=Sampler.HMC,
        target=Target.GAUSSIAN,
        **(settings | {"search_seed": 2028}),
    )
    assert another_search["candidates"][0] == again["candidates"][0]
    assert another_search["candidates"][1:] != again["candidates"][1:]


def test_mchmc_default_bounce_requires_a_later_draw():
    with pytest.raises(ValueError, match="default MCHMC bounce"):
        prepare_plan(
            sampler=Sampler.MCHMC,
            target=Target.BANANA,
            configurations=1,
            runs=1,
            budget=20,
            grid_size=15,
            search_seed=1,
            chain_seed=42,
        )


def test_saved_search_runs_exact_candidates_and_reports_failures(monkeypatch, tmp_path):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    runner = CliRunner()
    source = tmp_path / "saved plan.json"
    result = runner.invoke(
        app,
        [
            "prepare",
            str(source),
            "--sampler",
            "ula",
            "--configurations",
            "3",
            "--budget",
            "64",
            "--runs",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(source.read_text())
    plan["candidates"][-1]["parameters"]["step_size"] = 1e30
    source.write_text(json.dumps(plan))

    output = tmp_path / "search results"
    run = runner.invoke(
        app, ["run", str(source), "--workers", "2", "--output-dir", str(output)]
    )
    assert run.exit_code == 0, run.output
    assert "3/3 finished (2 complete, 1 failed)" in run.output
    assert json.loads((output / "search_plan.json").read_text()) == plan
    summaries = [
        json.loads(path.read_text())
        for path in sorted(output.glob("jobs/*/summary.json"))
    ]
    assert len(summaries) == len(plan["candidates"])
    for index, (summary, trial) in enumerate(
        zip(summaries, plan["candidates"], strict=True)
    ):
        assert summary["parameters"] == trial["parameters"]
        assert summary["search_trial"]["candidate_index"] == index
        if index < 2:
            assert summary["chain_seeds"] == [44, 58]
    assert summaries[-1]["status"] == "failed"
    assert "non-finite retained draws" in summaries[-1]["error"]

    with (output / "tuning_summary.csv").open(newline="") as file:
        report = list(csv.DictReader(file))
    assert [row["status"] for row in report] == ["complete", "complete", "failed"]
    winner = json.loads((output / "best_parameters.json").read_text())["ula"]["banana"]
    assert winner["tuning_seeds"] == [44, 58]
    assert winner["search_trial"]["candidate_index"] in (0, 1)
    assert (output / "search.log").is_file()
