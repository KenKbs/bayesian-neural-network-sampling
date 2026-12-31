import csv
import json
import subprocess
import sys

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from sampling_based_inference.sampling import SAMPLERS, Target, default_sampler_settings
from sampling_based_inference.tuning import _resolve_experiment
from sampling_based_inference.tuning_results import aggregate_experiment


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _read_summaries(root):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(root.glob("jobs/*/summary.json"))
    ]


def _run_hydra(root, *overrides):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sampling_based_inference.tuning import main; main()",
            "-m",
            f"hydra.sweep.dir={root}",
            *overrides,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_sampler_and_grid_configs_resolve_to_shared_defaults():
    with initialize_config_module(
        config_module="sampling_based_inference.tuning_conf", version_base="1.3"
    ):
        for sampler in SAMPLERS:
            for target in (Target.BANANA, Target.GAUSSIAN):
                config = compose(
                    config_name="config",
                    overrides=[
                        f"sampler={sampler}",
                        f"grid={sampler}",
                        f"target={target}",
                        "budget=32",
                        "runs=2",
                    ],
                    return_hydra_config=True,
                )
                expected = default_sampler_settings(sampler, target)
                assert dict(config.hydra.sweeper.params) == {
                    f"sampler.parameters.{key}": "null" for key in expected
                }
                case, metadata = _resolve_experiment(
                    OmegaConf.to_container(config, resolve=False)
                )
                assert case.parameters == expected
                assert metadata["requested_budget"] == 32


def test_tuning_and_final_results_match_across_worker_counts(monkeypatch, tmp_path):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    winners = []
    tuning_chains = []
    final_chains = []
    final_summaries = []
    for workers in (1, 2):
        root = tmp_path / f"tune_{workers}"
        _run_hydra(
            root,
            "sampler=hmc",
            "grid=hmc",
            "budget=16",
            "runs=2",
            "grid_size=5",
            "sampler.parameters.step_size=0.1,0.2,-1",
            f"execution.workers={workers}",
        )
        summaries = _read_summaries(root)
        assert [summary["status"] for summary in summaries] == [
            "complete",
            "complete",
            "failed",
        ]
        assert len({summary["worker_pid"] for summary in summaries}) == workers
        assert "step_size" in summaries[-1]["error"]
        assert (root / "jobs/0/.hydra/config.yaml").is_file()
        assert (root / "jobs/0/sampler-tune.log").is_file()
        table, best = aggregate_experiment(root)
        assert [row["status"] for row in _read_csv(table)] == [
            "complete",
            "complete",
            "failed",
        ]

        winner = json.loads(best.read_text(encoding="utf-8"))["hmc"]["banana"]
        winner_rows = _read_csv(root / winner["job_dir"] / "chains.csv")
        assert winner["tuning_seeds"] == [int(row["seed"]) for row in winner_rows]
        assert winner["seed_protocol"] == {
            "version": 1,
            "base_seed": 42,
            "stride": 14,
            "chain_indices": [0, 1],
        }
        assert winner["tuning_seeds"] == [48, 62]
        assert winner["mean_overlap"] == max(
            summary["mean_overlap"] for summary in summaries[:2]
        )
        winners.append(winner)
        tuning_chains.append(
            [_read_csv(root / f"jobs/{i}/chains.csv") for i in range(2)]
        )
        assert all(
            [int(row["seed"]) for row in records] == winner["tuning_seeds"]
            for records in tuning_chains[-1]
        )

        final = tmp_path / f"final_{workers}"
        _run_hydra(
            final,
            "workflow=final",
            "sampler=hmc",
            f"winner_file={best}",
            "runs=2",
            f"execution.workers={workers}",
        )
        assert len({job["worker_pid"] for job in _read_summaries(final)}) == workers
        chains, summary = aggregate_experiment(final)
        final_chains.append(_read_csv(chains))
        final_summaries.append(_read_csv(summary))
        assert [int(row["seed"]) for row in final_chains[-1]] == [76, 90]
        assert all(
            json.loads(row["parameters"]) == winner["parameters"]
            for row in final_chains[-1]
        )
        assert {row["requested_budget"] for row in final_chains[-1]} == {"16"}
        assert {row["grid_size"] for row in final_chains[-1]} == {"5"}
        assert final_summaries[-1][0]["completed_runs"] == "2"

    assert tuning_chains[0] == tuning_chains[1]
    assert winners[0] == winners[1]
    assert final_chains[0] == final_chains[1]
    assert final_summaries[0] == final_summaries[1]

    with initialize_config_module(
        config_module="sampling_based_inference.tuning_conf", version_base="1.3"
    ):
        config = compose(
            config_name="config",
            overrides=[
                "workflow=final",
                "sampler=hmc",
                f"winner_file={best}",
                "runs=2",
                "chain_index=0",
                "seed=42",
            ],
        )
    with pytest.raises(ValueError, match="Final seeds overlap"):
        _resolve_experiment(OmegaConf.to_container(config, resolve=True))
