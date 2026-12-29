"""Generate every demo for both targets via the original script entry point."""

from pathlib import Path

from sampling_based_inference.cli import Sampler, Target, run_plots


def main() -> None:
    run_plots(Sampler.ALL, Target.ALL, Path(__file__).resolve().parent / "outputs")


if __name__ == "__main__":
    main()
