# Sampling-based inference

Use `uv run sampler-plots` from the project directory to see the CLI help.
Select a sampler with the first argument. The target defaults to the banana.

| Command | Figures |
| --- | --- |
| `uv run sampler-plots mh` | MH on the banana |
| `uv run sampler-plots hmc --target gaussian` | HMC on the correlated Gaussian |
| `uv run sampler-plots mh --target all` | MH on both targets |
| `uv run sampler-plots all` | All five samplers on the banana |
| `uv run sampler-plots all --target all` | All five samplers on both targets |

Each sampler–target pair produces a 100-step path PDF and a coverage figure in
`outputs/<sampler>_<target>_summary_marginals.pdf`. The coverage figure shows
1,000 post-transition chain states. Blue curves are the target marginals and
orange histograms count visits, including repeated positions after rejection.
HMC and NUTS use one selected chain state per transition for these histograms.

For comparison, all coverage runs use seed 42, with the same starting point and
axes for a given target. The banana runs start at (−2, −0.5) and display both
axes from −6 to 6. The Gaussian runs start at (−2, −2) and display both axes from
−4.25 to 4.25. Samples beyond the displayed range still count toward histogram
normalization. The banana MH command also writes its joint-only pilot PDF from
the same chain.

The original `uv run main.py` entry point runs all samplers on both targets.
