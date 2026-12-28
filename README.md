# Sampling-based inference

Generate the seminar figures from the project directory with `uv run sampler-plots`.
Select the sampler with the first argument. The target defaults to the banana.

| Command | Figures |
| --- | --- |
| `uv run sampler-plots mh` | Banana MH path and both coverage summaries |
| `uv run sampler-plots mh --target all` | All MH figures for the banana and correlated Gaussian |
| `uv run sampler-plots all` | Banana figures for MH, ULA, MALA, HMC, and NUTS |
| `uv run sampler-plots all --target all` | All figures for both targets |

Use `--target gaussian` to select the correlated Gaussian alone. PDFs go to
`outputs/`. The original `uv run main.py` entry point runs all samplers on both targets.

The two MH coverage PDFs show the same 1,000 post-transition states. The blue
curves in the side panels show the target marginals, and the orange histograms
count the chain positions, including repeated positions after rejection.
