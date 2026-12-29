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

## Random-walk MH animation

`uv run sampler-plots mh --target all` generates static figures and numbered
360 dpi PNG frames for the banana and Gaussian. Use `--only static` or `--only frames`
to generate one output type. With `all --only frames`, only MH runs.

```bash
uv run sampler-plots mh --only frames --draws 500
uv run sampler-plots mh --target gaussian --no-frame-marginals
```

The first 12 transitions show the Gaussian proposal scale (dashed circle of
radius σ), the proposed position, and the decision with its acceptance probability
α. The dark ring marks the chain's current position. A gray circle marks the
proposal, a green checkmark marks acceptance, and a red cross marks rejection.
The arrow matches each state. The histograms update once per decision on fixed
density scales. Orange arrowheads mark bars that extend
beyond the panel. The remaining draws appear in up to 24 batches, ending on the
coverage view. `--draws` sets the length of the coverage run for every sampler
(default 1,000). The animation uses that same run. `--no-frame-marginals` applies
to the frames alone.

Each sequence includes a standalone Beamer example with its exact frame range.
To build the banana example, run the following from the project directory:

```bash
cd outputs/animations/mh/banana
pdflatex example.tex
pdflatex example.tex
```

For the 1,000-draw sequence, load `animate` in your Beamer preamble and use
the following inside a frame. Adjust the prefix to match where you put the
images in your deck. For different draw counts, use the bounds in the generated
`example.tex`. Playback uses 3 frames per second in an animation-capable PDF viewer.

```tex
\animategraphics[controls,poster=last,width=\linewidth]{3}{outputs/animations/mh/banana/frame_}{0000}{0060}
```

### MH return value

`run_mh(...)` always returns an `MHResult` with `positions`, `accepted`,
`acceptance_probabilities`, and `proposals`. Use these named fields in place
of unpacking three values. At transition `i`, the chain starts at
`positions[i]`, tries `proposals[i]`, and finishes at `positions[i + 1]`.
