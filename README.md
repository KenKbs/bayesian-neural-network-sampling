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

Each sampler–target pair produces a 100-step path PDF, an animation sequence,
and a coverage figure in `outputs/<sampler>_<target>_summary_marginals.pdf`.
The coverage figure shows
1,000 post-transition chain states. Blue curves are the target marginals and
orange histograms count visits, including repeated positions after rejection.
HMC and NUTS use one selected chain state per transition for these histograms.

For comparison, all coverage runs use seed 42, with the same starting point and
axes for a given target. The banana runs start at (−2, −0.5) and display
θ₁ from −5.5 to 5.5 and θ₂ from −4.5 to 3. The Gaussian runs start at (−2, −2)
and display both axes from −4.25 to 4.25. Samples beyond the range count toward
histogram normalization. The banana MH command also writes its joint-only pilot PDF from
the same chain.

The original `uv run main.py` entry point runs all samplers on both targets.

## Animations

Each sequence contains numbered 360 dpi PNGs under
`outputs/animations/<sampler>/<target>/` and uses the same run as its coverage
figure. Use `--only static` or `--only frames` to generate one output type.

```bash
uv run sampler-plots nuts --only frames --draws 500
uv run sampler-plots hmc --target gaussian --no-frame-marginals
uv run sampler-plots all --target all --only frames
```

| Sampler | Detailed transitions |
| --- | --- |
| MH | Proposal scale, gray candidate, then the decision and acceptance probability. |
| ULA | A gray drift segment, then a lighter noise segment and an orange landing dot. Both segments clear as the sample joins the history. |
| MALA | The same gray segments as ULA. The segment to the proposal takes the decision color and ends in a checkmark or cross. |
| HMC | Sampled momentum direction, progressively revealed leapfrog path, proposal endpoint, and the decision. |
| NUTS | Sampled momentum, forward and backward trajectory expansion, the stop reason, and the selected sample in orange. At a U-turn, gray dots mark the two tested endpoints, a dotted line joins them, and purple arrows show the integration directions (`-p_minus` and `p_plus`). Dashed trajectory segments mark discarded subtrees. |

MH, ULA, MALA, and HMC detail up to 12 transitions. NUTS details up to six.
In MH, the dark ring marks the current position.
Metropolis decisions use a green
checkmark for acceptance and a red cross for rejection, with matching arrows
or paths. The histograms update once per completed transition on fixed density
scales. Orange arrowheads mark bars that extend beyond the panel.
The remaining draws appear in up to 24 batches, ending on the coverage view.
`--draws` sets the run length (default 1,000). `--no-frame-marginals` applies to
the frames alone.

### Build Beamer PDFs

The plotting command produces the frames and TeX sources. Compile
`example.tex` beside its frames with `pdflatex` twice. We use `animate`
2024-10-14 for Firefox playback. To use it with an older TeX installation,
unpack the TDS archive into `outputs/texmf` and set `TEXINPUTS` as shown
below. Use the same animation PDF in Firefox and Okular.
[CTAN animate package](https://ctan.org/pkg/animate)

```bash
# Start in the repository root.
uv run sampler-plots nuts
cd outputs/animations/nuts/banana
export TEXINPUTS="$PWD/../../../texmf/tex/latex/animate:"
pdflatex -halt-on-error example.tex
pdflatex -halt-on-error example.tex
cp example.pdf ../../../nuts_banana_animation.pdf

cd ../../..
pdflatex -halt-on-error nuts_banana_final_slide.tex
```

ULA, MALA, HMC, and NUTS each write `<sampler>_<target>_final_slide.tex` next
to the summary PDF in `outputs/`. It embeds the vector figure with the same
slide heading as the animation.

To embed an animation in another deck, load `animate` and copy the frame
bounds and playback rate from the generated `example.tex`. The bound below
is for the default 1,000-draw MH run.

```tex
\animategraphics[controls,poster=last,width=\linewidth]{3}{outputs/animations/mh/banana/frame_}{0000}{0060}
```

### Sampler return values

`run_mh(...)` and `run_adjusted_langevin(...)` return an `MHResult` with `positions`, `accepted`,
`acceptance_probabilities`, and `proposals`. Use these named fields in place
of unpacking three values. At transition `i`, the chain starts at
`positions[i]`, tries `proposals[i]`, and finishes at `positions[i + 1]`.

`run_nuts_with_trace(..., trace_steps=6)` gives the same chain positions as
`run_nuts(...)` and includes chronological expansion records for up to six
transitions. Each record contains its direction, the path from the extended
endpoint, whether the subtree was merged, and any stopping reason.
