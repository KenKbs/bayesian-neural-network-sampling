# Sampling-based inference

Use `uv run sampler-plots` from the project directory to see the CLI help.
Select a sampler with the first argument. The target defaults to the banana.

| Command | Figures |
| --- | --- |
| `uv run sampler-plots mh` | MH on the banana |
| `uv run sampler-plots hmc --target gaussian` | HMC on the correlated Gaussian |
| `uv run sampler-plots all --budget 5000` | All seven samplers on the banana, each with a budget of 5,000 |
| `uv run sampler-plots mclmc --target gaussian --save-trace` | MCLMC on the correlated Gaussian with a replay trace |
| `uv run sampler-plots mh --target all` | MH on both targets |
| `uv run sampler-plots all` | All seven samplers on the banana |
| `uv run sampler-plots all --target all` | All seven samplers on both targets |

Each sampler–target pair produces a path PDF, a frame sequence, and a coverage
figure in `outputs/<sampler>_<target>_summary_marginals.pdf`.
By default, the coverage figure shows
1,000 post-transition chain states. Blue curves are the target marginals and
orange histograms count visits, including repeated positions after rejection.
HMC and NUTS use one selected chain state per transition for these histograms.

Use `--draws` to set the number of transitions or `--budget` to set a nominal
evaluation budget per sampler and target. MH, ULA, and MALA cost one unit per
draw, MCHMC and MCLMC cost two, and HMC and NUTS cost one per leapfrog step.
Fixed-cost samplers round down to whole draws. NUTS retains the full transition
that reaches or exceeds the budget. The CLI logs the retained draws and nominal
cost for each run.

For comparison, all coverage runs use seed 42, with the same starting point and
axes for a given target. The banana runs start at (−2, −0.5) and display
θ₁ from −5.5 to 5.5 and θ₂ from −4.5 to 3. The Gaussian runs start at (−2, −2)
and display both axes from −4.25 to 4.25. Samples beyond the range count toward
histogram normalization. The banana MH command also writes its joint-only pilot PDF from
the same chain.

The original `uv run main.py` entry point runs all samplers on both targets.

## Evaluate samplers

```bash
uv run sampler-evaluate --sampler all --target banana --budget 5000 --runs 100
```

Each chain gets the requested nominal budget and a reproducible seed. Evaluation
uses the same targets, starting positions, and sampler defaults as coverage plots.
It scores the overlap of target and empirical probability mass across a 15 × 15
grid covering the plotted region, plus one bin for all draws outside that region.
The score is 100 times the sum of the smaller probability in each bin. It uses
every post-transition state, including repeated positions after rejection.

Use `--target all` for both targets, `--grid-size` to set the bins per axis, and
`--seed` to set the base seed (default 42). Sampler-specific flags can be combined
in one run. For example, `--mh-step-size 0.7 --hmc-leapfrog-steps 5` changes the
MH proposal scale and HMC trajectory length. Each sampler has a `--<sampler>-step-size`
flag. NUTS also accepts `--nuts-max-tree-depth` and `--nuts-max-delta-energy`,
MCHMC accepts `--mchmc-bounce-interval`, and MCLMC accepts
`--mclmc-decoherence-length`. HMC's nominal cost per draw follows its configured
leapfrog count.

The command prints the mean and population standard deviation of run scores for
each sampler and target. The CSV records each run's seed, resolved parameters,
retained draws, nominal cost, and score. It defaults to
`outputs/evaluation_runs.csv`. Use `--output` to choose a new file for each experiment.

## Tune sampler parameters

Use `sampler-tune` for an exhaustive Hydra grid search. `sampler` selects the
defaults and `grid` lists the parameters available for that sampler. Each
template starts at the shared defaults. This example sweeps two HMC step sizes
as a smoke test.

```bash
uv run sampler-tune -m sampler=hmc grid=hmc target=banana budget=32 runs=2 \
  sampler.parameters.step_size=0.1,0.2 execution.workers=2 \
  hydra.sweep.dir=outputs/tuning/hmc-smoke
uv run sampler-tune-aggregate outputs/tuning/hmc-smoke
```

A Joblib worker runs all chains for its configuration sequentially. Every
configuration for a sampler and target uses the same seeds. Set `seed` and
`grid_size` to override the defaults of 42 and 15. Use `execution.workers` to
set the number of concurrent jobs (default one). BLAS and OpenMP default to
one thread when their environment settings are unset.

Use a fresh sweep directory for each experiment. Hydra saves its configuration
snapshots and logs there, alongside a `chains.csv` and `summary.json` for each
job. Aggregation writes `tuning_summary.csv` with job statuses and
`best_parameters.json` with the highest-scoring complete configuration for each
sampler and target, its resolved parameters, and its actual tuning seeds.

For final evaluation, load a winner and let Hydra run one job per chain.
Final evaluation inherits the winner's budget and grid size and uses fresh
seeds by default. An explicit `seed` must also produce seeds disjoint from
the recorded tuning seeds.

```bash
uv run sampler-tune -m workflow=final sampler=hmc target=banana runs=2 \
  winner_file=outputs/tuning/hmc-smoke/best_parameters.json execution.workers=2 \
  hydra.sweep.dir=outputs/tuning/hmc-final-smoke
uv run sampler-tune-aggregate outputs/tuning/hmc-final-smoke
```

The final aggregation produces `final_chains.csv` and `final_summary.csv`.

## Run a reproducible random search

Prepare the plan first, then run it on the machine that will do the sampling.
The defaults generate 1,000 configurations per sampler on banana, including the
existing default configuration. Each gets five independent chains with a nominal
budget of 5,000 per chain.

```bash
uv run sampler-search prepare outputs/tuning/banana-plan.json
JAX_PLATFORMS=cpu uv run sampler-search run outputs/tuning/banana-plan.json \
  --workers 27 --output-dir outputs/tuning/banana-random
```

Use `--target gaussian` or `--target all` to choose another target or both.
`--search-seed` controls parameter draws and `--seed` controls the shared chain
seeds. `--configurations`, `--runs`, `--budget`, and `--grid-size` override the
experiment size. The saved plan records the search bounds and every sampled and
derived parameter value. Random proposals use log-uniform draws. A MCHMC
proposal is redrawn if its first bounce cannot affect any retained sample.

For a 27-worker smoke test, use a small HMC plan and a fresh output directory.

```bash
uv run sampler-search prepare outputs/tuning/hmc-smoke-plan.json \
  --sampler hmc --configurations 54 --runs 2 --budget 1000
JAX_PLATFORMS=cpu uv run sampler-search run outputs/tuning/hmc-smoke-plan.json \
  --workers 27 --output-dir outputs/tuning/hmc-random-smoke
```

The runner prints the number of completed and failed configurations while
Hydra works. It saves a plan snapshot, `search.log`, the Hydra job directories,
`tuning_summary.csv`, and `best_parameters.json` in the output directory.
Use the winner file with the same held-out final evaluation command above.

## Microcanonical samplers

MCHMC and MCLMC use one Minimal Norm step per draw. MCHMC fully resamples the
unit direction every ten completed draws by default. MCLMC partially refreshes
it every draw with a default decoherence length of 1. Both default to a step
size of 0.1. Use `--microcanonical-step-size`, `--bounce-interval`, and
`--decoherence-length` to override these settings. The path PDF shows up to
100 transitions from the same run as the coverage PDF.

`run_mchmc` and `run_mclmc` in `sampling_based_inference.samplers.microcanonical`
take `initial_theta`, `log_prob`, `num_steps`, and a JAX `rng_key`. The
corresponding optional keyword arguments are `step_size`, `bounce_interval`,
and `decoherence_length`. The result contains `positions` with the start in
row zero, the total `gradient_evaluations`, and a `trace` when
`record_trajectories=True` and the run has draws. Each draw uses two new
gradients after the single initialization evaluation.

Use `--save-trace` to write `outputs/<sampler>_<target>_trace.npz` with the
static output. To render frames from a saved run, select its sampler and target
and pass the archive.

```bash
uv run sampler-plots mclmc --target gaussian --only frames \
  --replay-trace outputs/mclmc_gaussian_trace.npz
```

Replay uses the archived draw count and settings. The archive can also be loaded
with `numpy.load(path, allow_pickle=False)`. Format version 1 includes the
following fields.

| Fields | Meaning |
| --- | --- |
| `positions` | The start followed by the exact retained draws used for coverage. |
| `iterations`, `gradient_evaluations`, `total_gradient_evaluations` | One-based draw numbers, two new gradients per draw, and the total including initialization. |
| `substep_types`, `substep_sizes` | The five ordered updates and their integration durations. |
| `substep_positions`, `substep_directions`, `potential_gradients` | Arrays of shape `(draws, 6, d)` with the initial state and each substep endpoint. The gradients are of the negative log density. |
| `refresh_types`, `refresh_noise`, `final_directions` | Codes 0 for no refresh, 1 for a full bounce, and 2 for a partial refresh. The event occurs at the last checkpoint. The noise is the sampled Gaussian vector, and the final direction includes the refresh. |
| `refresh_direction_scale`, `refresh_noise_scale` | Multipliers for the last checkpoint's direction and the Gaussian vector in the update before normalization. |
| `log_denominators`, `energy_errors` | Three raw `log D` terms per draw in momentum-update order, and the signed microcanonical energy error before the refresh. |

The archive also contains the sampler, target, seed, effective settings, and
`summary_sha256` for identifying the paired coverage PDF.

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
| MCHMC | Five Minimal Norm substeps, a full momentum bounce when scheduled, and the retained sample in orange. |
| MCLMC | Five Minimal Norm substeps, the partial momentum refresh with dotted Gaussian noise, and the retained sample in orange. |

Most sequences detail the first 12 transitions. NUTS details up to six.
MCHMC also shows the first full bounce if it comes after the detailed prefix.
In both microcanonical sequences, purple arrows show the updated momentum
direction and gray segments show the position updates.
In MH, the dark ring marks the current position.
Metropolis decisions use a green
checkmark for acceptance and a red cross for rejection, with matching arrows
or paths. The histograms update once per completed transition on fixed density
scales. Orange arrowheads mark bars that extend beyond the panel.
The remaining draws appear in up to 24 batches, ending on the coverage view.
`--no-frame-marginals` applies to the frames alone.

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

ULA, MALA, HMC, NUTS, MCHMC, and MCLMC each write `<sampler>_<target>_final_slide.tex` next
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
