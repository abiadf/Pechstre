# Metropolis–Hastings experiments

Compare standard MH with persistence-guided proposals and other baselines on a
1D, 2D, or supported 3D multimodal target. Run from the repository root:

```bash
./metro_hastings/run_mh_tda.sh
```

The launcher uses the project's `.venv`. Its defaults are at the top of
`run_mh_tda.sh`; command-line options override them. For example:

```bash
# Compare persistence, clustering, and JAMS on a 2D terrain.
./metro_hastings/run_mh_tda.sh --scenario sampling --dataset gaussian_mixture --dimensions 2 --methods tda cluster jams --seeds 5 --basins 50

# Compare three methods in 1D, with a 20% guided-jump probability.
./metro_hastings/run_mh_tda.sh --dimensions 1 --methods mh tda multistart --jump-probability 0.2

# Use a fixed five-second wall-clock budget for all time-based results.
./metro_hastings/run_mh_tda.sh --dimensions 2 --methods tda cluster jams --seeds 5 --time-budget 5

# Quick check with fewer fixed-iteration samples and diagnostic steps.
./metro_hastings/run_mh_tda.sh --dimensions 2 --methods tda cluster --seeds 1 --iterations 1000 --time-budget 1

# Compare methods on a density estimated from actual USGS earthquakes.
./metro_hastings/run_mh_tda.sh --dataset earthquakes --dimensions 2 --methods mh tda cluster --seeds 1 --iterations 1000 --time-budget 1

# Include physical earthquake depth in a 3D comparison.
./metro_hastings/run_mh_tda.sh --dataset earthquakes --dimensions 3 --methods mh tda cluster --seeds 1 --iterations 1000 --time-budget 2

# Compare TDA, mixed proposals, and their combination.
./metro_hastings/run_mh_tda.sh --dimensions 2 --methods tda mixed tda_mixed --seeds 5

# List all settings.
./metro_hastings/run_mh_tda.sh --help
```

`--path-seed` selects the seed shown in the walking-path plot. Seed indices run
from zero to `--seeds - 1`; other comparison plots aggregate seeds.

`--scenario sampling` is the default and runs the existing MH comparison.
`--scenario feature_discovery` is reserved for a future TDA-only workflow and
currently exits with a clear message; it does not run sampling.
Figures are saved as PNG files in a new timestamped folder under
`metro_hastings/results/1d/`, `results/2d/`, or `results/3d/` for each run;
only the selected dimension runs, and no plot windows are opened. The terminal
prints the output folder. The 2D run also saves a numbered reference-region key.
Run folders use `MMDD_HHMM` (month, day, hour, minute), and the PNG filenames
describe their contents. Runs in the same minute receive numbered folder suffixes
so earlier results are not overwritten.

## Methods

| Option | Method |
| --- | --- |
| `mh` | Standard Gaussian random-walk MH. |
| `tda` | Uses persistent minima to construct center-to-center jump proposals. |
| `tda_mixed` | Mixes local Gaussian, global Gaussian, and TDA-guided proposals. |
| `cluster` | Uses target-density-weighted K-means centers for the same type of jump. |
| `mixed` | Mixes local and global Gaussian random-walk proposals. |
| `multistart` | Uses minima found by randomly initialized L-BFGS-B optimization for guided jumps. |
| `tempering` | Runs chains at different temperatures and records the T=1 chain. |
| `jams` | Uses an augmented mode index, local proposals, and independent Gaussian jumps. |

`--jump-probability` controls guided jumps for TDA, TDA + mixed, clustering,
multistart, and JAMS (default 0.1). `--persistence-method` selects `gudhi` or `cripser`.
`--clusters` sets the K-means count; it defaults to five in 1D, the selected
component count for the 2D Gaussian mixture, and ten for earthquakes.

The mixed-proposal defaults are a global-jump probability of 0.2 and global
sigma of 5.0; change them with `--global-probability` and `--global-sigma`.
For `tda_mixed`, guided and global moves are mutually exclusive: their default
probabilities are 0.1 and 0.2, leaving 0.7 for local moves. The two probabilities
must sum to at most 1; if fewer than two persistent centers are found, the
guided-move share falls back to local moves. The symmetric proposals use the
standard MH acceptance ratio, and persistence setup is included in runtime.
Multistart and JAMS use `--starts` and `--min-separation` for mode discovery.
Parallel tempering defaults to temperatures 1, 2, 4, and 8 and swaps every ten
sweeps; use `--temperatures` and `--swap-interval` to change them. These are
initial settings, not optimized hyperparameters.

JAMS uses the independent Gaussian jump variant with Hessian-based initial
covariances. It adapts during the first 2,000 iterations, then freezes its
parameters. Change this with `--jams-warmup`. **Warm-up samples are included in
the plots**, including early metrics. Its setup differs in detail from the
paper's full burn-in procedure.
If `--iterations` is no larger than the JAMS warm-up, the fixed-iteration JAMS
run remains in adaptation throughout; the script reports this in the log.

## Terrain and region numbering

`--dataset gaussian_mixture` selects the synthetic 1D or 2D Gaussian-mixture
benchmark; it is the default. `--dataset earthquakes` supports `--dimensions 2`
and `--dimensions 3`, using the local USGS catalog in `real_data_examples/`.
The LIGO example is not yet wired into the sampler. A 3D Gaussian mixture is
not currently supported.

The earthquake target uses magnitude ≥3.5 events from 2015–2024 in a bounded
Japan-area rectangle. Physical earthquake depths are not used. Coordinates are
local projected degrees centered at 138° E, 38° N: longitude differences are
scaled by cos(38°). Events are binned on a 130×130 grid, smoothed with a Gaussian
of two grid cells, and a small positive floor is added inside the box. Linear
interpolation defines the target between grid points; outside the box its density
is zero. This is a fixed empirical model of the observed catalog, **not** an
earthquake forecast or posterior. Smoothing, floor, and geographic bounds are
model choices. Target-grid construction is shared and not included in method timers.

In **3D**, the same catalog and horizontal region are used, including events
with recorded depth between 0 and 800 km. Its scaled coordinates are
`x = 4 + (longitude − 138) cos(38°) / 2`, `y = 4 + (latitude − 38) / 2`,
and `z = depth_km / 100`, giving a bounded `[0, 8]³` domain. A 40³ histogram
is smoothed with a Gaussian of 1.2 grid cells, regularized with a small positive
floor, and linearly interpolated; the target is zero outside the domain. The
scaling affects distances, proposals, and sliced Wasserstein results. This is a
local planar approximation with a depth coordinate, not a spherical Earth model.
These are estimated catalog densities, not earthquake forecasts.

3D uses 3D cubical persistence; the plotted persistence diagram shows H0.
The usual density and walking-path maps are depth-marginalized or projected
onto x–y, while `earthquake_depth.png` shows a 3D sample view and a depth
distribution. Reference centers are independently selected 3D grid-density
peaks; the numbered map projects them onto x–y, so centers at different depths
may overlap. The `--basins` option remains specific to the Gaussian mixture.

`--basins N` selects the first N preset **2D Gaussian components** (1–100;
default 50) and renormalizes their weights. Components 51–100 are generated
reproducibly from a fixed terrain seed, independent of the sampling seeds.
Nearby components can overlap or merge, so N components do not necessarily
produce N distinct persistent minima. This option does not change the 1D target.

For 2D metrics and diagnostics, each point is assigned to its nearest reference
center. Gaussian-mixture references are preset component centers; earthquake
references are up to 30 prominent grid-density peaks identified independently of
the compared methods. These are comparison regions, not necessarily true energy
basins or geological fault boundaries.
In 1D, regions are separated at local minima of the target density.

The 2D reference centers are numbered using a **Hilbert spatial ordering**,
starting near the upper-left. Nearby numbers often correspond to nearby centers,
but not every neighboring pair can be adjacent in a one-dimensional ordering.
The same numbering is used for every method, the per-region metrics, and the
proposal heatmaps. A separate numbered terrain figure is the key. These numbers
label reference regions, not necessarily the minima identified by persistence.
For 3D, this numbering uses the x–y projection only, not a 3D Hilbert curve.

## Figures and timing

The sampling figure shows the target and sample densities, energy landscape,
selected-seed walking paths, and (when TDA is selected) the finite H0 persistence
diagram. Jump-center markers show locations found by the guided methods.

The metrics figure compares Wasserstein distance, coverage, per-region indicator
ESS and ESS/second, observed versus target region mass, and within-region
Wasserstein distance. In 2D, the Wasserstein metrics use projections in eight
directions (sliced Wasserstein); 3D uses eight fixed directions in scaled 3D
coordinates. These distances are not directly comparable across dimensions.
The time plots include setup for each method.

The bottom-right summary table reports each method's **mass error**, the total variation
distance `0.5 * sum(abs(observed_mass - target_mass))` over reference regions.
It ranges from 0 to 1, with lower values better. It is calculated separately
for each seed, then averaged; the plotted bars instead show mean region masses.

Iteration-based plots, reported runtimes, and diagnostic replays use
`--iterations` steps per seed (default 10,000; minimum 2). A separate set of
runs supplies the **wall-clock plots**: all methods use
a common time budget based on the slowest original run, including their setup.
The displayed curves end at a common recorded time; methods can start later if
setup takes longer. Shading shows the minimum-to-maximum range across seeds. On
both basin-coverage plots, a triangle marks where the mean reaches full
coverage, which means all seeds have visited all reference regions. Within-region
Wasserstein bars at 10%, 50%, and 100% use each original run's elapsed runtime;
runs with no samples in a region at a checkpoint are excluded from that bar.
The final within-basin summary reports a target-mass-weighted mean distance over
visited regions (renormalized to their target mass) and the target mass of
unvisited regions. Both are calculated per seed and then averaged. Lower values
are better; the unvisited mass gives context to the conditional distance.
The table separates the fixed-iteration results from the equal-time results;
the latter use the same common endpoint as the time plots. `--time-budget`
selects a fixed budget in seconds, including method-specific setup. Without it,
the budget is chosen from the slowest original run. Shared target-grid creation
occurs before method timers and is not included in the plotted time.
Within each table section and column, the best value is bold and the second-best
distinct value is underlined; tied values receive the same formatting.

The proposal-diagnostics figure has one column per method and three heatmap rows:
proposal counts, accepted counts, and acceptance rate. Rows of a heatmap are the
current sample's reference region; columns are the proposed destination region.
Counts are pooled across seeds. Gray means zero counts, or an undefined acceptance
rate where there were no proposals. Parallel tempering includes T=1 local and
neighboring-temperature swap proposals, not proposals made only by hotter chains.
JAMS diagnostics include warm-up.

Diagnostics use separate deterministic replays, checked against the original
sampling paths; their cost is excluded from benchmark runtimes. Running timed
comparisons, diagnostics, and sliced Wasserstein calculations adds total script
runtime beyond the sampler runtimes printed in the log.
