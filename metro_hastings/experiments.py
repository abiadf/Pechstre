"""Experiment setup, method comparison, and diagnostic plots."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from matplotlib.lines import Line2D
from time import perf_counter

if __package__:
    from .metrics import ComputeMetrics1D, ComputeMetricsND, MeanMetrics1D
    from .sampling import MetropolisHastings1D, MetropolisHastingsND, mixed_tda_mh
    from .persistence import Persistence1D, Persistence2D, Persistence3D
    from .baselines import weighted_kmeans, multistart_minima, mixed_proposal_mh, parallel_tempering
    from .jams import initialize_jams, sample_jams
    from .diagnostics import ProposalRecorder, plot_proposal_diagnostics, spatial_order_2d, plot_region_key
    from .earthquakes import load_earthquakes_2d, load_earthquakes_3d
else:
    from metrics import ComputeMetrics1D, ComputeMetricsND, MeanMetrics1D
    from sampling import MetropolisHastings1D, MetropolisHastingsND, mixed_tda_mh
    from persistence import Persistence1D, Persistence2D, Persistence3D
    from baselines import weighted_kmeans, multistart_minima, mixed_proposal_mh, parallel_tempering
    from jams import initialize_jams, sample_jams
    from diagnostics import ProposalRecorder, plot_proposal_diagnostics, spatial_order_2d, plot_region_key
    from earthquakes import load_earthquakes_2d, load_earthquakes_3d

LABELS = {"mh": "MH", "tda": "MH + TDA", "cluster": "MH + clustering",
          "mixed": "Mixed-proposal MH", "multistart": "Multistart MH", "tempering": "Parallel tempering",
          "jams": "JAMS", "tda_mixed": "TDA + mixed"}


def _run(dimension, seeds, path_seed, backend, methods, n_clusters, global_sigma=5.0,
         global_probability=0.2, n_starts=20, min_separation=0.5,
         temperatures=(1., 2., 4., 8.), swap_interval=10, jump_probability=0.1, jams_warmup=2000,
         n_basins=None, wall_time_budget=None, n_iterations=10_000, dataset="gaussian_mixture"):
    if dataset not in ("gaussian_mixture", "earthquakes"):
        raise ValueError(f"Unknown dataset: {dataset}")
    if dataset == "earthquakes" and dimension not in (2, 3):
        raise ValueError("The earthquakes dataset supports 2D and 3D")
    if dimension == 3 and dataset != "earthquakes":
        raise ValueError("3D currently supports only the earthquakes dataset")
    print(f"Running {dimension}D experiment only; dataset: {dataset}.")
    if seeds < 1 or not 0 <= path_seed < seeds:
        raise ValueError("Seeds must be positive and PATH_SEED must select a run")
    if n_iterations < 2:
        raise ValueError("--iterations must be at least 2")
    if "jams" in methods and n_iterations <= jams_warmup:
        print(f"Note: all {n_iterations} JAMS fixed-iteration samples are within the {jams_warmup}-iteration adaptation warm-up.")
    if not methods or len(set(methods)) != len(methods) or any(m not in LABELS for m in methods):
        raise ValueError("Methods must be distinct valid method names")
    if not 0 <= jump_probability <= 1:
        raise ValueError("jump_probability must be between 0 and 1")
    if "tda_mixed" in methods and (not 0 <= global_probability <= 1 or
                                    jump_probability + global_probability > 1):
        raise ValueError("For tda_mixed, jump and global probabilities must sum to at most 1")
    if wall_time_budget is not None and (not np.isfinite(wall_time_budget) or wall_time_budget <= 0):
        raise ValueError("--time-budget must be a positive finite number of seconds")
    if dimension == 1:
        if n_basins is not None:
            raise ValueError("--basins controls the 2D terrain only")
        sampler = MetropolisHastings1D(sigma=0.5)
        grid = np.linspace(-12, 22, 2000)
        density = sampler.evaluate_pi(grid)
        energy = sampler.evaluate_energy(grid)
        points = grid[:, None]
        initial = -6.0
        reference_basins = None
    elif dataset == "earthquakes":
        if n_basins is not None:
            raise ValueError("--basins applies only to the Gaussian mixture")
        grid, density, target, centers, initial, event_count = (load_earthquakes_3d() if dimension == 3 else load_earthquakes_2d())
        sampler = MetropolisHastingsND(target, sigma=0.5, dimension=dimension)
        mesh = np.meshgrid(*([grid] * dimension), indexing="ij")
        xx, yy = mesh[:2]
        energy = -np.log(density)
        points = np.column_stack([axis.ravel() for axis in mesh])
        reference_basins = centers[spatial_order_2d(centers[:, :2])]
        print(f"Earthquakes: {event_count} USGS events in the Japan-area region; "
              f"{len(reference_basins)} grid-peak reference regions.")
    else:
        centers = np.array([[-5., -3.5], [-2., 2.5], [2., -1.], [4.5, 1.8],
                            [9., -6.], [6.8, 2.5], [-10., 7.], [-5., -0.5],
                            [0.0, -3.5], [-7.7, -3.2], [7.0, -8.0], [10.5, 9.0],
                            [-10., -9.], [-2., 8.], [3., 7.], [10., 3.],
                            [-8., 4.], [-1., -8.], [5., -5.], [0., 11.],
                            [-11., 0.], [-10., -4.5], [-6., -9.], [-4., 6.],
                            [0.5, 4.5], [3.5, -9.], [6., 7.], [10.5, -1.],
                            [-6., 10.], [2.5, 11.],
                            [-12., 3.], [-12., -7.], [-12., 10.], [-8.5, -11.5],
                            [-3., -11.], [1., -11.], [5.5, -11.], [10.5, -10.],
                            [12., -4.], [12., 6.], [7.5, 11.], [4.5, 9.],
                            [-3.5, 11.5], [-9., 11.5], [-8., 0.5], [-3., -5.5],
                            [0.5, -6.], [3.5, 3.8], [7.8, 5.], [-0.5, 6.5]])
        weights = np.array([0.45396 * 0.94 * 0.96, 0.07566 * 0.94 * 0.96,
                            0.283725 * 0.94 * 0.96, 0.132405 * 0.94 * 0.96,
                            0.02925 * 0.94 * 0.96, 0.025 * 0.94 * 0.96,
                            0.035 * 0.96, 0.025 * 0.96, 0.025, 0.015, 0.014, 0.012,
                            0.014, 0.016, 0.012, 0.012, 0.01, 0.015, 0.014, 0.01,
                            0.012, 0.01, 0.012, 0.01, 0.012, 0.011, 0.01, 0.012, 0.011, 0.01,
                            0.008, 0.006, 0.007, 0.006, 0.008, 0.006, 0.007, 0.006,
                            0.007, 0.006, 0.007, 0.005, 0.006, 0.007, 0.005, 0.006,
                            0.005, 0.006, 0.005, 0.006])
        scales = np.array([0.55, 1.35, 0.9, 0.7, 0.5, 0.45, 0.7, 0.5, 0.45, 0.4, 0.4, 0.55,
                           0.5, 0.55, 0.45, 0.5, 0.45, 0.5, 0.45, 0.55,
                           0.5, 0.45, 0.5, 0.45, 0.45, 0.45, 0.45, 0.5, 0.5, 0.45,
                           0.4, 0.35, 0.4, 0.4, 0.45, 0.4, 0.4, 0.4, 0.4, 0.4,
                           0.4, 0.35, 0.4, 0.4, 0.35, 0.35, 0.35, 0.35, 0.35, 0.4])
        # Uneven terrain: nearby components can overlap or merge into one mode.
        centers[[5, 7, 11, 17, 23, 29, 41, 47]] += np.array([
            [-0.55, -0.2], [0.35, -0.45], [-0.4, 0.35], [0.45, 0.5],
            [0.45, -0.45], [-0.4, -0.45], [-0.4, -0.5], [0.4, -0.45]])
        # Fixed seed keeps the terrain independent of sampling seeds.
        preset_rng = np.random.default_rng(2026)
        weights[4:] *= np.exp(preset_rng.uniform(np.log(0.3), np.log(2.0), len(weights) - 4))
        scales[4:] *= preset_rng.uniform(0.75, 1.35, len(scales) - 4)
        extra_centers = []
        while len(extra_centers) < 50:
            if len(extra_centers) < 25:
                anchor = centers[preset_rng.integers(len(centers))]
                angle = preset_rng.uniform(0, 2 * np.pi)
                distance = preset_rng.uniform(0.6, 1.25)
                candidate = anchor + distance * np.array([np.cos(angle), np.sin(angle)])
            else:
                candidate = preset_rng.uniform(-12, 11, size=2)
            existing = np.vstack((centers, np.asarray(extra_centers).reshape(-1, 2)))
            min_distance = 0.5 if len(extra_centers) < 25 else 1.2
            if (np.all(candidate >= -12) and np.all(candidate <= 11) and
                    np.min(np.linalg.norm(existing - candidate, axis=1)) >= min_distance):
                extra_centers.append(candidate)
        centers = np.vstack((centers, extra_centers))
        weights = np.r_[weights, np.exp(preset_rng.uniform(np.log(0.0004), np.log(0.015), len(extra_centers)))]
        scales = np.r_[scales, preset_rng.uniform(0.2, 0.65, len(extra_centers))]
        n_basins = 50 if n_basins is None else n_basins
        if not 1 <= n_basins <= len(centers):
            raise ValueError("--basins must be between 1 and 100")
        centers = centers[:n_basins]
        weights = weights[:n_basins]
        weights = weights / weights.sum()
        scales = scales[:n_basins]
        def target(point):
            squared = np.sum((centers - point) ** 2, axis=1)
            return np.sum(weights * np.exp(-0.5 * squared / scales**2) / (2 * np.pi * scales**2))
        sampler = MetropolisHastingsND(target, sigma=0.5)
        grid = np.linspace(-14, 13, 130)
        xx, yy = np.meshgrid(grid, grid, indexing="ij")
        density = sum(w * np.exp(-0.5 * ((xx-x)**2 + (yy-y)**2) / scale**2) / (2*np.pi*scale**2)
                      for (x, y), w, scale in zip(centers, weights, scales))
        energy = -np.log(density)
        points = np.column_stack((xx.ravel(), yy.ravel()))
        initial = centers[0]
        # Shared ground-truth reference regions, independent of the chosen method.
        reference_basins = centers[spatial_order_2d(centers)]
    raw = {name: [] for name in methods}
    destinations = {}
    optimization_evaluations = []
    jams_evaluations = []
    pairs = None

    def run_method(method, seed, time_budget=None, diagnostics=None):
        nonlocal pairs
        record_stats = time_budget is None and diagnostics is None
        np.random.seed(seed)
        start = perf_counter()
        jumps = None
        if method in ("tda", "tda_mixed"):
            tda = Persistence1D(backend) if dimension == 1 else (Persistence3D(backend) if dimension == 3 else Persistence2D(backend))
            if dimension == 1:
                current_pairs = tda.apply_1d_persistence(energy)
                jumps = tda.extract_basins(grid, energy)
            elif dimension == 2:
                current_pairs = tda.apply_2d_persistence(energy)
                jumps = tda.extract_basins(grid, grid, energy)
            else:
                current_pairs = tda.apply_3d_persistence(energy)
                jumps = tda.extract_basins(grid, energy)
            if record_stats:
                pairs = current_pairs
        elif method == "cluster":
            jumps = weighted_kmeans(points, density, n_clusters)
            if dimension == 1:
                jumps = jumps[:, 0]
        elif method in ("multistart", "jams"):
            bounds = [(grid[0], grid[-1])] * dimension
            def objective(x):
                value = sampler.evaluate_pi(x[0] if dimension == 1 else x)
                return -np.log(max(float(value), np.finfo(float).tiny))
            if method == "jams":
                jumps, initial_covariances, evaluations = initialize_jams(objective, bounds, n_starts, min_separation)
                jams_modes = jumps.copy()
                if record_stats:
                    jams_evaluations.append(evaluations)
            else:
                jumps, evaluations = multistart_minima(objective, bounds, n_starts, min_separation)
                if record_stats:
                    optimization_evaluations.append(evaluations)
            if dimension == 1:
                jumps = jumps[:, 0]
        if jumps is not None and record_stats:
            destinations[method] = jumps
        iterations = n_iterations if time_budget is None else 10_000_000
        if method in ("mixed", "tempering", "jams", "tda_mixed"):
            def log_density(x):
                value = float(sampler.evaluate_pi(np.asarray(x).reshape(-1)[0] if dimension == 1 else x))
                return np.log(value) if value > 0 else -np.inf
            if method == "tda_mixed":
                samples, elapsed = mixed_tda_mh(log_density, initial, iterations, jumps, sampler.sigma,
                    global_sigma, jump_probability, global_probability, start,
                    time_budget=time_budget, diagnostics=diagnostics)
            elif method == "mixed":
                samples, elapsed = mixed_proposal_mh(log_density, initial, iterations, sampler.sigma,
                    global_sigma, global_probability, start, time_budget=time_budget, diagnostics=diagnostics)
            elif method == "tempering":
                samples, elapsed = parallel_tempering(log_density, initial, iterations, sampler.sigma,
                    temperatures, swap_interval, start, time_budget=time_budget, diagnostics=diagnostics)
            else:
                samples, elapsed = sample_jams(log_density, initial, jams_modes, initial_covariances,
                    iterations, start, jump_probability, jams_warmup, time_budget=time_budget, diagnostics=diagnostics)
                if dimension == 1:
                    samples = samples[:, 0]
        elif dimension == 1:
            samples, elapsed = sampler.apply_mh_1d(initial, iterations, basins=jumps, start_time=start,
                jump_probability=jump_probability, time_budget=time_budget, diagnostics=diagnostics)
        else:
            samples, elapsed = sampler.apply_mh(initial, iterations, basins=jumps, start_time=start,
                jump_probability=jump_probability, time_budget=time_budget, diagnostics=diagnostics)
        runtime = perf_counter() - start
        if len(samples) < 2:
            raise ValueError(f"{LABELS[method]} produced fewer than two samples; setup exceeded the time budget")
        if time_budget is not None and len(samples) == iterations:
            raise ValueError("Time-based run reached the iteration safety limit before its time budget")
        return samples, elapsed, runtime

    for seed in range(seeds):
        for method in methods:
            raw[method].append(run_method(method, seed))

    metrics = {}
    for method, runs in raw.items():
        if dimension == 1:
            results = [ComputeMetrics1D(s, grid, density, r, e) for s, e, r in runs]
        else:
            results = [ComputeMetricsND(s, grid, density, r, e, reference_basins, points) for s, e, r in runs]
        metrics[LABELS[method]] = MeanMetrics1D(results)

    # Fresh runs provide a common real-time budget while preserving each method's
    # full internal state (including tempering chains and JAMS adaptation).
    time_budget = (max(run[2] for runs in raw.values() for run in runs) * 1.2 + 0.1
                   if wall_time_budget is None else wall_time_budget)
    for method in methods:
        for seed, run in enumerate(metrics[LABELS[method]].runs):
            samples, elapsed, runtime = run_method(method, seed, time_budget=time_budget)
            if dimension == 1:
                time_run = ComputeMetrics1D(samples, grid, density, runtime, elapsed)
            else:
                time_run = ComputeMetricsND(samples, grid, density, runtime, elapsed, reference_basins, points)
            run.coverage_run = time_run
            run.time_run = time_run
    # The shortest recorded endpoint is common to every method and seed.
    common_end = min(run.time_run.elapsed[-1] for metric in metrics.values() for run in metric.runs)
    for metric in metrics.values():
        metric.time_plot_end = common_end
    print(f"Time-based plots use fresh runs with a common {time_budget:.2f}s budget (including setup).")
    # Diagnostic replays use the same seeds but are excluded from timed benchmarks.
    recorders = {}
    for method in methods:
        recorder = ProposalRecorder(dimension, grid, density, reference_basins)
        for seed in range(seeds):
            replay, _, _ = run_method(method, seed, diagnostics=recorder)
            if not np.array_equal(replay, raw[method][seed][0]):
                raise RuntimeError(f"Diagnostic replay for {LABELS[method]} changed the sampling path")
        recorders[LABELS[method]] = recorder
    diagnostics_fig = plot_proposal_diagnostics(recorders)
    region_fig = None
    if dimension in (2, 3):
        region_fig = plot_region_key(grid, density.sum(axis=2) if dimension == 3 else density,
                                     reference_basins[:, :2])
        if dataset == "earthquakes":
            region_fig.axes[0].set(xlabel="Scaled longitude coordinate" if dimension == 3 else "Projected longitude offset (degrees)",
                                   ylabel="Scaled latitude coordinate" if dimension == 3 else "Latitude offset (degrees)",
                                   title="Earthquake reference regions" + (" (depth marginalized)" if dimension == 3 else ""))
    print("Proposal diagnostics pool separate deterministic replays across seeds; diagnostic time is excluded from benchmark runtimes.")
    depth_fig = None
    if dimension == 3:
        depth_fig = plt.figure(figsize=(13, 6), layout="constrained")
        depth_ax = depth_fig.add_subplot(121, projection="3d")
        depth_ax.scatter(reference_basins[:, 0], reference_basins[:, 1], 100 * reference_basins[:, 2],
                         s=18, color="black", label="Reference centers")
        for i, (method, runs) in enumerate(raw.items()):
            path = runs[path_seed][0]
            path = path[::max(1, len(path) // 2000)]
            depth_ax.scatter(path[:, 0], path[:, 1], 100 * path[:, 2], s=2, alpha=0.25,
                             color=f"C{i}", label=LABELS[method])
        depth_ax.set(xlabel="Scaled longitude", ylabel="Scaled latitude", zlabel="Depth (km)",
                     title=f"3D samples (seed {path_seed})")
        depth_ax.invert_zaxis()
        depth_ax.legend(fontsize="small")
        profile_ax = depth_fig.add_subplot(122)
        dz = grid[1] - grid[0]
        profile = density.sum(axis=(0, 1)) * dz**2 / 100
        profile_ax.plot(100 * grid, profile, color="black", label="Target")
        for i, (method, runs) in enumerate(raw.items()):
            hist = np.mean([np.histogram(s[:, 2] * 100, bins=40, range=(0, 800), density=True)[0]
                            for s, _, _ in runs], axis=0)
            edges = np.linspace(0, 800, 41)
            profile_ax.stairs(hist, edges, color=f"C{i}", alpha=0.75, label=LABELS[method])
        profile_ax.set(xlabel="Depth (km)", ylabel="Density per km", title="Depth distribution")
        profile_ax.legend(fontsize="small")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04, hspace=0.04)
    fig.suptitle(f"{dimension}D sampling and persistence — {dataset}")
    ax = axes.ravel()
    if dimension == 1:
        edges = np.linspace(min(run[0].min() for runs in raw.values() for run in runs),
                            max(run[0].max() for runs in raw.values() for run in runs), 101)
        for i, (method, runs) in enumerate(raw.items()):
            hist = np.mean([np.histogram(s, bins=edges, density=True)[0] for s, _, _ in runs], axis=0)
            ax[0].stairs(hist, edges, fill=True, alpha=0.35, color=f"C{i}", label=LABELS[method])
            ax[2].scatter(np.arange(len(runs[path_seed][0])), runs[path_seed][0], s=0.5, alpha=0.25,
                          color=f"C{i}", label=LABELS[method])
        ax[0].plot(grid, density, color="black", label="Target")
        ax[1].plot(grid, energy)
        for method, loc in destinations.items():
            ax[1].scatter(loc, sampler.evaluate_energy(loc), s=25, label=LABELS[method])
        ax[0].set(xlabel="x", ylabel="Density")
        ax[1].set(xlabel="x", ylabel="Energy")
        ax[2].set(xlabel="Iteration", ylabel="Position x")
    else:
        plot_xx, plot_yy = np.meshgrid(grid, grid, indexing="ij")
        display_density = density.sum(axis=2) if dimension == 3 else density
        ax[0].contour(plot_xx, plot_yy, display_density, levels=10, colors="black", linewidths=0.6)
        mids = (grid[:-1] + grid[1:]) / 2
        for i, (method, runs) in enumerate(raw.items()):
            hist = np.mean([np.histogram2d(s[:, 0], s[:, 1], bins=(grid, grid), density=True)[0]
                            for s, _, _ in runs], axis=0)
            ax[0].contour(mids, mids, hist.T, levels=4, colors=f"C{i}", alpha=0.4)
            ax[0].plot([], [], color=f"C{i}", label=LABELS[method])
            s = runs[path_seed][0]
            ax[2].scatter(s[:, 0], s[:, 1], s=0.5, alpha=0.25, color=f"C{i}", label=LABELS[method])
        ax[2].set_facecolor("#e8e8e8")
        display_energy = -np.log(display_density) if dimension == 3 else energy
        image = ax[1].contourf(plot_xx, plot_yy, display_energy, levels=30)
        fig.colorbar(image, ax=ax[1], label="Projected energy" if dimension == 3 else "Energy")
        for i, method in enumerate(raw):
            if method in destinations:
                loc = destinations[method]
                ax[1].scatter(loc[:, 0], loc[:, 1], s=9, color=f"C{i}", label=LABELS[method])
        for a in ax[:3]:
            if dataset == "earthquakes":
                a.set(xlabel="Scaled longitude coordinate" if dimension == 3 else "Projected longitude offset (degrees)",
                      ylabel="Scaled latitude coordinate" if dimension == 3 else "Latitude offset (degrees)")
            else:
                a.set(xlabel="x", ylabel="y")
    ax[0].set_title("Target and mean sample density" + (" (depth marginalized)" if dimension == 3 else ""))
    ax[1].set_title("Energy landscape and jump centers" + (" (depth marginalized)" if dimension == 3 else ""))
    ax[2].set_title(f"Walking paths (seed {path_seed})" + (" projected to x-y" if dimension == 3 else ""))
    if dimension in (2, 3):
        handles = [Line2D([0], [0], color="black", label="Target density")]
        handles.extend(Line2D([0], [0], color=f"C{i}", marker="o", markersize=5,
                              label=LABELS[method]) for i, method in enumerate(raw))
        fig.legend(handles=handles, loc="outside lower center", ncol=min(4, len(handles)), fontsize="small")
    else:
        for a in ax[:3]:
            if a.get_legend_handles_labels()[0]:
                a.legend()
    if pairs is None:
        ax[3].axis("off")
        ax[3].text(0.5, 0.5, "Persistence not selected", ha="center", va="center")
    else:
        finite = np.array([pair for dim, pair in pairs if dim == 0 and np.isfinite(pair[1])]).reshape(-1, 2)
        if len(finite):
            ax[3].scatter(finite[:, 0], finite[:, 1])
            limits = [finite.min(), finite.max()]
            ax[3].plot(limits, limits, color="gray", linestyle="--")
        ax[3].set(title=f"H0 persistence ({backend}, finite)", xlabel="Birth energy", ylabel="Death energy")
    metric_fig = next(iter(metrics.values())).plot(comparisons=metrics, shared_legend=(dimension in (2, 3)))
    if dimension in (2, 3):
        region_label = "nearest grid-peak reference regions" if dataset == "earthquakes" else "nearest target-center regions"
        metric_fig._suptitle.set_text(f"{dimension}D metrics (sliced Wasserstein; {region_label})")
        for a in metric_fig.axes:
            a.set_title(a.get_title().replace("Wasserstein", "Sliced Wasserstein"))
            a.set_ylabel(a.get_ylabel().replace("Wasserstein", "Sliced Wasserstein"))
    for method, runs in raw.items():
        print(f"{LABELS[method]} mean runtime over {seeds} seeds (including setup): {np.mean([r[2] for r in runs]):.3f}s")
    for method, loc in destinations.items():
        print(f"{LABELS[method]} jump centers: {np.array2string(loc, precision=3)}")
    if optimization_evaluations:
        print(f"Multistart mean optimization energy evaluations: {np.mean(optimization_evaluations):.1f}")
    if jams_evaluations:
        print(f"JAMS mean setup energy evaluations: {np.mean(jams_evaluations):.1f}; "
              f"adaptation warm-up: {jams_warmup} iterations (included in plots)")
    results_dir = Path(__file__).resolve().parent / "results" / f"{dimension}d"
    timestamp = datetime.now().strftime("%m%d_%H%M")
    results_dir.mkdir(parents=True, exist_ok=True)
    run_dir = results_dir / timestamp
    suffix = 1
    while True:
        try:
            run_dir.mkdir(exist_ok=False)
            break
        except FileExistsError:
            suffix += 1
            run_dir = results_dir / f"{timestamp}_{suffix:02d}"
    figures = [(fig, "sampling_and_persistence.png"), (metric_fig, "metrics.png"),
               (diagnostics_fig, "proposal_diagnostics.png")]
    if region_fig is not None:
        figures.append((region_fig, "reference_regions.png"))
    if depth_fig is not None:
        figures.append((depth_fig, "earthquake_depth.png"))
    for figure, filename in figures:
        figure.savefig(run_dir / filename, dpi=180)
        plt.close(figure)
    print(f"Figures saved in: {run_dir}")


def main_1d(seeds, path_seed, backend, methods=("mh", "tda"), n_clusters=5, **kwargs):
    _run(1, seeds, path_seed, backend, methods, n_clusters, **kwargs)


def main_2d(seeds, path_seed, backend, methods=("mh", "tda"), n_clusters=50, **kwargs):
    _run(2, seeds, path_seed, backend, methods, n_clusters, **kwargs)


def main_3d(seeds, path_seed, backend, methods=("mh", "tda"), n_clusters=10, **kwargs):
    _run(3, seeds, path_seed, backend, methods, n_clusters, **kwargs)
