import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import wasserstein_distance
from scipy.integrate import cumulative_trapezoid

class ComputeMetrics1D:
    def __init__(self, samples, grid, density, runtime, elapsed):
        self.samples = np.asarray(samples, dtype=float)
        self.grid = np.asarray(grid, dtype=float)
        self.density = np.asarray(density, dtype=float)
        self.runtime = runtime
        self.elapsed = np.asarray(elapsed, dtype=float)
        if len(self.samples) < 2 or runtime <= 0:
            raise ValueError("At least two samples and a positive runtime are required")

    def wasserstein(self, checkpoints):
        weights = self.density / self.density.sum()
        return np.array([wasserstein_distance(self.samples[:n], self.grid, v_weights=weights)
                         for n in checkpoints])

    def ess(self, values=None):
        values = self.samples if values is None else np.asarray(values, dtype=float)
        x = values - values.mean()
        n = len(x)
        if np.all(x == 0):
            return 0.0
        size = 1 << (2 * n - 1).bit_length()
        spectrum = np.fft.rfft(x, n=size)
        acov = np.fft.irfft(spectrum * spectrum.conj(), n=size)[:n]
        rho = acov / acov[0]
        # Initial positive sequence of paired autocorrelations.
        pairs = rho[1:-1:2] + rho[2::2]
        nonpositive = np.flatnonzero(pairs <= 0)
        if len(nonpositive):
            pairs = pairs[:nonpositive[0]]
        return min(float(n), float(n / (1 + 2 * pairs.sum())))

    def basin_ess(self):
        minima = np.flatnonzero((self.density[1:-1] < self.density[:-2]) &
                                (self.density[1:-1] < self.density[2:])) + 1
        basin_ids = np.searchsorted(self.grid[minima], self.samples)
        return np.array([self.ess(basin_ids == i) for i in range(len(minima) + 1)])

    def mode_masses(self, n_samples=None):
        minima = np.flatnonzero((self.density[1:-1] < self.density[:-2]) &
                                (self.density[1:-1] < self.density[2:])) + 1
        boundaries = self.grid[minima]
        samples = self.samples if n_samples is None else self.samples[:n_samples]
        if not len(samples):
            raise ValueError("At least one sample is required to calculate mode masses")
        observed = np.bincount(np.searchsorted(boundaries, samples),
                               minlength=len(boundaries) + 1) / len(samples)
        cdf = cumulative_trapezoid(self.density, self.grid, initial=0)
        cdf /= cdf[-1]
        target = np.diff(np.r_[0, cdf[minima], 1])
        return observed, target

    def mode_mass_error(self, n_samples=None):
        """Total variation between observed and target reference-region masses."""
        observed, target = self.mode_masses(n_samples)
        return 0.5 * float(np.abs(observed - target).sum())

    def basin_coverage(self):
        minima = np.flatnonzero((self.density[1:-1] < self.density[:-2]) &
                                (self.density[1:-1] < self.density[2:])) + 1
        basin_ids = np.searchsorted(self.grid[minima], self.samples)
        first_visits = np.full(len(minima) + 1, len(self.samples), dtype=int)
        np.minimum.at(first_visits, basin_ids, np.arange(len(self.samples)))
        return np.searchsorted(np.sort(first_visits), np.arange(len(self.samples)), side="right")

    def within_basin_wasserstein(self, n_samples=None):
        minima = np.flatnonzero((self.density[1:-1] < self.density[:-2]) &
                                (self.density[1:-1] < self.density[2:])) + 1
        boundaries = self.grid[minima]
        samples = self.samples if n_samples is None else self.samples[:n_samples]
        sample_ids = np.searchsorted(boundaries, samples)
        grid_ids = np.searchsorted(boundaries, self.grid)
        distances = []
        for i in range(len(boundaries) + 1):
            basin_samples = samples[sample_ids == i]
            mask = grid_ids == i
            if len(basin_samples) == 0 or not np.any(mask):
                distances.append(np.nan)
            else:
                distances.append(wasserstein_distance(basin_samples, self.grid[mask],
                                                       v_weights=self.density[mask]))
        return np.array(distances)

    def within_basin_summary(self, n_samples=None):
        """Final conditional distance and target mass of unvisited regions."""
        observed, target = self.mode_masses(n_samples)
        distances = self.within_basin_wasserstein(n_samples)
        visited = observed > 0
        valid = visited & np.isfinite(distances) & (target > 0)
        visited_mass = target[valid].sum()
        weighted = float(np.dot(target[valid], distances[valid]) / visited_mass) if visited_mass > 0 else np.nan
        return weighted, float(target[~visited].sum())

    def plot(self, other=None, comparisons=None, shared_legend=False):
        fig, axes = plt.subplots(2, 4, figsize=(19, 8), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04, hspace=0.04)
        fig.suptitle("1D sampling metrics")
        ax = [*axes[0, :3], *axes[1, :3]]
        coverage_time_ax = axes[0, 3]
        summary_ax = axes[1, 3]
        summary_ax.axis("off")
        if comparisons is None:
            comparisons = {"MH": self}
            if other is not None:
                comparisons["MH + TDA"] = other
        names = list(comparisons)
        metrics = list(comparisons.values())
        fig.set_size_inches(19, max(8, 5 + 0.7 * len(metrics)))
        for i, (name, metric) in enumerate(comparisons.items()):
            checkpoints = np.unique(np.linspace(1, len(metric.samples), min(100, len(metric.samples)), dtype=int))
            ax[0].plot(checkpoints, metric.wasserstein(checkpoints), label=name, color=f"C{i}")
            low, high = metric.wasserstein_spread(checkpoints)
            ax[0].fill_between(checkpoints, low, high, color=f"C{i}", alpha=0.2)
        if not shared_legend:
            ax[0].legend()
        ax[0].set(title="Wasserstein distance ↓", xlabel="Iterations", ylabel="Wasserstein distance to target")
        for i, (name, metric) in enumerate(zip(names, metrics)):
            steps = np.unique(np.linspace(1, len(metric.samples), min(100, len(metric.samples)), dtype=int))
            times, distances, low, high = metric.wasserstein_over_time(steps)
            ax[1].plot(times, distances, label=name)
            ax[1].fill_between(times, low, high, color=f"C{i}", alpha=0.2)
            iteration_coverage = metric.basin_coverage()
            ax[2].step(np.arange(1, len(metric.samples) + 1), iteration_coverage, where="post", label=name)
            low, high = metric.basin_coverage_spread()
            ax[2].fill_between(np.arange(1, len(metric.samples) + 1), low, high,
                               step="post", color=f"C{i}", alpha=0.2)
            times, coverage, low, high = metric.basin_coverage_over_time()
            coverage_time_ax.step(times, coverage, where="post", color=f"C{i}", label=name)
            coverage_time_ax.fill_between(times, low, high, step="post", color=f"C{i}", alpha=0.2)
            full_coverage = len(metric.mode_masses()[1])
            iteration_reached = np.flatnonzero(iteration_coverage >= full_coverage)
            if len(iteration_reached):
                index = iteration_reached[0]
                ax[2].annotate("▼", (index + 1, iteration_coverage[index]), xytext=(0, 0),
                               textcoords="offset points", ha="center", va="bottom",
                               fontsize=11, color=f"C{i}", zorder=5)
            reached = np.flatnonzero(coverage >= full_coverage)
            if len(reached):
                index = reached[0]
                coverage_time_ax.annotate("▼", (times[index], coverage[index]), xytext=(0, 0),
                                          textcoords="offset points", ha="center", va="bottom",
                                          fontsize=11, color=f"C{i}", zorder=5)
        ax[1].set(title="Wasserstein distance ↓", xlabel="Elapsed time (seconds)", ylabel="Wasserstein distance to target")
        ax[1].set_yscale("log", nonpositive="mask")
        ax[2].set(title="Basin coverage ↑", xlabel="Iterations", ylabel="Distinct basins visited")
        coverage_time_ax.set(title="Basin coverage ↑", xlabel="Elapsed time (seconds)",
                             ylabel="Distinct basins visited")
        basin_count = len(self.mode_masses()[1])
        ax[2].set_yticks(np.arange(basin_count + 1))
        coverage_time_ax.set_yticks(np.arange(basin_count + 1))
        for count in range(1, basin_count + 1):
            ax[2].axhline(count, color="gray", alpha=0.3, linewidth=0.8, zorder=0)
            coverage_time_ax.axhline(count, color="gray", alpha=0.3, linewidth=0.8, zorder=0)
        if not shared_legend:
            ax[1].legend()
            ax[2].legend()
            coverage_time_ax.legend()
        esses = [metric.basin_ess() for metric in metrics]
        x_positions = np.arange(len(esses[0]))
        rate_axis = ax[3].twinx()
        width = 0.8 / (2 * len(metrics))
        for i, (name, metric, values) in enumerate(zip(names, metrics, esses)):
            offset = (2 * i - len(metrics) + 0.5) * width
            ax[3].bar(x_positions + offset, values, width=width, color=f"C{i}", label=f"{name} ESS")
            rate_axis.bar(x_positions + offset + width, metric.basin_ess_per_second(), width=width,
                          color=f"C{i}", alpha=0.45, label=f"{name} ESS/second")
        ax[3].set(title="Basin indicator efficiency ↑", xlabel="Basin", ylabel="ESS",
                  xticks=x_positions, xticklabels=np.arange(1, len(x_positions) + 1))
        rate_axis.set_ylabel("ESS / second")
        handles = [] if shared_legend else [Patch(facecolor=f"C{i}", label=f"{name} (ESS)") for i, name in enumerate(names)]
        if shared_legend:
            handles.append(Patch(facecolor="gray", label="ESS"))
        handles.append(Patch(facecolor="gray", alpha=0.45, label="ESS / second"))
        ax[3].legend(handles=handles, fontsize="small")
        _, target = metrics[0].mode_masses()
        positions = np.arange(len(target))
        mass_width = 0.8 / (len(metrics) + 1)
        for i, (name, metric) in enumerate(zip(names, metrics)):
            offset = (i - len(metrics) / 2) * mass_width
            ax[4].bar(positions + offset, metric.mode_masses()[0], mass_width,
                      label=name, color=f"C{i}")
        ax[4].bar(positions + len(metrics) / 2 * mass_width, target, mass_width,
                  color="black", alpha=0.5, label="Target")
        ax[4].set(title="Mode mass (difference = error) ↓", xlabel="Basin", ylabel="Proportion",
                  xticks=positions, xticklabels=np.arange(1, len(target) + 1))
        if not shared_legend:
            ax[4].legend(fontsize="small")
        basin_ax = ax[5]
        fractions = [("Early", 0.1), ("Middle", 0.5), ("Final", 1.0)]
        width = 0.8 / (len(metrics) * len(fractions))
        for i, (name, metric) in enumerate(zip(names, metrics)):
            for j, (stage, fraction) in enumerate(fractions):
                distances = metric.within_basin_at_fraction(fraction)
                offset = (i * len(fractions) + j - (len(metrics) * len(fractions) - 1) / 2) * width
                basin_ax.bar(np.arange(len(distances)) + offset, distances, width=width,
                             color=f"C{i}", alpha=(0.35, 0.65, 1.0)[j])
        basin_ax.set(title="Within-basin Wasserstein ↓", xlabel="Basin", ylabel="Distance",
                     xticks=np.arange(len(distances)), xticklabels=np.arange(1, len(distances) + 1))
        handles = [] if shared_legend else [Patch(facecolor=f"C{i}", label=f"{name} (final)") for i, name in enumerate(names)]
        handles += [Patch(facecolor="gray", alpha=0.35, label="Early (10%)"),
                    Patch(facecolor="gray", alpha=0.65, label="Middle (50%)")]
        if shared_legend:
            handles.append(Patch(facecolor="gray", label="Final (100%)"))
        basin_ax.legend(handles=handles, fontsize="small")
        summary_ax.set_title("Final sampling summary ↓", fontsize="medium")
        summary_ax.text(0.02, 0.94, "Method", weight="bold", fontsize="small", transform=summary_ax.transAxes)
        summary_ax.text(0.59, 0.94, "Mass error", weight="bold", fontsize="small", ha="right", transform=summary_ax.transAxes)
        summary_ax.text(0.75, 0.94, r"$d_W$", weight="bold", fontsize="small", ha="right", transform=summary_ax.transAxes)
        summary_ax.text(0.98, 0.94, "Unvisited", weight="bold", fontsize="small", ha="right", transform=summary_ax.transAxes)
        iteration_values = [(metric.mode_mass_error(), *metric.within_basin_summary()) for metric in metrics]
        time_values = [metric.equal_time_summary() if hasattr(metric, "equal_time_summary") else values
                       for metric, values in zip(metrics, iteration_values)]
        step = 0.78 / (2 * len(metrics) + 2)
        y = 0.90
        for section_index, (section, values) in enumerate(((f"Final iteration ({len(metrics[0].samples):,})", iteration_values),
                                                            ("Final time (equal budget)", time_values))):
            if section_index:
                summary_ax.plot([0.02, 0.98], [y + 0.25 * step] * 2, color="gray", linewidth=0.6,
                                transform=summary_ax.transAxes)
            summary_ax.text(0.02, y, section, fontsize="small", weight="bold", va="top", transform=summary_ax.transAxes)
            y -= step
            numeric = np.asarray(values, dtype=float)
            best = [np.min(column[np.isfinite(column)]) if np.any(np.isfinite(column)) else np.nan
                    for column in numeric.T]
            second = []
            for col, column in enumerate(numeric.T):
                remaining = column[np.isfinite(column) & ~np.isclose(column, best[col])]
                second.append(np.min(remaining) if len(remaining) else np.nan)
            for i, (name, row) in enumerate(zip(names, numeric)):
                summary_ax.text(0.02, y, name, color=f"C{i}", fontsize="small", va="top", transform=summary_ax.transAxes)
                for col, (x, value) in enumerate(zip((0.59, 0.75, 0.98), row)):
                    formatted = (f"{value:.1%}" if col == 2 else f"{value:.3f}") if np.isfinite(value) else "—"
                    if np.isfinite(value) and np.isclose(value, second[col]):
                        formatted = "".join(character + "\u0332" for character in formatted)
                    summary_ax.text(x, y, formatted, fontsize="small", ha="right", va="top",
                                    weight="bold" if np.isfinite(value) and np.isclose(value, best[col]) else "normal",
                                    transform=summary_ax.transAxes)
                y -= step
        summary_ax.text(0.02, 0.02, r"$d_W$: target-mass-weighted over visited regions",
                        fontsize="small", wrap=True, transform=summary_ax.transAxes)
        if shared_legend:
            method_handles = [Patch(facecolor=f"C{i}", label=name) for i, name in enumerate(names)]
            method_handles.append(Patch(facecolor="black", alpha=0.5, label="Target"))
            fig.legend(handles=method_handles, loc="outside lower center",
                       ncol=min(4, len(method_handles)), fontsize="small")
        return fig

    def wasserstein_over_time(self, steps):
        values = self.wasserstein(steps)
        return self.elapsed[steps - 1], values, values, values

    def wasserstein_spread(self, checkpoints):
        values = self.wasserstein(checkpoints)
        return values, values

    def basin_coverage_spread(self):
        values = self.basin_coverage()
        return values, values

    def basin_coverage_over_time(self):
        times = np.r_[0.0, self.elapsed]
        values = np.r_[0, self.basin_coverage()]
        return times, values, values, values

    def basin_ess_per_second(self):
        return self.basin_ess() / self.runtime

    def within_basin_at_fraction(self, fraction):
        n_samples = np.searchsorted(self.elapsed, fraction * self.runtime, side="right")
        return self.within_basin_wasserstein(n_samples)


class MeanMetrics1D(ComputeMetrics1D):
    """Average metrics calculated separately for each independent run."""
    def __init__(self, runs):
        self.runs = runs
        first = runs[0]
        super().__init__(first.samples, first.grid, first.density,
                         np.mean([r.runtime for r in runs]), first.elapsed)

    def wasserstein(self, checkpoints):
        return np.mean([r.wasserstein(checkpoints) for r in self.runs], axis=0)

    def wasserstein_spread(self, checkpoints):
        values = np.array([r.wasserstein(checkpoints) for r in self.runs])
        return values.min(axis=0), values.max(axis=0)

    def wasserstein_over_time(self, steps):
        curves = []
        for run in self.runs:
            run = getattr(run, "time_run", run)
            checkpoints = np.unique(np.linspace(1, len(run.samples), len(steps), dtype=int))
            curves.append((run.elapsed[checkpoints - 1], run.wasserstein(checkpoints)))
        start = max(t[0] for t, _ in curves)
        end = min(min(t[-1] for t, _ in curves), getattr(self, "time_plot_end", np.inf))
        if start >= end:
            raise ValueError("Seed runs have no common elapsed-time interval")
        times = np.linspace(start, end, len(steps))
        values = np.array([np.interp(times, t, v) for t, v in curves])
        return times, values.mean(axis=0), values.min(axis=0), values.max(axis=0)

    def basin_coverage(self):
        return np.mean([r.basin_coverage() for r in self.runs], axis=0)

    def basin_coverage_spread(self):
        values = np.array([r.basin_coverage() for r in self.runs])
        return values.min(axis=0), values.max(axis=0)

    def basin_coverage_over_time(self):
        # Stop at the earliest completed run so every seed contributes throughout.
        coverage_runs = [getattr(r, "coverage_run", r) for r in self.runs]
        end = min(min(r.elapsed[-1] for r in coverage_runs), getattr(self, "time_plot_end", np.inf))
        times = np.linspace(0.0, end, 1001)
        curves = []
        for run in coverage_runs:
            indices = np.searchsorted(run.elapsed, times, side="right")
            coverage = np.r_[0, run.basin_coverage()]
            curves.append(coverage[indices])
        values = np.asarray(curves)
        return times, values.mean(axis=0), values.min(axis=0), values.max(axis=0)

    def basin_ess(self):
        return np.mean([r.basin_ess() for r in self.runs], axis=0)

    def basin_ess_per_second(self):
        return np.mean([r.basin_ess_per_second() for r in self.runs], axis=0)

    def mode_masses(self):
        return np.mean([r.mode_masses()[0] for r in self.runs], axis=0), self.runs[0].mode_masses()[1]

    def mode_mass_error(self):
        """Average each seed's total-variation error, without cancellation."""
        return float(np.mean([r.mode_mass_error() for r in self.runs]))

    def within_basin_at_fraction(self, fraction):
        values = np.array([r.within_basin_at_fraction(fraction) for r in self.runs])
        counts = np.sum(np.isfinite(values), axis=0)
        return np.divide(np.nansum(values, axis=0), counts,
                         out=np.full(values.shape[1], np.nan), where=counts > 0)

    def within_basin_summary(self):
        summaries = np.asarray([r.within_basin_summary() for r in self.runs])
        valid = np.isfinite(summaries[:, 0])
        weighted = float(summaries[valid, 0].mean()) if np.any(valid) else np.nan
        return weighted, float(summaries[:, 1].mean())

    def equal_time_summary(self):
        """Mean per-seed metrics using samples observed by the shared endpoint."""
        results = []
        for original in self.runs:
            run = getattr(original, "time_run", original)
            end = min(getattr(self, "time_plot_end", run.elapsed[-1]), run.elapsed[-1])
            n = np.searchsorted(run.elapsed, end, side="right")
            if n == 0:
                results.append((np.nan, np.nan, 1.0))
            else:
                weighted, unvisited = run.within_basin_summary(n)
                results.append((run.mode_mass_error(n), weighted, unvisited))
        values = np.asarray(results)
        averages = []
        for col in values.T:
            valid = np.isfinite(col)
            averages.append(float(col[valid].mean()) if valid.any() else np.nan)
        return tuple(averages)

class ComputeMetricsND(ComputeMetrics1D):
    """2D/3D metrics using nearest-center regions and sliced Wasserstein distance."""

    def __init__(self, samples, grid, density, runtime, elapsed, centers, target_points):
        super().__init__(samples, grid, density, runtime, elapsed)
        self.centers = np.asarray(centers)
        self.target_points = np.asarray(target_points)
        self.weights = self.density.ravel() / self.density.sum()
        if self.samples.shape[1] == 3:
            z = (np.arange(8) + 0.5) * 2 / 8 - 1
            phi = np.arange(8) * np.pi * (3 - np.sqrt(5))
            self.directions = np.column_stack((np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z))
        else:
            angles = np.arange(8) * np.pi / 8
            self.directions = np.column_stack((np.cos(angles), np.sin(angles)))
        self.target_projection = self.target_points @ self.directions.T
        self.sample_projection = self.samples @ self.directions.T
        self.sample_ids = self._basin_ids(self.samples)
        self.target_ids = self._basin_ids(self.target_points)

    def _basin_ids(self, points):
        return np.argmin(np.sum((points[:, None, :] - self.centers[None, :, :]) ** 2, axis=2), axis=1)

    def wasserstein(self, checkpoints):
        return np.array([np.mean([wasserstein_distance(self.sample_projection[:n, j],
                              self.target_projection[:, j], v_weights=self.weights)
                              for j in range(len(self.directions))]) for n in checkpoints])

    def basin_ess(self):
        return np.array([self.ess(self.sample_ids == i) for i in range(len(self.centers))])

    def mode_masses(self, n_samples=None):
        n = len(self.samples) if n_samples is None else n_samples
        if n < 1:
            raise ValueError("At least one sample is required to calculate mode masses")
        observed = np.bincount(self.sample_ids[:n], minlength=len(self.centers)) / n
        target = np.bincount(self.target_ids, weights=self.weights, minlength=len(self.centers))
        return observed, target

    def basin_coverage(self):
        first = np.full(len(self.centers), len(self.samples), dtype=int)
        np.minimum.at(first, self.sample_ids, np.arange(len(self.samples)))
        return np.searchsorted(np.sort(first), np.arange(len(self.samples)), side="right")

    def within_basin_wasserstein(self, n_samples=None):
        n = len(self.samples) if n_samples is None else n_samples
        result = []
        for i in range(len(self.centers)):
            sample_mask = self.sample_ids[:n] == i
            target_mask = self.target_ids == i
            if not np.any(sample_mask) or not np.any(target_mask):
                result.append(np.nan)
                continue
            result.append(np.mean([wasserstein_distance(self.sample_projection[:n, j][sample_mask],
                          self.target_projection[target_mask, j], v_weights=self.weights[target_mask])
                          for j in range(len(self.directions))]))
        return np.array(result)


ComputeMetrics2D = ComputeMetricsND


