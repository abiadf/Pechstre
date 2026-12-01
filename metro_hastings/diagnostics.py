"""Proposal diagnostics using common reference regions across methods."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.spatial import cKDTree


def spatial_order_2d(centers, bits=12):
    """Order points along a Hilbert curve starting at the upper-left corner."""
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 2 or not np.all(np.isfinite(centers)):
        raise ValueError("centers must be a finite array of 2D points")
    if not len(centers):
        return np.array([], dtype=int)
    if not 1 <= bits <= 16:
        raise ValueError("bits must be between 1 and 16")
    low = centers.min(axis=0)
    extent = np.ptp(centers, axis=0)
    extent[extent == 0] = 1
    side = 1 << bits
    coords = np.floor((centers - low) / extent * (side - 1)).astype(int)
    coords[:, 1] = side - 1 - coords[:, 1]
    distances = np.empty(len(coords), dtype=np.int64)
    for i, (x, y) in enumerate(coords):
        distance = 0
        step = side // 2
        while step:
            rx = int(bool(x & step))
            ry = int(bool(y & step))
            distance += step * step * ((3 * rx) ^ ry)
            if ry == 0:
                if rx == 1:
                    x, y = step - 1 - x, step - 1 - y
                x, y = y, x
            step //= 2
        distances[i] = distance
    return np.argsort(distances, kind="stable")


def plot_region_key(grid, density, centers):
    """Show the numbered centers used by metrics and proposal diagnostics."""
    fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    ax.contourf(xx, yy, density, levels=25, cmap="Greys", alpha=0.55)
    ax.scatter(centers[:, 0], centers[:, 1], s=12, color="black", zorder=3)
    for number, (x, y) in enumerate(centers, start=1):
        ax.annotate(str(number), (x, y), xytext=(3, 3), textcoords="offset points",
                    fontsize=7, color="black", zorder=4,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=0.4))
    ax.set(title="Reference region numbers (spatial order)", xlabel="x", ylabel="y", aspect="equal")
    return fig


class ProposalRecorder:
    """Collect proposals without affecting the sampler's random choices."""
    def __init__(self, dimension, grid, density, centers=None):
        self.dimension = dimension
        if dimension == 1:
            density = np.asarray(density)
            minima = np.flatnonzero((density[1:-1] < density[:-2]) &
                                    (density[1:-1] < density[2:])) + 1
            self.boundaries = np.asarray(grid)[minima]
            self.n_regions = len(self.boundaries) + 1
            boundaries = np.r_[0, minima, len(density)]
            self.centers = np.array([grid[a + np.argmax(density[a:b])] for a, b in zip(boundaries[:-1], boundaries[1:])])[:, None]
        else:
            self.centers = np.asarray(centers)
            self.tree = cKDTree(self.centers)
            self.n_regions = len(centers)
        self.sources, self.proposals, self.accepted = [], [], []
        self.pair_sources, self.pair_destinations, self.pair_accepted = [], [], []

    def record(self, source, proposal, accepted, selected_pair=None):
        self.sources.append(np.asarray(source, dtype=float).copy())
        self.proposals.append(np.asarray(proposal, dtype=float).copy())
        self.accepted.append(bool(accepted))
        if selected_pair is not None:
            self.pair_sources.append(np.asarray(selected_pair[0], dtype=float).copy())
            self.pair_destinations.append(np.asarray(selected_pair[1], dtype=float).copy())
            self.pair_accepted.append(bool(accepted))

    def _regions(self, points):
        points = np.asarray(points, dtype=float)
        if self.dimension == 1:
            return np.searchsorted(self.boundaries, points.reshape(-1))
        return self.tree.query(points.reshape(-1, self.centers.shape[1]))[1]

    def matrices(self, selected=False):
        if selected:
            sources, proposals, accepted = self.pair_sources, self.pair_destinations, self.pair_accepted
        else:
            sources, proposals, accepted = self.sources, self.proposals, self.accepted
        shape = (self.n_regions, self.n_regions)
        proposed = np.zeros(shape, dtype=np.int64)
        accepted_counts = np.zeros(shape, dtype=np.int64)
        if sources:
            src = self._regions(sources)
            dst = self._regions(proposals)
            np.add.at(proposed, (src, dst), 1)
            mask = np.asarray(accepted, dtype=bool)
            np.add.at(accepted_counts, (src[mask], dst[mask]), 1)
        return proposed, accepted_counts


def plot_proposal_diagnostics(recorders):
    """Show one column per method and one row per reference-region metric."""
    views = [(name, *recorder.matrices()) for name, recorder in recorders.items()]
    max_count = max(max(int(proposed.max()), int(accepted.max()))
                    for _, proposed, accepted in views)
    count_norm = LogNorm(vmin=1, vmax=max(2, max_count))
    fig, axes = plt.subplots(3, len(views), figsize=(max(6, 3.5 * len(views) + 1), 12),
                             squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.03, hspace=0.04)
    fig.suptitle("Proposal diagnostics — reference regions")
    images = [None, None, None]
    for col, (name, proposed, accepted) in enumerate(views):
        rate = np.divide(accepted, proposed, out=np.full(proposed.shape, np.nan), where=proposed > 0)
        for row, (values, label) in enumerate(((proposed, "Proposals"), (accepted, "Accepted"), (rate, "Acceptance rate"))):
            ax = axes[row, col]
            if row < 2:
                image = ax.imshow(np.ma.masked_equal(values, 0), origin="lower", aspect="auto",
                                  cmap="plasma", norm=count_norm)
            else:
                image = ax.imshow(np.ma.masked_invalid(values), origin="lower", aspect="auto",
                                  cmap="RdYlGn", vmin=0, vmax=1)
            images[row] = image
            ax.set_facecolor("#d0d0d0")
            if row == 0:
                ax.set_title(name, fontsize="medium", fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{label}\nCurrent sample's region")
            if row == 2:
                ax.set_xlabel("Proposed destination region")
            n = proposed.shape[0]
            ticks = np.unique(np.linspace(0, n - 1, min(n, 10), dtype=int))
            ax.set_xticks(ticks, ticks + 1)
            ax.set_yticks(ticks, ticks + 1)
            ax.tick_params(labelsize=8)
    for row, image in enumerate(images):
        fig.colorbar(image, ax=list(axes[row, :]), shrink=0.9, pad=0.01,
                     label="Count (log scale)" if row < 2 else "Acceptance rate")
    return fig
