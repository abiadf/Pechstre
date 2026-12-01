"""Bounded 2D earthquake-catalog density on a local planar approximation."""
import csv
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.interpolate import RegularGridInterpolator

CATALOG_PATH = Path(__file__).resolve().parent / "real_data_examples" / "usgs_japan_m3p5_2015_2024.csv"


def load_earthquakes_2d():
    """Return a Japan-area density, grid and common reference centers.

    Coordinates are projected degrees centered at (138 E, 38 N): x is longitude
    offset times cos(38 degrees), y is latitude offset. A bounded, regularized
    histogram density is smoothed and linearly interpolated on its finite domain.
    """
    path = CATALOG_PATH
    if not path.exists():
        raise FileNotFoundError(f"USGS catalog not found: {path}")
    coordinates = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["type"] != "earthquake" or not row["longitude"] or not row["latitude"]:
                continue
            x = (float(row["longitude"]) - 138.0) * np.cos(np.deg2rad(38.0))
            y = float(row["latitude"]) - 38.0
            if -8 <= x <= 8 and -8 <= y <= 8:
                coordinates.append((x, y))
    points = np.asarray(coordinates, dtype=float).reshape(-1, 2)
    if not len(points):
        raise ValueError("No earthquakes found in the selected region")
    grid = np.linspace(-8, 8, 130)
    spacing = grid[1] - grid[0]
    edges = np.r_[grid - spacing / 2, grid[-1] + spacing / 2]
    counts, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=(edges, edges))
    density = gaussian_filter(counts, sigma=2.0, mode="constant")
    density += density.max() * 1e-8
    density /= density.sum() * spacing**2
    interpolate = RegularGridInterpolator((grid, grid), density, bounds_error=False, fill_value=0.0)

    def target(point):
        return float(interpolate(np.asarray(point, dtype=float).reshape(1, 2))[0])

    # Reference regions are an independent grid-based convention, not known
    # physical fault boundaries or ground-truth geological basins.
    peaks = (density == maximum_filter(density, size=7, mode="constant")) & (density > density.max() * 0.015)
    indices = np.argwhere(peaks)
    indices = indices[np.argsort(density[peaks])[::-1][:30]]
    centers = np.column_stack((grid[indices[:, 0]], grid[indices[:, 1]]))
    initial = centers[0].copy()
    return grid, density, target, centers, initial, len(points)


def load_earthquakes_3d():
    """Japan-area longitude, latitude, and depth density in scaled coordinates.

    x=(longitude-138)*cos(38°)/2+4, y=(latitude-38)/2+4,
    z=depth_km/100. The bounded cube [0,8]^3 covers depths 0–800 km.
    """
    path = CATALOG_PATH
    if not path.exists():
        raise FileNotFoundError(f"USGS catalog not found: {path}")
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["type"] != "earthquake" or not all(row[k] for k in ("longitude", "latitude", "depth")):
                continue
            x = (float(row["longitude"]) - 138) * np.cos(np.deg2rad(38)) / 2 + 4
            y = (float(row["latitude"]) - 38) / 2 + 4
            z = float(row["depth"]) / 100
            if 0 <= x <= 8 and 0 <= y <= 8 and 0 <= z <= 8:
                rows.append((x, y, z))
    points = np.asarray(rows, dtype=float).reshape(-1, 3)
    if not len(points):
        raise ValueError("No earthquake events with depth found in the selected region")
    grid = np.linspace(0, 8, 40)
    spacing = grid[1] - grid[0]
    edges = np.r_[grid - spacing / 2, grid[-1] + spacing / 2]
    counts, _ = np.histogramdd(points, bins=(edges, edges, edges))
    density = gaussian_filter(counts, sigma=1.2, mode="constant")
    density += density.max() * 1e-8
    density /= density.sum() * spacing**3
    interpolate = RegularGridInterpolator((grid, grid, grid), density, bounds_error=False, fill_value=0.0)
    def target(point):
        return float(interpolate(np.asarray(point, dtype=float).reshape(1, 3))[0])
    peaks = (density == maximum_filter(density, size=5, mode="constant")) & (density > density.max() * 0.015)
    indices = np.argwhere(peaks)
    indices = indices[np.argsort(density[peaks])[::-1][:30]]
    centers = grid[indices]
    return grid, density, target, centers, centers[0].copy(), len(points)
