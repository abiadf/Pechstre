import numpy as np
import cripser
import gudhi

class Persistence1D:
    def __init__(self, method="gudhi"):
        if method not in ("gudhi", "cripser"):
            raise ValueError("Persistence method must be 'gudhi' or 'cripser'")
        self.method = method
        self.basins = None

    def apply_1d_persistence(self, energy_array: np.ndarray) -> list:
        """Apply 1D persistence to the energy function."""
        if self.method == "cripser":
            self._pairs = cripser.compute_ph(energy_array, maxdim=0)
            return [(int(row[0]), (row[1], row[2])) for row in self._pairs]
        self._complex = gudhi.CubicalComplex(top_dimensional_cells=energy_array)
        return self._complex.persistence(homology_coeff_field=2)

    def extract_basins(self, grid: np.ndarray, energy_array: np.ndarray, min_persistence: float = 0.1) -> np.ndarray:
        """Extract coordinates of significant persistent basins."""
        if self.method == "cripser":
            pairs = cripser.compute_ph(energy_array, maxdim=0)
            self.basins = np.sort([grid[int(row[3])] for row in pairs
                                   if np.isinf(row[2]) or row[2] - row[1] >= min_persistence])
            return self.basins

        cc = gudhi.CubicalComplex(top_dimensional_cells=energy_array)
        cc.persistence(homology_coeff_field=2)

        regular, essential = cc.cofaces_of_persistence_pairs()
        basins = []

        if len(regular) > 0:
            for birth, death in regular[0]:
                persistence = energy_array[death] - energy_array[birth]
                if persistence >= min_persistence:
                    basins.append(grid[birth])

        if len(essential) > 0:
            for birth in essential[0]:
                basins.append(grid[birth])

        self.basins = np.sort(basins)
        return self.basins


class Persistence2D:
    """Cubical persistence on a grid indexed as energy[x_index, y_index]."""

    def __init__(self, method="gudhi"):
        if method not in ("gudhi", "cripser"):
            raise ValueError("Persistence method must be 'gudhi' or 'cripser'")
        self.method = method
        self.basins = None

    def apply_2d_persistence(self, energy_array):
        """Return (dimension, (birth, death)) pairs for H0 and H1."""
        energy = np.asarray(energy_array, dtype=float)
        if energy.ndim != 2 or 0 in energy.shape or not np.all(np.isfinite(energy)):
            raise ValueError("energy_array must be a nonempty, finite 2D array")
        if self.method == "cripser":
            pairs = cripser.compute_ph(energy, maxdim=1)
            return [(int(row[0]), (float(row[1]), float(row[2]))) for row in pairs]
        cc = gudhi.CubicalComplex(top_dimensional_cells=energy)
        return cc.persistence(homology_coeff_field=2)

    def extract_basins(self, x_grid, y_grid, energy_array, min_persistence=0.1):
        """Return persistent H0 birth locations as (x, y) coordinates."""
        x_grid = np.asarray(x_grid, dtype=float)
        y_grid = np.asarray(y_grid, dtype=float)
        energy = np.asarray(energy_array, dtype=float)
        if (x_grid.ndim != 1 or y_grid.ndim != 1 or
                energy.shape != (len(x_grid), len(y_grid)) or
                not energy.size or not np.all(np.isfinite(energy))):
            raise ValueError("energy_array must be finite with shape (len(x_grid), len(y_grid))")
        if min_persistence < 0:
            raise ValueError("min_persistence must be nonnegative")
        indices = []
        if self.method == "cripser":
            for row in cripser.compute_ph(energy, maxdim=1):
                if int(row[0]) == 0 and (np.isinf(row[2]) or row[2] - row[1] >= min_persistence):
                    indices.append((int(row[3]), int(row[4])))
        else:
            cc = gudhi.CubicalComplex(top_dimensional_cells=energy)
            cc.persistence(homology_coeff_field=2)
            regular, essential = cc.cofaces_of_persistence_pairs()
            if len(regular):
                flat_energy = energy.ravel(order="F")
                for birth, death in regular[0]:
                    if flat_energy[death] - flat_energy[birth] >= min_persistence:
                        indices.append(np.unravel_index(birth, energy.shape, order="F"))
            if len(essential):
                indices.extend(np.unravel_index(birth, energy.shape, order="F") for birth in essential[0])
        self.basins = np.array([(x_grid[i], y_grid[j]) for i, j in indices], dtype=float).reshape(-1, 2)
        return self.basins




class Persistence3D:
    """3D cubical persistence with H0 birth locations in grid coordinates."""
    def __init__(self, method="gudhi"):
        if method not in ("gudhi", "cripser"):
            raise ValueError("Persistence method must be 'gudhi' or 'cripser'")
        self.method = method

    def apply_3d_persistence(self, energy_array):
        energy = np.asarray(energy_array, dtype=float)
        if energy.ndim != 3 or not energy.size or not np.isfinite(energy).all():
            raise ValueError("energy_array must be a nonempty finite 3D array")
        if self.method == "cripser":
            return [(int(row[0]), (float(row[1]), float(row[2])))
                    for row in cripser.compute_ph(energy, maxdim=2)]
        return gudhi.CubicalComplex(top_dimensional_cells=energy).persistence(homology_coeff_field=2)

    def extract_basins(self, grid, energy_array, min_persistence=0.1):
        energy = np.asarray(energy_array, dtype=float)
        grid = np.asarray(grid, dtype=float)
        if energy.shape != (len(grid),) * 3 or not np.isfinite(energy).all() or min_persistence < 0:
            raise ValueError("Expected a finite cubic 3D grid and nonnegative threshold")
        indices = []
        if self.method == "cripser":
            for row in cripser.compute_ph(energy, maxdim=2):
                if int(row[0]) == 0 and (np.isinf(row[2]) or row[2] - row[1] >= min_persistence):
                    indices.append(tuple(int(v) for v in row[3:6]))
        else:
            cc = gudhi.CubicalComplex(top_dimensional_cells=energy)
            cc.persistence(homology_coeff_field=2)
            regular, essential = cc.cofaces_of_persistence_pairs()
            flat = energy.ravel(order="F")
            if len(regular):
                indices.extend(np.unravel_index(birth, energy.shape, order="F")
                               for birth, death in regular[0] if flat[death] - flat[birth] >= min_persistence)
            if len(essential):
                indices.extend(np.unravel_index(birth, energy.shape, order="F") for birth in essential[0])
        return np.asarray([grid[list(idx)] for idx in indices], dtype=float).reshape(-1, 3)
