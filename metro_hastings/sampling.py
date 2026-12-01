import numpy as np
from scipy.stats import norm
from time import perf_counter


def mixed_tda_mh(log_density, x_init, n_iterations, basins, local_sigma, global_sigma,
                 jump_probability, global_probability, start_time, time_budget=None,
                 diagnostics=None):
    """Mix symmetric local, global, and TDA center-displacement proposals."""
    if local_sigma <= 0 or global_sigma <= 0:
        raise ValueError("Proposal scales must be positive")
    if not (0 <= jump_probability <= 1 and 0 <= global_probability <= 1 and
            jump_probability + global_probability <= 1):
        raise ValueError("TDA jump and global proposal probabilities must be nonnegative and sum to at most 1")
    initial = np.asarray(x_init, dtype=float)
    scalar = initial.ndim == 0
    x = np.atleast_1d(initial).copy()
    centers = np.asarray(basins, dtype=float).reshape(-1, len(x))
    logp = float(log_density(x))
    if not np.isfinite(logp):
        raise ValueError("Initial log density must be finite")
    samples, elapsed = [], []
    for _ in range(n_iterations):
        if time_budget is not None and perf_counter() - start_time >= time_budget:
            break
        choice = np.random.rand()
        selected_pair = None
        if choice < jump_probability and len(centers) > 1:
            first, second = np.random.choice(len(centers), size=2, replace=False)
            candidate = x + np.random.normal(0, local_sigma, size=x.shape) + centers[second] - centers[first]
            selected_pair = (centers[first], centers[second])
        elif choice < jump_probability + global_probability and choice >= jump_probability:
            candidate = x + np.random.normal(0, global_sigma, size=x.shape)
        else:
            # With fewer than two centers, the unavailable guided branch becomes local.
            candidate = x + np.random.normal(0, local_sigma, size=x.shape)
        proposed_logp = float(log_density(candidate))
        accepted = np.isfinite(proposed_logp) and np.log(np.random.rand()) < min(0.0, proposed_logp - logp)
        if diagnostics is not None:
            diagnostics.record(x, candidate, accepted, selected_pair)
        if accepted:
            x, logp = candidate, proposed_logp
        samples.append(x.copy())
        elapsed.append(perf_counter() - start_time)
    samples = np.asarray(samples).reshape(-1, len(x))
    return (samples[:, 0] if scalar else samples), np.asarray(elapsed)


class MetropolisHastings1D:
    def __init__(self, sigma: float = 0.5):
        self.sigma = sigma

    def evaluate_pi(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the target probability density."""
        return (0.4 * norm.pdf(x, -6, 1)
                + 0.13 * norm.pdf(x, 0, 1)
                + 0.15 * norm.pdf(x, 6, 1)
                + 0.05 * norm.pdf(x, 16.5, 1)
                + 0.27 * norm.pdf(x, 13, 1))

    def evaluate_energy(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the energy function of the target distribution."""
        with np.errstate(divide="ignore"):
            return -np.log(self.evaluate_pi(x))

    def apply_proposal_dist(self, x: float) -> float:
        """Generate a candidate coordinate using Gaussian noise."""
        return x + np.random.normal(0, self.sigma)

    def _apply_acceptance_criteria(self, x: float, candidate: float) -> bool:
        """Accept or reject the candidate using the MH criterion."""
        alpha = min(1.0, self.evaluate_pi(candidate) / self.evaluate_pi(x))
        return np.random.rand() < alpha

    def apply_mh_1d(self, x_init: float = -6.0, n_iterations: int = 10_000,
                 basins=None, jump_probability: float = 0.1, start_time=None, time_budget=None, diagnostics=None):
        """Generate samples using Metropolis-Hastings."""
        x       = x_init
        samples = []
        elapsed = []
        if start_time is None:
            start_time = perf_counter()
        for _ in range(n_iterations):
            if time_budget is not None and perf_counter() - start_time >= time_budget:
                break
            candidate = self.apply_proposal_dist(x)
            selected_pair = None
            if basins is not None and len(basins) > 1 and np.random.rand() < jump_probability:
                first, second = np.random.choice(len(basins), size=2, replace=False)
                candidate += basins[second] - basins[first]
                selected_pair = (basins[first], basins[second])
            accepted = self._apply_acceptance_criteria(x, candidate)
            if diagnostics is not None:
                diagnostics.record(x, candidate, accepted, selected_pair)
            if accepted:
                x = candidate
            samples.append(x)
            elapsed.append(perf_counter() - start_time)
        return np.array(samples), np.array(elapsed)


class MetropolisHastingsND:
    """Random-walk MH for a user-supplied 2D or 3D target density."""

    def __init__(self, target_density, sigma: float = 0.5, dimension: int = 2):
        if not callable(target_density) or sigma <= 0 or dimension not in (2, 3):
            raise ValueError("Provide a callable target density and a positive sigma")
        self.target_density = target_density
        self.sigma = sigma
        self.dimension = dimension

    def evaluate_pi(self, x):
        return float(self.target_density(np.asarray(x, dtype=float)))

    def evaluate_energy(self, x):
        with np.errstate(divide="ignore"):
            return -np.log(self.evaluate_pi(x))

    def apply_mh(self, x_init, n_iterations: int = 10_000, start_time=None,
                 basins=None, jump_probability=0.1, time_budget=None, diagnostics=None):
        """Return samples of shape (n_iterations, dimension) and elapsed times."""
        x = np.asarray(x_init, dtype=float).copy()
        if x.shape != (self.dimension,) or n_iterations < 1 or not np.all(np.isfinite(x)):
            raise ValueError("x_init must match the sampler dimension and n_iterations must be positive")
        density = self.evaluate_pi(x)
        if not np.isfinite(density) or density <= 0:
            raise ValueError("The initial target density must be finite and positive")
        samples = []
        elapsed = []
        if start_time is None:
            start_time = perf_counter()
        for i in range(n_iterations):
            if time_budget is not None and perf_counter() - start_time >= time_budget:
                break
            candidate = x + np.random.normal(0, self.sigma, size=self.dimension)
            selected_pair = None
            if basins is not None and len(basins) > 1 and np.random.rand() < jump_probability:
                first, second = np.random.choice(len(basins), size=2, replace=False)
                candidate += basins[second] - basins[first]
                selected_pair = (basins[first], basins[second])
            proposed_density = self.evaluate_pi(candidate)
            if not np.isfinite(proposed_density) or proposed_density < 0:
                raise ValueError("Target density must be finite and nonnegative")
            accepted = np.random.rand() < min(1.0, proposed_density / density)
            if diagnostics is not None:
                diagnostics.record(x, candidate, accepted, selected_pair)
            if accepted:
                x, density = candidate, proposed_density
            samples.append(x.copy())
            elapsed.append(perf_counter() - start_time)
        return np.asarray(samples).reshape(-1, self.dimension), np.asarray(elapsed)

    # Preserve the existing 2D entry point for callers outside the launcher.
    apply_mh_2d = apply_mh


MetropolisHastings2D = MetropolisHastingsND


