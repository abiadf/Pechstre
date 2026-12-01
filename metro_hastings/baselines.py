"""Clustering-based proposal preparation for MH baselines."""
import numpy as np


def weighted_kmeans(points, weights, n_clusters, max_iterations=100):
    """Cluster grid points weighted by target density; return deterministic centers."""
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points[:, None]
    weights = np.asarray(weights, dtype=float).ravel()
    if len(points) != len(weights) or not 1 <= n_clusters <= len(points):
        raise ValueError("Invalid points, weights, or number of clusters")
    if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Weights must be finite, nonnegative, and have positive sum")
    centers = [points[np.argmax(weights)]]
    for _ in range(1, n_clusters):
        distances = np.min(((points[:, None, :] - centers) ** 2).sum(axis=2), axis=1)
        centers.append(points[np.argmax(weights * distances)])
    centers = np.array(centers)
    for _ in range(max_iterations):
        assignment = np.argmin(((points[:, None, :] - centers) ** 2).sum(axis=2), axis=1)
        updated = centers.copy()
        for i in range(n_clusters):
            mask = assignment == i
            if weights[mask].sum() > 0:
                updated[i] = np.average(points[mask], axis=0, weights=weights[mask])
        if np.allclose(updated, centers, rtol=0, atol=1e-8):
            break
        centers = updated
    return centers


def multistart_minima(energy, bounds, n_starts=20, min_separation=0.5):
    """Find distinct energy minima using uniformly initialized L-BFGS-B runs."""
    from scipy.optimize import minimize

    bounds = np.asarray(bounds, dtype=float)
    if n_starts < 1 or min_separation <= 0 or bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("Invalid multistart settings")
    found = []
    evaluations = 0
    for _ in range(n_starts):
        initial = np.random.uniform(bounds[:, 0], bounds[:, 1])
        result = minimize(lambda x: float(energy(x)), initial, method="L-BFGS-B", bounds=bounds)
        evaluations += result.nfev
        if result.success and np.isfinite(result.fun):
            if all(np.linalg.norm(result.x - x) >= min_separation for x in found):
                found.append(result.x.copy())
    return np.asarray(found, dtype=float).reshape(-1, len(bounds)), evaluations


def mixed_proposal_mh(log_density, initial, n_iterations, local_sigma, global_sigma,
                      global_probability, start_time, time_budget=None, diagnostics=None):
    """Symmetric mixture of local and global Gaussian random walks."""
    from time import perf_counter
    if local_sigma <= 0 or global_sigma <= 0 or not 0 <= global_probability <= 1:
        raise ValueError("Proposal scales must be positive and probability between 0 and 1")
    x = np.asarray(initial, dtype=float).copy()
    logp = float(log_density(x))
    if not np.isfinite(logp):
        raise ValueError("Initial log density must be finite")
    samples = []
    elapsed = []
    for i in range(n_iterations):
        if time_budget is not None and perf_counter() - start_time >= time_budget:
            break
        sigma = global_sigma if np.random.rand() < global_probability else local_sigma
        proposal = x + np.random.normal(0, sigma, size=x.shape)
        proposed = float(log_density(proposal))
        accepted = np.isfinite(proposed) and np.log(np.random.rand()) < min(0.0, proposed - logp)
        if diagnostics is not None:
            diagnostics.record(x, proposal, accepted)
        if accepted:
            x, logp = proposal, proposed
        samples.append(x.copy())
        elapsed.append(perf_counter() - start_time)
    return np.asarray(samples), np.asarray(elapsed)


def parallel_tempering(log_density, initial, n_iterations, sigma, temperatures, swap_interval, start_time, time_budget=None, diagnostics=None):
    """Run tempered chains and return only the T=1 chain, one sample per sweep."""
    from time import perf_counter
    temperatures = np.asarray(temperatures, dtype=float)
    if (sigma <= 0 or swap_interval < 1 or temperatures.ndim != 1 or len(temperatures) < 2
            or temperatures[0] != 1 or np.any(np.diff(temperatures) <= 0)):
        raise ValueError("Temperatures must start at 1 and increase; sigma and swap interval must be positive")
    initial = np.asarray(initial, dtype=float)
    states = np.repeat(initial[None, ...], len(temperatures), axis=0)
    logps = np.array([float(log_density(x)) for x in states])
    if not np.all(np.isfinite(logps)):
        raise ValueError("Initial log density must be finite")
    samples = []
    elapsed = []
    for i in range(n_iterations):
        if time_budget is not None and perf_counter() - start_time >= time_budget:
            break
        for j, temp in enumerate(temperatures):
            proposal = states[j] + np.random.normal(0, sigma, size=initial.shape)
            proposed = float(log_density(proposal))
            accepted = np.isfinite(proposed) and np.log(np.random.rand()) < min(0.0, (proposed - logps[j]) / temp)
            if diagnostics is not None and j == 0:
                diagnostics.record(states[j], proposal, accepted)
            if accepted:
                states[j], logps[j] = proposal, proposed
        if (i + 1) % swap_interval == 0:
            for j in range(len(temperatures) - 1):
                ratio = (1 / temperatures[j] - 1 / temperatures[j + 1]) * (logps[j + 1] - logps[j])
                accepted = np.log(np.random.rand()) < min(0.0, ratio)
                if diagnostics is not None and j == 0:
                    diagnostics.record(states[0], states[1], accepted)
                if accepted:
                    states[[j, j + 1]] = states[[j + 1, j]]
                    logps[[j, j + 1]] = logps[[j + 1, j]]
        samples.append(states[0].copy())
        elapsed.append(perf_counter() - start_time)
    return np.asarray(samples), np.asarray(elapsed)
