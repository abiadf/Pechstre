"""JAMS with independent Gaussian jumps (Pompe et al., 2020, Algorithm 1).

Mode finding uses L-BFGS-B and finite-difference Hessians. The implementation
adapts during a finite warm-up, then freezes all auxiliary-target parameters.
"""
from time import perf_counter
import numpy as np
from scipy.special import logsumexp

if __package__:
    from .baselines import multistart_minima
else:
    from baselines import multistart_minima


def initialize_jams(energy, bounds, n_starts=20, min_separation=0.5):
    """Find modes and initialize their covariances using local energy Hessians."""
    modes, evaluations = multistart_minima(energy, bounds, n_starts, min_separation)
    if not len(modes):
        raise ValueError("JAMS multistart found no modes; increase --starts or inspect the target")
    d = modes.shape[1]
    covariances = []
    step = 1e-3
    for mode in modes:
        hessian = np.empty((d, d))
        base = float(energy(mode))
        evaluations += 1
        for i in range(d):
            ei = np.eye(d)[i] * step
            hessian[i, i] = (energy(mode + ei) - 2 * base + energy(mode - ei)) / step**2
            evaluations += 2
            for j in range(i):
                ej = np.eye(d)[j] * step
                hessian[i, j] = hessian[j, i] = (energy(mode + ei + ej) - energy(mode + ei - ej)
                    - energy(mode - ei + ej) + energy(mode - ei - ej)) / (4 * step**2)
                evaluations += 4
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        eigenvalues = np.clip(eigenvalues, 1e-2, 1e2)
        covariances.append((eigenvectors * (1 / eigenvalues)) @ eigenvectors.T)
    return modes, np.asarray(covariances), evaluations


def sample_jams(log_density, initial, modes, covariances, n_iterations, start_time,
                jump_probability=0.1, warmup=2000, update_interval=25, time_budget=None, diagnostics=None):
    """Run Gaussian JAMS; warm-up samples are retained and marked by warmup.

    Each MH move targets pi(x) w_i Q_i(x) / sum_j w_j Q_j(x). Weights,
    transition probabilities and per-mode empirical covariance adapt during
    warm-up only. Gaussian independence jumps use the full reverse/forward ratio.
    """
    modes = np.asarray(modes, dtype=float)
    covariances = np.asarray(covariances, dtype=float).copy()
    if modes.ndim != 2 or not len(modes):
        raise ValueError("JAMS requires at least one mode")
    n_modes, d = modes.shape
    if covariances.shape != (n_modes, d, d) or not 0 <= jump_probability <= 1:
        raise ValueError("Invalid JAMS covariances or jump probability")
    if warmup < 0 or update_interval < 1 or n_iterations < 1:
        raise ValueError("Invalid JAMS iteration settings")
    x = np.atleast_1d(np.asarray(initial, dtype=float)).copy()
    if x.shape != (d,):
        raise ValueError("Initial position and mode dimensions differ")
    logp = float(log_density(x))
    if not np.isfinite(logp):
        raise ValueError("Initial density must be positive and finite")
    weights = np.full(n_modes, 1.0 / n_modes)
    counts = np.zeros(n_modes, dtype=int)
    means = np.zeros((n_modes, d))
    scatter = np.zeros((n_modes, d, d))
    successes = np.ones((n_modes, n_modes))
    attempts = np.full((n_modes, n_modes), 2.0)
    transitions = np.ones((n_modes, n_modes))
    np.fill_diagonal(transitions, 0)
    if n_modes > 1:
        transitions /= transitions.sum(axis=1, keepdims=True)
    inverse = np.linalg.inv(covariances)
    logdet = np.linalg.slogdet(covariances)[1]
    chol = np.linalg.cholesky(covariances)

    def gaussian_logs(point):
        delta = point - modes
        return -0.5 * (d * np.log(2 * np.pi) + logdet + np.einsum('ni,nij,nj->n', delta, inverse, delta))

    def augmented(log_target, logs, index):
        weighted = np.log(weights) + logs
        return log_target + weighted[index] - logsumexp(weighted)

    mode = int(np.argmax(np.log(weights) + gaussian_logs(x)))
    samples = []
    elapsed = []
    for iteration in range(n_iterations):
        if time_budget is not None and perf_counter() - start_time >= time_budget:
            break
        logs_x = gaussian_logs(x)
        is_jump = n_modes > 1 and np.random.rand() < jump_probability
        if is_jump:
            target_mode = np.random.choice(n_modes, p=transitions[mode])
            y = modes[target_mode] + chol[target_mode] @ np.random.normal(size=d)
        else:
            target_mode = mode
            y = x + (2.38 / np.sqrt(d)) * (chol[mode] @ np.random.normal(size=d))
        proposed_logp = float(log_density(y))
        accepted = False
        if np.isfinite(proposed_logp):
            logs_y = gaussian_logs(y)
            ratio = augmented(proposed_logp, logs_y, target_mode) - augmented(logp, logs_x, mode)
            if is_jump:
                ratio += (np.log(transitions[target_mode, mode]) - np.log(transitions[mode, target_mode])
                          + logs_x[mode] - logs_y[target_mode])
            accepted = np.log(np.random.rand()) < min(0.0, ratio)
        if is_jump and iteration < warmup:
            attempts[mode, target_mode] += 1
            successes[mode, target_mode] += int(accepted)
        if diagnostics is not None:
            diagnostics.record(x, y, accepted, (modes[mode], modes[target_mode]) if is_jump else None)
        if accepted:
            x, logp, mode = y, proposed_logp, target_mode
        if iteration < warmup:
            counts[mode] += 1
            delta = x - means[mode]
            means[mode] += delta / counts[mode]
            scatter[mode] += np.outer(delta, x - means[mode])
            if (iteration + 1) % update_interval == 0:
                for k in range(n_modes):
                    if counts[k] >= max(30, d + 2):
                        candidate = scatter[k] / (counts[k] - 1) + 1e-3 * np.eye(d)
                        vals, vecs = np.linalg.eigh(candidate)
                        covariances[k] = (vecs * np.clip(vals, 1e-3, 100.0)) @ vecs.T
                weights = (counts + 1) / (counts.sum() + n_modes)
                if n_modes > 1:
                    transitions = (successes / attempts) * weights[None, :]
                    np.fill_diagonal(transitions, 0)
                    transitions /= transitions.sum(axis=1, keepdims=True)
                inverse = np.linalg.inv(covariances)
                logdet = np.linalg.slogdet(covariances)[1]
                chol = np.linalg.cholesky(covariances)
        samples.append(x.copy())
        elapsed.append(perf_counter() - start_time)
    return np.asarray(samples).reshape(-1, d), np.asarray(elapsed)
