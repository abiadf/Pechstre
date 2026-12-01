"""Run a 1D, 2D, or supported 3D Metropolis–Hastings experiment."""

# Experiment workflow; feature discovery is reserved for a future implementation.
SCENARIO = "sampling"
# Choose dimension; 3D currently requires the earthquakes dataset.
DIMENSIONS = 2
# Target dataset: currently the synthetic Gaussian-mixture benchmark.
DATASET = "gaussian_mixture"
# Number of independent random seeds for each method.
N_SEEDS = 5
# Number of iterations in each fixed-iteration run and diagnostic replay.
N_ITERATIONS = 10_000
# Seed index displayed in the walking-path plot.
PATH_SEED = 0
# Persistence backend: "gudhi" or "cripser".
PERSISTENCE_METHOD = "gudhi"
# Methods: mh, tda, tda_mixed, cluster, mixed, multistart, tempering, jams.
METHODS = ("mh", "tda", "cluster")
# Number of weighted K-means clusters (set separately for each dimension).
CLUSTERS_1D = 5
N_BASINS_2D = 50

import argparse

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("sampling", "feature_discovery"), default=SCENARIO,
                        help="Experiment workflow (default: sampling; feature_discovery is not implemented yet)")
    parser.add_argument("--dimensions", type=int, choices=(1, 2, 3), default=DIMENSIONS)
    parser.add_argument("--dataset", choices=("gaussian_mixture", "earthquakes"), default=DATASET,
                        help="Target: synthetic Gaussian mixture or real-data-derived earthquakes")
    parser.add_argument("--methods", nargs="+", choices=("mh", "tda", "tda_mixed", "cluster", "mixed", "multistart", "tempering", "jams"), default=METHODS)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--iterations", type=int, default=N_ITERATIONS,
                        help="Iterations per fixed-iteration run and diagnostic replay (default: 10000)")
    parser.add_argument("--path-seed", type=int, default=PATH_SEED)
    parser.add_argument("--persistence-method", choices=("gudhi", "cripser"), default=PERSISTENCE_METHOD)
    parser.add_argument("--clusters", type=int, default=None)
    parser.add_argument("--basins", type=int, default=None,
                        help="Number of preset 2D target components (1–100; default: 50)")
    parser.add_argument("--jump-probability", type=float, default=0.1,
                        help="Guided jump probability for TDA, TDA + mixed, clustering, multistart, and JAMS (default: 0.1)")
    parser.add_argument("--global-sigma", type=float, default=5.0)
    parser.add_argument("--global-probability", type=float, default=0.2)
    parser.add_argument("--starts", type=int, default=20)
    parser.add_argument("--min-separation", type=float, default=0.5)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[1., 2., 4., 8.])
    parser.add_argument("--swap-interval", type=int, default=10)
    parser.add_argument("--jams-warmup", type=int, default=2000,
                        help="JAMS adaptation iterations (included in plotted samples; default: 2000)")
    parser.add_argument("--time-budget", type=float, default=None,
                        help="Equal wall-clock budget in seconds, including setup (default: based on slowest fixed-iteration run)")
    args = parser.parse_args()
    if args.scenario == "feature_discovery":
        parser.exit(2, "Scenario 'feature_discovery' is not implemented yet. Use --scenario sampling.\n")
    if args.dataset == "earthquakes" and args.dimensions not in (2, 3):
        parser.error("--dataset earthquakes requires --dimensions 2 or 3")
    if args.dimensions == 3 and args.dataset != "earthquakes":
        parser.error("--dimensions 3 currently requires --dataset earthquakes")
    if args.dataset == "earthquakes" and args.basins is not None:
        parser.error("--basins applies only to the Gaussian-mixture terrain")
    if __package__:
        from .experiments import main_1d, main_2d, main_3d
    else:
        from experiments import main_1d, main_2d, main_3d
    options = dict(global_sigma=args.global_sigma, global_probability=args.global_probability,
                   n_starts=args.starts, min_separation=args.min_separation,
                   temperatures=args.temperatures, swap_interval=args.swap_interval,
                   jump_probability=args.jump_probability, jams_warmup=args.jams_warmup,
                   wall_time_budget=args.time_budget, n_iterations=args.iterations,
                   dataset=args.dataset)
    if args.dimensions == 1:
        if args.basins is not None:
            parser.error("--basins applies to the 2D terrain only")
        main_1d(args.seeds, args.path_seed, args.persistence_method, args.methods,
                args.clusters if args.clusters is not None else CLUSTERS_1D, **options)
    elif args.dimensions == 2:
        n_basins = (args.basins if args.basins is not None else N_BASINS_2D) if args.dataset == "gaussian_mixture" else None
        main_2d(args.seeds, args.path_seed, args.persistence_method, args.methods,
                args.clusters if args.clusters is not None else (n_basins if n_basins is not None else 10), n_basins=n_basins, **options)
    else:
        main_3d(args.seeds, args.path_seed, args.persistence_method, args.methods,
                args.clusters if args.clusters is not None else 10, **options)


if __name__ == "__main__":
    main()
