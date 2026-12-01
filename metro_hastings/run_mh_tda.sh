#!/usr/bin/env bash
# Run from any directory: ./metro_hastings/run_mh_tda.sh
# Edit these defaults, or override them with command-line options (see --help).
set -euo pipefail

SCENARIO=sampling             # feature_discovery is reserved for future work
DIMENSIONS=2                  # 1, 2, or 3 (3D requires --dataset earthquakes)
DATASET=gaussian_mixture      # currently the synthetic benchmark
SEEDS=5                       # independent runs per method
ITERATIONS=10000              # fixed-iteration runs and diagnostic replays
PATH_SEED=0                   # seed shown in the walking-path plot
PERSISTENCE_METHOD=gudhi      # gudhi or cripser
METHODS=(mh tda cluster)      # also available: tda_mixed, mixed, multistart, tempering, jams
# 2D uses 50 preset components by default; choose a count with --basins N.
# Cluster count defaults to 5 in 1D or the 2D component count; use --clusters N to override.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    printf 'Python environment not found: %s\nCreate the project .venv and install its dependencies first.\n' "$PYTHON" >&2
    exit 1
fi

# Arguments after these defaults override them, e.g. --methods tda cluster.
exec "$PYTHON" "$SCRIPT_DIR/mh_tda.py" \
    --scenario "$SCENARIO" \
    --dimensions "$DIMENSIONS" \
    --dataset "$DATASET" \
    --seeds "$SEEDS" \
    --iterations "$ITERATIONS" \
    --path-seed "$PATH_SEED" \
    --persistence-method "$PERSISTENCE_METHOD" \
    --methods "${METHODS[@]}" \
    "$@"
