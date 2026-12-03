#!/usr/bin/env bash
# Final runs, in order: core methods (2 parallel workers), then the Bayesian joint model.
set -euo pipefail
cd "$(dirname "$0")/.."
OMP_NUM_THREADS=1 python3 scripts/run_simulation.py --mode final --part core --jobs 2
XLA_FLAGS=--xla_force_host_platform_device_count=2 python3 scripts/run_simulation.py --mode final --part bayes
