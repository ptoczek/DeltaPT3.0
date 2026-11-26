#!/bin/bash
# Validation ensemble at beta/H = 8 (data/validation/runA and runB).
#
#   ./run_validation.sh <OUT>
#
# Ten nucleation histories (js = 0..9, seeds 20260722 + 7919*js) evolved to
# t = 100 at k = 0.9 k_max (k index 12) with both closures. Binaries come from
# ../bin (run ../build.sh first). NTHREADS sets the worker threads (default 10).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/../bin"
OUT=${1:?usage: run_validation.sh <OUT>}
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
export SLURM_CPUS_PER_TASK=${NTHREADS:-10}   # the driver reads its thread count from here
for T in A B; do
  D="$OUT/validation/run$T"
  mkdir -p "$D"; cd "$D"
  # arguments: beta gamma/beta Nsim k_index tmax
  "$BIN/binVal$T" 8.0 0.0 10 12 100.0 > run.log 2>&1
done
echo "done -> $OUT/validation (the figures read bkg_*, klist_* and results_combined_rand_*_{0..9}.dat)"
