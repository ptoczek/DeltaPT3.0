#!/bin/bash
# Scenario A fast arm at beta/H = 9 to 12 (data/fast_highrate/A/b<beta>).
#
#   ./run_fast_highrate.sh <OUT> [rates]      rates default to "9 10 11 12"
#
# 10^4 histories per rate, js = 0..9999, in five chunks of 2000, with the settings of
# data/fast (one ball, k = 0.8 k_max, J = 122880). Chunks that already hold a
# done.txt are skipped, so the script can be restarted. NTHREADS sets the
# threads (default 4). Binary from ../bin (run ../build.sh first).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/../bin/binPTL_conv_A"
OUT=${1:?usage: run_fast_highrate.sh <OUT> [rates]}
RATES=${2:-9 10 11 12}
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
NCH=2000; NTOT=10000
for BETA in $RATES; do
for ((js=0; js<NTOT; js+=NCH)); do
  D="$OUT/fast_highrate/A/b$BETA/c$(printf %05d $js)"
  mkdir -p "$D"
  [ -f "$D/done.txt" ] && continue
  cd "$D"
  env PTL_NK=1 PTL_JK0=7 PTL_II0=0 PTL_QQ=1.3161 PTL_NB=1024 PTL_ESTOP=1 PTL_PROFILE=0 \
      SLURM_CPUS_PER_TASK=${NTHREADS:-4} \
      "$BIN" $BETA 0 $js $NCH 10 122880 > log.txt 2>&1
  date > done.txt
  echo "beta=$BETA js0=$js done"
done
done
