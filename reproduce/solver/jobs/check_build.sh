#!/bin/bash
# Quick check of a build against the published data (a few minutes on 4 threads).
#
#   DELTAPT_DATA=<data folder> ./check_build.sh <SCRATCH>
#
# 1. scenario B fast arm: the first 100 histories of data/fast/B/b3/c000
# 2. scenario A fast arm: the first 100 histories of data/fast/A/b3/c000
# 3. the global catalogue g1692999 against data/catalogue/catalogue_A_g1692999.dat
# A GCC build should agree to about 1e-15 (bitwise for most values). A clang
# build disagrees at order one in 1 and 2 because it draws other catalogues.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/../bin"
DATA=${DELTAPT_DATA:?set DELTAPT_DATA to the data folder}
S=${1:?usage: check_build.sh <SCRATCH>}
mkdir -p "$S"; S="$(cd "$S" && pwd)"
unset SLURM_CPUS_PER_TASK || true

compare () {   # compare <new.bin or .dat> <reference>, prints the largest differences
  python3 - "$1" "$2" <<'PY'
import sys, numpy as np
a_p, b_p = sys.argv[1:3]
if a_p.endswith(".bin"):
    a = np.fromfile(a_p); b = np.fromfile(b_p)[:a.size]
else:
    a = np.loadtxt(a_p).ravel(); b = np.loadtxt(b_p).ravel()
if a.shape != b.shape:
    print("  FAIL: %d values against %d" % (a.size, b.size)); sys.exit(1)
d = np.abs(a - b)
print("  %d values, %d bitwise equal, max |diff| = %.2e, max |diff|/max|ref| = %.2e"
      % (a.size, int((a == b).sum()), d.max(), d.max() / np.abs(b).max()))
PY
}

for T in B A; do
  [ $T = B ] && X="$BIN/binPTL_conv" || X="$BIN/binPTL_conv_A"
  D="$S/fast_$T"; mkdir -p "$D"; cd "$D"
  echo "fast arm, scenario $T, beta/H = 3, histories 0..99"
  env PTL_NK=1 PTL_QQ=1.3161 PTL_II0=0 PTL_JK0=7 PTL_NB=100 PTL_NW=4 PTL_ESTOP=1 PTL_PROFILE=0 \
      "$X" 3 0 0 100 10 122880 > run.log 2>&1
  compare "$D/PTL_beta_3.000_gammaperbeta_0.000_js0_dC.bin" \
          "$DATA/fast/$T/b3/c000/PTL_beta_3.000_gammaperbeta_0.000_js0_dC.bin"
done

D="$S/catalogue"; mkdir -p "$D"; cd "$D"
echo "global catalogue g1692999"
CATSIZE_MAX=64000000 NTHREADS=1 "$BIN/binGlobal_A" catonly 5.0 0.0 0.10 30.0 1692999 1693000 20260724 1.43 100 A > catonly.log 2>&1
compare "$D/shard_1692/catalogue_A_g1692999.dat" "$DATA/catalogue/catalogue_A_g1692999.dat"
