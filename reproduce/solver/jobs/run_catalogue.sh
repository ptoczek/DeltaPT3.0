#!/bin/bash
# Global catalogue g1692999 at beta/H = 5 and its profile tables (data/catalogue).
#
#   ./run_catalogue.sh <OUT> [catalogue|profiles|dense|siggam|all]
#
# catalogue  one bubble catalogue, index 1692999, and the background table
#            (catalogue_A_g1692999.dat, bkg_A_g1692999.dat)
# profiles   delta^(C) and the other ball averages of that catalogue at 32 radii,
#            closures A and B, every 35th time step
#            (profile_{A,B}_g1692999.dat, bkg_{A,B}_g1692999.dat, compaction_{A,B}_g1692999.dat)
# dense      the ball of fig:bkg_and_pert, L = 1.032194, at every time step, with the
#            momentum-flux source as a twelfth column (dense/profile_{A,B}_g1692999.dat)
# siggam     the collision-averaged wall energy of five walls at one radius
#            (sigmagamma_dump_A_g1692999.dat.gz)
#
# The last three replay the stored catalogue, so they take it from OUT/catalogue
# when it exists and from $DELTAPT_DATA/catalogue otherwise. Binaries come from
# ../bin (run ../build.sh first). OUT must not contain spaces: the generator
# reads the catalogue path from a list file split on white space.
# NTHREADS sets the threads (default 4). A profile run costs about 2.6 core-hours
# per closure (32 radii), the dense run a few core-minutes (one radius, binGlobal_*_src),
# the catalogue a few seconds.
# The published profiles ran on a cluster node, A and B side by side with 64
# threads each. Inside such an allocation, call this script with NTHREADS=64.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/../bin"
OUT=${1:?usage: run_catalogue.sh <OUT> [catalogue|profiles|dense|siggam|all]}
WHAT=${2:-all}
case "$OUT" in *" "*) echo "OUT must not contain spaces"; exit 1 ;; esac
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
export NTHREADS=${NTHREADS:-4}
unset SLURM_CPUS_PER_TASK || true     # it would override NTHREADS
ID=g1692999
# common arguments: beta gamma/beta kfrac_min tmax c0 c1 seed0 tnuc_cut J
GEN="5.0 0.0 0.10 30.0"

stored_catalogue () {
  if [ -s "$OUT/catalogue/catalogue_A_$ID.dat" ]; then echo "$OUT/catalogue/catalogue_A_$ID.dat"
  else echo "${DELTAPT_DATA:?set DELTAPT_DATA or run the catalogue step first}/catalogue/catalogue_A_$ID.dat"; fi
}
list_file () {   # a space-free symlink to the catalogue and a one-line list file
  local dir=$1
  mkdir -p "$dir"
  ln -sf "$(stored_catalogue)" "$dir/cat_$ID.dat"
  echo "$ID $dir/cat_$ID.dat" > "$dir/list.txt"
}

do_catalogue () {
  local D="$OUT/catalogue/run"
  mkdir -p "$D"; cd "$D"
  # tnuc_cut = 1.43 does not bind: the sampler stops at rho_V <= 1e-10 rho_V0 (t = 1.4275)
  CATSIZE_MAX=64000000 "$BIN/binGlobal_A" catonly $GEN 1692999 1693000 20260724 1.43 100 A > catonly.log 2>&1
  cp "shard_1692/catalogue_A_$ID.dat" "$OUT/catalogue/catalogue_A_$ID.dat"
  cp bkg_A.dat "$OUT/catalogue/bkg_A_$ID.dat"
}

do_profiles () {
  for T in A B; do
    local D="$OUT/catalogue/prof_$T"
    list_file "$D"; cd "$D"
    CATSIZE_MAX=64000000 JDMAX=20000 KSCAN_MIN=0.15 KSCAN_MAX=2.0 KSCAN_N=32 \
      "$BIN/binGlobal_$T" profbatch $GEN 0 0 20260724 1.43 100 $T \
      list="$D/list.txt" outdir="$D/" > prof_$T.log 2>&1
    for f in profile bkg compaction; do cp "${f}_${T}_$ID.dat" "$OUT/catalogue/"; done
  done
}

do_dense () {
  # one radius, L = 1.032194 (k = 0.52531 k_max), the 16th of the 32 radii above
  for T in A B; do
    local D="$OUT/catalogue/dense_$T"
    list_file "$D"; cd "$D"
    CATSIZE_MAX=20000000 KSCAN_MIN=0.52531095061815114 KSCAN_MAX=0.52531095061815114 KSCAN_N=1 \
      "$BIN/binGlobal_${T}_src" profbatch $GEN 0 1692999 20260724 0 100 $T \
      list="$D/list.txt" outdir="$D/" nrows=0 > dense_$T.log 2>&1
    mkdir -p "$OUT/catalogue/dense"; cp "profile_${T}_$ID.dat" "$OUT/catalogue/dense/"
  done
}

do_siggam () {
  local D="$OUT/catalogue/siggam"
  list_file "$D"; cd "$D"
  # one radius, L = 1.032194 (k = 0.52531 k_max), the 16th of the 32 radii above
  KSCAN_MIN=0.52531095061815114 KSCAN_MAX=0.52531095061815114 KSCAN_N=1 \
    SIGGAM_DUMP="$D/siggam_dump.dat" \
    "$BIN/binGlobal_A_siggam" profbatch $GEN 0 0 20260724 1.43 100 A \
    list="$D/list.txt" outdir="$D/" > siggam.log 2>&1
  gzip -c siggam_dump.dat > "$OUT/catalogue/sigmagamma_dump_A_$ID.dat.gz"
}

case $WHAT in
  catalogue) do_catalogue ;;
  profiles)  do_profiles ;;
  dense)     do_dense ;;
  siggam)    do_siggam ;;
  all)       do_catalogue; do_profiles; do_dense; do_siggam ;;
  *) echo "unknown step $WHAT"; exit 1 ;;
esac
echo "done: $WHAT -> $OUT/catalogue"
