#!/bin/bash
# Fast single-scale production (data/fast/A and data/fast/B).
#
# 10^6 histories per rate at beta/H = 3..8, in 6 x 64 = 384 chunks of 15625
# histories. Chunk c of a rate holds the histories js = c*15625 ... c*15625+15624,
# so the A and B samples are the same nucleation histories. Array task i runs
# global chunks 2i and 2i+1 side by side, 64 threads each (one 128-core node).
#
# Submit from solver/jobs:
#   sbatch --array=0-191%4 --export=ALL,SCEN=A fast.slurm
#   sbatch --array=0-191%4 --export=ALL,SCEN=B fast.slurm
#
# Edit the placeholders below for your cluster. Measured on 128-core AMD nodes:
# 7 to 17 min and 14 to 36 GB per chunk.
#SBATCH --job-name=fast
#SBATCH --partition=<PARTITION>
#SBATCH --constraint="<128-CORE CPU-ONLY NODE FEATURE>"
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/fast_%A_%a.out
#SBATCH --error=logs/fast_%A_%a.err
set -u
SCEN=${SCEN:?set SCEN=A or SCEN=B}
BINDIR=${BINDIR:-<PATH TO solver/bin>}
OUT=${OUT:-<OUTPUT ROOT>}/fast/$SCEN
case $SCEN in
  A) BIN=$BINDIR/binPTL_conv_A ;;
  B) BIN=$BINDIR/binPTL_conv ;;
  *) echo "SCEN must be A or B"; exit 1 ;;
esac
N=15625
echo "node=$(hostname) start $(date) array=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "binary $(md5sum $BIN)"

one () {   # one <global chunk index 0..383>
  local B=$(( 3 + $1 / 64 )) c=$(( $1 % 64 ))
  local JS0=$(( c * N ))
  local WD=$OUT/b${B}/c$(printf "%03d" $c)
  if [ -e "$WD" ]; then echo "REFUSE $WD already exists"; return 1; fi
  mkdir -p "$WD"; cd "$WD" || return 1
  local t0=$SECONDS
  env PTL_NK=1 PTL_QQ=1.3161 PTL_II0=0 PTL_JK0=7 PTL_NB=1024 PTL_NW=64 SLURM_CPUS_PER_TASK=64 \
      PTL_ESTOP=1 PTL_PROFILE=0 \
      /usr/bin/time -f "MAXRSS_KB %M  WALL_S %e" -o rss.txt \
      $BIN $B 0 $JS0 $N 10 122880 > run.log 2>&1
  local rc=$?
  echo "b${B} c${c} js0=$JS0 N=$N rc=$rc wall=$(( SECONDS - t0 ))s $(tr '\n' ' ' < rss.txt)"
}

one $(( 2 * SLURM_ARRAY_TASK_ID )) &
one $(( 2 * SLURM_ARRAY_TASK_ID + 1 )) &
wait
echo "ALL DONE $(date)"
