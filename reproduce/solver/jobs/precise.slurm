#!/bin/bash
# Precise ball-solver production (data/precise/A and data/precise/B).
#
# Each line of the task file is one chunk: "beta chunk js0 Nsim J_budget".
# Array task i runs lines 2i and 2i+1 side by side, 64 threads each, so one
# array task fills one 128-core node. Chunks are independent: history js is
# drawn from the seed 20260722 + 7919*js whatever the chunk layout.
#
# Submit from solver/jobs, for scenario B (76 chunks, 38 array tasks):
#   sbatch --array=0-37%4 --export=ALL,SCEN=B,TASKFILE=$PWD/tasks_precise_B.txt precise.slurm
# and for scenario A (77 chunks, 39 array tasks):
#   sbatch --array=0-38%4 --export=ALL,SCEN=A,TASKFILE=$PWD/tasks_precise_A.txt precise.slurm
#
# Edit the placeholders below (partition, constraint, OUT, BINDIR) for your
# cluster. Measured on 128-core AMD nodes: 2 to 4.5 h and 30 to 90 GB per
# chunk of 2048 histories at J_budget 15360 to 30720. The scenario A chunks at
# beta/H = 6 to 8 (J_budget 92160 and 138240) took up to 16 h and 220 GB each,
# hence the limits below.
#SBATCH --job-name=precise
#SBATCH --partition=<PARTITION>
#SBATCH --constraint="<128-CORE CPU-ONLY NODE FEATURE>"
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=30:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/precise_%A_%a.out
#SBATCH --error=logs/precise_%A_%a.err
set -u
SCEN=${SCEN:?set SCEN=A or SCEN=B}
TF=${TASKFILE:?set TASKFILE to tasks_precise_A.txt or tasks_precise_B.txt}
BINDIR=${BINDIR:-<PATH TO solver/bin>}
OUT=${OUT:-<OUTPUT ROOT>}/precise/$SCEN
case $SCEN in
  A) BIN=$BINDIR/binPTL_conv_A ;;
  B) BIN=$BINDIR/binPTL_conv ;;
  *) echo "SCEN must be A or B"; exit 1 ;;
esac
echo "node=$(hostname) start $(date) array=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} taskfile=$TF"
echo "binary $(md5sum $BIN)"

one () {   # one <beta> <chunk> <js0> <Nsim> <J_budget>
  local B=$1 C=$2 JS0=$3 N=$4 JB=$5
  local WD=$OUT/b${B}_${C}
  if [ -e "$WD" ]; then echo "REFUSE b${B}_${C}: $WD already exists"; return 1; fi
  mkdir -p "$WD"; cd "$WD" || return 1
  local t0=$SECONDS
  env PTL_TRUNC=0 PTL_NK=26 PTL_NKGEN=26 PTL_NB=$N PTL_NW=64 SLURM_CPUS_PER_TASK=64 \
      PTL_PROFILE=1 PTL_ESTOP=1 PTL_JALIGN=1 PTL_JCUT=1 PTL_JCAPFAC=1.5 PTL_JDIAG=1 \
      /usr/bin/time -f "MAXRSS_KB %M  WALL_S %e" -o rss.txt \
      $BIN $B 0.0 $JS0 $N 10.0 $JB > run.log 2>&1
  local rc=$?
  echo "b${B}_${C} js0=$JS0 Nsim=$N J_budget=$JB rc=$rc wall=$(( SECONDS - t0 ))s $(tr '\n' ' ' < rss.txt)"
}

mapfile -t LINES < <(grep -v '^#' "$TF" | grep -v '^[[:space:]]*$')
i0=$(( 2 * SLURM_ARRAY_TASK_ID )); i1=$(( i0 + 1 ))
one ${LINES[$i0]} &
if [ $i1 -lt ${#LINES[@]} ]; then one ${LINES[$i1]} & fi
wait
echo "ALL DONE $(date)"
