#!/usr/bin/env bash
# Chain for exp1_paperconfig.py. Usage: run_exp1_paperconfig.sh
set -euo pipefail
PY=/home/user/projects/environment/.venv/bin/python
SRC=/home/user/projects/efficienteval/experiments
S=$SRC/exp1_paperconfig.py
R=$SRC/runs/exp1_paperconfig
L=$R/logs
export OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 EXP1P_RUN_DIR=$R
cd $SRC
echo "launch $(date -u +%FT%TZ) script_sha256=$(sha256sum $S | cut -d' ' -f1)" >> $R/FREEZE_STAMP.txt
$PY $S gate > $L/gate.log 2>&1
screen_seed () {
  $PY $S screen $1 0 2 > $L/screen_seed$1_0.log 2>&1 &
  $PY $S screen $1 1 2 > $L/screen_seed$1_1.log 2>&1 &
  wait
}
screen_seed 17
$PY $S fixed > $L/fixed.log 2>&1
$PY $S finals > $L/finals.log 2>&1
$PY $S apply > $L/apply_primary.log 2>&1
screen_seed 29
screen_seed 43
$PY $S apply > $L/apply.log 2>&1
echo COMPLETE > $L/DONE
