#!/usr/bin/env bash
# Task 2, closed loop run 2: loop seeds 1-3, random seeds 1-2, rules seed 1, all at once, WORKERS=6 each (36 Octave
# processes on 24 cores), unpinned, normal priority, OMP_NUM_THREADS=1. Vectorised simulator sim_vec (cache-faithful by default).
# The reference (dataset best, kR 100) is pre-seeded, so no run re-simulates it.
# Launch:  setsid nohup ./run_full.sh > logs/run_full.log 2>&1 < /dev/null &
# Settings (environment; defaults = run 2A): OUT=run2  ROUNDS=7  PER=6  REF=smoke/reference_best.json  LOGDIR=logs  LOGTAG=run2
#   run 2B: SIM_EXACT=1 OUT=run2_bugfree REF=<bug-free reference json> LOGTAG=run2_bugfree ./run_full.sh
# Runs whose final <OUT>/<mode>_s<seed>.json exists are skipped; an unfinished run restarts and reuses its finished
# simulations from <OUT>/<mode>_s<seed>_simcache.jsonl. Exit 0 only if all six runs finished.
cd "$(dirname "$0")"
L=loop_work/wave-farm-ml/loop/closed_loop.py; PY=$HOME/wave-venv/bin/python
OUT=${OUT:-run2}; ROUNDS=${ROUNDS:-7}; PER=${PER:-6}; REF=${REF:-smoke/reference_best.json}
LOGDIR=${LOGDIR:-logs}; LOGTAG=${LOGTAG:-run2}
export WORKERS=${WORKERS:-6} OMP_NUM_THREADS=1
mkdir -p $OUT $LOGDIR
[ -f $OUT/reference_best.json ] || cp $REF $OUT/reference_best.json
echo "start $(date -Is)  OUT=$OUT ROUNDS=$ROUNDS PER=$PER SIM_EXACT=${SIM_EXACT:-0} WORKERS=$WORKERS"
for spec in "loop 1" "loop 2" "loop 3" "random 1" "random 2" "rules 1"; do
  set -- $spec
  if [ -f $OUT/$1_s$2.json ]; then echo "skip $1 s$2 (finished earlier)"; continue; fi
  ( $PY -I $L data/WEC_Perth_49.csv sim_vec climate/climate_Perth.mat $OUT $1 $2 $ROUNDS $PER >> $LOGDIR/${LOGTAG}_$1_s$2.log 2>&1
    echo "EXIT $? $(date -Is)" >> $LOGDIR/${LOGTAG}_$1_s$2.log ) &
done
wait
rc=0
for spec in "loop 1" "loop 2" "loop 3" "random 1" "random 2" "rules 1"; do
  set -- $spec
  if [ -f $OUT/$1_s$2.json ]; then echo "finished: $1 s$2"; else echo "NOT finished: $1 s$2 (see $LOGDIR/${LOGTAG}_$1_s$2.log)"; rc=1; fi
done
echo "done $(date -Is) rc=$rc"
exit $rc
