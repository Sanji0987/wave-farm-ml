#!/usr/bin/env bash
# ec4 unattended run, in order:
#   a  dataset scan: all 578 collision-affected + 100 random unaffected layouts (seed 0), cache-faithful and bug-free,
#      kR 100 -> scan.csv
#   b  run 2A (run_full.sh -> run2/), then the kR 200 rescore of each run's best (+ reference) -> run2_kR200/
#   c  bug-free rescore of every run-2A layout and the reference, kR 100 and kR 200 -> rescore_2A/
#   d  run 2B: the six runs bug-free (SIM_EXACT=1, reference 4,069,694.7 W) -> run2_bugfree/, then the bug-free
#      kR 200 rescore of each run's best (+ reference) -> run2_bugfree_kR200/
#   e  analysis -> results_ec4/summary.md + CSVs
# All 24 cores, normal priority, OMP_NUM_THREADS=1. A failed step is logged and the next steps run (c needs at least
# one run-2A layout). No sudo, no prompts, no network.
# Hard stop: simulations stop at DEADLINE - 5 min (default deadline 22:00 today); then the analysis of whatever finished
# runs, with its own limit at DEADLINE. Every finished simulation is kept. logs/run_all.log ends with where it stopped.
#
# Launch:   setsid nohup systemd-inhibit --what=sleep:idle --why="ec4 runs" ./run_all.sh > logs/run_all.log 2>&1 < /dev/null &
# Resume:   same line with "./run_all.sh --resume" and ">> logs/run_all.log": finished steps are skipped; inside a step
#           finished simulations are reused (scan/rescores per layout; runs 2A/2B replay their simulation cache).
# Status:   ./run_all.sh --status
# Dry run:  ./run_all.sh --dry-run   (2 scan layouts, rounds 1 x 1; everything under dryrun/; delete dryrun/ afterwards)
# Settings: DEADLINE="22:00" (any `date -d` string), PROCS=24
set -u
cd "$(dirname "$(readlink -f "$0")")"
PY=$HOME/wave-venv/bin/python
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

DRY=0; RESUME=0; STATUS=0
for a in "$@"; do case "$a" in --dry-run) DRY=1;; --resume) RESUME=1;; --status) STATUS=1;; __step) ;; esac; done
if [ "$DRY" = 1 ]; then
  export ROOT=dryrun SCAN_ARGS="--n-affected 1 --n-random 1" ROUNDS=${ROUNDS:-1} PER=${PER:-1}
else
  export ROOT=. SCAN_ARGS="--n-random 100 --seed 0" ROUNDS=7 PER=6
fi
export PROCS=${PROCS:-24} LOG=$ROOT/logs
STATE=$LOG/run_all.state

# ------------------------------------------------------------------------------------------------ steps (run by timeout)
step_a_scan() {
  $PY -I ec4/jobs.py scan $ROOT $SCAN_ARGS || return 1
  $PY -I ec4/sim_jobs.py $ROOT/scan/jobs.csv $ROOT/scan --procs $PROCS; local rc=$?
  $PY -I ec4/jobs.py scan-table $ROOT
  return $rc
}
step_b_run2A() {
  OUT=$ROOT/run2 REF=smoke/reference_best.json LOGDIR=$LOG LOGTAG=run2 ./run_full.sh; local rc=$?
  [ $rc != 0 ] && echo "run 2A: not all six runs finished (rc $rc); rescoring the bests of the runs that exist"
  if $PY -I ec4/jobs.py best $ROOT/run2 $ROOT/run2_kR200 --exact 0 --kR 200; then
    $PY -I ec4/sim_jobs.py $ROOT/run2_kR200/jobs.csv $ROOT/run2_kR200 --procs $PROCS || rc=1
  else rc=1; fi
  return $rc
}
step_c_rescore2A() {
  $PY -I ec4/jobs.py rescore $ROOT/run2 $ROOT/rescore_2A || return 2
  $PY -I ec4/sim_jobs.py $ROOT/rescore_2A/jobs.csv $ROOT/rescore_2A --procs $PROCS
}
step_d_run2B() {
  SIM_EXACT=1 OUT=$ROOT/run2_bugfree REF=ec4/reference_bugfree.json LOGDIR=$LOG LOGTAG=run2_bugfree ./run_full.sh; local rc=$?
  [ $rc != 0 ] && echo "run 2B: not all six runs finished (rc $rc); rescoring the bests of the runs that exist"
  if $PY -I ec4/jobs.py best $ROOT/run2_bugfree $ROOT/run2_bugfree_kR200 --exact 1 --kR 200; then
    $PY -I ec4/sim_jobs.py $ROOT/run2_bugfree_kR200/jobs.csv $ROOT/run2_bugfree_kR200 --procs $PROCS || rc=1
  else rc=1; fi
  return $rc
}
step_e_analysis() { $PY -I ec4/analyse_ec4.py $ROOT; }

if [ "${1:-}" = __step ]; then "step_$2"; exit $?; fi

# ------------------------------------------------------------------------------------------------ status
if [ "$STATUS" = 1 ]; then
  echo "== $STATE"; cat "$STATE" 2>/dev/null || echo "(no state yet)"
  echo "== progress"; $PY -I ec4/analyse_ec4.py $ROOT --progress
  pgrep -af 'run_all.sh' | grep -v -- --status; echo "octave processes: $(pgrep -c -f 'octave' || true)"; exit 0
fi

# ------------------------------------------------------------------------------------------------ main
mkdir -p "$LOG"
exec 9> "$LOG/run_all.lock"
flock -n 9 || { echo "another run_all.sh is running ($LOG/run_all.lock)"; exit 1; }
log() { echo "$(date '+%F %T') $*"; }
if [ "$RESUME" = 0 ] && { [ -s "$STATE" ] || compgen -G "$ROOT/run2/*_s*.json" >/dev/null || compgen -G "$ROOT/run2_bugfree/*_s*.json" >/dev/null || [ -e "$ROOT/scan/results.csv" ]; }; then
  log "results from an earlier run exist ($STATE / run2 / run2_bugfree / scan); not starting fresh. Use --resume."; exit 1
fi

if [ "$DRY" = 1 ]; then DEADLINE=${DEADLINE:-$(date -d '+90 min' '+%F %T')}; else DEADLINE=${DEADLINE:-22:00}; fi
DL=$(date -d "$DEADLINE" +%s) || { log "bad DEADLINE '$DEADLINE'"; exit 1; }
SDL=$((DL - ${STOP_MARGIN:-300}))
if [ "$(date +%s)" -ge "$SDL" ]; then log "deadline $(date -d @$DL '+%F %T') is already past (or < 5 min away); nothing started"; exit 1; fi

log "run_all.sh start  mode=$([ $DRY = 1 ] && echo DRY-RUN || echo real) resume=$RESUME root=$ROOT procs=$PROCS"
log "hard stop: simulations at $(date -d @$SDL '+%F %T'), analysis by $(date -d @$DL '+%F %T')"
log "host: $(getconf _NPROCESSORS_ONLN) CPUs online, $(free -g | awk '/Mem/{print $2" GB RAM, "$7" GB available"}'), load $(cut -d' ' -f1-3 /proc/loadavg)"
if systemd-inhibit --list --no-pager --no-legend 2>/dev/null | grep -q 'ec4 runs'; then log "sleep/idle inhibitor 'ec4 runs': active"
else log "WARNING: no 'ec4 runs' sleep inhibitor found (launch through systemd-inhibit, see header)"; fi

( while sleep 300; do
    echo "$(date '+%F %T') $(free -m | awk '/Mem/{printf "mem used %d avail %d MB; ", $3, $7} /Swap/{printf "swap used %d MB; ", $3}')octave $(pgrep -c octave || true); load $(cut -d' ' -f1 /proc/loadavg)"
  done ) >> "$LOG/ec4_mem.log" 2>&1 9>&- &
MEMPID=$!
CUR=none
trap 'kill $MEMPID 2>/dev/null' EXIT
trap 'log "run_all.sh got a stop signal during step $CUR"; echo "$CUR killed $(date -Is) signal" >> "$STATE"; exit 143' TERM INT HUP

STOPPED=0; STOPPED_AT=""
status_of() { grep "^$1 " "$STATE" 2>/dev/null | tail -1 | awk '{print $2}'; }
mark() { echo "$1 $2 $(date -Is) ${3:-}" >> "$STATE"; log "STEP $1: $2 ${3:-}"; }
run_step() {   # name limit_epoch
  local name=$1 limit=$2 rc rem
  CUR=$name
  if [ "$RESUME" = 1 ] && [ "$(status_of $name)" = done ] && [ "$name" != e_analysis ]; then log "STEP $name: done earlier, skipped"; return 0; fi
  if [ "$STOPPED" = 1 ]; then mark $name not_started "(hard stop reached during step $STOPPED_AT)"; return 3; fi
  rem=$(( limit - $(date +%s) ))
  if [ $rem -le 0 ]; then STOPPED=1; STOPPED_AT=$name; mark $name not_started "(hard stop reached before it could start)"; return 3; fi
  mark $name started "(log $LOG/ec4_$name.log, time limit ${rem}s)"
  echo "===== $(date -Is) step $name start (limit ${rem}s)" >> "$LOG/ec4_$name.log"
  timeout -k 90 $rem "$0" __step $name $([ $DRY = 1 ] && echo --dry-run) >> "$LOG/ec4_$name.log" 2>&1 9>&-; rc=$?
  echo "===== $(date -Is) step $name end rc=$rc" >> "$LOG/ec4_$name.log"
  if [ $rc = 124 ] || [ $rc = 137 ]; then STOPPED=1; STOPPED_AT=$name; mark $name stopped "(hard stop at $(date +%T); partial results kept)"; return 3; fi
  if [ $rc = 0 ]; then mark $name done; else mark $name failed "(exit $rc; see $LOG/ec4_$name.log)"; fi
  return $rc
}

run_step a_scan $SDL
run_step b_run2A $SDL
if [ "$STOPPED" = 0 ] && ! compgen -G "$ROOT/run2/*_s*.json" >/dev/null; then      # *.json also matches *.partial.json
  mark c_rescore2A skipped "(no run-2A layouts: step b produced nothing)"
else
  run_step c_rescore2A $SDL
fi
run_step d_run2B $SDL
SAVED=$STOPPED; STOPPED=0
run_step e_analysis $DL
[ "$SAVED" = 1 ] && STOPPED=1

log "===== where every step stands"
timeout 120 $PY -I ec4/analyse_ec4.py $ROOT --progress 9>&- | sed 's/^/    /'
log "step states: $(for s in a_scan b_run2A c_rescore2A d_run2B e_analysis; do printf '%s=%s ' $s "$(status_of $s)"; done)"
if [ "$STOPPED" = 1 ]; then
  log "STOPPED by the hard stop during step $STOPPED_AT (deadline $(date -d @$DL '+%F %T')). Partial results kept; tables in $ROOT/results_ec4/."
  log "Resume: setsid nohup systemd-inhibit --what=sleep:idle --why=\"ec4 runs\" ./run_all.sh --resume >> logs/run_all.log 2>&1 < /dev/null &"
else
  log "FINISHED. Tables: $ROOT/results_ec4/summary.md"
fi
