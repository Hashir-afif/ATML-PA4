#!/usr/bin/env bash
# Overnight runner for the PA4 pipeline (Git Bash, repo root). Steps live in configs/pipeline.yaml.
#
#   ./run_overnight.sh                      # queue EVERYTHING (group "all"): runs every step that can run
#   STOP_AT=07:30 ./run_overnight.sh        # same, but pause by itself at 07:30
#   ./run_overnight.sh night1               # or just one group: setup | night1 | night2 | all
#
# Pause in the morning (from a second terminal):
#   python -m scripts.pipeline pause         # stop after the step that is running now finishes
#   python -m scripts.pipeline pause --now   # stop immediately; the interrupted step restarts next time
#   (Ctrl+C in this terminal also pauses immediately.)
# Continue later: run ./run_overnight.sh again. DONE steps are skipped, the interrupted step starts again and resumes
# from its own recovery checkpoint / finished sub-units, and everything not yet run follows.
#
# Within one run, scripts/pipeline.py retries a failed step once, kills a step that hangs past 4x its estimate,
# passes over steps that are not implemented yet or whose dependencies are unfinished, and keeps the laptop awake.
# This wrapper restarts the runner if it crashes and makes up to MAX_PASSES passes while failed steps remain.
# Progress: results/_overnight/STATUS.txt (per-step table), results/_overnight/events.log, done markers in
# results/_overnight/done/<step>.json.
set -u
cd "$(dirname "$0")"
PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY=".venv/bin/python"
GROUP="${1:-all}"
MAX_PASSES="${MAX_PASSES:-3}"
STOP_ARGS=()
if [ -n "${STOP_AT:-}" ]; then  # fix the absolute stop time once, so a later pass never rolls it to tomorrow
  STOP_ABS=$(date -d "today $STOP_AT" +%Y-%m-%dT%H:%M)
  [ "$(date -d "$STOP_ABS" +%s)" -le "$(date +%s)" ] && STOP_ABS=$(date -d "tomorrow $STOP_AT" +%Y-%m-%dT%H:%M)
  STOP_ARGS=(--stop-at "$STOP_ABS")
fi
trap 'echo "[$(date "+%F %T")] Ctrl+C: pausing (rerun ./run_overnight.sh to continue)"; exit 5' INT
for pass in $(seq 1 "$MAX_PASSES"); do
  echo "[$(date '+%F %T')] run_overnight.sh group=$GROUP pass $pass/$MAX_PASSES ${STOP_ABS:+stop_at=$STOP_ABS}"
  "$PY" -m scripts.pipeline run --group "$GROUP" "${STOP_ARGS[@]}"
  rc=$?
  case $rc in
    0) echo "[$(date '+%F %T')] ALL DONE for group $GROUP"; exit 0 ;;
    5) echo "[$(date '+%F %T')] PAUSED by user. Rerun ./run_overnight.sh $GROUP to continue."; exit 5 ;;
    4) echo "another runner is active; not starting a second one"; exit 4 ;;
    2) # something unfinished: another pass only helps if a step FAILED (transient CUDA/download errors)
       if ! grep -qE " FAILED " results/_overnight/STATUS.txt; then
         echo "[$(date '+%F %T')] everything runnable is DONE; the rest is BLOCKED/NOT_IMPLEMENTED. Stopping."
         exit 2
       fi
       sleep 120 ;;
    *) echo "[$(date '+%F %T')] runner crashed (exit $rc); restarting in 60 s"; sleep 60 ;;
  esac
done
echo "[$(date '+%F %T')] stopped after $MAX_PASSES passes; see results/_overnight/STATUS.txt"
exit 2
