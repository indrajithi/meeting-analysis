#!/bin/zsh
# Keeps the long-running workers alive without spending model tokens.
# Every INTERVAL seconds: restart any worker whose process died before logging "finished".
# Exits (which is the only time it wakes the supervising session) when:
#   - every worker has finished, or
#   - a worker has been restarted MAX_RESTARTS times (needs a human or model look).
set -uo pipefail
cd "$(dirname "$0")"
LOGS=../work/logs
INTERVAL=${INTERVAL:-600}
MAX_RESTARTS=3
typeset -A restarts; restarts=(audio 0 ser 0 labels 0 scan 0)

finished() {
  case "$1" in
    scan) grep -q '"status": "finished"' "$LOGS/audio_scan.out" 2>/dev/null ;;
    *)    grep -q '"status": "finished"' "$LOGS/batch_$1.log" 2>/dev/null ;;
  esac
}
alive() {
  case "$1" in
    scan) pgrep -f "audio_scan.py" >/dev/null ;;
    *)    pgrep -f "batch.py $1" >/dev/null ;;
  esac
}
start() {
  case "$1" in
    scan) nohup uv run python audio_scan.py >> "$LOGS/audio_scan.out" 2>&1 & ;;
    *)    nohup uv run python batch.py "$1" >> "$LOGS/nohup_$1.out" 2>&1 & ;;
  esac
}
note() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOGS/watchdog.log"; }

note "watchdog started (interval ${INTERVAL}s)"
while true; do
  all_done=1
  for w in audio ser labels scan; do
    if finished "$w"; then continue; fi
    all_done=0
    if ! alive "$w"; then
      restarts[$w]=$((restarts[$w] + 1))
      if (( restarts[$w] > MAX_RESTARTS )); then
        note "GIVING UP: $w died $MAX_RESTARTS times"; exit 2
      fi
      note "restarting $w (attempt ${restarts[$w]})"
      start "$w"
    fi
  done
  if (( all_done )); then
    note "ALL WORKERS FINISHED"
    grep -h '"ok": false' "$LOGS"/batch_*.log | head -20
    grep -h '"errors": [1-9]' "$LOGS/audio_scan.out" | head -10
    tail -1 "$LOGS/audio_scan.out"
    exit 0
  fi
  # one-line heartbeat into the log only (not to the session)
  note "progress: diarized=$(ls ../work/diarization/*.parquet 2>/dev/null | wc -l | tr -d ' ') ser=$(ls ../work/ser/*.parquet 2>/dev/null | wc -l | tr -d ' ') labels=$(ls ../work/labels_cloud/*.parquet 2>/dev/null | wc -l | tr -d ' ') scan=$(ls ../work/audio_scan/*.jsonl 2>/dev/null | wc -l | tr -d ' ') of 37" >/dev/null
  sleep "$INTERVAL"
done
