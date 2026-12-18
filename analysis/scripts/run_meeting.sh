#!/usr/bin/env bash
# Run every per-meeting stage for one meeting, in dependency order, timing each stage.
# Usage: scripts/run_meeting.sh "<meeting folder name>" [local|cloud]
set -euo pipefail
cd "$(dirname "$0")"
M="$1"
BACKEND="${2:-cloud}"
LOG="../work/logs"
mkdir -p "$LOG"

stage() {
  local name="$1"; shift
  local t0=$SECONDS
  echo "== $name"
  if uv run python "$@" >"$LOG/$name.$M.log" 2>&1; then
    echo "   ok ($((SECONDS - t0))s)"
  else
    echo "   FAILED ($((SECONDS - t0))s): see $LOG/$name.$M.log"; return 1
  fi
}

stage diarize   diarize.py "$M"        # transcription + alignment + speaker separation
stage behaviour behaviour.py "$M"      # needs diarization
stage prosody   prosody.py "$M"        # uses diarized spans when present
stage ser       ser.py "$M"
stage labels    llm_label.py "$M" "$BACKEND"
