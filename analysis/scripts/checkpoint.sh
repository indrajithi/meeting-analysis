#!/bin/zsh
# Commit pipeline outputs every INTERVAL seconds so no finished work can be lost.
# Stops on its own after post-processing reports POST DONE (one final commit).
cd "$(dirname "$0")/.."
INTERVAL=${INTERVAL:-900}
commit() {
  git add -A >/dev/null 2>&1
  git diff --cached --quiet && return
  local p="diarized=$(ls work/diarization/*.parquet 2>/dev/null | wc -l | tr -d ' ') ser=$(ls work/ser/*.parquet 2>/dev/null | wc -l | tr -d ' ') labels=$(ls work/labels_cloud/*.parquet 2>/dev/null | wc -l | tr -d ' ')"
  git commit -q -m "Checkpoint $(date '+%Y-%m-%d %H:%M'): $1 ($p)"
}
while ! grep -q "POST DONE" work/logs/post.log 2>/dev/null; do
  commit "pipeline progress"
  sleep $INTERVAL
done
commit "post-processing finished"
