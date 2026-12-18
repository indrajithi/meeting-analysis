#!/bin/zsh
# Everything that runs after the overnight workers finish, in order.
# Each step logs to work/logs/post.log; a failing step is recorded and the chain continues.
cd "$(dirname "$0")"
LOG=../work/logs/post.log
step() {
  local name=$1; shift
  local t0=$SECONDS
  echo "$(date +%H:%M:%S) start $name" >> $LOG
  if "$@" >> "../work/logs/post.$name.out" 2>&1; then
    echo "$(date +%H:%M:%S) ok    $name ($((SECONDS - t0))s)" >> $LOG
  else
    echo "$(date +%H:%M:%S) FAIL  $name ($((SECONDS - t0))s)" >> $LOG
  fi
}

# 1. correct speaker names by voice, then recompute what depends on who is speaking
step speaker_id uv run python speaker_id.py
CHANGED=$(uv run python -c "
import pandas as pd
c = pd.read_parquet('../work/speaker_id/clusters.parquet')
print('\n'.join(sorted(c[c.changed].meeting_id.unique())))" 2>/dev/null)
for m in ${(f)CHANGED}; do
  rm -f "../work/behaviour/$m.json" "../work/prosody/$m.parquet" "../work/ser/$m.parquet"
  step "behaviour" uv run python behaviour.py "$m"
  step "prosody"   uv run python prosody.py "$m"
  step "ser"       uv run python ser.py "$m"
done

# 2. merge every layer
step fuse uv run python fuse.py
step network uv run python network.py
step context uv run python context.py

# cloud stages in order of value, each gated on the remaining budget (hard cap 9 of the 10 USD limit)
if uv run python budget.py 8.7 >> $LOG 2>&1; then step answers uv run python answers.py; fi
if uv run python budget.py 8.5 >> $LOG 2>&1; then step language uv run python language.py; else step language_local uv run python language.py --computed-only; fi
step landing uv run python landing.py

# Meetings used to check label reliability come from [validation] in config.toml (one folder name per line).
validation() { uv run python -c "from common import VALIDATION; print('\n'.join(VALIDATION.get('$1', [])))" 2>/dev/null; }
LOCAL_CHECK=$(validation local_check_meetings)
STRONG_CHECK=$(validation strong_check_meetings)

# 3. local model cross-check on the configured meetings (privacy fallback validation)
# runs on the local GPU in the background while the cloud stages below proceed
(for m in ${(f)LOCAL_CHECK}; do
  step labels_local uv run python llm_label.py "$m" local
done) &
LOCAL_PID=$!

# 2b. stronger audio model on the top moments
if uv run python budget.py 9.0 >> $LOG 2>&1; then
  step top_moments uv run python top_moments.py
else
  echo "$(date +%H:%M:%S) SKIP  top_moments (budget cap reached)" >> $LOG
fi
# relational dynamics (strong model, whole meetings): about 2.5 USD
if uv run python budget.py 6.0 >> $LOG 2>&1; then
  step relational uv run python relational.py
else
  echo "$(date +%H:%M:%S) SKIP  relational (budget)" >> $LOG
fi

# every layer on one weekly timeline (needs the relational, language and answer layers above)
step evolution uv run python evolution.py

# 4. label reliability: re-label two contrasting meetings with a stronger model and measure agreement
if uv run python budget.py 8.4 >> $LOG 2>&1; then
  for m in ${(f)STRONG_CHECK}; do
    step labels_strong uv run python llm_label.py "$m" cloud_strong
  done
  [[ -n "$STRONG_CHECK" ]] && step compare_strong uv run python compare_labels.py --labels_cloud_strong ${(f)STRONG_CHECK}
fi

uv run python budget.py 9.0 >> $LOG 2>&1

wait $LOCAL_PID
[[ -n "$LOCAL_CHECK" ]] && step compare_labels uv run python compare_labels.py ${(f)LOCAL_CHECK}
echo "$(date +%H:%M:%S) POST DONE" >> $LOG
cat $LOG
