"""Run per-meeting stages over every meeting with audio, oldest first, skipping finished work.

Usage:
  batch.py audio   # transcription + alignment + diarization, then behaviour and voice features
  batch.py ser     # speech emotion; waits for each meeting's diarization to exist
  batch.py labels  # cloud language-model labels, several meetings in parallel
Progress lines go to work/logs/batch_<mode>.log
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from common import EXCLUDED, WORK, stage_dir

HERE = Path(__file__).parent
LOGS = stage_dir("logs")


def meetings_with_audio():
    m = pd.read_parquet(WORK / "meetings.parquet")
    m = m[m.has_audio & (m.turns > 0) & ~m.meeting_id.isin(EXCLUDED)].sort_values(["date", "meeting_id"])
    return list(m.meeting_id)


def log(mode, **kw):
    line = json.dumps({"t": time.strftime("%H:%M:%S"), **kw})
    with open(LOGS / f"batch_{mode}.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def run_stage(mode, script, meeting, *args):
    t0 = time.time()
    out = LOGS / f"{Path(script).stem}.{meeting}.log"
    with open(out, "w") as f:
        rc = subprocess.run(["uv", "run", "python", str(HERE / script), meeting, *args],
                            stdout=f, stderr=subprocess.STDOUT, cwd=HERE).returncode
    log(mode, stage=Path(script).stem, meeting=meeting, ok=rc == 0, secs=round(time.time() - t0))
    return rc == 0


def done(stage, meeting):
    return (stage_dir(stage) / f"{meeting}.parquet").exists()


def audio():
    for m in meetings_with_audio():
        if not done("diarization", m) and not run_stage("audio", "diarize.py", m):
            continue
        if not (stage_dir("behaviour") / f"{m}.json").exists():
            run_stage("audio", "behaviour.py", m)
        if not done("prosody", m) or "--redo-prosody" in sys.argv:
            run_stage("audio", "prosody.py", m)
    log("audio", status="finished")


def ser():
    pending = meetings_with_audio()
    while pending:
        progressed = False
        for m in list(pending):
            if done("ser", m):
                pending.remove(m)
                continue
            if done("diarization", m):
                run_stage("ser", "ser.py", m)
                pending.remove(m)
                progressed = True
                break  # re-check order: keep roughly chronological
        if not progressed and pending:
            audio_log = LOGS / "batch_audio.log"
            audio_finished = audio_log.exists() and '"status": "finished"' in audio_log.read_text()
            if audio_finished:  # remaining meetings have no diarization (it failed); nothing to wait for
                log("ser", skipped=pending)
                break
            time.sleep(60)
    log("ser", status="finished")


def labels():
    todo = [m for m in meetings_with_audio() + [None] if m and not done("labels_cloud", m)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda m: run_stage("labels", "llm_label.py", m, "cloud"), todo))
    log("labels", status="finished")


if __name__ == "__main__":
    {"audio": audio, "ser": ser, "labels": labels}[sys.argv[1]]()
