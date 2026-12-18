"""Stage: evidence pack for one moment: audio clip, transcript excerpt and source link.

Usage: clips.py <utterance_id> [pad_seconds]
Output: work/evidence/<utterance_id>.mp3 and <utterance_id>.json
"""
import json
import subprocess
import sys

import pandas as pd

from common import MEETINGS, WORK, stage_dir

CONTEXT_TURNS = 5


def run(utterance_id: str, pad: float = 3.0):
    u = pd.read_parquet(WORK / "utterances.parquet")
    hit = u[u.utterance_id == utterance_id].iloc[0]
    m = u[u.meeting_id == hit.meeting_id].sort_values("turn_idx")
    i = int(hit.turn_idx)
    ctx = m[(m.turn_idx >= i - CONTEXT_TURNS) & (m.turn_idx <= i + CONTEXT_TURNS)]

    words_file = WORK / "words" / f"{hit.meeting_id}.parquet"
    start, end = float(hit.start_s), float(hit.end_s)
    diar_file = WORK / "diarization" / f"{hit.meeting_id}.parquet"
    w = pd.read_parquet(words_file) if words_file.exists() else pd.DataFrame()
    if len(w):  # tighten to the speaker's aligned words inside the turn when available
        own = w[(w.name == hit.speaker) & (w.start >= start - 1) & (w.end <= end + 1)].dropna(subset=["start"])
        if len(own):
            start, end = float(own.start.min()), float(own.end.max())
    elif diar_file.exists():  # otherwise tighten to the speaker's diarized speech inside the turn
        d = pd.read_parquet(diar_file)
        own = d[(d.name == hit.speaker) & (d.end > start) & (d.start < end)]
        if len(own):
            start, end = max(start, float(own.start.min())), min(end, float(own.end.max()))
    a, b = max(0.0, start - pad), end + pad

    out = stage_dir("evidence")
    clip = out / f"{utterance_id}.mp3"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{a:.2f}", "-to", f"{b:.2f}",
                    "-i", str(MEETINGS / hit.meeting_id / "audio.mp3"), "-c:a", "libmp3lame", "-q:a", "4",
                    str(clip)], check=True)
    record = {
        "utterance_id": utterance_id, "meeting": hit.meeting_id, "date": hit.date, "speaker": hit.speaker,
        "clip": str(clip), "clip_start_s": round(a, 2), "clip_end_s": round(b, 2),
        "fathom_url": hit.fathom_url, "quote": hit.text,
        "excerpt": [{"id": t.utterance_id, "speaker": t.speaker, "start_s": t.start_s, "text": t.text,
                     "is_key": t.utterance_id == utterance_id} for t in ctx.itertuples()],
    }
    (out / f"{utterance_id}.json").write_text(json.dumps(record, indent=2, default=str))
    print(json.dumps({k: record[k] for k in ("utterance_id", "speaker", "clip", "clip_start_s", "clip_end_s",
                                             "fathom_url")}, indent=2))


if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 3.0)
