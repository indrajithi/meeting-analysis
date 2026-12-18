"""Stage: word-level transcription with alignment, plus speaker diarization mapped to real names.

Outputs (per meeting):
  work/words/<meeting>.parquet        word, start, end, cluster, name
  work/diarization/<meeting>.parquet  start, end, cluster, name  (overlapping speech kept)
  work/diarization/<meeting>.map.json cluster -> name with the overlap evidence
"""
import json
import sys
import time

import pandas as pd

from common import ASR_MODEL, DIAR_MODEL, load_wav, meeting_turns, stage_dir

# Word-level re-transcription only sharpens clip edges; the text analysis uses the meeting
# transcript and diarization already gives speech boundaries. Off by default: it roughly
# halves the audio processing time. Set WORD_TIMING=1 to re-enable.
import os as _os
WORD_TIMING = _os.environ.get("WORD_TIMING") == "1"


def map_clusters_to_names(diar: pd.DataFrame, turns: pd.DataFrame) -> dict:
    """Give each anonymous diarization cluster the transcript speaker it overlaps most."""
    overlap = {}
    timed = turns.dropna(subset=["start_s"])
    if timed.empty:
        # Untimed transcript: rank clusters by talk time and speakers by word count and pair them.
        talk = (diar.end - diar.start).groupby(diar.speaker).sum().sort_values(ascending=False)
        words = turns.groupby("speaker").words.sum().sort_values(ascending=False)
        return {c: {"name": n, "share": None, "seconds": round(float(talk[c]), 1), "candidates": {},
                    "method": "rank_by_talk_time"} for c, n in zip(talk.index, words.index)}
    for d in diar.itertuples():
        hits = timed[(timed.end_s > d.start) & (timed.start_s < d.end)]
        for t in hits.itertuples():
            dur = min(d.end, t.end_s) - max(d.start, t.start_s)
            overlap.setdefault(d.speaker, {}).setdefault(t.speaker, 0.0)
            overlap[d.speaker][t.speaker] += dur
    mapping = {}
    for cluster, by_name in overlap.items():
        name, secs = max(by_name.items(), key=lambda kv: kv[1])
        total = sum(by_name.values())
        mapping[cluster] = {"name": name, "share": round(secs / total, 3), "seconds": round(total, 1),
                            "candidates": {k: round(v, 1) for k, v in sorted(by_name.items(), key=lambda kv: -kv[1])}}
    return mapping


def run(meeting_id: str, device: str = "mps"):
    from common import EXCLUDED
    if meeting_id in EXCLUDED:
        print(f"skipped (excluded): {meeting_id}")
        return
    import os
    from mlx_whisperx import DiarizationPipeline, assign_word_speakers, transcribe

    audio = load_wav(meeting_id)
    turns = meeting_turns(meeting_id)
    n_speakers = turns.speaker.nunique()
    timings = {}

    # Transcription + alignment is the slow part; cache it so diarization can be re-run alone.
    asr_cache = stage_dir("asr") / f"{meeting_id}.json"
    t0 = time.time()
    if asr_cache.exists():
        result = json.loads(asr_cache.read_text())
    elif WORD_TIMING or turns.start_s.isna().all():  # untimed transcript: words give the turns their times
        result = transcribe(audio, model=ASR_MODEL, language="en", device="cpu")
        asr_cache.write_text(json.dumps(result))
    else:
        result = {"segments": [], "word_segments": []}
    timings["asr_align_s"] = round(time.time() - t0, 1)
    if "--asr-only" in sys.argv:
        n = sum(len(s.get("words", [])) for s in result.get("segments", []))
        print(json.dumps({"meeting": meeting_id, "audio_min": round(len(audio) / 16000 / 60, 1),
                          "asr_align_s": timings["asr_align_s"], "segments": len(result.get("segments", [])),
                          "aligned_words": n}, indent=2))
        return

    t0 = time.time()
    try:
        pipe = DiarizationPipeline(DIAR_MODEL, token=os.environ["HF_TOKEN"], device=device)
        diar = pipe(audio, min_speakers=max(1, n_speakers - 1), max_speakers=n_speakers + 2)
    except Exception as e:  # pyannote on MPS can fail on some ops; CPU is the safe fallback
        print(f"diarization on {device} failed ({type(e).__name__}: {e}); retrying on cpu", flush=True)
        pipe = DiarizationPipeline(DIAR_MODEL, token=os.environ["HF_TOKEN"], device="cpu")
        diar = pipe(audio, min_speakers=max(1, n_speakers - 1), max_speakers=n_speakers + 2)
    timings["diarization_s"] = round(time.time() - t0, 1)

    diar = diar[["start", "end", "speaker"]].copy()
    mapping = map_clusters_to_names(diar, turns)
    diar["name"] = diar.speaker.map(lambda c: mapping.get(c, {}).get("name", "unknown"))
    diar = diar.rename(columns={"speaker": "cluster"})

    result = assign_word_speakers(diar.rename(columns={"cluster": "speaker"}), result)
    words = pd.DataFrame([
        {"word": w.get("word"), "start": w.get("start"), "end": w.get("end"),
         "score": w.get("score"), "cluster": w.get("speaker")}
        for w in result.get("word_segments", [])
    ])
    if len(words):
        words["name"] = words.cluster.map(lambda c: mapping.get(c, {}).get("name", "unknown"))

    diar.to_parquet(stage_dir("diarization") / f"{meeting_id}.parquet", index=False)
    words.to_parquet(stage_dir("words") / f"{meeting_id}.parquet", index=False)
    (stage_dir("diarization") / f"{meeting_id}.map.json").write_text(json.dumps(mapping, indent=2))

    audio_min = len(audio) / 16000 / 60
    print(json.dumps({"meeting": meeting_id, "audio_min": round(audio_min, 1), **timings,
                      "rtf": round((timings["asr_align_s"] + timings["diarization_s"]) / (audio_min * 60), 3),
                      "words": len(words), "diar_segments": len(diar), "clusters": len(mapping),
                      "mapping": {c: (m["name"], m["share"]) for c, m in mapping.items()}}, indent=2))


if __name__ == "__main__":
    run(sys.argv[1], *[a for a in sys.argv[2:3] if not a.startswith("--")])
