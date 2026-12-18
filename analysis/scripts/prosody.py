"""Stage: voice features per turn (pitch, loudness, voice quality, pace) with openSMILE eGeMAPS.

Raw values are kept here; per-speaker z-scoring happens at fusion time, once every
meeting is processed, so each person is compared with their own baseline.
Output: work/prosody/<meeting>.parquet
"""
import json
import sys
import time

import pandas as pd

from common import SR, load_wav, speaker_audio, stage_dir, turn_spans

MIN_VOICED_S = 1.5
KEEP = {
    "F0semitoneFrom27.5Hz_sma3nz_amean": "pitch_mean",
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": "pitch_var",
    "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2": "pitch_range",
    "loudness_sma3_amean": "loudness_mean",
    "loudness_sma3_stddevNorm": "loudness_var",
    "jitterLocal_sma3nz_amean": "jitter",
    "shimmerLocaldB_sma3nz_amean": "shimmer",
    "HNRdBACF_sma3nz_amean": "hnr",
    "VoicedSegmentsPerSec": "voiced_segments_per_s",
    "MeanUnvoicedSegmentLength": "mean_pause_s",
}


def run(meeting_id: str):
    from common import EXCLUDED
    if meeting_id in EXCLUDED:
        print(f"skipped (excluded): {meeting_id}")
        return
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    audio = load_wav(meeting_id)
    turns = turn_spans(meeting_id)
    turns = turns[turns.voiced_s >= MIN_VOICED_S]

    t0 = time.time()
    rows = []
    for t in turns.itertuples():
        clip = speaker_audio(audio, t.spans)
        f = smile.process_signal(clip, SR).iloc[0]
        row = {"utterance_id": t.utterance_id, "speaker": t.speaker, "voiced_s": t.voiced_s,
               "words_per_min": t.words / (t.voiced_s / 60) if t.voiced_s else None}
        row.update({short: float(f[long]) for long, short in KEEP.items()})
        row.update({f"egemaps_{k}": float(v) for k, v in f.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(stage_dir("prosody") / f"{meeting_id}.parquet", index=False)
    print(json.dumps({"meeting": meeting_id, "turns": len(df), "seconds": round(time.time() - t0, 1)}, indent=2))
    print(df.groupby("speaker")[["pitch_mean", "pitch_var", "loudness_mean", "words_per_min", "mean_pause_s"]]
          .median().round(2).to_string())


if __name__ == "__main__":
    run(sys.argv[1])
