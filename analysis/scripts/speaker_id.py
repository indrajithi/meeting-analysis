"""Stage: correct speaker names by voice, across meetings.

Transcript speaker labels are sometimes wrong (two people in one room merged under one name,
lines credited to the wrong person). Diarization clusters are mapped to names by time overlap
with those labels, so they inherit the errors. This stage:
  1. embeds each diarization cluster (up to 90 s of its longest segments) with the
     diarization pipeline's own speaker-embedding model,
  2. builds a voiceprint per person from clusters whose transcript mapping was clean
     (share >= 0.8, >= 60 s of speech), averaged across meetings,
  3. re-assigns every cluster to the closest voiceprint when the match is confident,
  4. re-labels each transcript turn with the voice-identified speaker who dominates its span.
Outputs:
  work/diarization/<meeting>.parquet  adds name_transcript (old) and overwrites name (voice-corrected)
  work/speaker_id/voiceprints.npz, clusters.parquet, turn_relabel.parquet
"""
import json
import sys

import numpy as np
import pandas as pd

from common import DIAR_MODEL, SR, WORK, load_wav, meeting_turns, stage_dir

CLEAN_SHARE = 0.8
CLEAN_SECONDS = 60
MATCH_MIN = 0.55        # cosine similarity needed to trust a voice match
MARGIN_MIN = 0.08       # best match must beat the runner-up by this much
EMBED_SECONDS = 90


def load_embedder():
    import os
    import torch
    from pyannote.audio import Pipeline
    pipe = Pipeline.from_pretrained(DIAR_MODEL, token=os.environ["HF_TOKEN"])
    emb = pipe._embedding
    try:
        emb.to(torch.device("mps"))
    except Exception:
        pass
    return emb


def cluster_embedding(embedder, audio, segs):
    import torch
    segs = segs.assign(d=segs.end - segs.start).sort_values("d", ascending=False)
    chunks, total = [], 0.0
    for s, e in zip(segs.start, segs.end):
        if e - s < 1.0:
            continue
        chunks.append(audio[int(s * SR):int(e * SR)])
        total += e - s
        if total >= EMBED_SECONDS:
            break
    if not chunks:
        return None, 0.0
    vecs = []
    for c in chunks:  # embed segments separately (each is one speaker), then average
        w = torch.from_numpy(c[None, None, :].astype(np.float32))
        v = embedder(w)
        v = np.asarray(v).reshape(-1)
        if np.all(np.isfinite(v)):
            vecs.append(v / np.linalg.norm(v))
    if not vecs:
        return None, 0.0
    m = np.mean(vecs, axis=0)
    return m / np.linalg.norm(m), total


def embed_all():
    embedder = load_embedder()
    rows = []
    meetings = sorted(p.name[:-len(".parquet")] for p in stage_dir("diarization").glob("*.parquet"))
    for mid in meetings:
        diar = pd.read_parquet(stage_dir("diarization") / f"{mid}.parquet")
        mapping = json.loads((stage_dir("diarization") / f"{mid}.map.json").read_text())
        audio = load_wav(mid)
        for cluster, g in diar.groupby("cluster"):
            v, secs = cluster_embedding(embedder, audio, g)
            if v is None:
                continue
            mp = mapping.get(cluster, {})
            rows.append({"meeting_id": mid, "cluster": cluster, "name_transcript": mp.get("name"),
                         "share": mp.get("share"), "speech_s": float((g.end - g.start).sum()),
                         "embedded_s": secs, "vec": v})
        print(f"embedded {mid}: {diar.cluster.nunique()} clusters", flush=True)
    return pd.DataFrame(rows)


def main():
    out = stage_dir("speaker_id")
    c = embed_all()
    clean = c[(c.share.fillna(0) >= CLEAN_SHARE) & (c.speech_s >= CLEAN_SECONDS)]
    prints = {}
    for name, g in clean.groupby("name_transcript"):
        m = np.mean(np.stack(g.vec), axis=0)
        prints[name] = m / np.linalg.norm(m)
    names = sorted(prints)
    P = np.stack([prints[n] for n in names])
    np.savez(out / "voiceprints.npz", names=np.array(names), vecs=P)

    sims = np.stack(c.vec) @ P.T
    order = np.argsort(-sims, axis=1)
    c["voice_best"] = [names[i] for i in order[:, 0]]
    c["voice_sim"] = sims[np.arange(len(c)), order[:, 0]]
    c["voice_margin"] = c.voice_sim - (sims[np.arange(len(c)), order[:, 1]] if len(names) > 1 else 0)
    # Only trust the voice when it is confident AND the person actually appears in that meeting's transcript.
    present = {mid: set(meeting_turns(mid).speaker) for mid in c.meeting_id.unique()}
    c["name_voice"] = [
        vb if (s >= MATCH_MIN and mg >= MARGIN_MIN and vb in present[mid]) else nt
        for vb, s, mg, nt, mid in zip(c.voice_best, c.voice_sim, c.voice_margin, c.name_transcript, c.meeting_id)
    ]
    c["changed"] = c.name_voice != c.name_transcript
    c.drop(columns="vec").to_parquet(out / "clusters.parquet", index=False)

    relabels = []
    for mid, g in c.groupby("meeting_id"):
        f = stage_dir("diarization") / f"{mid}.parquet"
        diar = pd.read_parquet(f)
        if "name_transcript" not in diar:
            diar["name_transcript"] = diar["name"]
        cmap = dict(zip(g.cluster, g.name_voice))
        diar["name"] = diar.cluster.map(cmap).fillna(diar.name_transcript)
        diar.to_parquet(f, index=False)
        # turn-level: who does the voice say dominates each transcript turn?
        for t in meeting_turns(mid).dropna(subset=["start_s"]).itertuples():
            ov = diar[(diar.end > t.start_s) & (diar.start < t.end_s)]
            if ov.empty:
                continue
            dur = (np.minimum(ov.end, t.end_s) - np.maximum(ov.start, t.start_s)).groupby(ov.name).sum()
            top, share = dur.idxmax(), float(dur.max() / dur.sum())
            relabels.append({"utterance_id": t.utterance_id, "meeting_id": mid, "speaker_transcript": t.speaker,
                             "speaker_voice": top, "voice_share": round(share, 3),
                             "relabelled": top != t.speaker and share >= 0.6})
    r = pd.DataFrame(relabels)
    r.to_parquet(out / "turn_relabel.parquet", index=False)

    print(f"\nvoiceprints: {names}")
    print(f"clusters: {len(c)}  renamed by voice: {int(c.changed.sum())}")
    print(c[c.changed][["meeting_id", "cluster", "name_transcript", "name_voice", "voice_sim", "voice_margin", "speech_s"]]
          .round(3).to_string(index=False))
    if len(r):
        print(f"\nturns relabelled by voice: {int(r.relabelled.sum())} of {len(r)}")
        print(r[r.relabelled].groupby(["speaker_transcript", "speaker_voice"]).size().sort_values(ascending=False).head(15).to_string())


if __name__ == "__main__":
    sys.exit(main())
