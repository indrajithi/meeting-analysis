"""Stage: choose the most important moments and get a stronger audio model's reading of each.

Candidates come from two independent sources:
  - fused 60 s windows flagged by >= 2 signal channels and involving the focal speaker
  - analyst key moments rated significance >= 4
Nearby candidates in the same meeting are merged. Each chosen moment gets an audio
reading from a stronger model (AUDIO_MODEL) as a second opinion.
Output: work/fused/top_moments.parquet; audio readings in work/audio_check/
"""
import json
import os
import subprocess
import sys

import pandas as pd

from common import WORK, meeting_turns, stage_dir

N_MOMENTS = int(os.environ.get("N_MOMENTS", 30))
STRONG_AUDIO = os.environ.get("AUDIO_MODEL", "google/gemini-3.8-flash")
PAD_S = 20
# The strongest audio model listens once more to the very top moments, where the report leans hardest.
TOP_AUDIO = os.environ.get("TOP_AUDIO_MODEL", "google/gemini-3.1-pro-preview")
N_TOP = int(os.environ.get("N_TOP", 10))


def candidates():
    rows = []
    w = pd.read_parquet(WORK / "fused" / "moments.parquet")
    w = w[w.flagged & w.me_involved]
    for r in w.itertuples():
        rows.append({"meeting_id": r.meeting_id, "start_s": r.start_s, "end_s": r.end_s, "source": "signals",
                     "priority": float(r.score), "summary": f"{int(r.channels_high)} channels high"})
    for f in stage_dir("qual").glob("*.json"):
        q = json.loads(f.read_text())
        mid = f.name[:-5]
        turns = meeting_turns(mid).set_index("turn_idx")
        for km in q.get("key_moments", []):
            if (km.get("significance") or 0) < 4:
                continue
            a, b = km.get("turn_start"), km.get("turn_end", km.get("turn_start"))
            if a not in turns.index or b not in turns.index or pd.isna(turns.loc[a, "start_s"]):
                continue
            rows.append({"meeting_id": mid, "start_s": float(turns.loc[a, "start_s"]),
                         "end_s": float(turns.loc[b, "end_s"]), "source": "analyst",
                         "priority": 2.0 + km["significance"], "summary": km.get("summary", ""),
                         "kind": km.get("kind")})
    return pd.DataFrame(rows)


def merge(c):
    out = []
    for mid, g in c.sort_values(["meeting_id", "start_s"]).groupby("meeting_id"):
        cur = None
        for r in g.to_dict("records"):
            if cur and r["start_s"] <= cur["end_s"] + 30:
                cur["end_s"] = max(cur["end_s"], r["end_s"])
                cur["priority"] = max(cur["priority"], r["priority"]) + 0.5  # agreement bonus
                cur["sources"].add(r["source"])
                cur["summaries"].append(r["summary"])
            else:
                if cur:
                    out.append(cur)
                cur = {**r, "sources": {r["source"]}, "summaries": [r["summary"]]}
        if cur:
            out.append(cur)
    m = pd.DataFrame(out)
    m["both_sources"] = m.sources.apply(len) == 2
    m["sources"] = m.sources.apply(sorted)
    m["priority"] += m.both_sources * 2
    # keep clips listenable: cap at 3 minutes around the centre
    centre = (m.start_s + m.end_s) / 2
    long = (m.end_s - m.start_s) > 180
    m.loc[long, "start_s"], m.loc[long, "end_s"] = centre[long] - 90, centre[long] + 90
    return m.sort_values("priority", ascending=False)


def main():
    m = merge(candidates()).head(N_MOMENTS).reset_index(drop=True)
    m.to_parquet(WORK / "fused" / "top_moments.parquet", index=False)
    print(m[["meeting_id", "start_s", "end_s", "sources", "priority"]].to_string())
    for model, rows in [(STRONG_AUDIO, m), (TOP_AUDIO, m.head(N_TOP))]:
        env = {**os.environ, "AUDIO_MODEL": model}
        for r in rows.itertuples():
            a, b = max(0, r.start_s - PAD_S), r.end_s + PAD_S
            subprocess.run(["uv", "run", "python", "audio_check.py", r.meeting_id, str(int(a)), str(int(b))],
                           env=env, cwd=os.path.dirname(os.path.abspath(__file__)),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"{model}: checked {r.meeting_id} {int(a)}-{int(b)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
