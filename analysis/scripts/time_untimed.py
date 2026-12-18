"""Give timestamps to transcripts that have none, by aligning their text to the re-transcribed words.

The transcript and the speech-recognition output are two noisy renderings of the same speech, so
their word sequences are aligned (difflib matching blocks) and each transcript turn takes the time
span of its matched words. Updates work/utterances.parquet in place for those meetings only.
"""
import difflib
import json
import re
import sys

import pandas as pd

from common import WORK, stage_dir

norm = lambda w: re.sub(r"[^a-z0-9']", "", w.lower())  # noqa: E731


def main():
    u = pd.read_parquet(WORK / "utterances.parquet")
    untimed = [m for m, g in u.groupby("meeting_id") if g.start_s.isna().all()]
    for mid in untimed:
        asr = stage_dir("asr") / f"{mid}.json"
        if not asr.exists():
            print(f"skip {mid}: no word timings")
            continue
        words = [w for seg in json.loads(asr.read_text()).get("segments", []) for w in seg.get("words", [])
                 if "start" in w and norm(w.get("word", ""))]
        a = [norm(w["word"]) for w in words]
        g = u[u.meeting_id == mid].sort_values("turn_idx")
        tokens, owner = [], []
        for t in g.itertuples():
            for w in str(t.text).split():
                if norm(w):
                    tokens.append(norm(w))
                    owner.append(t.Index)
        sm = difflib.SequenceMatcher(a=tokens, b=a, autojunk=False)
        spans = {}
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                idx = owner[blk.a + k]
                w = words[blk.b + k]
                s, e = spans.get(idx, (w["start"], w["end"]))
                spans[idx] = (min(s, w["start"]), max(e, w["end"]))
        for idx, (s, e) in spans.items():
            u.loc[idx, ["start_s", "end_s"]] = [round(s, 2), round(e, 2)]
        # turns with no matched words: interpolate between neighbours
        g = u[u.meeting_id == mid].sort_values("turn_idx")
        u.loc[g.index, "start_s"] = g.start_s.interpolate(limit_direction="both")
        u.loc[g.index, "end_s"] = g.end_s.fillna(g.start_s.shift(-1)).fillna(g.start_s + 5)
        cid = g.call_id.iloc[0]
        u.loc[g.index, "fathom_url"] = [f"https://fathom.video/calls/{cid}?timestamp={int(x)}" for x in u.loc[g.index, "start_s"]]
        print(f"{mid}: {len(spans)}/{len(g)} turns timed from matched words, {sm.ratio():.0%} word overlap")
    u.to_parquet(WORK / "utterances.parquet", index=False)


if __name__ == "__main__":
    sys.exit(main())
