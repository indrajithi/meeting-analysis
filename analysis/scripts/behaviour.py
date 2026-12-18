"""Stage: measurable conversational behaviour, no model judgement involved.

From diarization (who is audibly speaking when) and transcript turns:
talk share, turn counts and lengths, questions, hedges vs directives,
interruptions given/received per pair, reply latency, who follows whom.
Output: work/behaviour/<meeting>.json and <meeting>.pairs.parquet
"""
import json
import re
import sys

import pandas as pd

from common import ME, meeting_turns, stage_dir

OVERLAP_MIN_S = 0.3        # shorter overlaps are usually back-channels ("yeah", "hmm")
YIELD_WINDOW_S = 1.5       # the interrupted speaker stops within this long after the overlap starts
HEDGES = re.compile(r"\b(maybe|perhaps|i think|i guess|kind of|sort of|probably|i feel|might|not sure|i mean)\b", re.I)
DIRECTIVES = re.compile(r"\b(we need to|you need to|let's|we should|you should|make sure|do this|have to|must)\b", re.I)
QUESTION = re.compile(r"\?")  # the transcript punctuates questions; question words alone over-count


def merge_segments(diar: pd.DataFrame, gap=0.25) -> pd.DataFrame:
    """Join a person's diarized pieces separated by tiny gaps into speaking bursts."""
    out = []
    for name, g in diar.sort_values("start").groupby("name"):
        cur = None
        for s, e in zip(g.start, g.end):
            if cur and s - cur[1] <= gap:
                cur[1] = max(cur[1], e)
            else:
                if cur:
                    out.append((name, *cur))
                cur = [s, e]
        if cur:
            out.append((name, *cur))
    return pd.DataFrame(out, columns=["name", "start", "end"]).sort_values("start").reset_index(drop=True)


def interruptions(bursts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    b = bursts.to_dict("records")
    for i, x in enumerate(b):          # x = the person already speaking
        for y in b[i + 1:]:            # y = someone who starts later
            if y["start"] >= x["end"]:
                break
            if y["name"] == x["name"]:
                continue
            overlap = min(x["end"], y["end"]) - y["start"]
            if overlap >= OVERLAP_MIN_S and x["end"] - y["start"] <= YIELD_WINDOW_S + overlap and x["end"] < y["end"]:
                rows.append({"interrupter": y["name"], "interrupted": x["name"], "at_s": round(y["start"], 2),
                             "overlap_s": round(overlap, 2)})
    return pd.DataFrame(rows, columns=["interrupter", "interrupted", "at_s", "overlap_s"])


def run(meeting_id: str):
    from common import EXCLUDED
    if meeting_id in EXCLUDED:
        print(f"skipped (excluded): {meeting_id}")
        return
    turns = meeting_turns(meeting_id)
    diar = pd.read_parquet(stage_dir("diarization") / f"{meeting_id}.parquet")
    bursts = merge_segments(diar)
    total_talk = (bursts.end - bursts.start).sum()

    per = {}
    for name, g in turns.groupby("speaker"):
        b = bursts[bursts.name == name]
        text = " ".join(g.text)
        per[name] = {
            "turns": len(g), "words": int(g.words.sum()),
            "talk_s": round(float((b.end - b.start).sum()), 1),
            "talk_share": round(float((b.end - b.start).sum() / total_talk), 3) if total_talk else None,
            "mean_turn_words": round(float(g.words.mean()), 1),
            "question_turn_rate": round(float(g.text.str.contains(QUESTION, regex=True).mean()), 3),
            "hedges_per_100w": round(100 * len(HEDGES.findall(text)) / max(1, g.words.sum()), 2),
            "directives_per_100w": round(100 * len(DIRECTIVES.findall(text)) / max(1, g.words.sum()), 2),
        }

    intr = interruptions(bursts)
    pairs = intr.groupby(["interrupter", "interrupted"]).size().rename("count").reset_index()

    # Reply latency and who takes the floor after each speaker
    follow, latency = {}, {}
    for a, b in zip(bursts.itertuples(), bursts.iloc[1:].itertuples()):
        if a.name != b.name:
            follow.setdefault(a.name, {}).setdefault(b.name, 0)
            follow[a.name][b.name] += 1
            gap = b.start - a.end
            if gap >= 0:
                latency.setdefault(b.name, []).append(gap)

    for name in per:
        given = intr[intr.interrupter == name]
        got = intr[intr.interrupted == name]
        per[name]["interruptions_given"] = len(given)
        per[name]["interrupted_by_others"] = len(got)
        lat = latency.get(name)
        per[name]["median_reply_gap_s"] = round(float(pd.Series(lat).median()), 2) if lat else None

    result = {"meeting": meeting_id, "talk_minutes": round(total_talk / 60, 1), "speakers": per,
              "who_follows_whom": follow, "interruptions_total": len(intr)}
    (stage_dir("behaviour") / f"{meeting_id}.json").write_text(json.dumps(result, indent=2))
    intr.to_parquet(stage_dir("behaviour") / f"{meeting_id}.interruptions.parquet", index=False)
    pairs.to_parquet(stage_dir("behaviour") / f"{meeting_id}.pairs.parquet", index=False)

    print(pd.DataFrame(per).T.to_string())
    print("\ninterruption pairs:\n" + (pairs.to_string(index=False) if len(pairs) else "none"))
    print(f"\nafter {ME} speaks, next speaker counts: {follow.get(ME, {})}")


if __name__ == "__main__":
    run(sys.argv[1])
