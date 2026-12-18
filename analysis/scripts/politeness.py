"""Stage: politeness strategies per turn and linguistic coordination (deference) per pair.

Runs over the whole corpus at once: it is text-only and cheap, and coordination needs many
replies per pair to be stable. Each turn is treated as a reply to the previous turn by a
different speaker in the same meeting.
Output: work/politeness/politeness.parquet, work/politeness/coordination.parquet
"""
import sys
import time

import pandas as pd

from common import ME, WORK, stage_dir

MIN_TURNS = 40   # people with fewer turns give unstable coordination estimates


def build_corpus(u: pd.DataFrame):
    from convokit import Corpus, Speaker, Utterance
    speakers = {s: Speaker(id=s) for s in u.speaker.unique()}
    utts = []
    for mid, g in u.sort_values(["meeting_id", "turn_idx"]).groupby("meeting_id"):
        prev_id, prev_spk, root = None, None, None
        for t in g.itertuples():
            root = root or t.utterance_id
            reply_to = prev_id if prev_spk and prev_spk != t.speaker else None
            utts.append(Utterance(id=t.utterance_id, speaker=speakers[t.speaker], conversation_id=root,
                                  reply_to=reply_to, text=t.text or "",
                                  meta={"date": t.date, "month": t.date[:7], "meeting_type": t.meeting_type}))
            prev_id, prev_spk = t.utterance_id, t.speaker
    return Corpus(utterances=utts)


def run():
    from convokit import Coordination, PolitenessStrategies, TextParser
    u = pd.read_parquet(WORK / "utterances.parquet")
    t0 = time.time()
    corpus = build_corpus(u)
    corpus = TextParser(verbosity=0).transform(corpus)
    corpus = PolitenessStrategies(verbose=0).transform(corpus, markers=False)
    rows = [{"utterance_id": x.id, "speaker": x.speaker.id,
             **{k.replace("feature_politeness_==", "").replace("==", ""): v
                for k, v in x.meta["politeness_strategies"].items()}} for x in corpus.iter_utterances()]
    pol = pd.DataFrame(rows)
    pol.to_parquet(stage_dir("politeness") / "politeness.parquet", index=False)
    t_pol = time.time() - t0

    coord = Coordination()
    coord.fit(corpus)
    corpus = coord.transform(corpus)
    big = u.speaker.value_counts()
    people = [p for p in big.index if big[p] >= MIN_TURNS]
    # transform() stores, per speaker, {target: {marker: score}} in meta["coord"]
    out = []
    for a in people:
        for target, vals in corpus.get_speaker(a).meta.get("coord", {}).items():
            vals = {k: v for k, v in vals.items() if v is not None}
            if target in people and vals:
                out.append({"speaker": a, "target": target,
                            "coordination": sum(vals.values()) / len(vals), "markers": len(vals)})
    co = pd.DataFrame(out)
    co.to_parquet(stage_dir("politeness") / "coordination.parquet", index=False)

    print(f"politeness: {len(pol)} turns in {t_pol:.0f}s")
    strat = [c for c in pol.columns if c not in ("utterance_id", "speaker")]
    print("\nshare of turns using each strategy, by speaker (top speakers):")
    print(pol[pol.speaker.isin(people)].groupby("speaker")[strat].mean().round(2).T.to_string())
    if len(co):
        print(f"\ncoordination toward {ME} (how much each person mirrors your function words):")
        print(co[co.target == ME].sort_values("coordination", ascending=False).round(3).to_string(index=False))
        print(f"\n{ME}'s coordination toward others:")
        print(co[co.speaker == ME].sort_values("coordination", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(run())
