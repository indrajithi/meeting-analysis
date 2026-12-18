"""What makes the focal speaker's turns land, how they differ by setting, and how they talk about absent colleagues.

1. Landing model: for each of their substantive turns (language layer), the reception is read from what follows:
   understood vs confused, built on vs challenged vs ignored, and whether the idea is echoed later (uptake).
   Logistic regressions with meeting-clustered errors relate delivery features (point-first, length,
   clarity, hedging, framing, evidence) to each reception outcome, so advice rests on their own data.
2. Setting profiles: their metrics by meeting type, including how many minutes pass before they first speak.
3. Absent colleagues: their turns that mention a person who is not in that meeting.
Outputs: work/fused/landing.json, landing_turns.parquet, setting_profile.parquet, my_mentions_of_absent.parquet
"""
import json
import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import ME, WORK

FUSED = WORK / "fused"
CONFUSED = re.compile(r"\b(wait|sorry\?|what do you mean|i don't (get|follow|understand)|not able to follow|"
                      r"you mean|meaning\?|lost|come again|i didn't get)\b", re.I)


def reception(t, lt):
    """For each of their rated turns, how the next two turns by others responded."""
    t = t.sort_values(["meeting_id", "turn_idx"]).reset_index(drop=True)
    pos = {u: i for i, u in enumerate(t.utterance_id)}
    rows = []
    for r in lt[lt.speaker == ME].itertuples():
        i = pos.get(r.utterance_id)
        if i is None:
            continue
        nxt = t.iloc[i + 1:i + 3]
        nxt = nxt[(nxt.meeting_id == r.meeting_id) & (nxt.speaker != ME)]
        if nxt.empty:
            continue
        intents = set(nxt.intent.dropna())
        rows.append({"utterance_id": r.utterance_id,
                     "confused": bool(nxt.text.str.contains(CONFUSED).any() or "clarify" in intents),
                     "challenged": bool(intents & {"push_back", "criticise"}),
                     "agreed_or_built": bool(intents & {"agree", "praise", "commit", "decide"}),
                     "next_stance": pd.to_numeric(nxt.stance_to_me, errors="coerce").mean()})
    return pd.DataFrame(rows)


def landing(t):
    lt = pd.read_parquet(FUSED / "language_turns.parquet")
    rec = reception(t, lt)
    d = lt[lt.speaker == ME].merge(rec, on="utterance_id")
    up = FUSED / "uptake_turns.parquet"
    if up.exists():
        d = d.merge(pd.read_parquet(up)[["utterance_id", "echoed", "echo_later_meeting"]], on="utterance_id", how="left")
    d["words"] = d.text.str.split().str.len()
    d["log_words"] = np.log(d.words)
    d["point_first"] = d.structure.eq("point_first").astype(int)
    d["meandering"] = d.structure.eq("meandering").astype(int)
    d["hedged"] = d.assertion.eq("hedged").astype(int)
    d["mechanism_first"] = d.framing.eq("mechanism_first").astype(int)
    d["has_evidence"] = d.evidence.isin(["data", "example", "reasoning"]).astype(int)
    d["clarity"] = pd.to_numeric(d.clarity, errors="coerce")
    d.to_parquet(FUSED / "landing_turns.parquet", index=False)

    results = {}
    outcomes = ["confused", "challenged", "agreed_or_built"] + (["echoed"] if "echoed" in d else [])
    for y in outcomes:
        x = d.dropna(subset=[y, "clarity"]).copy()
        x[y] = x[y].astype(int)
        if x[y].sum() < 8 or len(x) < 80:
            continue
        try:
            fit = smf.logit(f"{y} ~ point_first + meandering + log_words + clarity + hedged + mechanism_first + has_evidence",
                            data=x).fit(disp=0, cov_type="cluster", cov_kwds={"groups": x.meeting_id.astype("category").cat.codes})
        except Exception as e:
            results[y] = {"error": str(e)[:120]}
            continue
        ci = fit.conf_int()
        results[y] = {"n": len(x), "base_rate": round(float(x[y].mean()), 3),
                      "odds_ratios": {k: {"or": round(float(np.exp(fit.params[k])), 2),
                                          "ci90": [round(float(np.exp(ci.loc[k, 0])), 2), round(float(np.exp(ci.loc[k, 1])), 2)],
                                          "p": round(float(fit.pvalues[k]), 3)}
                                      for k in fit.params.index if k != "Intercept"}}
        # plain-language contrast: outcome rate for point-first vs meandering turns
        results[y]["rate_point_first"] = round(float(x[x.point_first == 1][y].mean()), 3) if x.point_first.sum() else None
        results[y]["rate_meandering"] = round(float(x[x.meandering == 1][y].mean()), 3) if x.meandering.sum() else None
        q = x.words.quantile([0.33, 0.67]).to_list()
        results[y]["rate_short"] = round(float(x[x.words <= q[0]][y].mean()), 3)
        results[y]["rate_long"] = round(float(x[x.words >= q[1]][y].mean()), 3)
    return results


def settings(t):
    m = pd.read_parquet(FUSED / "meetings.parquet")
    first = t[t.is_me & t.start_s.notna()].groupby("meeting_id").start_s.min() / 60
    m["minutes_to_first_speak"] = m.meeting_id.map(first)
    cols = [c for c in ["me_talk_share_vs_fair", "me_talk_share", "me_mean_turn_words", "me_question_turn_rate", "me_hedges_per_100w",
                        "me_directives_per_100w", "me_interrupted_per_h", "me_neg_tone_rate", "others_stance_mean",
                        "me_z_mer_arousal", "minutes_to_first_speak"] if c in m]
    prof = m.groupby("meeting_type")[cols].median().round(3)
    prof["meetings"] = m.groupby("meeting_type").size()
    prof.reset_index().to_parquet(FUSED / "setting_profile.parquet", index=False)
    return prof.to_dict("index")


def absent_colleagues(t):
    people = [p for p, n in t.speaker.value_counts().items() if n >= 40 and p != ME]
    first = {p: p.split()[0] for p in people}
    rows = []
    for mid, g in t.groupby("meeting_id"):
        present = set(g.speaker)
        for r in g[g.is_me].itertuples():
            for p, fn in first.items():
                if p not in present and re.search(rf"\b{re.escape(fn)}\b", r.text, re.I):
                    rows.append({"utterance_id": r.utterance_id, "meeting_id": mid, "date": r.date,
                                 "turn_idx": r.turn_idx, "about": p, "text": r.text})
    d = pd.DataFrame(rows)
    d.to_parquet(FUSED / "my_mentions_of_absent.parquet", index=False)
    return d.about.value_counts().to_dict() if len(d) else {}


if __name__ == "__main__":
    turns = pd.read_parquet(FUSED / "turns.parquet")
    out = {"settings": settings(turns), "my_mentions_of_absent": absent_colleagues(turns)}
    if (FUSED / "language_turns.parquet").exists():
        out["landing"] = landing(turns)
    (FUSED / "landing.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str)[:4000])
