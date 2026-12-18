"""Context that keeps findings honest: team baselines, confound-adjusted trends, ownership and absent mentions.

1. Is it the focal speaker or the team culture?  For each person X: how X treats the focal speaker versus how X treats
   everyone else (interruptions per hour of the target's talk, face threats, negative tone, praise).
   And the focal speaker's own behaviour versus the median of others in the same meetings.
2. Are trends real or meeting mix?  Each of the focal speaker's metrics regressed on time, controlling for meeting
   type and participant count (robust HC3 errors), with bootstrap confidence intervals for monthly means.
3. Ownership: action items assigned to the focal speaker versus others, by month.
4. Absent mentions: what people say about the focal speaker in meetings where they did not speak.
Outputs: work/fused/context.json, baseline_treatment.parquet, baseline_behaviour.parquet,
         trend_adjusted.parquet, ownership.parquet, absent_mentions.parquet
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import ME, WORK, stage_dir

FUSED = WORK / "fused"
NEG_TONES = {"curt", "defensive", "frustrated", "sarcastic", "dismissive"}
BEHAVIOUR_METRICS = ["talk_share", "mean_turn_words", "question_turn_rate", "hedges_per_100w",
                     "directives_per_100w", "median_reply_gap_s"]
TREND_METRICS = ["me_talk_share_vs_fair", "me_talk_share", "me_mean_turn_words", "me_question_turn_rate", "me_hedges_per_100w",
                 "me_directives_per_100w", "me_interrupted_per_h", "me_interrupts_per_h", "me_neg_tone_rate",
                 "me_uncertain_rate", "me_assertive_rate", "others_stance_mean", "me_z_mer_arousal",
                 "me_z_mer_valence", "me_z_mer_dominance", "me_z_words_per_min"]


def treatment_baselines(t):
    """How each person treats the focal speaker compared with how they treat everyone else."""
    t = t.sort_values(["meeting_id", "turn_idx"]).copy()
    t["addressee"] = t.groupby("meeting_id").speaker.shift()  # the turn responds to the previous speaker
    t = t[t.addressee.notna() & (t.addressee != t.speaker)]
    t["to_me"] = t.addressee.eq(ME)
    t["neg"] = t.tone.isin(NEG_TONES)
    t["threat"] = t.face_threat.astype("boolean").fillna(False).astype(bool)
    t["praise"] = t.intent.eq("praise")
    t["pushback"] = t.intent.isin(["push_back", "criticise"])
    g = t[t.speaker != ME].groupby(["speaker", "to_me"])[["neg", "threat", "praise", "pushback"]].agg(["mean", "size"])
    rows = []
    for p in t.speaker.unique():
        if p == ME or (p, True) not in g.index or (p, False) not in g.index:
            continue
        a, b = g.loc[(p, True)], g.loc[(p, False)]
        if a[("neg", "size")] < 15:
            continue
        rows.append({"person": p, "responses_to_me": int(a[("neg", "size")]), "responses_to_others": int(b[("neg", "size")]),
                     **{f"{k}_to_me": round(float(a[(k, "mean")]), 3) for k in ["neg", "threat", "praise", "pushback"]},
                     **{f"{k}_to_others": round(float(b[(k, "mean")]), 3) for k in ["neg", "threat", "praise", "pushback"]}})
    tr = pd.DataFrame(rows)

    # interruptions normalised by the target's talk time, so talkative people are not over-counted
    talk, ints = [], []
    for f in stage_dir("behaviour").glob("*.json"):
        b = json.loads(f.read_text())
        for p, v in b["speakers"].items():
            talk.append({"meeting_id": b["meeting"], "person": p, "talk_h": v["talk_s"] / 3600})
    for f in stage_dir("behaviour").glob("*.interruptions.parquet"):
        d = pd.read_parquet(f)
        if len(d):
            ints.append(d.assign(meeting_id=f.name.replace(".interruptions.parquet", "")))
    if ints and len(tr):
        iv, talk = pd.concat(ints), pd.DataFrame(talk)
        th = talk.groupby("person").talk_h.sum()
        rate = iv.groupby(["interrupter", "interrupted"]).size().rename("n").reset_index()
        rate["per_h_of_target_talk"] = rate.n / rate.interrupted.map(th)
        for i, r in tr.iterrows():
            mine = rate[(rate.interrupter == r.person) & (rate.interrupted == ME)].per_h_of_target_talk
            rest = rate[(rate.interrupter == r.person) & (rate.interrupted != ME)]
            tr.loc[i, "interrupts_me_per_h"] = round(float(mine.iloc[0]), 2) if len(mine) else 0.0
            tr.loc[i, "interrupts_others_per_h"] = round(float(rest.n.sum() / rest.interrupted.map(th).sum()), 2) if len(rest) else 0.0
    tr.to_parquet(FUSED / "baseline_treatment.parquet", index=False)
    return tr


def behaviour_baselines(t):
    """the focal speaker versus the median of the other speakers in the same meeting."""
    rows = []
    for f in stage_dir("behaviour").glob("*.json"):
        b = json.loads(f.read_text())
        sp = b["speakers"]
        if ME not in sp or len(sp) < 2:
            continue
        others = pd.DataFrame([v for p, v in sp.items() if p != ME])
        for k in BEHAVIOUR_METRICS:
            if k in sp[ME] and k in others:
                rows.append({"meeting_id": b["meeting"], "metric": k, "me": sp[ME][k],
                             "others_median": float(others[k].median())})
    d = pd.DataFrame(rows)
    dates = t.drop_duplicates("meeting_id").set_index("meeting_id")
    d["date"] = d.meeting_id.map(dates.date)
    d["meeting_type"] = d.meeting_id.map(dates.meeting_type)
    d.to_parquet(FUSED / "baseline_behaviour.parquet", index=False)
    return d.groupby("metric")[["me", "others_median"]].median().round(3).to_dict("index")


def adjusted_trends():
    m = pd.read_parquet(FUSED / "meetings.parquet")
    m["days"] = (pd.to_datetime(m.date) - pd.to_datetime(m.date).min()).dt.days
    m["month"] = pd.to_datetime(m.date).dt.strftime("%Y-%m")
    rng = np.random.default_rng(0)
    rows = []
    for c in TREND_METRICS:
        if c not in m:
            continue
        d = m[[c, "days", "meeting_type", "participants", "month"]].dropna()
        if len(d) < 10:
            continue
        fit = smf.ols(f"{c} ~ days + C(meeting_type) + participants", data=d).fit(cov_type="HC3")
        lo, hi = fit.conf_int().loc["days"]
        months = {}
        for mo, g in d.groupby("month"):
            boots = [rng.choice(g[c].to_numpy(), len(g)).mean() for _ in range(1000)]
            months[mo] = [round(float(g[c].mean()), 4), round(float(np.percentile(boots, 5)), 4),
                          round(float(np.percentile(boots, 95)), 4), len(g)]
        rows.append({"metric": c, "n_meetings": len(d), "slope_per_30d": round(fit.params["days"] * 30, 4),
                     "ci90_low": round(lo * 30, 4), "ci90_high": round(hi * 30, 4), "p": round(fit.pvalues["days"], 4),
                     "real_trend": bool(fit.pvalues["days"] < 0.1), "monthly_mean_ci90_n": json.dumps(months)})
    r = pd.DataFrame(rows)
    r.to_parquet(FUSED / "trend_adjusted.parquet", index=False)
    return r[["metric", "slope_per_30d", "p", "real_trend"]].to_dict("records")


def ownership(t):
    a = pd.read_parquet(WORK / "action_items.parquet")
    dates = t.drop_duplicates("meeting_id").set_index("meeting_id").date
    a = a[a.meeting_id.isin(dates.index)].copy()
    a["month"] = pd.to_datetime(a.meeting_id.map(dates)).dt.strftime("%Y-%m")
    a["mine"] = a.speaker.eq(ME)
    active = t.groupby("meeting_id").speaker.apply(lambda s: int((s.value_counts() >= 3).sum()))
    a["fair"] = 1 / a.meeting_id.map(active).clip(lower=1)  # expected items for an equal share of each meeting
    o = a.groupby("month").agg(items=("action", "size"), mine=("mine", "sum"), expected=("fair", "sum")).reset_index()
    o["my_share"] = (o.mine / o["items"]).round(3)
    o["vs_fair"] = (o.mine / o.expected).round(2)  # 1.0 = an equal share of the work assigned
    o.to_parquet(FUSED / "ownership.parquet", index=False)
    a[a.mine].to_parquet(FUSED / "ownership_items.parquet", index=False)
    return o.to_dict("records")


def absent_mentions(t):
    present = set(t[t.is_me].meeting_id)
    am = t[~t.meeting_id.isin(present) & t.mentions_me]
    am[["utterance_id", "meeting_id", "date", "turn_idx", "speaker", "text"]].to_parquet(FUSED / "absent_mentions.parquet", index=False)
    return {"meetings_absent": sorted(set(t.meeting_id) - present), "mentions": len(am)}


if __name__ == "__main__":
    turns = pd.read_parquet(FUSED / "turns.parquet")
    out = {"treatment": treatment_baselines(turns).to_dict("records"),
           "behaviour_vs_peers": behaviour_baselines(turns),
           "adjusted_trends": adjusted_trends(),
           "ownership": ownership(turns),
           "absent": absent_mentions(turns)}
    (FUSED / "context.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str)[:3000])
