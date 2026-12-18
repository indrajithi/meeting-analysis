"""Evolution: every layer on one timeline, in rolling windows stepped weekly.

Each source is first reduced to one value per meeting (so long meetings do not dominate), then for each week
the meetings inside a trailing window are averaged, with a 90% band from resampling meetings. Windows with
fewer than MIN_MEETINGS meetings are kept but marked thin. Change points (PELT) run on each weekly series, and
weeks where many metrics shift together are reported as phase boundaries.
Outputs: work/fused/evolution_meeting.parquet (meeting x metric), evolution.parquet (week x metric),
         evolution_phases.json
"""
import json
import re

import numpy as np
import pandas as pd
import ruptures as rpt

from common import ME, WORK

FUSED = WORK / "fused"
STEP = "7D"
WINDOW_DAYS = 14
RELATIONSHIP_WINDOW_DAYS = 21  # each person appears less often, so relationships need a wider window
MIN_MEETINGS = 3
FILLERS = re.compile(r"\b(basically|actually|like|you know|i mean|um+|uh+)\b", re.I)


def opt(name):
    f = FUSED / name
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def per_meeting(t):
    rows = []

    def add(df, metric_cols, prefix=""):
        for c in metric_cols:
            if c in df:
                for r in df[["meeting_id", "date", c]].dropna().itertuples(index=False):
                    rows.append((r[0], r[1], prefix + c, float(r[2])))

    m = opt("meetings.parquet")
    add(m, [c for c in m.columns if c.startswith(("me_", "others_")) and m[c].dtype.kind in "fi"], "core.")

    mine = t[t.is_me]
    g = mine.groupby(["meeting_id", "date"]).text.apply(lambda s: 100 * s.str.count(FILLERS).sum() / max(s.str.split().str.len().sum(), 1))
    add(g.rename("fillers_per_100w").reset_index(), ["fillers_per_100w"], "language.")

    lt = opt("language_turns.parquet")
    if len(lt):
        lm = lt[lt.speaker == ME].copy()
        for c in ["clarity", "concision"]:
            lm[c] = pd.to_numeric(lm[c], errors="coerce")
        lm["point_first"] = lm.structure.eq("point_first")
        lm["meandering"] = lm.structure.eq("meandering")
        lm["mechanism_first"] = lm.framing.eq("mechanism_first")
        lm["assertive"] = lm.assertion.isin(["assertive", "calibrated"])
        lm["builds_on_others"] = lm.connection.eq("builds_on")
        lm["english_affects_clarity"] = lm.english.eq("slips_affect_clarity")
        cols = ["clarity", "concision", "point_first", "meandering", "mechanism_first", "assertive",
                "builds_on_others", "english_affects_clarity"]
        add(lm.groupby(["meeting_id", "date"])[cols].mean().reset_index(), cols, "language.")

    a = opt("answers.parquet")
    if len(a):
        a = a[a.real_question.fillna(False).astype(bool)].copy()
        a["direct"] = a.answered.eq("direct")
        a["answer_first"] = a.answer_first.astype("boolean").astype(float)
        a["too_long"] = a.length_fit.eq("too_long")
        a["asker_confused"] = a.asker_reaction.isin(["confused", "follow_up_same_question"])
        cols = ["direct", "answer_first", "too_long", "asker_confused"]
        add(a.groupby(["meeting_id", "date"])[cols].mean().reset_index(), cols, "answers.")

    u = opt("uptake_turns.parquet")
    if len(u):
        add(u[u.speaker == ME].groupby(["meeting_id", "date"])[["echoed", "echo_later_meeting"]].mean().reset_index(),
            ["echoed", "echo_later_meeting"], "influence.")

    # network share: fraction of the meeting's speaker-change exchanges that involve the focal speaker
    tt = t.sort_values(["meeting_id", "turn_idx"]).copy()
    tt["prev"] = tt.groupby("meeting_id").speaker.shift()
    attended = set(tt[tt.is_me].meeting_id)  # absence is reported separately, not as zero influence
    ex = tt[tt.prev.notna() & (tt.prev != tt.speaker) & tt.meeting_id.isin(attended)]
    active = tt.groupby("meeting_id").speaker.apply(lambda s: int((s.value_counts() >= 3).sum()))
    share = ex.groupby(["meeting_id", "date"]).apply(lambda g: ((g.speaker == ME) | (g.prev == ME)).mean())
    share = share.rename("exchange_share").reset_index()
    # an exchange involves 2 of n active speakers, so an equal participant takes part in about 2/n of them
    share["exchange_share_vs_fair"] = share.exchange_share / (2 / share.meeting_id.map(active).clip(lower=2))
    add(share, ["exchange_share", "exchange_share_vs_fair"], "influence.")

    s = opt("relational_stances.parquet")
    if len(s):
        s["first"] = s.person.str.split().str[0]
        fam = s.groupby(["meeting_id", "date", "first", "direction", "family"]).score.mean().reset_index()
        for r in fam.itertuples():
            rows.append((r.meeting_id, r.date, f"relationship.{r.first}.{r.direction}.{r.family}", float(r.score)))
        allp = s.groupby(["meeting_id", "date", "direction", "family"]).score.mean().reset_index()
        for r in allp.itertuples():
            rows.append((r.meeting_id, r.date, f"relationship.everyone.{r.direction}.{r.family}", float(r.score)))

    q = opt("relational_sequences.parquet")
    if len(q) and "effect" in q:
        q["helped"] = q.effect.eq("helped")
        q["hurt"] = q.effect.eq("hurt")
        add(q.groupby(["meeting_id", "date"])[["helped", "hurt"]].mean().reset_index(), ["helped", "hurt"], "handling.")
        ideas = q[q.type == "idea_offered"].assign(adopted=lambda d: d.outcome.str.startswith("adopted") | d.outcome.eq("reframed_and_adopted"))
        add(ideas.groupby(["meeting_id", "date"])[["adopted"]].mean().reset_index(), ["adopted"], "handling.idea_")

    st = opt("relational_inner_states.parquet")
    if len(st):
        me = st[st.who == ME].copy()
        me["anxiety"] = me.feels.astype(str).str.startswith("anxiety") | me.feels.eq("uncertainty")
        me["masked"] = ~me.expressed_as.eq("direct")
        add(me.groupby(["meeting_id", "date"])[["anxiety", "masked"]].mean().reset_index(), ["anxiety", "masked"], "inner.")

    d = pd.DataFrame(rows, columns=["meeting_id", "date", "metric", "value"])
    d["date"] = pd.to_datetime(d.date)
    d.to_parquet(FUSED / "evolution_meeting.parquet", index=False)
    return d


def weekly(d):
    rng = np.random.default_rng(0)
    weeks = pd.date_range(d.date.min() + pd.Timedelta(days=WINDOW_DAYS - 1), d.date.max() + pd.Timedelta(days=6), freq=STEP)
    out = []
    for metric, g in d.groupby("metric"):
        win = pd.Timedelta(days=RELATIONSHIP_WINDOW_DAYS if metric.startswith("relationship.") else WINDOW_DAYS)
        for w in weeks:
            x = g[(g.date > w - win) & (g.date <= w)].value.to_numpy()
            if len(x) == 0:
                continue
            boots = rng.choice(x, (500, len(x))).mean(axis=1) if len(x) > 1 else np.array([x[0]])
            out.append({"metric": metric, "week_end": w.date(), "value": float(x.mean()), "lo": float(np.percentile(boots, 5)),
                        "hi": float(np.percentile(boots, 95)), "meetings": len(x), "thin": len(x) < MIN_MEETINGS})
    e = pd.DataFrame(out)
    e.to_parquet(FUSED / "evolution.parquet", index=False)
    return e


def phases(e):
    shifts = {}
    for metric, g in e[~e.thin].groupby("metric"):
        y = g.sort_values("week_end").value.to_numpy()
        if len(y) < 8 or np.std(y) == 0:
            continue
        z = (y - y.mean()) / y.std()
        bk = rpt.Pelt(model="l2", min_size=2).fit(z).predict(pen=3)[:-1]
        weeks = g.sort_values("week_end").week_end.to_list()
        shifts[metric] = [str(weeks[b]) for b in bk]
    counts = pd.Series([w for ws in shifts.values() for w in ws]).value_counts()
    res = {"shifts_by_metric": shifts, "weeks_where_many_metrics_shift": counts[counts >= 3].sort_index().to_dict()}
    (FUSED / "evolution_phases.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    turns = pd.read_parquet(FUSED / "turns.parquet")
    d = per_meeting(turns)
    e = weekly(d)
    p = phases(e)
    print(f"metrics {d.metric.nunique()}, meetings {d.meeting_id.nunique()}, weekly points {len(e)}")
    print("phase boundaries (weeks where >=3 metrics shift):", p["weeks_where_many_metrics_shift"])
