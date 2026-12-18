"""Stage: fuse every signal layer into turn, meeting, relationship and moment tables.

Inputs: utterances, labels_cloud, prosody, ser, behaviour, audio_scan, politeness, qual
Outputs (work/fused/):
  turns.parquet          one row per turn with text labels + voice z-scores + emotion z-scores
  meetings.parquet       per meeting metrics for the focal speaker (time series)
  pairs.parquet          per meeting x person: stances, interruptions both ways
  moments.parquet        ranked 60 s windows with the channels that flagged them
  changepoints.json      meetings where the focal speaker's metrics shift
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import CONFIG, EXCLUDED, ME, WORK, stage_dir

OUT = stage_dir("fused")
NEG_TONES = {"curt", "defensive", "frustrated", "anxious", "sarcastic", "dismissive"}
NEG_INTENTS = {"push_back", "criticise", "deflect"}
WINDOW_S = 60
# Second recordings of the same session (found by the qualitative read); counted once.
DUPLICATES = set(CONFIG.get("meetings", {}).get("duplicates", []))


def read_dir(stage, suffix=".parquet"):
    frames = []
    for f in sorted(stage_dir(stage).glob(f"*{suffix}")):
        if suffix == ".parquet" and (f.name.endswith(".pairs.parquet") or f.name.endswith(".interruptions.parquet")):
            continue
        df = pd.read_parquet(f)
        df["meeting_id"] = f.name[: -len(suffix)]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def zscore_by_speaker(df, cols):
    """Each person against their own median and spread across all meetings."""
    for c in cols:
        if c not in df:
            continue
        g = df.groupby("speaker")[c]
        med, iqr = g.transform("median"), g.transform(lambda s: s.quantile(0.75) - s.quantile(0.25))
        df[f"z_{c}"] = (df[c] - med) / iqr.replace(0, np.nan)
    return df


def build_turns():
    u = pd.read_parquet(WORK / "utterances.parquet")
    u = u[~u.meeting_id.isin(DUPLICATES | EXCLUDED)].copy()
    # Voice-corrected speaker where the audio clearly says someone else was talking.
    relabel = WORK / "speaker_id" / "turn_relabel.parquet"
    u["speaker_transcript"] = u.speaker
    if relabel.exists():
        r = pd.read_parquet(relabel)
        r = r[r.relabelled].set_index("utterance_id").speaker_voice
        hit = u.utterance_id.isin(r.index)
        u.loc[hit, "speaker"] = u.loc[hit, "utterance_id"].map(r)
        u["is_me"] = u.speaker == ME
        u["voice_relabelled"] = hit
    lab = read_dir("labels_cloud")
    if len(lab):
        keep = [c for c in ["utterance_id", "intent", "tone", "emotions", "target", "stance_to_me",
                            "my_stance_to_target", "face_threat", "repair", "evidence", "confidence"]
                if c in lab]
        u = u.merge(lab[keep], on="utterance_id", how="left")
    pro = read_dir("prosody")
    if len(pro):
        pcols = ["pitch_mean", "pitch_var", "loudness_mean", "loudness_var", "words_per_min", "mean_pause_s", "hnr"]
        pro = zscore_by_speaker(pro, pcols)
        u = u.merge(pro[["utterance_id", "voiced_s"] + pcols + [f"z_{c}" for c in pcols]], on="utterance_id", how="left")
    ser = read_dir("ser")
    if len(ser):
        scols = [c for c in ser.columns if c.startswith(("mer_", "e2v_"))]
        ser = zscore_by_speaker(ser, ["mer_valence", "mer_arousal", "mer_dominance"])
        u = u.merge(ser[["utterance_id"] + scols + [c for c in ser.columns if c.startswith("z_mer_")]],
                    on="utterance_id", how="left")
    u["neg_text"] = (u.get("tone", pd.Series(index=u.index)).isin(NEG_TONES)
                     | u.get("intent", pd.Series(index=u.index)).isin(NEG_INTENTS)
                     | (u.get("face_threat", pd.Series(False, index=u.index)) == True))  # noqa: E712
    u.to_parquet(OUT / "turns.parquet", index=False)
    return u


def build_meetings(u):
    rows = []
    for f in sorted(stage_dir("behaviour").glob("*.json")):
        b = json.loads(f.read_text())
        me = b["speakers"].get(ME)
        if not me:
            continue
        mid = b["meeting"]
        mu = u[u.meeting_id == mid]
        if mu.empty:  # duplicate or excluded meeting
            continue
        mine = mu[mu.is_me]
        others = mu[~mu.is_me]
        hours = max(b["talk_minutes"] / 60, 0.05)
        row = {"meeting_id": mid, "date": mu.date.iloc[0], "meeting_type": mu.meeting_type.iloc[0],
               "participants": mu.speaker.nunique(), "talk_minutes": b["talk_minutes"],
               # meetings grew over time, so shares are judged against an equal split among active speakers
               "active_speakers": int((mu.speaker.value_counts() >= 3).sum()),
               **{f"me_{k}": v for k, v in me.items()},
               "me_interrupts_per_h": me["interruptions_given"] / hours,
               "me_interrupted_per_h": me["interrupted_by_others"] / hours}
        row["me_talk_share_vs_fair"] = me["talk_share"] * max(row["active_speakers"], 1)  # 1.0 = equal share
        if "tone" in mine:
            row["me_neg_tone_rate"] = float(mine.neg_text.mean())
            row["me_warm_rate"] = float(mine.tone.isin(["warm", "enthusiastic"]).mean())
            row["me_assertive_rate"] = float(mine.tone.isin(["assertive"]).mean())
            row["me_uncertain_rate"] = float(mine.tone.isin(["uncertain", "anxious", "apologetic"]).mean())
            for intent in ["ask", "propose", "instruct", "push_back", "defer", "commit", "praise", "clarify"]:
                row[f"me_intent_{intent}"] = float((mine.intent == intent).mean())
            st = pd.to_numeric(others.get("stance_to_me"), errors="coerce")
            row["others_stance_mean"] = float(st.mean()) if st.notna().any() else None
            row["others_stance_n"] = int(st.notna().sum())
            row["others_neg_to_me"] = int((st < 0).sum())
            row["others_pos_to_me"] = int((st > 0).sum())
        for c in ["z_mer_arousal", "z_mer_valence", "z_mer_dominance", "z_pitch_var", "z_loudness_mean", "z_words_per_min"]:
            if c in mine:
                row[f"me_{c}"] = float(mine[c].mean()) if mine[c].notna().any() else None
        rows.append(row)
    m = pd.DataFrame(rows)
    if m.empty:
        return m
    m = m.sort_values(["date", "meeting_id"]).reset_index(drop=True)
    m.to_parquet(OUT / "meetings.parquet", index=False)
    return m


def build_pairs(u):
    rows = []
    for f in sorted(stage_dir("behaviour").glob("*.interruptions.parquet")):
        mid = f.name[: -len(".interruptions.parquet")]
        intr = pd.read_parquet(f)
        mu = u[u.meeting_id == mid]
        if mu.empty:
            continue
        for p in mu.speaker.unique():
            if p == ME:
                continue
            theirs = mu[mu.speaker == p]
            mine = mu[mu.is_me & (mu.get("target", pd.Series(index=mu.index)) == p)]
            st = pd.to_numeric(theirs.get("stance_to_me"), errors="coerce")
            my = pd.to_numeric(mine.get("my_stance_to_target"), errors="coerce")
            rows.append({"meeting_id": mid, "date": mu.date.iloc[0], "person": p, "their_turns": len(theirs),
                         "their_stance": float(st.mean()) if st.notna().any() else None, "their_stance_n": int(st.notna().sum()),
                         "my_stance": float(my.mean()) if my.notna().any() else None, "my_stance_n": int(my.notna().sum()),
                         "they_interrupt_me": int(((intr.interrupter == p) & (intr.interrupted == ME)).sum()),
                         "i_interrupt_them": int(((intr.interrupter == ME) & (intr.interrupted == p)).sum())})
    p = pd.DataFrame(rows)
    p.to_parquet(OUT / "pairs.parquet", index=False)
    return p


def build_moments(u):
    """60 s windows scored on three independent channels; flagged when at least two agree."""
    scan_rows = []
    for f in stage_dir("audio_scan").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if "reading" in r:
                scan_rows.append({"meeting_id": r["meeting"], "start_s": r["start_s"], "end_s": r["end_s"],
                                  "scan_tension": r["reading"].get("tension")})
    scan = pd.DataFrame(scan_rows)
    intr_all = []
    for f in stage_dir("behaviour").glob("*.interruptions.parquet"):
        d = pd.read_parquet(f)
        d["meeting_id"] = f.name[: -len(".interruptions.parquet")]
        intr_all.append(d)
    intr = pd.concat(intr_all, ignore_index=True) if intr_all else pd.DataFrame(columns=["meeting_id", "at_s"])

    rows = []
    for mid, g in u.dropna(subset=["start_s"]).groupby("meeting_id"):
        end = g.end_s.max()
        for w0 in np.arange(0, end, WINDOW_S / 2):  # 50 % overlap
            w1 = w0 + WINDOW_S
            t = g[(g.start_s < w1) & (g.end_s > w0)]
            if t.empty:
                continue
            ai = intr[(intr.meeting_id == mid) & (intr.at_s >= w0) & (intr.at_s < w1)]
            sc = scan[(scan.meeting_id == mid) & (scan.start_s <= w0) & (scan.end_s > w0)] if len(scan) else scan
            rows.append({
                "meeting_id": mid, "date": g.date.iloc[0], "start_s": w0, "end_s": w1,
                "me_involved": bool(t.is_me.any()) or bool(t.mentions_me.any()),
                "text_neg": float(t.neg_text.mean()) if "neg_text" in t else 0.0,
                "text_stance_neg": float((pd.to_numeric(t.get("stance_to_me"), errors="coerce") < 0).sum()),
                "voice_arousal": float(t.get("z_mer_arousal", pd.Series(dtype=float)).max()) if "z_mer_arousal" in t else np.nan,
                "voice_loud": float(t.get("z_loudness_mean", pd.Series(dtype=float)).max()) if "z_loudness_mean" in t else np.nan,
                "interruptions": len(ai),
                "scan_tension": float(sc.scan_tension.iloc[0]) if len(sc) and pd.notna(sc.scan_tension.iloc[0]) else np.nan,
                "turn_ids": list(t.utterance_id),
            })
    w = pd.DataFrame(rows)
    if w.empty:
        return w

    def z(s):
        return (s - s.mean()) / (s.std() or 1)

    w["ch_text"] = z(w.text_neg + 0.5 * w.text_stance_neg)
    w["ch_voice"] = z(w[["voice_arousal", "voice_loud"]].mean(axis=1).fillna(0))
    w["ch_behaviour"] = z(w.interruptions + w.scan_tension.fillna(0))
    w["channels_high"] = (w[["ch_text", "ch_voice", "ch_behaviour"]] > 1.0).sum(axis=1)
    w["score"] = w[["ch_text", "ch_voice", "ch_behaviour"]].clip(lower=0).sum(axis=1)
    w["flagged"] = w.channels_high >= 2
    w = w.sort_values("score", ascending=False)
    w.to_parquet(OUT / "moments.parquet", index=False)
    return w


def changepoints(m):
    import ruptures as rpt
    cols = [c for c in ["me_talk_share", "me_question_turn_rate", "me_hedges_per_100w", "me_directives_per_100w",
                        "me_neg_tone_rate", "me_warm_rate", "others_stance_mean", "me_z_mer_arousal",
                        "me_interrupts_per_h", "me_interrupted_per_h"] if c in m]
    out = {}
    for c in cols:
        s = m[c].astype(float).interpolate().bfill().ffill().values
        if len(s) < 8 or np.nanstd(s) == 0:
            continue
        algo = rpt.Pelt(model="l2", min_size=3).fit((s - s.mean()) / s.std())
        bkps = [b for b in algo.predict(pen=3) if b < len(s)]
        out[c] = [{"index": b, "meeting_id": m.meeting_id.iloc[b], "date": m.date.iloc[b],
                   "before": round(float(np.mean(s[:b])), 3), "after": round(float(np.mean(s[b:])), 3)} for b in bkps]
    (OUT / "changepoints.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    u = build_turns()
    m = build_meetings(u)
    p = build_pairs(u)
    w = build_moments(u)
    cp = changepoints(m) if len(m) else {}
    print(f"turns {len(u)}  meetings {len(m)}  pair-rows {len(p)}  windows {len(w)}  flagged {int(w.flagged.sum()) if len(w) else 0}")
    print("change points:", {k: [x['date'] for x in v] for k, v in cp.items()})


if __name__ == "__main__":
    main()
