"""Listening test: when someone states a view, does the responder show they understood it before moving on?

Builds matched episodes: a substantive turn by one person, then the next substantive reply by another person
within two turns, plus what the first person said next. the focal speaker's replies are compared with replies by
the other core teammates in the same meetings.

Two measures:
- an objective one: after the reply, does the first speaker restate their own point (embedding similarity)?
  Restating is a common sign of not feeling heard.
- a model judgement of acknowledgement, engagement, the interest behind the point, inquiry and position movement.
Output: work/fused/listening.parquet, listening_summary.json
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common import ME, TEAM as _TEAM, WORK
from llm_label import client, parse_labels

FUSED = WORK / "fused"
TEAM = set(_TEAM)
VIEW_INTENTS = {"propose", "push_back", "inform", "clarify", "instruct"}
BATCH = 6
RESTATE_SIM = 0.72

SCHEMA = """For each EPISODE, a SPEAKER states something and a RESPONDER replies. Judge the RESPONDER's reply only.
Return {"labels": [ ... ]}, one object per episode:
- "id": the episode id
- "speaker_point": the speaker's point in at most 15 words
- "underlying": the fear, interest or aspiration behind the speaker's point in at most 12 words, or null if none is visible
- "substantive": true if the speaker voiced a view, concern or proposal worth responding to (not logistics or a status line)
- "acknowledged": "paraphrase" (restates or names their point) | "brief" ("right", "agreed", "fair") | "implicit" (engages without naming it) | "none"
- "engagement": "built_on" | "answered" | "disagreed_engaging" (disagrees while addressing their actual reasoning) | "disagreed_past_it" (counters without engaging their reasoning) | "own_agenda" (moves to the responder's own point) | "n/a"
- "addressed_underlying": true if the reply speaks to the fear or interest behind the point
- "inquiry": true if the responder asked about the speaker's reasoning, constraint or goal
- "movement": "moved" (adjusted their own position) | "held_acknowledging" | "held_not_acknowledging" | "n/a"
- "speaker_after": "felt_heard" | "restated_point" | "escalated" | "gave_up" | "moved_on" | "agreed" | "unclear" (from the speaker's next turns)
- "missed": what the reply missed about the speaker, at most 15 words, or null
Judge from the text only. Return JSON only."""


def episodes(t):
    t = t.sort_values(["meeting_id", "turn_idx"]).reset_index(drop=True)
    rows = []
    for i in range(len(t) - 1):
        s = t.iloc[i]
        if s.intent not in VIEW_INTENTS or s.words < 20:
            continue
        nxt = t.iloc[i + 1:i + 3]
        nxt = nxt[(nxt.meeting_id == s.meeting_id) & (nxt.speaker != s.speaker) & (nxt.words >= 8)]
        if nxt.empty:
            continue
        r = nxt.iloc[0]
        if r.speaker != ME and r.speaker not in TEAM:
            continue
        j = r.name
        after = t.iloc[j + 1:j + 5]
        after = after[after.meeting_id == s.meeting_id]
        back = after[after.speaker == s.speaker]
        rows.append({"id": r.utterance_id, "meeting_id": s.meeting_id, "date": s.date, "speaker": s.speaker,
                     "responder": r.speaker, "is_me": r.speaker == ME, "s_uid": s.utterance_id,
                     "s_turn": int(s.turn_idx), "r_turn": int(r.turn_idx),
                     "back_uid": back.iloc[0].utterance_id if len(back) else None,
                     "before": "\n".join(f"{x.speaker}: {x.text}" for x in t.iloc[max(i - 2, 0):i].itertuples()
                                         if x.meeting_id == s.meeting_id),
                     "point": s.text, "reply": r.text,
                     "after": "\n".join(f"{x.speaker}: {x.text}" for x in after.itertuples())})
    return pd.DataFrame(rows)


def restated(ep):
    """Similarity between the speaker's original point and their next turn after the reply."""
    idx = pd.read_parquet(FUSED / "turn_embeddings_index.parquet").utterance_id
    emb = np.load(FUSED / "turn_embeddings.npy")
    pos = {u: k for k, u in enumerate(idx)}
    sims = []
    for a, b in zip(ep.s_uid, ep.back_uid):
        if b is None or a not in pos or b not in pos:
            sims.append(np.nan)
            continue
        x, y = emb[pos[a]], emb[pos[b]]
        sims.append(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))))
    return sims


def judge(batch):
    cli, model, extra = client("cloud")
    text = "\n\n".join(f"EPISODE {r.id}\nCONTEXT:\n{r.before}\nSPEAKER ({r.speaker}): {r.point}\n"
                       f"RESPONDER ({r.responder}): {r.reply}\nNEXT:\n{r.after}" for r in batch.itertuples())
    for _ in range(3):
        try:
            res = cli.chat.completions.create(model=model, temperature=0.1, response_format={"type": "json_object"},
                                              messages=[{"role": "user", "content": text + "\n\n" + SCHEMA}], extra_body=extra)
            cost = (res.usage.model_dump().get("cost") or 0) if res.usage else 0
            return parse_labels(res.choices[0].message.content or ""), cost
        except Exception as e:
            print("retry", type(e).__name__, flush=True)
    return [], 0


def rates(d):
    sub = d[d.substantive.fillna(False).astype(bool)]
    f = lambda col, vals: round(float(sub[col].isin(vals).mean()), 3) if len(sub) else None
    return {"n": len(sub),
            "acknowledged_explicitly": f("acknowledged", ["paraphrase", "brief"]),
            "paraphrase": f("acknowledged", ["paraphrase"]),
            "no_acknowledgement": f("acknowledged", ["none"]),
            "disagreed_past_it_or_own_agenda": f("engagement", ["disagreed_past_it", "own_agenda"]),
            "disagreed_engaging": f("engagement", ["disagreed_engaging"]),
            "addressed_underlying": round(float(sub.addressed_underlying.astype("boolean").mean()), 3),
            "inquiry": round(float(sub.inquiry.astype("boolean").mean()), 3),
            "held_not_acknowledging": f("movement", ["held_not_acknowledging"]),
            "moved": f("movement", ["moved"]),
            "speaker_restated_or_escalated": f("speaker_after", ["restated_point", "escalated"]),
            "speaker_felt_heard_or_agreed": f("speaker_after", ["felt_heard", "agreed"]),
            "objective_restate_rate": round(float((sub.restate_sim >= RESTATE_SIM).mean()), 3)}


def main():
    t = pd.read_parquet(FUSED / "turns.parquet")
    ep = episodes(t)
    me = ep[ep.is_me]
    # Teammate baseline sampled to the same size per month so the months weigh the same
    team = ep[~ep.is_me]
    team = pd.concat([g.sample(min(len(g), max(len(me[me.date.str[:7] == m]), 10)), random_state=0)
                      for m, g in team.groupby(team.date.str[:7])])
    ep = pd.concat([me, team]).reset_index(drop=True)
    ep["restate_sim"] = restated(ep)
    print(f"episodes: {len(me)} yours, {len(team)} teammates", flush=True)

    batches = [ep.iloc[i:i + BATCH] for i in range(0, len(ep), BATCH)]
    with ThreadPoolExecutor(4) as pool:
        res = list(pool.map(judge, batches))
    labels = {l.get("id"): l for ls, _ in res for l in ls if isinstance(l, dict)}
    cost = sum(c for _, c in res)
    lab = pd.DataFrame([{**{k: v for k, v in labels.get(i, {}).items() if k != "id"}, "id": i} for i in ep.id])
    out = ep.merge(lab, on="id", how="left")
    out["period"] = np.where(out.date >= "2026-10-14", "after 14 Oct", "before 14 Oct")
    out.to_parquet(FUSED / "listening.parquet", index=False)

    summary = {"cost_usd": round(cost, 4), "labelled": int(out.acknowledged.notna().sum()),
               "you": rates(out[out.is_me]), "team": rates(out[~out.is_me]),
               "you_by_period": {p: rates(g) for p, g in out[out.is_me].groupby("period")},
               "team_by_period": {p: rates(g) for p, g in out[~out.is_me].groupby("period")},
               "you_by_speaker": {s: rates(g) for s, g in out[out.is_me].groupby("speaker") if len(g) >= 12},
               "team_by_responder": {s: rates(g) for s, g in out[~out.is_me].groupby("responder") if len(g) >= 12}}
    (FUSED / "listening_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
