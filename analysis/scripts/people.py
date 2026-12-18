"""Per-person relationship dossiers: everything already measured, joined per colleague and per month.

Sources (all in work/fused): relational stances, pairs, network edges, treatment baseline, uptake echoes,
answers, listening episodes, relational sequences, inner states, mentions of absent colleagues, meeting climate.
Output: work/fused/people.json (one dossier per colleague with 40+ stance rows), printed compactly for review.
"""
import json
import sys

import numpy as np
import pandas as pd

from common import ME, WORK

F = WORK / "fused"


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def main():
    S = pd.read_parquet(F / "relational_stances.parquet")
    P = pd.read_parquet(F / "pairs.parquet")
    E = pd.read_parquet(F / "network_edges.parquet")
    T = pd.read_parquet(F / "turns.parquet")
    Up = pd.read_parquet(F / "uptake_turns.parquet")
    A = pd.read_parquet(F / "answers.parquet")
    Q = pd.read_parquet(F / "relational_sequences.parquet")
    I = pd.read_parquet(F / "relational_inner_states.parquet")
    Mm = pd.read_parquet(F / "my_mentions_of_absent.parquet")
    Am = pd.read_parquet(F / "absent_mentions.parquet")
    Ls = pd.read_parquet(F / "listening.parquet").drop_duplicates("id")
    Ls = Ls[Ls.substantive.fillna(False).astype(bool)]
    S["month"] = S.date.str[:7]
    T["month"] = T.date.str[:7]

    people = S.person.value_counts().loc[lambda s: s >= 40].index.tolist()
    out = {}
    for p in people:
        d = {"person": p}
        shared = T[T.speaker.eq(p)].meeting_id.unique()
        both = [m for m in shared if ((T.meeting_id == m) & T.is_me).sum() >= 5]
        d["meetings_shared_by_month"] = pd.Series([m[:7] for m in both]).value_counts().sort_index().to_dict()
        d["their_turns"] = int(T.speaker.eq(p).sum())

        # stances: month x stance means for both directions, nonzero only
        sm = (S[S.person.eq(p)].groupby(["direction", "stance", "month"]).score.mean().round(2))
        d["stances"] = {f"{a}|{b}": v for a, b in
                        [(k[0], k[1]) for k in sm.index.droplevel(2).unique()]
                        for v in [sm.loc[(a, b)].to_dict()] if max(v.values()) > 0.3}
        # strongest evidence per family per direction
        ev = []
        for (dr, fam), g in S[S.person.eq(p) & (S.score >= 2)].groupby(["direction", "family"]):
            for r in g.sort_values("score", ascending=False).head(3).itertuples():
                ev.append({"dir": dr, "stance": r.stance, "score": r.score, "date": r.date, "meeting_id": r.meeting_id,
                           "turns": list(r.evidence) if r.evidence is not None else [], "summary": r.summary[:220]})
        d["stance_evidence"] = ev

        pp = P[P.person.eq(p)].sort_values("date")
        d["per_meeting"] = [{"date": r.date, "m": r.meeting_id[11:45], "their_turns": int(r.their_turns),
                             "their_stance": r3(r.their_stance), "my_stance": r3(r.my_stance),
                             "they_int_me": int(r.they_interrupt_me), "i_int_them": int(r.i_interrupt_them)} for r in pp.itertuples()]
        e1 = E[(E.source == p) & (E.target == ME)].set_index("month")
        e2 = E[(E.source == ME) & (E.target == p)].set_index("month")
        d["exchanges_by_month"] = {m: {"they_respond_to_me": int(e1.responses.get(m, 0)), "i_respond_to_them": int(e2.responses.get(m, 0)),
                                       "their_stance_to_me": r3(e1.stance_mean.get(m)), "my_stance_to_them": r3(e2.stance_mean.get(m)),
                                       "they_int_me": r3(e1.interruptions.get(m)), "i_int_them": r3(e2.interruptions.get(m))}
                                   for m in sorted(set(e1.index) | set(e2.index))}
        # uptake: who echoes whom
        mine = Up[Up.speaker.eq(ME)]
        theirs = Up[Up.speaker.eq(p)]
        d["uptake"] = {"they_echo_my_turns": r3(mine.echo_speakers.astype(str).str.contains(p.split()[0]).mean()),
                       "i_echo_their_turns": r3(theirs.echo_speakers.astype(str).str.contains(ME.split()[0]).mean()),
                       "n_mine": len(mine), "n_theirs": len(theirs)}
        a = A[A.asker.eq(p) & A.real_question.fillna(False).astype(bool)]
        d["answers_to_their_questions"] = {"n": len(a), "direct": r3((a.answered == "direct").mean()) if len(a) else None,
                                           "answer_first": r3(a.answer_first.astype("boolean").mean()) if len(a) else None,
                                           "too_long": r3((a.length_fit == "too_long").mean()) if len(a) else None,
                                           "reactions": a.asker_reaction.value_counts().to_dict()}
        l = Ls[Ls.is_me & Ls.speaker.eq(p)]
        d["listening_my_replies_to_them"] = {"n": len(l),
                                             "argue_past": r3(l.engagement.isin(["disagreed_past_it", "own_agenda"]).mean()) if len(l) else None,
                                             "no_ack": r3(l.acknowledged.eq("none").mean()) if len(l) else None,
                                             "underlying": r3(l.addressed_underlying.astype("boolean").mean()) if len(l) else None}
        l2 = Ls[Ls.responder.eq(p) & Ls.speaker.eq(ME)]
        d["listening_their_replies_to_me"] = {"n": len(l2),
                                              "argue_past": r3(l2.engagement.isin(["disagreed_past_it", "own_agenda"]).mean()) if len(l2) else None,
                                              "no_ack": r3(l2.acknowledged.eq("none").mean()) if len(l2) else None}
        q = Q[(Q.initiator.eq(p)) | (Q.responder.eq(p))]
        d["sequences"] = [{"date": r.date, "type": r.type, "init": r.initiator.split()[0], "resp": str(r.my_response)[:60],
                           "outcome": str(r.outcome)[:30], "effect": r.effect, "note": str(r.note)[:200],
                           "meeting_id": r.meeting_id, "t": [int(r.turn_start), int(r.turn_end)]} for r in q.sort_values("date").itertuples()]
        d["inner_states_toward"] = [{"date": r.date, "who": r.who.split()[0], "feels": r.feels, "as": r.expressed_as, "reading": r.reading[:200],
                                     "meeting_id": r.meeting_id, "turns": list(r.turns)} for r in I.itertuples()
                                    if p.split()[0] in str(r.toward) or (r.who == p and ME.split()[0] in str(r.toward))]
        d["i_mention_them_absent"] = [{"date": r.date, "text": str(getattr(r, "text", ""))[:250]} for r in Mm[Mm.about.astype(str).str.contains(p.split()[0])].itertuples()]
        d["they_mention_me_absent"] = [{"date": r.date, "text": r.text[:250], "turn": int(r.turn_idx), "meeting_id": r.meeting_id}
                                       for r in Am[Am.speaker.eq(p)].itertuples()]
        out[p] = d
    (F / "people.json").write_text(json.dumps(out, indent=1, default=str))
    for p, d in out.items():
        print(f"\n######## {p}  turns={d['their_turns']} shared={d['meetings_shared_by_month']}")
        for k in ["exchanges_by_month", "uptake", "answers_to_their_questions", "listening_my_replies_to_them", "listening_their_replies_to_me"]:
            print(k, json.dumps(d[k], default=str))
        print("stances:", json.dumps(d["stances"]))
        print("per_meeting:", "; ".join(f"{x['date'][5:]} {x['their_turns']}t th{x['their_stance']} me{x['my_stance']} int{x['they_int_me']}/{x['i_int_them']}" for x in d["per_meeting"]))


if __name__ == "__main__":
    sys.exit(main())
