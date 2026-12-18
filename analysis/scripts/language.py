"""Language and thinking: how the focal speaker frames, words, structures and reasons, compared with the team.

English usage is judged for whether it impedes understanding, with Indian English treated as the norm.

A. Computed profile for every speaker (local): pronoun stance, epistemic hedges versus vagueness,
   certainty and absolutes, intensifiers, vague nouns, jargon density, sentence length, lexical richness,
   readability, multi-part questions, and text disfluencies (restarts, repeated words, false starts).
B. Rhetorical reading of substantive turns (>= MIN_WORDS words) by a language model: all of the focal speaker's,
   plus a per-person sample of the team as the comparison baseline. Framing, abstraction, structure,
   clarity, concision, assertion with evidence, reasoning move, connection to others' reasoning,
   question type, fluency, and a clearer rewrite of their unclear turns.
Outputs: work/fused/language_profile.parquet (speaker x month), language_turns.parquet, language_summary.json
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from wordfreq import zipf_frequency

from common import ME, WORK
from llm_label import client, parse_labels

FUSED = WORK / "fused"
MIN_WORDS = 25
PEER_SAMPLE = 120       # substantive turns per colleague as the baseline
MIN_PEER_TURNS = 40
BATCH = 12

LEX = {
    "i": r"\b(i|me|my|mine|i'm|i've|i'd|i'll)\b",
    "we": r"\b(we|us|our|ours|we're|we've|we'll|let's)\b",
    "you": r"\b(you|your|yours|you're|you've|you'll)\b",
    "opinion_hedge": r"\b(i think|i feel|i guess|i believe|maybe|perhaps|probably|possibly|might|could be|i'm not sure)\b",
    "vagueness": r"\b(kind of|sort of|kinda|somewhat|something like|or something|and stuff|stuff|things like that|whatever)\b",
    "certainty": r"\b(definitely|clearly|obviously|certainly|for sure|exactly|absolutely|of course|no doubt)\b",
    "absolutes": r"\b(always|never|everything|nothing|everyone|nobody|all the time|completely|totally)\b",
    "intensifiers": r"\b(very|really|super|so much|extremely|highly|huge|massive)\b",
    "fillers": r"\b(basically|actually|like|you know|i mean|right\?|um+|uh+|so yeah)\b",
    "apology": r"\b(sorry|apologies|my bad)\b",
}
LEX = {k: re.compile(v, re.I) for k, v in LEX.items()}
REPEAT = re.compile(r"\b(\w+)[,.]?\s+\1\b", re.I)          # "the the", "I, I"
RESTART = re.compile(r"(--|—|\.\.\.|…)|\b(\w+) - ", re.I)  # dashes and trailing-off marks
WORD = re.compile(r"[a-zA-Z']+")

FRAMING = ["problem_first", "solution_first", "mechanism_first", "outcome_first", "example_led", "question_led", "context_setting"]
REASONING = ["deduction", "analogy", "first_principles", "counterfactual", "generalisation", "example", "risk_projection",
             "synthesis_of_others", "assertion_only"]
QTYPES = ["clarifying", "probing", "challenging", "leading", "rhetorical", "multi_part", "permission", "none"]

SCHEMA = f"""Read each TURN in its context and return {{"labels": [ ... ]}}, one object per turn:
- "id": the turn id
- "framing": one of {FRAMING}
- "abstraction": "concrete" | "mixed" | "abstract"
- "structure": "point_first" | "build_up" | "meandering" | "list"
- "clarity": 1-5 (5 = a listener gets the point on first hearing)
- "concision": 1-5 (5 = no wasted words)
- "main_point": the point in max 15 words, or null if there is no clear point
- "assertion": "hedged" | "calibrated" | "assertive" | "overclaiming"
- "evidence": "none" | "example" | "data" | "reasoning" | "authority"
- "reasoning_move": one of {REASONING}
- "connection": "builds_on" | "parallel" | "redirects" | "answers"
- "builds_on_whom": name of the person whose point it builds on, or null
- "question_type": one of {QTYPES}
- "fluency": "fluent" | "some_restarts" | "fumbling"
- "word_choice": max 12 words on notable wording (jargon, vague words, loaded words, strong metaphors), or null
- "english": "fluent" | "minor_slips" | "slips_affect_clarity" (English usage as spoken in this team: Indian English
  conventions are normal, not errors; ignore anything that looks like a transcription error; judge only whether the
  wording itself makes the point harder to understand)
- "english_issue": the main issue if not fluent: "word_finding" | "wrong_word" | "grammar" | "literal_phrasing" |
  "run_on" | "pronoun_reference" | "idiom" | null
- "english_example": the exact words (max 10) showing the issue, or null
- "rewrite": only if the speaker is {ME} and clarity <= 3: the same content said clearly, max 40 words, in their voice; else null
Judge spoken language as spoken: transcripts of speech are naturally loose; reserve "fumbling" for real loss of thread.
Return JSON only."""


def computed_profile(t):
    t = t.copy()
    t["n_words"] = t.text.str.count(WORD)
    for k, rx in LEX.items():
        t[k] = t.text.str.count(rx)
    t["repeats"] = t.text.str.count(REPEAT)
    t["restarts"] = t.text.str.count(RESTART)
    t["questions"] = t.text.str.count(r"\?")
    t["multi_q"] = (t.questions >= 2).astype(int)
    sents = t.text.str.split(r"(?<=[.?!])\s+")
    t["sent_len"] = sents.apply(lambda s: np.mean([len(x.split()) for x in s if x.strip()]) if len(s) else np.nan)

    def rare(text):  # share of content words that are uncommon in general English (jargon proxy)
        ws = [w.lower() for w in WORD.findall(text) if len(w) > 3]
        return np.mean([zipf_frequency(w, "en") < 3.5 for w in ws]) if ws else np.nan
    t["jargon"] = t.text.apply(rare)
    t["month"] = pd.to_datetime(t.date).dt.strftime("%Y-%m")
    rows = []
    for (sp, mo), g in pd.concat([t.assign(month="all"), t]).groupby(["speaker", "month"]):
        w = g.n_words.sum()
        if w < 300:
            continue
        vocab = [x.lower() for s in g.text for x in WORD.findall(s)]
        sample = vocab[:2000]  # type-token ratio on a fixed-length sample so long talkers are not penalised
        row = {"speaker": sp, "month": mo, "turns": len(g), "words": int(w),
               **{f"{k}_per_100w": round(100 * g[k].sum() / w, 3) for k in list(LEX) + ["repeats", "restarts"]},
               "mean_sentence_words": round(float(g.sent_len.mean()), 2),
               "type_token_2000": round(len(set(sample)) / max(len(sample), 1), 3),
               "jargon_share": round(float(g.jargon.mean()), 3),
               "multi_question_turn_rate": round(float(g[g.questions > 0].multi_q.mean()), 3) if (g.questions > 0).any() else None,
               "i_we_ratio": round(g.i.sum() / max(g.we.sum(), 1), 3)}
        rows.append(row)
    p = pd.DataFrame(rows)
    p.to_parquet(FUSED / "language_profile.parquet", index=False)
    return p


def select_turns(t):
    t = t.sort_values(["meeting_id", "turn_idx"]).reset_index(drop=True)
    t["n_words"] = t.text.str.split().str.len()
    sub = t[t.n_words >= MIN_WORDS]
    mine = sub[sub.speaker == ME]
    peers = [g.sample(min(len(g), PEER_SAMPLE), random_state=0)
             for p, g in sub[sub.speaker != ME].groupby("speaker") if len(g) >= MIN_PEER_TURNS]
    return t, pd.concat([mine] + peers)


def judge(args):
    batch, t = args
    cli, model, extra = client("cloud")
    blocks = []
    for r in batch.itertuples():
        prev = t[(t.meeting_id == r.meeting_id) & (t.turn_idx < r.turn_idx)].tail(3)
        ctx = "\n".join(f"  {p.speaker}: {p.text[:400]}" for p in prev.itertuples())
        blocks.append(f"TURN {r.utterance_id}\nCONTEXT:\n{ctx}\n>> {r.speaker}: {r.text}")
    for _ in range(3):
        try:
            res = cli.chat.completions.create(model=model, temperature=0.1, response_format={"type": "json_object"},
                                              messages=[{"role": "user", "content": "\n\n".join(blocks) + "\n\n" + SCHEMA}],
                                              extra_body=extra)
            cost = (res.usage.model_dump().get("cost") or 0) if res.usage else 0
            return parse_labels(res.choices[0].message.content or ""), cost
        except Exception as e:
            print("retry", type(e).__name__, flush=True)
    return [], 0


def rhetorical(t):
    t, sel = select_turns(t)
    out_f = FUSED / "language_turns.parquet"
    done = pd.read_parquet(out_f) if out_f.exists() else pd.DataFrame(columns=["utterance_id"])
    todo = sel[~sel.utterance_id.isin(done.utterance_id)]
    batches = [(todo.iloc[i:i + BATCH], t) for i in range(0, len(todo), BATCH)]
    with ThreadPoolExecutor(4) as pool:
        res = list(pool.map(judge, batches))
    labels = {l.get("id"): l for ls, _ in res for l in ls if isinstance(l, dict)}
    new = todo[["utterance_id", "meeting_id", "date", "turn_idx", "speaker", "text"]].copy()
    lab = pd.DataFrame([{**{k: v for k, v in labels.get(u, {}).items() if k != "id"}, "utterance_id": u} for u in new.utterance_id])
    new = new.merge(lab, on="utterance_id", how="left")
    allt = pd.concat([done, new], ignore_index=True)
    allt.to_parquet(out_f, index=False)
    return allt, sum(c for _, c in res)


def summarise(lt, prof):
    lt = lt.dropna(subset=["clarity"]).copy()
    lt["who"] = np.where(lt.speaker == ME, "me", "team")
    lt["month"] = pd.to_datetime(lt.date).dt.strftime("%Y-%m")
    for c in ["clarity", "concision"]:
        lt[c] = pd.to_numeric(lt[c], errors="coerce")
    dist = lambda col: lt.groupby("who")[col].value_counts(normalize=True).round(3).unstack(fill_value=0).to_dict("index")  # noqa: E731
    me = lt[lt.who == "me"]
    s = {"turns_read": {"me": int((lt.who == "me").sum()), "team": int((lt.who == "team").sum())},
         "clarity_mean": lt.groupby("who").clarity.mean().round(2).to_dict(),
         "concision_mean": lt.groupby("who").concision.mean().round(2).to_dict(),
         "no_clear_point_rate": lt.groupby("who").main_point.apply(lambda s: round(s.isna().mean(), 3)).to_dict(),
         **{k: dist(k) for k in ["framing", "abstraction", "structure", "assertion", "evidence", "reasoning_move",
                                 "connection", "question_type", "fluency", "english", "english_issue"]},
         "me_by_month": me.groupby("month").agg(
             n=("utterance_id", "size"), clarity=("clarity", "mean"), concision=("concision", "mean"),
             point_first=("structure", lambda x: (x == "point_first").mean()),
             meandering=("structure", lambda x: (x == "meandering").mean()),
             mechanism_first=("framing", lambda x: (x == "mechanism_first").mean()),
             assertive=("assertion", lambda x: x.isin(["assertive", "calibrated"]).mean()),
             builds_on=("connection", lambda x: (x == "builds_on").mean()),
             english_affects_clarity=("english", lambda x: (x == "slips_affect_clarity").mean())).round(3).to_dict("index"),
         "team_by_person": lt[lt.who == "team"].groupby("speaker").agg(
             n=("utterance_id", "size"), clarity=("clarity", "mean"), concision=("concision", "mean"),
             point_first=("structure", lambda x: (x == "point_first").mean())).round(3).to_dict("index"),
         "who_me_builds_on": me.builds_on_whom.value_counts().head(8).to_dict(),
         "who_builds_on_me": lt[(lt.who == "team") & (lt.builds_on_whom == ME)].speaker.value_counts().to_dict()}
    allp = prof[prof.month == "all"].set_index("speaker")
    if ME in allp.index:
        cols = [c for c in allp.columns if c.endswith("_per_100w") or c in
                ("mean_sentence_words", "type_token_2000", "jargon_share", "multi_question_turn_rate", "i_we_ratio")]
        team = allp.drop(index=ME)
        team = team[team.words >= 2000]
        s["computed_me_vs_team_median"] = {c: [allp.loc[ME, c], round(float(team[c].median()), 3)] for c in cols}
    (FUSED / "language_summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps({k: s[k] for k in ["clarity_mean", "concision_mean", "no_clear_point_rate", "structure", "framing"]},
                     indent=1, default=str))
    return s


def main(args):
    t = pd.read_parquet(FUSED / "turns.parquet")
    prof = computed_profile(t)
    if "--computed-only" in args:
        print(prof[prof.month == "all"].sort_values("words", ascending=False).head(8).T.to_string())
        return
    lt, cost = rhetorical(t)
    print(f"rhetorical pass cost ${cost:.3f}")
    summarise(lt, prof)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
