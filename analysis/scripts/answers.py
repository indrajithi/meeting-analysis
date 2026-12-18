"""Answer quality: when someone asks the focal speaker a question, do they answer it, first, and at the right length?

Finds question->answer exchanges (a question turn by someone else immediately followed by the focal speaker),
then a language model judges each with the two turns after it, so the asker's reaction is visible.
Also counts filler words per 100 words for every speaker, as a delivery baseline.
Output: work/fused/answers.parquet, answers_summary.json
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import ME, WORK
from llm_label import client, parse_labels

FUSED = WORK / "fused"
BATCH = 8
FILLERS = re.compile(r"\b(basically|actually|like|you know|i mean|sort of|kind of|so yeah|right\?|um+|uh+)\b", re.I)

SCHEMA = f"""For each EXCHANGE, judge {ME}'s answer to the question. Return {{"labels": [ ... ]}}, one object per exchange:
- "id": the exchange id
- "real_question": true if the asker genuinely wanted information or a decision from {ME} (not rhetorical or a check-in)
- "answered": "direct" | "partial" | "neighbouring" (answers a related but different question) | "deflected" | "not_answered"
- "answer_first": true if their first sentence carries the answer (bottom line up front)
- "length_fit": "too_short" | "right" | "too_long"
- "asker_reaction": "satisfied" | "follow_up_same_question" | "confused" | "redirected" | "cut_in" | "moved_on" | "unclear"
- "better_answer": a crisper answer in their voice, max 35 words, or null if the answer was good
Judge only from the text. Return JSON only."""


def exchanges(t):
    t = t.sort_values(["meeting_id", "turn_idx"]).reset_index(drop=True)
    rows = []
    for i in range(len(t) - 1):
        q, a = t.iloc[i], t.iloc[i + 1]
        if q.meeting_id != a.meeting_id or q.speaker == ME or a.speaker != ME:
            continue
        if not ("?" in q.text or q.get("intent") == "ask"):
            continue
        after = t.iloc[i + 2:i + 4]
        after = after[after.meeting_id == q.meeting_id]
        rows.append({"id": a.utterance_id, "meeting_id": q.meeting_id, "date": q.date, "asker": q.speaker,
                     "q_uid": q.utterance_id, "question": q.text, "answer": a.text,
                     "answer_words": len(a.text.split()),
                     "after": "\n".join(f"{r.speaker}: {r.text}" for r in after.itertuples())})
    return pd.DataFrame(rows)


def judge(batch):
    cli, model, extra = client("cloud")
    text = "\n\n".join(f"EXCHANGE {r.id}\nQUESTION ({r.asker}): {r.question}\nANSWER ({ME}): {r.answer}\nAFTER:\n{r.after}"
                       for r in batch.itertuples())
    for _ in range(3):
        try:
            r = cli.chat.completions.create(model=model, temperature=0.1, response_format={"type": "json_object"},
                                            messages=[{"role": "user", "content": text + "\n\n" + SCHEMA}], extra_body=extra)
            cost = (r.usage.model_dump().get("cost") or 0) if r.usage else 0
            return parse_labels(r.choices[0].message.content or ""), cost
        except Exception as e:
            print("retry", type(e).__name__, flush=True)
    return [], 0


def main():
    t = pd.read_parquet(FUSED / "turns.parquet")
    ex = exchanges(t)
    batches = [ex.iloc[i:i + BATCH] for i in range(0, len(ex), BATCH)]
    with ThreadPoolExecutor(4) as pool:
        res = list(pool.map(judge, batches))
    labels = {l.get("id"): l for ls, _ in res for l in ls if isinstance(l, dict)}
    cost = sum(c for _, c in res)
    lab = pd.DataFrame([{**{k: v for k, v in labels.get(i, {}).items() if k != "id"}, "id": i} for i in ex.id])
    out = ex.merge(lab, on="id", how="left")
    out["month"] = pd.to_datetime(out.date).dt.strftime("%Y-%m")
    out.to_parquet(FUSED / "answers.parquet", index=False)

    real = out[out.real_question.fillna(False).astype(bool)]
    fill = t.groupby("speaker").apply(lambda g: 100 * g.text.str.count(FILLERS).sum() / max(g.text.str.split().str.len().sum(), 1))
    summary = {"exchanges": len(out), "real_questions": len(real), "cost_usd": round(cost, 4),
               "answered": real.answered.value_counts(normalize=True).round(3).to_dict(),
               "answer_first_rate": round(float(real.answer_first.astype("boolean").mean()), 3),
               "length_fit": real.length_fit.value_counts(normalize=True).round(3).to_dict(),
               "asker_reaction": real.asker_reaction.value_counts(normalize=True).round(3).to_dict(),
               "by_month": real.groupby("month").agg(
                   n=("id", "size"), direct=("answered", lambda s: round((s == "direct").mean(), 3)),
                   answer_first=("answer_first", lambda s: round(s.astype("boolean").mean(), 3)),
                   too_long=("length_fit", lambda s: round((s == "too_long").mean(), 3)),
                   median_words=("answer_words", "median")).to_dict("index"),
               "by_asker": real.groupby("asker").agg(
                   n=("id", "size"), direct=("answered", lambda s: round((s == "direct").mean(), 3)),
                   too_long=("length_fit", lambda s: round((s == "too_long").mean(), 3))).query("n >= 5").to_dict("index"),
               "fillers_per_100w": fill[fill.index.isin(t.speaker.value_counts().loc[lambda s: s >= 100].index)].round(2).sort_values().to_dict()}
    (FUSED / "answers_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
