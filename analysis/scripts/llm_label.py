"""Stage: per-turn intent, tone, emotion and stance labels from a language model.

Turns are labelled in overlapping windows so each label sees the surrounding exchange.
Only turns in the centre of a window are kept (edges are labelled again by the next window).
Backends: "local" (Ollama) or "cloud" (OpenRouter). Both use the OpenAI-compatible API.

Usage: llm_label.py <meeting_id> <local|cloud> [max_windows]
Output: work/labels_<backend>/<meeting>.parquet, plus a usage/cost line.
"""
import json
import os
import sys
import time

import pandas as pd
from openai import OpenAI

from common import CLOUD_TEXT_LLM, LOCAL_LLM, ME, ME_ALSO, STRONG_TEXT_LLM, WORK, meeting_turns, stage_dir


WINDOW = 30
STRIDE = 20

INTENTS = ["inform", "ask", "clarify", "propose", "decide", "instruct", "agree", "push_back", "defer",
           "commit", "praise", "criticise", "deflect", "reassure", "joke", "backchannel", "other"]
TONES = ["warm", "neutral", "enthusiastic", "assertive", "curt", "defensive", "frustrated", "anxious",
         "sarcastic", "dismissive", "apologetic", "uncertain"]

SYSTEM = f"""You annotate workplace meeting transcripts for a communication-coaching study.
The person being coached is "{ME}"{ME_ALSO}. Be precise and conservative:
label only what the words and the exchange support, and use "unclear" or null instead of guessing.
Return JSON only."""

INSTRUCTIONS = f"""Label every turn listed under TURNS TO LABEL. Use the context turns only to understand them.
For each turn return an object with:
- "id": the turn id exactly as given
- "intent": one of {INTENTS}
- "tone": one of {TONES}
- "emotions": up to 3 objects {{"label": a specific emotion word, "intensity": 0.0-1.0}}; [] if none is evident
- "target": who the turn is mainly addressed to or about (a name, "team", "client", or "none")
- "stance_to_me": integer -2 (hostile) to 2 (supportive) if the turn responds to or is about {ME}, else null
- "my_stance_to_target": integer -2 to 2 if the speaker is {ME} and the turn shows how they regard the target, else null
- "face_threat": true if it challenges someone's competence, status or judgement
- "repair": true if it smooths over or de-escalates an earlier tension
- "evidence": the shortest exact quote (max 15 words) from the turn that supports the labels
- "confidence": 0.0-1.0
Return {{"labels": [ ... ]}} with one object per turn, in order."""


def client(backend: str) -> tuple[OpenAI, str, dict]:
    if backend == "local":
        return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"), LOCAL_LLM, {}
    # "cloud_strong" re-labels a sample with a stronger model to measure label reliability
    model = STRONG_TEXT_LLM if backend == "cloud_strong" else CLOUD_TEXT_LLM
    return (OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"]),
            model,
            # zero-data-retention providers only, and record cost in the response
            {"provider": {"data_collection": "deny", "zdr": True}, "usage": {"include": True}})


def fmt(t) -> str:
    ts = "" if pd.isna(t.start_s) else f"[{int(t.start_s) // 60}:{int(t.start_s) % 60:02d}] "
    return f"{t.utterance_id} | {ts}{t.speaker}: {t.text}"


def label_window(cli, model, extra, ctx_turns, target_turns, meeting_title):
    prompt = (f"MEETING: {meeting_title}\n\nCONTEXT (do not label):\n" + "\n".join(fmt(t) for t in ctx_turns)
              + "\n\nTURNS TO LABEL:\n" + "\n".join(fmt(t) for t in target_turns) + "\n\n" + INSTRUCTIONS)
    r = cli.chat.completions.create(
        model=model, temperature=0.1, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        extra_body=extra or None,
    )
    raw = r.choices[0].message.content or ""
    usage = r.usage.model_dump() if r.usage else {}
    return parse_labels(raw), usage


def parse_labels(raw: str) -> list:
    """Models sometimes wrap the JSON in prose or append text after it; take the first JSON object."""
    try:
        return json.loads(raw).get("labels", [])
    except json.JSONDecodeError:
        start = raw.find("{")
        if start < 0:
            return []
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
        return obj.get("labels", []) if isinstance(obj, dict) else []


def run(meeting_id: str, backend: str = "cloud", max_windows: int | None = None):
    turns = meeting_turns(meeting_id)
    cli, model, extra = client(backend)
    rows, usage_all, t0 = [], [], time.time()
    title = turns.meeting_title.iloc[0]
    # Consecutive blocks of STRIDE turns are labelled, each with PAD context turns on both sides,
    # so every turn is labelled exactly once and always sees the exchange around it.
    pad = (WINDOW - STRIDE) // 2
    all_turns = list(turns.itertuples())
    blocks = list(range(0, len(all_turns), STRIDE))
    if max_windows:
        blocks = blocks[:max_windows]
    for s in blocks:
        target = all_turns[s:s + STRIDE]
        ctx = all_turns[max(0, s - pad):s] + all_turns[s + STRIDE:s + STRIDE + pad]
        for attempt in range(3):  # transient API errors or unparseable output: retry the window
            try:
                labels, usage = label_window(cli, model, extra, ctx, target, title)
                break
            except Exception as e:
                print(f"window {s}: attempt {attempt + 1} failed ({type(e).__name__})", flush=True)
                labels, usage = [], {}
                time.sleep(5)
        usage_all.append(usage)
        got = {l.get("id"): l for l in labels if isinstance(l, dict)}
        for t in target:
            l = got.get(t.utterance_id, {})
            rows.append({"utterance_id": t.utterance_id, "speaker": t.speaker, "text": t.text,
                         "labelled": bool(l), **{k: v for k, v in l.items() if k != "id"}})
        print(f"window {s:4d}: {sum(1 for t in target if t.utterance_id in got)}/{len(target)} labelled", flush=True)

    df = pd.DataFrame(rows)
    df["emotions"] = df.get("emotions", pd.Series(dtype=object)).apply(lambda x: json.dumps(x) if x is not None else None)
    out = stage_dir(f"labels_{backend}") / f"{meeting_id}.parquet"
    df.to_parquet(out, index=False)

    tok_in = sum(u.get("prompt_tokens", 0) or 0 for u in usage_all)
    tok_out = sum(u.get("completion_tokens", 0) or 0 for u in usage_all)
    cost = sum(u.get("cost", 0) or 0 for u in usage_all)
    print(json.dumps({"meeting": meeting_id, "backend": backend, "model": model, "turns": len(df),
                      "labelled": int(df.labelled.sum()), "seconds": round(time.time() - t0, 1),
                      "tokens_in": tok_in, "tokens_out": tok_out, "cost_usd": round(cost, 5)}, indent=2))
    show = [c for c in ["speaker", "intent", "tone", "stance_to_me", "evidence"] if c in df.columns]
    print(df[show].head(12).to_string(max_colwidth=60))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cloud",
        int(sys.argv[3]) if len(sys.argv) > 3 else None)
