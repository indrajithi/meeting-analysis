"""Relational dynamics: complex interpersonal patterns between the focal speaker and each person, per meeting, both directions.

A per-turn label sees one moment; respect, resentment, deliberate shutting-down or growing trust only show
across an exchange. So a strong model reads each whole meeting (voice-corrected speakers) and scores a fixed
taxonomy of relational constructs for every directed pair involving the focal speaker, with turn ids as evidence,
and lists the specific relational acts behind the scores. Scores across meetings give each relationship's
evolution per construct.

Usage: relational.py                 all meetings (4 parallel), then aggregate
       relational.py <meeting_id>    one meeting
       relational.py --aggregate     only rebuild the evolution tables
Outputs: work/relational/<meeting>.json, work/fused/relational_scores.parquet, relational_acts.parquet,
         relational_monthly.parquet
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import CONFIG, EXCLUDED, ME, ME_ALSO, STRONG_TEXT_LLM, WORK, stage_dir
from llm_label import client

FUSED = WORK / "fused"
OUT = stage_dir("relational")
DUPLICATES = set(CONFIG.get("meetings", {}).get("duplicates", []))

# The taxonomy was derived from this corpus, not taken off the shelf: the analysts' ~90 complex-emotion readings
# were mostly "felt X, expressed as Y"; uncertainty and concern were the most frequent emotions; and the
# recurring sequences were correction->repair, challenge->concession or persistence, idea->uptake (with or
# without credit), explanation->lost the room->reframed by someone else, and concern->soothed.
# Three layers follow from that.

# Layer 1. Directed stances: "from" person toward "to" person in this meeting, 0-3 (null = no basis).
# Families follow the interpersonal circumplex (affiliation, power), face/politeness theory, recognition,
# and conflict-escalation markers (criticism, contempt, defensiveness, stonewalling).
STANCES = {
    "regard.respect": "gives the other's views and competence real weight",
    "regard.trust": "relies on the other, delegates, takes their word without checking",
    "regard.recognition": "praise, thanks, or credit given by name",
    "regard.voice_invited": "asks for the other's view, brings them into the discussion",
    "regard.engagement": "engages with the other's actual reasoning rather than talking past it",
    "affiliation.warmth": "friendliness, rapport, personal affinity",
    "affiliation.playful_teasing": "affectionate joking or teasing aimed at the other",
    "affiliation.protectiveness": "shields, defends or advocates for the other in front of others",
    "affiliation.mentoring": "coaches or teaches how to work, think or present",
    "affiliation.repair": "apologises, softens or restores the relationship after friction",
    "power.direction": "assigns work, sets the other's priorities, decides for them",
    "power.supervision": "checks the other's understanding or progress ('you're clear then?')",
    "power.casting": "positions the other in a role (bridge, executor, junior, pair) without asking",
    "power.deference": "yields, seeks permission or approval, accepts the other's framing",
    "power.influence": "moves the other: they adopt this person's idea, framing or decision",
    "friction.challenge": "task-focused pushback or testing of the other's reasoning",
    "friction.public_correction": "corrects the other in front of the group",
    "friction.reframing_over": "restates the other's point in their own terms, taking over its framing",
    "friction.dismissal": "brushes off, ignores or minimises the other's points",
    "friction.silencing": "deliberately cuts off, closes the topic or stops the other speaking",
    "friction.condescension": "patronising or talking down",
    "friction.minimising_comfort": "reassurance ('don't worry') that also discounts the concern",
    "affect.impatience": "impatience or exasperation with the other",
    "affect.anger": "overt anger or sharpness",
    "affect.resentment": "lingering grievance, past slights revisited, passive aggression",
    "affect.contempt": "scorn, mockery or sarcasm at the other's expense",
    "guard.defensiveness": "protects self or own work against the other's critique",
    "guard.withdrawal": "goes quiet, gives minimal or evasive answers, disengages from the other",
    "guard.rivalry": "competes for credit, airtime or ownership; claims shared work",
}

# Layer 2. Inner states: what a person seems to feel, and the form it takes on the surface.
FEELINGS = ["anxiety_stakes", "anxiety_credibility", "uncertainty", "frustration", "impatience", "pride",
            "wounded_pride", "under_recognition", "eagerness_to_please", "conviction", "enthusiasm",
            "fatigue", "guilt", "relief", "embarrassment", "resentment", "protectiveness", "ambition"]
EXPRESSED_AS = ["direct", "principle_or_rigour", "process_request", "risk_framing", "humour", "deference",
                "persistence", "over_explaining", "brevity_or_topic_change", "silence", "disclosure_to_peer",
                "complaint_about_third_party"]

# Layer 3. Interaction sequences involving the focal speaker, each with how it ended.
SEQUENCES = {
    "correction": ["accepted", "repaired_by_corrector", "contested", "unresolved"],
    "challenge": ["me_conceded", "other_conceded", "me_persisted", "integrated", "dropped"],
    "idea_offered": ["adopted_with_credit", "adopted_without_credit", "reframed_and_adopted", "deferred", "ignored", "rejected"],
    "explanation": ["landed", "lost_the_room", "reframed_by_other", "cut_short"],
    "concern_raised": ["acted_on", "soothed_away", "dismissed", "escalated"],
    "request_or_ask": ["granted", "negotiated", "declined", "ignored"],
    "praise_given": ["acknowledged", "deflected", "built_on"],
}

# How the focal speaker handles each sequence: the coaching question is which responses work, for which trigger,
# and whether their repertoire changes over time.
MY_RESPONSES = ["accept_and_adapt", "clarify_question", "justify_with_detail", "concede", "persist_with_evidence",
                   "reframe_to_shared_goal", "offer_alternative", "summarise_crisply", "deflect_or_change_topic",
                   "humour", "withdraw_or_go_quiet", "escalate_or_sharpen", "seek_permission", "apologise",
                   "thank_or_acknowledge", "commit_to_action", "over_explain"]
EFFECT = ["helped", "neutral", "hurt"]

STANCE_FAMILIES = sorted({k.split(".")[0] for k in STANCES})

SYSTEM = f"""You are an expert in organisational psychology and conversation analysis, annotating a workplace
meeting for a private communication-coaching study of "{ME}"{ME_ALSO}.
Read the whole meeting. Judge relationships from what is said, how others respond, and what is pointedly
not said. Be precise and conservative: score only what the exchange supports, cite turn numbers (the integer after #), and prefer
null to guessing. Strong negative stances (anger, contempt, resentment, silencing) need clear evidence.
Return JSON only."""

INSTRUCTIONS = """Return JSON:
{
 "stances": [  // one entry per DIRECTED pair where one side is {me} and the other spoke at least 3 turns:
               // {me} -> person AND person -> {me}
   {"from": name, "to": name,
    "scores": {stance: 0-3 or null},   // every stance below; 0 = absent though there was a chance; null = no basis
    "evidence": {stance: [turn numbers]},  // for every score >= 2, up to 3 turn numbers
    "summary": "one sentence: how 'from' treats 'to' in this meeting"}
 ],
 "inner_states": [  // up to 8, for {me} and for people interacting with them
   {"who": name, "feels": one of FEELINGS, "expressed_as": one of EXPRESSED_AS, "turns": [turn numbers],
    "intensity": 1-3, "toward": name or "task" or "client",
    "reading": "max 25 words: what is felt beneath what is said"}
 ],
 "sequences": [  // every clear sequence involving {me}, in order
   {"type": one of SEQUENCE TYPES, "initiator": name, "responder": name, "turn_start": turn number, "turn_end": turn number,
    "outcome": one of that type's outcomes,
    "my_response": up to 2 of MY_RESPONSES (how {me} handled it, whether they initiated or responded),
    "my_response_turns": [turn numbers],
    "effect": one of EFFECT (did their handling help their standing, the relationship and the outcome?),
    "better_move": "max 20 words: what would have worked better, or null if it was handled well",
    "note": "max 20 words"}
 ],
 "climate": {"psychological_safety": 0-3, "tension": 0-3,
             "power_structure": "one sentence: who holds sway and how",
             "my_position": "one sentence: where {me} stands in this meeting"}
}
STANCES (from-person toward to-person):
{stances}
FEELINGS: {feelings}
EXPRESSED_AS: {expressed}
SEQUENCE TYPES and their outcomes:
{sequences}
MY_RESPONSES: {responses}
EFFECT: helped, neutral, hurt"""


def fmt(t):
    # turn ids are plain integers: models copy them reliably, and they map back to (meeting, turn_idx)
    ts = "" if pd.isna(t.start_s) else f" [{int(t.start_s) // 60}:{int(t.start_s) % 60:02d}]"
    return f"#{int(t.turn_idx)}{ts} {t.speaker}: {t.text}"


def run(mid, turns):
    out = OUT / f"{mid}.json"
    if out.exists():
        return 0.0
    g = turns[turns.meeting_id == mid].sort_values("turn_idx")
    if g.is_me.sum() < 5:  # too little of the focal speaker in this meeting to judge relationships
        return 0.0
    cli, model, extra = client("cloud_strong")
    prompt = (f"MEETING: {g.meeting_title.iloc[0]} ({g.date.iloc[0]})\n\nTRANSCRIPT:\n" +
              "\n".join(fmt(t) for t in g.itertuples()) + "\n\n" +
              INSTRUCTIONS.replace("{me}", ME)
              .replace("{stances}", "\n".join(f"- {k}: {v}" for k, v in STANCES.items()))
              .replace("{responses}", ", ".join(MY_RESPONSES)).replace("{feelings}", ", ".join(FEELINGS)).replace("{expressed}", ", ".join(EXPRESSED_AS))
              .replace("{sequences}", "\n".join(f"- {k}: {', '.join(v)}" for k, v in SEQUENCES.items())))
    t0 = time.time()
    for attempt in range(3):
        try:
            r = cli.chat.completions.create(
                model=model, temperature=0.1, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                extra_body=extra)
            raw = r.choices[0].message.content or ""
            start = raw.find("{")
            data, _ = json.JSONDecoder().raw_decode(raw[start:])
            break
        except Exception as e:
            print(f"{mid}: attempt {attempt + 1} failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
            time.sleep(10)
    else:
        return 0.0
    ids = set(int(x) for x in g.turn_idx)

    def norm_id(x):
        try:
            return int(str(x).lstrip("#T").split("|")[0].strip())
        except ValueError:
            return x
    refs = [q.get(k) for q in data.get("sequences", []) for k in ("turn_start", "turn_end")]
    refs += [i for q in data.get("sequences", []) for i in q.get("my_response_turns") or []]
    refs += [i for q in data.get("inner_states", []) for i in q.get("turns") or []]
    refs += [i for p in data.get("stances", []) for v in (p.get("evidence") or {}).values() for i in v or []]
    bad = [i for i in refs if norm_id(i) not in ids]
    cost = (r.usage.model_dump().get("cost") or 0) if r.usage else 0
    data["_meta"] = {"meeting_id": mid, "date": str(g.date.iloc[0]), "model": model, "cost_usd": cost,
                     "seconds": round(time.time() - t0, 1), "invalid_turn_refs": bad}
    out.write_text(json.dumps(data, indent=1))
    print(f"{mid}: {len(data.get('stances', []))} stances, {len(data.get('inner_states', []))} states, "
          f"{len(data.get('sequences', []))} sequences, "
          f"{len(bad)} invalid refs, ${cost:.4f}, {time.time() - t0:.0f}s", flush=True)
    return cost


def as_list(x):
    """Responses arrive as a JSON list, a bare label, a comma list or a real list depending on the model's output."""
    if isinstance(x, (list, tuple)): return [str(v).strip() for v in x if v]
    if not isinstance(x, str) or not x.strip(): return []
    try:
        v = json.loads(x)
        return as_list(v) if isinstance(v, list) else [str(v)]
    except json.JSONDecodeError:
        return [t.strip() for t in x.split(",") if t.strip()]


def aggregate():
    st, inner, seq, clim = [], [], [], []
    for f in sorted(OUT.glob("*.json")):
        d = json.loads(f.read_text())
        m = d["_meta"]
        base = {"meeting_id": m["meeting_id"], "date": m["date"]}
        for p in d.get("stances", []):
            for c, v in (p.get("scores") or {}).items():
                if c in STANCES and isinstance(v, (int, float)):
                    st.append({**base, "from": p.get("from"), "to": p.get("to"), "stance": c, "score": float(v),
                               "evidence": json.dumps((p.get("evidence") or {}).get(c, [])), "summary": p.get("summary")})
        inner += [{**base, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in x.items()}} for x in d.get("inner_states", [])]
        seq += [{**base, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in x.items()}}
                for x in d.get("sequences", [])]
        clim.append({**base, **(d.get("climate") or {})})
    s = pd.DataFrame(st)
    s["month"] = pd.to_datetime(s.date).dt.strftime("%Y-%m")
    s["direction"] = s["from"].eq(ME).map({True: "me_to_them", False: "them_to_me"})
    s["person"] = s["to"].where(s["from"].eq(ME), s["from"])
    s["family"] = s.stance.str.split(".").str[0]
    s.to_parquet(FUSED / "relational_stances.parquet", index=False)
    s.groupby(["person", "direction", "family", "stance", "month"]).score.agg(["mean", "size"]).reset_index() \
        .to_parquet(FUSED / "relational_monthly.parquet", index=False)
    pd.DataFrame(inner).to_parquet(FUSED / "relational_inner_states.parquet", index=False)
    q = pd.DataFrame(seq)
    q.to_parquet(FUSED / "relational_sequences.parquet", index=False)
    pd.DataFrame(clim).to_parquet(FUSED / "relational_climate.parquet", index=False)
    print(f"stance scores {len(s)}, inner states {len(inner)}, sequences {len(q)}, people {s.person.nunique()}")
    if len(q):  # the patterns that matter most for coaching: how the focal speaker's sequences end, by month
        q["month"] = pd.to_datetime(q.date).dt.strftime("%Y-%m")
        print(q.groupby(["type", "outcome"]).size().unstack(fill_value=0).to_string())
        # the focal speaker's coping repertoire: response x trigger x month, with how often each response helped
        r = q.assign(response=q.my_response.apply(as_list)).explode("response")
        r = r[r.response.notna()]
        rep = r.groupby(["type", "response", "month"]).agg(n=("effect", "size"),
                                                            helped=("effect", lambda e: (e == "helped").mean()),
                                                            hurt=("effect", lambda e: (e == "hurt").mean())).reset_index()
        rep.to_parquet(FUSED / "my_repertoire.parquet", index=False)
        print(r.groupby("response").effect.value_counts().unstack(fill_value=0).to_string())


def main(args):
    if args == ["--aggregate"]:
        return aggregate()
    turns = pd.read_parquet(FUSED / "turns.parquet")
    turns = turns[~turns.meeting_id.isin(EXCLUDED | DUPLICATES)]
    mids = args or sorted(turns.meeting_id.unique())
    with ThreadPoolExecutor(6) as ex:
        total = sum(ex.map(lambda m: run(m, turns), mids))
    print(f"relational pass cost ${total:.3f}")
    aggregate()


if __name__ == "__main__":
    main(sys.argv[1:])
