"""Idea uptake and interaction-network evolution.

1. Idea uptake (semantic, bge-m3 embeddings):
   For every substantive turn (>= MIN_WORDS words) we ask: is it echoed later by *other* people,
   either later in the same meeting or in meetings over the following UPTAKE_DAYS days?
   Echo = cosine similarity >= ECHO_SIM with a later turn by a different speaker. Comparing your
   uptake rate with everyone else's shows whether your ideas travel, independent of how turns were labelled.
2. Interaction network per month:
   Directed edges "A responds to B" (A speaks right after B), weighted by count, with interruptions
   and mean stance attached. Per person and month: weighted in/out degree, PageRank centrality and
   reciprocity with you, so position in the team can be followed over time.

Outputs (work/fused/): uptake_turns.parquet, uptake_summary.json, network_edges.parquet,
network_positions.parquet.
"""
import json

import networkx as nx
import numpy as np
import pandas as pd

from common import ME, WORK

FUSED = WORK / "fused"
MIN_WORDS = 15
ECHO_SIM = 0.72
UPTAKE_DAYS = 14
EMBED_MODEL = "BAAI/bge-m3"


def embed(texts):
    from sentence_transformers import SentenceTransformer
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(EMBED_MODEL, device=dev)
    model.max_seq_length = 512  # long monologue turns otherwise exhaust GPU attention memory
    return model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=True,
                        convert_to_numpy=True).astype(np.float32)


def uptake(t):
    s = t[t.text.str.split().str.len() >= MIN_WORDS].copy().reset_index(drop=True)
    s["date"] = pd.to_datetime(s.date)
    E = embed(s.text.tolist())
    np.save(FUSED / "turn_embeddings.npy", E)
    s[["utterance_id"]].to_parquet(FUSED / "turn_embeddings_index.parquet", index=False)

    meeting_order = {m: i for i, m in enumerate(s.sort_values(["date", "meeting_id"]).meeting_id.unique())}
    s["morder"] = s.meeting_id.map(meeting_order)
    rows = []
    for i, r in s.iterrows():
        later = ((s.meeting_id == r.meeting_id) & (s.turn_idx > r.turn_idx)) | \
                ((s.morder > r.morder) & (s.date <= r.date + pd.Timedelta(days=UPTAKE_DAYS)))
        cand = s[later & (s.speaker != r.speaker)]
        if cand.empty:
            continue
        sims = E[cand.index] @ E[i]
        hit = sims >= ECHO_SIM
        best = int(np.argmax(sims))
        rows.append({"utterance_id": r.utterance_id, "meeting_id": r.meeting_id, "date": r.date,
                     "speaker": r.speaker, "turn_idx": r.turn_idx, "words": len(r.text.split()),
                     "echoed": bool(hit.any()),
                     "echo_same_meeting": bool((hit & (cand.meeting_id == r.meeting_id).to_numpy()).any()),
                     "echo_later_meeting": bool((hit & (cand.meeting_id != r.meeting_id).to_numpy()).any()),
                     "n_echoes": int(hit.sum()), "echo_speakers": sorted(set(cand.speaker[hit])),
                     "best_sim": float(sims[best]), "best_echo_uid": cand.utterance_id.iloc[best],
                     "best_echo_speaker": cand.speaker.iloc[best]})
    u = pd.DataFrame(rows)
    u.to_parquet(FUSED / "uptake_turns.parquet", index=False)

    def rate(d):
        return {"turns": len(d), "echoed_rate": round(d.echoed.mean(), 3),
                "later_meeting_rate": round(d.echo_later_meeting.mean(), 3)}
    summary = {"by_speaker": {p: rate(d) for p, d in u.groupby("speaker") if len(d) >= 30}}
    me = u[u.speaker == ME].copy()
    me["month"] = pd.to_datetime(me.date).dt.strftime("%Y-%m")
    summary["me_by_month"] = {m: rate(d) for m, d in me.groupby("month")}
    summary["me_who_echoes"] = pd.Series([p for ps in me.echo_speakers for p in ps]).value_counts().to_dict()
    summary["params"] = {"min_words": MIN_WORDS, "echo_sim": ECHO_SIM, "uptake_days": UPTAKE_DAYS, "model": EMBED_MODEL}
    (FUSED / "uptake_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ["me_by_month", "me_who_echoes"]}, indent=1, default=str))


def network(t):
    t = t.sort_values(["meeting_id", "turn_idx"]).copy()
    t["prev_speaker"] = t.groupby("meeting_id").speaker.shift()
    t["month"] = pd.to_datetime(t.date).dt.strftime("%Y-%m")
    e = t[t.prev_speaker.notna() & (t.speaker != t.prev_speaker)]
    stance = pd.to_numeric(e.get("stance_to_me"), errors="coerce") if "stance_to_me" in e else np.nan
    e = e.assign(stance=stance)
    edges = (e.groupby(["month", "speaker", "prev_speaker"])
               .agg(responses=("utterance_id", "size"), stance_mean=("stance", "mean")).reset_index()
               .rename(columns={"speaker": "source", "prev_speaker": "target"}))
    ints = []
    for f in (WORK / "behaviour").glob("*.interruptions.parquet"):
        d = pd.read_parquet(f)
        if len(d):
            d["meeting_id"] = f.name.replace(".interruptions.parquet", "")
            ints.append(d)
    if ints:
        iv = pd.concat(ints)
        dates = t.drop_duplicates("meeting_id").set_index("meeting_id").date
        iv["month"] = pd.to_datetime(iv.meeting_id.map(dates)).dt.strftime("%Y-%m")
        cols = [c for c in iv.columns if c in ("interrupter", "by")] + [c for c in iv.columns if c in ("interrupted", "victim")]
        if len(cols) >= 2:
            ic = iv.groupby(["month", cols[0], cols[1]]).size().rename("interruptions").reset_index()
            ic.columns = ["month", "source", "target", "interruptions"]
            edges = edges.merge(ic, on=["month", "source", "target"], how="outer")
    edges["responses"] = edges.responses.fillna(0)
    edges.to_parquet(FUSED / "network_edges.parquet", index=False)

    pos = []
    for month, d in edges[edges.responses > 0].groupby("month"):
        G = nx.DiGraph()
        for r in d.itertuples():
            G.add_edge(r.source, r.target, weight=r.responses)
        pr = nx.pagerank(G, weight="weight")
        total = d.responses.sum()
        n = G.number_of_nodes()  # teams grew over time: compare with an equal split among this month's people
        for p in G.nodes:
            to_me = G[p][ME]["weight"] if G.has_edge(p, ME) else 0
            from_me = G[ME][p]["weight"] if G.has_edge(ME, p) else 0
            pos.append({"month": month, "person": p, "people": n, "pagerank": round(pr[p], 4),
                        "pagerank_vs_fair": round(pr[p] * n, 3),
                        "exchange_vs_fair": round((G.in_degree(p, weight="weight") + G.out_degree(p, weight="weight"))
                                                  / total / (2 / n), 3),
                        "in_share": round(G.in_degree(p, weight="weight") / total, 4),
                        "out_share": round(G.out_degree(p, weight="weight") / total, 4),
                        "responds_to_me": to_me, "i_respond_to": from_me})
    pos = pd.DataFrame(pos)
    pos.to_parquet(FUSED / "network_positions.parquet", index=False)
    print(pos[pos.person == ME].to_string(index=False))


if __name__ == "__main__":
    turns = pd.read_parquet(FUSED / "turns.parquet")
    network(turns)
    uptake(turns)
