"""Build the final local HTML report with playable evidence clips.

Inputs:
  work/findings.json         narrative written after reviewing every layer (evidence = meeting + turn)
  work/fused/*.parquet       metrics, relationships, moments
  work/fused/top_moments.parquet + work/audio_check/*.json   strong-model audio readings
Output:
  report/index.html and report/clips/*.mp3 (relative links, open the HTML locally)
"""
import html
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from common import ANALYSIS, ME, MEETINGS, WORK, stage_dir

OUT = ANALYSIS / "report"
CLIPS = OUT / "clips"
FUSED = WORK / "fused"
MAX_CLIP_S = 45
esc = lambda s: html.escape(str(s if s is not None else ""))  # noqa: E731

U = pd.read_parquet(WORK / "fused" / "turns.parquet")
BY_MEETING_TURN = {(r.meeting_id, int(r.turn_idx)): r for r in U.itertuples()}


def who_said(r):
    """Transcript label first; the voice matcher's label is shown when it disagrees, so the reader can judge by ear."""
    tx = r.speaker_transcript if isinstance(r.speaker_transcript, str) and r.speaker_transcript else r.speaker
    return tx if tx == r.speaker else f"{tx} (voice match: {r.speaker.split()[0]})"


# ---------- evidence ----------
def short_meeting(mid):
    return re.sub(r"^(\d{4})-(\d{2})-(\d{2}) ", lambda m: f"{int(m.group(3))} {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][int(m.group(2))-1]} · ", mid)


def cut_clip(mid, start, end, name):
    CLIPS.mkdir(parents=True, exist_ok=True)
    out = CLIPS / f"{name}.mp3"
    if not out.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{max(0, start):.1f}", "-to", f"{end:.1f}",
                        "-i", str(MEETINGS / mid / "audio.mp3"), "-ac", "1", "-ar", "22050", "-c:a", "libmp3lame", "-b:a", "48k", str(out)],
                       check=True)
    return f"clips/{out.name}"


def evidence_html(ev):
    """ev: {meeting_id, turn, [turn_end], [note]} -> quote, speaker, clip and source link."""
    mid, t0 = ev["meeting_id"], int(ev["turn"])
    t1 = int(ev.get("turn_end", t0))
    r0, r1 = BY_MEETING_TURN.get((mid, t0)), BY_MEETING_TURN.get((mid, t1))
    if r0 is None:
        return f'<div class="ev missing">Evidence not found: {esc(mid)} turn {t0}</div>'
    quote = " … ".join(BY_MEETING_TURN[(mid, t)].text for t in range(t0, t1 + 1) if (mid, t) in BY_MEETING_TURN)
    if len(quote) > 420:
        quote = quote[:420].rsplit(" ", 1)[0] + " …"
    audio = ""
    if pd.notna(r0.start_s):
        end = float(r1.end_s) if r1 is not None and pd.notna(r1.end_s) else float(r0.end_s)
        start = float(r0.start_s) - 2
        end = min(end + 2, start + MAX_CLIP_S)
        src = cut_clip(mid, start, end, f"{r0.utterance_id}-{t1:04d}")
        audio = f'<audio controls preload="none" src="{src}"></audio>'
    who = ", ".join(dict.fromkeys(who_said(BY_MEETING_TURN[(mid, t)]) for t in range(t0, t1 + 1) if (mid, t) in BY_MEETING_TURN))
    note = f'<p class="note">{esc(ev["note"])}</p>' if ev.get("note") else ""
    return (f'<figure class="ev"><blockquote>“{esc(quote)}”</blockquote>'
            f'<figcaption><b>{esc(who)}</b> · {esc(short_meeting(mid))} · turn {t0}{"–" + str(t1) if t1 != t0 else ""}'
            f' · <a href="{esc(r0.fathom_url)}">recording</a></figcaption>{audio}{note}</figure>')


def evidence_block(evs, label="Evidence"):
    if not evs:
        return ""
    return f'<details class="evs"><summary>{label} ({len(evs)})</summary>' + "".join(evidence_html(e) for e in evs) + "</details>"


# ---------- charts ----------
def series_svg(df, col, title, fmt="{:.2f}", higher="", cps=None, w=360, h=120):
    d = df[["date", col, "meeting_type"]].dropna()
    if d.empty:
        return ""
    dates = pd.to_datetime(d.date)
    x0, x1 = dates.min(), dates.max()
    span = max((x1 - x0).days, 1)
    lo, hi = float(d[col].min()), float(d[col].max())
    if hi == lo:
        hi = lo + 1
    px = lambda t: 30 + (t - x0).days / span * (w - 40)  # noqa: E731
    py = lambda v: 12 + (1 - (v - lo) / (hi - lo)) * (h - 34)  # noqa: E731
    pts = [(px(t), py(v), v, ty) for t, v, ty in zip(dates, d[col], d.meeting_type)]
    trend = d[col].rolling(4, min_periods=1).mean()
    path = " ".join(f"{'M' if i == 0 else 'L'}{px(t):.1f},{py(v):.1f}" for i, (t, v) in enumerate(zip(dates, trend)))
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" class="t-{esc(ty)}"><title>{fmt.format(v)}</title></circle>' for x, y, v, ty in pts)
    marks = ""
    for cp in cps or []:
        t = pd.to_datetime(cp["date"])
        marks += f'<line x1="{px(t):.1f}" x2="{px(t):.1f}" y1="8" y2="{h-20}" class="cp"/>'
    months = ""
    for m in pd.date_range(x0.normalize().replace(day=1), x1, freq="MS"):
        if m >= x0:
            months += f'<text x="{px(m):.1f}" y="{h-4}" class="ax">{m.strftime("%b")}</text>'
    return (f'<figure class="chart"><figcaption><b>{esc(title)}</b> <span>{esc(higher)}</span></figcaption>'
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)} by meeting">'
            f'<text x="2" y="{py(hi)+4:.1f}" class="ax">{fmt.format(hi)}</text><text x="2" y="{py(lo)+4:.1f}" class="ax">{fmt.format(lo)}</text>'
            f'{marks}<path d="{path}" class="trend"/>{dots}{months}</svg></figure>')


def bar_rows(items, maxv=None, fmt="{:.2f}", signed=False):
    maxv = maxv or max(abs(v) for _, v in items) or 1
    rows = []
    for label, v in items:
        if signed:
            wpct = abs(v) / maxv * 50
            bar = (f'<div class="bar signed"><i class="{"neg" if v < 0 else "pos"}" style="'
                   f'{"right:50%" if v < 0 else "left:50%"};width:{wpct:.1f}%"></i></div>')
        else:
            bar = f'<div class="bar"><i style="width:{abs(v)/maxv*100:.1f}%"></i></div>'
        rows.append(f'<div class="row"><span>{esc(label)}</span>{bar}<em>{fmt.format(v)}</em></div>')
    return '<div class="rows">' + "".join(rows) + "</div>"


def weekly_svg(e, metric, title, fmt="{:.2f}", note="", spans=(), ref=None, w=360, h=130, big=False):
    """Weekly rolling-window series with its resampling band; thin windows are faded, phases shaded."""
    d = e[e.metric == metric].sort_values("week_end")
    if d.empty:
        return ""
    if big:
        w, h = 760, 220
    dates = pd.to_datetime(d.week_end)
    x0, x1 = dates.min() - pd.Timedelta(days=7), dates.max() + pd.Timedelta(days=4)
    span = max((x1 - x0).days, 1)
    vals = pd.concat([d.value, d.lo, d.hi] + ([pd.Series([ref])] if ref is not None else [])).dropna()
    lo, hi = float(vals.min()), float(vals.max())
    if hi == lo:
        hi = lo + 1
    px = lambda t: 34 + (t - x0).days / span * (w - 44)  # noqa: E731
    py = lambda v: 10 + (1 - (v - lo) / (hi - lo)) * (h - 32)  # noqa: E731
    shade = "".join(f'<rect x="{px(pd.Timestamp(a)):.1f}" y="6" width="{max(px(pd.Timestamp(b)) - px(pd.Timestamp(a)), 2):.1f}" '
                    f'height="{h-26}" class="ph{i % 2}"/>' for i, (a, b) in enumerate(spans))
    # band and line are broken where windows are missing (the October gap) instead of drawn across it
    segs, cur, prev = [], [], None
    for t, r in zip(dates, d.itertuples()):
        if prev is not None and (t - prev).days > 8:
            segs.append(cur); cur = []
        cur.append((t, r)); prev = t
    segs.append(cur)
    band = line = ""
    for sg in segs:
        sgb = [(t, r) for t, r in sg if pd.notna(r.lo) and pd.notna(r.hi)]
        if len(sgb) > 1:
            up = " ".join(f"{px(t):.1f},{py(r.hi):.1f}" for t, r in sgb)
            dn = " ".join(f"{px(t):.1f},{py(r.lo):.1f}" for t, r in reversed(sgb))
            band += f'<polygon points="{up} {dn}" class="band90"/>'
        if len(sg) > 1:
            line += '<path class="trend" d="' + " ".join(f"{'M' if i == 0 else 'L'}{px(t):.1f},{py(r.value):.1f}" for i, (t, r) in enumerate(sg)) + '"/>'
    dots = "".join(f'<circle cx="{px(t):.1f}" cy="{py(r.value):.1f}" r="{3.6 if big else 3}" class="{"thin" if r.thin else "full"}">'
                   f'<title>week to {t:%d %b}: {fmt.format(r.value)} ({int(r.meetings)} meeting{"s" if r.meetings != 1 else ""})</title></circle>'
                   for t, r in zip(dates, d.itertuples()))
    refl = f'<line x1="34" x2="{w-10}" y1="{py(ref):.1f}" y2="{py(ref):.1f}" class="ref"/>' if ref is not None else ""
    months = "".join(f'<text x="{px(m):.1f}" y="{h-6}" class="ax">{m:%b}</text>' for m in pd.date_range(x0, x1, freq="MS"))
    return (f'<figure class="chart{" big" if big else ""}"><figcaption><b>{esc(title)}</b> <span>{esc(note)}</span></figcaption>'
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}, weekly">{shade}'
            f'<text x="2" y="{py(hi)+4:.1f}" class="ax">{fmt.format(hi)}</text><text x="2" y="{py(lo)+4:.1f}" class="ax">{fmt.format(lo)}</text>'
            f'{refl}{band}{line}{dots}{months}</svg></figure>')


def heat_cell(v, vmax=3.0, red=False):
    if v is None or pd.isna(v):
        return '<td class="na">·</td>'
    a = min(abs(v) / vmax, 1) * 0.85 + 0.08
    col = "230,58,15" if red else "13,118,128"
    return f'<td style="background:rgba({col},{a:.2f})" title="{v:.2f}">{v:.1f}</td>'


def relationship_heatmap():
    s = pd.read_parquet(FUSED / "relational_stances.parquet")
    s = s[s.direction == "them_to_me"]
    people = s.person.value_counts().loc[lambda x: x >= 40].index.tolist()
    fams = ["regard", "affiliation", "power", "friction", "affect"]
    months = sorted(s.month.unique())
    head = "<tr><th></th>" + "".join(f'<th colspan="{len(months)}">{f}</th>' for f in fams) + "</tr>"
    head += "<tr><th></th>" + "".join(f"<th>{pd.Timestamp(m + '-01'):%b}</th>" for _ in fams for m in months) + "</tr>"
    rows = ""
    for p in people:
        g = s[s.person == p]
        cells = ""
        for f in fams:
            for m in months:
                x = g[(g.family == f) & (g.month == m)].score
                cells += heat_cell(x.mean() if len(x) else None, red=f in ("friction", "affect"))
        rows += f"<tr><th>{esc(p.split()[0])}</th>{cells}</tr>"
    return (f'<div class="heat"><table>{head}{rows}</table></div><p class="small muted">Mean stance score toward you (0 = absent, 3 = strong), '
            'by family and month, from the whole-meeting relational reading. Teal: regard, affiliation, power. Vermilion: friction and hostile affect. '
            'Affect (anger, resentment, contempt) is empty or zero throughout. October has no meetings with you.</p>')


def handling_chart():
    q = pd.read_parquet(FUSED / "relational_sequences.parquet")
    resp = q.assign(r=q.my_response.astype(str).str.split(r"[,\[\]\"' ]+")).explode("r")
    resp = resp[resp.r.str.len() > 2]
    t = resp.groupby("r").effect.value_counts().unstack(fill_value=0)
    t = t.assign(n=t.sum(1)).loc[lambda x: x.n >= 4].sort_values("n", ascending=False)
    rows = ""
    mx = t.n.max()
    for r, x in t.iterrows():
        hp, nu, hu = (int(x.get(k, 0)) for k in ("helped", "neutral", "hurt"))
        rows += (f'<div class="row3"><span>{esc(r.replace("_", " "))}</span><div class="stk">'
                 f'<i class="h" style="width:{hp/mx*100:.1f}%"></i><i class="nu" style="width:{nu/mx*100:.1f}%"></i>'
                 f'<i class="x" style="width:{hu/mx*100:.1f}%"></i></div><em>{hp} / {nu} / {hu}</em></div>')
    return (f'<div class="rows">{rows}</div><p class="small muted"><i class="sw2 h"></i>helped <i class="sw2 nu"></i>neutral '
            f'<i class="sw2 x"></i>hurt. Counts are your responses across {len(q)} sequences, as judged from what happened next in the meeting.</p>')


def language_table():
    L = json.loads((FUSED / "language_summary.json").read_text())
    c = L["computed_me_vs_team_median"]
    pct = lambda grp, k: (L[grp]["me"].get(k, 0), L[grp]["team"].get(k, 0))  # noqa: E731
    rows = [("Clarity (1–5)", L["clarity_mean"]["me"], L["clarity_mean"]["team"], "{:.2f}", True),
            ("Concision (1–5)", L["concision_mean"]["me"], L["concision_mean"]["team"], "{:.2f}", True),
            ("Point first", *pct("structure", "point_first"), "{:.0%}", True),
            ("Meandering structure", *pct("structure", "meandering"), "{:.0%}", False),
            ("Mechanism-first framing", *pct("framing", "mechanism_first"), "{:.0%}", False),
            ("Problem-first framing", *pct("framing", "problem_first"), "{:.0%}", None),
            ("Hedged", *pct("assertion", "hedged"), "{:.0%}", False),
            ("Assertive", *pct("assertion", "assertive"), "{:.0%}", True),
            ("Backed by reasoning or data", L["evidence"]["me"]["reasoning"] + L["evidence"]["me"]["data"],
             L["evidence"]["team"]["reasoning"] + L["evidence"]["team"]["data"], "{:.0%}", True),
            ("Synthesises others' points", *pct("reasoning_move", "synthesis_of_others"), "{:.0%}", True),
            ("Multi-part questions", *pct("question_type", "multi_part"), "{:.0%}", False),
            ("Fluent delivery", *pct("fluency", "fluent"), "{:.0%}", True),
            ("English slips that blur meaning", *pct("english", "slips_affect_clarity"), "{:.0%}", False),
            ("Fillers per 100 words", *c["fillers_per_100w"], "{:.1f}", False),
            ("Repeated words per 100", *c["repeats_per_100w"], "{:.2f}", False),
            ("Vague words per 100", *c["vagueness_per_100w"], "{:.2f}", False),
            ("Opinion hedges per 100", *c["opinion_hedge_per_100w"], "{:.2f}", False),
            ("Vocabulary range (TTR)", *c["type_token_2000"], "{:.3f}", None),
            ("Words per sentence", *c["mean_sentence_words"], "{:.1f}", None)]
    body = ""
    for name, me, team, f, higher_better in rows:
        flag = ""
        if higher_better is not None and abs(me - team) > 0.12 * max(abs(team), 1e-9):
            good = (me > team) == higher_better
            flag = f' class="{"good" if good else "bad"}"'
        body += f"<tr><td>{esc(name)}</td><td{flag}>{f.format(me)}</td><td>{f.format(team)}</td></tr>"
    mb = L["me_by_month"]
    trend = "".join(f"<tr><td>{pd.Timestamp(m + '-01'):%b}</td><td>{v['n']}</td><td>{v['clarity']:.2f}</td><td>{v['point_first']:.0%}</td>"
                    f"<td>{v['meandering']:.0%}</td><td>{v['english_affects_clarity']:.0%}</td></tr>" for m, v in mb.items())
    return (f'<div class="grid2"><div class="lt-w"><table class="lt"><tr><th>Measure</th><th>You</th><th>Team</th></tr>{body}</table>'
            f'<p class="small muted">Vermilion: notably worse than the team; teal: notably better. Team = the other speakers on the same rubric '
            f'(rates) or the median speaker (per-100-word counts).</p></div>'
            f'<div class="lt-w"><table class="lt"><tr><th>Month</th><th>Turns</th><th>Clarity</th><th>Point first</th><th>Meandering</th><th>Slips blur</th></tr>{trend}</table>'
            f'<p class="small muted">Your turns by month. November and December rest on few turns.</p></div></div>')


# ---------- sections ----------
def md(s):
    """Tiny markdown: **bold**, paragraphs."""
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    out = []
    for p in s.split("\n\n"):
        lines = p.split("\n")
        items = [l[2:] for l in lines if l.startswith("- ")]
        lead = [l for l in lines if not l.startswith("- ")]
        out.append((f"<p>{' '.join(lead)}</p>" if lead else "") + ("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>" if items else ""))
    return "".join(out)


def build():
    F = json.loads((WORK / "findings.json").read_text())
    m = pd.read_parquet(FUSED / "meetings.parquet") if (FUSED / "meetings.parquet").exists() else pd.DataFrame()
    pairs = pd.read_parquet(FUSED / "pairs.parquet") if (FUSED / "pairs.parquet").exists() else pd.DataFrame()
    cps = json.loads((FUSED / "changepoints.json").read_text()) if (FUSED / "changepoints.json").exists() else {}
    coord = pd.read_parquet(stage_dir("politeness") / "coordination.parquet")

    E = pd.read_parquet(FUSED / "evolution.parquet")
    spans = [p["span"] for p in F["evolution"]["phases"] if p.get("span")]
    hero = weekly_svg(E, "core.me_talk_share_vs_fair", "Your talk time against a fair share of the room, week by week",
                      "{:.2f}×", "1.0 = equal split among active speakers · shaded = the five phases · faded dots = fewer than 3 meetings",
                      spans, ref=1.0, big=True)
    parts = []
    # header
    figs = "".join(f'<div><b class="{esc(k.get("cls",""))}">{esc(k["value"])}</b><span>{esc(k["label"])}</span></div>'
                   for k in F.get("key_figures", []))
    parts.append(f'''<header class="band top"><div class="wrap"><div class="tab">Private</div>
<p class="small muted">Private coaching report · {esc(F.get("prepared",""))} · contains client meeting audio, do not share</p>
<h1>{esc(F["headline"])}</h1><div class="hgrid"><div class="lede">{md(F["summary"])}</div>{hero}</div>
<div class="figs">{figs}</div></div></header>''')
    nav = [("findings", "Key findings"), ("evolution", "How you changed"), ("people", "Relationships"),
           ("views", "How they see you"), ("moments", "Pivotal moments"), ("emotions", "Emotions"),
           ("handling", "How you handle it"), ("language", "Language"), ("strengths", "Strengths"), ("growth", "Growth areas"),
           ("plan", "Recommendations"), ("method", "Method")]
    parts.append('<nav class="scroll">' + "".join(f'<a href="#{a}">{b}</a>' for a, b in nav) + "</nav>")

    # key findings
    parts.append('<section class="band" id="findings"><div class="wrap"><h2>Key findings</h2><ol class="findings">' +
                 "".join(f'<li><h3>{esc(k["title"])}</h3>{md(k["body"])}{evidence_block(k.get("evidence"))}</li>'
                         for k in F["key_findings"]) + "</ol></div></section>")

    # evolution: weekly rolling windows with resampling bands
    spec = [("core.me_talk_share_vs_fair", "Talk time vs fair share", "{:.2f}×", "1.0 = equal share", 1.0),
            ("core.exchange_share_vs_fair", "Exchanges involving you vs fair", "{:.2f}×", "who talks to whom", 1.0),
            ("language.clarity", "Clarity of your turns", "{:.2f}", "1–5, model rubric", None),
            ("language.point_first", "Turns that lead with the point", "{:.0%}", "", None),
            ("answers.direct", "Questions answered directly", "{:.0%}", "", None),
            ("answers.answer_first", "Answer in the first sentence", "{:.0%}", "", None),
            ("core.me_hedges_per_100w", "Hedges per 100 words", "{:.1f}", "", None),
            ("core.me_interrupted_per_h", "Interrupted, per hour of your talk", "{:.0f}", "", None),
            ("relationship.everyone.them_to_me.regard", "Regard toward you", "{:.2f}", "0–3", None),
            ("relationship.everyone.them_to_me.friction", "Friction toward you", "{:.2f}", "0–3", None),
            ("relationship.everyone.them_to_me.power", "Power exercised over you", "{:.2f}", "direction, casting, supervision", None),
            ("core.me_z_words_per_min", "Speaking pace vs your normal", "{:+.2f}", "z · the one reliable trend", 0.0)]
    charts = '<div class="charts">' + "".join(weekly_svg(E, mt, t, f, n, spans, ref=r) for mt, t, f, n, r in spec) + "</div>"
    charts += ('<p class="small muted">Each point is a 14-day window ending that week (21 days for relationships), stepped weekly. '
               'The grey band is the 90% range from resampling meetings; faded dots rest on fewer than three meetings. '
               'Lines break across the October gap. Shaded blocks are the phases above.</p>')
    phases = "".join(f'<div class="phase"><h3>{esc(p["name"])}</h3><p class="small muted">{esc(p["dates"])}</p>{md(p["body"])}'
                     f'{evidence_block(p.get("evidence"))}</div>' for p in F["evolution"]["phases"])
    parts.append(f'<section class="band" id="evolution"><div class="wrap"><h2>{esc(F["evolution"]["title"])}</h2>'
                 f'{md(F["evolution"]["body"])}<div class="phases">{phases}</div>{charts}</div></section>')

    # relationships
    cards = []
    for r in F["relationships"]:
        p = r["person"]
        pp = pairs[pairs.person == p] if len(pairs) else pd.DataFrame()
        stats = []
        if len(pp):
            ts, my = pp.their_stance.dropna(), pp.my_stance.dropna()
            if len(ts):
                stats.append(("Their stance toward you", float(np.average(ts, weights=pp.loc[ts.index, "their_stance_n"]))))
            if len(my):
                stats.append(("Your stance toward them", float(np.average(my, weights=pp.loc[my.index, "my_stance_n"]))))
            stats.append(("They interrupted you", float(pp.they_interrupt_me.sum())))
            stats.append(("You interrupted them", float(pp.i_interrupt_them.sum())))
        c1 = coord[(coord.speaker == p) & (coord.target == ME)].coordination
        c2 = coord[(coord.speaker == ME) & (coord.target == p)].coordination
        if len(c1):
            stats.append(("They mirror your wording", float(c1.iloc[0]) * 100))
        if len(c2):
            stats.append(("You mirror their wording", float(c2.iloc[0]) * 100))
        st = "".join(f'<div><b>{v:+.2f}</b><span>{esc(k)}</span></div>' if "stance" in k else
                     (f'<div><b>{v:+.1f}</b><span>{esc(k)} ×100</span></div>' if "mirror" in k else
                      f'<div><b>{int(v)}</b><span>{esc(k)}</span></div>') for k, v in stats)
        cards.append(f'<article class="card"><h3>{esc(p)}</h3><p class="small muted">{esc(r.get("role",""))}</p>'
                     f'<div class="mini">{st}</div>{md(r["summary"])}'
                     f'<p><b>How they see you.</b> {esc(r["their_view"])}</p><p><b>How you treat them.</b> {esc(r["your_view"])}</p>'
                     f'<p><b>Trend.</b> {esc(r["trend"])}</p>{evidence_block(r.get("evidence"))}</article>')
    parts.append(f'<section class="band" id="people"><div class="wrap"><h2>{esc(F.get("relationships_title","Relationships"))}</h2>'
                 f'{relationship_heatmap()}<div class="cards">{"".join(cards)}</div><p class="small muted">Stances are averaged from per-turn model labels '
                 f'(−2 hostile … +2 supportive). Interruptions come from the audio: the other person starts while you are talking, '
                 f'overlaps you for ≥0.3 s and you stop within 1.5 s. Mirroring is linguistic coordination; positive means they adapt their function words to yours, which tends to track deference.</p></div></section>')

    # views
    V = F["views"]
    parts.append(f'<section class="band" id="views"><div class="wrap"><h2>{esc(V["title"])}</h2><div class="grid2">'
                 f'<div><h3>How the team sees you</h3>{md(V["team_view"])}{evidence_block(V.get("team_evidence"), "What they said")}</div>'
                 f'<div><h3>How you see them</h3>{md(V["your_view"])}{evidence_block(V.get("your_evidence"), "What you said")}</div>'
                 f'</div></div></section>')

    # pivotal moments
    readings = {}
    text_only = re.compile(r"audio (is )?(not|un)(available| provided| audible)|do not have access to the audio|not audible to me", re.I)
    for model in ("gemini-3.8-flash", "gemini-3.1-pro-preview"):  # later model overrides only when it actually heard audio
        for f in stage_dir("audio_check").glob(f"*.{model}.json"):
            if text_only.search(f.read_text()):
                continue
            j = json.loads(f.read_text())
            readings[(j["meeting"], int(j["start_s"]), int(j["end_s"]))] = j.get("reading", {})
    pm = []
    for i, p in enumerate(F["pivotal"]):
        aud = ""
        for (mid, a, b), rd in readings.items():
            r0 = BY_MEETING_TURN.get((p["meeting_id"], int(p["turn_start"])))
            if mid == p["meeting_id"] and r0 is not None and pd.notna(r0.start_s) and a - 30 <= r0.start_s <= b + 30:
                aud = (f'<div class="reading"><b>What the audio model heard:</b> {esc(rd.get("overall_atmosphere",""))} '
                       f'Tension {esc(rd.get("tension_level","?"))}/3. ' +
                       " ".join(f'{esc(s.get("name"))}: {esc(s.get("tone"))}.' for s in rd.get("speakers", [])[:4]) + "</div>")
                break
        ev = [{"meeting_id": p["meeting_id"], "turn": p["turn_start"], "turn_end": p.get("turn_end", p["turn_start"])}] + p.get("evidence", [])
        pm.append(f'<article class="moment"><div class="mdate">{esc(short_meeting(p["meeting_id"]).split(" · ")[0])}</div><div>'
                  f'<h3>{esc(p["title"])}</h3>{md(p["what_happened"])}<p><b>Why it matters.</b> {esc(p["why_it_matters"])}</p>'
                  f'{aud}{evidence_block(ev, "Listen and read")}</div></article>')
    parts.append(f'<section class="band" id="moments"><div class="wrap"><h2>Pivotal moments</h2>'
                 f'<p>Ranked from two independent sources: the full analyst read and the fused signals (text tone, voice arousal, '
                 f'interruptions, audio-model tension). A stronger audio model listened again to the top moments.</p>{"".join(pm)}</div></section>')

    # emotions
    E = F["emotions"]
    parts.append(f'<section class="band" id="emotions"><div class="wrap"><h2>{esc(E["title"])}</h2>{md(E["body"])}<div class="cards">' +
                 "".join(f'<article class="card"><h3>{esc(x["emotion"])}</h3><p class="small muted">{esc(x["who"])}</p>{md(x["reading"])}'
                         f'{evidence_block(x.get("evidence"))}</article>' for x in E["items"]) + "</div></div></section>")

    # handling
    H = F["handling"]
    parts.append(f'<section class="band" id="handling"><div class="wrap"><h2>{esc(H["title"])}</h2>{md(H["body"])}{handling_chart()}'
                 '<div class="cards">' + "".join(f'<article class="card"><h3>{esc(x["title"])}</h3>{md(x["body"])}{evidence_block(x.get("evidence"))}</article>'
                                                 for x in H["items"]) + "</div></div></section>")
    # language
    LG = F["language"]
    parts.append(f'<section class="band" id="language"><div class="wrap"><h2>{esc(LG["title"])}</h2>{md(LG["body"])}{language_table()}'
                 '<div class="cards">' + "".join(f'<article class="card"><h3>{esc(x["title"])}</h3>{md(x["body"])}{evidence_block(x.get("evidence"))}</article>'
                                                 for x in LG["items"]) + "</div></div></section>")

    # strengths / growth
    parts.append('<section class="band" id="strengths"><div class="wrap"><h2>Strengths to keep</h2><div class="cards">' +
                 "".join(f'<article class="card"><h3>{esc(x["title"])}</h3>{md(x["body"])}{evidence_block(x.get("evidence"))}</article>'
                         for x in F["strengths"]) + "</div></div></section>")
    parts.append('<section class="band" id="growth"><div class="wrap"><h2>Growth areas</h2><div class="cards">' +
                 "".join(f'<article class="card"><h3>{esc(x["title"])}</h3>{md(x["body"])}'
                         f'<p class="better"><b>Instead:</b> {esc(x["better"])}</p>{evidence_block(x.get("evidence"))}</article>'
                         for x in F["growth"]) + "</div></div></section>")

    # recommendations
    recs = "".join(f'<article class="rec"><div class="n">{i+1}</div><div><h3>{esc(r["title"])}</h3>{md(r["practice"])}'
                   f'<p><b>Why.</b> {esc(r["why"])}</p>'
                   + (f'<div class="ba"><div><span>Before</span>{esc(r["before"])}</div><div><span>After</span>{esc(r["after"])}</div></div>' if r.get("before") else "")
                   + f'<p class="small"><b>Track:</b> {esc(r["metric"])}</p></div></article>' for i, r in enumerate(F["recommendations"]))
    parts.append(f'<section class="band" id="plan"><div class="wrap"><h2>{esc(F.get("recommendations_title","Recommendations"))}</h2>{recs}</div></section>')

    # method
    parts.append('<section class="band" id="method"><div class="wrap"><h2>Method and confidence</h2>' +
                 "".join(md(x) for x in F["method_notes"]) + "</div></section>")

    page = TEMPLATE.replace("{{BODY}}", "\n".join(parts)).replace("{{TITLE}}", esc(F.get("title", "Communication report")))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(page)
    n = len(list(CLIPS.glob("*.mp3"))) if CLIPS.exists() else 0
    print(f"report: {OUT/'index.html'}  clips: {n}")
    missing = page.count('class="ev missing"')
    if missing:
        print(f"WARNING: {missing} evidence references not found")


TEMPLATE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{TITLE}}</title>
<meta name="claude:search" content="A private coaching report on one person's meeting communication over time. Readers scroll through findings, trend charts, relationship cards and pivotal moments, and play short audio clips beside transcript excerpts as evidence. Styled like a weekly news magazine: serif headlines, white ground, red accents and pale slate panels. Also known as a communication review or 360 feedback analysis.">
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600&family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#10191e);--ink:light-dark(#121212,#eef2f4);--grey:light-dark(#5b6670,#9fb0ba);--line:light-dark(#d5dde2,#26343c);--soft:light-dark(#e3ecf0,#17242b);--red:light-dark(#e3120b,#ff4b3e);--teal:light-dark(#2e6f8e,#6fb3d2)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}html{scroll-padding-top:64px}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 Inter,system-ui,sans-serif;overflow-x:clip}
.band{padding:clamp(32px,4.5vw,64px) max(5vw,16px)}
.band:nth-of-type(even){background:var(--soft)}.band:nth-of-type(even) figure.ev,.band:nth-of-type(even) .reading,.band:nth-of-type(even) .ba div{background:var(--bg)}
.top{padding-top:0}.wrap{max-width:1240px;margin:0 auto}
.tab{display:inline-block;background:var(--red);color:#fff;font-weight:700;font-size:14px;padding:22px 14px 8px;margin-bottom:18px}
h1,h2{font-family:'Source Serif 4',Georgia,serif;font-weight:600;line-height:1.05;margin:0;letter-spacing:-.01em}
h1{font-size:clamp(32px,4.4vw,52px);max-width:26ch}h2{font-size:clamp(28px,3.4vw,40px);margin-bottom:18px;padding-top:12px;border-top:1px solid var(--ink);max-width:none}
h3{font:700 18px/1.3 Inter,system-ui,sans-serif;margin:0 0 6px}
p{margin:0 0 10px;max-width:70ch}a{color:inherit;text-decoration-color:var(--red);text-underline-offset:3px}
.small{font-size:14px}.muted{color:var(--grey)}.lede{font-size:18px;margin-top:18px}
.hgrid{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:28px 48px;align-items:start;margin-top:22px}.hgrid .lede{margin-top:0}
.hgrid .chart.big{margin:0;max-width:none;background:var(--soft);padding:16px 18px 10px}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));margin-top:32px;border-top:3px solid var(--ink)}
.figs div{padding:14px 18px 14px 0;border-bottom:1px solid var(--line)}.figs div+div{padding-left:18px;border-left:1px solid var(--line)}
.figs b{display:block;font:600 clamp(30px,3.6vw,44px)/1 'Source Serif 4',Georgia,serif;margin-bottom:6px}.figs b.r{color:var(--red)}.figs span{font-size:14px;color:var(--grey);display:block;line-height:1.35}
nav.scroll{display:flex;gap:4px 22px;overflow-x:auto;white-space:nowrap;padding:0 max(5vw,16px);background:var(--ink);position:sticky;top:0;z-index:5;scrollbar-width:none}
nav a{color:var(--bg);text-decoration:none;font-size:14.5px;font-weight:600;padding:13px 0;flex:none;border-bottom:3px solid transparent}nav a:hover,nav a:focus-visible{border-bottom-color:var(--red);outline:0}
ol.findings{padding-left:0;list-style:none;counter-reset:f;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:8px 48px}
ol.findings li{counter-increment:f;padding:16px 0 18px 52px;position:relative;border-top:1px solid var(--line)}
ol.findings li::before{content:counter(f);position:absolute;left:0;top:10px;font:600 36px/1 'Source Serif 4',Georgia,serif;color:var(--red)}
details.evs{margin:8px 0 4px;max-width:900px}
details.evs summary{cursor:pointer;display:inline-flex;align-items:center;gap:8px;font-size:14px;font-weight:600;color:var(--red);padding:8px 14px 8px 10px;min-height:40px;border:1px solid currentColor;border-radius:999px;list-style:none}
details.evs summary::-webkit-details-marker{display:none}details.evs summary::before{content:'';border-left:9px solid currentColor;border-block:6px solid transparent}
details.evs[open] summary{background:var(--red);color:#fff}details.evs summary:focus-visible{outline:2px solid var(--teal);outline-offset:2px}
figure.ev{margin:10px 0 14px;padding:12px 16px;background:var(--soft);border-left:3px solid var(--teal)}figure.ev blockquote{margin:0 0 6px;font:17px/1.5 'Source Serif 4',Georgia,serif}
figure.ev figcaption{font-size:13px;color:var(--grey)}figure.ev audio{width:100%;max-width:520px;height:36px;margin-top:8px}.ev .note{font-size:14px;margin-top:6px}
.phases{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:24px 40px;margin:20px 0 34px}
.phase{border-top:3px solid var(--red);padding-top:12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:26px 36px}
.chart{margin:0}.chart figcaption{font-size:14.5px;font-weight:600;margin-bottom:4px}.chart figcaption span{color:var(--grey);font-weight:400}
.chart svg{width:100%;height:auto;display:block;overflow:visible}.ax{font-size:10px;fill:var(--grey)}
.trend{fill:none;stroke:var(--teal);stroke-width:2.2;stroke-linejoin:round}.cp{stroke:var(--red);stroke-width:1.5;stroke-dasharray:3 3}
circle,.sw{fill:var(--grey);background:var(--grey)}.t-daily_checkin{fill:#8a96a0;background:#8a96a0}.t-internal_debrief{fill:var(--ink);background:var(--ink)}
.t-workshop{fill:var(--teal);background:var(--teal)}.t-one_to_one_or_adhoc{fill:var(--red);background:var(--red)}.t-client_or_planning{fill:#b07d00;background:#b07d00}
.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 10px;vertical-align:-1px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:30px 40px}
.card{border-top:1px solid var(--ink);padding-top:14px}
.mini{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px 12px;margin:10px 0 14px;padding:10px 0;border-block:1px solid var(--line)}
.mini b{display:block;font:600 24px/1.1 'Source Serif 4',Georgia,serif}.mini span{font-size:13px;color:var(--grey);line-height:1.25;display:block}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:28px 48px}
.moment{display:grid;grid-template-columns:minmax(72px,120px) minmax(0,1fr);gap:6px 28px;padding:26px 0;border-top:1px solid var(--line)}
.mdate{font:600 clamp(24px,3vw,36px)/1 'Source Serif 4',Georgia,serif;color:var(--red)}
.reading{font-size:14.5px;background:var(--soft);padding:12px 16px;margin:10px 0;max-width:900px}
.better{background:var(--soft);border-left:3px solid var(--red);padding:10px 14px}.band:nth-of-type(even) .better{background:var(--bg)}
.rec{display:grid;grid-template-columns:64px minmax(0,1fr);gap:6px 24px;padding:26px 0;border-top:1px solid var(--line)}
.rec .n{font:600 52px/.9 'Source Serif 4',Georgia,serif;color:var(--red)}
.ba{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:12px;margin:10px 0 12px;max-width:920px}
.ba div{background:var(--soft);padding:12px 14px;font-size:15px}.ba div+div{border-left:3px solid var(--teal)}.ba span{display:block;font-size:13px;font-weight:700;color:var(--grey);margin-bottom:2px}
.rows{display:grid;gap:8px;margin:10px 0}.row{display:grid;grid-template-columns:minmax(110px,200px) minmax(0,1fr) 60px;gap:12px;align-items:center;font-size:14px}
.bar{height:16px;background:var(--line);position:relative}.bar i{position:absolute;top:0;bottom:0;left:0;background:var(--teal)}.bar i.neg{background:var(--red)}
.row em{font-style:normal;text-align:right;font-weight:600}
.band90{fill:var(--teal);opacity:.16}.ph0{fill:var(--red);opacity:.06}.ph1{fill:var(--teal);opacity:.08}
circle.full{fill:var(--teal)}circle.thin{fill:var(--grey);opacity:.45}.ref{stroke:var(--red);stroke-width:1.2;stroke-dasharray:4 3}
.chart.big{max-width:900px;margin-top:26px}
.heat{overflow-x:auto;margin:8px 0 6px}.heat table{border-collapse:collapse;font-size:12.5px}.heat th{font-weight:600;padding:4px 6px;text-align:center;color:var(--grey)}
.heat tr th:first-child{text-align:left;color:var(--ink)}.heat td{width:40px;height:28px;text-align:center;color:var(--ink);border:2px solid var(--bg)}.heat td.na{color:var(--line)}
.row3{display:grid;grid-template-columns:minmax(120px,210px) minmax(0,1fr) 80px;gap:12px;align-items:center;font-size:14px}.row3 em{font-style:normal;text-align:right;color:var(--grey)}
.stk{display:flex;height:16px;background:var(--line)}.stk i,.sw2{display:block;height:100%}.h{background:var(--teal)}.nu{background:#9aa6ae}.x{background:var(--red)}
.sw2{display:inline-block;width:10px;height:10px;margin:0 4px 0 10px}
.lt-w{overflow-x:auto}table.lt{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}.lt th{font-weight:600;color:var(--grey);border-bottom:2px solid var(--ink)}.lt th,.lt td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right}.lt th:first-child,.lt td:first-child{text-align:left}
.lt.claims th,.lt.claims td{text-align:left;vertical-align:top}.lt td.bad{color:var(--red);font-weight:700}.lt td.good{color:var(--teal);font-weight:700}
@media(max-width:860px){.hgrid{grid-template-columns:1fr}}
@media(max-width:600px){.moment,.rec{grid-template-columns:1fr}.mini{grid-template-columns:repeat(2,minmax(0,1fr))}.figs div+div{border-left:0;padding-left:0}ol.findings li{padding-left:40px}.row,.row3{grid-template-columns:minmax(0,1fr) 56px}.row>.bar,.row3>.stk{grid-column:1/-1;grid-row:2}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style></head><body>{{BODY}}</body></html>"""

if __name__ == "__main__":
    build()
