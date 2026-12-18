"""Verify the built report against what was asked, so gaps are fixed before publishing and tracked after.

Checks:
  1. Every required report section exists and has content.
  2. Every evidence item in findings.json resolves to a real turn, from an allowed meeting, with a clip file that
     ffprobe can read and a sensible duration.
  3. Every narrative block that needs evidence has some.
  4. Quoted phrases in the narrative ("...") appear in the transcripts.
  5. Every analysis layer ran (post.log), and which meetings are missing from which layer.
  6. The page follows the publishing rules (title, search meta, only allowed external hosts, relative clips,
     no excluded-meeting content) and fits the size limits.
  7. OpenRouter spend under the hard limit.
Writes work/qa/qa_report.json with pass/fail per check and a list of follow-ups; exits 1 if anything blocks publishing.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from common import CONFIG, ANALYSIS, EXCLUDED, WORK, stage_dir

REPORT = ANALYSIS / "report"
DUPLICATES = set(CONFIG.get("meetings", {}).get("duplicates", []))
ALLOWED_HOSTS = ("fonts.googleapis.com", "fonts.gstatic.com", "cdnjs.cloudflare.com", "cdn.jsdelivr.net", "unpkg.com")
HARD_LIMIT_USD = 10.0


class QA:
    def __init__(self):
        self.checks, self.followups = [], []

    def check(self, name, ok, detail="", blocking=True):
        self.checks.append({"check": name, "ok": bool(ok), "blocking": blocking, "detail": detail})
        if not ok:
            self.followups.append(f"{'[BLOCKING] ' if blocking else ''}{name}: {detail}")


def walk_evidence(obj, path=""):
    """Yield (path, evidence list) for every block in findings.json that carries evidence."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("evidence", "team_evidence", "your_evidence") and isinstance(v, list):
                yield f"{path}.{k}", v
            else:
                yield from walk_evidence(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk_evidence(v, f"{path}[{i}]")


def duration(f):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def main():
    qa = QA()
    req = json.loads((WORK / "requirements.json").read_text())
    F = json.loads((WORK / "findings.json").read_text())
    page = (REPORT / "index.html").read_text()
    U = pd.read_parquet(WORK / "utterances.parquet")
    keys = set(zip(U.meeting_id, U.turn_idx.astype(int)))

    # 1. sections
    for s in req["report_sections"]:
        m = re.search(rf'<section[^>]*id="{s["id"]}"[^>]*>(.*?)</section>', page, re.S)
        text = re.sub(r"<[^>]+>", " ", m.group(1)) if m else ""
        qa.check(f"section:{s['id']}", m and len(text.split()) > 60, f"{s['ask']} ({len(text.split())} words)")

    # 2-3. evidence
    n_ev, bad = 0, []
    for path, evs in walk_evidence(F):
        for e in evs:
            n_ev += 1
            mid, t = e.get("meeting_id"), int(e.get("turn", -1))
            if (mid, t) not in keys:
                bad.append(f"{path}: turn not found {mid} #{t}")
            if mid in EXCLUDED or mid in DUPLICATES:
                bad.append(f"{path}: uses excluded or duplicate meeting {mid}")
    qa.check("evidence:resolves", not bad, "; ".join(bad[:10]) + (f" (+{len(bad) - 10} more)" if len(bad) > 10 else ""))
    need = [("key_findings", F.get("key_findings", [])), ("evolution.phases", F.get("evolution", {}).get("phases", [])),
            ("relationships", F.get("relationships", [])), ("growth", F.get("growth", [])), ("strengths", F.get("strengths", []))]
    missing = [f"{n}[{i}] {x.get('title') or x.get('person') or x.get('name')}" for n, xs in need for i, x in enumerate(xs)
               if not x.get("evidence")]
    qa.check("evidence:every_claim", not missing, "; ".join(missing))

    clips = re.findall(r'<audio[^>]*src="([^"]+)"', page)
    broken = [c for c in clips if not (REPORT / c).exists() or not (1.0 < duration(REPORT / c) <= 60)]
    qa.check("clips:playable", clips and not broken, f"{len(clips)} clips, broken: {broken[:8]}")
    qa.check("clips:count_vs_evidence", len(clips) >= 0.8 * n_ev, f"{len(clips)} clips for {n_ev} evidence items", blocking=False)

    # 4. quotes in the narrative
    corpus = " ".join(U.text.str.lower())
    def strings(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from strings(v)
        elif isinstance(o, list):
            for v in o:
                yield from strings(v)
        elif isinstance(o, str):
            yield o
    # only phrases quoted inside the narrative text, not the JSON values themselves
    quotes = [q for t in strings({k: v for k, v in F.items() if k != "method_notes"})
              for q in re.findall(r'[“"]([^”"]{8,140})[”"]', t) if not q.startswith(("http", "{"))]
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())  # noqa: E731
    ncorpus = norm(corpus)
    unfound = [q for q in quotes if norm(q)[:60] not in ncorpus]
    qa.check("quotes:in_transcripts", not unfound, f"{len(quotes)} quotes, not found: {unfound}", blocking=False)

    # 5. layers and coverage
    log = (WORK / "logs" / "post.log").read_text() if (WORK / "logs" / "post.log").exists() else ""
    for layer in req["analysis_layers"]:
        # the last recorded status wins, so a step fixed and rerun after a failure counts as ok
        status = re.findall(rf"\b(ok|fail\w*)\s+{layer}\b", log, re.I)
        ok = bool(status) and status[-1].lower() == "ok"
        failed = bool(status) and not ok
        qa.check(f"layer:{layer}", ok and not failed, "failed" if failed else ("not run" if not ok else ""), blocking=False)
    meetings = sorted(set(U.meeting_id) - EXCLUDED - DUPLICATES)
    cover = {}
    for stage, pattern in [("diarization", "{m}.parquet"), ("ser", "{m}.parquet"), ("prosody", "{m}.parquet"),
                           ("labels_cloud", "{m}.parquet"), ("relational", "{m}.json"), ("qual", "{m}.json")]:
        d = stage_dir(stage)
        scope = meetings
        if stage == "relational":  # by design only meetings where the focal speaker has at least 5 turns get the whole-meeting read
            n_me = U[U.is_me].groupby("meeting_id").size()
            scope = [m for m in meetings if n_me.get(m, 0) >= 5]
        cover[stage] = [m for m in scope if not (d / pattern.format(m=m)).exists()]
    gaps = {k: v for k, v in cover.items() if v}
    qa.check("coverage:per_meeting", not gaps, json.dumps({k: len(v) for k, v in gaps.items()}), blocking=False)
    # meetings where the focal speaker clearly took part (analyst read names them as speaking) but the audio gives them no talk time
    fm = WORK / "fused" / "meetings.parquet"
    if fm.exists():
        m = pd.read_parquet(fm)
        present = set(U[U.is_me].meeting_id)
        zero = m[(m.me_talk_share < 0.02) & m.meeting_id.isin(present)].meeting_id.tolist()
        qa.check("speakers:present_but_silent", not zero, f"check speaker attribution: {zero}", blocking=False)

    # 6. page rules
    qa.check("page:title", re.search(r"<title>[^<]{3,}</title>", page) is not None)
    qa.check("page:search_meta", 'name="claude:search"' in page)
    hosts = set(re.findall(r'(?:src|href)="https?://([^/"]+)', page))
    external_loads = set(re.findall(r'<(?:script|link)[^>]+(?:src|href)="https?://([^/"]+)', page))
    qa.check("page:allowed_hosts", all(h.endswith(ALLOWED_HOSTS) for h in external_loads), str(external_loads))
    qa.check("page:no_excluded_content", not any(re.search(re.escape(m), page) for m in EXCLUDED), "")
    size = (REPORT / "index.html").stat().st_size + sum(f.stat().st_size for f in (REPORT / "clips").glob("*.mp3"))
    qa.check("page:size", size < 60 * 1024 * 1024, f"{size / 1e6:.1f} MB total")
    qa.check("page:no_missing_markers", 'class="ev missing"' not in page, "")

    # 7. budget
    r = subprocess.run(["uv", "run", "python", "budget.py", str(HARD_LIMIT_USD)], capture_output=True, text=True,
                       cwd=Path(__file__).parent)
    qa.check("budget:under_hard_limit", r.returncode == 0, r.stdout.strip())

    out = stage_dir("qa") / "qa_report.json"
    blocking = [c for c in qa.checks if not c["ok"] and c["blocking"]]
    res = {"passed": sum(c["ok"] for c in qa.checks), "total": len(qa.checks), "blocking_failures": len(blocking),
           "checks": qa.checks, "followups": qa.followups, "external_links": sorted(hosts - set(external_loads)),
           "missing_by_layer": gaps}
    out.write_text(json.dumps(res, indent=1))
    print(f"QA: {res['passed']}/{res['total']} passed, {len(blocking)} blocking")
    for f in qa.followups:
        print(" -", f)
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
