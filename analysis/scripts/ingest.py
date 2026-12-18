"""Parse exported meeting transcripts into one normalised table of speaker turns.

Output: work/utterances.parquet, work/action_items.parquet, work/meetings.parquet
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from common import DEFAULT_MEETING_TYPE, ME, MEETING_TYPES, MEETINGS, MENTION_RE, ORG_SUFFIXES, WORK

TURN_RE = re.compile(r"^(\d+(?::\d{2}){1,2}) - (.+?)\s*$")
ACTION_RE = re.compile(r"^\s+ACTION ITEM:\s*(.+?)(?:\s+-\s+WATCH:\s*(\S+))?\s*$")


def to_seconds(ts: str) -> int:
    parts = [int(p) for p in ts.split(":")]
    secs = 0
    for p in parts:
        secs = secs * 60 + p
    return secs


def normalise_speaker(name: str) -> str:
    """Collapse workspace suffixes and casing so each person has one identity."""
    if ORG_SUFFIXES:
        name = re.sub(r"\s*\((?:" + "|".join(re.escape(s) for s in ORG_SUFFIXES) + r")\)\s*$", "", name, flags=re.I).strip()
    return " ".join(w.capitalize() if w.islower() else w for w in name.split())


def meeting_type(title: str) -> str:
    """First meeting type in config.toml whose keyword appears in the title."""
    t = title.lower()
    for kind, keywords in MEETING_TYPES.items():
        if any(k.lower() in t for k in keywords):
            return kind
    return DEFAULT_MEETING_TYPE


NAME_LINE_RE = re.compile(r"^[A-Z][A-Za-z.'-]+(?: [A-Z][A-Za-z.'()-]+){0,4}$")
PAGE_CHROME = {"SUMMARY", "TRANSCRIPT", "ASK FATHOM", "Copy Transcript", "Resume Auto-Scroll"}


def parse_untimed_blocks(lines):
    """Fallback for transcripts scraped from the web player: a speaker-name line, then paragraphs.

    These carry no timestamps; start_s is left empty and filled later by audio alignment.
    """
    turns, cur = [], None
    for line in lines:
        s = line.strip()
        if not s or s in PAGE_CHROME:
            continue
        if NAME_LINE_RE.match(s) and len(s.split()) <= 5 and not s.endswith("."):
            if cur:
                turns.append(cur)
            cur = {"start_s": None, "speaker_raw": s, "text": []}
        elif cur:
            cur["text"].append(s)
    if cur:
        turns.append(cur)
    # The scraped page ends with UI labels (ATTENDEES, Share, ...) that look like name lines;
    # real speakers recur, page labels appear once.
    counts = {}
    for t in turns:
        counts[t["speaker_raw"]] = counts.get(t["speaker_raw"], 0) + 1
    return [t for t in turns if counts[t["speaker_raw"]] >= 3 and not t["speaker_raw"].isupper()]


def parse_meeting(folder: Path):
    meta = json.loads((folder / "meta.json").read_text())
    lines = (folder / "transcript.txt").read_text().splitlines()
    mid = folder.name
    turns, actions, cur = [], [], None
    for line in lines:
        m = TURN_RE.match(line)
        if m:
            if cur:
                turns.append(cur)
            cur = {"start_s": to_seconds(m.group(1)), "speaker_raw": m.group(2), "text": []}
            continue
        a = ACTION_RE.match(line)
        if a:
            actions.append({"meeting_id": mid, "after_start_s": cur["start_s"] if cur else None,
                            "speaker": normalise_speaker(cur["speaker_raw"]) if cur else None,
                            "action": a.group(1), "watch_url": a.group(2)})
            continue
        if cur and line.strip():
            cur["text"].append(line.strip())
    if cur:
        turns.append(cur)
    if not turns:
        turns = parse_untimed_blocks(lines)

    dur = (meta.get("duration_mins") or 0) * 60
    rows = []
    for i, t in enumerate(turns):
        if t["start_s"] is None:
            end = None
        else:
            end = turns[i + 1]["start_s"] if i + 1 < len(turns) else max(dur, t["start_s"] + 5)
        text = " ".join(t["text"])
        spk = normalise_speaker(t["speaker_raw"])
        rows.append({
            "utterance_id": f"{meta['date']}-{meta['call_id']}-{i:04d}",
            "meeting_id": mid, "date": meta["date"], "call_id": str(meta["call_id"]),
            "meeting_title": meta["title"], "meeting_type": meeting_type(meta["title"]),
            "turn_idx": i, "speaker_raw": t["speaker_raw"], "speaker": spk,
            "start_s": t["start_s"], "end_s": end, "text": text, "words": len(text.split()),
            "is_me": spk == ME, "mentions_me": spk != ME and bool(MENTION_RE.search(text)),
            "fathom_url": f"https://fathom.video/calls/{meta['call_id']}"
                          + (f"?timestamp={t['start_s']}" if t["start_s"] is not None else ""),
        })
    m_row = {"meeting_id": mid, "date": meta["date"], "title": meta["title"], "call_id": str(meta["call_id"]),
             "meeting_type": meeting_type(meta["title"]), "duration_mins": meta.get("duration_mins"),
             "has_audio": (folder / "audio.mp3").exists(), "turns": len(rows)}
    return rows, actions, m_row


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    all_rows, all_actions, metas = [], [], []
    for folder in sorted(p for p in MEETINGS.iterdir() if p.is_dir()):
        if not (folder / "transcript.txt").exists():
            meta = json.loads((folder / "meta.json").read_text())
            metas.append({"meeting_id": folder.name, "date": meta["date"], "title": meta["title"],
                          "call_id": str(meta["call_id"]), "meeting_type": meeting_type(meta["title"]),
                          "duration_mins": meta.get("duration_mins"), "has_audio": False, "turns": 0})
            continue
        rows, actions, m = parse_meeting(folder)
        all_rows += rows
        all_actions += actions
        metas.append(m)
    u = pd.DataFrame(all_rows)
    u.to_parquet(WORK / "utterances.parquet", index=False)
    pd.DataFrame(all_actions).to_parquet(WORK / "action_items.parquet", index=False)
    pd.DataFrame(metas).to_parquet(WORK / "meetings.parquet", index=False)

    print(f"meetings with transcript: {u.meeting_id.nunique()}  turns: {len(u)}  words: {u.words.sum()}")
    print(f"action items: {len(all_actions)}  locked meetings: {sum(1 for m in metas if not m['turns'])}")
    print("\nturns by speaker:\n" + u.speaker.value_counts().to_string())
    print(f"\nturns that mention the focal speaker (by others): {u.mentions_me.sum()}")
    print("\nmeeting types:\n" + u.drop_duplicates("meeting_id").meeting_type.value_counts().to_string())


if __name__ == "__main__":
    sys.exit(main())
