"""Stage: an audio-aware model listens to every meeting in 5-minute chunks.

For each chunk it returns how each person sounds, tension, and timestamped moments
(converted to absolute meeting seconds), giving a paralinguistic layer for the whole corpus.
Usage: audio_scan.py [meeting_id ...]   (default: all meetings with audio)
Output: work/audio_scan/<meeting>.jsonl (one line per chunk)
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from openai import OpenAI

from common import CLOUD_AUDIO_LLM, ME, ME_ALSO, MEETINGS, WORK, meeting_turns, stage_dir

CHUNK_S = 300
PROMPT = f"""You are listening to a 5-minute excerpt of a workplace meeting, with its transcript below
(times are mm:ss from the start of THIS excerpt). The person being coached is {ME}{ME_ALSO}.
Use the AUDIO to judge how people sound: tone, energy, warmth, irritation, impatience, hesitation,
defensiveness, sarcasm, laughter, talking over each other. Do not just restate the words.
Be specific and conservative; say "unclear" where the audio does not support a reading.

Return compact JSON:
{{"atmosphere": "<one sentence>", "tension": 0-3,
 "speakers": [{{"name": "...", "tone": "<2-4 words>", "emotions": ["..."], "energy": "low|medium|high"}}],
 "me": {{"how_they_sound": "<one sentence or null if silent>",
                "how_others_respond_to_him": "<one sentence or null>"}},
 "moments": [{{"at": "mm:ss", "who": "...", "what": "<what is audible, max 20 words>",
              "kind": "tension|warmth|humour|frustration|hesitation|interruption|praise|pushback|other"}}]}}
Include at most 4 moments, only notable ones.

Transcript:
"""


def chunk_audio(meeting_id, start, end, tmpdir):
    out = os.path.join(tmpdir, f"{int(start)}.mp3")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-to", str(end),
                    "-i", str(MEETINGS / meeting_id / "audio.mp3"), "-ac", "1", "-ar", "16000",
                    "-c:a", "libmp3lame", "-b:a", "32k", out], check=True)
    return out


def mmss_to_s(v):
    try:
        parts = [int(p) for p in str(v).split(":")]
        return parts[0] * 60 + parts[1] if len(parts) == 2 else None
    except (ValueError, IndexError):
        return None


def scan_chunk(cli, meeting_id, turns, start, end, tmpdir):
    ex = turns[(turns.end_s > start) & (turns.start_s < end)]
    text = "\n".join(f"[{max(0, int(t.start_s - start)) // 60}:{max(0, int(t.start_s - start)) % 60:02d}] "
                     f"{t.speaker}: {t.text}" for t in ex.itertuples())
    b64 = base64.b64encode(open(chunk_audio(meeting_id, start, end, tmpdir), "rb").read()).decode()
    for attempt in range(3):
        try:
            r = cli.chat.completions.create(
                model=CLOUD_AUDIO_LLM, temperature=0.2, response_format={"type": "json_object"},
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": PROMPT + text},
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}}]}],
                extra_body={"provider": {"data_collection": "deny", "zdr": True}, "usage": {"include": True}},
            )
            reading = json.loads(r.choices[0].message.content)
            for mo in reading.get("moments", []) or []:
                rel = mmss_to_s(mo.get("at"))
                mo["abs_s"] = start + rel if rel is not None else None
            return {"meeting": meeting_id, "start_s": start, "end_s": end, "reading": reading,
                    "cost": (r.usage.model_dump() if r.usage else {}).get("cost")}
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(5 * (attempt + 1))
    return {"meeting": meeting_id, "start_s": start, "end_s": end, "error": err}


def run_meeting(cli, meeting_id):
    out = stage_dir("audio_scan") / f"{meeting_id}.jsonl"
    if out.exists():
        return 0.0
    turns = meeting_turns(meeting_id).dropna(subset=["start_s"])
    if turns.empty:
        return 0.0
    total = float(turns.end_s.max())
    starts = [s for s in range(0, int(total), CHUNK_S)]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(lambda s: scan_chunk(cli, meeting_id, turns, s, min(s + CHUNK_S, total), tmp), starts))
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    cost = sum(r.get("cost") or 0 for r in rows)
    errs = sum(1 for r in rows if "error" in r)
    print(json.dumps({"t": time.strftime("%H:%M:%S"), "meeting": meeting_id, "chunks": len(rows),
                      "errors": errs, "cost": round(cost, 4)}), flush=True)
    return cost


def main():
    cli = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    if len(sys.argv) > 1:
        ids = sys.argv[1:]
    else:
        m = pd.read_parquet(WORK / "meetings.parquet")
        ids = list(m[m.has_audio & (m.turns > 0)].sort_values("date").meeting_id)
    total = sum(run_meeting(cli, mid) for mid in ids)
    print(json.dumps({"status": "finished", "total_cost": round(total, 4)}), flush=True)


if __name__ == "__main__":
    main()
