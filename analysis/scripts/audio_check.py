"""Stage: an audio-aware model listens to one moment and describes how people sound.

Used only on moments flagged by the other stages, as an independent second opinion on
tone that text cannot carry (sarcasm, irritation, hesitation, warmth).
Usage: audio_check.py <meeting_id> <start_s> <end_s>
Output: work/audio_check/<meeting>_<start>-<end>.json (with the clip next to it)
"""
import base64
import json
import os
import subprocess
import sys
import time

from openai import OpenAI

from common import CLOUD_AUDIO_LLM as _DEFAULT_AUDIO_LLM, MEETINGS, ME, meeting_turns, stage_dir

# A stronger model can be swapped in for the short list of top moments.
CLOUD_AUDIO_LLM = os.environ.get("AUDIO_MODEL", _DEFAULT_AUDIO_LLM)

PROMPT = """You are listening to a short excerpt of a workplace meeting. The transcript excerpt below names the speakers.
Describe how each person SOUNDS, using the audio itself: tone, emotional state, energy, hesitation,
irritation, sarcasm, warmth, confidence, interruptions or talking over each other.
Ground every observation in a moment (mm:ss from the start of this clip). Distinguish what is
audible from what you infer. If the audio does not support a reading, say so.

Return JSON: {"overall_atmosphere": str,
 "speakers": [{"name": str, "tone": str, "emotions": [str], "confidence_in_voice": "low|medium|high",
               "notable_moments": [{"at": "mm:ss", "observation": str}]}],
 "tension_level": 0-3, "agrees_with_text_reading": str}

Transcript excerpt:
"""


def cut_clip(meeting_id: str, start: float, end: float):
    out = stage_dir("audio_check") / f"{meeting_id}_{int(start)}-{int(end)}.mp3"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-to", str(end),
                    "-i", str(MEETINGS / meeting_id / "audio.mp3"), "-ac", "1", "-ar", "16000",
                    "-c:a", "libmp3lame", "-q:a", "5", str(out)], check=True)
    return out


def run(meeting_id: str, start: float, end: float):
    turns = meeting_turns(meeting_id)
    excerpt = turns[(turns.end_s > start) & (turns.start_s < end)]
    text = "\n".join(f"[{int(t.start_s - start) // 60}:{int(t.start_s - start) % 60:02d}] {t.speaker}"
                     f"{' (the person being coached)' if t.speaker == ME else ''}: {t.text}"
                     for t in excerpt.itertuples())
    clip = cut_clip(meeting_id, start, end)
    b64 = base64.b64encode(clip.read_bytes()).decode()

    cli = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    t0 = time.time()
    r = cli.chat.completions.create(
        model=CLOUD_AUDIO_LLM, temperature=0.2, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": [
            {"type": "text", "text": PROMPT + text},
            {"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}},
        ]}],
        extra_body={"provider": {"data_collection": "deny", "zdr": True}, "usage": {"include": True}},
    )
    raw = r.choices[0].message.content
    try:
        reading = json.loads(raw)
    except json.JSONDecodeError:
        reading = {"raw": raw}
    usage = r.usage.model_dump() if r.usage else {}
    result = {"meeting": meeting_id, "start_s": start, "end_s": end, "model": CLOUD_AUDIO_LLM,
              "seconds": round(time.time() - t0, 1), "usage": usage, "reading": reading}
    slug = CLOUD_AUDIO_LLM.split("/")[-1]
    (stage_dir("audio_check") / f"{meeting_id}_{int(start)}-{int(end)}.{slug}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2)[:4000])


if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
