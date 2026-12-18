"""Shared paths, configuration and helpers for every pipeline stage."""
import os
import re
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
MEETINGS = ROOT / "meetings"
ANALYSIS = ROOT / "analysis"
WORK = ANALYSIS / "work"
load_dotenv(ANALYSIS / ".env")

SR = 16000

# Who the analysis is about, who they are compared with and how meetings are grouped all come from
# analysis/config.toml, so the code carries no names. Copy config.example.toml and edit it.
_CONFIG_FILE = ANALYSIS / "config.toml"
if not _CONFIG_FILE.exists():
    raise SystemExit(f"Missing {_CONFIG_FILE}. Copy analysis/config.example.toml to analysis/config.toml and edit it.")
CONFIG = tomllib.loads(_CONFIG_FILE.read_text())
ME = CONFIG["me"]["name"]
ME_ALIASES = [a for a in CONFIG["me"].get("aliases", []) if a]
# Short text added to prompts so the model recognises nicknames used in the room.
ME_ALSO = f" (also called {', '.join(ME_ALIASES)})" if ME_ALIASES else ""
# Matches any way colleagues refer to the focal speaker by name.
MENTION_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in [ME.split()[0], *ME_ALIASES]) + r")\b", re.I)
# Frequent colleagues: the comparison group for speech and listening measures.
TEAM = list(CONFIG.get("team", {}).get("core", []))
# Workspace tags that the recorder appends to display names, e.g. "Sam Lee (acme)".
ORG_SUFFIXES = list(CONFIG.get("meetings", {}).get("org_suffixes", []))
# Ordered title-keyword rules; the first matching type wins.
MEETING_TYPES = CONFIG.get("meeting_types", {})
DEFAULT_MEETING_TYPE = "one_to_one_or_adhoc"
VALIDATION = CONFIG.get("validation", {})

# Model choices live here so a full run and a dry run always use the same ones.
ASR_MODEL = "mlx-community/whisper-large-v3-turbo"
DIAR_MODEL = "pyannote/speaker-diarization-community-1"
SER_CATEGORICAL = "emotion2vec/emotion2vec_plus_large"
SER_DIMENSIONAL = "MERaLiON/MERaLiON-SER-v1"
_MODELS = CONFIG.get("models", {})
LOCAL_LLM = _MODELS.get("local_text", "gemma4-16k")  # 16k context: the default 262k window exhausts 32 GB RAM
CLOUD_TEXT_LLM = _MODELS.get("cloud_text", "deepseek/deepseek-v4.1-flash")
STRONG_TEXT_LLM = _MODELS.get("cloud_text_strong", "deepseek/deepseek-v4-pro")
CLOUD_AUDIO_LLM = _MODELS.get("cloud_audio", "google/gemini-3.5-flash-lite")


# Meeting folders left out of every stage (kept on disk; remove from config.toml to include).
EXCLUDED = set(CONFIG.get("meetings", {}).get("excluded", []))


def stage_dir(stage: str) -> Path:
    d = WORK / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def meeting_turns(meeting_id: str) -> pd.DataFrame:
    u = pd.read_parquet(WORK / "utterances.parquet")
    return u[u.meeting_id == meeting_id].sort_values("turn_idx").reset_index(drop=True)


def wav_path(meeting_id: str) -> Path:
    return stage_dir("wav") / f"{meeting_id}.wav"


def ensure_wav(meeting_id: str) -> Path:
    """16 kHz mono PCM copy of the meeting audio; every audio model expects this format."""
    out = wav_path(meeting_id)
    if not out.exists():
        src = MEETINGS / meeting_id / "audio.mp3"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1",
                        "-ar", str(SR), "-c:a", "pcm_s16le", str(out)], check=True)
    return out


def load_wav(meeting_id: str) -> np.ndarray:
    import soundfile as sf
    audio, sr = sf.read(ensure_wav(meeting_id), dtype="float32")
    assert sr == SR
    return audio


def speaker_audio(audio: np.ndarray, spans) -> np.ndarray:
    """Concatenate the given (start, end) second spans into one clip."""
    parts = [audio[int(s * SR):int(e * SR)] for s, e in spans if e > s]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def turn_spans(meeting_id: str) -> pd.DataFrame:
    """Per Fathom turn, the audio spans where diarization hears that same speaker.

    Fathom turn boundaries include other people's back-channels and overlaps; restricting
    to the speaker's own diarized speech keeps voice measurements about the right person.
    Falls back to the raw Fathom span when diarization is not available yet.
    """
    turns = meeting_turns(meeting_id)
    diar_file = stage_dir("diarization") / f"{meeting_id}.parquet"
    diar = pd.read_parquet(diar_file) if diar_file.exists() else None
    spans = []
    for t in turns.itertuples():
        if pd.isna(t.start_s):
            spans.append([])
            continue
        if diar is None:
            spans.append([(t.start_s, t.end_s)])
            continue
        own = diar[(diar.name == t.speaker) & (diar.end > t.start_s) & (diar.start < t.end_s)]
        spans.append([(max(s, t.start_s), min(e, t.end_s)) for s, e in zip(own.start, own.end)])
    turns["spans"] = spans
    turns["voiced_s"] = [sum(e - s for s, e in sp) for sp in spans]
    return turns
