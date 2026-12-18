"""Download every Hugging Face model the pipeline needs into the shared HF cache."""
import os
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()
token = os.environ.get("HF_TOKEN")

MODELS = {
    "mlx-community/whisper-large-v3-turbo": "speech-to-text on Apple Silicon",
    "pyannote/speaker-diarization-community-1": "speaker diarization (gated)",
    "emotion2vec/emotion2vec_plus_large": "categorical speech emotion",
    "MERaLiON/MERaLiON-SER-v1": "emotion + arousal/valence/dominance",
    "BAAI/bge-m3": "multilingual text embeddings",
    "facebook/wav2vec2-base-960h": "word-level forced alignment",
}

for repo, purpose in MODELS.items():
    try:
        path = snapshot_download(repo, token=token)
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs) / 1e9
        print(f"OK   {repo:45s} {size:5.2f} GB  ({purpose})", flush=True)
    except Exception as e:
        print(f"FAIL {repo:45s} {type(e).__name__}: {str(e)[:200]}", flush=True)
