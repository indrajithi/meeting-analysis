# Setup

## 1. What you need

| Requirement | Why | Notes |
|---|---|---|
| macOS on Apple Silicon, 16 GB RAM or more | Speech recognition runs on MLX | 32 GB if you want the local language model as well |
| About 15 GB of free disk | Model files, plus a 16 kHz copy of each recording | |
| [uv](https://docs.astral.sh/uv/) and Python 3.12 | Python environment | `brew install uv` |
| ffmpeg | Audio conversion and clips | `brew install ffmpeg` |
| Node 20 or later, Google Chrome | The Fathom downloader | Not needed if you bring your own files |
| Hugging Face account and token | The diarisation model is gated | Free |
| OpenRouter account and key | Cloud labelling and audio stages | Optional if you run everything locally |
| [Ollama](https://ollama.com) | Local language model | Optional |

On Linux or Intel Macs the speech recognition step will not run as written, because `diarize.py` uses `mlx-whisperx`. Everything after transcription is platform-neutral.

## 2. Install

```bash
git clone https://github.com/indrajithi/meeting-analysis.git
cd meeting-analysis/analysis
uv sync
```

`uv sync` creates `analysis/.venv` from `pyproject.toml` and `uv.lock`.

## 3. Keys

```bash
cp .env.example .env
chmod 600 .env
```

Fill in `analysis/.env`:

- **`HF_TOKEN`**: create a read token at huggingface.co, then open the page for `pyannote/speaker-diarization-community-1` and accept its terms. Without that the download fails with a 403.
- **`OPENROUTER_API_KEY`**: create a key at openrouter.ai and add a few dollars of credit.
- **`OPENROUTER_BASELINE_USAGE`**: optional. Run `uv run python scripts/budget.py` once; it prints your account's total usage. Put that number here so the budget check counts only this project.

`.env` is git-ignored. Never paste keys into `config.toml` or a script.

## 4. Configuration

```bash
cp config.example.toml config.toml
```

Edit `analysis/config.toml`:

| Section | Key | Meaning |
|---|---|---|
| `[me]` | `name` | Your name exactly as the recorder writes it in transcripts |
| `[me]` | `aliases` | Nicknames colleagues use, so mentions of you are found |
| `[team]` | `core` | The frequent colleagues you are compared with |
| `[meetings]` | `excluded` | Meeting folders to leave out of every stage |
| `[meetings]` | `duplicates` | Second recordings of a session already present |
| `[meetings]` | `org_suffixes` | Workspace tags to strip from display names |
| `[meeting_types]` | one list per type | Title keywords that assign a meeting type |
| `[validation]` | two lists | Meetings used for the label reliability checks |
| `[models]` | four names | Which language and audio models to call |

Every script stops with a clear message if `config.toml` is missing.

Meeting types matter: several measures are compared by type, and the report shows how you behave in each. Keep the four type names and change the keywords to match your own meeting titles. Run `ingest.py` and read the "meeting types" count it prints to check your rules.

## 5. Models

```bash
cd scripts
uv run python fetch_models.py
```

This downloads the local models into the Hugging Face cache:

| Model | Use |
|---|---|
| `mlx-community/whisper-large-v3-turbo` | Speech to text |
| `facebook/wav2vec2-base-960h` | Word-level alignment |
| `pyannote/speaker-diarization-community-1` | Who is speaking when |
| `emotion2vec/emotion2vec_plus_large` | Speech emotion, categories |
| `MERaLiON/MERaLiON-SER-v1` | Speech emotion, valence, arousal, dominance |
| `BAAI/bge-m3` | Text embeddings for idea uptake and restatement |

The cloud models are named in `config.toml`. The defaults are the ones the project was run with; any chat model on OpenRouter that returns JSON works for the text stages, and any model that accepts audio input works for the audio stages.

## 6. Optional: a local language model

To label turns without sending text anywhere:

```bash
ollama pull gemma4:26b-a4b
printf 'FROM gemma4:26b-a4b\nPARAMETER num_ctx 16384\n' > Modelfile
ollama create gemma4-16k -f Modelfile
```

The 16k context variant matters on a 32 GB machine: the default context window exhausts memory. Then run `llm_label.py "<meeting>" local`. Expect it to be slow (hours per meeting on an M1 Pro) and to agree only moderately with a strong cloud model; see "Reliability checks" in [PIPELINE.md](PIPELINE.md).

## 7. Check the install

```bash
cd meeting-analysis
mkdir -p meetings && cp -R examples/meetings/* meetings/
cd analysis/scripts
uv run python ingest.py
uv run python export_text.py
```

You should see ten turns for the sample meeting, four of them by Alex Morgan, and one action item. Delete `meetings/2026-01-05 Weekly Product Sync` and `analysis/work` before loading your own meetings.
