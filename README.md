# Meeting analysis

Analyse how one person communicates across their recorded meetings, with an audio clip and a transcript excerpt behind every finding.

You point it at a folder of meeting recordings and transcripts. It tells you how much you speak, how your points land, how each colleague treats you and you them, how that changed week by week, and which moments mattered. The output is a set of tables and a private HTML report with play buttons.

It was built for meetings recorded with Fathom, and it includes the code to download them. Any recorder works if you put its files in the same folder layout.

> **Privacy first.** Meeting recordings contain other people's words and often client material. This repository holds code only. Recordings, transcripts, results, reports, your config and your keys are all git-ignored. Read [docs/PRIVACY.md](docs/PRIVACY.md) before you run anything on real meetings.

## What you can do with it

| Question | Where it comes from |
|---|---|
| How much do I speak, against a fair share of the room? | `behaviour.py`, `fuse.py` |
| Do I answer the question I was asked, first, at the right length? | `answers.py` |
| When someone makes a point, do I show I understood it? | `listening.py` |
| How do I frame, structure and hedge what I say, against the team? | `language.py`, `landing.py` |
| Which of my ideas get picked up later, and by whom? | `network.py` |
| How does each colleague treat me, and how do I treat them? | `relational.py`, `context.py`, `people.py` |
| Is that me, or is it how the team treats everyone? | `context.py` |
| Which of my responses to pushback help, and which hurt? | `relational.py` |
| How do I sound: pitch, pace, emotion? | `prosody.py`, `ser.py`, `audio_scan.py` |
| How did all of this change week by week? | `evolution.py` |
| What were the pivotal moments? | `fuse.py`, `top_moments.py` |

## How it works

```
Fathom ──fathom-sync──▶ meetings/<date title>/{audio.mp3, transcript.txt, meta.json}
                              │
                         ingest.py ──▶ turns, action items, meetings
                              │
   ┌──────────── local, no model judgement ────────────┐   ┌──── models ────┐
   diarize · speaker_id · behaviour · prosody ·            ser (speech emotion, local)
   politeness · network (embeddings)                       llm_label, answers, listening,
                                                           language, relational (cloud text)
                                                           audio_scan, top_moments (cloud audio)
                              │
                          fuse.py ──▶ work/fused/*.parquet
                              │
             context · landing · evolution · people
                              │
              report.py ──▶ report/index.html + clips   ──▶ verify.py
```

Speech recognition, diarisation, voice features and speech emotion run on your machine. Judgement of meaning (intent, tone, stance, answer quality) uses language models through OpenRouter, or a local model through Ollama if you want nothing to leave the machine.

## Quick start

Prerequisites, in short: macOS on Apple Silicon, Python 3.12 with [uv](https://docs.astral.sh/uv/), ffmpeg, Node 20+ and Google Chrome (for the Fathom download), a Hugging Face token, and an OpenRouter key. Details and alternatives are in [docs/SETUP.md](docs/SETUP.md).

```bash
git clone https://github.com/indrajithi/meeting-analysis.git
cd meeting-analysis

# 1. Python environment and models (about 10 GB of model files)
cd analysis
uv sync
cp .env.example .env && chmod 600 .env        # add HF_TOKEN and OPENROUTER_API_KEY
cp config.example.toml config.toml            # say who you are and who your team is
cd scripts && uv run python fetch_models.py && cd ../..

# 2. Get your meetings (see docs/FATHOM.md), or try the bundled synthetic sample
mkdir -p meetings && cp -R examples/meetings/* meetings/

# 3. Parse the transcripts
cd analysis/scripts
uv run python ingest.py
```

The sample has no audio, so it only exercises the text stages. With real meetings, continue with the full run in [docs/PIPELINE.md](docs/PIPELINE.md): three long-running workers, then `post.sh`, then the report.

## Documentation

| Document | What it covers |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | Prerequisites, accounts, keys, models, configuration |
| [docs/FATHOM.md](docs/FATHOM.md) | Downloading recordings and transcripts from Fathom; using another recorder |
| [docs/PIPELINE.md](docs/PIPELINE.md) | Every stage: what it does, how to run it, what it writes, time and cost |
| [docs/DATA.md](docs/DATA.md) | The output tables and their columns |
| [docs/REPORTS.md](docs/REPORTS.md) | Building the report, the evidence rule, the checks, and writing your own analyses |
| [docs/PRIVACY.md](docs/PRIVACY.md) | What leaves your machine, consent, and what never to commit |

## Repository layout

```
fathom-sync/            Fathom downloader (Node, drives your own signed-in Chrome)
fathom-audio.sh         Single-call audio download with a cookie file
analysis/
  pyproject.toml        Python dependencies (uv)
  config.example.toml   Who the analysis is about, team, meeting types, models
  .env.example          Keys
  scripts/              One script per stage, plus the orchestration shell scripts
  prompts/              Brief for the optional close reading of each meeting
  examples/             Example findings and requirements files for the report
examples/meetings/      One synthetic meeting in the expected folder layout
docs/                   Documentation
meetings/               Your recordings (git-ignored, created by you)
analysis/work/          All outputs (git-ignored)
analysis/report/        The built report (git-ignored)
```

## Cost and time

On a 32 GB M1 Pro, for 28 meetings (about 20 hours of audio):

- Local stages took roughly one night.
- Cloud stages cost about 7 USD through OpenRouter with the default models.
- `budget.py` stops cloud stages when your cap is reached.

## Limits you should know

- **One model made most of the judgements.** A second, local model agreed with it only moderately (61% on intent, 82% on tone, on 101 turns). Trust directions more than exact percentages.
- **Speaker labels are noisy** when several people share one microphone. `speaker_id.py` corrects many, not all.
- **It finds correlations in a small number of meetings.** It does not prove why something happened.
- **Findings are written by a person or an agent**, from the tables. The pipeline produces evidence; it does not write the story for you.
- **Tested on macOS with Apple Silicon only.** The speech recognition step uses MLX.
- **The Fathom downloader automates the web app.** It will break when the app's pages change.

## What is not included

The original project also had several follow-up reports (relationships, personality, action plan, a practice course). They were written by hand around one person's meetings and name real colleagues, so they are not published. [docs/REPORTS.md](docs/REPORTS.md) describes how each was built from the tables so you can make your own.

## Licence

MIT. See [LICENSE](LICENSE). The models and libraries the pipeline downloads have their own licences and terms.
