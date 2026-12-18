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

## How the analysis is done

The method rests on one idea: no single signal about a conversation is reliable, so measure the same meeting several independent ways and only trust what they agree on.

### 1. Establish who said what, and when

The recorder's transcript gives words and names, but its timing is coarse and it sometimes credits a line to the wrong person. So each recording is transcribed again locally with word-level timestamps, and a diarisation model works out who is audibly speaking at each instant, including overlaps. Voice clusters are matched to names, then checked against a voiceprint built for each person across all meetings, and wrong names are corrected.

Everything later depends on this step. Interruptions, reply gaps, talk time and voice measures are only as good as the speaker labels.

### 2. Measure each turn in five independent layers

| Layer | What it captures | How |
|---|---|---|
| Behaviour | Talk share, turn length, questions, interruptions, reply gaps, who follows whom | Counted from timing and text; no model judgement |
| Voice | Pitch, loudness, pace, pauses, voice quality | Acoustic features, scored against each speaker's own baseline |
| Speech emotion | Emotion categories, plus valence, arousal and dominance | Two separate speech models |
| Language | Intent, tone, stance toward you, face threats, politeness markers | A language model reading each turn in context, plus rule-based markers |
| Listening to the audio | How people sound, and where tension rises | An audio-capable model hearing the whole meeting in 5-minute chunks |

A moment is flagged as important only when two or more layers mark it.

### 3. Read exchanges, not just turns

A single turn rarely shows respect, dismissal or a point being missed. Those appear across an exchange. So four further analyses work on matched sequences:

- **Answers.** Each question put to you, your reply, and the next two turns: did you answer it, was the answer first, was it the right length, and how did the asker react?
- **Listening.** Someone makes a point, you reply, they speak again: did you show you understood, did you engage with it, and did they then restate their point (a sign of not feeling heard)?
- **Landing.** For each of your substantive turns, what happened next: confusion, challenge, being built on, or the idea being repeated later by someone else.
- **Relationships.** A stronger model reads each whole meeting and scores a fixed list of stances for every pair in both directions (respect, trust, dismissal, mentoring and so on), records each exchange with how it ended and how you responded, and notes the feelings it infers, each with turn numbers as evidence.

### 4. Compare with the right baseline

A raw number means little. Three comparisons make it mean something.

- **Against your team.** Your framing, hedging, clarity and listening are scored the same way as your colleagues'. A habit everyone shares is culture, not your problem.
- **Against how each person treats everyone else.** If a colleague interrupts you often, the question is whether they interrupt everyone often.
- **Against a fair share of the room.** Talk time is divided by an equal split among active speakers, so 1.0 means a fair share whether the meeting has three people or eight.

### 5. Follow it over time

Each measure is reduced to one value per meeting, so long meetings do not dominate, then averaged over a trailing two-week window stepped weekly, with an uncertainty band from resampling meetings. Trends are re-tested with meeting type and size held constant, to separate a real change from a change in which meetings you attended. Change-point detection marks the weeks where several measures shift together; those become the phases of the story.

### 6. Link behaviour to outcome

This is what turns description into advice. Because every exchange has an outcome, the pipeline can count which of your own moves worked:

- which responses to pushback helped or hurt (asking a question, offering an alternative, going quiet);
- which ways of opening a turn got it built on, challenged or met with confusion;
- which kinds of answer satisfied the person who asked.

The advice is then drawn from your own record, not from general rules about communication.

### 7. Write the findings, with evidence for every claim

A person or an agent reads the tables, and optionally a close reading of each transcript, and writes the findings. Each claim must point at a meeting and a turn. The report cuts a clip of up to 45 seconds for each, and shows it with the transcript excerpt, so the reader can hear the moment and judge the claim.

A verification step then checks that every claim has evidence, every clip plays, every quoted phrase really appears in a transcript, and nothing comes from an excluded meeting.

### 8. Measure how far to trust it

The judgements come from models, so the pipeline measures their reliability: a subset of meetings is labelled again by a second model and by a stronger model, and the agreement is reported. In the original run the agreement was moderate, which is why the documentation says to trust the direction of a finding more than its exact percentage.

### What this method cannot do

It finds patterns in what was said and how. It does not see what happened outside the recorded meetings, it cannot prove why something happened, and it rests on a few dozen meetings labelled mostly by one model. Treat its output as a well-evidenced starting point for reflection, and listen to the clips before you believe a claim.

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
