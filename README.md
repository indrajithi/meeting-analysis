# Meeting analysis

Analyse how one person communicates across their recorded meetings, with an audio clip and a transcript excerpt behind every finding.

You point it at a folder of meeting recordings and transcripts. It tells you how much you speak, how your points land, how each colleague treats you and you them, how that changed week by week, and which moments mattered. The output is a set of tables and a private HTML report with play buttons.

| | |
|---|---|
| **Status** | Early release. Built and run on one project of 28 meetings; not yet re-run end to end from a fresh clone |
| **Runs on** | macOS with Apple Silicon (the transcription step uses MLX), Python 3.12 |
| **Recorder** | Built for Fathom, with the download code included. Any recorder works if you use the same folder layout |
| **Cost** | About 7 USD of cloud model calls for 28 meetings; the local stages take roughly a night |
| **Licence** | MIT |

> **Privacy first.** Meeting recordings contain other people's words and often client material. This repository holds code only. Recordings, transcripts, results, reports, your config and your keys are all git-ignored. Read [docs/PRIVACY.md](docs/PRIVACY.md) before you run anything on real meetings.

![Example report page: a headline, a weekly chart, key figures, and findings that open to an audio clip with its transcript excerpt](docs/images/report-example.png)

*What a report looks like. This example is built from the bundled made-up meeting with invented numbers and synthetic speech; it contains no real recordings or results.*

## Contents

- [What you can find out](#what-you-can-find-out)
- [Quick start](#quick-start)
- [How the pipeline fits together](#how-the-pipeline-fits-together)
- [Technology used](#technology-used)
- [How the analysis is done](#how-the-analysis-is-done)
- [Limits](#limits)
- [Documentation](#documentation)
- [Repository layout](#repository-layout)

## What you can find out

| Question | Script |
|---|---|
| How much do I speak, against a fair share of the room? | `behaviour.py`, `fuse.py` |
| Do I answer the question I was asked, first, at the right length? | `answers.py` |
| When someone makes a point, do I show I understood it? | `listening.py` |
| How do I frame, structure and hedge what I say, against the team? | `language.py`, `landing.py` |
| Which of my ideas get picked up later, and by whom? | `network.py` |
| How does each colleague treat me, and how do I treat them? | `relational.py`, `people.py` |
| Is that me, or is it how the team treats everyone? | `context.py` |
| Which of my responses to pushback help, and which hurt? | `relational.py` |
| How do I sound: pitch, pace, emotion? | `prosody.py`, `ser.py`, `audio_scan.py` |
| How did all of this change week by week? | `evolution.py` |
| What were the pivotal moments? | `fuse.py`, `top_moments.py` |

## Quick start

You need: uv, ffmpeg, a Hugging Face token and an OpenRouter key. For the Fathom download you also need Node 20+ and Google Chrome. Details are in [docs/SETUP.md](docs/SETUP.md).

```bash
git clone https://github.com/indrajithi/meeting-analysis.git
cd meeting-analysis/analysis

# 1. Environment, keys, config
uv sync
cp .env.example .env && chmod 600 .env        # add HF_TOKEN and OPENROUTER_API_KEY
cp config.example.toml config.toml            # say who you are and who your team is

# 2. Local models (about 10 GB)
cd scripts && uv run python fetch_models.py

# 3. Meetings: download yours (docs/FATHOM.md) or copy the synthetic sample
mkdir -p ../../meetings && cp -R ../../examples/meetings/* ../../meetings/

# 4. Parse the transcripts
uv run python ingest.py && uv run python politeness.py

# 5. Everything else: four workers, then fusion and the judged layers (hours; use tmux or nohup)
mkdir -p ../work/logs && ./watchdog.sh && ./post.sh

# 6. Write work/findings.json (docs/REPORTS.md), then build and check the report
uv run python report.py && uv run python verify.py
```

The bundled sample has a transcript but no audio, so it only exercises step 4. Steps 5 and 6 need real recordings. [docs/PIPELINE.md](docs/PIPELINE.md) explains every stage and how to run one meeting on its own first.

## How the pipeline fits together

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

## Technology used

### Models

| Job | Model | Runs |
|---|---|---|
| Speech to text, word timestamps | `mlx-community/whisper-large-v3-turbo` | Locally (MLX) |
| Word alignment | `facebook/wav2vec2-base-960h` | Locally |
| Speaker diarisation and voiceprints | `pyannote/speaker-diarization-community-1` | Locally |
| Speech emotion, categories | `emotion2vec/emotion2vec_plus_large` | Locally |
| Speech emotion, valence, arousal, dominance | `MERaLiON/MERaLiON-SER-v1` | Locally |
| Text embeddings (idea uptake, restatement) | `BAAI/bge-m3` | Locally |
| Turn labels, answers, listening, language | `deepseek/deepseek-v4.1-flash` | OpenRouter |
| Whole-meeting relational reads, label cross-check | `deepseek/deepseek-v4-pro` | OpenRouter |
| Listening to the audio | `google/gemini-3.5-flash-lite`, with a stronger Gemini model on the top moments | OpenRouter |
| Local label cross-check | Gemma 4 through Ollama, 16k context | Locally |

The cloud and local language models are set in `config.toml`; swap in any model your accounts can serve.

### Libraries and tools

| Purpose | Tool |
|---|---|
| Transcription and diarisation pipeline | `mlx-whisperx`, `pyannote.audio` |
| Voice features | openSMILE (eGeMAPS v02), librosa |
| Speech emotion runtimes | FunASR, Transformers |
| Politeness and linguistic coordination | ConvoKit |
| Embeddings | sentence-transformers |
| Change points | ruptures (PELT) |
| Regressions and confidence intervals | statsmodels |
| Tables and storage | pandas, Parquet (pyarrow) |
| Model calls | OpenAI-compatible client, against OpenRouter or Ollama |
| Audio conversion and clips | ffmpeg |
| Fathom download | Node, Playwright driving your own Chrome |
| Environment | uv, Python 3.12 |

### Design choices

- **Local first.** Audio never leaves the machine except in the audio-listening stages. Text goes to the cloud only for the judged layers, through providers that state zero data retention.
- **One script per stage, files between them.** Each stage reads and writes Parquet or JSON under `analysis/work/`, skips work already done, and can be re-run alone.
- **No names in code.** Who the analysis is about, the team and the meeting types live in `config.toml`.
- **A spending cap.** `budget.py` checks cloud spend before each paid stage.

## How the analysis is done

**The idea in one line:** no single signal about a conversation is reliable, so the same meeting is measured several independent ways, and a finding is trusted only when they agree and you can hear it in the audio.

### At a glance

| Step | Question it answers |
|---|---|
| 1. Who said what, and when | Can we trust the speaker labels and timing? |
| 2. Five layers per turn | What happened, measured five different ways? |
| 3. Exchanges | What happened *between* people? |
| 4. Idea uptake and ownership | Do your ideas travel, and do you end up owning work? |
| 5. Baselines | Is this you, or is it the team and the room? |
| 6. Change over time | When did things shift? |
| 7. Behaviour to outcome | Which of your own moves work? |
| 8. Findings with evidence | Can a reader check each claim? |
| 9. Reliability | How far should anyone trust this? |

### 1. Who said what, and when

The recorder's transcript has the words and the names. Its timing is coarse, and it sometimes credits a line to the wrong person.

So each recording goes through three local steps:

1. **Transcribe again** with a timestamp on every word.
2. **Diarise:** work out who is audibly speaking at each instant, including when two people overlap.
3. **Correct the names:** build a voiceprint for each person across all meetings, and fix turns the transcript labelled wrongly.

Every later step depends on this one. Interruptions, reply gaps, talk time and voice measures are only as good as the speaker labels.

### 2. Five independent layers per turn

| Layer | What it captures | How it is measured |
|---|---|---|
| Behaviour | Talk share, turn length, questions, interruptions, reply gaps | Counted from timing and text. No model judgement |
| Voice | Pitch, loudness, pace, pauses | Acoustic features, compared with that speaker's own normal |
| Speech emotion | Emotion, plus how positive, energetic and dominant the voice is | Two separate speech models |
| Language | Intent, tone, stance toward you, face threats, politeness | A language model reading each turn in context, plus rule-based markers |
| The audio itself | How people sound; where tension rises | An audio-capable model listening in 5-minute chunks |

**A moment counts as important only when two or more layers flag it.** A sharp word that the voice does not back up is treated with caution, and so is a raised voice over friendly words.

### 3. Exchanges, not just turns

One turn rarely shows respect, dismissal or a missed point. Those show up across an exchange. Four analyses look at matched sequences.

| Analysis | The sequence it looks at | What it asks |
|---|---|---|
| **Answers** | A question to you → your reply → the next two turns | Did you answer it? Was the answer in your first sentence? Was the length right? How did the asker react? |
| **Listening** | Someone's point → your reply → what they say next | Did you show you understood? Did you engage with it? Did they have to repeat themselves? |
| **Landing** | One of your substantive turns → what follows | Was there confusion or a challenge? Did someone build on it? |
| **Relationships** | The whole meeting | For each pair, in both directions: respect, trust, dismissal, mentoring and more. For each exchange: how it ended and how you responded |

Each reading comes with turn numbers, so it can be checked against the recording.

### 4. Idea uptake and ownership

Two measures do not depend on how any turn was labelled.

- **Idea uptake.** Every substantive turn is turned into an embedding. If someone else says something very similar later, in the same meeting or within two weeks, the idea is counted as picked up. Comparing your rate with your colleagues' shows whether your ideas travel, and who carries them.
- **Ownership.** Action items in each transcript are counted by who they follow. Your share, against a fair share, shows whether you end up owning work. In practice this moved earlier than talk time did, so it is a useful early signal.

### 5. Compare with the right baseline

A raw number means little. Three comparisons give it meaning.

| Comparison | Why | Illustrative example |
|---|---|---|
| **Against your team** | A habit everyone shares is culture, not your problem | You hedge in half your statements; your colleagues in a third |
| **Against how each person treats everyone else** | Separates "they are hard on me" from "they are like that with everyone" | A colleague interrupts you twice as often as they interrupt others |
| **Against a fair share of the room** | Meeting sizes vary | Talk time is divided by an equal split, so 1.0 is a fair share in a room of three or of eight |

### 6. Follow it over time

1. Each measure is reduced to **one value per meeting**, so long meetings do not dominate.
2. Those are averaged over a **trailing two-week window**, stepped weekly, with an uncertainty band.
3. Trends are **re-tested with meeting type and size held constant**. This separates a real change in you from a change in which meetings you attended.
4. **Change-point detection** marks the weeks where several measures shift together. Those weeks become the phases of the story.

### 7. Link behaviour to outcome

This step turns description into advice. Every exchange has an outcome, so the pipeline can count which of your own moves worked.

| What is counted | Illustrative result |
|---|---|
| Your responses to pushback, by whether they helped or hurt | Committing out loud helped most times; going quiet almost never did |
| How you opened a turn, by what happened next | Outcome-first turns were rarely challenged; problem-first turns often caused confusion |
| The kind of answer you gave, by the asker's reaction | Partial answers got a bad reaction twice as often as direct ones |

The advice comes from your own record, not from general rules about communication.

### 8. Write the findings, with evidence for every claim

The pipeline produces tables. It does not write the story.

1. A person or an agent reads the tables, and optionally a close reading of each transcript.
2. They write each finding as a claim, with its numbers.
3. **Every claim must point at a meeting and a turn.** A claim with no evidence is dropped.
4. The report cuts an audio clip of up to 45 seconds for each, and shows it beside the transcript excerpt.

A verification step then fails the report if a claim lacks evidence, a clip does not play, a quoted phrase is not in any transcript, or anything comes from an excluded meeting.

### 9. Measure how far to trust it

The judgements come from models, so their reliability is measured. A few meetings are labelled again by a second model and by a stronger one, and the agreement is reported.

In the original run the agreement was moderate: 61% on intent and 82% on tone. So trust the direction of a finding more than its exact percentage, and always give the count behind a percentage.

### One finding, traced through the steps

An illustrative finding: *"When you go quiet after being cut off, it costs you."*

1. **Step 1** establishes that someone started speaking over you and that you stopped within 1.5 seconds.
2. **Step 2** shows your next turns in that meeting getting shorter, with nothing unusual in your voice.
3. **Step 3** records the exchange as a challenge, your response as "withdrew", and the effect as "hurt".
4. **Step 5** checks that this colleague cuts others off less often than they cut you off.
5. **Step 7** counts every time you withdrew, and how often that helped or hurt.
6. **Step 8** attaches the clip, so you can hear the moment yourself.

## Limits

- **It does not see outside the recorded meetings:** side conversations, messages, workload.
- **It finds correlations, not causes.** It can show that a move tends to go badly, not prove why.
- **It rests on a few dozen meetings, labelled mostly by one model.** A second model agreed with it only moderately, so trust directions more than exact percentages.
- **It reads behaviour, not intent.** A colleague scored as "dismissive" may simply have been short of time.
- **Speaker labels are noisy** when several people share one microphone. `speaker_id.py` corrects many, not all.
- **The findings are written by a person or an agent**, from the tables. The pipeline produces evidence, not the story.
- **The Fathom downloader automates the web app with your own login.** Check Fathom's terms before you use it, and expect it to break when the app's pages change.
- **Tested on macOS with Apple Silicon only.**

Treat the output as a well-evidenced starting point for reflection. Listen to the clip before you believe a claim.

## Documentation

| Document | What it covers |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | Prerequisites, accounts, keys, models, configuration |
| [docs/FATHOM.md](docs/FATHOM.md) | Downloading recordings and transcripts from Fathom; using another recorder |
| [docs/PIPELINE.md](docs/PIPELINE.md) | Every stage: what it does, how to run it, what it writes, time and cost |
| [docs/DATA.md](docs/DATA.md) | The output tables and their columns |
| [docs/REPORTS.md](docs/REPORTS.md) | Building the report, the evidence rule, the checks, and recipes for further reports |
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

## Licence

MIT. See [LICENSE](LICENSE). The models and libraries the pipeline downloads have their own licences and terms.
