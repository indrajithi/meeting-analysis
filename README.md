# Meeting analysis

Find out how you come across in meetings, from your own recordings, with an audio clip behind every finding.

![Example report page: a headline, a weekly chart, key figures, and findings that open to an audio clip with its transcript excerpt](docs/images/report-example.png)

*An example report. It is built from a made-up meeting with invented numbers; it contains no real recordings or results.*

## About the project

Most feedback on how you communicate is someone's impression, given weeks later. This project replaces that with evidence from the meetings themselves.

You point it at a folder of recorded meetings. It works out who said what and when, then measures each turn several independent ways: counted behaviour, voice, speech emotion, language, and a model that listens to the audio. From those it works out how much you speak, whether you answer what you were asked, how your points land, how each colleague treats you, and how all of that changed week by week.

The result is a set of tables and a private HTML report. Every claim in the report opens to the moment it came from, as an audio clip with its transcript excerpt, so you can check it yourself.

It is built for one person studying their own meetings. The heavy work (speech to text, speaker separation, voice and emotion features) runs on your own machine; only transcript text and short audio segments go to cloud models, and those can be swapped for a local model.

> **Privacy.** Recordings hold other people's words. This repository is code only; recordings, results, config and keys are git-ignored. Read [docs/PRIVACY.md](docs/PRIVACY.md) before you run it on real meetings.

**Status:** early release. Built and run on one project of 28 meetings. Not yet re-run end to end from a fresh clone.

## What it answers

- How much do I speak, against a fair share of the room?
- Do I answer the question I was asked, first, and at the right length?
- When someone makes a point, do I show I understood it?
- How do I frame, structure and hedge what I say, compared with my team?
- Which of my ideas get picked up later, and by whom?
- How does each colleague treat me, and is that how they treat everyone?
- Which of my responses to pushback help, and which hurt?
- When did things change?

## How it works

No single signal about a conversation is reliable. So each meeting is measured several independent ways, and a finding is trusted only when they agree and you can hear it in the audio.

| Step | What happens |
|---|---|
| 1. Who said what, when | Each recording is transcribed again locally with word timing, speakers are separated by voice, and wrong names are corrected |
| 2. Five layers per turn | Behaviour (counted), voice, speech emotion, language, and a model listening to the audio |
| 3. Exchanges | Question and answer, point and reply, and whole-meeting reads of each relationship |
| 4. Uptake and ownership | Whether your ideas are repeated later by others, and how many action items are yours |
| 5. Baselines | You against your team; each person's treatment of you against their treatment of everyone; talk time against a fair share |
| 6. Change over time | Weekly rolling averages, trends controlled for meeting type and size, change points |
| 7. Behaviour to outcome | Which of your own moves were followed by a good or bad result |
| 8. Findings with evidence | A person or an agent writes the findings; every claim must point at a turn, shown as a clip with its transcript |
| 9. Reliability | A second and a stronger model re-label some meetings, and the agreement is reported |

### How the pieces connect

```mermaid
flowchart TD
    F["Recorded meetings<br/>(Fathom or any recorder)"] -->|fathom-sync| M["meetings/<br/>audio, transcript, metadata"]

    M --> ING["Parse transcripts<br/>ingest.py"]
    M --> DIA["Transcribe again, separate voices, fix names<br/>diarize.py, time_untimed.py, speaker_id.py"]
    ING --> T["Timed turns: who said what, when"]
    DIA --> T

    subgraph L["Five layers per turn"]
        direction LR
        B["Behaviour<br/>behaviour.py, politeness.py"]
        P["Voice<br/>prosody.py"]
        S["Speech emotion<br/>ser.py"]
        X["Language labels<br/>llm_label.py"]
        A["Audio listening<br/>audio_scan.py"]
    end
    T --> L

    L --> FU["Fused tables<br/>fuse.py"]

    subgraph J["Judged layers"]
        direction LR
        Q["Answers<br/>answers.py"]
        LI["Listening<br/>listening.py"]
        LA["Language<br/>language.py"]
        LD["Landing<br/>landing.py"]
        R["Relationships<br/>relational.py"]
        TM["Top moments<br/>top_moments.py"]
    end
    FU --> J

    subgraph C["Context and time"]
        direction LR
        N["Idea uptake<br/>network.py"]
        CX["Baselines and trends<br/>context.py"]
        EV["Weekly timeline<br/>evolution.py"]
        PE["Per-person dossiers<br/>people.py"]
    end
    FU --> C
    J --> C

    C --> W["Findings written by a person or an agent<br/>findings.json: each claim points at a turn"]
    J --> W
    W --> REP["Report with audio clips<br/>report.py, clips.py"]
    M -. audio for clips .-> REP
    REP --> V["Checks<br/>verify.py"]

    L -. second and stronger model .-> K["Reliability<br/>compare_labels.py"]
    K -.-> REP
```

Solid arrows are data flowing from one stage to the next; dotted arrows are supporting inputs. Local stages are everything down to the fused tables except the language labels and audio listening, which use cloud models by default.

The full method, with a worked example, is in [docs/METHOD.md](docs/METHOD.md).

## Technology

| Job | Tool | Runs |
|---|---|---|
| Speech to text, word timing | Whisper large v3 turbo (MLX), wav2vec2 alignment | Locally |
| Who is speaking, voiceprints | pyannote speaker diarisation | Locally |
| Voice features | openSMILE eGeMAPS, librosa | Locally |
| Speech emotion | emotion2vec+ large, MERaLiON-SER | Locally |
| Idea uptake | bge-m3 embeddings | Locally |
| Politeness and coordination | ConvoKit | Locally |
| Trends and change points | statsmodels, ruptures | Locally |
| Turn labels, answers, listening, language, relationships | DeepSeek chat models through OpenRouter, or Gemma through Ollama | Cloud or local |
| Listening to the audio | Gemini audio models through OpenRouter | Cloud |
| Fathom download | Node and Playwright, driving your own Chrome | Locally |

Python 3.12 with uv, pandas and Parquet throughout. One script per stage, with files between stages, so any stage can be re-run alone. Model names are set in `config.toml`. Exact model ids are in [docs/METHOD.md](docs/METHOD.md#technology-in-detail).

## Quick start

**You need:** macOS on Apple Silicon, [uv](https://docs.astral.sh/uv/), ffmpeg, a Hugging Face token and an OpenRouter key. For the Fathom download, also Node 20+ and Chrome. Full details: [docs/SETUP.md](docs/SETUP.md).

```bash
git clone https://github.com/indrajithi/meeting-analysis.git
cd meeting-analysis/analysis

uv sync
cp .env.example .env && chmod 600 .env        # add HF_TOKEN and OPENROUTER_API_KEY
cp config.example.toml config.toml            # who you are, who your team is

cd scripts
uv run python fetch_models.py                 # local models, about 10 GB
```

Then get your meetings into `meetings/` ([docs/FATHOM.md](docs/FATHOM.md)) and run:

```bash
uv run python ingest.py && uv run python politeness.py
mkdir -p ../work/logs && ./watchdog.sh && ./post.sh     # hours; use tmux or nohup
```

Finally, write the findings and build the report ([docs/REPORTS.md](docs/REPORTS.md)):

```bash
uv run python report.py && uv run python verify.py
```

To check your install first, copy `examples/meetings/*` into `meetings/` and run `ingest.py`. That sample has no audio, so it only tests the parsing step.

**Cost and time:** for 28 meetings (about 20 hours of audio), the local stages took roughly a night on a 32 GB M1 Pro, and the cloud stages cost about 7 USD. `budget.py` stops cloud stages at your cap.

## Limits

- It sees only the recorded meetings.
- It finds correlations, not causes.
- Most judgements come from one model. A second model agreed with it only moderately, so trust directions more than exact percentages.
- Speaker labels are noisy when people share a microphone.
- The pipeline produces evidence. Someone still has to write the findings.
- The Fathom downloader automates the web app with your login. Check Fathom's terms first, and expect it to break when the site changes.

Listen to the clip before you believe a claim.

## Documentation

| | |
|---|---|
| [SETUP](docs/SETUP.md) | Prerequisites, keys, configuration, models |
| [FATHOM](docs/FATHOM.md) | Downloading from Fathom, or using another recorder |
| [PIPELINE](docs/PIPELINE.md) | Every stage: what it does, how to run it, what it writes |
| [METHOD](docs/METHOD.md) | The method in full, and the technology in detail |
| [DATA](docs/DATA.md) | Output tables and columns |
| [REPORTS](docs/REPORTS.md) | Building and checking the report; writing your own |
| [PRIVACY](docs/PRIVACY.md) | Consent, what leaves your machine, what never to commit |

## Licence

MIT. See [LICENSE](LICENSE). Downloaded models and libraries have their own terms.
