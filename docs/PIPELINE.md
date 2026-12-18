# The pipeline

All commands run from `analysis/scripts/`. A meeting id is its folder name under `meetings/`, quoted because it contains spaces.

## Order of work

```
1. ingest.py                      parse transcripts
2. politeness.py                  text-only markers, whole corpus
3. workers, in parallel           batch.py audio · batch.py ser · batch.py labels · audio_scan.py
4. time_untimed.py                only if some transcripts had no timestamps
5. export_text.py + close reading optional, see "The close reading"
6. post.sh                        speaker correction, fusion, judged layers, evolution, reliability checks
7. people.py                      per-colleague dossiers
8. write work/findings.json       you or an agent, from the tables
9. report.py, verify.py           build and check the report
```

## The quick way

```bash
cd analysis/scripts
uv run python ingest.py
uv run python politeness.py
mkdir -p ../work/logs
./watchdog.sh && ./post.sh        # hours; run it under nohup or tmux
uv run python people.py
```

`watchdog.sh` starts the four workers, restarts any that die (three attempts each), and exits when all have finished. `post.sh` then runs every later stage in order, logs each to `work/logs/post.log`, and carries on past a failing step. Read that log when it ends: a line starting `FAIL` names the step, and `work/logs/post.<step>.out` has its output.

To try one meeting end to end first:

```bash
./run_meeting.sh "2026-01-05 Weekly Product Sync" cloud
```

## Stages

### 1. Ingest

| | |
|---|---|
| Script | `ingest.py` |
| Does | Parses every `transcript.txt` into speaker turns, normalises names, assigns a meeting type from the title, extracts action items, flags turns that mention you |
| Writes | `work/utterances.parquet`, `work/action_items.parquet`, `work/meetings.parquet` |
| Cost | Seconds, local |

Re-run it whenever you add meetings. It rebuilds the three tables from scratch.

### 2. Transcription and speakers

| Script | Does | Writes |
|---|---|---|
| `diarize.py "<meeting>"` | Speech to text with word timestamps (Whisper large v3 turbo on MLX), forced alignment, diarisation (pyannote), then maps each voice cluster to a name by time overlap with the transcript | `work/words/`, `work/diarization/` |
| `time_untimed.py` | Gives times to transcripts that had none, by aligning their words to the recognised words | updates `work/utterances.parquet` |
| `speaker_id.py` | Builds a voiceprint per person from clean clusters across meetings and re-assigns clusters and turns whose transcript name looks wrong | `work/speaker_id/`, updates `work/diarization/` |

Transcription with diarisation is the slowest local step. If pyannote fails on the GPU for an operation, the script falls back to CPU.

Why re-transcribe when the recorder already has a transcript? The recorder's transcript gives the words and names; the local pass gives word-level timing and who is audibly speaking at each instant, including overlaps. Interruptions, reply gaps and voice measures need that.

### 3. Signals without model judgement

| Script | Measures | Writes |
|---|---|---|
| `behaviour.py "<meeting>"` | Talk share, turn count and length, questions, hedges, directives, interruptions per pair, reply gap, who follows whom | `work/behaviour/` |
| `prosody.py "<meeting>"` | Pitch, loudness, voice quality, pace and pauses per turn (openSMILE eGeMAPS v02), on the speaker's own diarised speech | `work/prosody/` |
| `politeness.py` | Politeness strategies per turn and linguistic coordination per pair (ConvoKit) | `work/politeness/` |
| `network.py` | Idea uptake: is a turn of 25 words or more echoed later by someone else (cosine similarity 0.72 or more, same meeting or within 14 days). Also the who-responds-to-whom network per month | `work/fused/uptake_*`, `network_*` |

An interruption is counted when a second speaker starts during the first speaker's speech and the first stops within 1.5 seconds.

Voice features are stored raw and turned into z-scores at fusion, against each speaker's own baseline, so a naturally loud person is not read as agitated.

### 4. Speech emotion

`ser.py "<meeting>"` scores each turn with two independent models: emotion2vec+ large (nine categories) and MERaLiON-SER (seven categories plus valence, arousal and dominance). Long turns are split into 15-second windows and averaged. Writes `work/ser/`.

Treat these as weak signals. They are most useful when they agree with the text labels at the same moment.

### 5. Language-model labels

| Script | Model | Produces | Writes |
|---|---|---|---|
| `llm_label.py "<meeting>" cloud` | `cloud_text` | Per turn: intent, tone, emotions, target, stance toward you, your stance toward the target, face threat, repair, evidence quote, confidence | `work/labels_cloud/` |
| `llm_label.py "<meeting>" local` | `local_text` on Ollama | The same labels | `work/labels_local/` |
| `llm_label.py "<meeting>" cloud_strong` | `cloud_text_strong` | The same labels | `work/labels_cloud_strong/` |
| `audio_scan.py` | `cloud_audio` | Listens to every meeting in 5-minute chunks: how each person sounds, tension, timestamped moments | `work/audio_scan/` |
| `audio_check.py "<meeting>" <start_s> <end_s>` | `cloud_audio` | A reading of one moment | `work/audio_check/` |

Turns are labelled in overlapping windows of 30 so each label sees the surrounding exchange; only the centre of each window is kept. Calls use temperature 0.1 and JSON output.

### 6. Fusion

`fuse.py` joins every layer.

| Table | One row per |
|---|---|
| `work/fused/turns.parquet` | Turn, with text labels, voice z-scores and emotion scores |
| `work/fused/meetings.parquet` | Meeting, with your metrics |
| `work/fused/pairs.parquet` | Meeting and person: stance and interruptions both ways |
| `work/fused/moments.parquet` | 60-second window, with the channels that flagged it |
| `work/fused/changepoints.json` | Meetings where your metrics shift |

Share measures are divided by an equal split among active speakers (three turns or more), so 1.0 means a fair share whatever the size of the room.

### 7. Judged layers

Each of these sends matched excerpts to the cloud text model and writes to `work/fused/`.

| Script | Question | Main output |
|---|---|---|
| `answers.py` | When you are asked a question: answered, answer first, length fit, the asker's reaction, a crisper answer | `answers.parquet` |
| `listening.py` | When someone makes a point: did the reply acknowledge it, engage with it, address the interest behind it. Your replies against the team's | `listening.parquet` |
| `language.py` | Framing, abstraction, structure, clarity, concision, assertion, evidence, reasoning, plus a clearer rewrite of unclear turns. Also computed counts for every speaker | `language_turns.parquet`, `language_profile.parquet` |
| `landing.py` | For each of your substantive turns, what happened next: confused, challenged, built on, echoed later. Regressions relate delivery to reception | `landing_turns.parquet`, `setting_profile.parquet` |
| `relational.py` | A strong model reads each whole meeting: a fixed taxonomy of stances for each pair in both directions, exchanges with their outcome and your response, inner states, climate | `relational_*.parquet` |
| `top_moments.py` | Picks the most important moments and gets a stronger audio model's reading | `top_moments.parquet` |

`language.py --computed-only` skips the model and keeps the counts.

`language.py` tells the model to judge English only for whether it impedes understanding, with Indian English treated as the norm. Edit that line in the prompt for your own variety of English.

### 8. Context and time

| Script | Does |
|---|---|
| `context.py` | Separates you from team culture: how each person treats you against how they treat everyone else. Regresses each metric on time, controlling for meeting type and size. Counts action items owned by month. Collects what is said about you when you are silent |
| `evolution.py` | Puts every layer on one weekly timeline: a trailing 14-day window (21 for per-person measures), averaged per meeting first, with a 90% band from resampling meetings. Finds change points |
| `people.py` | Joins everything known about each colleague into one dossier |

## The close reading (optional)

Numbers miss subtext. The project also had each meeting read closely, in full, by an agent (or a person) following `analysis/prompts/qual_brief.md`, which asks for one JSON file per meeting in `work/qual/`.

```bash
uv run python export_text.py      # writes work/text/<meeting>.txt with turn numbers
```

Give those files and the brief to a capable model or reader. The reading feeds two things: moments rated 4 or 5 become candidates in `top_moments.py`, and the notes are the best starting point for writing `findings.json`. The pipeline runs without it.

## Budget

```bash
uv run python budget.py 9.0       # exit 0 if project spend is under 9 USD
```

`post.sh` calls this before each cloud stage with a threshold, most valuable stages first, and skips a stage when the threshold is passed. Edit the thresholds in `post.sh` to fit your cap.

What the original run spent, with the default models, on 28 meetings and about 20 hours of audio:

| Stages | Cost |
|---|---|
| Turn labels, audio scan, answers, listening and language together | about 4 USD |
| Top moments, stronger audio model | about 1 USD |
| Relational reads, strong model | 1 to 2.5 USD |
| Strong-model label check on one meeting | about 0.4 USD |
| **Total** | **about 7 USD** |

Model prices change; check them before a large run.

## Reliability checks

A label from one model is one opinion. Two checks measure how far to trust it.

1. **Local against cloud.** Name two or three contrasting meetings under `[validation] local_check_meetings`. `post.sh` labels them with the local model and `compare_labels.py` reports agreement and Cohen's kappa.
2. **Strong against default.** The same, with `strong_check_meetings` and the stronger cloud model.

```bash
uv run python compare_labels.py "<meeting>" ["<meeting>" ...]
uv run python compare_labels.py --labels_cloud_strong "<meeting>"
```

In the original run the local model agreed with the cloud model on 61% of intent labels (kappa 0.54) and 82% of tone labels (kappa 0.42). That is moderate. State your own figures in any report you write.

## Re-running and adding meetings

- Every per-meeting stage skips meetings whose output file exists. Delete the file to redo it.
- After adding meetings: run `ingest.py`, the workers, then `post.sh` again. `fuse.py` and the later stages rebuild their tables from everything present.
- After changing `[me]`, `[team]` or the meeting types: re-run from `ingest.py`.
- `checkpoint.sh` commits `work/` every 15 minutes during a long run. Use it only in a private, local repository that holds your results, never in a clone of this public one.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `Missing .../config.toml` | Copy `config.example.toml` to `config.toml` |
| 403 when downloading the diarisation model | Accept the model's terms on its Hugging Face page |
| A worker restarts three times and the watchdog gives up | Read `work/logs/batch_<mode>.log` and the per-stage log it names |
| `KeyError: 'OPENROUTER_API_KEY'` | Add the key to `analysis/.env`, or skip the cloud stages |
| Local model runs out of memory | Use the 16k context variant described in SETUP.md |
| You have almost no talk time in a meeting you spoke in | The transcript credited your lines to someone else; run `speaker_id.py`, then redo behaviour, prosody and ser for that meeting |
| All meetings are `one_to_one_or_adhoc` | Your `[meeting_types]` keywords do not match your titles |
