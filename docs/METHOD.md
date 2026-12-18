# How the analysis is done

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

## Technology in detail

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
