# Data reference

Everything the pipeline writes is under `analysis/work/`, as Parquet or JSON. Read a table with:

```python
import pandas as pd
turns = pd.read_parquet("analysis/work/fused/turns.parquet")
```

## Identifiers

| Name | Form | Example |
|---|---|---|
| `meeting_id` | The meeting's folder name | `2026-01-05 Weekly Product Sync` |
| `turn_idx` | Position of the turn in its meeting, from 0 | `42` |
| `utterance_id` | `<date>-<call id>-<turn, 4 digits>` | `2026-01-05-123456789-0042` |

An evidence item anywhere in the project is a meeting id plus a turn, or a range of turns.

## Stage outputs

| Path | Contents |
|---|---|
| `utterances.parquet` | One row per transcript turn: speaker, raw speaker, start and end seconds, text, word count, `is_me`, `mentions_me` |
| `action_items.parquet` | Action items from the transcript, with the speaker they follow |
| `meetings.parquet` | One row per meeting: date, title, type, duration, whether audio exists |
| `words/<meeting>.parquet` | Recognised words with start, end, voice cluster and name |
| `diarization/<meeting>.parquet` | Speech segments with cluster and name; overlaps kept |
| `behaviour/<meeting>.json` | Per-speaker talk time, turns, questions, hedges, interruptions, reply gaps |
| `prosody/<meeting>.parquet` | Per-turn pitch, loudness, voice quality, pace, pauses |
| `ser/<meeting>.parquet` | Per-turn emotion probabilities from two models, plus valence, arousal, dominance |
| `politeness/*.parquet` | Per-turn politeness markers; per-pair coordination |
| `labels_cloud/<meeting>.parquet` | Per-turn model labels |
| `audio_scan/<meeting>.jsonl` | One line per 5-minute chunk |
| `relational/<meeting>.json` | The whole-meeting relational read |
| `qual/<meeting>.json` | The optional close reading |
| `logs/` | Worker and post-processing logs |

## Fused tables (`work/fused/`)

### `turns.parquet`: one row per turn

| Column | Meaning |
|---|---|
| `utterance_id`, `meeting_id`, `date`, `turn_idx` | Identity |
| `meeting_type` | From your title rules |
| `speaker`, `speaker_transcript`, `voice_relabelled` | Voice-corrected name, the transcript's name, whether they differ |
| `start_s`, `end_s`, `voiced_s` | Timing; `voiced_s` is the speaker's own audible speech |
| `text`, `words` | The words and their count |
| `is_me`, `mentions_me` | Whether you spoke; whether someone else named you |
| `intent` | inform, ask, propose, clarify, agree, instruct, push_back, commit, praise, defer, reassure, joke, backchannel, other |
| `tone` | warm, neutral, enthusiastic, assertive, curt, defensive, frustrated, anxious, sarcastic, dismissive, apologetic, uncertain |
| `target` | Who the turn is addressed to or about |
| `stance_to_me` | −2 hostile to 2 supportive, when the turn responds to you or is about you |
| `my_stance_to_target` | The same scale, for your own turns |
| `face_threat`, `repair` | Whether the turn threatens someone's standing; whether it repairs one |
| `evidence`, `confidence` | The model's supporting quote and confidence |
| `pitch_mean`, `loudness_mean`, `words_per_min`, `mean_pause_s`, `hnr` and their `z_` forms | Voice measures, raw and against the speaker's own baseline |
| `e2v_*`, `mer_*` | Speech emotion scores from the two models |

### `meetings.parquet`: one row per meeting, your metrics

`me_talk_share`, `me_talk_share_vs_fair` (1.0 is an equal share), `me_turns`, `me_mean_turn_words`, `me_question_turn_rate`, `me_hedges_per_100w`, `me_directives_per_100w`, `me_interrupted_per_h`, `me_interrupts_per_h`, `me_median_reply_gap_s`, the share of your turns by intent (`me_intent_*`) and tone (`me_*_rate`), `others_stance_mean`, and your voice z-scores.

### Other tables

| Table | One row per | Key columns |
|---|---|---|
| `pairs.parquet` | Meeting and person | Their stance to you, yours to them, interruptions both ways |
| `moments.parquet` | 60-second window | Which channels flagged it (text, voice, behaviour, audio scan), score |
| `top_moments.parquet` | Chosen moment | Source, priority, summary |
| `answers.parquet` | Question put to you | `answered` (direct, partial, neighbouring, deflected, not_answered), `answer_first`, `length_fit`, `asker_reaction`, `better_answer` |
| `listening.parquet` | Point and reply | `acknowledged`, `engagement` (built_on, answered, own_agenda, disagreed_engaging, disagreed_past_it), `addressed_underlying`, `inquiry`, `speaker_after`, `is_me` |
| `language_turns.parquet` | Substantive turn | `framing`, `abstraction`, `structure`, `clarity`, `concision`, `assertion`, `evidence`, `reasoning_move`, `connection`, `question_type`, `rewrite` |
| `language_profile.parquet` | Speaker and month | Pronoun rates, hedges, vagueness, certainty, fillers, repeats, sentence length |
| `landing_turns.parquet` | Your substantive turn | The language columns plus `confused`, `challenged`, `agreed_or_built`, `echoed` |
| `setting_profile.parquet` | Meeting type | Your metrics there, and minutes before you first speak |
| `uptake_turns.parquet` | Substantive turn | `echoed`, `echo_later_meeting`, `best_echo_speaker` |
| `network_edges.parquet` | Month and pair | Responses, mean stance, interruptions |
| `network_positions.parquet` | Month and person | Centrality, share of exchanges against a fair share |
| `relational_stances.parquet` | Meeting, pair, stance | Score 0 to 3 for each stance in the taxonomy, with evidence |
| `relational_sequences.parquet` | Exchange | `type`, `initiator`, `outcome`, `my_response`, `effect` (helped, neutral, hurt), `better_move` |
| `relational_inner_states.parquet` | Inferred feeling | `who`, `feels`, `expressed_as`, `toward`, `intensity`, `reading` |
| `relational_climate.parquet` | Meeting | Psychological safety, tension, power structure, `my_position` |
| `baseline_treatment.parquet` | Person | How they treat you against how they treat everyone else |
| `trend_adjusted.parquet` | Metric | Slope per 30 days, controlled for meeting type and size, with confidence interval |
| `ownership.parquet` | Month | Action items that are yours against a fair share |
| `absent_mentions.parquet` | Turn | What is said about you in meetings where you did not speak |
| `evolution.parquet` | Metric and week | Value with a 90% band; `thin` marks weeks with few meetings |
| `people.json` | Colleague | Everything above, joined |

## The relational taxonomy

`relational.py` scores each directed pair on fixed stances in six families: regard (respect, trust, recognition, engagement, voice invited), power (direction, supervision, influence, deference, casting), friction (challenge, dismissal, public correction, reframing over, silencing, condescension), affiliation (warmth, mentoring, protectiveness, repair, teasing), guard (defensiveness, withdrawal, rivalry) and affect (impatience, resentment, contempt, anger). The definitions sent to the model are in `STANCES` at the top of the script.

Your responses in an exchange are drawn from a fixed list (`MY_RESPONSES`): accept and adapt, ask a clarifying question, justify with detail, concede, persist with evidence, offer an alternative, commit to an action, summarise crisply, withdraw or go quiet, and others. Counting these by `effect` shows which of your habits help.
