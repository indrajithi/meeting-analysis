# Close-reading brief

Give this brief, plus the numbered transcripts in `work/text/`, to a capable model or a careful human reader. Replace `<NAME>` with the name in `[me]` of `config.toml`.

## Purpose

A communication-coaching study of one person, `<NAME>`, across their recorded work meetings. They asked for this analysis themselves, to understand how they communicate, how colleagues interact with and regard them, how that changed over time, where the pivotal moments are, and how they can improve. The final report must back every claim with evidence (turn numbers, which are later turned into audio clips), so precision matters more than volume.

## Input

Each meeting is a text file, `work/text/<meeting_id>.txt`. Lines look like:

```
[0042 | 12:07] Speaker Name: what they said
```

The number before the bar is the turn number. Cite turns by these numbers. Transcripts are machine-generated: expect wrong words, merged turns and odd names. Do not over-read garbled text.

## How to read

- Read every turn of every meeting, in date order. Do not skim or sample.
- Attend to intent, subtext, power and status, face-saving, deflection, hedging, ownership, who gets credit, who is talked over, who is deferred to, questions left unanswered, humour, frustration, anxiety, appreciation, and the gap between what is said and what is meant.
- Be conservative and fair. Distinguish what the text shows from what you infer, and say how confident you are. Note good behaviour as carefully as problems. No diagnosis.
- Quotes must be exact substrings of the transcript line. Turn numbers must exist in that meeting.

## Output: one JSON file per meeting

Write `work/qual/<meeting_id>.json` in this shape (turn numbers are integers):

```json
{
  "meeting_id": "...", "date": "YYYY-MM-DD", "title": "...",
  "context": "2-4 sentences: what the meeting is for, who matters in it, what is at stake",
  "me": {
    "role_in_meeting": "leading, reporting, being briefed, mediating, mostly silent",
    "summary": "3-6 sentences on how they communicated in this meeting",
    "style_markers": ["asks clarifying questions before proposing"],
    "emotional_states": [{"emotion": "...", "intensity": 0.5, "turns": [12], "reading": "..."}],
    "strengths": [{"pattern": "...", "turns": [12], "why_it_works": "..."}],
    "growth_areas": [{"pattern": "...", "turns": [12], "impact": "...", "better_alternative": "what they could have said, concretely"}]
  },
  "relationships": [{"person": "...", "their_stance_to_me": 1, "my_stance_to_them": 1,
                     "power": "who leads, who defers, and how you can tell", "dynamic": "1-3 sentences", "turns": [12]}],
  "others_about_me": [{"speaker": "...", "turn": 12, "quote": "...", "sentiment": 1, "implied_view": "..."}],
  "key_moments": [{"turn_start": 12, "turn_end": 15,
                   "kind": "tension|conflict|pushback|praise|correction|decision|misunderstanding|vulnerability|humour|repair|pivot|frustration|ownership|deflection",
                   "who": ["..."], "summary": "...", "emotions": ["..."], "significance": 4, "my_role": "..."}],
  "complex_emotions": [{"who": "...", "emotion": "frustration masked as politeness", "turns": [12], "reading": "...", "confidence": "low|medium|high"}],
  "team_dynamics": "a paragraph on how the group works together in this meeting",
  "unresolved_tensions": ["..."],
  "notable_quotes": [{"turn": 12, "speaker": "...", "quote": "...", "why": "..."}]
}
```

Stances and sentiment run from −2 to 2, or null. `significance` runs from 1 to 5; moments rated 4 or 5 become candidates for the top-moments stage.

## Across meetings

After reading a group of meetings, write 300 to 700 words on what changed in date order: the person's style, each relationship, the mood, and any turning points, citing meeting date and turn numbers. End with the three most important observations.
