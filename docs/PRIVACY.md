# Privacy and consent

This tool analyses recordings of other people. Use it with care.

## Before you start

- **Use only recordings you are allowed to use.** The people in them agreed to be recorded for the meeting, not necessarily for analysis. Check your employer's policy and your clients' agreements, and local law on recordings.
- **Decide who sees the output.** The tables and the report contain readings of named colleagues: how warm, how dismissive, how often they interrupt. Those readings are a model's opinion, they can be wrong, and they would do harm if shared. Keep them to yourself unless the people concerned have agreed.
- **Use it on yourself.** The pipeline is built to coach one person from their own meetings. Do not use it to assess or monitor someone else.

## What leaves your machine

| Stage | Sent to a cloud model | Kept local |
|---|---|---|
| Transcription, diarisation, speaker correction | Nothing | All |
| Behaviour, voice features, politeness, embeddings | Nothing | All |
| Speech emotion | Nothing | All |
| Turn labels, answers, listening, language, relational | Transcript text with speaker names | With `local`, everything |
| Audio scan, audio check, top moments | Audio excerpts and their transcript | No local alternative |

Cloud calls go through OpenRouter with `{"provider": {"data_collection": "deny", "zdr": true}}`, which restricts routing to providers that state zero data retention and no training on inputs. That is the provider's stated policy, not a guarantee you can verify.

To keep everything local, run only the local stages and `llm_label.py ... local`, and skip `audio_scan.py`, `top_moments.py` and the judged layers. You lose the answer, listening, language and relational analyses.

## What never goes into git

`.gitignore` excludes all of these. Do not override it.

- `meetings/` and any audio file
- `analysis/work/` and `analysis/report*/`
- `analysis/config.toml` (it names you and your colleagues)
- `analysis/.env`
- `fathom-sync/manifest*.json` and logs (they list your meeting titles and links)

If you want version history for your results, keep them in a separate private repository with no remote.

## Credentials

- `analysis/.env` holds your keys. Give it owner-only permissions (`chmod 600`).
- `~/.fathom-sync/` holds your signed-in Fathom session. Anyone with that folder can open your recordings. Delete it when you are done.

## Sharing a report

- Evidence clips are capped at 45 seconds. They are still other people's voices.
- The built report is a self-contained folder. Open it locally. Do not host it on a public site.
- If you show a finding to someone, show the clip with it and say it is one model's reading.

## Excluding a meeting

Add its folder name to `[meetings] excluded` in `config.toml`. Every stage skips it and `verify.py` fails the report if any evidence comes from it.
