# Getting your meetings

The analysis reads one folder per meeting:

```
meetings/
  2026-01-05 Weekly Product Sync/
    audio.mp3          mono speech audio
    transcript.txt     the recorder's transcript with speaker names
    meta.json          title, date, duration, call id
```

The folder name is the meeting id used everywhere else. It must start with the date as `YYYY-MM-DD`.

## From Fathom

`fathom-sync/` downloads your own recordings by driving a real Chrome window that you sign in to once. It uses the web app's own "Download Video" menu and "Copy Transcript" action, converts the video to mono MP3 and deletes the video.

It only reaches recordings your account can already open. Recordings you have no access to are recorded as `no_access` in `meta.json` and skipped.

### One-time sign-in

```bash
cd fathom-sync
npm install
node fathom-audio.mjs login
```

A Chrome window opens. Sign in to Fathom and close the window when the script says the session is saved. The session is stored in `~/.fathom-sync/`, outside the repository. Treat that folder like a password.

### Write a manifest

The manifest lists the meetings to fetch. Copy `manifest.example.json` to `manifest.json` (git-ignored) and add one entry per meeting:

```json
[
  { "title": "Weekly Product Sync", "date": "2026-01-05", "duration_mins": 42,
    "call_url": "https://fathom.video/calls/123456789" }
]
```

| Field | Required | Meaning |
|---|---|---|
| `title` | yes | Used for the folder name |
| `date` | yes | `YYYY-MM-DD` |
| `call_url` or `share_url` | one of them | The link to the recording |
| `duration_mins` | no | Used to time the last turn |

You can copy the links from your Fathom call list or from the recap emails Fathom sends after each meeting.

### Download

```bash
node sync.mjs manifest.json                 # everything in the manifest
node sync.mjs manifest.json --limit 3       # first three, to test
node sync.mjs manifest.json --only "sync"   # titles containing "sync"
node sync.mjs manifest.json --workers 3     # three meetings at a time
node sync.mjs manifest.json --show          # watch it in a visible window
node sync.mjs manifest.json --retry-denied  # retry meetings marked no access
node sync.mjs --index                       # rebuild meetings/INDEX.md only
```

It is safe to re-run: complete meetings are skipped. Files land in `meetings/` at the repository root, and `meetings/INDEX.md` lists what was fetched.

### A single recording

```bash
node fathom-sync/fathom-audio.mjs https://fathom.video/calls/123456789
```

or, with an exported cookie file instead of the browser profile:

```bash
./fathom-audio.sh 123456789
```

See the comments at the top of `fathom-audio.sh` for the cookie file location and options.

### When it breaks

The downloader depends on the labels and layout of the Fathom web app. If a step times out, run with `--show` to see where. The usual causes are an expired session (run `login` again) and a changed menu label (edit the text the script looks for in `sync.mjs`).

## From another recorder

Create the same three files yourself.

**`audio.mp3`**: any speech recording. `ffmpeg -i input.mp4 -vn -ac 1 -c:a libmp3lame -b:a 64k audio.mp3`.

**`meta.json`**: at least

```json
{ "title": "Weekly Product Sync", "date": "2026-01-05", "duration_mins": 42, "call_id": "any-unique-id" }
```

**`transcript.txt`**: one of two layouts.

Timed, which is preferred:

```
0:03 - Sam Lee
  Morning all. Alex, where are we on the export feature?

0:09 - Alex Morgan
  It ships Thursday.
  ACTION ITEM: Add paging to the export job - WATCH: https://example.com/clip
```

A turn starts with `M:SS - Name` or `H:MM:SS - Name`. The lines under it are the text. An `ACTION ITEM:` line is optional and is attributed to the speaker of that turn.

Untimed: a line with only the speaker's name, then their paragraphs. `ingest.py` reads this as a fallback, and `time_untimed.py` later gives each turn a time by aligning its words to the speech recognition output.

If the transcript has no speaker names at all, the stages that depend on who said what will not work.
