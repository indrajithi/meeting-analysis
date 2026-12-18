# Reports

The pipeline produces tables. A report turns them into something a person can read and act on. This project's rule for reports is simple:

> **Every claim carries evidence: a meeting and a turn, shown as an audio clip with its transcript excerpt.**

A number with no clip is easy to dismiss, and a model's reading can be wrong. Hearing the moment lets the reader judge for themselves.

## The main report

`report.py` builds `analysis/report/index.html` and `analysis/report/clips/*.mp3`. Charts, the relationship heatmap and the language tables are drawn from `work/fused/`. The narrative comes from one file you write: `work/findings.json`.

```bash
cd analysis
cp examples/findings.example.json work/findings.json          # then replace the content
cp examples/requirements.example.json work/requirements.json
cd scripts
uv run python report.py
uv run python verify.py
open ../report/index.html
```

### Writing `findings.json`

This is the judgement step, and it is done by you or by an agent you trust, not by the pipeline. A workable method:

1. Read `work/fused/people.json`, `context.json`, `landing.json`, `answers_summary.json`, `listening_summary.json`, `language_summary.json` and `evolution_phases.json`.
2. Read the close-reading notes in `work/qual/` if you made them.
3. For each claim you want to make, find the turns that show it, and listen to them.
4. Write the claim with its numbers and its evidence. Drop claims you cannot evidence.

An evidence item is:

```json
{ "meeting_id": "2026-01-05 Weekly Product Sync", "turn": 3, "turn_end": 4, "note": "optional caption" }
```

`turn_end` is optional. The clip runs from the start of `turn` to the end of `turn_end`, capped at 45 seconds.

The sections of the file:

| Key | Contents |
|---|---|
| `title`, `prepared`, `headline`, `summary` | Page heading and opening |
| `key_figures` | Three or four big numbers; `cls: "r"` colours one as a concern |
| `key_findings` | Title, body, evidence |
| `evolution` | Overall body and `phases`; each phase has a `span` of two dates that is shaded on the weekly charts |
| `relationships` | One per colleague: role, summary, their view, your view, trend, evidence |
| `views` | How the team sees you; how you see them |
| `pivotal` | Moments, each a turn range with what happened and why it matters |
| `emotions`, `handling`, `language` | A body and a list of items with evidence |
| `strengths`, `growth` | `growth` items carry a `better` alternative |
| `recommendations` | Practice, why, before, after, and the metric to track |
| `method_notes` | Data, models, coverage, confidence, caveats |

Text fields accept `**bold**`, blank-line paragraphs and `- ` bullet lists.

### Checking it

`verify.py` reads `work/requirements.json` and fails the report when:

- a required section is missing or empty;
- an evidence item points at a turn that does not exist, at an excluded or duplicate meeting, or at a clip that will not play;
- a block that needs evidence has none;
- a quoted phrase in the narrative does not appear in any transcript;
- an analysis layer did not run;
- the page loads anything from a host outside a short allow-list, or uses absolute clip paths;
- cloud spend is over the limit.

It writes `work/qa/qa_report.json` and exits 1 if anything blocks. Fix those before you show the report to anyone.

### A single clip

```bash
uv run python clips.py 2026-01-05-123456789-0003 2    # utterance id, seconds of padding
```

## Writing your own analyses

The main report is one view. The original project built several more from the same tables, each as a short script that imports `report.py` for its page template, clip cutter and chart helpers. They are not published because they were written around one person's meetings, but each is easy to rebuild.

| Report | Question it answers | Tables it reads |
|---|---|---|
| Listening check | A colleague said "you don't hear people". Is that true, with whom, and how does it compare with the team? | `listening.parquet` |
| Relationships | For each colleague: how they treat you, how you treat them, friction, what works | `people.json`, `relational_*.parquet`, `baseline_treatment.parquet` |
| Speaking style | Fillers, hedges, clarity and structure against the team, with rewrites of your own turns | `language_turns.parquet`, `language_profile.parquet`, `politeness.parquet` |
| Involvement over time | Did your ownership, airtime and access change, and when? | `ownership.parquet`, `meetings.parquet`, `evolution.parquet`, `action_items.parquet` |
| What works | Which of your responses helped or hurt, ranked | `relational_sequences.parquet`, `answers.parquet`, `listening.parquet` |
| Practice course | Lessons with drill cards made from your own turns and a better version of each | `language_turns.parquet` (`rewrite`), `answers.parquet` (`better_answer`) |

A minimal report script:

```python
import pandas as pd
import report as R
from common import ANALYSIS, WORK
from relational import as_list

OUT = ANALYSIS / "report_moves"
R.CLIPS = OUT / "clips"                      # where this page's clips are cut

q = pd.read_parquet(WORK / "fused" / "relational_sequences.parquet")
q = q.assign(response=q.my_response.apply(as_list)).explode("response")   # up to two responses per exchange
moves = q.groupby(["response", "effect"]).size().unstack(fill_value=0)

evidence = [{"meeting_id": "2026-01-05 Weekly Product Sync", "turn": 7, "note": "Paraphrase, then a fix."}]
body = f"""<section class="band"><div class="wrap"><h2>Which responses help</h2>
{moves.to_html()}
{R.evidence_block(evidence, "Listen and read")}</div></section>"""

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "index.html").write_text(R.TEMPLATE.replace("{{BODY}}", body).replace("{{TITLE}}", "What works"))
```

Useful helpers in `report.py`: `evidence_block(items, label)`, `cut_clip(meeting, start, end, name)`, `weekly_svg(evolution, metric, title)`, `relationship_heatmap()`, `md(text)`, `esc(text)`, and `TEMPLATE`.

## Good practice

- **Compare with the team, not with an ideal.** A habit that everyone shares is culture, not your problem. `context.py` and the team columns exist for this.
- **Normalise by the room.** Use `me_talk_share_vs_fair`, not raw share, when meeting sizes vary.
- **State sample sizes.** "Helped 11 of 13 times" is honest. "Helped 85% of the time" hides a small number.
- **Say what you did not check.** Which meetings were missing from which layer, and what the reliability checks showed.
- **Track over time.** Re-run after new meetings and compare the same measures. `evolution.parquet` is built for that.
- **Do not over-read.** These are correlations in a few dozen meetings, labelled mostly by one model.
