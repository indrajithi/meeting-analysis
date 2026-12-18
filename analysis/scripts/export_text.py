"""Write each meeting as plain numbered text, for a human or an agent to read closely.

Lines look like: [0042 | 12:07] Speaker Name: what they said
The number before the bar is the turn number that evidence items cite.
Output: work/text/<meeting>.txt
"""
import pandas as pd

from common import EXCLUDED, WORK, stage_dir


def clock(s):
    return "--:--" if pd.isna(s) else f"{int(s) // 60}:{int(s) % 60:02d}"


def main():
    u = pd.read_parquet(WORK / "utterances.parquet")
    out = stage_dir("text")
    for mid, g in u[~u.meeting_id.isin(EXCLUDED)].groupby("meeting_id"):
        lines = [f"[{int(t.turn_idx):04d} | {clock(t.start_s)}] {t.speaker}: {t.text}" for t in g.sort_values("turn_idx").itertuples()]
        (out / f"{mid}.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {u.meeting_id.nunique()} meetings to {out}")


if __name__ == "__main__":
    main()
