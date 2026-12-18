"""Agreement between local-model and cloud-model turn labels (Cohen's kappa).

Tells us whether labelling could run fully on the local machine for privacy.
Usage: compare_labels.py [--labels_cloud_strong] <meeting_id> [...]   (default compares labels_local)
"""
import sys

import pandas as pd

from common import stage_dir


def kappa(a, b):
    a, b = list(a), list(b)
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def main(ids, other="labels_local"):
    frames = []
    for mid in ids:
        l = pd.read_parquet(stage_dir(other) / f"{mid}.parquet")
        c = pd.read_parquet(stage_dir("labels_cloud") / f"{mid}.parquet")
        frames.append(l.merge(c, on="utterance_id", suffixes=("_local", "_cloud")))
    d = pd.concat(frames)
    out = {}
    for field in ["intent", "tone", "face_threat"]:
        x = d[[f"{field}_local", f"{field}_cloud"]].dropna().astype(str)
        k, po = kappa(x.iloc[:, 0], x.iloc[:, 1])
        out[field] = {"n": len(x), "agreement": round(po, 3), "kappa": round(k, 3)}
    s = d[["stance_to_me_local", "stance_to_me_cloud"]].apply(pd.to_numeric, errors="coerce").dropna()
    out["stance_corr"] = round(float(s.corr().iloc[0, 1]), 3) if len(s) > 5 else None
    print(out)
    pd.Series(out).to_json(stage_dir("fused") / f"agreement_{other}_vs_cloud.json")


if __name__ == "__main__":
    args = sys.argv[1:]
    other = args.pop(0)[2:] if args and args[0].startswith("--") else "labels_local"
    main(args, other)
