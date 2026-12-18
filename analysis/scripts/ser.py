"""Stage: speech emotion per turn from two independent models.

- emotion2vec+ large: 9 categorical emotion probabilities
- MERaLiON-SER-v1: 7 categorical emotions + valence / arousal / dominance in [0, 1]

Only the turn speaker's own diarized speech is scored. Long turns are split into
<= 15 s windows (the length both models were evaluated on) and averaged by duration.
Output: work/ser/<meeting>.parquet
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from common import SER_CATEGORICAL, SER_DIMENSIONAL, SR, load_wav, speaker_audio, stage_dir, turn_spans

MIN_VOICED_S = 1.5
WINDOW_S = 15


def windows(clip: np.ndarray):
    step = WINDOW_S * SR
    for i in range(0, len(clip), step):
        w = clip[i:i + step]
        if len(w) >= SR:  # skip tail fragments under 1 s
            yield w


class Emotion2Vec:
    def __init__(self):
        from funasr import AutoModel
        self.m = AutoModel(model=SER_CATEGORICAL, hub="hf", disable_update=True, log_level="ERROR")

    def __call__(self, wav: np.ndarray) -> dict:
        r = self.m.generate(wav, granularity="utterance", extract_embedding=False, disable_pbar=True)[0]
        # labels look like "生气/angry"; keep the English half
        return {f"e2v_{lab.split('/')[-1]}": float(s) for lab, s in zip(r["labels"], r["scores"])}


class Meralion:
    def __init__(self, device="mps"):
        import glob
        import os

        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoProcessor
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        self.torch = torch
        self.device = device
        self.proc = AutoProcessor.from_pretrained(SER_DIMENSIONAL, trust_remote_code=True)
        # from_pretrained builds models on the meta device first, but this model's custom
        # __init__ computes kernel sizes with .item(), which fails there. Build it on CPU
        # explicitly and load the weights ourselves.
        cfg = AutoConfig.from_pretrained(SER_DIMENSIONAL, trust_remote_code=True)
        cls = get_class_from_dynamic_module(cfg.auto_map["AutoModelForAudioClassification"], SER_DIMENSIONAL)
        with torch.device("cpu"):
            self.m = cls(cfg)
        weights = glob.glob(os.path.join(snapshot_download(SER_DIMENSIONAL), "*.safetensors"))
        state = {}
        for w in weights:
            state.update(load_file(w))
        missing, unexpected = self.m.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"weights mismatch: {len(missing)} missing, {len(unexpected)} unexpected")
        try:
            self.m = self.m.to(device).eval()
            self(np.zeros(SR * 2, dtype=np.float32))  # smoke test: some ops are missing on MPS
        except Exception:
            self.device = "cpu"
            self.m = self.m.to("cpu").eval()
        id2label = getattr(self.m.config, "id2label", None) or {}
        names = [id2label.get(i) or id2label.get(str(i)) for i in range(7)]
        # The model card's code example lists this order; prefer config labels when present.
        self.labels = names if all(names) and not str(names[0]).startswith("LABEL_") else \
            ["Neutral", "Happy", "Sad", "Angry", "Fearful", "Disgusted", "Surprised"]

    def __call__(self, wav: np.ndarray) -> dict:
        x = self.proc(wav, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
        with self.torch.inference_mode():
            out = self.m(**{k: v.to(self.device) for k, v in x.items() if k in ("input_features", "attention_mask")})
        probs = self.torch.softmax(out["logits"], dim=1)[0].tolist()
        v, a, d = out["dims"][0].tolist()
        return {**{f"mer_{l.lower()}": p for l, p in zip(self.labels, probs)},
                "mer_valence": v, "mer_arousal": a, "mer_dominance": d}


def score(model, clip):
    parts, weights = [], []
    for w in windows(clip):
        parts.append(model(w))
        weights.append(len(w))
    if not parts:
        return {}
    keys = parts[0].keys()
    wts = np.array(weights, dtype=float) / sum(weights)
    return {k: float(sum(p[k] * wt for p, wt in zip(parts, wts))) for k in keys}


def run(meeting_id: str, limit: int | None = None):
    from common import EXCLUDED
    if meeting_id in EXCLUDED:
        print(f"skipped (excluded): {meeting_id}")
        return
    audio = load_wav(meeting_id)
    turns = turn_spans(meeting_id)
    turns = turns[turns.voiced_s >= MIN_VOICED_S]
    if limit:
        turns = turns.head(limit)

    models, timings = {}, {}
    for name, cls in (("emotion2vec", Emotion2Vec), ("meralion", Meralion)):
        t0 = time.time()
        try:
            models[name] = cls()
        except Exception as e:
            print(f"{name}: could not load ({type(e).__name__}: {str(e)[:300]})", flush=True)
        timings[f"{name}_load_s"] = round(time.time() - t0, 1)

    rows = []
    t0 = time.time()
    for t in turns.itertuples():
        clip = speaker_audio(audio, t.spans)
        row = {"utterance_id": t.utterance_id, "speaker": t.speaker, "voiced_s": round(t.voiced_s, 2)}
        for name, m in models.items():
            try:
                row.update(score(m, clip))
            except Exception as e:
                row[f"{name}_error"] = f"{type(e).__name__}: {str(e)[:120]}"
        rows.append(row)
    timings["scoring_s"] = round(time.time() - t0, 1)

    df = pd.DataFrame(rows)
    df.to_parquet(stage_dir("ser") / f"{meeting_id}.parquet", index=False)
    voiced = turns.voiced_s.sum()
    summary = {"meeting": meeting_id, "turns_scored": len(df), "voiced_min": round(voiced / 60, 1), **timings,
               "rtf": round(timings["scoring_s"] / max(voiced, 1), 3), "models": list(models)}
    print(json.dumps(summary, indent=2))
    cols = [c for c in df.columns if c.startswith(("mer_valence", "mer_arousal", "mer_dominance"))]
    if cols:
        print("\nper-speaker mean valence/arousal/dominance:\n" + df.groupby("speaker")[cols].mean().round(3).to_string())
    e2v = [c for c in df.columns if c.startswith("e2v_")]
    if e2v:
        top = df[e2v].idxmax(axis=1).str.replace("e2v_", "")
        print("\nemotion2vec top label counts:\n" + top.value_counts().to_string())


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
