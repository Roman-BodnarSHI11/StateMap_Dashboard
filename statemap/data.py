"""Завантаження результатів препроцесингу, ковзні вікна, інтервали атак."""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATA, SPLITS


def load_meta():
    return json.loads((DATA / "meta.json").read_text(encoding="utf-8"))


def load_frame(split, part):
    return pd.read_parquet(DATA / SPLITS[split][part])


def normalize_raw(raw, meta):
    """Сирі значення каналів HAI → нормалізовані ознаки (те саме перетворення, що в препроцесингу)."""
    f = meta["features"]
    missing = [c for c in f if c not in raw.columns]
    if missing:
        raise ValueError(f"У даних бракує каналів: {', '.join(missing[:8])}{' …' if len(missing) > 8 else ''}")
    lo, hi = pd.Series(meta["min"])[f], pd.Series(meta["max"])[f]
    out = raw.copy()
    out[f] = ((raw[f] - lo) / (hi - lo).replace(0, 1)).astype("float32")
    if "segment" not in out:
        out["segment"] = "upload"
    if "Attack" not in out:
        out["Attack"] = 0
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out


def denormalize(values, channel, meta):
    lo, hi = meta["min"][channel], meta["max"][channel]
    return values * ((hi - lo) or 1) + lo


@dataclass
class Windows:
    X: np.ndarray            # (n, w, d) float32
    timestamp: np.ndarray    # мітка часу останнього спостереження вікна
    segment: np.ndarray
    label: np.ndarray        # Attack останнього спостереження

    def __len__(self):
        return len(self.X)

    def subset(self, idx):
        return Windows(self.X[idx], self.timestamp[idx], self.segment[idx], self.label[idx])

    def frame(self):
        return pd.DataFrame({"timestamp": self.timestamp, "segment": self.segment, "label": self.label})


def make_windows(df, features, w, stride=1):
    """Ковзні вікна (n, w, d) у межах кожного сегмента; мітка вікна – Attack останньої точки."""
    Xs, ts, segs, ys = [], [], [], []
    for seg, g in df.groupby("segment", sort=False):
        if len(g) < w:
            continue
        v = np.lib.stride_tricks.sliding_window_view(g[features].to_numpy(np.float32), w, axis=0)[::stride]
        Xs.append(np.ascontiguousarray(v.transpose(0, 2, 1)))
        last = slice(w - 1, None, stride)
        ts.append(g["timestamp"].to_numpy()[last][:len(v)])
        ys.append(g["Attack"].to_numpy()[last][:len(v)].astype(np.int8))
        segs.append(np.full(len(v), seg, dtype=object))
    return Windows(np.concatenate(Xs), np.concatenate(ts), np.concatenate(segs), np.concatenate(ys))


def attack_events(df):
    """Атаки – неперервні відрізки Attack = 1 у межах файлу: (id, segment, start, end, тривалість, с)."""
    a = df["Attack"].to_numpy() == 1
    seg = df["segment"].to_numpy()
    new_seg = np.r_[True, seg[1:] != seg[:-1]]
    start = a & (np.r_[False, ~a[:-1]] | new_seg)
    end = a & (np.r_[~a[1:], True] | np.r_[new_seg[1:], True])
    s, e = np.flatnonzero(start), np.flatnonzero(end)
    ts = df["timestamp"].to_numpy()
    ev = pd.DataFrame({"segment": seg[s], "start": ts[s], "end": ts[e], "duration_s": e - s + 1})
    ev.insert(0, "event", np.arange(1, len(ev) + 1))
    return ev
