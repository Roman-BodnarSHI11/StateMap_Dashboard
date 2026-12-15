"""Моделі проєкції, оцінки аномальності та модуль StateMap, що поєднує їх для інференсу."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from . import nets
from .config import ARTIFACTS, K, Q

PROJECTORS = {"pca": "PCA", "umap": "UMAP", "pumap": "Параметричний UMAP", "ae": "Автокодувальник"}
BASELINES = {"iforest": "Isolation Forest", "lof": "Local Outlier Factor"}
KINDS = {"proj": "відстань у проєкції (kNN)", "rec": "помилка відновлення", "base": "власна оцінка методу"}
RECON = ("pca", "ae")
NORMED = ("pca",)  # моделі, помилка відновлення яких нормується за каналами (для автокодувальника це погіршувало ROC-AUC)


def flat(X):
    return X.reshape(len(X), -1)


def det_id(model, kind=None, dim=None):
    return model if model in BASELINES else f"{model}_{kind}_{dim}"


def parse_det(det):
    if det in BASELINES:
        return det, "base", None
    m, kind, d = det.split("_")
    return m, kind, int(d)


def det_title(det, short=False):
    m, kind, d = parse_det(det)
    if kind == "base":
        return BASELINES[m]
    name = f"{PROJECTORS[m]} {d}D"
    return name if short and kind == "proj" else f"{name} · {KINDS[kind]}"


def coord_cols(model, dim):
    return [f"{model}_{dim}_z{i}" for i in range(dim)]


class Projector:
    """Відображення вікна x (w × d) у точку z простору проєкції; для PCA і автокодувальника – також
    відновлення вікна і помилка відновлення."""

    def __init__(self, model, dim, obj):
        self.model, self.dim, self.obj = model, dim, obj

    def transform(self, X):
        if self.model == "pca":
            return (flat(X) - self.obj.mean_) @ self.obj.components_[:self.dim].T
        if self.model == "umap":
            return self.obj.transform(flat(X)).astype(np.float32)
        if self.model == "pumap":
            return nets.run(self.obj, X)
        return nets.run(self.obj, X)[0]

    def reconstruct(self, X):
        if self.model == "pca":
            c = self.obj.components_[:self.dim]
            z = (flat(X) - self.obj.mean_) @ c.T
            return z, z @ c + self.obj.mean_
        return nets.run(self.obj, X)

    def channel_errors(self, X):
        """Внески каналів: квадрат помилки відновлення, усереднений за часом вікна → (n, d)."""
        _, rec = self.reconstruct(X)
        return ((rec.reshape(X.shape) - X) ** 2).mean(1)


class StateMap:
    """Модуль аналізу даних: координати стану в проєкції, оцінки аномальності, рішення за порогом."""

    def __init__(self, split="main", root=ARTIFACTS, device="cpu"):
        """device – пристрій для нейромережевих моделей ("cpu", "cuda", torch.device). Застосунок працює на CPU;
        ноутбук навчання передає пристрій навчання для пакетного обчислення оцінок."""
        self.dir = Path(root) / split
        self.device = torch.device(device)
        self.info = json.loads((self.dir / "info.json").read_text(encoding="utf-8"))
        self.features = self.info["features"]
        self.w = self.info["w"]
        self.dims = self.info["dims"]
        refs = np.load(self.dir / "refs.npz")
        self.refs = {k: refs[k] for k in refs.files}
        self.val_scores = pd.read_parquet(self.dir / "scores_val.parquet")
        self.k = self.info.get("k", K)
        # масштаби помилки відновлення за каналами (медіана на валідаційній вибірці) – для моделей із NORMED
        self.channel_scale = {k: np.asarray(v, dtype=np.float32) for k, v in self.info.get("channel_scale", {}).items()}
        self._proj, self._knn, self._base = {}, {}, {}

    # Моделі
    def projector(self, model, dim):
        key = (model, dim)
        if key not in self._proj:
            path = self.dir / "models"
            if model == "pca":
                obj = joblib.load(path / "pca.joblib")
            elif model == "umap":
                obj = joblib.load(path / f"umap_{dim}.joblib")
            else:
                obj = nets.build(model, self.info.get("arch"), len(self.features) * self.w, dim)
                obj.load_state_dict(torch.load(path / f"{model}_{dim}.pt", map_location=self.device))
                obj.to(self.device).eval()
            self._proj[key] = Projector(model, dim, obj)
        return self._proj[key]

    def knn(self, model, dim):
        key = f"{model}_{dim}"
        if key not in self._knn:
            self._knn[key] = NearestNeighbors(n_neighbors=self.k).fit(self.refs[key])
        return self._knn[key]

    def baseline(self, name):
        if name not in self._base:
            self._base[name] = joblib.load(self.dir / "models" / f"{name}.joblib")
        return self._base[name]

    # Оцінки
    def knn_score(self, model, dim, z):
        """s(x) – середня відстань від z до k найближчих проєкцій опорних вікон навчальної вибірки (2.2)."""
        dist, _ = self.knn(model, dim).kneighbors(z)
        return dist.mean(1)

    def channel_contrib(self, model, dim, X=None, errors=None):
        """Внески каналів у помилку відновлення: квадрат помилки, усереднений за часом вікна. Для моделей
        з масштабами в info.json (PCA) – поділений на типову (медіанну) помилку каналу на валідаційній вибірці,
        щоб канали, які модель погано відновлює й у нормі, не домінували; інакше – абсолютна помилка."""
        err = self.projector(model, dim).channel_errors(X) if errors is None else errors
        scale = self.channel_scale.get(f"{model}_{dim}")
        return err if scale is None else err / scale

    def threshold(self, det, q=Q):
        """Поріг τ – квантиль рівня q оцінок на валідаційній вибірці (лише нормальна робота)."""
        return float(np.quantile(self.val_scores[det], q))

    def detectors(self):
        return [c for c in self.val_scores.columns if c not in ("timestamp", "segment", "label")
                and "_z" not in c]

    def analyze(self, X, models=None, dims=None, baselines=True, timing=None):
        """Повний прохід модуля по вікнах X: координати z, оцінки всіх детекторів.
        Повертає DataFrame (стовпці координат <model>_<d>_z<i> і оцінок <det>)."""
        out = {}
        for m in models or PROJECTORS:
            for d in dims or self.dims:
                p = self.projector(m, d)
                t0 = time.perf_counter()
                if m in RECON:
                    z, rec = p.reconstruct(X)
                    err = ((rec.reshape(X.shape) - X) ** 2).mean(1)          # (n, d) – помилка за каналами
                    out[det_id(m, "rec", d)] = self.channel_contrib(m, d, errors=err).mean(1)
                else:
                    z = p.transform(X)
                if timing is not None:
                    timing[f"{m}_{d}"] = (time.perf_counter() - t0) / max(len(X), 1) * 1e3
                for i, c in enumerate(coord_cols(m, d)):
                    out[c] = z[:, i]
                out[det_id(m, "proj", d)] = self.knn_score(m, d, z)
        if baselines:
            for b in BASELINES:
                t0 = time.perf_counter()
                out[b] = self.baseline(b).decision_function(flat(X))
                if timing is not None:
                    timing[b] = (time.perf_counter() - t0) / max(len(X), 1) * 1e3
        return pd.DataFrame(out)
