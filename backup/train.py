"""Навчання та оцінювання моделей модуля StateMap.

    python train.py                     # обидва поділи (main, attacks)
    python train.py --split main        # лише основний
    python train.py --quick             # швидка перевірка конвеєра на зменшених даних

Для кожного поділу в artifacts/<split>/ зберігаються навчені моделі, проєкції опорних вікон (карта
режимів), оцінки аномальності вікон валідаційної й тестової вибірок, інтервали атак і метрики.
"""
import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import torch
from pyod.models.iforest import IForest
from pyod.models.lof import LOF
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from umap import UMAP

from statemap import nets
from statemap.config import ARTIFACTS, DIMS, K, N_REF, Q, SEED, SPLITS, STRIDE_EVAL, STRIDE_TRAIN, W
from statemap.data import attack_events, load_frame, load_meta, make_windows
from statemap.metrics import evaluate
from statemap.models import BASELINES, PROJECTORS, StateMap, coord_cols, flat


def log(*a):
    print(f"[{datetime.now():%H:%M:%S}]", *a, flush=True)


def run_split(split, quick=False):
    out = ARTIFACTS / split
    (out / "models").mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    features = meta["features"]
    rng = np.random.default_rng(SEED)
    n_ref = 3000 if quick else N_REF

    log(f"=== {SPLITS[split]['title']} ({split}) ===")
    frames = {p: load_frame(split, p) for p in ("train", "val", "test")}
    if quick:  # по 20 000 записів кожного сегмента
        frames = {p: df.groupby("segment", sort=False).head(20_000) for p, df in frames.items()}
    tr = make_windows(frames["train"], features, W, STRIDE_TRAIN)
    va = make_windows(frames["val"], features, W, STRIDE_EVAL)
    te = make_windows(frames["test"], features, W, STRIDE_EVAL)
    log(f"Вікна {W}×{len(features)}: навчальних {len(tr)}, валідаційних {len(va)}, тестових {len(te)}")
    ref = tr.subset(np.sort(rng.choice(len(tr), size=min(n_ref, len(tr)), replace=False)))

    fit_time, refs = {}, {}
    t0 = time.perf_counter()
    pca = PCA(n_components=max(DIMS), random_state=SEED).fit(flat(tr.X))
    joblib.dump(pca, out / "models" / "pca.joblib")
    fit_time["pca"] = time.perf_counter() - t0
    log(f"PCA: пояснена дисперсія {pca.explained_variance_ratio_.round(3).tolist()}")

    ae_epochs, pumap_steps = (3, 300) if quick else (25, 4000)
    for d in DIMS:
        t0 = time.perf_counter()
        um = UMAP(n_components=d, n_neighbors=15, min_dist=0.1, random_state=SEED).fit(flat(ref.X))
        joblib.dump(um, out / "models" / f"umap_{d}.joblib")
        fit_time[f"umap_{d}"] = time.perf_counter() - t0
        refs[f"umap_{d}"] = um.embedding_.astype(np.float32)
        log(f"UMAP {d}D: {fit_time[f'umap_{d}']:.0f} с")

        t0 = time.perf_counter()
        enc = nets.train_parametric_umap(ref.X, d, steps=pumap_steps, seed=SEED, log=log)
        torch.save(enc.state_dict(), out / "models" / f"pumap_{d}.pt")
        fit_time[f"pumap_{d}"] = time.perf_counter() - t0
        log(f"Параметричний UMAP {d}D: {fit_time[f'pumap_{d}']:.0f} с")

        t0 = time.perf_counter()
        ae = nets.train_autoencoder(tr.X, d, epochs=ae_epochs, seed=SEED, log=log)
        torch.save(ae.state_dict(), out / "models" / f"ae_{d}.pt")
        fit_time[f"ae_{d}"] = time.perf_counter() - t0
        fit_time[f"pca_{d}"] = fit_time["pca"]
        log(f"Автокодувальник {d}D: {fit_time[f'ae_{d}']:.0f} с")

    t0 = time.perf_counter()
    iforest = IForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(flat(tr.X))
    joblib.dump(iforest, out / "models" / "iforest.joblib")
    fit_time["iforest"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    lof = LOF(n_neighbors=20, n_jobs=-1).fit(flat(ref.X))
    joblib.dump(lof, out / "models" / "lof.joblib")
    fit_time["lof"] = time.perf_counter() - t0
    log("Базові методи навчено")

    # Проєкції опорних вікон – карта нормальних режимів і опорна множина для kNN-оцінки.
    info = {"split": split, "title": SPLITS[split]["title"], "features": features, "w": W, "dims": list(DIMS),
            "stride_train": STRIDE_TRAIN, "stride_eval": STRIDE_EVAL, "k": K, "q": Q, "n_ref": len(ref),
            "n_windows": {"train": len(tr), "val": len(va), "test": len(te)}, "quick": quick,
            "created": datetime.now().isoformat(timespec="seconds"), "fit_time_s": fit_time}
    (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    np.savez(out / "refs.npz", **{k: v for k, v in refs.items()})  # тимчасово, щоб StateMap завантажився
    pd.DataFrame({"timestamp": [], "segment": [], "label": []}).to_parquet(out / "scores_val.parquet")
    sm = StateMap(split)
    train_map = ref.frame()
    for m in PROJECTORS:
        for d in DIMS:
            key = f"{m}_{d}"
            if key not in refs:
                refs[key] = sm.projector(m, d).transform(ref.X).astype(np.float32)
            train_map[coord_cols(m, d)] = refs[key]
    np.savez(out / "refs.npz", **refs)
    train_map.to_parquet(out / "train_map.parquet", index=False)

    # Оцінки вікон валідаційної та тестової вибірок тим самим кодом модуля, що й у застосунку.
    sm = StateMap(split)
    timing = {}
    for name, win in (("val", va), ("test", te)):
        t0 = time.perf_counter()
        scores = sm.analyze(win.X, timing=timing if name == "test" else None)
        pd.concat([win.frame(), scores], axis=1).to_parquet(out / f"scores_{name}.parquet", index=False)
        log(f"Оцінки {name}: {time.perf_counter() - t0:.0f} с")

    # Затримка обробки одного вікна (потоковий режим) і довіра (trustworthiness) проєкцій.
    sm = StateMap(split)
    latency, trust = {}, {}
    sample = rng.choice(len(te), size=min(2000, len(te)), replace=False)
    for m in PROJECTORS:
        for d in DIMS:
            p = sm.projector(m, d)
            x1 = te.X[sample[:1]]
            p.transform(x1)
            t0 = time.perf_counter()
            for i in sample[:20]:
                p.transform(te.X[i:i + 1])
            latency[f"{m}_{d}"] = (time.perf_counter() - t0) / 20 * 1e3
            z = pd.read_parquet(out / "scores_test.parquet", columns=coord_cols(m, d)).to_numpy()[sample]
            trust[f"{m}_{d}"] = float(trustworthiness(flat(te.X[sample]), z, n_neighbors=10))
    for b in BASELINES:
        bl = sm.baseline(b)
        t0 = time.perf_counter()
        for i in sample[:20]:
            bl.decision_function(flat(te.X[i:i + 1]))
        latency[b] = (time.perf_counter() - t0) / 20 * 1e3
    info.update(latency_ms=latency, batch_ms=timing, trustworthiness=trust)
    (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))

    events = attack_events(frames["test"])
    events.to_parquet(out / "events.parquet", index=False)
    val, test = pd.read_parquet(out / "scores_val.parquet"), pd.read_parquet(out / "scores_test.parquet")
    sm = StateMap(split)
    rows = []
    for det in sm.detectors():
        m = evaluate(test, val, det, sm.threshold(det), events)
        rows.append({"detector": det, **m})
    res = pd.DataFrame(rows).sort_values("F1", ascending=False)
    res.to_json(out / "metrics.json", orient="records", indent=2, force_ascii=False)
    log("Метрики (q = %.2f):\n%s" % (Q, res[["detector", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC",
                                               "Recall (події)", "FAR (вал.)"]].round(3).to_string(index=False)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    for s in args.split:
        run_split(s, args.quick)


if __name__ == "__main__":
    main()
