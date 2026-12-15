"""Метрики оцінювання (розділ 2.5): для вікон без коригування на рівні сегмента, на рівні подій,
частка хибних тривог на валідаційній вибірці."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score,
                             roc_curve)


def window_metrics(y, score, tau):
    pred = score > tau
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "Precision": p, "Recall": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
        "Accuracy": (tp + tn) / len(y),
        "ROC-AUC": roc_auc_score(y, score), "PR-AUC": average_precision_score(y, score),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def event_metrics(frame, score, tau, events):
    """Повнота на рівні подій (частка атак, під час яких була хоча б одна тривога) і середня затримка
    виявлення – від початку атаки до першої тривоги в її межах, с."""
    alarm = score > tau
    ts, seg = frame["timestamp"].to_numpy(), frame["segment"].to_numpy()
    detected, delays = [], []
    for e in events.itertuples():
        inside = (seg == e.segment) & (ts >= e.start) & (ts <= e.end)
        hits = np.flatnonzero(inside & alarm)
        detected.append(len(hits) > 0)
        delays.append((ts[hits[0]] - e.start) / np.timedelta64(1, "s") if len(hits) else np.nan)
    detected, delays = np.array(detected), np.array(delays)
    return {"Подій виявлено": int(detected.sum()), "Подій усього": len(events),
            "Recall (події)": detected.mean() if len(events) else np.nan,
            "Затримка, с": float(np.nanmean(delays)) if detected.any() else np.nan}, detected, delays


def evaluate(test, val, det, tau, events):
    m = window_metrics(test["label"].to_numpy(), test[det].to_numpy(), tau)
    ev, _, _ = event_metrics(test, test[det].to_numpy(), tau, events)
    m.update(ev)
    m["FAR (вал.)"] = float((val[det].to_numpy() > tau).mean())
    m["τ"] = tau
    return m


def curves(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    prec, rec, _ = precision_recall_curve(y, score)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr}), pd.DataFrame({"precision": prec, "recall": rec})
