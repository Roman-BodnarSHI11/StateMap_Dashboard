"""Оцінювання прототипу за метриками розділу 2.5."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (KIND_TITLES, AXIS, CRITICAL, GOOD, INK, INK2, SEQ, SERIES, SPLITS, available_splits, current_q, current_split,
                    events, fmt_det, metrics_table, scores, show, statemap, style)
from statemap.metrics import curves, event_metrics
from statemap.models import BASELINES, PROJECTORS, det_title, parse_det

split, q = current_split(), current_q()
sm = statemap(split)
info = sm.info
test, val, ev = scores(split, "test"), scores(split, "val"), events(split)
res = metrics_table(split, q)

st.title("Оцінка моделей")
st.caption(f"{SPLITS[split]['title']} · {len(test):,} тестових вікон ({test['label'].mean():.2%} з атаками), "
           f"{len(ev)} атак · поріг τ – квантиль q = {q} оцінок на валідаційній вибірці. Метрики для вікон обчислено "
           "без коригування на рівні сегмента.".replace(",", " "))

tab_tbl, tab_curves, tab_det, tab_proj, tab_cmp = st.tabs(
    ["Зведена таблиця", "ROC і Precision–Recall", "Аналіз детектора", "Якість проєкції", "Стійкість (два поділи)"])

METRIC_COLS = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Accuracy", "Recall (події)", "FAR (вал.)"]

with tab_tbl:
    view = res[["Модель", "Вимір", "Оцінка", *METRIC_COLS, "Подій виявлено", "Затримка, с", "τ"]].copy()
    view["Затримка, с"] = view["Затримка, с"].astype(float)
    st.dataframe(
        view.style.highlight_max(subset=["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Recall (події)"],
                                 props="font-weight:700; background-color:#e3effd")
        .format({c: "{:.3f}" for c in METRIC_COLS} | {"τ": "{:.4g}", "Затримка, с": "{:.0f}"}, na_rep="–"),
        hide_index=True, height=560)
    st.caption("Accuracy – довідкова: модель, що ніколи не подає тривоги, мала б accuracy ≈ "
               f"{1 - test['label'].mean():.1%}. FAR (вал.) – частка тривог на нормальній валідаційній вибірці "
               f"(контроль порога ≈ 1 − q). Recall (події) – частка з {len(ev)} атак, під час яких була хоча б "
               "одна тривога; затримка – від початку атаки до першої тривоги.")

    metric = st.segmented_control("Метрика", ["F1", "PR-AUC", "ROC-AUC", "Recall (події)"], default="F1")
    metric = metric or "F1"
    r = res.sort_values(metric)
    kind_color = {t: SERIES[i] for i, t in enumerate(KIND_TITLES.values()) if (res["Оцінка"] == t).any()}
    fig = go.Figure()
    for k, col in kind_color.items():
        g = r[r["Оцінка"] == k]
        fig.add_trace(go.Bar(x=g[metric], y=[det_title(d) for d in g["detector"]], orientation="h", name=k,
                             marker=dict(color=col), hovertemplate="%{y}: %{x:.3f}<extra></extra>",
                             text=[f"{x:.3f}" for x in g[metric]], textposition="outside",
                             textfont=dict(color=INK2, size=11)))
    style(fig, 40 + 28 * len(r))
    fig.update_layout(barmode="relative", yaxis=dict(categoryorder="array",
                                                     categoryarray=[det_title(d) for d in r["detector"]]),
                      bargap=0.3)
    fig.update_xaxes(range=[0, min(1.08, r[metric].max() * 1.18 + 0.02)])
    show(fig)

with tab_curves:
    dets = sm.detectors()
    default = [res[res["Оцінка"] == k]["detector"].iloc[0] for k in kind_color][:4]
    chosen = st.multiselect("Детектори (до 4)", dets, default=default, format_func=fmt_det, max_selections=4)
    y = test["label"].to_numpy()
    c1, c2 = st.columns(2)
    roc, pr = go.Figure(), go.Figure()
    for k, d in enumerate(chosen):
        rc, pc = curves(y, test[d].to_numpy())
        step = max(1, len(rc) // 4000)
        roc.add_trace(go.Scatter(x=rc["fpr"][::step], y=rc["tpr"][::step], mode="lines", line=dict(color=SERIES[k], width=2),
                                 name=f"{det_title(d)} (AUC {res.set_index('detector').at[d, 'ROC-AUC']:.3f})"))
        step = max(1, len(pc) // 4000)
        pr.add_trace(go.Scatter(x=pc["recall"][::step], y=pc["precision"][::step], mode="lines",
                                line=dict(color=SERIES[k], width=2),
                                name=f"{det_title(d)} (AP {res.set_index('detector').at[d, 'PR-AUC']:.3f})"))
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=AXIS, dash="dot"), name="випадкова",
                             hoverinfo="skip"))
    pr.add_hline(y=y.mean(), line=dict(color=AXIS, dash="dot"), annotation_text="частка атак",
                 annotation_font_color=INK2)
    for f, ttl, xt, yt in ((roc, "ROC-крива", "FPR", "TPR (Recall)"), (pr, "Крива Precision–Recall", "Recall", "Precision")):
        style(f, 460, title=ttl)
        f.update_layout(legend=dict(orientation="v", y=0.02, yanchor="bottom", x=0.98, xanchor="right",
                                    bgcolor="rgba(255,255,255,0.85)"))
        f.update_xaxes(title=xt, range=[0, 1])
        f.update_yaxes(title=yt, range=[0, 1.02])
    with c1:
        show(roc)
    with c2:
        show(pr)

with tab_det:
    det = st.selectbox("Детектор", list(res["detector"]), format_func=fmt_det)
    row = res.set_index("detector").loc[det]
    tau = row["τ"]
    s_test, s_val = test[det].to_numpy(), val[det].to_numpy()
    y = test["label"].to_numpy()

    k = st.columns(6)
    for col, name in zip(k, ["Precision", "Recall", "F1", "PR-AUC", "Recall (події)", "FAR (вал.)"]):
        col.metric(name, f"{row[name]:.3f}", border=True)

    a, b = st.columns([1, 2])
    with a:
        cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
        share = cm / cm.sum(1, keepdims=True)
        f = go.Figure(go.Heatmap(z=share, x=["норма", "тривога"], y=["норма", "атака"], colorscale=SEQ, zmin=0, zmax=1,
                                 showscale=False, text=[[f"{v:,}\n".replace(",", " ") + f"({p:.1%})" for v, p in zip(r_, s_)]
                                                        for r_, s_ in zip(cm, share)],
                                 texttemplate="%{text}", textfont=dict(size=14),
                                 hovertemplate="факт: %{y}<br>рішення: %{x}<br>%{text}<extra></extra>"))
        style(f, 330, legend=False, title="Матриця помилок (частки за рядком)")
        f.update_xaxes(title="рішення модуля", side="bottom")
        f.update_yaxes(title="розмітка HAI", autorange="reversed")
        show(f)
    with b:
        lo = min(np.quantile(s_test, 0.001), np.quantile(s_val, 0.001))
        hi = np.quantile(s_test, 0.999)
        use_log = lo > 0
        edges = np.geomspace(lo, hi, 80) if use_log else np.linspace(lo, hi, 80)
        f = go.Figure()
        for lbl, data, col in (("валідаційна (норма)", s_val, SERIES[2]), ("тестова: норма", s_test[y == 0], SERIES[0]),
                               ("тестова: атака", s_test[y == 1], SERIES[1])):
            h, _ = np.histogram(np.clip(data, lo, hi), bins=edges)
            f.add_trace(go.Scatter(x=np.sqrt(edges[:-1] * edges[1:]) if use_log else (edges[:-1] + edges[1:]) / 2,
                                   y=h / h.sum(), mode="lines", line=dict(color=col, width=2, shape="hvh"), name=lbl))
        f.add_vline(x=tau, line=dict(color=INK, dash="dash", width=1.5), annotation_text=f"τ (q = {q})",
                    annotation_font_color=INK)
        style(f, 330, title="Розподіл оцінок аномальності")
        f.update_xaxes(title="оцінка", type="log" if use_log else "linear")
        f.update_yaxes(title="частка вікон")
        show(f)

    st.markdown("**Чутливість до порога** – метрики залежно від квантиля q")
    qs = np.array([0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999])
    taus = np.quantile(s_val, qs)
    P, R, F = [], [], []
    for t in taus:
        pred = s_test > t
        tp = (pred & (y == 1)).sum()
        p_ = tp / pred.sum() if pred.sum() else 0
        r_ = tp / (y == 1).sum()
        P.append(p_)
        R.append(r_)
        F.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0)
    f = go.Figure()
    xs = [str(v) for v in qs]
    for name, vals, col in (("Precision", P, SERIES[0]), ("Recall", R, SERIES[1]), ("F1", F, SERIES[2])):
        f.add_trace(go.Scatter(x=xs, y=vals, mode="lines+markers", name=name, line=dict(color=col, width=2),
                               marker=dict(size=8)))
    f.add_vline(x=xs.index(str(q)) if str(q) in xs else None, line=dict(color=INK2, dash="dot"))
    style(f, 300)
    f.update_xaxes(title="квантиль q (категоріальна шкала)", type="category")
    f.update_yaxes(range=[0, 1.02])
    show(f)

    st.markdown("**Виявлення за подіями (атаками)**")
    _, detected, delays = event_metrics(test, s_test, tau, ev)
    evt = ev.assign(**{"Виявлено": np.where(detected, "так", "ні"), "Затримка, с": delays})
    st.dataframe(evt.rename(columns={"event": "№", "segment": "Файл", "start": "Початок", "end": "Кінець",
                                     "duration_s": "Тривалість, с"}), hide_index=True, height=300,
                 column_config={"Початок": st.column_config.DatetimeColumn(format="DD.MM HH:mm:ss"),
                                "Кінець": st.column_config.DatetimeColumn(format="DD.MM HH:mm:ss"),
                                "Затримка, с": st.column_config.NumberColumn(format="%.0f")})

with tab_proj:
    rows = []
    for m in PROJECTORS:
        for d in sm.dims:
            key = f"{m}_{d}"
            rows.append({"Модель": PROJECTORS[m], "Вимір": f"{d}D", "Довіра (trustworthiness)": info["trustworthiness"][key],
                         "Затримка вікна, мс": info["latency_ms"][key], "Пакетно, мс/вікно": info["batch_ms"][key],
                         "Навчання, с": info["fit_time_s"][key]})
    for b in BASELINES:
        rows.append({"Модель": BASELINES[b], "Вимір": "–", "Довіра (trustworthiness)": np.nan,
                     "Затримка вікна, мс": info["latency_ms"][b], "Пакетно, мс/вікно": info["batch_ms"][b],
                     "Навчання, с": info["fit_time_s"][b]})
    pt = pd.DataFrame(rows)
    st.dataframe(pt.style.format({"Довіра (trustworthiness)": "{:.3f}", "Затримка вікна, мс": "{:.2f}",
                                  "Пакетно, мс/вікно": "{:.3f}", "Навчання, с": "{:.0f}"}, na_rep="–"),
                 hide_index=True)
    st.caption("Довіра – частка збережених найближчих сусідів (k = 10) для 2000 тестових вікон. Затримка – середній час "
               "обробки одного вікна в потоковому режимі (CPU); пакетно – при обробці всієї тестової вибірки. "
               "Непараметричний UMAP проєктує нові точки на порядки повільніше за нейромережеві кодувальники.")
    f = go.Figure()
    p2 = pt[pt["Вимір"] != "–"]
    for k, d in enumerate(["2D", "3D"]):
        g = p2[p2["Вимір"] == d]
        f.add_trace(go.Bar(x=g["Модель"], y=g["Довіра (trustworthiness)"], name=d, marker=dict(color=SERIES[k]),
                           text=[f"{v:.3f}" for v in g["Довіра (trustworthiness)"]], textposition="outside",
                           textfont=dict(color=INK2)))
    style(f, 320, title="Довіра проєкції")
    f.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    f.update_yaxes(range=[min(0.7, p2["Довіра (trustworthiness)"].min() - 0.05), 1])
    show(f)

with tab_cmp:
    sp = available_splits()
    if len(sp) < 2:
        st.info("Для порівняння навчіть моделі на обох поділах (ноутбук `train.ipynb`).")
    else:
        metric = st.segmented_control("Метрика ", ["F1", "PR-AUC", "ROC-AUC", "Recall (події)"], default="PR-AUC",
                                      key="cmp_metric") or "PR-AUC"
        both = pd.concat([metrics_table(s, q).assign(split=SPLITS[s]["title"]) for s in sp])
        both["Детектор"] = both["detector"].map(det_title)
        order = metrics_table("main", q).sort_values(metric, ascending=False)["detector"].map(det_title).tolist()
        f = go.Figure()
        for k, s in enumerate(sp):
            g = both[both["split"] == SPLITS[s]["title"]].set_index("Детектор").loc[order]
            f.add_trace(go.Bar(x=g.index, y=g[metric], name=SPLITS[s]["title"], marker=dict(color=SERIES[k]),
                               hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
        style(f, 420)
        f.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06)
        f.update_xaxes(tickangle=-35)
        show(f)
        piv = both.pivot_table(index="Детектор", columns="split", values=metric).loc[order]
        piv["Зміна"] = piv[SPLITS["attacks"]["title"]] - piv[SPLITS["main"]["title"]]
        st.dataframe(piv.style.format("{:.3f}"), height=420)
        st.caption("Друга вибірка: моделі навчено на даних, що містять 0,36 % точок з атаками (мітки не "
                   "використовуються), а тестова частина коротша (40 атак). Зміна метрики показує стійкість методу до "
                   "забруднених навчальних даних.")
