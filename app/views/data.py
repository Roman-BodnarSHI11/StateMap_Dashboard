"""Дослідницький аналіз даних: вибірки, відбір ознак, часові ряди, кореляції, розподіли."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (DIV, INK, INK2, SEQ, SERIES, SPLITS, add_attack_bands, current_split, frame, meta, show, style)
from statemap.data import attack_events, denormalize

split = current_split()
md = meta()
F = md["features"]

st.title("Дані")
st.caption("Набір HAI 22.04 після препроцесингу: 61 нормалізована ознака (Min-Max за навчальною вибіркою), "
           "мітка часу, файл-сегмент і мітка Attack.")

tab_sets, tab_ts, tab_corr, tab_dist = st.tabs(["Вибірки й ознаки", "Часові ряди", "Кореляції", "Розподіли"])


@st.cache_data(show_spinner=False)
def split_summary(split):
    rows = []
    for part, name in (("train", "навчальна"), ("val", "валідаційна"), ("test", "тестова")):
        df = frame(split, part)
        rows.append({"Вибірка": name, "Рядків": len(df), "Файлів": df["segment"].nunique(),
                     "Початок": df["timestamp"].min(), "Кінець": df["timestamp"].max(),
                     "Атак": len(attack_events(df)), "Точок з атаками": f"{df['Attack'].mean():.2%}",
                     "Мін.": float(df[F].min().min()), "Макс.": float(df[F].max().max())})
    return pd.DataFrame(rows)


with tab_sets:
    st.subheader(f"Сформовані вибірки · {SPLITS[split]['title'].lower()}")
    st.dataframe(split_summary(split), hide_index=True, column_config={
        "Початок": st.column_config.DatetimeColumn(format="DD.MM.YYYY HH:mm"),
        "Кінець": st.column_config.DatetimeColumn(format="DD.MM.YYYY HH:mm"),
        "Мін.": st.column_config.NumberColumn(format="%.3f"), "Макс.": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Діапазон значень нормалізованих ознак: тестові значення не обрізаються до [0; 1], бо вихід за межі сам "
               "є ознакою нетипового стану.")

    a, b = st.columns([1, 2])
    kinds = pd.Series({c: w.split()[0] for c, w in md["dropped"].items()})
    with a:
        st.subheader("Відбір ознак")
        stages = pd.DataFrame({"Етап": ["Вихідні канали", "Константні", "Дрейф", "Дублікати", "Залишено"],
                               "Каналів": [len(F) + len(kinds), -(kinds == "constant").sum(), -(kinds == "drift").sum(),
                                           -(kinds == "duplicate").sum(), len(F)]})
        f = go.Figure(go.Waterfall(x=stages["Етап"], y=stages["Каналів"], measure=["absolute", "relative", "relative",
                                                                                   "relative", "total"],
                                   text=stages["Каналів"], textposition="outside", connector=dict(line=dict(color="#c2c2c2")),
                                   increasing=dict(marker=dict(color=SERIES[0])), decreasing=dict(marker=dict(color=SERIES[1])),
                                   totals=dict(marker=dict(color=SERIES[0]))))
        style(f, 340, legend=False)
        f.update_yaxes(range=[0, 100])
        show(f)
    with b:
        st.subheader("Вилучені канали")
        why = {"constant": "константне значення в навчальній вибірці", "drift": "дрейф", "duplicate": "дублікат"}
        st.dataframe(pd.DataFrame([{"Канал": c, "Причина": why[w.split()[0]],
                                    "Деталі": "" if w == "constant" else w.split(" ", 1)[1].replace("of ", "")}
                                   for c, w in md["dropped"].items()]), hide_index=True, height=340)

    st.subheader("Ознаки за процесами")
    proc = {"P1": "котельний процес", "P2": "турбінний процес", "P3": "водопідготовка", "P4": "HIL-імітатор генерації"}
    cols = st.columns(4)
    for col, (p, name) in zip(cols, proc.items()):
        fs = [c for c in F if c.startswith(p)]
        col.markdown(f"**{p} – {name}** ({len(fs)})")
        col.caption(", ".join(fs))


with tab_ts:
    c = st.columns([1, 3, 2, 1])
    part_name = c[0].selectbox("Вибірка", ["test", "train", "val"],
                               format_func={"test": "тестова", "train": "навчальна", "val": "валідаційна"}.get)
    df = frame(split, part_name)
    seg = c[0].selectbox("Файл", list(df["segment"].unique()))
    channels = c[1].multiselect("Канали (до 6)", F, default=["P1_FT01", "P1_LIT01", "P2_SIT01", "P4_ST_PT01"],
                                max_selections=6)
    g = df[df["segment"] == seg]
    t_lo, t_hi = g["timestamp"].iloc[0].to_pydatetime(), g["timestamp"].iloc[-1].to_pydatetime()
    rng = c[2].slider("Інтервал", min_value=t_lo, max_value=t_hi, value=(t_lo, t_hi), format="DD.MM HH:mm")
    raw = c[3].toggle("Фізичні одиниці", value=True)
    g = g[(g["timestamp"] >= rng[0]) & (g["timestamp"] <= rng[1])]
    step = max(1, len(g) // 20000)
    gs = g.iloc[::step]
    ev = attack_events(g)
    if channels:
        f = make_subplots(rows=len(channels), cols=1, shared_xaxes=True, vertical_spacing=0.04, subplot_titles=channels)
        for k, ch in enumerate(channels):
            y = denormalize(gs[ch], ch, md) if raw else gs[ch]
            f.add_trace(go.Scattergl(x=gs["timestamp"], y=y, mode="lines", line=dict(color=SERIES[0], width=1.3),
                                     name=ch, showlegend=False), row=k + 1, col=1)
        add_attack_bands(f, ev, row="all")
        style(f, 80 + 150 * len(channels))
        f.update_annotations(font=dict(size=12, color=INK), x=0, xanchor="left")
        f.update_layout(hovermode="x unified", margin=dict(t=28))
        show(f)
        st.caption(f"Червоні смуги – атаки за розміткою HAI ({len(ev)} у вибраному інтервалі)"
                   + (f"; показано кожну {step}-у точку" if step > 1 else "") + ".")


@st.cache_data(show_spinner="Обчислення кореляцій…")
def corr(split, which):
    if which == "train":
        X = frame(split, "train")[F].iloc[::10]
    else:
        t = frame(split, "test")
        X = t[t["Attack"] == (1 if which == "attack" else 0)][F]
    c = X.corr().abs()
    return c.fillna(0)


with tab_corr:
    mode = st.segmented_control("Матриця", ["навчальна (норма)", "тестова: атаки", "різниця (атаки − норма)"],
                                default="навчальна (норма)") or "навчальна (норма)"
    if mode == "різниця (атаки − норма)":
        z = corr(split, "attack") - corr(split, "train")
        cs, zmin, zmax, ttl = DIV, -1, 1, "Δ|r|"
    else:
        z = corr(split, "train" if mode.startswith("навчальна") else "attack")
        cs, zmin, zmax, ttl = SEQ, 0, 1, "|r|"
    f = go.Figure(go.Heatmap(z=z.values, x=F, y=F, colorscale=cs, zmin=zmin, zmax=zmax,
                             colorbar=dict(title=ttl, thickness=12),
                             hovertemplate="%{y} × %{x}<br>" + ttl + " = %{z:.3f}<extra></extra>"))
    # межі процесів P1–P4
    bounds = [i - 0.5 for i in range(1, len(F)) if F[i][:2] != F[i - 1][:2]]
    for b in bounds:
        f.add_shape(type="line", x0=b, x1=b, y0=-0.5, y1=len(F) - 0.5, line=dict(color=INK, width=1))
        f.add_shape(type="line", y0=b, y1=b, x0=-0.5, x1=len(F) - 0.5, line=dict(color=INK, width=1))
    style(f, 760, legend=False)
    f.update_xaxes(tickfont=dict(size=9), showgrid=False)
    f.update_yaxes(tickfont=dict(size=9), autorange="reversed", showgrid=False, scaleanchor="x")
    show(f)
    st.caption(f"Модуль |r| між {len(F)} ознаками, упорядкованими за процесами P1–P4 (лінії – межі процесів); "
               f"кількість попарних зв'язків L = d(d − 1)/2 = {len(F) * (len(F) - 1) // 2}. Різниця показує, які "
               "міжканальні зв'язки змінюються під час атак – саме їх не бачать поканальні пороги.")


with tab_dist:
    c = st.columns([2, 3])
    ch = c[0].selectbox("Канал", F, index=F.index("P1_LIT01"))
    trn, tst = frame(split, "train")[ch], frame(split, "test")
    a = [("навчальна", trn.iloc[::5]), ("тестова: норма", tst.loc[tst["Attack"] == 0, ch]),
         ("тестова: атаки", tst.loc[tst["Attack"] == 1, ch])]
    lo = min(s.quantile(0.001) for _, s in a)
    hi = max(s.quantile(0.999) for _, s in a)
    edges = np.linspace(lo, hi, 70)
    f = go.Figure()
    for k, (name, s) in enumerate(a):
        h, _ = np.histogram(s.clip(lo, hi), bins=edges)
        f.add_trace(go.Scatter(x=(edges[:-1] + edges[1:]) / 2, y=h / max(h.sum(), 1), mode="lines", name=name,
                               line=dict(color=SERIES[k], width=2, shape="hvh")))
    f.add_vrect(x0=0, x1=1, fillcolor="rgba(37,125,224,0.06)", line_width=0, layer="below",
                annotation_text="діапазон навчальної [0; 1]", annotation_position="top left",
                annotation_font_color=INK2)
    style(f, 380, title=f"Розподіл {ch} (нормалізовані значення)")
    f.update_xaxes(title="значення")
    f.update_yaxes(title="частка точок")
    with c[0]:
        st.caption("Перевірка нормалізації та дрейфу: у навчальній вибірці значення лежать у [0; 1]; зсув тестового "
                   "розподілу за межі вказує на зміну умов або атаку.")
    with c[1]:
        show(f)

    st.markdown("**Діаграма розмаху: усі ознаки, тестова вибірка** (нормалізовані значення, медіана та квартилі; "
                "відсічено 1-й і 99-й перцентилі)")
    t = frame(split, "test")[F].iloc[::20]
    qs = t.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    f = go.Figure(go.Box(x=F, q1=qs.loc[0.25], median=qs.loc[0.5], q3=qs.loc[0.75], lowerfence=qs.loc[0.01],
                         upperfence=qs.loc[0.99], marker=dict(color=SERIES[0]), line=dict(width=1.2),
                         fillcolor="rgba(37,125,224,0.25)", name="тестова"))
    f.add_hrect(y0=0, y1=1, fillcolor="rgba(0,0,0,0.04)", line_width=0, layer="below")
    style(f, 360, legend=False)
    f.update_xaxes(tickfont=dict(size=9), tickangle=-60)
    show(f)
