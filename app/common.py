"""Спільне для сторінок: кешовані завантажувачі артефактів і даних, палітра та оформлення графіків."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from statemap.config import ARTIFACTS, DATA, Q, SPLITS  # noqa: E402
from statemap.data import attack_events, load_frame, load_meta  # noqa: E402
from statemap.metrics import evaluate  # noqa: E402
from statemap.models import BASELINES, PROJECTORS, StateMap, det_title, parse_det  # noqa: E402

# Палітра (категоріальна – у фіксованому порядку; статусні кольори лише для норми/тривоги)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CRITICAL, GOOD, WARNING = "#dc3c3d", "#0aac23", "#fbb315"
MAP_GRAY = "#c4c8ce"
ATTACK_BAND = "rgba(220,60,61,0.13)"
SEQ = [[0, "#eef5fe"], [0.25, "#9dc8f7"], [0.5, "#338ced"], [0.75, "#1b64be"], [1, "#0e3d7e"]]
DIV = [[0, "#1b64be"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f09a9a"], [1, "#c22f30"]]
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def style(fig, height=360, legend=True, title=None):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=(64 if legend else 36) if title else 12, b=8),
        title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left", y=0.98, yanchor="top",
                   yref="container") if title else None,
        font=dict(family=FONT, size=12, color=INK2), paper_bgcolor="white", plot_bgcolor="white",
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                                       bgcolor="rgba(0,0,0,0)", font=dict(color=INK2)),
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(family=FONT, color=INK)),
    )
    if any(t.type == "scatter3d" for t in fig.data):
        return fig
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", showline=True, automargin=True)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", showline=False, automargin=True)
    return fig


def scene_style(fig, height=520):
    axis = dict(backgroundcolor="white", gridcolor=GRID, zerolinecolor=AXIS, showspikes=False, title="")
    fig.update_layout(scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="cube"), height=height,
                      margin=dict(l=0, r=0, t=10, b=0))
    return fig


def show(fig, key=None):
    st.plotly_chart(fig, theme=None, key=key, config={"displaylogo": False})


def add_attack_bands(fig, events, t0=None, t1=None, row=None):
    """Інтервали атак – напівпрозорі смуги (з підказкою в легенді через невидимий слід)."""
    fig.update_xaxes(type="date")
    ev = events
    if t0 is not None:
        ev = ev[(ev["end"] >= t0) & (ev["start"] <= t1)]
    for e in ev.itertuples():
        kw = dict(row=row, col=1 if row != "all" else "all") if row else {}
        fig.add_vrect(x0=e.start, x1=e.end, fillcolor=ATTACK_BAND, line_width=0, layer="below", **kw)
    if len(ev) and row is None:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="атака (розмітка HAI)",
                                 marker=dict(symbol="square", size=12, color=ATTACK_BAND)))
    return fig


# Артефакти
def available_splits():
    return [s for s in SPLITS if (ARTIFACTS / s / "metrics.json").exists()]


def require_artifacts():
    if not available_splits():
        st.error("Не знайдено навчених моделей. Виконайте ноутбук навчання `train.ipynb` "
                 f"(дані препроцесингу очікуються в `{DATA}`).")
        st.stop()


def current_split():
    return st.session_state.get("split", available_splits()[0])


def current_q():
    return st.session_state.get("q", Q)


@st.cache_resource(show_spinner="Завантаження моделей…")
def statemap(split):
    return StateMap(split)


@st.cache_data(show_spinner=False)
def meta():
    return load_meta()


@st.cache_resource(show_spinner="Завантаження даних…")
def frame(split, part):
    return load_frame(split, part)


@st.cache_data(show_spinner=False)
def scores(split, part):
    return pd.read_parquet(ARTIFACTS / split / f"scores_{part}.parquet")


@st.cache_data(show_spinner=False)
def train_map(split):
    return pd.read_parquet(ARTIFACTS / split / "train_map.parquet")


@st.cache_data(show_spinner=False)
def events(split):
    return pd.read_parquet(ARTIFACTS / split / "events.parquet")


@st.cache_data(show_spinner=False)
def all_events():
    return attack_events(load_frame("main", "test"))


KIND_TITLES = {"proj": "kNN у проєкції", "rec": "помилка відновлення", "base": "власна (без проєкції)"}


@st.cache_data(show_spinner="Обчислення метрик…")
def metrics_table(split, q):
    sm = statemap(split)
    test, val, ev = scores(split, "test"), scores(split, "val"), events(split)
    rows = []
    for det in sm.detectors():
        m, kind, d = parse_det(det)
        rows.append({"detector": det, "Модель": PROJECTORS.get(m) or BASELINES[m],
                     "Оцінка": KIND_TITLES[kind],
                     "Вимір": f"{d}D" if d else "–", **evaluate(test, val, det, sm.threshold(det, q), ev)})
    return pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)


def detector_options(split, kinds=tuple(KIND_TITLES)):
    return [d for d in statemap(split).detectors() if parse_det(d)[1] in kinds]


def fmt_det(det):
    return det_title(det)


def pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


def map_box(ref, cols, pad=0.3):
    """Межі карти: діапазон опорних проєкцій із запасом. Точки поза ними притискаються до краю (clip_to_box),
    щоб далекі стани не стискали карту в точку."""
    lo, hi = ref[cols].min().to_numpy(), ref[cols].max().to_numpy()
    span = hi - lo
    return lo - pad * span, hi + pad * span


def clip_to_box(df, cols, box):
    lo, hi = box
    v = df[cols].to_numpy()
    out = ((v < lo) | (v > hi)).any(1)
    return pd.DataFrame(np.clip(v, lo, hi), columns=cols, index=df.index), out


def apply_box(fig, box, dim):
    lo, hi = box
    if dim == 2:
        fig.update_xaxes(range=[lo[0], hi[0]])
        fig.update_yaxes(range=[lo[1], hi[1]])
    else:
        fig.update_layout(scene=dict(xaxis=dict(range=[lo[0], hi[0]]), yaxis=dict(range=[lo[1], hi[1]]),
                                     zaxis=dict(range=[lo[2], hi[2]])))
