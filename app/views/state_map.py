"""Карта нормальних режимів: проєкції опорних вікон навчальної вибірки, порівняння моделей проєкції."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (CRITICAL, apply_box, clip_to_box, map_box, MAP_GRAY, SEQ, SERIES, current_split, frame, meta, scene_style, scores, show, statemap,
                    style, train_map)
from statemap.data import denormalize
from statemap.models import PROJECTORS, coord_cols

split = current_split()
sm = statemap(split)
md = meta()
info = sm.info
tm = train_map(split)

st.title("Карта режимів")
st.caption(f"Проєкції {len(tm):,} опорних вікон навчальної вибірки (вибрані випадково з усіх файлів). Саме відносно "
           "цих точок обчислюється оцінка s(x): що далі стан від заповнених областей карти, то вища оцінка."
           .replace(",", " "))

c = st.columns([1.6, 0.8, 2, 2])
model = c[0].selectbox("Модель проєкції", list(PROJECTORS), format_func=PROJECTORS.get, index=3)
dim = c[1].selectbox("Вимір", sm.dims, format_func=lambda d: f"{d}D")
color_opts = {"file": "файлом запису", "load": "навантаженням (P4_LD)", "channel": "іншим каналом…"}
color_by = c[2].selectbox("Забарвлення за", list(color_opts), format_func=color_opts.get, index=1)
overlay = c[3].toggle("Накласти тестові вікна", value=True,
                      help="Вибірка тестових вікон: нормальні – сірим, з атаками – червоним; точки, що виходять далеко за межі "
                           "карти, притиснуто до краю (трикутник)")
channel = "P4_LD"
if color_by == "channel":
    channel = st.selectbox("Канал", sm.features, index=sm.features.index("P1_FT01"))
zc = coord_cols(model, dim)


@st.cache_data(show_spinner=False)
def channel_at(split, channel):
    """Значення каналу в останній точці кожного опорного вікна (у фізичних одиницях)."""
    tr = frame(split, "train")[["timestamp", "segment", channel]]
    m = train_map(split)[["timestamp", "segment"]].merge(tr, on=["timestamp", "segment"], how="left")
    return denormalize(m[channel].to_numpy(), channel, meta())


@st.cache_data(show_spinner=False)
def test_sample(split, n=6000):
    t = scores(split, "test")
    att = t[t["label"] == 1]
    norm = t[t["label"] == 0].sample(n, random_state=0)
    return pd.concat([norm, att.sample(min(len(att), n), random_state=0)])


fig = go.Figure()
mk = go.Scatter3d if dim == 3 else go.Scattergl
xyz = lambda d: dict(x=d[zc[0]], y=d[zc[1]], **({"z": d[zc[2]]} if dim == 3 else {}))  # noqa: E731
size = 2.5 if dim == 3 else 4.5
if color_by == "file":
    for k, (seg, g) in enumerate(tm.groupby("segment", sort=True)):
        if seg.startswith("test"):   # друга вибірка: перенесені частини тестових файлів
            continue
        fig.add_trace(mk(**xyz(g), mode="markers", name=seg, marker=dict(size=size, color=SERIES[k % 8], opacity=.7),
                         hovertemplate=f"{seg}<extra></extra>"))
    rest = tm[tm["segment"].str.startswith("test")]
    if len(rest):
        fig.add_trace(mk(**xyz(rest), mode="markers", name="test (перенесено)",
                         marker=dict(size=size, color=MAP_GRAY, opacity=.7)))
else:
    v = channel_at(split, channel)
    fig.add_trace(mk(**xyz(tm), mode="markers", name=channel, showlegend=False,
                     marker=dict(size=size, color=v, colorscale=SEQ, opacity=.8,
                                 colorbar=dict(title=dict(text=channel, side="right"), thickness=10)),
                     customdata=np.c_[v, tm["segment"]],
                     hovertemplate=f"{channel} = %{{customdata[0]:.4g}}<br>%{{customdata[1]}}<extra></extra>"))
if (tm["label"] == 1).any():
    a = tm[tm["label"] == 1]
    fig.add_trace(mk(**xyz(a), mode="markers", name="атаки в навчальній (мітки не використовуються)",
                     marker=dict(size=size + 1, color=CRITICAL, symbol="x" if dim == 2 else "circle")))
box = map_box(tm, zc)
if overlay:
    ts = test_sample(split)
    zt, far = clip_to_box(ts, zc, box)
    ts = ts.assign(**{c: zt[c] for c in zc}, far=far)
    n0, n1 = ts[ts["label"] == 0], ts[ts["label"] == 1]
    fig.add_trace(mk(**xyz(n0), mode="markers", name="тест: норма", hoverinfo="skip",
                     marker=dict(size=size - 1, color="rgba(70,70,70,0.35)")))
    fig.add_trace(mk(**xyz(n1), mode="markers", name="тест: атака", hoverinfo="skip",
                     marker=dict(size=size + (0 if dim == 3 else 1), color=CRITICAL, opacity=.85,
                                 symbol=np.where(n1["far"], "diamond", "circle") if dim == 3 else
                                 np.where(n1["far"], "triangle-up", "circle"))))
style(fig, 620)
if dim == 2:
    fig.update_xaxes(showgrid=False, showticklabels=False, showline=False)
    fig.update_yaxes(showgrid=False, showticklabels=False)
else:
    scene_style(fig, 620)
    fig.update_layout(uirevision="m")
apply_box(fig, box, dim)

left, right = st.columns([3, 1])
with left:
    show(fig)
with right:
    key = f"{model}_{dim}"
    st.metric("Довіра (trustworthiness)", f"{info['trustworthiness'][key]:.3f}", border=True,
              help="Наскільки 10 найближчих сусідів у проєкції є сусідами й у вихідному просторі (1 – ідеально); "
                   "2000 тестових вікон")
    st.metric("Затримка проєкції вікна", f"{info['latency_ms'][key]:.2f} мс", border=True,
              help="Середній час проєкції одного вікна (потоковий режим, CPU)")
    st.metric("Навчання", f"{info['fit_time_s'][key]:.0f} с", border=True)
    st.caption({
        "pca": "Лінійна проєкція на головні компоненти – базова модель.",
        "umap": "Непараметричний UMAP: еталон якості карти, але нові точки проєктуються наближено й повільно.",
        "pumap": "Параметричний UMAP: кодувальник, навчений з функцією втрат UMAP; один прохід мережі на вікно.",
        "ae": "Автокодувальник з вузьким шаром 2D/3D: координати z + помилка відновлення для пояснення тривог.",
    }[model])

st.subheader("Порівняння моделей проєкції")
st.caption("Ті самі опорні вікна в проєкціях чотирьох моделей; забарвлення – навантаження P4_LD. Червоним – вікна атак "
           "з тестової вибірки: добра карта відокремлює їх від заповнених областей.")
v = channel_at(split, "P4_LD")
ts = test_sample(split, 3000)
att = ts[ts["label"] == 1]
f2 = make_subplots(rows=1, cols=4, subplot_titles=[f"{PROJECTORS[m]} · довіра {info['trustworthiness'][f'{m}_2']:.3f}"
                                                   for m in PROJECTORS], horizontal_spacing=0.02)
for k, m in enumerate(PROJECTORS):
    z = coord_cols(m, 2)
    f2.add_trace(go.Scattergl(x=tm[z[0]], y=tm[z[1]], mode="markers", showlegend=False, hoverinfo="skip",
                              marker=dict(size=3, color=v, colorscale=SEQ, opacity=.7)), row=1, col=k + 1)
    bx = map_box(tm, z)
    za, _ = clip_to_box(att, z, bx)
    f2.add_trace(go.Scattergl(x=za[z[0]], y=za[z[1]], mode="markers", showlegend=False, hoverinfo="skip",
                              marker=dict(size=3, color=CRITICAL, opacity=.6)), row=1, col=k + 1)
    f2.update_xaxes(range=[bx[0][0], bx[1][0]], row=1, col=k + 1)
    f2.update_yaxes(range=[bx[0][1], bx[1][1]], row=1, col=k + 1)
style(f2, 330, legend=False)
f2.update_xaxes(showgrid=False, showticklabels=False, showline=False)
f2.update_yaxes(showgrid=False, showticklabels=False)
f2.update_annotations(font=dict(size=12, color="#191919"))
show(f2)
