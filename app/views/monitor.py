"""Панель оператора: траєкторія стану на карті режимів, оцінка аномальності, тривоги, внески каналів."""
import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from common import (KIND_TITLES, ATTACK_BAND, apply_box, clip_to_box, map_box, AXIS, CRITICAL, GOOD, INK, INK2, MAP_GRAY, SEQ, SERIES, add_attack_bands,
                    current_q, current_split, frame, meta, scene_style, show, statemap, style, train_map)
from statemap.config import STRIDE_EVAL
from statemap.data import attack_events, denormalize, make_windows, normalize_raw
from statemap.models import PROJECTORS, coord_cols, det_id

split, q = current_split(), current_q()
sm = statemap(split)
md = meta()
FEATURES = sm.features

st.title("Моніторинг")
st.caption("Відтворення телеметрії як потоку: кожне вікно проходить через модуль (нормалізація → проєкція → "
           "оцінка s(x) → порівняння з порогом τ). Моделі виконуються наживо, а не беруться з кешу оцінок.")


# --- джерело даних --------------------------------------------------------------------------------------
c = st.columns([1.3, 1.3, 2.2, 1, 1.6, 0.8, 1.6])
source = c[0].radio("Джерело", ["Тестовий файл", "CSV-файл"], horizontal=False,
                    help="CSV у форматі HAI 22.04 (timestamp, 86 каналів, необов'язково Attack): "
                         "застосовується те саме перетворення з meta.json.")

if source == "Тестовий файл":
    test = frame(split, "test")
    seg = c[1].selectbox("Файл", list(test["segment"].unique()))
    df_all = test[test["segment"] == seg].reset_index(drop=True)
    source_id = f"{split}:{seg}"
else:
    up = c[1].file_uploader("CSV HAI", type="csv", label_visibility="collapsed")
    if up is None:
        st.info("Завантажте CSV-файл телеметрії HAI 22.04 (наприклад, `dataset/hai-22.04/test1.csv` з репозиторію "
                "препроцесингу) або оберіть «Тестовий файл».", icon=":material/upload_file:")
        st.stop()
    raw = up.getvalue()
    source_id = "upload:" + hashlib.md5(raw).hexdigest()
    try:
        df_all = normalize_raw(pd.read_csv(up), md)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    seg = "upload"

ev_file = attack_events(df_all)
t_first, t_last = df_all["timestamp"].iloc[0], df_all["timestamp"].iloc[-1]
durations = {"30 хв": 30, "1 год": 60, "2 год": 120, "4 год": 240}
labels = ["Довільний час"] + [f"Атака {e.event} · {e.start:%d.%m %H:%M} · {e.duration_s} с" for e in ev_file.itertuples()]
pick = c[2].selectbox("Фрагмент", labels, index=1 if len(ev_file) else 0,
                      help="Перехід до атаки (за розміткою HAI) з запасом 20 хв до її початку.")
dur = pd.Timedelta(minutes=durations[c[3].selectbox("Тривалість", list(durations), index=1)])
if pick == "Довільний час":
    t0 = c[2].slider("Початок", min_value=t_first.to_pydatetime(),
                     max_value=max(t_first, t_last - dur).to_pydatetime(), value=t_first.to_pydatetime(),
                     step=pd.Timedelta(minutes=5).to_pytimedelta(), format="DD.MM HH:mm", label_visibility="collapsed")
    t0 = pd.Timestamp(t0)
else:
    e = ev_file.iloc[labels.index(pick) - 1]
    t0 = max(t_first, pd.Timestamp(e.start) - pd.Timedelta(minutes=20))
t1 = min(t0 + dur, t_last)

model = c[4].selectbox("Модель проєкції", list(PROJECTORS), format_func=PROJECTORS.get, index=3)
dim = c[5].selectbox("Вимір", sm.dims, format_func=lambda d: f"{d}D")
kinds = {k: KIND_TITLES[k] for k in ("proj", "rec")
         if det_id(model, k, dim) in sm.detectors()}
kind = c[6].selectbox("Оцінка аномальності", list(kinds), format_func=kinds.get,
                      help=f"Основна оцінка – середня відстань до k = {sm.k} найближчих проєкцій нормальних вікон (2.2). "
                           "Помилка відновлення PCA нормована за каналами, автокодувальника – середня квадратична.")
det = det_id(model, kind, dim)
tau = sm.threshold(det, q)


@st.cache_data(show_spinner="Обробка вікон моделлю…", max_entries=24)
def analyze(split, source_id, t0, t1, model, dim, _df):
    sm = statemap(split)
    part = _df[(_df["timestamp"] >= t0 - pd.Timedelta(seconds=sm.w - 1)) & (_df["timestamp"] <= t1)]
    win = make_windows(part, sm.features, sm.w, STRIDE_EVAL)
    out = pd.concat([win.frame(), sm.analyze(win.X, models=[model], dims=[dim], baselines=False)], axis=1)
    contrib = pd.DataFrame(sm.channel_contrib("ae", dim, win.X), columns=sm.features)
    return out, contrib, part.reset_index(drop=True)


res, contrib, part = analyze(split, source_id, t0, t1, model, dim, df_all)
if res.empty:
    st.warning("Замало даних для жодного вікна.")
    st.stop()
score = res[det].to_numpy()
alarm = score > tau
zc = coord_cols(model, dim)
ev = ev_file[(ev_file["end"] >= t0) & (ev_file["start"] <= t1)]
n = len(res)


def episodes():
    """Епізоди тривоги – послідовні вікна з s(x) > τ."""
    idx = np.flatnonzero(alarm)
    if not len(idx):
        return pd.DataFrame()
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    rows = []
    for g in groups:
        top = contrib.iloc[g].mean().nlargest(3).index
        rows.append({"Початок": res["timestamp"].iat[g[0]], "Кінець": res["timestamp"].iat[g[-1]],
                     "Тривалість, с": int((res["timestamp"].iat[g[-1]] - res["timestamp"].iat[g[0]]).total_seconds())
                     + STRIDE_EVAL, "Макс. s(x)": float(score[g].max()),
                     "Канали з найбільшим внеском": ", ".join(top),
                     "Збіг з атакою": "так" if res["label"].iloc[g].any() else "ні"})
    return pd.DataFrame(rows)


# --- відтворення ----------------------------------------------------------------------------------------
if "cursor" not in st.session_state or st.session_state.get("cursor_src") != (source_id, t0, t1):
    st.session_state.cursor = n - 1 if pick == "Довільний час" else min(n - 1, 20 * 60 // STRIDE_EVAL + 24)
    st.session_state.cursor_src = (source_id, t0, t1)
st.session_state.cursor = min(st.session_state.cursor, n - 1)

if st.session_state.pop("stop_play", False):
    st.session_state.playing = False
pc = st.columns([1, 1.2, 1.2, 6])
playing = pc[0].toggle("Відтворення", key="playing")
speed = pc[1].selectbox("Крок", [1, 6, 12, 60], index=1, format_func=lambda k: f"{k * STRIDE_EVAL} с / такт")
tail = pc[2].selectbox("Слід на карті", [60, 180, 720, 0], index=1,
                       format_func=lambda k: f"{k * STRIDE_EVAL // 60} хв" if k else "увесь фрагмент")
log_y = pc[3].checkbox("Логарифмічна шкала оцінки", value=True)


@st.fragment(run_every=0.9 if playing else None)
def panel():
    if playing:
        nxt = st.session_state.cursor + speed
        st.session_state.cursor = min(nxt, n - 1)
        if nxt >= n - 1:
            st.session_state.stop_play = True
            st.rerun(scope="app")
    i = st.slider("Поточний момент", 0, n - 1, key="cursor",
                  format=" ", help="Перетягніть, щоб переглянути стан у будь-який момент фрагмента")
    now = res.iloc[i]
    is_alarm = bool(alarm[i])

    # статус
    s = st.columns([1.6, 1, 1, 1, 1])
    with s[0]:
        if is_alarm:
            st.error(f"**ТРИВОГА** · {now.timestamp:%d.%m.%Y %H:%M:%S}", icon=":material/warning:")
        else:
            st.success(f"**НОРМА** · {now.timestamp:%d.%m.%Y %H:%M:%S}", icon=":material/check_circle:")
    s[1].metric("s(x) / τ", f"{score[i] / tau:.2f}", help=f"s(x) = {score[i]:.4g}, τ = {tau:.4g}")
    s[2].metric("Тривог у фрагменті", f"{alarm[:i + 1].mean():.1%}", help="Частка вікон з s(x) > τ до поточного моменту")
    s[3].metric("Розмітка HAI", "атака" if now.label else "норма",
                help="Мітка Attack останньої точки вікна (моделі її не використовують)")
    s[4].metric("Вікно", f"{sm.w} с", help=f"Вікна з кроком {STRIDE_EVAL} с; обробка наживо")

    left, right = st.columns([5, 3])
    # карта режимів + траєкторія
    with left:
        tm = train_map(split)
        bg = tm.sample(min(len(tm), 9000 if dim == 2 else 5000), random_state=0)
        lo = 0 if tail == 0 else max(0, i - tail)
        box = map_box(tm, zc)
        zz, _ = clip_to_box(res, zc, box)          # далекі стани – на краю карти
        view = res.assign(**{c: zz[c] for c in zc})
        tr = view.iloc[lo:i + 1]
        al = view.iloc[:i + 1][alarm[:i + 1]]
        now = view.iloc[i]
        if dim == 2:
            fig = go.Figure()
            fig.add_trace(go.Scattergl(x=bg[zc[0]], y=bg[zc[1]], mode="markers", name="нормальна робота (навч.)",
                                       marker=dict(size=4, color=MAP_GRAY, opacity=0.55), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=tr[zc[0]], y=tr[zc[1]], mode="lines+markers", name="траєкторія стану",
                                     line=dict(color=SERIES[0], width=2), marker=dict(size=4, color=SERIES[0]),
                                     customdata=tr["timestamp"].dt.strftime("%H:%M:%S"),
                                     hovertemplate="%{customdata}<extra></extra>"))
            fig.add_trace(go.Scattergl(x=al[zc[0]], y=al[zc[1]], mode="markers", name="тривога",
                                       marker=dict(size=8, color=CRITICAL, line=dict(color="white", width=1)),
                                       customdata=al["timestamp"].dt.strftime("%H:%M:%S"),
                                       hovertemplate="тривога %{customdata}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[now[zc[0]]], y=[now[zc[1]]], mode="markers", name="поточний стан",
                                     marker=dict(size=16, color=CRITICAL if is_alarm else SERIES[0],
                                                 line=dict(color="white", width=3))))
            style(fig, 470)
            fig.update_xaxes(showgrid=False, showticklabels=False, showline=False)
            fig.update_yaxes(showgrid=False, showticklabels=False)
            apply_box(fig, box, 2)
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter3d(x=bg[zc[0]], y=bg[zc[1]], z=bg[zc[2]], mode="markers",
                                       name="нормальна робота (навч.)", hoverinfo="skip",
                                       marker=dict(size=2, color=MAP_GRAY, opacity=0.35)))
            fig.add_trace(go.Scatter3d(x=tr[zc[0]], y=tr[zc[1]], z=tr[zc[2]], mode="lines",
                                       name="траєкторія стану", line=dict(color=SERIES[0], width=4)))
            fig.add_trace(go.Scatter3d(x=al[zc[0]], y=al[zc[1]], z=al[zc[2]], mode="markers", name="тривога",
                                       marker=dict(size=3, color=CRITICAL)))
            fig.add_trace(go.Scatter3d(x=[now[zc[0]]], y=[now[zc[1]]], z=[now[zc[2]]], mode="markers",
                                       name="поточний стан", marker=dict(size=8, color=CRITICAL if is_alarm else SERIES[0],
                                                                         line=dict(color="white", width=2))))
            style(fig, 470)
            scene_style(fig, 470)
            apply_box(fig, box, 3)
            fig.update_layout(uirevision="map3d")
        st.markdown(f"**Карта режимів** · {PROJECTORS[model]} {dim}D")
        show(fig)

    # внески каналів у поточний момент
    with right:
        st.markdown("**Внески каналів у поточний момент**")
        cur = contrib.iloc[i].nlargest(10)[::-1]
        f2 = go.Figure(go.Bar(x=cur.values, y=cur.index, orientation="h", marker=dict(color=SERIES[0]),
                              hovertemplate="%{y}: %{x:.4g}<extra></extra>"))
        style(f2, 470, legend=False)
        f2.update_xaxes(title="помилка відновлення автокодувальника"
                            + (" / типова для каналу" if "ae_2" in sm.channel_scale else ""), title_font=dict(size=11))
        show(f2)

    # оцінка аномальності в часі
    st.markdown(f"**Оцінка аномальності s(x)** · {kinds[kind]} · τ = {tau:.4g} (q = {q})")
    f3 = go.Figure()
    add_attack_bands(f3, ev)
    f3.add_trace(go.Scattergl(x=res["timestamp"], y=score, mode="lines", name="s(x)",
                              line=dict(color=SERIES[0], width=1.6)))
    f3.add_trace(go.Scattergl(x=res["timestamp"][alarm], y=score[alarm], mode="markers", name="тривога (s > τ)",
                              marker=dict(color=CRITICAL, size=5)))
    f3.add_hline(y=tau, line=dict(color=INK2, dash="dash", width=1.5),
                 annotation_text="τ", annotation_position="top left", annotation_font_color=INK2)
    f3.add_vline(x=now.timestamp, line=dict(color=INK, width=1))
    style(f3, 250)
    f3.update_layout(hovermode="x unified")
    if log_y:
        f3.update_yaxes(type="log")
    show(f3)

    # канали з найбільшим внеском у часі
    top = contrib.max().nlargest(12).index
    st.markdown("**Теплова карта внесків каналів** · 12 каналів з найбільшим внеском у фрагменті")
    f4 = go.Figure(go.Heatmap(z=contrib[top].T.values, x=res["timestamp"], y=list(top), colorscale=SEQ,
                              colorbar=dict(title="", thickness=10),
                              hovertemplate="%{y}<br>%{x|%H:%M:%S}<br>%{z:.4g}<extra></extra>"))
    f4.add_vline(x=now.timestamp, line=dict(color=INK, width=1))
    style(f4, 300, legend=False)
    show(f4)

    # перехід до вихідних каналів
    st.markdown("**Вихідні канали** · фізичні одиниці; за замовчуванням – три канали з найбільшим внеском "
                "у поточний момент")
    auto = list(contrib.iloc[i].nlargest(3).index)
    chosen = st.session_state.get("channels") or auto
    chosen = chosen[:4]
    f5 = make_subplots(rows=len(chosen), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                       subplot_titles=chosen)
    sub = part[part["timestamp"] >= t0]
    for k, ch in enumerate(chosen):
        f5.add_trace(go.Scattergl(x=sub["timestamp"], y=denormalize(sub[ch], ch, md), mode="lines", name=ch,
                                  line=dict(color=SERIES[0], width=1.5), showlegend=False), row=k + 1, col=1)
    add_attack_bands(f5, ev, row="all")
    f5.add_vline(x=now.timestamp, line=dict(color=INK, width=1))
    style(f5, 110 + 120 * len(chosen))
    f5.update_annotations(font=dict(size=12, color=INK), x=0, xanchor="left")
    f5.update_layout(hovermode="x unified", margin=dict(t=28))
    show(f5)


panel()
st.multiselect("Канали для перегляду (порожньо – автоматично)", FEATURES, key="channels", max_selections=4)

st.subheader("Журнал тривог фрагмента")
ep = episodes()
if ep.empty:
    st.caption("У фрагменті тривог немає.")
else:
    st.dataframe(ep, hide_index=True, column_config={
        "Початок": st.column_config.DatetimeColumn(format="DD.MM HH:mm:ss"),
        "Кінець": st.column_config.DatetimeColumn(format="DD.MM HH:mm:ss"),
        "Макс. s(x)": st.column_config.NumberColumn(format="%.4g")})
    if len(ev):
        hit = sum(((ep["Початок"] <= e.end) & (ep["Кінець"] >= e.start)).any() for e in ev.itertuples())
        st.caption(f"Атак у фрагменті: {len(ev)}, виявлено: {hit}. Епізодів тривоги: {len(ep)}, з них поза атаками: "
                   f"{(ep['Збіг з атакою'] == 'ні').sum()}.")
