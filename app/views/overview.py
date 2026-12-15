import pandas as pd
import streamlit as st

from common import SPLITS, current_q, current_split, meta, metrics_table, statemap

split, q = current_split(), current_q()
sm = statemap(split)
info = sm.info
md = meta()
res = metrics_table(split, q)

st.title("Інтелектуальний моніторинг багатопараметричної системи")
st.caption(f"Набір HAI 22.04 · {SPLITS[split]['title'].lower()} · поріг τ = квантиль {q} оцінок на валідаційній "
           "вибірці")

st.markdown(
    "Модуль отримує ковзні вікна телеметрії, відображає кожне вікно в точку дво- або тривимірного простору "
    "проєкції (**карта режимів**) і оцінює аномальність як середню відстань до *k* найближчих проєкцій "
    "нормальної роботи. Оператор бачить ту саму картину, на підставі якої спрацьовує тривога.")

n_in = len(md["features"]) + len(md["dropped"])
proj = res[res["Оцінка"] == "kNN у проєкції"].iloc[0]
best = res.iloc[0]
c = st.columns(5)
c[0].metric("Канали телеметрії", f"{n_in} → {len(md['features'])}", help="Після вилучення константних каналів, "
            "каналів із дрейфом і дублікатів (препроцесинг)", border=True)
c[1].metric("Вікно", f"{info['w']} с × {len(info['features'])}", help=f"Крок вікон: навчання {info['stride_train']} с,"
            f" оцінювання {info['stride_eval']} с", border=True)
c[2].metric("Тестові вікна", f"{info['n_windows']['test']:,}".replace(",", " "),
            help=f"Атак у тестовій вибірці: {len(pd.read_parquet(sm.dir / 'events.parquet'))}", border=True)
c[3].metric("Найкращий детектор у проєкції · F₁", f"{proj['F1']:.3f}",
            help=f"{proj['Модель']} {proj['Вимір']}; PR-AUC {proj['PR-AUC']:.3f}, ROC-AUC {proj['ROC-AUC']:.3f}",
            border=True)
c[4].metric("Найкращий загалом · F₁", f"{best['F1']:.3f}", help=f"{best['Модель']} {best['Вимір']} "
            f"({best['Оцінка']}); PR-AUC {best['PR-AUC']:.3f}", border=True)

st.subheader("Конвеєр модуля")
steps = [
    ("Збір", "CSV HAI 22.04, 1 запис/с, 86 каналів P1–P4"),
    ("Препроцесинг", "відбір 61 ознаки, Min-Max за навчальною вибіркою"),
    ("Ковзні вікна", f"w = {info['w']} с, мітка – остання точка"),
    ("Проєкція", "PCA · UMAP · параметричний UMAP · автокодувальник"),
    ("Оцінка s(x)", f"середня відстань до k = {info['k']} сусідів на карті"),
    ("Поріг τ", f"квантиль q = {q} на валідаційній вибірці"),
    ("Панель", "траєкторія стану, тривоги, внески каналів"),
]
cols = st.columns(len(steps))
for i, (col, (t, d)) in enumerate(zip(cols, steps)):
    with col.container(border=True, height=128):
        st.markdown(f"**{i + 1}. {t}**")
        st.caption(d)

left, right = st.columns([3, 2])
with left:
    st.subheader("Рейтинг детекторів")
    st.caption("Метрики для вікон без коригування на рівні сегмента; сортування за F₁. Повна таблиця – "
               "на сторінці «Оцінка моделей».")
    st.dataframe(
        res[["Модель", "Вимір", "Оцінка", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "Recall (події)"]].head(8),
        hide_index=True,
        column_config={k: st.column_config.NumberColumn(format="%.3f") for k in
                       ["Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "Recall (події)"]})
with right:
    st.subheader("Склад системи")
    st.markdown(f"""
- **Дані:** результати репозиторію препроцесингу (`train/val/test.parquet`, `meta.json`)
- **Моделі проєкції:** PCA, UMAP (еталон карти), параметричний UMAP, автокодувальник; розмірність 2D і 3D
- **Базові методи:** Isolation Forest, Local Outlier Factor (PyOD) у вихідному просторі {info['w']}×61
- **Поріг:** без тестових міток – лише за нормальною валідаційною вибіркою
- **Артефакти:** навчено {info['created'].replace('T', ' ')}{' (швидкий режим)' if info.get('quick') else ''}
""")
    st.info("Почніть зі сторінки **Моніторинг**: оберіть тестовий файл і відтворіть телеметрію, щоб побачити "
            "рух стану по карті режимів і спрацювання тривог.", icon=":material/play_circle:")
