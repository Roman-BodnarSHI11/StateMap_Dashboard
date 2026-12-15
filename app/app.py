"""StateMap – інформаційна панель модуля аналізу даних (запуск: streamlit run app/app.py)."""
import streamlit as st

st.set_page_config(page_title="StateMap · моніторинг HAI 22.04", page_icon="🛰️", layout="wide")

from common import Q, SPLITS, available_splits, require_artifacts  # noqa: E402

require_artifacts()

with st.sidebar:
    st.markdown("### StateMap\nМоніторинг багатопараметричної системи: проєкція стану та виявлення аномалій")
    splits = available_splits()
    st.selectbox("Поділ даних", splits, format_func=lambda s: SPLITS[s]["title"], key="split",
                 help="Основний – моделі навчено лише на нормальній роботі; друга вибірка – у навчальну "
                      "перенесено 30 % кожного тестового файлу з атаками (перевірка стійкості).")
    st.select_slider("Квантиль порога q", options=[0.95, 0.97, 0.98, 0.99, 0.995, 0.999], value=Q, key="q",
                     help="Поріг τ – квантиль рівня q оцінок аномальності на валідаційній вибірці "
                          "(лише нормальна робота); 1 − q – допустима частка хибних тривог.")

pages = [
    st.Page("views/overview.py", title="Огляд", icon=":material/dashboard:", default=True),
    st.Page("views/monitor.py", title="Моніторинг", icon=":material/monitor_heart:"),
    st.Page("views/state_map.py", title="Карта режимів", icon=":material/scatter_plot:"),
    st.Page("views/evaluation.py", title="Оцінка моделей", icon=":material/fact_check:"),
    st.Page("views/data.py", title="Дані", icon=":material/table_chart:"),
]
st.navigation(pages).run()
