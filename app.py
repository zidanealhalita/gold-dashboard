"""Monitor Emas Antam — titik masuk aplikasi Streamlit.

Dibuat oleh Muhammad Zidane Alhalita.
Jalankan lokal:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="Monitor Emas Antam",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src import ui  # noqa: E402  (harus setelah set_page_config)

ui.setup_sidebar()

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/premium_spread.py", title="Premium & Spread", icon=":material/percent:"),
    st.Page("views/drivers.py", title="Drivers", icon=":material/hub:"),
    st.Page("views/volatility_var.py", title="Volatilitas & VaR", icon=":material/ssid_chart:"),
    st.Page("views/scenario.py", title="Scenario Simulator", icon=":material/tune:"),
]
st.navigation(pages).run()
