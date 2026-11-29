"""Komponen UI bersama: sidebar/konteks data, format angka, gaya grafik."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import data
from .config import APP_TITLE, AUTHOR, DISCLAIMER


# ------------------------------------------------------------------ format
def num(x, d: int = 0) -> str:
    """Format angka gaya Indonesia: titik ribuan, koma desimal."""
    if x is None or pd.isna(x):
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def rp(x, d: int = 0) -> str:
    if x is None or pd.isna(x):
        return "–"
    return ("-" if x < 0 else "") + "Rp " + num(abs(x), d)


def pct(x, d: int = 2, sign: bool = False) -> str:
    if x is None or pd.isna(x):
        return "–"
    s = num(x, d)
    return f"+{s}%" if sign and x > 0 else f"{s}%"


def rp_short(x) -> str:
    """Rp dengan satuan ringkas (jt/M) untuk nilai besar."""
    if x is None or pd.isna(x):
        return "–"
    a = abs(x); sgn = "-" if x < 0 else ""
    if a >= 1e9:
        return f"{sgn}Rp {num(a / 1e9, 2)} M"
    if a >= 1e6:
        return f"{sgn}Rp {num(a / 1e6, 2)} jt"
    return rp(x)


# ----------------------------------------------------------------- konteks
@dataclass
class Context:
    df_all: pd.DataFrame      # seluruh data (setelah upload, jika ada)
    df: pd.DataFrame          # data terfilter rentang tanggal
    events: pd.DataFrame      # event pada rentang terfilter
    events_all: pd.DataFrame
    source: str


def setup_sidebar() -> Context:
    """Render sidebar bersama, muat data, dan simpan konteks di session_state."""
    with st.sidebar:
        st.markdown(f"**{APP_TITLE}**")
        st.caption(f"Analis: {AUTHOR}")

    prices, events_all = data.load_default()
    source = "File bawaan (data/)"

    with st.sidebar.expander("Sumber data", expanded=False):
        st.caption("Unggah CSV dengan kolom yang sama untuk mengganti data bawaan.")
        up_p = st.file_uploader("Data harian (CSV)", type="csv", key="up_prices")
        up_e = st.file_uploader("Data event (CSV, opsional)", type="csv", key="up_events")
        if up_p is not None:
            try:
                prices = data.parse_price_upload(up_p.getvalue())
                source = f"Unggahan: {up_p.name}"
            except Exception as exc:  # noqa: BLE001 - pesan ditampilkan ke pengguna
                st.error(f"Data harian ditolak: {exc}. Memakai data bawaan.")
        if up_e is not None:
            try:
                events_all = data.parse_event_upload(up_e.getvalue())
            except Exception as exc:  # noqa: BLE001
                st.error(f"Data event ditolak: {exc}. Memakai event bawaan.")

    d0, d1 = prices.index.min().date(), prices.index.max().date()
    start, end = st.sidebar.slider(
        "Rentang analisis", min_value=d0, max_value=d1, value=(d0, d1),
        format="DD MMM YYYY", key=f"range_{d0}_{d1}",
    )
    df = prices.loc[pd.Timestamp(start):pd.Timestamp(end)]
    ev = events_all[(events_all["date"] >= df.index.min()) & (events_all["date"] <= df.index.max())] if len(df) else events_all.iloc[0:0]

    st.sidebar.caption(f"{len(df):,} hari kerja · sumber: {source}".replace(",", "."))
    st.sidebar.divider()
    st.sidebar.caption(DISCLAIMER)
    st.sidebar.caption(f"© {AUTHOR}")

    ctx = Context(prices, df, ev, events_all, source)
    st.session_state["ctx"] = ctx
    return ctx


def get_ctx(min_rows: int = 60) -> Context:
    """Ambil konteks di dalam halaman; hentikan halaman bila data terlalu sedikit."""
    ctx: Context = st.session_state["ctx"]
    if len(ctx.df) < min_rows:
        st.warning(f"Rentang terpilih hanya {len(ctx.df)} hari kerja. Perlebar rentang analisis "
                   f"(minimal {min_rows} hari) di sidebar.")
        st.stop()
    return ctx


def page_header(title: str, subtitle: str, ctx: Context) -> None:
    st.title(title)
    last = ctx.df.index[-1]
    st.caption(f"{subtitle}  ·  data s.d. {last:%d %b %Y}")


# ------------------------------------------------------------------ grafik
def style(fig: go.Figure, height: int = 420, yfmt: str | None = None, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        separators=",.",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch")
