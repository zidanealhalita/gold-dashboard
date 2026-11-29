"""Pemuatan, validasi, dan penyiapan data."""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from .config import OZ_TO_GRAM

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICE_FILE = DATA_DIR / "gold_market_daily.csv"
EVENT_FILE = DATA_DIR / "market_events.csv"

# nama kolom di file -> nama pendek yang dipakai di seluruh aplikasi
RENAME = {
    "xau_usd_oz": "xau",
    "usd_idr": "fx",
    "dxy": "dxy",
    "us_real_yield_10y_pct": "yld",
    "vix": "vix",
    "antam_sell_idr_per_gram": "sell",
    "antam_buyback_idr_per_gram": "buyback",
}
POSITIVE_COLS = ["xau", "fx", "dxy", "vix", "sell", "buyback"]  # yld boleh negatif
EVENT_REQUIRED = ["date", "event", "approx_xau_move_pct", "category"]


class DataError(ValueError):
    """Error validasi data yang pesannya aman ditampilkan ke pengguna."""


def prepare_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Validasi data harga lalu hitung kolom turunan.

    Premium dan spread dihitung ulang dari harga dasar (bukan memakai kolom
    ``premium_pct``/``spread_pct`` di file) supaya identitas
    ``jual = setara_internasional x (1 + premium)`` berlaku persis.
    """
    required = ["date", *RENAME.keys()]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise DataError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}")

    df = raw[required].rename(columns=RENAME).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    value_cols = list(RENAME.values())
    for c in value_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["date", *value_cols])
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    if len(df) < 60:
        raise DataError("Data terlalu pendek: butuh minimal 60 baris valid.")
    if (df[POSITIVE_COLS] <= 0).any().any():
        raise DataError("Ada nilai harga/indeks <= 0 pada data; periksa file.")
    if (df["buyback"] > df["sell"]).any():
        raise DataError("Ada baris dengan harga buyback > harga jual; periksa file.")

    df = df.set_index("date")
    df.index.name = "date"

    df["intl"] = df["xau"] * df["fx"] / OZ_TO_GRAM           # Rp/gram setara XAU
    df["premium_idr"] = df["sell"] - df["intl"]
    df["premium_pct"] = (df["sell"] / df["intl"] - 1) * 100
    df["spread_idr"] = df["sell"] - df["buyback"]
    df["spread_pct"] = df["spread_idr"] / df["sell"] * 100

    # log-return harian (desimal); real yield memakai selisih (poin persen)
    for src, dst in [
        ("sell", "r_sell"), ("buyback", "r_buyback"), ("xau", "r_xau"),
        ("fx", "r_fx"), ("intl", "r_intl"), ("dxy", "r_dxy"), ("vix", "r_vix"),
    ]:
        df[dst] = np.log(df[src]).diff()
    df["d_yld"] = df["yld"].diff()
    return df


def prepare_events(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in EVENT_REQUIRED if c not in raw.columns]
    if missing:
        raise DataError(f"Kolom event tidak ditemukan: {', '.join(missing)}")
    ev = raw[EVENT_REQUIRED].copy()
    ev["date"] = pd.to_datetime(ev["date"], errors="coerce")
    ev["approx_xau_move_pct"] = pd.to_numeric(ev["approx_xau_move_pct"], errors="coerce")
    ev = ev.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    ev["label"] = ev["event"].str.replace(r"\s*\(sintetis\)", "", regex=True).str.strip()
    return ev


@st.cache_data(show_spinner=False)
def load_default() -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = prepare_prices(pd.read_csv(PRICE_FILE))
    events = prepare_events(pd.read_csv(EVENT_FILE))
    return prices, events


@st.cache_data(show_spinner=False)
def parse_price_upload(content: bytes) -> pd.DataFrame:
    return prepare_prices(pd.read_csv(io.BytesIO(content)))


@st.cache_data(show_spinner=False)
def parse_event_upload(content: bytes) -> pd.DataFrame:
    return prepare_events(pd.read_csv(io.BytesIO(content)))


def short_label(text: str, n: int = 38) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= n else text[: n - 1] + "…"
