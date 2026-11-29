"""Analitik harga, premium/spread, event, dan driver."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson

from .config import OZ_TO_GRAM

# ---------------------------------------------------------------- perubahan
WINDOWS = {"Harian": 1, "Mingguan (5 hari kerja)": 5, "Bulanan (21 hari kerja)": 21}


def change_table(df: pd.DataFrame, series: dict[str, str]) -> pd.DataFrame:
    """Perubahan persen harian / mingguan / bulanan / YTD untuk beberapa seri."""
    end = df.index[-1]
    prior_year = df.loc[df.index < pd.Timestamp(year=end.year, month=1, day=1)]
    rows = []
    for label, col in series.items():
        s = df[col]
        row = {"Metrik": label, "Terakhir": s.iloc[-1]}
        for name, w in WINDOWS.items():
            row[name] = (s.iloc[-1] / s.iloc[-1 - w] - 1) * 100 if len(s) > w else np.nan
        row["YTD"] = (s.iloc[-1] / prior_year[col].iloc[-1] - 1) * 100 if len(prior_year) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- atribusi
def attribution(df: pd.DataFrame, start, end) -> dict[str, float]:
    """Dekomposisi perubahan harga jual Antam (Rp/gr) antara dua tanggal.

    jual = (XAU x USDIDR / 31,1035) x (1 + premium). Penjumlahan efek bersifat
    eksak, tetapi berurutan: efek XAU dihitung dengan kurs awal, efek kurs
    dengan XAU akhir (suku silang masuk ke efek kurs), lalu efek premium.
    """
    a, b = df.loc[start], df.loc[end]
    p0, p1 = a["premium_pct"] / 100, b["premium_pct"] / 100
    xau_eff = (b["xau"] - a["xau"]) * a["fx"] / OZ_TO_GRAM * (1 + p0)
    fx_eff = b["xau"] * (b["fx"] - a["fx"]) / OZ_TO_GRAM * (1 + p0)
    prem_eff = b["intl"] * (p1 - p0)
    return {
        "start": a["sell"], "xau": xau_eff, "fx": fx_eff, "premium": prem_eff,
        "end": b["sell"],
    }


# ------------------------------------------------------------- event study
def event_study(df: pd.DataFrame, events: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    rows = []
    for _, e in events.iterrows():
        t = df.index.searchsorted(e["date"])
        if t <= 0 or t >= len(df):
            continue
        end = min(t + horizon, len(df) - 1)
        rows.append({
            "Tanggal": df.index[t],
            "Event": e["label"],
            "Kategori": e["category"],
            "Perk. XAU (%)": e["approx_xau_move_pct"],
            "XAU hari-H (%)": df["r_xau"].iloc[t] * 100,
            "Antam hari-H (%)": df["r_sell"].iloc[t] * 100,
            "Δ premium (pp)": df["premium_pct"].iloc[t] - df["premium_pct"].iloc[t - 1],
            f"Antam +{horizon} hari (%)": (df["sell"].iloc[end] / df["sell"].iloc[t] - 1) * 100,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------- premium/spread
def percentile_rank(series: pd.Series, value: float) -> float:
    return float((series <= value).mean() * 100)


def breakeven_rise(spread_pct: float) -> float:
    """Kenaikan harga jual (%) agar harga buyback mendatang = harga beli hari ini."""
    s = spread_pct / 100
    return (1 / (1 - s) - 1) * 100


def holding_period_table(df: pd.DataFrame, horizons: dict[str, int]) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Beli di harga jual hari t, jual di harga buyback hari t+h (spread sudah termasuk)."""
    rows, dists = [], {}
    for label, h in horizons.items():
        ret = (df["buyback"].shift(-h) / df["sell"] - 1).dropna() * 100
        if ret.empty:
            continue
        dists[label] = ret
        rows.append({
            "Horizon": label,
            "Jumlah periode": len(ret),
            "% periode untung": (ret > 0).mean() * 100,
            "Median (%)": ret.median(),
            "Persentil 5 (%)": ret.quantile(0.05),
            "Terburuk (%)": ret.min(),
            "Terbaik (%)": ret.max(),
        })
    return pd.DataFrame(rows), dists


# ------------------------------------------------------------------ driver
FACTORS = {
    "USD/IDR": ("r_fx", "log-return %"),
    "DXY": ("r_dxy", "log-return %"),
    "Real yield AS 10Y": ("d_yld", "perubahan, poin persen"),
    "VIX": ("r_vix", "log-return %"),
}
TARGETS = {"XAU/USD": "r_xau", "Antam jual (Rp/gr)": "r_sell"}


def factor_frame(df: pd.DataFrame, target_col: str, factor_names: list[str]) -> pd.DataFrame:
    """Return harian dalam persen (real yield dalam poin persen), baris tanpa NaN."""
    out = pd.DataFrame({"target": df[target_col] * 100})
    for name in factor_names:
        col = FACTORS[name][0]
        scale = 1 if col == "d_yld" else 100
        out[name] = df[col] * scale
    return out.dropna()


def rolling_correlations(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    cols = [c for c in frame.columns if c != "target"]
    return pd.DataFrame({c: frame["target"].rolling(window).corr(frame[c]) for c in cols}).dropna(how="all")


def ols_hac(y: pd.Series, X: pd.DataFrame, lags: int = 5):
    """OLS dengan galat baku Newey-West (HAC)."""
    res = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ci = res.conf_int()
    table = pd.DataFrame({
        "Koefisien": res.params,
        "Galat baku (HAC)": res.bse,
        "t": res.tvalues,
        "p-value": res.pvalues,
        "CI 95% bawah": ci[0],
        "CI 95% atas": ci[1],
    })
    table.index = ["Konstanta" if i == "const" else i for i in table.index]
    stats = {
        "n": int(res.nobs), "r2": res.rsquared, "r2_adj": res.rsquared_adj,
        "dw": float(durbin_watson(res.resid)), "f_p": res.f_pvalue,
    }
    return res, table, stats


def clamped_share(series: pd.Series) -> tuple[float, float]:
    """Porsi hari dengan nilai persis sama dengan min/maks (indikasi floor/cap pada data)."""
    lo, hi = series.min(), series.max()
    return float((series == lo).mean() * 100), float((series == hi).mean() * 100)
