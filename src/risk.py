"""Volatilitas, GARCH(1,1), VaR/CVaR (historis & Monte Carlo), dan backtest VaR.

Konvensi: return harian berupa log-return desimal. Kerugian dilaporkan sebagai
bagian positif dari nilai posisi (simple return = expm1(log-return)).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from scipy.special import xlogy

from .config import TRADING_DAYS


# ------------------------------------------------------------- volatilitas
def rolling_vol(r: pd.Series, window: int) -> pd.Series:
    return r.rolling(window).std() * np.sqrt(TRADING_DAYS)


def ewma_vol(r: pd.Series, lam: float = 0.94) -> pd.Series:
    """Volatilitas EWMA RiskMetrics (teranualisasi)."""
    var = r.pow(2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var) * np.sqrt(TRADING_DAYS)


# ------------------------------------------------------------------- GARCH
@dataclass
class GarchFit:
    mu: float                 # dalam persen/hari
    omega: float
    alpha: float
    beta: float
    nu: float | None          # None bila distribusi normal
    dist: str
    cond_vol: pd.Series       # volatilitas kondisional harian (desimal)
    last_resid: float         # persen
    last_var: float           # persen^2
    converged: bool
    loglik: float
    extra: dict = field(default_factory=dict)

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def uncond_vol_daily(self) -> float:
        """Volatilitas tak-bersyarat harian dalam persen; NaN bila tidak stasioner."""
        p = self.persistence
        return float(np.sqrt(self.omega / (1 - p))) if p < 1 else float("nan")

    @property
    def half_life(self) -> float:
        p = self.persistence
        return float(np.log(0.5) / np.log(p)) if 0 < p < 1 else float("inf")


def fit_garch(r: pd.Series, dist: str = "t") -> GarchFit:
    """Estimasi GARCH(1,1) rata-rata konstan lewat paket ``arch``."""
    from arch import arch_model

    r = r.dropna()
    res = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, q=1,
                     dist="t" if dist == "t" else "normal").fit(disp="off", show_warning=False)
    p = res.params
    cond_vol = res.conditional_volatility / 100
    return GarchFit(
        mu=float(p["mu"]), omega=float(p["omega"]), alpha=float(p["alpha[1]"]),
        beta=float(p["beta[1]"]), nu=float(p["nu"]) if "nu" in p else None, dist=dist,
        cond_vol=cond_vol,
        last_resid=float(res.resid.iloc[-1]),
        last_var=float(res.conditional_volatility.iloc[-1] ** 2),
        converged=bool(res.convergence_flag == 0), loglik=float(res.loglikelihood),
    )


def garch_vol_forecast(fit: GarchFit, horizon: int = 10) -> pd.Series:
    """Ekspektasi volatilitas harian (persen) k hari ke depan, k = 1..horizon."""
    v1 = fit.omega + fit.alpha * fit.last_resid**2 + fit.beta * fit.last_var
    long_run = fit.omega / (1 - fit.persistence) if fit.persistence < 1 else v1
    k = np.arange(horizon)
    var_path = long_run + fit.persistence**k * (v1 - long_run)
    return pd.Series(np.sqrt(var_path), index=np.arange(1, horizon + 1), name="vol_harian_pct")


def _std_innov(rng: np.random.Generator, size: tuple, nu: float | None) -> np.ndarray:
    """Inovasi bervarians 1 (normal atau Student-t terstandarisasi)."""
    if nu is None:
        return rng.standard_normal(size)
    return rng.standard_t(nu, size) * np.sqrt((nu - 2) / nu)


def simulate_garch(fit: GarchFit, horizon: int, n: int, seed: int) -> np.ndarray:
    """Simulasi Monte Carlo GARCH(1,1): log-return kumulatif horizon hari (desimal)."""
    rng = np.random.default_rng(seed)
    nu = fit.nu if fit.dist == "t" else None
    sig2 = np.full(n, fit.omega + fit.alpha * fit.last_resid**2 + fit.beta * fit.last_var)
    total = np.zeros(n)
    for _ in range(horizon):
        eps = np.sqrt(sig2) * _std_innov(rng, (n,), nu)
        total += fit.mu + eps
        sig2 = fit.omega + fit.alpha * eps**2 + fit.beta * sig2
    return total / 100


# ------------------------------------------------------------- VaR & CVaR
def to_loss(log_ret: np.ndarray) -> np.ndarray:
    return -np.expm1(np.asarray(log_ret))


def var_cvar_from_losses(loss: np.ndarray, conf: float) -> tuple[float, float]:
    var = float(np.quantile(loss, conf))
    tail = loss[loss >= var]
    return var, float(tail.mean())


def historical_horizon_returns(r: pd.Series, h: int) -> np.ndarray:
    """Log-return kumulatif h hari (jendela tumpang-tindih)."""
    r = r.dropna()
    return r.rolling(h).sum().dropna().to_numpy() if h > 1 else r.to_numpy()


def fit_student_t_nu(r: np.ndarray) -> float:
    """Derajat kebebasan Student-t dari MLE, dibatasi 2,5-100 agar stabil."""
    nu, _, _ = stats.t.fit(r - r.mean())
    return float(np.clip(nu, 2.5, 100))


def simulate_iid(mu: float, sigma: float, h: int, n: int, nu: float | None, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = _std_innov(rng, (n, h), nu)
    return (mu + sigma * z).sum(axis=1)


def normal_var_analytic(mu: float, sigma: float, h: int, conf: float) -> float:
    """Pembanding analitik VaR normal (pada skala log-return)."""
    q = mu * h + stats.norm.ppf(1 - conf) * sigma * np.sqrt(h)
    return float(-np.expm1(q))


def var_comparison(r: pd.Series, conf: float, h: int, n_sims: int, seed: int, garch: GarchFit | None) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Tabel VaR/CVaR beberapa metode + distribusi kerugian untuk histogram."""
    r = r.dropna()
    mu, sigma = float(r.mean()), float(r.std())
    nu = fit_student_t_nu(r.to_numpy())
    methods: dict[str, np.ndarray] = {
        "Historis": to_loss(historical_horizon_returns(r, h)),
        "Monte Carlo – Normal": to_loss(simulate_iid(mu, sigma, h, n_sims, None, seed)),
        f"Monte Carlo – Student-t (ν≈{nu:.1f})": to_loss(simulate_iid(mu, sigma, h, n_sims, nu, seed + 1)),
    }
    if garch is not None:
        methods["Monte Carlo – GARCH(1,1)"] = to_loss(simulate_garch(garch, h, n_sims, seed + 2))
    rows = []
    for name, loss in methods.items():
        v, c = var_cvar_from_losses(loss, conf)
        rows.append({"Metode": name, "VaR": v, "CVaR (ES)": c, "Observasi/simulasi": len(loss)})
    return pd.DataFrame(rows), methods


# ---------------------------------------------------------------- backtest
def kupiec_pof(x: int, n: int, p: float) -> tuple[float, float]:
    """Uji proportion-of-failures Kupiec. p = peluang pelanggaran yang diharapkan."""
    if n == 0:
        return float("nan"), float("nan")
    ll0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    pi = x / n
    ll1 = xlogy(n - x, 1 - pi) + xlogy(x, pi)
    lr = float(-2 * (ll0 - ll1))
    return lr, float(1 - stats.chi2.cdf(lr, 1))


def christoffersen_ind(exc: np.ndarray) -> tuple[float, float]:
    """Uji independensi Christoffersen (pelanggaran tidak boleh bergerombol)."""
    e = np.asarray(exc, dtype=int)
    a, b = e[:-1], e[1:]
    n00 = int(((a == 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum()); n11 = int(((a == 1) & (b == 1)).sum())
    if n01 + n11 == 0 or n00 + n01 == 0 or n10 + n11 == 0:
        return float("nan"), float("nan")        # tidak cukup informasi transisi
    pi01 = n01 / (n00 + n01); pi11 = n11 / (n10 + n11); pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_ind = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_dep = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr = float(-2 * (ll_ind - ll_dep))
    return lr, float(1 - stats.chi2.cdf(lr, 1))


def basel_zone(exceptions_250: int) -> str:
    if exceptions_250 <= 4:
        return "Hijau"
    return "Kuning" if exceptions_250 <= 9 else "Merah"


BACKTEST_METHODS = ["Historis", "Normal (σ jendela)", "EWMA (RiskMetrics)", "GARCH(1,1)-t"]


def _garch_rolling_quantiles(r: pd.Series, conf: float, window: int, refit_every: int) -> pd.Series:
    """Kuantil log-return 1 hari dari GARCH(1,1)-t; parameter di-fit ulang berkala."""
    from arch import arch_model

    x = r.to_numpy() * 100
    n = len(x)
    out = np.full(n, np.nan)
    params = None
    sig2_prev = e_prev = np.nan
    for t in range(window, n):
        if params is None or (t - window) % refit_every == 0:
            try:
                res = arch_model(x[t - window:t], mean="Constant", vol="GARCH", p=1, q=1,
                                 dist="t").fit(disp="off", show_warning=False)
                p = res.params
                new = (p["mu"], p["omega"], p["alpha[1]"], p["beta[1]"], p["nu"])
                params = new
                sig2_prev = float(res.conditional_volatility[-1] ** 2)
                e_prev = x[t - 1] - params[0]
            except Exception:                    # gagal konvergen -> pakai parameter lama
                if params is None:
                    continue
        mu, omega, alpha, beta, nu = params
        sig2 = omega + alpha * e_prev**2 + beta * sig2_prev
        z = stats.t.ppf(1 - conf, nu) * np.sqrt((nu - 2) / nu)
        out[t] = (mu + z * np.sqrt(sig2)) / 100
        sig2_prev, e_prev = sig2, x[t] - mu
    return pd.Series(out, index=r.index)


@st.cache_data(show_spinner=False)
def backtest_var(r: pd.Series, conf: float, window: int, method: str, refit_every: int = 21) -> pd.DataFrame:
    """VaR 1 hari rolling out-of-sample. Kolom: ret, q (kuantil log-return), var, exc."""
    r = r.dropna()
    z = stats.norm.ppf(1 - conf)
    if method == "Historis":
        q = r.rolling(window).quantile(1 - conf).shift(1)
    elif method == "Normal (σ jendela)":
        q = r.rolling(window).mean().shift(1) + z * r.rolling(window).std().shift(1)
    elif method == "EWMA (RiskMetrics)":
        var = r.pow(2).ewm(alpha=0.06, adjust=False).mean().shift(1)
        q = z * np.sqrt(var)
    elif method == "GARCH(1,1)-t":
        q = _garch_rolling_quantiles(r, conf, window, refit_every)
    else:
        raise ValueError(method)
    out = pd.DataFrame({"ret": r, "q": q}).iloc[window:].dropna()
    out["var"] = -np.expm1(out["q"])
    out["exc"] = out["ret"] < out["q"]
    return out


def backtest_summary(bt: pd.DataFrame, conf: float) -> dict:
    n = len(bt); x = int(bt["exc"].sum()); p = 1 - conf
    lr_pof, p_pof = kupiec_pof(x, n, p)
    lr_ind, p_ind = christoffersen_ind(bt["exc"].to_numpy())
    p_cc = float("nan")
    if not np.isnan(lr_ind):
        p_cc = float(1 - stats.chi2.cdf(lr_pof + lr_ind, 2))
    last = bt["exc"].tail(250)
    return {
        "Observasi": n, "Pelanggaran": x, "Diharapkan": n * p,
        "Rasio (%)": x / n * 100 if n else np.nan,
        "Kupiec p": p_pof, "Christoffersen p": p_ind, "CC p": p_cc,
        "Pelanggaran 250 hari terakhir": int(last.sum()),
    }
