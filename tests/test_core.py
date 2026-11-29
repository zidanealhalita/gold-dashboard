"""Unit test untuk data, atribusi, dan fungsi risiko."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import analytics, data, risk  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return data.prepare_prices(pd.read_csv(data.PRICE_FILE))


@pytest.fixture(scope="module")
def events():
    return data.prepare_events(pd.read_csv(data.EVENT_FILE))


def test_data_shape(df):
    assert len(df) == 1020
    assert df.index.is_monotonic_increasing
    assert df[["premium_pct", "spread_pct", "intl"]].notna().all().all()


def test_identity_sell_equals_intl_times_premium(df):
    np.testing.assert_allclose(df["sell"], df["intl"] * (1 + df["premium_pct"] / 100), rtol=1e-12)


def test_premium_matches_file_within_rounding():
    raw = pd.read_csv(data.PRICE_FILE)
    d = data.prepare_prices(raw)
    assert np.abs(d["premium_pct"].to_numpy() - raw["premium_pct"].to_numpy()).max() < 0.01


def test_validation_rejects_missing_column():
    raw = pd.read_csv(data.PRICE_FILE).drop(columns=["vix"])
    with pytest.raises(data.DataError):
        data.prepare_prices(raw)


def test_validation_rejects_buyback_above_sell():
    raw = pd.read_csv(data.PRICE_FILE)
    raw.loc[5, "antam_buyback_idr_per_gram"] = raw.loc[5, "antam_sell_idr_per_gram"] + 1
    with pytest.raises(data.DataError):
        data.prepare_prices(raw)


def test_attribution_closes_exactly(df):
    a = analytics.attribution(df, df.index[100], df.index[-1])
    assert a["start"] + a["xau"] + a["fx"] + a["premium"] == pytest.approx(a["end"], abs=1e-6)


def test_breakeven():
    assert analytics.breakeven_rise(5.0) == pytest.approx(5.2631578, rel=1e-6)


def test_event_study(df, events):
    assert len(analytics.event_study(df, events)) == 8


def test_mc_normal_matches_analytic(df):
    r = df["r_sell"].dropna()
    mu, sd = float(r.mean()), float(r.std())
    sims = risk.simulate_iid(mu, sd, 1, 400_000, None, 1)
    v, _ = risk.var_cvar_from_losses(risk.to_loss(sims), 0.99)
    assert v == pytest.approx(risk.normal_var_analytic(mu, sd, 1, 0.99), rel=0.02)


def test_cvar_not_below_var(df):
    r = df["r_sell"].dropna()
    for h in (1, 5, 10):
        v, c = risk.var_cvar_from_losses(risk.to_loss(risk.historical_horizon_returns(r, h)), 0.95)
        assert c >= v


def test_garch_fit_and_simulation(df):
    r = df["r_sell"].dropna()
    g = risk.fit_garch(r, "t")
    assert g.converged and 0 < g.persistence < 1 and g.nu > 2
    sims = risk.simulate_garch(g, 5, 20_000, 7)
    assert sims.shape == (20_000,) and np.isfinite(sims).all()
    assert (risk.garch_vol_forecast(g, 10) > 0).all()


def test_kupiec_perfect_calibration_gives_high_p():
    lr, p = risk.kupiec_pof(5, 500, 0.01)
    assert p > 0.9 and lr >= 0


def test_kupiec_rejects_bad_model():
    _, p = risk.kupiec_pof(30, 500, 0.01)
    assert p < 0.001


def test_christoffersen_detects_clustering():
    clustered = np.zeros(500, dtype=bool)
    clustered[100:110] = True
    clustered[300:310] = True
    _, p = risk.christoffersen_ind(clustered)
    spread = np.zeros(500, dtype=bool)
    spread[::25] = True
    _, p2 = risk.christoffersen_ind(spread)
    assert p < 0.05 < p2


def test_basel_zones():
    assert [risk.basel_zone(x) for x in (0, 4, 5, 9, 10)] == ["Hijau", "Hijau", "Kuning", "Kuning", "Merah"]


@pytest.mark.parametrize("method", risk.BACKTEST_METHODS)
def test_backtest_runs_no_lookahead(df, method):
    r = df["r_sell"].dropna()
    bt = risk.backtest_var(r, 0.99, 500, method)
    assert len(bt) > 400 and bt["var"].gt(0).all()
    assert bt.index.min() >= r.index[500]          # hanya out-of-sample
    s = risk.backtest_summary(bt, 0.99)
    assert s["Pelanggaran"] == int(bt["exc"].sum())
