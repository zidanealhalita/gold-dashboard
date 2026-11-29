"""Smoke test Streamlit untuk seluruh halaman dan beberapa interaksi."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["overview", "premium_spread", "drivers", "volatility_var", "scenario"]


def _run(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    if page != "overview":
        at.switch_page(f"views/{page}.py").run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_error(page):
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error


def test_scenario_preset_updates_sliders():
    at = _run("scenario")
    at.selectbox(key="sc_preset").select("FOMC hawkish (XAU −3%)").run()
    assert not at.exception
    assert at.session_state["sc_xau"] == -3.0
    sell_metric = next(m for m in at.metric if m.label.startswith("Harga jual"))
    assert "-3,00%" in sell_metric.delta      # premium & kurs tetap -> jual turun tepat 3%


def test_scenario_zero_shock_is_neutral():
    at = _run("scenario")
    m = next(m for m in at.metric if m.label.startswith("Nilai portofolio"))
    assert "0,00%" in m.delta


def test_var_confidence_change():
    at = _run("volatility_var")
    at.slider(key="var_conf").set_value(95.0).run()
    assert not at.exception


def test_drivers_antam_target_warns_mechanical_beta():
    at = _run("drivers")
    at.radio(key="drv_target").set_value("Antam jual (Rp/gr)").run()
    assert not at.exception
    assert any("mekanis" in i.value for i in at.info)
