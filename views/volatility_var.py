"""Halaman 4 — Volatilitas, GARCH(1,1), VaR/CVaR, dan backtest."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import risk, ui
from src.config import C_BUYBACK, C_DOWN, C_FX, C_INTL, C_MUTED, C_SELL, TRADING_DAYS

ctx = ui.get_ctx(min_rows=250)
df = ctx.df
ui.page_header("Volatilitas & Value-at-Risk", "Seberapa besar fluktuasi dan kerugian wajar pada posisi emas", ctx)

ASSETS = {
    "Antam jual (Rp/gr)": "r_sell",
    "Antam buyback (Rp/gr)": "r_buyback",
    "XAU/USD": "r_xau",
    "Setara internasional (Rp/gr)": "r_intl",
}


@st.cache_data(show_spinner="Mengestimasi GARCH(1,1)…")
def cached_garch(r: pd.Series, dist: str):
    return risk.fit_garch(r, dist)


# ------------------------------------------------------------ parameter
with st.container(border=True):
    p1, p2, p3 = st.columns(3)
    asset = p1.selectbox("Aset yang dianalisis", list(ASSETS), key="var_asset",
                         help="Buyback = nilai yang benar-benar diterima jika menjual kembali ke Antam.")
    r_full = df[ASSETS[asset]].dropna()
    est_n = p2.slider("Jendela estimasi (hari kerja terakhir)", 120, len(r_full), len(r_full), key="var_est")
    garch_dist = p3.radio("Distribusi inovasi GARCH", ["Student-t", "Normal"], horizontal=True, key="var_gd")
    q1, q2, q3, q4 = st.columns(4)
    conf_pct = q1.slider("Tingkat keyakinan (%)", 90.0, 99.5, 99.0, 0.5, key="var_conf")
    horizon = q2.select_slider("Horizon (hari kerja)", [1, 5, 10, 21], value=1, key="var_h")
    position = q3.number_input("Nilai posisi (Rp)", min_value=1_000_000, value=100_000_000, step=10_000_000, key="var_pos")
    n_sims = q4.select_slider("Jumlah simulasi", [10_000, 50_000, 100_000, 200_000], value=100_000, key="var_n")
    seed = st.number_input("Seed simulasi (agar hasil dapat direproduksi)", 0, 10_000, 42, key="var_seed")

conf = conf_pct / 100
r = r_full.iloc[-est_n:]

try:
    garch = cached_garch(r, "t" if garch_dist == "Student-t" else "normal")
    if not garch.converged:
        st.warning("Optimisasi GARCH tidak melaporkan konvergensi penuh; interpretasi parameter dengan hati-hati.")
except Exception as exc:  # noqa: BLE001
    garch = None
    st.warning(f"GARCH gagal diestimasi ({exc}). Bagian terkait GARCH dilewati.")

tab_vol, tab_var, tab_bt = st.tabs(["Volatilitas & GARCH", "VaR & CVaR", "Backtest VaR"])

# ============================================================ VOLATILITAS
with tab_vol:
    v21, v63, ew = risk.rolling_vol(r, 21), risk.rolling_vol(r, 63), risk.ewma_vol(r)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Vol 21 hari (tahunan)", ui.pct(v21.iloc[-1] * 100, 1), border=True)
    k2.metric("Vol 63 hari (tahunan)", ui.pct(v63.iloc[-1] * 100, 1), border=True)
    k3.metric("EWMA λ=0,94 (tahunan)", ui.pct(ew.iloc[-1] * 100, 1), border=True)
    if garch is not None:
        k4.metric("GARCH hari ini (tahunan)", ui.pct(garch.cond_vol.iloc[-1] * np.sqrt(TRADING_DAYS) * 100, 1), border=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v21.index, y=v21 * 100, name="Realisasi 21 hari", line=dict(color=C_BUYBACK, width=1.6)))
    fig.add_trace(go.Scatter(x=v63.index, y=v63 * 100, name="Realisasi 63 hari", line=dict(color=C_SELL, width=2.4)))
    fig.add_trace(go.Scatter(x=ew.index, y=ew * 100, name="EWMA (λ=0,94)", line=dict(color=C_INTL, width=1.6, dash="dot")))
    if garch is not None:
        fig.add_trace(go.Scatter(x=garch.cond_vol.index, y=garch.cond_vol * np.sqrt(TRADING_DAYS) * 100,
                                 name="GARCH(1,1) kondisional", line=dict(color=C_FX, width=1.8)))
    ui.style(fig, height=420, yfmt=".0f")
    fig.update_yaxes(title="Volatilitas tahunan (%)")
    ui.show(fig)

    pct_rank = (v21.dropna() <= v21.iloc[-1]).mean() * 100
    st.caption(f"Volatilitas 21 hari saat ini berada di persentil {ui.num(pct_rank, 0)} dari riwayatnya. "
               f"Anualisasi memakai √{TRADING_DAYS} hari kerja.")

    if garch is not None:
        st.markdown("#### GARCH(1,1)")
        left, right = st.columns([1, 1.2])
        with left:
            rows = [
                ("μ (rata-rata harian, %)", ui.num(garch.mu, 4)),
                ("ω", ui.num(garch.omega, 4)),
                ("α (reaksi terhadap kejutan)", ui.num(garch.alpha, 4)),
                ("β (persistensi volatilitas)", ui.num(garch.beta, 4)),
                ("α + β (persistensi total)", ui.num(garch.persistence, 4)),
            ]
            if garch.nu is not None:
                rows.append(("ν (derajat kebebasan t)", ui.num(garch.nu, 2)))
            rows += [
                ("Waktu paruh kejutan (hari)", ui.num(garch.half_life, 1) if np.isfinite(garch.half_life) else "∞"),
                ("Vol jangka panjang (tahunan)", ui.pct(garch.uncond_vol_daily * np.sqrt(TRADING_DAYS), 1) if np.isfinite(garch.uncond_vol_daily) else "tidak stasioner"),
                ("Log-likelihood", ui.num(garch.loglik, 1)),
            ]
            st.dataframe(pd.DataFrame(rows, columns=["Parameter", "Nilai"]), hide_index=True, width="stretch")
        with right:
            fc = risk.garch_vol_forecast(garch, 10) * np.sqrt(TRADING_DAYS)
            ff = go.Figure(go.Scatter(x=fc.index, y=fc.values, mode="lines+markers", line=dict(color=C_FX, width=2.5), name="Prakiraan vol"))
            if np.isfinite(garch.uncond_vol_daily):
                ff.add_hline(y=garch.uncond_vol_daily * np.sqrt(TRADING_DAYS), line=dict(color=C_MUTED, dash="dash"),
                             annotation_text="Rata-rata jangka panjang", annotation_position="bottom right")
            ui.style(ff, height=300, legend=False, yfmt=".1f")
            ff.update_layout(hovermode="x")
            ff.update_xaxes(title="Hari ke depan", dtick=1)
            if np.isfinite(garch.uncond_vol_daily):
                lr_ = garch.uncond_vol_daily * np.sqrt(TRADING_DAYS)
                ff.update_yaxes(range=[min(fc.min(), lr_) * 0.98, max(fc.max(), lr_) * 1.02])
            ff.update_yaxes(title="Vol tahunan (%)")
            ui.show(ff)
        if garch.persistence >= 0.995:
            st.warning("α + β mendekati 1: volatilitas hampir tidak kembali ke rata-rata (IGARCH). Prakiraan jangka panjang tidak andal.")
        st.info(f"**Pembacaan analis.** Persistensi α+β = {ui.num(garch.persistence, 3)} dengan waktu paruh kejutan sekitar "
                f"{ui.num(garch.half_life, 1)} hari kerja. "
                + ("Volatilitas bersifat bergerombol (volatility clustering) tetapi kejutan cepat mereda."
                   if garch.half_life < 15 else "Kejutan volatilitas bertahan cukup lama."))

# ================================================================== VaR
with tab_var:
    comp, dists = risk.var_comparison(r, conf, horizon, n_sims, int(seed), garch)
    comp["VaR (Rp)"] = comp["VaR"] * position
    comp["CVaR (Rp)"] = comp["CVaR (ES)"] * position

    hist_row = comp.iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric(f"VaR historis {ui.num(conf_pct, 1)}% · {horizon} hari", ui.pct(hist_row["VaR"] * 100), ui.rp(hist_row["VaR (Rp)"]), delta_color="off", delta_arrow="off", border=True)
    m2.metric("CVaR / Expected Shortfall historis", ui.pct(hist_row["CVaR (ES)"] * 100), ui.rp(hist_row["CVaR (Rp)"]), delta_color="off", delta_arrow="off", border=True)
    m3.metric("Rentang VaR antar metode", f"{ui.pct(comp['VaR'].min() * 100)} – {ui.pct(comp['VaR'].max() * 100)}",
              f"{ui.rp_short(comp['VaR (Rp)'].min())} – {ui.rp_short(comp['VaR (Rp)'].max())}", delta_color="off", delta_arrow="off", border=True)

    show_t = comp[["Metode", "VaR", "VaR (Rp)", "CVaR (ES)", "CVaR (Rp)", "Observasi/simulasi"]].copy()
    st.dataframe(
        show_t.style.hide(axis="index").format({
            "VaR": lambda v: ui.pct(v * 100), "CVaR (ES)": lambda v: ui.pct(v * 100),
            "VaR (Rp)": lambda v: ui.rp(v), "CVaR (Rp)": lambda v: ui.rp(v),
            "Observasi/simulasi": lambda v: ui.num(v, 0)}),
        width="stretch", hide_index=True)

    bar = go.Figure()
    bar.add_trace(go.Bar(x=comp["Metode"], y=comp["VaR"] * 100, name="VaR", marker_color=C_SELL))
    bar.add_trace(go.Bar(x=comp["Metode"], y=comp["CVaR (ES)"] * 100, name="CVaR", marker_color=C_FX))
    ui.style(bar, height=330, yfmt=".1f")
    bar.update_layout(barmode="group", hovermode="x")
    bar.update_yaxes(title="Kerugian (% dari posisi)")
    ui.show(bar)

    choice = st.selectbox("Distribusi untuk histogram", comp["Metode"].tolist(), key="var_hist_choice")
    loss = dists[choice]
    row = comp[comp["Metode"] == choice].iloc[0]
    hf = go.Figure(go.Histogram(x=-loss * 100, nbinsx=80, marker_color=C_INTL, opacity=0.8, name="Distribusi imbal hasil"))
    hf.add_vline(x=-row["VaR"] * 100, line=dict(color=C_SELL, width=2.5), annotation_text="VaR", annotation_position="top left")
    hf.add_vline(x=-row["CVaR (ES)"] * 100, line=dict(color=C_DOWN, width=2.5, dash="dash"), annotation_text="CVaR", annotation_position="top left")
    ui.style(hf, height=360, legend=False)
    hf.update_layout(hovermode="closest")
    hf.update_xaxes(title=f"Imbal hasil {horizon} hari (%)")
    hf.update_yaxes(title="Frekuensi")
    ui.show(hf)

    st.info(f"**Cara membaca.** Dengan keyakinan {ui.num(conf_pct, 1)}%, kerugian posisi {ui.rp(position)} dalam {horizon} hari kerja "
            f"diperkirakan tidak melebihi **{ui.rp(hist_row['VaR (Rp)'])}** (historis). Pada {ui.num(100 - conf_pct, 1)}% hari terburuk, "
            f"rata-rata kerugiannya sekitar **{ui.rp(hist_row['CVaR (Rp)'])}** (CVaR). "
            f"Perhitungan memakai {ui.num(len(r), 0)} hari terakhir pada aset '{asset}'.")
    notes = []
    if horizon > 1:
        notes.append(f"VaR historis horizon {horizon} hari memakai jendela tumpang-tindih sehingga sampel efektif jauh lebih kecil.")
    if (1 - conf) * len(r) < 10:
        notes.append(f"Pada keyakinan {ui.num(conf_pct, 1)}%, hanya ±{ui.num((1 - conf) * len(r), 0)} observasi historis berada di ekor — estimasi historis kasar.")
    notes.append("Monte Carlo Normal/Student-t mengasumsikan volatilitas konstan; GARCH memakai volatilitas terkini sehingga mencerminkan kondisi pasar saat ini.")
    notes.append("VaR bukan batas kerugian maksimum, dan tidak menyertakan biaya spread saat pembelian awal.")
    for n_ in notes:
        st.caption("• " + n_)

# ============================================================ BACKTEST
with tab_bt:
    st.markdown("Backtest **out-of-sample**: untuk setiap hari, VaR 1 hari dihitung hanya dari data sebelum hari itu, "
                "lalu dibandingkan dengan return aktual. Pelanggaran = kerugian aktual melebihi VaR.")
    b1, b2 = st.columns([2, 1])
    methods = b1.multiselect("Metode VaR", risk.BACKTEST_METHODS, default=risk.BACKTEST_METHODS, key="bt_methods")
    max_w = max(120, min(750, len(r_full) - 150))
    bt_window = b2.slider("Jendela estimasi (hari)", 120, max_w, min(500, max_w), 10, key="bt_window")
    st.caption(f"Keyakinan {ui.num(conf_pct, 1)}% (ikut parameter di atas). Backtest memakai seluruh rentang analisis, bukan hanya jendela estimasi di atas.")

    if not methods:
        st.info("Pilih minimal satu metode.")
    else:
        results = {}
        with st.spinner("Menjalankan backtest…"):
            for m in methods:
                results[m] = risk.backtest_var(r_full, conf, bt_window, m)
        rows = []
        for m, bt in results.items():
            s = risk.backtest_summary(bt, conf)
            ok = s["Kupiec p"] >= 0.05 and (np.isnan(s["Christoffersen p"]) or s["Christoffersen p"] >= 0.05)
            rows.append({"Metode": m, **s,
                         "Zona Basel": risk.basel_zone(s["Pelanggaran 250 hari terakhir"]) if abs(conf - 0.99) < 1e-9 else "n/a",
                         "Kesimpulan": "Lolos" if ok else "Ditolak"})
        bt_tab = pd.DataFrame(rows)
        st.dataframe(
            bt_tab.drop(columns=["Pelanggaran 250 hari terakhir"]).style.hide(axis="index").format({
                "Observasi": lambda v: ui.num(v, 0), "Pelanggaran": lambda v: ui.num(v, 0),
                "Diharapkan": lambda v: ui.num(v, 1), "Rasio (%)": lambda v: ui.num(v, 2),
                "Kupiec p": lambda v: ui.num(v, 3), "Christoffersen p": lambda v: ui.num(v, 3),
                "CC p": lambda v: ui.num(v, 3)}),
            width="stretch", hide_index=True)
        st.caption("Kupiec: frekuensi pelanggaran sesuai harapan? Christoffersen: apakah pelanggaran bergerombol? CC = conditional coverage (gabungan keduanya). "
                   "p < 0,05 → model ditolak. 'n/a' pada p-value berarti pelanggaran terlalu sedikit untuk uji tersebut. "
                   "Zona Basel (hijau 0–4, kuning 5–9, merah ≥10 pelanggaran/250 hari) hanya relevan untuk keyakinan 99%.")

        pick = st.selectbox("Tampilkan grafik untuk", methods, key="bt_pick")
        bt = results[pick]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bt.index, y=np.expm1(bt["ret"]) * 100, name="Return harian", mode="lines", line=dict(color=C_MUTED, width=1)))
        fig.add_trace(go.Scatter(x=bt.index, y=-bt["var"] * 100, name=f"−VaR {ui.num(conf_pct, 1)}%", mode="lines", line=dict(color=C_SELL, width=2)))
        ex = bt[bt["exc"]]
        fig.add_trace(go.Scatter(x=ex.index, y=np.expm1(ex["ret"]) * 100, name="Pelanggaran", mode="markers",
                                 marker=dict(color=C_DOWN, size=9, symbol="x", line=dict(width=1.5))))
        ui.style(fig, height=400, yfmt=".1f")
        fig.update_yaxes(title="Return harian (%)")
        ui.show(fig)

        worst = bt_tab.sort_values("Kupiec p").iloc[0]
        failed = bt_tab[bt_tab["Kesimpulan"] == "Ditolak"]["Metode"].tolist()
        st.info("**Pembacaan analis.** " + (
            f"Metode yang ditolak oleh uji statistik: {', '.join(failed)}. " if failed else
            "Semua metode terpilih lolos uji Kupiec dan Christoffersen pada tingkat 5%. ")
            + f"Dengan {ui.num(worst['Observasi'], 0)} observasi uji dan keyakinan {ui.num(conf_pct, 1)}%, daya uji statistik terbatas "
              "— lolos berarti 'tidak terbukti salah', bukan 'terbukti benar'.")
