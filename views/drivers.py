"""Halaman 3 — Drivers: korelasi bergulir dan regresi."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import analytics, ui
from src.config import C_DOWN, C_DXY, C_FX, C_INTL, C_MUTED, C_UP, C_VIX, C_YLD

ctx = ui.get_ctx(min_rows=120)
df = ctx.df
ui.page_header("Drivers", "Apa yang berkorelasi dengan emas: USD/IDR, DXY, real yield AS, dan VIX", ctx)

FACTOR_COLORS = {"USD/IDR": C_FX, "DXY": C_DXY, "Real yield AS 10Y": C_YLD, "VIX": C_VIX}

c1, c2, c3 = st.columns([1.2, 2.2, 1.6])
target_name = c1.radio("Variabel yang dijelaskan", list(analytics.TARGETS), key="drv_target")
factors = c2.multiselect("Faktor", list(analytics.FACTORS), default=list(analytics.FACTORS), key="drv_factors")
window = c3.slider("Jendela bergulir (hari kerja)", 30, min(250, len(df) - 30), min(90, len(df) - 30), key="drv_window")

if not factors:
    st.info("Pilih minimal satu faktor.")
    st.stop()

frame = analytics.factor_frame(df, analytics.TARGETS[target_name], factors)
st.caption("Semua analisis memakai perubahan harian (log-return dalam %, real yield dalam poin persen), bukan level, "
           "untuk menghindari regresi semu (spurious) akibat tren.")

# ---- catatan kualitas data
lo_share, hi_share = analytics.clamped_share(df["yld"])
if max(lo_share, hi_share) > 5:
    st.warning(f"**Kualitas data.** Real yield persis sama dengan nilai ekstremnya pada {ui.num(max(lo_share, hi_share), 1)}% hari "
               f"(min {ui.num(df['yld'].min(), 2)}, maks {ui.num(df['yld'].max(), 2)}), mengindikasikan batas bawah/atas buatan pada data. "
               "Perubahan harian real yield pada hari-hari itu adalah nol, sehingga koefisiennya cenderung bias ke arah nol (attenuation).")
if target_name.startswith("Antam"):
    st.info("Return Antam secara identitas = return XAU + return USD/IDR + perubahan premium, sehingga beta terhadap USD/IDR "
            "mendekati 1 **secara mekanis**, bukan temuan empiris. Pilih XAU/USD untuk melihat driver emas yang sebenarnya.")

tab_corr, tab_reg = st.tabs(["Korelasi bergulir", "Regresi"])

# ============================================================ KORELASI
with tab_corr:
    rc = analytics.rolling_correlations(frame, window)
    band = 1.96 / np.sqrt(window)
    fig = go.Figure()
    for name in factors:
        fig.add_trace(go.Scatter(x=rc.index, y=rc[name], name=name, mode="lines", line=dict(color=FACTOR_COLORS[name], width=2)))
    fig.add_hrect(y0=-band, y1=band, fillcolor=C_MUTED, opacity=0.12, line_width=0)
    fig.add_hline(y=0, line=dict(color=C_MUTED, width=1))
    ui.style(fig, height=420, yfmt=".1f")
    fig.update_yaxes(title=f"Korelasi {window} hari dengan {target_name}", range=[-1, 1])
    ui.show(fig)
    st.caption(f"Area abu-abu: ±{ui.num(band, 2)} (≈ batas signifikansi 5% untuk n = {window} jika return independen). "
               "Korelasi di dalam pita tidak dapat dibedakan dari nol.")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("**Korelasi terakhir vs seluruh rentang**")
        full = frame.corr()["target"].drop("target")
        latest = rc.iloc[-1]
        ct = pd.DataFrame({
            "Faktor": factors,
            f"Terakhir ({window} hari)": [latest[f] for f in factors],
            "Seluruh rentang": [full[f] for f in factors],
            "Rentang bergulir": [f"{ui.num(rc[f].min(), 2)} s.d. {ui.num(rc[f].max(), 2)}" for f in factors],
        })
        st.dataframe(ct.style.hide(axis="index").format({c: (lambda v: ui.num(v, 2)) for c in ct.columns[1:3]}, na_rep="n/a"),
                     width="stretch", hide_index=True)
        flat = [f for f in factors if pd.isna(latest[f])]
        if flat:
            st.caption(f"n/a: {', '.join(flat)} konstan (tanpa variasi) dalam {window} hari terakhir sehingga korelasi tidak terdefinisi.")
    with right:
        st.markdown("**Matriks korelasi (seluruh rentang)**")
        cm = frame.rename(columns={"target": target_name}).corr()
        hm = go.Figure(go.Heatmap(
            z=cm.values, x=cm.columns, y=cm.index, zmin=-1, zmax=1, zmid=0,
            colorscale=[[0, "#B5483A"], [0.5, "#FFFFFF"], [1, "#2F5D8A"]],
            text=np.vectorize(lambda v: ui.num(v, 2))(cm.values), texttemplate="%{text}",
            hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>", showscale=False))
        ui.style(hm, height=300, legend=False)
        hm.update_layout(hovermode="closest")
        hm.update_yaxes(autorange="reversed")
        ui.show(hm)

    strongest = full.abs().idxmax()
    st.info(f"**Pembacaan analis.** Pada seluruh rentang, faktor dengan korelasi terkuat terhadap {target_name} adalah "
            f"**{strongest}** ({ui.num(full[strongest], 2)}). Korelasi bergulirnya berkisar {ui.num(rc[strongest].min(), 2)} "
            f"hingga {ui.num(rc[strongest].max(), 2)}, sehingga hubungan ini "
            + ("relatif stabil." if rc[strongest].std() < 0.12 else "berubah-ubah antar rezim pasar."))

# ============================================================ REGRESI
with tab_reg:
    sub1, sub2 = st.tabs(["Regresi sederhana (satu faktor)", "Regresi berganda (semua faktor terpilih)"])

    with sub1:
        f1 = st.selectbox("Faktor", factors, key="drv_single")
        X1, y1 = frame[[f1]], frame["target"]
        res1, tab1, st1 = analytics.ols_hac(y1, X1)
        slope, icpt = res1.params[f1], res1.params["const"]
        xs = np.linspace(X1[f1].min(), X1[f1].max(), 50)
        sc = go.Figure()
        sc.add_trace(go.Scattergl(x=X1[f1], y=y1, mode="markers", name="Hari",
                                  marker=dict(color=FACTOR_COLORS[f1], size=5, opacity=0.45)))
        sc.add_trace(go.Scatter(x=xs, y=icpt + slope * xs, mode="lines", name="Garis OLS", line=dict(color="#1B2430", width=2.5)))
        ui.style(sc, height=380)
        sc.update_layout(hovermode="closest")
        unit = analytics.FACTORS[f1][1]
        sc.update_xaxes(title=f"{f1} ({unit})")
        sc.update_yaxes(title=f"{target_name} (log-return %)")
        ui.show(sc)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Beta (kemiringan)", ui.num(slope, 3), border=True)
        m2.metric("p-value (HAC)", ui.num(tab1.loc[f1, "p-value"], 4), border=True)
        m3.metric("R²", ui.num(st1["r2"], 3), border=True)
        m4.metric("Jumlah observasi", ui.num(st1["n"], 0), border=True)
        sig = tab1.loc[f1, "p-value"] < 0.05
        st.info(f"Kenaikan {f1} sebesar 1 satuan ({unit}) berasosiasi dengan perubahan {target_name} sebesar "
                f"{ui.num(slope, 3)}% pada hari yang sama; hubungan ini "
                f"{'signifikan' if sig else 'tidak signifikan'} pada tingkat 5%, dan menjelaskan {ui.num(st1['r2'] * 100, 1)}% variasi harian. "
                "Asosiasi, bukan kausalitas.")

    with sub2:
        Xm, ym = frame[factors], frame["target"]
        lags = st.slider("Lag Newey-West (HAC)", 0, 20, 5, key="drv_lags",
                         help="Galat baku yang tahan terhadap heteroskedastisitas dan autokorelasi.")
        resm, tabm, stm = analytics.ols_hac(ym, Xm, lags)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R²", ui.num(stm["r2"], 3), border=True)
        m2.metric("R² disesuaikan", ui.num(stm["r2_adj"], 3), border=True)
        m3.metric("Durbin-Watson", ui.num(stm["dw"], 2), help="Sekitar 2 = tanpa autokorelasi residual.", border=True)
        m4.metric("Observasi", ui.num(stm["n"], 0), border=True)

        coef = tabm.drop(index="Konstanta")
        cf = go.Figure(go.Bar(
            x=coef["Koefisien"], y=coef.index, orientation="h",
            error_x=dict(type="data", symmetric=False, array=coef["CI 95% atas"] - coef["Koefisien"],
                         arrayminus=coef["Koefisien"] - coef["CI 95% bawah"], color=C_MUTED),
            marker_color=[C_UP if v > 0 else C_DOWN for v in coef["Koefisien"]],
            hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        cf.add_vline(x=0, line=dict(color="#1B2430", width=1))
        ui.style(cf, height=60 + 70 * len(coef), legend=False)
        cf.update_layout(hovermode="closest")
        cf.update_xaxes(title=f"Koefisien terhadap {target_name} (garis = CI 95%)", tickformat=".2f")
        cf.update_yaxes(autorange="reversed")
        ui.show(cf)

        units = {"Konstanta": "% / hari", **{f: analytics.FACTORS[f][1] for f in factors}}
        show_tab = tabm.copy()
        show_tab.insert(0, "Satuan faktor", [units[i] for i in show_tab.index])
        st.dataframe(
            show_tab.style.format({c: (lambda v: ui.num(v, 4 if c == "p-value" else 3)) for c in show_tab.columns[1:]}),
            width="stretch")

        fit = go.Figure()
        fit.add_trace(go.Scattergl(x=resm.fittedvalues, y=ym, mode="markers", marker=dict(size=5, opacity=0.4, color=C_INTL), name="Hari"))
        lim = [min(resm.fittedvalues.min(), ym.min()), max(resm.fittedvalues.max(), ym.max())]
        fit.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=C_MUTED, dash="dash"), name="Garis 45°"))
        ui.style(fit, height=340)
        fit.update_layout(hovermode="closest")
        fit.update_xaxes(title="Nilai prediksi (%)")
        fit.update_yaxes(title="Nilai aktual (%)")
        with st.expander("Aktual vs prediksi"):
            ui.show(fit)

        sig_f = [f for f in factors if tabm.loc[f, "p-value"] < 0.05]
        st.info(f"**Pembacaan analis.** Faktor signifikan pada 5%: "
                f"{', '.join(sig_f) if sig_f else 'tidak ada'}. Model menjelaskan {ui.num(stm['r2'] * 100, 1)}% variasi harian "
                f"{target_name}; sisanya ({ui.num((1 - stm['r2']) * 100, 1)}%) berasal dari faktor lain atau derau. "
                "Hubungan harian bukan jaminan hubungan pada horizon yang lebih panjang.")
