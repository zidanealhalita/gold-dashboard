"""Halaman 2 — Premium & Spread."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import analytics, ui
from src.config import C_BUYBACK, C_INTL, C_MUTED, C_SELL

ctx = ui.get_ctx()
df = ctx.df
ui.page_header("Premium & Spread", "Seberapa mahal Antam dibanding harga internasional, dan berapa biaya putar-balik jual-buyback", ctx)

last = df.iloc[-1]
prem_pct_rank = analytics.percentile_rank(df["premium_pct"], last["premium_pct"])
spr_pct_rank = analytics.percentile_rank(df["spread_pct"], last["spread_pct"])
be = analytics.breakeven_rise(last["spread_pct"])

k1, k2, k3, k4 = st.columns(4)
k1.metric("Premium saat ini", ui.pct(last["premium_pct"]), f"{ui.rp(last['premium_idr'])} / gram", delta_color="off", delta_arrow="off", border=True)
k2.metric("Posisi premium vs riwayat", f"Persentil {ui.num(prem_pct_rank, 0)}",
          f"rata-rata {ui.pct(df['premium_pct'].mean())}", delta_color="off", delta_arrow="off", border=True,
          help="Persentil 50 = tepat di median rentang terpilih; semakin tinggi semakin mahal dibanding riwayat.")
k3.metric("Spread jual–buyback", ui.pct(last["spread_pct"]), f"persentil {ui.num(spr_pct_rank, 0)}", delta_color="off", delta_arrow="off", border=True)
k4.metric("Titik impas (break-even)", ui.pct(be), "kenaikan jual agar impas", delta_color="off", delta_arrow="off", border=True,
          help="Jika membeli di harga jual hari ini dan spread tetap, harga jual harus naik sebesar ini "
               "agar buyback di masa depan sama dengan harga beli.")

tab_prem, tab_spr, tab_hold = st.tabs(["Premium", "Spread jual–buyback", "Impas & periode kepemilikan"])

# ============================================================== PREMIUM
with tab_prem:
    unit = st.radio("Satuan", ["Persen (%)", "Rupiah per gram"], horizontal=True, key="prem_unit")
    ma = st.slider("Jendela rata-rata bergulir (hari kerja)", 5, 120, 30, key="prem_ma")
    col = "premium_pct" if unit.startswith("Persen") else "premium_idr"
    s = df[col]
    mu, sd = s.mean(), s.std()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=[mu + sd] * len(df), mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=df.index, y=[mu - sd] * len(df), mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(156,107,0,0.10)", name="Rata-rata ± 1 SD", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df.index, y=s, name="Premium harian", mode="lines", line=dict(color=C_BUYBACK, width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=s.rolling(ma).mean(), name=f"Rata-rata {ma} hari", mode="lines", line=dict(color=C_SELL, width=2.5)))
    fig.add_hline(y=mu, line=dict(color=C_MUTED, dash="dash", width=1))
    ui.style(fig, height=400, yfmt=".2f" if col == "premium_pct" else ",.0f")
    fig.update_yaxes(title="Premium (%)" if col == "premium_pct" else "Premium (Rp/gram)")
    ui.show(fig)

    left, right = st.columns(2)
    with left:
        st.markdown("**Distribusi premium**")
        h = go.Figure(go.Histogram(x=s, nbinsx=40, marker_color=C_BUYBACK, name="Frekuensi hari"))
        h.add_vline(x=s.iloc[-1], line=dict(color=C_SELL, width=2.5), annotation_text="Saat ini", annotation_position="top")
        ui.style(h, height=330, legend=False)
        h.update_layout(hovermode="closest", bargap=0.05)
        h.update_xaxes(title="Premium (%)" if col == "premium_pct" else "Premium (Rp/gram)")
        ui.show(h)
    with right:
        st.markdown("**Rata-rata premium per bulan (%)**")
        m = df["premium_pct"].groupby([df.index.year, df.index.month]).mean().unstack()
        m = m.reindex(columns=range(1, 13))
        months = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
        hm = go.Figure(go.Heatmap(
            z=m.values, x=months, y=[str(i) for i in m.index], colorscale=[[0, "#F6EBC9"], [1, "#7A5200"]],
            text=np.where(np.isnan(m.values), "", np.vectorize(lambda v: ui.num(v, 1))(np.nan_to_num(m.values))),
            texttemplate="%{text}", hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>", colorbar=dict(title="%"),
        ))
        ui.style(hm, height=330, legend=False)
        hm.update_layout(hovermode="closest")
        hm.update_yaxes(autorange="reversed", type="category")
        ui.show(hm)

    st.markdown("**Premium vs harga emas internasional**")
    dual = make_subplots(specs=[[{"secondary_y": True}]])
    dual.add_trace(go.Scatter(x=df.index, y=df["xau"], name="XAU/USD (kiri)", line=dict(color=C_INTL, width=1.8)), secondary_y=False)
    dual.add_trace(go.Scatter(x=df.index, y=df["premium_pct"].rolling(ma).mean(), name=f"Premium, rata-rata {ma} hari (kanan)", line=dict(color=C_SELL, width=2)), secondary_y=True)
    ui.style(dual, height=340)
    dual.update_yaxes(title="US$/oz", tickformat=",.0f", secondary_y=False)
    dual.update_yaxes(title="Premium (%)", tickformat=".1f", secondary_y=True, showgrid=False)
    ui.show(dual)

    corr_level = df["xau"].corr(df["premium_pct"])
    corr_chg = (df["xau"].pct_change() * 100).corr(df["premium_pct"].diff())
    z = (last["premium_pct"] - mu) / sd if sd else np.nan
    st.info(
        f"**Pembacaan analis.** Premium terakhir {ui.pct(last['premium_pct'])} berada di persentil "
        f"{ui.num(prem_pct_rank, 0)} (z = {ui.num(z, 1)}). Korelasi level premium dengan XAU/USD "
        f"{ui.num(corr_level, 2)}; korelasi perubahan harian premium dengan return XAU {ui.num(corr_chg, 2)}. "
        + ("Hubungan harian praktis nol, jadi premium bergerak relatif independen dari laju kenaikan emas pada data ini."
           if abs(corr_chg) < 0.1 else
           "Ada hubungan harian yang cukup terlihat antara gerak emas dan perubahan premium.")
    )

# ============================================================== SPREAD
with tab_spr:
    ma_s = st.slider("Jendela rata-rata bergulir (hari kerja)", 5, 180, 60, key="spr_ma")
    sf = go.Figure()
    sf.add_trace(go.Scatter(x=df.index, y=df["spread_pct"], name="Spread harian (%)", mode="lines", line=dict(color=C_BUYBACK, width=1)))
    sf.add_trace(go.Scatter(x=df.index, y=df["spread_pct"].rolling(ma_s).mean(), name=f"Rata-rata {ma_s} hari", line=dict(color=C_SELL, width=2.5)))
    ui.style(sf, height=380, yfmt=".2f")
    sf.update_yaxes(title="Spread (% dari harga jual)")
    ui.show(sf)

    a, b = st.columns(2)
    with a:
        st.markdown("**Spread dalam Rp per gram**")
        rf = go.Figure(go.Scatter(x=df.index, y=df["spread_idr"], mode="lines", line=dict(color=C_SELL, width=1.5), name="Spread (Rp/gr)",
                                  fill="tozeroy", fillcolor="rgba(210,174,69,0.25)"))
        ui.style(rf, height=320, yfmt=",.0f", legend=False)
        ui.show(rf)
    with b:
        st.markdown("**Sebaran spread (%) per tahun**")
        bx = go.Figure()
        for yr, g in df.groupby(df.index.year):
            bx.add_trace(go.Box(y=g["spread_pct"], name=str(yr), marker_color=C_SELL, line=dict(color=C_SELL), boxmean=True, showlegend=False))
        ui.style(bx, height=320, legend=False)
        bx.update_layout(hovermode="closest")
        bx.update_yaxes(tickformat=".1f")
        ui.show(bx)

    yearly = df.groupby(df.index.year).agg(
        spread_pct_mean=("spread_pct", "mean"), spread_pct_max=("spread_pct", "max"),
        spread_idr_mean=("spread_idr", "mean"), premium_mean=("premium_pct", "mean"),
    )
    yt = yearly.rename(columns={"spread_pct_mean": "Spread rata-rata (%)", "spread_pct_max": "Spread maks (%)",
                                "spread_idr_mean": "Spread rata-rata (Rp/gr)", "premium_mean": "Premium rata-rata (%)"})
    yt.index.name = "Tahun"
    st.dataframe(yt.style.format({"Spread rata-rata (%)": lambda v: ui.num(v, 2), "Spread maks (%)": lambda v: ui.num(v, 2),
                                  "Spread rata-rata (Rp/gr)": lambda v: ui.num(v, 0), "Premium rata-rata (%)": lambda v: ui.num(v, 2)}),
                 width="stretch")
    trend = np.polyfit(np.arange(len(df)), df["spread_pct"], 1)[0] * 252
    st.info(f"**Pembacaan analis.** Spread saat ini {ui.pct(last['spread_pct'])}, rata-rata {ui.pct(df['spread_pct'].mean())} "
            f"(rentang {ui.pct(df['spread_pct'].min())}–{ui.pct(df['spread_pct'].max())}). Tren linier sekitar "
            f"{ui.num(trend, 2)} pp per tahun. Spread adalah biaya tetap putar-balik yang tidak bergantung arah harga: "
            f"pembeli baru perlu harga naik ±{ui.pct(be)} hanya untuk impas.")

# ============================================================== IMPAS
with tab_hold:
    st.markdown("Beli di **harga jual** hari *t*, lalu jual di **harga buyback** hari *t + h*. "
                "Spread sudah termasuk; biaya lain (pajak, ongkos cetak/pengiriman) tidak dimodelkan.")
    horizon_opts = {"1 bulan (21 hari)": 21, "3 bulan (63 hari)": 63, "6 bulan (126 hari)": 126, "1 tahun (252 hari)": 252}
    chosen = st.multiselect("Horizon kepemilikan", list(horizon_opts), default=list(horizon_opts))
    if chosen:
        table, dists = analytics.holding_period_table(df, {k: horizon_opts[k] for k in chosen})
        if table.empty:
            st.warning("Rentang data terlalu pendek untuk horizon yang dipilih.")
        else:
            st.dataframe(
                table.style.hide(axis="index").format({
                    "Jumlah periode": lambda v: ui.num(v, 0), "% periode untung": lambda v: ui.num(v, 1),
                    "Median (%)": lambda v: ui.num(v, 2), "Persentil 5 (%)": lambda v: ui.num(v, 2),
                    "Terburuk (%)": lambda v: ui.num(v, 2), "Terbaik (%)": lambda v: ui.num(v, 2)}),
                width="stretch", hide_index=True)
            bxf = go.Figure()
            for label, ret in dists.items():
                bxf.add_trace(go.Box(y=ret, name=label.split(" (")[0], marker_color=C_INTL, line=dict(color=C_INTL), boxmean=True, showlegend=False))
            bxf.add_hline(y=0, line=dict(color=C_MUTED, dash="dash"))
            ui.style(bxf, height=360, legend=False)
            bxf.update_layout(hovermode="closest")
            bxf.update_yaxes(title="Imbal hasil setelah spread (%)", tickformat=".0f")
            ui.show(bxf)
            worst_h = table.sort_values("% periode untung").iloc[0]
            st.warning(
                f"**Peringatan bias sampel.** Harga jual Antam pada data ini naik {ui.num((df['sell'].iloc[-1] / df['sell'].iloc[0] - 1) * 100, 0)}% "
                f"sepanjang rentang terpilih, sehingga proporsi periode untung kemungkinan besar terlalu optimistis untuk masa depan. "
                f"Horizon terlemah: {worst_h['Horizon']} dengan {ui.num(worst_h['% periode untung'], 1)}% periode untung. "
                f"Periode yang tumpang tindih juga membuat sampel efektif jauh lebih kecil dari jumlah periode."
            )
