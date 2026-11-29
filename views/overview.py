"""Halaman 1 — Overview."""
import textwrap

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src import analytics, ui
from src.config import C_BUYBACK, C_DOWN, C_FX, C_INTL, C_MUTED, C_SELL, C_UP

ctx = ui.get_ctx()
df = ctx.df
ui.page_header("Monitor Harga Emas Antam", "Overview: harga terakhir, perubahan, dan peristiwa pasar", ctx)

last, prev = df.iloc[-1], df.iloc[-2]


def d_pct(col):
    return f"{ui.pct((last[col] / prev[col] - 1) * 100, 2, sign=True)} vs hari sebelumnya"


# ---------------------------------------------------------------- KPI
c1, c2, c3 = st.columns(3)
c1.metric("Antam jual / gram", ui.rp(last["sell"]), d_pct("sell"), border=True)
c2.metric("Antam buyback / gram", ui.rp(last["buyback"]), d_pct("buyback"), border=True)
c3.metric("Premium vs internasional", ui.pct(last["premium_pct"]),
          f"{ui.num(last['premium_pct'] - prev['premium_pct'], 2)} pp · {ui.rp(last['premium_idr'])}/gr",
          delta_color="off", delta_arrow="off", border=True)
c4, c5, c6 = st.columns(3)
c4.metric("XAU/USD per troy oz", f"US$ {ui.num(last['xau'], 2)}", d_pct("xau"), border=True)
c5.metric("USD/IDR", ui.rp(last["fx"]), d_pct("fx"), delta_color="inverse", border=True,
          help="Warna delta dibalik: kenaikan USD/IDR berarti rupiah melemah.")
c6.metric("Spread jual–buyback", ui.pct(last["spread_pct"]),
          f"{ui.num(last['spread_pct'] - prev['spread_pct'], 2)} pp · {ui.rp(last['spread_idr'])}/gr",
          delta_color="off", delta_arrow="off", border=True)

# ----------------------------------------------------- tabel perubahan
st.subheader("Perubahan harga")
chg = analytics.change_table(df, {
    "Antam jual (Rp/gr)": "sell",
    "Antam buyback (Rp/gr)": "buyback",
    "Setara internasional (Rp/gr)": "intl",
    "XAU/USD": "xau",
    "USD/IDR": "fx",
})
pct_cols = [c for c in chg.columns if c not in ("Metrik", "Terakhir")]


def _color(v):
    if v != v:  # NaN
        return ""
    return f"color: {C_UP}" if v > 0 else (f"color: {C_DOWN}" if v < 0 else "")


styled = (
    chg.style.hide(axis="index")
    .format({"Terakhir": lambda v: ui.num(v, 2 if v < 100000 else 0), **{c: (lambda v: ui.pct(v, 2, sign=True)) for c in pct_cols}}, na_rep="–")
    .map(_color, subset=pct_cols)
)
st.dataframe(styled, width="stretch", hide_index=True)
st.caption("Perubahan YTD dihitung dari penutupan terakhir tahun sebelumnya (kosong bila tidak ada di rentang terpilih).")

# ------------------------------------------------------ grafik + event
st.subheader("Harga Antam dengan anotasi event")
col_a, col_b, col_c = st.columns([1.2, 2, 1])
mode = col_a.radio("Tampilan", ["Harga (Rp/gr)", "Indeks (awal = 100)"], horizontal=False)
if mode.startswith("Harga"):
    options = {"Antam jual": ("sell", C_SELL), "Antam buyback": ("buyback", C_BUYBACK),
               "Setara internasional": ("intl", C_INTL)}
    default = ["Antam jual", "Antam buyback"]
else:
    options = {"Antam jual": ("sell", C_SELL), "XAU/USD": ("xau", C_INTL),
               "USD/IDR": ("fx", C_FX), "Setara internasional (Rp)": ("intl", C_MUTED)}
    default = ["Antam jual", "XAU/USD", "USD/IDR"]
chosen = col_b.multiselect("Seri", list(options), default=default)
show_events = col_c.toggle("Tampilkan event", value=True, disabled=ctx.events.empty)

if not chosen:
    st.info("Pilih minimal satu seri.")
else:
    fig = go.Figure()
    first_y = None
    for name in chosen:
        col, color = options[name]
        y = df[col] if mode.startswith("Harga") else df[col] / df[col].iloc[0] * 100
        first_y = y if first_y is None else first_y
        fig.add_trace(go.Scatter(x=df.index, y=y, name=name, mode="lines", line=dict(color=color, width=2),
                                 hovertemplate="%{y:,.0f}" if mode.startswith("Harga") else "%{y:,.1f}"))
    all_y = [fig_trace.y for fig_trace in fig.data]
    y_min = min(float(np.nanmin(y)) for y in all_y)
    y_max = max(float(np.nanmax(y)) for y in all_y)
    y_rng = y_max - y_min
    if show_events and first_y is not None and not ctx.events.empty:
        span = (df.index[-1] - df.index[0]).days or 1
        xs, ys, hov, cols = [], [], [], []
        for i, (_, e) in enumerate(ctx.events.iterrows()):
            t = df.index.searchsorted(e["date"])
            if t >= len(df):
                continue
            x, y = df.index[t], float(first_y.iloc[t])
            color = C_UP if e["approx_xau_move_pct"] >= 0 else C_DOWN
            frac = (x - df.index[0]).days / span
            lane_y = y_max + (0.12 + 0.13 * (i % 3)) * y_rng       # 3 jalur label di atas data
            fig.add_shape(type="line", x0=x, x1=x, y0=y, y1=lane_y, xref="x", yref="y",
                          line=dict(color=C_MUTED, width=1, dash="dot"))
            fig.add_annotation(
                x=x, y=lane_y, text="<br>".join(textwrap.wrap(e["label"], 26)), showarrow=False,
                xanchor="left" if frac < 0.12 else ("right" if frac > 0.88 else "center"), yanchor="bottom",
                align="left" if frac < 0.12 else ("right" if frac > 0.88 else "center"),
                font=dict(size=11, color="#5B6B7A"),
            )
            xs.append(x); ys.append(y); cols.append(color)
            hov.append(f"<b>{e['event']}</b><br>{e['date']:%d %b %Y} · {e['category']}"
                       f"<br>Perkiraan gerak XAU: {ui.pct(e['approx_xau_move_pct'], 1, sign=True)}")
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="Event", hovertext=hov, hoverinfo="text",
                                 marker=dict(symbol="diamond", size=11, color=cols, line=dict(color="white", width=1))))
        fig.update_yaxes(range=[y_min - 0.04 * y_rng, y_max + 0.62 * y_rng])
    ui.style(fig, height=480, yfmt=",.0f" if mode.startswith("Harga") else ",.0f")
    fig.update_layout(hovermode="x unified")
    ui.show(fig)
    if show_events:
        st.caption("Penanda ◆ hijau = event dengan perkiraan gerak XAU naik, merah = turun. Event pada file bersifat sintetis.")

# ------------------------------------------------------------- atribusi
st.subheader("Apa yang menggerakkan harga jual Antam?")
periods = {"1 bulan": 21, "3 bulan": 63, "6 bulan": 126, "1 tahun": 252, "Seluruh rentang": None}
pick = st.radio("Periode", list(periods), index=1, horizontal=True, key="attr_period")
n = periods[pick]
sub = df if (n is None or len(df) <= n) else df.iloc[-(n + 1):]
a = analytics.attribution(df, sub.index[0], sub.index[-1])
total = a["end"] - a["start"]

levels = [a["start"], a["start"] + a["xau"], a["start"] + a["xau"] + a["fx"], a["end"]]
fig = go.Figure(go.Waterfall(
    x=["Harga awal", "Efek XAU/USD", "Efek USD/IDR", "Efek premium", "Harga akhir"],
    measure=["absolute", "relative", "relative", "relative", "total"],
    y=[a["start"], a["xau"], a["fx"], a["premium"], 0],
    text=[ui.rp(a["start"]), ui.rp(a["xau"]).replace("Rp", "+Rp") if a["xau"] > 0 else ui.rp(a["xau"]),
          ui.rp(a["fx"]).replace("Rp", "+Rp") if a["fx"] > 0 else ui.rp(a["fx"]),
          ui.rp(a["premium"]).replace("Rp", "+Rp") if a["premium"] > 0 else ui.rp(a["premium"]),
          ui.rp(a["end"])],
    textposition="outside", hoverinfo="skip",
    increasing=dict(marker=dict(color=C_UP)), decreasing=dict(marker=dict(color=C_DOWN)),
    totals=dict(marker=dict(color=C_SELL)), connector=dict(line=dict(color=C_MUTED, width=1)),
))
lo, hi = min(levels), max(levels)
pad = max((hi - lo) * 0.6, hi * 0.01)
fig.update_yaxes(range=[lo - pad, hi + pad * 0.8], tickformat=",.0f")
ui.style(fig, height=380, legend=False)
fig.update_layout(hovermode=False)
ui.show(fig)

pp = {k: a[k] / a["start"] * 100 for k in ("xau", "fx", "premium")}
direction = "naik" if total > 0 else "turun"
st.markdown(
    f"Selama **{pick.lower()}** ({sub.index[0]:%d %b %Y} – {sub.index[-1]:%d %b %Y}), harga jual Antam "
    f"**{direction} {ui.rp(abs(total))} ({ui.pct(total / a['start'] * 100, 2, sign=True)})**: "
    f"XAU/USD menyumbang {ui.num(pp['xau'], 2)} pp, USD/IDR {ui.num(pp['fx'], 2)} pp, "
    f"perubahan premium {ui.num(pp['premium'], 2)} pp."
)
st.caption("Dekomposisi eksak dan berurutan: jual = (XAU × USD/IDR ÷ 31,1035) × (1 + premium). "
           "Suku silang XAU×kurs masuk ke efek USD/IDR.")

# ---------------------------------------------------------- event study
if not ctx.events.empty:
    st.subheader("Reaksi pasar pada hari event")
    es = analytics.event_study(df, ctx.events)
    if not es.empty:
        num_cols = [c for c in es.columns if c not in ("Tanggal", "Event", "Kategori")]
        st.dataframe(
            es.style.hide(axis="index")
            .format({"Tanggal": lambda v: f"{v:%d %b %Y}", **{c: (lambda v: ui.num(v, 2)) for c in num_cols}})
            .map(_color, subset=num_cols[1:]),
            width="stretch", hide_index=True,
        )
        st.caption("'Perkiraan XAU' dari file event; kolom lain dihitung dari data harian. Hari-H = hari kerja pertama pada/setelah tanggal event.")
