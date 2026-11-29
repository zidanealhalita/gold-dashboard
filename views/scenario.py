"""Halaman 5 — Scenario Simulator."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src import risk, ui
from src.config import C_DOWN, C_MUTED, C_SELL, C_UP, OZ_TO_GRAM

ctx = ui.get_ctx()
df = ctx.df
ui.page_header("Scenario Simulator", "Uji guncangan harga emas dunia dan kurs terhadap harga Antam dan nilai portofolio", ctx)

last = df.iloc[-1]
X0, F0 = float(last["xau"]), float(last["fx"])
p0, s0 = last["premium_pct"] / 100, last["spread_pct"] / 100

PRESETS = {
    "Kustom": None,
    "FOMC hawkish (XAU −3%)": (-3.0, 0.0),
    "Tarif baru / risk-off (XAU +4%)": (4.0, 0.0),
    "Rupiah melemah 5%, XAU tetap": (0.0, 5.0),
    "Eskalasi geopolitik (XAU +8%, USD/IDR +3%)": (8.0, 3.0),
    "Koreksi emas −10%, rupiah menguat 2%": (-10.0, -2.0),
    "Stres: XAU −20%, rupiah menguat 5%": (-20.0, -5.0),
}
st.session_state.setdefault("sc_xau", 0.0)
st.session_state.setdefault("sc_fx", 0.0)
st.session_state.setdefault("sc_preset", "Kustom")


def _apply_preset():
    v = PRESETS[st.session_state["sc_preset"]]
    if v is not None:
        st.session_state["sc_xau"], st.session_state["sc_fx"] = v


def _to_custom():
    st.session_state["sc_preset"] = "Kustom"


left, right = st.columns([1, 2], gap="large")

# ============================================================== INPUT
with left:
    with st.container(border=True):
        st.markdown("**Guncangan pasar**")
        st.selectbox("Skenario siap pakai", list(PRESETS), key="sc_preset", on_change=_apply_preset)
        sx = st.slider("Perubahan XAU/USD (%)", -30.0, 30.0, step=0.5, key="sc_xau", on_change=_to_custom)
        sf = st.slider("Perubahan USD/IDR (%)", -10.0, 10.0, step=0.25, key="sc_fx", on_change=_to_custom,
                       help="Positif = rupiah melemah (USD/IDR naik).")
        st.markdown("**Asumsi harga domestik**")
        prem_mode = st.radio("Premium Antam", ["Tetap seperti sekarang", "Kembali ke rata-rata rentang", "Manual"], key="sc_pm")
        if prem_mode == "Tetap seperti sekarang":
            p1 = p0
        elif prem_mode == "Kembali ke rata-rata rentang":
            p1 = df["premium_pct"].mean() / 100
        else:
            p1 = st.slider("Premium (%)", 0.0, 8.0, round(float(last["premium_pct"]), 1), 0.1, key="sc_pman") / 100
        spr_mode = st.radio("Spread jual–buyback", ["Tetap seperti sekarang", "Manual"], key="sc_sm")
        if spr_mode == "Tetap seperti sekarang":
            s1 = s0
        else:
            s1 = st.slider("Spread (%)", 2.0, 10.0, round(float(last["spread_pct"]), 1), 0.1, key="sc_spread") / 100
    with st.container(border=True):
        st.markdown("**Portofolio emas**")
        grams = st.number_input("Jumlah emas (gram)", min_value=0.1, value=100.0, step=10.0, key="sc_grams")
        cost_pg = st.number_input("Harga beli rata-rata (Rp/gram)", min_value=1, value=int(round(last["sell"], -3)), step=10_000, key="sc_cost",
                                  help="Bawaan = harga jual Antam terakhir, artinya baru membeli hari ini.")
        basis = st.radio("Valuasi portofolio memakai", ["Harga buyback (nilai jual kembali)", "Harga jual Antam"], key="sc_basis",
                         help="Buyback lebih konservatif karena itulah yang diterima saat menjual kembali.")
use_bb = basis.startswith("Harga buyback")


def price_state(sx_, sf_, p_, s_):
    X1, F1 = X0 * (1 + sx_ / 100), F0 * (1 + sf_ / 100)
    intl = X1 * F1 / OZ_TO_GRAM
    sell = intl * (1 + p_)
    return intl, sell, sell * (1 - s_)


def pf_value(sell, bb):
    return grams * (bb if use_bb else sell)


intl0 = X0 * F0 / OZ_TO_GRAM
sell0, bb0 = float(last["sell"]), float(last["buyback"])
intl1, sell1, bb1 = price_state(sx, sf, p1, s1)
v0, v1 = pf_value(sell0, bb0), pf_value(sell1, bb1)
cost = grams * cost_pg

# ============================================================ OUTPUT
with right:
    a, b = st.columns(2)
    a.metric("Harga jual Antam / gram", ui.rp(sell1), f"{ui.pct((sell1 / sell0 - 1) * 100, 2, sign=True)} · {ui.rp(sell1 - sell0)}", border=True)
    b.metric("Harga buyback / gram", ui.rp(bb1), f"{ui.pct((bb1 / bb0 - 1) * 100, 2, sign=True)} · {ui.rp(bb1 - bb0)}", border=True)
    c, d = st.columns(2)
    c.metric("Nilai portofolio (skenario)", ui.rp(v1), f"{ui.pct((v1 / v0 - 1) * 100, 2, sign=True)} · {ui.rp(v1 - v0)} vs hari ini", border=True)
    d.metric("Laba/rugi terhadap modal", ui.rp(v1 - cost), ui.pct((v1 / cost - 1) * 100, 2, sign=True), border=True)

    # ---- jembatan nilai: hari ini -> skenario (berurutan, eksak)
    sell_a = X0 * (1 + sx / 100) * F0 / OZ_TO_GRAM * (1 + p0)       # setelah efek XAU
    sell_b = intl1 * (1 + p0)                                      # setelah efek kurs
    sell_c = intl1 * (1 + p1)                                      # setelah efek premium
    mk = (lambda s_: s_ * (1 - s0)) if use_bb else (lambda s_: s_)
    steps = [
        ("Efek XAU/USD", grams * (mk(sell_a) - mk(sell0))),
        ("Efek USD/IDR", grams * (mk(sell_b) - mk(sell_a))),
        ("Efek premium", grams * (mk(sell_c) - mk(sell_b))),
        ("Efek spread", (grams * sell_c * (s0 - s1)) if use_bb else 0.0),
    ]
    assert abs(v0 + sum(v for _, v in steps) - v1) < 1e-3 * max(1, abs(v1)), "dekomposisi tidak menutup"
    wf = go.Figure(go.Waterfall(
        x=["Nilai hari ini", *[n for n, _ in steps], "Nilai skenario"],
        measure=["absolute", "relative", "relative", "relative", "relative", "total"],
        y=[v0, *[v for _, v in steps], 0],
        text=[ui.rp_short(v0), *[("+" if v > 0 else "") + ui.rp_short(v) for _, v in steps], ui.rp_short(v1)],
        textposition="outside", hoverinfo="skip",
        increasing=dict(marker=dict(color=C_UP)), decreasing=dict(marker=dict(color=C_DOWN)),
        totals=dict(marker=dict(color=C_SELL)), connector=dict(line=dict(color=C_MUTED, width=1)),
    ))
    lv = np.cumsum([v0, *[v for _, v in steps]])
    lo, hi = float(min(lv.min(), v1)), float(max(lv.max(), v1))
    pad = max((hi - lo) * 0.5, hi * 0.02)
    wf.update_yaxes(range=[lo - pad, hi + pad], tickformat=",.0f")
    ui.style(wf, height=370, legend=False)
    wf.update_layout(hovermode=False, title=dict(text="Dari nilai hari ini ke nilai skenario", font=dict(size=14)))
    ui.show(wf)

# ================================================ PETA SENSITIVITAS
st.subheader("Peta sensitivitas nilai portofolio")
xg = np.array([-20, -15, -10, -5, 0, 5, 10, 15, 20], dtype=float)
fg = np.array([-10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10], dtype=float)
grid = np.array([[pf_value(*price_state(x, f, p1, s1)[1:]) / v0 - 1 for x in xg] for f in fg]) * 100
hm = go.Figure(go.Heatmap(
    z=grid, x=xg, y=fg, zmid=0, colorscale=[[0, "#B5483A"], [0.5, "#FFFFFF"], [1, "#2E7D5B"]],
    text=np.vectorize(lambda v: ui.num(v, 1))(grid), texttemplate="%{text}",
    hovertemplate="XAU %{x:+.1f}% · USD/IDR %{y:+.2f}%<br>Perubahan nilai: %{z:.2f}%<extra></extra>",
    colorbar=dict(title="%"),
))
hm.add_trace(go.Scatter(x=[sx], y=[sf], mode="markers", marker=dict(symbol="x", size=14, color="#1B2430", line=dict(width=2)),
                        name="Skenario terpilih", hovertemplate="Skenario terpilih<extra></extra>"))
ui.style(hm, height=430, legend=False)
hm.update_layout(hovermode="closest")
hm.update_xaxes(title="Perubahan XAU/USD (%)", tickvals=xg, ticksuffix="%")
hm.update_yaxes(title="Perubahan USD/IDR (%)", tickvals=fg, ticksuffix="%")
ui.show(hm)
st.caption("Sel = perubahan nilai portofolio (%) terhadap hari ini, dengan asumsi premium dan spread seperti di panel kiri. "
           "Tanda × = skenario terpilih. Rupiah melemah (nilai positif) menaikkan harga emas dalam rupiah.")

# ============================================== SENSITIVITAS & IMPAS
st.subheader("Sensitivitas dan titik impas")
dv_x = pf_value(*price_state(1, 0, p0, s0)[1:]) - v0
dv_f = pf_value(*price_state(0, 1, p0, s0)[1:]) - v0
base_nochange = pf_value(*price_state(0, 0, p1, s1)[1:])
need = cost / base_nochange                       # kelipatan (1+sx)(1+sf) yang dibutuhkan
sx_be = (need / (1 + sf / 100) - 1) * 100
e1, e2, e3 = st.columns(3)
e1.metric("+1% XAU/USD", ui.rp(dv_x), "perubahan nilai portofolio", delta_color="off", delta_arrow="off", border=True)
e2.metric("+1% USD/IDR", ui.rp(dv_f), "perubahan nilai portofolio", delta_color="off", delta_arrow="off", border=True)
e3.metric("XAU untuk impas vs modal", ui.pct(sx_be, 2, sign=True),
          f"pada kurs skenario ({ui.pct(sf, 2, sign=True)})", delta_color="off", delta_arrow="off", border=True,
          help="Perubahan XAU/USD yang dibutuhkan agar nilai portofolio = modal, dengan asumsi premium/spread panel kiri.")

# ================================================== KONTEKS HISTORIS
st.subheader("Seberapa ekstrem skenario ini?")
ch_x = df["xau"].pct_change(21).dropna() * 100
ch_f = df["fx"].pct_change(21).dropna() * 100


def freq_beyond(series, shock):
    if shock == 0:
        return 100.0
    return float((series >= shock).mean() * 100 if shock > 0 else (series <= shock).mean() * 100)


def describe(name, series, shock):
    if shock == 0:
        return f"{name}: tidak ada guncangan."
    f = freq_beyond(series, shock)
    if f == 0:
        return (f"{name} {ui.pct(shock, 1, sign=True)}: **belum pernah terjadi** dalam jendela 21 hari pada data ini "
                f"(rentang historis {ui.pct(series.min(), 1)} s.d. {ui.pct(series.max(), 1)}).")
    return f"{name} {ui.pct(shock, 1, sign=True)}: sama atau lebih ekstrem terjadi pada {ui.num(f, 1)}% jendela 21 hari historis."


lines = [describe("XAU/USD", ch_x, sx), describe("USD/IDR", ch_f, sf)]
r_ref = df["r_buyback" if use_bb else "r_sell"].dropna()
var10, _ = risk.var_cvar_from_losses(risk.to_loss(risk.historical_horizon_returns(r_ref, 10)), 0.99)
chg_pct = (v1 / v0 - 1) * 100
if chg_pct < -0.005:
    lines.append(f"Kerugian skenario {ui.pct(abs(chg_pct), 2)} setara **{ui.num(abs(chg_pct) / (var10 * 100), 1)}×** VaR historis 99% 10 hari "
                 f"({ui.pct(var10 * 100, 2)}) — "
                 + ("masih dalam kisaran risiko normal." if abs(chg_pct) <= var10 * 100 else "di atas batas VaR, yaitu kejadian ekor."))
corr = df["r_xau"].corr(df["r_fx"])
lines.append(f"Korelasi harian XAU/USD dan USD/IDR pada data = {ui.num(corr, 2)}; "
             + ("keduanya praktis bergerak independen sehingga guncangan gabungan searah tidak otomatis lebih mungkin."
                if abs(corr) < 0.15 else "ada ketergantungan yang perlu dipertimbangkan saat memilih guncangan gabungan."))
for ln in lines:
    st.markdown("- " + ln)

st.caption("Simulasi ini adalah analisis sensitivitas mekanis berdasarkan identitas harga: jual = (XAU × USD/IDR ÷ 31,1035) × (1 + premium); "
           "buyback = jual × (1 − spread). Bukan prakiraan. Pajak, ongkos cetak, dan pembulatan harga Antam tidak dimodelkan.")
