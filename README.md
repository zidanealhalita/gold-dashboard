# Monitor Emas Antam

Dashboard Streamlit untuk memantau **harga emas Antam per gram** terhadap **harga emas internasional (XAU/USD)** dan **kurs USD/IDR**: analisis premium, spread jual–buyback, driver pasar, volatilitas, estimasi risiko (VaR/CVaR), dan simulator skenario.

**Dibuat oleh Muhammad Zidane Alhalita.**

## Halaman

| Halaman | Isi |
|---|---|
| **Overview** | KPI harga terakhir, perubahan harian/mingguan/bulanan/YTD, grafik harga dengan anotasi event, dekomposisi penggerak harga (XAU vs kurs vs premium), reaksi pasar pada hari event |
| **Premium & Spread** | Premium Antam vs harga internasional (% dan Rp/gr), distribusi & heatmap bulanan, tren spread, titik impas, dan peluang untung per horizon kepemilikan |
| **Drivers** | Korelasi bergulir emas dengan USD/IDR, DXY, real yield AS 10Y, VIX; regresi sederhana dan berganda (galat baku Newey-West) |
| **Volatilitas & VaR** | Volatilitas bergulir, EWMA, GARCH(1,1); VaR/CVaR historis dan Monte Carlo (Normal, Student-t, GARCH); backtest VaR (Kupiec, Christoffersen, zona Basel) |
| **Scenario Simulator** | Slider guncangan XAU dan USD/IDR → dampak ke harga jual/buyback dan nilai portofolio, peta sensitivitas, titik impas, dan konteks seberapa ekstrem skenario |

## Struktur proyek

```
├── app.py                  # titik masuk + navigasi
├── requirements.txt
├── .streamlit/config.toml  # tema
├── data/
│   ├── gold_market_daily.csv
│   └── market_events.csv
├── src/
│   ├── config.py           # konstanta & warna
│   ├── data.py             # muat, validasi, kolom turunan
│   ├── analytics.py        # atribusi, event study, korelasi, regresi
│   ├── risk.py             # GARCH, VaR/CVaR, Monte Carlo, backtest
│   └── ui.py               # sidebar, format angka (gaya Indonesia), gaya grafik
├── views/                  # lima halaman
└── tests/                  # pytest (unit + smoke test aplikasi)
```

## Jalankan lokal

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Gunakan Python 3.11 atau 3.12.

## Deploy ke GitHub lalu Streamlit Community Cloud

1. Buat repositori baru di GitHub (mis. `antam-gold-dashboard`), lalu dari folder ini:
   ```bash
   git init
   git add .
   git commit -m "Dashboard emas Antam"
   git branch -M main
   git remote add origin https://github.com/<username>/antam-gold-dashboard.git
   git push -u origin main
   ```
2. Buka <https://share.streamlit.io>, login dengan GitHub, klik **Create app**.
3. Pilih repositori, branch `main`, dan **Main file path: `app.py`**.
4. Di **Advanced settings**, pilih Python 3.12 (atau 3.11), lalu **Deploy**.

Build pertama memakan beberapa menit karena memasang `arch` dan `statsmodels`.

## Memperbarui data

- **Permanen:** ganti isi `data/gold_market_daily.csv` (dan `market_events.csv`) dengan kolom yang sama, lalu `git push`. Streamlit Cloud akan memuat ulang otomatis.
- **Sementara:** di sidebar, buka **Sumber data** dan unggah CSV. Data diperiksa dulu (kolom wajib, nilai ≤ 0, buyback > jual).

Kolom wajib `gold_market_daily.csv`: `date, xau_usd_oz, usd_idr, dxy, us_real_yield_10y_pct, vix, antam_sell_idr_per_gram, antam_buyback_idr_per_gram`. Kolom `intl_equiv_idr_per_gram`, `premium_pct`, `spread_pct`, `event` bersifat opsional karena dihitung ulang aplikasi.
Kolom wajib `market_events.csv`: `date, event, approx_xau_move_pct, category`.

## Metodologi singkat

- **Harga setara internasional** = XAU/USD × USD/IDR ÷ 31,1035 (Rp per gram).
- **Premium** = jual ÷ setara internasional − 1. **Spread** = (jual − buyback) ÷ jual.
- **Dekomposisi harga:** jual = setara internasional × (1 + premium), sehingga perubahan harga dapat dipisah eksak menjadi efek XAU, efek kurs, dan efek premium (berurutan; suku silang masuk ke efek kurs).
- **Return** memakai log-return harian; anualisasi √252.
- **VaR/CVaR** dilaporkan sebagai kerugian positif terhadap nilai posisi. Historis untuk horizon > 1 hari memakai jendela tumpang-tindih. Monte Carlo GARCH mensimulasikan jalur volatilitas dari kondisi terakhir.
- **Backtest** out-of-sample, tanpa look-ahead; GARCH di-fit ulang tiap 21 hari.

## Catatan kualitas data & batasan

- Pada file bawaan, real yield tertahan persis di −0,50 selama ±22% hari (kemungkinan batas bawah buatan). Perubahan hariannya nol pada hari-hari itu sehingga koefisiennya cenderung bias ke nol; dashboard menampilkan peringatan otomatis.
- Event pada `market_events.csv` bersifat **sintetis**. Hubungan antar variabel pada data bawaan (mis. VIX ≈ tidak berkorelasi dengan emas) belum tentu mencerminkan pasar riil. Gantilah dengan data riil sebelum dipakai untuk keputusan.
- Peluang untung per horizon kepemilikan dipengaruhi tren naik kuat pada sampel; jangan dibaca sebagai prakiraan.
- Pajak, ongkos cetak/pengiriman, dan pembulatan harga Antam tidak dimodelkan.
- Dashboard ini alat analisis, **bukan nasihat investasi**.

## Test

```bash
pip install pytest
pytest tests -q
```
