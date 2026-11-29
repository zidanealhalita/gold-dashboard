"""Konstanta global dashboard."""

AUTHOR = "Muhammad Zidane Alhalita"
APP_TITLE = "Monitor Emas Antam"

OZ_TO_GRAM = 31.1035      # 1 troy ounce = 31,1035 gram
TRADING_DAYS = 252        # konvensi anualisasi

# Palet konsisten antar halaman (satu warna = satu seri)
C_SELL = "#9C6B00"        # Antam jual
C_BUYBACK = "#D2AE45"     # Antam buyback
C_INTL = "#2F5D8A"        # setara harga internasional (Rp/gr) / XAU
C_FX = "#B5483A"          # USD/IDR
C_DXY = "#5B6B7A"
C_YLD = "#3A7D6B"
C_VIX = "#7A5C99"
C_MUTED = "#8A939B"
C_UP = "#2E7D5B"
C_DOWN = "#B5483A"

DISCLAIMER = (
    "Dashboard ini adalah alat analisis berbasis data historis pada file yang dimuat "
    "(event pada file bersifat sintetis). Bukan nasihat investasi. Model risiko "
    "(VaR/GARCH) bergantung pada asumsi dan tidak menjamin hasil di masa depan."
)
