import os
from dotenv import load_dotenv

load_dotenv()

SETTINGS = {
    "default_tickers": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA", "META", "SAP.DE", "SIE.DE", "ASML.AS", "^GSPC", "^GDAXI"],
    "history_days": 365 * 2,
    "min_history_days": 120,
    "simple_score_weights": {
        "momentum_3m": 0.30,
        "rsi_signal": 0.20,
        "macd_signal": 0.20,
        "volatility_inverse": 0.15,
        "growth_proxy": 0.15
    },
    "complex_score_weights": {
        "value_quality": 0.30,     # KGV, KBV (proxy via yfinance), gross margins proxy
        "growth": 0.25,            # revenue/earnings growth proxies
        "momentum": 0.20,          # RSI/MACD/price momentum
        "risk": 0.15,              # volatility, beta
        "sentiment_macro": 0.10    # fear & greed proxy, market breadth
    },
    "alert_thresholds": {
        "score_high": 75,
        "score_low": 35,
        "price_move_pct": 5.0
    }
}

SMTP = {
    "host": os.getenv("SMTP_HOST"),
    "port": int(os.getenv("SMTP_PORT", "587")),
    "user": os.getenv("SMTP_USER"),
    "pass": os.getenv("SMTP_PASS"),
    "from": os.getenv("ALERT_EMAIL_FROM"),
    "to": os.getenv("ALERT_EMAIL_TO")
}

TWILIO = {
    "sid": os.getenv("TWILIO_ACCOUNT_SID"),
    "token": os.getenv("TWILIO_AUTH_TOKEN"),
    "from_whatsapp": os.getenv("TWILIO_WHATSAPP_FROM"),
    "to_whatsapp": os.getenv("WHATSAPP_TO")
}