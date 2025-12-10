import os
import time
from datetime import datetime, timedelta

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from ta.momentum import RSIIndicator
from ta.trend import MACD

from config import SETTINGS, SMTP, TWILIO

# ---------- Utilities ----------

def fetch_price_history(ticker, days=SETTINGS["history_days"]):
    end = datetime.now()
    start = end - timedelta(days=days)
    try:
        data = yf.download(ticker, start=start, end=end, progress=False)
        if data is None or data.empty:
            return None
        data = data.rename(columns=str.lower)
        return data
    except Exception:
        return None

def fetch_info(ticker):
    try:
        tk = yf.Ticker(ticker)
        return tk.info
    except Exception:
        return {}

def compute_tech_indicators(df):
    close = df["close"]
    rsi = RSIIndicator(close, window=14).rsi()
    macd = MACD(close, window_slow=26, window_fast=12, window_sign=9)
    macd_line = macd.macd()
    macd_signal = macd.macd_signal()
    momentum_3m = (close / close.shift(63) - 1) * 100  # ~63 trading days ~ 3 months
    volatility = close.pct_change().rolling(21).std() * np.sqrt(252) * 100
    return pd.DataFrame({
        "rsi": rsi,
        "macd_line": macd_line,
        "macd_signal": macd_signal,
        "momentum_3m": momentum_3m,
        "volatility": volatility
    })

def fear_greed_proxy(index_df):
    # Simple proxy: recent momentum minus volatility scaled
    if index_df is None or index_df.empty:
        return 50.0
    close = index_df["close"]
    mom_1m = (close / close.shift(21) - 1) * 100
    vol = close.pct_change().rolling(21).std() * np.sqrt(252) * 100
    proxy = 50 + 0.7 * np.nanmean(mom_1m.tail(21)) - 0.3 * np.nanmean(vol.tail(21))
    return float(np.clip(proxy, 0, 100))

def safe_get(info_dict, key, default=np.nan):
    val = info_dict.get(key, default)
    if val in [None, "None"]:
        return default
    return val

# ---------- Scoring ----------

def simple_score(features, weights):
    # features keys: momentum_3m, rsi_signal, macd_signal, volatility_inverse, growth_proxy
    scaler = MinMaxScaler()
    vals = np.array([features.get(k, 0) for k in weights.keys()]).reshape(1, -1)
    # scale based on rough ranges to keep stability
    # fallback: min-max using static bounds
    bounds = {
        "momentum_3m": (-30, 60),
        "rsi_signal": (-30, 30),
        "macd_signal": (-5, 5),
        "volatility_inverse": (0, 100),
        "growth_proxy": (-20, 40)
    }
    scaled = []
    for i, key in enumerate(weights.keys()):
        low, high = bounds[key]
        v = vals[0, i]
        scaled_v = (v - low) / (high - low)
        scaled.append(np.clip(scaled_v, 0, 1))
    scaled = np.array(scaled)
    return float(100 * np.dot(scaled, np.array(list(weights.values()))))

def complex_score(parts, weights):
    # parts keys: value_quality, growth, momentum, risk, sentiment_macro
    scaled = []
    bounds = {
        "value_quality": (0, 100),
        "growth": (0, 100),
        "momentum": (0, 100),
        "risk": (0, 100),
        "sentiment_macro": (0, 100)
    }
    for k in weights.keys():
        v = parts.get(k, 50)
        low, high = bounds[k]
        sv = (v - low) / (high - low)
        scaled.append(np.clip(sv, 0, 1))
    return float(100 * np.dot(np.array(scaled), np.array(list(weights.values()))))

def build_features(df, info, market_proxy_df):
    tech = compute_tech_indicators(df)
    latest = tech.dropna().iloc[-1] if not tech.dropna().empty else None
    if latest is None:
        return None

    rsi_signal = (50 - abs(latest["rsi"] - 50))  # closer to 50 = stable; overbought/oversold dampened
    macd_sig = latest["macd_line"] - latest["macd_signal"]
    momentum_3m = latest["momentum_3m"]
    vol = latest["volatility"]
    volatility_inverse = float(np.clip(100 - vol, 0, 100))

    # Growth proxy using analyst/revenue/earnings data if available, else price trend
    revenue_growth = safe_get(info, "revenueGrowth", np.nan)
    earnings_growth = safe_get(info, "earningsGrowth", np.nan)
    growth_proxy = np.nanmean([revenue_growth, earnings_growth]) * 100 if not np.isnan(revenue_growth) or not np.isnan(earnings_growth) else momentum_3m / 2

    # Value/quality proxies
    pe = safe_get(info, "trailingPE", np.nan)
    pb = safe_get(info, "priceToBook", np.nan)
    gross_margins = safe_get(info, "grossMargins", np.nan)
    # Map to 0-100 (lower PE/PB better up to bounds; higher margins better)
    def map_value_quality(pe, pb, gm):
        pe_score = 100 * (1 - np.clip((pe - 5) / 25, 0, 1)) if not np.isnan(pe) else 50
        pb_score = 100 * (1 - np.clip((pb - 1) / 4, 0, 1)) if not np.isnan(pb) else 50
        gm_score = 100 * np.clip(gm, 0, 1) if not np.isnan(gm) else 50
        return np.nanmean([pe_score, pb_score, gm_score])

    value_quality = map_value_quality(pe, pb, gross_margins)

    # Risk: volatility and beta
    beta = safe_get(info, "beta", np.nan)
    vol_score = float(np.clip(100 - vol, 0, 100))
    beta_score = 100 * (1 - np.clip((beta - 0.8) / 0.8, 0, 1)) if not np.isnan(beta) else 50
    risk = np.nanmean([vol_score, beta_score])

    # Sentiment/macro using fear-greed proxy on S&P500 (^GSPC)
    sentiment_macro = fear_greed_proxy(market_proxy_df)

    simple_feats = {
        "momentum_3m": momentum_3m,
        "rsi_signal": rsi_signal,
        "macd_signal": macd_sig,
        "volatility_inverse": volatility_inverse,
        "growth_proxy": growth_proxy
    }
    momentum = np.nanmean([np.clip((momentum_3m + 30) / 90, 0, 1), np.clip(rsi_signal / 100, 0, 1), np.clip((macd_sig + 5) / 10, 0, 1)]) * 100
    parts = {
        "value_quality": value_quality,
        "growth": float(np.clip((growth_proxy + 20) / 60, 0, 1)) * 100,
        "momentum": momentum,
        "risk": risk,
        "sentiment_macro": sentiment_macro
    }
    return simple_feats, parts, tech

# ---------- Alerts ----------

def send_email_alert(subject, body):
    import smtplib
    from email.mime.text import MIMEText
    if not (SMTP["host"] and SMTP["user"] and SMTP["pass"] and SMTP["to"] and SMTP["from"]):
        return False, "SMTP not configured"
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = SMTP["from"]
    msg["To"] = SMTP["to"]
    try:
        with smtplib.SMTP(SMTP["host"], SMTP["port"]) as server:
            server.starttls()
            server.login(SMTP["user"], SMTP["pass"])
            server.send_message(msg)
        return True, "Email sent"
    except Exception as e:
        return False, str(e)

def send_whatsapp_alert(message):
    if not (TWILIO["sid"] and TWILIO["token"] and TWILIO["from_whatsapp"] and TWILIO["to_whatsapp"]):
        return False, "Twilio not configured"
    try:
        from twilio.rest import Client
        client = Client(TWILIO["sid"], TWILIO["token"])
        client.messages.create(
            body=message,
            from_=TWILIO["from_whatsapp"],
            to=TWILIO["to_whatsapp"]
        )
        return True, "WhatsApp sent"
    except Exception as e:
        return False, str(e)

def maybe_alert(ticker, score, price_move_pct, mode):
    messages = []
    thresholds = SETTINGS["alert_thresholds"]
    if score >= thresholds["score_high"]:
        messages.append(f"{ticker}: Score {score:.1f} (HIGH) — potential opportunity [{mode}]")
    if score <= thresholds["score_low"]:
        messages.append(f"{ticker}: Score {score:.1f} (LOW) — potential risk [{mode}]")
    if abs(price_move_pct) >= thresholds["price_move_pct"]:
        direction = "↑" if price_move_pct > 0 else "↓"
        messages.append(f"{ticker}: Price move {direction}{price_move_pct:.1f}% today")

    for msg in messages:
        if st.session_state.get("email_alerts", False):
            send_email_alert(f"Stock Alert: {ticker}", msg)
        if st.session_state.get("whatsapp_alerts", False):
            send_whatsapp_alert(msg)

# ---------- Correlation ----------

def correlation_matrix(prices_dict):
    aligned = []
    for t, df in prices_dict.items():
        if df is None or df.empty:
            continue
        aligned.append(df["close"].pct_change().rename(t))
    if not aligned:
        return None
    returns = pd.concat(aligned, axis=1).dropna()
    return returns.corr()

# ---------- Streamlit UI ----------

st.set_page_config(page_title="Stock Scout", layout="wide")
st.title("Stock Scout — Scoring, Compare, Alerts")

# Sidebar controls
st.sidebar.header("Settings")
mode = st.sidebar.selectbox("Scoring mode", ["Simple", "Complex"])
tickers_input = st.sidebar.text_input("Tickers (comma-separated)", ",".join(SETTINGS["default_tickers"]))
tickers = [t.strip() for t in tickers_input.split(",") if t.strip()]
period_days = st.sidebar.slider("History days", 180, SETTINGS["history_days"], 365)
st.session_state["email_alerts"] = st.sidebar.checkbox("Enable Email Alerts")
st.session_state["whatsapp_alerts"] = st.sidebar.checkbox("Enable WhatsApp Alerts")
run_scan = st.sidebar.button("Run Scan")

# Market proxy for sentiment
market_proxy = fetch_price_history("^GSPC", days=period_days)

# Main tabs
tab1, tab2, tab3, tab4 = st.tabs(["Overview & Scan", "Compare", "Correlations", "Details"])

results = []

with tab1:
    st.subheader("Overview & Scan")
    st.write("Best-practice evaluation across fundamentals, momentum, risk, and sentiment. Adjust scoring mode in the sidebar.")

    if run_scan:
        cols = st.columns(4)
        prices = {}
        for i, t in enumerate(tickers):
            with st.spinner(f"Fetching {t}..."):
                df = fetch_price_history(t, days=period_days)
                info = fetch_info(t)
                prices[t] = df
                if df is None or df.empty:
                    st.warning(f"{t}: No data")
                    continue
                feats_parts_tech = build_features(df, info, market_proxy)
                if feats_parts_tech is None:
                    st.warning(f"{t}: Not enough data for indicators")
                    continue
                simple_feats, parts, tech = feats_parts_tech
                if mode == "Simple":
                    score = simple_score(simple_feats, SETTINGS["simple_score_weights"])
                else:
                    score = complex_score(parts, SETTINGS["complex_score_weights"])

                # Daily price move for alert
                close = df["close"]
                if len(close) >= 2:
                    price_move_pct = (close.iloc[-1] / close.iloc[-2] - 1) * 100
                else:
                    price_move_pct = 0.0

                results.append({
                    "ticker": t,
                    "score": score,
                    "last_price": close.iloc[-1],
                    "price_move_pct": price_move_pct,
                    "momentum_3m": simple_feats["momentum_3m"],
                    "rsi": compute_tech_indicators(df)["rsi"].iloc[-1],
                    "volatility": compute_tech_indicators(df)["volatility"].iloc[-1],
                    "pe": info.get("trailingPE", np.nan),
                    "pb": info.get("priceToBook", np.nan),
                    "beta": info.get("beta", np.nan)
                })

                maybe_alert(t, score, price_move_pct, mode)

        if results:
            df_res = pd.DataFrame(results).sort_values("score", ascending=False)
            st.success("Scan complete.")
            st.dataframe(df_res, use_container_width=True)
        else:
            st.info("No results. Try different tickers or more history.")

with tab2:
    st.subheader("Compare selected tickers")
    compare_selection = st.multiselect("Select tickers to compare", tickers, default=tickers[:4])
    if compare_selection:
        # Plot prices
        fig = go.Figure()
        for t in compare_selection:
            df = fetch_price_history(t, days=period_days)
            if df is None or df.empty:
                continue
            fig.add_trace(go.Scatter(x=df.index, y=df["close"], name=t))
        fig.update_layout(height=400, legend_title_text="Ticker")
        st.plotly_chart(fig, use_container_width=True)

        # Compare scores
        comp_rows = []
        for t in compare_selection:
            df = fetch_price_history(t, days=period_days)
            info = fetch_info(t)
            if df is None or df.empty:
                continue
            feats_parts_tech = build_features(df, info, market_proxy)
            if feats_parts_tech is None:
                continue
            simple_feats, parts, tech = feats_parts_tech
            score_s = simple_score(simple_feats, SETTINGS["simple_score_weights"])
            score_c = complex_score(parts, SETTINGS["complex_score_weights"])
            comp_rows.append({
                "ticker": t,
                "score_simple": round(score_s, 1),
                "score_complex": round(score_c, 1),
                "momentum_3m": round(simple_feats["momentum_3m"], 1),
                "risk": round(parts["risk"], 1),
                "value_quality": round(parts["value_quality"], 1)
            })
        if comp_rows:
            st.dataframe(pd.DataFrame(comp_rows).sort_values("score_complex", ascending=False), use_container_width=True)

with tab3:
    st.subheader("Correlation analysis")
    corr_selection = st.multiselect("Tickers for correlation matrix", tickers, default=tickers[:6])
    prices_dict = {t: fetch_price_history(t, days=period_days) for t in corr_selection}
    corr = correlation_matrix(prices_dict)
    if corr is not None and not corr.empty:
        st.dataframe(corr.round(2), use_container_width=True)
        st.caption("Use low correlation pairs for diversification; beware high correlations during stress.")
    else:
        st.info("Not enough data for correlation.")

with tab4:
    st.subheader("Details & indicators")
    detail_ticker = st.selectbox("Select ticker", tickers)
    df = fetch_price_history(detail_ticker, days=period_days)
    if df is not None and not df.empty:
        tech = compute_tech_indicators(df).dropna()
        if not tech.empty:
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="Price"
            ))
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=tech.index, y=tech["rsi"], name="RSI"))
            fig2.add_trace(go.Scatter(x=tech.index, y=tech["macd_line"], name="MACD"))
            fig2.add_trace(go.Scatter(x=tech.index, y=tech["macd_signal"], name="MACD Signal"))
            fig2.add_trace(go.Scatter(x=tech.index, y=tech["momentum_3m"], name="Momentum 3m"))
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, use_container_width=True)

        info = fetch_info(detail_ticker)
        fundamentals = {
            "trailingPE": info.get("trailingPE", None),
            "priceToBook": info.get("priceToBook", None),
            "dividendYield": info.get("dividendYield", None),
            "beta": info.get("beta", None),
            "revenueGrowth": info.get("revenueGrowth", None),
            "earningsGrowth": info.get("earningsGrowth", None),
            "sector": info.get("sector", None),
            "country": info.get("country", None)
        }
        st.write("Fundamentals", fundamentals)
    else:
        st.info("No data for selected ticker.")