
import streamlit as st
import pandas as pd
import requests

st.set_page_config(
    page_title="Namal AI Trading Bot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 NAMAL AI TRADING BOT")
st.caption("Crypto Market Analysis | Demo Version 1.0")

st.warning("DEMO ONLY — No real trades or real money orders.")

@st.cache_data(ttl=30)
def get_market_data(symbol, interval):
    url =url = "https://data-api.binance.vision/api/v3/klines"

    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": 200
    }

    response = requests.get(
        url, params=params, timeout=15
    )
    response.raise_for_status()

    data = response.json()

    columns = [
        "time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "buy_volume", "buy_quote", "ignore"
    ]

    df = pd.DataFrame(data, columns=columns)

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col])

    df["time"] = pd.to_datetime(
        df["time"], unit="ms"
    )

    # Ignore the currently forming candle
    df = df.iloc[:-1].copy()

    return df


def analyze_market(df):
    df = df.copy()

    df["EMA20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    change = df["close"].diff()

    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))

    df["RSI"] = 100 - (100 / (1 + rs))

    high_low = df["high"] - df["low"]
    high_close = (
        df["high"] - df["close"].shift()
    ).abs()
    low_close = (
        df["low"] - df["close"].shift()
    ).abs()

    true_range = pd.concat(
        [high_low, high_close, low_close],
        axis=1
    ).max(axis=1)

    df["ATR"] = true_range.rolling(14).mean()

    return df


st.sidebar.header("Bot Settings")

symbol = st.sidebar.selectbox(
    "Select Market",
    ["BTCUSDT", "ETHUSDT"]
)

interval = st.sidebar.selectbox(
    "Timeframe",
    ["5m", "15m", "1h"]
)

if st.button("ANALYZE MARKET", type="primary"):

    try:
        with st.spinner("Analyzing market..."):

            df = get_market_data(symbol, interval)
            df = analyze_market(df)

            latest = df.iloc[-1]

            price = float(latest["close"])
            ema20 = float(latest["EMA20"])
            ema50 = float(latest["EMA50"])
            rsi = float(latest["RSI"])
            atr = float(latest["ATR"])

            if pd.isna(rsi) or pd.isna(atr):
                st.error("Not enough market data.")
                st.stop()

            signal = "WAIT"

            if (
                price > ema20 > ema50
                and 50 < rsi < 70
            ):
                signal = "BUY"

            elif (
                price < ema20 < ema50
                and 30 < rsi < 50
            ):
                signal = "SELL"

            st.subheader(f"{symbol} Market Analysis")

            col1, col2, col3 = st.columns(3)

            col1.metric("Market Price", f"{price:,.2f}")
            col2.metric("RSI (14)", f"{rsi:.2f}")
            col3.metric("ATR (14)", f"{atr:.2f}")

            st.subheader("Trading Signal")

            if signal == "BUY":
                st.success("BUY SIGNAL — Demo only")

                entry = price
                sl = entry - atr
                tp = entry + (1.5 * atr)

            elif signal == "SELL":
                st.error("SELL SIGNAL — Demo only")

                entry = price
                sl = entry + atr
                tp = entry - (1.5 * atr)

            else:
                st.info("WAIT — No clear setup")

                entry = price
                sl = None
                tp = None

            st.write("### Technical Levels")

            st.write(f"EMA 20: {ema20:,.2f}")
            st.write(f"EMA 50: {ema50:,.2f}")

            if signal != "WAIT":
                st.write(f"Entry: {entry:,.2f}")
                st.write(f"Stop Loss: {sl:,.2f}")
                st.write(f"Take Profit: {tp:,.2f}")
                st.write("Risk/Reward: 1 : 1.5")

            st.subheader("Recent Price Chart")

            chart_data = df.tail(100).set_index("time")

            st.line_chart(
                chart_data[["close", "EMA20", "EMA50"]]
            )

            st.caption(
                "Signals are educational rules, not guaranteed "
                "predictions or financial advice."
            )

    except Exception as e:
        st.error(f"Market data error: {e}")
        st.info("Please try again later.")

else:
    st.info("Select a market and timeframe, then press ANALYZE MARKET.")

st.divider()
st.caption("NAMAL AI TRADING BOT | Demo Version 1.0")
