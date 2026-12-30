import streamlit as st
import pandas as pd
import requests
import numpy as np
import plotly.graph_objects as go

# NAMAL AI TRADING BOT
# Rule-based educational market analysis.
# This application does NOT place real orders.

st.set_page_config(
    page_title="NAMAL AI TRADING BOT",
    page_icon="📊",
    layout="wide"
)

BINANCE_URL = "https://data-api.binance.vision/api/v3/klines"


# =========================================================
# 1. MARKET DATA
# =========================================================

@st.cache_data(ttl=30, show_spinner=False)
def get_market_data(symbol: str, interval: str, limit: int = 500) -> pd.DataFrame:

    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": limit
    }

    response = requests.get(
        BINANCE_URL,
        params=params,
        timeout=15
    )

    response.raise_for_status()
    raw = response.json()

    if not isinstance(raw, list) or len(raw) < 60:
        raise ValueError(
            "Not enough candle data returned by Binance."
        )

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ]

    df = pd.DataFrame(raw, columns=columns)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["time"] = pd.to_datetime(
        df["open_time"],
        unit="ms",
        utc=True
    )

    df = df.dropna(
        subset=["open", "high", "low", "close", "volume"]
    ).reset_index(drop=True)

    # Remove the currently forming candle.
    # Analysis uses closed candles only.
    if len(df) > 1:
        df = df.iloc[:-1].copy().reset_index(drop=True)

    if len(df) < 60:
        raise ValueError(
            "Not enough valid closed candles."
        )

    return df


# =========================================================
# 2. TECHNICAL INDICATORS
# =========================================================

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:

    out = df.copy()

    # Exponential Moving Averages
    out["ema20"] = out["close"].ewm(
        span=20,
        adjust=False
    ).mean()

    out["ema50"] = out["close"].ewm(
        span=50,
        adjust=False
    ).mean()

    # RSI - Wilder's method
    delta = out["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = pd.Series(
        np.nan,
        index=out.index,
        dtype=float
    )

    avg_loss = pd.Series(
        np.nan,
        index=out.index,
        dtype=float
    )

    if len(out) > 14:

        avg_gain.iloc[14] = gain.iloc[1:15].mean()
        avg_loss.iloc[14] = loss.iloc[1:15].mean()

        for i in range(15, len(out)):

            avg_gain.iloc[i] = (
                avg_gain.iloc[i - 1] * 13 + gain.iloc[i]
            ) / 14

            avg_loss.iloc[i] = (
                avg_loss.iloc[i - 1] * 13 + loss.iloc[i]
            ) / 14

    rs = avg_gain / avg_loss.replace(0, np.nan)

    out["rsi"] = 100 - (100 / (1 + rs))

    out.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "rsi"
    ] = 100

    out.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "rsi"
    ] = 50

    # ATR - Wilder's method
    prev_close = out["close"].shift(1)

    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs()
        ],
        axis=1
    ).max(axis=1)

    out["atr"] = np.nan

    if len(out) > 14:

        out.loc[14, "atr"] = tr.iloc[1:15].mean()

        for i in range(15, len(out)):

            out.loc[i, "atr"] = (
                out.loc[i - 1, "atr"] * 13 + tr.iloc[i]
            ) / 14

    return out


# =========================================================
# 3. MARKET STRUCTURE - BOS / CHoCH / SWINGS / SWEEP
# =========================================================

def add_structure(
    df: pd.DataFrame,
    pivot_len: int = 3
) -> pd.DataFrame:

    """
    Pivot points are confirmed only after pivot_len
    candles have formed to their right.

    BOS and CHoCH are based on candle closing prices.
    """

    out = df.copy()

    n = len(out)

    out["swing_high"] = np.nan
    out["swing_low"] = np.nan

    out["bos"] = ""
    out["choch"] = ""
    out["liquidity_sweep"] = ""

    high_vals = out["high"].to_numpy()
    low_vals = out["low"].to_numpy()
    close_vals = out["close"].to_numpy()

    last_high = np.nan
    last_low = np.nan

    trend = "unknown"

    for i in range(n):

        # -------------------------------------------------
        # A. Sweep detection using previously known swings
        # -------------------------------------------------

        if not np.isnan(last_high):

            if (
                high_vals[i] > last_high
                and close_vals[i] < last_high
            ):

                out.at[i, "liquidity_sweep"] = "High sweep"

        if not np.isnan(last_low):

            if (
                low_vals[i] < last_low
                and close_vals[i] > last_low
            ):

                out.at[i, "liquidity_sweep"] = "Low sweep"

        # -------------------------------------------------
        # B. Confirm a new pivot
        # -------------------------------------------------

        candidate = i - pivot_len

        if candidate >= pivot_len:

            left_h = high_vals[
                candidate - pivot_len:candidate
            ]

            right_h = high_vals[
                candidate + 1:candidate + pivot_len + 1
            ]

            left_l = low_vals[
                candidate - pivot_len:candidate
            ]

            right_l = low_vals[
                candidate + 1:candidate + pivot_len + 1
            ]

            if (
                len(right_h) == pivot_len
                and high_vals[candidate] > np.max(left_h)
                and high_vals[candidate] >= np.max(right_h)
            ):

                out.at[
                    candidate,
                    "swing_high"
                ] = high_vals[candidate]

                last_high = high_vals[candidate]

            if (
                len(right_l) == pivot_len
                and low_vals[candidate] < np.min(left_l)
                and low_vals[candidate] <= np.min(right_l)
            ):

                out.at[
                    candidate,
                    "swing_low"
                ] = low_vals[candidate]

                last_low = low_vals[candidate]

        # -------------------------------------------------
        # C. BOS / CHoCH detection
        # -------------------------------------------------

        if (
            not np.isnan(last_high)
            and close_vals[i] > last_high
        ):

            if trend == "down":

                out.at[i, "choch"] = "Bullish CHoCH"

            else:

                out.at[i, "bos"] = "Bullish BOS"

            trend = "up"
            last_high = np.nan

        elif (
            not np.isnan(last_low)
            and close_vals[i] < last_low
        ):

            if trend == "up":

                out.at[i, "choch"] = "Bearish CHoCH"

            else:

                out.at[i, "bos"] = "Bearish BOS"

            trend = "down"
            last_low = np.nan

    return out


# =========================================================
# 4. FAIR VALUE GAP
# =========================================================

def add_fvg(df: pd.DataFrame) -> pd.DataFrame:

    out = df.copy()

    out["fvg"] = ""
    out["fvg_low"] = np.nan
    out["fvg_high"] = np.nan

    for i in range(2, len(out)):

        # Bullish FVG
        if out.at[i, "low"] > out.at[i - 2, "high"]:

            out.at[i, "fvg"] = "Bullish FVG"

            out.at[i, "fvg_low"] = out.at[
                i - 2, "high"
            ]

            out.at[i, "fvg_high"] = out.at[
                i, "low"
            ]

        # Bearish FVG
        elif out.at[i, "high"] < out.at[i - 2, "low"]:

            out.at[i, "fvg"] = "Bearish FVG"

            out.at[i, "fvg_low"] = out.at[
                i, "high"
            ]

            out.at[i, "fvg_high"] = out.at[
                i - 2, "low"
            ]

    return out


# =========================================================
# 5. POSSIBLE ORDER BLOCK HINT
# =========================================================

def add_order_block_hint(df: pd.DataFrame) -> pd.DataFrame:

    """
    This is a simple heuristic.
    It does not directly identify institutional orders.
    """

    out = df.copy()

    out["order_block_hint"] = ""

    for i in range(1, len(out)):

        event = (
            str(out.at[i, "bos"])
            + " "
            + str(out.at[i, "choch"])
        )

        if "Bullish" in event:

            for j in range(
                i - 1,
                max(-1, i - 6),
                -1
            ):

                if out.at[j, "close"] < out.at[j, "open"]:

                    out.at[
                        j,
                        "order_block_hint"
                    ] = "Possible bullish OB"

                    break

        elif "Bearish" in event:

            for j in range(
                i - 1,
                max(-1, i - 6),
                -1
            ):

                if out.at[j, "close"] > out.at[j, "open"]:

                    out.at[
                        j,
                        "order_block_hint"
                    ] = "Possible bearish OB"

                    break

    return out


# =========================================================
# 6. LATEST MARKET ANALYSIS
# =========================================================

def analyze_latest(df: pd.DataFrame):

    last = df.iloc[-1]

    if (
        pd.isna(last["rsi"])
        or pd.isna(last["atr"])
        or last["atr"] <= 0
    ):

        return {
            "signal": "WAIT",
            "reason": "Indicator දත්ත ප්‍රමාණවත් නැහැ."
        }

    if (
        not np.isfinite(last["close"])
        or last["close"] <= 0
    ):

        return {
            "signal": "WAIT",
            "reason": "මිල දත්ත නිවැරදි නැහැ."
        }

    bullish_structure = (
        last["bos"] == "Bullish BOS"
        or last["choch"] == "Bullish CHoCH"
    )

    bearish_structure = (
        last["bos"] == "Bearish BOS"
        or last["choch"] == "Bearish CHoCH"
    )

    bullish_sweep = (
        last["liquidity_sweep"] == "Low sweep"
    )

    bearish_sweep = (
        last["liquidity_sweep"] == "High sweep"
    )

    buy_conditions = [

        last["close"] > last["ema20"] > last["ema50"],

        50 <= last["rsi"] <= 68,

        bullish_structure or bullish_sweep

    ]

    sell_conditions = [

        last["close"] < last["ema20"] < last["ema50"],

        32 <= last["rsi"] <= 50,

        bearish_structure or bearish_sweep

    ]

    # BUY
    if all(buy_conditions):

        entry = float(last["close"])

        recent_lows = (
            df["swing_low"]
            .dropna()
            .tail(3)
        )

        if len(recent_lows):

            structural_sl = float(
                recent_lows.min()
            )

        else:

            structural_sl = (
                entry - 1.5 * float(last["atr"])
            )

        sl = min(
            structural_sl,
            entry - 0.5 * float(last["atr"])
        )

        risk = entry - sl

        if risk <= 0:

            return {
                "signal": "WAIT",
                "reason": "BUY Stop Loss ගණනය නිවැරදි නැහැ."
            }

        tp = entry + 1.5 * risk

        return {
            "signal": "BUY",
            "reason": (
                "EMA trend + RSI zone + "
                "Bullish structure / sweep එකඟයි."
            ),
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "rr": 1.5
        }

    # SELL
    if all(sell_conditions):

        entry = float(last["close"])

        recent_highs = (
            df["swing_high"]
            .dropna()
            .tail(3)
        )

        if len(recent_highs):

            structural_sl = float(
                recent_highs.max()
            )

        else:

            structural_sl = (
                entry + 1.5 * float(last["atr"])
            )

        sl = max(
            structural_sl,
            entry + 0.5 * float(last["atr"])
        )

        risk = sl - entry

        if risk <= 0:

            return {
                "signal": "WAIT",
                "reason": "SELL Stop Loss ගණනය නිවැරදි නැහැ."
            }

        tp = entry - 1.5 * risk

        return {
            "signal": "SELL",
            "reason": (
                "EMA trend + RSI zone + "
                "Bearish structure / sweep එකඟයි."
            ),
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "rr": 1.5
        }

    return {
        "signal": "WAIT",
        "reason": (
            "සියලු කොන්දේසි එකවර සපුරා නැහැ. "
            "බලෙන් trade එකකට ඇතුළු නොවන්න."
        )
    }


# =========================================================
# 7. DEMO BACKTEST
# =========================================================

def simple_backtest(
    df: pd.DataFrame,
    fee_pct: float = 0.0004
):

    """
    EMA / RSI illustrative backtest.

    Signal is calculated after a candle closes.
    Entry is made at the NEXT candle open.

    ATR is fixed at entry.
    Stop and target are checked using candle closes.

    This does NOT model intrabar fills.
    """

    data = df.dropna(
        subset=[
            "ema20",
            "ema50",
            "rsi",
            "atr"
        ]
    ).copy()

    if len(data) < 2:

        return {
            "count": 0,
            "win_rate": 0.0,
            "total_return": 0.0,
            "avg_return": 0.0
        }

    if fee_pct < 0:

        raise ValueError(
            "Fee percentage cannot be negative."
        )

    position = 0

    entry = 0.0
    entry_atr = 0.0

    trades = []

    for i in range(1, len(data)):

        previous = data.iloc[i - 1]
        row = data.iloc[i]

        # -------------------------------------------------
        # A. Manage an existing position
        # -------------------------------------------------

        if position == 1:

            stop_price = (
                entry - 1.5 * entry_atr
            )

            target_price = (
                entry + 2.25 * entry_atr
            )

            should_exit = (

                row["close"] <= stop_price

                or row["close"] >= target_price

                or (
                    row["close"] < row["ema20"]
                    and row["close"] < row["ema50"]
                    and 32 <= row["rsi"] <= 50
                )

            )

            if should_exit:

                exit_price = float(row["close"])

                ret = (
                    (exit_price - entry) / entry
                    - 2 * fee_pct
                )

                trades.append(ret)

                position = 0
                entry = 0.0
                entry_atr = 0.0

        elif position == -1:

            stop_price = (
                entry + 1.5 * entry_atr
            )

            target_price = (
                entry - 2.25 * entry_atr
            )

            should_exit = (

                row["close"] >= stop_price

                or row["close"] <= target_price

                or (
                    row["close"] > row["ema20"]
                    and row["close"] > row["ema50"]
                    and 50 <= row["rsi"] <= 68
                )

            )

            if should_exit:

                exit_price = float(row["close"])

                ret = (
                    (entry - exit_price) / entry
                    - 2 * fee_pct
                )

                trades.append(ret)

                position = 0
                entry = 0.0
                entry_atr = 0.0

        # -------------------------------------------------
        # B. New entry using previous closed candle signal
        # -------------------------------------------------

        if position == 0:

            buy = (

                previous["close"] > previous["ema20"]
                > previous["ema50"]

                and 50 <= previous["rsi"] <= 68

            )

            sell = (

                previous["close"] < previous["ema20"]
                < previous["ema50"]

                and 32 <= previous["rsi"] <= 50

            )

            next_open = float(row["open"])

            signal_atr = float(previous["atr"])

            if (
                buy
                and next_open > 0
                and signal_atr > 0
                and np.isfinite(signal_atr)
            ):

                position = 1

                entry = next_open

                entry_atr = signal_atr

            elif (
                sell
                and next_open > 0
                and signal_atr > 0
                and np.isfinite(signal_atr)
            ):

                position = -1

                entry = next_open

                entry_atr = signal_atr

    # -----------------------------------------------------
    # C. Close remaining position at final candle close
    # -----------------------------------------------------

    if position != 0:

        exit_price = float(data.iloc[-1]["close"])

        if position == 1:

            ret = (
                (exit_price - entry) / entry
                - 2 * fee_pct
            )

        else:

            ret = (
                (entry - exit_price) / entry
                - 2 * fee_pct
            )

        trades.append(ret)

    # -----------------------------------------------------
    # D. Calculate statistics
    # -----------------------------------------------------

    if not trades:

        return {
            "count": 0,
            "win_rate": 0.0,
            "total_return": 0.0,
            "avg_return": 0.0
        }

    arr = np.array(
        trades,
        dtype=float
    )

    compounded = np.prod(1 + arr) - 1

    return {
        "count": len(arr),

        "win_rate": float(
            (arr > 0).mean() * 100
        ),

        "total_return": float(
            compounded * 100
        ),

        "avg_return": float(
            arr.mean() * 100
        )
    }


# =========================================================
# 8. DASHBOARD INTERFACE
# =========================================================

st.title("📊 NAMAL AI TRADING BOT")

st.caption(
    "Rule-based crypto market analysis • "
    "Educational / Demo only • No real orders"
)


# ---------------------------------------------------------
# SIDEBAR SETTINGS
# ---------------------------------------------------------

with st.sidebar:

    st.header("Market Settings")

    symbol = st.selectbox(
        "Trading Pair",
        ["BTCUSDT", "ETHUSDT"]
    )

    interval = st.selectbox(
        "Timeframe",
        ["5m", "15m", "1h"],
        index=1
    )

    candle_count = st.selectbox(
        "Candles",
        [200, 300, 500],
        index=2
    )

    refresh = st.button(
        "🔄 Refresh Market Data",
        use_container_width=True
    )


if refresh:

    get_market_data.clear()


# ---------------------------------------------------------
# LOAD AND PROCESS MARKET DATA
# ---------------------------------------------------------

try:

    with st.spinner(
        "Market data ලබාගනිමින්..."
    ):

        market = get_market_data(
            symbol,
            interval,
            candle_count
        )

    market = add_indicators(market)

    market = add_structure(market)

    market = add_fvg(market)

    market = add_order_block_hint(market)

except requests.RequestException as exc:

    st.error(
        f"Market data ලබාගැනීමට නොහැකි වුණා: {exc}"
    )

    st.info(
        "අන්තර්ජාල සම්බන්ධතාවය පරීක්ෂා කර Refresh කරන්න."
    )

    st.stop()

except Exception as exc:

    st.error(
        f"දත්ත සැකසීමේ දෝෂයක්: {exc}"
    )

    st.stop()


if len(market) < 60:

    st.error(
        "විශ්ලේෂණයට ප්‍රමාණවත් candle දත්ත නැහැ."
    )

    st.stop()


# ---------------------------------------------------------
# LATEST ANALYSIS
# ---------------------------------------------------------

latest = market.iloc[-1]

analysis = analyze_latest(market)


# ---------------------------------------------------------
# MARKET METRICS
# ---------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Latest Closed Price",
    f"{latest['close']:,.4f}"
)

c2.metric(
    "RSI (14)",
    "—" if pd.isna(latest["rsi"])
    else f"{latest['rsi']:.2f}"
)

c3.metric(
    "ATR (14)",
    "—" if pd.isna(latest["atr"])
    else f"{latest['atr']:.4f}"
)

c4.metric(
    "Signal",
    analysis["signal"]
)


# =========================================================
# 9. MARKET CHART
# =========================================================

st.subheader("Market Chart")

fig = go.Figure()

fig.add_trace(
    go.Candlestick(
        x=market["time"],
        open=market["open"],
        high=market["high"],
        low=market["low"],
        close=market["close"],
        name="Candles"
    )
)

fig.add_trace(
    go.Scatter(
        x=market["time"],
        y=market["ema20"],
        name="EMA 20",
        mode="lines"
    )
)

fig.add_trace(
    go.Scatter(
        x=market["time"],
        y=market["ema50"],
        name="EMA 50",
        mode="lines"
    )
)

sw_high = market.dropna(
    subset=["swing_high"]
)

sw_low = market.dropna(
    subset=["swing_low"]
)

if not sw_high.empty:

    fig.add_trace(
        go.Scatter(
            x=sw_high["time"],
            y=sw_high["swing_high"],
            name="Swing High",
            mode="markers",
            marker_symbol="triangle-down",
            marker_size=9
        )
    )

if not sw_low.empty:

    fig.add_trace(
        go.Scatter(
            x=sw_low["time"],
            y=sw_low["swing_low"],
            name="Swing Low",
            mode="markers",
            marker_symbol="triangle-up",
            marker_size=9
        )
    )

fig.update_layout(
    height=600,
    xaxis_rangeslider_visible=False,
    yaxis_title="Price",
    legend_orientation="h",
    margin=dict(
        l=10,
        r=10,
        t=30,
        b=10
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# =========================================================
# 10. SIGNAL EXPLANATION
# =========================================================

st.subheader("Signal Explanation")

if analysis["signal"] == "BUY":

    st.success(
        analysis["reason"]
    )

elif analysis["signal"] == "SELL":

    st.error(
        analysis["reason"]
    )

else:

    st.warning(
        analysis["reason"]
    )


if analysis["signal"] in ("BUY", "SELL"):

    a, b, c, d = st.columns(4)

    a.metric(
        "Proposed Entry",
        f"{analysis['entry']:,.4f}"
    )

    b.metric(
        "Stop Loss",
        f"{analysis['sl']:,.4f}"
    )

    c.metric(
        "Take Profit",
        f"{analysis['tp']:,.4f}"
    )

    d.metric(
        "Risk : Reward",
        f"1 : {analysis['rr']}"
    )

else:

    st.write(
        "දැනට Entry / SL / TP නැහැ. "
        "Signal එකක් නැති විට WAIT කිරීම ආරක්ෂිතයි."
    )


# =========================================================
# 11. MARKET STRUCTURE AND LIQUIDITY
# =========================================================

st.subheader(
    "Market Structure & Liquidity"
)

recent = market.tail(12).copy()

events = recent[
    (recent["bos"] != "")
    | (recent["choch"] != "")
    | (recent["liquidity_sweep"] != "")
]

if events.empty:

    st.write(
        "අවසන් candles 12 තුළ තහවුරු වූ "
        "BOS / CHoCH / Sweep event එකක් නැහැ."
    )

else:

    st.dataframe(
        events[
            [
                "time",
                "close",
                "bos",
                "choch",
                "liquidity_sweep"
            ]
        ],
        use_container_width=True
    )


# =========================================================
# 12. FAIR VALUE GAPS
# =========================================================

st.subheader(
    "Fair Value Gaps (FVG)"
)

fvgs = market[
    market["fvg"] != ""
].tail(10)

if fvgs.empty:

    st.write(
        "දැනට හඳුනාගත් FVG එකක් නැහැ."
    )

else:

    st.dataframe(
        fvgs[
            [
                "time",
                "fvg",
                "fvg_low",
                "fvg_high"
            ]
        ],
        use_container_width=True
    )


# =========================================================
# 13. ORDER BLOCK HINTS
# =========================================================

st.subheader(
    "Possible Order Block Hints"
)

obs = market[
    market["order_block_hint"] != ""
].tail(10)

if obs.empty:

    st.write(
        "දැනට heuristic එකෙන් හඳුනාගත් "
        "Order Block hint එකක් නැහැ."
    )

else:

    st.dataframe(
        obs[
            [
                "time",
                "open",
                "high",
                "low",
                "close",
                "order_block_hint"
            ]
        ],
        use_container_width=True
    )

st.caption(
    "Order Block මෙහි සරල heuristic එකකි. "
    "Institutional orders සෘජුව හඳුනාගැනීමක් නොවේ."
)


# =========================================================
# 14. DEMO BACKTEST
# =========================================================

st.subheader(
    "Demo Backtest (Illustrative)"
)

stats = simple_backtest(market)

x1, x2, x3, x4 = st.columns(4)

x1.metric(
    "Closed Trades",
    stats["count"]
)

x2.metric(
    "Win Rate",
    f"{stats['win_rate']:.1f}%"
)

x3.metric(
    "Compounded Return",
    f"{stats['total_return']:.2f}%"
)

x4.metric(
    "Average Trade",
    f"{stats['avg_return']:.2f}%"
)

st.caption(
    "මෙය EMA/RSI පමණක් භාවිත කරන සරල candle-close "
    "backtest එකකි. Signal එක candle එක වැසුණු පසු ලබාගෙන "
    "ඊළඟ candle එකේ Open මිලෙන් entry ගනී. "
    "Entry අවස්ථාවේ ATR අගය ස්ථිරව තබයි. "
    "BOS/CHoCH/FVG signal මෙම backtest එකට ඇතුළත් නොවේ. "
    "Spread, slippage, funding, leverage සහ intrabar "
    "SL/TP fills සම්පූර්ණයෙන් model කර නැත. "
    "අනාගත ලාභය සහතික නොකරයි."
)


# =========================================================
# 15. ELLIOTT WAVE STUDY NOTES
# =========================================================

with st.expander(
    "Elliott Wave – අධ්‍යයන සටහන"
):

    st.write(
        "Elliott Wave ගණනය ස්වයංක්‍රීයව විශ්වාසදායක ලෙස "
        "තීරණය කිරීම අපහසුය. එබැවින් මෙම සංස්කරණය "
        "Wave 1–5 / A–B–C ලේබල් බලෙන් නොදමයි. "
        "Swing points භාවිතයෙන් ඔබට අතින් wave count "
        "පරීක්ෂා කළ හැක."
    )

    st.write(
        "මූලික impulse නීති:"
    )

    st.write(
        "1. Wave 2, Wave 1 ආරම්භය ඉක්මවා ආපසු නොයයි."
    )

    st.write(
        "2. Wave 3, Waves 1, 3, 5 අතර කෙටිම නොවිය යුතුය."
    )

    st.write(
        "3. සාමාන්‍ය impulse එකකදී Wave 4, Wave 1 "
        "price territory එකට overlap නොවිය යුතුය."
    )

    st.write(
        "Diagonal වැනි ව්‍යතිරේක තිබේ."
    )


# =========================================================
# 16. FINAL DISCLAIMER
# =========================================================

st.divider()

st.caption(
    "⚠️ මෙය අධ්‍යාපනික විශ්ලේෂණ මෙවලමක් පමණි. "
    "මෙය සැබෑ AI නොවේ, ලාභ සහතික නොකරයි, "
    "Binance වෙත කිසිදු order එකක් යවන්නේ නැත. "
    "Demo / paper trading වලින් පරීක්ෂා නොකර "
    "සැබෑ මුදල් භාවිතා නොකරන්න."
)
