import streamlit as st
import pandas as pd
import requests
import numpy as np
import plotly.graph_objects as go

# =========================================================
# NAMAL AI TRADING BOT
# Educational rule-based analysis. No automatic trading.
# =========================================================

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
def get_market_data(symbol, interval, limit=500):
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

    if not isinstance(raw, list):
        raise ValueError("Invalid Binance response.")

    columns = [
        "open_time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ]

    if len(raw) < 60:
        raise ValueError("Not enough market data.")

    df = pd.DataFrame(raw, columns=columns)

    for col in [
        "open", "high", "low", "close",
        "volume", "open_time", "close_time"
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["time"] = pd.to_datetime(
        df["open_time"],
        unit="ms",
        utc=True,
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "time", "open", "high", "low",
            "close", "volume", "close_time"
        ]
    ).copy()

    # Only fully closed candles.
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    df = df[df["close_time"] < now_ms].copy()

    # Remove invalid OHLC candles.
    df = df[
        (df["high"] >= df["low"])
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
        & (df["volume"] >= 0)
        & (df["open"] > 0)
        & (df["close"] > 0)
    ].copy()

    df = df.sort_values("open_time")
    df = df.drop_duplicates(subset=["open_time"], keep="last")
    df = df.reset_index(drop=True)

    if len(df) < 60:
        raise ValueError("Not enough valid closed candles.")

    return df


# =========================================================
# 2. TECHNICAL INDICATORS
# =========================================================

def add_indicators(df):
    out = df.copy()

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

    avg_gain = pd.Series(np.nan, index=out.index, dtype=float)
    avg_loss = pd.Series(np.nan, index=out.index, dtype=float)

    if len(out) >= 15:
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

    out.loc[(avg_loss == 0) & (avg_gain > 0), "rsi"] = 100
    out.loc[(avg_loss == 0) & (avg_gain == 0), "rsi"] = 50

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

    if len(out) >= 14:
        out.loc[13, "atr"] = tr.iloc[:14].mean()

        for i in range(14, len(out)):
            out.loc[i, "atr"] = (
                out.loc[i - 1, "atr"] * 13 + tr.iloc[i]
            ) / 14

    return out


# =========================================================
# 3. MARKET STRUCTURE
# BOS / CHoCH / SWINGS / LIQUIDITY SWEEP
# =========================================================

def add_structure(df, pivot_len=3):
    """
    Confirmed-pivot structure model.

    A pivot at candle k is only known after pivot_len candles
    to its right have closed. It is drawn on candle k for chart
    readability, but becomes usable as a structure level only
    on its confirmation candle.

    Breaks are evaluated against levels confirmed BEFORE the
    current candle. If one candle closes beyond both active
    sides, the break is treated as ambiguous and no BOS/CHoCH
    is emitted for that candle.
    """
    if not isinstance(pivot_len, int) or pivot_len < 1:
        raise ValueError("pivot_len must be a positive integer.")

    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing Market Structure columns: {sorted(missing)}")

    out = df.copy()
    n = len(out)

    out["swing_high"] = np.nan
    out["swing_low"] = np.nan
    out["bos"] = ""
    out["choch"] = ""
    out["liquidity_sweep"] = ""

    high_vals = pd.to_numeric(out["high"], errors="coerce").to_numpy(dtype=float)
    low_vals = pd.to_numeric(out["low"], errors="coerce").to_numpy(dtype=float)
    close_vals = pd.to_numeric(out["close"], errors="coerce").to_numpy(dtype=float)

    last_high = np.nan
    last_low = np.nan
    trend = "unknown"

    for i in range(n):
        current_high = high_vals[i]
        current_low = low_vals[i]
        current_close = close_vals[i]

        if not (
            np.isfinite(current_high)
            and np.isfinite(current_low)
            and np.isfinite(current_close)
        ):
            continue

        # A. Evaluate sweep and break against previously confirmed levels.
        high_sweep = (
            np.isfinite(last_high)
            and current_high > last_high
            and current_close < last_high
        )
        low_sweep = (
            np.isfinite(last_low)
            and current_low < last_low
            and current_close > last_low
        )

        sweep_labels = []
        if high_sweep:
            sweep_labels.append("High sweep")
        if low_sweep:
            sweep_labels.append("Low sweep")
        if sweep_labels:
            out.at[out.index[i], "liquidity_sweep"] = " + ".join(sweep_labels)

        break_up = np.isfinite(last_high) and current_close > last_high
        break_down = np.isfinite(last_low) and current_close < last_low

        if break_up and break_down:
            # Both sides broken by one candle: direction is ambiguous.
            # Do not manufacture a directional BOS/CHoCH.
            pass
        elif break_up:
            if trend == "down":
                out.at[out.index[i], "choch"] = "Bullish CHoCH"
            else:
                out.at[out.index[i], "bos"] = "Bullish BOS"
            trend = "up"
            last_high = np.nan
        elif break_down:
            if trend == "up":
                out.at[out.index[i], "choch"] = "Bearish CHoCH"
            else:
                out.at[out.index[i], "bos"] = "Bearish BOS"
            trend = "down"
            last_low = np.nan

        # B. Confirm pivots only AFTER evaluating current candle's breaks.
        # The pivot candidate is pivot_len candles behind the current candle.
        candidate = i - pivot_len

        if candidate >= pivot_len and i + 1 <= n:
            left_h = high_vals[candidate - pivot_len:candidate]
            right_h = high_vals[candidate + 1:candidate + pivot_len + 1]
            left_l = low_vals[candidate - pivot_len:candidate]
            right_l = low_vals[candidate + 1:candidate + pivot_len + 1]

            if (
                len(left_h) == pivot_len
                and len(right_h) == pivot_len
                and np.all(np.isfinite(left_h))
                and np.all(np.isfinite(right_h))
                and high_vals[candidate] > np.max(left_h)
                and high_vals[candidate] >= np.max(right_h)
            ):
                out.at[out.index[candidate], "swing_high"] = high_vals[candidate]
                last_high = high_vals[candidate]

            if (
                len(left_l) == pivot_len
                and len(right_l) == pivot_len
                and np.all(np.isfinite(left_l))
                and np.all(np.isfinite(right_l))
                and low_vals[candidate] < np.min(left_l)
                and low_vals[candidate] <= np.min(right_l)
            ):
                out.at[out.index[candidate], "swing_low"] = low_vals[candidate]
                last_low = low_vals[candidate]

    return out


# =========================================================
# 4. FAIR VALUE GAP
# =========================================================

def add_fvg(df):
    out = df.copy()

    out["fvg"] = ""
    out["fvg_low"] = np.nan
    out["fvg_high"] = np.nan
    out["fvg_status"] = ""
    out["fvg_mitigation_time"] = pd.NaT

    for i in range(2, len(out)):
        previous_high = float(out.iloc[i - 2]["high"])
        previous_low = float(out.iloc[i - 2]["low"])
        current_high = float(out.iloc[i]["high"])
        current_low = float(out.iloc[i]["low"])

        if current_low > previous_high:
            out.iat[i, out.columns.get_loc("fvg")] = "Bullish FVG"
            out.iat[i, out.columns.get_loc("fvg_low")] = previous_high
            out.iat[i, out.columns.get_loc("fvg_high")] = current_low

        elif current_high < previous_low:
            out.iat[i, out.columns.get_loc("fvg")] = "Bearish FVG"
            out.iat[i, out.columns.get_loc("fvg_low")] = current_high
            out.iat[i, out.columns.get_loc("fvg_high")] = previous_low

    # Mitigation is checked only on candles AFTER FVG creation.
    for i in range(len(out)):
        kind = out.iloc[i]["fvg"]

        if not kind:
            continue

        zone_low = float(out.iloc[i]["fvg_low"])
        zone_high = float(out.iloc[i]["fvg_high"])

        status = "Unmitigated"
        mitigation_time = pd.NaT

        for j in range(i + 1, len(out)):
            bar = out.iloc[j]

            if kind == "Bullish FVG":
                if float(bar["low"]) <= zone_low:
                    status = "Fully mitigated"
                    mitigation_time = bar["time"]
                    break
                elif float(bar["low"]) <= zone_high:
                    status = "Partially mitigated"
                    mitigation_time = bar["time"]

            elif kind == "Bearish FVG":
                if float(bar["high"]) >= zone_high:
                    status = "Fully mitigated"
                    mitigation_time = bar["time"]
                    break
                elif float(bar["high"]) >= zone_low:
                    status = "Partially mitigated"
                    mitigation_time = bar["time"]

        out.iat[i, out.columns.get_loc("fvg_status")] = status
        out.iat[i, out.columns.get_loc("fvg_mitigation_time")] = mitigation_time

    return out


# =========================================================
# 5. POSSIBLE ORDER BLOCK
# =========================================================

def add_order_block_hint(df):
    out = df.copy()
    out["order_block_hint"] = ""

    for i in range(1, len(out)):
        event = str(out.at[i, "bos"]) + " " + str(out.at[i, "choch"])

        if "Bullish" in event:
            for j in range(i - 1, max(-1, i - 6), -1):
                if out.at[j, "close"] < out.at[j, "open"]:
                    out.at[j, "order_block_hint"] = "Possible bullish OB"
                    break

        elif "Bearish" in event:
            for j in range(i - 1, max(-1, i - 6), -1):
                if out.at[j, "close"] > out.at[j, "open"]:
                    out.at[j, "order_block_hint"] = "Possible bearish OB"
                    break

    return out


# =========================================================
# 6. LATEST MARKET ANALYSIS
# =========================================================

def analyze_latest(df):
    last = df.iloc[-1]

    required = ["close", "ema20", "ema50", "rsi", "atr"]
    for col in required:
        if not np.isfinite(last[col]):
            return {
                "signal": "WAIT",
                "reason": "Indicator දත්ත ප්‍රමාණවත් නැහැ."
            }

    if last["close"] <= 0 or last["atr"] <= 0:
        return {
            "signal": "WAIT",
            "reason": "මිල හෝ ATR දත්ත නිවැරදි නැහැ."
        }

    bullish_structure = (
        last["bos"] == "Bullish BOS"
        or last["choch"] == "Bullish CHoCH"
    )
    bearish_structure = (
        last["bos"] == "Bearish BOS"
        or last["choch"] == "Bearish CHoCH"
    )
    bullish_sweep = last["liquidity_sweep"] == "Low sweep"
    bearish_sweep = last["liquidity_sweep"] == "High sweep"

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

    if all(buy_conditions):
        entry = float(last["close"])
        recent_lows = df["swing_low"].dropna().tail(3)

        structural_sl = (
            float(recent_lows.min())
            if len(recent_lows)
            else entry - 1.5 * float(last["atr"])
        )
        sl = min(structural_sl, entry - 0.5 * float(last["atr"]))
        risk = entry - sl

        if not np.isfinite(risk) or risk <= 0:
            return {
                "signal": "WAIT",
                "reason": "BUY Stop Loss ගණනය නිවැරදි නැහැ."
            }

        tp = entry + 1.5 * risk
        return {
            "signal": "BUY",
            "reason": "EMA trend + RSI zone + Bullish structure / sweep එකඟයි.",
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "rr": 1.5
        }

    if all(sell_conditions):
        entry = float(last["close"])
        recent_highs = df["swing_high"].dropna().tail(3)

        structural_sl = (
            float(recent_highs.max())
            if len(recent_highs)
            else entry + 1.5 * float(last["atr"])
        )
        sl = max(structural_sl, entry + 0.5 * float(last["atr"]))
        risk = sl - entry

        if not np.isfinite(risk) or risk <= 0:
            return {
                "signal": "WAIT",
                "reason": "SELL Stop Loss ගණනය නිවැරදි නැහැ."
            }

        tp = entry - 1.5 * risk
        return {
            "signal": "SELL",
            "reason": "EMA trend + RSI zone + Bearish structure / sweep එකඟයි.",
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

def simple_backtest(df, fee_pct=0.0004):
    """
    EMA / RSI illustrative backtest.

    Signal: Previous fully closed candle.
    Entry: Current candle open.
    Protective exits: Current candle OHLC (intrabar range).
    If SL and TP are both touched in one candle, SL is assumed first
    (conservative assumption).
    If price gaps through SL/TP at candle open, fill at the open.
    No same-candle re-entry after any exit.
    No leverage, spread, slippage or funding simulation.
    """

    if not np.isfinite(fee_pct) or fee_pct < 0 or fee_pct >= 1:
        raise ValueError("Fee must be finite and between 0 and 1.")

    required = [
        "open", "high", "low", "close",
        "ema20", "ema50", "rsi", "atr"
    ]
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Backtest missing columns: {sorted(missing)}")

    data = df.copy()
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=required).copy()
    data = data[
        (data["open"] > 0)
        & (data["high"] >= data["low"])
        & (data["atr"] > 0)
    ].copy()

    if len(data) < 2:
        return {
            "count": 0,
            "win_rate": 0.0,
            "total_return": 0.0,
            "avg_return": 0.0
        }

    position = 0
    entry = 0.0
    entry_atr = 0.0
    trades = []

    def net_trade_return(side, entry_price, exit_price):
        # Fee charged on entry and exit notionals; no leverage.
        if side == 1:
            gross = (exit_price - entry_price) / entry_price
        else:
            gross = (entry_price - exit_price) / entry_price

        fee_cost = fee_pct * (1.0 + exit_price / entry_price)
        return gross - fee_cost

    def protective_exit(side, row, entry_price, atr_value):
        stop = (
            entry_price - 1.5 * atr_value
            if side == 1
            else entry_price + 1.5 * atr_value
        )
        target = (
            entry_price + 2.25 * atr_value
            if side == 1
            else entry_price - 2.25 * atr_value
        )

        bar_open = float(row["open"])
        bar_high = float(row["high"])
        bar_low = float(row["low"])

        if side == 1:
            # Gap-through handling at the candle open.
            if bar_open <= stop:
                return bar_open, "stop_gap"
            if bar_open >= target:
                return bar_open, "target_gap"

            stop_hit = bar_low <= stop
            target_hit = bar_high >= target

            if stop_hit and target_hit:
                return stop, "both_hit_stop_first"
            if stop_hit:
                return stop, "stop"
            if target_hit:
                return target, "target"

        else:
            if bar_open >= stop:
                return bar_open, "stop_gap"
            if bar_open <= target:
                return bar_open, "target_gap"

            stop_hit = bar_high >= stop
            target_hit = bar_low <= target

            if stop_hit and target_hit:
                return stop, "both_hit_stop_first"
            if stop_hit:
                return stop, "stop"
            if target_hit:
                return target, "target"

        return None, None

    for i in range(1, len(data)):
        previous = data.iloc[i - 1]
        row = data.iloc[i]
        exited_this_bar = False

        # A. Manage an existing position first.
        if position != 0:
            exit_price, exit_reason = protective_exit(
                position, row, entry, entry_atr
            )

            if exit_price is None:
                # Strategy reversal exit is evaluated at candle close.
                if position == 1:
                    reversal = (
                        row["close"] < row["ema20"]
                        and row["close"] < row["ema50"]
                        and 32 <= row["rsi"] <= 50
                    )
                else:
                    reversal = (
                        row["close"] > row["ema20"]
                        and row["close"] > row["ema50"]
                        and 50 <= row["rsi"] <= 68
                    )

                if reversal:
                    exit_price = float(row["close"])
                    exit_reason = "trend_reversal"

            if exit_price is not None:
                trades.append(
                    net_trade_return(position, entry, float(exit_price))
                )
                position = 0
                entry = 0.0
                entry_atr = 0.0
                exited_this_bar = True

        # B. Entry is based only on the previous candle's closed signal.
        if position == 0 and not exited_this_bar:
            buy = (
                previous["close"] > previous["ema20"] > previous["ema50"]
                and 50 <= previous["rsi"] <= 68
            )
            sell = (
                previous["close"] < previous["ema20"] < previous["ema50"]
                and 32 <= previous["rsi"] <= 50
            )

            next_open = float(row["open"])
            signal_atr = float(previous["atr"])

            valid_entry = (
                np.isfinite(next_open)
                and next_open > 0
                and np.isfinite(signal_atr)
                and signal_atr > 0
            )

            new_side = 1 if buy else (-1 if sell else 0)

            if new_side != 0 and valid_entry:
                position = new_side
                entry = next_open
                entry_atr = signal_atr

                # C. Check SL/TP on the entry candle too.
                entry_exit, entry_exit_reason = protective_exit(
                    position, row, entry, entry_atr
                )
                if entry_exit is not None:
                    trades.append(
                        net_trade_return(position, entry, float(entry_exit))
                    )
                    position = 0
                    entry = 0.0
                    entry_atr = 0.0
                    exited_this_bar = True

    # D. Close any remaining open position at the final available close.
    if position != 0:
        final_close = float(data.iloc[-1]["close"])
        trades.append(net_trade_return(position, entry, final_close))

    # E. Calculate statistics.
    if not trades:
        return {
            "count": 0,
            "win_rate": 0.0,
            "total_return": 0.0,
            "avg_return": 0.0
        }

    arr = np.asarray(trades, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Invalid backtest return values.")

    if np.any(1 + arr < 0):
        raise ValueError("A trade return below -100% was produced.")

    compounded = np.prod(1 + arr) - 1

    return {
        "count": int(len(arr)),
        "win_rate": float((arr > 0).mean() * 100),
        "total_return": float(compounded * 100),
        "avg_return": float(arr.mean() * 100)
    }


# =========================================================
# 8. DASHBOARD
# =========================================================

st.title("📊 NAMAL AI TRADING BOT")
st.caption(
    "Rule-based crypto market analysis | "
    "Educational / Demo only | No real orders"
)


# =========================================================
# 9. SIDEBAR
# =========================================================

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

    analyze_clicked = st.button(
        "📊 Analyze Market Now",
        use_container_width=True
    )

    refresh_clicked = st.button(
        "🔄 Force Refresh & Analyze",
        use_container_width=True
    )

    st.caption(
        "Bot එක විශ්ලේෂණය කරන්නේ "
        "ඔබ ඉල්ලන අවස්ථාවේදී පමණයි."
    )


# =========================================================
# 10. ON-DEMAND ANALYSIS CONTROL
# =========================================================

if "analysis_requested" not in st.session_state:
    st.session_state["analysis_requested"] = False

if analyze_clicked or refresh_clicked:
    st.session_state["analysis_requested"] = True
    st.session_state["active_symbol"] = symbol
    st.session_state["active_interval"] = interval
    st.session_state["active_candle_count"] = candle_count
    get_market_data.clear()

if not st.session_state["analysis_requested"]:
    st.info(
        "විශ්ලේෂණය ආරම්භ කිරීමට "
        "Sidebar හි Analyze Market Now ඔබන්න."
    )
    st.stop()

active_symbol = st.session_state["active_symbol"]
active_interval = st.session_state["active_interval"]
active_count = st.session_state["active_candle_count"]

st.caption(
    f"Active Market: {active_symbol} | "
    f"Timeframe: {active_interval} | "
    f"Candles: {active_count}"
)


# =========================================================
# 11. LOAD AND PROCESS DATA
# =========================================================

try:
    with st.spinner("Market data ලබාගනිමින්..."):
        market = get_market_data(
            active_symbol,
            active_interval,
            active_count
        )

    market = add_indicators(market)
    market = add_structure(market)
    market = add_fvg(market)
    market = add_order_block_hint(market)

except requests.RequestException as exc:
    st.error(f"Market data ලබාගැනීමට නොහැකි වුණා: {exc}")
    st.info(
        "අන්තර්ජාල සම්බන්ධතාවය පරීක්ෂා කර නැවත උත්සාහ කරන්න."
    )
    st.stop()

except Exception as exc:
    st.error(f"දත්ත සැකසීමේ දෝෂයක්: {exc}")
    st.stop()

if len(market) < 60:
    st.error("විශ්ලේෂණයට ප්‍රමාණවත් candles නැහැ.")
    st.stop()


# =========================================================
# 12. LATEST ANALYSIS
# =========================================================

latest = market.iloc[-1]
analysis = analyze_latest(market)


# =========================================================
# 13. MARKET METRICS
# =========================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric("Latest Closed Price", f"{latest['close']:,.4f}")
c2.metric(
    "RSI (14)",
    "—" if pd.isna(latest["rsi"]) else f"{latest['rsi']:.2f}"
)
c3.metric(
    "ATR (14)",
    "—" if pd.isna(latest["atr"]) else f"{latest['atr']:.4f}"
)
c4.metric("Signal", analysis["signal"])



# =========================================================
# 14. MARKET CHART
# =========================================================
# 14. MARKET CHART

st.subheader("Market Chart")

chart_count = st.selectbox(
    "Chart Candles",
    [50, 100, 200],
    index=0,
    key="chart_candle_count"
)

chart_data = market.tail(chart_count).copy()

fig = go.Figure()

# Candlesticks
fig.add_trace(go.Candlestick(
    x=chart_data["time"],
    open=chart_data["open"],
    high=chart_data["high"],
    low=chart_data["low"],
    close=chart_data["close"],
    name="Candles",
    increasing_line_color="#00C853",
    decreasing_line_color="#FF1744",
    hovertemplate=(
        "Time: %{x|%Y-%m-%d %H:%M}<br>"
        "Open: %{open:,.2f}<br>"
        "High: %{high:,.2f}<br>"
        "Low: %{low:,.2f}<br>"
        "Close: %{close:,.2f}"
        "<extra></extra>"
    )
))

# EMA 20
fig.add_trace(go.Scatter(
    x=chart_data["time"],
    y=chart_data["ema20"],
    name="EMA 20",
    mode="lines",
    line=dict(color="#00B0FF", width=2),
    hovertemplate="EMA 20: %{y:,.2f}<extra></extra>"
))

# EMA 50
fig.add_trace(go.Scatter(
    x=chart_data["time"],
    y=chart_data["ema50"],
    name="EMA 50",
    mode="lines",
    line=dict(color="#FF9100", width=2),
    hovertemplate="EMA 50: %{y:,.2f}<extra></extra>"
))

# Swing High / Low
sw_high = chart_data.dropna(subset=["swing_high"])
sw_low = chart_data.dropna(subset=["swing_low"])

if not sw_high.empty:
    fig.add_trace(go.Scatter(
        x=sw_high["time"],
        y=sw_high["swing_high"],
        name="Swing High",
        mode="markers",
        marker=dict(
            symbol="triangle-down",
            size=7,
            color="#FF1744"
        ),
        hovertemplate="Swing High: %{y:,.2f}<extra></extra>"
    ))

if not sw_low.empty:
    fig.add_trace(go.Scatter(
        x=sw_low["time"],
        y=sw_low["swing_low"],
        name="Swing Low",
        mode="markers",
        marker=dict(
            symbol="triangle-up",
            size=7,
            color="#00C853"
        ),
        hovertemplate="Swing Low: %{y:,.2f}<extra></extra>"
    ))

# Candle spacing
candle_duration = pd.Timedelta(active_interval)
half_candle = candle_duration / 2

fig.update_layout(
    height=550,
    autosize=True,
    dragmode="pan",
    hovermode="closest",
    margin=dict(l=10, r=10, t=90, b=35),

    legend=dict(
        orientation="h",
        y=1.12,
        yanchor="bottom",
        x=0,
        xanchor="left"
    ),

    xaxis=dict(
        range=[
            chart_data["time"].iloc[0] - half_candle,
            chart_data["time"].iloc[-1] + half_candle
        ],

# =========================================================
# 14. PROFESSIONAL MARKET CHART
# =========================================================

st.subheader("NAMAL AI - Smart Money Chart")

chart_count = st.selectbox(
    "Chart Candles",
    [50, 100, 200],
    index=1,
    key="chart_candle_count"
)

chart_data = market.tail(chart_count).copy().reset_index(drop=True)

fig = go.Figure()

# Candlesticks
fig.add_trace(go.Candlestick(
    x=chart_data["time"],
    open=chart_data["open"],
    high=chart_data["high"],
    low=chart_data["low"],
    close=chart_data["close"],
    name="Candles",
    increasing_line_color="#00C853",
    decreasing_line_color="#FF1744"
))

# EMA 20 / 50
fig.add_trace(go.Scatter(
    x=chart_data["time"],
    y=chart_data["ema20"],
    name="EMA 20",
    mode="lines",
    line=dict(color="#00B0FF", width=2)
))

fig.add_trace(go.Scatter(
    x=chart_data["time"],
    y=chart_data["ema50"],
    name="EMA 50",
    mode="lines",
    line=dict(color="#FF9100", width=2)
))

# Confirmed swing markers.
# Shift markers to the candle where the pivot becomes confirmed.
pivot_len = 3

confirmed_high = chart_data["swing_high"].shift(pivot_len)
confirmed_low = chart_data["swing_low"].shift(pivot_len)

high_mask = confirmed_high.notna()
low_mask = confirmed_low.notna()

if high_mask.any():
    fig.add_trace(go.Scatter(
        x=chart_data.loc[high_mask, "time"],
        y=confirmed_high[high_mask],
        mode="markers",
        name="Confirmed Swing High",
        marker=dict(symbol="triangle-down", size=9, color="#FF1744")
    ))

if low_mask.any():
    fig.add_trace(go.Scatter(
        x=chart_data.loc[low_mask, "time"],
        y=confirmed_low[low_mask],
        mode="markers",
        name="Confirmed Swing Low",
        marker=dict(symbol="triangle-up", size=9, color="#00C853")
    ))

# BOS / CHoCH markers
for column, label, color, symbol_marker in [
    ("bos", "BOS", "#FFD600", "diamond"),
    ("choch", "CHoCH", "#E040FB", "star")
]:
    mask = chart_data[column] != ""

    if mask.any():
        fig.add_trace(go.Scatter(
            x=chart_data.loc[mask, "time"],
            y=chart_data.loc[mask, "close"],
            mode="markers+text",
            name=label,
            text=chart_data.loc[mask, column],
            textposition="top center",
            marker=dict(
                size=11,
                color=color,
                symbol=symbol_marker
            )
        ))

# Liquidity sweeps
sweep_mask = chart_data["liquidity_sweep"] != ""

if sweep_mask.any():
    fig.add_trace(go.Scatter(
        x=chart_data.loc[sweep_mask, "time"],
        y=chart_data.loc[sweep_mask, "close"],
        mode="markers+text",
        name="Liquidity Sweep",
        text=chart_data.loc[sweep_mask, "liquidity_sweep"],
        textposition="bottom center",
        marker=dict(size=10, color="#FFFFFF", symbol="x")
    ))

# FVG zones
last_chart_time = chart_data["time"].iloc[-1]
duration = pd.Timedelta(active_interval)

for _, gap in chart_data[chart_data["fvg"] != ""].iterrows():

    zone_low = float(gap["fvg_low"])
    zone_high = float(gap["fvg_high"])

    if gap["fvg"] == "Bullish FVG":
        fill_color = "rgba(0,200,83,0.18)"
        line_color = "#00C853"
    else:
        fill_color = "rgba(255,23,68,0.18)"
        line_color = "#FF1744"

    end_time = last_chart_time + duration / 2

    mitigation_time = gap["fvg_mitigation_time"]

    if pd.notna(mitigation_time):
        end_time = mitigation_time

    fig.add_shape(
        type="rect",
        x0=gap["time"],
        x1=end_time,
        y0=zone_low,
        y1=zone_high,
        fillcolor=fill_color,
        line=dict(color=line_color, width=1),
        layer="below"
    )

    fig.add_annotation(
        x=gap["time"],
        y=zone_high,
        text=f"{gap['fvg']} | {gap['fvg_status']}",
        showarrow=False,
        font=dict(size=9, color=line_color),
        xanchor="left",
        yanchor="bottom"
    )

# Current BUY / SELL setup levels
if analysis["signal"] in ("BUY", "SELL"):
    levels = [
        ("ENTRY", analysis["entry"], "#FFFFFF"),
        ("STOP LOSS", analysis["sl"], "#FF1744"),
        ("TAKE PROFIT", analysis["tp"], "#00C853")
    ]

    for label, price, color in levels:
        fig.add_hline(
            y=price,
            line_dash="dash",
            line_color=color,
            line_width=1.5,
            annotation_text=f"{label}: {price:,.2f}",
            annotation_position="right"
        )

# Layout
fig.update_layout(
    height=700,
    autosize=True,
    template="plotly_dark",
    dragmode="pan",
    hovermode="closest",
    margin=dict(l=10, r=75, t=75, b=35),
    legend=dict(
        orientation="h",
        y=1.08,
        x=0
    ),
    xaxis=dict(
        rangeslider=dict(visible=False),
        showgrid=True,
        automargin=True
    ),
    yaxis=dict(
        title="Price",
        side="right",
        autorange=True,
        tickformat=",.2f",
        showgrid=True
    )
)

st.plotly_chart(
    fig,
    use_container_width=True,
    config={
        "responsive": True,
        "displayModeBar": True,
        "displaylogo": False,
        "scrollZoom": True
    },
    key="namal_market_chart"
)


# =========================================================
# 15. SIGNAL EXPLANATION
# =========================================================

st.subheader("Signal Explanation")

if analysis["signal"] == "BUY":
    st.success(analysis["reason"])
elif analysis["signal"] == "SELL":
    st.error(analysis["reason"])
else:
    st.warning(analysis["reason"])

if analysis["signal"] in ("BUY", "SELL"):
    a, b, c, d = st.columns(4)

    a.metric("Proposed Entry", f"{analysis['entry']:,.4f}")
    b.metric("Stop Loss", f"{analysis['sl']:,.4f}")
    c.metric("Take Profit", f"{analysis['tp']:,.4f}")
    d.metric("Risk : Reward", f"1 : {analysis['rr']}")
else:
    st.write(
        "දැනට Entry / SL / TP නැහැ. "
        "Signal එකක් නැති විට WAIT කිරීම ආරක්ෂිතයි."
    )


# =========================================================
# 16. MARKET STRUCTURE AND LIQUIDITY
# =========================================================

st.subheader("Market Structure & Liquidity")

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
                "time", "close", "bos",
                "choch", "liquidity_sweep"
            ]
        ],
        use_container_width=True
    )


==================

# =========================================================
# 17. FAIR VALUE GAPS
# =========================================================

st.subheader("Fair Value Gaps & Mitigation")

fvgs = market[market["fvg"] != ""].tail(20)

if fvgs.empty:
    st.write("දැනට හඳුනාගත් FVG එකක් නැහැ.")
else:
    st.dataframe(
        fvgs[
            [
                "time",
                "fvg",
                "fvg_low",
                "fvg_high",
                "fvg_status",
                "fvg_mitigation_time"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

# =========================================================
# 18. ORDER BLOCK HINTS
# =========================================================

st.subheader("Possible Order Block Hints")

obs = market[market["order_block_hint"] != ""].tail(10)

if obs.empty:
    st.write("දැනට හඳුනාගත් Order Block hint එකක් නැහැ.")
else:
    st.dataframe(
        obs[
            [
                "time", "open", "high", "low",
                "close", "order_block_hint"
            ]
        ],
        use_container_width=True
    )

st.caption(
    "Order Block මෙහි සරල heuristic එකකි. "
    "Institutional orders සෘජුව හඳුනාගැනීමක් නොවේ."
)


# =========================================================
# 19. DEMO BACKTEST
# =========================================================

st.subheader("Demo Backtest (Illustrative)")

try:
    stats = simple_backtest(market)

    x1, x2, x3, x4 = st.columns(4)

    x1.metric("Closed Trades", stats["count"])
    x2.metric("Win Rate", f"{stats['win_rate']:.1f}%")
    x3.metric("Compounded Return", f"{stats['total_return']:.2f}%")
    x4.metric("Average Trade", f"{stats['avg_return']:.2f}%")

except Exception as exc:
    st.error(f"Backtest calculation error: {exc}")

st.caption(
    "මෙය EMA/RSI පමණක් භාවිත කරන සරල backtest එකකි. "
    "Signal එක පෙර candle එක වැසුණු පසු ලබාගෙන ඊළඟ candle එකේ "
    "Open මිලෙන් Entry ගනී. Entry candle එකේද SL/TP පරීක්ෂා කරයි. "
    "SL සහ TP දෙකම එකම candle එකේ වැදුණොත් ආරක්ෂිත උපකල්පනයක් ලෙස "
    "SL පළමුව සිදු වූ බව ගනී. Gap එකකදී Open මිල භාවිත කරයි. "
    "Exit වූ candle එකේම නැවත Entry නොකරයි. "
    "Entry අවස්ථාවේ ATR අගය ස්ථිරව තබයි. "
    "Spread, slippage, funding සහ leverage model කර නැත. "
    "අනාගත ලාභය සහතික නොකරයි."
)


# =========================================================
# 20. ELLIOTT WAVE STUDY NOTES
# =========================================================

with st.expander("Elliott Wave – අධ්‍යයන සටහන"):
    st.write(
        "Elliott Wave ගණනය ස්වයංක්‍රීයව විශ්වාසදායක ලෙස "
        "තීරණය කිරීම අපහසුය. එබැවින් මෙම සංස්කරණය Wave 1–5 / A–B–C "
        "ලේබල් බලෙන් නොදමයි."
    )
    st.write("මූලික impulse නීති:")
    st.write("1. Wave 2, Wave 1 ආරම්භය ඉක්මවා ආපසු නොයයි.")
    st.write("2. Waves 1, 3, 5 අතර Wave 3 කෙටිම නොවිය යුතුය.")
    st.write(
        "3. සාමාන්‍ය impulse එකකදී Wave 4, Wave 1 "
        "price territory එකට overlap නොවිය යුතුය."
    )
    st.write("Diagonal වැනි ව්‍යතිරේක තිබේ.")


# =========================================================
# 21. FINAL DISCLAIMER
# =========================================================

st.divider()

st.caption(
    "⚠️ NAMAL AI TRADING BOT යනු අධ්‍යාපනික "
    "Rule-based analysis මෙවලමකි. "
    "මෙය සැබෑ AI prediction system එකක් නොවේ. "
    "Binance වෙත කිසිදු order එකක් යවන්නේ නැත. "
    "ස්වයංක්‍රීය Trade ක්‍රියාත්මක කිරීමක් නොමැත. "
    "ලාභ සහතික නොකරයි. "
    "සැබෑ මුදල් භාවිතයට පෙර Demo / Paper Trading "
    "මගින් ප්‍රමාණවත් ලෙස පරීක්ෂා කරන්න."
)
