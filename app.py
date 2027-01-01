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
PIVOT_LEN = 3


# =========================================================
# 1. MARKET DATA
# =========================================================

@st.cache_data(ttl=25, show_spinner=False)
def get_market_data(symbol, interval, limit=500):
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    response = requests.get(BINANCE_URL, params=params, timeout=15)
    response.raise_for_status()
    raw = response.json()

    if not isinstance(raw, list):
        raise ValueError("Invalid Binance response.")

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ]
    if len(raw) < 60:
        raise ValueError("Not enough market data.")

    df = pd.DataFrame(raw, columns=columns)
    numeric_columns = [
        "open", "high", "low", "close", "volume", "open_time", "close_time"
    ]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["time"] = pd.to_datetime(
        df["open_time"], unit="ms", utc=True, errors="coerce"
    )
    df = df.dropna(subset=[
        "time", "open", "high", "low", "close", "volume", "close_time"
    ]).copy()

    # Only fully closed candles are used for analysis.
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    df = df[df["close_time"] < now_ms].copy()

    valid_ohlc = (
        (df["high"] >= df["low"])
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
        & (df["volume"] >= 0)
        & (df["open"] > 0)
        & (df["close"] > 0)
    )
    df = df[valid_ohlc].copy()
    df = df.sort_values("open_time")
    df = df.drop_duplicates(subset=["open_time"], keep="last")
    df = df.reset_index(drop=True)

    if len(df) < 60:
        raise ValueError("Not enough valid, fully closed candles.")
    return df


# =========================================================
# 2. TECHNICAL INDICATORS
# =========================================================

def add_indicators(df):
    out = df.copy().reset_index(drop=True)
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["ema50"] = out["close"].ewm(span=50, adjust=False).mean()

    # RSI - Wilder smoothing
    delta = out["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = pd.Series(np.nan, index=out.index, dtype=float)
    avg_loss = pd.Series(np.nan, index=out.index, dtype=float)

    if len(out) >= 15:
        avg_gain.iloc[14] = gain.iloc[1:15].mean()
        avg_loss.iloc[14] = loss.iloc[1:15].mean()
        for i in range(15, len(out)):
            avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * 13 + gain.iloc[i]) / 14
            avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * 13 + loss.iloc[i]) / 14

    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi"] = 100 - (100 / (1 + rs))
    out.loc[(avg_loss == 0) & (avg_gain > 0), "rsi"] = 100
    out.loc[(avg_loss == 0) & (avg_gain == 0), "rsi"] = 50

    # ATR - Wilder smoothing
    prev_close = out["close"].shift(1)
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - prev_close).abs(),
        (out["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    out["atr"] = np.nan

    if len(out) >= 14:
        out.loc[13, "atr"] = tr.iloc[:14].mean()
        for i in range(14, len(out)):
            out.loc[i, "atr"] = (out.loc[i - 1, "atr"] * 13 + tr.iloc[i]) / 14
    return out


# =========================================================
# 3. MARKET STRUCTURE - CONFIRMED SWINGS / BOS / CHoCH / SWEEP
# =========================================================

def add_structure(df, pivot_len=PIVOT_LEN):
    if not isinstance(pivot_len, int) or pivot_len < 1:
        raise ValueError("pivot_len must be a positive integer.")
    required = {"high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing Market Structure columns: {sorted(missing)}")

    out = df.copy().reset_index(drop=True)
    n = len(out)
    out["swing_high"] = np.nan
    out["swing_low"] = np.nan
    out["bos"] = ""
    out["choch"] = ""
    out["liquidity_sweep"] = ""

    highs = pd.to_numeric(out["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(out["low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(out["close"], errors="coerce").to_numpy(dtype=float)
    last_high = np.nan
    last_low = np.nan
    trend = "unknown"

    for i in range(n):
        h, low, close = highs[i], lows[i], closes[i]
        if not (np.isfinite(h) and np.isfinite(low) and np.isfinite(close)):
            continue

        # Evaluate only levels confirmed before this candle.
        high_sweep = np.isfinite(last_high) and h > last_high and close < last_high
        low_sweep = np.isfinite(last_low) and low < last_low and close > last_low
        sweep_labels = []
        if high_sweep:
            sweep_labels.append("High sweep")
        if low_sweep:
            sweep_labels.append("Low sweep")
        if sweep_labels:
            out.at[i, "liquidity_sweep"] = " + ".join(sweep_labels)

        break_up = np.isfinite(last_high) and close > last_high
        break_down = np.isfinite(last_low) and close < last_low
        if break_up and break_down:
            # Ambiguous wide candle: do not invent a directional event.
            pass
        elif break_up:
            if trend == "down":
                out.at[i, "choch"] = "Bullish CHoCH"
            else:
                out.at[i, "bos"] = "Bullish BOS"
            trend = "up"
            last_high = np.nan
        elif break_down:
            if trend == "up":
                out.at[i, "choch"] = "Bearish CHoCH"
            else:
                out.at[i, "bos"] = "Bearish BOS"
            trend = "down"
            last_low = np.nan

        # A pivot is confirmed only after pivot_len candles to its right.
        candidate = i - pivot_len
        if candidate >= pivot_len:
            left_h = highs[candidate - pivot_len:candidate]
            right_h = highs[candidate + 1:candidate + pivot_len + 1]
            left_l = lows[candidate - pivot_len:candidate]
            right_l = lows[candidate + 1:candidate + pivot_len + 1]

            if (
                len(left_h) == pivot_len and len(right_h) == pivot_len
                and np.all(np.isfinite(left_h)) and np.all(np.isfinite(right_h))
                and highs[candidate] > np.max(left_h)
                and highs[candidate] >= np.max(right_h)
            ):
                out.at[candidate, "swing_high"] = highs[candidate]
                last_high = highs[candidate]

            if (
                len(left_l) == pivot_len and len(right_l) == pivot_len
                and np.all(np.isfinite(left_l)) and np.all(np.isfinite(right_l))
                and lows[candidate] < np.min(left_l)
                and lows[candidate] <= np.min(right_l)
            ):
                out.at[candidate, "swing_low"] = lows[candidate]
                last_low = lows[candidate]
    return out


# =========================================================
# 4. FAIR VALUE GAP
# =========================================================

def add_fvg(df):
    out = df.copy().reset_index(drop=True)
    out["fvg"] = ""
    out["fvg_low"] = np.nan
    out["fvg_high"] = np.nan
    out["fvg_status"] = ""
    out["fvg_mitigation_time"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")

    for i in range(2, len(out)):
        left_high = float(out.at[i - 2, "high"])
        left_low = float(out.at[i - 2, "low"])
        current_high = float(out.at[i, "high"])
        current_low = float(out.at[i, "low"])
        if current_low > left_high:
            out.at[i, "fvg"] = "Bullish FVG"
            out.at[i, "fvg_low"] = left_high
            out.at[i, "fvg_high"] = current_low
        elif current_high < left_low:
            out.at[i, "fvg"] = "Bearish FVG"
            out.at[i, "fvg_low"] = current_high
            out.at[i, "fvg_high"] = left_low

    # Mitigation is assessed only after the FVG creation candle.
    for i in range(len(out)):
        kind = out.at[i, "fvg"]
        if not kind:
            continue
        zone_low = float(out.at[i, "fvg_low"])
        zone_high = float(out.at[i, "fvg_high"])
        status = "Unmitigated"
        mitigation_time = pd.NaT

        for j in range(i + 1, len(out)):
            bar_low = float(out.at[j, "low"])
            bar_high = float(out.at[j, "high"])
            if kind == "Bullish FVG":
                if bar_low <= zone_low:
                    status = "Fully mitigated"
                    mitigation_time = out.at[j, "time"]
                    break
                if bar_low <= zone_high:
                    status = "Partially mitigated"
                    mitigation_time = out.at[j, "time"]
            else:
                if bar_high >= zone_high:
                    status = "Fully mitigated"
                    mitigation_time = out.at[j, "time"]
                    break
                if bar_high >= zone_low:
                    status = "Partially mitigated"
                    mitigation_time = out.at[j, "time"]

        out.at[i, "fvg_status"] = status
        out.at[i, "fvg_mitigation_time"] = mitigation_time
    return out


# =========================================================
# 5. POSSIBLE ORDER BLOCK HINTS (HEURISTIC ONLY)
# =========================================================

def add_order_block_hint(df):
    out = df.copy().reset_index(drop=True)
    out["order_block_hint"] = ""
    for i in range(1, len(out)):
        event = f"{out.at[i, 'bos']} {out.at[i, 'choch']}"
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


def find_elliott_wave_candidate(df):
    """Return a conservative, confirmed-swing Elliott impulse / ABC candidate.

    This is a visual study aid, not a definitive Elliott Wave count. It uses
    only confirmed swing points already present in the closed-candle dataset.
    """
    required = {"time", "swing_high", "swing_low"}
    if not required.issubset(df.columns):
        return None

    pivots = []
    for idx, row in df.iterrows():
        has_high = pd.notna(row["swing_high"])
        has_low = pd.notna(row["swing_low"])
        # Outside/ambiguous pivot candles are excluded rather than guessed.
        if has_high == has_low:
            continue
        if has_high:
            pivots.append({"idx": int(idx), "time": row["time"],
                           "price": float(row["swing_high"]), "kind": "H"})
        else:
            pivots.append({"idx": int(idx), "time": row["time"],
                           "price": float(row["swing_low"]), "kind": "L"})

    # Consecutive pivots of the same type are reduced to the more extreme one.
    alternating = []
    for point in pivots:
        if alternating and alternating[-1]["kind"] == point["kind"]:
            previous = alternating[-1]
            more_extreme = (point["price"] > previous["price"] if point["kind"] == "H"
                            else point["price"] < previous["price"])
            if more_extreme:
                alternating[-1] = point
        else:
            alternating.append(point)

    def valid_impulse(points):
        if len(points) != 6:
            return None
        kinds = "".join(x["kind"] for x in points)
        prices = [x["price"] for x in points]
        if kinds == "LHLHLH":
            w1, w3, w5 = prices[1] - prices[0], prices[3] - prices[2], prices[5] - prices[4]
            valid = (prices[2] > prices[0] and prices[3] > prices[1]
                     and prices[4] > prices[1] and prices[5] > prices[3]
                     and w3 > min(w1, w5))
            return "Bullish" if valid else None
        if kinds == "HLHLHL":
            w1, w3, w5 = prices[0] - prices[1], prices[2] - prices[3], prices[4] - prices[5]
            valid = (prices[2] < prices[0] and prices[3] < prices[1]
                     and prices[4] < prices[2] and prices[5] < prices[3]
                     and w3 > min(w1, w5))
            return "Bearish" if valid else None
        return None

    # Prefer a full 5-wave impulse followed by a plausible A-B-C correction.
    if len(alternating) >= 9:
        points9 = alternating[-9:]
        direction = valid_impulse(points9[:6])
        if direction == "Bullish":
            p5, a, b, c = [x["price"] for x in points9[5:9]]
            if a < p5 and a < b < p5 and c < b:
                return {"direction": direction, "points": points9,
                        "labels": ["0", "1", "2", "3", "4", "5", "A", "B", "C"],
                        "count_type": "Impulse + ABC candidate"}
        elif direction == "Bearish":
            p5, a, b, c = [x["price"] for x in points9[5:9]]
            if a > p5 and a > b > p5 and c > b:
                return {"direction": direction, "points": points9,
                        "labels": ["0", "1", "2", "3", "4", "5", "A", "B", "C"],
                        "count_type": "Impulse + ABC candidate"}

    if len(alternating) >= 6:
        points6 = alternating[-6:]
        direction = valid_impulse(points6)
        if direction:
            return {"direction": direction, "points": points6,
                    "labels": ["0", "1", "2", "3", "4", "5"],
                    "count_type": "5-wave impulse candidate"}
    return None


# =========================================================
# 6. LATEST MARKET ANALYSIS
# =========================================================

def analyze_latest(df):
    last = df.iloc[-1]
    required = ["close", "ema20", "ema50", "rsi", "atr"]
    for col in required:
        if not np.isfinite(last[col]):
            return {"signal": "WAIT", "reason": "Indicator දත්ත ප්‍රමාණවත් නැහැ."}
    if last["close"] <= 0 or last["atr"] <= 0:
        return {"signal": "WAIT", "reason": "මිල හෝ ATR දත්ත නිවැරදි නැහැ."}

    bullish_structure = last["bos"] == "Bullish BOS" or last["choch"] == "Bullish CHoCH"
    bearish_structure = last["bos"] == "Bearish BOS" or last["choch"] == "Bearish CHoCH"
    bullish_sweep = "Low sweep" in str(last["liquidity_sweep"])
    bearish_sweep = "High sweep" in str(last["liquidity_sweep"])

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
        structural_sl = float(recent_lows.min()) if len(recent_lows) else entry - 1.5 * float(last["atr"])
        sl = min(structural_sl, entry - 0.5 * float(last["atr"]))
        risk = entry - sl
        if not np.isfinite(risk) or risk <= 0:
            return {"signal": "WAIT", "reason": "BUY Stop Loss ගණනය නිවැරදි නැහැ."}
        return {
            "signal": "BUY",
            "reason": "EMA trend + RSI zone + Bullish structure / sweep එකඟයි.",
            "entry": entry, "sl": sl, "tp": entry + 1.5 * risk, "rr": 1.5
        }

    if all(sell_conditions):
        entry = float(last["close"])
        recent_highs = df["swing_high"].dropna().tail(3)
        structural_sl = float(recent_highs.max()) if len(recent_highs) else entry + 1.5 * float(last["atr"])
        sl = max(structural_sl, entry + 0.5 * float(last["atr"]))
        risk = sl - entry
        if not np.isfinite(risk) or risk <= 0:
            return {"signal": "WAIT", "reason": "SELL Stop Loss ගණනය නිවැරදි නැහැ."}
        return {
            "signal": "SELL",
            "reason": "EMA trend + RSI zone + Bearish structure / sweep එකඟයි.",
            "entry": entry, "sl": sl, "tp": entry - 1.5 * risk, "rr": 1.5
        }

    return {
        "signal": "WAIT",
        "reason": "සියලු කොන්දේසි එකවර සපුරා නැහැ. බලෙන් trade එකකට ඇතුළු නොවන්න."
    }


# =========================================================
# 7. DEMO BACKTEST
# =========================================================

def simple_backtest(df, fee_pct=0.0004):
    """Illustrative EMA/RSI backtest; not a live-trading simulator."""
    if not np.isfinite(fee_pct) or fee_pct < 0 or fee_pct >= 1:
        raise ValueError("Fee must be finite and between 0 and 1.")

    required = ["open", "high", "low", "close", "ema20", "ema50", "rsi", "atr"]
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Backtest missing columns: {sorted(missing)}")

    data = df.copy()
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=required).copy()
    data = data[(data["open"] > 0) & (data["high"] >= data["low"]) & (data["atr"] > 0)].reset_index(drop=True)

    if len(data) < 2:
        return {"count": 0, "win_rate": 0.0, "total_return": 0.0, "avg_return": 0.0}

    position = 0
    entry = 0.0
    entry_atr = 0.0
    trades = []

    def net_trade_return(side, entry_price, exit_price):
        if side == 1:
            gross = (exit_price - entry_price) / entry_price
        else:
            gross = (entry_price - exit_price) / entry_price
        fee_cost = fee_pct * (1.0 + exit_price / entry_price)
        return gross - fee_cost

    def protective_exit(side, row, entry_price, atr_value):
        stop = entry_price - 1.5 * atr_value if side == 1 else entry_price + 1.5 * atr_value
        target = entry_price + 2.25 * atr_value if side == 1 else entry_price - 2.25 * atr_value
        bar_open = float(row["open"])
        bar_high = float(row["high"])
        bar_low = float(row["low"])

        if side == 1:
            if bar_open <= stop:
                return bar_open, "stop_gap"
            if bar_open >= target:
                return bar_open, "target_gap"
            stop_hit, target_hit = bar_low <= stop, bar_high >= target
        else:
            if bar_open >= stop:
                return bar_open, "stop_gap"
            if bar_open <= target:
                return bar_open, "target_gap"
            stop_hit, target_hit = bar_high >= stop, bar_low <= target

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

        # Manage existing position before considering a new entry.
        if position != 0:
            exit_price, exit_reason = protective_exit(position, row, entry, entry_atr)
            if exit_price is None:
                if position == 1:
                    reversal = row["close"] < row["ema20"] and row["close"] < row["ema50"] and 32 <= row["rsi"] <= 50
                else:
                    reversal = row["close"] > row["ema20"] and row["close"] > row["ema50"] and 50 <= row["rsi"] <= 68
                if reversal:
                    exit_price, exit_reason = float(row["close"]), "trend_reversal"
            if exit_price is not None:
                trades.append(net_trade_return(position, entry, float(exit_price)))
                position, entry, entry_atr = 0, 0.0, 0.0
                exited_this_bar = True

        # Signal from previous closed candle; entry at this candle open.
        if position == 0 and not exited_this_bar:
            buy = previous["close"] > previous["ema20"] > previous["ema50"] and 50 <= previous["rsi"] <= 68
            sell = previous["close"] < previous["ema20"] < previous["ema50"] and 32 <= previous["rsi"] <= 50
            next_open = float(row["open"])
            signal_atr = float(previous["atr"])
            valid_entry = np.isfinite(next_open) and next_open > 0 and np.isfinite(signal_atr) and signal_atr > 0
            new_side = 1 if buy else (-1 if sell else 0)

            if new_side != 0 and valid_entry:
                position, entry, entry_atr = new_side, next_open, signal_atr
                # Protective levels are checked on the entry candle as well.
                entry_exit, _ = protective_exit(position, row, entry, entry_atr)
                if entry_exit is not None:
                    trades.append(net_trade_return(position, entry, float(entry_exit)))
                    position, entry, entry_atr = 0, 0.0, 0.0
                    exited_this_bar = True

    if position != 0:
        trades.append(net_trade_return(position, entry, float(data.iloc[-1]["close"])))

    if not trades:
        return {"count": 0, "win_rate": 0.0, "total_return": 0.0, "avg_return": 0.0}

    arr = np.asarray(trades, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Invalid backtest return values.")
    if np.any(1 + arr < 0):
        raise ValueError("A trade return below -100% was produced.")
    return {
        "count": int(len(arr)),
        "win_rate": float((arr > 0).mean() * 100),
        "total_return": float((np.prod(1 + arr) - 1) * 100),
        "avg_return": float(arr.mean() * 100)
    }


# =========================================================
# 8. DASHBOARD HEADER
# =========================================================

st.title("📊 NAMAL AI TRADING BOT")
st.caption("Rule-based crypto market analysis | Educational / Demo only | No real orders")


# =========================================================
# 9. SIDEBAR SETTINGS
# =========================================================

with st.sidebar:
    st.header("Market Settings")
    symbol = st.selectbox("Trading Pair", ["BTCUSDT", "ETHUSDT"])
    interval = st.selectbox("Timeframe", ["5m", "15m", "1h"], index=1)
    candle_count = st.selectbox("Data Candles", [200, 300, 500], index=2)
    auto_monitor = st.toggle("🔄 Auto Monitor (30 seconds)", value=True)

    analyze_clicked = st.button("📊 Analyze / Apply Settings", use_container_width=True)
    refresh_clicked = st.button("🔄 Force Refresh Now", use_container_width=True)
    st.caption("Auto Monitor ක්‍රියාත්මක වන්නේ App එක විවෘතව තිබෙන විට පමණි.")

if "analysis_requested" not in st.session_state:
    st.session_state["analysis_requested"] = False

if analyze_clicked or refresh_clicked:
    st.session_state["analysis_requested"] = True
    st.session_state["active_symbol"] = symbol
    st.session_state["active_interval"] = interval
    st.session_state["active_candle_count"] = candle_count
    get_market_data.clear()

if not st.session_state["analysis_requested"]:
    st.info("විශ්ලේෂණය ආරම්භ කිරීමට Sidebar හි Analyze / Apply Settings ඔබන්න.")
    st.stop()

active_symbol = st.session_state["active_symbol"]
active_interval = st.session_state["active_interval"]
active_count = st.session_state["active_candle_count"]
st.caption(f"Active Market: {active_symbol} | Timeframe: {active_interval} | Candles: {active_count}")


# =========================================================
# 10-21. LIVE DASHBOARD RENDERER
# =========================================================

def render_dashboard(active_symbol, active_interval, active_count):
    try:
        with st.spinner("Market data ලබාගනිමින්... "):
            market = get_market_data(active_symbol, active_interval, active_count)
        market = add_indicators(market)
        market = add_structure(market)
        market = add_fvg(market)
        market = add_order_block_hint(market)
    except requests.RequestException as exc:
        st.error(f"Market data ලබාගැනීමට නොහැකි වුණා: {exc}")
        st.info("අන්තර්ජාල සම්බන්ධතාවය පරීක්ෂා කර නැවත උත්සාහ කරන්න.")
        return
    except Exception as exc:
        st.error(f"දත්ත සැකසීමේ දෝෂයක්: {exc}")
        return

    if len(market) < 60:
        st.error("විශ්ලේෂණයට ප්‍රමාණවත් candles නැහැ.")
        return

    # 11. Latest analysis and metrics
    latest = market.iloc[-1]
    analysis = analyze_latest(market)
    st.caption(f"Last closed candle (UTC): {latest['time']}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Closed Price", f"{latest['close']:,.4f}")
    c2.metric("RSI (14)", "—" if pd.isna(latest["rsi"]) else f"{latest['rsi']:.2f}")
    c3.metric("ATR (14)", "—" if pd.isna(latest["atr"]) else f"{latest['atr']:.4f}")
    c4.metric("Signal", analysis["signal"])

    # 12. Clean, mobile-friendly market chart
    st.subheader("NAMAL AI - Clean Candlestick Chart")
    st.caption("මුලින්ම Candles පැහැදිලිව බලන්න. අවශ්‍ය විශ්ලේෂණ සලකුණු පමණක් ON කරන්න.")

    chart_count = st.selectbox(
        "Chart Candles", [30, 50, 75, 100], index=1, key="namal_chart_candle_count"
    )
    chart_data = market.tail(chart_count).copy().reset_index(drop=True)

    control_a, control_b, control_c, control_d = st.columns(4)
    with control_a:
        show_ema20 = st.checkbox("EMA 20", value=True, key="chart_show_ema20")
        show_ema50 = st.checkbox("EMA 50", value=False, key="chart_show_ema50")
        show_elliott = st.checkbox("Elliott Wave", value=False, key="chart_show_elliott")
    with control_b:
        show_structure = st.checkbox("BOS / CHoCH", value=False, key="chart_show_structure")
        show_sweeps = st.checkbox("Liquidity Sweeps", value=False, key="chart_show_sweeps")
        show_swings = st.checkbox("Swing High / Low", value=False, key="chart_show_swings")
    with control_c:
        show_fvg = st.checkbox("FVG Zones", value=False, key="chart_show_fvg")
        show_trendlines = st.checkbox("Trend Lines", value=False, key="chart_show_trendlines")
        show_support_resistance = st.checkbox("Support / Resistance", value=False, key="chart_show_sr")
    with control_d:
        show_order_blocks = st.checkbox("Possible Order Blocks", value=False, key="chart_show_ob")
        show_entry_levels = st.checkbox("Entry / SL / TP", value=True, key="chart_show_trade_levels")

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=chart_data["time"], open=chart_data["open"], high=chart_data["high"],
        low=chart_data["low"], close=chart_data["close"], name="Candles",
        increasing_line_color="#00C853", decreasing_line_color="#FF1744",
        increasing_fillcolor="#00C853", decreasing_fillcolor="#FF1744",
        whiskerwidth=0.65,
        hovertemplate=(
            "Time: %{x|%Y-%m-%d %H:%M}<br>Open: %{open:,.2f}<br>"
            "High: %{high:,.2f}<br>Low: %{low:,.2f}<br>"
            "Close: %{close:,.2f}<extra></extra>"
        )
    ))

    # Elliott Wave: draw only a rule-checked candidate based on confirmed swings.
    if show_elliott:
        wave = find_elliott_wave_candidate(chart_data)
        if wave:
            wave_points = wave["points"]
            wave_times = [point["time"] for point in wave_points]
            wave_prices = [point["price"] for point in wave_points]
            fig.add_trace(go.Scatter(
                x=wave_times, y=wave_prices, mode="lines+markers+text",
                name=f"Elliott {wave['direction']} candidate",
                text=wave["labels"], textposition="top center",
                line=dict(color="#FFB74D", width=2, dash="dot"),
                marker=dict(size=8, color="#FFB74D", symbol="circle"),
                hovertemplate="Wave %{text}<br>Price: %{y:,.2f}<extra></extra>"
            ))
            st.caption(f"Elliott Wave: {wave['count_type']} ({wave['direction']}). මෙය අනුමාන candidate එකක් පමණයි; ස්වාධීන තහවුරු කිරීම අවශ්‍යයි.")
        else:
            st.caption("Elliott Wave: පැහැදිලි, නීති සපුරන confirmed swing pattern එකක් නැහැ — Wave Unclear.")

    # Trend lines connect the latest two confirmed swing highs and lows.
    if show_trendlines:
        for column, line_name, line_color in [
            ("swing_high", "Swing High Trendline", "#FF8A80"),
            ("swing_low", "Swing Low Trendline", "#80CBC4")
        ]:
            piv = chart_data[chart_data[column].notna()].tail(2)
            if len(piv) == 2:
                fig.add_trace(go.Scatter(
                    x=piv["time"], y=piv[column], mode="lines",
                    name=line_name, line=dict(color=line_color, width=1.8, dash="dash"),
                    hovertemplate=f"{line_name}<br>Price: %{{y:,.2f}}<extra></extra>"
                ))

    # Horizontal levels use the latest confirmed swing high/low, not guessed prices.
    if show_support_resistance:
        for column, label, color in [
            ("swing_high", "Resistance", "#FF8A80"),
            ("swing_low", "Support", "#80CBC4")
        ]:
            levels = chart_data[column].dropna()
            if not levels.empty:
                level = float(levels.iloc[-1])
                fig.add_hline(
                    y=level, line_dash="dot", line_color=color, line_width=1.2,
                    annotation_text=f"{label} {level:,.2f}",
                    annotation_position="bottom right",
                    annotation_font=dict(size=9, color=color)
                )

    # Possible OB hints are explicitly labelled heuristic, not verified order flow.
    if show_order_blocks:
        ob_mask = chart_data["order_block_hint"] != ""
        if ob_mask.any():
            fig.add_trace(go.Scatter(
                x=chart_data.loc[ob_mask, "time"],
                y=chart_data.loc[ob_mask, "close"],
                mode="markers", name="Possible OB (heuristic)",
                marker=dict(size=9, color="#CE93D8", symbol="square"),
                customdata=chart_data.loc[ob_mask, "order_block_hint"],
                hovertemplate="%{customdata}<br>Price: %{y:,.2f}<extra></extra>"
            ))

    if show_ema20:
        fig.add_trace(go.Scatter(
            x=chart_data["time"], y=chart_data["ema20"], name="EMA 20",
            mode="lines", line=dict(color="#29B6F6", width=1.6),
            hovertemplate="EMA 20: %{y:,.2f}<extra></extra>"
        ))
    if show_ema50:
        fig.add_trace(go.Scatter(
            x=chart_data["time"], y=chart_data["ema50"], name="EMA 50",
            mode="lines", line=dict(color="#FFB300", width=1.6),
            hovertemplate="EMA 50: %{y:,.2f}<extra></extra>"
        ))

    # Optional swing markers: plotted only at their confirmation candle.
    if show_swings:
        confirmed_high = chart_data["swing_high"].shift(PIVOT_LEN)
        confirmed_low = chart_data["swing_low"].shift(PIVOT_LEN)
        high_mask, low_mask = confirmed_high.notna(), confirmed_low.notna()
        if high_mask.any():
            fig.add_trace(go.Scatter(
                x=chart_data.loc[high_mask, "time"], y=confirmed_high[high_mask],
                mode="markers", name="Swing High",
                marker=dict(symbol="triangle-down", size=8, color="#FF5252"),
                hovertemplate="Confirmed Swing High: %{y:,.2f}<extra></extra>"
            ))
        if low_mask.any():
            fig.add_trace(go.Scatter(
                x=chart_data.loc[low_mask, "time"], y=confirmed_low[low_mask],
                mode="markers", name="Swing Low",
                marker=dict(symbol="triangle-up", size=8, color="#69F0AE"),
                hovertemplate="Confirmed Swing Low: %{y:,.2f}<extra></extra>"
            ))

    # Structure events use markers only (no overlapping text labels).
    if show_structure:
        for column, label, color, marker_symbol in [
            ("bos", "BOS", "#FFD740", "diamond"),
            ("choch", "CHoCH", "#E040FB", "star")
        ]:
            mask = chart_data[column] != ""
            if mask.any():
                fig.add_trace(go.Scatter(
                    x=chart_data.loc[mask, "time"],
                    y=chart_data.loc[mask, "close"],
                    mode="markers", name=label,
                    marker=dict(size=9, color=color, symbol=marker_symbol,
                                line=dict(width=0.5, color="#FFFFFF")),
                    customdata=chart_data.loc[mask, column],
                    hovertemplate="%{customdata}<br>Price: %{y:,.2f}<extra></extra>"
                ))

    if show_sweeps:
        sweep_mask = chart_data["liquidity_sweep"] != ""
        if sweep_mask.any():
            fig.add_trace(go.Scatter(
                x=chart_data.loc[sweep_mask, "time"],
                y=chart_data.loc[sweep_mask, "close"],
                mode="markers", name="Liquidity Sweep",
                marker=dict(size=9, color="#FFFFFF", symbol="x",
                            line=dict(width=1.2, color="#FFFFFF")),
                customdata=chart_data.loc[sweep_mask, "liquidity_sweep"],
                hovertemplate="%{customdata}<br>Price: %{y:,.2f}<extra></extra>"
            ))

    # Limit FVG display to the three newest unmitigated / partially mitigated zones.
    # Zones are drawn without text labels to avoid covering candle bodies and wicks.
    if show_fvg:
        visible_gaps = chart_data[
            (chart_data["fvg"] != "") & (chart_data["fvg_status"] != "Fully mitigated")
        ].tail(3)
        last_chart_time = chart_data["time"].iloc[-1]
        candle_duration = pd.Timedelta(active_interval)
        chart_end_time = last_chart_time + candle_duration
        for _, gap in visible_gaps.iterrows():
            zone_low, zone_high = float(gap["fvg_low"]), float(gap["fvg_high"])
            if gap["fvg"] == "Bullish FVG":
                fill_color, line_color = "rgba(0,200,83,0.12)", "rgba(0,200,83,0.65)"
            else:
                fill_color, line_color = "rgba(255,23,68,0.12)", "rgba(255,23,68,0.65)"
            end_time = chart_end_time
            if pd.notna(gap["fvg_mitigation_time"]):
                end_time = min(gap["fvg_mitigation_time"], chart_end_time)
            fig.add_shape(
                type="rect", x0=gap["time"], x1=end_time,
                y0=zone_low, y1=zone_high,
                fillcolor=fill_color,
                line=dict(color=line_color, width=1), layer="below"
            )

    # Signal levels are kept visually distinct and only appear for an actual setup.
    if show_entry_levels and analysis["signal"] in ("BUY", "SELL"):
        for label, price, color in [
            ("ENTRY", analysis["entry"], "#FFFFFF"),
            ("SL", analysis["sl"], "#FF5252"),
            ("TP", analysis["tp"], "#69F0AE")
        ]:
            fig.add_hline(
                y=price, line_dash="dash", line_color=color, line_width=1.2,
                annotation_text=f"{label} {price:,.2f}",
                annotation_position="top right",
                annotation_font=dict(size=10, color=color)
            )

    fig.update_layout(
        height=640, autosize=True, template="plotly_dark", dragmode="pan",
        hovermode="x unified", margin=dict(l=8, r=12, t=28, b=28),
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom",
                    font=dict(size=10)),
        xaxis=dict(
            title=None, rangeslider=dict(visible=False), showgrid=True,
            gridcolor="rgba(150,150,150,0.14)", automargin=True,
            fixedrange=False
        ),
        yaxis=dict(
            title=None, side="right", autorange=True, tickformat=",.2f",
            showgrid=True, gridcolor="rgba(150,150,150,0.14)",
            automargin=True, fixedrange=False
        ),
        font=dict(size=11)
    )
    st.plotly_chart(
        fig, use_container_width=True,
        config={
            "responsive": True, "displayModeBar": True,
            "displaylogo": False, "scrollZoom": True,
            "modeBarButtonsToRemove": ["select2d", "lasso2d"]
        },
        key="namal_smart_money_chart"
    )

    # 13. Signal explanation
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
        st.write("දැනට Entry / SL / TP නැහැ. Signal එකක් නැති විට WAIT කිරීම ආරක්ෂිතයි.")

    # 14. Market structure and liquidity
    st.subheader("Market Structure & Liquidity")
    recent = market.tail(12).copy()
    events = recent[(recent["bos"] != "") | (recent["choch"] != "") | (recent["liquidity_sweep"] != "")]
    if events.empty:
        st.write("අවසන් candles 12 තුළ තහවුරු වූ BOS / CHoCH / Sweep event එකක් නැහැ.")
    else:
        st.dataframe(events[["time", "close", "bos", "choch", "liquidity_sweep"]], use_container_width=True)

    # 15. FVG table
    st.subheader("Fair Value Gaps & Mitigation")
    fvgs = market[market["fvg"] != ""].tail(20)
    if fvgs.empty:
        st.write("දැනට හඳුනාගත් FVG එකක් නැහැ.")
    else:
        st.dataframe(fvgs[[
            "time", "fvg", "fvg_low", "fvg_high", "fvg_status", "fvg_mitigation_time"
        ]], use_container_width=True, hide_index=True)

    # 16. Order block hints
    st.subheader("Possible Order Block Hints")
    obs = market[market["order_block_hint"] != ""].tail(10)
    if obs.empty:
        st.write("දැනට හඳුනාගත් Order Block hint එකක් නැහැ.")
    else:
        st.dataframe(obs[[
            "time", "open", "high", "low", "close", "order_block_hint"
        ]], use_container_width=True)
    st.caption("Order Block මෙහි සරල heuristic එකකි; Institutional orders සෘජුව හඳුනාගැනීමක් නොවේ.")

    # 17. Demo backtest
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
        "මෙය EMA/RSI පමණක් භාවිත කරන සරල backtest එකකි. Signal එක පෙර candle එක වැසුණු පසු ලබාගෙන "
        "ඊළඟ candle එකේ Open මිලෙන් Entry ගනී. Entry candle එකේද SL/TP පරීක්ෂා කරයි. "
        "SL සහ TP දෙකම එකම candle එකේ වැදුණොත් SL පළමුව සිදු වූ බව උපකල්පනය කරයි. "
        "Gap එකකදී Open මිල භාවිත කරයි. Exit වූ candle එකේම නැවත Entry නොකරයි. "
        "Spread, slippage, funding සහ leverage model කර නැත. අනාගත ලාභය සහතික නොකරයි."
    )

    # 18. Elliott Wave study notes
    with st.expander("Elliott Wave – අධ්‍යයන සටහන"):
        st.write("Chart එකේ Elliott Wave Tick කළ විට confirmed swing points මත නීති පරීක්ෂා කළ candidate 1–5 / ABC රටාවක් පමණක් පෙන්වයි. රටාව පැහැදිලි නැත්නම් Wave Unclear පෙන්වයි.")
        st.write("මෙය Elliott Wave විශේෂඥ ගණනයකට සමාන නොවේ; Diagonal, complex correction සහ degree selection වැනි අවස්ථා සම්පූර්ණයෙන් හඳුනාගන්නේ නැත.")
        st.write("මූලික impulse නීති:")
        st.write("1. Wave 2, Wave 1 ආරම්භය ඉක්මවා ආපසු නොයයි.")
        st.write("2. Waves 1, 3, 5 අතර Wave 3 කෙටිම නොවිය යුතුය.")
        st.write("3. සාමාන්‍ය impulse එකකදී Wave 4, Wave 1 price territory එකට overlap නොවිය යුතුය.")
        st.write("Diagonal වැනි ව්‍යතිරේක තිබේ.")

    st.caption(f"Last successful analysis refresh: {pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M:%S UTC')}")


# Streamlit fragments refresh this dashboard while the app remains open.
# Streamlit versions before 1.37 do not support fragments; those versions
# retain manual refresh and show a clear compatibility notice.
if hasattr(st, "fragment"):
    dashboard_fragment = st.fragment(run_every=30 if auto_monitor else None)(render_dashboard)
    dashboard_fragment(active_symbol, active_interval, active_count)
else:
    if auto_monitor:
        st.warning("Auto Monitor يحتاج Streamlit 1.37 හෝ ඊට අලුත් version එකක්. Manual refresh තවමත් ක්‍රියා කරයි.")
    render_dashboard(active_symbol, active_interval, active_count)


# =========================================================
# 19. FINAL DISCLAIMER
# =========================================================

st.divider()
st.caption(
    "⚠️ NAMAL AI TRADING BOT යනු අධ්‍යාපනික Rule-based analysis මෙවලමකි. "
    "මෙය සැබෑ AI prediction system එකක් නොවේ. Binance වෙත කිසිදු order එකක් යවන්නේ නැත. "
    "ස්වයංක්‍රීය Trade ක්‍රියාත්මක කිරීමක් නොමැත. ලාභ සහතික නොකරයි. "
    "සැබෑ මුදල් භාවිතයට පෙර Demo / Paper Trading මගින් ප්‍රමාණවත් ලෙස පරීක්ෂා කරන්න."
)
