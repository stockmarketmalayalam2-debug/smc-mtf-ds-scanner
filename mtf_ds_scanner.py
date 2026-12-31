import json
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import requests
import yfinance as yf

# ================= CONFIG =================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

STATE_FILE = "active_zones.json"
MIN_SCORE = 8                  # Only 8+ and 10 setups
ALERT_MODE = "TWO_STAGE"       # "TWO_STAGE" or "MITIGATED_ONLY"
APPROACH_BUFFER_PCT = 0.0015   # ~0.15% buffer before zone edge
MAX_TRACKED_AGE_BARS = 120
TIMEFRAMES = ["5m", "15m", "1h", "4h"]  # Multi-timeframe scanning
REQUIRE_HTF_ALIGNMENT = True   # Blocks counter-trend alerts vs HTF

# ---- Accuracy Filters ----
REQUIRE_PD_FILTER = True           # Demand in Discount (<50%), Supply in Premium (>50%)
PD_LOOKBACK = 50                   # Bars used to calculate swing Premium/Discount midpoint
REQUIRE_FVG_FOR_DS = True          # Mandatory Fair Value Gap for D/S zones
REQUIRE_FVG_AND_VOL_FOR_OB = True  # Blocks OB alerts missing Disp+FVG or Vol
MAX_OPPOSING_WICK_RATIO = 0.25     # Displacement candle opposing wick <= 25% of total range
REQUIRE_FOREX_SESSION = False      # False = Include Asian, London, and NY (all sessions)

# ---- LTF Confirmation Mapping ----
CONFIRM_TF_MAP = {
    "5m": "1m",
    "15m": "5m",
    "1h": "15m",
    "4h": "1h",
}

# Lookback periods required by yfinance for each native interval
TF_PERIOD_MAP = {
    "5m": "5d",
    "15m": "15d",
    "1h": "2mo",  # 2 months gives plenty of bars to resample into 4h
}

# 20 Global Pairs / Instruments
GLOBAL_SYMBOLS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X",
    "NZDUSD=X", "USDCAD=X", "EURGBP=X", "EURJPY=X", "GBPJPY=X",
    "AUDJPY=X", "CADJPY=X", "CHFJPY=X", "EURAUD=X", "EURCHF=X",
    "GBPCHF=X", "AUDCHF=X", "GC=F", "^GSPC", "^DJI",
]

# NSE F&O / Stocks (Mon-Fri 09:30 - 11:00 IST)
NSE_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "INFY.NS", "SBIN.NS", "BHARTIARTL.NS",
]

IST = ZoneInfo("Asia/Kolkata")


def in_nse_window() -> bool:
    now_ist = datetime.now(IST)
    if now_ist.weekday() >= 5:
        return False
    mins = now_ist.hour * 60 + now_ist.minute
    return (9 * 60 + 30) <= mins <= (11 * 60)


def in_forex_active_session(bar_dt: datetime | None = None) -> bool:
    """True during London (13:30-17:30 IST) or NY (18:30-22:30 IST) sessions."""
    dt = bar_dt.astimezone(IST) if bar_dt is not None else datetime.now(IST)
    if dt.weekday() >= 5:
        return False
    mins = dt.hour * 60 + dt.minute
    london = (13 * 60 + 30) <= mins <= (17 * 60 + 30)
    ny = (18 * 60 + 30) <= mins <= (22 * 60 + 30)
    return london or ny


def load_state() -> dict:
    if not os.path.exists(STATE_FILE):
        return {"zones": []}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("zones"), list):
                return data
    except Exception as e:
        print(f"[WARN] Could not load {STATE_FILE}: {e}")
    return {"zones": []}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def send_telegram(text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[ERROR] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "disable_web_page_preview": True,
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        ok = r.status_code == 200 and r.json().get("ok", False)
        if not ok:
            print(f"[ERROR] Telegram send failed ({r.status_code}): {r.text}")
        return ok
    except Exception as e:
        print(f"[ERROR] Telegram exception: {e}")
        return False


def qualifies_score(score: int) -> bool:
    return int(score) >= MIN_SCORE


def fmt_price(symbol: str, value: float) -> str:
    s = symbol.upper()
    if "JPY" in s:
        return f"{value:.3f}"
    if "=X" in s:
        return f"{value:.5f}"
    return f"{value:.2f}"


def resample_to_4h(h1_df):
    if h1_df is None or h1_df.empty:
        return None
    agg_map = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }
    if "Volume" in h1_df.columns:
        agg_map["Volume"] = "sum"
    return h1_df.resample("4h").agg(agg_map).dropna()


def _bias_from_df(df, lookback: int = 20) -> str:
    if df is None or len(df) < lookback + 2:
        return "NEUTRAL"
    closes = df["Close"].values.astype(float)
    sma = sum(closes[-lookback:]) / lookback
    if closes[-1] > sma * 1.0005:
        return "BULL"
    if closes[-1] < sma * 0.9995:
        return "BEAR"
    return "NEUTRAL"


def get_htf_bias(symbol: str, h1_df=None, h4_df=None) -> dict:
    biases = {"1D": "NEUTRAL", "4H": "NEUTRAL", "1H": "NEUTRAL"}
    try:
        d1 = yf.download(symbol, period="3mo", interval="1d", progress=False, auto_adjust=False)
        if d1 is not None and not d1.empty:
            if hasattr(d1.columns, "levels"):
                d1.columns = d1.columns.get_level_values(0)
            biases["1D"] = _bias_from_df(d1, 20)

        h1 = h1_df
        if h1 is None or h1.empty:
            h1 = yf.download(symbol, period="2mo", interval="1h", progress=False, auto_adjust=False)
        if h1 is not None and not h1.empty:
            if hasattr(h1.columns, "levels"):
                h1.columns = h1.columns.get_level_values(0)
            biases["1H"] = _bias_from_df(h1, 24)
            h4 = h4_df if (h4_df is not None and not h4_df.empty) else resample_to_4h(h1)
            biases["4H"] = _bias_from_df(h4, 15)
    except Exception as e:
        print(f"[WARN] HTF bias failed for {symbol}: {e}")
    return biases


def is_htf_aligned(direction: str, htf: dict, timeframe: str) -> bool:
    if not REQUIRE_HTF_ALIGNMENT:
        return True
    if timeframe == "4h":
        if direction == "LONG":
            return htf.get("1D") != "BEAR"
        if direction == "SHORT":
            return htf.get("1D") != "BULL"
    elif timeframe == "1h":
        if direction == "LONG":
            return htf.get("4H") != "BEAR" and htf.get("1D") != "BEAR"
        if direction == "SHORT":
            return htf.get("4H") != "BULL" and htf.get("1D") != "BULL"
    else:
        if direction == "LONG":
            return htf.get("1H") != "BEAR" and htf.get("4H") != "BEAR"
        if direction == "SHORT":
            return htf.get("1H") != "BULL" and htf.get("4H") != "BULL"
    return True


def format_zone_type(zone: dict) -> str:
    kind = str(zone.get("zone_type", "D/S")).upper()
    if "OB" in kind:
        return "OB zone"
    return "Demand zone" if zone.get("direction") == "LONG" else "Supply zone"


def find_nested_htf_zone(new_zone: dict, active_zones: list[dict]) -> dict | None:
    ltf = new_zone.get("timeframe", "5m")
    if ltf not in ("5m", "15m"):
        return None
    sym = new_zone["symbol"]
    direction = new_zone["direction"]
    z_low, z_high = float(new_zone["low"]), float(new_zone["high"])

    for hz in active_zones:
        if hz.get("symbol") != sym or hz.get("direction") != direction:
            continue
        if hz.get("status") == "mitigated":
            continue
        if hz.get("timeframe") not in ("1h", "4h"):
            continue
        h_low, h_high = float(hz["low"]), float(hz["high"])
        if z_low <= h_high and z_high >= h_low:
            return hz
    return None


def format_new_zone_alert(zone: dict) -> str:
    sym = zone["symbol"]
    score = int(zone.get("score", 8))
    nested_info = zone.get("nested_htf")
    if nested_info:
        header = "🏆🔥 A+ NESTED CONFLUENCE (10/10)"
    elif score >= 10:
        header = "🔥🔥🔥 10/10 (MAX CONVICTION)"
    else:
        header = f"🔥🔥 {score}/10 (8+ HIGH CONVICTION)"

    tf = zone.get("timeframe", "5m")
    zone_label = format_zone_type(zone)
    direction = zone.get("direction", "LONG")
    z_low, z_high = float(zone["low"]), float(zone["high"])
    eq = float(zone.get("eq", (z_low + z_high) / 2))
    sl = float(zone.get("sl", z_low))
    tp = float(zone.get("tp", z_high))
    rr = zone.get("rr", "3.0R")
    trigger = zone.get("trigger", "SWEEP+BOS")
    checks = zone.get("checks", "")
    bias = zone.get("bias", "1D — | 4H — | 1H —")
    bar_time = zone.get("bar_time", "")

    nested_line = f"HTF Confluence: Inside {nested_info}\n" if nested_info else ""

    return (
        f"{header}\n"
        f"{sym} {tf} — {direction} ({zone_label})\n"
        f"{trigger} CONFIRMED\n\n"
        f"{nested_line}"
        f"Zone: {fmt_price(sym, z_low)} – {fmt_price(sym, z_high)}\n"
        f"Status: UNMITIGATED ✅\n"
        f"50% EQ Entry: {fmt_price(sym, eq)}\n"
        f"SL: {fmt_price(sym, sl)} | TP: {fmt_price(sym, tp)} ({rr})\n"
        f"Trigger: {trigger}\n"
        f"Checks: {checks}\n"
        f"Bias: {bias}\n"
        f"Bar Time: {bar_time}\n\n"
        f"Note: Verify live chart structure & price before entry."
    )


def format_going_to_mitigation_alert(zone: dict, cur_price: float) -> str:
    sym = zone["symbol"]
    score = int(zone.get("score", 8))
    tf = zone.get("timeframe", "5m")
    zone_label = format_zone_type(zone)
    z_low, z_high = float(zone["low"]), float(zone["high"])
    eq = float(zone.get("eq", (z_low + z_high) / 2))
    tag = "🏆 A+ " if zone.get("nested_htf") else ""

    return (
        f"🟡 {tag}GOING TO MITIGATION ({score}/10)\n"
        f"{sym} {tf} — {zone['direction']}\n"
        f"Price is going to mitigate the {tf} {zone_label}.\n\n"
        f"Zone: {fmt_price(sym, z_low)} – {fmt_price(sym, z_high)}\n"
        f"Current Price: {fmt_price(sym, cur_price)}\n"
        f"50% EQ Entry: {fmt_price(sym, eq)}\n"
        f"Wait for tap & {CONFIRM_TF_MAP.get(tf, tf)} CHoCH confirmation."
    )


def format_entry_confirmed_alert(
    zone: dict, confirm_tf: str, swept: bool, entry: float, sl: float, tp: float
) -> str:
    sym = zone["symbol"]
    tf = zone.get("timeframe", "5m")
    direction = zone["direction"]
    zone_label = format_zone_type(zone)
    score = int(zone.get("score", 8))

    if swept:
        sweep_line = "Liquidity Sweep: ✅ Confirmed (A+ Extra)"
        header = "🎯🔥 ENTRY CONFIRMED (A+ SWEEP)"
    else:
        sweep_line = "Liquidity Sweep: ➖ Not needed (Clean Tap)"
        header = "🎯🔥 ENTRY CONFIRMED (CLEAN TAP)"

    return (
        f"{header}\n"
        f"{sym} {tf} — {direction}\n"
        f"Zone: {zone_label}\n"
        f"Confirm TF: {confirm_tf}\n"
        f"Score: {score}/10\n"
        f"Zone Tap: ✅ Confirmed\n"
        f"{sweep_line}\n"
        f"CHoCH: ✅ Confirmed\n"
        f"Reversal Candle: ✅ Confirmed\n\n"
        f"ENTRY: {fmt_price(sym, entry)}\n"
        f"SL: {fmt_price(sym, sl)}\n"
        f"TP: {fmt_price(sym, tp)}\n"
        f"RR: 1:3"
    )


def _score_ob(has_fvg: bool, vol_spike: bool) -> int:
    # Base: Sweep (2) + BOS (2) + Premium/Discount (2) = 6
    score = 6 + (2 if has_fvg else 0) + (2 if vol_spike else 0)
    if REQUIRE_FVG_AND_VOL_FOR_OB and (not has_fvg or not vol_spike):
        score = min(score, 6)
    return score


def _build_zone(
    symbol: str,
    timeframe: str,
    zone_type: str,
    direction: str,
    ts_id: str,
    z_low: float,
    z_high: float,
    trigger: str,
    checks: str,
    bias_str: str,
    bar_ist: str,
    score: int,
) -> dict:
    eq = (z_low + z_high) / 2
    if direction == "SHORT":
        risk = max(z_high - eq, z_high * 0.001)
        sl = z_high + risk * 0.25
        tp = eq - risk * 3.0
    else:
        risk = max(eq - z_low, z_high * 0.001)
        sl = z_low - risk * 0.25
        tp = eq + risk * 3.0

    return {
        "id": f"{symbol}_{timeframe}_{zone_type}_{direction}_{ts_id}",
        "symbol": symbol,
        "timeframe": timeframe,
        "zone_type": zone_type,
        "direction": direction,
        "low": round(z_low, 6),
        "high": round(z_high, 6),
        "eq": round(eq, 6),
        "sl": round(sl, 6),
        "tp": round(tp, 6),
        "rr": "3.0R",
        "trigger": trigger,
        "checks": checks,
        "bias": bias_str,
        "bar_time": bar_ist,
        "score": score,
        "nested_htf": None,
        "age_bars": 0,
        "just_created": True,
        "created_alerted": False,
        "approached_alerted": False,
        "mitigated_alerted": False,
        "entry_alerted": False,
        "status": "active",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def detect_new_zones(symbol: str, timeframe: str, df, htf: dict) -> list[dict]:
    if df is None or len(df) < max(30, PD_LOOKBACK + 3):
        return []

    highs = df["High"].values.astype(float)
    lows = df["Low"].values.astype(float)
    opens = df["Open"].values.astype(float)
    closes = df["Close"].values.astype(float)
    vols = df["Volume"].values.astype(float) if "Volume" in df.columns else [0.0] * len(df)

    n = len(df)
    i = n - 2

    bar_dt = None
    bar_ist = datetime.now(IST).strftime("%d %b %H:%M IST")
    try:
        idx_ts = df.index[i]
        if hasattr(idx_ts, "tz_convert"):
            bar_dt = idx_ts.tz_convert(IST).to_pydatetime()
            bar_ist = bar_dt.strftime("%d %b %H:%M IST")
    except Exception:
        pass

    is_forex = symbol.upper().endswith("=X")
    if REQUIRE_FOREX_SESSION and is_forex and timeframe in ("5m", "15m"):
        if not in_forex_active_session(bar_dt):
            return []

    prev_high = max(highs[i - 20 : i - 2])
    prev_low = min(lows[i - 20 : i - 2])

    pd_high = max(highs[i - PD_LOOKBACK : i])
    pd_low = min(lows[i - PD_LOOKBACK : i])
    range_mid = (pd_high + pd_low) / 2.0

    avg_vol = sum(vols[i - 20 : i]) / 20 if sum(vols[i - 20 : i]) > 0 else 1.0
    vol_spike = vols[i] >= avg_vol * 1.3

    bodies = [abs(closes[k] - opens[k]) for k in range(i - 20, i)]
    avg_body = sum(bodies) / len(bodies) if bodies else 0.0
    base_body = abs(closes[i - 1] - opens[i - 1])
    base_range = max(highs[i - 1] - lows[i - 1], 1e-9)
    imp_body = abs(closes[i] - opens[i])
    imp_range = max(highs[i] - lows[i], 1e-9)

    bear_lower_wick = min(opens[i], closes[i]) - lows[i]
    bull_upper_wick = highs[i] - max(opens[i], closes[i])
    clean_bear_disp = (bear_lower_wick / imp_range) <= MAX_OPPOSING_WICK_RATIO
    clean_bull_disp = (bull_upper_wick / imp_range) <= MAX_OPPOSING_WICK_RATIO

    is_base_candle = base_body <= (base_range * 0.5)
    is_strong_disp = (imp_body >= (avg_body * 1.5)) and (imp_body >= base_range * 1.5) if avg_body > 0 else False

    bias_str = f"1D {htf['1D']} | 4H {htf['4H']} | 1H {htf['1H']}"
    zones = []
    ts_id = str(df.index[i])

    swept_high = highs[i - 1] > prev_high and closes[i - 1] < prev_high
    swept_low = lows[i - 1] < prev_low and closes[i - 1] > prev_low
    bear_fvg = highs[i] < lows[i - 2]
    bull_fvg = lows[i] > highs[i - 2]
    bear_bos = closes[i] < min(lows[i - 5 : i])
    bull_bos = closes[i] > max(highs[i - 5 : i])

    # 1. BEARISH OB
    if swept_high and bear_bos and is_htf_aligned("SHORT", htf, timeframe):
        z_low = float(min(opens[i - 1], closes[i - 1], highs[i]))
        z_high = float(max(highs[i - 1], lows[i - 2]))
        in_premium = (not REQUIRE_PD_FILTER) or (z_low >= range_mid)
        if in_premium:
            score = _score_ob(bear_fvg, vol_spike)
            if qualifies_score(score):
                checks = f"✅ Sweep | {'✅' if bear_fvg else '❌'} Disp+FVG | ✅ BOS | {'✅' if vol_spike else '❌'} Vol | ✅ Premium"
                zones.append(_build_zone(
                    symbol, timeframe, "OB", "SHORT", ts_id, z_low, z_high,
                    "BSL+BOS", checks, bias_str, bar_ist, score
                ))
    # 2. BEARISH SUPPLY ZONE
    elif (
        is_base_candle
        and is_strong_disp
        and clean_bear_disp
        and (closes[i] < opens[i])
        and bear_bos
        and ((not REQUIRE_FVG_FOR_DS) or bear_fvg)
        and is_htf_aligned("SHORT", htf, timeframe)
    ):
        z_low = float(min(opens[i - 1], closes[i - 1]))
        z_high = float(highs[i - 1])
        in_premium = (not REQUIRE_PD_FILTER) or (z_low >= range_mid)
        if in_premium:
            score = 9 + (1 if vol_spike else 0)
            if qualifies_score(score):
                checks = f"✅ Base+CleanDisp | ✅ FVG | ✅ BOS | {'✅' if vol_spike else '❌'} Vol | ✅ Premium"
                zones.append(_build_zone(
                    symbol, timeframe, "D/S", "SHORT", ts_id, z_low, z_high,
                    "SUPPLY BASE+DISP", checks, bias_str, bar_ist, score
                ))

    # 3. BULLISH OB
    if swept_low and bull_bos and is_htf_aligned("LONG", htf, timeframe):
        z_low = float(min(lows[i - 1], highs[i - 2]))
        z_high = float(max(opens[i - 1], closes[i - 1], lows[i]))
        in_discount = (not REQUIRE_PD_FILTER) or (z_high <= range_mid)
        if in_discount:
            score = _score_ob(bull_fvg, vol_spike)
            if qualifies_score(score):
                checks = f"✅ Sweep | {'✅' if bull_fvg else '❌'} Disp+FVG | ✅ BOS | {'✅' if vol_spike else '❌'} Vol | ✅ Discount"
                zones.append(_build_zone(
                    symbol, timeframe, "OB", "LONG", ts_id, z_low, z_high,
                    "SSL+BOS", checks, bias_str, bar_ist, score
                ))
    # 4. BULLISH DEMAND ZONE
    elif (
        is_base_candle
        and is_strong_disp
        and clean_bull_disp
        and (closes[i] > opens[i])
        and bull_bos
        and ((not REQUIRE_FVG_FOR_DS) or bull_fvg)
        and is_htf_aligned("LONG", htf, timeframe)
    ):
        z_low = float(lows[i - 1])
        z_high = float(max(opens[i - 1], closes[i - 1]))
        in_discount = (not REQUIRE_PD_FILTER) or (z_high <= range_mid)
        if in_discount:
            score = 9 + (1 if vol_spike else 0)
            if qualifies_score(score):
                checks = f"✅ Base+CleanDisp | ✅ FVG | ✅ BOS | {'✅' if vol_spike else '❌'} Vol | ✅ Discount"
                zones.append(_build_zone(
                    symbol, timeframe, "D/S", "LONG", ts_id, z_low, z_high,
                    "DEMAND BASE+DISP", checks, bias_str, bar_ist, score
                ))

    return zones


def get_confirm_df(symbol: str, confirm_tf: str, market_data: dict):
    """Fetches LTF confirmation dataframe (supports on-demand 1m fetch for 5m zones)."""
    if (symbol, confirm_tf) in market_data:
        return market_data[(symbol, confirm_tf)]
    if confirm_tf == "1m":
        try:
            df = yf.download(symbol, period="2d", interval="1m", progress=False, auto_adjust=False)
            if df is not None and not df.empty:
                if hasattr(df.columns, "levels"):
                    df.columns = df.columns.get_level_values(0)
                market_data[(symbol, "1m")] = df
                return df
        except Exception as e:
            print(f"[WARN] 1m confirm fetch failed for {symbol}: {e}")
    return None


def check_entry_confirmation(zone: dict, df) -> tuple[bool, bool, float, float, float]:
    """
    Requires: Zone Tap (verified in Stage 2) + LTF CHoCH + Reversal Candle.
    Liquidity Sweep is OPTIONAL (tagged as bonus A+ conviction when present).
    Returns (confirmed, swept, entry, sl, tp) with exact 1:3 RR.
    """
    if df is None or len(df) < 10:
        return False, False, 0.0, 0.0, 0.0

    opens = df["Open"].values.astype(float)
    highs = df["High"].values.astype(float)
    lows = df["Low"].values.astype(float)
    closes = df["Close"].values.astype(float)

    i = len(df) - 1
    z_low, z_high = float(zone["low"]), float(zone["high"])
    direction = zone["direction"]

    c_open, c_high, c_low, c_close = opens[i], highs[i], lows[i], closes[i]
    c_range = max(c_high - c_low, 1e-9)
    c_body = abs(c_close - c_open)

    if direction == "LONG":
        recent_low = min(lows[i - 3 : i + 1])
        prior_low = min(lows[i - 8 : i - 3])
        swept = (recent_low < z_low) or (recent_low < prior_low and c_close > prior_low)

        minor_swing_high = max(highs[i - 6 : i])
        choch = c_close > minor_swing_high

        lower_wick = min(c_open, c_close) - c_low
        reversal = (c_close > c_open) and ((c_body / c_range >= 0.45) or (lower_wick / c_range >= 0.40))

        if choch and reversal:
            entry = c_close
            sl = min(recent_low, z_low) - (c_range * 0.25)
            risk = max(entry - sl, entry * 0.0003)
            tp = entry + (risk * 3.0)
            return True, swept, entry, sl, tp

    else:  # SHORT
        recent_high = max(highs[i - 3 : i + 1])
        prior_high = max(highs[i - 8 : i - 3])
        swept = (recent_high > z_high) or (recent_high > prior_high and c_close < prior_high)

        minor_swing_low = min(lows[i - 6 : i])
        choch = c_close < minor_swing_low

        upper_wick = c_high - max(c_open, c_close)
        reversal = (c_close < c_open) and ((c_body / c_range >= 0.45) or (upper_wick / c_range >= 0.40))

        if choch and reversal:
            entry = c_close
            sl = max(recent_high, z_high) + (c_range * 0.25)
            risk = max(sl - entry, entry * 0.0003)
            tp = entry - (risk * 3.0)
            return True, swept, entry, sl, tp

    return False, False, 0.0, 0.0, 0.0


def check_mitigations(state: dict, market_data: dict) -> tuple[int, int, int]:
    approaching_hits = mitigation_hits = entry_hits = 0
    kept_zones = []

    for zone in state.get("zones", []):
        score = int(zone.get("score", 0))
        if not qualifies_score(score) or zone.get("status") == "mitigated":
            continue

        zone["age_bars"] = int(zone.get("age_bars", 0)) + 1
        if zone["age_bars"] > MAX_TRACKED_AGE_BARS:
            continue

        if zone.get("just_created"):
            zone["just_created"] = False
            kept_zones.append(zone)
            continue

        sym = zone["symbol"]
        tf = zone.get("timeframe", "5m")
        df = market_data.get((sym, tf))
        if df is None or len(df) == 0:
            kept_zones.append(zone)
            continue

        # --- Stage 3: Tapped zone waiting for LTF Entry Confirmation ---
        if zone.get("status") == "tapped_waiting_entry" and not zone.get("entry_alerted"):
            confirm_tf = CONFIRM_TF_MAP.get(tf, tf)
            confirm_df = get_confirm_df(sym, confirm_tf, market_data)
            confirmed, swept, entry, sl, tp = check_entry_confirmation(zone, confirm_df)
            if confirmed:
                if send_telegram(format_entry_confirmed_alert(zone, confirm_tf, swept, entry, sl, tp)):
                    zone["entry_alerted"] = True
                    zone["status"] = "mitigated"
                    entry_hits += 1
                continue
            kept_zones.append(zone)
            continue

        last = df.iloc[-1]
        cur_high, cur_low, cur_close = float(last["High"]), float(last["Low"]), float(last["Close"])
        z_low, z_high = float(zone["low"]), float(zone["high"])
        pad = ((z_high - z_low) * 0.25) + (z_high * APPROACH_BUFFER_PCT)

        mitigated = (cur_low <= z_high) and (cur_high >= z_low)
        approaching = (not mitigated) and (cur_low <= z_high + pad) and (cur_high >= z_low - pad)

        # --- Stage 2: Zone Mitigated (retain for Entry Confirmation) ---
        if mitigated and not zone.get("mitigated_alerted"):
            zone_label = format_zone_type(zone)
            touch_price = cur_high if zone["direction"] == "SHORT" else cur_low
            confirm_tf = CONFIRM_TF_MAP.get(tf, tf)
            msg = (
                f"🔴 MITIGATED ({score}/10)\n"
                f"{sym} {tf} — {zone['direction']}\n"
                f"Mitigated the {tf} {zone_label} "
                f"({fmt_price(sym, z_low)} – {fmt_price(sym, z_high)}) "
                f"at {fmt_price(sym, touch_price)} (close {fmt_price(sym, cur_close)}).\n"
                f"Watching {confirm_tf} for CHoCH + Reversal Candle (Sweep optional)."
            )
            if send_telegram(msg):
                zone["created_alerted"] = True
                zone["approached_alerted"] = True
                zone["mitigated_alerted"] = True
                zone["status"] = "tapped_waiting_entry"
                mitigation_hits += 1
            kept_zones.append(zone)
            continue

        # --- Stage 1: Approaching Alert ---
        if ALERT_MODE == "TWO_STAGE" and approaching and not zone.get("approached_alerted"):
            if send_telegram(format_going_to_mitigation_alert(zone, cur_close)):
                zone["approached_alerted"] = True
                approaching_hits += 1

        kept_zones.append(zone)

    state["zones"] = kept_zones
    return approaching_hits, mitigation_hits, entry_hits


def main() -> None:
    symbols = list(GLOBAL_SYMBOLS)
    nse_active = in_nse_window()
    if nse_active:
        symbols.extend(NSE_SYMBOLS)
        print(f"[INFO] NSE window ACTIVE (09:30-11:00 IST): scanning {len(GLOBAL_SYMBOLS)} global + {len(NSE_SYMBOLS)} NSE.")
    else:
        print(f"[INFO] Outside NSE window: scanning {len(GLOBAL_SYMBOLS)} global pairs only.")

    state = load_state()
    existing_ids = {z["id"] for z in state.get("zones", [])}
    market_data = {}
    scanned_ok = 0

    for idx, sym in enumerate(symbols, start=1):
        try:
            for tf in ("5m", "15m", "1h"):
                if tf not in TIMEFRAMES and not (tf == "1h" and "4h" in TIMEFRAMES):
                    continue
                period = TF_PERIOD_MAP.get(tf, "5d")
                df = yf.download(sym, period=period, interval=tf, progress=False, auto_adjust=False)
                if df is None or df.empty:
                    print(f"[SCAN] {idx}/{len(symbols)} {sym} ({tf}) -> NO DATA")
                    continue
                if hasattr(df.columns, "levels"):
                    df.columns = df.columns.get_level_values(0)
                market_data[(sym, tf)] = df
                scanned_ok += 1

            if "4h" in TIMEFRAMES:
                h4_df = resample_to_4h(market_data.get((sym, "1h")))
                if h4_df is not None and not h4_df.empty:
                    market_data[(sym, "4h")] = h4_df
                    scanned_ok += 1
                else:
                    print(f"[SCAN] {idx}/{len(symbols)} {sym} (4h) -> NO DATA")

            htf = get_htf_bias(
                sym,
                h1_df=market_data.get((sym, "1h")),
                h4_df=market_data.get((sym, "4h")),
            )
            print(f"[SCAN] {idx}/{len(symbols)} {sym} -> OK (Bias: 1D {htf['1D']} | 4H {htf['4H']} | 1H {htf['1H']})")

            for tf in reversed(TIMEFRAMES):
                df = market_data.get((sym, tf))
                if df is None:
                    continue
                for z in detect_new_zones(sym, tf, df, htf):
                    if z["id"] not in existing_ids:
                        parent = find_nested_htf_zone(z, state["zones"])
                        if parent:
                            p_tf = parent.get("timeframe", "HTF")
                            p_type = format_zone_type(parent)
                            p_low = fmt_price(sym, float(parent["low"]))
                            p_high = fmt_price(sym, float(parent["high"]))
                            z["nested_htf"] = f"{p_tf} {p_type} ({p_low} – {p_high})"
                            z["score"] = 10
                            z["checks"] = f"{z['checks']} | ✅ Nested HTF"

                        z["just_created"] = True
                        if not z.get("created_alerted") and send_telegram(format_new_zone_alert(z)):
                            z["created_alerted"] = True
                        state["zones"].append(z)
                        existing_ids.add(z["id"])
                        print(f"[NEW {z['zone_type']}] {z['symbol']} {tf} {z['direction']} score={z['score']} nested={bool(parent)}")
        except Exception as e:
            print(f"[SCAN] {idx}/{len(symbols)} {sym} -> ERR ({e})")

    approaching_hits, mitigation_hits, entry_hits = check_mitigations(state, market_data)
    save_state(state)

    print(
        f"[DONE] scans_ok={scanned_ok} nse_active={nse_active} "
        f"tracked_zones={len(state['zones'])} "
        f"approaching_hits={approaching_hits} mitigation_hits={mitigation_hits} "
        f"entry_hits={entry_hits}"
    )


if __name__ == "__main__":
    main()
