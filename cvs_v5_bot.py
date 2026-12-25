import os
import sys
import json
import time
import math
import requests
import numpy as np
import pandas as pd

# ================= CONFIG =================
BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TG_CHAT_ID", "").strip()
STATE_FILE = "cvs_v5_state.json"

# (Symbol, Entry Timeframe, Higher Timeframe)
PAIRS = [
    ("ETHUSDT", "15m", "1h"),
    ("BTCUSDT", "15m", "1h"),
    ("SOLUSDT", "1h", "4h"),
]

MIN_SCORE = 8          # A+ Sniper minimum score (out of 10)
MIN_SCORE_GAP = 3      # Long - Short >= 3 (allows L:8 S:5)
MIN_SL_PCT = 0.0035    # 0.35% minimum SL distance
MAX_SL_PCT = 0.0350    # 3.50% maximum SL distance
MIN_LEVERAGE = 3       # Minimum auto leverage
MAX_LEVERAGE = 25      # Maximum auto leverage (capped at 25x)
TARGET_SL_MARGIN_PCT = 20.0  # ~20% margin impact on SL hit (safe from liquidation)
CANDLE_LIMIT = 400

TF_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}


# ================= TELEGRAM =================
def send_telegram(msg: str):
    if not BOT_TOKEN or not CHAT_ID:
        print("[WARN] TG_BOT_TOKEN or TG_CHAT_ID missing.")
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for cid in [x.strip() for x in CHAT_ID.split(",") if x.strip()]:
        try:
            r = requests.post(
                url,
                json={"chat_id": cid, "text": msg, "parse_mode": "HTML"},
                timeout=15,
            )
            if r.status_code == 200:
                print(f"[OK] Telegram alert sent to {cid}")
            else:
                print(f"[ERROR] Telegram ({cid}): {r.text}")
        except Exception as e:
            print(f"[ERROR] Telegram exception ({cid}):", e)


# ================= STATE =================
def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception as e:
            print(f"[WARN] Could not load state: {e}")
    return {}


def save_state(state: dict):
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print(f"[ERROR] Could not save state: {e}")


def get_pair_state(state: dict, key: str) -> dict:
    raw = state.get(key, {})
    if not isinstance(raw, dict):
        raw = {}
    return {
        "pos": int(raw.get("pos", 0)),
        "entry": float(raw.get("entry", 0.0)),
        "sl": float(raw.get("sl", 0.0)),
        "tp1": float(raw.get("tp1", 0.0)),
        "tp2": float(raw.get("tp2", 0.0)),
        "tp3": float(raw.get("tp3", 0.0)),
        "tp1_hit": bool(raw.get("tp1_hit", False)),
        "tp2_hit": bool(raw.get("tp2_hit", False)),
        "last_ts": int(raw.get("last_ts", raw.get("last_bar_time", 0))),
    }


# ================= DATA FETCH (FUTURES FIRST) =================
def _to_df(rows: list, tf: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["ts"] = df["ts"].astype(np.int64)

    # Keep only fully closed candles (non-repainting)
    now_ms = int(time.time() * 1000)
    tf_ms = TF_MS[tf]
    df = df[df["ts"] + tf_ms <= now_ms].reset_index(drop=True)
    return df


def _fetch_binance(url: str, sym: str, tf: str, limit: int) -> pd.DataFrame:
    r = requests.get(
        url,
        params={"symbol": sym, "interval": tf, "limit": limit},
        headers=HEADERS,
        timeout=10,
    )
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    data = r.json()
    if not isinstance(data, list) or len(data) < 220:
        raise RuntimeError("Insufficient bars")
    rows = [
        [int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])]
        for x in data
    ]
    return _to_df(rows, tf)


def _fetch_gate_futures(sym: str, tf: str, limit: int) -> pd.DataFrame:
    contract = sym.replace("USDT", "_USDT")
    url = "https://api.gateio.ws/api/v4/futures/usdt/candlesticks"
    r = requests.get(
        url,
        params={"contract": contract, "interval": tf, "limit": limit},
        headers=HEADERS,
        timeout=10,
    )
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    data = r.json()
    if not isinstance(data, list) or len(data) < 220:
        raise RuntimeError("Insufficient bars")
    rows = [
        [
            int(x["t"]) * 1000,
            float(x["o"]),
            float(x["h"]),
            float(x["l"]),
            float(x["c"]),
            float(x.get("v", 0.0)),
        ]
        for x in data
    ]
    return _to_df(rows, tf)


def _fetch_okx_futures(sym: str, tf: str, limit: int) -> pd.DataFrame:
    inst = sym.replace("USDT", "-USDT-SWAP")
    bar_map = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H", "4h": "4H"}
    bar = bar_map[tf]
    url = "https://www.okx.com/api/v5/market/candles"

    all_rows = []
    after_ts = None
    for _ in range(2):
        params = {"instId": inst, "bar": bar, "limit": "300"}
        if after_ts is not None:
            params["after"] = str(after_ts)
        r = requests.get(url, params=params, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        payload = r.json()
        data = payload.get("data", [])
        if not data:
            break
        for x in data:
            all_rows.append(
                [int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])]
            )
        after_ts = int(data[-1][0])
        if len(all_rows) >= limit:
            break

    if len(all_rows) < 220:
        raise RuntimeError("Insufficient bars")
    return _to_df(all_rows, tf)


def fetch_klines(sym: str, tf: str, limit: int = CANDLE_LIMIT) -> tuple[pd.DataFrame, str]:
    sources = [
        ("BIN-F", lambda: _fetch_binance("https://fapi.binance.com/fapi/v1/klines", sym, tf, limit)),
        ("GATE-F", lambda: _fetch_gate_futures(sym, tf, limit)),
        ("OKX-F", lambda: _fetch_okx_futures(sym, tf, limit)),
        ("SPOT", lambda: _fetch_binance("https://data-api.binance.vision/api/v3/klines", sym, tf, limit)),
    ]
    last_err = None
    for name, fn in sources:
        try:
            df = fn()
            if len(df) >= 220:
                return df, name
        except Exception as e:
            last_err = f"{name}:{e}"
    raise RuntimeError(f"All feeds failed for {sym} {tf} ({last_err})")


# ================= INDICATORS (PANDAS 3.x SAFE) =================
def calc_ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def calc_rma(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(alpha=1.0 / length, adjust=False).mean()


def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    h = df["high"]
    l = df["low"]
    c = df["close"]
    o = df["open"]
    v = df["volume"]
    prev_c = c.shift(1)

    # EMAs
    df["ema20"] = calc_ema(c, 20)
    df["ema50"] = calc_ema(c, 50)
    df["ema200"] = calc_ema(c, 200)

    # True Range & ATR (14)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["tr"] = tr
    df["atr"] = calc_rma(tr, 14)

    # RSI (14)
    delta = c.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = calc_rma(gain, 14)
    avg_loss = calc_rma(loss, 14)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    df["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(100.0)

    # MACD (12, 26, 9)
    macd_line = calc_ema(c, 12) - calc_ema(c, 26)
    macd_sig = calc_ema(macd_line, 9)
    df["macd_hist"] = macd_line - macd_sig

    # ADX (14)
    up_move = h.diff()
    down_move = -l.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index
    )
    tr14 = calc_rma(tr, 14).replace(0.0, np.nan)
    plus_di = 100.0 * calc_rma(plus_dm, 14) / tr14
    minus_di = 100.0 * calc_rma(minus_dm, 14) / tr14
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    df["adx"] = calc_rma(dx, 14)

    # Choppiness Index (14)
    tr_sum = tr.rolling(14).sum()
    hh14 = h.rolling(14).max()
    ll14 = l.rolling(14).min()
    hl_range = (hh14 - ll14).replace(0.0, np.nan)
    ratio = (tr_sum / hl_range).clip(lower=1e-9)
    df["chop"] = (100.0 * np.log10(ratio) / math.log10(14.0)).fillna(50.0)

    # Session VWAP (Daily UTC Anchor)
    tp = (h + l + c) / 3.0
    dates = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.date
    pv_cum = (tp * v).groupby(dates).cumsum()
    v_cum = v.groupby(dates).cumsum().replace(0.0, np.nan)
    df["vwap"] = (pv_cum / v_cum).ffill().fillna(c)

    # Relative Volume
    vol_sma = v.rolling(20).mean().replace(0.0, np.nan)
    df["rel_vol"] = (v / vol_sma).fillna(1.0)

    # Supertrend (10, 3.0)
    atr10 = calc_rma(tr, 10).to_numpy()
    hl2 = ((h + l) / 2.0).to_numpy()
    c_arr = c.to_numpy()
    n = len(df)
    upper = hl2 + 3.0 * atr10
    lower = hl2 - 3.0 * atr10
    st_dir = np.ones(n, dtype=int)
    final_up = upper.copy()
    final_dn = lower.copy()

    for i in range(1, n):
        final_up[i] = upper[i] if (upper[i] < final_up[i - 1] or c_arr[i - 1] > final_up[i - 1]) else final_up[i - 1]
        final_dn[i] = lower[i] if (lower[i] > final_dn[i - 1] or c_arr[i - 1] < final_dn[i - 1]) else final_dn[i - 1]
        if st_dir[i - 1] == -1 and c_arr[i] > final_up[i]:
            st_dir[i] = 1
        elif st_dir[i - 1] == 1 and c_arr[i] < final_dn[i]:
            st_dir[i] = -1
        else:
            st_dir[i] = st_dir[i - 1]

    df["st_dir"] = st_dir
    df["body"] = (c - o).abs()
    df["bar_range"] = (h - l).replace(0.0, np.nan)
    return df


def get_htf_bias(htf_df: pd.DataFrame, htf_tf: str, target_close_ts: int) -> tuple[int, bool, bool]:
    """Returns (htf_bias: 1/-1/0, htf_bull_slope, htf_bear_slope) at target_close_ts."""
    htf_ms = TF_MS[htf_tf]
    valid = htf_df[htf_df["ts"] + htf_ms <= target_close_ts]
    if len(valid) < 5:
        valid = htf_df
    idx = len(valid) - 1
    row = valid.iloc[idx]
    prev = valid.iloc[idx - 1]
    prev2 = valid.iloc[idx - 2]

    bull_slope = (row["ema20"] > prev["ema20"]) and (row["ema20"] > prev2["ema20"])
    bear_slope = (row["ema20"] < prev["ema20"]) and (row["ema20"] < prev2["ema20"])

    if row["close"] > row["ema50"] and row["ema20"] >= row["ema50"]:
        return 1, bull_slope, bear_slope
    if row["close"] < row["ema50"] and row["ema20"] <= row["ema50"]:
        return -1, bull_slope, bear_slope
    return 0, bull_slope, bear_slope


def fmt_price(price: float) -> str:
    if price >= 1000:
        return f"{price:.2f}"
    if price >= 10:
        return f"{price:.3f}"
    return f"{price:.4f}"


def get_leverage(risk_pct: float) -> str:
    """Auto-calculates safe isolated leverage based on SL distance, capped at MAX_LEVERAGE (25x)."""
    raw_lev = int(TARGET_SL_MARGIN_PCT / max(risk_pct, 0.25))
    lev = max(MIN_LEVERAGE, min(raw_lev, MAX_LEVERAGE))
    return f"Isolated {lev}x"


# ================= CORE EVALUATION =================
def evaluate_bar(
    df: pd.DataFrame,
    i: int,
    htf_df: pd.DataFrame,
    htf_tf: str,
    tf: str,
    btc_bias: int,
    is_btc: bool,
) -> dict:
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    prev2 = df.iloc[i - 2]

    c = float(row["close"])
    o = float(row["open"])
    h = float(row["high"])
    l = float(row["low"])
    atr = float(row["atr"])
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])
    vwap = float(row["vwap"])
    adx = float(row["adx"])
    chop = float(row["chop"])
    rsi = float(row["rsi"])
    macd_h = float(row["macd_hist"])
    prev_macd_h = float(prev["macd_hist"])
    rel_vol = float(row["rel_vol"])
    st_dir = int(row["st_dir"])

    bar_close_ts = int(row["ts"]) + TF_MS[tf]
    htf_bias, htf_bull_slope, htf_bear_slope = get_htf_bias(htf_df, htf_tf, bar_close_ts)

    # Pullback check (last 3 bars touched EMA20, EMA50, or VWAP within 0.35 ATR)
    recent = df.iloc[i - 2 : i + 1]
    bull_pullback = bool(
        ((recent["low"] <= recent["ema20"] + 0.35 * recent["atr"]) & (recent["close"] >= recent["ema50"] - 0.5 * recent["atr"])).any()
        or ((recent["low"] <= recent["vwap"] + 0.35 * recent["atr"]) & (c >= vwap)).any()
    )
    bear_pullback = bool(
        ((recent["high"] >= recent["ema20"] - 0.35 * recent["atr"]) & (recent["close"] <= recent["ema50"] + 0.5 * recent["atr"])).any()
        or ((recent["high"] >= recent["vwap"] - 0.35 * recent["atr"]) & (c <= vwap)).any()
    )

    # SMC Confluence: Liquidity Sweep / FVG / Engulfing
    swing_low_5 = float(df["low"].iloc[i - 6 : i - 1].min())
    swing_high_5 = float(df["high"].iloc[i - 6 : i - 1].max())
    bull_sweep = (l < swing_low_5 and c > swing_low_5) or (float(prev["low"]) < swing_low_5 and c > float(prev["high"]))
    bear_sweep = (h > swing_high_5 and c < swing_high_5) or (float(prev["high"]) > swing_high_5 and c < float(prev["low"]))
    bull_fvg = float(df["low"].iloc[i - 1]) > float(df["high"].iloc[i - 3]) or l > float(prev2["high"])
    bear_fvg = float(df["high"].iloc[i - 1]) < float(df["low"].iloc[i - 3]) or h < float(prev2["low"])
    bull_engulf = (c > o) and (float(prev["close"]) < float(prev["open"])) and (c >= float(prev["open"]))
    bear_engulf = (c < o) and (float(prev["close"]) > float(prev["open"])) and (c <= float(prev["open"]))

    bull_smc = bull_sweep or bull_fvg or bull_engulf
    bear_smc = bear_sweep or bear_fvg or bear_engulf

    # Regime
    trending_regime = (adx >= 18.0) and (chop <= 56.0)

    # 10-Point Scoring
    long_score = 0
    if c > ema20 and ema20 > ema50:
        long_score += 1
    if c > ema200:
        long_score += 1
    if st_dir == 1:
        long_score += 1
    if c > vwap:
        long_score += 1
    if htf_bias == 1 or (htf_bull_slope and c > ema50):
        long_score += 1
    if trending_regime:
        long_score += 1
    if rsi > 50.0 and (macd_h > 0.0 or macd_h > prev_macd_h):
        long_score += 1
    if rel_vol >= 1.0 or (c > o and (c - l) > 0.6 * max(h - l, 1e-9)):
        long_score += 1
    if bull_pullback:
        long_score += 1
    if bull_smc:
        long_score += 1

    short_score = 0
    if c < ema20 and ema20 < ema50:
        short_score += 1
    if c < ema200:
        short_score += 1
    if st_dir == -1:
        short_score += 1
    if c < vwap:
        short_score += 1
    if htf_bias == -1 or (htf_bear_slope and c < ema50):
        short_score += 1
    if trending_regime:
        short_score += 1
    if rsi < 50.0 and (macd_h < 0.0 or macd_h < prev_macd_h):
        short_score += 1
    if rel_vol >= 1.0 or (c < o and (h - c) > 0.6 * max(h - l, 1e-9)):
        short_score += 1
    if bear_pullback:
        short_score += 1
    if bear_smc:
        short_score += 1

    # Hard Safety Gates
    bar_rng = max(h - l, 1e-9)
    bull_resume = (c > o) and (c > float(prev["high"]) or ((c - l) / bar_rng >= 0.55 and c > ema20))
    bear_resume = (c < o) and (c < float(prev["low"]) or ((h - c) / bar_rng >= 0.55 and c < ema20))

    # News Shield: check if any of last 3 candles had extreme spike (> 3.2x ATR)
    recent_3 = df.iloc[i - 2 : i + 1]
    spike_hit = bool(((recent_3["high"] - recent_3["low"]) > (3.2 * recent_3["atr"])).any())
    news_safe = not spike_hit

    not_overext_long = (c - ema20) <= (1.85 * atr)
    not_overext_short = (ema20 - c) <= (1.85 * atr)

    rsi_long_ok = 38.0 <= rsi <= 68.0
    rsi_short_ok = 32.0 <= rsi <= 62.0

    btc_long_ok = is_btc or (btc_bias >= 0)
    btc_short_ok = is_btc or (btc_bias <= 0)

    # SL calculation (Swing + ATR blend)
    swing_low_10 = float(df["low"].iloc[i - 10 : i + 1].min())
    swing_high_10 = float(df["high"].iloc[i - 10 : i + 1].max())
    raw_long_sl = min(swing_low_10 - 0.25 * atr, c - 1.5 * atr)
    raw_short_sl = max(swing_high_10 + 0.25 * atr, c + 1.5 * atr)

    long_sl_pct = (c - raw_long_sl) / c
    short_sl_pct = (raw_short_sl - c) / c
    long_sl_ok = MIN_SL_PCT <= long_sl_pct <= MAX_SL_PCT
    short_sl_ok = MIN_SL_PCT <= short_sl_pct <= MAX_SL_PCT

    # Check Long Blocks
    long_blocks = []
    if long_score < MIN_SCORE:
        long_blocks.append(f"score<{MIN_SCORE}")
    if (long_score - short_score) < MIN_SCORE_GAP:
        long_blocks.append("opp_gap")
    if not bull_resume:
        long_blocks.append("no_resume")
    if not bull_pullback:
        long_blocks.append("no_pullback")
    if not rsi_long_ok:
        long_blocks.append(f"rsi({rsi:.1f})")
    if not not_overext_long:
        long_blocks.append("overext")
    if not news_safe:
        long_blocks.append("news_shield")
    if not btc_long_ok:
        long_blocks.append("btc_bear")
    if not long_sl_ok:
        long_blocks.append(f"sl_pct({long_sl_pct*100:.2f}%)")

    # Check Short Blocks
    short_blocks = []
    if short_score < MIN_SCORE:
        short_blocks.append(f"score<{MIN_SCORE}")
    if (short_score - long_score) < MIN_SCORE_GAP:
        short_blocks.append("opp_gap")
    if not bear_resume:
        short_blocks.append("no_resume")
    if not bear_pullback:
        short_blocks.append("no_pullback")
    if not rsi_short_ok:
        short_blocks.append(f"rsi({rsi:.1f})")
    if not not_overext_short:
        short_blocks.append("overext")
    if not news_safe:
        short_blocks.append("news_shield")
    if not btc_short_ok:
        short_blocks.append("btc_bull")
    if not short_sl_ok:
        short_blocks.append(f"sl_pct({short_sl_pct*100:.2f}%)")

    long_signal = len(long_blocks) == 0
    short_signal = len(short_blocks) == 0

    return {
        "ts": int(row["ts"]),
        "close": c,
        "high": h,
        "low": l,
        "adx": adx,
        "chop": chop,
        "rsi": rsi,
        "rel_vol": rel_vol,
        "long_score": long_score,
        "short_score": short_score,
        "long_signal": long_signal,
        "short_signal": short_signal,
        "long_sl": raw_long_sl,
        "short_sl": raw_short_sl,
        "long_blocks": long_blocks,
        "short_blocks": short_blocks,
    }


def manage_active_trade(sym: str, tf: str, st: dict, bar: dict):
    pos = st["pos"]
    if pos == 0:
        return

    h = bar["high"]
    l = bar["low"]
    c = bar["close"]

    if pos == 1:
        # Check SL first (conservative)
        if l <= st["sl"]:
            reason = "BREAKEVEN / TRAIL SL HIT" if st["tp1_hit"] else "STOP LOSS HIT"
            emoji = "🛡️" if st["tp1_hit"] else "🛑"
            send_telegram(
                f"{emoji} <b>{sym} ({tf}) — LONG {reason}</b>\n"
                f"Entry: <code>{fmt_price(st['entry'])}</code>\n"
                f"Exit: <code>{fmt_price(st['sl'])}</code>"
            )
            st["pos"] = 0
            st["tp1_hit"] = False
            st["tp2_hit"] = False
            return

        if h >= st["tp3"]:
            send_telegram(
                f"🏆 <b>{sym} ({tf}) — LONG TP3 HIT (4.0R) — CLOSED</b>\n"
                f"Entry: <code>{fmt_price(st['entry'])}</code> | TP3: <code>{fmt_price(st['tp3'])}</code>"
            )
            st["pos"] = 0
            st["tp1_hit"] = False
            st["tp2_hit"] = False
            return

        if (not st["tp2_hit"]) and h >= st["tp2"]:
            st["tp2_hit"] = True
            st["tp1_hit"] = True
            st["sl"] = st["tp1"]
            send_telegram(
                f"🎯 <b>{sym} ({tf}) — LONG TP2 HIT (2.5R)</b>\n"
                f"Price: <code>{fmt_price(c)}</code>\n"
                f"SL Trailed to TP1: <code>{fmt_price(st['sl'])}</code>"
            )
        elif (not st["tp1_hit"]) and h >= st["tp1"]:
            st["tp1_hit"] = True
            st["sl"] = st["entry"]
            send_telegram(
                f"✅ <b>{sym} ({tf}) — LONG TP1 HIT (1.5R)</b>\n"
                f"Price: <code>{fmt_price(c)}</code>\n"
                f"SL Moved to Breakeven: <code>{fmt_price(st['sl'])}</code>"
            )

    elif pos == -1:
        if h >= st["sl"]:
            reason = "BREAKEVEN / TRAIL SL HIT" if st["tp1_hit"] else "STOP LOSS HIT"
            emoji = "🛡️" if st["tp1_hit"] else "🛑"
            send_telegram(
                f"{emoji} <b>{sym} ({tf}) — SHORT {reason}</b>\n"
                f"Entry: <code>{fmt_price(st['entry'])}</code>\n"
                f"Exit: <code>{fmt_price(st['sl'])}</code>"
            )
            st["pos"] = 0
            st["tp1_hit"] = False
            st["tp2_hit"] = False
            return

        if l <= st["tp3"]:
            send_telegram(
                f"🏆 <b>{sym} ({tf}) — SHORT TP3 HIT (4.0R) — CLOSED</b>\n"
                f"Entry: <code>{fmt_price(st['entry'])}</code> | TP3: <code>{fmt_price(st['tp3'])}</code>"
            )
            st["pos"] = 0
            st["tp1_hit"] = False
            st["tp2_hit"] = False
            return

        if (not st["tp2_hit"]) and l <= st["tp2"]:
            st["tp2_hit"] = True
            st["tp1_hit"] = True
            st["sl"] = st["tp1"]
            send_telegram(
                f"🎯 <b>{sym} ({tf}) — SHORT TP2 HIT (2.5R)</b>\n"
                f"Price: <code>{fmt_price(c)}</code>\n"
                f"SL Trailed to TP1: <code>{fmt_price(st['sl'])}</code>"
            )
        elif (not st["tp1_hit"]) and l <= st["tp1"]:
            st["tp1_hit"] = True
            st["sl"] = st["entry"]
            send_telegram(
                f"✅ <b>{sym} ({tf}) — SHORT TP1 HIT (1.5R)</b>\n"
                f"Price: <code>{fmt_price(c)}</code>\n"
                f"SL Moved to Breakeven: <code>{fmt_price(st['sl'])}</code>"
            )


def open_new_trade(sym: str, tf: str, src: str, st: dict, bar: dict):
    c = bar["close"]

    if bar["long_signal"] and st["pos"] != 1:
        sl = bar["long_sl"]
        risk = c - sl
        tp1 = c + 1.5 * risk
        tp2 = c + 2.5 * risk
        tp3 = c + 4.0 * risk
        risk_pct = (risk / c) * 100.0
        lev_text = get_leverage(risk_pct)

        st.update({
            "pos": 1,
            "entry": c,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "tp3": tp3,
            "tp1_hit": False,
            "tp2_hit": False,
        })
        send_telegram(
            f"🟢 <b>CVS PRO v5 — BUY A+ SNIPER ({bar['long_score']}/10)</b>\n"
            f"Pair: <b>{sym}</b> ({tf}) | Feed: <code>{src}</code>\n"
            f"⚡ Leverage: <b>{lev_text}</b>\n\n"
            f"📍 Entry: <code>{fmt_price(c)}</code>\n"
            f"🛑 SL: <code>{fmt_price(sl)}</code> ({risk_pct:.2f}%)\n"
            f"🎯 TP1 (1.5R): <code>{fmt_price(tp1)}</code>\n"
            f"🎯 TP2 (2.5R): <code>{fmt_price(tp2)}</code>\n"
            f"🎯 TP3 (4.0R): <code>{fmt_price(tp3)}</code>\n\n"
            f"📊 ADX: {bar['adx']:.1f} | CHOP: {bar['chop']:.1f} | RSI: {bar['rsi']:.1f} | Vol: {bar['rel_vol']:.2f}x"
        )

    elif bar["short_signal"] and st["pos"] != -1:
        sl = bar["short_sl"]
        risk = sl - c
        tp1 = c - 1.5 * risk
        tp2 = c - 2.5 * risk
        tp3 = c - 4.0 * risk
        risk_pct = (risk / c) * 100.0
        lev_text = get_leverage(risk_pct)

        st.update({
            "pos": -1,
            "entry": c,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "tp3": tp3,
            "tp1_hit": False,
            "tp2_hit": False,
        })
        send_telegram(
            f"🔴 <b>CVS PRO v5 — SELL A+ SNIPER ({bar['short_score']}/10)</b>\n"
            f"Pair: <b>{sym}</b> ({tf}) | Feed: <code>{src}</code>\n"
            f"⚡ Leverage: <b>{lev_text}</b>\n\n"
            f"📍 Entry: <code>{fmt_price(c)}</code>\n"
            f"🛑 SL: <code>{fmt_price(sl)}</code> ({risk_pct:.2f}%)\n"
            f"🎯 TP1 (1.5R): <code>{fmt_price(tp1)}</code>\n"
            f"🎯 TP2 (2.5R): <code>{fmt_price(tp2)}</code>\n"
            f"🎯 TP3 (4.0R): <code>{fmt_price(tp3)}</code>\n\n"
            f"📊 ADX: {bar['adx']:.1f} | CHOP: {bar['chop']:.1f} | RSI: {bar['rsi']:.1f} | Vol: {bar['rel_vol']:.2f}x"
        )


def analyze_pair(sym: str, tf: str, htf: str, state: dict, btc_bias: int) -> str:
    df, src = fetch_klines(sym, tf, CANDLE_LIMIT)
    htf_df, _ = fetch_klines(sym, htf, CANDLE_LIMIT)

    df = calc_indicators(df)
    htf_df = calc_indicators(htf_df)

    key = f"{sym}_{tf}"
    st = get_pair_state(state, key)
    last_ts = st["last_ts"]

    latest_ts = int(df["ts"].iloc[-1])
    latest_close = float(df["close"].iloc[-1])

    if last_ts >= latest_ts:
        state[key] = st
        line = f"{sym} ({tf}) [{src}]: {fmt_price(latest_close)} (Already checked | Pos:{st['pos']})"
        print(line)
        return line

    # Catch-up scan: check up to last 3 missed closed candles so nothing is skipped
    if last_ts == 0:
        indices = [len(df) - 1]
    else:
        new_idxs = df.index[df["ts"] > last_ts].tolist()
        indices = new_idxs[-3:] if new_idxs else [len(df) - 1]

    last_bar = None
    for idx in indices:
        if idx < 205:
            continue
        bar = evaluate_bar(df, idx, htf_df, htf, tf, btc_bias, is_btc=(sym == "BTCUSDT"))
        manage_active_trade(sym, tf, st, bar)
        open_new_trade(sym, tf, src, st, bar)
        st["last_ts"] = bar["ts"]
        last_bar = bar

    state[key] = st

    if last_bar is None:
        line = f"{sym} ({tf}) [{src}]: {fmt_price(latest_close)} (Warming up)"
        print(line)
        return line

    block_note = ""
    if st["pos"] == 0:
        if last_bar["long_score"] >= 7:
            block_note = f" | L-Block: {','.join(last_bar['long_blocks'])}"
        elif last_bar["short_score"] >= 7:
            block_note = f" | S-Block: {','.join(last_bar['short_blocks'])}"

    line = (
        f"{sym} ({tf}) [{src}]: {fmt_price(last_bar['close'])} | "
        f"Score L:{last_bar['long_score']} S:{last_bar['short_score']} | "
        f"Pos:{st['pos']}{block_note}"
    )
    print(line)
    return line


def get_btc_macro_bias() -> int:
    try:
        btc_1h, _ = fetch_klines("BTCUSDT", "1h", 260)
        btc_1h = calc_indicators(btc_1h)
        row = btc_1h.iloc[-1]
        if row["close"] > row["ema50"]:
            return 1
        if row["close"] < row["ema50"]:
            return -1
        return 0
    except Exception as e:
        print(f"[WARN] BTC macro filter fallback neutral: {e}")
        return 0


def run_once() -> list:
    state = load_state()
    btc_bias = get_btc_macro_bias()
    summary = []
    for sym, tf, htf in PAIRS:
        try:
            summary.append(analyze_pair(sym, tf, htf, state, btc_bias))
        except Exception as e:
            err = f"[ERROR] {sym} {tf}: {e}"
            print(err)
            summary.append(err)
    save_state(state)
    return summary


if __name__ == "__main__":
    if "--once" in sys.argv:
        run_once()
    else:
        print("CVS PRO v5 Telegram Bot started (checking every 60s)...")
        while True:
            run_once()
            time.sleep(60)
