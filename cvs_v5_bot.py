import os
import sys
import json
import time
import requests
import numpy as np
import pandas as pd

# ============================================================
# 1. TELEGRAM CONFIGURATION (READS FROM GITHUB SECRETS)
# ============================================================
BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "")
CHAT_ID = os.getenv("TG_CHAT_ID", "")

# Verified CVS PRO v5 Winning Pairs: (Symbol, Chart TF, Auto HTF)
PAIRS = [
    ("ETHUSDT", "15m", "1h"),
    ("BTCUSDT", "15m", "1h"),
    ("SOLUSDT", "1h", "4h"),
]

STATE_FILE = "cvs_v5_state.json"


# ============================================================
# 2. TELEGRAM & BINANCE PUBLIC DATA HELPERS
# ============================================================
def send_telegram(msg: str):
    if not BOT_TOKEN or not CHAT_ID:
        print("[WARN] TG_BOT_TOKEN or TG_CHAT_ID missing.")
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=15)
        if r.status_code == 200:
            print("[OK] Telegram message sent!")
        else:
            print("[ERROR] Telegram:", r.text)
    except Exception as e:
        print("[ERROR] Telegram exception:", e)


def fetch_klines(symbol: str, interval: str, limit: int = 400) -> pd.DataFrame:
    endpoints = [
        "https://fapi.binance.com/fapi/v1/klines",
        "https://data-api.binance.vision/api/v3/klines",
        "https://api.binance.com/api/v3/klines",
    ]
    data = None
    for url in endpoints:
        try:
            r = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=15)
            if r.status_code == 200:
                data = r.json()
                break
        except Exception:
            continue

    if not data:
        raise RuntimeError(f"Data fetch failed for {symbol} {interval}")

    df = pd.DataFrame(data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype("int64")

    # Last running (unclosed) candle hata do -> 100% Non-Repainting
    return df.iloc[:-1].reset_index(drop=True)


# ============================================================
# 3. TECHNICAL INDICATORS (PANDAS 3.x SAFE)
# ============================================================
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def calc_tr(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([
        df["high"] - df["low"],
        (df["high"] - pc).abs(),
        (df["low"] - pc).abs()
    ], axis=1).max(axis=1)


def calc_rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = rma(delta.clip(lower=0), n)
    loss = rma((-delta).clip(lower=0), n)
    rs = gain / loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)


def calc_dmi(df: pd.DataFrame, n: int = 14):
    tr = calc_tr(df)
    atr_val = rma(tr, n).replace(0, np.nan)
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    di_plus = 100.0 * rma(plus_dm, n) / atr_val
    di_minus = 100.0 * rma(minus_dm, n) / atr_val
    dx = 100.0 * (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan)
    adx = rma(dx.fillna(0.0), n)
    return di_plus.fillna(0.0), di_minus.fillna(0.0), adx.fillna(0.0)


def calc_supertrend(df: pd.DataFrame, factor: float = 3.0, period: int = 10) -> pd.Series:
    hl2 = (df["high"] + df["low"]) / 2.0
    atr_st = rma(calc_tr(df), period)
    upper = (hl2 + factor * atr_st).to_numpy(copy=True)
    lower = (hl2 - factor * atr_st).to_numpy(copy=True)
    close = df["close"].to_numpy(copy=True)
    direction = np.ones(len(df))

    for i in range(1, len(df)):
        if not (lower[i] > lower[i - 1] or close[i - 1] < lower[i - 1]):
            lower[i] = lower[i - 1]
        if not (upper[i] < upper[i - 1] or close[i - 1] > upper[i - 1]):
            upper[i] = upper[i - 1]

        if direction[i - 1] == 1:
            direction[i] = -1 if close[i] > upper[i] else 1
        else:
            direction[i] = 1 if close[i] < lower[i] else -1
    return pd.Series(direction, index=df.index)


def calc_daily_vwap(df: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.date
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    cum_pv = pv.groupby(dates).cumsum()
    cum_v = df["volume"].groupby(dates).cumsum().replace(0, np.nan)
    return cum_pv / cum_v


def fmt_px(px: float) -> str:
    if px >= 1000:
        return f"{px:.2f}"
    if px >= 10:
        return f"{px:.3f}"
    return f"{px:.4f}"


# ============================================================
# 4. CVS PRO v5 CORE EVALUATION ENGINE
# ============================================================
def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_state(state: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def analyze_pair(symbol: str, tf: str, htf: str, state: dict) -> str:
    key = f"{symbol}_{tf}"
    df = fetch_klines(symbol, tf, limit=400)
    htf_df = fetch_klines(symbol, htf, limit=260)
    day_df = fetch_klines(symbol, "1d", limit=10)
    btc_df = htf_df if "BTC" in symbol else fetch_klines("BTCUSDT", htf, limit=120)

    last_ts = int(df["open_time"].iloc[-1])
    c_latest = float(df["close"].iloc[-1])
    st = state.get(key, {"last_ts": 0, "posDir": 0, "cooldown_left": 0})
    if st.get("last_ts") == last_ts:
        msg = f"{symbol} ({tf}): {fmt_px(c_latest)} (Already checked)"
        print(msg)
        return msg

    # --- HTF Slope & BTC Correlation ---
    htf_ema50 = ema(htf_df["close"], 50)
    htf_ema200 = ema(htf_df["close"], 200)
    htf_close = htf_df["close"].iloc[-1]
    htf_e50 = htf_ema50.iloc[-1]
    htf_e50_prev = htf_ema50.iloc[-4]
    htf_e200 = htf_ema200.iloc[-1]

    htf_bull = htf_close > htf_e50 and htf_e50 >= htf_e50_prev
    htf_bear = htf_close < htf_e50 and htf_e50 <= htf_e50_prev
    htf_strong_bull = htf_bull and htf_e50 > htf_e200
    htf_strong_bear = htf_bear and htf_e50 < htf_e200

    btc_e50 = ema(btc_df["close"], 50).iloc[-1]
    btc_bull_ok = ("BTC" in symbol) or (btc_df["close"].iloc[-1] > btc_e50)
    btc_bear_ok = ("BTC" in symbol) or (btc_df["close"].iloc[-1] < btc_e50)

    prev_day_high = day_df["high"].iloc[-1]
    prev_day_low = day_df["low"].iloc[-1]

    # --- Chart Indicators ---
    ema20 = ema(df["close"], 20)
    ema50 = ema(df["close"], 50)
    ema200 = ema(df["close"], 200)
    tr = calc_tr(df)
    atr = rma(tr, 14)
    rsi = calc_rsi(df["close"], 14)
    macd_line = ema(df["close"], 12) - ema(df["close"], 26)
    macd_hist = macd_line - ema(macd_line, 9)
    di_plus, di_minus, adx = calc_dmi(df, 14)
    st_dir = calc_supertrend(df, 3.0, 10)
    vwap = calc_daily_vwap(df).fillna(ema50)

    vol_avg = df["volume"].rolling(20).mean()
    rel_vol = (df["volume"] / vol_avg.replace(0, np.nan)).fillna(1.0)

    atr_sum = tr.rolling(14).sum()
    chop_rng = (df["high"].rolling(14).max() - df["low"].rolling(14).min()).replace(0, np.nan)
    chop = (100.0 * np.log10(atr_sum / chop_rng) / np.log10(14.0)).fillna(50.0)

    bb_dev = df["close"].rolling(20).std(ddof=0) * 2.0
    kc_rng = rma(tr, 20) * 1.5
    in_squeeze = bb_dev < kc_rng
    squeeze_fire = bool(in_squeeze.iloc[-2] and not in_squeeze.iloc[-1])

    # --- Active Trade Management ---
    c = float(df["close"].iloc[-1])
    h = float(df["high"].iloc[-1])
    l = float(df["low"].iloc[-1])
    o = float(df["open"].iloc[-1])
    cur_atr = float(atr.iloc[-1])
    fee_buf = (0.05 * 2.5) / 100.0

    if st["posDir"] == 1:
        if l <= st["slPx"]:
            send_telegram(f"🔴 <b>CVS v5 LONG CLOSED</b> | {symbol} ({tf})\nExit: <code>{fmt_px(st['slPx'])}</code>")
            st["posDir"] = 0
            st["cooldown_left"] = 4
        else:
            if not st["hitTP1"] and h >= st["tp1Px"]:
                st["hitTP1"] = True
                st["slPx"] = max(st["slPx"], st["entryPx"] * (1.0 + fee_buf))
                send_telegram(f"🟢 <b>CVS v5 LONG TP1 HIT</b> | {symbol} ({tf})\n40% Book karo | SL Breakeven: <code>{fmt_px(st['slPx'])}</code>")
            if st["hitTP1"] and not st["hitTP2"] and h >= st["tp2Px"]:
                st["hitTP2"] = True
                st["slPx"] = max(st["slPx"], st["entryPx"] + st["stopDist"])
                send_telegram(f"🟢 <b>CVS v5 LONG TP2 HIT</b> | {symbol} ({tf})\n30% aur Book karo | SL Lock +1R: <code>{fmt_px(st['slPx'])}</code>")
            if h >= st["tp3Px"]:
                send_telegram(f"🏆 <b>CVS v5 LONG TP3 FULL TARGET</b> | {symbol} ({tf})\nTarget: <code>{fmt_px(st['tp3Px'])}</code>")
                st["posDir"] = 0
                st["cooldown_left"] = 4
            elif st["hitTP2"]:
                st["slPx"] = max(st["slPx"], c - cur_atr * 2.2)

    elif st["posDir"] == -1:
        if h >= st["slPx"]:
            send_telegram(f"🔴 <b>CVS v5 SHORT CLOSED</b> | {symbol} ({tf})\nExit: <code>{fmt_px(st['slPx'])}</code>")
            st["posDir"] = 0
            st["cooldown_left"] = 4
        else:
            if not st["hitTP1"] and l <= st["tp1Px"]:
                st["hitTP1"] = True
                st["slPx"] = min(st["slPx"], st["entryPx"] * (1.0 - fee_buf))
                send_telegram(f"🟢 <b>CVS v5 SHORT TP1 HIT</b> | {symbol} ({tf})\n40% Book karo | SL Breakeven: <code>{fmt_px(st['slPx'])}</code>")
            if st["hitTP1"] and not st["hitTP2"] and l <= st["tp2Px"]:
                st["hitTP2"] = True
                st["slPx"] = min(st["slPx"], st["entryPx"] - st["stopDist"])
                send_telegram(f"🟢 <b>CVS v5 SHORT TP2 HIT</b> | {symbol} ({tf})\n30% aur Book karo | SL Lock +1R: <code>{fmt_px(st['slPx'])}</code>")
            if l <= st["tp3Px"]:
                send_telegram(f"🏆 <b>CVS v5 SHORT TP3 FULL TARGET</b> | {symbol} ({tf})\nTarget: <code>{fmt_px(st['tp3Px'])}</code>")
                st["posDir"] = 0
                st["cooldown_left"] = 4
            elif st["hitTP2"]:
                st["slPx"] = min(st["slPx"], c + cur_atr * 2.2)

    elif st.get("cooldown_left", 0) > 0:
        st["cooldown_left"] -= 1

    # --- SMC, Pivots, OB, FVG, Divergence, News Shield ---
    swing_high = swing_low = np.nan
    bull_ob_top = bull_ob_bot = bear_ob_top = bear_ob_bot = np.nan
    bull_fvg_top = bull_fvg_bot = bear_fvg_top = bear_fvg_bot = np.nan
    prev_p_low = prev_r_low = prev_p_high = prev_r_high = np.nan
    last_bull_div = last_bear_div = last_spike = -999

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    atrs = atr.to_numpy()
    rvols = rel_vol.to_numpy()
    rsis = rsi.to_numpy()
    n_bars = len(df)
    plen = 5

    for idx in range(10, n_bars):
        cr = highs[idx] - lows[idx]
        cb = abs(closes[idx] - opens[idx])
        if atrs[idx] > 0 and (cr > atrs[idx] * 3.0 or rvols[idx] > 4.5):
            last_spike = idx

        p_idx = idx - plen
        if p_idx >= plen:
            win_h = highs[p_idx - plen : p_idx + plen + 1]
            win_l = lows[p_idx - plen : p_idx + plen + 1]
            if highs[p_idx] == np.max(win_h):
                swing_high = highs[p_idx]
                if not np.isnan(prev_p_high) and swing_high > prev_p_high and rsis[p_idx] < prev_r_high:
                    last_bear_div = idx
                prev_p_high, prev_r_high = swing_high, rsis[p_idx]
            if lows[p_idx] == np.min(win_l):
                swing_low = lows[p_idx]
                if not np.isnan(prev_p_low) and swing_low < prev_p_low and rsis[p_idx] > prev_r_low:
                    last_bull_div = idx
                prev_p_low, prev_r_low = swing_low, rsis[p_idx]

        vol_ok = rvols[idx] >= 1.05
        if closes[idx] > opens[idx] and cb > atrs[idx] * 1.2 and vol_ok:
            for k in (1, 2, 3):
                if closes[idx - k] < opens[idx - k]:
                    bull_ob_top, bull_ob_bot = highs[idx - k], lows[idx - k]
                    break
        if closes[idx] < opens[idx] and cb > atrs[idx] * 1.2 and vol_ok:
            for k in (1, 2, 3):
                if closes[idx - k] > opens[idx - k]:
                    bear_ob_top, bear_ob_bot = highs[idx - k], lows[idx - k]
                    break
        if not np.isnan(bull_ob_bot) and closes[idx] < bull_ob_bot:
            bull_ob_top = bull_ob_bot = np.nan
        if not np.isnan(bear_ob_top) and closes[idx] > bear_ob_top:
            bear_ob_top = bear_ob_bot = np.nan

        if lows[idx] > highs[idx - 2] and (lows[idx] - highs[idx - 2]) > atrs[idx] * 0.25:
            bull_fvg_top, bull_fvg_bot = lows[idx], highs[idx - 2]
        if highs[idx] < lows[idx - 2] and (lows[idx - 2] - highs[idx]) > atrs[idx] * 0.25:
            bear_fvg_top, bear_fvg_bot = lows[idx - 2], highs[idx]
        if not np.isnan(bull_fvg_bot) and closes[idx] < bull_fvg_bot:
            bull_fvg_top = bull_fvg_bot = np.nan
        if not np.isnan(bear_fvg_top) and closes[idx] > bear_fvg_top:
            bear_fvg_top = bear_fvg_bot = np.nan

    # --- 10-Point A+ Sniper Scoring (>= 8/10) ---
    i = n_bars - 1
    news_safe = (i - last_spike) > 6
    not_choppy = chop.iloc[i] <= 56.0
    not_overext = (abs(c - ema20.iloc[i]) / cur_atr) <= 1.6 if cur_atr > 0 else False

    st_bull = st_dir.iloc[i] < 0
    st_bear = st_dir.iloc[i] > 0
    trend_bull = ema20.iloc[i] > ema50.iloc[i] and (c > ema200.iloc[i] or st_bull)
    trend_bear = ema20.iloc[i] < ema50.iloc[i] and (c < ema200.iloc[i] or st_bear)

    is_trending = adx.iloc[i] >= 18.0
    regime_bull = is_trending and di_plus.iloc[i] > di_minus.iloc[i]
    regime_bear = is_trending and di_minus.iloc[i] > di_plus.iloc[i]

    rsi_bull = 40.0 <= rsi.iloc[i] <= 64.0
    rsi_bear = 36.0 <= rsi.iloc[i] <= 60.0
    mom_bull = macd_hist.iloc[i] >= macd_hist.iloc[i - 1] or rsi.iloc[i] > rsi.iloc[i - 1]
    mom_bear = macd_hist.iloc[i] <= macd_hist.iloc[i - 1] or rsi.iloc[i] < rsi.iloc[i - 1]

    c_rng = h - l
    buy_press = (c - l) / c_rng if c_rng > 0 else 0.5
    sell_press = (h - c) / c_rng if c_rng > 0 else 0.5
    vol_ok_now = rel_vol.iloc[i] >= 1.05
    bull_flow = vol_ok_now and buy_press >= 0.55
    bear_flow = vol_ok_now and sell_press >= 0.55

    sweep_bull = (not np.isnan(swing_low)) and l < swing_low and c > swing_low and c > o
    sweep_bear = (not np.isnan(swing_high)) and h > swing_high and c < swing_high and c < o
    pdl_sweep = l < prev_day_low and c > prev_day_low and c > o
    pdh_sweep = h > prev_day_high and c < prev_day_high and c < o

    rng_h20 = df["high"].iloc[-21:-1].max()
    rng_l20 = df["low"].iloc[-21:-1].min()
    wyckoff_spring = l < rng_l20 and c > rng_l20 and c > o and vol_ok_now
    wyckoff_upth = h > rng_h20 and c < rng_h20 and c < o and vol_ok_now

    in_bull_ob = (not np.isnan(bull_ob_top)) and l <= bull_ob_top and c >= bull_ob_bot
    in_bear_ob = (not np.isnan(bear_ob_top)) and h >= bear_ob_bot and c <= bear_ob_top
    in_bull_fvg = (not np.isnan(bull_fvg_top)) and l <= bull_fvg_top and c >= bull_fvg_bot
    in_bear_fvg = (not np.isnan(bear_fvg_top)) and h >= bear_fvg_bot and c <= bear_fvg_top

    eq = (swing_high + swing_low) * 0.5 if (not np.isnan(swing_high) and not np.isnan(swing_low)) else np.nan
    in_discount = (not np.isnan(eq)) and c <= eq
    in_premium = (not np.isnan(eq)) and c >= eq
    recent_b_div = (i - last_bull_div) <= 10
    recent_s_div = (i - last_bear_div) <= 10

    had_red_dip = any(closes[i - k] < opens[i - k] for k in (1, 2, 3))
    had_green_rally = any(closes[i - k] > opens[i - k] for k in (1, 2, 3))
    touch_l = (l <= ema20.iloc[i]) or (lows[i - 1] <= ema20.iloc[i - 1]) or (l <= ema50.iloc[i]) or (l <= vwap.iloc[i])
    touch_s = (h >= ema20.iloc[i]) or (highs[i - 1] >= ema20.iloc[i - 1]) or (h >= ema50.iloc[i]) or (h >= vwap.iloc[i])

    smc_l = in_bull_ob or in_bull_fvg or sweep_bull or pdl_sweep or wyckoff_spring
    smc_s = in_bear_ob or in_bear_fvg or sweep_bear or pdh_sweep or wyckoff_upth
    pb_l = (touch_l and had_red_dip) or smc_l
    pb_s = (touch_s and had_green_rally) or smc_s

    bull_engulf = c > o and closes[i - 1] < opens[i - 1] and c >= opens[i - 1] and o <= closes[i - 1]
    bear_engulf = c < o and closes[i - 1] > opens[i - 1] and c <= opens[i - 1] and o >= closes[i - 1]
    bull_resume = (c > o and c > highs[i - 1] and c > ema20.iloc[i] and buy_press >= 0.55) or bull_engulf or sweep_bull or pdl_sweep or wyckoff_spring
    bear_resume = (c < o and c < lows[i - 1] and c < ema20.iloc[i] and sell_press >= 0.55) or bear_engulf or sweep_bear or pdh_sweep or wyckoff_upth

    long_score = (
        (2 if htf_strong_bull else 1 if htf_bull else 0)
        + int(trend_bull) + int(c > vwap.iloc[i]) + int(regime_bull and not_choppy)
        + int(rsi_bull and mom_bull) + int(bull_flow) + int(pb_l) + int(smc_l)
        + int(in_discount or recent_b_div or squeeze_fire)
    )
    short_score = (
        (2 if htf_strong_bear else 1 if htf_bear else 0)
        + int(trend_bear) + int(c < vwap.iloc[i]) + int(regime_bear and not_choppy)
        + int(rsi_bear and mom_bear) + int(bear_flow) + int(pb_s) + int(smc_s)
        + int(in_premium or recent_s_div or squeeze_fire)
    )

    # --- Wick-Proof 10-Bar Swing SL & Signal Trigger ---
    base_stop = cur_atr * 2.0
    sw_l = float(df["low"].iloc[-10:].min()) - cur_atr * 0.45
    sw_h = float(df["high"].iloc[-10:].max()) + cur_atr * 0.45
    stop_l = max(base_stop, min(c - sw_l, cur_atr * 3.2))
    stop_s = max(base_stop, min(sw_h - c, cur_atr * 3.2))

    stop_pct_l = (stop_l / c) * 100.0
    stop_pct_s = (stop_s / c) * 100.0
    valid_l = 0.40 <= stop_pct_l <= 4.50
    valid_s = 0.40 <= stop_pct_s <= 4.50

    cd_ok = st.get("cooldown_left", 0) == 0
    new_long = st["posDir"] == 0 and cd_ok and news_safe and valid_l and htf_bull and btc_bull_ok and trend_bull and not_choppy and not_overext and rsi_bull and pb_l and bull_resume and long_score >= 8
    new_short = st["posDir"] == 0 and (not new_long) and cd_ok and news_safe and valid_s and htf_bear and btc_bear_ok and trend_bear and not_choppy and not_overext and rsi_bear and pb_s and bear_resume and short_score >= 8

    if new_long:
        sl, tp1, tp2, tp3 = c - stop_l, c + stop_l * 1.5, c + stop_l * 2.5, c + stop_l * 4.0
        grade = "A++ ULTRA" if long_score >= 9 else "A+ SNIPER"
        st.update({"posDir": 1, "entryPx": c, "stopDist": stop_l, "slPx": sl, "tp1Px": tp1, "tp2Px": tp2, "tp3Px": tp3, "hitTP1": False, "hitTP2": False})
        send_telegram(
            f"🚀 <b>CVS v5 BUY [{grade}]</b>\n"
            f"Coin: <b>{symbol}.P</b> ({tf} | HTF {htf})\n"
            f"Score: <b>{long_score}/10</b>\n"
            f"Entry: <code>{fmt_px(c)}</code>\n"
            f"SL: <code>{fmt_px(sl)}</code> ({stop_pct_l:.2f}%)\n"
            f"TP1 (40% + BE): <code>{fmt_px(tp1)}</code>\n"
            f"TP2 (30% + 1R): <code>{fmt_px(tp2)}</code>\n"
            f"TP3 (30% Run): <code>{fmt_px(tp3)}</code>"
        )
    elif new_short:
        sl, tp1, tp2, tp3 = c + stop_s, c - stop_s * 1.5, c - stop_s * 2.5, c - stop_s * 4.0
        grade = "A++ ULTRA" if short_score >= 9 else "A+ SNIPER"
        st.update({"posDir": -1, "entryPx": c, "stopDist": stop_s, "slPx": sl, "tp1Px": tp1, "tp2Px": tp2, "tp3Px": tp3, "hitTP1": False, "hitTP2": False})
        send_telegram(
            f"🔻 <b>CVS v5 SELL [{grade}]</b>\n"
            f"Coin: <b>{symbol}.P</b> ({tf} | HTF {htf})\n"
            f"Score: <b>{short_score}/10</b>\n"
            f"Entry: <code>{fmt_px(c)}</code>\n"
            f"SL: <code>{fmt_px(sl)}</code> ({stop_pct_s:.2f}%)\n"
            f"TP1 (40% + BE): <code>{fmt_px(tp1)}</code>\n"
            f"TP2 (30% + 1R): <code>{fmt_px(tp2)}</code>\n"
            f"TP3 (30% Run): <code>{fmt_px(tp3)}</code>"
        )

    st["last_ts"] = last_ts
    state[key] = st
    summary_line = f"{symbol} ({tf}): {fmt_px(c)} | Score L:{long_score} S:{short_score} | Pos:{st['posDir']}"
    print(summary_line)
    return summary_line


def run_once():
    state = load_state()
    summary = []
    for sym, tf, htf in PAIRS:
        try:
            summary.append(analyze_pair(sym, tf, htf, state))
        except Exception as e:
            err = f"[ERROR] {sym} {tf}: {e}"
            print(err)
            summary.append(err)
    save_state(state)
    return summary


if __name__ == "__main__":
    if "--once" in sys.argv:
        summary = run_once()
        if os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":
            send_telegram("✅ <b>CVS PRO v5 Cloud Bot Active (24/7)</b>\n\n" + "\n".join(summary))
    else:
        print("CVS PRO v5 Telegram Bot started (checking every 60s)...")
        send_telegram("✅ <b>CVS PRO v5 Bot Online</b>\nTracking: ETH (15m), BTC (15m), SOL (1h)")
        while True:
            run_once()
            time.sleep(60)
