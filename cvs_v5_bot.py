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

# Exact Pine Script v6 Default Settings (A+ Sniper Only | Auto Preset)
SIGNAL_MODE = "A+ Sniper Only"
ALLOW_LONG = True
ALLOW_SHORT = True
USE_BTC_FILTER = True
EMA_FAST_LEN = 20
EMA_MID_LEN = 50
EMA_SLOW_LEN = 200
ST_FACTOR = 3.0
ST_PERIOD = 10
ADX_LEN = 14
MAX_EXTEND_ATR = 1.6
PIVOT_LEN = 5
RSI_LEN = 14
MIN_REL_VOL = 1.05
MIN_PRESSURE = 0.55
USE_NEWS_SHIELD = True
NEWS_ATR_MULT = 3.0
NEWS_VOL_MULT = 4.5
NEWS_COOLDOWN = 6
ATR_LEN = 14
USE_SWING_SL = True
FEE_PCT = 0.05
USE_BREAKEVEN = True
USE_TRAILING = True
TRAIL_ATR_MULT = 2.2

# Leverage & Alert Settings (Safe 10X cap -> change to 25 & 20.0 if you want higher risk)
MIN_LEVERAGE = 3
MAX_LEVERAGE = 10
TARGET_SL_MARGIN_PCT = 10.0
SEND_AUDIT_MSG = True        # Cornix-safe Setup Audit explanation message after every signal
SEND_EXIT_ALERTS = False     # False = Cornix handles TP/SL updates cleanly

# Deep history for exact EMA200, OB, FVG, Swing & Active Trade convergence
CANDLE_LIMIT = 1500
HTF_LIMIT = 1000
DAILY_LIMIT = 60

TF_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}


# ================= PRESETS (EXACT PINE SECTION 2) =================
def get_style_presets(tf: str) -> dict:
    chart_sec = TF_MS[tf] // 1000
    eff_style = "Scalping" if chart_sec <= 300 else ("Intraday" if chart_sec <= 3600 else "Swing")
    return {
        "style": eff_style,
        "atr_mult": 1.8 if eff_style == "Scalping" else (2.0 if eff_style == "Intraday" else 2.2),
        "min_stop": 0.25 if eff_style == "Scalping" else (0.40 if eff_style == "Intraday" else 0.90),
        "max_stop": 2.50 if eff_style == "Scalping" else (4.50 if eff_style == "Intraday" else 8.00),
        "tp1_r": 1.3 if eff_style == "Scalping" else (1.5 if eff_style == "Intraday" else 1.6),
        "tp2_r": 2.2 if eff_style == "Scalping" else (2.5 if eff_style == "Intraday" else 2.8),
        "tp3_r": 3.5 if eff_style == "Scalping" else (4.0 if eff_style == "Intraday" else 4.5),
        "cooldown": 3 if eff_style == "Scalping" else (4 if eff_style == "Intraday" else 3),
        "adx_min": 20.0 if eff_style == "Scalping" else (18.0 if eff_style == "Intraday" else 16.0),
        "max_chop": 54.0 if eff_style == "Scalping" else (56.0 if eff_style == "Intraday" else 58.0),
        "min_score": 8 if SIGNAL_MODE == "A+ Sniper Only" else (7 if SIGNAL_MODE == "High Accuracy" else 6),
    }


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
                print(f"[OK] Telegram sent to {cid}")
            else:
                print(f"[ERROR] Telegram ({cid}): {r.text}")
        except Exception as e:
            print(f"[ERROR] Telegram exception ({cid}): {e}")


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


# ================= DATA FETCH (BINANCE ECOSYSTEM FIRST, NO GATE-F) =================
def _to_df(rows: list, tf: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["ts"] = df["ts"].astype(np.int64)

    # Keep only fully closed candles (exact Pine barstate.isconfirmed)
    now_ms = int(time.time() * 1000)
    tf_ms = TF_MS[tf]
    df = df[df["ts"] + tf_ms <= now_ms].reset_index(drop=True)
    return df


def _fetch_binance_paged(url: str, sym: str, tf: str, limit: int, min_bars: int) -> pd.DataFrame:
    all_rows = []
    end_time = None
    remaining = limit

    while remaining > 0:
        batch = min(1000, remaining)
        params = {"symbol": sym, "interval": tf, "limit": batch}
        if end_time is not None:
            params["endTime"] = end_time

        r = requests.get(url, params=params, headers=HEADERS, timeout=12)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        data = r.json()
        if not isinstance(data, list) or not data:
            break

        for x in data:
            all_rows.append(
                [int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])]
            )

        oldest_ts = int(data[0][0])
        end_time = oldest_ts - 1
        remaining -= len(data)
        if len(data) < batch:
            break

    df = _to_df(all_rows, tf)
    if len(df) < min_bars:
        raise RuntimeError(f"Insufficient bars ({len(df)} < {min_bars})")
    return df.tail(limit).reset_index(drop=True)


def _fetch_okx_futures(sym: str, tf: str, limit: int, min_bars: int) -> pd.DataFrame:
    inst = sym.replace("USDT", "-USDT-SWAP")
    bar_map = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H", "4h": "4H", "1d": "1Dutc"}
    bar = bar_map[tf]
    url = "https://www.okx.com/api/v5/market/candles"

    all_rows = []
    after_ts = None
    pages = max(1, math.ceil(limit / 280))
    for _ in range(pages):
        params = {"instId": inst, "bar": bar, "limit": str(min(300, limit))}
        if after_ts is not None:
            params["after"] = str(after_ts)
        r = requests.get(url, params=params, headers=HEADERS, timeout=12)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        data = r.json().get("data", [])
        if not data:
            break
        for x in data:
            # Use x[6] (base currency volume) for cleaner comparison if available, fallback x[5]
            vol = float(x[6]) if len(x) > 6 and float(x[6]) > 0 else float(x[5])
            all_rows.append([int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), vol])
        after_ts = int(data[-1][0])
        if len(all_rows) >= limit:
            break

    df = _to_df(all_rows, tf)
    if len(df) < min_bars:
        raise RuntimeError(f"Insufficient bars ({len(df)} < {min_bars})")
    return df.tail(limit).reset_index(drop=True)


def fetch_klines(
    sym: str,
    tf: str,
    limit: int = CANDLE_LIMIT,
    min_bars: int = 220,
    prefer_spot: bool = False,
) -> tuple[pd.DataFrame, str]:
    bin_f = ("BIN-F", lambda: _fetch_binance_paged("https://fapi.binance.com/fapi/v1/klines", sym, tf, limit, min_bars))
    bin_spot = ("BIN-SPOT", lambda: _fetch_binance_paged("https://data-api.binance.vision/api/v3/klines", sym, tf, limit, min_bars))
    okx_f = ("OKX-F", lambda: _fetch_okx_futures(sym, tf, limit, min_bars))

    sources = [bin_spot, bin_f, okx_f] if prefer_spot else [bin_f, bin_spot, okx_f]
    last_err = None
    for name, fn in sources:
        try:
            df = fn()
            if len(df) >= min_bars:
                return df, name
        except Exception as e:
            last_err = f"{name}:{e}"
    raise RuntimeError(f"All feeds failed for {sym} {tf} ({last_err})")


# ================= EXACT PINE MATH (SMA-SEEDED EMA & RMA) =================
def calc_ema_np(vals: np.ndarray, length: int) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=float)
    valid = np.where(~np.isnan(vals))[0]
    if len(valid) < length:
        return out
    start = int(valid[0])
    seed_end = start + length
    if seed_end > len(vals):
        return out
    out[seed_end - 1] = float(np.mean(vals[start:seed_end]))
    alpha = 2.0 / (length + 1.0)
    for i in range(seed_end, len(vals)):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
    return out


def calc_rma_np(vals: np.ndarray, length: int) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=float)
    valid = np.where(~np.isnan(vals))[0]
    if len(valid) < length:
        return out
    start = int(valid[0])
    seed_end = start + length
    if seed_end > len(vals):
        return out
    out[seed_end - 1] = float(np.mean(vals[start:seed_end]))
    alpha = 1.0 / length
    for i in range(seed_end, len(vals)):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
    return out


def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)
    n = len(df)

    # EMAs (Exact Pine ta.ema)
    df["emaFast"] = calc_ema_np(c, EMA_FAST_LEN)
    df["emaMid"] = calc_ema_np(c, EMA_MID_LEN)
    df["emaSlow"] = calc_ema_np(c, EMA_SLOW_LEN)

    # True Range (ta.atr(1)) & ATR (Exact Pine ta.atr)
    prev_c = np.roll(c, 1)
    prev_c[0] = np.nan
    tr = np.fmax(h - l, np.fmax(np.abs(h - prev_c), np.abs(l - prev_c)))
    df["atr1"] = tr
    df["atr"] = calc_rma_np(tr, ATR_LEN)
    df["atr20"] = calc_rma_np(tr, 20)

    # RSI (Exact Pine ta.rsi)
    delta = np.diff(c, prepend=np.nan)
    gain = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))
    avg_g = calc_rma_np(gain, RSI_LEN)
    avg_l = calc_rma_np(loss, RSI_LEN)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(
            np.isnan(avg_g) | np.isnan(avg_l),
            np.nan,
            np.where(avg_l == 0.0, 100.0, np.where(avg_g == 0.0, 0.0, 100.0 - (100.0 / (1.0 + avg_g / avg_l)))),
        )
    df["rsi"] = rsi

    # MACD (Exact Pine ta.macd(close, 12, 26, 9))
    macd_line = calc_ema_np(c, 12) - calc_ema_np(c, 26)
    macd_sig = calc_ema_np(macd_line, 9)
    df["macdHist"] = macd_line - macd_sig

    # DMI / ADX (Exact Pine ta.dmi(14, 14))
    up_move = np.diff(h, prepend=np.nan)
    down_move = -np.diff(l, prepend=np.nan)
    plus_dm = np.where(np.isnan(up_move), np.nan, np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0))
    minus_dm = np.where(np.isnan(down_move), np.nan, np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0))
    trur = calc_rma_np(tr, ADX_LEN)
    rma_pdm = calc_rma_np(plus_dm, ADX_LEN)
    rma_mdm = calc_rma_np(minus_dm, ADX_LEN)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_dip = np.where(trur > 0.0, 100.0 * rma_pdm / trur, np.nan)
        raw_dim = np.where(trur > 0.0, 100.0 * rma_mdm / trur, np.nan)
    di_plus = pd.Series(raw_dip, index=df.index).ffill().to_numpy()
    di_minus = pd.Series(raw_dim, index=df.index).ffill().to_numpy()
    di_sum = di_plus + di_minus
    with np.errstate(divide="ignore", invalid="ignore"):
        dx = np.where(np.isnan(di_sum), np.nan, 100.0 * np.abs(di_plus - di_minus) / np.where(di_sum == 0.0, 1.0, di_sum))
    df["diPlus"] = di_plus
    df["diMinus"] = di_minus
    df["adx"] = calc_rma_np(dx, ADX_LEN)

    # Exact Pine ta.supertrend(3.0, 10): stDir < 0 Bull, stDir > 0 Bear
    atr_st = calc_rma_np(tr, ST_PERIOD)
    hl2 = (h + l) / 2.0
    upper = hl2 + ST_FACTOR * atr_st
    lower = hl2 - ST_FACTOR * atr_st
    final_up = np.full(n, np.nan, dtype=float)
    final_dn = np.full(n, np.nan, dtype=float)
    st_dir = np.ones(n, dtype=int)
    st_line = np.full(n, np.nan, dtype=float)

    for i in range(n):
        if np.isnan(atr_st[i]):
            continue
        if i == 0 or np.isnan(atr_st[i - 1]):
            final_up[i] = upper[i]
            final_dn[i] = lower[i]
            st_dir[i] = 1
            st_line[i] = final_up[i]
            continue
        final_dn[i] = lower[i] if (lower[i] > final_dn[i - 1] or c[i - 1] < final_dn[i - 1]) else final_dn[i - 1]
        final_up[i] = upper[i] if (upper[i] < final_up[i - 1] or c[i - 1] > final_up[i - 1]) else final_up[i - 1]
        if st_line[i - 1] == final_up[i - 1]:
            st_dir[i] = -1 if c[i] > final_up[i] else 1
        else:
            st_dir[i] = 1 if c[i] < final_dn[i] else -1
        st_line[i] = final_dn[i] if st_dir[i] == -1 else final_up[i]

    df["stDir"] = st_dir

    # Volume, Daily UTC VWAP, Choppiness, Squeeze & Swings
    s_v = pd.Series(v, index=df.index)
    s_h = pd.Series(h, index=df.index)
    s_l = pd.Series(l, index=df.index)
    s_c = pd.Series(c, index=df.index)
    s_tr = pd.Series(tr, index=df.index)

    df["volAvg"] = s_v.rolling(20).mean()
    tp = (s_h + s_l + s_c) / 3.0
    dates = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.date
    pv_cum = (tp * s_v).groupby(dates).cumsum()
    v_cum = s_v.groupby(dates).cumsum().replace(0.0, np.nan)
    df["rawVwap"] = (pv_cum / v_cum).ffill()

    atr_sum = s_tr.rolling(14).sum()
    hh_chop = s_h.rolling(14).max()
    ll_chop = s_l.rolling(14).min()
    chop_range = (hh_chop - ll_chop).replace(0.0, np.nan)
    ratio = (atr_sum / chop_range).clip(lower=1e-9)
    df["chop"] = (100.0 * np.log10(ratio) / math.log10(14.0)).fillna(50.0)

    bb_dev = s_c.rolling(20).std(ddof=0) * 2.0
    kc_range = df["atr20"] * 1.5
    in_sq = (bb_dev < kc_range).fillna(False)
    df["squeezeFire"] = in_sq.shift(1, fill_value=False) & (~in_sq)

    df["lowest10"] = s_l.rolling(10).min()
    df["highest10"] = s_h.rolling(10).max()
    df["rngHigh"] = s_h.rolling(20).max().shift(1)
    df["rngLow"] = s_l.rolling(20).min().shift(1)

    return df


def fmt_price(price: float) -> str:
    if price >= 1000:
        return f"{price:.2f}"
    if price >= 10:
        return f"{price:.3f}"
    return f"{price:.4f}"


def fmt_cornix_symbol(sym: str) -> str:
    return f"#{sym[:-4]}/USDT" if sym.endswith("USDT") else f"#{sym}"


def get_leverage(stop_pct: float) -> str:
    raw_lev = int(TARGET_SL_MARGIN_PCT / max(stop_pct, 0.25))
    lev = max(MIN_LEVERAGE, min(raw_lev, MAX_LEVERAGE))
    return f"Isolated ({lev}X)"


# ================= FULL BAR-BY-BAR EXACT PINE REPLAY =================
def run_pair_simulation(
    sym: str,
    tf: str,
    htf: str,
    df: pd.DataFrame,
    htf_df: pd.DataFrame,
    btc_htf_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    src: str,
    saved_last_ts: int,
    saved_last_sig_ts: int,
) -> tuple[dict, str]:
    p = get_style_presets(tf)
    htf_ms = TF_MS[htf]
    day_ms = TF_MS["1d"]
    is_btc = "BTC" in sym.upper()
    fee_buf = (FEE_PCT * 2.5) / 100.0

    # HTF / Daily close timestamps (Exact Pine request.security([close[1]], lookahead_on))
    htf_close_ts = (htf_df["ts"] + htf_ms).to_numpy()
    htf_c = htf_df["close"].to_numpy()
    htf_e50 = htf_df["emaMid"].to_numpy()
    htf_e200 = htf_df["emaSlow"].to_numpy()

    btc_close_ts = (btc_htf_df["ts"] + htf_ms).to_numpy()
    btc_c = btc_htf_df["close"].to_numpy()
    btc_e50 = btc_htf_df["emaMid"].to_numpy()

    day_close_ts = (daily_df["ts"] + day_ms).to_numpy()
    day_h = daily_df["high"].to_numpy()
    day_l = daily_df["low"].to_numpy()

    # Main arrays
    ts_arr = df["ts"].to_numpy()
    o_arr = df["open"].to_numpy()
    h_arr = df["high"].to_numpy()
    l_arr = df["low"].to_numpy()
    c_arr = df["close"].to_numpy()
    v_arr = df["volume"].to_numpy()
    ef_arr = df["emaFast"].to_numpy()
    em_arr = df["emaMid"].to_numpy()
    es_arr = df["emaSlow"].to_numpy()
    atr_arr = df["atr"].to_numpy()
    rsi_arr = df["rsi"].to_numpy()
    mh_arr = df["macdHist"].to_numpy()
    dp_arr = df["diPlus"].to_numpy()
    dm_arr = df["diMinus"].to_numpy()
    adx_arr = df["adx"].to_numpy()
    st_arr = df["stDir"].to_numpy()
    va_arr = df["volAvg"].to_numpy()
    vw_arr = df["rawVwap"].to_numpy()
    ch_arr = df["chop"].to_numpy()
    sqf_arr = df["squeezeFire"].to_numpy()
    l10_arr = df["lowest10"].to_numpy()
    h10_arr = df["highest10"].to_numpy()
    rh_arr = df["rngHigh"].to_numpy()
    rl_arr = df["rngLow"].to_numpy()

    # Stateful Pine variables
    last_spike_bar = None
    swing_high = np.nan
    swing_low = np.nan
    bull_ob_top = bull_ob_bot = np.nan
    bear_ob_top = bear_ob_bot = np.nan
    bull_fvg_top = bull_fvg_bot = np.nan
    bear_fvg_top = bear_fvg_bot = np.nan
    prev_px_low = prev_rsi_low = np.nan
    prev_px_high = prev_rsi_high = np.nan
    last_bull_div_b = None
    last_bear_div_b = None

    pos_dir = 0
    entry_bar = None
    last_close_bar = None
    entry_px = stop_dist_entry = sl_px = tp1_px = tp2_px = tp3_px = np.nan
    hit_tp1 = False
    hit_tp2 = False
    last_sig_ts = saved_last_sig_ts

    n = len(df)
    last_summary_info = None
    latest_ts = int(ts_arr[-1])

    for i in range(n):
        c = c_arr[i]
        o = o_arr[i]
        h = h_arr[i]
        l = l_arr[i]
        v = v_arr[i]
        atr = atr_arr[i]
        rsi = rsi_arr[i]
        ef = ef_arr[i]
        em = em_arr[i]
        es = es_arr[i]
        adx = adx_arr[i]
        chop = ch_arr[i]
        bar_ts = int(ts_arr[i])

        # --- Exact Non-Repainting HTF & Daily Lookup using bar_ts (Fixes :45 bug!) ---
        k_htf = int(np.searchsorted(htf_close_ts, bar_ts, side="right")) - 1
        if k_htf >= 3:
            htf_close = htf_c[k_htf]
            htf_ema50 = htf_e50[k_htf]
            htf_ema50_prev = htf_e50[k_htf - 3]
            htf_ema200 = htf_e200[k_htf]
        else:
            htf_close = htf_ema50 = htf_ema50_prev = htf_ema200 = np.nan

        htf_slope_up = (not np.isnan(htf_ema50)) and (not np.isnan(htf_ema50_prev)) and (htf_ema50 >= htf_ema50_prev)
        htf_slope_dn = (not np.isnan(htf_ema50)) and (not np.isnan(htf_ema50_prev)) and (htf_ema50 <= htf_ema50_prev)
        htf_bull = (not np.isnan(htf_close)) and (not np.isnan(htf_ema50)) and (htf_close > htf_ema50) and htf_slope_up
        htf_bear = (not np.isnan(htf_close)) and (not np.isnan(htf_ema50)) and (htf_close < htf_ema50) and htf_slope_dn
        htf_strong_bull = htf_bull and (not np.isnan(htf_ema200)) and (htf_ema50 > htf_ema200)
        htf_strong_bear = htf_bear and (not np.isnan(htf_ema200)) and (htf_ema50 < htf_ema200)

        k_btc = int(np.searchsorted(btc_close_ts, bar_ts, side="right")) - 1
        if k_btc >= 0 and (not np.isnan(btc_e50[k_btc])):
            btc_bull = btc_c[k_btc] > btc_e50[k_btc]
            btc_bear = btc_c[k_btc] < btc_e50[k_btc]
        else:
            btc_bull = btc_bear = False
        btc_bull_ok = (not USE_BTC_FILTER) or is_btc or btc_bull
        btc_bear_ok = (not USE_BTC_FILTER) or is_btc or btc_bear

        k_day = int(np.searchsorted(day_close_ts, bar_ts, side="right")) - 1
        prev_day_high = day_h[k_day] if k_day >= 0 else np.nan
        prev_day_low = day_l[k_day] if k_day >= 0 else np.nan

        # --- Section 3: Trend, Regime, Vol, VWAP ---
        vol_avg = va_arr[i]
        has_volume = (not np.isnan(vol_avg)) and vol_avg > 0 and (not np.isnan(v)) and v > 0
        rel_vol = (v / vol_avg) if has_volume else 1.0
        vwap_val = vw_arr[i] if (has_volume and not np.isnan(vw_arr[i])) else em

        not_choppy = chop <= p["max_chop"]
        squeeze_fire = 
