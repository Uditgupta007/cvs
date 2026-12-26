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
        squeeze_fire = bool(sqf_arr[i])
        dist_from_ema = abs(c - ef) / atr if ((not np.isnan(atr)) and atr > 0 and (not np.isnan(ef))) else 0.0
        not_overextended = dist_from_ema <= MAX_EXTEND_ATR

        st_bull = st_arr[i] < 0
        st_bear = st_arr[i] > 0
        trend_bull = (not np.isnan(ef)) and (not np.isnan(em)) and (ef > em) and (((not np.isnan(es)) and c > es) or st_bull)
        trend_bear = (not np.isnan(ef)) and (not np.isnan(em)) and (ef < em) and (((not np.isnan(es)) and c < es) or st_bear)

        is_trending = (not np.isnan(adx)) and (adx >= p["adx_min"])
        regime_bull = is_trending and (dp_arr[i] > dm_arr[i])
        regime_bear = is_trending and (dm_arr[i] > dp_arr[i])

        rsi_healthy_bull = (not np.isnan(rsi)) and (40.0 <= rsi <= 64.0)
        rsi_healthy_bear = (not np.isnan(rsi)) and (36.0 <= rsi <= 60.0)
        mom_turn_bull = (i > 0) and (
            ((not np.isnan(mh_arr[i])) and (not np.isnan(mh_arr[i - 1])) and mh_arr[i] >= mh_arr[i - 1])
            or ((not np.isnan(rsi)) and (not np.isnan(rsi_arr[i - 1])) and rsi > rsi_arr[i - 1])
        )
        mom_turn_bear = (i > 0) and (
            ((not np.isnan(mh_arr[i])) and (not np.isnan(mh_arr[i - 1])) and mh_arr[i] <= mh_arr[i - 1])
            or ((not np.isnan(rsi)) and (not np.isnan(rsi_arr[i - 1])) and rsi < rsi_arr[i - 1])
        )

        # --- Section 4: News & Whale Spike Shield ---
        candle_range = h - l
        candle_body = abs(c - o)
        spike_now = (not np.isnan(atr)) and (atr > 0) and (
            (candle_range > atr * NEWS_ATR_MULT) or (has_volume and rel_vol > NEWS_VOL_MULT)
        )
        if spike_now:
            last_spike_bar = i
        news_paused = USE_NEWS_SHIELD and (last_spike_bar is not None) and ((i - last_spike_bar) <= NEWS_COOLDOWN)
        news_safe = not news_paused

        # --- Section 5: Pivots, SMC, OB, FVG, Wyckoff, Div, Orderflow ---
        ph = np.nan
        pl = np.nan
        if i >= 2 * PIVOT_LEN:
            piv_idx = i - PIVOT_LEN
            left_h = h_arr[piv_idx - PIVOT_LEN : piv_idx]
            right_h = h_arr[piv_idx + 1 : i + 1]
            if h_arr[piv_idx] >= left_h.max() and h_arr[piv_idx] > right_h.max():
                ph = h_arr[piv_idx]
            left_l = l_arr[piv_idx - PIVOT_LEN : piv_idx]
            right_l = l_arr[piv_idx + 1 : i + 1]
            if l_arr[piv_idx] <= left_l.min() and l_arr[piv_idx] < right_l.min():
                pl = l_arr[piv_idx]

        if not np.isnan(ph):
            swing_high = ph
            curr_rsi_h = rsi_arr[i - PIVOT_LEN]
            if (not np.isnan(prev_px_high)) and (not np.isnan(curr_rsi_h)) and (ph > prev_px_high) and (curr_rsi_h < prev_rsi_high):
                last_bear_div_b = i
            prev_px_high = ph
            prev_rsi_high = curr_rsi_h

        if not np.isnan(pl):
            swing_low = pl
            curr_rsi_l = rsi_arr[i - PIVOT_LEN]
            if (not np.isnan(prev_px_low)) and (not np.isnan(curr_rsi_l)) and (pl < prev_px_low) and (curr_rsi_l > prev_rsi_low):
                last_bull_div_b = i
            prev_px_low = pl
            prev_rsi_low = curr_rsi_l

        sweep_bull = (not np.isnan(swing_low)) and (l < swing_low) and (c > swing_low) and (c > o)
        sweep_bear = (not np.isnan(swing_high)) and (h > swing_high) and (c < swing_high) and (c < o)
        pdl_sweep = (not np.isnan(prev_day_low)) and (l < prev_day_low) and (c > prev_day_low) and (c > o)
        pdh_sweep = (not np.isnan(prev_day_high)) and (h > prev_day_high) and (c < prev_day_high) and (c < o)

        eq_level = (swing_high + swing_low) * 0.5 if ((not np.isnan(swing_high)) and (not np.isnan(swing_low))) else np.nan
        in_discount = (not np.isnan(eq_level)) and (c <= eq_level)
        in_premium = (not np.isnan(eq_level)) and (c >= eq_level)

        vol_or_body_ok = (rel_vol >= MIN_REL_VOL) if has_volume else ((not np.isnan(atr)) and atr > 0 and candle_body >= atr * 0.45)
        bull_disp = (i >= 3) and (c > o) and (not np.isnan(atr)) and (candle_body > atr * 1.2) and vol_or_body_ok
        bear_disp = (i >= 3) and (c < o) and (not np.isnan(atr)) and (candle_body > atr * 1.2) and vol_or_body_ok

        if bull_disp:
            if c_arr[i - 1] < o_arr[i - 1]:
                bull_ob_top, bull_ob_bot = h_arr[i - 1], l_arr[i - 1]
            elif c_arr[i - 2] < o_arr[i - 2]:
                bull_ob_top, bull_ob_bot = h_arr[i - 2], l_arr[i - 2]
            elif c_arr[i - 3] < o_arr[i - 3]:
                bull_ob_top, bull_ob_bot = h_arr[i - 3], l_arr[i - 3]
        if bear_disp:
            if c_arr[i - 1] > o_arr[i - 1]:
                bear_ob_top, bear_ob_bot = h_arr[i - 1], l_arr[i - 1]
            elif c_arr[i - 2] > o_arr[i - 2]:
                bear_ob_top, bear_ob_bot = h_arr[i - 2], l_arr[i - 2]
            elif c_arr[i - 3] > o_arr[i - 3]:
                bear_ob_top, bear_ob_bot = h_arr[i - 3], l_arr[i - 3]

        if (not np.isnan(bull_ob_bot)) and (c < bull_ob_bot):
            bull_ob_top = bull_ob_bot = np.nan
        if (not np.isnan(bear_ob_top)) and (c > bear_ob_top):
            bear_ob_top = bear_ob_bot = np.nan

        in_bull_ob = (not np.isnan(bull_ob_top)) and (not np.isnan(bull_ob_bot)) and (l <= bull_ob_top) and (c >= bull_ob_bot)
        in_bear_ob = (not np.isnan(bear_ob_top)) and (not np.isnan(bear_ob_bot)) and (h >= bear_ob_bot) and (c <= bear_ob_top)

        bull_fvg_new = (i >= 2) and (not np.isnan(atr)) and (l > h_arr[i - 2]) and ((l - h_arr[i - 2]) > atr * 0.25)
        bear_fvg_new = (i >= 2) and (not np.isnan(atr)) and (h < l_arr[i - 2]) and ((l_arr[i - 2] - h) > atr * 0.25)
        if bull_fvg_new:
            bull_fvg_top, bull_fvg_bot = l, h_arr[i - 2]
        if bear_fvg_new:
            bear_fvg_top, bear_fvg_bot = l_arr[i - 2], h
        if (not np.isnan(bull_fvg_bot)) and (c < bull_fvg_bot):
            bull_fvg_top = bull_fvg_bot = np.nan
        if (not np.isnan(bear_fvg_top)) and (c > bear_fvg_top):
            bear_fvg_top = bear_fvg_bot = np.nan

        in_bull_fvg = (not np.isnan(bull_fvg_top)) and (not np.isnan(bull_fvg_bot)) and (l <= bull_fvg_top) and (c >= bull_fvg_bot)
        in_bear_fvg = (not np.isnan(bear_fvg_top)) and (not np.isnan(bear_fvg_bot)) and (h >= bear_fvg_bot) and (c <= bear_fvg_top)

        wyckoff_spring = (not np.isnan(rl_arr[i])) and (l < rl_arr[i]) and (c > rl_arr[i]) and (c > o) and vol_or_body_ok
        wyckoff_upth = (not np.isnan(rh_arr[i])) and (h > rh_arr[i]) and (c < rh_arr[i]) and (c < o) and vol_or_body_ok

        recent_bull_div = (last_bull_div_b is not None) and ((i - last_bull_div_b) <= 10)
        recent_bear_div = (last_bear_div_b is not None) and ((i - last_bear_div_b) <= 10)

        had_red_dip = (i >= 3) and ((c_arr[i - 1] < o_arr[i - 1]) or (c_arr[i - 2] < o_arr[i - 2]) or (c_arr[i - 3] < o_arr[i - 3]))
        had_green_rally = (i >= 3) and ((c_arr[i - 1] > o_arr[i - 1]) or (c_arr[i - 2] > o_arr[i - 2]) or (c_arr[i - 3] > o_arr[i - 3]))

        touch_ema_vwap_l = (i >= 2) and (
            ((not np.isnan(ef)) and l <= ef)
            or ((not np.isnan(ef_arr[i - 1])) and l_arr[i - 1] <= ef_arr[i - 1])
            or ((not np.isnan(em)) and l <= em)
            or ((not np.isnan(vwap_val)) and l <= vwap_val)
        )
        touch_ema_vwap_s = (i >= 2) and (
            ((not np.isnan(ef)) and h >= ef)
            or ((not np.isnan(ef_arr[i - 1])) and h_arr[i - 1] >= ef_arr[i - 1])
            or ((not np.isnan(em)) and h >= em)
            or ((not np.isnan(vwap_val)) and h >= vwap_val)
        )

        smc_hit_l = in_bull_ob or in_bull_fvg or sweep_bull or pdl_sweep or wyckoff_spring
        smc_hit_s = in_bear_ob or in_bear_fvg or sweep_bear or pdh_sweep or wyckoff_upth

        pullback_ready_l = (touch_ema_vwap_l and had_red_dip) or smc_hit_l
        pullback_ready_s = (touch_ema_vwap_s and had_green_rally) or smc_hit_s

        buy_pressure = ((c - l) / candle_range) if candle_range > 0 else 0.5
        sell_pressure = ((h - c) / candle_range) if candle_range > 0 else 0.5
        bull_flow_ok = vol_or_body_ok and (buy_pressure >= MIN_PRESSURE)
        bear_flow_ok = vol_or_body_ok and (sell_pressure >= MIN_PRESSURE)

        bull_engulf = (i >= 1) and (c > o) and (c_arr[i - 1] < o_arr[i - 1]) and (c >= o_arr[i - 1]) and (o <= c_arr[i - 1])
        bear_engulf = (i >= 1) and (c < o) and (c_arr[i - 1] > o_arr[i - 1]) and (c <= o_arr[i - 1]) and (o >= c_arr[i - 1])

        bull_resume = (
            ((i >= 1) and (not np.isnan(ef)) and (c > o) and (c > h_arr[i - 1]) and (c > ef) and (buy_pressure >= MIN_PRESSURE))
            or bull_engulf or sweep_bull or pdl_sweep or wyckoff_spring
        )
        bear_resume = (
            ((i >= 1) and (not np.isnan(ef)) and (c < o) and (c < l_arr[i - 1]) and (c < ef) and (sell_pressure >= MIN_PRESSURE))
            or bear_engulf or sweep_bear or pdh_sweep or wyckoff_upth
        )

        # --- Section 6: Exact 10-Point Scoring ---
        htf_pts_l = 2 if htf_strong_bull else (1 if htf_bull else 0)
        htf_pts_s = 2 if htf_strong_bear else (1 if htf_bear else 0)
        bonus_l = in_discount or recent_bull_div or squeeze_fire
        bonus_s = in_premium or recent_bear_div or squeeze_fire

        long_score = (
            htf_pts_l
            + (1 if trend_bull else 0)
            + (1 if ((not np.isnan(vwap_val)) and c > vwap_val) else 0)
            + (1 if (regime_bull and not_choppy) else 0)
            + (1 if (rsi_healthy_bull and mom_turn_bull) else 0)
            + (1 if bull_flow_ok else 0)
            + (1 if pullback_ready_l else 0)
            + (1 if smc_hit_l else 0)
            + (1 if bonus_l else 0)
        )
        short_score = (
            htf_pts_s
            + (1 if trend_bear else 0)
            + (1 if ((not np.isnan(vwap_val)) and c < vwap_val) else 0)
            + (1 if (regime_bear and not_choppy) else 0)
            + (1 if (rsi_healthy_bear and mom_turn_bear) else 0)
            + (1 if bear_flow_ok else 0)
            + (1 if pullback_ready_s else 0)
            + (1 if smc_hit_s else 0)
            + (1 if bonus_s else 0)
        )

        # Wait until EMA200 & HTF EMA200 are fully valid
        if i < 205 or np.isnan(es) or np.isnan(atr):
            continue

        is_new_live_bar = (
            (bar_ts != last_sig_ts)
            and (
                (saved_last_ts > 0 and bar_ts > saved_last_ts and i >= n - 3)
                or (saved_last_ts == 0 and i == n - 1)
            )
        )

        # --- Section 7: Exact Runner Virtual Trade Tracker ---
        if pos_dir == 1 and entry_bar is not None and i > entry_bar:
            if l <= sl_px:
                if SEND_EXIT_ALERTS and is_new_live_bar:
                    send_telegram(f"🛑 {sym} ({tf}) LONG CLOSED | Exit: {fmt_price(sl_px)}")
                pos_dir = 0
                last_close_bar = i
            else:
                if (not hit_tp1) and h >= tp1_px:
                    hit_tp1 = True
                    if USE_BREAKEVEN:
                        sl_px = max(sl_px, entry_px * (1.0 + fee_buf))
                if hit_tp1 and (not hit_tp2) and h >= tp2_px:
                    hit_tp2 = True
                    sl_px = max(sl_px, entry_px + stop_dist_entry * 1.0)
                if h >= tp3_px:
                    if SEND_EXIT_ALERTS and is_new_live_bar:
                        send_telegram(f"🏆 {sym} ({tf}) LONG TP3 HIT | Target: {fmt_price(tp3_px)}")
                    pos_dir = 0
                    last_close_bar = i
                elif hit_tp2 and USE_TRAILING and (not np.isnan(atr)):
                    sl_px = max(sl_px, c - atr * TRAIL_ATR_MULT)

        elif pos_dir == -1 and entry_bar is not None and i > entry_bar:
            if h >= sl_px:
                if SEND_EXIT_ALERTS and is_new_live_bar:
                    send_telegram(f"🛑 {sym} ({tf}) SHORT CLOSED | Exit: {fmt_price(sl_px)}")
                pos_dir = 0
                last_close_bar = i
            else:
                if (not hit_tp1) and l <= tp1_px:
                    hit_tp1 = True
                    if USE_BREAKEVEN:
                        sl_px = min(sl_px, entry_px * (1.0 - fee_buf))
                if hit_tp1 and (not hit_tp2) and l <= tp2_px:
                    hit_tp2 = True
                    sl_px = min(sl_px, entry_px - stop_dist_entry * 1.0)
                if l <= tp3_px:
                    if SEND_EXIT_ALERTS and is_new_live_bar:
                        send_telegram(f"🏆 {sym} ({tf}) SHORT TP3 HIT | Target: {fmt_price(tp3_px)}")
                    pos_dir = 0
                    last_close_bar = i
                elif hit_tp2 and USE_TRAILING and (not np.isnan(atr)):
                    sl_px = min(sl_px, c + atr * TRAIL_ATR_MULT)

        # --- Section 8: Exact Wick-Proof 10-Bar Swing SL & Entry Gates ---
        base_stop = atr * p["atr_mult"]
        swing_low_sl = (l10_arr[i] - atr * 0.45) if (i >= 12 and not np.isnan(l10_arr[i])) else np.nan
        swing_high_sl = (h10_arr[i] + atr * 0.45) if (i >= 12 and not np.isnan(h10_arr[i])) else np.nan

        raw_dist_l = (c - swing_low_sl) if (USE_SWING_SL and not np.isnan(swing_low_sl)) else base_stop
        raw_dist_s = (swing_high_sl - c) if (USE_SWING_SL and not np.isnan(swing_high_sl)) else base_stop

        stop_dist_l = max(base_stop, min(raw_dist_l, atr * (p["atr_mult"] + 1.2)))
        stop_dist_s = max(base_stop, min(raw_dist_s, atr * (p["atr_mult"] + 1.2)))

        stop_pct_l = ((stop_dist_l / c) * 100.0) if c > 0 else 100.0
        stop_pct_s = ((stop_dist_s / c) * 100.0) if c > 0 else 100.0

        stop_valid_l = (stop_dist_l > 0) and (p["min_stop"] <= stop_pct_l <= p["max_stop"])
        stop_valid_s = (stop_dist_s > 0) and (p["min_stop"] <= stop_pct_s <= p["max_stop"])
        cooldown_ok = (last_close_bar is None) or ((i - last_close_bar) > p["cooldown"])

        gate_long = htf_bull and btc_bull_ok and trend_bull and not_choppy and not_overextended and rsi_healthy_bull
        gate_short = htf_bear and btc_bear_ok and trend_bear and not_choppy and not_overextended and rsi_healthy_bear

        new_long = (
            ALLOW_LONG and pos_dir == 0 and news_safe and stop_valid_l and cooldown_ok
            and gate_long and pullback_ready_l and bull_resume and (long_score >= p["min_score"])
        )
        new_short = (
            ALLOW_SHORT and pos_dir == 0 and (not new_long) and news_safe and stop_valid_s and cooldown_ok
            and gate_short and pullback_ready_s and bear_resume and (short_score >= p["min_score"])
        )

        if new_long:
            pos_dir = 1
            entry_bar = i
            entry_px = c
            stop_dist_entry = stop_dist_l
            sl_px = c - stop_dist_l
            tp1_px = c + stop_dist_l * p["tp1_r"]
            tp2_px = c + stop_dist_l * p["tp2_r"]
            tp3_px = c + stop_dist_l * p["tp3_r"]
            hit_tp1 = False
            hit_tp2 = False

            if is_new_live_bar:
                last_sig_ts = bar_ts
                pair_tag = fmt_cornix_symbol(sym)
                lev_text = get_leverage(stop_pct_l)
                grade = "A++ ULTRA" if long_score >= 9 else "A+ SNIPER"

                # MSG 1: Clean Cornix Signal
                send_telegram(
                    f"🟢 <b>{pair_tag}</b>\n"
                    f"Signal Type: Regular (Long)\n"
                    f"Leverage: {lev_text}\n\n"
                    f"Entry Targets:\n"
                    f"{fmt_price(entry_px)}\n\n"
                    f"Take-Profit Targets:\n"
                    f"1) {fmt_price(tp1_px)}\n"
                    f"2) {fmt_price(tp2_px)}\n"
                    f"3) {fmt_price(tp3_px)}\n\n"
                    f"Stop Targets:\n"
                    f"1) {fmt_price(sl_px)}"
                )

                # MSG 2: Cornix-Safe & HTML-Safe Setup Audit
                if SEND_AUDIT_MSG:
                    time.sleep(1)
                    smc_tags = [t for cond, t in [
                        (in_bull_ob, "Bull OB"), (in_bull_fvg, "Bull FVG"),
                        (sweep_bull, "Sweep"), (pdl_sweep, "PDL Sweep"), (wyckoff_spring, "Wyckoff Spring")
                    ] if cond]
                    bonus_tags = [t for cond, t in [
                        (in_discount, "Discount"), (recent_bull_div, "Bull RSI Div"), (squeeze_fire, "Squeeze Fire")
                    ] if cond]
                    resume_tags = [t for cond, t in [
                        (bull_engulf, "Bull Engulf"), (sweep_bull, "Sweep"), (pdl_sweep, "PDL Sweep"),
                        (wyckoff_spring, "Spring"), ((c > h_arr[i - 1]), "Close Above Prev High")
                    ] if cond]
                    htf_lbl = "S-BULL (+2)" if htf_strong_bull else "BULL (+1)"
                    coin_short = sym.replace("USDT", "")
                    send_telegram(
                        f"🧠 <b>CVS v5 Setup Audit — {coin_short} ({tf})</b>\n"
                        f"Bias: <b>BULLISH [{grade} — {long_score}/10]</b>\n"
                        f"Feed: {src} | HTF: {htf} | Risk Dist: {stop_pct_l:.2f}%\n\n"
                        f"<b>Score Breakdown:</b>\n"
                        f"• HTF Slope/Bias: {htf_lbl}\n"
                        f"• Trend (EMA20/50/200 + ST): {'YES (+1)' if trend_bull else 'NO (0)'}\n"
                        f"• VWAP Position: {'ABOVE (+1)' if c > vwap_val else 'BELOW (0)'}\n"
                        f"• Regime (ADX {adx:.1f} | CHOP {chop:.1f}): {'PASS (+1)' if (regime_bull and not_choppy) else 'NO (0)'}\n"
                        f"• RSI {rsi:.1f} + Momentum Turn: {'PASS (+1)' if (rsi_healthy_bull and mom_turn_bull) else 'NO (0)'}\n"
                        f"• Orderflow (Vol {rel_vol:.2f}x | Press {buy_pressure:.2f}): {'STRONG (+1)' if bull_flow_ok else 'NEUTRAL (0)'}\n"
                        f"• Pullback (Dip/Zone): {'READY (+1)' if pullback_ready_l else 'NO (0)'}\n"
                        f"• SMC Confluence: {', '.join(smc_tags) + ' (+1)' if smc_tags else 'None (0)'}\n"
                        f"• Bonus: {', '.join(bonus_tags) + ' (+1)' if bonus_tags else 'None (0)'}\n\n"
                        f"<b>Verified Gates:</b>\n"
                        f"BTC Filter: {'OK' if btc_bull_ok else 'FAIL'} | Anti-FOMO: {dist_from_ema:.2f} ATR | News Shield: CLEAR\n"
                        f"Trigger: {', '.join(resume_tags) if resume_tags else 'Bull Resume'}"
                    )

        elif new_short:
            pos_dir = -1
            entry_bar = i
            entry_px = c
            stop_dist_entry = stop_dist_s
            sl_px = c + stop_dist_s
            tp1_px = c - stop_dist_s * p["tp1_r"]
            tp2_px = c - stop_dist_s * p["tp2_r"]
            tp3_px = c - stop_dist_s * p["tp3_r"]
            hit_tp1 = False
            hit_tp2 = False

            if is_new_live_bar:
                last_sig_ts = bar_ts
                pair_tag = fmt_cornix_symbol(sym)
                lev_text = get_leverage(stop_pct_s)
                grade = "A++ ULTRA" if short_score >= 9 else "A+ SNIPER"

                # MSG 1: Clean Cornix Signal
                send_telegram(
                    f"🔴 <b>{pair_tag}</b>\n"
                    f"Signal Type: Regular (Short)\n"
                    f"Leverage: {lev_text}\n\n"
                    f"Entry Targets:\n"
                    f"{fmt_price(entry_px)}\n\n"
                    f"Take-Profit Targets:\n"
                    f"1) {fmt_price(tp1_px)}\n"
                    f"2) {fmt_price(tp2_px)}\n"
                    f"3) {fmt_price(tp3_px)}\n\n"
                    f"Stop Targets:\n"
                    f"1) {fmt_price(sl_px)}"
                )

                # MSG 2: Cornix-Safe & HTML-Safe Setup Audit
                if SEND_AUDIT_MSG:
                    time.sleep(1)
                    smc_tags = [t for cond, t in [
                        (in_bear_ob, "Bear OB"), (in_bear_fvg, "Bear FVG"),
                        (sweep_bear, "Sweep"), (pdh_sweep, "PDH Sweep"), (wyckoff_upth, "Wyckoff Upthrust")
                    ] if cond]
                    bonus_tags = [t for cond, t in [
                        (in_premium, "Premium"), (recent_bear_div, "Bear RSI Div"), (squeeze_fire, "Squeeze Fire")
                    ] if cond]
                    resume_tags = [t for cond, t in [
                        (bear_engulf, "Bear Engulf"), (sweep_bear, "Sweep"), (pdh_sweep, "PDH Sweep"),
                        (wyckoff_upth, "Upthrust"), ((c < l_arr[i - 1]), "Close Below Prev Low")
                    ] if cond]
                    htf_lbl = "S-BEAR (+2)" if htf_strong_bear else "BEAR (+1)"
                    coin_short = sym.replace("USDT", "")
                    send_telegram(
                        f"🧠 <b>CVS v5 Setup Audit — {coin_short} ({tf})</b>\n"
                        f"Bias: <b>BEARISH [{grade} — {short_score}/10]</b>\n"
                        f"Feed: {src} | HTF: {htf} | Risk Dist: {stop_pct_s:.2f}%\n\n"
                        f"<b>Score Breakdown:</b>\n"
                        f"• HTF Slope/Bias: {htf_lbl}\n"
                        f"• Trend (EMA20/50/200 + ST): {'YES (+1)' if trend_bear else 'NO (0)'}\n"
                        f"• VWAP Position: {'BELOW (+1)' if c < vwap_val else 'ABOVE (0)'}\n"
                        f"• Regime (ADX {adx:.1f} | CHOP {chop:.1f}): {'PASS (+1)' if (regime_bear and not_choppy) else 'NO (0)'}\n"
                        f"• RSI {rsi:.1f} + Momentum Turn: {'PASS (+1)' if (rsi_healthy_bear and mom_turn_bear) else 'NO (0)'}\n"
                        f"• Orderflow (Vol {rel_vol:.2f}x | Press {sell_pressure:.2f}): {'STRONG (+1)' if bear_flow_ok else 'NEUTRAL (0)'}\n"
                        f"• Pullback (Rally/Zone): {'READY (+1)' if pullback_ready_s else 'NO (0)'}\n"
                        f"• SMC Confluence: {', '.join(smc_tags) + ' (+1)' if smc_tags else 'None (0)'}\n"
                        f"• Bonus: {', '.join(bonus_tags) + ' (+1)' if bonus_tags else 'None (0)'}\n\n"
                        f"<b>Verified Gates:</b>\n"
                        f"BTC Filter: {'OK' if btc_bear_ok else 'FAIL'} | Anti-FOMO: {dist_from_ema:.2f} ATR | News Shield: CLEAR\n"
                        f"Trigger: {', '.join(resume_tags) if resume_tags else 'Bear Resume'}"
                    )

        # Save final bar diagnostics for GitHub Actions log
        if i == n - 1:
            htf_txt = "S-BULL" if htf_strong_bull else ("BULL" if htf_bull else ("S-BEAR" if htf_strong_bear else ("BEAR" if htf_bear else "FLAT")))
            blocks = []
            if pos_dir == 0:
                if long_score >= 7:
                    if not htf_bull: blocks.append("htf")
                    if not btc_bull_ok: blocks.append("btc")
                    if not trend_bull: blocks.append("trend")
                    if not not_choppy: blocks.append(f"chop({chop:.1f})")
                    if not not_overextended: blocks.append(f"ext({dist_from_ema:.1f}ATR)")
                    if not rsi_healthy_bull: blocks.append(f"rsi({rsi:.1f})")
                    if not pullback_ready_l: blocks.append("no_pb")
                    if not bull_resume: blocks.append("no_resume")
                    if not news_safe: blocks.append("news")
                    if not cooldown_ok: blocks.append("cooldown")
                    if not stop_valid_l: blocks.append(f"sl({stop_pct_l:.2f}%)")
                elif short_score >= 7:
                    if not htf_bear: blocks.append("htf")
                    if not btc_bear_ok: blocks.append("btc")
                    if not trend_bear: blocks.append("trend")
                    if not not_choppy: blocks.append(f"chop({chop:.1f})")
                    if not not_overextended: blocks.append(f"ext({dist_from_ema:.1f}ATR)")
                    if not rsi_healthy_bear: blocks.append(f"rsi({rsi:.1f})")
                    if not pullback_ready_s: blocks.append("no_pb")
                    if not bear_resume: blocks.append("no_resume")
                    if not news_safe: blocks.append("news")
                    if not cooldown_ok: blocks.append("cooldown")
                    if not stop_valid_s: blocks.append(f"sl({stop_pct_s:.2f}%)")

            last_summary_info = {
                "close": c,
                "htf": htf_txt,
                "adx": adx,
                "chop": chop,
                "rsi": rsi,
                "long_score": long_score,
                "short_score": short_score,
                "pos": pos_dir,
                "entry": entry_px,
                "sl": sl_px,
                "tp1": tp1_px,
                "blocks": blocks,
            }

    new_pair_state = {
        "pos": int(pos_dir),
        "entry": float(entry_px) if not np.isnan(entry_px) else 0.0,
        "sl": float(sl_px) if not np.isnan(sl_px) else 0.0,
        "tp1": float(tp1_px) if not np.isnan(tp1_px) else 0.0,
        "tp2": float(tp2_px) if not np.isnan(tp2_px) else 0.0,
        "tp3": float(tp3_px) if not np.isnan(tp3_px) else 0.0,
        "last_ts": latest_ts,
        "last_sig_ts": int(last_sig_ts),
    }

    if last_summary_info is None:
        log_line = f"{sym} ({tf}) [{src}]: {fmt_price(c_arr[-1])} (Warming up)"
    else:
        pos_detail = (
            f"Pos:{last_summary_info['pos']} (E:{fmt_price(last_summary_info['entry'])} "
            f"SL:{fmt_price(last_summary_info['sl'])} TP1:{fmt_price(last_summary_info['tp1'])})"
            if last_summary_info["pos"] != 0
            else "Pos:0"
        )
        blk = f" | Block:{','.join(last_summary_info['blocks'])}" if last_summary_info["blocks"] else ""
        already = " [SameBar]" if saved_last_ts >= latest_ts else ""
        log_line = (
            f"{sym} ({tf}) [{src}]: {fmt_price(last_summary_info['close'])} | "
            f"HTF:{last_summary_info['htf']} | "
            f"ADX:{last_summary_info['adx']:.1f} CHOP:{last_summary_info['chop']:.1f} RSI:{last_summary_info['rsi']:.1f} | "
            f"L:{last_summary_info['long_score']} S:{last_summary_info['short_score']} | "
            f"{pos_detail}{blk}{already}"
        )

    print(log_line)
    return new_pair_state, log_line


def run_once() -> list:
    state = load_state()
    btc_cache = {}
    summary = []

    for sym, tf, htf in PAIRS:
        try:
            df, src = fetch_klines(sym, tf, CANDLE_LIMIT, min_bars=220, prefer_spot=False)
            htf_df, _ = fetch_klines(sym, htf, HTF_LIMIT, min_bars=220, prefer_spot=False)
            daily_df, _ = fetch_klines(sym, "1d", DAILY_LIMIT, min_bars=5, prefer_spot=False)

            # Pine Script uses BINANCE:BTCUSDT (Spot) for BTC HTF Correlation Filter
            if htf not in btc_cache:
                btc_raw, _ = fetch_klines("BTCUSDT", htf, HTF_LIMIT, min_bars=220, prefer_spot=True)
                btc_cache[htf] = calc_indicators(btc_raw)

            df = calc_indicators(df)
            htf_df = calc_indicators(htf_df)

            key = f"{sym}_{tf}"
            prev_st = state.get(key, {})
            saved_last_ts = int(prev_st.get("last_ts", 0)) if isinstance(prev_st, dict) else 0
            saved_last_sig_ts = int(prev_st.get("last_sig_ts", 0)) if isinstance(prev_st, dict) else 0

            new_st, log_line = run_pair_simulation(
                sym, tf, htf, df, htf_df, btc_cache[htf], daily_df, src, saved_last_ts, saved_last_sig_ts
            )
            state[key] = new_st
            summary.append(log_line)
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
        print("CVS PRO v5 Exact Pine Port v2 started (checking every 60s)...")
        while True:
            run_once()
            time.sleep(60)
