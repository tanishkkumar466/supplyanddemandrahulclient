
import os, sys, time, warnings, argparse, re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

try:
    import numpy as np
except Exception:
    np = None

def _numpy_ok(mod) -> bool:
    return bool(mod) and all(
        hasattr(mod, a) for a in ("asarray", "empty", "nan", "abs", "maximum")
    )

if not _numpy_ok(np):
    venv_python = os.path.join(os.getcwd(), ".venv", "bin", "python")
    if (os.path.exists(venv_python) and
            os.path.realpath(sys.executable) != os.path.realpath(venv_python)):
        print("🔁  Detected broken system NumPy, switching to local .venv Python…")
        os.execv(venv_python, [venv_python, os.path.abspath(__file__), *sys.argv[1:]])
    raise RuntimeError(
        "NumPy is unavailable/broken in this Python. "
        "Please run with a working interpreter."
    )

import polars as pl

if "MPLCONFIGDIR" not in os.environ:
    local_mpl = os.path.join(os.getcwd(), ".mplconfig")
    os.makedirs(local_mpl, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = local_mpl

warnings.filterwarnings("ignore")

@dataclass
class Config:

    ticker:   str = "XAUUSD_M5.csv"
    interval: str = "5m"
    start:    str = "2020-01-01"
    end:      str = "2024-12-31"

    swing_len:   int   = 7
    # Pine "Swing Label Length" (HH/LH/HL/LL): used only for hh_hl trend filter, not for zones.
    swing_label_len: int = 21
    zone_width:  float = 1.2
    atr_period:  int   = 14
    sl_buffer:   float = 0.2

    initial_capital:    float = 100_000.0
    risk_pct:           float = 0.01
    fixed_lots:         float = 1.0
    contract_size:      float = 100.0
    brokerage:          float = 5.0
    slippage_pts:       float = 0.3

    partial_r:          float = 2.0
    trail_step_r:       float = 1.0

    slot_start_min:     int   = 10 * 60
    slot_end_min:       int   = 23 * 60
    eod_exit_min:       int   = 23 * 60

    trade_supply:       bool  = False
    trade_demand:       bool  = True

    zone_max_trades:    int   = 1

    # Trend filter only (does not change zone entries / exits / simulation).
    # "smc" ≈ LuxAlgo SMC *swing* bias: zigzag pivots + close break of last swing high/low (BOS/CHoCH style).
    # "hh_hl" = legacy last-two-pivot HH/HL vs LL/LH classification.
    trend_mode:         str   = "smc"
    smc_swings_length:  int   = 50

    optimize:           bool        = False
    opt_swing_len:      List[int]   = field(default_factory=lambda: [5, 7, 10, 14])
    opt_zone_width:     List[float] = field(default_factory=lambda: [0.8, 1.0, 1.2, 1.5, 2.0])
    opt_rr:             List[float] = field(default_factory=lambda: [1.5, 2.0, 2.5, 3.0])

    output_dir: str = "v2_all_data_results"
    save_plot:  str = "v2_all_data_results/dashboard.png"

def _fmt(x: float) -> str:
    """Code 1 dollar formatter."""
    if x != x:
        return ""
    x = round(float(x), 2)
    return f"{'−' if x < 0 else ''}${abs(x):,.2f}"

def _parse_tf_list(s: str) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]

def _tf_to_polars_every(tf: str) -> str:
    tf = tf.strip().lower()
    if tf.endswith("min"):
        tf = tf[:-3] + "m"
    for suffix in ("h", "m", "d", "w"):
        if tf.endswith(suffix):
            return tf
    raise ValueError(f"Unsupported timeframe: {tf}")

def _normalize_tf(tf: str) -> str:
    tf = tf.strip().lower().replace("min", "m")
    m = re.fullmatch(r"(\d+)([mhdw])", tf)
    if not m:
        raise ValueError(f"Unsupported timeframe token: {tf}")
    num, unit = m.groups()
    return f"{int(num)}{unit}"

def _approx_bars_per_month(interval: str) -> int:
    ann_map = {
        "1m": 365*24*60, "3m": 365*24*20, "5m": 365*24*12,
        "10m": 365*24*6, "15m": 365*24*4, "30m": 365*24*2,
        "1h": 365*24,    "4h": 365*6,     "1d": 365,
    }
    return max(1, int(ann_map.get(interval, 365*24*60) / 12.0))

def _extract_symbol_tf_from_path(path: str) -> Tuple[str, Optional[str]]:
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    m_fx  = re.match(r"^([A-Za-z0-9]+)_M(\d+)_\d{4}$", name)
    if m_fx:
        return m_fx.group(1).upper(), f"{int(m_fx.group(2))}m"
    m_btc = re.match(r"^([A-Za-z0-9]+)-(\d+[mhdw])-\d{4}(?:-\d{2})?$", name, re.IGNORECASE)
    if m_btc:
        return m_btc.group(1).upper(), _normalize_tf(m_btc.group(2))
    return name.upper(), None

def _safe_float(x, lo=-1e9, hi=1e9, default=0.0) -> float:
    try:
        v = float(x)
        if not np.isfinite(v):
            return default
        return float(np.clip(v, lo, hi))
    except Exception:
        return default

def _load_single_csv(path: str) -> pl.DataFrame:
    df = pl.read_csv(path)
    col_map: Dict[str, str] = {}
    vol_cands: List[str] = []
    for c in df.columns:
        lc = c.lower()
        if "date" in lc or "time" in lc:
            col_map[c] = "date"
        elif lc.startswith("open"):
            col_map[c] = "open"
        elif lc.startswith("high"):
            col_map[c] = "high"
        elif lc.startswith("low"):
            col_map[c] = "low"
        elif lc.startswith("close") or lc.startswith("adj"):
            col_map[c] = "close"
        elif lc.startswith("vol") or "tick_volume" in lc:
            vol_cands.append(c)
    if vol_cands:
        preferred = next((c for c in vol_cands if c.lower() == "volume"), vol_cands[0])
        col_map[preferred] = "volume"
    if col_map:
        df = df.rename(col_map)
    keep = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in df.columns]
    if len(keep) < 5:
        binance_cols = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_asset_volume", "number_of_trades",
            "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore",
        ]
        df = pl.read_csv(path, has_header=False, new_columns=binance_cols)
        df = df.rename({"open_time": "date"})
        keep = ["date", "open", "high", "low", "close", "volume"]
    df = df.select(keep).drop_nulls()
    if "date" in df.columns:
        for unit in ("us", "ms"):
            try:
                df = df.with_columns(
                    pl.from_epoch(pl.col("date").cast(pl.Int64), time_unit=unit)
                    .dt.strftime("%Y-%m-%d %H:%M:%S")
                    .alias("date")
                )
                break
            except Exception:
                df = df.with_columns(pl.col("date").cast(pl.Utf8))
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.Float64))
    return df

def _load_many_csv(paths: List[str]) -> pl.DataFrame:
    frames = []
    for p in sorted(paths):
        try:
            d = _load_single_csv(p)
            if len(d):
                frames.append(d)
        except Exception as e:
            print(f"⚠️  Skipping: {p} ({e})")
    if not frames:
        return pl.DataFrame()
    out = pl.concat(frames, how="vertical")
    return out.unique(subset=["date"], keep="last").sort("date")

def resample_ohlcv(df: pl.DataFrame, timeframe: str) -> pl.DataFrame:
    tf = timeframe.strip().lower()
    if tf in ("1m", "1min", "1minute"):
        return df
    every = _tf_to_polars_every(tf)
    if "date" not in df.columns:
        raise ValueError("DataFrame missing 'date' column for resampling.")
    d = df
    if d["date"].dtype == pl.Utf8:
        d = d.with_columns(
            pl.col("date").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("dt")
        )
    elif d["date"].dtype == pl.Datetime:
        d = d.with_columns(pl.col("date").alias("dt"))
    else:
        d = d.with_columns(pl.col("date").cast(pl.Datetime).alias("dt"))
    d = d.drop_nulls(["dt"]).sort("dt")
    out = (
        d.group_by_dynamic("dt", every=every, closed="left", label="left")
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
        )
        .drop_nulls()
        .with_columns(pl.col("dt").dt.strftime("%Y-%m-%d %H:%M:%S").alias("date"))
        .select(["date", "open", "high", "low", "close", "volume"])
    )
    return out

def discover_dataset_groups(root: str, tf_filter: List[str], output_dir: str) -> Dict[Tuple[str, str], List[str]]:
    groups: Dict[Tuple[str, str], List[str]] = {}
    output_abs = os.path.abspath(output_dir)
    for dirpath, _, filenames in os.walk(root):
        if os.path.abspath(dirpath).startswith(output_abs):
            continue
        for fn in filenames:
            if not fn.lower().endswith(".csv"):
                continue
            path = os.path.join(dirpath, fn)
            symbol, tf = _extract_symbol_tf_from_path(path)
            if tf is None:
                continue
            tf = _normalize_tf(tf)
            if tf_filter and tf not in tf_filter:
                if tf != "1m":
                    continue
            groups.setdefault((symbol, tf), []).append(path)
    return groups

def fetch_data(cfg: Config) -> pl.DataFrame:
    if cfg.ticker.endswith(".csv") and os.path.exists(cfg.ticker):
        print(f"\n📂  Loading CSV: {cfg.ticker}")
        df = _load_single_csv(cfg.ticker)
        print(f"  ✅ {len(df):,} bars  |  "
              f"{df['date'][0]} → {df['date'][-1]}")
        return df
    print(f"\n📥  Fetching {cfg.ticker}  [{cfg.interval}]  {cfg.start} → {cfg.end}")
    try:
        import yfinance as yf
        raw = yf.download(
            cfg.ticker, start=cfg.start, end=cfg.end,
            interval=cfg.interval, auto_adjust=True, progress=False,
            multi_level_index=False,
        )
        if raw.empty:
            raise ValueError("Empty response")
    except Exception as e:
        print(f"⚠️  yfinance error: {e}")
        print("🔁  Generating synthetic OHLCV data …")
        return _synthetic_data(cfg)
    raw = raw.reset_index()
    raw.columns = [c.lower().replace(" ", "_") for c in raw.columns]
    rename = {}
    for c in raw.columns:
        if "date" in c or "datetime" in c: rename[c] = "date"
        elif c.startswith("open"):         rename[c] = "open"
        elif c.startswith("high"):         rename[c] = "high"
        elif c.startswith("low"):          rename[c] = "low"
        elif c.startswith("close") or c.startswith("adj"): rename[c] = "close"
        elif c.startswith("vol"):          rename[c] = "volume"
    raw = raw.rename(columns=rename)
    keep = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in raw.columns]
    df = pl.from_pandas(raw[keep]).drop_nulls()
    if "date" in df.columns and df["date"].dtype != pl.Utf8:
        df = df.with_columns(pl.col("date").cast(pl.Utf8))
    print(f"  ✅ {len(df):,} bars")
    return df

def _synthetic_data(cfg: Config) -> pl.DataFrame:
    import pandas as pd
    np.random.seed(42)
    dates = pd.date_range(cfg.start, cfg.end, freq="B")
    n = len(dates)
    rets  = np.random.normal(0.0003, 0.012, n)
    close = 1800.0 * np.exp(np.cumsum(rets))
    spread = close * np.random.uniform(0.002, 0.01, n)
    high   = close + spread * np.random.uniform(0.3, 1.0, n)
    low    = close - spread * np.random.uniform(0.3, 1.0, n)
    open_  = np.roll(close, 1) * (1 + np.random.normal(0, 0.002, n))
    open_[0] = close[0]
    volume = np.random.randint(5_000, 50_000, n).astype(float)
    df = pl.DataFrame({
        "date":   [str(d) for d in dates],
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    })
    print(f"  Synthetic data: {len(df):,} bars  (GBM seed=42, Gold-range)")
    return df

def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                period: int = 14) -> np.ndarray:
    """
    Code 1 ATR: True-Range then EWM with alpha=1/period.
    Code 2 used simple EMA RMA — this is the Code 1 version.
    """
    n = len(high)
    hl = high - low
    hc = np.abs(high - np.roll(close, 1)); hc[0] = hl[0]
    lc = np.abs(low  - np.roll(close, 1)); lc[0] = hl[0]
    tr = np.maximum.reduce([hl, hc, lc])

    atr = np.full(n, np.nan)
    alpha = 1.0 / period

    atr[0] = tr[0]
    for i in range(1, n):
        atr[i] = atr[i - 1] + alpha * (tr[i] - atr[i - 1])
    return atr

def compute_trend(high: np.ndarray, low: np.ndarray,
                  swing_len: int) -> np.ndarray:
    """
    Code 1 exact logic:
      raw_ph[t] = H[p]  if H[p] is pivot high confirmed at bar t  (p = t-swing_len)
      raw_pl[t] = L[p]  if L[p] is pivot low  confirmed at bar t

    Trend =  1 (uptrend)   if last_ph > prev_ph  AND last_pl > prev_pl
    Trend = -1 (downtrend) if last_ph < prev_ph  AND last_pl < prev_pl
    Carry forward last non-zero value.
    """
    n = len(high)
    raw_ph = np.full(n, np.nan)
    raw_pl = np.full(n, np.nan)

    for t in range(2 * swing_len, n):
        p = t - swing_len
        if (all(high[p] > high[p - k] for k in range(1, swing_len + 1)) and
                all(high[p] > high[p + k] for k in range(1, swing_len + 1))):
            raw_ph[t] = high[p]
        if (all(low[p] < low[p - k] for k in range(1, swing_len + 1)) and
                all(low[p] < low[p + k] for k in range(1, swing_len + 1))):
            raw_pl[t] = low[p]

    trend = np.zeros(n, dtype=np.int8)
    prev_ph = last_ph = prev_pl = last_pl = np.nan
    cur = 0

    for i in range(n):
        if not np.isnan(raw_ph[i]):
            prev_ph, last_ph = last_ph, raw_ph[i]
        if not np.isnan(raw_pl[i]):
            prev_pl, last_pl = last_pl, raw_pl[i]
        if not any(np.isnan(v) for v in [prev_ph, last_ph, prev_pl, last_pl]):
            if   last_ph > prev_ph and last_pl > prev_pl: cur =  1
            elif last_ph < prev_ph and last_pl < prev_pl: cur = -1
        trend[i] = cur

    last = 0
    for i in range(n):
        if trend[i] != 0:
            last = trend[i]
        else:
            trend[i] = last

    return trend


def compute_trend_smc_swings(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                            swings_length: int) -> np.ndarray:
    """
    LuxAlgo Smart Money Concepts–style *swing* trend bias (trend signal only).

    Ported from the public indicator’s swing leg + structure logic (not order blocks,
    FVGs, or other draws). Same chart license applies to the original script
    (CC BY-NC-SA 4.0, © LuxAlgo). Used here only to set +1 / -1 / 0 bias for
    filtering; primary trade logic remains zone + wick retest + simulation.

    - Leg turns (cf. ``leg(size)``): bar at i-size must exceed all highs (or
      undershoot all lows) in the following ``size`` bars.
    - Bias: turns bullish on ``crossover(close, last_swing_high)``, bearish on
      ``crossunder(close, last_swing_low)`` (strict cross vs prior close).
    """
    n = len(close)
    size = max(2, int(swings_length))
    out = np.zeros(n, dtype=np.int8)

    leg = 0
    swing_high = np.nan
    swing_low = np.nan
    sh_crossed = False
    sl_crossed = False
    bias = 0

    for i in range(n):
        if i >= size:
            wh = float(np.max(high[i - size + 1: i + 1]))
            wl = float(np.min(low[i - size + 1: i + 1]))
            h0 = float(high[i - size])
            l0 = float(low[i - size])
            new_leg_high = h0 > wh
            new_leg_low = l0 < wl
            if new_leg_high:
                leg = 0
                swing_high = h0
                sh_crossed = False
            elif new_leg_low:
                leg = 1
                swing_low = l0
                sl_crossed = False

        if i > 0:
            if not np.isnan(swing_high) and not sh_crossed:
                if close[i] > swing_high and close[i - 1] <= swing_high:
                    bias = 1
                    sh_crossed = True
            if not np.isnan(swing_low) and not sl_crossed:
                if close[i] < swing_low and close[i - 1] >= swing_low:
                    bias = -1
                    sl_crossed = True

        out[i] = bias

    return out


def build_zones(high: np.ndarray, low: np.ndarray,
                atr: np.ndarray, cfg: Config) -> List[dict]:
    """
    Code 1 zone building — strictly no lookahead:
      - pivot at p = t - swing_len
      - confirmed (added to list) at bar t
      - zone ATR taken at t (confirm bar), NOT at p (pivot bar)
      - extreme = L[p] for demand / H[p] for supply (used for SL)
      - trades counter initialised to 0
    """
    n = len(high)
    zones: List[dict] = []

    for t in range(2 * cfg.swing_len, n):
        p = t - cfg.swing_len

        if cfg.trade_supply:
            if (all(high[p] > high[p - k] for k in range(1, cfg.swing_len + 1)) and
                    all(high[p] > high[p + k] for k in range(1, cfg.swing_len + 1))):
                zones.append({
                    "type":        "SUPPLY",
                    "pivot_bar":   p,
                    "confirm_bar": t,
                    "top":         round(high[p], 5),
                    "bot":         round(high[p] - atr[t] * cfg.zone_width, 5),
                    "extreme":     round(high[p], 5),
                    "trades":      0,
                })

        if cfg.trade_demand:
            if (all(low[p] < low[p - k] for k in range(1, cfg.swing_len + 1)) and
                    all(low[p] < low[p + k] for k in range(1, cfg.swing_len + 1))):
                zones.append({
                    "type":        "DEMAND",
                    "pivot_bar":   p,
                    "confirm_bar": t,
                    "top":         round(low[p] + atr[t] * cfg.zone_width, 5),
                    "bot":         round(low[p], 5),
                    "extreme":     round(low[p], 5),
                    "trades":      0,
                })

    zones.sort(key=lambda z: z["confirm_bar"])

    supply_cnt = sum(1 for z in zones if z["type"] == "SUPPLY")
    demand_cnt = sum(1 for z in zones if z["type"] == "DEMAND")
    print(f"  ✅ Supply zones: {supply_cnt} | Demand zones: {demand_cnt} | "
          f"Total: {len(zones)}")
    return zones

def _simulate_trade(entry_bar: int, direction: str,
                    ep: float, sl: float, qty: int,
                    high: np.ndarray, low: np.ndarray,
                    open_: np.ndarray, close: np.ndarray,
                    tod: np.ndarray, dt: np.ndarray,
                    cfg: Config) -> Tuple[float, int, float, float, object, int, str]:
    """
    Exact Code 1 simulate_trade() transplanted into Code 2 style.
    Returns: (total_pnl, partial_qty, partial_pnl, exit_price,
               exit_time, exit_bar, reason)
    """
    n = len(high)
    R = abs(ep - sl)
    if R == 0:
        return 0.0, 0, 0.0, ep, dt[entry_bar], entry_bar, "Zero R"

    cur_sl = sl
    nxt_r  = cfg.partial_r
    partial_done = False
    q_rem  = qty
    p_qty  = 0
    p_pnl  = 0.0
    total_pnl = 0.0
    exit_p = None
    exit_t = None
    exit_bar = n - 1
    reason = "End of Data"

    for k in range(entry_bar + 1, n):
        bh = high[k]; bl = low[k]; bo = open_[k]; bt = dt[k]

        if tod[k] >= cfg.eod_exit_min:
            exit_p = bo; exit_t = bt; exit_bar = k; reason = "EOD Exit"
            diff = (bo - ep) if direction == "LONG" else (ep - bo)
            total_pnl += ((diff - cfg.slippage_pts) * q_rem * cfg.contract_size
                          - cfg.brokerage)
            q_rem = 0
            break

        if direction == "LONG":

            if bl <= cur_sl:
                exit_p = cur_sl; exit_t = bt; exit_bar = k
                reason = "Trail SL" if partial_done else "SL Hit"
                total_pnl += ((cur_sl - ep - cfg.slippage_pts) * q_rem
                               * cfg.contract_size - cfg.brokerage)
                q_rem = 0
                break

            if bh >= ep + nxt_r * R:
                tp = ep + nxt_r * R
                if not partial_done:
                    pq = max(qty // 2, 1)
                    q_rem -= pq
                    p_pnl = ((tp - ep - cfg.slippage_pts) * pq
                              * cfg.contract_size - cfg.brokerage)
                    total_pnl += p_pnl
                    p_qty = pq
                    cur_sl = ep
                    partial_done = True
                else:
                    cur_sl = ep + (nxt_r - cfg.trail_step_r) * R
                nxt_r += cfg.trail_step_r

        else:
            if bh >= cur_sl:
                exit_p = cur_sl; exit_t = bt; exit_bar = k
                reason = "Trail SL" if partial_done else "SL Hit"
                total_pnl += ((ep - cur_sl - cfg.slippage_pts) * q_rem
                               * cfg.contract_size - cfg.brokerage)
                q_rem = 0
                break
            if bl <= ep - nxt_r * R:
                tp = ep - nxt_r * R
                if not partial_done:
                    pq = max(qty // 2, 1)
                    q_rem -= pq
                    p_pnl = ((ep - tp - cfg.slippage_pts) * pq
                              * cfg.contract_size - cfg.brokerage)
                    total_pnl += p_pnl
                    p_qty = pq
                    cur_sl = ep
                    partial_done = True
                else:
                    cur_sl = ep - (nxt_r - cfg.trail_step_r) * R
                nxt_r += cfg.trail_step_r

    if q_rem > 0:
        diff = (close[-1] - ep) if direction == "LONG" else (ep - close[-1])
        total_pnl += ((diff - cfg.slippage_pts) * q_rem * cfg.contract_size
                      - cfg.brokerage)
        exit_p = close[-1]; exit_t = dt[-1]; exit_bar = n - 1

    return total_pnl, p_qty, p_pnl, exit_p, exit_t, exit_bar, reason

def _calc_qty(equity: float, ep: float, sl: float, cfg: Config) -> int:
    """Position size in lots. Default fixed 1.0 lot; set fixed_lots <= 0 to use risk-based sizing."""
    if getattr(cfg, "fixed_lots", 0) and float(cfg.fixed_lots) > 0:
        return max(1, int(round(float(cfg.fixed_lots))))
    risk     = equity * cfg.risk_pct
    per_unit = abs(ep - sl) * cfg.contract_size
    return max(int(risk / per_unit), 1) if per_unit else 1

def _in_session(tod_min: int, cfg: Config) -> bool:
    return cfg.slot_start_min <= tod_min < cfg.slot_end_min

def generate_signals(df: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """
    Zone + retest pipeline (see TradingView “MMA Buy / Sell” reference): supply/demand
    from pivot high/low × ATR width; wick retest then next-bar entry + simulation.

    **Trend filter (required for signals to become trades)** — same intent as charting
    BUY/SELL *with* regime filter:
      - **BUY (demand)** only if trend is **bullish** (internal bias ``+1``).
      - **SELL (supply)** only if trend is **bearish** (internal bias ``-1``).

    Trend source: ``trend_mode == "hh_hl"`` uses pivot HH/HL vs LL/LH with
    ``swing_label_len`` (Pine default 21); zones still use ``swing_len`` (Pine 7).
    ``trend_mode == "smc"`` uses LuxAlgo-style swing structure (separate setting).

    Returns signals DataFrame plus trade log fields after simulation.
    """
    high  = np.asarray(df["high"].to_list(),  dtype=float)
    low   = np.asarray(df["low"].to_list(),   dtype=float)
    close = np.asarray(df["close"].to_list(), dtype=float)
    open_ = np.asarray(df["open"].to_list(),  dtype=float)
    n     = len(high)

    try:
        dates_pd = __import__("pandas").DatetimeIndex(df["date"].to_list())
        tod  = (dates_pd.hour * 60 + dates_pd.minute).values.astype(int)
        dt   = df["date"].to_numpy()
    except Exception:
        tod = np.zeros(n, dtype=int)
        dt  = df["date"].to_numpy()

    print("⏳ Computing ATR (EWM, Code 1 style) …")
    atr = compute_atr(high, low, close, cfg.atr_period)

    tm = getattr(cfg, "trend_mode", "smc") or "smc"
    if tm.lower() in ("hh_hl", "hhhl", "legacy", "pivot"):
        sl_tr = max(2, int(getattr(cfg, "swing_label_len", cfg.swing_len)))
        print("⏳ Trend filter: pivot HH/HL vs LL/LH (Pine swing label length, no lookahead) …")
        print(f"   swing_label_len={sl_tr} (zones still use swing_len={cfg.swing_len})")
        trend = compute_trend(high, low, sl_tr)
    else:
        sl = max(2, int(getattr(cfg, "smc_swings_length", 50)))
        print("⏳ Trend filter: LuxAlgo SMC *swing* bias only (zones & exits unchanged) …")
        print(f"   SMC swing length = {sl} (structure breaks on close vs last swing H/L)")
        trend = compute_trend_smc_swings(close, high, low, sl)
    print(f"  ✅ Up: {(trend==1).sum()} | Down: {(trend==-1).sum()} bars")

    print("⏳ Building zones (confirmed at t, ATR@t) …")
    zones = build_zones(high, low, atr, cfg)

    print("⏳ Scanning + Simulating (Code 1 single-pass) …")
    print(f"   Supply={'ON' if cfg.trade_supply else 'OFF'} | "
          f"Demand={'ON' if cfg.trade_demand else 'OFF'} | "
          f"Retest: wick_touch only | "
          f"Trend: BUY if +1 (bull), SELL if -1 (bear)")

    log: List[dict] = []
    current_equity  = float(cfg.initial_capital)
    active_lock     = -1

    skipped = {
        "no_exit": 0, "no_retest": 0, "eod": 0,
        "session": 0, "active": 0, "trend": 0, "zone_lim": 0,
    }

    for zone in zones:
        ztype = zone["type"]
        top   = zone["top"]
        bot   = zone["bot"]
        ext   = zone["extreme"]
        ci    = zone["confirm_bar"]
        pi    = zone["pivot_bar"]

        s = ci + 1
        if s >= n:
            continue

        if ztype == "SUPPLY":

            inv     = close[s:] > top
            inv_pos = int(np.argmax(inv)) if inv.any() else len(close[s:])

            srch_h = high[s: s + inv_pos]
            if len(srch_h) == 0 or not (srch_h < bot).any():
                skipped["no_exit"] += 1; continue
            exit_pos = int(np.argmax(srch_h < bot))

            rt_h = high[s + exit_pos + 1: s + inv_pos]
            rt_c = close[s + exit_pos + 1: s + inv_pos]
            if len(rt_h) == 0:
                skipped["no_retest"] += 1; continue

            rt_mask = (rt_h >= bot) & (rt_c < bot)
            if not rt_mask.any():
                skipped["no_retest"] += 1; continue

            for rt_pos in np.where(rt_mask)[0]:
                if zone["trades"] >= cfg.zone_max_trades:
                    skipped["zone_lim"] += 1; break

                retest_bar = s + exit_pos + 1 + rt_pos
                entry_bar  = retest_bar + 1
                if entry_bar >= n: break

                if entry_bar <= active_lock:          skipped["active"] += 1; continue
                if tod[entry_bar] >= cfg.eod_exit_min: skipped["eod"] += 1; continue
                if not _in_session(tod[entry_bar], cfg): skipped["session"] += 1; continue
                if trend[retest_bar] != -1:           skipped["trend"] += 1; continue

                ep  = open_[entry_bar]
                sl  = round(ext + cfg.sl_buffer, 5)
                qty = _calc_qty(current_equity, ep, sl, cfg)

                pnl, p_qty, p_pnl, exit_p, exit_t, exit_bar, reason = \
                    _simulate_trade(entry_bar, "SHORT", ep, sl, qty,
                                    high, low, open_, close, tod, dt, cfg)

                current_equity += pnl
                active_lock     = exit_bar
                zone["trades"] += 1

                log.append({
                    "bar_idx":      entry_bar,
                    "direction":    "SELL",
                    "entry":        round(ep, 5),
                    "sl":           round(sl, 5),
                    "tp":           None,
                    "exit_price":   round(float(exit_p), 5) if exit_p is not None else float("nan"),
                    "exit_bar":     exit_bar,
                    "exit_time":    str(exit_t),
                    "pnl":          round(pnl, 2),
                    "qty":          qty,
                    "partial_qty":  p_qty,
                    "partial_pnl":  round(p_pnl, 2),
                    "reason":       reason,
                    "equity_after": round(current_equity, 2),
                    "zone_type":    "SUPPLY",
                    "zone_top":     top,
                    "zone_bottom":  bot,
                    "zone_extreme": ext,
                    "pivot_bar":    pi,
                    "confirm_bar":  ci,
                    "retest_bar":   retest_bar,
                    "trend":        int(trend[retest_bar]),
                    "entry_type":   "wick_touch",
                    "zone_trade_no": zone["trades"],
                })

        else:

            inv     = close[s:] < bot
            inv_pos = int(np.argmax(inv)) if inv.any() else len(close[s:])

            srch_l = low[s: s + inv_pos]
            if len(srch_l) == 0 or not (srch_l > top).any():
                skipped["no_exit"] += 1; continue
            exit_pos = int(np.argmax(srch_l > top))

            rt_l = low[s + exit_pos + 1: s + inv_pos]
            rt_c = close[s + exit_pos + 1: s + inv_pos]
            if len(rt_l) == 0:
                skipped["no_retest"] += 1; continue

            rt_mask = (rt_l <= top) & (rt_c > top)
            if not rt_mask.any():
                skipped["no_retest"] += 1; continue

            for rt_pos in np.where(rt_mask)[0]:
                if zone["trades"] >= cfg.zone_max_trades:
                    skipped["zone_lim"] += 1; break

                retest_bar = s + exit_pos + 1 + rt_pos
                entry_bar  = retest_bar + 1
                if entry_bar >= n: break

                if entry_bar <= active_lock:          skipped["active"] += 1; continue
                if tod[entry_bar] >= cfg.eod_exit_min: skipped["eod"] += 1; continue
                if not _in_session(tod[entry_bar], cfg): skipped["session"] += 1; continue
                if trend[retest_bar] != 1:            skipped["trend"] += 1; continue

                ep  = open_[entry_bar]
                sl  = round(ext - cfg.sl_buffer, 5)
                qty = _calc_qty(current_equity, ep, sl, cfg)

                pnl, p_qty, p_pnl, exit_p, exit_t, exit_bar, reason = \
                    _simulate_trade(entry_bar, "LONG", ep, sl, qty,
                                    high, low, open_, close, tod, dt, cfg)

                current_equity += pnl
                active_lock     = exit_bar
                zone["trades"] += 1

                log.append({
                    "bar_idx":      entry_bar,
                    "direction":    "BUY",
                    "entry":        round(ep, 5),
                    "sl":           round(sl, 5),
                    "tp":           None,
                    "exit_price":   round(float(exit_p), 5) if exit_p is not None else float("nan"),
                    "exit_bar":     exit_bar,
                    "exit_time":    str(exit_t),
                    "pnl":          round(pnl, 2),
                    "qty":          qty,
                    "partial_qty":  p_qty,
                    "partial_pnl":  round(p_pnl, 2),
                    "reason":       reason,
                    "equity_after": round(current_equity, 2),
                    "zone_type":    "DEMAND",
                    "zone_top":     top,
                    "zone_bottom":  bot,
                    "zone_extreme": ext,
                    "pivot_bar":    pi,
                    "confirm_bar":  ci,
                    "retest_bar":   retest_bar,
                    "trend":        int(trend[retest_bar]),
                    "entry_type":   "wick_touch",
                    "zone_trade_no": zone["trades"],
                })

    print(f"\n{'='*60}")
    print(f"  Total Trades        : {len(log)}")
    for k, v in skipped.items():
        labels = {
            "no_exit": "Skipped (no exit)   ",
            "no_retest": "Skipped (no retest) ",
            "eod": "Skipped (EOD)       ",
            "session": "Skipped (session)   ",
            "active": "Skipped (active tr) ",
            "trend": "Skipped (trend)     ",
            "zone_lim": "Skipped (zone lim)  ",
        }
        print(f"  {labels[k]}: {v}")

    tc: Dict[int, int] = {}
    for z in zones:
        tc[z["trades"]] = tc.get(z["trades"], 0) + 1
    print(f"\n  Zone trade# dist    : { {k: tc[k] for k in sorted(tc)} }")
    if log:
        dirs = {}
        for row in log:
            dirs[row["direction"]] = dirs.get(row["direction"], 0) + 1
        print(f"  Direction split     : {dirs}")
    print(f"{'='*60}")

    if not log:
        print("\n❌ No trades generated.")
        return pl.DataFrame()

    sig_df = pl.DataFrame(log)

    sig_df = sig_df.with_columns([
        pl.col("bar_idx").cast(pl.Int64),
        pl.col("exit_bar").cast(pl.Int64),
        pl.col("direction").cast(pl.Utf8),
        pl.col("entry").cast(pl.Float64),
        pl.col("sl").cast(pl.Float64),
        pl.col("exit_price").cast(pl.Float64),
        pl.col("pnl").cast(pl.Float64),
        pl.col("qty").cast(pl.Int64),
        pl.col("equity_after").cast(pl.Float64),
        pl.col("zone_top").cast(pl.Float64),
        pl.col("zone_bottom").cast(pl.Float64),
    ])
    print(f"🎯  {len(sig_df)} signals  "
          f"({sig_df.filter(pl.col('direction')=='BUY').height} BUY  |  "
          f"{sig_df.filter(pl.col('direction')=='SELL').height} SELL)")
    return sig_df

def run_backtest(df: pl.DataFrame, signals_df: pl.DataFrame,
                 cfg: Config) -> Tuple[pl.DataFrame, np.ndarray]:
    """
    Code 1 simulation is done inside generate_signals() (single-pass).
    Here we build the equity curve array expected by Code 2's metrics/plotting.
    """
    n = len(df)
    eq_curve = np.full(n, cfg.initial_capital, dtype=float)

    if signals_df.is_empty():
        return pl.DataFrame(), eq_curve

    trades_df = signals_df.rename({"bar_idx": "entry_bar"})

    eq_val = cfg.initial_capital
    rows   = list(trades_df.iter_rows(named=True))
    rows_sorted = sorted(rows, key=lambda r: r["exit_bar"])
    ptr = 0
    for i in range(n):
        while ptr < len(rows_sorted) and rows_sorted[ptr]["exit_bar"] == i:
            eq_val = rows_sorted[ptr]["equity_after"]
            ptr += 1
        eq_curve[i] = eq_val

    trades_df = trades_df.with_columns(
        pl.when(pl.col("pnl") > 0).then(pl.lit("WIN"))
          .when(pl.col("pnl") < 0).then(pl.lit("LOSS"))
          .otherwise(pl.lit("OPEN"))
          .alias("result")
    )

    print(f"📊  {len(trades_df)} trades packaged")
    return trades_df, eq_curve

def compute_metrics(trades_df: pl.DataFrame,
                    eq_curve: np.ndarray,
                    cfg: Config) -> Dict:
    if trades_df.is_empty() or len(eq_curve) < 2:
        return {}

    ec = np.asarray(eq_curve, dtype=float)
    ec = np.clip(
        np.nan_to_num(ec, nan=cfg.initial_capital,
                      posinf=cfg.initial_capital, neginf=0.0),
        0.0, 1e15,
    )
    returns = np.diff(ec) / np.maximum(ec[:-1], 1e-9)

    peak   = np.maximum.accumulate(ec)
    dd     = (ec - peak) / np.maximum(peak, 1e-9)
    max_dd = float(dd.min())
    in_dd  = dd < 0; dd_dur = cur_dur = 0
    for v in in_dd:
        cur_dur = cur_dur + 1 if v else 0
        dd_dur  = max(dd_dur, cur_dur)

    wins   = trades_df.filter(pl.col("result") == "WIN")
    losses = trades_df.filter(pl.col("result") == "LOSS")
    total  = len(trades_df)
    nw, nl = len(wins), len(losses)

    win_rate  = nw / total if total else 0.0
    avg_win   = float(wins["pnl"].mean()   or 0) if nw else 0.0
    avg_loss  = float(losses["pnl"].mean() or 0) if nl else 0.0
    gross_p   = float(wins["pnl"].sum()    or 0)
    gross_l   = abs(float(losses["pnl"].sum() or 0))
    profit_f  = (gross_p / gross_l) if gross_l > 1e-9 else 9999.99
    if not np.isfinite(profit_f): profit_f = 9999.99
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

    try:
        import pandas as pd
        exit_dates = pd.to_datetime(trades_df["exit_time"].to_list()).date
        pnls_arr   = np.asarray(trades_df["pnl"].to_list(), dtype=float)
        daily_map: Dict = {}
        for d, p in zip(exit_dates, pnls_arr):
            daily_map[d] = daily_map.get(d, 0.0) + p
        idx   = pd.date_range(min(daily_map), max(daily_map), freq="B")
        daily = np.array([daily_map.get(d.date(), 0.0) for d in idx])
        sharpe = (float(daily.mean() / daily.std() * np.sqrt(252))
                  if daily.std() > 0 else 0.0)
    except Exception:
        ann = {"5m": 365*24*12, "1m": 365*24*60, "1h": 365*24, "1d": 365}.get(
            cfg.interval, 365*24*12)
        sharpe = float(
            returns.mean() / returns.std() * np.sqrt(ann)
            if len(returns) > 1 and returns.std() > 0 else 0.0
        )
    sharpe = float(np.clip(sharpe, -50.0, 50.0))

    try:
        import pandas as pd
        s_d = pd.Timestamp(str(trades_df["entry_bar"][0]))
        e_d = pd.Timestamp(str(trades_df["exit_time"][-1]))
        yrs = max((e_d - s_d).days / 365, 0.01)
    except Exception:
        n_steps = max(len(returns), 1)
        ann2    = {"5m": 365*24*12}.get(cfg.interval, 365)
        yrs     = n_steps / max(ann2, 1e-9)
    try:
        cagr = float((ec[-1] / max(cfg.initial_capital, 1e-9)) ** (1 / yrs) - 1) * 100
        if not np.isfinite(cagr): cagr = 0.0
    except Exception:
        cagr = 0.0

    total_return = (ec[-1] - cfg.initial_capital) / max(cfg.initial_capital, 1e-9) * 100
    net_pnl      = float(trades_df["pnl"].sum() or 0)
    recovery_f   = net_pnl / abs(max_dd * cfg.initial_capital) if max_dd != 0 else 0.0

    neg_r = returns[returns < 0]
    downside_std = float(np.std(neg_r)) if len(neg_r) else 0.0
    ann3  = {"5m": 365*24*12, "1m": 365*24*60, "1h": 365*24, "1d": 365}.get(
        cfg.interval, 365*24*12)
    sortino = float(
        returns.mean() / downside_std * np.sqrt(ann3)
        if downside_std > 1e-12 else 0.0
    )
    sortino = float(np.clip(sortino, -50.0, 50.0))
    calmar  = float(np.clip(total_return / (abs(max_dd) * 100)
                            if max_dd != 0 else 0.0, -1e4, 1e4))
    var_95  = float(np.percentile(returns, 5)) if len(returns) else 0.0
    cvar_95 = float(returns[returns <= var_95].mean()) if len(returns[returns <= var_95]) else 0.0

    durations = np.asarray(
        (trades_df["exit_bar"] - trades_df["entry_bar"]).to_list(), dtype=float
    )
    exposure_pct = min(durations.clip(0).sum() / max(len(ec), 1) * 100, 100.0)

    def _max_consec(lst: List[str], val: str) -> int:
        mx = cur = 0
        for x in lst:
            cur = cur + 1 if x == val else 0
            mx = max(mx, cur)
        return mx

    results = trades_df["result"].to_list()

    mws = mls = cw = cl = 0
    for p in trades_df["pnl"].to_list():
        if   p > 0: cw += 1; cl = 0; mws = max(mws, cw)
        elif p < 0: cl += 1; cw = 0; mls = max(mls, cl)
        else:       cw = cl = 0

    return dict(
        total_trades    = total,
        wins            = nw,
        losses          = nl,
        open_trades     = total - nw - nl,
        win_rate        = win_rate,
        avg_win         = avg_win,
        avg_loss        = avg_loss,
        largest_win     = float(wins["pnl"].max()   or 0) if nw else 0.0,
        largest_loss    = float(losses["pnl"].min() or 0) if nl else 0.0,
        total_pnl       = net_pnl,
        gross_profit    = gross_p,
        gross_loss      = gross_l,
        profit_factor   = profit_f,
        expectancy      = expectancy,
        initial_capital = cfg.initial_capital,
        final_equity    = float(min(ec[-1], 1e15)),
        total_return_pct= float(np.clip(total_return, -1e6, 1e6)),
        cagr_pct        = float(np.clip(cagr, -1e4, 1e4)),
        max_drawdown_pct= max_dd * 100,
        max_dd_duration = dd_dur,
        recovery_factor = recovery_f,
        sharpe_ratio    = sharpe,
        sortino_ratio   = sortino,
        calmar_ratio    = calmar,
        var_95_pct      = var_95 * 100,
        cvar_95_pct     = cvar_95 * 100,
        avg_trade_bars  = float(durations.mean()) if len(durations) else 0.0,
        median_trade_bars = float(np.median(durations)) if len(durations) else 0.0,
        exposure_pct    = exposure_pct,
        max_consec_wins = mws,
        max_consec_losses = mls,
        risk_pct        = cfg.risk_pct,
        partial_r       = cfg.partial_r,
        trail_step_r    = cfg.trail_step_r,
    )

def print_metrics(m: Dict, cfg: Config) -> None:
    if not m:
        print("No metrics to display."); return

    W = "\033[0m"; B = "\033[1m"; G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
    sep = "─" * 56

    def pct(v):  return f"{v:+.2f}%"
    def dol(v):  return f"${v:,.2f}"
    def num(v):  return f"{v:.4f}"
    def pos(v, fn=dol):
        col = G if v >= 0 else R
        return f"{col}{fn(v)}{W}"

    print(f"\n{B}{'═'*56}{W}")
    print(f"{B}   MMA S&D — MERGED  (v9 logic | v2 framework){W}")
    print(f"{B}   {cfg.ticker} | {cfg.interval}{W}")
    print(f"{B}   Demand Only | Wick Touch Only | Zone Max 1{W}")
    print(f"{B}   Session : {cfg.slot_start_min//60}:00 – {cfg.slot_end_min//60}:00 UTC{W}")
    _tm = getattr(cfg, "trend_mode", "smc")
    if str(_tm).lower() in ("hh_hl", "hhhl", "legacy", "pivot"):
        print(f"{B}   Trend   : {_tm}  HH/HL pivots len={cfg.swing_label_len}  "
              f"→ BUY only +1 | SELL only -1{W}")
    else:
        print(f"{B}   Trend   : {_tm}  SMC swings={getattr(cfg, 'smc_swings_length', 50)}  "
              f"→ BUY only +1 | SELL only -1{W}")
    print(f"{B}   Partial : {cfg.partial_r}R (50%) → SL BE → Trail {cfg.trail_step_r}R{W}")
    print(f"{B}   Size    : {cfg.fixed_lots:g} lot(s) fixed × contract {cfg.contract_size}{W}")
    print(f"{B}{'═'*56}{W}")

    print(f"\n{Y}  TRADE SUMMARY{W}")
    print(sep)
    print(f"  Total Trades        {m['total_trades']:>16}")
    print(f"  Wins                {G}{m['wins']:>16}{W}")
    print(f"  Losses              {R}{m['losses']:>16}{W}")
    print(f"  Win Rate            {G if m['win_rate']>=0.5 else R}"
          f"{m['win_rate']*100:>15.1f}%{W}")
    print(f"  Max Consec. Wins    {m['max_consec_wins']:>16}")
    print(f"  Max Consec. Losses  {m['max_consec_losses']:>16}")

    print(f"\n{Y}  PnL BREAKDOWN{W}")
    print(sep)
    print(f"  Initial Capital     {dol(m['initial_capital']):>16}")
    print(f"  Final Equity        {pos(m['final_equity']):>16}")
    print(f"  Total PnL           {pos(m['total_pnl']):>16}")
    print(f"  Total Return        {G if m['total_return_pct']>=0 else R}"
          f"{pct(m['total_return_pct']):>16}{W}")
    print(f"  CAGR                {pct(m['cagr_pct']):>16}")
    print(f"  Gross Profit        {G}{dol(m['gross_profit']):>16}{W}")
    print(f"  Gross Loss          {R}{dol(m['gross_loss']):>16}{W}")
    print(f"  Avg Win             {G}{dol(m['avg_win']):>16}{W}")
    print(f"  Avg Loss            {R}{dol(m['avg_loss']):>16}{W}")
    print(f"  Largest Win         {G}{dol(m['largest_win']):>16}{W}")
    print(f"  Largest Loss        {R}{dol(m['largest_loss']):>16}{W}")
    print(f"  Expectancy/Trade    {pos(m['expectancy']):>16}")
    print(f"  Profit Factor       {num(m['profit_factor']):>16}")

    print(f"\n{Y}  RISK METRICS{W}")
    print(sep)
    print(f"  Max Drawdown %      {R}{pct(m['max_drawdown_pct']):>16}{W}")
    print(f"  Max DD Duration     {m['max_dd_duration']:>15} bars")
    print(f"  Recovery Factor     {num(m['recovery_factor']):>16}")
    print(f"  Sharpe (daily)      {num(m['sharpe_ratio']):>16}")
    print(f"  Sortino Ratio       {num(m['sortino_ratio']):>16}")
    print(f"  Calmar Ratio        {num(m['calmar_ratio']):>16}")
    print(f"  VaR (95%)           {pct(m['var_95_pct']):>16}")
    print(f"  CVaR (95%)          {pct(m['cvar_95_pct']):>16}")
    print(f"  Avg Trade Bars      {m['avg_trade_bars']:>16.2f}")
    print(f"  Market Exposure     {pct(m['exposure_pct']):>16}")
    print(f"\n{B}{'═'*56}{W}\n")

def save_metrics_report(m: Dict, cfg: Config) -> None:
    if not m: return
    out_csv = os.path.join(cfg.output_dir, "metrics.csv")
    out_txt = os.path.join(cfg.output_dir, "metrics.txt")
    pl.DataFrame([m]).write_csv(out_csv)
    with open(out_txt, "w", encoding="utf-8") as f:
        for k, v in m.items():
            f.write(f"{k}: {v}\n")
    print(f"  Metrics saved → {out_csv}")

def save_excel(trades_df: pl.DataFrame, cfg: Config) -> None:
    try:
        import pandas as pd
        out_df = trades_df.to_pandas()
        out_df.insert(0, "Trade#", range(1, len(out_df) + 1))
        tr_lbl = {1: "Uptrend", -1: "Downtrend", 0: "Neutral"}
        if "trend" in out_df.columns:
            out_df["trend"] = out_df["trend"].map(tr_lbl).fillna(out_df["trend"])
        out_df["pnl_fmt"]    = out_df["pnl"].apply(_fmt)
        out_df["equity_fmt"] = out_df["equity_after"].apply(_fmt)
        xlsx = os.path.join(cfg.output_dir, f"MMA_SD_merged_{cfg.interval}.xlsx")
        out_df.to_excel(xlsx, index=False)
        print(f"📁  Excel saved: {xlsx}")
    except Exception as e:
        print(f"⚠️  Excel export failed: {e}")

def plot_results(df: pl.DataFrame,
                 signals_df: pl.DataFrame,
                 trades_df: pl.DataFrame,
                 eq_curve: np.ndarray,
                 metrics: Dict,
                 cfg: Config) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import matplotlib.gridspec as gridspec
        from matplotlib.ticker import FuncFormatter
    except Exception as e:
        print(f"  Plotting skipped: {e}"); return

    if trades_df.is_empty():
        print("  Nothing to plot."); return

    close = np.asarray(df["close"].to_list(), dtype=float)
    n     = len(close)
    bars  = np.arange(n)

    eq_arr = np.asarray(eq_curve, dtype=float)
    eq_full = eq_arr if len(eq_arr) == n else np.interp(
        np.arange(n), np.linspace(0, n - 1, len(eq_arr)), eq_arr
    )
    peak_full = np.maximum.accumulate(eq_full)
    dd_full   = (eq_full - peak_full) / np.maximum(peak_full, 1e-9) * 100

    try:
        import pandas as pd
        mp_df  = trades_df.to_pandas()
        mp_df["month"] = pd.to_datetime(mp_df["exit_time"].astype(str)).dt.to_period("M")
        mp     = mp_df.groupby("month")["pnl"].sum()
        wm     = sum(1 for v in mp.values if v >= 0)
        mp_vals  = mp.values
        mp_labels = [f"{p.year}.{p.month:02d}" if p.month == 1
                     else f"{p.month:02d}" for p in mp.index]
    except Exception:
        mp_vals = np.array([]); mp_labels = []; wm = 0

    DARK = "#0d1117"; PANEL = "#161b22"; TEXT = "#e6edf3"; GRID = "#21262d"
    GREEN = "#3fb950"; RED = "#f85149"; BLUE = "#58a6ff"
    YELLOW = "#d29922"; ORANGE = "#f0883e"

    fig = plt.figure(figsize=(18, 18), facecolor=DARK)
    gs  = gridspec.GridSpec(
        5, 3, figure=fig, hspace=0.45, wspace=0.35,
        height_ratios=[3, 1.2, 1.2, 1.2, 1.3],
    )
    ax_price = fig.add_subplot(gs[0, :])
    ax_eq    = fig.add_subplot(gs[1, :])
    ax_dd    = fig.add_subplot(gs[2, :])
    ax_dist  = fig.add_subplot(gs[3, 0])
    ax_wl    = fig.add_subplot(gs[3, 1])
    ax_rr    = fig.add_subplot(gs[3, 2])
    ax_month = fig.add_subplot(gs[4, 0])
    ax_roll  = fig.add_subplot(gs[4, 1])
    ax_stats = fig.add_subplot(gs[4, 2])

    def style_ax(ax, title=""):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=8)
        for spine in ax.spines.values(): spine.set_color(GRID)
        ax.grid(color=GRID, linewidth=0.5, alpha=0.6)
        if title: ax.set_title(title, color=TEXT, fontsize=10, fontweight="bold", pad=6)

    view  = min(n, 4000); start = n - view
    style_ax(ax_price, f"{cfg.interval} — Recent {view} bars")
    ax_price.plot(bars[start:], close[start:], color=BLUE, linewidth=0.9, alpha=0.95)
    for t in list(trades_df.iter_rows(named=True)):
        eb, xb = int(t["entry_bar"]), int(t["exit_bar"])
        if eb < start and xb < start: continue
        col = GREEN if t["result"] == "WIN" else (RED if t["result"] == "LOSS" else YELLOW)
        mk  = "^" if t["direction"] == "BUY" else "v"
        ax_price.scatter(eb, t["entry"],     color=col, s=26, marker=mk, zorder=5, alpha=0.75)
        ax_price.scatter(xb, t["exit_price"], color=col, s=24, marker="x", zorder=5, alpha=0.75)
        ax_price.plot([eb, xb], [t["entry"], t["exit_price"]],
                      color=col, linewidth=0.45, alpha=0.25, zorder=4)
    ax_price.legend(
        handles=[mpatches.Patch(color=GREEN, label="Win"), mpatches.Patch(color=RED, label="Loss")],
        facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="upper left",
    )
    ax_price.set_xlim(start, n); ax_price.set_ylabel("Price", color=TEXT, fontsize=9)

    style_ax(ax_eq, "Equity Curve (Compounding)")
    ax_eq.plot(bars, eq_full, color=GREEN, linewidth=1.2)
    ax_eq.fill_between(bars, cfg.initial_capital, eq_full,
                        where=eq_full >= cfg.initial_capital, alpha=0.15, color=GREEN)
    ax_eq.fill_between(bars, cfg.initial_capital, eq_full,
                        where=eq_full <  cfg.initial_capital, alpha=0.15, color=RED)
    ax_eq.axhline(cfg.initial_capital, color=TEXT, linewidth=0.6, linestyle="--", alpha=0.5)
    ax_eq.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax_eq.set_xlim(0, n); ax_eq.set_ylabel("Equity ($)", color=TEXT, fontsize=9)

    style_ax(ax_dd, "Drawdown (%)")
    ax_dd.fill_between(bars, dd_full, 0, color=RED, alpha=0.35)
    ax_dd.plot(bars, dd_full, color=RED, linewidth=0.7)
    ax_dd.axhline(0, color=TEXT, linewidth=0.5, alpha=0.4)
    ax_dd.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}%"))
    ax_dd.set_xlim(0, n); ax_dd.set_ylabel("Drawdown", color=TEXT, fontsize=9)

    style_ax(ax_dist, "Trade PnL Distribution")
    pnls = np.asarray(trades_df["pnl"].to_list(), dtype=float)
    bins = min(30, max(5, len(pnls) // 3))
    ax_dist.hist(pnls[pnls >= 0], bins=max(bins//2,1), color=GREEN, alpha=0.75, label="Wins", edgecolor=GRID)
    ax_dist.hist(pnls[pnls <  0], bins=max(bins//2,1), color=RED,   alpha=0.75, label="Losses", edgecolor=GRID)
    ax_dist.axvline(0, color=TEXT, linewidth=0.8, linestyle="--", alpha=0.5)
    ax_dist.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    ax_dist.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax_dist.set_xlabel("PnL ($)", color=TEXT, fontsize=8)

    style_ax(ax_wl, "Win / Loss Breakdown")
    buy_w  = trades_df.filter((pl.col("direction")=="BUY")  & (pl.col("result")=="WIN")).height
    buy_l  = trades_df.filter((pl.col("direction")=="BUY")  & (pl.col("result")=="LOSS")).height
    sell_w = trades_df.filter((pl.col("direction")=="SELL") & (pl.col("result")=="WIN")).height
    sell_l = trades_df.filter((pl.col("direction")=="SELL") & (pl.col("result")=="LOSS")).height
    x = np.arange(2); w = 0.35
    ax_wl.bar(x - w/2, [buy_w,  buy_l],  w, label="BUY",  color=GREEN, alpha=0.8)
    ax_wl.bar(x + w/2, [sell_w, sell_l], w, label="SELL", color=RED,   alpha=0.8)
    ax_wl.set_xticks(x); ax_wl.set_xticklabels(["Wins", "Losses"], color=TEXT, fontsize=9)
    ax_wl.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    wr = metrics.get("win_rate", 0) * 100
    ax_wl.annotate(f"Win Rate: {wr:.1f}%", xy=(0.5, 0.92), xycoords="axes fraction",
                   ha="center", color=GREEN if wr >= 50 else RED, fontsize=10, fontweight="bold")

    style_ax(ax_rr, "Rolling 50-Trade Return (%)")
    trade_ec  = np.asarray(trades_df["equity_after"].to_list(), dtype=float)
    trade_ret = np.diff(np.insert(trade_ec, 0, cfg.initial_capital)) / \
                np.maximum(np.insert(trade_ec, 0, cfg.initial_capital)[:-1], 1e-9)
    if len(trade_ret):
        ww = min(50, len(trade_ret))
        roll = np.convolve(trade_ret, np.ones(ww)/ww, mode="valid") * 100.0
        ax_rr.plot(np.arange(len(roll)), roll, color=ORANGE, linewidth=1.0)
        ax_rr.axhline(0, color=TEXT, linewidth=0.6, linestyle="--", alpha=0.5)
    ax_rr.set_ylabel("%", color=TEXT, fontsize=8)

    if len(mp_vals):
        mc = [GREEN if v >= 0 else RED for v in mp_vals]
        style_ax(ax_month,
                 f"Monthly PnL  |  Profitable: {wm}/{len(mp_vals)} "
                 f"({wm/len(mp_vals)*100:.0f}%)")
        ax_month.bar(range(len(mp_vals)), mp_vals, color=mc, edgecolor="white", lw=0.4)
        ax_month.axhline(0, color="white", lw=0.7)
        ax_month.set_xticks(range(len(mp_vals)))
        ax_month.set_xticklabels(mp_labels, rotation=90, fontsize=7, color=TEXT)
        ax_month.set_ylabel("PnL ($)", color=TEXT, fontsize=8)
    else:
        style_ax(ax_month, "Monthly PnL")

    style_ax(ax_roll, "Rolling 50 Trades Win Rate (%)")
    is_win = np.array([1.0 if x == "WIN" else 0.0
                       for x in trades_df["result"].to_list()], dtype=float)
    if len(is_win):
        ww = min(50, len(is_win))
        roll_wr = np.convolve(is_win, np.ones(ww)/ww, mode="valid") * 100.0
        ax_roll.plot(np.arange(len(roll_wr)), roll_wr, color=BLUE, linewidth=1.0)
        ax_roll.axhline(50, color=YELLOW, linewidth=0.7, linestyle="--", alpha=0.6)
    ax_roll.set_ylim(0, 100); ax_roll.set_ylabel("%", color=TEXT, fontsize=8)

    ax_stats.set_facecolor(PANEL)
    for spine in ax_stats.spines.values(): spine.set_color(GRID)
    ax_stats.set_xticks([]); ax_stats.set_yticks([])
    ax_stats.set_title("Key Metrics", color=TEXT, fontsize=10, fontweight="bold", pad=6)
    if metrics:
        rows = [
            ("Total Trades",      f"{metrics['total_trades']}"),
            ("Win Rate",          f"{metrics['win_rate']*100:.1f}%"),
            ("Profit Factor",     f"{metrics['profit_factor']:.3f}"),
            ("Sharpe (daily)",    f"{metrics['sharpe_ratio']:.3f}"),
            ("Sortino",           f"{metrics['sortino_ratio']:.3f}"),
            ("Calmar",            f"{metrics['calmar_ratio']:.3f}"),
            ("CAGR",              f"{metrics['cagr_pct']:+.2f}%"),
            ("Total Return",      f"{metrics['total_return_pct']:+.2f}%"),
            ("Max Drawdown",      f"{metrics['max_drawdown_pct']:.2f}%"),
            ("Recovery Factor",   f"{metrics['recovery_factor']:.2f}"),
            ("VaR 95%",           f"{metrics['var_95_pct']:+.2f}%"),
            ("Avg Win",           f"${metrics['avg_win']:,.2f}"),
            ("Avg Loss",          f"${metrics['avg_loss']:,.2f}"),
            ("Expectancy",        f"${metrics['expectancy']:,.2f}"),
            ("Gross Profit",      f"${metrics['gross_profit']:,.2f}"),
            ("Gross Loss",        f"${metrics['gross_loss']:,.2f}"),
            ("Exposure",          f"{metrics['exposure_pct']:.1f}%"),
            ("Max Consec. Wins",  f"{metrics['max_consec_wins']}"),
            ("Max Consec. Loss",  f"{metrics['max_consec_losses']}"),
        ]
        y_step = 1.0 / (len(rows) + 1)
        for idx, (label, val) in enumerate(rows):
            y = 1.0 - (idx + 1) * y_step
            ax_stats.text(0.05, y, label, color=TEXT, fontsize=8,
                          transform=ax_stats.transAxes, va="center")
            val_col = TEXT
            try:
                nv = float(val.replace("%","").replace("$","").replace(",","").replace("+",""))
                if label in ("Max Drawdown","Avg Loss","Gross Loss","Max Consec. Loss"):
                    val_col = RED if nv < 0 else TEXT
                elif label == "Win Rate":
                    val_col = GREEN if nv >= 50 else RED
                else:
                    val_col = GREEN if nv >= 0 else RED
            except Exception:
                pass
            ax_stats.text(0.62, y, val, color=val_col, fontsize=8,
                          transform=ax_stats.transAxes, va="center", fontweight="bold")

    fig.suptitle(
        f"MMA S&D Merged  ─  {cfg.ticker}  [{cfg.interval}]\n"
        f"WR:{wr:.1f}%  PF:{metrics.get('profit_factor',0):.2f}  "
        f"Sharpe:{metrics.get('sharpe_ratio',0):.2f}  "
        f"CAGR:{metrics.get('cagr_pct',0):.1f}%  "
        f"MaxDD:{metrics.get('max_drawdown_pct',0):.1f}%  "
        f"Trades:{metrics.get('total_trades',0)}",
        color=TEXT, fontsize=11, fontweight="bold", y=0.995,
    )
    plt.savefig(cfg.save_plot, dpi=200, bbox_inches="tight",
                facecolor=DARK, edgecolor="none")
    print(f"📈  Chart saved → {cfg.save_plot}")
    plt.close(fig)

def _build_combined_metrics_table(summary_df: pl.DataFrame, pick_by: str) -> pl.DataFrame:
    if summary_df.is_empty():
        return pl.DataFrame()
    cols_need = [
        "symbol", "timeframe", "bars", "total_trades", "wins", "losses", "win_rate",
        "total_return_pct", "max_drawdown_pct", "sharpe_ratio",
        "profit_factor", "final_equity",
    ]
    df = summary_df
    if "symbol" not in df.columns:
        df = df.with_columns(pl.lit("SINGLE").alias("symbol"))
    for c in cols_need:
        if c not in df.columns:
            df = df.with_columns(pl.lit(None).alias(c))
    return (
        df.select(cols_need)
        .with_columns(
            pl.col("total_trades").fill_null(0).cast(pl.Int64),
            pl.col("wins").fill_null(0).cast(pl.Int64),
            pl.col("losses").fill_null(0).cast(pl.Int64),
            pl.col("win_rate").cast(pl.Float64).mul(100).round(2).alias("win_rate_pct"),
            pl.col("total_return_pct").cast(pl.Float64).round(2),
            pl.col("max_drawdown_pct").cast(pl.Float64).round(2),
            pl.col("sharpe_ratio").cast(pl.Float64).round(3),
            pl.col("profit_factor").cast(pl.Float64).round(3),
            pl.col("final_equity").cast(pl.Float64).round(2),
        )
        .drop("win_rate")
        .sort(pick_by, descending=True)
    )

def _fmt_cell_for_table(v: object) -> str:
    if v is None:
        return "—"
    try:
        if isinstance(v, float) and v != v:
            return "—"
    except Exception:
        pass
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)

def save_combined_metrics_table_png(table: pl.DataFrame, png_path: str, *,
                                   title: str = "", pick_by: str = "") -> None:
    if table.is_empty():
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"⚠️  Combined metrics PNG skipped: {e}")
        return

    col_labels = list(table.columns)
    cell_text = [
        [_fmt_cell_for_table(v) for v in row]
        for row in table.iter_rows(named=False)
    ]
    nrows, ncols = len(cell_text), len(col_labels)
    fig_h = float(max(4.5, min(32.0, 0.38 * (nrows + 1) + 1.8)))
    fig_w = float(max(11.0, min(22.0, 1.35 * ncols + 2.5)))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="#0d1117")
    ax.axis("off")
    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        loc="upper center",
        colColours=["#21262d"] * ncols,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1.0, 1.35)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#30363d")
        if r == 0:
            cell.set_text_props(color="#e6edf3", fontweight="bold")
            cell.set_facecolor("#21262d")
        else:
            cell.set_facecolor("#161b22" if r % 2 else "#0d1117")
            cell.set_text_props(color="#e6edf3")
    ttl = title or f"MMA S&D — combined backtest (sorted by {pick_by})"
    ax.set_title(ttl, color="#e6edf3", fontsize=11, fontweight="bold", pad=14)
    fig.text(
        0.5, 0.01,
        "Note: max_drawdown_pct is negative (% below equity peak). "
        "win_rate_pct=0 with wins=0 means every trade lost; see wins/losses columns.",
        ha="center", fontsize=7, color="#8b949e",
    )
    plt.subplots_adjust(bottom=0.06)
    plt.savefig(png_path, dpi=200, bbox_inches="tight",
                facecolor="#0d1117", edgecolor="none")
    plt.close(fig)
    print(f"🏁  Combined table PNG → {png_path}")

def save_combined_metrics_report(summary_df: pl.DataFrame, output_dir: str,
                                 pick_by: str) -> None:
    if summary_df.is_empty():
        return
    table = _build_combined_metrics_table(summary_df, pick_by)
    if table.is_empty():
        return
    csv_path = os.path.join(output_dir, "combined_metrics_table.csv")
    table.write_csv(csv_path)
    print(f"🏁  Combined table CSV → {csv_path}")
    save_combined_metrics_table_png(
        table,
        os.path.join(output_dir, "combined_metrics_table.png"),
        title=f"MMA S&D — combined metrics (sort: {pick_by})",
        pick_by=pick_by,
    )

def _backtest_core(data_dict: dict, swing_len: int, zone_width: float,
                   partial_r: float, cfg_base: Config) -> dict:
    cfg_tmp          = Config(**cfg_base.__dict__)
    cfg_tmp.swing_len  = swing_len
    cfg_tmp.zone_width = zone_width
    cfg_tmp.partial_r  = partial_r
    cfg_tmp.output_dir = cfg_base.output_dir

    df_tmp = pl.DataFrame(data_dict)
    sigs   = generate_signals(df_tmp, cfg_tmp)
    if sigs.is_empty():
        return dict(swing_len=swing_len, zone_width=zone_width, partial_r=partial_r,
                    sharpe=0.0, total_return=0.0, max_dd=0.0,
                    profit_factor=0.0, win_rate=0.0, total_trades=0)
    trades, eq = run_backtest(df_tmp, sigs, cfg_tmp)
    m = compute_metrics(trades, eq, cfg_tmp)
    return dict(
        swing_len=swing_len, zone_width=zone_width, partial_r=partial_r,
        sharpe=m.get("sharpe_ratio", 0),
        total_return=m.get("total_return_pct", 0),
        max_dd=m.get("max_drawdown_pct", 0),
        profit_factor=m.get("profit_factor", 0),
        win_rate=m.get("win_rate", 0),
        total_trades=m.get("total_trades", 0),
    )

def optimize_params(df: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Grid-search: swing_len × zone_width × partial_r (Code 1 key params)."""
    try:
        import ray
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, log_to_driver=False)
        has_ray = True
    except ImportError:
        has_ray = False

    data_dict = {c: df[c].to_list() for c in df.columns}
    combos = [
        (sl, zw, pr)
        for sl in cfg.opt_swing_len
        for zw in cfg.opt_zone_width
        for pr in cfg.opt_rr
    ]
    total = len(combos)
    print(f"\n🔍  Optimising {total} combinations (swing_len × zone_width × partial_r) …")

    results = []
    if has_ray:
        @ray.remote
        def _remote(dd, sl, zw, pr, cb):
            return _backtest_core(dd, sl, zw, pr, cb)
        futures = [_remote.remote(data_dict, sl, zw, pr, cfg) for sl, zw, pr in combos]
        results = ray.get(futures)
        ray.shutdown()
    else:
        for k, (sl, zw, pr) in enumerate(combos):
            r = _backtest_core(data_dict, sl, zw, pr, cfg)
            results.append(r)
            print(f"  {k+1}/{total}  SL={sl} ZW={zw} PR={pr}  "
                  f"→ Sharpe={r['sharpe']:.3f}  Return={r['total_return']:.1f}%", end="\r")

    opt_df = pl.DataFrame(results).sort("sharpe", descending=True)
    print(f"\n\n{'─'*60}")
    print("  TOP 10 PARAMETER COMBINATIONS (by Sharpe)")
    print(f"{'─'*60}")
    print(opt_df.head(10))
    out_opt = os.path.join(cfg.output_dir, "mma_optimization_results.csv")
    opt_df.write_csv(out_opt)
    print(f"💾  Saved → {out_opt}")
    return opt_df

def _run_one(df_in: pl.DataFrame, cfg_in: Config,
             run_label: str) -> Tuple[Dict, pl.DataFrame]:
    print(f"\n⏱️  Testing {run_label}  ({len(df_in):,} bars)")
    signals_df          = generate_signals(df_in, cfg_in)
    trades_df, eq_curve = run_backtest(df_in, signals_df, cfg_in)
    metrics             = compute_metrics(trades_df, eq_curve, cfg_in)
    print_metrics(metrics, cfg_in)
    plot_results(df_in, signals_df, trades_df, eq_curve, metrics, cfg_in)
    save_metrics_report(metrics, cfg_in)
    if not trades_df.is_empty():
        out_trades = os.path.join(cfg_in.output_dir, "trades.csv")
        trades_df.write_csv(out_trades)
        print(f"  Trade log → {out_trades}")
        save_excel(trades_df, cfg_in)
    return metrics, trades_df

def main():
    parser = argparse.ArgumentParser(
        description="MMA S&D Merged — v9 logic inside v2 framework"
    )
    parser.add_argument("--ticker",       default="XAUUSD_M5.csv")
    parser.add_argument("--interval",     default="5m")
    parser.add_argument("--start",        default="2020-01-01")
    parser.add_argument("--end",          default="2024-12-31")
    parser.add_argument("--swing-len",    type=int,   default=7,
                        help="Zone strength (Pine Zone Strength); pivot length for S&D zones")
    parser.add_argument("--swing-label-len", type=int, default=21,
                        help="Pine Swing Label Length; HH/HL trend pivots when --trend-mode hh_hl")
    parser.add_argument("--zone-width",   type=float, default=1.2)
    parser.add_argument("--atr",          type=int,   default=14)
    parser.add_argument("--sl-buffer",    type=float, default=0.2)
    parser.add_argument("--capital",      type=float, default=100_000)
    parser.add_argument("--risk-pct",     type=float, default=1.0,
                        help="Risk %% per trade (only if --lots 0)")
    parser.add_argument("--lots",         type=float, default=1.0,
                        help="Fixed lot size per trade (default 1.0); use 0 for risk-based sizing")
    parser.add_argument("--contract",     type=float, default=100.0)
    parser.add_argument("--brokerage",    type=float, default=5.0)
    parser.add_argument("--slippage",     type=float, default=0.3)
    parser.add_argument("--partial-r",    type=float, default=1.5)
    parser.add_argument("--trail-step",   type=float, default=1.0)
    parser.add_argument("--slot-start",   type=int,   default=10,
                        help="Session start hour UTC")
    parser.add_argument("--slot-end",     type=int,   default=23,
                        help="Session end hour UTC")
    parser.add_argument("--trade-supply", action="store_true", default=False)
    parser.add_argument("--trade-demand", action="store_true", default=True)
    parser.add_argument("--zone-max",     type=int,   default=1)
    parser.add_argument(
        "--trend-mode",
        default="smc",
        choices=["smc", "hh_hl"],
        help="Trend filter only: smc = LuxAlgo SMC swing bias; hh_hl = legacy HH/HL pivots",
    )
    parser.add_argument(
        "--smc-swings-length",
        type=int,
        default=50,
        help="SMC swing leg length (matches LuxAlgo swing structure default 50)",
    )
    parser.add_argument("--optimize",     action="store_true")
    parser.add_argument("--output-dir",   default="v2_all_data_results")
    parser.add_argument("--output",       default="")
    parser.add_argument(
        "--timeframes",
        default="1m,3m,5m,15m,30m,1h",
        help="Comma-separated TFs (default 1m,3m,5m,15m,30m,1h). Use 'all' for every native TF found.",
    )
    parser.add_argument("--pick-by",      default="total_return_pct",
                        choices=["total_return_pct","sharpe_ratio","profit_factor"])
    parser.add_argument("--all-data",     action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_chart = args.output or os.path.join(args.output_dir, "dashboard.png")

    cfg = Config(
        ticker          = args.ticker,
        interval        = args.interval,
        start           = args.start,
        end             = args.end,
        swing_len       = args.swing_len,
        swing_label_len = args.swing_label_len,
        zone_width      = args.zone_width,
        atr_period      = args.atr,
        sl_buffer       = args.sl_buffer,
        initial_capital = args.capital,
        risk_pct        = args.risk_pct / 100.0,
        fixed_lots      = args.lots,
        contract_size   = args.contract,
        brokerage       = args.brokerage,
        slippage_pts    = args.slippage,
        partial_r       = args.partial_r,
        trail_step_r    = args.trail_step,
        slot_start_min  = args.slot_start * 60,
        slot_end_min    = args.slot_end   * 60,
        eod_exit_min    = args.slot_end   * 60,
        trade_supply    = args.trade_supply,
        trade_demand    = args.trade_demand,
        zone_max_trades = args.zone_max,
        trend_mode      = args.trend_mode,
        smc_swings_length = args.smc_swings_length,
        optimize        = args.optimize,
        output_dir      = args.output_dir,
        save_plot       = output_chart,
    )

    t0 = time.perf_counter()
    tf_tokens = _parse_tf_list(args.timeframes)
    tf_list   = [] if (not tf_tokens or any(t.lower() in ("all", "*") for t in tf_tokens)) \
        else [_normalize_tf(tf) for tf in tf_tokens]
    summary_rows: List[dict] = []

    if args.all_data:
        print("\n  Discovering all project datasets …")
        groups = discover_dataset_groups(os.getcwd(), tf_list, cfg.output_dir)
        if groups:
            sym_tf_df: Dict[str, Dict[str, pl.DataFrame]] = {}
            for (sym, tf), paths in groups.items():
                d = _load_many_csv(paths)
                if not d.is_empty():
                    sym_tf_df.setdefault(sym, {})[tf] = d

            for sym, tf_map in sorted(sym_tf_df.items()):
                base_1m = tf_map.get("1m", pl.DataFrame())
                for tf in tf_list:
                    tf_dir = os.path.join(cfg.output_dir, sym, tf)
                    os.makedirs(tf_dir, exist_ok=True)
                    if tf in tf_map:
                        df_tf = tf_map[tf]; src = "native"
                    elif tf != "1m" and not base_1m.is_empty():
                        df_tf = resample_ohlcv(base_1m, tf); src = "resampled"
                    else:
                        continue
                    cfg_tf = Config(**{**cfg.__dict__,
                                       "ticker": sym, "interval": tf,
                                       "output_dir": tf_dir,
                                       "save_plot": os.path.join(tf_dir, "dashboard.png")})
                    m, _ = _run_one(df_tf, cfg_tf, f"{sym} {tf} ({src})")
                    tt = int(m.get("total_trades", 0) or 0)
                    summary_rows.append(dict(
                        symbol=sym, timeframe=tf, source=src, bars=len(df_tf),
                        total_trades=tt,
                        wins=int(m.get("wins", 0) or 0),
                        losses=int(m.get("losses", 0) or 0),
                        win_rate=_safe_float(m.get("win_rate", 0), -1, 1),
                        total_return_pct=_safe_float(m.get("total_return_pct", 0), -1e6, 1e6),
                        max_drawdown_pct=_safe_float(m.get("max_drawdown_pct", 0), -100, 0),
                        sharpe_ratio=(None if tt == 0 else _safe_float(m.get("sharpe_ratio", 0), -50, 50)),
                        profit_factor=(None if tt == 0 else _safe_float(m.get("profit_factor", 0), -100, 1e4)),
                        final_equity=_safe_float(m.get("final_equity", cfg.initial_capital), 0, 1e15),
                    ))

            if summary_rows:
                summary_df = pl.DataFrame(summary_rows).sort(args.pick_by, descending=True)
                summary_df.write_csv(os.path.join(cfg.output_dir, "all_data_summary.csv"))
                save_combined_metrics_report(summary_df, cfg.output_dir, args.pick_by)
                best = summary_df.row(0, named=True)
                print(f"\n🏆  Best: {best['symbol']} {best['timeframe']}  "
                      f"({args.pick_by}={float(best.get(args.pick_by, 0.0)):.4f})")
            print(f"\nDone in {time.perf_counter()-t0:.2f}s")
            return

    df = fetch_data(cfg)

    if cfg.optimize:
        optimize_params(df, cfg)
        print(f"\nDone in {time.perf_counter()-t0:.2f}s")
        return

    is_csv = cfg.ticker.endswith(".csv") and os.path.exists(cfg.ticker)

    if is_csv and tf_list:
        for tf in tf_list:
            tf_dir = os.path.join(cfg.output_dir, tf)
            os.makedirs(tf_dir, exist_ok=True)
            df_tf  = resample_ohlcv(df, tf)
            cfg_tf = Config(**{**cfg.__dict__,
                               "interval": tf, "output_dir": tf_dir,
                               "save_plot": os.path.join(tf_dir, "dashboard.png")})
            m, _ = _run_one(df_tf, cfg_tf, f"timeframe: {tf}")
            tt = int(m.get("total_trades", 0) or 0)
            summary_rows.append(dict(
                timeframe=tf, bars=len(df_tf),
                total_trades=tt,
                wins=int(m.get("wins", 0) or 0),
                losses=int(m.get("losses", 0) or 0),
                win_rate=float(m.get("win_rate", 0.0) or 0.0),
                total_return_pct=float(m.get("total_return_pct", 0.0) or 0.0),
                max_drawdown_pct=float(m.get("max_drawdown_pct", 0.0) or 0.0),
                sharpe_ratio=(None if tt == 0 else float(m.get("sharpe_ratio", 0.0) or 0.0)),
                profit_factor=(None if tt == 0 else float(m.get("profit_factor", 0.0) or 0.0)),
                final_equity=float(m.get("final_equity", cfg.initial_capital) or cfg.initial_capital),
            ))
        summary_df = pl.DataFrame(summary_rows).sort(args.pick_by, descending=True)
        summary_df.write_csv(os.path.join(cfg.output_dir, "timeframe_summary.csv"))
        save_combined_metrics_report(summary_df, cfg.output_dir, args.pick_by)
        best_row = summary_df.row(0, named=True)
        print(f"\n🏆  Best TF by {args.pick_by}: {best_row['timeframe']}  "
              f"({best_row.get(args.pick_by):.4f})")
    else:

        _run_one(df, cfg, f"{cfg.ticker} [{cfg.interval}]")

    print(f"\nDone in {time.perf_counter()-t0:.2f}s\n")

if __name__ == "__main__":
    main()
