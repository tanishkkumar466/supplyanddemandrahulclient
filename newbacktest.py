
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, time as dtime, timezone
from typing import Deque, Dict, List, Optional, Tuple

try:
    import numpy as np
except Exception:
    np = None

def _numpy_ok(mod) -> bool:
    return bool(mod) and all(hasattr(mod, a) for a in ("asarray", "empty", "nan", "abs", "maximum"))

def _reexec_if_numpy_works_elsewhere() -> None:
    """If `python` on PATH is broken but another interpreter has NumPy, switch to it."""
    script = os.path.abspath(__file__)
    argv_rest = sys.argv[1:]
    here = os.path.realpath(sys.executable)
    env_py = os.environ.get("NEWBACKTEST_PYTHON", "").strip()
    candidates: List[str] = []
    if env_py:
        candidates.append(env_py)
    root = os.getcwd()
    for rel in (".venv/bin/python3", ".venv/bin/python"):
        candidates.append(os.path.join(root, rel))
    for name in ("python3.12", "python3.11", "python3.10", "python3"):
        cand = shutil.which(name)
        if cand:
            candidates.append(cand)
    seen: set = set()
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        key = os.path.realpath(cand)
        if key in seen or key == here:
            continue
        seen.add(key)
        try:
            r = subprocess.run(
                [
                    cand,
                    "-c",
                    "import numpy as _n; _n.asarray([1.0]); assert hasattr(_n, 'maximum')",
                ],
                capture_output=True,
                timeout=15,
                text=True,
            )
            if r.returncode == 0:
                os.execv(cand, [cand, script, *argv_rest])
        except (OSError, subprocess.SubprocessError):
            continue

if not _numpy_ok(np):
    _reexec_if_numpy_works_elsewhere()
    raise RuntimeError(
        "NumPy is missing or broken for this interpreter.\n\n"
        "Install deps (example):\n"
        "  python3.11 -m venv .venv\n"
        "  .venv/bin/python -m pip install 'numpy>=1.24' polars matplotlib openpyxl\n"
        "  .venv/bin/python newbacktest.py ...\n\n"
        "Or point to a good Python:\n"
        "  export NEWBACKTEST_PYTHON=/opt/homebrew/bin/python3.11\n"
    )

from numpy.lib.stride_tricks import sliding_window_view

import polars as pl

warnings.filterwarnings("ignore")

if "MPLCONFIGDIR" not in os.environ:
    local_mpl = os.path.join(os.getcwd(), ".mplconfig")
    os.makedirs(local_mpl, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = local_mpl

@dataclass
class MMAConfig:
    swing_len: int = 7
    zone_width: float = 1.2
    atr_period: int = 14
    sl_buffer: float = 0.05
    risk_pct_equity: float = 1.0
    max_loss_usd: float = 500.0
    daily_loss_limit: float = 2000.0
    daily_profit_target: float = 3800.0
    max_trades_per_zone: int = 1
    max_active_zones: int = 64
    session_start: dtime = field(default_factory=lambda: dtime(10, 0))
    session_end: dtime = field(default_factory=lambda: dtime(23, 0))
    commission_per_fill: float = 5.0
    slippage_points: float = 0.3
    lot_step: float = 0.001
    min_lot: float = 0.001
    demand_only: bool = False
    initial_capital: float = 100_000.0
    output_dir: str = "mma_xau_results"

    sim_progress_every: int = 0

@dataclass
class DemandZone:
    zid: int
    confirm_bar: int
    zbot: float
    ztop: float
    left: bool = False
    dead: bool = False
    entries: int = 0

    @property
    def tradeable_from(self) -> int:
        return self.confirm_bar + 1

@dataclass
class SupplyZone:
    zid: int
    confirm_bar: int
    ztop: float
    zbot: float
    left: bool = False
    dead: bool = False
    entries: int = 0

    @property
    def tradeable_from(self) -> int:
        return self.confirm_bar + 1

@dataclass
class PendingEntry:
    bar: int
    direction: str
    zid: int
    ztop: float
    zbot: float
    atr_stop_dist: float

@dataclass
class OpenPosition:
    direction: str
    entry_bar: int
    entry_px: float
    sl: float
    size: float
    r0: float
    initial_size: float
    partial_done: bool
    zid: int
    ztop: float
    zbot: float
    realized_on_trade: float = 0.0

def _tf_to_polars_every(tf: str) -> str:
    tf = tf.strip().lower()
    if tf.endswith("min"):
        tf = tf[:-3] + "m"
    if tf.endswith("h"):
        return tf
    if tf.endswith("m"):
        return tf
    if tf.endswith("d"):
        return tf
    if tf.endswith("w"):
        return tf
    raise ValueError(f"Unsupported timeframe: {tf}")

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
            pl.col("date")
            .str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False)
            .alias("dt")
        )
    elif d["date"].dtype == pl.Datetime:
        d = d.with_columns(pl.col("date").alias("dt"))
    else:
        d = d.with_columns(pl.col("date").cast(pl.Datetime).alias("dt"))

    d = d.drop_nulls(["dt"]).sort("dt")

    return (
        d.group_by_dynamic("dt", every=every, closed="left", label="left")
        .agg(
            pl.col("open").first().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("volume").sum().alias("volume"),
        )
        .drop_nulls()
        .with_columns(pl.col("dt").dt.strftime("%Y-%m-%d %H:%M:%S").alias("date"))
        .select(["date", "open", "high", "low", "close", "volume"])
    )

def _load_single_csv_ohlcv(path: str) -> pl.DataFrame:
    df = pl.read_csv(path)

    col_map: Dict[str, str] = {}
    vol_candidates: List[str] = []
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
            vol_candidates.append(c)

    if vol_candidates:
        preferred = None
        for c in vol_candidates:
            if c.lower() == "volume":
                preferred = c
                break
        if preferred is None:
            preferred = vol_candidates[0]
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
        try:
            df = df.with_columns(
                pl.from_epoch(pl.col("date").cast(pl.Int64), time_unit="us")
                .dt.strftime("%Y-%m-%d %H:%M:%S")
                .alias("date")
            )
        except Exception:
            try:
                df = df.with_columns(
                    pl.from_epoch(pl.col("date").cast(pl.Int64), time_unit="ms")
                    .dt.strftime("%Y-%m-%d %H:%M:%S")
                    .alias("date")
                )
            except Exception:
                df = df.with_columns(pl.col("date").cast(pl.Utf8))

    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.Float64))

    return df

def _load_many_csv_ohlcv(paths: List[str]) -> pl.DataFrame:
    frames: List[pl.DataFrame] = []
    for p in sorted(paths):
        try:
            d = _load_single_csv_ohlcv(p)
            if len(d):
                frames.append(d)
        except Exception as e:
            print(f"⚠️  Skipping unreadable CSV: {p} ({e})")
    if not frames:
        return pl.DataFrame()
    out = pl.concat(frames, how="vertical")
    return out.unique(subset=["date"], keep="last").sort("date")

def _parse_tf_list(s: str) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]

def _normalize_tf(tf: str) -> str:
    tf = tf.strip().lower().replace("min", "m")
    m = re.fullmatch(r"(\d+)([mhdw])", tf)
    if not m:
        raise ValueError(f"Unsupported timeframe token: {tf}")
    num, unit = m.groups()
    return f"{int(num)}{unit}"

def _extract_symbol_tf_from_path(path: str) -> Tuple[str, Optional[str]]:
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    m_fx = re.match(r"^([A-Za-z0-9]+)_M(\d+)_\d{4}$", name)
    if m_fx:
        return m_fx.group(1).upper(), f"{int(m_fx.group(2))}m"
    m_btc = re.match(r"^([A-Za-z0-9]+)-(\d+[mhdw])-\d{4}(?:-\d{2})?$", name, re.IGNORECASE)
    if m_btc:
        return m_btc.group(1).upper(), _normalize_tf(m_btc.group(2))
    return name.upper(), None

def discover_dataset_groups(
    root: str, tf_filter: List[str], output_dir: str
) -> Dict[Tuple[str, str], List[str]]:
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

def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(high)
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    prev = close[:-1]
    tr[1:] = np.maximum.reduce(
        [
            high[1:] - low[1:],
            np.abs(high[1:] - prev),
            np.abs(low[1:] - prev),
        ]
    )
    atr = np.empty(n)
    atr[:period] = np.nan
    atr[period - 1] = tr[:period].mean()
    k = 1.0 / period
    for j in range(period, n):
        atr[j] = atr[j - 1] + k * (tr[j] - atr[j - 1])
    return atr

def compute_pivot_high(high: np.ndarray, length: int) -> np.ndarray:
    """Vectorized pivot highs (center must be >= max of (2*length+1) window)."""
    n = len(high)
    ph = np.full(n, np.nan, dtype=float)
    w = 2 * length + 1
    if n < w:
        return ph
    win = sliding_window_view(high, w)
    centers = high[length : n - length]
    mx = win.max(axis=1)
    mask = centers >= mx
    idx = np.nonzero(mask)[0] + length
    ph[idx] = high[idx]
    return ph

def compute_pivot_low(low: np.ndarray, length: int) -> np.ndarray:
    """Vectorized pivot lows (center must be <= min of window)."""
    n = len(low)
    pl_arr = np.full(n, np.nan, dtype=float)
    w = 2 * length + 1
    if n < w:
        return pl_arr
    win = sliding_window_view(low, w)
    centers = low[length : n - length]
    mn = win.min(axis=1)
    mask = centers <= mn
    idx = np.nonzero(mask)[0] + length
    pl_arr[idx] = low[idx]
    return pl_arr

def parse_dt_utc(s: str) -> datetime:
    """Parse 'YYYY-MM-DD HH:MM:SS' as UTC."""
    dt = datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
    return dt.replace(tzinfo=timezone.utc)

def _utc_minutes(dt: datetime) -> int:
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.hour * 60 + dt.minute

def snap_lot(q: float, step: float, minimum: float) -> float:
    if q <= 0:
        return 0.0
    steps = np.floor(q / step)
    out = max(minimum, steps * step)
    return float(out)

def session_allows_entry(dt: datetime, cfg: MMAConfig) -> bool:
    t = _utc_minutes(dt)
    st = cfg.session_start.hour * 60 + cfg.session_start.minute
    en = cfg.session_end.hour * 60 + cfg.session_end.minute
    return st <= t < en

def is_at_or_after_eod(dt: datetime, cfg: MMAConfig) -> bool:
    return _utc_minutes(dt) >= cfg.session_end.hour * 60 + cfg.session_end.minute

def build_trend_series(
    n: int,
    swing_len: int,
    ph_arr: np.ndarray,
    pl_arr: np.ndarray,
) -> np.ndarray:
    ph_events: List[Tuple[int, float]] = []
    pl_events: List[Tuple[int, float]] = []
    trend = np.zeros(n, dtype=np.int8)
    last = 0
    seen_ph: set = set()
    seen_pl: set = set()

    for i in range(swing_len, n):
        pb = i - swing_len
        if pb >= 0 and not np.isnan(ph_arr[pb]) and pb not in seen_ph:
            seen_ph.add(pb)
            ph_events.append((pb, float(ph_arr[pb])))
        if pb >= 0 and not np.isnan(pl_arr[pb]) and pb not in seen_pl:
            seen_pl.add(pb)
            pl_events.append((pb, float(pl_arr[pb])))

        if len(ph_events) >= 2 and len(pl_events) >= 2:
            (_, h0), (_, h1) = ph_events[-2], ph_events[-1]
            (_, l0), (_, l1) = pl_events[-2], pl_events[-1]
            if h1 > h0 and l1 > l0:
                last = 1
            elif h1 < h0 and l1 < l0:
                last = -1
        trend[i] = last
    trend[:swing_len] = trend[swing_len] if n > swing_len else 0
    return trend

def run_mma_backtest(
    dates: List[str],
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    cfg: MMAConfig,
) -> Tuple[List[dict], np.ndarray]:
    n = len(cl)
    high, low, close, open_ = hi, lo, cl, op
    atr = compute_atr(high, low, close, cfg.atr_period)
    ph_arr = compute_pivot_high(high, cfg.swing_len)
    pl_arr = compute_pivot_low(low, cfg.swing_len)
    trend = build_trend_series(n, cfg.swing_len, ph_arr, pl_arr)

    dts = [parse_dt_utc(d) for d in dates]

    def atr_at(i: int) -> float:
        a = atr[i]
        if np.isnan(a) or a <= 0:
            v = atr[~np.isnan(atr)]
            return float(v[-1]) if len(v) else 1.0
        return float(a)

    demand_zones: Deque[DemandZone] = deque(maxlen=cfg.max_active_zones)
    supply_zones: Deque[SupplyZone] = deque(maxlen=cfg.max_active_zones)
    seen_d: set = set()
    seen_s: set = set()
    zid_ctr = 0

    pending: List[PendingEntry] = []
    trades: List[dict] = []
    equity = cfg.initial_capital
    eq_curve = np.full(n, equity, dtype=float)

    pos: Optional[OpenPosition] = None
    eod_exit_bar: Optional[int] = None

    current_day = None
    day_realized = 0.0
    halt_new_entries = False

    slip = cfg.slippage_points
    comm = cfg.commission_per_fill

    def add_commission(k: int) -> float:
        return k * comm

    pending_zids: set = set()

    for i in range(cfg.swing_len, n):
        if cfg.sim_progress_every > 0:
            k = i - cfg.swing_len
            if k > 0 and k % cfg.sim_progress_every == 0:
                print(f"    … bars {i:,}/{n:,}  equity={equity:,.0f}", flush=True)

        dt = dts[i]
        day = dt.date()
        if current_day != day:
            current_day = day
            day_realized = 0.0
            halt_new_entries = False

        alive_p: List[PendingEntry] = []
        for p in pending:
            if p.bar < i:
                pending_zids.discard(p.zid)
            else:
                alive_p.append(p)
        pending = alive_p

        if eod_exit_bar is not None and i == eod_exit_bar and pos is not None:
            px = open_[i]
            if pos.direction == "BUY":
                px -= slip
            else:
                px += slip
            sz = pos.size
            record_full = pos
            ddir = pos.direction
            eb = pos.entry_bar
            ent = pos.entry_px
            slv = pos.sl
            zt, zb = pos.ztop, pos.zbot
            zdi = pos.zid
            gross = (px - ent) * sz if ddir == "BUY" else (ent - px) * sz
            pnl = gross - add_commission(1)
            equity += pnl
            trades.append(
                dict(
                    leg="EOD",
                    exit_bar=i,
                    exit_price=px,
                    size=sz,
                    pnl_leg=pnl,
                    equity_after=equity,
                )
            )
            trades.append(
                dict(
                    trade_close=True,
                    direction=ddir,
                    entry_bar=eb,
                    exit_bar=i,
                    entry=ent,
                    exit_price=px,
                    sl=slv,
                    zone_top=zt,
                    zone_bottom=zb,
                    zone_id=zdi,
                    result="EOD",
                    pnl=record_full.realized_on_trade + pnl,
                    equity_after=equity,
                )
            )
            day_realized += record_full.realized_on_trade + pnl
            pos = None
            eod_exit_bar = None

        if pos is not None:
            ddir = pos.direction
            H, L = high[i], low[i]

            if is_at_or_after_eod(dt, cfg) and eod_exit_bar is None:
                eod_exit_bar = i + 1 if i + 1 < n else i

            favorable_r = (H - pos.entry_px) / pos.r0 if ddir == "BUY" else (pos.entry_px - L) / pos.r0

            if not pos.partial_done and favorable_r >= 1.5 and pos.size > 0:
                half = snap_lot(pos.size * 0.5, cfg.lot_step, cfg.min_lot)
                if half >= pos.size:
                    half = snap_lot(pos.size * 0.49, cfg.lot_step, cfg.min_lot)
                exit_px = pos.entry_px + 1.5 * pos.r0 if ddir == "BUY" else pos.entry_px - 1.5 * pos.r0
                if ddir == "BUY":
                    exit_px -= slip
                else:
                    exit_px += slip
                gross_half = (exit_px - pos.entry_px) * half if ddir == "BUY" else (pos.entry_px - exit_px) * half
                pnl_h = gross_half - add_commission(1)
                equity += pnl_h
                pos.realized_on_trade += pnl_h
                pos.size -= half
                pos.sl = pos.entry_px
                pos.partial_done = True
                trades.append(
                    dict(
                        leg="PARTIAL_1R5",
                        exit_bar=i,
                        exit_price=exit_px,
                        size=half,
                        pnl_leg=pnl_h,
                        equity_after=equity,
                    )
                )
                day_realized += pnl_h

            if pos is not None and pos.partial_done and pos.r0 > 0:
                steps = int(np.floor(favorable_r - 1.5))
                if steps >= 1:
                    new_sl = pos.entry_px + steps * pos.r0 if ddir == "BUY" else pos.entry_px - steps * pos.r0
                    if ddir == "BUY":
                        pos.sl = max(pos.sl, new_sl)
                    else:
                        pos.sl = min(pos.sl, new_sl)

            stopped = False
            exit_px = 0.0
            if ddir == "BUY":
                if L <= pos.sl:
                    stopped = True
                    exit_px = pos.sl - slip
            else:
                if H >= pos.sl:
                    stopped = True
                    exit_px = pos.sl + slip

            if stopped and pos.size > 0:
                sz = pos.size
                gross = (exit_px - pos.entry_px) * sz if ddir == "BUY" else (pos.entry_px - exit_px) * sz
                pnl = gross - add_commission(1)
                equity += pnl
                tot = pos.realized_on_trade + pnl
                win = tot > 0
                trades.append(
                    dict(
                        leg="STOP_OR_TRAIL",
                        exit_bar=i,
                        exit_price=exit_px,
                        size=sz,
                        pnl_leg=pnl,
                        equity_after=equity,
                    )
                )
                trades.append(
                    dict(
                        trade_close=True,
                        direction=ddir,
                        entry_bar=pos.entry_bar,
                        exit_bar=i,
                        entry=pos.entry_px,
                        exit_price=exit_px,
                        sl=pos.sl,
                        zone_top=pos.ztop,
                        zone_bottom=pos.zbot,
                        zone_id=pos.zid,
                        result="WIN" if win else "LOSS",
                        pnl=tot,
                        equity_after=equity,
                    )
                )
                day_realized += tot
                pos = None

        if day_realized <= -cfg.daily_loss_limit:
            halt_new_entries = True
        if day_realized >= cfg.daily_profit_target:
            halt_new_entries = True

        if pos is None and not halt_new_entries and pending:
            still: List[PendingEntry] = []
            opened = False
            for p in pending:
                if p.bar != i:
                    still.append(p)
                    continue
                if opened:
                    pending_zids.discard(p.zid)
                    continue
                if not session_allows_entry(dts[i], cfg):
                    pending_zids.discard(p.zid)
                    continue
                if is_at_or_after_eod(dts[i], cfg):
                    pending_zids.discard(p.zid)
                    continue
                if p.direction == "BUY" and trend[i] != 1:
                    pending_zids.discard(p.zid)
                    continue
                if p.direction == "SELL" and trend[i] != -1:
                    pending_zids.discard(p.zid)
                    continue
                entry_raw = open_[i]
                if p.direction == "BUY":
                    entry = entry_raw + slip
                    sl = p.zbot - cfg.sl_buffer
                else:
                    entry = entry_raw - slip
                    sl = p.ztop + cfg.sl_buffer
                risk_dist = abs(entry - sl)
                if risk_dist <= 0:
                    pending_zids.discard(p.zid)
                    continue
                risk_usd_target = equity * (cfg.risk_pct_equity / 100.0)
                risk_usd_target = min(risk_usd_target, cfg.max_loss_usd)
                size = risk_usd_target / risk_dist
                size = snap_lot(size, cfg.lot_step, cfg.min_lot)
                if size <= 0:
                    pending_zids.discard(p.zid)
                    continue
                worst = risk_dist * size
                if worst > cfg.max_loss_usd + 1e-6:
                    size = snap_lot(cfg.max_loss_usd / risk_dist, cfg.lot_step, cfg.min_lot)
                if size <= 0:
                    pending_zids.discard(p.zid)
                    continue
                equity -= add_commission(1)
                r0 = risk_dist
                pos = OpenPosition(
                    direction=p.direction,
                    entry_bar=i,
                    entry_px=entry,
                    sl=sl,
                    size=size,
                    r0=r0,
                    initial_size=size,
                    partial_done=False,
                    zid=p.zid,
                    ztop=p.ztop,
                    zbot=p.zbot,
                    realized_on_trade=-add_commission(1),
                )
                matched_z = False
                for zz in demand_zones:
                    if zz.zid == p.zid:
                        zz.entries += 1
                        matched_z = True
                        break
                if not matched_z:
                    for zz in supply_zones:
                        if zz.zid == p.zid:
                            zz.entries += 1
                            break
                pending_zids.discard(p.zid)
                trades.append(
                    dict(
                        leg="ENTRY",
                        entry_bar=i,
                        direction=p.direction,
                        entry=entry,
                        sl=sl,
                        size=size,
                        zone_id=p.zid,
                        zone_top=p.ztop,
                        zone_bottom=p.zbot,
                        equity_after=equity,
                    )
                )
                opened = True
            pending = still

        pb = i - cfg.swing_len
        if pb >= 0 and not np.isnan(ph_arr[pb]) and pb not in seen_s:
            seen_s.add(pb)
            z_atr = atr_at(pb)
            ztop = float(ph_arr[pb])
            zbot = ztop - z_atr * cfg.zone_width
            zid_ctr += 1
            supply_zones.append(SupplyZone(zid=zid_ctr, confirm_bar=i, ztop=ztop, zbot=zbot))
        if pb >= 0 and not np.isnan(pl_arr[pb]) and pb not in seen_d:
            seen_d.add(pb)
            z_atr = atr_at(pb)
            zbot = float(pl_arr[pb])
            ztop = zbot + z_atr * cfg.zone_width
            zid_ctr += 1
            demand_zones.append(DemandZone(zid=zid_ctr, confirm_bar=i, zbot=zbot, ztop=ztop))

        if i + 1 >= n:
            continue

        if pos is not None or halt_new_entries:
            pass
        else:

            for z in demand_zones:
                if z.dead or i < z.tradeable_from:
                    continue
                if z.entries >= cfg.max_trades_per_zone:
                    continue
                if close[i] < z.zbot:
                    z.dead = True
                    continue
                if not z.left:
                    if high[i] > z.ztop:
                        z.left = True
                else:
                    if low[i] <= z.ztop and close[i] > z.ztop:
                        eb = i + 1
                        if (
                            eb < n
                            and session_allows_entry(dts[eb], cfg)
                            and not is_at_or_after_eod(dts[eb], cfg)
                            and z.zid not in pending_zids
                        ):
                            if trend[i] == 1:
                                pending.append(
                                    PendingEntry(
                                        bar=eb,
                                        direction="BUY",
                                        zid=z.zid,
                                        ztop=z.ztop,
                                        zbot=z.zbot,
                                        atr_stop_dist=abs(z.ztop - z.zbot),
                                    )
                                )
                                pending_zids.add(z.zid)

            if not cfg.demand_only:
                for z in supply_zones:
                    if z.dead or i < z.tradeable_from:
                        continue
                    if z.entries >= cfg.max_trades_per_zone:
                        continue
                    if close[i] > z.ztop:
                        z.dead = True
                        continue
                    if not z.left:
                        if low[i] < z.zbot:
                            z.left = True
                    else:
                        if high[i] >= z.zbot and close[i] < z.zbot:
                            eb = i + 1
                            if (
                                eb < n
                                and session_allows_entry(dts[eb], cfg)
                                and not is_at_or_after_eod(dts[eb], cfg)
                                and z.zid not in pending_zids
                            ):
                                if trend[i] == -1:
                                    pending.append(
                                        PendingEntry(
                                            bar=eb,
                                            direction="SELL",
                                            zid=z.zid,
                                            ztop=z.ztop,
                                            zbot=z.zbot,
                                            atr_stop_dist=abs(z.ztop - z.zbot),
                                        )
                                    )
                                    pending_zids.add(z.zid)

        eq_curve[i] = equity

    if pos is not None:
        px = float(close[-1])
        ddir = pos.direction
        sz = pos.size
        gross = (px - pos.entry_px) * sz if ddir == "BUY" else (pos.entry_px - px) * sz
        pnl = gross - add_commission(1)
        equity += pnl
        tot = pos.realized_on_trade + pnl
        trades.append(
            dict(
                trade_close=True,
                direction=ddir,
                entry_bar=pos.entry_bar,
                exit_bar=n - 1,
                entry=pos.entry_px,
                exit_price=px,
                sl=pos.sl,
                zone_top=pos.ztop,
                zone_bottom=pos.zbot,
                zone_id=pos.zid,
                result="OPEN",
                pnl=tot,
                equity_after=equity,
            )
        )
    eq_curve[-1] = equity

    return trades, eq_curve

def trades_to_closed_df(trades: List[dict]) -> pl.DataFrame:
    rows = [t for t in trades if t.get("trade_close")]
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows)

def _safe_summary_float(x: object, lo: float, hi: float) -> float:
    try:
        v = float(x)
        if not np.isfinite(v):
            return 0.0
        return float(np.clip(v, lo, hi))
    except Exception:
        return 0.0

def _summary_row_for_all_data(
    sym: str,
    tf: str,
    data_src: str,
    bars: int,
    metrics: Dict,
    capital: float,
    elapsed_sec: float,
) -> dict:
    return dict(
        symbol=sym,
        timeframe=tf,
        source=data_src,
        bars=bars,
        elapsed_sec=round(elapsed_sec, 2),
        total_trades=int(metrics.get("total_trades", 0) or 0),
        win_rate=_safe_summary_float(metrics.get("win_rate", 0.0), -1, 1),
        total_return_pct=_safe_summary_float(metrics.get("total_return_pct", 0.0), -1e6, 1e6),
        max_drawdown_pct=_safe_summary_float(metrics.get("max_drawdown_pct", 0.0), -100, 0),
        profit_factor=_safe_summary_float(metrics.get("profit_factor", 0.0), -100, 1e4),
        final_equity=_safe_summary_float(metrics.get("final_equity", capital), 0, 1e15),
    )

def run_mma_on_df(df: pl.DataFrame, cfg: MMAConfig) -> Tuple[List[dict], np.ndarray, List[str]]:
    dates = df["date"].to_list()
    op = np.asarray(df["open"].to_list(), dtype=float)
    hi = np.asarray(df["high"].to_list(), dtype=float)
    lo = np.asarray(df["low"].to_list(), dtype=float)
    cl = np.asarray(df["close"].to_list(), dtype=float)
    trades_raw, eq_curve = run_mma_backtest(dates, op, hi, lo, cl, cfg)
    return trades_raw, eq_curve, dates

def summarize(trades_closed: pl.DataFrame, eq: np.ndarray, cfg: MMAConfig) -> Dict:
    if trades_closed.is_empty() or len(eq) < 2:
        return {}
    wins = trades_closed.filter(pl.col("pnl") > 0)
    losses = trades_closed.filter(pl.col("pnl") <= 0)
    nw, nl = len(wins), len(losses)
    nt = len(trades_closed)
    gross_p = float(wins["pnl"].sum() or 0)
    gross_l = abs(float(losses["pnl"].sum() or 0))
    pf = (gross_p / gross_l) if gross_l > 1e-9 else 0.0
    ec = np.clip(np.asarray(eq, float), 0, 1e15)
    peak = np.maximum.accumulate(ec)
    dd = (ec - peak) / np.maximum(peak, 1e-9)
    return dict(
        total_trades=nt,
        wins=nw,
        losses=nl,
        win_rate=nw / nt if nt else 0,
        total_pnl=float(trades_closed["pnl"].sum() or 0),
        profit_factor=pf,
        final_equity=float(ec[-1]),
        total_return_pct=(ec[-1] - cfg.initial_capital) / cfg.initial_capital * 100,
        max_drawdown_pct=float(dd.min() * 100),
        initial_capital=cfg.initial_capital,
    )

def save_charts(
    eq: np.ndarray,
    trades_closed: pl.DataFrame,
    cfg: MMAConfig,
    out_dir: str,
    dates: Optional[List[str]] = None,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = len(eq)
    bars = np.arange(n)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / np.maximum(peak, 1e-9) * 100

    DARK, PANEL, TEXT = "#0d1117", "#161b22", "#e6edf3"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), facecolor=DARK, sharex=True)
    for ax in (ax1, ax2):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT)
    ax1.plot(bars, eq, color="#3fb950", lw=1)
    ax1.axhline(cfg.initial_capital, color=TEXT, ls="--", alpha=0.4)
    ax1.set_ylabel("Equity", color=TEXT)
    ax1.set_title("MMA XAU-style — Equity & Drawdown", color=TEXT, fontweight="bold")
    ax2.fill_between(bars, dd, 0, color="#f85149", alpha=0.35)
    ax2.set_ylabel("DD %", color=TEXT)
    fig.savefig(os.path.join(out_dir, "equity_drawdown.png"), dpi=200, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)

    if not trades_closed.is_empty() and "exit_bar" in trades_closed.columns:
        pnls = trades_closed["pnl"].to_list()
        fig, ax = plt.subplots(figsize=(10, 4), facecolor=DARK)
        ax.set_facecolor(PANEL)
        ax.hist([p for p in pnls if p >= 0], bins=20, color="#3fb950", alpha=0.8, label="Win")
        ax.hist([p for p in pnls if p < 0], bins=20, color="#f85149", alpha=0.8, label="Loss")
        ax.legend(facecolor=PANEL, labelcolor=TEXT)
        ax.tick_params(colors=TEXT)
        ax.set_title("Trade PnL distribution (closed)", color=TEXT)
        fig.savefig(os.path.join(out_dir, "pnl_histogram.png"), dpi=200, bbox_inches="tight", facecolor=DARK)
        plt.close(fig)

    if dates and not trades_closed.is_empty() and "exit_bar" in trades_closed.columns:
        from collections import defaultdict

        month_pnl: Dict[str, float] = defaultdict(float)
        for row in trades_closed.iter_rows(named=True):
            bi = int(row["exit_bar"])
            if 0 <= bi < len(dates):
                mkey = dates[bi][:7]
                month_pnl[mkey] += float(row["pnl"])
        if month_pnl:
            keys = sorted(month_pnl.keys())
            vals = [month_pnl[k] for k in keys]
            fig, ax = plt.subplots(figsize=(11, 4), facecolor=DARK)
            ax.set_facecolor(PANEL)
            colors = ["#3fb950" if v >= 0 else "#f85149" for v in vals]
            ax.bar(range(len(keys)), vals, color=colors)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(keys, rotation=45, ha="right", color=TEXT)
            ax.tick_params(colors=TEXT)
            ax.axhline(0, color=TEXT, lw=0.5, alpha=0.4)
            ax.set_title("Closed trade PnL by month (UTC date at exit bar)", color=TEXT)
            fig.savefig(os.path.join(out_dir, "monthly_pnl.png"), dpi=200, bbox_inches="tight", facecolor=DARK)
            plt.close(fig)

def save_mma_run_outputs(
    trades_raw: List[dict],
    eq_curve: np.ndarray,
    cfg: MMAConfig,
    out_dir: str,
    dates: List[str],
) -> Tuple[Dict, pl.DataFrame]:
    os.makedirs(out_dir, exist_ok=True)
    closed = trades_to_closed_df(trades_raw)
    metrics = summarize(closed, eq_curve, cfg)
    pl.DataFrame(trades_raw).write_csv(os.path.join(out_dir, "mma_full_event_log.csv"))
    if not closed.is_empty():
        closed.write_csv(os.path.join(out_dir, "mma_closed_trades.csv"))
    if metrics:
        pl.DataFrame([metrics]).write_csv(os.path.join(out_dir, "mma_metrics.csv"))
        with open(os.path.join(out_dir, "mma_metrics.txt"), "w", encoding="utf-8") as fh:
            for k, v in metrics.items():
                fh.write(f"{k}: {v}\n")
    save_charts(eq_curve, closed, cfg, out_dir, dates=dates)
    try:
        closed_pd = closed.to_pandas() if not closed.is_empty() else None
        if closed_pd is not None and len(closed_pd):
            closed_pd.to_excel(os.path.join(out_dir, "mma_closed_trades.xlsx"), index=False)
    except Exception:
        pass
    return metrics, closed

_PROGRESS_FIELDS = [
    "symbol",
    "timeframe",
    "source",
    "bars",
    "elapsed_sec",
    "total_trades",
    "win_rate",
    "total_return_pct",
    "max_drawdown_pct",
    "profit_factor",
    "final_equity",
]

def _append_progress_row(path: str, row: dict, write_header: bool) -> None:
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_PROGRESS_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k) for k in _PROGRESS_FIELDS})

def _mma_all_data_worker(
    packed: Tuple[str, str, str, str, Dict[str, object], pl.DataFrame],
) -> Tuple[dict, Optional[pl.DataFrame]]:
    """One (symbol, timeframe) backtest; safe to run in a separate process."""
    sym, tf, data_src, tf_dir, cfg_dict, df_tf = packed
    t0 = time.perf_counter()
    cfg = replace(MMAConfig(**cfg_dict), output_dir=tf_dir)
    trades_raw, eq_curve, dates = run_mma_on_df(df_tf, cfg)
    metrics, closed = save_mma_run_outputs(trades_raw, eq_curve, cfg, tf_dir, dates)
    elapsed = time.perf_counter() - t0
    summary = _summary_row_for_all_data(
        sym, tf, data_src, len(df_tf), metrics or {}, cfg.initial_capital, elapsed
    )
    if closed.is_empty():
        return summary, None
    part = closed.with_columns(
        pl.lit(sym).alias("symbol"),
        pl.lit(tf).alias("timeframe"),
        pl.lit(data_src).alias("data_source"),
    )
    return summary, part

def main() -> None:
    ap = argparse.ArgumentParser(description="MMA XAUUSD-style S&D backtest (newbacktest.py)")
    ap.add_argument("--csv", default="XAUUSD/XAUUSD_M5_2024.csv", help="OHLCV path (single-run / fallback)")
    ap.add_argument("--tf", default="5m", help="Target timeframe for single-run mode")
    ap.add_argument(
        "--output-dir",
        default="mma_full_results",
        help="Root folder: all-data → SYMBOL/TF/…; single-run → files here",
    )
    ap.add_argument("--capital", type=float, default=100_000)
    ap.add_argument(
        "--preset",
        choices=["best", "v10"],
        default="best",
        help="best = demand-only; v10 = demand + supply",
    )
    ap.add_argument("--demand-only", action="store_true", help="Force demand-only (overrides preset)")
    ap.add_argument("--with-supply", action="store_true", help="Allow supply (overrides preset)")
    ap.add_argument("--max-per-zone", type=int, default=1)
    ap.add_argument(
        "--all-data",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Discover all project CSVs (EURUSD, XAUUSD, btcdata, …) like backtest.py",
    )
    ap.add_argument(
        "--timeframes",
        default="1m,3m,5m,10m,15m,30m",
        help="Comma-separated TFs to run when using --all-data (and 1m source for resampling)",
    )
    ap.add_argument(
        "--pick-by",
        default="total_return_pct",
        choices=["total_return_pct", "profit_factor", "win_rate", "total_trades"],
        help="Sort key for summary / leaderboard",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel jobs for --all-data (1 = one-by-one). Use 0 for (CPU count − 1).",
    )
    ap.add_argument(
        "--sim-progress",
        type=int,
        default=0,
        metavar="N",
        help="Print simulation progress every N bars while scanning OHLC (0 = off).",
    )
    args = ap.parse_args()

    demand_only = args.preset == "best"
    if args.preset == "v10":
        demand_only = False
    if args.demand_only:
        demand_only = True
    if args.with_supply:
        demand_only = False

    base_cfg = MMAConfig(
        initial_capital=args.capital,
        output_dir=args.output_dir,
        demand_only=demand_only,
        max_trades_per_zone=args.max_per_zone,
        sim_progress_every=max(0, args.sim_progress),
    )

    t0 = time.perf_counter()

    if args.all_data:
        tf_list = [_normalize_tf(x) for x in _parse_tf_list(args.timeframes)]
        print("\n🗂️  Discovering datasets (MMA engine) …")
        groups = discover_dataset_groups(os.getcwd(), tf_list, args.output_dir)
        if not groups:
            print("⚠️  No grouped CSVs found — use --csv and --no-all-data for a single file.")
        else:
            os.makedirs(args.output_dir, exist_ok=True)
            sym_tf_df: Dict[str, Dict[str, pl.DataFrame]] = {}
            for (sym, tf), paths in groups.items():
                d = _load_many_csv_ohlcv(paths)
                if not d.is_empty():
                    sym_tf_df.setdefault(sym, {})[tf] = d

            jobs: List[Tuple[str, str, str, str, Dict[str, object], pl.DataFrame]] = []
            cfg_dict_base = asdict(base_cfg)
            for sym, tf_map in sorted(sym_tf_df.items()):
                base_1m = tf_map.get("1m", pl.DataFrame())
                for tf in tf_list:
                    if tf in tf_map:
                        df_tf = tf_map[tf]
                        data_src = "native"
                    elif tf != "1m" and not base_1m.is_empty():
                        df_tf = resample_ohlcv(base_1m, tf)
                        data_src = "resampled_from_1m"
                    else:
                        continue
                    tf_dir = os.path.join(args.output_dir, sym, tf)
                    jobs.append((sym, tf, data_src, tf_dir, cfg_dict_base, df_tf))

            total_runs = len(jobs)
            wn = args.workers
            if wn == 0:
                wn = max(1, (os.cpu_count() or 4) - 1)
            wn = max(1, wn)

            progress_path = os.path.join(args.output_dir, "running_summary.csv")
            summary_rows: List[dict] = []
            all_trade_parts: List[pl.DataFrame] = []

            if not jobs:
                print(
                    "⚠️  No runs matched (check --timeframes vs available native/resampled data).",
                    flush=True,
                )
            else:
                if os.path.isfile(progress_path):
                    os.remove(progress_path)
                print(
                    f"\n📋  Planned {total_runs} run(s)  |  workers={wn}  |  "
                    f"vectorized pivots  |  preset={args.preset}\n"
                    f"    Live CSV: {progress_path}\n",
                    flush=True,
                )

                done_ct = 0
                first_csv_row = True

                def _on_run_finished(sr: dict, part: Optional[pl.DataFrame]) -> None:
                    nonlocal done_ct, first_csv_row
                    done_ct += 1
                    summary_rows.append(sr)
                    if part is not None:
                        all_trade_parts.append(part)
                    line = (
                        f"[{done_ct}/{total_runs}] {sr['symbol']} {sr['timeframe']} ({sr['source']})  "
                        f"bars={sr['bars']:,}  return={sr['total_return_pct']:.2f}%  "
                        f"trades={sr['total_trades']}  {sr['elapsed_sec']}s"
                    )
                    print(line, flush=True)
                    _append_progress_row(progress_path, sr, write_header=first_csv_row)
                    first_csv_row = False

                if wn <= 1:
                    for sym, tf, data_src, tf_dir, _cfg_d, df_tf in jobs:
                        print(
                            f"▶ {sym} {tf} ({data_src})  {len(df_tf):,} bars …",
                            flush=True,
                        )
                        sr, part = _mma_all_data_worker((sym, tf, data_src, tf_dir, _cfg_d, df_tf))
                        _on_run_finished(sr, part)
                else:
                    print(
                        f"▶ Dispatching to {wn} worker processes (completion order may vary) …\n",
                        flush=True,
                    )
                    with ProcessPoolExecutor(max_workers=wn) as pool:
                        future_map = {pool.submit(_mma_all_data_worker, p): p for p in jobs}
                        for fut in as_completed(future_map):
                            sr, part = fut.result()
                            _on_run_finished(sr, part)

            if summary_rows:
                summary_df = pl.DataFrame(summary_rows).sort(args.pick_by, descending=True)
                summary_df.write_csv(os.path.join(args.output_dir, "all_data_summary.csv"))
                print(f"\n🏁  Summary → {os.path.join(args.output_dir, 'all_data_summary.csv')}")
                lb = (
                    summary_df.sort(args.pick_by, descending=True)
                    .unique(subset=["symbol"], keep="first")
                    .sort(args.pick_by, descending=True)
                )
                lb.write_csv(os.path.join(args.output_dir, "symbol_leaderboard.csv"))
                print(f"🏁  Per-symbol best TF → {os.path.join(args.output_dir, 'symbol_leaderboard.csv')}")
                if all_trade_parts:
                    combo = pl.concat(all_trade_parts, how="vertical")
                    combo.write_csv(os.path.join(args.output_dir, "all_trades_combined.csv"))
                    print(
                        f"🏁  Combined trades → {os.path.join(args.output_dir, 'all_trades_combined.csv')}  "
                        f"({len(combo):,} rows)"
                    )
                best = summary_df.row(0, named=True)
                print(
                    f"🏆  Best by {args.pick_by}: {best['symbol']} {best['timeframe']}  "
                    f"({args.pick_by}={float(best.get(args.pick_by, 0.0)):.4f})"
                )
            print(f"\nDone in {time.perf_counter() - t0:.2f}s\n")
            return

    os.makedirs(args.output_dir, exist_ok=True)
    raw = _load_single_csv_ohlcv(args.csv)
    if raw.is_empty():
        raise SystemExit(f"No data: {args.csv}")

    df = raw
    native_tf = "1m"
    if args.tf and args.tf.strip().lower() not in ("1m", "1min", "1minute"):
        df = resample_ohlcv(raw, args.tf)
        native_tf = args.tf

    cfg = MMAConfig(
        initial_capital=base_cfg.initial_capital,
        output_dir=args.output_dir,
        demand_only=base_cfg.demand_only,
        max_trades_per_zone=base_cfg.max_trades_per_zone,
        sim_progress_every=base_cfg.sim_progress_every,
    )
    print(f"Bars: {len(df):,} | TF: {native_tf} | Preset: {args.preset} | demand_only={cfg.demand_only}")
    trades_raw, eq_curve, dates = run_mma_on_df(df, cfg)
    metrics, closed = save_mma_run_outputs(trades_raw, eq_curve, cfg, args.output_dir, dates)
    if metrics:
        print(metrics)
    print(f"Done in {time.perf_counter() - t0:.2f}s — outputs in {args.output_dir}/")

if __name__ == "__main__":
    main()
