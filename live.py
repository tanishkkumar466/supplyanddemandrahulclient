#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import math
import queue
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import polars as pl
import ray

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


def _default_mt5_install_path() -> str:
    if sys.platform == "darwin":
        return "/Applications/MetaTrader 5.app/Contents/MacOS/MetaTrader 5"
    if sys.platform == "win32":
        return r"C:\vantage\terminal64.exe"
    return ""


MT5_TERMINAL_PATH: str = _default_mt5_install_path()
MT5_LOGIN: int = 0
MT5_PASSWORD: str = ""
MT5_SERVER: str = ""
MT5_INIT_TIMEOUT_MS: int = 120_000

SYMBOL: str = "XAUUSD+"
TIMEFRAME: str = "M1"

SESSION_START_24H: str = "10:00"
SESSION_STOP_24H: str = "22:00"
SESSION_CLOCK: str = "LOCAL"

POLL_SECONDS: float = 1.0
BARS_FETCH: int = 60_000
MAX_BARS_STRATEGY: int = 25_000

SEND_REAL_ORDERS: bool = True

ORDER_MAGIC: int = 900_001
ORDER_DEVIATION_POINTS: int = 20

SWING_LEN: int = 7
ZONE_WIDTH: float = 1.2
ATR_PERIOD: int = 14
SL_BUFFER: float = 0.2
RISK_PCT_PERCENT: float = 1.0
CONTRACT_SIZE: float = 100.0
TRADE_SUPPLY: bool = True
TRADE_DEMAND: bool = True
ZONE_MAX_TRADES: int = 1
ENTRY_LOOKBACK_BARS: int = 5

# ── NEW: how many bars to sit out after a trade closes before re-scanning ──
POST_CLOSE_COOLDOWN_BARS: int = 3

_HHMM_RE = re.compile(r"^\s*([01]?\d|2[0-3]):([0-5]\d)\s*$")


def hhmm_to_minutes(s: str) -> int:
    m = _HHMM_RE.match(s or "")
    if not m:
        raise ValueError(f"Invalid 24h time {s!r}; use 'HH:MM' e.g. '09:30'")
    return int(m.group(1)) * 60 + int(m.group(2))


def now_minutes(clock: str) -> int:
    clock_u = (clock or "UTC").upper()
    if clock_u == "LOCAL":
        t = datetime.now()
    else:
        t = datetime.now(timezone.utc)
    return t.hour * 60 + t.minute


def minutes_in_trading_window(now_min: int, start_min: int, stop_min: int) -> bool:
    if start_min < stop_min:
        return start_min <= now_min < stop_min
    return now_min >= start_min or now_min < stop_min


@dataclass
class StrategyConfig:
    swing_len: int = 7
    zone_width: float = 1.2
    atr_period: int = 14
    sl_buffer: float = 0.2
    initial_capital: float = 100_000.0
    risk_pct: float = 0.01
    contract_size: float = 100.0
    slot_start_min: int = 10 * 60
    slot_end_min: int = 23 * 60
    eod_exit_min: int = 23 * 60
    trade_supply: bool = True
    trade_demand: bool = True
    zone_max_trades: int = 1
    entry_lookback: int = 1


def _cfg_from_dict(d: Dict[str, Any]) -> StrategyConfig:
    ok = {f.name for f in fields(StrategyConfig)}
    return StrategyConfig(**{k: v for k, v in d.items() if k in ok})


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(high)
    hl = high - low
    hc = np.abs(high - np.roll(close, 1))
    hc[0] = hl[0]
    lc = np.abs(low - np.roll(close, 1))
    lc[0] = hl[0]
    tr = np.maximum.reduce([hl, hc, lc])
    atr = np.full(n, np.nan)
    alpha = 1.0 / period
    atr[0] = tr[0]
    for i in range(1, n):
        atr[i] = atr[i - 1] + alpha * (tr[i] - atr[i - 1])
    return atr


def compute_trend(high: np.ndarray, low: np.ndarray, swing_len: int) -> np.ndarray:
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
        if not any(np.isnan(v) for v in (prev_ph, last_ph, prev_pl, last_pl)):
            if last_ph > prev_ph and last_pl > prev_pl:
                cur = 1
            elif last_ph < prev_ph and last_pl < prev_pl:
                cur = -1
        trend[i] = cur
    last = 0
    for i in range(n):
        if trend[i] != 0:
            last = trend[i]
        else:
            trend[i] = last
    return trend


def build_zones(high: np.ndarray, low: np.ndarray, atr: np.ndarray, cfg: StrategyConfig) -> List[dict]:
    n = len(high)
    zones: List[dict] = []
    sl = cfg.swing_len
    for t in range(2 * sl, n):
        p = t - sl
        if cfg.trade_supply:
            if (all(high[p] > high[p - k] for k in range(1, sl + 1)) and
                    all(high[p] > high[p + k] for k in range(1, sl + 1))):
                zones.append({
                    "type": "SUPPLY", "pivot_bar": p, "confirm_bar": t,
                    "top": round(high[p], 5), "bot": round(high[p] - atr[t] * cfg.zone_width, 5),
                    "extreme": round(high[p], 5), "trades": 0,
                })
        if cfg.trade_demand:
            if (all(low[p] < low[p - k] for k in range(1, sl + 1)) and
                    all(low[p] < low[p + k] for k in range(1, sl + 1))):
                zones.append({
                    "type": "DEMAND", "pivot_bar": p, "confirm_bar": t,
                    "top": round(low[p] + atr[t] * cfg.zone_width, 5), "bot": round(low[p], 5),
                    "extreme": round(low[p], 5), "trades": 0,
                })
    zones.sort(key=lambda z: z["confirm_bar"])
    return zones


def _calc_qty(equity: float, ep: float, sl: float, cfg: StrategyConfig) -> int:
    risk = equity * cfg.risk_pct
    per_unit = abs(ep - sl) * cfg.contract_size
    return max(int(risk / per_unit), 1) if per_unit else 1


def _in_session(tod_min: int, cfg: StrategyConfig) -> bool:
    s, e = cfg.slot_start_min, cfg.slot_end_min
    if s < e:
        return s <= tod_min < e
    return tod_min >= s or tod_min < e


def _past_eod(tod_min: int, cfg: StrategyConfig) -> bool:
    eod = cfg.eod_exit_min
    start = cfg.slot_start_min
    if start < eod:
        return tod_min >= eod
    return False


def find_tail_entry(df: pl.DataFrame, cfg: StrategyConfig, equity: float) -> Optional[Dict[str, Any]]:
    rows = df.height
    if rows < max(50, cfg.swing_len * 4):
        return None

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    n = len(high)

    d_expr = pl.col("date").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False)
    tmp = df.with_columns(d_expr.alias("_dt"))
    bad = tmp["_dt"].is_null().to_numpy()
    tod = (
        tmp["_dt"].dt.hour().fill_null(0) * 60 + tmp["_dt"].dt.minute().fill_null(0)
    ).to_numpy().astype(np.int32)

    lookback = max(1, cfg.entry_lookback)
    valid_entries = set(range(max(0, n - lookback), n))

    cfg_e = dataclasses.replace(cfg, initial_capital=float(equity))

    with contextlib.redirect_stdout(io.StringIO()):
        atr = compute_atr(high, low, close, cfg_e.atr_period)
        tr = compute_trend(high, low, cfg_e.swing_len)
        zones = build_zones(high, low, atr, cfg_e)

    def tod_ok(bar_i: int) -> bool:
        if bar_i < 0 or bar_i >= n:
            return False
        if bar_i < len(bad) and bad[bar_i]:
            return False
        return True

    def pack(direction: str, ep: float, sl_p: float, qty: int, zt: str,
             top: float, bot: float, ext: float, pi: int, ci: int,
             retest_bar: int, trv: int, entry_bar: int) -> Dict[str, Any]:
        risk = abs(ep - sl_p)
        tp = round(ep + 2.0 * risk, 5) if direction == "BUY" else round(ep - 2.0 * risk, 5)
        return {
            "bar_idx": entry_bar, "direction": direction,
            "entry": round(float(ep), 5), "sl": round(float(sl_p), 5),
            "tp": tp, "qty": int(qty),
            "zone_type": zt, "zone_top": top, "zone_bottom": bot, "zone_extreme": ext,
            "pivot_bar": pi, "confirm_bar": ci, "retest_bar": int(retest_bar),
            "trend": int(trv), "entry_type": "wick_touch",
        }

    for zone in zones:
        ztype = zone["type"]
        top = zone["top"]
        bot = zone["bot"]
        ext = zone["extreme"]
        ci = zone["confirm_bar"]
        pi = zone["pivot_bar"]
        s = ci + 1
        if s >= n:
            continue

        # ── SUPPLY zone ──────────────────────────────────────────────────────
        if ztype == "SUPPLY" and cfg_e.trade_supply:
            inv = close[s:] > top
            inv_pos = int(np.argmax(inv)) if inv.any() else len(close[s:])

            close_slice = close[s: s + inv_pos]
            if len(close_slice) == 0 or not (close_slice < bot).any():
                continue
            exit_pos = int(np.argmax(close_slice < bot))

            rt_high = high[s + exit_pos + 1: s + inv_pos]
            rt_close = close[s + exit_pos + 1: s + inv_pos]
            if len(rt_high) == 0:
                continue
            rt_mask = (rt_high >= bot) & (rt_close < bot)
            if not rt_mask.any():
                continue

            for rt_pos in np.where(rt_mask)[0]:
                if zone["trades"] >= cfg_e.zone_max_trades:
                    break
                retest_bar = s + exit_pos + 1 + rt_pos
                entry_bar = retest_bar + 1
                if entry_bar not in valid_entries:
                    continue
                if not tod_ok(entry_bar):
                    continue
                # Session is enforced in the live loop using the selected clock
                # (UTC/LOCAL). Re-checking with raw broker bar timestamps here can
                # incorrectly suppress valid entries due to timezone mismatch.
                if tr[retest_bar] > 0:
                    continue
                ep = float(open_[entry_bar])
                sl_price = round(float(ext) + cfg_e.sl_buffer, 5)
                qty = _calc_qty(float(equity), ep, sl_price, cfg_e)
                zone["trades"] += 1
                return pack("SELL", ep, sl_price, qty, "SUPPLY",
                            top, bot, ext, pi, ci, retest_bar,
                            int(tr[retest_bar]), entry_bar)

        # ── DEMAND zone ──────────────────────────────────────────────────────
        elif ztype == "DEMAND" and cfg_e.trade_demand:
            inv = close[s:] < bot
            inv_pos = int(np.argmax(inv)) if inv.any() else len(close[s:])

            close_slice = close[s: s + inv_pos]
            if len(close_slice) == 0 or not (close_slice > top).any():
                continue
            exit_pos = int(np.argmax(close_slice > top))

            rt_low = low[s + exit_pos + 1: s + inv_pos]
            rt_close = close[s + exit_pos + 1: s + inv_pos]
            if len(rt_low) == 0:
                continue
            rt_mask = (rt_low <= top) & (rt_close > top)
            if not rt_mask.any():
                continue

            for rt_pos in np.where(rt_mask)[0]:
                if zone["trades"] >= cfg_e.zone_max_trades:
                    break
                retest_bar = s + exit_pos + 1 + rt_pos
                entry_bar = retest_bar + 1
                if entry_bar not in valid_entries:
                    continue
                if not tod_ok(entry_bar):
                    continue
                # Session is enforced in the live loop using the selected clock
                # (UTC/LOCAL). Re-checking with raw broker bar timestamps here can
                # incorrectly suppress valid entries due to timezone mismatch.
                if tr[retest_bar] < 0:
                    continue
                ep = float(open_[entry_bar])
                sl_price = round(float(ext) - cfg_e.sl_buffer, 5)
                qty = _calc_qty(float(equity), ep, sl_price, cfg_e)
                zone["trades"] += 1
                return pack("BUY", ep, sl_price, qty, "DEMAND",
                            top, bot, ext, pi, ci, retest_bar,
                            int(tr[retest_bar]), entry_bar)

    return None


_ray_remote = None


def _get_ray_remote():
    global _ray_remote
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, log_to_driver=False)
    if _ray_remote is None:
        _ray_remote = ray.remote(_ray_worker_payload)
    return _ray_remote


def _ray_worker_payload(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    df = pl.DataFrame(payload["df"])
    cfg = _cfg_from_dict(payload["cfg"])
    return find_tail_entry(df, cfg, float(payload["equity"]))


def compute_signals_ray(df: pl.DataFrame, cfg: StrategyConfig, equity: float) -> Optional[Dict[str, Any]]:
    if df.is_empty():
        return None
    remote = _get_ray_remote()
    payload = {"df": df.to_dict(as_series=False), "cfg": asdict(cfg), "equity": float(equity)}
    return ray.get(remote.remote(payload))


def mt5_timeframe(tf: str) -> int:
    if mt5 is None:
        raise RuntimeError("pip install MetaTrader5")
    tf = tf.strip().upper()
    name = f"TIMEFRAME_{tf}" if not tf.startswith("TIMEFRAME_") else tf
    if hasattr(mt5, name):
        return int(getattr(mt5, name))
    raise ValueError(f"Unknown timeframe {tf!r}")


def mt5_initialize(
    path: Optional[str] = None,
    login: Optional[int] = None,
    password: Optional[str] = None,
    server: Optional[str] = None,
    timeout_ms: int = 120000,
) -> bool:
    if mt5 is None:
        raise RuntimeError("pip install MetaTrader5")
    kw: Dict[str, Any] = {"timeout": timeout_ms}
    if path:
        kw["path"] = path
    if login is not None:
        kw["login"] = login
    if password:
        kw["password"] = password
    if server:
        kw["server"] = server
    ok = mt5.initialize(**kw)
    if not ok:
        print(f"MT5 initialize failed Code: {mt5.last_error()}", file=sys.stderr)
    return bool(ok)


def _require_mt5_settings() -> Tuple[str, int, str, str]:
    path = (MT5_TERMINAL_PATH or "").strip()
    if not path:
        sys.exit("Set MT5_TERMINAL_PATH to your MetaTrader 5 executable.")
    if MT5_LOGIN <= 0:
        sys.exit("Set MT5_LOGIN to your account number.")
    pw = MT5_PASSWORD.strip()
    if not pw:
        sys.exit("Set MT5_PASSWORD.")
    srv = MT5_SERVER.strip()
    if not srv:
        sys.exit("Set MT5_SERVER to your broker server name.")
    return path, MT5_LOGIN, pw, srv


def rates_to_polars(rates: np.ndarray) -> pl.DataFrame:
    if rates is None or len(rates) == 0:
        return pl.DataFrame(schema={
            "date": pl.Utf8, "open": pl.Float64, "high": pl.Float64,
            "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64,
        })
    t = pl.DataFrame({
        "time": pl.Series("time", rates["time"], dtype=pl.Int64),
        "open": pl.Series("open", rates["open"], dtype=pl.Float64),
        "high": pl.Series("high", rates["high"], dtype=pl.Float64),
        "low": pl.Series("low", rates["low"], dtype=pl.Float64),
        "close": pl.Series("close", rates["close"], dtype=pl.Float64),
        "volume": pl.Series("volume", rates["tick_volume"], dtype=pl.Float64),
    })
    return t.with_columns(
        pl.from_epoch(pl.col("time"), time_unit="s")
        .dt.strftime("%Y-%m-%d %H:%M:%S")
        .alias("date")
    ).select("date", "open", "high", "low", "close", "volume")


def trim_pl(df: pl.DataFrame, max_bars: int) -> pl.DataFrame:
    if max_bars <= 0 or df.height <= max_bars:
        return df
    return df.tail(max_bars)


def positions_for(symbol: str):
    if mt5 is None:
        return ()
    p = mt5.positions_get(symbol=symbol)
    return p or ()


def broker_volume(qty_v2: int, symbol: str) -> float:
    si = mt5.symbol_info(symbol) if mt5 else None
    if si is None:
        return float(max(qty_v2, 1))
    step = float(si.volume_step or 0.01)
    vmin = float(si.volume_min or step)
    vmax = float(si.volume_max or 0.0)
    v = vmin * max(1, int(qty_v2))
    steps = max(1, round(v / step))
    vol = float(max(vmin, steps * step))
    if vmax > 0:
        vol = min(vol, vmax)
    # Keep volume aligned to broker step even after max clamp.
    vol_steps = max(1, int(round(vol / step)))
    return float(max(vmin, vol_steps * step))


def _normalize_price(symbol: str, price: float) -> float:
    si = mt5.symbol_info(symbol) if mt5 else None
    if si is None:
        return float(price)
    digits = int(getattr(si, "digits", 5) or 5)
    return round(float(price), digits)


def _normalize_stops(symbol: str, buy: bool, price: float, sl: float, tp: float) -> Tuple[float, float]:
    si = mt5.symbol_info(symbol) if mt5 else None
    if si is None:
        return float(sl), float(tp)
    point = float(getattr(si, "point", 0.0) or 0.0)
    stops_level = int(getattr(si, "trade_stops_level", 0) or 0)
    min_dist = point * stops_level if point > 0 and stops_level > 0 else 0.0

    sl_n = float(sl)
    tp_n = float(tp)
    if buy:
        if min_dist > 0:
            sl_n = min(sl_n, price - min_dist)
            tp_n = max(tp_n, price + min_dist)
        if sl_n >= price:
            sl_n = price - max(min_dist, point or 0.01)
        if tp_n <= price:
            tp_n = price + max(min_dist, point or 0.01)
    else:
        if min_dist > 0:
            sl_n = max(sl_n, price + min_dist)
            tp_n = min(tp_n, price - min_dist)
        if sl_n <= price:
            sl_n = price + max(min_dist, point or 0.01)
        if tp_n >= price:
            tp_n = price - max(min_dist, point or 0.01)

    return _normalize_price(symbol, sl_n), _normalize_price(symbol, tp_n)


def market_order(symbol: str, buy: bool, volume: float, sl: float, tp: float,
                 deviation: int, magic: int, comment: str) -> bool:
    if mt5 is None:
        return False
    si = mt5.symbol_info(symbol)
    if si is None:
        print(f"symbol_info failed for {symbol}: {mt5.last_error()}", file=sys.stderr)
        return False
    if not bool(getattr(si, "visible", True)):
        if not mt5.symbol_select(symbol, True):
            print(f"symbol_select failed for {symbol}: {mt5.last_error()}", file=sys.stderr)
            return False

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        print(f"No tick for {symbol}", file=sys.stderr)
        return False
    otype = mt5.ORDER_TYPE_BUY if buy else mt5.ORDER_TYPE_SELL
    price = _normalize_price(symbol, tick.ask if buy else tick.bid)
    sl_n, tp_n = _normalize_stops(symbol, buy, price, float(sl), float(tp))
    vol_n = broker_volume(max(1, int(math.ceil(float(volume)))), symbol)

    fills: List[int] = []
    FOK_BIT = 1
    IOC_BIT = 2
    if getattr(si, "filling_mode", 0) & FOK_BIT:
        fills.append(mt5.ORDER_FILLING_FOK)
    if getattr(si, "filling_mode", 0) & IOC_BIT:
        fills.append(mt5.ORDER_FILLING_IOC)
    fills.append(mt5.ORDER_FILLING_RETURN)

    seen: Set[int] = set()
    for fill in fills:
        if fill in seen:
            continue
        seen.add(fill)
        r = mt5.order_send({
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": vol_n,
            "type": otype,
            "price": price,
            "sl": sl_n,
            "tp": tp_n,
            "deviation": deviation,
            "magic": magic,
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": fill,
        })
        if r is None:
            print(f"order_send returned None: {mt5.last_error()}", file=sys.stderr)
            continue
        if r.retcode == mt5.TRADE_RETCODE_DONE:
            return True
        print(
            f"order_send failed retcode={r.retcode} comment={r.comment} "
            f"fill={fill} vol={vol_n} price={price} sl={sl_n} tp={tp_n}",
            file=sys.stderr,
        )
    return False


def fingerprint(sig: Dict[str, Any]) -> Tuple:
    return (
        sig.get("direction"),
        int(sig.get("confirm_bar", -1)),
        int(sig.get("retest_bar", -1)),
        round(float(sig.get("entry", 0)), 3),
        round(float(sig.get("sl", 0)), 3),
    )


def worker_loop(
    q_in: "queue.Queue[Optional[Tuple[pl.DataFrame, StrategyConfig, float]]]",
    q_out: "queue.Queue[Tuple[Optional[Dict[str, Any]], str]]",
) -> None:
    while True:
        item = q_in.get()
        if item is None:
            break
        df, cfg, equity = item
        try:
            sig = find_tail_entry(df, cfg, equity)
            q_out.put((sig, ""))
        except Exception as e:
            import traceback
            q_out.put((None, traceback.format_exc()))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default=SYMBOL)
    ap.add_argument("--timeframe", default=TIMEFRAME)
    ap.add_argument("--session-start", default=SESSION_START_24H)
    ap.add_argument("--session-stop", default=SESSION_STOP_24H)
    ap.add_argument("--session-clock", default=SESSION_CLOCK, choices=("UTC", "LOCAL"))
    ap.add_argument("--poll-seconds", type=float, default=POLL_SECONDS)
    ap.add_argument("--bars", type=int, default=BARS_FETCH)
    ap.add_argument("--max-bars", type=int, default=MAX_BARS_STRATEGY)
    ap.add_argument("--paper", action="store_true")
    ap.add_argument("--magic", type=int, default=ORDER_MAGIC)
    ap.add_argument("--deviation", type=int, default=ORDER_DEVIATION_POINTS)
    ap.add_argument("--swing-len", type=int, default=SWING_LEN)
    ap.add_argument("--zone-width", type=float, default=ZONE_WIDTH)
    ap.add_argument("--atr-period", type=int, default=ATR_PERIOD)
    ap.add_argument("--sl-buffer", type=float, default=SL_BUFFER)
    ap.add_argument("--risk-pct", type=float, default=RISK_PCT_PERCENT)
    ap.add_argument("--contract-size", type=float, default=CONTRACT_SIZE)
    ap.add_argument("--trade-supply", action=argparse.BooleanOptionalAction, default=TRADE_SUPPLY)
    ap.add_argument("--trade-demand", action=argparse.BooleanOptionalAction, default=TRADE_DEMAND)
    ap.add_argument("--entry-lookback", type=int, default=ENTRY_LOOKBACK_BARS)
    ap.add_argument("--post-close-cooldown", type=int, default=POST_CLOSE_COOLDOWN_BARS,
                    help="Bars to wait after a trade closes before scanning again (default: 3)")
    return ap


def _drain_queue(q: queue.Queue) -> None:
    """Discard all pending items from a queue."""
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


def main() -> None:
    args = build_arg_parser().parse_args()
    send_orders = False if args.paper else SEND_REAL_ORDERS
    if mt5 is None:
        sys.exit("Install MetaTrader5: pip install MetaTrader5")

    path, login, pw, srv = _require_mt5_settings()
    print(f"MT5 terminal={path!r} login={login} server={srv!r}", flush=True)

    start_m = hhmm_to_minutes(str(args.session_start))
    stop_m = hhmm_to_minutes(str(args.session_stop))
    clock = str(args.session_clock).upper()

    print(
        f"Session: {start_m // 60}:{start_m % 60:02d} -> "
        f"{stop_m // 60}:{stop_m % 60:02d} ({clock})",
        flush=True,
    )
    now_m = now_minutes(clock)
    in_sess = minutes_in_trading_window(now_m, start_m, stop_m)
    print(f"In session now: {in_sess} (now={now_m // 60}:{now_m % 60:02d})", flush=True)

    base_cfg = StrategyConfig(
        swing_len=args.swing_len,
        zone_width=args.zone_width,
        atr_period=args.atr_period,
        sl_buffer=args.sl_buffer,
        risk_pct=args.risk_pct / 100.0,
        contract_size=args.contract_size,
        trade_supply=args.trade_supply,
        trade_demand=args.trade_demand,
        slot_start_min=start_m,
        slot_end_min=stop_m,
        eod_exit_min=stop_m,
        entry_lookback=args.entry_lookback,
    )

    if not mt5_initialize(path=path, login=login, password=pw, server=srv,
                          timeout_ms=MT5_INIT_TIMEOUT_MS):
        sys.exit(1)

    tf = mt5_timeframe(args.timeframe)
    if not mt5.symbol_select(args.symbol, True):
        print(f"symbol_select {args.symbol} failed: {mt5.last_error()}", file=sys.stderr)
        sys.exit(1)

    q_in: queue.Queue = queue.Queue(maxsize=1)
    q_out: queue.Queue = queue.Queue()
    thr = threading.Thread(target=worker_loop, args=(q_in, q_out), daemon=True)
    thr.start()

    # ── State tracking ────────────────────────────────────────────────────────
    last_fp: Optional[Tuple] = None

    # The absolute bar_idx (from df) of the last order we placed.
    # Only signals whose bar_idx > this value may fire.
    last_traded_bar_idx: int = -1

    # After a trade closes we record the df.height at close time.
    # We won't scan again until df.height >= cooldown_until_height.
    cooldown_until_height: int = 0

    # Set of fingerprints we have already traded — never re-enter the same zone setup.
    traded_fingerprints: Set[Tuple] = set()

    was_in_position: bool = False

    print(
        f"Live | {args.symbol} {args.timeframe} | "
        f"orders={'ON' if send_orders else 'PAPER'} | "
        f"lookback={args.entry_lookback}bars | "
        f"post-close-cooldown={args.post_close_cooldown}bars",
        flush=True,
    )

    poll_count = 0
    last_heartbeat = [time.time()]

    def _heartbeat() -> None:
        while True:
            time.sleep(1.0)
            if time.time() - last_heartbeat[0] > 3.0:
                print(f"  ... scanning ({time.time() - last_heartbeat[0]:.0f}s)", flush=True)

    threading.Thread(target=_heartbeat, daemon=True).start()

    try:
        while True:
            now_m = now_minutes(clock)
            if not minutes_in_trading_window(now_m, start_m, stop_m):
                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                    f"outside session window — sleeping",
                    flush=True,
                )
                time.sleep(max(2.0, args.poll_seconds))
                continue

            rates = mt5.copy_rates_from_pos(args.symbol, tf, 0, args.bars)
            if rates is None or len(rates) < 100:
                print(f"[rates error] {mt5.last_error()}", file=sys.stderr)
                time.sleep(args.poll_seconds)
                continue

            df = trim_pl(rates_to_polars(rates), args.max_bars)
            current_height = df.height

            ai = mt5.account_info()
            equity = float(ai.equity) if ai else base_cfg.initial_capital
            cfg = dataclasses.replace(base_cfg, initial_capital=equity)

            poll_count += 1
            last_heartbeat[0] = time.time()
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] "
                f"poll #{poll_count} | bars={current_height} | equity={equity:.2f}",
                flush=True,
            )

            # ── ONE TRADE AT A TIME — skip scan if already in a position ────
            open_positions = positions_for(args.symbol)
            currently_in_position = len(open_positions) > 0

            if currently_in_position:
                pos_summary = ", ".join(
                    f"{'BUY' if p.type == 0 else 'SELL'} {p.volume}lot @{p.price_open:.2f}"
                    for p in open_positions
                )
                print(f"  └─ [holding] {pos_summary} — waiting for close", flush=True)
                was_in_position = True
                time.sleep(args.poll_seconds)
                continue

            # ── Trade-just-closed transition ─────────────────────────────────
            if was_in_position and not currently_in_position:
                # How many bars have appeared since we entered (approximate)
                cooldown_until_height = current_height + args.post_close_cooldown
                print(
                    f"  └─ [trade closed] starting {args.post_close_cooldown}-bar cooldown "
                    f"(resume at bar #{cooldown_until_height})",
                    flush=True,
                )
                # Wipe last_fp so we can't accidentally suppress a genuine NEW signal,
                # but keep traded_fingerprints so the old zone cannot fire again.
                last_fp = None
                was_in_position = False
                time.sleep(args.poll_seconds)
                continue

            # ── Post-close cooldown: sit out for N bars ──────────────────────
            if current_height < cooldown_until_height:
                bars_left = cooldown_until_height - current_height
                print(
                    f"  └─ [cooldown] {bars_left} bar(s) remaining before next scan",
                    flush=True,
                )
                time.sleep(args.poll_seconds)
                continue

            # ── Submit scan job ───────────────────────────────────────────────
            # Drain stale results before submitting a fresh job so the worker
            # always gets the latest dataframe, not a queued-up old one.
            _drain_queue(q_out)
            try:
                q_in.get_nowait()          # remove any pending job not yet picked up
            except queue.Empty:
                pass
            q_in.put((df, cfg, equity))

            try:
                sig, err = q_out.get(timeout=180)
            except queue.Empty:
                print("  └─ [timeout] signal scan took >180s", file=sys.stderr)
                time.sleep(args.poll_seconds)
                continue

            if err:
                print(f"  └─ [scan error]\n{err}", file=sys.stderr)
                sig = None

            if not sig:
                print(f"  └─ no signal", flush=True)
                time.sleep(args.poll_seconds)
                continue

            fp = fingerprint(sig)

            # ── Guard 1: same fingerprint as the immediately prior poll ──────
            if fp == last_fp:
                print(f"  └─ same signal as last bar, waiting", flush=True)
                time.sleep(args.poll_seconds)
                continue

            # ── Guard 2: fingerprint already traded this session ─────────────
            if fp in traded_fingerprints:
                print(
                    f"  └─ [already traded] fingerprint {fp} seen before — skipping",
                    flush=True,
                )
                last_fp = fp
                time.sleep(args.poll_seconds)
                continue

            # ── Guard 3: signal bar must be strictly newer than last trade ───
            sig_bar = int(sig.get("bar_idx", -1))
            if sig_bar <= last_traded_bar_idx:
                print(
                    f"  └─ [stale] signal bar_idx={sig_bar} <= last_traded={last_traded_bar_idx}, skipping",
                    flush=True,
                )
                last_fp = fp
                time.sleep(args.poll_seconds)
                continue

            last_fp = fp

            vol = broker_volume(sig["qty"], args.symbol)
            risk_pts = abs(sig["entry"] - sig["sl"])
            print(
                f"  └─ SIGNAL {sig['direction']} | "
                f"entry={sig['entry']} sl={sig['sl']} tp={sig['tp']} | "
                f"risk={risk_pts:.2f} reward={risk_pts * 2:.2f} | "
                f"vol={vol} zone={sig['zone_type']}",
                flush=True,
            )

            if not send_orders:
                print(f"  └─ [PAPER] signal found — no order sent", flush=True)
                # In paper mode still record the fingerprint so we don't spam the same signal
                traded_fingerprints.add(fp)
                last_traded_bar_idx = sig_bar
            else:
                ok = market_order(
                    args.symbol,
                    buy=(sig["direction"] == "BUY"),
                    volume=vol,
                    sl=float(sig["sl"]),
                    tp=float(sig["tp"]),
                    deviation=args.deviation,
                    magic=args.magic,
                    comment="v2_live",
                )
                if ok:
                    # Record this trade so the same setup can never fire again
                    traded_fingerprints.add(fp)
                    # Use the signal's own bar_idx — NOT df.height — so the
                    # guard is anchored to the actual signal bar, not the
                    # current slice length which changes every poll.
                    last_traded_bar_idx = sig_bar
                    was_in_position = True
                    print(
                        f"  └─ [ORDER PLACED] {sig['direction']} "
                        f"vol={vol} sl={sig['sl']} tp={sig['tp']}",
                        flush=True,
                    )
                else:
                    print(f"  └─ [ORDER FAILED] see errors above", flush=True)

            time.sleep(max(1.0, args.poll_seconds))

    except KeyboardInterrupt:
        print("\nstopped by user", flush=True)
    finally:
        q_in.put(None)
        thr.join(timeout=5.0)
        mt5.shutdown()


if __name__ == "__main__":
    main()